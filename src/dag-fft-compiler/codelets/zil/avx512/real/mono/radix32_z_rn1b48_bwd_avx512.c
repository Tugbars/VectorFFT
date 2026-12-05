/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix32_z_rn1b48_bwd_avx512 - the whole backward transform to 32 real points.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   For each of `count` columns k: the backward DFT that gives 32 real values. Its input is the
 *   half spectrum, bin p at zin[2*(p*Ls + k)] for p = 0..16; a bin above 16 is the conjugate of
 *   its mirror. The real output l goes to zout[l*OLs + k], l = 0..31. Not normalized. No twiddle
 *   table. With count = 1 the kernel is one whole real transform.
 *   Any count of at least 1. The main loop takes 4 columns for each iteration; what it leaves:
 *   one column at a time in 128-bit vectors, with the same passes.
 *   Blocked, 4 x 8: the kernel takes its transform in two passes inside itself. Pass 1 runs 4
 *   transforms of 8 points, each on the legs of one residue modulo 4, and parks their results in
 *   the array S[] on its stack; pass 2 runs the 8 transforms of 4 points across them, and stores.
 *   A pass holds at most 8 values, where a body of one pass holds 32 and the compiler moves the
 *   excess to and from the stack.
 *
 * Figures, one iteration of the main loop: 4 columns
 *   register width         512 bits (zmm): 8 doubles in a register, 32 registers
 *   arithmetic             227: 106 add/sub, 20 mul, 82 fused multiply-add, 19 sign flips
 *   shuffles               102
 *   loads / stores         64 / 64
 *   values alive at once   10 at most, in the order written
 *   stack, GCC 16.2 -O3    25 stores, 24 reads (whole function, widest registers, S[] included)
 *
 * Made by
 *   gen_radix.exe 32 --cil-rn1 --cil-blocked --cil-split 4.8 --cil-form-tag --cil-bwd --isa avx512 --uarch sapphire_rapids_avx512 --emit-c
 */
#include <immintrin.h>
#include <stddef.h>

static const __m512d _M_RE = { -0.0, 0.0, -0.0, 0.0, -0.0, 0.0, -0.0, 0.0 };  /* negate re lanes: x*(+i) */
static const __m128d _M_RE_n = { -0.0, 0.0 };  /* tail twin */
static const __m512d _ZW0_c = { 1, 1, 1, 1, 1, 1, 1, 1 };
static const __m512d _ZW0_s = { -1, 1, -1, 1, -1, 1, -1, 1 };
static const __m512d _ZW1_c = { 0.98078528040323043, 0.98078528040323043, 0.98078528040323043, 0.98078528040323043, 0.98078528040323043, 0.98078528040323043, 0.98078528040323043, 0.98078528040323043 };
static const __m512d _ZW1_s = { -0.19509032201612825, 0.19509032201612825, -0.19509032201612825, 0.19509032201612825, -0.19509032201612825, 0.19509032201612825, -0.19509032201612825, 0.19509032201612825 };
static const __m512d _ZW10_c = { -0.98078528040323043, -0.98078528040323043, -0.98078528040323043, -0.98078528040323043, -0.98078528040323043, -0.98078528040323043, -0.98078528040323043, -0.98078528040323043 };
static const __m512d _ZW10_s = { -0.19509032201612861, 0.19509032201612861, -0.19509032201612861, 0.19509032201612861, -0.19509032201612861, 0.19509032201612861, -0.19509032201612861, 0.19509032201612861 };
static const __m512d _ZW11_c = { -0.92387953251128685, -0.92387953251128685, -0.92387953251128685, -0.92387953251128685, -0.92387953251128685, -0.92387953251128685, -0.92387953251128685, -0.92387953251128685 };
static const __m512d _ZW11_s = { 0.38268343236508967, -0.38268343236508967, 0.38268343236508967, -0.38268343236508967, 0.38268343236508967, -0.38268343236508967, 0.38268343236508967, -0.38268343236508967 };
static const __m512d _ZW12_c = { 0.19509032201612833, 0.19509032201612833, 0.19509032201612833, 0.19509032201612833, 0.19509032201612833, 0.19509032201612833, 0.19509032201612833, 0.19509032201612833 };
static const __m512d _ZW12_s = { -0.98078528040323043, 0.98078528040323043, -0.98078528040323043, 0.98078528040323043, -0.98078528040323043, 0.98078528040323043, -0.98078528040323043, 0.98078528040323043 };
static const __m512d _ZW13_c = { -0.92387953251128674, -0.92387953251128674, -0.92387953251128674, -0.92387953251128674, -0.92387953251128674, -0.92387953251128674, -0.92387953251128674, -0.92387953251128674 };
static const __m512d _ZW13_s = { -0.38268343236508989, 0.38268343236508989, -0.38268343236508989, 0.38268343236508989, -0.38268343236508989, 0.38268343236508989, -0.38268343236508989, 0.38268343236508989 };
static const __m512d _ZW14_c = { -0.55557023301960218, -0.55557023301960218, -0.55557023301960218, -0.55557023301960218, -0.55557023301960218, -0.55557023301960218, -0.55557023301960218, -0.55557023301960218 };
static const __m512d _ZW14_s = { 0.83146961230254524, -0.83146961230254524, 0.83146961230254524, -0.83146961230254524, 0.83146961230254524, -0.83146961230254524, 0.83146961230254524, -0.83146961230254524 };
static const __m128d _ZW15_c = { 1, 1 };
static const __m128d _ZW15_s = { -1, 1 };
static const __m128d _ZW16_c = { 0.98078528040323043, 0.98078528040323043 };
static const __m128d _ZW16_s = { -0.19509032201612825, 0.19509032201612825 };
static const __m128d _ZW17_c = { 0.92387953251128674, 0.92387953251128674 };
static const __m128d _ZW17_s = { -0.38268343236508978, 0.38268343236508978 };
static const __m128d _ZW18_c = { 0.83146961230254524, 0.83146961230254524 };
static const __m128d _ZW18_s = { -0.55557023301960218, 0.55557023301960218 };
static const __m128d _ZW19_c = { 0.70710678118654757, 0.70710678118654757 };
static const __m128d _ZW19_s = { -0.70710678118654746, 0.70710678118654746 };
static const __m512d _ZW2_c = { 0.92387953251128674, 0.92387953251128674, 0.92387953251128674, 0.92387953251128674, 0.92387953251128674, 0.92387953251128674, 0.92387953251128674, 0.92387953251128674 };
static const __m512d _ZW2_s = { -0.38268343236508978, 0.38268343236508978, -0.38268343236508978, 0.38268343236508978, -0.38268343236508978, 0.38268343236508978, -0.38268343236508978, 0.38268343236508978 };
static const __m128d _ZW20_c = { 0.38268343236508984, 0.38268343236508984 };
static const __m128d _ZW20_s = { -0.92387953251128674, 0.92387953251128674 };
static const __m128d _ZW21_c = { -0.19509032201612819, -0.19509032201612819 };
static const __m128d _ZW21_s = { -0.98078528040323043, 0.98078528040323043 };
static const __m128d _ZW22_c = { -0.70710678118654746, -0.70710678118654746 };
static const __m128d _ZW22_s = { -0.70710678118654757, 0.70710678118654757 };
static const __m128d _ZW23_c = { 0.55557023301960229, 0.55557023301960229 };
static const __m128d _ZW23_s = { -0.83146961230254524, 0.83146961230254524 };
static const __m128d _ZW24_c = { -0.38268343236508973, -0.38268343236508973 };
static const __m128d _ZW24_s = { -0.92387953251128674, 0.92387953251128674 };
static const __m128d _ZW25_c = { -0.98078528040323043, -0.98078528040323043 };
static const __m128d _ZW25_s = { -0.19509032201612861, 0.19509032201612861 };
static const __m128d _ZW26_c = { -0.92387953251128685, -0.92387953251128685 };
static const __m128d _ZW26_s = { 0.38268343236508967, -0.38268343236508967 };
static const __m128d _ZW27_c = { 0.19509032201612833, 0.19509032201612833 };
static const __m128d _ZW27_s = { -0.98078528040323043, 0.98078528040323043 };
static const __m128d _ZW28_c = { -0.92387953251128674, -0.92387953251128674 };
static const __m128d _ZW28_s = { -0.38268343236508989, 0.38268343236508989 };
static const __m128d _ZW29_c = { -0.55557023301960218, -0.55557023301960218 };
static const __m128d _ZW29_s = { 0.83146961230254524, -0.83146961230254524 };
static const __m512d _ZW3_c = { 0.83146961230254524, 0.83146961230254524, 0.83146961230254524, 0.83146961230254524, 0.83146961230254524, 0.83146961230254524, 0.83146961230254524, 0.83146961230254524 };
static const __m512d _ZW3_s = { -0.55557023301960218, 0.55557023301960218, -0.55557023301960218, 0.55557023301960218, -0.55557023301960218, 0.55557023301960218, -0.55557023301960218, 0.55557023301960218 };
static const __m512d _ZW4_c = { 0.70710678118654757, 0.70710678118654757, 0.70710678118654757, 0.70710678118654757, 0.70710678118654757, 0.70710678118654757, 0.70710678118654757, 0.70710678118654757 };
static const __m512d _ZW4_s = { -0.70710678118654746, 0.70710678118654746, -0.70710678118654746, 0.70710678118654746, -0.70710678118654746, 0.70710678118654746, -0.70710678118654746, 0.70710678118654746 };
static const __m512d _ZW5_c = { 0.38268343236508984, 0.38268343236508984, 0.38268343236508984, 0.38268343236508984, 0.38268343236508984, 0.38268343236508984, 0.38268343236508984, 0.38268343236508984 };
static const __m512d _ZW5_s = { -0.92387953251128674, 0.92387953251128674, -0.92387953251128674, 0.92387953251128674, -0.92387953251128674, 0.92387953251128674, -0.92387953251128674, 0.92387953251128674 };
static const __m512d _ZW6_c = { -0.19509032201612819, -0.19509032201612819, -0.19509032201612819, -0.19509032201612819, -0.19509032201612819, -0.19509032201612819, -0.19509032201612819, -0.19509032201612819 };
static const __m512d _ZW6_s = { -0.98078528040323043, 0.98078528040323043, -0.98078528040323043, 0.98078528040323043, -0.98078528040323043, 0.98078528040323043, -0.98078528040323043, 0.98078528040323043 };
static const __m512d _ZW7_c = { -0.70710678118654746, -0.70710678118654746, -0.70710678118654746, -0.70710678118654746, -0.70710678118654746, -0.70710678118654746, -0.70710678118654746, -0.70710678118654746 };
static const __m512d _ZW7_s = { -0.70710678118654757, 0.70710678118654757, -0.70710678118654757, 0.70710678118654757, -0.70710678118654757, 0.70710678118654757, -0.70710678118654757, 0.70710678118654757 };
static const __m512d _ZW8_c = { 0.55557023301960229, 0.55557023301960229, 0.55557023301960229, 0.55557023301960229, 0.55557023301960229, 0.55557023301960229, 0.55557023301960229, 0.55557023301960229 };
static const __m512d _ZW8_s = { -0.83146961230254524, 0.83146961230254524, -0.83146961230254524, 0.83146961230254524, -0.83146961230254524, 0.83146961230254524, -0.83146961230254524, 0.83146961230254524 };
static const __m512d _ZW9_c = { -0.38268343236508973, -0.38268343236508973, -0.38268343236508973, -0.38268343236508973, -0.38268343236508973, -0.38268343236508973, -0.38268343236508973, -0.38268343236508973 };
static const __m512d _ZW9_s = { -0.92387953251128674, 0.92387953251128674, -0.92387953251128674, 0.92387953251128674, -0.92387953251128674, 0.92387953251128674, -0.92387953251128674, 0.92387953251128674 };

__attribute__((target("avx512f,avx512dq,avx512vl,fma")))
void radix32_z_rn1b48_bwd_avx512(
    const double *            zin,
    const double *            zin_unused,
    double       *            zout,
    double       *            zout_unused,
    const double * tw_re, const double * tw_im,
    size_t Ls, size_t Gs, size_t OLs, size_t OGs, size_t count)
{
    (void)zin_unused; (void)zout_unused; (void)tw_im; (void)Gs; (void)OGs; (void)tw_re;
    double S[256];  /* half-DFT spill: function-scope, L1-hot across iterations */
    size_t k = 0;
    for (; k + 4 <= count; k += 4) {
        { /* PASS 1.0: legs {a*4+0} -> S[0..7] */
        const __m512d z0 = _mm512_loadu_pd(&zin[2*((size_t)0*Ls + k)]);
        const __m512d z1 = _mm512_loadu_pd(&zin[2*((size_t)4*Ls + k)]);
        const __m512d z2 = _mm512_loadu_pd(&zin[2*((size_t)8*Ls + k)]);
        const __m512d z3 = _mm512_loadu_pd(&zin[2*((size_t)12*Ls + k)]);
        const __m512d z4 = _mm512_loadu_pd(&zin[2*((size_t)16*Ls + k)]);
        const __m512d z5 = _mm512_xor_pd(_mm512_loadu_pd(&zin[2*((size_t)12*Ls + k)]), _mm512_setr_pd(0.0, -0.0, 0.0, -0.0, 0.0, -0.0, 0.0, -0.0));
        const __m512d z6 = _mm512_xor_pd(_mm512_loadu_pd(&zin[2*((size_t)8*Ls + k)]), _mm512_setr_pd(0.0, -0.0, 0.0, -0.0, 0.0, -0.0, 0.0, -0.0));
        const __m512d z7 = _mm512_xor_pd(_mm512_loadu_pd(&zin[2*((size_t)4*Ls + k)]), _mm512_setr_pd(0.0, -0.0, 0.0, -0.0, 0.0, -0.0, 0.0, -0.0));
        const __m512d z8 = _mm512_sub_pd(z0, z4);
        const __m512d z9 = _mm512_add_pd(z0, z4);
        const __m512d z17 = _mm512_sub_pd(z1, z5);
        const __m512d z18 = _mm512_add_pd(z1, z5);
        const __m512d z10 = _mm512_sub_pd(z2, z6);
        const __m512d z11 = _mm512_add_pd(z2, z6);
        const __m512d z12 = _mm512_sub_pd(z9, z11);
        const __m512d z13 = _mm512_add_pd(z9, z11);
        const __m512d z15 = _mm512_fnmadd_pd(_ZW0_s, _mm512_permute_pd(z10, 0x55), z8);
        const __m512d z16 = _mm512_fmadd_pd(_ZW0_s, _mm512_permute_pd(z10, 0x55), z8);
        const __m512d z19 = _mm512_sub_pd(z3, z7);
        const __m512d z20 = _mm512_add_pd(z3, z7);
        const __m512d z24 = _mm512_fnmadd_pd(_ZW0_s, _mm512_permute_pd(z19, 0x55), z17);
        const __m512d z25 = _mm512_fmadd_pd(_ZW0_s, _mm512_permute_pd(z19, 0x55), z17);
        const __m512d z21 = _mm512_sub_pd(z18, z20);
        const __m512d z35 = _mm512_xor_pd(_mm512_permute_pd(z24, 0x55), _M_RE);
        const __m512d z22 = _mm512_add_pd(z18, z20);
        const __m512d z26 = _mm512_sub_pd(z13, z22);
        const __m512d z27 = _mm512_add_pd(z13, z22);
        const __m512d z33 = _mm512_fnmadd_pd(_ZW0_s, _mm512_permute_pd(z21, 0x55), z12);
        const __m512d z34 = _mm512_fmadd_pd(_ZW0_s, _mm512_permute_pd(z21, 0x55), z12);
        const __m512d z29 = _mm512_fmadd_pd(_ZW0_s, _mm512_permute_pd(z25, 0x55), z25);
        const __m512d z30 = _mm512_fnmadd_pd(_mm512_set1_pd(0.70710678118654757), z29, z16);
        const __m512d z31 = _mm512_fmadd_pd(_mm512_set1_pd(0.70710678118654757), z29, z16);
        const __m512d z36 = _mm512_sub_pd(z35, z24);
        const __m512d z37 = _mm512_fnmadd_pd(_mm512_set1_pd(0.70710678118654757), z36, z15);
        const __m512d z38 = _mm512_fmadd_pd(_mm512_set1_pd(0.70710678118654757), z36, z15);
        _mm512_storeu_pd(&S[0], z27);
        _mm512_storeu_pd(&S[8], z31);
        _mm512_storeu_pd(&S[16], z34);
        _mm512_storeu_pd(&S[24], z38);
        _mm512_storeu_pd(&S[32], z26);
        _mm512_storeu_pd(&S[40], z30);
        _mm512_storeu_pd(&S[48], z33);
        _mm512_storeu_pd(&S[56], z37);
        }
        { /* PASS 1.1: legs {a*4+1} -> S[8..15] */
        const __m512d z0 = _mm512_loadu_pd(&zin[2*((size_t)1*Ls + k)]);
        const __m512d z1 = _mm512_loadu_pd(&zin[2*((size_t)5*Ls + k)]);
        const __m512d z2 = _mm512_loadu_pd(&zin[2*((size_t)9*Ls + k)]);
        const __m512d z3 = _mm512_loadu_pd(&zin[2*((size_t)13*Ls + k)]);
        const __m512d z4 = _mm512_xor_pd(_mm512_loadu_pd(&zin[2*((size_t)15*Ls + k)]), _mm512_setr_pd(0.0, -0.0, 0.0, -0.0, 0.0, -0.0, 0.0, -0.0));
        const __m512d z5 = _mm512_xor_pd(_mm512_loadu_pd(&zin[2*((size_t)11*Ls + k)]), _mm512_setr_pd(0.0, -0.0, 0.0, -0.0, 0.0, -0.0, 0.0, -0.0));
        const __m512d z6 = _mm512_xor_pd(_mm512_loadu_pd(&zin[2*((size_t)7*Ls + k)]), _mm512_setr_pd(0.0, -0.0, 0.0, -0.0, 0.0, -0.0, 0.0, -0.0));
        const __m512d z7 = _mm512_xor_pd(_mm512_loadu_pd(&zin[2*((size_t)3*Ls + k)]), _mm512_setr_pd(0.0, -0.0, 0.0, -0.0, 0.0, -0.0, 0.0, -0.0));
        const __m512d z8 = _mm512_sub_pd(z0, z4);
        const __m512d z9 = _mm512_add_pd(z0, z4);
        const __m512d z17 = _mm512_sub_pd(z1, z5);
        const __m512d z18 = _mm512_add_pd(z1, z5);
        const __m512d z10 = _mm512_sub_pd(z2, z6);
        const __m512d z11 = _mm512_add_pd(z2, z6);
        const __m512d z12 = _mm512_sub_pd(z9, z11);
        const __m512d z13 = _mm512_add_pd(z9, z11);
        const __m512d z15 = _mm512_fnmadd_pd(_ZW0_s, _mm512_permute_pd(z10, 0x55), z8);
        const __m512d z16 = _mm512_fmadd_pd(_ZW0_s, _mm512_permute_pd(z10, 0x55), z8);
        const __m512d z19 = _mm512_sub_pd(z3, z7);
        const __m512d z20 = _mm512_add_pd(z3, z7);
        const __m512d z24 = _mm512_fnmadd_pd(_ZW0_s, _mm512_permute_pd(z19, 0x55), z17);
        const __m512d z25 = _mm512_fmadd_pd(_ZW0_s, _mm512_permute_pd(z19, 0x55), z17);
        const __m512d z21 = _mm512_sub_pd(z18, z20);
        const __m512d z35 = _mm512_xor_pd(_mm512_permute_pd(z24, 0x55), _M_RE);
        const __m512d z22 = _mm512_add_pd(z18, z20);
        const __m512d z26 = _mm512_sub_pd(z13, z22);
        const __m512d z27 = _mm512_add_pd(z13, z22);
        const __m512d z33 = _mm512_fnmadd_pd(_ZW0_s, _mm512_permute_pd(z21, 0x55), z12);
        const __m512d z34 = _mm512_fmadd_pd(_ZW0_s, _mm512_permute_pd(z21, 0x55), z12);
        const __m512d z29 = _mm512_fmadd_pd(_ZW0_s, _mm512_permute_pd(z25, 0x55), z25);
        const __m512d z30 = _mm512_fnmadd_pd(_mm512_set1_pd(0.70710678118654757), z29, z16);
        const __m512d z31 = _mm512_fmadd_pd(_mm512_set1_pd(0.70710678118654757), z29, z16);
        const __m512d z36 = _mm512_sub_pd(z35, z24);
        const __m512d z37 = _mm512_fnmadd_pd(_mm512_set1_pd(0.70710678118654757), z36, z15);
        const __m512d z38 = _mm512_fmadd_pd(_mm512_set1_pd(0.70710678118654757), z36, z15);
        _mm512_storeu_pd(&S[64], z27);
        _mm512_storeu_pd(&S[72], z31);
        _mm512_storeu_pd(&S[80], z34);
        _mm512_storeu_pd(&S[88], z38);
        _mm512_storeu_pd(&S[96], z26);
        _mm512_storeu_pd(&S[104], z30);
        _mm512_storeu_pd(&S[112], z33);
        _mm512_storeu_pd(&S[120], z37);
        }
        { /* PASS 1.2: legs {a*4+2} -> S[16..23] */
        const __m512d z0 = _mm512_loadu_pd(&zin[2*((size_t)2*Ls + k)]);
        const __m512d z1 = _mm512_loadu_pd(&zin[2*((size_t)6*Ls + k)]);
        const __m512d z2 = _mm512_loadu_pd(&zin[2*((size_t)10*Ls + k)]);
        const __m512d z3 = _mm512_loadu_pd(&zin[2*((size_t)14*Ls + k)]);
        const __m512d z4 = _mm512_xor_pd(_mm512_loadu_pd(&zin[2*((size_t)14*Ls + k)]), _mm512_setr_pd(0.0, -0.0, 0.0, -0.0, 0.0, -0.0, 0.0, -0.0));
        const __m512d z5 = _mm512_xor_pd(_mm512_loadu_pd(&zin[2*((size_t)10*Ls + k)]), _mm512_setr_pd(0.0, -0.0, 0.0, -0.0, 0.0, -0.0, 0.0, -0.0));
        const __m512d z6 = _mm512_xor_pd(_mm512_loadu_pd(&zin[2*((size_t)6*Ls + k)]), _mm512_setr_pd(0.0, -0.0, 0.0, -0.0, 0.0, -0.0, 0.0, -0.0));
        const __m512d z7 = _mm512_xor_pd(_mm512_loadu_pd(&zin[2*((size_t)2*Ls + k)]), _mm512_setr_pd(0.0, -0.0, 0.0, -0.0, 0.0, -0.0, 0.0, -0.0));
        const __m512d z8 = _mm512_sub_pd(z0, z4);
        const __m512d z9 = _mm512_add_pd(z0, z4);
        const __m512d z17 = _mm512_sub_pd(z1, z5);
        const __m512d z18 = _mm512_add_pd(z1, z5);
        const __m512d z10 = _mm512_sub_pd(z2, z6);
        const __m512d z11 = _mm512_add_pd(z2, z6);
        const __m512d z12 = _mm512_sub_pd(z9, z11);
        const __m512d z13 = _mm512_add_pd(z9, z11);
        const __m512d z15 = _mm512_fnmadd_pd(_ZW0_s, _mm512_permute_pd(z10, 0x55), z8);
        const __m512d z16 = _mm512_fmadd_pd(_ZW0_s, _mm512_permute_pd(z10, 0x55), z8);
        const __m512d z19 = _mm512_sub_pd(z3, z7);
        const __m512d z20 = _mm512_add_pd(z3, z7);
        const __m512d z24 = _mm512_fnmadd_pd(_ZW0_s, _mm512_permute_pd(z19, 0x55), z17);
        const __m512d z25 = _mm512_fmadd_pd(_ZW0_s, _mm512_permute_pd(z19, 0x55), z17);
        const __m512d z21 = _mm512_sub_pd(z18, z20);
        const __m512d z35 = _mm512_xor_pd(_mm512_permute_pd(z24, 0x55), _M_RE);
        const __m512d z22 = _mm512_add_pd(z18, z20);
        const __m512d z26 = _mm512_sub_pd(z13, z22);
        const __m512d z27 = _mm512_add_pd(z13, z22);
        const __m512d z33 = _mm512_fnmadd_pd(_ZW0_s, _mm512_permute_pd(z21, 0x55), z12);
        const __m512d z34 = _mm512_fmadd_pd(_ZW0_s, _mm512_permute_pd(z21, 0x55), z12);
        const __m512d z29 = _mm512_fmadd_pd(_ZW0_s, _mm512_permute_pd(z25, 0x55), z25);
        const __m512d z30 = _mm512_fnmadd_pd(_mm512_set1_pd(0.70710678118654757), z29, z16);
        const __m512d z31 = _mm512_fmadd_pd(_mm512_set1_pd(0.70710678118654757), z29, z16);
        const __m512d z36 = _mm512_sub_pd(z35, z24);
        const __m512d z37 = _mm512_fnmadd_pd(_mm512_set1_pd(0.70710678118654757), z36, z15);
        const __m512d z38 = _mm512_fmadd_pd(_mm512_set1_pd(0.70710678118654757), z36, z15);
        _mm512_storeu_pd(&S[128], z27);
        _mm512_storeu_pd(&S[136], z31);
        _mm512_storeu_pd(&S[144], z34);
        _mm512_storeu_pd(&S[152], z38);
        _mm512_storeu_pd(&S[160], z26);
        _mm512_storeu_pd(&S[168], z30);
        _mm512_storeu_pd(&S[176], z33);
        _mm512_storeu_pd(&S[184], z37);
        }
        { /* PASS 1.3: legs {a*4+3} -> S[24..31] */
        const __m512d z0 = _mm512_loadu_pd(&zin[2*((size_t)3*Ls + k)]);
        const __m512d z1 = _mm512_loadu_pd(&zin[2*((size_t)7*Ls + k)]);
        const __m512d z2 = _mm512_loadu_pd(&zin[2*((size_t)11*Ls + k)]);
        const __m512d z3 = _mm512_loadu_pd(&zin[2*((size_t)15*Ls + k)]);
        const __m512d z4 = _mm512_xor_pd(_mm512_loadu_pd(&zin[2*((size_t)13*Ls + k)]), _mm512_setr_pd(0.0, -0.0, 0.0, -0.0, 0.0, -0.0, 0.0, -0.0));
        const __m512d z5 = _mm512_xor_pd(_mm512_loadu_pd(&zin[2*((size_t)9*Ls + k)]), _mm512_setr_pd(0.0, -0.0, 0.0, -0.0, 0.0, -0.0, 0.0, -0.0));
        const __m512d z6 = _mm512_xor_pd(_mm512_loadu_pd(&zin[2*((size_t)5*Ls + k)]), _mm512_setr_pd(0.0, -0.0, 0.0, -0.0, 0.0, -0.0, 0.0, -0.0));
        const __m512d z7 = _mm512_xor_pd(_mm512_loadu_pd(&zin[2*((size_t)1*Ls + k)]), _mm512_setr_pd(0.0, -0.0, 0.0, -0.0, 0.0, -0.0, 0.0, -0.0));
        const __m512d z8 = _mm512_sub_pd(z0, z4);
        const __m512d z9 = _mm512_add_pd(z0, z4);
        const __m512d z17 = _mm512_sub_pd(z1, z5);
        const __m512d z18 = _mm512_add_pd(z1, z5);
        const __m512d z10 = _mm512_sub_pd(z2, z6);
        const __m512d z11 = _mm512_add_pd(z2, z6);
        const __m512d z12 = _mm512_sub_pd(z9, z11);
        const __m512d z13 = _mm512_add_pd(z9, z11);
        const __m512d z15 = _mm512_fnmadd_pd(_ZW0_s, _mm512_permute_pd(z10, 0x55), z8);
        const __m512d z16 = _mm512_fmadd_pd(_ZW0_s, _mm512_permute_pd(z10, 0x55), z8);
        const __m512d z19 = _mm512_sub_pd(z3, z7);
        const __m512d z20 = _mm512_add_pd(z3, z7);
        const __m512d z24 = _mm512_fnmadd_pd(_ZW0_s, _mm512_permute_pd(z19, 0x55), z17);
        const __m512d z25 = _mm512_fmadd_pd(_ZW0_s, _mm512_permute_pd(z19, 0x55), z17);
        const __m512d z21 = _mm512_sub_pd(z18, z20);
        const __m512d z35 = _mm512_xor_pd(_mm512_permute_pd(z24, 0x55), _M_RE);
        const __m512d z22 = _mm512_add_pd(z18, z20);
        const __m512d z26 = _mm512_sub_pd(z13, z22);
        const __m512d z27 = _mm512_add_pd(z13, z22);
        const __m512d z33 = _mm512_fnmadd_pd(_ZW0_s, _mm512_permute_pd(z21, 0x55), z12);
        const __m512d z34 = _mm512_fmadd_pd(_ZW0_s, _mm512_permute_pd(z21, 0x55), z12);
        const __m512d z29 = _mm512_fmadd_pd(_ZW0_s, _mm512_permute_pd(z25, 0x55), z25);
        const __m512d z30 = _mm512_fnmadd_pd(_mm512_set1_pd(0.70710678118654757), z29, z16);
        const __m512d z31 = _mm512_fmadd_pd(_mm512_set1_pd(0.70710678118654757), z29, z16);
        const __m512d z36 = _mm512_sub_pd(z35, z24);
        const __m512d z37 = _mm512_fnmadd_pd(_mm512_set1_pd(0.70710678118654757), z36, z15);
        const __m512d z38 = _mm512_fmadd_pd(_mm512_set1_pd(0.70710678118654757), z36, z15);
        _mm512_storeu_pd(&S[192], z27);
        _mm512_storeu_pd(&S[200], z31);
        _mm512_storeu_pd(&S[208], z34);
        _mm512_storeu_pd(&S[216], z38);
        _mm512_storeu_pd(&S[224], z26);
        _mm512_storeu_pd(&S[232], z30);
        _mm512_storeu_pd(&S[240], z33);
        _mm512_storeu_pd(&S[248], z37);
        }
        { /* PASS 2.0: S[i*8+0] -> X[0 + 8*k2] */
        const __m512d z0 = _mm512_loadu_pd(&S[0]);
        const __m512d z1 = _mm512_loadu_pd(&S[64]);
        const __m512d z2 = _mm512_loadu_pd(&S[128]);
        const __m512d z3 = _mm512_loadu_pd(&S[192]);
        const __m512d z4 = _mm512_sub_pd(z0, z2);
        const __m512d z5 = _mm512_add_pd(z0, z2);
        const __m512d z6 = _mm512_sub_pd(z1, z3);
        const __m512d z7 = _mm512_add_pd(z1, z3);
        const __m512d z8 = _mm512_sub_pd(z5, z7);
        const __m512d z9 = _mm512_add_pd(z5, z7);
        const __m512d z11 = _mm512_fnmadd_pd(_ZW0_s, _mm512_permute_pd(z6, 0x55), z4);
        const __m512d z12 = _mm512_fmadd_pd(_ZW0_s, _mm512_permute_pd(z6, 0x55), z4);
        _mm256_storeu_pd(&zout[(size_t)0*OLs + k], _mm512_castpd512_pd256(_mm512_permutexvar_pd(_mm512_setr_epi64(0, 2, 4, 6, 1, 3, 5, 7), z9)));
        _mm256_storeu_pd(&zout[(size_t)8*OLs + k], _mm512_castpd512_pd256(_mm512_permutexvar_pd(_mm512_setr_epi64(0, 2, 4, 6, 1, 3, 5, 7), z12)));
        _mm256_storeu_pd(&zout[(size_t)16*OLs + k], _mm512_castpd512_pd256(_mm512_permutexvar_pd(_mm512_setr_epi64(0, 2, 4, 6, 1, 3, 5, 7), z8)));
        _mm256_storeu_pd(&zout[(size_t)24*OLs + k], _mm512_castpd512_pd256(_mm512_permutexvar_pd(_mm512_setr_epi64(0, 2, 4, 6, 1, 3, 5, 7), z11)));
        }
        { /* PASS 2.1: S[i*8+1] -> X[1 + 8*k2] */
        const __m512d z0 = _mm512_loadu_pd(&S[8]);
        const __m512d z1 = _mm512_loadu_pd(&S[72]);
        const __m512d z2 = _mm512_loadu_pd(&S[136]);
        const __m512d z3 = _mm512_loadu_pd(&S[200]);
        const __m512d z4 = _mm512_fmadd_pd(_ZW1_c, z1, _mm512_mul_pd(_ZW1_s, _mm512_permute_pd(z1, 0x55)));
        const __m512d z5 = _mm512_fmadd_pd(_ZW2_c, z2, _mm512_mul_pd(_ZW2_s, _mm512_permute_pd(z2, 0x55)));
        const __m512d z7 = _mm512_sub_pd(z0, z5);
        const __m512d z8 = _mm512_add_pd(z0, z5);
        const __m512d z6 = _mm512_fmadd_pd(_ZW3_c, z3, _mm512_mul_pd(_ZW3_s, _mm512_permute_pd(z3, 0x55)));
        const __m512d z9 = _mm512_sub_pd(z4, z6);
        const __m512d z10 = _mm512_add_pd(z4, z6);
        const __m512d z11 = _mm512_sub_pd(z8, z10);
        const __m512d z12 = _mm512_add_pd(z8, z10);
        const __m512d z14 = _mm512_fnmadd_pd(_ZW0_s, _mm512_permute_pd(z9, 0x55), z7);
        const __m512d z15 = _mm512_fmadd_pd(_ZW0_s, _mm512_permute_pd(z9, 0x55), z7);
        _mm256_storeu_pd(&zout[(size_t)1*OLs + k], _mm512_castpd512_pd256(_mm512_permutexvar_pd(_mm512_setr_epi64(0, 2, 4, 6, 1, 3, 5, 7), z12)));
        _mm256_storeu_pd(&zout[(size_t)9*OLs + k], _mm512_castpd512_pd256(_mm512_permutexvar_pd(_mm512_setr_epi64(0, 2, 4, 6, 1, 3, 5, 7), z15)));
        _mm256_storeu_pd(&zout[(size_t)17*OLs + k], _mm512_castpd512_pd256(_mm512_permutexvar_pd(_mm512_setr_epi64(0, 2, 4, 6, 1, 3, 5, 7), z11)));
        _mm256_storeu_pd(&zout[(size_t)25*OLs + k], _mm512_castpd512_pd256(_mm512_permutexvar_pd(_mm512_setr_epi64(0, 2, 4, 6, 1, 3, 5, 7), z14)));
        }
        { /* PASS 2.2: S[i*8+2] -> X[2 + 8*k2] */
        const __m512d z0 = _mm512_loadu_pd(&S[16]);
        const __m512d z1 = _mm512_loadu_pd(&S[80]);
        const __m512d z2 = _mm512_loadu_pd(&S[144]);
        const __m512d z3 = _mm512_loadu_pd(&S[208]);
        const __m512d z4 = _mm512_fmadd_pd(_ZW2_c, z1, _mm512_mul_pd(_ZW2_s, _mm512_permute_pd(z1, 0x55)));
        const __m512d z5 = _mm512_fmadd_pd(_ZW4_c, z2, _mm512_mul_pd(_ZW4_s, _mm512_permute_pd(z2, 0x55)));
        const __m512d z7 = _mm512_sub_pd(z0, z5);
        const __m512d z8 = _mm512_add_pd(z0, z5);
        const __m512d z6 = _mm512_fmadd_pd(_ZW5_c, z3, _mm512_mul_pd(_ZW5_s, _mm512_permute_pd(z3, 0x55)));
        const __m512d z9 = _mm512_sub_pd(z4, z6);
        const __m512d z10 = _mm512_add_pd(z4, z6);
        const __m512d z11 = _mm512_sub_pd(z8, z10);
        const __m512d z12 = _mm512_add_pd(z8, z10);
        const __m512d z14 = _mm512_fnmadd_pd(_ZW0_s, _mm512_permute_pd(z9, 0x55), z7);
        const __m512d z15 = _mm512_fmadd_pd(_ZW0_s, _mm512_permute_pd(z9, 0x55), z7);
        _mm256_storeu_pd(&zout[(size_t)2*OLs + k], _mm512_castpd512_pd256(_mm512_permutexvar_pd(_mm512_setr_epi64(0, 2, 4, 6, 1, 3, 5, 7), z12)));
        _mm256_storeu_pd(&zout[(size_t)10*OLs + k], _mm512_castpd512_pd256(_mm512_permutexvar_pd(_mm512_setr_epi64(0, 2, 4, 6, 1, 3, 5, 7), z15)));
        _mm256_storeu_pd(&zout[(size_t)18*OLs + k], _mm512_castpd512_pd256(_mm512_permutexvar_pd(_mm512_setr_epi64(0, 2, 4, 6, 1, 3, 5, 7), z11)));
        _mm256_storeu_pd(&zout[(size_t)26*OLs + k], _mm512_castpd512_pd256(_mm512_permutexvar_pd(_mm512_setr_epi64(0, 2, 4, 6, 1, 3, 5, 7), z14)));
        }
        { /* PASS 2.3: S[i*8+3] -> X[3 + 8*k2] */
        const __m512d z0 = _mm512_loadu_pd(&S[24]);
        const __m512d z1 = _mm512_loadu_pd(&S[88]);
        const __m512d z2 = _mm512_loadu_pd(&S[152]);
        const __m512d z3 = _mm512_loadu_pd(&S[216]);
        const __m512d z4 = _mm512_fmadd_pd(_ZW3_c, z1, _mm512_mul_pd(_ZW3_s, _mm512_permute_pd(z1, 0x55)));
        const __m512d z5 = _mm512_fmadd_pd(_ZW5_c, z2, _mm512_mul_pd(_ZW5_s, _mm512_permute_pd(z2, 0x55)));
        const __m512d z7 = _mm512_sub_pd(z0, z5);
        const __m512d z8 = _mm512_add_pd(z0, z5);
        const __m512d z6 = _mm512_fmadd_pd(_ZW6_c, z3, _mm512_mul_pd(_ZW6_s, _mm512_permute_pd(z3, 0x55)));
        const __m512d z9 = _mm512_sub_pd(z4, z6);
        const __m512d z10 = _mm512_add_pd(z4, z6);
        const __m512d z11 = _mm512_sub_pd(z8, z10);
        const __m512d z12 = _mm512_add_pd(z8, z10);
        const __m512d z14 = _mm512_fnmadd_pd(_ZW0_s, _mm512_permute_pd(z9, 0x55), z7);
        const __m512d z15 = _mm512_fmadd_pd(_ZW0_s, _mm512_permute_pd(z9, 0x55), z7);
        _mm256_storeu_pd(&zout[(size_t)3*OLs + k], _mm512_castpd512_pd256(_mm512_permutexvar_pd(_mm512_setr_epi64(0, 2, 4, 6, 1, 3, 5, 7), z12)));
        _mm256_storeu_pd(&zout[(size_t)11*OLs + k], _mm512_castpd512_pd256(_mm512_permutexvar_pd(_mm512_setr_epi64(0, 2, 4, 6, 1, 3, 5, 7), z15)));
        _mm256_storeu_pd(&zout[(size_t)19*OLs + k], _mm512_castpd512_pd256(_mm512_permutexvar_pd(_mm512_setr_epi64(0, 2, 4, 6, 1, 3, 5, 7), z11)));
        _mm256_storeu_pd(&zout[(size_t)27*OLs + k], _mm512_castpd512_pd256(_mm512_permutexvar_pd(_mm512_setr_epi64(0, 2, 4, 6, 1, 3, 5, 7), z14)));
        }
        { /* PASS 2.4: S[i*8+4] -> X[4 + 8*k2] */
        const __m512d z0 = _mm512_loadu_pd(&S[32]);
        const __m512d z1 = _mm512_loadu_pd(&S[96]);
        const __m512d z2 = _mm512_loadu_pd(&S[160]);
        const __m512d z3 = _mm512_loadu_pd(&S[224]);
        const __m512d z4 = _mm512_fmadd_pd(_ZW4_c, z1, _mm512_mul_pd(_ZW4_s, _mm512_permute_pd(z1, 0x55)));
        const __m512d z7 = _mm512_fnmadd_pd(_ZW0_s, _mm512_permute_pd(z2, 0x55), z0);
        const __m512d z8 = _mm512_fmadd_pd(_ZW0_s, _mm512_permute_pd(z2, 0x55), z0);
        const __m512d z6 = _mm512_fmadd_pd(_ZW7_c, z3, _mm512_mul_pd(_ZW7_s, _mm512_permute_pd(z3, 0x55)));
        const __m512d z9 = _mm512_sub_pd(z4, z6);
        const __m512d z10 = _mm512_add_pd(z4, z6);
        const __m512d z11 = _mm512_sub_pd(z8, z10);
        const __m512d z12 = _mm512_add_pd(z8, z10);
        const __m512d z14 = _mm512_fnmadd_pd(_ZW0_s, _mm512_permute_pd(z9, 0x55), z7);
        const __m512d z15 = _mm512_fmadd_pd(_ZW0_s, _mm512_permute_pd(z9, 0x55), z7);
        _mm256_storeu_pd(&zout[(size_t)4*OLs + k], _mm512_castpd512_pd256(_mm512_permutexvar_pd(_mm512_setr_epi64(0, 2, 4, 6, 1, 3, 5, 7), z12)));
        _mm256_storeu_pd(&zout[(size_t)12*OLs + k], _mm512_castpd512_pd256(_mm512_permutexvar_pd(_mm512_setr_epi64(0, 2, 4, 6, 1, 3, 5, 7), z15)));
        _mm256_storeu_pd(&zout[(size_t)20*OLs + k], _mm512_castpd512_pd256(_mm512_permutexvar_pd(_mm512_setr_epi64(0, 2, 4, 6, 1, 3, 5, 7), z11)));
        _mm256_storeu_pd(&zout[(size_t)28*OLs + k], _mm512_castpd512_pd256(_mm512_permutexvar_pd(_mm512_setr_epi64(0, 2, 4, 6, 1, 3, 5, 7), z14)));
        }
        { /* PASS 2.5: S[i*8+5] -> X[5 + 8*k2] */
        const __m512d z0 = _mm512_loadu_pd(&S[40]);
        const __m512d z1 = _mm512_loadu_pd(&S[104]);
        const __m512d z2 = _mm512_loadu_pd(&S[168]);
        const __m512d z3 = _mm512_loadu_pd(&S[232]);
        const __m512d z4 = _mm512_fmadd_pd(_ZW8_c, z1, _mm512_mul_pd(_ZW8_s, _mm512_permute_pd(z1, 0x55)));
        const __m512d z5 = _mm512_fmadd_pd(_ZW9_c, z2, _mm512_mul_pd(_ZW9_s, _mm512_permute_pd(z2, 0x55)));
        const __m512d z7 = _mm512_sub_pd(z0, z5);
        const __m512d z8 = _mm512_add_pd(z0, z5);
        const __m512d z6 = _mm512_fmadd_pd(_ZW10_c, z3, _mm512_mul_pd(_ZW10_s, _mm512_permute_pd(z3, 0x55)));
        const __m512d z9 = _mm512_sub_pd(z4, z6);
        const __m512d z10 = _mm512_add_pd(z4, z6);
        const __m512d z11 = _mm512_sub_pd(z8, z10);
        const __m512d z12 = _mm512_add_pd(z8, z10);
        const __m512d z14 = _mm512_fnmadd_pd(_ZW0_s, _mm512_permute_pd(z9, 0x55), z7);
        const __m512d z15 = _mm512_fmadd_pd(_ZW0_s, _mm512_permute_pd(z9, 0x55), z7);
        _mm256_storeu_pd(&zout[(size_t)5*OLs + k], _mm512_castpd512_pd256(_mm512_permutexvar_pd(_mm512_setr_epi64(0, 2, 4, 6, 1, 3, 5, 7), z12)));
        _mm256_storeu_pd(&zout[(size_t)13*OLs + k], _mm512_castpd512_pd256(_mm512_permutexvar_pd(_mm512_setr_epi64(0, 2, 4, 6, 1, 3, 5, 7), z15)));
        _mm256_storeu_pd(&zout[(size_t)21*OLs + k], _mm512_castpd512_pd256(_mm512_permutexvar_pd(_mm512_setr_epi64(0, 2, 4, 6, 1, 3, 5, 7), z11)));
        _mm256_storeu_pd(&zout[(size_t)29*OLs + k], _mm512_castpd512_pd256(_mm512_permutexvar_pd(_mm512_setr_epi64(0, 2, 4, 6, 1, 3, 5, 7), z14)));
        }
        { /* PASS 2.6: S[i*8+6] -> X[6 + 8*k2] */
        const __m512d z0 = _mm512_loadu_pd(&S[48]);
        const __m512d z1 = _mm512_loadu_pd(&S[112]);
        const __m512d z2 = _mm512_loadu_pd(&S[176]);
        const __m512d z3 = _mm512_loadu_pd(&S[240]);
        const __m512d z4 = _mm512_fmadd_pd(_ZW5_c, z1, _mm512_mul_pd(_ZW5_s, _mm512_permute_pd(z1, 0x55)));
        const __m512d z5 = _mm512_fmadd_pd(_ZW7_c, z2, _mm512_mul_pd(_ZW7_s, _mm512_permute_pd(z2, 0x55)));
        const __m512d z7 = _mm512_sub_pd(z0, z5);
        const __m512d z8 = _mm512_add_pd(z0, z5);
        const __m512d z6 = _mm512_fmadd_pd(_ZW11_c, z3, _mm512_mul_pd(_ZW11_s, _mm512_permute_pd(z3, 0x55)));
        const __m512d z9 = _mm512_sub_pd(z4, z6);
        const __m512d z10 = _mm512_add_pd(z4, z6);
        const __m512d z11 = _mm512_sub_pd(z8, z10);
        const __m512d z12 = _mm512_add_pd(z8, z10);
        const __m512d z14 = _mm512_fnmadd_pd(_ZW0_s, _mm512_permute_pd(z9, 0x55), z7);
        const __m512d z15 = _mm512_fmadd_pd(_ZW0_s, _mm512_permute_pd(z9, 0x55), z7);
        _mm256_storeu_pd(&zout[(size_t)6*OLs + k], _mm512_castpd512_pd256(_mm512_permutexvar_pd(_mm512_setr_epi64(0, 2, 4, 6, 1, 3, 5, 7), z12)));
        _mm256_storeu_pd(&zout[(size_t)14*OLs + k], _mm512_castpd512_pd256(_mm512_permutexvar_pd(_mm512_setr_epi64(0, 2, 4, 6, 1, 3, 5, 7), z15)));
        _mm256_storeu_pd(&zout[(size_t)22*OLs + k], _mm512_castpd512_pd256(_mm512_permutexvar_pd(_mm512_setr_epi64(0, 2, 4, 6, 1, 3, 5, 7), z11)));
        _mm256_storeu_pd(&zout[(size_t)30*OLs + k], _mm512_castpd512_pd256(_mm512_permutexvar_pd(_mm512_setr_epi64(0, 2, 4, 6, 1, 3, 5, 7), z14)));
        }
        { /* PASS 2.7: S[i*8+7] -> X[7 + 8*k2] */
        const __m512d z0 = _mm512_loadu_pd(&S[56]);
        const __m512d z1 = _mm512_loadu_pd(&S[120]);
        const __m512d z2 = _mm512_loadu_pd(&S[184]);
        const __m512d z3 = _mm512_loadu_pd(&S[248]);
        const __m512d z4 = _mm512_fmadd_pd(_ZW12_c, z1, _mm512_mul_pd(_ZW12_s, _mm512_permute_pd(z1, 0x55)));
        const __m512d z5 = _mm512_fmadd_pd(_ZW13_c, z2, _mm512_mul_pd(_ZW13_s, _mm512_permute_pd(z2, 0x55)));
        const __m512d z7 = _mm512_sub_pd(z0, z5);
        const __m512d z8 = _mm512_add_pd(z0, z5);
        const __m512d z6 = _mm512_fmadd_pd(_ZW14_c, z3, _mm512_mul_pd(_ZW14_s, _mm512_permute_pd(z3, 0x55)));
        const __m512d z9 = _mm512_sub_pd(z4, z6);
        const __m512d z10 = _mm512_add_pd(z4, z6);
        const __m512d z11 = _mm512_sub_pd(z8, z10);
        const __m512d z12 = _mm512_add_pd(z8, z10);
        const __m512d z14 = _mm512_fnmadd_pd(_ZW0_s, _mm512_permute_pd(z9, 0x55), z7);
        const __m512d z15 = _mm512_fmadd_pd(_ZW0_s, _mm512_permute_pd(z9, 0x55), z7);
        _mm256_storeu_pd(&zout[(size_t)7*OLs + k], _mm512_castpd512_pd256(_mm512_permutexvar_pd(_mm512_setr_epi64(0, 2, 4, 6, 1, 3, 5, 7), z12)));
        _mm256_storeu_pd(&zout[(size_t)15*OLs + k], _mm512_castpd512_pd256(_mm512_permutexvar_pd(_mm512_setr_epi64(0, 2, 4, 6, 1, 3, 5, 7), z15)));
        _mm256_storeu_pd(&zout[(size_t)23*OLs + k], _mm512_castpd512_pd256(_mm512_permutexvar_pd(_mm512_setr_epi64(0, 2, 4, 6, 1, 3, 5, 7), z11)));
        _mm256_storeu_pd(&zout[(size_t)31*OLs + k], _mm512_castpd512_pd256(_mm512_permutexvar_pd(_mm512_setr_epi64(0, 2, 4, 6, 1, 3, 5, 7), z14)));
        }
    }
    for (; k < count; ++k) {  /* the leftover columns: the blocked passes at VEX-128, one complex per iteration */
        { /* PASS 1.0: legs {a*4+0} -> S[0..7] */
        const __m128d z0 = _mm_loadu_pd(&zin[2*((size_t)0*Ls + k)]);
        const __m128d z1 = _mm_loadu_pd(&zin[2*((size_t)4*Ls + k)]);
        const __m128d z2 = _mm_loadu_pd(&zin[2*((size_t)8*Ls + k)]);
        const __m128d z3 = _mm_loadu_pd(&zin[2*((size_t)12*Ls + k)]);
        const __m128d z4 = _mm_loadu_pd(&zin[2*((size_t)16*Ls + k)]);
        const __m128d z5 = _mm_xor_pd(_mm_loadu_pd(&zin[2*((size_t)12*Ls + k)]), _mm_setr_pd(0.0, -0.0));
        const __m128d z6 = _mm_xor_pd(_mm_loadu_pd(&zin[2*((size_t)8*Ls + k)]), _mm_setr_pd(0.0, -0.0));
        const __m128d z7 = _mm_xor_pd(_mm_loadu_pd(&zin[2*((size_t)4*Ls + k)]), _mm_setr_pd(0.0, -0.0));
        const __m128d z8 = _mm_sub_pd(z0, z4);
        const __m128d z9 = _mm_add_pd(z0, z4);
        const __m128d z17 = _mm_sub_pd(z1, z5);
        const __m128d z18 = _mm_add_pd(z1, z5);
        const __m128d z10 = _mm_sub_pd(z2, z6);
        const __m128d z11 = _mm_add_pd(z2, z6);
        const __m128d z12 = _mm_sub_pd(z9, z11);
        const __m128d z13 = _mm_add_pd(z9, z11);
        const __m128d z15 = _mm_fnmadd_pd(_ZW15_s, _mm_permute_pd(z10, 0x1), z8);
        const __m128d z16 = _mm_fmadd_pd(_ZW15_s, _mm_permute_pd(z10, 0x1), z8);
        const __m128d z19 = _mm_sub_pd(z3, z7);
        const __m128d z20 = _mm_add_pd(z3, z7);
        const __m128d z24 = _mm_fnmadd_pd(_ZW15_s, _mm_permute_pd(z19, 0x1), z17);
        const __m128d z25 = _mm_fmadd_pd(_ZW15_s, _mm_permute_pd(z19, 0x1), z17);
        const __m128d z21 = _mm_sub_pd(z18, z20);
        const __m128d z35 = _mm_xor_pd(_mm_permute_pd(z24, 0x1), _M_RE_n);
        const __m128d z22 = _mm_add_pd(z18, z20);
        const __m128d z26 = _mm_sub_pd(z13, z22);
        const __m128d z27 = _mm_add_pd(z13, z22);
        const __m128d z33 = _mm_fnmadd_pd(_ZW15_s, _mm_permute_pd(z21, 0x1), z12);
        const __m128d z34 = _mm_fmadd_pd(_ZW15_s, _mm_permute_pd(z21, 0x1), z12);
        const __m128d z29 = _mm_fmadd_pd(_ZW15_s, _mm_permute_pd(z25, 0x1), z25);
        const __m128d z30 = _mm_fnmadd_pd(_mm_set1_pd(0.70710678118654757), z29, z16);
        const __m128d z31 = _mm_fmadd_pd(_mm_set1_pd(0.70710678118654757), z29, z16);
        const __m128d z36 = _mm_sub_pd(z35, z24);
        const __m128d z37 = _mm_fnmadd_pd(_mm_set1_pd(0.70710678118654757), z36, z15);
        const __m128d z38 = _mm_fmadd_pd(_mm_set1_pd(0.70710678118654757), z36, z15);
        _mm_storeu_pd(&S[0], z27);
        _mm_storeu_pd(&S[8], z31);
        _mm_storeu_pd(&S[16], z34);
        _mm_storeu_pd(&S[24], z38);
        _mm_storeu_pd(&S[32], z26);
        _mm_storeu_pd(&S[40], z30);
        _mm_storeu_pd(&S[48], z33);
        _mm_storeu_pd(&S[56], z37);
        }
        { /* PASS 1.1: legs {a*4+1} -> S[8..15] */
        const __m128d z0 = _mm_loadu_pd(&zin[2*((size_t)1*Ls + k)]);
        const __m128d z1 = _mm_loadu_pd(&zin[2*((size_t)5*Ls + k)]);
        const __m128d z2 = _mm_loadu_pd(&zin[2*((size_t)9*Ls + k)]);
        const __m128d z3 = _mm_loadu_pd(&zin[2*((size_t)13*Ls + k)]);
        const __m128d z4 = _mm_xor_pd(_mm_loadu_pd(&zin[2*((size_t)15*Ls + k)]), _mm_setr_pd(0.0, -0.0));
        const __m128d z5 = _mm_xor_pd(_mm_loadu_pd(&zin[2*((size_t)11*Ls + k)]), _mm_setr_pd(0.0, -0.0));
        const __m128d z6 = _mm_xor_pd(_mm_loadu_pd(&zin[2*((size_t)7*Ls + k)]), _mm_setr_pd(0.0, -0.0));
        const __m128d z7 = _mm_xor_pd(_mm_loadu_pd(&zin[2*((size_t)3*Ls + k)]), _mm_setr_pd(0.0, -0.0));
        const __m128d z8 = _mm_sub_pd(z0, z4);
        const __m128d z9 = _mm_add_pd(z0, z4);
        const __m128d z17 = _mm_sub_pd(z1, z5);
        const __m128d z18 = _mm_add_pd(z1, z5);
        const __m128d z10 = _mm_sub_pd(z2, z6);
        const __m128d z11 = _mm_add_pd(z2, z6);
        const __m128d z12 = _mm_sub_pd(z9, z11);
        const __m128d z13 = _mm_add_pd(z9, z11);
        const __m128d z15 = _mm_fnmadd_pd(_ZW15_s, _mm_permute_pd(z10, 0x1), z8);
        const __m128d z16 = _mm_fmadd_pd(_ZW15_s, _mm_permute_pd(z10, 0x1), z8);
        const __m128d z19 = _mm_sub_pd(z3, z7);
        const __m128d z20 = _mm_add_pd(z3, z7);
        const __m128d z24 = _mm_fnmadd_pd(_ZW15_s, _mm_permute_pd(z19, 0x1), z17);
        const __m128d z25 = _mm_fmadd_pd(_ZW15_s, _mm_permute_pd(z19, 0x1), z17);
        const __m128d z21 = _mm_sub_pd(z18, z20);
        const __m128d z35 = _mm_xor_pd(_mm_permute_pd(z24, 0x1), _M_RE_n);
        const __m128d z22 = _mm_add_pd(z18, z20);
        const __m128d z26 = _mm_sub_pd(z13, z22);
        const __m128d z27 = _mm_add_pd(z13, z22);
        const __m128d z33 = _mm_fnmadd_pd(_ZW15_s, _mm_permute_pd(z21, 0x1), z12);
        const __m128d z34 = _mm_fmadd_pd(_ZW15_s, _mm_permute_pd(z21, 0x1), z12);
        const __m128d z29 = _mm_fmadd_pd(_ZW15_s, _mm_permute_pd(z25, 0x1), z25);
        const __m128d z30 = _mm_fnmadd_pd(_mm_set1_pd(0.70710678118654757), z29, z16);
        const __m128d z31 = _mm_fmadd_pd(_mm_set1_pd(0.70710678118654757), z29, z16);
        const __m128d z36 = _mm_sub_pd(z35, z24);
        const __m128d z37 = _mm_fnmadd_pd(_mm_set1_pd(0.70710678118654757), z36, z15);
        const __m128d z38 = _mm_fmadd_pd(_mm_set1_pd(0.70710678118654757), z36, z15);
        _mm_storeu_pd(&S[64], z27);
        _mm_storeu_pd(&S[72], z31);
        _mm_storeu_pd(&S[80], z34);
        _mm_storeu_pd(&S[88], z38);
        _mm_storeu_pd(&S[96], z26);
        _mm_storeu_pd(&S[104], z30);
        _mm_storeu_pd(&S[112], z33);
        _mm_storeu_pd(&S[120], z37);
        }
        { /* PASS 1.2: legs {a*4+2} -> S[16..23] */
        const __m128d z0 = _mm_loadu_pd(&zin[2*((size_t)2*Ls + k)]);
        const __m128d z1 = _mm_loadu_pd(&zin[2*((size_t)6*Ls + k)]);
        const __m128d z2 = _mm_loadu_pd(&zin[2*((size_t)10*Ls + k)]);
        const __m128d z3 = _mm_loadu_pd(&zin[2*((size_t)14*Ls + k)]);
        const __m128d z4 = _mm_xor_pd(_mm_loadu_pd(&zin[2*((size_t)14*Ls + k)]), _mm_setr_pd(0.0, -0.0));
        const __m128d z5 = _mm_xor_pd(_mm_loadu_pd(&zin[2*((size_t)10*Ls + k)]), _mm_setr_pd(0.0, -0.0));
        const __m128d z6 = _mm_xor_pd(_mm_loadu_pd(&zin[2*((size_t)6*Ls + k)]), _mm_setr_pd(0.0, -0.0));
        const __m128d z7 = _mm_xor_pd(_mm_loadu_pd(&zin[2*((size_t)2*Ls + k)]), _mm_setr_pd(0.0, -0.0));
        const __m128d z8 = _mm_sub_pd(z0, z4);
        const __m128d z9 = _mm_add_pd(z0, z4);
        const __m128d z17 = _mm_sub_pd(z1, z5);
        const __m128d z18 = _mm_add_pd(z1, z5);
        const __m128d z10 = _mm_sub_pd(z2, z6);
        const __m128d z11 = _mm_add_pd(z2, z6);
        const __m128d z12 = _mm_sub_pd(z9, z11);
        const __m128d z13 = _mm_add_pd(z9, z11);
        const __m128d z15 = _mm_fnmadd_pd(_ZW15_s, _mm_permute_pd(z10, 0x1), z8);
        const __m128d z16 = _mm_fmadd_pd(_ZW15_s, _mm_permute_pd(z10, 0x1), z8);
        const __m128d z19 = _mm_sub_pd(z3, z7);
        const __m128d z20 = _mm_add_pd(z3, z7);
        const __m128d z24 = _mm_fnmadd_pd(_ZW15_s, _mm_permute_pd(z19, 0x1), z17);
        const __m128d z25 = _mm_fmadd_pd(_ZW15_s, _mm_permute_pd(z19, 0x1), z17);
        const __m128d z21 = _mm_sub_pd(z18, z20);
        const __m128d z35 = _mm_xor_pd(_mm_permute_pd(z24, 0x1), _M_RE_n);
        const __m128d z22 = _mm_add_pd(z18, z20);
        const __m128d z26 = _mm_sub_pd(z13, z22);
        const __m128d z27 = _mm_add_pd(z13, z22);
        const __m128d z33 = _mm_fnmadd_pd(_ZW15_s, _mm_permute_pd(z21, 0x1), z12);
        const __m128d z34 = _mm_fmadd_pd(_ZW15_s, _mm_permute_pd(z21, 0x1), z12);
        const __m128d z29 = _mm_fmadd_pd(_ZW15_s, _mm_permute_pd(z25, 0x1), z25);
        const __m128d z30 = _mm_fnmadd_pd(_mm_set1_pd(0.70710678118654757), z29, z16);
        const __m128d z31 = _mm_fmadd_pd(_mm_set1_pd(0.70710678118654757), z29, z16);
        const __m128d z36 = _mm_sub_pd(z35, z24);
        const __m128d z37 = _mm_fnmadd_pd(_mm_set1_pd(0.70710678118654757), z36, z15);
        const __m128d z38 = _mm_fmadd_pd(_mm_set1_pd(0.70710678118654757), z36, z15);
        _mm_storeu_pd(&S[128], z27);
        _mm_storeu_pd(&S[136], z31);
        _mm_storeu_pd(&S[144], z34);
        _mm_storeu_pd(&S[152], z38);
        _mm_storeu_pd(&S[160], z26);
        _mm_storeu_pd(&S[168], z30);
        _mm_storeu_pd(&S[176], z33);
        _mm_storeu_pd(&S[184], z37);
        }
        { /* PASS 1.3: legs {a*4+3} -> S[24..31] */
        const __m128d z0 = _mm_loadu_pd(&zin[2*((size_t)3*Ls + k)]);
        const __m128d z1 = _mm_loadu_pd(&zin[2*((size_t)7*Ls + k)]);
        const __m128d z2 = _mm_loadu_pd(&zin[2*((size_t)11*Ls + k)]);
        const __m128d z3 = _mm_loadu_pd(&zin[2*((size_t)15*Ls + k)]);
        const __m128d z4 = _mm_xor_pd(_mm_loadu_pd(&zin[2*((size_t)13*Ls + k)]), _mm_setr_pd(0.0, -0.0));
        const __m128d z5 = _mm_xor_pd(_mm_loadu_pd(&zin[2*((size_t)9*Ls + k)]), _mm_setr_pd(0.0, -0.0));
        const __m128d z6 = _mm_xor_pd(_mm_loadu_pd(&zin[2*((size_t)5*Ls + k)]), _mm_setr_pd(0.0, -0.0));
        const __m128d z7 = _mm_xor_pd(_mm_loadu_pd(&zin[2*((size_t)1*Ls + k)]), _mm_setr_pd(0.0, -0.0));
        const __m128d z8 = _mm_sub_pd(z0, z4);
        const __m128d z9 = _mm_add_pd(z0, z4);
        const __m128d z17 = _mm_sub_pd(z1, z5);
        const __m128d z18 = _mm_add_pd(z1, z5);
        const __m128d z10 = _mm_sub_pd(z2, z6);
        const __m128d z11 = _mm_add_pd(z2, z6);
        const __m128d z12 = _mm_sub_pd(z9, z11);
        const __m128d z13 = _mm_add_pd(z9, z11);
        const __m128d z15 = _mm_fnmadd_pd(_ZW15_s, _mm_permute_pd(z10, 0x1), z8);
        const __m128d z16 = _mm_fmadd_pd(_ZW15_s, _mm_permute_pd(z10, 0x1), z8);
        const __m128d z19 = _mm_sub_pd(z3, z7);
        const __m128d z20 = _mm_add_pd(z3, z7);
        const __m128d z24 = _mm_fnmadd_pd(_ZW15_s, _mm_permute_pd(z19, 0x1), z17);
        const __m128d z25 = _mm_fmadd_pd(_ZW15_s, _mm_permute_pd(z19, 0x1), z17);
        const __m128d z21 = _mm_sub_pd(z18, z20);
        const __m128d z35 = _mm_xor_pd(_mm_permute_pd(z24, 0x1), _M_RE_n);
        const __m128d z22 = _mm_add_pd(z18, z20);
        const __m128d z26 = _mm_sub_pd(z13, z22);
        const __m128d z27 = _mm_add_pd(z13, z22);
        const __m128d z33 = _mm_fnmadd_pd(_ZW15_s, _mm_permute_pd(z21, 0x1), z12);
        const __m128d z34 = _mm_fmadd_pd(_ZW15_s, _mm_permute_pd(z21, 0x1), z12);
        const __m128d z29 = _mm_fmadd_pd(_ZW15_s, _mm_permute_pd(z25, 0x1), z25);
        const __m128d z30 = _mm_fnmadd_pd(_mm_set1_pd(0.70710678118654757), z29, z16);
        const __m128d z31 = _mm_fmadd_pd(_mm_set1_pd(0.70710678118654757), z29, z16);
        const __m128d z36 = _mm_sub_pd(z35, z24);
        const __m128d z37 = _mm_fnmadd_pd(_mm_set1_pd(0.70710678118654757), z36, z15);
        const __m128d z38 = _mm_fmadd_pd(_mm_set1_pd(0.70710678118654757), z36, z15);
        _mm_storeu_pd(&S[192], z27);
        _mm_storeu_pd(&S[200], z31);
        _mm_storeu_pd(&S[208], z34);
        _mm_storeu_pd(&S[216], z38);
        _mm_storeu_pd(&S[224], z26);
        _mm_storeu_pd(&S[232], z30);
        _mm_storeu_pd(&S[240], z33);
        _mm_storeu_pd(&S[248], z37);
        }
        { /* PASS 2.0: S[i*8+0] -> X[0 + 8*k2] */
        const __m128d z0 = _mm_loadu_pd(&S[0]);
        const __m128d z1 = _mm_loadu_pd(&S[64]);
        const __m128d z2 = _mm_loadu_pd(&S[128]);
        const __m128d z3 = _mm_loadu_pd(&S[192]);
        const __m128d z4 = _mm_sub_pd(z0, z2);
        const __m128d z5 = _mm_add_pd(z0, z2);
        const __m128d z6 = _mm_sub_pd(z1, z3);
        const __m128d z7 = _mm_add_pd(z1, z3);
        const __m128d z8 = _mm_sub_pd(z5, z7);
        const __m128d z9 = _mm_add_pd(z5, z7);
        const __m128d z11 = _mm_fnmadd_pd(_ZW15_s, _mm_permute_pd(z6, 0x1), z4);
        const __m128d z12 = _mm_fmadd_pd(_ZW15_s, _mm_permute_pd(z6, 0x1), z4);
        _mm_store_sd(&zout[(size_t)0*OLs + k], z9);
        _mm_store_sd(&zout[(size_t)8*OLs + k], z12);
        _mm_store_sd(&zout[(size_t)16*OLs + k], z8);
        _mm_store_sd(&zout[(size_t)24*OLs + k], z11);
        }
        { /* PASS 2.1: S[i*8+1] -> X[1 + 8*k2] */
        const __m128d z0 = _mm_loadu_pd(&S[8]);
        const __m128d z1 = _mm_loadu_pd(&S[72]);
        const __m128d z2 = _mm_loadu_pd(&S[136]);
        const __m128d z3 = _mm_loadu_pd(&S[200]);
        const __m128d z4 = _mm_fmadd_pd(_ZW16_c, z1, _mm_mul_pd(_ZW16_s, _mm_permute_pd(z1, 0x1)));
        const __m128d z5 = _mm_fmadd_pd(_ZW17_c, z2, _mm_mul_pd(_ZW17_s, _mm_permute_pd(z2, 0x1)));
        const __m128d z7 = _mm_sub_pd(z0, z5);
        const __m128d z8 = _mm_add_pd(z0, z5);
        const __m128d z6 = _mm_fmadd_pd(_ZW18_c, z3, _mm_mul_pd(_ZW18_s, _mm_permute_pd(z3, 0x1)));
        const __m128d z9 = _mm_sub_pd(z4, z6);
        const __m128d z10 = _mm_add_pd(z4, z6);
        const __m128d z11 = _mm_sub_pd(z8, z10);
        const __m128d z12 = _mm_add_pd(z8, z10);
        const __m128d z14 = _mm_fnmadd_pd(_ZW15_s, _mm_permute_pd(z9, 0x1), z7);
        const __m128d z15 = _mm_fmadd_pd(_ZW15_s, _mm_permute_pd(z9, 0x1), z7);
        _mm_store_sd(&zout[(size_t)1*OLs + k], z12);
        _mm_store_sd(&zout[(size_t)9*OLs + k], z15);
        _mm_store_sd(&zout[(size_t)17*OLs + k], z11);
        _mm_store_sd(&zout[(size_t)25*OLs + k], z14);
        }
        { /* PASS 2.2: S[i*8+2] -> X[2 + 8*k2] */
        const __m128d z0 = _mm_loadu_pd(&S[16]);
        const __m128d z1 = _mm_loadu_pd(&S[80]);
        const __m128d z2 = _mm_loadu_pd(&S[144]);
        const __m128d z3 = _mm_loadu_pd(&S[208]);
        const __m128d z4 = _mm_fmadd_pd(_ZW17_c, z1, _mm_mul_pd(_ZW17_s, _mm_permute_pd(z1, 0x1)));
        const __m128d z5 = _mm_fmadd_pd(_ZW19_c, z2, _mm_mul_pd(_ZW19_s, _mm_permute_pd(z2, 0x1)));
        const __m128d z7 = _mm_sub_pd(z0, z5);
        const __m128d z8 = _mm_add_pd(z0, z5);
        const __m128d z6 = _mm_fmadd_pd(_ZW20_c, z3, _mm_mul_pd(_ZW20_s, _mm_permute_pd(z3, 0x1)));
        const __m128d z9 = _mm_sub_pd(z4, z6);
        const __m128d z10 = _mm_add_pd(z4, z6);
        const __m128d z11 = _mm_sub_pd(z8, z10);
        const __m128d z12 = _mm_add_pd(z8, z10);
        const __m128d z14 = _mm_fnmadd_pd(_ZW15_s, _mm_permute_pd(z9, 0x1), z7);
        const __m128d z15 = _mm_fmadd_pd(_ZW15_s, _mm_permute_pd(z9, 0x1), z7);
        _mm_store_sd(&zout[(size_t)2*OLs + k], z12);
        _mm_store_sd(&zout[(size_t)10*OLs + k], z15);
        _mm_store_sd(&zout[(size_t)18*OLs + k], z11);
        _mm_store_sd(&zout[(size_t)26*OLs + k], z14);
        }
        { /* PASS 2.3: S[i*8+3] -> X[3 + 8*k2] */
        const __m128d z0 = _mm_loadu_pd(&S[24]);
        const __m128d z1 = _mm_loadu_pd(&S[88]);
        const __m128d z2 = _mm_loadu_pd(&S[152]);
        const __m128d z3 = _mm_loadu_pd(&S[216]);
        const __m128d z4 = _mm_fmadd_pd(_ZW18_c, z1, _mm_mul_pd(_ZW18_s, _mm_permute_pd(z1, 0x1)));
        const __m128d z5 = _mm_fmadd_pd(_ZW20_c, z2, _mm_mul_pd(_ZW20_s, _mm_permute_pd(z2, 0x1)));
        const __m128d z7 = _mm_sub_pd(z0, z5);
        const __m128d z8 = _mm_add_pd(z0, z5);
        const __m128d z6 = _mm_fmadd_pd(_ZW21_c, z3, _mm_mul_pd(_ZW21_s, _mm_permute_pd(z3, 0x1)));
        const __m128d z9 = _mm_sub_pd(z4, z6);
        const __m128d z10 = _mm_add_pd(z4, z6);
        const __m128d z11 = _mm_sub_pd(z8, z10);
        const __m128d z12 = _mm_add_pd(z8, z10);
        const __m128d z14 = _mm_fnmadd_pd(_ZW15_s, _mm_permute_pd(z9, 0x1), z7);
        const __m128d z15 = _mm_fmadd_pd(_ZW15_s, _mm_permute_pd(z9, 0x1), z7);
        _mm_store_sd(&zout[(size_t)3*OLs + k], z12);
        _mm_store_sd(&zout[(size_t)11*OLs + k], z15);
        _mm_store_sd(&zout[(size_t)19*OLs + k], z11);
        _mm_store_sd(&zout[(size_t)27*OLs + k], z14);
        }
        { /* PASS 2.4: S[i*8+4] -> X[4 + 8*k2] */
        const __m128d z0 = _mm_loadu_pd(&S[32]);
        const __m128d z1 = _mm_loadu_pd(&S[96]);
        const __m128d z2 = _mm_loadu_pd(&S[160]);
        const __m128d z3 = _mm_loadu_pd(&S[224]);
        const __m128d z4 = _mm_fmadd_pd(_ZW19_c, z1, _mm_mul_pd(_ZW19_s, _mm_permute_pd(z1, 0x1)));
        const __m128d z7 = _mm_fnmadd_pd(_ZW15_s, _mm_permute_pd(z2, 0x1), z0);
        const __m128d z8 = _mm_fmadd_pd(_ZW15_s, _mm_permute_pd(z2, 0x1), z0);
        const __m128d z6 = _mm_fmadd_pd(_ZW22_c, z3, _mm_mul_pd(_ZW22_s, _mm_permute_pd(z3, 0x1)));
        const __m128d z9 = _mm_sub_pd(z4, z6);
        const __m128d z10 = _mm_add_pd(z4, z6);
        const __m128d z11 = _mm_sub_pd(z8, z10);
        const __m128d z12 = _mm_add_pd(z8, z10);
        const __m128d z14 = _mm_fnmadd_pd(_ZW15_s, _mm_permute_pd(z9, 0x1), z7);
        const __m128d z15 = _mm_fmadd_pd(_ZW15_s, _mm_permute_pd(z9, 0x1), z7);
        _mm_store_sd(&zout[(size_t)4*OLs + k], z12);
        _mm_store_sd(&zout[(size_t)12*OLs + k], z15);
        _mm_store_sd(&zout[(size_t)20*OLs + k], z11);
        _mm_store_sd(&zout[(size_t)28*OLs + k], z14);
        }
        { /* PASS 2.5: S[i*8+5] -> X[5 + 8*k2] */
        const __m128d z0 = _mm_loadu_pd(&S[40]);
        const __m128d z1 = _mm_loadu_pd(&S[104]);
        const __m128d z2 = _mm_loadu_pd(&S[168]);
        const __m128d z3 = _mm_loadu_pd(&S[232]);
        const __m128d z4 = _mm_fmadd_pd(_ZW23_c, z1, _mm_mul_pd(_ZW23_s, _mm_permute_pd(z1, 0x1)));
        const __m128d z5 = _mm_fmadd_pd(_ZW24_c, z2, _mm_mul_pd(_ZW24_s, _mm_permute_pd(z2, 0x1)));
        const __m128d z7 = _mm_sub_pd(z0, z5);
        const __m128d z8 = _mm_add_pd(z0, z5);
        const __m128d z6 = _mm_fmadd_pd(_ZW25_c, z3, _mm_mul_pd(_ZW25_s, _mm_permute_pd(z3, 0x1)));
        const __m128d z9 = _mm_sub_pd(z4, z6);
        const __m128d z10 = _mm_add_pd(z4, z6);
        const __m128d z11 = _mm_sub_pd(z8, z10);
        const __m128d z12 = _mm_add_pd(z8, z10);
        const __m128d z14 = _mm_fnmadd_pd(_ZW15_s, _mm_permute_pd(z9, 0x1), z7);
        const __m128d z15 = _mm_fmadd_pd(_ZW15_s, _mm_permute_pd(z9, 0x1), z7);
        _mm_store_sd(&zout[(size_t)5*OLs + k], z12);
        _mm_store_sd(&zout[(size_t)13*OLs + k], z15);
        _mm_store_sd(&zout[(size_t)21*OLs + k], z11);
        _mm_store_sd(&zout[(size_t)29*OLs + k], z14);
        }
        { /* PASS 2.6: S[i*8+6] -> X[6 + 8*k2] */
        const __m128d z0 = _mm_loadu_pd(&S[48]);
        const __m128d z1 = _mm_loadu_pd(&S[112]);
        const __m128d z2 = _mm_loadu_pd(&S[176]);
        const __m128d z3 = _mm_loadu_pd(&S[240]);
        const __m128d z4 = _mm_fmadd_pd(_ZW20_c, z1, _mm_mul_pd(_ZW20_s, _mm_permute_pd(z1, 0x1)));
        const __m128d z5 = _mm_fmadd_pd(_ZW22_c, z2, _mm_mul_pd(_ZW22_s, _mm_permute_pd(z2, 0x1)));
        const __m128d z7 = _mm_sub_pd(z0, z5);
        const __m128d z8 = _mm_add_pd(z0, z5);
        const __m128d z6 = _mm_fmadd_pd(_ZW26_c, z3, _mm_mul_pd(_ZW26_s, _mm_permute_pd(z3, 0x1)));
        const __m128d z9 = _mm_sub_pd(z4, z6);
        const __m128d z10 = _mm_add_pd(z4, z6);
        const __m128d z11 = _mm_sub_pd(z8, z10);
        const __m128d z12 = _mm_add_pd(z8, z10);
        const __m128d z14 = _mm_fnmadd_pd(_ZW15_s, _mm_permute_pd(z9, 0x1), z7);
        const __m128d z15 = _mm_fmadd_pd(_ZW15_s, _mm_permute_pd(z9, 0x1), z7);
        _mm_store_sd(&zout[(size_t)6*OLs + k], z12);
        _mm_store_sd(&zout[(size_t)14*OLs + k], z15);
        _mm_store_sd(&zout[(size_t)22*OLs + k], z11);
        _mm_store_sd(&zout[(size_t)30*OLs + k], z14);
        }
        { /* PASS 2.7: S[i*8+7] -> X[7 + 8*k2] */
        const __m128d z0 = _mm_loadu_pd(&S[56]);
        const __m128d z1 = _mm_loadu_pd(&S[120]);
        const __m128d z2 = _mm_loadu_pd(&S[184]);
        const __m128d z3 = _mm_loadu_pd(&S[248]);
        const __m128d z4 = _mm_fmadd_pd(_ZW27_c, z1, _mm_mul_pd(_ZW27_s, _mm_permute_pd(z1, 0x1)));
        const __m128d z5 = _mm_fmadd_pd(_ZW28_c, z2, _mm_mul_pd(_ZW28_s, _mm_permute_pd(z2, 0x1)));
        const __m128d z7 = _mm_sub_pd(z0, z5);
        const __m128d z8 = _mm_add_pd(z0, z5);
        const __m128d z6 = _mm_fmadd_pd(_ZW29_c, z3, _mm_mul_pd(_ZW29_s, _mm_permute_pd(z3, 0x1)));
        const __m128d z9 = _mm_sub_pd(z4, z6);
        const __m128d z10 = _mm_add_pd(z4, z6);
        const __m128d z11 = _mm_sub_pd(z8, z10);
        const __m128d z12 = _mm_add_pd(z8, z10);
        const __m128d z14 = _mm_fnmadd_pd(_ZW15_s, _mm_permute_pd(z9, 0x1), z7);
        const __m128d z15 = _mm_fmadd_pd(_ZW15_s, _mm_permute_pd(z9, 0x1), z7);
        _mm_store_sd(&zout[(size_t)7*OLs + k], z12);
        _mm_store_sd(&zout[(size_t)15*OLs + k], z15);
        _mm_store_sd(&zout[(size_t)23*OLs + k], z11);
        _mm_store_sd(&zout[(size_t)31*OLs + k], z14);
        }
    }
}
