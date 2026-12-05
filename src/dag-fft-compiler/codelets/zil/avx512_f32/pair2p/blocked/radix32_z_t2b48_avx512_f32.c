/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix32_z_t2b48_fwd_avx512_f32 - a 32-point forward DFT with twiddles.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   For each of `count` columns k: leg l, for l = 1..31, is multiplied by its twiddle, and then
 *   the forward DFT of the 32 legs zin[2*(l*Ls + k)] is taken. Output p of column k goes to
 *   zout[2*(p*OLs + k)]. zout may be zin: an iteration loads all its inputs before it stores.
 *   tw_re is a stream of twiddle records, one set for each group of 8 columns: for each leg 1..31
 *   one record of 32 values, the cosines of the columns, each twice, and then their sines with
 *   alternating sign, [c c ..][-s +s ..]. A set is 992 values, and the kernel reads the set of
 *   its group of columns. A twiddle costs one fused multiply-add and one swap of the real and the
 *   imaginary parts. tw_im is not used.
 *   Any count of at least 1. The main loop takes 8 columns for each iteration; what it leaves: 1
 *   to 7 columns in one masked 512-bit pass.
 *   Blocked, 4 x 8: the kernel takes its transform in two passes inside itself. Pass 1 runs 4
 *   transforms of 8 points, each on the legs of one residue modulo 4, and parks their results in
 *   the array S[] on its stack; pass 2 runs the 8 transforms of 4 points across them, and stores.
 *   A pass holds at most 8 values, where a body of one pass holds 32 and the compiler moves the
 *   excess to and from the stack.
 *   --cil-port 50: 108 of the 215 plain additions and subtractions of the data are written as
 *   fused multiply-adds by 1, fmadd(b, 1, a), which gives the same bits and runs on the
 *   multiplier ports.
 *
 * Figures, one iteration of the main loop: 8 columns
 *   register width         512 bits (zmm): 16 floats in a register, 32 registers
 *   arithmetic             274: 53 add/sub, 51 mul, 166 fused multiply-add, 4 sign flips
 *   shuffles               101
 *   loads / stores         126 / 64
 *   values alive at once   10 at most, in the order written
 *   stack, GCC 16.2 -O3    51 stores, 66 reads (whole function, widest registers, S[] included)
 *
 * Made by
 *   gen_radix.exe 32 --cil-t2 --cil-blocked --cil-split 4.8 --cil-form-tag --cil-port 50 --isa avx512_f32 --uarch sapphire_rapids_avx512 --emit-c
 */
#include <immintrin.h>
#include <stddef.h>

static const __m512 _M_IM = { 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f };  /* negate im lanes: x*(-i) */
static const __m512 _ZW0_c = { 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f };
static const __m512 _ZW0_s = { -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f };
static const __m512 _ZW1_c = { 0.980785251f, 0.980785251f, 0.980785251f, 0.980785251f, 0.980785251f, 0.980785251f, 0.980785251f, 0.980785251f, 0.980785251f, 0.980785251f, 0.980785251f, 0.980785251f, 0.980785251f, 0.980785251f, 0.980785251f, 0.980785251f };
static const __m512 _ZW1_s = { 0.195090324f, -0.195090324f, 0.195090324f, -0.195090324f, 0.195090324f, -0.195090324f, 0.195090324f, -0.195090324f, 0.195090324f, -0.195090324f, 0.195090324f, -0.195090324f, 0.195090324f, -0.195090324f, 0.195090324f, -0.195090324f };
static const __m512 _ZW10_c = { -0.980785251f, -0.980785251f, -0.980785251f, -0.980785251f, -0.980785251f, -0.980785251f, -0.980785251f, -0.980785251f, -0.980785251f, -0.980785251f, -0.980785251f, -0.980785251f, -0.980785251f, -0.980785251f, -0.980785251f, -0.980785251f };
static const __m512 _ZW10_s = { 0.195090324f, -0.195090324f, 0.195090324f, -0.195090324f, 0.195090324f, -0.195090324f, 0.195090324f, -0.195090324f, 0.195090324f, -0.195090324f, 0.195090324f, -0.195090324f, 0.195090324f, -0.195090324f, 0.195090324f, -0.195090324f };
static const __m512 _ZW11_c = { -0.923879504f, -0.923879504f, -0.923879504f, -0.923879504f, -0.923879504f, -0.923879504f, -0.923879504f, -0.923879504f, -0.923879504f, -0.923879504f, -0.923879504f, -0.923879504f, -0.923879504f, -0.923879504f, -0.923879504f, -0.923879504f };
static const __m512 _ZW11_s = { -0.382683426f, 0.382683426f, -0.382683426f, 0.382683426f, -0.382683426f, 0.382683426f, -0.382683426f, 0.382683426f, -0.382683426f, 0.382683426f, -0.382683426f, 0.382683426f, -0.382683426f, 0.382683426f, -0.382683426f, 0.382683426f };
static const __m512 _ZW12_c = { 0.195090324f, 0.195090324f, 0.195090324f, 0.195090324f, 0.195090324f, 0.195090324f, 0.195090324f, 0.195090324f, 0.195090324f, 0.195090324f, 0.195090324f, 0.195090324f, 0.195090324f, 0.195090324f, 0.195090324f, 0.195090324f };
static const __m512 _ZW12_s = { 0.980785251f, -0.980785251f, 0.980785251f, -0.980785251f, 0.980785251f, -0.980785251f, 0.980785251f, -0.980785251f, 0.980785251f, -0.980785251f, 0.980785251f, -0.980785251f, 0.980785251f, -0.980785251f, 0.980785251f, -0.980785251f };
static const __m512 _ZW13_c = { -0.923879504f, -0.923879504f, -0.923879504f, -0.923879504f, -0.923879504f, -0.923879504f, -0.923879504f, -0.923879504f, -0.923879504f, -0.923879504f, -0.923879504f, -0.923879504f, -0.923879504f, -0.923879504f, -0.923879504f, -0.923879504f };
static const __m512 _ZW13_s = { 0.382683426f, -0.382683426f, 0.382683426f, -0.382683426f, 0.382683426f, -0.382683426f, 0.382683426f, -0.382683426f, 0.382683426f, -0.382683426f, 0.382683426f, -0.382683426f, 0.382683426f, -0.382683426f, 0.382683426f, -0.382683426f };
static const __m512 _ZW14_c = { -0.555570245f, -0.555570245f, -0.555570245f, -0.555570245f, -0.555570245f, -0.555570245f, -0.555570245f, -0.555570245f, -0.555570245f, -0.555570245f, -0.555570245f, -0.555570245f, -0.555570245f, -0.555570245f, -0.555570245f, -0.555570245f };
static const __m512 _ZW14_s = { -0.831469595f, 0.831469595f, -0.831469595f, 0.831469595f, -0.831469595f, 0.831469595f, -0.831469595f, 0.831469595f, -0.831469595f, 0.831469595f, -0.831469595f, 0.831469595f, -0.831469595f, 0.831469595f, -0.831469595f, 0.831469595f };
static const __m512 _ZW15_c = { -0.555570245f, -0.555570245f, -0.555570245f, -0.555570245f, -0.555570245f, -0.555570245f, -0.555570245f, -0.555570245f, -0.555570245f, -0.555570245f, -0.555570245f, -0.555570245f, -0.555570245f, -0.555570245f, -0.555570245f, -0.555570245f };
static const __m512 _ZW15_s = { 0.831469595f, -0.831469595f, 0.831469595f, -0.831469595f, 0.831469595f, -0.831469595f, 0.831469595f, -0.831469595f, 0.831469595f, -0.831469595f, 0.831469595f, -0.831469595f, 0.831469595f, -0.831469595f, 0.831469595f, -0.831469595f };
static const __m512 _ZW16_c = { -0.831469595f, -0.831469595f, -0.831469595f, -0.831469595f, -0.831469595f, -0.831469595f, -0.831469595f, -0.831469595f, -0.831469595f, -0.831469595f, -0.831469595f, -0.831469595f, -0.831469595f, -0.831469595f, -0.831469595f, -0.831469595f };
static const __m512 _ZW16_s = { 0.555570245f, -0.555570245f, 0.555570245f, -0.555570245f, 0.555570245f, -0.555570245f, 0.555570245f, -0.555570245f, 0.555570245f, -0.555570245f, 0.555570245f, -0.555570245f, 0.555570245f, -0.555570245f, 0.555570245f, -0.555570245f };
static const __m512 _ZW2_c = { 0.923879504f, 0.923879504f, 0.923879504f, 0.923879504f, 0.923879504f, 0.923879504f, 0.923879504f, 0.923879504f, 0.923879504f, 0.923879504f, 0.923879504f, 0.923879504f, 0.923879504f, 0.923879504f, 0.923879504f, 0.923879504f };
static const __m512 _ZW2_s = { 0.382683426f, -0.382683426f, 0.382683426f, -0.382683426f, 0.382683426f, -0.382683426f, 0.382683426f, -0.382683426f, 0.382683426f, -0.382683426f, 0.382683426f, -0.382683426f, 0.382683426f, -0.382683426f, 0.382683426f, -0.382683426f };
static const __m512 _ZW3_c = { 0.831469595f, 0.831469595f, 0.831469595f, 0.831469595f, 0.831469595f, 0.831469595f, 0.831469595f, 0.831469595f, 0.831469595f, 0.831469595f, 0.831469595f, 0.831469595f, 0.831469595f, 0.831469595f, 0.831469595f, 0.831469595f };
static const __m512 _ZW3_s = { 0.555570245f, -0.555570245f, 0.555570245f, -0.555570245f, 0.555570245f, -0.555570245f, 0.555570245f, -0.555570245f, 0.555570245f, -0.555570245f, 0.555570245f, -0.555570245f, 0.555570245f, -0.555570245f, 0.555570245f, -0.555570245f };
static const __m512 _ZW4_c = { 0.707106769f, 0.707106769f, 0.707106769f, 0.707106769f, 0.707106769f, 0.707106769f, 0.707106769f, 0.707106769f, 0.707106769f, 0.707106769f, 0.707106769f, 0.707106769f, 0.707106769f, 0.707106769f, 0.707106769f, 0.707106769f };
static const __m512 _ZW4_s = { 0.707106769f, -0.707106769f, 0.707106769f, -0.707106769f, 0.707106769f, -0.707106769f, 0.707106769f, -0.707106769f, 0.707106769f, -0.707106769f, 0.707106769f, -0.707106769f, 0.707106769f, -0.707106769f, 0.707106769f, -0.707106769f };
static const __m512 _ZW5_c = { 0.382683426f, 0.382683426f, 0.382683426f, 0.382683426f, 0.382683426f, 0.382683426f, 0.382683426f, 0.382683426f, 0.382683426f, 0.382683426f, 0.382683426f, 0.382683426f, 0.382683426f, 0.382683426f, 0.382683426f, 0.382683426f };
static const __m512 _ZW5_s = { 0.923879504f, -0.923879504f, 0.923879504f, -0.923879504f, 0.923879504f, -0.923879504f, 0.923879504f, -0.923879504f, 0.923879504f, -0.923879504f, 0.923879504f, -0.923879504f, 0.923879504f, -0.923879504f, 0.923879504f, -0.923879504f };
static const __m512 _ZW6_c = { -0.195090324f, -0.195090324f, -0.195090324f, -0.195090324f, -0.195090324f, -0.195090324f, -0.195090324f, -0.195090324f, -0.195090324f, -0.195090324f, -0.195090324f, -0.195090324f, -0.195090324f, -0.195090324f, -0.195090324f, -0.195090324f };
static const __m512 _ZW6_s = { 0.980785251f, -0.980785251f, 0.980785251f, -0.980785251f, 0.980785251f, -0.980785251f, 0.980785251f, -0.980785251f, 0.980785251f, -0.980785251f, 0.980785251f, -0.980785251f, 0.980785251f, -0.980785251f, 0.980785251f, -0.980785251f };
static const __m512 _ZW7_c = { -0.707106769f, -0.707106769f, -0.707106769f, -0.707106769f, -0.707106769f, -0.707106769f, -0.707106769f, -0.707106769f, -0.707106769f, -0.707106769f, -0.707106769f, -0.707106769f, -0.707106769f, -0.707106769f, -0.707106769f, -0.707106769f };
static const __m512 _ZW7_s = { 0.707106769f, -0.707106769f, 0.707106769f, -0.707106769f, 0.707106769f, -0.707106769f, 0.707106769f, -0.707106769f, 0.707106769f, -0.707106769f, 0.707106769f, -0.707106769f, 0.707106769f, -0.707106769f, 0.707106769f, -0.707106769f };
static const __m512 _ZW8_c = { 0.555570245f, 0.555570245f, 0.555570245f, 0.555570245f, 0.555570245f, 0.555570245f, 0.555570245f, 0.555570245f, 0.555570245f, 0.555570245f, 0.555570245f, 0.555570245f, 0.555570245f, 0.555570245f, 0.555570245f, 0.555570245f };
static const __m512 _ZW8_s = { 0.831469595f, -0.831469595f, 0.831469595f, -0.831469595f, 0.831469595f, -0.831469595f, 0.831469595f, -0.831469595f, 0.831469595f, -0.831469595f, 0.831469595f, -0.831469595f, 0.831469595f, -0.831469595f, 0.831469595f, -0.831469595f };
static const __m512 _ZW9_c = { -0.382683426f, -0.382683426f, -0.382683426f, -0.382683426f, -0.382683426f, -0.382683426f, -0.382683426f, -0.382683426f, -0.382683426f, -0.382683426f, -0.382683426f, -0.382683426f, -0.382683426f, -0.382683426f, -0.382683426f, -0.382683426f };
static const __m512 _ZW9_s = { 0.923879504f, -0.923879504f, 0.923879504f, -0.923879504f, 0.923879504f, -0.923879504f, 0.923879504f, -0.923879504f, 0.923879504f, -0.923879504f, 0.923879504f, -0.923879504f, 0.923879504f, -0.923879504f, 0.923879504f, -0.923879504f };

__attribute__((target("avx512f,avx512dq,avx512vl,fma")))
void radix32_z_t2b48_fwd_avx512_f32(
    const float *            zin,
    const float *            zin_unused,
    float       *            zout,
    float       *            zout_unused,
    const float * tw_re, const float * tw_im,
    size_t Ls, size_t Gs, size_t OLs, size_t OGs, size_t count)
{
    (void)zin_unused; (void)zout_unused; (void)tw_im; (void)Gs; (void)OGs;
    float S[512];  /* half-DFT spill: function-scope, L1-hot across iterations */
    size_t k = 0;
    for (; k + 8 <= count; k += 8) {
        const float *twp = tw_re + (k / 8) * (size_t)992;
        { /* PASS 1.0: legs {a*4+0} -> S[0..7] */
        const __m512 z0 = _mm512_loadu_ps(&zin[2*((size_t)0*Ls + k)]);
        const __m512 z1 = _mm512_loadu_ps(&zin[2*((size_t)4*Ls + k)]);
        const __m512 z2 = _mm512_loadu_ps(&zin[2*((size_t)8*Ls + k)]);
        const __m512 z3 = _mm512_loadu_ps(&zin[2*((size_t)12*Ls + k)]);
        const __m512 z4 = _mm512_loadu_ps(&zin[2*((size_t)16*Ls + k)]);
        const __m512 z5 = _mm512_loadu_ps(&zin[2*((size_t)20*Ls + k)]);
        const __m512 z6 = _mm512_loadu_ps(&zin[2*((size_t)24*Ls + k)]);
        const __m512 z7 = _mm512_loadu_ps(&zin[2*((size_t)28*Ls + k)]);
        const __m512 z8 = _mm512_fmadd_ps(_mm512_loadu_ps(&twp[96]), z1, _mm512_mul_ps(_mm512_loadu_ps(&twp[112]), _mm512_permute_ps(z1, 0xB1)));
        const __m512 z9 = _mm512_fmadd_ps(_mm512_loadu_ps(&twp[224]), z2, _mm512_mul_ps(_mm512_loadu_ps(&twp[240]), _mm512_permute_ps(z2, 0xB1)));
        const __m512 z10 = _mm512_fmadd_ps(_mm512_loadu_ps(&twp[352]), z3, _mm512_mul_ps(_mm512_loadu_ps(&twp[368]), _mm512_permute_ps(z3, 0xB1)));
        const __m512 z11 = _mm512_fmadd_ps(_mm512_loadu_ps(&twp[480]), z4, _mm512_mul_ps(_mm512_loadu_ps(&twp[496]), _mm512_permute_ps(z4, 0xB1)));
        const __m512 z15 = _mm512_fnmadd_ps(z11, _ZW0_c, z0);
        const __m512 z16 = _mm512_add_ps(z0, z11);
        const __m512 z12 = _mm512_fmadd_ps(_mm512_loadu_ps(&twp[608]), z5, _mm512_mul_ps(_mm512_loadu_ps(&twp[624]), _mm512_permute_ps(z5, 0xB1)));
        const __m512 z24 = _mm512_fnmadd_ps(z12, _ZW0_c, z8);
        const __m512 z25 = _mm512_add_ps(z8, z12);
        const __m512 z13 = _mm512_fmadd_ps(_mm512_loadu_ps(&twp[736]), z6, _mm512_mul_ps(_mm512_loadu_ps(&twp[752]), _mm512_permute_ps(z6, 0xB1)));
        const __m512 z17 = _mm512_fnmadd_ps(z13, _ZW0_c, z9);
        const __m512 z18 = _mm512_add_ps(z9, z13);
        const __m512 z19 = _mm512_fnmadd_ps(z18, _ZW0_c, z16);
        const __m512 z20 = _mm512_add_ps(z16, z18);
        const __m512 z22 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z17, 0xB1), z15);
        const __m512 z23 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z17, 0xB1), z15);
        const __m512 z14 = _mm512_fmadd_ps(_mm512_loadu_ps(&twp[864]), z7, _mm512_mul_ps(_mm512_loadu_ps(&twp[880]), _mm512_permute_ps(z7, 0xB1)));
        const __m512 z26 = _mm512_fnmadd_ps(z14, _ZW0_c, z10);
        const __m512 z27 = _mm512_add_ps(z10, z14);
        const __m512 z31 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z26, 0xB1), z24);
        const __m512 z32 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z26, 0xB1), z24);
        const __m512 z28 = _mm512_fnmadd_ps(z27, _ZW0_c, z25);
        const __m512 z42 = _mm512_xor_ps(_mm512_permute_ps(z31, 0xB1), _M_IM);
        const __m512 z29 = _mm512_add_ps(z25, z27);
        const __m512 z33 = _mm512_fnmadd_ps(z29, _ZW0_c, z20);
        const __m512 z34 = _mm512_add_ps(z20, z29);
        const __m512 z40 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z28, 0xB1), z19);
        const __m512 z41 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z28, 0xB1), z19);
        const __m512 z36 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z32, 0xB1), z32);
        const __m512 z37 = _mm512_fnmadd_ps(_mm512_set1_ps(0.707106769f), z36, z23);
        const __m512 z38 = _mm512_fmadd_ps(_mm512_set1_ps(0.707106769f), z36, z23);
        const __m512 z43 = _mm512_fnmadd_ps(z31, _ZW0_c, z42);
        const __m512 z44 = _mm512_fnmadd_ps(_mm512_set1_ps(0.707106769f), z43, z22);
        const __m512 z45 = _mm512_fmadd_ps(_mm512_set1_ps(0.707106769f), z43, z22);
        _mm512_storeu_ps(&S[0], z34);
        _mm512_storeu_ps(&S[16], z38);
        _mm512_storeu_ps(&S[32], z41);
        _mm512_storeu_ps(&S[48], z45);
        _mm512_storeu_ps(&S[64], z33);
        _mm512_storeu_ps(&S[80], z37);
        _mm512_storeu_ps(&S[96], z40);
        _mm512_storeu_ps(&S[112], z44);
        }
        { /* PASS 1.1: legs {a*4+1} -> S[8..15] */
        const __m512 z0 = _mm512_loadu_ps(&zin[2*((size_t)1*Ls + k)]);
        const __m512 z1 = _mm512_loadu_ps(&zin[2*((size_t)5*Ls + k)]);
        const __m512 z2 = _mm512_loadu_ps(&zin[2*((size_t)9*Ls + k)]);
        const __m512 z3 = _mm512_loadu_ps(&zin[2*((size_t)13*Ls + k)]);
        const __m512 z4 = _mm512_loadu_ps(&zin[2*((size_t)17*Ls + k)]);
        const __m512 z5 = _mm512_loadu_ps(&zin[2*((size_t)21*Ls + k)]);
        const __m512 z6 = _mm512_loadu_ps(&zin[2*((size_t)25*Ls + k)]);
        const __m512 z7 = _mm512_loadu_ps(&zin[2*((size_t)29*Ls + k)]);
        const __m512 z8 = _mm512_fmadd_ps(_mm512_loadu_ps(&twp[0]), z0, _mm512_mul_ps(_mm512_loadu_ps(&twp[16]), _mm512_permute_ps(z0, 0xB1)));
        const __m512 z9 = _mm512_fmadd_ps(_mm512_loadu_ps(&twp[128]), z1, _mm512_mul_ps(_mm512_loadu_ps(&twp[144]), _mm512_permute_ps(z1, 0xB1)));
        const __m512 z10 = _mm512_fmadd_ps(_mm512_loadu_ps(&twp[256]), z2, _mm512_mul_ps(_mm512_loadu_ps(&twp[272]), _mm512_permute_ps(z2, 0xB1)));
        const __m512 z11 = _mm512_fmadd_ps(_mm512_loadu_ps(&twp[384]), z3, _mm512_mul_ps(_mm512_loadu_ps(&twp[400]), _mm512_permute_ps(z3, 0xB1)));
        const __m512 z12 = _mm512_fmadd_ps(_mm512_loadu_ps(&twp[512]), z4, _mm512_mul_ps(_mm512_loadu_ps(&twp[528]), _mm512_permute_ps(z4, 0xB1)));
        const __m512 z16 = _mm512_sub_ps(z8, z12);
        const __m512 z17 = _mm512_fmadd_ps(z12, _ZW0_c, z8);
        const __m512 z13 = _mm512_fmadd_ps(_mm512_loadu_ps(&twp[640]), z5, _mm512_mul_ps(_mm512_loadu_ps(&twp[656]), _mm512_permute_ps(z5, 0xB1)));
        const __m512 z25 = _mm512_sub_ps(z9, z13);
        const __m512 z26 = _mm512_fmadd_ps(z13, _ZW0_c, z9);
        const __m512 z14 = _mm512_fmadd_ps(_mm512_loadu_ps(&twp[768]), z6, _mm512_mul_ps(_mm512_loadu_ps(&twp[784]), _mm512_permute_ps(z6, 0xB1)));
        const __m512 z18 = _mm512_sub_ps(z10, z14);
        const __m512 z19 = _mm512_fmadd_ps(z14, _ZW0_c, z10);
        const __m512 z20 = _mm512_sub_ps(z17, z19);
        const __m512 z21 = _mm512_fmadd_ps(z19, _ZW0_c, z17);
        const __m512 z23 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z18, 0xB1), z16);
        const __m512 z24 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z18, 0xB1), z16);
        const __m512 z15 = _mm512_fmadd_ps(_mm512_loadu_ps(&twp[896]), z7, _mm512_mul_ps(_mm512_loadu_ps(&twp[912]), _mm512_permute_ps(z7, 0xB1)));
        const __m512 z27 = _mm512_sub_ps(z11, z15);
        const __m512 z28 = _mm512_fmadd_ps(z15, _ZW0_c, z11);
        const __m512 z32 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z27, 0xB1), z25);
        const __m512 z33 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z27, 0xB1), z25);
        const __m512 z29 = _mm512_sub_ps(z26, z28);
        const __m512 z43 = _mm512_xor_ps(_mm512_permute_ps(z32, 0xB1), _M_IM);
        const __m512 z30 = _mm512_fmadd_ps(z28, _ZW0_c, z26);
        const __m512 z34 = _mm512_sub_ps(z21, z30);
        const __m512 z35 = _mm512_fmadd_ps(z30, _ZW0_c, z21);
        const __m512 z41 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z29, 0xB1), z20);
        const __m512 z42 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z29, 0xB1), z20);
        const __m512 z37 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z33, 0xB1), z33);
        const __m512 z38 = _mm512_fnmadd_ps(_mm512_set1_ps(0.707106769f), z37, z24);
        const __m512 z39 = _mm512_fmadd_ps(_mm512_set1_ps(0.707106769f), z37, z24);
        const __m512 z44 = _mm512_sub_ps(z43, z32);
        const __m512 z45 = _mm512_fnmadd_ps(_mm512_set1_ps(0.707106769f), z44, z23);
        const __m512 z46 = _mm512_fmadd_ps(_mm512_set1_ps(0.707106769f), z44, z23);
        _mm512_storeu_ps(&S[128], z35);
        _mm512_storeu_ps(&S[144], z39);
        _mm512_storeu_ps(&S[160], z42);
        _mm512_storeu_ps(&S[176], z46);
        _mm512_storeu_ps(&S[192], z34);
        _mm512_storeu_ps(&S[208], z38);
        _mm512_storeu_ps(&S[224], z41);
        _mm512_storeu_ps(&S[240], z45);
        }
        { /* PASS 1.2: legs {a*4+2} -> S[16..23] */
        const __m512 z0 = _mm512_loadu_ps(&zin[2*((size_t)2*Ls + k)]);
        const __m512 z1 = _mm512_loadu_ps(&zin[2*((size_t)6*Ls + k)]);
        const __m512 z2 = _mm512_loadu_ps(&zin[2*((size_t)10*Ls + k)]);
        const __m512 z3 = _mm512_loadu_ps(&zin[2*((size_t)14*Ls + k)]);
        const __m512 z4 = _mm512_loadu_ps(&zin[2*((size_t)18*Ls + k)]);
        const __m512 z5 = _mm512_loadu_ps(&zin[2*((size_t)22*Ls + k)]);
        const __m512 z6 = _mm512_loadu_ps(&zin[2*((size_t)26*Ls + k)]);
        const __m512 z7 = _mm512_loadu_ps(&zin[2*((size_t)30*Ls + k)]);
        const __m512 z8 = _mm512_fmadd_ps(_mm512_loadu_ps(&twp[32]), z0, _mm512_mul_ps(_mm512_loadu_ps(&twp[48]), _mm512_permute_ps(z0, 0xB1)));
        const __m512 z9 = _mm512_fmadd_ps(_mm512_loadu_ps(&twp[160]), z1, _mm512_mul_ps(_mm512_loadu_ps(&twp[176]), _mm512_permute_ps(z1, 0xB1)));
        const __m512 z10 = _mm512_fmadd_ps(_mm512_loadu_ps(&twp[288]), z2, _mm512_mul_ps(_mm512_loadu_ps(&twp[304]), _mm512_permute_ps(z2, 0xB1)));
        const __m512 z11 = _mm512_fmadd_ps(_mm512_loadu_ps(&twp[416]), z3, _mm512_mul_ps(_mm512_loadu_ps(&twp[432]), _mm512_permute_ps(z3, 0xB1)));
        const __m512 z12 = _mm512_fmadd_ps(_mm512_loadu_ps(&twp[544]), z4, _mm512_mul_ps(_mm512_loadu_ps(&twp[560]), _mm512_permute_ps(z4, 0xB1)));
        const __m512 z16 = _mm512_fnmadd_ps(z12, _ZW0_c, z8);
        const __m512 z17 = _mm512_add_ps(z8, z12);
        const __m512 z13 = _mm512_fmadd_ps(_mm512_loadu_ps(&twp[672]), z5, _mm512_mul_ps(_mm512_loadu_ps(&twp[688]), _mm512_permute_ps(z5, 0xB1)));
        const __m512 z25 = _mm512_fnmadd_ps(z13, _ZW0_c, z9);
        const __m512 z26 = _mm512_add_ps(z9, z13);
        const __m512 z14 = _mm512_fmadd_ps(_mm512_loadu_ps(&twp[800]), z6, _mm512_mul_ps(_mm512_loadu_ps(&twp[816]), _mm512_permute_ps(z6, 0xB1)));
        const __m512 z18 = _mm512_fnmadd_ps(z14, _ZW0_c, z10);
        const __m512 z19 = _mm512_add_ps(z10, z14);
        const __m512 z20 = _mm512_fnmadd_ps(z19, _ZW0_c, z17);
        const __m512 z21 = _mm512_add_ps(z17, z19);
        const __m512 z23 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z18, 0xB1), z16);
        const __m512 z24 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z18, 0xB1), z16);
        const __m512 z15 = _mm512_fmadd_ps(_mm512_loadu_ps(&twp[928]), z7, _mm512_mul_ps(_mm512_loadu_ps(&twp[944]), _mm512_permute_ps(z7, 0xB1)));
        const __m512 z27 = _mm512_fnmadd_ps(z15, _ZW0_c, z11);
        const __m512 z28 = _mm512_add_ps(z11, z15);
        const __m512 z32 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z27, 0xB1), z25);
        const __m512 z33 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z27, 0xB1), z25);
        const __m512 z29 = _mm512_fnmadd_ps(z28, _ZW0_c, z26);
        const __m512 z43 = _mm512_xor_ps(_mm512_permute_ps(z32, 0xB1), _M_IM);
        const __m512 z30 = _mm512_add_ps(z26, z28);
        const __m512 z34 = _mm512_fnmadd_ps(z30, _ZW0_c, z21);
        const __m512 z35 = _mm512_add_ps(z21, z30);
        const __m512 z41 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z29, 0xB1), z20);
        const __m512 z42 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z29, 0xB1), z20);
        const __m512 z37 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z33, 0xB1), z33);
        const __m512 z38 = _mm512_fnmadd_ps(_mm512_set1_ps(0.707106769f), z37, z24);
        const __m512 z39 = _mm512_fmadd_ps(_mm512_set1_ps(0.707106769f), z37, z24);
        const __m512 z44 = _mm512_fnmadd_ps(z32, _ZW0_c, z43);
        const __m512 z45 = _mm512_fnmadd_ps(_mm512_set1_ps(0.707106769f), z44, z23);
        const __m512 z46 = _mm512_fmadd_ps(_mm512_set1_ps(0.707106769f), z44, z23);
        _mm512_storeu_ps(&S[256], z35);
        _mm512_storeu_ps(&S[272], z39);
        _mm512_storeu_ps(&S[288], z42);
        _mm512_storeu_ps(&S[304], z46);
        _mm512_storeu_ps(&S[320], z34);
        _mm512_storeu_ps(&S[336], z38);
        _mm512_storeu_ps(&S[352], z41);
        _mm512_storeu_ps(&S[368], z45);
        }
        { /* PASS 1.3: legs {a*4+3} -> S[24..31] */
        const __m512 z0 = _mm512_loadu_ps(&zin[2*((size_t)3*Ls + k)]);
        const __m512 z1 = _mm512_loadu_ps(&zin[2*((size_t)7*Ls + k)]);
        const __m512 z2 = _mm512_loadu_ps(&zin[2*((size_t)11*Ls + k)]);
        const __m512 z3 = _mm512_loadu_ps(&zin[2*((size_t)15*Ls + k)]);
        const __m512 z4 = _mm512_loadu_ps(&zin[2*((size_t)19*Ls + k)]);
        const __m512 z5 = _mm512_loadu_ps(&zin[2*((size_t)23*Ls + k)]);
        const __m512 z6 = _mm512_loadu_ps(&zin[2*((size_t)27*Ls + k)]);
        const __m512 z7 = _mm512_loadu_ps(&zin[2*((size_t)31*Ls + k)]);
        const __m512 z8 = _mm512_fmadd_ps(_mm512_loadu_ps(&twp[64]), z0, _mm512_mul_ps(_mm512_loadu_ps(&twp[80]), _mm512_permute_ps(z0, 0xB1)));
        const __m512 z9 = _mm512_fmadd_ps(_mm512_loadu_ps(&twp[192]), z1, _mm512_mul_ps(_mm512_loadu_ps(&twp[208]), _mm512_permute_ps(z1, 0xB1)));
        const __m512 z10 = _mm512_fmadd_ps(_mm512_loadu_ps(&twp[320]), z2, _mm512_mul_ps(_mm512_loadu_ps(&twp[336]), _mm512_permute_ps(z2, 0xB1)));
        const __m512 z11 = _mm512_fmadd_ps(_mm512_loadu_ps(&twp[448]), z3, _mm512_mul_ps(_mm512_loadu_ps(&twp[464]), _mm512_permute_ps(z3, 0xB1)));
        const __m512 z12 = _mm512_fmadd_ps(_mm512_loadu_ps(&twp[576]), z4, _mm512_mul_ps(_mm512_loadu_ps(&twp[592]), _mm512_permute_ps(z4, 0xB1)));
        const __m512 z16 = _mm512_sub_ps(z8, z12);
        const __m512 z17 = _mm512_fmadd_ps(z12, _ZW0_c, z8);
        const __m512 z13 = _mm512_fmadd_ps(_mm512_loadu_ps(&twp[704]), z5, _mm512_mul_ps(_mm512_loadu_ps(&twp[720]), _mm512_permute_ps(z5, 0xB1)));
        const __m512 z25 = _mm512_sub_ps(z9, z13);
        const __m512 z26 = _mm512_fmadd_ps(z13, _ZW0_c, z9);
        const __m512 z14 = _mm512_fmadd_ps(_mm512_loadu_ps(&twp[832]), z6, _mm512_mul_ps(_mm512_loadu_ps(&twp[848]), _mm512_permute_ps(z6, 0xB1)));
        const __m512 z18 = _mm512_sub_ps(z10, z14);
        const __m512 z19 = _mm512_fmadd_ps(z14, _ZW0_c, z10);
        const __m512 z20 = _mm512_sub_ps(z17, z19);
        const __m512 z21 = _mm512_fmadd_ps(z19, _ZW0_c, z17);
        const __m512 z23 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z18, 0xB1), z16);
        const __m512 z24 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z18, 0xB1), z16);
        const __m512 z15 = _mm512_fmadd_ps(_mm512_loadu_ps(&twp[960]), z7, _mm512_mul_ps(_mm512_loadu_ps(&twp[976]), _mm512_permute_ps(z7, 0xB1)));
        const __m512 z27 = _mm512_sub_ps(z11, z15);
        const __m512 z28 = _mm512_fmadd_ps(z15, _ZW0_c, z11);
        const __m512 z32 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z27, 0xB1), z25);
        const __m512 z33 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z27, 0xB1), z25);
        const __m512 z29 = _mm512_sub_ps(z26, z28);
        const __m512 z43 = _mm512_xor_ps(_mm512_permute_ps(z32, 0xB1), _M_IM);
        const __m512 z30 = _mm512_fmadd_ps(z28, _ZW0_c, z26);
        const __m512 z34 = _mm512_sub_ps(z21, z30);
        const __m512 z35 = _mm512_fmadd_ps(z30, _ZW0_c, z21);
        const __m512 z41 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z29, 0xB1), z20);
        const __m512 z42 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z29, 0xB1), z20);
        const __m512 z37 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z33, 0xB1), z33);
        const __m512 z38 = _mm512_fnmadd_ps(_mm512_set1_ps(0.707106769f), z37, z24);
        const __m512 z39 = _mm512_fmadd_ps(_mm512_set1_ps(0.707106769f), z37, z24);
        const __m512 z44 = _mm512_sub_ps(z43, z32);
        const __m512 z45 = _mm512_fnmadd_ps(_mm512_set1_ps(0.707106769f), z44, z23);
        const __m512 z46 = _mm512_fmadd_ps(_mm512_set1_ps(0.707106769f), z44, z23);
        _mm512_storeu_ps(&S[384], z35);
        _mm512_storeu_ps(&S[400], z39);
        _mm512_storeu_ps(&S[416], z42);
        _mm512_storeu_ps(&S[432], z46);
        _mm512_storeu_ps(&S[448], z34);
        _mm512_storeu_ps(&S[464], z38);
        _mm512_storeu_ps(&S[480], z41);
        _mm512_storeu_ps(&S[496], z45);
        }
        { /* PASS 2.0: S[i*8+0] -> X[0 + 8*k2] */
        const __m512 z0 = _mm512_loadu_ps(&S[0]);
        const __m512 z1 = _mm512_loadu_ps(&S[128]);
        const __m512 z2 = _mm512_loadu_ps(&S[256]);
        const __m512 z3 = _mm512_loadu_ps(&S[384]);
        const __m512 z4 = _mm512_fnmadd_ps(z2, _ZW0_c, z0);
        const __m512 z5 = _mm512_add_ps(z0, z2);
        const __m512 z6 = _mm512_fnmadd_ps(z3, _ZW0_c, z1);
        const __m512 z7 = _mm512_add_ps(z1, z3);
        const __m512 z8 = _mm512_fnmadd_ps(z7, _ZW0_c, z5);
        const __m512 z9 = _mm512_add_ps(z5, z7);
        const __m512 z11 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z6, 0xB1), z4);
        const __m512 z12 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z6, 0xB1), z4);
        _mm512_storeu_ps(&zout[2*((size_t)0*OLs + k)], z9);
        _mm512_storeu_ps(&zout[2*((size_t)8*OLs + k)], z12);
        _mm512_storeu_ps(&zout[2*((size_t)16*OLs + k)], z8);
        _mm512_storeu_ps(&zout[2*((size_t)24*OLs + k)], z11);
        }
        { /* PASS 2.1: S[i*8+1] -> X[1 + 8*k2] */
        const __m512 z0 = _mm512_loadu_ps(&S[16]);
        const __m512 z1 = _mm512_loadu_ps(&S[144]);
        const __m512 z2 = _mm512_loadu_ps(&S[272]);
        const __m512 z3 = _mm512_loadu_ps(&S[400]);
        const __m512 z4 = _mm512_fmadd_ps(_ZW1_c, z1, _mm512_mul_ps(_ZW1_s, _mm512_permute_ps(z1, 0xB1)));
        const __m512 z5 = _mm512_fmadd_ps(_ZW2_c, z2, _mm512_mul_ps(_ZW2_s, _mm512_permute_ps(z2, 0xB1)));
        const __m512 z7 = _mm512_fnmadd_ps(z5, _ZW0_c, z0);
        const __m512 z8 = _mm512_add_ps(z0, z5);
        const __m512 z6 = _mm512_fmadd_ps(_ZW3_c, z3, _mm512_mul_ps(_ZW3_s, _mm512_permute_ps(z3, 0xB1)));
        const __m512 z9 = _mm512_fnmadd_ps(z6, _ZW0_c, z4);
        const __m512 z10 = _mm512_add_ps(z4, z6);
        const __m512 z11 = _mm512_fnmadd_ps(z10, _ZW0_c, z8);
        const __m512 z12 = _mm512_add_ps(z8, z10);
        const __m512 z14 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z9, 0xB1), z7);
        const __m512 z15 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z9, 0xB1), z7);
        _mm512_storeu_ps(&zout[2*((size_t)1*OLs + k)], z12);
        _mm512_storeu_ps(&zout[2*((size_t)9*OLs + k)], z15);
        _mm512_storeu_ps(&zout[2*((size_t)17*OLs + k)], z11);
        _mm512_storeu_ps(&zout[2*((size_t)25*OLs + k)], z14);
        }
        { /* PASS 2.2: S[i*8+2] -> X[2 + 8*k2] */
        const __m512 z0 = _mm512_loadu_ps(&S[32]);
        const __m512 z1 = _mm512_loadu_ps(&S[160]);
        const __m512 z2 = _mm512_loadu_ps(&S[288]);
        const __m512 z3 = _mm512_loadu_ps(&S[416]);
        const __m512 z4 = _mm512_fmadd_ps(_ZW2_c, z1, _mm512_mul_ps(_ZW2_s, _mm512_permute_ps(z1, 0xB1)));
        const __m512 z5 = _mm512_fmadd_ps(_ZW4_c, z2, _mm512_mul_ps(_ZW4_s, _mm512_permute_ps(z2, 0xB1)));
        const __m512 z7 = _mm512_fnmadd_ps(z5, _ZW0_c, z0);
        const __m512 z8 = _mm512_add_ps(z0, z5);
        const __m512 z6 = _mm512_fmadd_ps(_ZW5_c, z3, _mm512_mul_ps(_ZW5_s, _mm512_permute_ps(z3, 0xB1)));
        const __m512 z9 = _mm512_fnmadd_ps(z6, _ZW0_c, z4);
        const __m512 z10 = _mm512_add_ps(z4, z6);
        const __m512 z11 = _mm512_fnmadd_ps(z10, _ZW0_c, z8);
        const __m512 z12 = _mm512_add_ps(z8, z10);
        const __m512 z14 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z9, 0xB1), z7);
        const __m512 z15 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z9, 0xB1), z7);
        _mm512_storeu_ps(&zout[2*((size_t)2*OLs + k)], z12);
        _mm512_storeu_ps(&zout[2*((size_t)10*OLs + k)], z15);
        _mm512_storeu_ps(&zout[2*((size_t)18*OLs + k)], z11);
        _mm512_storeu_ps(&zout[2*((size_t)26*OLs + k)], z14);
        }
        { /* PASS 2.3: S[i*8+3] -> X[3 + 8*k2] */
        const __m512 z0 = _mm512_loadu_ps(&S[48]);
        const __m512 z1 = _mm512_loadu_ps(&S[176]);
        const __m512 z2 = _mm512_loadu_ps(&S[304]);
        const __m512 z3 = _mm512_loadu_ps(&S[432]);
        const __m512 z4 = _mm512_fmadd_ps(_ZW3_c, z1, _mm512_mul_ps(_ZW3_s, _mm512_permute_ps(z1, 0xB1)));
        const __m512 z5 = _mm512_fmadd_ps(_ZW5_c, z2, _mm512_mul_ps(_ZW5_s, _mm512_permute_ps(z2, 0xB1)));
        const __m512 z7 = _mm512_fnmadd_ps(z5, _ZW0_c, z0);
        const __m512 z8 = _mm512_add_ps(z0, z5);
        const __m512 z6 = _mm512_fmadd_ps(_ZW6_c, z3, _mm512_mul_ps(_ZW6_s, _mm512_permute_ps(z3, 0xB1)));
        const __m512 z9 = _mm512_fnmadd_ps(z6, _ZW0_c, z4);
        const __m512 z10 = _mm512_add_ps(z4, z6);
        const __m512 z11 = _mm512_fnmadd_ps(z10, _ZW0_c, z8);
        const __m512 z12 = _mm512_add_ps(z8, z10);
        const __m512 z14 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z9, 0xB1), z7);
        const __m512 z15 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z9, 0xB1), z7);
        _mm512_storeu_ps(&zout[2*((size_t)3*OLs + k)], z12);
        _mm512_storeu_ps(&zout[2*((size_t)11*OLs + k)], z15);
        _mm512_storeu_ps(&zout[2*((size_t)19*OLs + k)], z11);
        _mm512_storeu_ps(&zout[2*((size_t)27*OLs + k)], z14);
        }
        { /* PASS 2.4: S[i*8+4] -> X[4 + 8*k2] */
        const __m512 z0 = _mm512_loadu_ps(&S[64]);
        const __m512 z1 = _mm512_loadu_ps(&S[192]);
        const __m512 z2 = _mm512_loadu_ps(&S[320]);
        const __m512 z3 = _mm512_loadu_ps(&S[448]);
        const __m512 z4 = _mm512_fmadd_ps(_ZW4_c, z1, _mm512_mul_ps(_ZW4_s, _mm512_permute_ps(z1, 0xB1)));
        const __m512 z7 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z2, 0xB1), z0);
        const __m512 z8 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z2, 0xB1), z0);
        const __m512 z6 = _mm512_fmadd_ps(_ZW7_c, z3, _mm512_mul_ps(_ZW7_s, _mm512_permute_ps(z3, 0xB1)));
        const __m512 z9 = _mm512_fnmadd_ps(z6, _ZW0_c, z4);
        const __m512 z10 = _mm512_add_ps(z4, z6);
        const __m512 z11 = _mm512_fnmadd_ps(z10, _ZW0_c, z8);
        const __m512 z12 = _mm512_add_ps(z8, z10);
        const __m512 z14 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z9, 0xB1), z7);
        const __m512 z15 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z9, 0xB1), z7);
        _mm512_storeu_ps(&zout[2*((size_t)4*OLs + k)], z12);
        _mm512_storeu_ps(&zout[2*((size_t)12*OLs + k)], z15);
        _mm512_storeu_ps(&zout[2*((size_t)20*OLs + k)], z11);
        _mm512_storeu_ps(&zout[2*((size_t)28*OLs + k)], z14);
        }
        { /* PASS 2.5: S[i*8+5] -> X[5 + 8*k2] */
        const __m512 z0 = _mm512_loadu_ps(&S[80]);
        const __m512 z1 = _mm512_loadu_ps(&S[208]);
        const __m512 z2 = _mm512_loadu_ps(&S[336]);
        const __m512 z3 = _mm512_loadu_ps(&S[464]);
        const __m512 z4 = _mm512_fmadd_ps(_ZW8_c, z1, _mm512_mul_ps(_ZW8_s, _mm512_permute_ps(z1, 0xB1)));
        const __m512 z5 = _mm512_fmadd_ps(_ZW9_c, z2, _mm512_mul_ps(_ZW9_s, _mm512_permute_ps(z2, 0xB1)));
        const __m512 z7 = _mm512_fnmadd_ps(z5, _ZW0_c, z0);
        const __m512 z8 = _mm512_add_ps(z0, z5);
        const __m512 z6 = _mm512_fmadd_ps(_ZW10_c, z3, _mm512_mul_ps(_ZW10_s, _mm512_permute_ps(z3, 0xB1)));
        const __m512 z9 = _mm512_fnmadd_ps(z6, _ZW0_c, z4);
        const __m512 z10 = _mm512_add_ps(z4, z6);
        const __m512 z11 = _mm512_fnmadd_ps(z10, _ZW0_c, z8);
        const __m512 z12 = _mm512_add_ps(z8, z10);
        const __m512 z14 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z9, 0xB1), z7);
        const __m512 z15 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z9, 0xB1), z7);
        _mm512_storeu_ps(&zout[2*((size_t)5*OLs + k)], z12);
        _mm512_storeu_ps(&zout[2*((size_t)13*OLs + k)], z15);
        _mm512_storeu_ps(&zout[2*((size_t)21*OLs + k)], z11);
        _mm512_storeu_ps(&zout[2*((size_t)29*OLs + k)], z14);
        }
        { /* PASS 2.6: S[i*8+6] -> X[6 + 8*k2] */
        const __m512 z0 = _mm512_loadu_ps(&S[96]);
        const __m512 z1 = _mm512_loadu_ps(&S[224]);
        const __m512 z2 = _mm512_loadu_ps(&S[352]);
        const __m512 z3 = _mm512_loadu_ps(&S[480]);
        const __m512 z4 = _mm512_fmadd_ps(_ZW5_c, z1, _mm512_mul_ps(_ZW5_s, _mm512_permute_ps(z1, 0xB1)));
        const __m512 z5 = _mm512_fmadd_ps(_ZW7_c, z2, _mm512_mul_ps(_ZW7_s, _mm512_permute_ps(z2, 0xB1)));
        const __m512 z7 = _mm512_fnmadd_ps(z5, _ZW0_c, z0);
        const __m512 z8 = _mm512_add_ps(z0, z5);
        const __m512 z6 = _mm512_fmadd_ps(_ZW11_c, z3, _mm512_mul_ps(_ZW11_s, _mm512_permute_ps(z3, 0xB1)));
        const __m512 z9 = _mm512_fnmadd_ps(z6, _ZW0_c, z4);
        const __m512 z10 = _mm512_add_ps(z4, z6);
        const __m512 z11 = _mm512_fnmadd_ps(z10, _ZW0_c, z8);
        const __m512 z12 = _mm512_add_ps(z8, z10);
        const __m512 z14 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z9, 0xB1), z7);
        const __m512 z15 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z9, 0xB1), z7);
        _mm512_storeu_ps(&zout[2*((size_t)6*OLs + k)], z12);
        _mm512_storeu_ps(&zout[2*((size_t)14*OLs + k)], z15);
        _mm512_storeu_ps(&zout[2*((size_t)22*OLs + k)], z11);
        _mm512_storeu_ps(&zout[2*((size_t)30*OLs + k)], z14);
        }
        { /* PASS 2.7: S[i*8+7] -> X[7 + 8*k2] */
        const __m512 z0 = _mm512_loadu_ps(&S[112]);
        const __m512 z1 = _mm512_loadu_ps(&S[240]);
        const __m512 z2 = _mm512_loadu_ps(&S[368]);
        const __m512 z3 = _mm512_loadu_ps(&S[496]);
        const __m512 z4 = _mm512_fmadd_ps(_ZW12_c, z1, _mm512_mul_ps(_ZW12_s, _mm512_permute_ps(z1, 0xB1)));
        const __m512 z5 = _mm512_fmadd_ps(_ZW13_c, z2, _mm512_mul_ps(_ZW13_s, _mm512_permute_ps(z2, 0xB1)));
        const __m512 z7 = _mm512_fnmadd_ps(z5, _ZW0_c, z0);
        const __m512 z8 = _mm512_add_ps(z0, z5);
        const __m512 z6 = _mm512_fmadd_ps(_ZW14_c, z3, _mm512_mul_ps(_ZW14_s, _mm512_permute_ps(z3, 0xB1)));
        const __m512 z9 = _mm512_fnmadd_ps(z6, _ZW0_c, z4);
        const __m512 z10 = _mm512_add_ps(z4, z6);
        const __m512 z11 = _mm512_fnmadd_ps(z10, _ZW0_c, z8);
        const __m512 z12 = _mm512_add_ps(z8, z10);
        const __m512 z14 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z9, 0xB1), z7);
        const __m512 z15 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z9, 0xB1), z7);
        _mm512_storeu_ps(&zout[2*((size_t)7*OLs + k)], z12);
        _mm512_storeu_ps(&zout[2*((size_t)15*OLs + k)], z15);
        _mm512_storeu_ps(&zout[2*((size_t)23*OLs + k)], z11);
        _mm512_storeu_ps(&zout[2*((size_t)31*OLs + k)], z14);
        }
    }
    if (k < count) {  /* FP32 tail: 1..7 leftover complex in ONE k-masked zmm pass */
        const __mmask16 _tm = (__mmask16)((1u << (2u * (unsigned)(count - k))) - 1u);
        const float *twp = tw_re + (k / 8) * (size_t)992;
        const __m512 z0 = _mm512_maskz_loadu_ps(_tm, &zin[2*((size_t)0*Ls + k)]);
        const __m512 z1 = _mm512_maskz_loadu_ps(_tm, &zin[2*((size_t)1*Ls + k)]);
        const __m512 z3 = _mm512_maskz_loadu_ps(_tm, &zin[2*((size_t)2*Ls + k)]);
        const __m512 z5 = _mm512_maskz_loadu_ps(_tm, &zin[2*((size_t)3*Ls + k)]);
        const __m512 z7 = _mm512_maskz_loadu_ps(_tm, &zin[2*((size_t)4*Ls + k)]);
        const __m512 z9 = _mm512_maskz_loadu_ps(_tm, &zin[2*((size_t)5*Ls + k)]);
        const __m512 z11 = _mm512_maskz_loadu_ps(_tm, &zin[2*((size_t)6*Ls + k)]);
        const __m512 z13 = _mm512_maskz_loadu_ps(_tm, &zin[2*((size_t)7*Ls + k)]);
        const __m512 z15 = _mm512_maskz_loadu_ps(_tm, &zin[2*((size_t)8*Ls + k)]);
        const __m512 z17 = _mm512_maskz_loadu_ps(_tm, &zin[2*((size_t)9*Ls + k)]);
        const __m512 z19 = _mm512_maskz_loadu_ps(_tm, &zin[2*((size_t)10*Ls + k)]);
        const __m512 z21 = _mm512_maskz_loadu_ps(_tm, &zin[2*((size_t)11*Ls + k)]);
        const __m512 z23 = _mm512_maskz_loadu_ps(_tm, &zin[2*((size_t)12*Ls + k)]);
        const __m512 z25 = _mm512_maskz_loadu_ps(_tm, &zin[2*((size_t)13*Ls + k)]);
        const __m512 z27 = _mm512_maskz_loadu_ps(_tm, &zin[2*((size_t)14*Ls + k)]);
        const __m512 z29 = _mm512_maskz_loadu_ps(_tm, &zin[2*((size_t)15*Ls + k)]);
        const __m512 z31 = _mm512_maskz_loadu_ps(_tm, &zin[2*((size_t)16*Ls + k)]);
        const __m512 z33 = _mm512_maskz_loadu_ps(_tm, &zin[2*((size_t)17*Ls + k)]);
        const __m512 z35 = _mm512_maskz_loadu_ps(_tm, &zin[2*((size_t)18*Ls + k)]);
        const __m512 z37 = _mm512_maskz_loadu_ps(_tm, &zin[2*((size_t)19*Ls + k)]);
        const __m512 z39 = _mm512_maskz_loadu_ps(_tm, &zin[2*((size_t)20*Ls + k)]);
        const __m512 z41 = _mm512_maskz_loadu_ps(_tm, &zin[2*((size_t)21*Ls + k)]);
        const __m512 z43 = _mm512_maskz_loadu_ps(_tm, &zin[2*((size_t)22*Ls + k)]);
        const __m512 z45 = _mm512_maskz_loadu_ps(_tm, &zin[2*((size_t)23*Ls + k)]);
        const __m512 z47 = _mm512_maskz_loadu_ps(_tm, &zin[2*((size_t)24*Ls + k)]);
        const __m512 z49 = _mm512_maskz_loadu_ps(_tm, &zin[2*((size_t)25*Ls + k)]);
        const __m512 z51 = _mm512_maskz_loadu_ps(_tm, &zin[2*((size_t)26*Ls + k)]);
        const __m512 z53 = _mm512_maskz_loadu_ps(_tm, &zin[2*((size_t)27*Ls + k)]);
        const __m512 z55 = _mm512_maskz_loadu_ps(_tm, &zin[2*((size_t)28*Ls + k)]);
        const __m512 z57 = _mm512_maskz_loadu_ps(_tm, &zin[2*((size_t)29*Ls + k)]);
        const __m512 z59 = _mm512_maskz_loadu_ps(_tm, &zin[2*((size_t)30*Ls + k)]);
        const __m512 z61 = _mm512_maskz_loadu_ps(_tm, &zin[2*((size_t)31*Ls + k)]);
        const __m512 z2 = _mm512_fmadd_ps(_mm512_maskz_loadu_ps(_tm, &twp[0]), z1, _mm512_mul_ps(_mm512_maskz_loadu_ps(_tm, &twp[16]), _mm512_permute_ps(z1, 0xB1)));
        const __m512 z4 = _mm512_fmadd_ps(_mm512_maskz_loadu_ps(_tm, &twp[32]), z3, _mm512_mul_ps(_mm512_maskz_loadu_ps(_tm, &twp[48]), _mm512_permute_ps(z3, 0xB1)));
        const __m512 z6 = _mm512_fmadd_ps(_mm512_maskz_loadu_ps(_tm, &twp[64]), z5, _mm512_mul_ps(_mm512_maskz_loadu_ps(_tm, &twp[80]), _mm512_permute_ps(z5, 0xB1)));
        const __m512 z8 = _mm512_fmadd_ps(_mm512_maskz_loadu_ps(_tm, &twp[96]), z7, _mm512_mul_ps(_mm512_maskz_loadu_ps(_tm, &twp[112]), _mm512_permute_ps(z7, 0xB1)));
        const __m512 z10 = _mm512_fmadd_ps(_mm512_maskz_loadu_ps(_tm, &twp[128]), z9, _mm512_mul_ps(_mm512_maskz_loadu_ps(_tm, &twp[144]), _mm512_permute_ps(z9, 0xB1)));
        const __m512 z12 = _mm512_fmadd_ps(_mm512_maskz_loadu_ps(_tm, &twp[160]), z11, _mm512_mul_ps(_mm512_maskz_loadu_ps(_tm, &twp[176]), _mm512_permute_ps(z11, 0xB1)));
        const __m512 z14 = _mm512_fmadd_ps(_mm512_maskz_loadu_ps(_tm, &twp[192]), z13, _mm512_mul_ps(_mm512_maskz_loadu_ps(_tm, &twp[208]), _mm512_permute_ps(z13, 0xB1)));
        const __m512 z16 = _mm512_fmadd_ps(_mm512_maskz_loadu_ps(_tm, &twp[224]), z15, _mm512_mul_ps(_mm512_maskz_loadu_ps(_tm, &twp[240]), _mm512_permute_ps(z15, 0xB1)));
        const __m512 z18 = _mm512_fmadd_ps(_mm512_maskz_loadu_ps(_tm, &twp[256]), z17, _mm512_mul_ps(_mm512_maskz_loadu_ps(_tm, &twp[272]), _mm512_permute_ps(z17, 0xB1)));
        const __m512 z20 = _mm512_fmadd_ps(_mm512_maskz_loadu_ps(_tm, &twp[288]), z19, _mm512_mul_ps(_mm512_maskz_loadu_ps(_tm, &twp[304]), _mm512_permute_ps(z19, 0xB1)));
        const __m512 z22 = _mm512_fmadd_ps(_mm512_maskz_loadu_ps(_tm, &twp[320]), z21, _mm512_mul_ps(_mm512_maskz_loadu_ps(_tm, &twp[336]), _mm512_permute_ps(z21, 0xB1)));
        const __m512 z24 = _mm512_fmadd_ps(_mm512_maskz_loadu_ps(_tm, &twp[352]), z23, _mm512_mul_ps(_mm512_maskz_loadu_ps(_tm, &twp[368]), _mm512_permute_ps(z23, 0xB1)));
        const __m512 z26 = _mm512_fmadd_ps(_mm512_maskz_loadu_ps(_tm, &twp[384]), z25, _mm512_mul_ps(_mm512_maskz_loadu_ps(_tm, &twp[400]), _mm512_permute_ps(z25, 0xB1)));
        const __m512 z28 = _mm512_fmadd_ps(_mm512_maskz_loadu_ps(_tm, &twp[416]), z27, _mm512_mul_ps(_mm512_maskz_loadu_ps(_tm, &twp[432]), _mm512_permute_ps(z27, 0xB1)));
        const __m512 z30 = _mm512_fmadd_ps(_mm512_maskz_loadu_ps(_tm, &twp[448]), z29, _mm512_mul_ps(_mm512_maskz_loadu_ps(_tm, &twp[464]), _mm512_permute_ps(z29, 0xB1)));
        const __m512 z32 = _mm512_fmadd_ps(_mm512_maskz_loadu_ps(_tm, &twp[480]), z31, _mm512_mul_ps(_mm512_maskz_loadu_ps(_tm, &twp[496]), _mm512_permute_ps(z31, 0xB1)));
        const __m512 z63 = _mm512_fnmadd_ps(z32, _ZW0_c, z0);
        const __m512 z64 = _mm512_add_ps(z0, z32);
        const __m512 z34 = _mm512_fmadd_ps(_mm512_maskz_loadu_ps(_tm, &twp[512]), z33, _mm512_mul_ps(_mm512_maskz_loadu_ps(_tm, &twp[528]), _mm512_permute_ps(z33, 0xB1)));
        const __m512 z151 = _mm512_fmadd_ps(z34, _ZW0_c, z2);
        const __m512 z150 = _mm512_sub_ps(z2, z34);
        const __m512 z36 = _mm512_fmadd_ps(_mm512_maskz_loadu_ps(_tm, &twp[544]), z35, _mm512_mul_ps(_mm512_maskz_loadu_ps(_tm, &twp[560]), _mm512_permute_ps(z35, 0xB1)));
        const __m512 z95 = _mm512_fmadd_ps(z36, _ZW0_c, z4);
        const __m512 z94 = _mm512_sub_ps(z4, z36);
        const __m512 z38 = _mm512_fmadd_ps(_mm512_maskz_loadu_ps(_tm, &twp[576]), z37, _mm512_mul_ps(_mm512_maskz_loadu_ps(_tm, &twp[592]), _mm512_permute_ps(z37, 0xB1)));
        const __m512 z182 = _mm512_fmadd_ps(z38, _ZW0_c, z6);
        const __m512 z181 = _mm512_sub_ps(z6, z38);
        const __m512 z40 = _mm512_fmadd_ps(_mm512_maskz_loadu_ps(_tm, &twp[608]), z39, _mm512_mul_ps(_mm512_maskz_loadu_ps(_tm, &twp[624]), _mm512_permute_ps(z39, 0xB1)));
        const __m512 z72 = _mm512_fnmadd_ps(z40, _ZW0_c, z8);
        const __m512 z73 = _mm512_add_ps(z8, z40);
        const __m512 z42 = _mm512_fmadd_ps(_mm512_maskz_loadu_ps(_tm, &twp[640]), z41, _mm512_mul_ps(_mm512_maskz_loadu_ps(_tm, &twp[656]), _mm512_permute_ps(z41, 0xB1)));
        const __m512 z159 = _mm512_fnmadd_ps(z42, _ZW0_c, z10);
        const __m512 z160 = _mm512_add_ps(z10, z42);
        const __m512 z44 = _mm512_fmadd_ps(_mm512_maskz_loadu_ps(_tm, &twp[672]), z43, _mm512_mul_ps(_mm512_maskz_loadu_ps(_tm, &twp[688]), _mm512_permute_ps(z43, 0xB1)));
        const __m512 z103 = _mm512_fnmadd_ps(z44, _ZW0_c, z12);
        const __m512 z104 = _mm512_add_ps(z12, z44);
        const __m512 z46 = _mm512_fmadd_ps(_mm512_maskz_loadu_ps(_tm, &twp[704]), z45, _mm512_mul_ps(_mm512_maskz_loadu_ps(_tm, &twp[720]), _mm512_permute_ps(z45, 0xB1)));
        const __m512 z190 = _mm512_fnmadd_ps(z46, _ZW0_c, z14);
        const __m512 z191 = _mm512_add_ps(z14, z46);
        const __m512 z48 = _mm512_fmadd_ps(_mm512_maskz_loadu_ps(_tm, &twp[736]), z47, _mm512_mul_ps(_mm512_maskz_loadu_ps(_tm, &twp[752]), _mm512_permute_ps(z47, 0xB1)));
        const __m512 z65 = _mm512_fnmadd_ps(z48, _ZW0_c, z16);
        const __m512 z66 = _mm512_add_ps(z16, z48);
        const __m512 z67 = _mm512_fnmadd_ps(z66, _ZW0_c, z64);
        const __m512 z68 = _mm512_add_ps(z64, z66);
        const __m512 z70 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z65, 0xB1), z63);
        const __m512 z71 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z65, 0xB1), z63);
        const __m512 z50 = _mm512_fmadd_ps(_mm512_maskz_loadu_ps(_tm, &twp[768]), z49, _mm512_mul_ps(_mm512_maskz_loadu_ps(_tm, &twp[784]), _mm512_permute_ps(z49, 0xB1)));
        const __m512 z152 = _mm512_fnmadd_ps(z50, _ZW0_c, z18);
        const __m512 z153 = _mm512_add_ps(z18, z50);
        const __m512 z155 = _mm512_fmadd_ps(z153, _ZW0_c, z151);
        const __m512 z154 = _mm512_sub_ps(z151, z153);
        const __m512 z157 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z152, 0xB1), z150);
        const __m512 z158 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z152, 0xB1), z150);
        const __m512 z52 = _mm512_fmadd_ps(_mm512_maskz_loadu_ps(_tm, &twp[800]), z51, _mm512_mul_ps(_mm512_maskz_loadu_ps(_tm, &twp[816]), _mm512_permute_ps(z51, 0xB1)));
        const __m512 z96 = _mm512_fnmadd_ps(z52, _ZW0_c, z20);
        const __m512 z97 = _mm512_add_ps(z20, z52);
        const __m512 z98 = _mm512_fnmadd_ps(z97, _ZW0_c, z95);
        const __m512 z99 = _mm512_add_ps(z95, z97);
        const __m512 z101 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z96, 0xB1), z94);
        const __m512 z102 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z96, 0xB1), z94);
        const __m512 z54 = _mm512_fmadd_ps(_mm512_maskz_loadu_ps(_tm, &twp[832]), z53, _mm512_mul_ps(_mm512_maskz_loadu_ps(_tm, &twp[848]), _mm512_permute_ps(z53, 0xB1)));
        const __m512 z183 = _mm512_fnmadd_ps(z54, _ZW0_c, z22);
        const __m512 z184 = _mm512_add_ps(z22, z54);
        const __m512 z185 = _mm512_fnmadd_ps(z184, _ZW0_c, z182);
        const __m512 z186 = _mm512_add_ps(z182, z184);
        const __m512 z188 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z183, 0xB1), z181);
        const __m512 z189 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z183, 0xB1), z181);
        const __m512 z56 = _mm512_fmadd_ps(_mm512_maskz_loadu_ps(_tm, &twp[864]), z55, _mm512_mul_ps(_mm512_maskz_loadu_ps(_tm, &twp[880]), _mm512_permute_ps(z55, 0xB1)));
        const __m512 z74 = _mm512_fnmadd_ps(z56, _ZW0_c, z24);
        const __m512 z75 = _mm512_add_ps(z24, z56);
        const __m512 z79 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z74, 0xB1), z72);
        const __m512 z80 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z74, 0xB1), z72);
        const __m512 z76 = _mm512_fnmadd_ps(z75, _ZW0_c, z73);
        const __m512 z90 = _mm512_xor_ps(_mm512_permute_ps(z79, 0xB1), _M_IM);
        const __m512 z77 = _mm512_add_ps(z73, z75);
        const __m512 z84 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z80, 0xB1), z80);
        const __m512 z91 = _mm512_fnmadd_ps(z79, _ZW0_c, z90);
        const __m512 z81 = _mm512_sub_ps(z68, z77);
        const __m512 z82 = _mm512_fmadd_ps(z77, _ZW0_c, z68);
        const __m512 z85 = _mm512_fnmadd_ps(_mm512_set1_ps(0.707106769f), z84, z71);
        const __m512 z86 = _mm512_fmadd_ps(_mm512_set1_ps(0.707106769f), z84, z71);
        const __m512 z88 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z76, 0xB1), z67);
        const __m512 z89 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z76, 0xB1), z67);
        const __m512 z92 = _mm512_fnmadd_ps(_mm512_set1_ps(0.707106769f), z91, z70);
        const __m512 z93 = _mm512_fmadd_ps(_mm512_set1_ps(0.707106769f), z91, z70);
        const __m512 z58 = _mm512_fmadd_ps(_mm512_maskz_loadu_ps(_tm, &twp[896]), z57, _mm512_mul_ps(_mm512_maskz_loadu_ps(_tm, &twp[912]), _mm512_permute_ps(z57, 0xB1)));
        const __m512 z161 = _mm512_sub_ps(z26, z58);
        const __m512 z162 = _mm512_fmadd_ps(z58, _ZW0_c, z26);
        const __m512 z166 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z161, 0xB1), z159);
        const __m512 z167 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z161, 0xB1), z159);
        const __m512 z163 = _mm512_sub_ps(z160, z162);
        const __m512 z164 = _mm512_fmadd_ps(z162, _ZW0_c, z160);
        const __m512 z177 = _mm512_xor_ps(_mm512_permute_ps(z166, 0xB1), _M_IM);
        const __m512 z168 = _mm512_sub_ps(z155, z164);
        const __m512 z171 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z167, 0xB1), z167);
        const __m512 z178 = _mm512_fnmadd_ps(z166, _ZW0_c, z177);
        const __m512 z169 = _mm512_add_ps(z155, z164);
        const __m512 z172 = _mm512_fnmadd_ps(_mm512_set1_ps(0.707106769f), z171, z158);
        const __m512 z173 = _mm512_fmadd_ps(_mm512_set1_ps(0.707106769f), z171, z158);
        const __m512 z175 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z163, 0xB1), z154);
        const __m512 z176 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z163, 0xB1), z154);
        const __m512 z179 = _mm512_fnmadd_ps(_mm512_set1_ps(0.707106769f), z178, z157);
        const __m512 z180 = _mm512_fmadd_ps(_mm512_set1_ps(0.707106769f), z178, z157);
        const __m512 z60 = _mm512_fmadd_ps(_mm512_maskz_loadu_ps(_tm, &twp[928]), z59, _mm512_mul_ps(_mm512_maskz_loadu_ps(_tm, &twp[944]), _mm512_permute_ps(z59, 0xB1)));
        const __m512 z105 = _mm512_fnmadd_ps(z60, _ZW0_c, z28);
        const __m512 z106 = _mm512_add_ps(z28, z60);
        const __m512 z107 = _mm512_fnmadd_ps(z106, _ZW0_c, z104);
        const __m512 z110 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z105, 0xB1), z103);
        const __m512 z111 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z105, 0xB1), z103);
        const __m512 z121 = _mm512_xor_ps(_mm512_permute_ps(z110, 0xB1), _M_IM);
        const __m512 z108 = _mm512_add_ps(z104, z106);
        const __m512 z115 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z111, 0xB1), z111);
        const __m512 z119 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z107, 0xB1), z98);
        const __m512 z120 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z107, 0xB1), z98);
        const __m512 z122 = _mm512_fnmadd_ps(z110, _ZW0_c, z121);
        const __m512 z112 = _mm512_sub_ps(z99, z108);
        const __m512 z116 = _mm512_fnmadd_ps(_mm512_set1_ps(0.707106769f), z115, z102);
        const __m512 z117 = _mm512_fmadd_ps(_mm512_set1_ps(0.707106769f), z115, z102);
        const __m512 z123 = _mm512_fnmadd_ps(_mm512_set1_ps(0.707106769f), z122, z101);
        const __m512 z124 = _mm512_fmadd_ps(_mm512_set1_ps(0.707106769f), z122, z101);
        const __m512 z143 = _mm512_xor_ps(_mm512_permute_ps(z119, 0xB1), _M_IM);
        const __m512 z113 = _mm512_fmadd_ps(z108, _ZW0_c, z99);
        const __m512 z127 = _mm512_fmadd_ps(_ZW2_c, z117, _mm512_mul_ps(_ZW2_s, _mm512_permute_ps(z117, 0xB1)));
        const __m512 z134 = _mm512_fmadd_ps(_ZW5_c, z124, _mm512_mul_ps(_ZW5_s, _mm512_permute_ps(z124, 0xB1)));
        const __m512 z140 = _mm512_fmadd_ps(_ZW9_c, z116, _mm512_mul_ps(_ZW9_s, _mm512_permute_ps(z116, 0xB1)));
        const __m512 z147 = _mm512_fmadd_ps(_ZW13_c, z123, _mm512_mul_ps(_ZW13_s, _mm512_permute_ps(z123, 0xB1)));
        const __m512 z131 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z120, 0xB1), z120);
        const __m512 z144 = _mm512_sub_ps(z143, z119);
        const __m512 z125 = _mm512_fnmadd_ps(z113, _ZW0_c, z82);
        const __m512 z126 = _mm512_add_ps(z82, z113);
        const __m512 z128 = _mm512_fnmadd_ps(z127, _ZW0_c, z86);
        const __m512 z129 = _mm512_add_ps(z86, z127);
        const __m512 z132 = _mm512_fnmadd_ps(_mm512_set1_ps(0.707106769f), z131, z89);
        const __m512 z133 = _mm512_fmadd_ps(_mm512_set1_ps(0.707106769f), z131, z89);
        const __m512 z135 = _mm512_fnmadd_ps(z134, _ZW0_c, z93);
        const __m512 z136 = _mm512_add_ps(z93, z134);
        const __m512 z138 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z112, 0xB1), z81);
        const __m512 z139 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z112, 0xB1), z81);
        const __m512 z141 = _mm512_fnmadd_ps(z140, _ZW0_c, z85);
        const __m512 z142 = _mm512_add_ps(z85, z140);
        const __m512 z145 = _mm512_fnmadd_ps(_mm512_set1_ps(0.707106769f), z144, z88);
        const __m512 z146 = _mm512_fmadd_ps(_mm512_set1_ps(0.707106769f), z144, z88);
        const __m512 z148 = _mm512_fnmadd_ps(z147, _ZW0_c, z92);
        const __m512 z149 = _mm512_add_ps(z92, z147);
        const __m512 z62 = _mm512_fmadd_ps(_mm512_maskz_loadu_ps(_tm, &twp[960]), z61, _mm512_mul_ps(_mm512_maskz_loadu_ps(_tm, &twp[976]), _mm512_permute_ps(z61, 0xB1)));
        const __m512 z192 = _mm512_fnmadd_ps(z62, _ZW0_c, z30);
        const __m512 z193 = _mm512_add_ps(z30, z62);
        const __m512 z194 = _mm512_fnmadd_ps(z193, _ZW0_c, z191);
        const __m512 z197 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z192, 0xB1), z190);
        const __m512 z198 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z192, 0xB1), z190);
        const __m512 z195 = _mm512_add_ps(z191, z193);
        const __m512 z208 = _mm512_xor_ps(_mm512_permute_ps(z197, 0xB1), _M_IM);
        const __m512 z199 = _mm512_fnmadd_ps(z195, _ZW0_c, z186);
        const __m512 z202 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z198, 0xB1), z198);
        const __m512 z206 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z194, 0xB1), z185);
        const __m512 z207 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z194, 0xB1), z185);
        const __m512 z209 = _mm512_sub_ps(z208, z197);
        const __m512 z203 = _mm512_fnmadd_ps(_mm512_set1_ps(0.707106769f), z202, z189);
        const __m512 z204 = _mm512_fmadd_ps(_mm512_set1_ps(0.707106769f), z202, z189);
        const __m512 z210 = _mm512_fnmadd_ps(_mm512_set1_ps(0.707106769f), z209, z188);
        const __m512 z211 = _mm512_fmadd_ps(_mm512_set1_ps(0.707106769f), z209, z188);
        const __m512 z230 = _mm512_xor_ps(_mm512_permute_ps(z206, 0xB1), _M_IM);
        const __m512 z200 = _mm512_fmadd_ps(z195, _ZW0_c, z186);
        const __m512 z214 = _mm512_fmadd_ps(_ZW2_c, z204, _mm512_mul_ps(_ZW2_s, _mm512_permute_ps(z204, 0xB1)));
        const __m512 z221 = _mm512_fmadd_ps(_ZW5_c, z211, _mm512_mul_ps(_ZW5_s, _mm512_permute_ps(z211, 0xB1)));
        const __m512 z227 = _mm512_fmadd_ps(_ZW9_c, z203, _mm512_mul_ps(_ZW9_s, _mm512_permute_ps(z203, 0xB1)));
        const __m512 z234 = _mm512_fmadd_ps(_ZW13_c, z210, _mm512_mul_ps(_ZW13_s, _mm512_permute_ps(z210, 0xB1)));
        const __m512 z218 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z207, 0xB1), z207);
        const __m512 z225 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z199, 0xB1), z168);
        const __m512 z226 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z199, 0xB1), z168);
        const __m512 z231 = _mm512_sub_ps(z230, z206);
        const __m512 z212 = _mm512_fnmadd_ps(z200, _ZW0_c, z169);
        const __m512 z215 = _mm512_sub_ps(z173, z214);
        const __m512 z216 = _mm512_fmadd_ps(z214, _ZW0_c, z173);
        const __m512 z219 = _mm512_fnmadd_ps(_mm512_set1_ps(0.707106769f), z218, z176);
        const __m512 z220 = _mm512_fmadd_ps(_mm512_set1_ps(0.707106769f), z218, z176);
        const __m512 z222 = _mm512_sub_ps(z180, z221);
        const __m512 z223 = _mm512_fmadd_ps(z221, _ZW0_c, z180);
        const __m512 z228 = _mm512_sub_ps(z172, z227);
        const __m512 z229 = _mm512_fmadd_ps(z227, _ZW0_c, z172);
        const __m512 z232 = _mm512_fnmadd_ps(_mm512_set1_ps(0.707106769f), z231, z175);
        const __m512 z233 = _mm512_fmadd_ps(_mm512_set1_ps(0.707106769f), z231, z175);
        const __m512 z235 = _mm512_sub_ps(z179, z234);
        const __m512 z236 = _mm512_fmadd_ps(z234, _ZW0_c, z179);
        const __m512 z273 = _mm512_xor_ps(_mm512_permute_ps(z225, 0xB1), _M_IM);
        const __m512 z213 = _mm512_add_ps(z169, z200);
        const __m512 z237 = _mm512_fnmadd_ps(z213, _ZW0_c, z126);
        const __m512 z238 = _mm512_add_ps(z126, z213);
        const __m512 z239 = _mm512_fmadd_ps(_ZW1_c, z216, _mm512_mul_ps(_ZW1_s, _mm512_permute_ps(z216, 0xB1)));
        const __m512 z240 = _mm512_fnmadd_ps(z239, _ZW0_c, z129);
        const __m512 z241 = _mm512_add_ps(z129, z239);
        const __m512 z242 = _mm512_fmadd_ps(_ZW2_c, z220, _mm512_mul_ps(_ZW2_s, _mm512_permute_ps(z220, 0xB1)));
        const __m512 z243 = _mm512_fnmadd_ps(z242, _ZW0_c, z133);
        const __m512 z244 = _mm512_add_ps(z133, z242);
        const __m512 z245 = _mm512_fmadd_ps(_ZW3_c, z223, _mm512_mul_ps(_ZW3_s, _mm512_permute_ps(z223, 0xB1)));
        const __m512 z246 = _mm512_fnmadd_ps(z245, _ZW0_c, z136);
        const __m512 z247 = _mm512_add_ps(z136, z245);
        const __m512 z252 = _mm512_fmadd_ps(_ZW8_c, z229, _mm512_mul_ps(_ZW8_s, _mm512_permute_ps(z229, 0xB1)));
        const __m512 z253 = _mm512_fnmadd_ps(z252, _ZW0_c, z142);
        const __m512 z254 = _mm512_add_ps(z142, z252);
        const __m512 z255 = _mm512_fmadd_ps(_ZW5_c, z233, _mm512_mul_ps(_ZW5_s, _mm512_permute_ps(z233, 0xB1)));
        const __m512 z256 = _mm512_fnmadd_ps(z255, _ZW0_c, z146);
        const __m512 z257 = _mm512_add_ps(z146, z255);
        const __m512 z258 = _mm512_fmadd_ps(_ZW12_c, z236, _mm512_mul_ps(_ZW12_s, _mm512_permute_ps(z236, 0xB1)));
        const __m512 z259 = _mm512_fnmadd_ps(z258, _ZW0_c, z149);
        const __m512 z260 = _mm512_add_ps(z149, z258);
        const __m512 z262 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z212, 0xB1), z125);
        const __m512 z263 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z212, 0xB1), z125);
        const __m512 z264 = _mm512_fmadd_ps(_ZW6_c, z215, _mm512_mul_ps(_ZW6_s, _mm512_permute_ps(z215, 0xB1)));
        const __m512 z265 = _mm512_fnmadd_ps(z264, _ZW0_c, z128);
        const __m512 z266 = _mm512_add_ps(z128, z264);
        const __m512 z267 = _mm512_fmadd_ps(_ZW9_c, z219, _mm512_mul_ps(_ZW9_s, _mm512_permute_ps(z219, 0xB1)));
        const __m512 z268 = _mm512_fnmadd_ps(z267, _ZW0_c, z132);
        const __m512 z269 = _mm512_add_ps(z132, z267);
        const __m512 z270 = _mm512_fmadd_ps(_ZW15_c, z222, _mm512_mul_ps(_ZW15_s, _mm512_permute_ps(z222, 0xB1)));
        const __m512 z271 = _mm512_fnmadd_ps(z270, _ZW0_c, z135);
        const __m512 z272 = _mm512_add_ps(z135, z270);
        const __m512 z277 = _mm512_fmadd_ps(_ZW16_c, z228, _mm512_mul_ps(_ZW16_s, _mm512_permute_ps(z228, 0xB1)));
        const __m512 z278 = _mm512_fnmadd_ps(z277, _ZW0_c, z141);
        const __m512 z279 = _mm512_add_ps(z141, z277);
        const __m512 z280 = _mm512_fmadd_ps(_ZW13_c, z232, _mm512_mul_ps(_ZW13_s, _mm512_permute_ps(z232, 0xB1)));
        const __m512 z281 = _mm512_fnmadd_ps(z280, _ZW0_c, z145);
        const __m512 z282 = _mm512_add_ps(z145, z280);
        const __m512 z283 = _mm512_fmadd_ps(_ZW10_c, z235, _mm512_mul_ps(_ZW10_s, _mm512_permute_ps(z235, 0xB1)));
        const __m512 z284 = _mm512_fnmadd_ps(z283, _ZW0_c, z148);
        const __m512 z285 = _mm512_add_ps(z148, z283);
        const __m512 z249 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z226, 0xB1), z226);
        const __m512 z250 = _mm512_fnmadd_ps(_mm512_set1_ps(0.707106769f), z249, z139);
        const __m512 z251 = _mm512_fmadd_ps(_mm512_set1_ps(0.707106769f), z249, z139);
        const __m512 z274 = _mm512_fnmadd_ps(z225, _ZW0_c, z273);
        const __m512 z275 = _mm512_fnmadd_ps(_mm512_set1_ps(0.707106769f), z274, z138);
        const __m512 z276 = _mm512_fmadd_ps(_mm512_set1_ps(0.707106769f), z274, z138);
        _mm512_mask_storeu_ps(&zout[2*((size_t)0*OLs + k)], _tm, z238);
        _mm512_mask_storeu_ps(&zout[2*((size_t)1*OLs + k)], _tm, z241);
        _mm512_mask_storeu_ps(&zout[2*((size_t)2*OLs + k)], _tm, z244);
        _mm512_mask_storeu_ps(&zout[2*((size_t)3*OLs + k)], _tm, z247);
        _mm512_mask_storeu_ps(&zout[2*((size_t)4*OLs + k)], _tm, z251);
        _mm512_mask_storeu_ps(&zout[2*((size_t)5*OLs + k)], _tm, z254);
        _mm512_mask_storeu_ps(&zout[2*((size_t)6*OLs + k)], _tm, z257);
        _mm512_mask_storeu_ps(&zout[2*((size_t)7*OLs + k)], _tm, z260);
        _mm512_mask_storeu_ps(&zout[2*((size_t)8*OLs + k)], _tm, z263);
        _mm512_mask_storeu_ps(&zout[2*((size_t)9*OLs + k)], _tm, z266);
        _mm512_mask_storeu_ps(&zout[2*((size_t)10*OLs + k)], _tm, z269);
        _mm512_mask_storeu_ps(&zout[2*((size_t)11*OLs + k)], _tm, z272);
        _mm512_mask_storeu_ps(&zout[2*((size_t)12*OLs + k)], _tm, z276);
        _mm512_mask_storeu_ps(&zout[2*((size_t)13*OLs + k)], _tm, z279);
        _mm512_mask_storeu_ps(&zout[2*((size_t)14*OLs + k)], _tm, z282);
        _mm512_mask_storeu_ps(&zout[2*((size_t)15*OLs + k)], _tm, z285);
        _mm512_mask_storeu_ps(&zout[2*((size_t)16*OLs + k)], _tm, z237);
        _mm512_mask_storeu_ps(&zout[2*((size_t)17*OLs + k)], _tm, z240);
        _mm512_mask_storeu_ps(&zout[2*((size_t)18*OLs + k)], _tm, z243);
        _mm512_mask_storeu_ps(&zout[2*((size_t)19*OLs + k)], _tm, z246);
        _mm512_mask_storeu_ps(&zout[2*((size_t)20*OLs + k)], _tm, z250);
        _mm512_mask_storeu_ps(&zout[2*((size_t)21*OLs + k)], _tm, z253);
        _mm512_mask_storeu_ps(&zout[2*((size_t)22*OLs + k)], _tm, z256);
        _mm512_mask_storeu_ps(&zout[2*((size_t)23*OLs + k)], _tm, z259);
        _mm512_mask_storeu_ps(&zout[2*((size_t)24*OLs + k)], _tm, z262);
        _mm512_mask_storeu_ps(&zout[2*((size_t)25*OLs + k)], _tm, z265);
        _mm512_mask_storeu_ps(&zout[2*((size_t)26*OLs + k)], _tm, z268);
        _mm512_mask_storeu_ps(&zout[2*((size_t)27*OLs + k)], _tm, z271);
        _mm512_mask_storeu_ps(&zout[2*((size_t)28*OLs + k)], _tm, z275);
        _mm512_mask_storeu_ps(&zout[2*((size_t)29*OLs + k)], _tm, z278);
        _mm512_mask_storeu_ps(&zout[2*((size_t)30*OLs + k)], _tm, z281);
        _mm512_mask_storeu_ps(&zout[2*((size_t)31*OLs + k)], _tm, z284);
    }
}
