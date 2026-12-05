/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix32_z_n1b48_bwd_avx512_f32 - a 32-point backward DFT on interleaved complex data, without
 * twiddles.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   For each of `count` columns k: the backward DFT of the 32 values zin[2*(l*Ls + k)], l =
 *   0..31. Output p of column k goes to zout[2*(p*OLs + k)]. The backward DFT is not normalized.
 *   No twiddle table: tw_re and tw_im are not used. zout may be zin: an iteration loads all its
 *   inputs before it stores.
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
 *   arithmetic             212: 53 add/sub, 20 mul, 135 fused multiply-add, 4 sign flips
 *   shuffles               70
 *   loads / stores         64 / 64
 *   values alive at once   10 at most, in the order written
 *   stack, GCC 16.2 -O3    52 stores, 63 reads (whole function, widest registers, S[] included)
 *
 * Made by
 *   gen_radix.exe 32 --cil-n1 --cil-blocked --cil-split 4.8 --cil-form-tag --cil-port 50 --cil-bwd --isa avx512_f32 --uarch sapphire_rapids_avx512 --emit-c
 */
#include <immintrin.h>
#include <stddef.h>

static const __m512 _M_RE = { -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f };  /* negate re lanes: x*(+i) */
static const __m512 _ZW0_c = { 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f };
static const __m512 _ZW0_s = { -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f };
static const __m512 _ZW1_c = { 0.980785251f, 0.980785251f, 0.980785251f, 0.980785251f, 0.980785251f, 0.980785251f, 0.980785251f, 0.980785251f, 0.980785251f, 0.980785251f, 0.980785251f, 0.980785251f, 0.980785251f, 0.980785251f, 0.980785251f, 0.980785251f };
static const __m512 _ZW1_s = { -0.195090324f, 0.195090324f, -0.195090324f, 0.195090324f, -0.195090324f, 0.195090324f, -0.195090324f, 0.195090324f, -0.195090324f, 0.195090324f, -0.195090324f, 0.195090324f, -0.195090324f, 0.195090324f, -0.195090324f, 0.195090324f };
static const __m512 _ZW10_c = { -0.980785251f, -0.980785251f, -0.980785251f, -0.980785251f, -0.980785251f, -0.980785251f, -0.980785251f, -0.980785251f, -0.980785251f, -0.980785251f, -0.980785251f, -0.980785251f, -0.980785251f, -0.980785251f, -0.980785251f, -0.980785251f };
static const __m512 _ZW10_s = { -0.195090324f, 0.195090324f, -0.195090324f, 0.195090324f, -0.195090324f, 0.195090324f, -0.195090324f, 0.195090324f, -0.195090324f, 0.195090324f, -0.195090324f, 0.195090324f, -0.195090324f, 0.195090324f, -0.195090324f, 0.195090324f };
static const __m512 _ZW11_c = { -0.923879504f, -0.923879504f, -0.923879504f, -0.923879504f, -0.923879504f, -0.923879504f, -0.923879504f, -0.923879504f, -0.923879504f, -0.923879504f, -0.923879504f, -0.923879504f, -0.923879504f, -0.923879504f, -0.923879504f, -0.923879504f };
static const __m512 _ZW11_s = { 0.382683426f, -0.382683426f, 0.382683426f, -0.382683426f, 0.382683426f, -0.382683426f, 0.382683426f, -0.382683426f, 0.382683426f, -0.382683426f, 0.382683426f, -0.382683426f, 0.382683426f, -0.382683426f, 0.382683426f, -0.382683426f };
static const __m512 _ZW12_c = { 0.195090324f, 0.195090324f, 0.195090324f, 0.195090324f, 0.195090324f, 0.195090324f, 0.195090324f, 0.195090324f, 0.195090324f, 0.195090324f, 0.195090324f, 0.195090324f, 0.195090324f, 0.195090324f, 0.195090324f, 0.195090324f };
static const __m512 _ZW12_s = { -0.980785251f, 0.980785251f, -0.980785251f, 0.980785251f, -0.980785251f, 0.980785251f, -0.980785251f, 0.980785251f, -0.980785251f, 0.980785251f, -0.980785251f, 0.980785251f, -0.980785251f, 0.980785251f, -0.980785251f, 0.980785251f };
static const __m512 _ZW13_c = { -0.923879504f, -0.923879504f, -0.923879504f, -0.923879504f, -0.923879504f, -0.923879504f, -0.923879504f, -0.923879504f, -0.923879504f, -0.923879504f, -0.923879504f, -0.923879504f, -0.923879504f, -0.923879504f, -0.923879504f, -0.923879504f };
static const __m512 _ZW13_s = { -0.382683426f, 0.382683426f, -0.382683426f, 0.382683426f, -0.382683426f, 0.382683426f, -0.382683426f, 0.382683426f, -0.382683426f, 0.382683426f, -0.382683426f, 0.382683426f, -0.382683426f, 0.382683426f, -0.382683426f, 0.382683426f };
static const __m512 _ZW14_c = { -0.555570245f, -0.555570245f, -0.555570245f, -0.555570245f, -0.555570245f, -0.555570245f, -0.555570245f, -0.555570245f, -0.555570245f, -0.555570245f, -0.555570245f, -0.555570245f, -0.555570245f, -0.555570245f, -0.555570245f, -0.555570245f };
static const __m512 _ZW14_s = { 0.831469595f, -0.831469595f, 0.831469595f, -0.831469595f, 0.831469595f, -0.831469595f, 0.831469595f, -0.831469595f, 0.831469595f, -0.831469595f, 0.831469595f, -0.831469595f, 0.831469595f, -0.831469595f, 0.831469595f, -0.831469595f };
static const __m512 _ZW15_c = { -0.555570245f, -0.555570245f, -0.555570245f, -0.555570245f, -0.555570245f, -0.555570245f, -0.555570245f, -0.555570245f, -0.555570245f, -0.555570245f, -0.555570245f, -0.555570245f, -0.555570245f, -0.555570245f, -0.555570245f, -0.555570245f };
static const __m512 _ZW15_s = { -0.831469595f, 0.831469595f, -0.831469595f, 0.831469595f, -0.831469595f, 0.831469595f, -0.831469595f, 0.831469595f, -0.831469595f, 0.831469595f, -0.831469595f, 0.831469595f, -0.831469595f, 0.831469595f, -0.831469595f, 0.831469595f };
static const __m512 _ZW16_c = { -0.831469595f, -0.831469595f, -0.831469595f, -0.831469595f, -0.831469595f, -0.831469595f, -0.831469595f, -0.831469595f, -0.831469595f, -0.831469595f, -0.831469595f, -0.831469595f, -0.831469595f, -0.831469595f, -0.831469595f, -0.831469595f };
static const __m512 _ZW16_s = { -0.555570245f, 0.555570245f, -0.555570245f, 0.555570245f, -0.555570245f, 0.555570245f, -0.555570245f, 0.555570245f, -0.555570245f, 0.555570245f, -0.555570245f, 0.555570245f, -0.555570245f, 0.555570245f, -0.555570245f, 0.555570245f };
static const __m512 _ZW2_c = { 0.923879504f, 0.923879504f, 0.923879504f, 0.923879504f, 0.923879504f, 0.923879504f, 0.923879504f, 0.923879504f, 0.923879504f, 0.923879504f, 0.923879504f, 0.923879504f, 0.923879504f, 0.923879504f, 0.923879504f, 0.923879504f };
static const __m512 _ZW2_s = { -0.382683426f, 0.382683426f, -0.382683426f, 0.382683426f, -0.382683426f, 0.382683426f, -0.382683426f, 0.382683426f, -0.382683426f, 0.382683426f, -0.382683426f, 0.382683426f, -0.382683426f, 0.382683426f, -0.382683426f, 0.382683426f };
static const __m512 _ZW3_c = { 0.831469595f, 0.831469595f, 0.831469595f, 0.831469595f, 0.831469595f, 0.831469595f, 0.831469595f, 0.831469595f, 0.831469595f, 0.831469595f, 0.831469595f, 0.831469595f, 0.831469595f, 0.831469595f, 0.831469595f, 0.831469595f };
static const __m512 _ZW3_s = { -0.555570245f, 0.555570245f, -0.555570245f, 0.555570245f, -0.555570245f, 0.555570245f, -0.555570245f, 0.555570245f, -0.555570245f, 0.555570245f, -0.555570245f, 0.555570245f, -0.555570245f, 0.555570245f, -0.555570245f, 0.555570245f };
static const __m512 _ZW4_c = { 0.707106769f, 0.707106769f, 0.707106769f, 0.707106769f, 0.707106769f, 0.707106769f, 0.707106769f, 0.707106769f, 0.707106769f, 0.707106769f, 0.707106769f, 0.707106769f, 0.707106769f, 0.707106769f, 0.707106769f, 0.707106769f };
static const __m512 _ZW4_s = { -0.707106769f, 0.707106769f, -0.707106769f, 0.707106769f, -0.707106769f, 0.707106769f, -0.707106769f, 0.707106769f, -0.707106769f, 0.707106769f, -0.707106769f, 0.707106769f, -0.707106769f, 0.707106769f, -0.707106769f, 0.707106769f };
static const __m512 _ZW5_c = { 0.382683426f, 0.382683426f, 0.382683426f, 0.382683426f, 0.382683426f, 0.382683426f, 0.382683426f, 0.382683426f, 0.382683426f, 0.382683426f, 0.382683426f, 0.382683426f, 0.382683426f, 0.382683426f, 0.382683426f, 0.382683426f };
static const __m512 _ZW5_s = { -0.923879504f, 0.923879504f, -0.923879504f, 0.923879504f, -0.923879504f, 0.923879504f, -0.923879504f, 0.923879504f, -0.923879504f, 0.923879504f, -0.923879504f, 0.923879504f, -0.923879504f, 0.923879504f, -0.923879504f, 0.923879504f };
static const __m512 _ZW6_c = { -0.195090324f, -0.195090324f, -0.195090324f, -0.195090324f, -0.195090324f, -0.195090324f, -0.195090324f, -0.195090324f, -0.195090324f, -0.195090324f, -0.195090324f, -0.195090324f, -0.195090324f, -0.195090324f, -0.195090324f, -0.195090324f };
static const __m512 _ZW6_s = { -0.980785251f, 0.980785251f, -0.980785251f, 0.980785251f, -0.980785251f, 0.980785251f, -0.980785251f, 0.980785251f, -0.980785251f, 0.980785251f, -0.980785251f, 0.980785251f, -0.980785251f, 0.980785251f, -0.980785251f, 0.980785251f };
static const __m512 _ZW7_c = { -0.707106769f, -0.707106769f, -0.707106769f, -0.707106769f, -0.707106769f, -0.707106769f, -0.707106769f, -0.707106769f, -0.707106769f, -0.707106769f, -0.707106769f, -0.707106769f, -0.707106769f, -0.707106769f, -0.707106769f, -0.707106769f };
static const __m512 _ZW7_s = { -0.707106769f, 0.707106769f, -0.707106769f, 0.707106769f, -0.707106769f, 0.707106769f, -0.707106769f, 0.707106769f, -0.707106769f, 0.707106769f, -0.707106769f, 0.707106769f, -0.707106769f, 0.707106769f, -0.707106769f, 0.707106769f };
static const __m512 _ZW8_c = { 0.555570245f, 0.555570245f, 0.555570245f, 0.555570245f, 0.555570245f, 0.555570245f, 0.555570245f, 0.555570245f, 0.555570245f, 0.555570245f, 0.555570245f, 0.555570245f, 0.555570245f, 0.555570245f, 0.555570245f, 0.555570245f };
static const __m512 _ZW8_s = { -0.831469595f, 0.831469595f, -0.831469595f, 0.831469595f, -0.831469595f, 0.831469595f, -0.831469595f, 0.831469595f, -0.831469595f, 0.831469595f, -0.831469595f, 0.831469595f, -0.831469595f, 0.831469595f, -0.831469595f, 0.831469595f };
static const __m512 _ZW9_c = { -0.382683426f, -0.382683426f, -0.382683426f, -0.382683426f, -0.382683426f, -0.382683426f, -0.382683426f, -0.382683426f, -0.382683426f, -0.382683426f, -0.382683426f, -0.382683426f, -0.382683426f, -0.382683426f, -0.382683426f, -0.382683426f };
static const __m512 _ZW9_s = { -0.923879504f, 0.923879504f, -0.923879504f, 0.923879504f, -0.923879504f, 0.923879504f, -0.923879504f, 0.923879504f, -0.923879504f, 0.923879504f, -0.923879504f, 0.923879504f, -0.923879504f, 0.923879504f, -0.923879504f, 0.923879504f };

__attribute__((target("avx512f,avx512dq,avx512vl,fma")))
void radix32_z_n1b48_bwd_avx512_f32(
    const float *            zin,
    const float *            zin_unused,
    float       *            zout,
    float       *            zout_unused,
    const float * tw_re, const float * tw_im,
    size_t Ls, size_t Gs, size_t OLs, size_t OGs, size_t count)
{
    (void)zin_unused; (void)zout_unused; (void)tw_im; (void)Gs; (void)OGs; (void)tw_re;
    float S[512];  /* half-DFT spill: function-scope, L1-hot across iterations */
    size_t k = 0;
    for (; k + 8 <= count; k += 8) {
        { /* PASS 1.0: legs {a*4+0} -> S[0..7] */
        const __m512 z0 = _mm512_loadu_ps(&zin[2*((size_t)0*Ls + k)]);
        const __m512 z1 = _mm512_loadu_ps(&zin[2*((size_t)4*Ls + k)]);
        const __m512 z2 = _mm512_loadu_ps(&zin[2*((size_t)8*Ls + k)]);
        const __m512 z3 = _mm512_loadu_ps(&zin[2*((size_t)12*Ls + k)]);
        const __m512 z4 = _mm512_loadu_ps(&zin[2*((size_t)16*Ls + k)]);
        const __m512 z5 = _mm512_loadu_ps(&zin[2*((size_t)20*Ls + k)]);
        const __m512 z6 = _mm512_loadu_ps(&zin[2*((size_t)24*Ls + k)]);
        const __m512 z7 = _mm512_loadu_ps(&zin[2*((size_t)28*Ls + k)]);
        const __m512 z8 = _mm512_fnmadd_ps(z4, _ZW0_c, z0);
        const __m512 z9 = _mm512_add_ps(z0, z4);
        const __m512 z17 = _mm512_fnmadd_ps(z5, _ZW0_c, z1);
        const __m512 z18 = _mm512_add_ps(z1, z5);
        const __m512 z10 = _mm512_fnmadd_ps(z6, _ZW0_c, z2);
        const __m512 z11 = _mm512_add_ps(z2, z6);
        const __m512 z12 = _mm512_fnmadd_ps(z11, _ZW0_c, z9);
        const __m512 z13 = _mm512_add_ps(z9, z11);
        const __m512 z15 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z10, 0xB1), z8);
        const __m512 z16 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z10, 0xB1), z8);
        const __m512 z19 = _mm512_fnmadd_ps(z7, _ZW0_c, z3);
        const __m512 z20 = _mm512_add_ps(z3, z7);
        const __m512 z24 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z19, 0xB1), z17);
        const __m512 z25 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z19, 0xB1), z17);
        const __m512 z21 = _mm512_fnmadd_ps(z20, _ZW0_c, z18);
        const __m512 z35 = _mm512_xor_ps(_mm512_permute_ps(z24, 0xB1), _M_RE);
        const __m512 z22 = _mm512_add_ps(z18, z20);
        const __m512 z26 = _mm512_fnmadd_ps(z22, _ZW0_c, z13);
        const __m512 z27 = _mm512_add_ps(z13, z22);
        const __m512 z33 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z21, 0xB1), z12);
        const __m512 z34 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z21, 0xB1), z12);
        const __m512 z29 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z25, 0xB1), z25);
        const __m512 z30 = _mm512_fnmadd_ps(_mm512_set1_ps(0.707106769f), z29, z16);
        const __m512 z31 = _mm512_fmadd_ps(_mm512_set1_ps(0.707106769f), z29, z16);
        const __m512 z36 = _mm512_fnmadd_ps(z24, _ZW0_c, z35);
        const __m512 z37 = _mm512_fnmadd_ps(_mm512_set1_ps(0.707106769f), z36, z15);
        const __m512 z38 = _mm512_fmadd_ps(_mm512_set1_ps(0.707106769f), z36, z15);
        _mm512_storeu_ps(&S[0], z27);
        _mm512_storeu_ps(&S[16], z31);
        _mm512_storeu_ps(&S[32], z34);
        _mm512_storeu_ps(&S[48], z38);
        _mm512_storeu_ps(&S[64], z26);
        _mm512_storeu_ps(&S[80], z30);
        _mm512_storeu_ps(&S[96], z33);
        _mm512_storeu_ps(&S[112], z37);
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
        const __m512 z8 = _mm512_sub_ps(z0, z4);
        const __m512 z9 = _mm512_fmadd_ps(z4, _ZW0_c, z0);
        const __m512 z17 = _mm512_sub_ps(z1, z5);
        const __m512 z18 = _mm512_fmadd_ps(z5, _ZW0_c, z1);
        const __m512 z10 = _mm512_sub_ps(z2, z6);
        const __m512 z11 = _mm512_fmadd_ps(z6, _ZW0_c, z2);
        const __m512 z12 = _mm512_sub_ps(z9, z11);
        const __m512 z13 = _mm512_fmadd_ps(z11, _ZW0_c, z9);
        const __m512 z15 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z10, 0xB1), z8);
        const __m512 z16 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z10, 0xB1), z8);
        const __m512 z19 = _mm512_sub_ps(z3, z7);
        const __m512 z20 = _mm512_fmadd_ps(z7, _ZW0_c, z3);
        const __m512 z24 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z19, 0xB1), z17);
        const __m512 z25 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z19, 0xB1), z17);
        const __m512 z21 = _mm512_sub_ps(z18, z20);
        const __m512 z35 = _mm512_xor_ps(_mm512_permute_ps(z24, 0xB1), _M_RE);
        const __m512 z22 = _mm512_fmadd_ps(z20, _ZW0_c, z18);
        const __m512 z26 = _mm512_sub_ps(z13, z22);
        const __m512 z27 = _mm512_fmadd_ps(z22, _ZW0_c, z13);
        const __m512 z33 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z21, 0xB1), z12);
        const __m512 z34 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z21, 0xB1), z12);
        const __m512 z29 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z25, 0xB1), z25);
        const __m512 z30 = _mm512_fnmadd_ps(_mm512_set1_ps(0.707106769f), z29, z16);
        const __m512 z31 = _mm512_fmadd_ps(_mm512_set1_ps(0.707106769f), z29, z16);
        const __m512 z36 = _mm512_sub_ps(z35, z24);
        const __m512 z37 = _mm512_fnmadd_ps(_mm512_set1_ps(0.707106769f), z36, z15);
        const __m512 z38 = _mm512_fmadd_ps(_mm512_set1_ps(0.707106769f), z36, z15);
        _mm512_storeu_ps(&S[128], z27);
        _mm512_storeu_ps(&S[144], z31);
        _mm512_storeu_ps(&S[160], z34);
        _mm512_storeu_ps(&S[176], z38);
        _mm512_storeu_ps(&S[192], z26);
        _mm512_storeu_ps(&S[208], z30);
        _mm512_storeu_ps(&S[224], z33);
        _mm512_storeu_ps(&S[240], z37);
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
        const __m512 z8 = _mm512_fnmadd_ps(z4, _ZW0_c, z0);
        const __m512 z9 = _mm512_add_ps(z0, z4);
        const __m512 z17 = _mm512_fnmadd_ps(z5, _ZW0_c, z1);
        const __m512 z18 = _mm512_add_ps(z1, z5);
        const __m512 z10 = _mm512_fnmadd_ps(z6, _ZW0_c, z2);
        const __m512 z11 = _mm512_add_ps(z2, z6);
        const __m512 z12 = _mm512_fnmadd_ps(z11, _ZW0_c, z9);
        const __m512 z13 = _mm512_add_ps(z9, z11);
        const __m512 z15 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z10, 0xB1), z8);
        const __m512 z16 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z10, 0xB1), z8);
        const __m512 z19 = _mm512_fnmadd_ps(z7, _ZW0_c, z3);
        const __m512 z20 = _mm512_add_ps(z3, z7);
        const __m512 z24 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z19, 0xB1), z17);
        const __m512 z25 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z19, 0xB1), z17);
        const __m512 z21 = _mm512_fnmadd_ps(z20, _ZW0_c, z18);
        const __m512 z35 = _mm512_xor_ps(_mm512_permute_ps(z24, 0xB1), _M_RE);
        const __m512 z22 = _mm512_add_ps(z18, z20);
        const __m512 z26 = _mm512_fnmadd_ps(z22, _ZW0_c, z13);
        const __m512 z27 = _mm512_add_ps(z13, z22);
        const __m512 z33 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z21, 0xB1), z12);
        const __m512 z34 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z21, 0xB1), z12);
        const __m512 z29 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z25, 0xB1), z25);
        const __m512 z30 = _mm512_fnmadd_ps(_mm512_set1_ps(0.707106769f), z29, z16);
        const __m512 z31 = _mm512_fmadd_ps(_mm512_set1_ps(0.707106769f), z29, z16);
        const __m512 z36 = _mm512_fnmadd_ps(z24, _ZW0_c, z35);
        const __m512 z37 = _mm512_fnmadd_ps(_mm512_set1_ps(0.707106769f), z36, z15);
        const __m512 z38 = _mm512_fmadd_ps(_mm512_set1_ps(0.707106769f), z36, z15);
        _mm512_storeu_ps(&S[256], z27);
        _mm512_storeu_ps(&S[272], z31);
        _mm512_storeu_ps(&S[288], z34);
        _mm512_storeu_ps(&S[304], z38);
        _mm512_storeu_ps(&S[320], z26);
        _mm512_storeu_ps(&S[336], z30);
        _mm512_storeu_ps(&S[352], z33);
        _mm512_storeu_ps(&S[368], z37);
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
        const __m512 z8 = _mm512_sub_ps(z0, z4);
        const __m512 z9 = _mm512_fmadd_ps(z4, _ZW0_c, z0);
        const __m512 z17 = _mm512_sub_ps(z1, z5);
        const __m512 z18 = _mm512_fmadd_ps(z5, _ZW0_c, z1);
        const __m512 z10 = _mm512_sub_ps(z2, z6);
        const __m512 z11 = _mm512_fmadd_ps(z6, _ZW0_c, z2);
        const __m512 z12 = _mm512_sub_ps(z9, z11);
        const __m512 z13 = _mm512_fmadd_ps(z11, _ZW0_c, z9);
        const __m512 z15 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z10, 0xB1), z8);
        const __m512 z16 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z10, 0xB1), z8);
        const __m512 z19 = _mm512_sub_ps(z3, z7);
        const __m512 z20 = _mm512_fmadd_ps(z7, _ZW0_c, z3);
        const __m512 z24 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z19, 0xB1), z17);
        const __m512 z25 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z19, 0xB1), z17);
        const __m512 z21 = _mm512_sub_ps(z18, z20);
        const __m512 z35 = _mm512_xor_ps(_mm512_permute_ps(z24, 0xB1), _M_RE);
        const __m512 z22 = _mm512_fmadd_ps(z20, _ZW0_c, z18);
        const __m512 z26 = _mm512_sub_ps(z13, z22);
        const __m512 z27 = _mm512_fmadd_ps(z22, _ZW0_c, z13);
        const __m512 z33 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z21, 0xB1), z12);
        const __m512 z34 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z21, 0xB1), z12);
        const __m512 z29 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z25, 0xB1), z25);
        const __m512 z30 = _mm512_fnmadd_ps(_mm512_set1_ps(0.707106769f), z29, z16);
        const __m512 z31 = _mm512_fmadd_ps(_mm512_set1_ps(0.707106769f), z29, z16);
        const __m512 z36 = _mm512_sub_ps(z35, z24);
        const __m512 z37 = _mm512_fnmadd_ps(_mm512_set1_ps(0.707106769f), z36, z15);
        const __m512 z38 = _mm512_fmadd_ps(_mm512_set1_ps(0.707106769f), z36, z15);
        _mm512_storeu_ps(&S[384], z27);
        _mm512_storeu_ps(&S[400], z31);
        _mm512_storeu_ps(&S[416], z34);
        _mm512_storeu_ps(&S[432], z38);
        _mm512_storeu_ps(&S[448], z26);
        _mm512_storeu_ps(&S[464], z30);
        _mm512_storeu_ps(&S[480], z33);
        _mm512_storeu_ps(&S[496], z37);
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
        const __m512 z11 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z6, 0xB1), z4);
        const __m512 z12 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z6, 0xB1), z4);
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
        const __m512 z14 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z9, 0xB1), z7);
        const __m512 z15 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z9, 0xB1), z7);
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
        const __m512 z14 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z9, 0xB1), z7);
        const __m512 z15 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z9, 0xB1), z7);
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
        const __m512 z14 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z9, 0xB1), z7);
        const __m512 z15 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z9, 0xB1), z7);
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
        const __m512 z7 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z2, 0xB1), z0);
        const __m512 z8 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z2, 0xB1), z0);
        const __m512 z6 = _mm512_fmadd_ps(_ZW7_c, z3, _mm512_mul_ps(_ZW7_s, _mm512_permute_ps(z3, 0xB1)));
        const __m512 z9 = _mm512_fnmadd_ps(z6, _ZW0_c, z4);
        const __m512 z10 = _mm512_add_ps(z4, z6);
        const __m512 z11 = _mm512_fnmadd_ps(z10, _ZW0_c, z8);
        const __m512 z12 = _mm512_add_ps(z8, z10);
        const __m512 z14 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z9, 0xB1), z7);
        const __m512 z15 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z9, 0xB1), z7);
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
        const __m512 z14 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z9, 0xB1), z7);
        const __m512 z15 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z9, 0xB1), z7);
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
        const __m512 z14 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z9, 0xB1), z7);
        const __m512 z15 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z9, 0xB1), z7);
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
        const __m512 z14 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z9, 0xB1), z7);
        const __m512 z15 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z9, 0xB1), z7);
        _mm512_storeu_ps(&zout[2*((size_t)7*OLs + k)], z12);
        _mm512_storeu_ps(&zout[2*((size_t)15*OLs + k)], z15);
        _mm512_storeu_ps(&zout[2*((size_t)23*OLs + k)], z11);
        _mm512_storeu_ps(&zout[2*((size_t)31*OLs + k)], z14);
        }
    }
    if (k < count) {  /* FP32 tail: 1..7 leftover complex in ONE k-masked zmm pass */
        const __mmask16 _tm = (__mmask16)((1u << (2u * (unsigned)(count - k))) - 1u);
        const __m512 z0 = _mm512_maskz_loadu_ps(_tm, &zin[2*((size_t)0*Ls + k)]);
        const __m512 z1 = _mm512_maskz_loadu_ps(_tm, &zin[2*((size_t)1*Ls + k)]);
        const __m512 z2 = _mm512_maskz_loadu_ps(_tm, &zin[2*((size_t)2*Ls + k)]);
        const __m512 z3 = _mm512_maskz_loadu_ps(_tm, &zin[2*((size_t)3*Ls + k)]);
        const __m512 z4 = _mm512_maskz_loadu_ps(_tm, &zin[2*((size_t)4*Ls + k)]);
        const __m512 z5 = _mm512_maskz_loadu_ps(_tm, &zin[2*((size_t)5*Ls + k)]);
        const __m512 z6 = _mm512_maskz_loadu_ps(_tm, &zin[2*((size_t)6*Ls + k)]);
        const __m512 z7 = _mm512_maskz_loadu_ps(_tm, &zin[2*((size_t)7*Ls + k)]);
        const __m512 z8 = _mm512_maskz_loadu_ps(_tm, &zin[2*((size_t)8*Ls + k)]);
        const __m512 z9 = _mm512_maskz_loadu_ps(_tm, &zin[2*((size_t)9*Ls + k)]);
        const __m512 z10 = _mm512_maskz_loadu_ps(_tm, &zin[2*((size_t)10*Ls + k)]);
        const __m512 z11 = _mm512_maskz_loadu_ps(_tm, &zin[2*((size_t)11*Ls + k)]);
        const __m512 z12 = _mm512_maskz_loadu_ps(_tm, &zin[2*((size_t)12*Ls + k)]);
        const __m512 z13 = _mm512_maskz_loadu_ps(_tm, &zin[2*((size_t)13*Ls + k)]);
        const __m512 z14 = _mm512_maskz_loadu_ps(_tm, &zin[2*((size_t)14*Ls + k)]);
        const __m512 z15 = _mm512_maskz_loadu_ps(_tm, &zin[2*((size_t)15*Ls + k)]);
        const __m512 z16 = _mm512_maskz_loadu_ps(_tm, &zin[2*((size_t)16*Ls + k)]);
        const __m512 z17 = _mm512_maskz_loadu_ps(_tm, &zin[2*((size_t)17*Ls + k)]);
        const __m512 z18 = _mm512_maskz_loadu_ps(_tm, &zin[2*((size_t)18*Ls + k)]);
        const __m512 z19 = _mm512_maskz_loadu_ps(_tm, &zin[2*((size_t)19*Ls + k)]);
        const __m512 z20 = _mm512_maskz_loadu_ps(_tm, &zin[2*((size_t)20*Ls + k)]);
        const __m512 z21 = _mm512_maskz_loadu_ps(_tm, &zin[2*((size_t)21*Ls + k)]);
        const __m512 z22 = _mm512_maskz_loadu_ps(_tm, &zin[2*((size_t)22*Ls + k)]);
        const __m512 z23 = _mm512_maskz_loadu_ps(_tm, &zin[2*((size_t)23*Ls + k)]);
        const __m512 z24 = _mm512_maskz_loadu_ps(_tm, &zin[2*((size_t)24*Ls + k)]);
        const __m512 z25 = _mm512_maskz_loadu_ps(_tm, &zin[2*((size_t)25*Ls + k)]);
        const __m512 z26 = _mm512_maskz_loadu_ps(_tm, &zin[2*((size_t)26*Ls + k)]);
        const __m512 z27 = _mm512_maskz_loadu_ps(_tm, &zin[2*((size_t)27*Ls + k)]);
        const __m512 z28 = _mm512_maskz_loadu_ps(_tm, &zin[2*((size_t)28*Ls + k)]);
        const __m512 z29 = _mm512_maskz_loadu_ps(_tm, &zin[2*((size_t)29*Ls + k)]);
        const __m512 z30 = _mm512_maskz_loadu_ps(_tm, &zin[2*((size_t)30*Ls + k)]);
        const __m512 z31 = _mm512_maskz_loadu_ps(_tm, &zin[2*((size_t)31*Ls + k)]);
        const __m512 z32 = _mm512_fnmadd_ps(z16, _ZW0_c, z0);
        const __m512 z33 = _mm512_add_ps(z0, z16);
        const __m512 z120 = _mm512_fmadd_ps(z17, _ZW0_c, z1);
        const __m512 z119 = _mm512_sub_ps(z1, z17);
        const __m512 z64 = _mm512_fmadd_ps(z18, _ZW0_c, z2);
        const __m512 z63 = _mm512_sub_ps(z2, z18);
        const __m512 z151 = _mm512_fmadd_ps(z19, _ZW0_c, z3);
        const __m512 z150 = _mm512_sub_ps(z3, z19);
        const __m512 z41 = _mm512_fnmadd_ps(z20, _ZW0_c, z4);
        const __m512 z42 = _mm512_add_ps(z4, z20);
        const __m512 z128 = _mm512_fnmadd_ps(z21, _ZW0_c, z5);
        const __m512 z129 = _mm512_add_ps(z5, z21);
        const __m512 z72 = _mm512_fnmadd_ps(z22, _ZW0_c, z6);
        const __m512 z73 = _mm512_add_ps(z6, z22);
        const __m512 z159 = _mm512_fnmadd_ps(z23, _ZW0_c, z7);
        const __m512 z160 = _mm512_add_ps(z7, z23);
        const __m512 z34 = _mm512_fnmadd_ps(z24, _ZW0_c, z8);
        const __m512 z35 = _mm512_add_ps(z8, z24);
        const __m512 z36 = _mm512_fnmadd_ps(z35, _ZW0_c, z33);
        const __m512 z37 = _mm512_add_ps(z33, z35);
        const __m512 z39 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z34, 0xB1), z32);
        const __m512 z40 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z34, 0xB1), z32);
        const __m512 z121 = _mm512_fnmadd_ps(z25, _ZW0_c, z9);
        const __m512 z122 = _mm512_add_ps(z9, z25);
        const __m512 z124 = _mm512_fmadd_ps(z122, _ZW0_c, z120);
        const __m512 z123 = _mm512_sub_ps(z120, z122);
        const __m512 z126 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z121, 0xB1), z119);
        const __m512 z127 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z121, 0xB1), z119);
        const __m512 z65 = _mm512_fnmadd_ps(z26, _ZW0_c, z10);
        const __m512 z66 = _mm512_add_ps(z10, z26);
        const __m512 z67 = _mm512_fnmadd_ps(z66, _ZW0_c, z64);
        const __m512 z68 = _mm512_add_ps(z64, z66);
        const __m512 z70 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z65, 0xB1), z63);
        const __m512 z71 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z65, 0xB1), z63);
        const __m512 z152 = _mm512_fnmadd_ps(z27, _ZW0_c, z11);
        const __m512 z153 = _mm512_add_ps(z11, z27);
        const __m512 z154 = _mm512_fnmadd_ps(z153, _ZW0_c, z151);
        const __m512 z155 = _mm512_add_ps(z151, z153);
        const __m512 z157 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z152, 0xB1), z150);
        const __m512 z158 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z152, 0xB1), z150);
        const __m512 z43 = _mm512_fnmadd_ps(z28, _ZW0_c, z12);
        const __m512 z44 = _mm512_add_ps(z12, z28);
        const __m512 z48 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z43, 0xB1), z41);
        const __m512 z49 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z43, 0xB1), z41);
        const __m512 z45 = _mm512_fnmadd_ps(z44, _ZW0_c, z42);
        const __m512 z59 = _mm512_xor_ps(_mm512_permute_ps(z48, 0xB1), _M_RE);
        const __m512 z46 = _mm512_add_ps(z42, z44);
        const __m512 z53 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z49, 0xB1), z49);
        const __m512 z60 = _mm512_fnmadd_ps(z48, _ZW0_c, z59);
        const __m512 z50 = _mm512_sub_ps(z37, z46);
        const __m512 z51 = _mm512_fmadd_ps(z46, _ZW0_c, z37);
        const __m512 z54 = _mm512_fnmadd_ps(_mm512_set1_ps(0.707106769f), z53, z40);
        const __m512 z55 = _mm512_fmadd_ps(_mm512_set1_ps(0.707106769f), z53, z40);
        const __m512 z57 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z45, 0xB1), z36);
        const __m512 z58 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z45, 0xB1), z36);
        const __m512 z61 = _mm512_fnmadd_ps(_mm512_set1_ps(0.707106769f), z60, z39);
        const __m512 z62 = _mm512_fmadd_ps(_mm512_set1_ps(0.707106769f), z60, z39);
        const __m512 z130 = _mm512_sub_ps(z13, z29);
        const __m512 z131 = _mm512_fmadd_ps(z29, _ZW0_c, z13);
        const __m512 z135 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z130, 0xB1), z128);
        const __m512 z136 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z130, 0xB1), z128);
        const __m512 z132 = _mm512_sub_ps(z129, z131);
        const __m512 z133 = _mm512_fmadd_ps(z131, _ZW0_c, z129);
        const __m512 z146 = _mm512_xor_ps(_mm512_permute_ps(z135, 0xB1), _M_RE);
        const __m512 z137 = _mm512_sub_ps(z124, z133);
        const __m512 z140 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z136, 0xB1), z136);
        const __m512 z147 = _mm512_fnmadd_ps(z135, _ZW0_c, z146);
        const __m512 z138 = _mm512_add_ps(z124, z133);
        const __m512 z141 = _mm512_fnmadd_ps(_mm512_set1_ps(0.707106769f), z140, z127);
        const __m512 z142 = _mm512_fmadd_ps(_mm512_set1_ps(0.707106769f), z140, z127);
        const __m512 z144 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z132, 0xB1), z123);
        const __m512 z145 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z132, 0xB1), z123);
        const __m512 z148 = _mm512_fnmadd_ps(_mm512_set1_ps(0.707106769f), z147, z126);
        const __m512 z149 = _mm512_fmadd_ps(_mm512_set1_ps(0.707106769f), z147, z126);
        const __m512 z74 = _mm512_fnmadd_ps(z30, _ZW0_c, z14);
        const __m512 z75 = _mm512_add_ps(z14, z30);
        const __m512 z76 = _mm512_fnmadd_ps(z75, _ZW0_c, z73);
        const __m512 z79 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z74, 0xB1), z72);
        const __m512 z80 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z74, 0xB1), z72);
        const __m512 z90 = _mm512_xor_ps(_mm512_permute_ps(z79, 0xB1), _M_RE);
        const __m512 z77 = _mm512_add_ps(z73, z75);
        const __m512 z84 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z80, 0xB1), z80);
        const __m512 z88 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z76, 0xB1), z67);
        const __m512 z89 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z76, 0xB1), z67);
        const __m512 z91 = _mm512_fnmadd_ps(z79, _ZW0_c, z90);
        const __m512 z81 = _mm512_sub_ps(z68, z77);
        const __m512 z85 = _mm512_fnmadd_ps(_mm512_set1_ps(0.707106769f), z84, z71);
        const __m512 z86 = _mm512_fmadd_ps(_mm512_set1_ps(0.707106769f), z84, z71);
        const __m512 z92 = _mm512_fnmadd_ps(_mm512_set1_ps(0.707106769f), z91, z70);
        const __m512 z93 = _mm512_fmadd_ps(_mm512_set1_ps(0.707106769f), z91, z70);
        const __m512 z112 = _mm512_xor_ps(_mm512_permute_ps(z88, 0xB1), _M_RE);
        const __m512 z82 = _mm512_fmadd_ps(z77, _ZW0_c, z68);
        const __m512 z96 = _mm512_fmadd_ps(_ZW2_c, z86, _mm512_mul_ps(_ZW2_s, _mm512_permute_ps(z86, 0xB1)));
        const __m512 z103 = _mm512_fmadd_ps(_ZW5_c, z93, _mm512_mul_ps(_ZW5_s, _mm512_permute_ps(z93, 0xB1)));
        const __m512 z109 = _mm512_fmadd_ps(_ZW9_c, z85, _mm512_mul_ps(_ZW9_s, _mm512_permute_ps(z85, 0xB1)));
        const __m512 z116 = _mm512_fmadd_ps(_ZW13_c, z92, _mm512_mul_ps(_ZW13_s, _mm512_permute_ps(z92, 0xB1)));
        const __m512 z100 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z89, 0xB1), z89);
        const __m512 z113 = _mm512_sub_ps(z112, z88);
        const __m512 z94 = _mm512_fnmadd_ps(z82, _ZW0_c, z51);
        const __m512 z95 = _mm512_add_ps(z51, z82);
        const __m512 z97 = _mm512_fnmadd_ps(z96, _ZW0_c, z55);
        const __m512 z98 = _mm512_add_ps(z55, z96);
        const __m512 z101 = _mm512_fnmadd_ps(_mm512_set1_ps(0.707106769f), z100, z58);
        const __m512 z102 = _mm512_fmadd_ps(_mm512_set1_ps(0.707106769f), z100, z58);
        const __m512 z104 = _mm512_fnmadd_ps(z103, _ZW0_c, z62);
        const __m512 z105 = _mm512_add_ps(z62, z103);
        const __m512 z107 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z81, 0xB1), z50);
        const __m512 z108 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z81, 0xB1), z50);
        const __m512 z110 = _mm512_fnmadd_ps(z109, _ZW0_c, z54);
        const __m512 z111 = _mm512_add_ps(z54, z109);
        const __m512 z114 = _mm512_fnmadd_ps(_mm512_set1_ps(0.707106769f), z113, z57);
        const __m512 z115 = _mm512_fmadd_ps(_mm512_set1_ps(0.707106769f), z113, z57);
        const __m512 z117 = _mm512_fnmadd_ps(z116, _ZW0_c, z61);
        const __m512 z118 = _mm512_add_ps(z61, z116);
        const __m512 z161 = _mm512_fnmadd_ps(z31, _ZW0_c, z15);
        const __m512 z162 = _mm512_add_ps(z15, z31);
        const __m512 z163 = _mm512_fnmadd_ps(z162, _ZW0_c, z160);
        const __m512 z166 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z161, 0xB1), z159);
        const __m512 z167 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z161, 0xB1), z159);
        const __m512 z164 = _mm512_add_ps(z160, z162);
        const __m512 z177 = _mm512_xor_ps(_mm512_permute_ps(z166, 0xB1), _M_RE);
        const __m512 z168 = _mm512_fnmadd_ps(z164, _ZW0_c, z155);
        const __m512 z171 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z167, 0xB1), z167);
        const __m512 z175 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z163, 0xB1), z154);
        const __m512 z176 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z163, 0xB1), z154);
        const __m512 z178 = _mm512_sub_ps(z177, z166);
        const __m512 z172 = _mm512_fnmadd_ps(_mm512_set1_ps(0.707106769f), z171, z158);
        const __m512 z173 = _mm512_fmadd_ps(_mm512_set1_ps(0.707106769f), z171, z158);
        const __m512 z179 = _mm512_fnmadd_ps(_mm512_set1_ps(0.707106769f), z178, z157);
        const __m512 z180 = _mm512_fmadd_ps(_mm512_set1_ps(0.707106769f), z178, z157);
        const __m512 z199 = _mm512_xor_ps(_mm512_permute_ps(z175, 0xB1), _M_RE);
        const __m512 z169 = _mm512_fmadd_ps(z164, _ZW0_c, z155);
        const __m512 z183 = _mm512_fmadd_ps(_ZW2_c, z173, _mm512_mul_ps(_ZW2_s, _mm512_permute_ps(z173, 0xB1)));
        const __m512 z190 = _mm512_fmadd_ps(_ZW5_c, z180, _mm512_mul_ps(_ZW5_s, _mm512_permute_ps(z180, 0xB1)));
        const __m512 z196 = _mm512_fmadd_ps(_ZW9_c, z172, _mm512_mul_ps(_ZW9_s, _mm512_permute_ps(z172, 0xB1)));
        const __m512 z203 = _mm512_fmadd_ps(_ZW13_c, z179, _mm512_mul_ps(_ZW13_s, _mm512_permute_ps(z179, 0xB1)));
        const __m512 z187 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z176, 0xB1), z176);
        const __m512 z194 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z168, 0xB1), z137);
        const __m512 z195 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z168, 0xB1), z137);
        const __m512 z200 = _mm512_sub_ps(z199, z175);
        const __m512 z181 = _mm512_fnmadd_ps(z169, _ZW0_c, z138);
        const __m512 z184 = _mm512_sub_ps(z142, z183);
        const __m512 z185 = _mm512_fmadd_ps(z183, _ZW0_c, z142);
        const __m512 z188 = _mm512_fnmadd_ps(_mm512_set1_ps(0.707106769f), z187, z145);
        const __m512 z189 = _mm512_fmadd_ps(_mm512_set1_ps(0.707106769f), z187, z145);
        const __m512 z191 = _mm512_sub_ps(z149, z190);
        const __m512 z192 = _mm512_fmadd_ps(z190, _ZW0_c, z149);
        const __m512 z197 = _mm512_sub_ps(z141, z196);
        const __m512 z198 = _mm512_fmadd_ps(z196, _ZW0_c, z141);
        const __m512 z201 = _mm512_fnmadd_ps(_mm512_set1_ps(0.707106769f), z200, z144);
        const __m512 z202 = _mm512_fmadd_ps(_mm512_set1_ps(0.707106769f), z200, z144);
        const __m512 z204 = _mm512_sub_ps(z148, z203);
        const __m512 z205 = _mm512_fmadd_ps(z203, _ZW0_c, z148);
        const __m512 z242 = _mm512_xor_ps(_mm512_permute_ps(z194, 0xB1), _M_RE);
        const __m512 z182 = _mm512_add_ps(z138, z169);
        const __m512 z206 = _mm512_fnmadd_ps(z182, _ZW0_c, z95);
        const __m512 z207 = _mm512_add_ps(z95, z182);
        const __m512 z208 = _mm512_fmadd_ps(_ZW1_c, z185, _mm512_mul_ps(_ZW1_s, _mm512_permute_ps(z185, 0xB1)));
        const __m512 z209 = _mm512_fnmadd_ps(z208, _ZW0_c, z98);
        const __m512 z210 = _mm512_add_ps(z98, z208);
        const __m512 z211 = _mm512_fmadd_ps(_ZW2_c, z189, _mm512_mul_ps(_ZW2_s, _mm512_permute_ps(z189, 0xB1)));
        const __m512 z212 = _mm512_fnmadd_ps(z211, _ZW0_c, z102);
        const __m512 z213 = _mm512_add_ps(z102, z211);
        const __m512 z214 = _mm512_fmadd_ps(_ZW3_c, z192, _mm512_mul_ps(_ZW3_s, _mm512_permute_ps(z192, 0xB1)));
        const __m512 z215 = _mm512_fnmadd_ps(z214, _ZW0_c, z105);
        const __m512 z216 = _mm512_add_ps(z105, z214);
        const __m512 z221 = _mm512_fmadd_ps(_ZW8_c, z198, _mm512_mul_ps(_ZW8_s, _mm512_permute_ps(z198, 0xB1)));
        const __m512 z222 = _mm512_fnmadd_ps(z221, _ZW0_c, z111);
        const __m512 z223 = _mm512_add_ps(z111, z221);
        const __m512 z224 = _mm512_fmadd_ps(_ZW5_c, z202, _mm512_mul_ps(_ZW5_s, _mm512_permute_ps(z202, 0xB1)));
        const __m512 z225 = _mm512_fnmadd_ps(z224, _ZW0_c, z115);
        const __m512 z226 = _mm512_add_ps(z115, z224);
        const __m512 z227 = _mm512_fmadd_ps(_ZW12_c, z205, _mm512_mul_ps(_ZW12_s, _mm512_permute_ps(z205, 0xB1)));
        const __m512 z228 = _mm512_fnmadd_ps(z227, _ZW0_c, z118);
        const __m512 z229 = _mm512_add_ps(z118, z227);
        const __m512 z231 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z181, 0xB1), z94);
        const __m512 z232 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z181, 0xB1), z94);
        const __m512 z233 = _mm512_fmadd_ps(_ZW6_c, z184, _mm512_mul_ps(_ZW6_s, _mm512_permute_ps(z184, 0xB1)));
        const __m512 z234 = _mm512_fnmadd_ps(z233, _ZW0_c, z97);
        const __m512 z235 = _mm512_add_ps(z97, z233);
        const __m512 z236 = _mm512_fmadd_ps(_ZW9_c, z188, _mm512_mul_ps(_ZW9_s, _mm512_permute_ps(z188, 0xB1)));
        const __m512 z237 = _mm512_fnmadd_ps(z236, _ZW0_c, z101);
        const __m512 z238 = _mm512_add_ps(z101, z236);
        const __m512 z239 = _mm512_fmadd_ps(_ZW15_c, z191, _mm512_mul_ps(_ZW15_s, _mm512_permute_ps(z191, 0xB1)));
        const __m512 z240 = _mm512_fnmadd_ps(z239, _ZW0_c, z104);
        const __m512 z241 = _mm512_add_ps(z104, z239);
        const __m512 z246 = _mm512_fmadd_ps(_ZW16_c, z197, _mm512_mul_ps(_ZW16_s, _mm512_permute_ps(z197, 0xB1)));
        const __m512 z247 = _mm512_fnmadd_ps(z246, _ZW0_c, z110);
        const __m512 z248 = _mm512_add_ps(z110, z246);
        const __m512 z249 = _mm512_fmadd_ps(_ZW13_c, z201, _mm512_mul_ps(_ZW13_s, _mm512_permute_ps(z201, 0xB1)));
        const __m512 z250 = _mm512_fnmadd_ps(z249, _ZW0_c, z114);
        const __m512 z251 = _mm512_add_ps(z114, z249);
        const __m512 z252 = _mm512_fmadd_ps(_ZW10_c, z204, _mm512_mul_ps(_ZW10_s, _mm512_permute_ps(z204, 0xB1)));
        const __m512 z253 = _mm512_fnmadd_ps(z252, _ZW0_c, z117);
        const __m512 z254 = _mm512_add_ps(z117, z252);
        const __m512 z218 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z195, 0xB1), z195);
        const __m512 z219 = _mm512_fnmadd_ps(_mm512_set1_ps(0.707106769f), z218, z108);
        const __m512 z220 = _mm512_fmadd_ps(_mm512_set1_ps(0.707106769f), z218, z108);
        const __m512 z243 = _mm512_fnmadd_ps(z194, _ZW0_c, z242);
        const __m512 z244 = _mm512_fnmadd_ps(_mm512_set1_ps(0.707106769f), z243, z107);
        const __m512 z245 = _mm512_fmadd_ps(_mm512_set1_ps(0.707106769f), z243, z107);
        _mm512_mask_storeu_ps(&zout[2*((size_t)0*OLs + k)], _tm, z207);
        _mm512_mask_storeu_ps(&zout[2*((size_t)1*OLs + k)], _tm, z210);
        _mm512_mask_storeu_ps(&zout[2*((size_t)2*OLs + k)], _tm, z213);
        _mm512_mask_storeu_ps(&zout[2*((size_t)3*OLs + k)], _tm, z216);
        _mm512_mask_storeu_ps(&zout[2*((size_t)4*OLs + k)], _tm, z220);
        _mm512_mask_storeu_ps(&zout[2*((size_t)5*OLs + k)], _tm, z223);
        _mm512_mask_storeu_ps(&zout[2*((size_t)6*OLs + k)], _tm, z226);
        _mm512_mask_storeu_ps(&zout[2*((size_t)7*OLs + k)], _tm, z229);
        _mm512_mask_storeu_ps(&zout[2*((size_t)8*OLs + k)], _tm, z232);
        _mm512_mask_storeu_ps(&zout[2*((size_t)9*OLs + k)], _tm, z235);
        _mm512_mask_storeu_ps(&zout[2*((size_t)10*OLs + k)], _tm, z238);
        _mm512_mask_storeu_ps(&zout[2*((size_t)11*OLs + k)], _tm, z241);
        _mm512_mask_storeu_ps(&zout[2*((size_t)12*OLs + k)], _tm, z245);
        _mm512_mask_storeu_ps(&zout[2*((size_t)13*OLs + k)], _tm, z248);
        _mm512_mask_storeu_ps(&zout[2*((size_t)14*OLs + k)], _tm, z251);
        _mm512_mask_storeu_ps(&zout[2*((size_t)15*OLs + k)], _tm, z254);
        _mm512_mask_storeu_ps(&zout[2*((size_t)16*OLs + k)], _tm, z206);
        _mm512_mask_storeu_ps(&zout[2*((size_t)17*OLs + k)], _tm, z209);
        _mm512_mask_storeu_ps(&zout[2*((size_t)18*OLs + k)], _tm, z212);
        _mm512_mask_storeu_ps(&zout[2*((size_t)19*OLs + k)], _tm, z215);
        _mm512_mask_storeu_ps(&zout[2*((size_t)20*OLs + k)], _tm, z219);
        _mm512_mask_storeu_ps(&zout[2*((size_t)21*OLs + k)], _tm, z222);
        _mm512_mask_storeu_ps(&zout[2*((size_t)22*OLs + k)], _tm, z225);
        _mm512_mask_storeu_ps(&zout[2*((size_t)23*OLs + k)], _tm, z228);
        _mm512_mask_storeu_ps(&zout[2*((size_t)24*OLs + k)], _tm, z231);
        _mm512_mask_storeu_ps(&zout[2*((size_t)25*OLs + k)], _tm, z234);
        _mm512_mask_storeu_ps(&zout[2*((size_t)26*OLs + k)], _tm, z237);
        _mm512_mask_storeu_ps(&zout[2*((size_t)27*OLs + k)], _tm, z240);
        _mm512_mask_storeu_ps(&zout[2*((size_t)28*OLs + k)], _tm, z244);
        _mm512_mask_storeu_ps(&zout[2*((size_t)29*OLs + k)], _tm, z247);
        _mm512_mask_storeu_ps(&zout[2*((size_t)30*OLs + k)], _tm, z250);
        _mm512_mask_storeu_ps(&zout[2*((size_t)31*OLs + k)], _tm, z253);
    }
}
