/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix32_z_n1cb84_bwd_avx512_f32 - a 32-point backward DFT down the columns of a plane, without
 * twiddles.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   For each of `count` adjacent columns k of a plane whose rows are Ls apart: the backward DFT
 *   of the 32 values zin[2*(l*Ls + k)], l = 0..31. Output p of column k goes to
 *   zout[2*(p*OLs + k)]. The backward DFT is not normalized. No twiddle table: tw_re and tw_im
 *   are not used. The stage works in place: zout may be zin.
 *   Any count of at least 1. The main loop takes 8 columns for each iteration; what it leaves: 1
 *   to 7 columns in one masked 512-bit pass, with the same passes.
 *   Blocked, 8 x 4: the kernel takes its transform in two passes inside itself. Pass 1 runs 8
 *   transforms of 4 points, each on the legs of one residue modulo 8, and parks their results in
 *   the array S[] on its stack; pass 2 runs the 4 transforms of 8 points across them, and stores.
 *   A pass holds at most 8 values, where a body of one pass holds 32 and the compiler moves the
 *   excess to and from the stack.
 *
 * Figures, one iteration of the main loop: 8 columns
 *   register width         512 bits (zmm): 16 floats in a register, 32 registers
 *   arithmetic             212: 106 add/sub, 20 mul, 82 fused multiply-add, 4 sign flips
 *   shuffles               70
 *   loads / stores         64 / 64
 *   values alive at once   10 at most, in the order written
 *   stack, GCC 16.2 -O3    21 stores, 28 reads (whole function, widest registers, S[] included)
 *
 * Made by
 *   gen_radix.exe 32 --cil-n1c --cil-blocked --cil-split 8.4 --cil-form-tag --cil-bwd --isa avx512_f32 --uarch sapphire_rapids_avx512 --emit-c
 */
#include <immintrin.h>
#include <stddef.h>

static const __m512 _M_RE = { -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f };  /* negate re lanes: x*(+i) */
static const __m512 _ZW0_c = { 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f };
static const __m512 _ZW0_s = { -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f };
static const __m512 _ZW1_c = { 0.980785251f, 0.980785251f, 0.980785251f, 0.980785251f, 0.980785251f, 0.980785251f, 0.980785251f, 0.980785251f, 0.980785251f, 0.980785251f, 0.980785251f, 0.980785251f, 0.980785251f, 0.980785251f, 0.980785251f, 0.980785251f };
static const __m512 _ZW1_s = { -0.195090324f, 0.195090324f, -0.195090324f, 0.195090324f, -0.195090324f, 0.195090324f, -0.195090324f, 0.195090324f, -0.195090324f, 0.195090324f, -0.195090324f, 0.195090324f, -0.195090324f, 0.195090324f, -0.195090324f, 0.195090324f };
static const __m512 _ZW10_c = { -0.923879504f, -0.923879504f, -0.923879504f, -0.923879504f, -0.923879504f, -0.923879504f, -0.923879504f, -0.923879504f, -0.923879504f, -0.923879504f, -0.923879504f, -0.923879504f, -0.923879504f, -0.923879504f, -0.923879504f, -0.923879504f };
static const __m512 _ZW10_s = { -0.382683426f, 0.382683426f, -0.382683426f, 0.382683426f, -0.382683426f, 0.382683426f, -0.382683426f, 0.382683426f, -0.382683426f, 0.382683426f, -0.382683426f, 0.382683426f, -0.382683426f, 0.382683426f, -0.382683426f, 0.382683426f };
static const __m512 _ZW11_c = { -0.195090324f, -0.195090324f, -0.195090324f, -0.195090324f, -0.195090324f, -0.195090324f, -0.195090324f, -0.195090324f, -0.195090324f, -0.195090324f, -0.195090324f, -0.195090324f, -0.195090324f, -0.195090324f, -0.195090324f, -0.195090324f };
static const __m512 _ZW11_s = { -0.980785251f, 0.980785251f, -0.980785251f, 0.980785251f, -0.980785251f, 0.980785251f, -0.980785251f, 0.980785251f, -0.980785251f, 0.980785251f, -0.980785251f, 0.980785251f, -0.980785251f, 0.980785251f, -0.980785251f, 0.980785251f };
static const __m512 _ZW12_c = { -0.980785251f, -0.980785251f, -0.980785251f, -0.980785251f, -0.980785251f, -0.980785251f, -0.980785251f, -0.980785251f, -0.980785251f, -0.980785251f, -0.980785251f, -0.980785251f, -0.980785251f, -0.980785251f, -0.980785251f, -0.980785251f };
static const __m512 _ZW12_s = { -0.195090324f, 0.195090324f, -0.195090324f, 0.195090324f, -0.195090324f, 0.195090324f, -0.195090324f, 0.195090324f, -0.195090324f, 0.195090324f, -0.195090324f, 0.195090324f, -0.195090324f, 0.195090324f, -0.195090324f, 0.195090324f };
static const __m512 _ZW13_c = { -0.923879504f, -0.923879504f, -0.923879504f, -0.923879504f, -0.923879504f, -0.923879504f, -0.923879504f, -0.923879504f, -0.923879504f, -0.923879504f, -0.923879504f, -0.923879504f, -0.923879504f, -0.923879504f, -0.923879504f, -0.923879504f };
static const __m512 _ZW13_s = { 0.382683426f, -0.382683426f, 0.382683426f, -0.382683426f, 0.382683426f, -0.382683426f, 0.382683426f, -0.382683426f, 0.382683426f, -0.382683426f, 0.382683426f, -0.382683426f, 0.382683426f, -0.382683426f, 0.382683426f, -0.382683426f };
static const __m512 _ZW14_c = { -0.555570245f, -0.555570245f, -0.555570245f, -0.555570245f, -0.555570245f, -0.555570245f, -0.555570245f, -0.555570245f, -0.555570245f, -0.555570245f, -0.555570245f, -0.555570245f, -0.555570245f, -0.555570245f, -0.555570245f, -0.555570245f };
static const __m512 _ZW14_s = { 0.831469595f, -0.831469595f, 0.831469595f, -0.831469595f, 0.831469595f, -0.831469595f, 0.831469595f, -0.831469595f, 0.831469595f, -0.831469595f, 0.831469595f, -0.831469595f, 0.831469595f, -0.831469595f, 0.831469595f, -0.831469595f };
static const __m512 _ZW2_c = { 0.923879504f, 0.923879504f, 0.923879504f, 0.923879504f, 0.923879504f, 0.923879504f, 0.923879504f, 0.923879504f, 0.923879504f, 0.923879504f, 0.923879504f, 0.923879504f, 0.923879504f, 0.923879504f, 0.923879504f, 0.923879504f };
static const __m512 _ZW2_s = { -0.382683426f, 0.382683426f, -0.382683426f, 0.382683426f, -0.382683426f, 0.382683426f, -0.382683426f, 0.382683426f, -0.382683426f, 0.382683426f, -0.382683426f, 0.382683426f, -0.382683426f, 0.382683426f, -0.382683426f, 0.382683426f };
static const __m512 _ZW3_c = { 0.831469595f, 0.831469595f, 0.831469595f, 0.831469595f, 0.831469595f, 0.831469595f, 0.831469595f, 0.831469595f, 0.831469595f, 0.831469595f, 0.831469595f, 0.831469595f, 0.831469595f, 0.831469595f, 0.831469595f, 0.831469595f };
static const __m512 _ZW3_s = { -0.555570245f, 0.555570245f, -0.555570245f, 0.555570245f, -0.555570245f, 0.555570245f, -0.555570245f, 0.555570245f, -0.555570245f, 0.555570245f, -0.555570245f, 0.555570245f, -0.555570245f, 0.555570245f, -0.555570245f, 0.555570245f };
static const __m512 _ZW4_c = { 0.707106769f, 0.707106769f, 0.707106769f, 0.707106769f, 0.707106769f, 0.707106769f, 0.707106769f, 0.707106769f, 0.707106769f, 0.707106769f, 0.707106769f, 0.707106769f, 0.707106769f, 0.707106769f, 0.707106769f, 0.707106769f };
static const __m512 _ZW4_s = { -0.707106769f, 0.707106769f, -0.707106769f, 0.707106769f, -0.707106769f, 0.707106769f, -0.707106769f, 0.707106769f, -0.707106769f, 0.707106769f, -0.707106769f, 0.707106769f, -0.707106769f, 0.707106769f, -0.707106769f, 0.707106769f };
static const __m512 _ZW5_c = { 0.555570245f, 0.555570245f, 0.555570245f, 0.555570245f, 0.555570245f, 0.555570245f, 0.555570245f, 0.555570245f, 0.555570245f, 0.555570245f, 0.555570245f, 0.555570245f, 0.555570245f, 0.555570245f, 0.555570245f, 0.555570245f };
static const __m512 _ZW5_s = { -0.831469595f, 0.831469595f, -0.831469595f, 0.831469595f, -0.831469595f, 0.831469595f, -0.831469595f, 0.831469595f, -0.831469595f, 0.831469595f, -0.831469595f, 0.831469595f, -0.831469595f, 0.831469595f, -0.831469595f, 0.831469595f };
static const __m512 _ZW6_c = { 0.382683426f, 0.382683426f, 0.382683426f, 0.382683426f, 0.382683426f, 0.382683426f, 0.382683426f, 0.382683426f, 0.382683426f, 0.382683426f, 0.382683426f, 0.382683426f, 0.382683426f, 0.382683426f, 0.382683426f, 0.382683426f };
static const __m512 _ZW6_s = { -0.923879504f, 0.923879504f, -0.923879504f, 0.923879504f, -0.923879504f, 0.923879504f, -0.923879504f, 0.923879504f, -0.923879504f, 0.923879504f, -0.923879504f, 0.923879504f, -0.923879504f, 0.923879504f, -0.923879504f, 0.923879504f };
static const __m512 _ZW7_c = { 0.195090324f, 0.195090324f, 0.195090324f, 0.195090324f, 0.195090324f, 0.195090324f, 0.195090324f, 0.195090324f, 0.195090324f, 0.195090324f, 0.195090324f, 0.195090324f, 0.195090324f, 0.195090324f, 0.195090324f, 0.195090324f };
static const __m512 _ZW7_s = { -0.980785251f, 0.980785251f, -0.980785251f, 0.980785251f, -0.980785251f, 0.980785251f, -0.980785251f, 0.980785251f, -0.980785251f, 0.980785251f, -0.980785251f, 0.980785251f, -0.980785251f, 0.980785251f, -0.980785251f, 0.980785251f };
static const __m512 _ZW8_c = { -0.382683426f, -0.382683426f, -0.382683426f, -0.382683426f, -0.382683426f, -0.382683426f, -0.382683426f, -0.382683426f, -0.382683426f, -0.382683426f, -0.382683426f, -0.382683426f, -0.382683426f, -0.382683426f, -0.382683426f, -0.382683426f };
static const __m512 _ZW8_s = { -0.923879504f, 0.923879504f, -0.923879504f, 0.923879504f, -0.923879504f, 0.923879504f, -0.923879504f, 0.923879504f, -0.923879504f, 0.923879504f, -0.923879504f, 0.923879504f, -0.923879504f, 0.923879504f, -0.923879504f, 0.923879504f };
static const __m512 _ZW9_c = { -0.707106769f, -0.707106769f, -0.707106769f, -0.707106769f, -0.707106769f, -0.707106769f, -0.707106769f, -0.707106769f, -0.707106769f, -0.707106769f, -0.707106769f, -0.707106769f, -0.707106769f, -0.707106769f, -0.707106769f, -0.707106769f };
static const __m512 _ZW9_s = { -0.707106769f, 0.707106769f, -0.707106769f, 0.707106769f, -0.707106769f, 0.707106769f, -0.707106769f, 0.707106769f, -0.707106769f, 0.707106769f, -0.707106769f, 0.707106769f, -0.707106769f, 0.707106769f, -0.707106769f, 0.707106769f };

__attribute__((target("avx512f,avx512dq,avx512vl,fma")))
void radix32_z_n1cb84_bwd_avx512_f32(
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
        { /* PASS 1.0: legs {a*8+0} -> S[0..3] */
        const __m512 z0 = _mm512_loadu_ps(&zin[2*((size_t)0*Ls + k)]);
        const __m512 z1 = _mm512_loadu_ps(&zin[2*((size_t)8*Ls + k)]);
        const __m512 z2 = _mm512_loadu_ps(&zin[2*((size_t)16*Ls + k)]);
        const __m512 z3 = _mm512_loadu_ps(&zin[2*((size_t)24*Ls + k)]);
        const __m512 z4 = _mm512_sub_ps(z0, z2);
        const __m512 z5 = _mm512_add_ps(z0, z2);
        const __m512 z6 = _mm512_sub_ps(z1, z3);
        const __m512 z7 = _mm512_add_ps(z1, z3);
        const __m512 z8 = _mm512_sub_ps(z5, z7);
        const __m512 z9 = _mm512_add_ps(z5, z7);
        const __m512 z11 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z6, 0xB1), z4);
        const __m512 z12 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z6, 0xB1), z4);
        _mm512_storeu_ps(&S[0], z9);
        _mm512_storeu_ps(&S[16], z12);
        _mm512_storeu_ps(&S[32], z8);
        _mm512_storeu_ps(&S[48], z11);
        }
        { /* PASS 1.1: legs {a*8+1} -> S[4..7] */
        const __m512 z0 = _mm512_loadu_ps(&zin[2*((size_t)1*Ls + k)]);
        const __m512 z1 = _mm512_loadu_ps(&zin[2*((size_t)9*Ls + k)]);
        const __m512 z2 = _mm512_loadu_ps(&zin[2*((size_t)17*Ls + k)]);
        const __m512 z3 = _mm512_loadu_ps(&zin[2*((size_t)25*Ls + k)]);
        const __m512 z4 = _mm512_sub_ps(z0, z2);
        const __m512 z5 = _mm512_add_ps(z0, z2);
        const __m512 z6 = _mm512_sub_ps(z1, z3);
        const __m512 z7 = _mm512_add_ps(z1, z3);
        const __m512 z8 = _mm512_sub_ps(z5, z7);
        const __m512 z9 = _mm512_add_ps(z5, z7);
        const __m512 z11 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z6, 0xB1), z4);
        const __m512 z12 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z6, 0xB1), z4);
        _mm512_storeu_ps(&S[64], z9);
        _mm512_storeu_ps(&S[80], z12);
        _mm512_storeu_ps(&S[96], z8);
        _mm512_storeu_ps(&S[112], z11);
        }
        { /* PASS 1.2: legs {a*8+2} -> S[8..11] */
        const __m512 z0 = _mm512_loadu_ps(&zin[2*((size_t)2*Ls + k)]);
        const __m512 z1 = _mm512_loadu_ps(&zin[2*((size_t)10*Ls + k)]);
        const __m512 z2 = _mm512_loadu_ps(&zin[2*((size_t)18*Ls + k)]);
        const __m512 z3 = _mm512_loadu_ps(&zin[2*((size_t)26*Ls + k)]);
        const __m512 z4 = _mm512_sub_ps(z0, z2);
        const __m512 z5 = _mm512_add_ps(z0, z2);
        const __m512 z6 = _mm512_sub_ps(z1, z3);
        const __m512 z7 = _mm512_add_ps(z1, z3);
        const __m512 z8 = _mm512_sub_ps(z5, z7);
        const __m512 z9 = _mm512_add_ps(z5, z7);
        const __m512 z11 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z6, 0xB1), z4);
        const __m512 z12 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z6, 0xB1), z4);
        _mm512_storeu_ps(&S[128], z9);
        _mm512_storeu_ps(&S[144], z12);
        _mm512_storeu_ps(&S[160], z8);
        _mm512_storeu_ps(&S[176], z11);
        }
        { /* PASS 1.3: legs {a*8+3} -> S[12..15] */
        const __m512 z0 = _mm512_loadu_ps(&zin[2*((size_t)3*Ls + k)]);
        const __m512 z1 = _mm512_loadu_ps(&zin[2*((size_t)11*Ls + k)]);
        const __m512 z2 = _mm512_loadu_ps(&zin[2*((size_t)19*Ls + k)]);
        const __m512 z3 = _mm512_loadu_ps(&zin[2*((size_t)27*Ls + k)]);
        const __m512 z4 = _mm512_sub_ps(z0, z2);
        const __m512 z5 = _mm512_add_ps(z0, z2);
        const __m512 z6 = _mm512_sub_ps(z1, z3);
        const __m512 z7 = _mm512_add_ps(z1, z3);
        const __m512 z8 = _mm512_sub_ps(z5, z7);
        const __m512 z9 = _mm512_add_ps(z5, z7);
        const __m512 z11 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z6, 0xB1), z4);
        const __m512 z12 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z6, 0xB1), z4);
        _mm512_storeu_ps(&S[192], z9);
        _mm512_storeu_ps(&S[208], z12);
        _mm512_storeu_ps(&S[224], z8);
        _mm512_storeu_ps(&S[240], z11);
        }
        { /* PASS 1.4: legs {a*8+4} -> S[16..19] */
        const __m512 z0 = _mm512_loadu_ps(&zin[2*((size_t)4*Ls + k)]);
        const __m512 z1 = _mm512_loadu_ps(&zin[2*((size_t)12*Ls + k)]);
        const __m512 z2 = _mm512_loadu_ps(&zin[2*((size_t)20*Ls + k)]);
        const __m512 z3 = _mm512_loadu_ps(&zin[2*((size_t)28*Ls + k)]);
        const __m512 z4 = _mm512_sub_ps(z0, z2);
        const __m512 z5 = _mm512_add_ps(z0, z2);
        const __m512 z6 = _mm512_sub_ps(z1, z3);
        const __m512 z7 = _mm512_add_ps(z1, z3);
        const __m512 z8 = _mm512_sub_ps(z5, z7);
        const __m512 z9 = _mm512_add_ps(z5, z7);
        const __m512 z11 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z6, 0xB1), z4);
        const __m512 z12 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z6, 0xB1), z4);
        _mm512_storeu_ps(&S[256], z9);
        _mm512_storeu_ps(&S[272], z12);
        _mm512_storeu_ps(&S[288], z8);
        _mm512_storeu_ps(&S[304], z11);
        }
        { /* PASS 1.5: legs {a*8+5} -> S[20..23] */
        const __m512 z0 = _mm512_loadu_ps(&zin[2*((size_t)5*Ls + k)]);
        const __m512 z1 = _mm512_loadu_ps(&zin[2*((size_t)13*Ls + k)]);
        const __m512 z2 = _mm512_loadu_ps(&zin[2*((size_t)21*Ls + k)]);
        const __m512 z3 = _mm512_loadu_ps(&zin[2*((size_t)29*Ls + k)]);
        const __m512 z4 = _mm512_sub_ps(z0, z2);
        const __m512 z5 = _mm512_add_ps(z0, z2);
        const __m512 z6 = _mm512_sub_ps(z1, z3);
        const __m512 z7 = _mm512_add_ps(z1, z3);
        const __m512 z8 = _mm512_sub_ps(z5, z7);
        const __m512 z9 = _mm512_add_ps(z5, z7);
        const __m512 z11 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z6, 0xB1), z4);
        const __m512 z12 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z6, 0xB1), z4);
        _mm512_storeu_ps(&S[320], z9);
        _mm512_storeu_ps(&S[336], z12);
        _mm512_storeu_ps(&S[352], z8);
        _mm512_storeu_ps(&S[368], z11);
        }
        { /* PASS 1.6: legs {a*8+6} -> S[24..27] */
        const __m512 z0 = _mm512_loadu_ps(&zin[2*((size_t)6*Ls + k)]);
        const __m512 z1 = _mm512_loadu_ps(&zin[2*((size_t)14*Ls + k)]);
        const __m512 z2 = _mm512_loadu_ps(&zin[2*((size_t)22*Ls + k)]);
        const __m512 z3 = _mm512_loadu_ps(&zin[2*((size_t)30*Ls + k)]);
        const __m512 z4 = _mm512_sub_ps(z0, z2);
        const __m512 z5 = _mm512_add_ps(z0, z2);
        const __m512 z6 = _mm512_sub_ps(z1, z3);
        const __m512 z7 = _mm512_add_ps(z1, z3);
        const __m512 z8 = _mm512_sub_ps(z5, z7);
        const __m512 z9 = _mm512_add_ps(z5, z7);
        const __m512 z11 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z6, 0xB1), z4);
        const __m512 z12 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z6, 0xB1), z4);
        _mm512_storeu_ps(&S[384], z9);
        _mm512_storeu_ps(&S[400], z12);
        _mm512_storeu_ps(&S[416], z8);
        _mm512_storeu_ps(&S[432], z11);
        }
        { /* PASS 1.7: legs {a*8+7} -> S[28..31] */
        const __m512 z0 = _mm512_loadu_ps(&zin[2*((size_t)7*Ls + k)]);
        const __m512 z1 = _mm512_loadu_ps(&zin[2*((size_t)15*Ls + k)]);
        const __m512 z2 = _mm512_loadu_ps(&zin[2*((size_t)23*Ls + k)]);
        const __m512 z3 = _mm512_loadu_ps(&zin[2*((size_t)31*Ls + k)]);
        const __m512 z4 = _mm512_sub_ps(z0, z2);
        const __m512 z5 = _mm512_add_ps(z0, z2);
        const __m512 z6 = _mm512_sub_ps(z1, z3);
        const __m512 z7 = _mm512_add_ps(z1, z3);
        const __m512 z8 = _mm512_sub_ps(z5, z7);
        const __m512 z9 = _mm512_add_ps(z5, z7);
        const __m512 z11 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z6, 0xB1), z4);
        const __m512 z12 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z6, 0xB1), z4);
        _mm512_storeu_ps(&S[448], z9);
        _mm512_storeu_ps(&S[464], z12);
        _mm512_storeu_ps(&S[480], z8);
        _mm512_storeu_ps(&S[496], z11);
        }
        { /* PASS 2.0: S[i*4+0] -> X[0 + 4*k2] */
        const __m512 z0 = _mm512_loadu_ps(&S[0]);
        const __m512 z1 = _mm512_loadu_ps(&S[64]);
        const __m512 z2 = _mm512_loadu_ps(&S[128]);
        const __m512 z3 = _mm512_loadu_ps(&S[192]);
        const __m512 z4 = _mm512_loadu_ps(&S[256]);
        const __m512 z5 = _mm512_loadu_ps(&S[320]);
        const __m512 z6 = _mm512_loadu_ps(&S[384]);
        const __m512 z7 = _mm512_loadu_ps(&S[448]);
        const __m512 z8 = _mm512_sub_ps(z0, z4);
        const __m512 z9 = _mm512_add_ps(z0, z4);
        const __m512 z17 = _mm512_sub_ps(z1, z5);
        const __m512 z18 = _mm512_add_ps(z1, z5);
        const __m512 z10 = _mm512_sub_ps(z2, z6);
        const __m512 z11 = _mm512_add_ps(z2, z6);
        const __m512 z12 = _mm512_sub_ps(z9, z11);
        const __m512 z13 = _mm512_add_ps(z9, z11);
        const __m512 z15 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z10, 0xB1), z8);
        const __m512 z16 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z10, 0xB1), z8);
        const __m512 z19 = _mm512_sub_ps(z3, z7);
        const __m512 z20 = _mm512_add_ps(z3, z7);
        const __m512 z24 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z19, 0xB1), z17);
        const __m512 z25 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z19, 0xB1), z17);
        const __m512 z21 = _mm512_sub_ps(z18, z20);
        const __m512 z35 = _mm512_xor_ps(_mm512_permute_ps(z24, 0xB1), _M_RE);
        const __m512 z22 = _mm512_add_ps(z18, z20);
        const __m512 z26 = _mm512_sub_ps(z13, z22);
        const __m512 z27 = _mm512_add_ps(z13, z22);
        const __m512 z33 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z21, 0xB1), z12);
        const __m512 z34 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z21, 0xB1), z12);
        const __m512 z29 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z25, 0xB1), z25);
        const __m512 z30 = _mm512_fnmadd_ps(_mm512_set1_ps(0.707106769f), z29, z16);
        const __m512 z31 = _mm512_fmadd_ps(_mm512_set1_ps(0.707106769f), z29, z16);
        const __m512 z36 = _mm512_sub_ps(z35, z24);
        const __m512 z37 = _mm512_fnmadd_ps(_mm512_set1_ps(0.707106769f), z36, z15);
        const __m512 z38 = _mm512_fmadd_ps(_mm512_set1_ps(0.707106769f), z36, z15);
        _mm512_storeu_ps(&zout[2*((size_t)0*OLs + k)], z27);
        _mm512_storeu_ps(&zout[2*((size_t)4*OLs + k)], z31);
        _mm512_storeu_ps(&zout[2*((size_t)8*OLs + k)], z34);
        _mm512_storeu_ps(&zout[2*((size_t)12*OLs + k)], z38);
        _mm512_storeu_ps(&zout[2*((size_t)16*OLs + k)], z26);
        _mm512_storeu_ps(&zout[2*((size_t)20*OLs + k)], z30);
        _mm512_storeu_ps(&zout[2*((size_t)24*OLs + k)], z33);
        _mm512_storeu_ps(&zout[2*((size_t)28*OLs + k)], z37);
        }
        { /* PASS 2.1: S[i*4+1] -> X[1 + 4*k2] */
        const __m512 z0 = _mm512_loadu_ps(&S[16]);
        const __m512 z1 = _mm512_loadu_ps(&S[80]);
        const __m512 z2 = _mm512_loadu_ps(&S[144]);
        const __m512 z3 = _mm512_loadu_ps(&S[208]);
        const __m512 z4 = _mm512_loadu_ps(&S[272]);
        const __m512 z5 = _mm512_loadu_ps(&S[336]);
        const __m512 z6 = _mm512_loadu_ps(&S[400]);
        const __m512 z7 = _mm512_loadu_ps(&S[464]);
        const __m512 z8 = _mm512_fmadd_ps(_ZW1_c, z1, _mm512_mul_ps(_ZW1_s, _mm512_permute_ps(z1, 0xB1)));
        const __m512 z9 = _mm512_fmadd_ps(_ZW2_c, z2, _mm512_mul_ps(_ZW2_s, _mm512_permute_ps(z2, 0xB1)));
        const __m512 z10 = _mm512_fmadd_ps(_ZW3_c, z3, _mm512_mul_ps(_ZW3_s, _mm512_permute_ps(z3, 0xB1)));
        const __m512 z11 = _mm512_fmadd_ps(_ZW4_c, z4, _mm512_mul_ps(_ZW4_s, _mm512_permute_ps(z4, 0xB1)));
        const __m512 z15 = _mm512_sub_ps(z0, z11);
        const __m512 z16 = _mm512_add_ps(z0, z11);
        const __m512 z12 = _mm512_fmadd_ps(_ZW5_c, z5, _mm512_mul_ps(_ZW5_s, _mm512_permute_ps(z5, 0xB1)));
        const __m512 z24 = _mm512_sub_ps(z8, z12);
        const __m512 z25 = _mm512_add_ps(z8, z12);
        const __m512 z13 = _mm512_fmadd_ps(_ZW6_c, z6, _mm512_mul_ps(_ZW6_s, _mm512_permute_ps(z6, 0xB1)));
        const __m512 z17 = _mm512_sub_ps(z9, z13);
        const __m512 z18 = _mm512_add_ps(z9, z13);
        const __m512 z19 = _mm512_sub_ps(z16, z18);
        const __m512 z20 = _mm512_add_ps(z16, z18);
        const __m512 z22 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z17, 0xB1), z15);
        const __m512 z23 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z17, 0xB1), z15);
        const __m512 z14 = _mm512_fmadd_ps(_ZW7_c, z7, _mm512_mul_ps(_ZW7_s, _mm512_permute_ps(z7, 0xB1)));
        const __m512 z26 = _mm512_sub_ps(z10, z14);
        const __m512 z27 = _mm512_add_ps(z10, z14);
        const __m512 z31 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z26, 0xB1), z24);
        const __m512 z32 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z26, 0xB1), z24);
        const __m512 z28 = _mm512_sub_ps(z25, z27);
        const __m512 z42 = _mm512_xor_ps(_mm512_permute_ps(z31, 0xB1), _M_RE);
        const __m512 z29 = _mm512_add_ps(z25, z27);
        const __m512 z33 = _mm512_sub_ps(z20, z29);
        const __m512 z34 = _mm512_add_ps(z20, z29);
        const __m512 z40 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z28, 0xB1), z19);
        const __m512 z41 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z28, 0xB1), z19);
        const __m512 z36 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z32, 0xB1), z32);
        const __m512 z37 = _mm512_fnmadd_ps(_mm512_set1_ps(0.707106769f), z36, z23);
        const __m512 z38 = _mm512_fmadd_ps(_mm512_set1_ps(0.707106769f), z36, z23);
        const __m512 z43 = _mm512_sub_ps(z42, z31);
        const __m512 z44 = _mm512_fnmadd_ps(_mm512_set1_ps(0.707106769f), z43, z22);
        const __m512 z45 = _mm512_fmadd_ps(_mm512_set1_ps(0.707106769f), z43, z22);
        _mm512_storeu_ps(&zout[2*((size_t)1*OLs + k)], z34);
        _mm512_storeu_ps(&zout[2*((size_t)5*OLs + k)], z38);
        _mm512_storeu_ps(&zout[2*((size_t)9*OLs + k)], z41);
        _mm512_storeu_ps(&zout[2*((size_t)13*OLs + k)], z45);
        _mm512_storeu_ps(&zout[2*((size_t)17*OLs + k)], z33);
        _mm512_storeu_ps(&zout[2*((size_t)21*OLs + k)], z37);
        _mm512_storeu_ps(&zout[2*((size_t)25*OLs + k)], z40);
        _mm512_storeu_ps(&zout[2*((size_t)29*OLs + k)], z44);
        }
        { /* PASS 2.2: S[i*4+2] -> X[2 + 4*k2] */
        const __m512 z0 = _mm512_loadu_ps(&S[32]);
        const __m512 z1 = _mm512_loadu_ps(&S[96]);
        const __m512 z2 = _mm512_loadu_ps(&S[160]);
        const __m512 z3 = _mm512_loadu_ps(&S[224]);
        const __m512 z4 = _mm512_loadu_ps(&S[288]);
        const __m512 z5 = _mm512_loadu_ps(&S[352]);
        const __m512 z6 = _mm512_loadu_ps(&S[416]);
        const __m512 z7 = _mm512_loadu_ps(&S[480]);
        const __m512 z8 = _mm512_fmadd_ps(_ZW2_c, z1, _mm512_mul_ps(_ZW2_s, _mm512_permute_ps(z1, 0xB1)));
        const __m512 z9 = _mm512_fmadd_ps(_ZW4_c, z2, _mm512_mul_ps(_ZW4_s, _mm512_permute_ps(z2, 0xB1)));
        const __m512 z10 = _mm512_fmadd_ps(_ZW6_c, z3, _mm512_mul_ps(_ZW6_s, _mm512_permute_ps(z3, 0xB1)));
        const __m512 z15 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z4, 0xB1), z0);
        const __m512 z16 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z4, 0xB1), z0);
        const __m512 z12 = _mm512_fmadd_ps(_ZW8_c, z5, _mm512_mul_ps(_ZW8_s, _mm512_permute_ps(z5, 0xB1)));
        const __m512 z24 = _mm512_sub_ps(z8, z12);
        const __m512 z25 = _mm512_add_ps(z8, z12);
        const __m512 z13 = _mm512_fmadd_ps(_ZW9_c, z6, _mm512_mul_ps(_ZW9_s, _mm512_permute_ps(z6, 0xB1)));
        const __m512 z17 = _mm512_sub_ps(z9, z13);
        const __m512 z18 = _mm512_add_ps(z9, z13);
        const __m512 z19 = _mm512_sub_ps(z16, z18);
        const __m512 z20 = _mm512_add_ps(z16, z18);
        const __m512 z22 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z17, 0xB1), z15);
        const __m512 z23 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z17, 0xB1), z15);
        const __m512 z14 = _mm512_fmadd_ps(_ZW10_c, z7, _mm512_mul_ps(_ZW10_s, _mm512_permute_ps(z7, 0xB1)));
        const __m512 z26 = _mm512_sub_ps(z10, z14);
        const __m512 z27 = _mm512_add_ps(z10, z14);
        const __m512 z31 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z26, 0xB1), z24);
        const __m512 z32 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z26, 0xB1), z24);
        const __m512 z28 = _mm512_sub_ps(z25, z27);
        const __m512 z42 = _mm512_xor_ps(_mm512_permute_ps(z31, 0xB1), _M_RE);
        const __m512 z29 = _mm512_add_ps(z25, z27);
        const __m512 z33 = _mm512_sub_ps(z20, z29);
        const __m512 z34 = _mm512_add_ps(z20, z29);
        const __m512 z40 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z28, 0xB1), z19);
        const __m512 z41 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z28, 0xB1), z19);
        const __m512 z36 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z32, 0xB1), z32);
        const __m512 z37 = _mm512_fnmadd_ps(_mm512_set1_ps(0.707106769f), z36, z23);
        const __m512 z38 = _mm512_fmadd_ps(_mm512_set1_ps(0.707106769f), z36, z23);
        const __m512 z43 = _mm512_sub_ps(z42, z31);
        const __m512 z44 = _mm512_fnmadd_ps(_mm512_set1_ps(0.707106769f), z43, z22);
        const __m512 z45 = _mm512_fmadd_ps(_mm512_set1_ps(0.707106769f), z43, z22);
        _mm512_storeu_ps(&zout[2*((size_t)2*OLs + k)], z34);
        _mm512_storeu_ps(&zout[2*((size_t)6*OLs + k)], z38);
        _mm512_storeu_ps(&zout[2*((size_t)10*OLs + k)], z41);
        _mm512_storeu_ps(&zout[2*((size_t)14*OLs + k)], z45);
        _mm512_storeu_ps(&zout[2*((size_t)18*OLs + k)], z33);
        _mm512_storeu_ps(&zout[2*((size_t)22*OLs + k)], z37);
        _mm512_storeu_ps(&zout[2*((size_t)26*OLs + k)], z40);
        _mm512_storeu_ps(&zout[2*((size_t)30*OLs + k)], z44);
        }
        { /* PASS 2.3: S[i*4+3] -> X[3 + 4*k2] */
        const __m512 z0 = _mm512_loadu_ps(&S[48]);
        const __m512 z1 = _mm512_loadu_ps(&S[112]);
        const __m512 z2 = _mm512_loadu_ps(&S[176]);
        const __m512 z3 = _mm512_loadu_ps(&S[240]);
        const __m512 z4 = _mm512_loadu_ps(&S[304]);
        const __m512 z5 = _mm512_loadu_ps(&S[368]);
        const __m512 z6 = _mm512_loadu_ps(&S[432]);
        const __m512 z7 = _mm512_loadu_ps(&S[496]);
        const __m512 z8 = _mm512_fmadd_ps(_ZW3_c, z1, _mm512_mul_ps(_ZW3_s, _mm512_permute_ps(z1, 0xB1)));
        const __m512 z9 = _mm512_fmadd_ps(_ZW6_c, z2, _mm512_mul_ps(_ZW6_s, _mm512_permute_ps(z2, 0xB1)));
        const __m512 z10 = _mm512_fmadd_ps(_ZW11_c, z3, _mm512_mul_ps(_ZW11_s, _mm512_permute_ps(z3, 0xB1)));
        const __m512 z11 = _mm512_fmadd_ps(_ZW9_c, z4, _mm512_mul_ps(_ZW9_s, _mm512_permute_ps(z4, 0xB1)));
        const __m512 z15 = _mm512_sub_ps(z0, z11);
        const __m512 z16 = _mm512_add_ps(z0, z11);
        const __m512 z12 = _mm512_fmadd_ps(_ZW12_c, z5, _mm512_mul_ps(_ZW12_s, _mm512_permute_ps(z5, 0xB1)));
        const __m512 z24 = _mm512_sub_ps(z8, z12);
        const __m512 z25 = _mm512_add_ps(z8, z12);
        const __m512 z13 = _mm512_fmadd_ps(_ZW13_c, z6, _mm512_mul_ps(_ZW13_s, _mm512_permute_ps(z6, 0xB1)));
        const __m512 z17 = _mm512_sub_ps(z9, z13);
        const __m512 z18 = _mm512_add_ps(z9, z13);
        const __m512 z19 = _mm512_sub_ps(z16, z18);
        const __m512 z20 = _mm512_add_ps(z16, z18);
        const __m512 z22 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z17, 0xB1), z15);
        const __m512 z23 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z17, 0xB1), z15);
        const __m512 z14 = _mm512_fmadd_ps(_ZW14_c, z7, _mm512_mul_ps(_ZW14_s, _mm512_permute_ps(z7, 0xB1)));
        const __m512 z26 = _mm512_sub_ps(z10, z14);
        const __m512 z27 = _mm512_add_ps(z10, z14);
        const __m512 z31 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z26, 0xB1), z24);
        const __m512 z32 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z26, 0xB1), z24);
        const __m512 z28 = _mm512_sub_ps(z25, z27);
        const __m512 z42 = _mm512_xor_ps(_mm512_permute_ps(z31, 0xB1), _M_RE);
        const __m512 z29 = _mm512_add_ps(z25, z27);
        const __m512 z33 = _mm512_sub_ps(z20, z29);
        const __m512 z34 = _mm512_add_ps(z20, z29);
        const __m512 z40 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z28, 0xB1), z19);
        const __m512 z41 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z28, 0xB1), z19);
        const __m512 z36 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z32, 0xB1), z32);
        const __m512 z37 = _mm512_fnmadd_ps(_mm512_set1_ps(0.707106769f), z36, z23);
        const __m512 z38 = _mm512_fmadd_ps(_mm512_set1_ps(0.707106769f), z36, z23);
        const __m512 z43 = _mm512_sub_ps(z42, z31);
        const __m512 z44 = _mm512_fnmadd_ps(_mm512_set1_ps(0.707106769f), z43, z22);
        const __m512 z45 = _mm512_fmadd_ps(_mm512_set1_ps(0.707106769f), z43, z22);
        _mm512_storeu_ps(&zout[2*((size_t)3*OLs + k)], z34);
        _mm512_storeu_ps(&zout[2*((size_t)7*OLs + k)], z38);
        _mm512_storeu_ps(&zout[2*((size_t)11*OLs + k)], z41);
        _mm512_storeu_ps(&zout[2*((size_t)15*OLs + k)], z45);
        _mm512_storeu_ps(&zout[2*((size_t)19*OLs + k)], z33);
        _mm512_storeu_ps(&zout[2*((size_t)23*OLs + k)], z37);
        _mm512_storeu_ps(&zout[2*((size_t)27*OLs + k)], z40);
        _mm512_storeu_ps(&zout[2*((size_t)31*OLs + k)], z44);
        }
    }
    if (k < count) {  /* FP32 tail: 1..7 leftover complex in ONE k-masked zmm pass (the blocked passes) */
        const __mmask16 _tm = (__mmask16)((1u << (2u * (unsigned)(count - k))) - 1u);
        { /* PASS 1.0: legs {a*8+0} -> S[0..3] */
        const __m512 z0 = _mm512_maskz_loadu_ps(_tm, &zin[2*((size_t)0*Ls + k)]);
        const __m512 z1 = _mm512_maskz_loadu_ps(_tm, &zin[2*((size_t)8*Ls + k)]);
        const __m512 z2 = _mm512_maskz_loadu_ps(_tm, &zin[2*((size_t)16*Ls + k)]);
        const __m512 z3 = _mm512_maskz_loadu_ps(_tm, &zin[2*((size_t)24*Ls + k)]);
        const __m512 z4 = _mm512_sub_ps(z0, z2);
        const __m512 z5 = _mm512_add_ps(z0, z2);
        const __m512 z6 = _mm512_sub_ps(z1, z3);
        const __m512 z7 = _mm512_add_ps(z1, z3);
        const __m512 z8 = _mm512_sub_ps(z5, z7);
        const __m512 z9 = _mm512_add_ps(z5, z7);
        const __m512 z11 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z6, 0xB1), z4);
        const __m512 z12 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z6, 0xB1), z4);
        _mm512_storeu_ps(&S[0], z9);
        _mm512_storeu_ps(&S[16], z12);
        _mm512_storeu_ps(&S[32], z8);
        _mm512_storeu_ps(&S[48], z11);
        }
        { /* PASS 1.1: legs {a*8+1} -> S[4..7] */
        const __m512 z0 = _mm512_maskz_loadu_ps(_tm, &zin[2*((size_t)1*Ls + k)]);
        const __m512 z1 = _mm512_maskz_loadu_ps(_tm, &zin[2*((size_t)9*Ls + k)]);
        const __m512 z2 = _mm512_maskz_loadu_ps(_tm, &zin[2*((size_t)17*Ls + k)]);
        const __m512 z3 = _mm512_maskz_loadu_ps(_tm, &zin[2*((size_t)25*Ls + k)]);
        const __m512 z4 = _mm512_sub_ps(z0, z2);
        const __m512 z5 = _mm512_add_ps(z0, z2);
        const __m512 z6 = _mm512_sub_ps(z1, z3);
        const __m512 z7 = _mm512_add_ps(z1, z3);
        const __m512 z8 = _mm512_sub_ps(z5, z7);
        const __m512 z9 = _mm512_add_ps(z5, z7);
        const __m512 z11 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z6, 0xB1), z4);
        const __m512 z12 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z6, 0xB1), z4);
        _mm512_storeu_ps(&S[64], z9);
        _mm512_storeu_ps(&S[80], z12);
        _mm512_storeu_ps(&S[96], z8);
        _mm512_storeu_ps(&S[112], z11);
        }
        { /* PASS 1.2: legs {a*8+2} -> S[8..11] */
        const __m512 z0 = _mm512_maskz_loadu_ps(_tm, &zin[2*((size_t)2*Ls + k)]);
        const __m512 z1 = _mm512_maskz_loadu_ps(_tm, &zin[2*((size_t)10*Ls + k)]);
        const __m512 z2 = _mm512_maskz_loadu_ps(_tm, &zin[2*((size_t)18*Ls + k)]);
        const __m512 z3 = _mm512_maskz_loadu_ps(_tm, &zin[2*((size_t)26*Ls + k)]);
        const __m512 z4 = _mm512_sub_ps(z0, z2);
        const __m512 z5 = _mm512_add_ps(z0, z2);
        const __m512 z6 = _mm512_sub_ps(z1, z3);
        const __m512 z7 = _mm512_add_ps(z1, z3);
        const __m512 z8 = _mm512_sub_ps(z5, z7);
        const __m512 z9 = _mm512_add_ps(z5, z7);
        const __m512 z11 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z6, 0xB1), z4);
        const __m512 z12 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z6, 0xB1), z4);
        _mm512_storeu_ps(&S[128], z9);
        _mm512_storeu_ps(&S[144], z12);
        _mm512_storeu_ps(&S[160], z8);
        _mm512_storeu_ps(&S[176], z11);
        }
        { /* PASS 1.3: legs {a*8+3} -> S[12..15] */
        const __m512 z0 = _mm512_maskz_loadu_ps(_tm, &zin[2*((size_t)3*Ls + k)]);
        const __m512 z1 = _mm512_maskz_loadu_ps(_tm, &zin[2*((size_t)11*Ls + k)]);
        const __m512 z2 = _mm512_maskz_loadu_ps(_tm, &zin[2*((size_t)19*Ls + k)]);
        const __m512 z3 = _mm512_maskz_loadu_ps(_tm, &zin[2*((size_t)27*Ls + k)]);
        const __m512 z4 = _mm512_sub_ps(z0, z2);
        const __m512 z5 = _mm512_add_ps(z0, z2);
        const __m512 z6 = _mm512_sub_ps(z1, z3);
        const __m512 z7 = _mm512_add_ps(z1, z3);
        const __m512 z8 = _mm512_sub_ps(z5, z7);
        const __m512 z9 = _mm512_add_ps(z5, z7);
        const __m512 z11 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z6, 0xB1), z4);
        const __m512 z12 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z6, 0xB1), z4);
        _mm512_storeu_ps(&S[192], z9);
        _mm512_storeu_ps(&S[208], z12);
        _mm512_storeu_ps(&S[224], z8);
        _mm512_storeu_ps(&S[240], z11);
        }
        { /* PASS 1.4: legs {a*8+4} -> S[16..19] */
        const __m512 z0 = _mm512_maskz_loadu_ps(_tm, &zin[2*((size_t)4*Ls + k)]);
        const __m512 z1 = _mm512_maskz_loadu_ps(_tm, &zin[2*((size_t)12*Ls + k)]);
        const __m512 z2 = _mm512_maskz_loadu_ps(_tm, &zin[2*((size_t)20*Ls + k)]);
        const __m512 z3 = _mm512_maskz_loadu_ps(_tm, &zin[2*((size_t)28*Ls + k)]);
        const __m512 z4 = _mm512_sub_ps(z0, z2);
        const __m512 z5 = _mm512_add_ps(z0, z2);
        const __m512 z6 = _mm512_sub_ps(z1, z3);
        const __m512 z7 = _mm512_add_ps(z1, z3);
        const __m512 z8 = _mm512_sub_ps(z5, z7);
        const __m512 z9 = _mm512_add_ps(z5, z7);
        const __m512 z11 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z6, 0xB1), z4);
        const __m512 z12 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z6, 0xB1), z4);
        _mm512_storeu_ps(&S[256], z9);
        _mm512_storeu_ps(&S[272], z12);
        _mm512_storeu_ps(&S[288], z8);
        _mm512_storeu_ps(&S[304], z11);
        }
        { /* PASS 1.5: legs {a*8+5} -> S[20..23] */
        const __m512 z0 = _mm512_maskz_loadu_ps(_tm, &zin[2*((size_t)5*Ls + k)]);
        const __m512 z1 = _mm512_maskz_loadu_ps(_tm, &zin[2*((size_t)13*Ls + k)]);
        const __m512 z2 = _mm512_maskz_loadu_ps(_tm, &zin[2*((size_t)21*Ls + k)]);
        const __m512 z3 = _mm512_maskz_loadu_ps(_tm, &zin[2*((size_t)29*Ls + k)]);
        const __m512 z4 = _mm512_sub_ps(z0, z2);
        const __m512 z5 = _mm512_add_ps(z0, z2);
        const __m512 z6 = _mm512_sub_ps(z1, z3);
        const __m512 z7 = _mm512_add_ps(z1, z3);
        const __m512 z8 = _mm512_sub_ps(z5, z7);
        const __m512 z9 = _mm512_add_ps(z5, z7);
        const __m512 z11 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z6, 0xB1), z4);
        const __m512 z12 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z6, 0xB1), z4);
        _mm512_storeu_ps(&S[320], z9);
        _mm512_storeu_ps(&S[336], z12);
        _mm512_storeu_ps(&S[352], z8);
        _mm512_storeu_ps(&S[368], z11);
        }
        { /* PASS 1.6: legs {a*8+6} -> S[24..27] */
        const __m512 z0 = _mm512_maskz_loadu_ps(_tm, &zin[2*((size_t)6*Ls + k)]);
        const __m512 z1 = _mm512_maskz_loadu_ps(_tm, &zin[2*((size_t)14*Ls + k)]);
        const __m512 z2 = _mm512_maskz_loadu_ps(_tm, &zin[2*((size_t)22*Ls + k)]);
        const __m512 z3 = _mm512_maskz_loadu_ps(_tm, &zin[2*((size_t)30*Ls + k)]);
        const __m512 z4 = _mm512_sub_ps(z0, z2);
        const __m512 z5 = _mm512_add_ps(z0, z2);
        const __m512 z6 = _mm512_sub_ps(z1, z3);
        const __m512 z7 = _mm512_add_ps(z1, z3);
        const __m512 z8 = _mm512_sub_ps(z5, z7);
        const __m512 z9 = _mm512_add_ps(z5, z7);
        const __m512 z11 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z6, 0xB1), z4);
        const __m512 z12 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z6, 0xB1), z4);
        _mm512_storeu_ps(&S[384], z9);
        _mm512_storeu_ps(&S[400], z12);
        _mm512_storeu_ps(&S[416], z8);
        _mm512_storeu_ps(&S[432], z11);
        }
        { /* PASS 1.7: legs {a*8+7} -> S[28..31] */
        const __m512 z0 = _mm512_maskz_loadu_ps(_tm, &zin[2*((size_t)7*Ls + k)]);
        const __m512 z1 = _mm512_maskz_loadu_ps(_tm, &zin[2*((size_t)15*Ls + k)]);
        const __m512 z2 = _mm512_maskz_loadu_ps(_tm, &zin[2*((size_t)23*Ls + k)]);
        const __m512 z3 = _mm512_maskz_loadu_ps(_tm, &zin[2*((size_t)31*Ls + k)]);
        const __m512 z4 = _mm512_sub_ps(z0, z2);
        const __m512 z5 = _mm512_add_ps(z0, z2);
        const __m512 z6 = _mm512_sub_ps(z1, z3);
        const __m512 z7 = _mm512_add_ps(z1, z3);
        const __m512 z8 = _mm512_sub_ps(z5, z7);
        const __m512 z9 = _mm512_add_ps(z5, z7);
        const __m512 z11 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z6, 0xB1), z4);
        const __m512 z12 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z6, 0xB1), z4);
        _mm512_storeu_ps(&S[448], z9);
        _mm512_storeu_ps(&S[464], z12);
        _mm512_storeu_ps(&S[480], z8);
        _mm512_storeu_ps(&S[496], z11);
        }
        { /* PASS 2.0: S[i*4+0] -> X[0 + 4*k2] */
        const __m512 z0 = _mm512_loadu_ps(&S[0]);
        const __m512 z1 = _mm512_loadu_ps(&S[64]);
        const __m512 z2 = _mm512_loadu_ps(&S[128]);
        const __m512 z3 = _mm512_loadu_ps(&S[192]);
        const __m512 z4 = _mm512_loadu_ps(&S[256]);
        const __m512 z5 = _mm512_loadu_ps(&S[320]);
        const __m512 z6 = _mm512_loadu_ps(&S[384]);
        const __m512 z7 = _mm512_loadu_ps(&S[448]);
        const __m512 z8 = _mm512_sub_ps(z0, z4);
        const __m512 z9 = _mm512_add_ps(z0, z4);
        const __m512 z17 = _mm512_sub_ps(z1, z5);
        const __m512 z18 = _mm512_add_ps(z1, z5);
        const __m512 z10 = _mm512_sub_ps(z2, z6);
        const __m512 z11 = _mm512_add_ps(z2, z6);
        const __m512 z12 = _mm512_sub_ps(z9, z11);
        const __m512 z13 = _mm512_add_ps(z9, z11);
        const __m512 z15 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z10, 0xB1), z8);
        const __m512 z16 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z10, 0xB1), z8);
        const __m512 z19 = _mm512_sub_ps(z3, z7);
        const __m512 z20 = _mm512_add_ps(z3, z7);
        const __m512 z24 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z19, 0xB1), z17);
        const __m512 z25 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z19, 0xB1), z17);
        const __m512 z21 = _mm512_sub_ps(z18, z20);
        const __m512 z35 = _mm512_xor_ps(_mm512_permute_ps(z24, 0xB1), _M_RE);
        const __m512 z22 = _mm512_add_ps(z18, z20);
        const __m512 z26 = _mm512_sub_ps(z13, z22);
        const __m512 z27 = _mm512_add_ps(z13, z22);
        const __m512 z33 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z21, 0xB1), z12);
        const __m512 z34 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z21, 0xB1), z12);
        const __m512 z29 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z25, 0xB1), z25);
        const __m512 z30 = _mm512_fnmadd_ps(_mm512_set1_ps(0.707106769f), z29, z16);
        const __m512 z31 = _mm512_fmadd_ps(_mm512_set1_ps(0.707106769f), z29, z16);
        const __m512 z36 = _mm512_sub_ps(z35, z24);
        const __m512 z37 = _mm512_fnmadd_ps(_mm512_set1_ps(0.707106769f), z36, z15);
        const __m512 z38 = _mm512_fmadd_ps(_mm512_set1_ps(0.707106769f), z36, z15);
        _mm512_mask_storeu_ps(&zout[2*((size_t)0*OLs + k)], _tm, z27);
        _mm512_mask_storeu_ps(&zout[2*((size_t)4*OLs + k)], _tm, z31);
        _mm512_mask_storeu_ps(&zout[2*((size_t)8*OLs + k)], _tm, z34);
        _mm512_mask_storeu_ps(&zout[2*((size_t)12*OLs + k)], _tm, z38);
        _mm512_mask_storeu_ps(&zout[2*((size_t)16*OLs + k)], _tm, z26);
        _mm512_mask_storeu_ps(&zout[2*((size_t)20*OLs + k)], _tm, z30);
        _mm512_mask_storeu_ps(&zout[2*((size_t)24*OLs + k)], _tm, z33);
        _mm512_mask_storeu_ps(&zout[2*((size_t)28*OLs + k)], _tm, z37);
        }
        { /* PASS 2.1: S[i*4+1] -> X[1 + 4*k2] */
        const __m512 z0 = _mm512_loadu_ps(&S[16]);
        const __m512 z1 = _mm512_loadu_ps(&S[80]);
        const __m512 z2 = _mm512_loadu_ps(&S[144]);
        const __m512 z3 = _mm512_loadu_ps(&S[208]);
        const __m512 z4 = _mm512_loadu_ps(&S[272]);
        const __m512 z5 = _mm512_loadu_ps(&S[336]);
        const __m512 z6 = _mm512_loadu_ps(&S[400]);
        const __m512 z7 = _mm512_loadu_ps(&S[464]);
        const __m512 z8 = _mm512_fmadd_ps(_ZW1_c, z1, _mm512_mul_ps(_ZW1_s, _mm512_permute_ps(z1, 0xB1)));
        const __m512 z9 = _mm512_fmadd_ps(_ZW2_c, z2, _mm512_mul_ps(_ZW2_s, _mm512_permute_ps(z2, 0xB1)));
        const __m512 z10 = _mm512_fmadd_ps(_ZW3_c, z3, _mm512_mul_ps(_ZW3_s, _mm512_permute_ps(z3, 0xB1)));
        const __m512 z11 = _mm512_fmadd_ps(_ZW4_c, z4, _mm512_mul_ps(_ZW4_s, _mm512_permute_ps(z4, 0xB1)));
        const __m512 z15 = _mm512_sub_ps(z0, z11);
        const __m512 z16 = _mm512_add_ps(z0, z11);
        const __m512 z12 = _mm512_fmadd_ps(_ZW5_c, z5, _mm512_mul_ps(_ZW5_s, _mm512_permute_ps(z5, 0xB1)));
        const __m512 z24 = _mm512_sub_ps(z8, z12);
        const __m512 z25 = _mm512_add_ps(z8, z12);
        const __m512 z13 = _mm512_fmadd_ps(_ZW6_c, z6, _mm512_mul_ps(_ZW6_s, _mm512_permute_ps(z6, 0xB1)));
        const __m512 z17 = _mm512_sub_ps(z9, z13);
        const __m512 z18 = _mm512_add_ps(z9, z13);
        const __m512 z19 = _mm512_sub_ps(z16, z18);
        const __m512 z20 = _mm512_add_ps(z16, z18);
        const __m512 z22 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z17, 0xB1), z15);
        const __m512 z23 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z17, 0xB1), z15);
        const __m512 z14 = _mm512_fmadd_ps(_ZW7_c, z7, _mm512_mul_ps(_ZW7_s, _mm512_permute_ps(z7, 0xB1)));
        const __m512 z26 = _mm512_sub_ps(z10, z14);
        const __m512 z27 = _mm512_add_ps(z10, z14);
        const __m512 z31 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z26, 0xB1), z24);
        const __m512 z32 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z26, 0xB1), z24);
        const __m512 z28 = _mm512_sub_ps(z25, z27);
        const __m512 z42 = _mm512_xor_ps(_mm512_permute_ps(z31, 0xB1), _M_RE);
        const __m512 z29 = _mm512_add_ps(z25, z27);
        const __m512 z33 = _mm512_sub_ps(z20, z29);
        const __m512 z34 = _mm512_add_ps(z20, z29);
        const __m512 z40 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z28, 0xB1), z19);
        const __m512 z41 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z28, 0xB1), z19);
        const __m512 z36 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z32, 0xB1), z32);
        const __m512 z37 = _mm512_fnmadd_ps(_mm512_set1_ps(0.707106769f), z36, z23);
        const __m512 z38 = _mm512_fmadd_ps(_mm512_set1_ps(0.707106769f), z36, z23);
        const __m512 z43 = _mm512_sub_ps(z42, z31);
        const __m512 z44 = _mm512_fnmadd_ps(_mm512_set1_ps(0.707106769f), z43, z22);
        const __m512 z45 = _mm512_fmadd_ps(_mm512_set1_ps(0.707106769f), z43, z22);
        _mm512_mask_storeu_ps(&zout[2*((size_t)1*OLs + k)], _tm, z34);
        _mm512_mask_storeu_ps(&zout[2*((size_t)5*OLs + k)], _tm, z38);
        _mm512_mask_storeu_ps(&zout[2*((size_t)9*OLs + k)], _tm, z41);
        _mm512_mask_storeu_ps(&zout[2*((size_t)13*OLs + k)], _tm, z45);
        _mm512_mask_storeu_ps(&zout[2*((size_t)17*OLs + k)], _tm, z33);
        _mm512_mask_storeu_ps(&zout[2*((size_t)21*OLs + k)], _tm, z37);
        _mm512_mask_storeu_ps(&zout[2*((size_t)25*OLs + k)], _tm, z40);
        _mm512_mask_storeu_ps(&zout[2*((size_t)29*OLs + k)], _tm, z44);
        }
        { /* PASS 2.2: S[i*4+2] -> X[2 + 4*k2] */
        const __m512 z0 = _mm512_loadu_ps(&S[32]);
        const __m512 z1 = _mm512_loadu_ps(&S[96]);
        const __m512 z2 = _mm512_loadu_ps(&S[160]);
        const __m512 z3 = _mm512_loadu_ps(&S[224]);
        const __m512 z4 = _mm512_loadu_ps(&S[288]);
        const __m512 z5 = _mm512_loadu_ps(&S[352]);
        const __m512 z6 = _mm512_loadu_ps(&S[416]);
        const __m512 z7 = _mm512_loadu_ps(&S[480]);
        const __m512 z8 = _mm512_fmadd_ps(_ZW2_c, z1, _mm512_mul_ps(_ZW2_s, _mm512_permute_ps(z1, 0xB1)));
        const __m512 z9 = _mm512_fmadd_ps(_ZW4_c, z2, _mm512_mul_ps(_ZW4_s, _mm512_permute_ps(z2, 0xB1)));
        const __m512 z10 = _mm512_fmadd_ps(_ZW6_c, z3, _mm512_mul_ps(_ZW6_s, _mm512_permute_ps(z3, 0xB1)));
        const __m512 z15 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z4, 0xB1), z0);
        const __m512 z16 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z4, 0xB1), z0);
        const __m512 z12 = _mm512_fmadd_ps(_ZW8_c, z5, _mm512_mul_ps(_ZW8_s, _mm512_permute_ps(z5, 0xB1)));
        const __m512 z24 = _mm512_sub_ps(z8, z12);
        const __m512 z25 = _mm512_add_ps(z8, z12);
        const __m512 z13 = _mm512_fmadd_ps(_ZW9_c, z6, _mm512_mul_ps(_ZW9_s, _mm512_permute_ps(z6, 0xB1)));
        const __m512 z17 = _mm512_sub_ps(z9, z13);
        const __m512 z18 = _mm512_add_ps(z9, z13);
        const __m512 z19 = _mm512_sub_ps(z16, z18);
        const __m512 z20 = _mm512_add_ps(z16, z18);
        const __m512 z22 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z17, 0xB1), z15);
        const __m512 z23 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z17, 0xB1), z15);
        const __m512 z14 = _mm512_fmadd_ps(_ZW10_c, z7, _mm512_mul_ps(_ZW10_s, _mm512_permute_ps(z7, 0xB1)));
        const __m512 z26 = _mm512_sub_ps(z10, z14);
        const __m512 z27 = _mm512_add_ps(z10, z14);
        const __m512 z31 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z26, 0xB1), z24);
        const __m512 z32 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z26, 0xB1), z24);
        const __m512 z28 = _mm512_sub_ps(z25, z27);
        const __m512 z42 = _mm512_xor_ps(_mm512_permute_ps(z31, 0xB1), _M_RE);
        const __m512 z29 = _mm512_add_ps(z25, z27);
        const __m512 z33 = _mm512_sub_ps(z20, z29);
        const __m512 z34 = _mm512_add_ps(z20, z29);
        const __m512 z40 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z28, 0xB1), z19);
        const __m512 z41 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z28, 0xB1), z19);
        const __m512 z36 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z32, 0xB1), z32);
        const __m512 z37 = _mm512_fnmadd_ps(_mm512_set1_ps(0.707106769f), z36, z23);
        const __m512 z38 = _mm512_fmadd_ps(_mm512_set1_ps(0.707106769f), z36, z23);
        const __m512 z43 = _mm512_sub_ps(z42, z31);
        const __m512 z44 = _mm512_fnmadd_ps(_mm512_set1_ps(0.707106769f), z43, z22);
        const __m512 z45 = _mm512_fmadd_ps(_mm512_set1_ps(0.707106769f), z43, z22);
        _mm512_mask_storeu_ps(&zout[2*((size_t)2*OLs + k)], _tm, z34);
        _mm512_mask_storeu_ps(&zout[2*((size_t)6*OLs + k)], _tm, z38);
        _mm512_mask_storeu_ps(&zout[2*((size_t)10*OLs + k)], _tm, z41);
        _mm512_mask_storeu_ps(&zout[2*((size_t)14*OLs + k)], _tm, z45);
        _mm512_mask_storeu_ps(&zout[2*((size_t)18*OLs + k)], _tm, z33);
        _mm512_mask_storeu_ps(&zout[2*((size_t)22*OLs + k)], _tm, z37);
        _mm512_mask_storeu_ps(&zout[2*((size_t)26*OLs + k)], _tm, z40);
        _mm512_mask_storeu_ps(&zout[2*((size_t)30*OLs + k)], _tm, z44);
        }
        { /* PASS 2.3: S[i*4+3] -> X[3 + 4*k2] */
        const __m512 z0 = _mm512_loadu_ps(&S[48]);
        const __m512 z1 = _mm512_loadu_ps(&S[112]);
        const __m512 z2 = _mm512_loadu_ps(&S[176]);
        const __m512 z3 = _mm512_loadu_ps(&S[240]);
        const __m512 z4 = _mm512_loadu_ps(&S[304]);
        const __m512 z5 = _mm512_loadu_ps(&S[368]);
        const __m512 z6 = _mm512_loadu_ps(&S[432]);
        const __m512 z7 = _mm512_loadu_ps(&S[496]);
        const __m512 z8 = _mm512_fmadd_ps(_ZW3_c, z1, _mm512_mul_ps(_ZW3_s, _mm512_permute_ps(z1, 0xB1)));
        const __m512 z9 = _mm512_fmadd_ps(_ZW6_c, z2, _mm512_mul_ps(_ZW6_s, _mm512_permute_ps(z2, 0xB1)));
        const __m512 z10 = _mm512_fmadd_ps(_ZW11_c, z3, _mm512_mul_ps(_ZW11_s, _mm512_permute_ps(z3, 0xB1)));
        const __m512 z11 = _mm512_fmadd_ps(_ZW9_c, z4, _mm512_mul_ps(_ZW9_s, _mm512_permute_ps(z4, 0xB1)));
        const __m512 z15 = _mm512_sub_ps(z0, z11);
        const __m512 z16 = _mm512_add_ps(z0, z11);
        const __m512 z12 = _mm512_fmadd_ps(_ZW12_c, z5, _mm512_mul_ps(_ZW12_s, _mm512_permute_ps(z5, 0xB1)));
        const __m512 z24 = _mm512_sub_ps(z8, z12);
        const __m512 z25 = _mm512_add_ps(z8, z12);
        const __m512 z13 = _mm512_fmadd_ps(_ZW13_c, z6, _mm512_mul_ps(_ZW13_s, _mm512_permute_ps(z6, 0xB1)));
        const __m512 z17 = _mm512_sub_ps(z9, z13);
        const __m512 z18 = _mm512_add_ps(z9, z13);
        const __m512 z19 = _mm512_sub_ps(z16, z18);
        const __m512 z20 = _mm512_add_ps(z16, z18);
        const __m512 z22 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z17, 0xB1), z15);
        const __m512 z23 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z17, 0xB1), z15);
        const __m512 z14 = _mm512_fmadd_ps(_ZW14_c, z7, _mm512_mul_ps(_ZW14_s, _mm512_permute_ps(z7, 0xB1)));
        const __m512 z26 = _mm512_sub_ps(z10, z14);
        const __m512 z27 = _mm512_add_ps(z10, z14);
        const __m512 z31 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z26, 0xB1), z24);
        const __m512 z32 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z26, 0xB1), z24);
        const __m512 z28 = _mm512_sub_ps(z25, z27);
        const __m512 z42 = _mm512_xor_ps(_mm512_permute_ps(z31, 0xB1), _M_RE);
        const __m512 z29 = _mm512_add_ps(z25, z27);
        const __m512 z33 = _mm512_sub_ps(z20, z29);
        const __m512 z34 = _mm512_add_ps(z20, z29);
        const __m512 z40 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z28, 0xB1), z19);
        const __m512 z41 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z28, 0xB1), z19);
        const __m512 z36 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z32, 0xB1), z32);
        const __m512 z37 = _mm512_fnmadd_ps(_mm512_set1_ps(0.707106769f), z36, z23);
        const __m512 z38 = _mm512_fmadd_ps(_mm512_set1_ps(0.707106769f), z36, z23);
        const __m512 z43 = _mm512_sub_ps(z42, z31);
        const __m512 z44 = _mm512_fnmadd_ps(_mm512_set1_ps(0.707106769f), z43, z22);
        const __m512 z45 = _mm512_fmadd_ps(_mm512_set1_ps(0.707106769f), z43, z22);
        _mm512_mask_storeu_ps(&zout[2*((size_t)3*OLs + k)], _tm, z34);
        _mm512_mask_storeu_ps(&zout[2*((size_t)7*OLs + k)], _tm, z38);
        _mm512_mask_storeu_ps(&zout[2*((size_t)11*OLs + k)], _tm, z41);
        _mm512_mask_storeu_ps(&zout[2*((size_t)15*OLs + k)], _tm, z45);
        _mm512_mask_storeu_ps(&zout[2*((size_t)19*OLs + k)], _tm, z33);
        _mm512_mask_storeu_ps(&zout[2*((size_t)23*OLs + k)], _tm, z37);
        _mm512_mask_storeu_ps(&zout[2*((size_t)27*OLs + k)], _tm, z40);
        _mm512_mask_storeu_ps(&zout[2*((size_t)31*OLs + k)], _tm, z44);
        }
    }
}
