/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix32_z_t2cb84_fwd_avx512_f32 - one forward stage of radix 32, in place, with one twiddle for
 * each leg and group.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   One call is one stage, in place, over OGs groups that stand Gs apart. For group d the 32 legs
 *   start at zin + 2*(l*Ls + d*Gs), l = 0..31, and `count` is the number of adjacent columns of a
 *   group. The forward DFT of the legs is taken, and then output p, for p = 1..31, is multiplied
 *   by its twiddle. Output p goes to the place of leg p. A column chain of a 2D plan passes the
 *   digits of its stage as the groups, with Gs the distance between two rows; the flat chain
 *   passes its blocks.
 *   tw_re holds, for each group d and each leg 1..31, one record [c, s] of two floats: the
 *   twiddle c + i s, which the kernel broadcasts to all the columns. The caller builds the table.
 *   tw_im is not used.
 *   Any count of at least 1, for each group. The main loop takes 8 columns for each iteration;
 *   what it leaves: 1 to 7 columns in one masked 512-bit pass.
 *   Blocked, 8 x 4: the kernel takes its transform in two passes inside itself. Pass 1 runs 8
 *   transforms of 4 points, each on the legs of one residue modulo 8, and parks their results in
 *   the array S[] on its stack; pass 2 runs the 4 transforms of 8 points across them, and stores.
 *   A pass holds at most 8 values, where a body of one pass holds 32 and the compiler moves the
 *   excess to and from the stack.
 *
 * Figures, one iteration of the main loop: 8 columns
 *   register width         512 bits (zmm): 16 floats in a register, 32 registers
 *   arithmetic             274: 106 add/sub, 51 mul, 113 fused multiply-add, 4 sign flips
 *   shuffles               101
 *   loads / stores         64 / 64, and 62 broadcasts of a scalar
 *   values alive at once   10 at most, in the order written
 *   stack, GCC 16.2 -O3    50 stores, 56 reads (whole function, widest registers, S[] included)
 *
 * Made by
 *   gen_radix.exe 32 --cil-t2c --cil-blocked --cil-split 8.4 --cil-form-tag --isa avx512_f32 --uarch sapphire_rapids_avx512 --emit-c
 */
#include <immintrin.h>
#include <stddef.h>

static const __m512 _M_IM = { 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f };  /* negate im lanes: x*(-i) */
static const __m512 _ZW0_c = { 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f };
static const __m512 _ZW0_s = { -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f };
static const __m512 _ZW1_c = { 0.980785251f, 0.980785251f, 0.980785251f, 0.980785251f, 0.980785251f, 0.980785251f, 0.980785251f, 0.980785251f, 0.980785251f, 0.980785251f, 0.980785251f, 0.980785251f, 0.980785251f, 0.980785251f, 0.980785251f, 0.980785251f };
static const __m512 _ZW1_s = { 0.195090324f, -0.195090324f, 0.195090324f, -0.195090324f, 0.195090324f, -0.195090324f, 0.195090324f, -0.195090324f, 0.195090324f, -0.195090324f, 0.195090324f, -0.195090324f, 0.195090324f, -0.195090324f, 0.195090324f, -0.195090324f };
static const __m512 _ZW10_c = { -0.923879504f, -0.923879504f, -0.923879504f, -0.923879504f, -0.923879504f, -0.923879504f, -0.923879504f, -0.923879504f, -0.923879504f, -0.923879504f, -0.923879504f, -0.923879504f, -0.923879504f, -0.923879504f, -0.923879504f, -0.923879504f };
static const __m512 _ZW10_s = { 0.382683426f, -0.382683426f, 0.382683426f, -0.382683426f, 0.382683426f, -0.382683426f, 0.382683426f, -0.382683426f, 0.382683426f, -0.382683426f, 0.382683426f, -0.382683426f, 0.382683426f, -0.382683426f, 0.382683426f, -0.382683426f };
static const __m512 _ZW11_c = { -0.195090324f, -0.195090324f, -0.195090324f, -0.195090324f, -0.195090324f, -0.195090324f, -0.195090324f, -0.195090324f, -0.195090324f, -0.195090324f, -0.195090324f, -0.195090324f, -0.195090324f, -0.195090324f, -0.195090324f, -0.195090324f };
static const __m512 _ZW11_s = { 0.980785251f, -0.980785251f, 0.980785251f, -0.980785251f, 0.980785251f, -0.980785251f, 0.980785251f, -0.980785251f, 0.980785251f, -0.980785251f, 0.980785251f, -0.980785251f, 0.980785251f, -0.980785251f, 0.980785251f, -0.980785251f };
static const __m512 _ZW12_c = { -0.980785251f, -0.980785251f, -0.980785251f, -0.980785251f, -0.980785251f, -0.980785251f, -0.980785251f, -0.980785251f, -0.980785251f, -0.980785251f, -0.980785251f, -0.980785251f, -0.980785251f, -0.980785251f, -0.980785251f, -0.980785251f };
static const __m512 _ZW12_s = { 0.195090324f, -0.195090324f, 0.195090324f, -0.195090324f, 0.195090324f, -0.195090324f, 0.195090324f, -0.195090324f, 0.195090324f, -0.195090324f, 0.195090324f, -0.195090324f, 0.195090324f, -0.195090324f, 0.195090324f, -0.195090324f };
static const __m512 _ZW13_c = { -0.923879504f, -0.923879504f, -0.923879504f, -0.923879504f, -0.923879504f, -0.923879504f, -0.923879504f, -0.923879504f, -0.923879504f, -0.923879504f, -0.923879504f, -0.923879504f, -0.923879504f, -0.923879504f, -0.923879504f, -0.923879504f };
static const __m512 _ZW13_s = { -0.382683426f, 0.382683426f, -0.382683426f, 0.382683426f, -0.382683426f, 0.382683426f, -0.382683426f, 0.382683426f, -0.382683426f, 0.382683426f, -0.382683426f, 0.382683426f, -0.382683426f, 0.382683426f, -0.382683426f, 0.382683426f };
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
static const __m512 _ZW5_c = { 0.555570245f, 0.555570245f, 0.555570245f, 0.555570245f, 0.555570245f, 0.555570245f, 0.555570245f, 0.555570245f, 0.555570245f, 0.555570245f, 0.555570245f, 0.555570245f, 0.555570245f, 0.555570245f, 0.555570245f, 0.555570245f };
static const __m512 _ZW5_s = { 0.831469595f, -0.831469595f, 0.831469595f, -0.831469595f, 0.831469595f, -0.831469595f, 0.831469595f, -0.831469595f, 0.831469595f, -0.831469595f, 0.831469595f, -0.831469595f, 0.831469595f, -0.831469595f, 0.831469595f, -0.831469595f };
static const __m512 _ZW6_c = { 0.382683426f, 0.382683426f, 0.382683426f, 0.382683426f, 0.382683426f, 0.382683426f, 0.382683426f, 0.382683426f, 0.382683426f, 0.382683426f, 0.382683426f, 0.382683426f, 0.382683426f, 0.382683426f, 0.382683426f, 0.382683426f };
static const __m512 _ZW6_s = { 0.923879504f, -0.923879504f, 0.923879504f, -0.923879504f, 0.923879504f, -0.923879504f, 0.923879504f, -0.923879504f, 0.923879504f, -0.923879504f, 0.923879504f, -0.923879504f, 0.923879504f, -0.923879504f, 0.923879504f, -0.923879504f };
static const __m512 _ZW7_c = { 0.195090324f, 0.195090324f, 0.195090324f, 0.195090324f, 0.195090324f, 0.195090324f, 0.195090324f, 0.195090324f, 0.195090324f, 0.195090324f, 0.195090324f, 0.195090324f, 0.195090324f, 0.195090324f, 0.195090324f, 0.195090324f };
static const __m512 _ZW7_s = { 0.980785251f, -0.980785251f, 0.980785251f, -0.980785251f, 0.980785251f, -0.980785251f, 0.980785251f, -0.980785251f, 0.980785251f, -0.980785251f, 0.980785251f, -0.980785251f, 0.980785251f, -0.980785251f, 0.980785251f, -0.980785251f };
static const __m512 _ZW8_c = { -0.382683426f, -0.382683426f, -0.382683426f, -0.382683426f, -0.382683426f, -0.382683426f, -0.382683426f, -0.382683426f, -0.382683426f, -0.382683426f, -0.382683426f, -0.382683426f, -0.382683426f, -0.382683426f, -0.382683426f, -0.382683426f };
static const __m512 _ZW8_s = { 0.923879504f, -0.923879504f, 0.923879504f, -0.923879504f, 0.923879504f, -0.923879504f, 0.923879504f, -0.923879504f, 0.923879504f, -0.923879504f, 0.923879504f, -0.923879504f, 0.923879504f, -0.923879504f, 0.923879504f, -0.923879504f };
static const __m512 _ZW9_c = { -0.707106769f, -0.707106769f, -0.707106769f, -0.707106769f, -0.707106769f, -0.707106769f, -0.707106769f, -0.707106769f, -0.707106769f, -0.707106769f, -0.707106769f, -0.707106769f, -0.707106769f, -0.707106769f, -0.707106769f, -0.707106769f };
static const __m512 _ZW9_s = { 0.707106769f, -0.707106769f, 0.707106769f, -0.707106769f, 0.707106769f, -0.707106769f, 0.707106769f, -0.707106769f, 0.707106769f, -0.707106769f, 0.707106769f, -0.707106769f, 0.707106769f, -0.707106769f, 0.707106769f, -0.707106769f };

__attribute__((target("avx512f,avx512dq,avx512vl,fma")))
void radix32_z_t2cb84_fwd_avx512_f32(
    const float *            zin,
    const float *            zin_unused,
    float       *            zout,
    float       *            zout_unused,
    const float * tw_re, const float * tw_im,
    size_t Ls, size_t Gs, size_t OLs, size_t OGs, size_t count)
{
    (void)zin_unused; (void)zout_unused; (void)tw_im;
    float S[512];  /* half-DFT spill: function-scope, L1-hot across iterations */
    const float *twp = tw_re;
    for (size_t d = 0; d < OGs; d++) {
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
        const __m512 z11 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z6, 0xB1), z4);
        const __m512 z12 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z6, 0xB1), z4);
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
        const __m512 z11 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z6, 0xB1), z4);
        const __m512 z12 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z6, 0xB1), z4);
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
        const __m512 z11 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z6, 0xB1), z4);
        const __m512 z12 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z6, 0xB1), z4);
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
        const __m512 z11 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z6, 0xB1), z4);
        const __m512 z12 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z6, 0xB1), z4);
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
        const __m512 z11 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z6, 0xB1), z4);
        const __m512 z12 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z6, 0xB1), z4);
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
        const __m512 z11 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z6, 0xB1), z4);
        const __m512 z12 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z6, 0xB1), z4);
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
        const __m512 z11 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z6, 0xB1), z4);
        const __m512 z12 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z6, 0xB1), z4);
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
        const __m512 z11 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z6, 0xB1), z4);
        const __m512 z12 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z6, 0xB1), z4);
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
        const __m512 z15 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z10, 0xB1), z8);
        const __m512 z16 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z10, 0xB1), z8);
        const __m512 z19 = _mm512_sub_ps(z3, z7);
        const __m512 z20 = _mm512_add_ps(z3, z7);
        const __m512 z24 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z19, 0xB1), z17);
        const __m512 z25 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z19, 0xB1), z17);
        const __m512 z21 = _mm512_sub_ps(z18, z20);
        const __m512 z35 = _mm512_xor_ps(_mm512_permute_ps(z24, 0xB1), _M_IM);
        const __m512 z22 = _mm512_add_ps(z18, z20);
        const __m512 z27 = _mm512_add_ps(z13, z22);
        const __m512 z29 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z25, 0xB1), z25);
        const __m512 z36 = _mm512_sub_ps(z35, z24);
        const __m512 z26 = _mm512_sub_ps(z13, z22);
        const __m512 z42 = _mm512_fmaddsub_ps(z26, _mm512_set1_ps(twp[30]), _mm512_mul_ps(_mm512_set1_ps(twp[31]), _mm512_permute_ps(z26, 0xB1)));
        const __m512 z30 = _mm512_fnmadd_ps(_mm512_set1_ps(0.707106769f), z29, z16);
        const __m512 z43 = _mm512_fmaddsub_ps(z30, _mm512_set1_ps(twp[38]), _mm512_mul_ps(_mm512_set1_ps(twp[39]), _mm512_permute_ps(z30, 0xB1)));
        const __m512 z31 = _mm512_fmadd_ps(_mm512_set1_ps(0.707106769f), z29, z16);
        const __m512 z39 = _mm512_fmaddsub_ps(z31, _mm512_set1_ps(twp[6]), _mm512_mul_ps(_mm512_set1_ps(twp[7]), _mm512_permute_ps(z31, 0xB1)));
        const __m512 z33 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z21, 0xB1), z12);
        const __m512 z44 = _mm512_fmaddsub_ps(z33, _mm512_set1_ps(twp[46]), _mm512_mul_ps(_mm512_set1_ps(twp[47]), _mm512_permute_ps(z33, 0xB1)));
        const __m512 z34 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z21, 0xB1), z12);
        const __m512 z40 = _mm512_fmaddsub_ps(z34, _mm512_set1_ps(twp[14]), _mm512_mul_ps(_mm512_set1_ps(twp[15]), _mm512_permute_ps(z34, 0xB1)));
        const __m512 z37 = _mm512_fnmadd_ps(_mm512_set1_ps(0.707106769f), z36, z15);
        const __m512 z45 = _mm512_fmaddsub_ps(z37, _mm512_set1_ps(twp[54]), _mm512_mul_ps(_mm512_set1_ps(twp[55]), _mm512_permute_ps(z37, 0xB1)));
        const __m512 z38 = _mm512_fmadd_ps(_mm512_set1_ps(0.707106769f), z36, z15);
        const __m512 z41 = _mm512_fmaddsub_ps(z38, _mm512_set1_ps(twp[22]), _mm512_mul_ps(_mm512_set1_ps(twp[23]), _mm512_permute_ps(z38, 0xB1)));
        _mm512_storeu_ps(&zout[2*((size_t)0*OLs + k)], z27);
        _mm512_storeu_ps(&zout[2*((size_t)4*OLs + k)], z39);
        _mm512_storeu_ps(&zout[2*((size_t)8*OLs + k)], z40);
        _mm512_storeu_ps(&zout[2*((size_t)12*OLs + k)], z41);
        _mm512_storeu_ps(&zout[2*((size_t)16*OLs + k)], z42);
        _mm512_storeu_ps(&zout[2*((size_t)20*OLs + k)], z43);
        _mm512_storeu_ps(&zout[2*((size_t)24*OLs + k)], z44);
        _mm512_storeu_ps(&zout[2*((size_t)28*OLs + k)], z45);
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
        const __m512 z22 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z17, 0xB1), z15);
        const __m512 z23 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z17, 0xB1), z15);
        const __m512 z14 = _mm512_fmadd_ps(_ZW7_c, z7, _mm512_mul_ps(_ZW7_s, _mm512_permute_ps(z7, 0xB1)));
        const __m512 z26 = _mm512_sub_ps(z10, z14);
        const __m512 z27 = _mm512_add_ps(z10, z14);
        const __m512 z31 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z26, 0xB1), z24);
        const __m512 z32 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z26, 0xB1), z24);
        const __m512 z28 = _mm512_sub_ps(z25, z27);
        const __m512 z42 = _mm512_xor_ps(_mm512_permute_ps(z31, 0xB1), _M_IM);
        const __m512 z29 = _mm512_add_ps(z25, z27);
        const __m512 z36 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z32, 0xB1), z32);
        const __m512 z43 = _mm512_sub_ps(z42, z31);
        const __m512 z33 = _mm512_sub_ps(z20, z29);
        const __m512 z50 = _mm512_fmaddsub_ps(z33, _mm512_set1_ps(twp[32]), _mm512_mul_ps(_mm512_set1_ps(twp[33]), _mm512_permute_ps(z33, 0xB1)));
        const __m512 z34 = _mm512_add_ps(z20, z29);
        const __m512 z46 = _mm512_fmaddsub_ps(z34, _mm512_set1_ps(twp[0]), _mm512_mul_ps(_mm512_set1_ps(twp[1]), _mm512_permute_ps(z34, 0xB1)));
        const __m512 z37 = _mm512_fnmadd_ps(_mm512_set1_ps(0.707106769f), z36, z23);
        const __m512 z51 = _mm512_fmaddsub_ps(z37, _mm512_set1_ps(twp[40]), _mm512_mul_ps(_mm512_set1_ps(twp[41]), _mm512_permute_ps(z37, 0xB1)));
        const __m512 z38 = _mm512_fmadd_ps(_mm512_set1_ps(0.707106769f), z36, z23);
        const __m512 z47 = _mm512_fmaddsub_ps(z38, _mm512_set1_ps(twp[8]), _mm512_mul_ps(_mm512_set1_ps(twp[9]), _mm512_permute_ps(z38, 0xB1)));
        const __m512 z40 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z28, 0xB1), z19);
        const __m512 z52 = _mm512_fmaddsub_ps(z40, _mm512_set1_ps(twp[48]), _mm512_mul_ps(_mm512_set1_ps(twp[49]), _mm512_permute_ps(z40, 0xB1)));
        const __m512 z41 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z28, 0xB1), z19);
        const __m512 z48 = _mm512_fmaddsub_ps(z41, _mm512_set1_ps(twp[16]), _mm512_mul_ps(_mm512_set1_ps(twp[17]), _mm512_permute_ps(z41, 0xB1)));
        const __m512 z44 = _mm512_fnmadd_ps(_mm512_set1_ps(0.707106769f), z43, z22);
        const __m512 z53 = _mm512_fmaddsub_ps(z44, _mm512_set1_ps(twp[56]), _mm512_mul_ps(_mm512_set1_ps(twp[57]), _mm512_permute_ps(z44, 0xB1)));
        const __m512 z45 = _mm512_fmadd_ps(_mm512_set1_ps(0.707106769f), z43, z22);
        const __m512 z49 = _mm512_fmaddsub_ps(z45, _mm512_set1_ps(twp[24]), _mm512_mul_ps(_mm512_set1_ps(twp[25]), _mm512_permute_ps(z45, 0xB1)));
        _mm512_storeu_ps(&zout[2*((size_t)1*OLs + k)], z46);
        _mm512_storeu_ps(&zout[2*((size_t)5*OLs + k)], z47);
        _mm512_storeu_ps(&zout[2*((size_t)9*OLs + k)], z48);
        _mm512_storeu_ps(&zout[2*((size_t)13*OLs + k)], z49);
        _mm512_storeu_ps(&zout[2*((size_t)17*OLs + k)], z50);
        _mm512_storeu_ps(&zout[2*((size_t)21*OLs + k)], z51);
        _mm512_storeu_ps(&zout[2*((size_t)25*OLs + k)], z52);
        _mm512_storeu_ps(&zout[2*((size_t)29*OLs + k)], z53);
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
        const __m512 z15 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z4, 0xB1), z0);
        const __m512 z16 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z4, 0xB1), z0);
        const __m512 z12 = _mm512_fmadd_ps(_ZW8_c, z5, _mm512_mul_ps(_ZW8_s, _mm512_permute_ps(z5, 0xB1)));
        const __m512 z24 = _mm512_sub_ps(z8, z12);
        const __m512 z25 = _mm512_add_ps(z8, z12);
        const __m512 z13 = _mm512_fmadd_ps(_ZW9_c, z6, _mm512_mul_ps(_ZW9_s, _mm512_permute_ps(z6, 0xB1)));
        const __m512 z17 = _mm512_sub_ps(z9, z13);
        const __m512 z18 = _mm512_add_ps(z9, z13);
        const __m512 z19 = _mm512_sub_ps(z16, z18);
        const __m512 z20 = _mm512_add_ps(z16, z18);
        const __m512 z22 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z17, 0xB1), z15);
        const __m512 z23 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z17, 0xB1), z15);
        const __m512 z14 = _mm512_fmadd_ps(_ZW10_c, z7, _mm512_mul_ps(_ZW10_s, _mm512_permute_ps(z7, 0xB1)));
        const __m512 z26 = _mm512_sub_ps(z10, z14);
        const __m512 z27 = _mm512_add_ps(z10, z14);
        const __m512 z31 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z26, 0xB1), z24);
        const __m512 z32 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z26, 0xB1), z24);
        const __m512 z28 = _mm512_sub_ps(z25, z27);
        const __m512 z42 = _mm512_xor_ps(_mm512_permute_ps(z31, 0xB1), _M_IM);
        const __m512 z29 = _mm512_add_ps(z25, z27);
        const __m512 z36 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z32, 0xB1), z32);
        const __m512 z43 = _mm512_sub_ps(z42, z31);
        const __m512 z33 = _mm512_sub_ps(z20, z29);
        const __m512 z50 = _mm512_fmaddsub_ps(z33, _mm512_set1_ps(twp[34]), _mm512_mul_ps(_mm512_set1_ps(twp[35]), _mm512_permute_ps(z33, 0xB1)));
        const __m512 z34 = _mm512_add_ps(z20, z29);
        const __m512 z46 = _mm512_fmaddsub_ps(z34, _mm512_set1_ps(twp[2]), _mm512_mul_ps(_mm512_set1_ps(twp[3]), _mm512_permute_ps(z34, 0xB1)));
        const __m512 z37 = _mm512_fnmadd_ps(_mm512_set1_ps(0.707106769f), z36, z23);
        const __m512 z51 = _mm512_fmaddsub_ps(z37, _mm512_set1_ps(twp[42]), _mm512_mul_ps(_mm512_set1_ps(twp[43]), _mm512_permute_ps(z37, 0xB1)));
        const __m512 z38 = _mm512_fmadd_ps(_mm512_set1_ps(0.707106769f), z36, z23);
        const __m512 z47 = _mm512_fmaddsub_ps(z38, _mm512_set1_ps(twp[10]), _mm512_mul_ps(_mm512_set1_ps(twp[11]), _mm512_permute_ps(z38, 0xB1)));
        const __m512 z40 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z28, 0xB1), z19);
        const __m512 z52 = _mm512_fmaddsub_ps(z40, _mm512_set1_ps(twp[50]), _mm512_mul_ps(_mm512_set1_ps(twp[51]), _mm512_permute_ps(z40, 0xB1)));
        const __m512 z41 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z28, 0xB1), z19);
        const __m512 z48 = _mm512_fmaddsub_ps(z41, _mm512_set1_ps(twp[18]), _mm512_mul_ps(_mm512_set1_ps(twp[19]), _mm512_permute_ps(z41, 0xB1)));
        const __m512 z44 = _mm512_fnmadd_ps(_mm512_set1_ps(0.707106769f), z43, z22);
        const __m512 z53 = _mm512_fmaddsub_ps(z44, _mm512_set1_ps(twp[58]), _mm512_mul_ps(_mm512_set1_ps(twp[59]), _mm512_permute_ps(z44, 0xB1)));
        const __m512 z45 = _mm512_fmadd_ps(_mm512_set1_ps(0.707106769f), z43, z22);
        const __m512 z49 = _mm512_fmaddsub_ps(z45, _mm512_set1_ps(twp[26]), _mm512_mul_ps(_mm512_set1_ps(twp[27]), _mm512_permute_ps(z45, 0xB1)));
        _mm512_storeu_ps(&zout[2*((size_t)2*OLs + k)], z46);
        _mm512_storeu_ps(&zout[2*((size_t)6*OLs + k)], z47);
        _mm512_storeu_ps(&zout[2*((size_t)10*OLs + k)], z48);
        _mm512_storeu_ps(&zout[2*((size_t)14*OLs + k)], z49);
        _mm512_storeu_ps(&zout[2*((size_t)18*OLs + k)], z50);
        _mm512_storeu_ps(&zout[2*((size_t)22*OLs + k)], z51);
        _mm512_storeu_ps(&zout[2*((size_t)26*OLs + k)], z52);
        _mm512_storeu_ps(&zout[2*((size_t)30*OLs + k)], z53);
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
        const __m512 z22 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z17, 0xB1), z15);
        const __m512 z23 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z17, 0xB1), z15);
        const __m512 z14 = _mm512_fmadd_ps(_ZW14_c, z7, _mm512_mul_ps(_ZW14_s, _mm512_permute_ps(z7, 0xB1)));
        const __m512 z26 = _mm512_sub_ps(z10, z14);
        const __m512 z27 = _mm512_add_ps(z10, z14);
        const __m512 z31 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z26, 0xB1), z24);
        const __m512 z32 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z26, 0xB1), z24);
        const __m512 z28 = _mm512_sub_ps(z25, z27);
        const __m512 z42 = _mm512_xor_ps(_mm512_permute_ps(z31, 0xB1), _M_IM);
        const __m512 z29 = _mm512_add_ps(z25, z27);
        const __m512 z36 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z32, 0xB1), z32);
        const __m512 z43 = _mm512_sub_ps(z42, z31);
        const __m512 z33 = _mm512_sub_ps(z20, z29);
        const __m512 z50 = _mm512_fmaddsub_ps(z33, _mm512_set1_ps(twp[36]), _mm512_mul_ps(_mm512_set1_ps(twp[37]), _mm512_permute_ps(z33, 0xB1)));
        const __m512 z34 = _mm512_add_ps(z20, z29);
        const __m512 z46 = _mm512_fmaddsub_ps(z34, _mm512_set1_ps(twp[4]), _mm512_mul_ps(_mm512_set1_ps(twp[5]), _mm512_permute_ps(z34, 0xB1)));
        const __m512 z37 = _mm512_fnmadd_ps(_mm512_set1_ps(0.707106769f), z36, z23);
        const __m512 z51 = _mm512_fmaddsub_ps(z37, _mm512_set1_ps(twp[44]), _mm512_mul_ps(_mm512_set1_ps(twp[45]), _mm512_permute_ps(z37, 0xB1)));
        const __m512 z38 = _mm512_fmadd_ps(_mm512_set1_ps(0.707106769f), z36, z23);
        const __m512 z47 = _mm512_fmaddsub_ps(z38, _mm512_set1_ps(twp[12]), _mm512_mul_ps(_mm512_set1_ps(twp[13]), _mm512_permute_ps(z38, 0xB1)));
        const __m512 z40 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z28, 0xB1), z19);
        const __m512 z52 = _mm512_fmaddsub_ps(z40, _mm512_set1_ps(twp[52]), _mm512_mul_ps(_mm512_set1_ps(twp[53]), _mm512_permute_ps(z40, 0xB1)));
        const __m512 z41 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z28, 0xB1), z19);
        const __m512 z48 = _mm512_fmaddsub_ps(z41, _mm512_set1_ps(twp[20]), _mm512_mul_ps(_mm512_set1_ps(twp[21]), _mm512_permute_ps(z41, 0xB1)));
        const __m512 z44 = _mm512_fnmadd_ps(_mm512_set1_ps(0.707106769f), z43, z22);
        const __m512 z53 = _mm512_fmaddsub_ps(z44, _mm512_set1_ps(twp[60]), _mm512_mul_ps(_mm512_set1_ps(twp[61]), _mm512_permute_ps(z44, 0xB1)));
        const __m512 z45 = _mm512_fmadd_ps(_mm512_set1_ps(0.707106769f), z43, z22);
        const __m512 z49 = _mm512_fmaddsub_ps(z45, _mm512_set1_ps(twp[28]), _mm512_mul_ps(_mm512_set1_ps(twp[29]), _mm512_permute_ps(z45, 0xB1)));
        _mm512_storeu_ps(&zout[2*((size_t)3*OLs + k)], z46);
        _mm512_storeu_ps(&zout[2*((size_t)7*OLs + k)], z47);
        _mm512_storeu_ps(&zout[2*((size_t)11*OLs + k)], z48);
        _mm512_storeu_ps(&zout[2*((size_t)15*OLs + k)], z49);
        _mm512_storeu_ps(&zout[2*((size_t)19*OLs + k)], z50);
        _mm512_storeu_ps(&zout[2*((size_t)23*OLs + k)], z51);
        _mm512_storeu_ps(&zout[2*((size_t)27*OLs + k)], z52);
        _mm512_storeu_ps(&zout[2*((size_t)31*OLs + k)], z53);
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
        const __m512 z32 = _mm512_sub_ps(z0, z16);
        const __m512 z33 = _mm512_add_ps(z0, z16);
        const __m512 z120 = _mm512_add_ps(z1, z17);
        const __m512 z119 = _mm512_sub_ps(z1, z17);
        const __m512 z64 = _mm512_add_ps(z2, z18);
        const __m512 z63 = _mm512_sub_ps(z2, z18);
        const __m512 z151 = _mm512_add_ps(z3, z19);
        const __m512 z150 = _mm512_sub_ps(z3, z19);
        const __m512 z41 = _mm512_sub_ps(z4, z20);
        const __m512 z42 = _mm512_add_ps(z4, z20);
        const __m512 z128 = _mm512_sub_ps(z5, z21);
        const __m512 z129 = _mm512_add_ps(z5, z21);
        const __m512 z72 = _mm512_sub_ps(z6, z22);
        const __m512 z73 = _mm512_add_ps(z6, z22);
        const __m512 z159 = _mm512_sub_ps(z7, z23);
        const __m512 z160 = _mm512_add_ps(z7, z23);
        const __m512 z34 = _mm512_sub_ps(z8, z24);
        const __m512 z35 = _mm512_add_ps(z8, z24);
        const __m512 z36 = _mm512_sub_ps(z33, z35);
        const __m512 z37 = _mm512_add_ps(z33, z35);
        const __m512 z39 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z34, 0xB1), z32);
        const __m512 z40 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z34, 0xB1), z32);
        const __m512 z121 = _mm512_sub_ps(z9, z25);
        const __m512 z122 = _mm512_add_ps(z9, z25);
        const __m512 z124 = _mm512_add_ps(z120, z122);
        const __m512 z123 = _mm512_sub_ps(z120, z122);
        const __m512 z126 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z121, 0xB1), z119);
        const __m512 z127 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z121, 0xB1), z119);
        const __m512 z65 = _mm512_sub_ps(z10, z26);
        const __m512 z66 = _mm512_add_ps(z10, z26);
        const __m512 z67 = _mm512_sub_ps(z64, z66);
        const __m512 z68 = _mm512_add_ps(z64, z66);
        const __m512 z70 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z65, 0xB1), z63);
        const __m512 z71 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z65, 0xB1), z63);
        const __m512 z152 = _mm512_sub_ps(z11, z27);
        const __m512 z153 = _mm512_add_ps(z11, z27);
        const __m512 z154 = _mm512_sub_ps(z151, z153);
        const __m512 z155 = _mm512_add_ps(z151, z153);
        const __m512 z157 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z152, 0xB1), z150);
        const __m512 z158 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z152, 0xB1), z150);
        const __m512 z43 = _mm512_sub_ps(z12, z28);
        const __m512 z44 = _mm512_add_ps(z12, z28);
        const __m512 z48 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z43, 0xB1), z41);
        const __m512 z49 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z43, 0xB1), z41);
        const __m512 z45 = _mm512_sub_ps(z42, z44);
        const __m512 z59 = _mm512_xor_ps(_mm512_permute_ps(z48, 0xB1), _M_IM);
        const __m512 z46 = _mm512_add_ps(z42, z44);
        const __m512 z53 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z49, 0xB1), z49);
        const __m512 z60 = _mm512_sub_ps(z59, z48);
        const __m512 z50 = _mm512_sub_ps(z37, z46);
        const __m512 z51 = _mm512_add_ps(z37, z46);
        const __m512 z54 = _mm512_fnmadd_ps(_mm512_set1_ps(0.707106769f), z53, z40);
        const __m512 z55 = _mm512_fmadd_ps(_mm512_set1_ps(0.707106769f), z53, z40);
        const __m512 z57 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z45, 0xB1), z36);
        const __m512 z58 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z45, 0xB1), z36);
        const __m512 z61 = _mm512_fnmadd_ps(_mm512_set1_ps(0.707106769f), z60, z39);
        const __m512 z62 = _mm512_fmadd_ps(_mm512_set1_ps(0.707106769f), z60, z39);
        const __m512 z130 = _mm512_sub_ps(z13, z29);
        const __m512 z131 = _mm512_add_ps(z13, z29);
        const __m512 z135 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z130, 0xB1), z128);
        const __m512 z136 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z130, 0xB1), z128);
        const __m512 z132 = _mm512_sub_ps(z129, z131);
        const __m512 z133 = _mm512_add_ps(z129, z131);
        const __m512 z146 = _mm512_xor_ps(_mm512_permute_ps(z135, 0xB1), _M_IM);
        const __m512 z137 = _mm512_sub_ps(z124, z133);
        const __m512 z140 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z136, 0xB1), z136);
        const __m512 z147 = _mm512_sub_ps(z146, z135);
        const __m512 z138 = _mm512_add_ps(z124, z133);
        const __m512 z141 = _mm512_fnmadd_ps(_mm512_set1_ps(0.707106769f), z140, z127);
        const __m512 z142 = _mm512_fmadd_ps(_mm512_set1_ps(0.707106769f), z140, z127);
        const __m512 z144 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z132, 0xB1), z123);
        const __m512 z145 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z132, 0xB1), z123);
        const __m512 z148 = _mm512_fnmadd_ps(_mm512_set1_ps(0.707106769f), z147, z126);
        const __m512 z149 = _mm512_fmadd_ps(_mm512_set1_ps(0.707106769f), z147, z126);
        const __m512 z74 = _mm512_sub_ps(z14, z30);
        const __m512 z75 = _mm512_add_ps(z14, z30);
        const __m512 z76 = _mm512_sub_ps(z73, z75);
        const __m512 z79 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z74, 0xB1), z72);
        const __m512 z80 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z74, 0xB1), z72);
        const __m512 z90 = _mm512_xor_ps(_mm512_permute_ps(z79, 0xB1), _M_IM);
        const __m512 z77 = _mm512_add_ps(z73, z75);
        const __m512 z84 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z80, 0xB1), z80);
        const __m512 z88 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z76, 0xB1), z67);
        const __m512 z89 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z76, 0xB1), z67);
        const __m512 z91 = _mm512_sub_ps(z90, z79);
        const __m512 z81 = _mm512_sub_ps(z68, z77);
        const __m512 z85 = _mm512_fnmadd_ps(_mm512_set1_ps(0.707106769f), z84, z71);
        const __m512 z86 = _mm512_fmadd_ps(_mm512_set1_ps(0.707106769f), z84, z71);
        const __m512 z92 = _mm512_fnmadd_ps(_mm512_set1_ps(0.707106769f), z91, z70);
        const __m512 z93 = _mm512_fmadd_ps(_mm512_set1_ps(0.707106769f), z91, z70);
        const __m512 z112 = _mm512_xor_ps(_mm512_permute_ps(z88, 0xB1), _M_IM);
        const __m512 z82 = _mm512_add_ps(z68, z77);
        const __m512 z96 = _mm512_fmadd_ps(_ZW2_c, z86, _mm512_mul_ps(_ZW2_s, _mm512_permute_ps(z86, 0xB1)));
        const __m512 z103 = _mm512_fmadd_ps(_ZW6_c, z93, _mm512_mul_ps(_ZW6_s, _mm512_permute_ps(z93, 0xB1)));
        const __m512 z109 = _mm512_fmadd_ps(_ZW8_c, z85, _mm512_mul_ps(_ZW8_s, _mm512_permute_ps(z85, 0xB1)));
        const __m512 z116 = _mm512_fmadd_ps(_ZW10_c, z92, _mm512_mul_ps(_ZW10_s, _mm512_permute_ps(z92, 0xB1)));
        const __m512 z100 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z89, 0xB1), z89);
        const __m512 z113 = _mm512_sub_ps(z112, z88);
        const __m512 z94 = _mm512_sub_ps(z51, z82);
        const __m512 z95 = _mm512_add_ps(z51, z82);
        const __m512 z97 = _mm512_sub_ps(z55, z96);
        const __m512 z98 = _mm512_add_ps(z55, z96);
        const __m512 z101 = _mm512_fnmadd_ps(_mm512_set1_ps(0.707106769f), z100, z58);
        const __m512 z102 = _mm512_fmadd_ps(_mm512_set1_ps(0.707106769f), z100, z58);
        const __m512 z104 = _mm512_sub_ps(z62, z103);
        const __m512 z105 = _mm512_add_ps(z62, z103);
        const __m512 z107 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z81, 0xB1), z50);
        const __m512 z108 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z81, 0xB1), z50);
        const __m512 z110 = _mm512_sub_ps(z54, z109);
        const __m512 z111 = _mm512_add_ps(z54, z109);
        const __m512 z114 = _mm512_fnmadd_ps(_mm512_set1_ps(0.707106769f), z113, z57);
        const __m512 z115 = _mm512_fmadd_ps(_mm512_set1_ps(0.707106769f), z113, z57);
        const __m512 z117 = _mm512_sub_ps(z61, z116);
        const __m512 z118 = _mm512_add_ps(z61, z116);
        const __m512 z161 = _mm512_sub_ps(z15, z31);
        const __m512 z162 = _mm512_add_ps(z15, z31);
        const __m512 z163 = _mm512_sub_ps(z160, z162);
        const __m512 z166 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z161, 0xB1), z159);
        const __m512 z167 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z161, 0xB1), z159);
        const __m512 z164 = _mm512_add_ps(z160, z162);
        const __m512 z177 = _mm512_xor_ps(_mm512_permute_ps(z166, 0xB1), _M_IM);
        const __m512 z168 = _mm512_sub_ps(z155, z164);
        const __m512 z171 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z167, 0xB1), z167);
        const __m512 z175 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z163, 0xB1), z154);
        const __m512 z176 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z163, 0xB1), z154);
        const __m512 z178 = _mm512_sub_ps(z177, z166);
        const __m512 z172 = _mm512_fnmadd_ps(_mm512_set1_ps(0.707106769f), z171, z158);
        const __m512 z173 = _mm512_fmadd_ps(_mm512_set1_ps(0.707106769f), z171, z158);
        const __m512 z179 = _mm512_fnmadd_ps(_mm512_set1_ps(0.707106769f), z178, z157);
        const __m512 z180 = _mm512_fmadd_ps(_mm512_set1_ps(0.707106769f), z178, z157);
        const __m512 z199 = _mm512_xor_ps(_mm512_permute_ps(z175, 0xB1), _M_IM);
        const __m512 z169 = _mm512_add_ps(z155, z164);
        const __m512 z183 = _mm512_fmadd_ps(_ZW2_c, z173, _mm512_mul_ps(_ZW2_s, _mm512_permute_ps(z173, 0xB1)));
        const __m512 z190 = _mm512_fmadd_ps(_ZW6_c, z180, _mm512_mul_ps(_ZW6_s, _mm512_permute_ps(z180, 0xB1)));
        const __m512 z196 = _mm512_fmadd_ps(_ZW8_c, z172, _mm512_mul_ps(_ZW8_s, _mm512_permute_ps(z172, 0xB1)));
        const __m512 z203 = _mm512_fmadd_ps(_ZW10_c, z179, _mm512_mul_ps(_ZW10_s, _mm512_permute_ps(z179, 0xB1)));
        const __m512 z187 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z176, 0xB1), z176);
        const __m512 z194 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z168, 0xB1), z137);
        const __m512 z195 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z168, 0xB1), z137);
        const __m512 z200 = _mm512_sub_ps(z199, z175);
        const __m512 z181 = _mm512_sub_ps(z138, z169);
        const __m512 z184 = _mm512_sub_ps(z142, z183);
        const __m512 z185 = _mm512_add_ps(z142, z183);
        const __m512 z188 = _mm512_fnmadd_ps(_mm512_set1_ps(0.707106769f), z187, z145);
        const __m512 z189 = _mm512_fmadd_ps(_mm512_set1_ps(0.707106769f), z187, z145);
        const __m512 z191 = _mm512_sub_ps(z149, z190);
        const __m512 z192 = _mm512_add_ps(z149, z190);
        const __m512 z197 = _mm512_sub_ps(z141, z196);
        const __m512 z198 = _mm512_add_ps(z141, z196);
        const __m512 z201 = _mm512_fnmadd_ps(_mm512_set1_ps(0.707106769f), z200, z144);
        const __m512 z202 = _mm512_fmadd_ps(_mm512_set1_ps(0.707106769f), z200, z144);
        const __m512 z204 = _mm512_sub_ps(z148, z203);
        const __m512 z205 = _mm512_add_ps(z148, z203);
        const __m512 z242 = _mm512_xor_ps(_mm512_permute_ps(z194, 0xB1), _M_IM);
        const __m512 z182 = _mm512_add_ps(z138, z169);
        const __m512 z207 = _mm512_add_ps(z95, z182);
        const __m512 z208 = _mm512_fmadd_ps(_ZW1_c, z185, _mm512_mul_ps(_ZW1_s, _mm512_permute_ps(z185, 0xB1)));
        const __m512 z211 = _mm512_fmadd_ps(_ZW2_c, z189, _mm512_mul_ps(_ZW2_s, _mm512_permute_ps(z189, 0xB1)));
        const __m512 z214 = _mm512_fmadd_ps(_ZW3_c, z192, _mm512_mul_ps(_ZW3_s, _mm512_permute_ps(z192, 0xB1)));
        const __m512 z221 = _mm512_fmadd_ps(_ZW5_c, z198, _mm512_mul_ps(_ZW5_s, _mm512_permute_ps(z198, 0xB1)));
        const __m512 z224 = _mm512_fmadd_ps(_ZW6_c, z202, _mm512_mul_ps(_ZW6_s, _mm512_permute_ps(z202, 0xB1)));
        const __m512 z227 = _mm512_fmadd_ps(_ZW7_c, z205, _mm512_mul_ps(_ZW7_s, _mm512_permute_ps(z205, 0xB1)));
        const __m512 z233 = _mm512_fmadd_ps(_ZW11_c, z184, _mm512_mul_ps(_ZW11_s, _mm512_permute_ps(z184, 0xB1)));
        const __m512 z236 = _mm512_fmadd_ps(_ZW8_c, z188, _mm512_mul_ps(_ZW8_s, _mm512_permute_ps(z188, 0xB1)));
        const __m512 z239 = _mm512_fmadd_ps(_ZW15_c, z191, _mm512_mul_ps(_ZW15_s, _mm512_permute_ps(z191, 0xB1)));
        const __m512 z246 = _mm512_fmadd_ps(_ZW16_c, z197, _mm512_mul_ps(_ZW16_s, _mm512_permute_ps(z197, 0xB1)));
        const __m512 z249 = _mm512_fmadd_ps(_ZW10_c, z201, _mm512_mul_ps(_ZW10_s, _mm512_permute_ps(z201, 0xB1)));
        const __m512 z252 = _mm512_fmadd_ps(_ZW12_c, z204, _mm512_mul_ps(_ZW12_s, _mm512_permute_ps(z204, 0xB1)));
        const __m512 z218 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z195, 0xB1), z195);
        const __m512 z243 = _mm512_sub_ps(z242, z194);
        const __m512 z206 = _mm512_sub_ps(z95, z182);
        const __m512 z270 = _mm512_fmaddsub_ps(z206, _mm512_set1_ps(twp[30]), _mm512_mul_ps(_mm512_set1_ps(twp[31]), _mm512_permute_ps(z206, 0xB1)));
        const __m512 z209 = _mm512_sub_ps(z98, z208);
        const __m512 z271 = _mm512_fmaddsub_ps(z209, _mm512_set1_ps(twp[32]), _mm512_mul_ps(_mm512_set1_ps(twp[33]), _mm512_permute_ps(z209, 0xB1)));
        const __m512 z210 = _mm512_add_ps(z98, z208);
        const __m512 z255 = _mm512_fmaddsub_ps(z210, _mm512_set1_ps(twp[0]), _mm512_mul_ps(_mm512_set1_ps(twp[1]), _mm512_permute_ps(z210, 0xB1)));
        const __m512 z212 = _mm512_sub_ps(z102, z211);
        const __m512 z272 = _mm512_fmaddsub_ps(z212, _mm512_set1_ps(twp[34]), _mm512_mul_ps(_mm512_set1_ps(twp[35]), _mm512_permute_ps(z212, 0xB1)));
        const __m512 z213 = _mm512_add_ps(z102, z211);
        const __m512 z256 = _mm512_fmaddsub_ps(z213, _mm512_set1_ps(twp[2]), _mm512_mul_ps(_mm512_set1_ps(twp[3]), _mm512_permute_ps(z213, 0xB1)));
        const __m512 z215 = _mm512_sub_ps(z105, z214);
        const __m512 z273 = _mm512_fmaddsub_ps(z215, _mm512_set1_ps(twp[36]), _mm512_mul_ps(_mm512_set1_ps(twp[37]), _mm512_permute_ps(z215, 0xB1)));
        const __m512 z216 = _mm512_add_ps(z105, z214);
        const __m512 z257 = _mm512_fmaddsub_ps(z216, _mm512_set1_ps(twp[4]), _mm512_mul_ps(_mm512_set1_ps(twp[5]), _mm512_permute_ps(z216, 0xB1)));
        const __m512 z219 = _mm512_fnmadd_ps(_mm512_set1_ps(0.707106769f), z218, z108);
        const __m512 z274 = _mm512_fmaddsub_ps(z219, _mm512_set1_ps(twp[38]), _mm512_mul_ps(_mm512_set1_ps(twp[39]), _mm512_permute_ps(z219, 0xB1)));
        const __m512 z220 = _mm512_fmadd_ps(_mm512_set1_ps(0.707106769f), z218, z108);
        const __m512 z258 = _mm512_fmaddsub_ps(z220, _mm512_set1_ps(twp[6]), _mm512_mul_ps(_mm512_set1_ps(twp[7]), _mm512_permute_ps(z220, 0xB1)));
        const __m512 z222 = _mm512_sub_ps(z111, z221);
        const __m512 z275 = _mm512_fmaddsub_ps(z222, _mm512_set1_ps(twp[40]), _mm512_mul_ps(_mm512_set1_ps(twp[41]), _mm512_permute_ps(z222, 0xB1)));
        const __m512 z223 = _mm512_add_ps(z111, z221);
        const __m512 z259 = _mm512_fmaddsub_ps(z223, _mm512_set1_ps(twp[8]), _mm512_mul_ps(_mm512_set1_ps(twp[9]), _mm512_permute_ps(z223, 0xB1)));
        const __m512 z225 = _mm512_sub_ps(z115, z224);
        const __m512 z276 = _mm512_fmaddsub_ps(z225, _mm512_set1_ps(twp[42]), _mm512_mul_ps(_mm512_set1_ps(twp[43]), _mm512_permute_ps(z225, 0xB1)));
        const __m512 z226 = _mm512_add_ps(z115, z224);
        const __m512 z260 = _mm512_fmaddsub_ps(z226, _mm512_set1_ps(twp[10]), _mm512_mul_ps(_mm512_set1_ps(twp[11]), _mm512_permute_ps(z226, 0xB1)));
        const __m512 z228 = _mm512_sub_ps(z118, z227);
        const __m512 z277 = _mm512_fmaddsub_ps(z228, _mm512_set1_ps(twp[44]), _mm512_mul_ps(_mm512_set1_ps(twp[45]), _mm512_permute_ps(z228, 0xB1)));
        const __m512 z229 = _mm512_add_ps(z118, z227);
        const __m512 z261 = _mm512_fmaddsub_ps(z229, _mm512_set1_ps(twp[12]), _mm512_mul_ps(_mm512_set1_ps(twp[13]), _mm512_permute_ps(z229, 0xB1)));
        const __m512 z231 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z181, 0xB1), z94);
        const __m512 z278 = _mm512_fmaddsub_ps(z231, _mm512_set1_ps(twp[46]), _mm512_mul_ps(_mm512_set1_ps(twp[47]), _mm512_permute_ps(z231, 0xB1)));
        const __m512 z232 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z181, 0xB1), z94);
        const __m512 z262 = _mm512_fmaddsub_ps(z232, _mm512_set1_ps(twp[14]), _mm512_mul_ps(_mm512_set1_ps(twp[15]), _mm512_permute_ps(z232, 0xB1)));
        const __m512 z234 = _mm512_sub_ps(z97, z233);
        const __m512 z279 = _mm512_fmaddsub_ps(z234, _mm512_set1_ps(twp[48]), _mm512_mul_ps(_mm512_set1_ps(twp[49]), _mm512_permute_ps(z234, 0xB1)));
        const __m512 z235 = _mm512_add_ps(z97, z233);
        const __m512 z263 = _mm512_fmaddsub_ps(z235, _mm512_set1_ps(twp[16]), _mm512_mul_ps(_mm512_set1_ps(twp[17]), _mm512_permute_ps(z235, 0xB1)));
        const __m512 z237 = _mm512_sub_ps(z101, z236);
        const __m512 z280 = _mm512_fmaddsub_ps(z237, _mm512_set1_ps(twp[50]), _mm512_mul_ps(_mm512_set1_ps(twp[51]), _mm512_permute_ps(z237, 0xB1)));
        const __m512 z238 = _mm512_add_ps(z101, z236);
        const __m512 z264 = _mm512_fmaddsub_ps(z238, _mm512_set1_ps(twp[18]), _mm512_mul_ps(_mm512_set1_ps(twp[19]), _mm512_permute_ps(z238, 0xB1)));
        const __m512 z240 = _mm512_sub_ps(z104, z239);
        const __m512 z281 = _mm512_fmaddsub_ps(z240, _mm512_set1_ps(twp[52]), _mm512_mul_ps(_mm512_set1_ps(twp[53]), _mm512_permute_ps(z240, 0xB1)));
        const __m512 z241 = _mm512_add_ps(z104, z239);
        const __m512 z265 = _mm512_fmaddsub_ps(z241, _mm512_set1_ps(twp[20]), _mm512_mul_ps(_mm512_set1_ps(twp[21]), _mm512_permute_ps(z241, 0xB1)));
        const __m512 z244 = _mm512_fnmadd_ps(_mm512_set1_ps(0.707106769f), z243, z107);
        const __m512 z282 = _mm512_fmaddsub_ps(z244, _mm512_set1_ps(twp[54]), _mm512_mul_ps(_mm512_set1_ps(twp[55]), _mm512_permute_ps(z244, 0xB1)));
        const __m512 z245 = _mm512_fmadd_ps(_mm512_set1_ps(0.707106769f), z243, z107);
        const __m512 z266 = _mm512_fmaddsub_ps(z245, _mm512_set1_ps(twp[22]), _mm512_mul_ps(_mm512_set1_ps(twp[23]), _mm512_permute_ps(z245, 0xB1)));
        const __m512 z247 = _mm512_sub_ps(z110, z246);
        const __m512 z283 = _mm512_fmaddsub_ps(z247, _mm512_set1_ps(twp[56]), _mm512_mul_ps(_mm512_set1_ps(twp[57]), _mm512_permute_ps(z247, 0xB1)));
        const __m512 z248 = _mm512_add_ps(z110, z246);
        const __m512 z267 = _mm512_fmaddsub_ps(z248, _mm512_set1_ps(twp[24]), _mm512_mul_ps(_mm512_set1_ps(twp[25]), _mm512_permute_ps(z248, 0xB1)));
        const __m512 z250 = _mm512_sub_ps(z114, z249);
        const __m512 z284 = _mm512_fmaddsub_ps(z250, _mm512_set1_ps(twp[58]), _mm512_mul_ps(_mm512_set1_ps(twp[59]), _mm512_permute_ps(z250, 0xB1)));
        const __m512 z251 = _mm512_add_ps(z114, z249);
        const __m512 z268 = _mm512_fmaddsub_ps(z251, _mm512_set1_ps(twp[26]), _mm512_mul_ps(_mm512_set1_ps(twp[27]), _mm512_permute_ps(z251, 0xB1)));
        const __m512 z253 = _mm512_sub_ps(z117, z252);
        const __m512 z285 = _mm512_fmaddsub_ps(z253, _mm512_set1_ps(twp[60]), _mm512_mul_ps(_mm512_set1_ps(twp[61]), _mm512_permute_ps(z253, 0xB1)));
        const __m512 z254 = _mm512_add_ps(z117, z252);
        const __m512 z269 = _mm512_fmaddsub_ps(z254, _mm512_set1_ps(twp[28]), _mm512_mul_ps(_mm512_set1_ps(twp[29]), _mm512_permute_ps(z254, 0xB1)));
        _mm512_mask_storeu_ps(&zout[2*((size_t)0*OLs + k)], _tm, z207);
        _mm512_mask_storeu_ps(&zout[2*((size_t)1*OLs + k)], _tm, z255);
        _mm512_mask_storeu_ps(&zout[2*((size_t)2*OLs + k)], _tm, z256);
        _mm512_mask_storeu_ps(&zout[2*((size_t)3*OLs + k)], _tm, z257);
        _mm512_mask_storeu_ps(&zout[2*((size_t)4*OLs + k)], _tm, z258);
        _mm512_mask_storeu_ps(&zout[2*((size_t)5*OLs + k)], _tm, z259);
        _mm512_mask_storeu_ps(&zout[2*((size_t)6*OLs + k)], _tm, z260);
        _mm512_mask_storeu_ps(&zout[2*((size_t)7*OLs + k)], _tm, z261);
        _mm512_mask_storeu_ps(&zout[2*((size_t)8*OLs + k)], _tm, z262);
        _mm512_mask_storeu_ps(&zout[2*((size_t)9*OLs + k)], _tm, z263);
        _mm512_mask_storeu_ps(&zout[2*((size_t)10*OLs + k)], _tm, z264);
        _mm512_mask_storeu_ps(&zout[2*((size_t)11*OLs + k)], _tm, z265);
        _mm512_mask_storeu_ps(&zout[2*((size_t)12*OLs + k)], _tm, z266);
        _mm512_mask_storeu_ps(&zout[2*((size_t)13*OLs + k)], _tm, z267);
        _mm512_mask_storeu_ps(&zout[2*((size_t)14*OLs + k)], _tm, z268);
        _mm512_mask_storeu_ps(&zout[2*((size_t)15*OLs + k)], _tm, z269);
        _mm512_mask_storeu_ps(&zout[2*((size_t)16*OLs + k)], _tm, z270);
        _mm512_mask_storeu_ps(&zout[2*((size_t)17*OLs + k)], _tm, z271);
        _mm512_mask_storeu_ps(&zout[2*((size_t)18*OLs + k)], _tm, z272);
        _mm512_mask_storeu_ps(&zout[2*((size_t)19*OLs + k)], _tm, z273);
        _mm512_mask_storeu_ps(&zout[2*((size_t)20*OLs + k)], _tm, z274);
        _mm512_mask_storeu_ps(&zout[2*((size_t)21*OLs + k)], _tm, z275);
        _mm512_mask_storeu_ps(&zout[2*((size_t)22*OLs + k)], _tm, z276);
        _mm512_mask_storeu_ps(&zout[2*((size_t)23*OLs + k)], _tm, z277);
        _mm512_mask_storeu_ps(&zout[2*((size_t)24*OLs + k)], _tm, z278);
        _mm512_mask_storeu_ps(&zout[2*((size_t)25*OLs + k)], _tm, z279);
        _mm512_mask_storeu_ps(&zout[2*((size_t)26*OLs + k)], _tm, z280);
        _mm512_mask_storeu_ps(&zout[2*((size_t)27*OLs + k)], _tm, z281);
        _mm512_mask_storeu_ps(&zout[2*((size_t)28*OLs + k)], _tm, z282);
        _mm512_mask_storeu_ps(&zout[2*((size_t)29*OLs + k)], _tm, z283);
        _mm512_mask_storeu_ps(&zout[2*((size_t)30*OLs + k)], _tm, z284);
        _mm512_mask_storeu_ps(&zout[2*((size_t)31*OLs + k)], _tm, z285);
    }
    twp += 62;
    zin += 2 * Gs;
    zout += 2 * Gs;
    }
}
