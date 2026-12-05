/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix32_z_n1cb84_bwd_avx2_f32 - a 32-point backward DFT down the columns of a plane, without
 * twiddles.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   For each of `count` adjacent columns k of a plane whose rows are Ls apart: the backward DFT
 *   of the 32 values zin[2*(l*Ls + k)], l = 0..31. Output p of column k goes to
 *   zout[2*(p*OLs + k)]. The backward DFT is not normalized. No twiddle table: tw_re and tw_im
 *   are not used. The stage works in place: zout may be zin.
 *   Any count of at least 1. The main loop takes 4 columns for each iteration; what it leaves:
 *   two columns in one 128-bit pass and then one in a 64-bit pass, each with the same passes.
 *   Blocked, 8 x 4: the kernel takes its transform in two passes inside itself. Pass 1 runs 8
 *   transforms of 4 points, each on the legs of one residue modulo 8, and parks their results in
 *   the array S[] on its stack; pass 2 runs the 4 transforms of 8 points across them, and stores.
 *   A pass holds at most 8 values, where a body of one pass holds 32 and the compiler moves the
 *   excess to and from the stack.
 *
 * Figures, one iteration of the main loop: 4 columns
 *   register width         256 bits (ymm): 8 floats in a register, 16 registers
 *   arithmetic             212: 106 add/sub, 20 mul, 82 fused multiply-add, 4 sign flips
 *   shuffles               70
 *   loads / stores         64 / 64
 *   values alive at once   10 at most, in the order written
 *   stack, GCC 16.2 -O3    100 stores, 85 reads (whole function, widest registers, S[] included)
 *
 * Made by
 *   gen_radix.exe 32 --cil-n1c --cil-blocked --cil-split 8.4 --cil-form-tag --cil-bwd --isa avx2_f32 --uarch raptor_lake_avx2 --emit-c
 */
#include <immintrin.h>
#include <stddef.h>

static const __m256 _M_RE = { -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f };  /* negate re lanes: x*(+i) */
static const __m128 _M_RE_n = { -0.0f, 0.0f, -0.0f, 0.0f };  /* 128-bit tail twin (both narrow arms) */
static const __m256 _ZW0_c = { 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f };
static const __m256 _ZW0_s = { -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f };
static const __m256 _ZW1_c = { 0.980785251f, 0.980785251f, 0.980785251f, 0.980785251f, 0.980785251f, 0.980785251f, 0.980785251f, 0.980785251f };
static const __m256 _ZW1_s = { -0.195090324f, 0.195090324f, -0.195090324f, 0.195090324f, -0.195090324f, 0.195090324f, -0.195090324f, 0.195090324f };
static const __m256 _ZW10_c = { -0.923879504f, -0.923879504f, -0.923879504f, -0.923879504f, -0.923879504f, -0.923879504f, -0.923879504f, -0.923879504f };
static const __m256 _ZW10_s = { -0.382683426f, 0.382683426f, -0.382683426f, 0.382683426f, -0.382683426f, 0.382683426f, -0.382683426f, 0.382683426f };
static const __m256 _ZW11_c = { -0.195090324f, -0.195090324f, -0.195090324f, -0.195090324f, -0.195090324f, -0.195090324f, -0.195090324f, -0.195090324f };
static const __m256 _ZW11_s = { -0.980785251f, 0.980785251f, -0.980785251f, 0.980785251f, -0.980785251f, 0.980785251f, -0.980785251f, 0.980785251f };
static const __m256 _ZW12_c = { -0.980785251f, -0.980785251f, -0.980785251f, -0.980785251f, -0.980785251f, -0.980785251f, -0.980785251f, -0.980785251f };
static const __m256 _ZW12_s = { -0.195090324f, 0.195090324f, -0.195090324f, 0.195090324f, -0.195090324f, 0.195090324f, -0.195090324f, 0.195090324f };
static const __m256 _ZW13_c = { -0.923879504f, -0.923879504f, -0.923879504f, -0.923879504f, -0.923879504f, -0.923879504f, -0.923879504f, -0.923879504f };
static const __m256 _ZW13_s = { 0.382683426f, -0.382683426f, 0.382683426f, -0.382683426f, 0.382683426f, -0.382683426f, 0.382683426f, -0.382683426f };
static const __m256 _ZW14_c = { -0.555570245f, -0.555570245f, -0.555570245f, -0.555570245f, -0.555570245f, -0.555570245f, -0.555570245f, -0.555570245f };
static const __m256 _ZW14_s = { 0.831469595f, -0.831469595f, 0.831469595f, -0.831469595f, 0.831469595f, -0.831469595f, 0.831469595f, -0.831469595f };
static const __m128 _ZW15_c = { 1.0f, 1.0f, 1.0f, 1.0f };
static const __m128 _ZW15_s = { -1.0f, 1.0f, -1.0f, 1.0f };
static const __m128 _ZW16_c = { 0.980785251f, 0.980785251f, 0.980785251f, 0.980785251f };
static const __m128 _ZW16_s = { -0.195090324f, 0.195090324f, -0.195090324f, 0.195090324f };
static const __m128 _ZW17_c = { 0.923879504f, 0.923879504f, 0.923879504f, 0.923879504f };
static const __m128 _ZW17_s = { -0.382683426f, 0.382683426f, -0.382683426f, 0.382683426f };
static const __m128 _ZW18_c = { 0.831469595f, 0.831469595f, 0.831469595f, 0.831469595f };
static const __m128 _ZW18_s = { -0.555570245f, 0.555570245f, -0.555570245f, 0.555570245f };
static const __m128 _ZW19_c = { 0.707106769f, 0.707106769f, 0.707106769f, 0.707106769f };
static const __m128 _ZW19_s = { -0.707106769f, 0.707106769f, -0.707106769f, 0.707106769f };
static const __m256 _ZW2_c = { 0.923879504f, 0.923879504f, 0.923879504f, 0.923879504f, 0.923879504f, 0.923879504f, 0.923879504f, 0.923879504f };
static const __m256 _ZW2_s = { -0.382683426f, 0.382683426f, -0.382683426f, 0.382683426f, -0.382683426f, 0.382683426f, -0.382683426f, 0.382683426f };
static const __m128 _ZW20_c = { 0.555570245f, 0.555570245f, 0.555570245f, 0.555570245f };
static const __m128 _ZW20_s = { -0.831469595f, 0.831469595f, -0.831469595f, 0.831469595f };
static const __m128 _ZW21_c = { 0.382683426f, 0.382683426f, 0.382683426f, 0.382683426f };
static const __m128 _ZW21_s = { -0.923879504f, 0.923879504f, -0.923879504f, 0.923879504f };
static const __m128 _ZW22_c = { 0.195090324f, 0.195090324f, 0.195090324f, 0.195090324f };
static const __m128 _ZW22_s = { -0.980785251f, 0.980785251f, -0.980785251f, 0.980785251f };
static const __m128 _ZW23_c = { -0.382683426f, -0.382683426f, -0.382683426f, -0.382683426f };
static const __m128 _ZW23_s = { -0.923879504f, 0.923879504f, -0.923879504f, 0.923879504f };
static const __m128 _ZW24_c = { -0.707106769f, -0.707106769f, -0.707106769f, -0.707106769f };
static const __m128 _ZW24_s = { -0.707106769f, 0.707106769f, -0.707106769f, 0.707106769f };
static const __m128 _ZW25_c = { -0.923879504f, -0.923879504f, -0.923879504f, -0.923879504f };
static const __m128 _ZW25_s = { -0.382683426f, 0.382683426f, -0.382683426f, 0.382683426f };
static const __m128 _ZW26_c = { -0.195090324f, -0.195090324f, -0.195090324f, -0.195090324f };
static const __m128 _ZW26_s = { -0.980785251f, 0.980785251f, -0.980785251f, 0.980785251f };
static const __m128 _ZW27_c = { -0.980785251f, -0.980785251f, -0.980785251f, -0.980785251f };
static const __m128 _ZW27_s = { -0.195090324f, 0.195090324f, -0.195090324f, 0.195090324f };
static const __m128 _ZW28_c = { -0.923879504f, -0.923879504f, -0.923879504f, -0.923879504f };
static const __m128 _ZW28_s = { 0.382683426f, -0.382683426f, 0.382683426f, -0.382683426f };
static const __m128 _ZW29_c = { -0.555570245f, -0.555570245f, -0.555570245f, -0.555570245f };
static const __m128 _ZW29_s = { 0.831469595f, -0.831469595f, 0.831469595f, -0.831469595f };
static const __m256 _ZW3_c = { 0.831469595f, 0.831469595f, 0.831469595f, 0.831469595f, 0.831469595f, 0.831469595f, 0.831469595f, 0.831469595f };
static const __m256 _ZW3_s = { -0.555570245f, 0.555570245f, -0.555570245f, 0.555570245f, -0.555570245f, 0.555570245f, -0.555570245f, 0.555570245f };
static const __m128 _ZW30_c = { 1.0f, 1.0f };
static const __m128 _ZW30_s = { -1.0f, 1.0f };
static const __m128 _ZW31_c = { 0.980785251f, 0.980785251f };
static const __m128 _ZW31_s = { -0.195090324f, 0.195090324f };
static const __m128 _ZW32_c = { 0.923879504f, 0.923879504f };
static const __m128 _ZW32_s = { -0.382683426f, 0.382683426f };
static const __m128 _ZW33_c = { 0.831469595f, 0.831469595f };
static const __m128 _ZW33_s = { -0.555570245f, 0.555570245f };
static const __m128 _ZW34_c = { 0.707106769f, 0.707106769f };
static const __m128 _ZW34_s = { -0.707106769f, 0.707106769f };
static const __m128 _ZW35_c = { 0.555570245f, 0.555570245f };
static const __m128 _ZW35_s = { -0.831469595f, 0.831469595f };
static const __m128 _ZW36_c = { 0.382683426f, 0.382683426f };
static const __m128 _ZW36_s = { -0.923879504f, 0.923879504f };
static const __m128 _ZW37_c = { 0.195090324f, 0.195090324f };
static const __m128 _ZW37_s = { -0.980785251f, 0.980785251f };
static const __m128 _ZW38_c = { -0.382683426f, -0.382683426f };
static const __m128 _ZW38_s = { -0.923879504f, 0.923879504f };
static const __m128 _ZW39_c = { -0.707106769f, -0.707106769f };
static const __m128 _ZW39_s = { -0.707106769f, 0.707106769f };
static const __m256 _ZW4_c = { 0.707106769f, 0.707106769f, 0.707106769f, 0.707106769f, 0.707106769f, 0.707106769f, 0.707106769f, 0.707106769f };
static const __m256 _ZW4_s = { -0.707106769f, 0.707106769f, -0.707106769f, 0.707106769f, -0.707106769f, 0.707106769f, -0.707106769f, 0.707106769f };
static const __m128 _ZW40_c = { -0.923879504f, -0.923879504f };
static const __m128 _ZW40_s = { -0.382683426f, 0.382683426f };
static const __m128 _ZW41_c = { -0.195090324f, -0.195090324f };
static const __m128 _ZW41_s = { -0.980785251f, 0.980785251f };
static const __m128 _ZW42_c = { -0.980785251f, -0.980785251f };
static const __m128 _ZW42_s = { -0.195090324f, 0.195090324f };
static const __m128 _ZW43_c = { -0.923879504f, -0.923879504f };
static const __m128 _ZW43_s = { 0.382683426f, -0.382683426f };
static const __m128 _ZW44_c = { -0.555570245f, -0.555570245f };
static const __m128 _ZW44_s = { 0.831469595f, -0.831469595f };
static const __m256 _ZW5_c = { 0.555570245f, 0.555570245f, 0.555570245f, 0.555570245f, 0.555570245f, 0.555570245f, 0.555570245f, 0.555570245f };
static const __m256 _ZW5_s = { -0.831469595f, 0.831469595f, -0.831469595f, 0.831469595f, -0.831469595f, 0.831469595f, -0.831469595f, 0.831469595f };
static const __m256 _ZW6_c = { 0.382683426f, 0.382683426f, 0.382683426f, 0.382683426f, 0.382683426f, 0.382683426f, 0.382683426f, 0.382683426f };
static const __m256 _ZW6_s = { -0.923879504f, 0.923879504f, -0.923879504f, 0.923879504f, -0.923879504f, 0.923879504f, -0.923879504f, 0.923879504f };
static const __m256 _ZW7_c = { 0.195090324f, 0.195090324f, 0.195090324f, 0.195090324f, 0.195090324f, 0.195090324f, 0.195090324f, 0.195090324f };
static const __m256 _ZW7_s = { -0.980785251f, 0.980785251f, -0.980785251f, 0.980785251f, -0.980785251f, 0.980785251f, -0.980785251f, 0.980785251f };
static const __m256 _ZW8_c = { -0.382683426f, -0.382683426f, -0.382683426f, -0.382683426f, -0.382683426f, -0.382683426f, -0.382683426f, -0.382683426f };
static const __m256 _ZW8_s = { -0.923879504f, 0.923879504f, -0.923879504f, 0.923879504f, -0.923879504f, 0.923879504f, -0.923879504f, 0.923879504f };
static const __m256 _ZW9_c = { -0.707106769f, -0.707106769f, -0.707106769f, -0.707106769f, -0.707106769f, -0.707106769f, -0.707106769f, -0.707106769f };
static const __m256 _ZW9_s = { -0.707106769f, 0.707106769f, -0.707106769f, 0.707106769f, -0.707106769f, 0.707106769f, -0.707106769f, 0.707106769f };

__attribute__((target("avx2,fma")))
void radix32_z_n1cb84_bwd_avx2_f32(
    const float *            zin,
    const float *            zin_unused,
    float       *            zout,
    float       *            zout_unused,
    const float * tw_re, const float * tw_im,
    size_t Ls, size_t Gs, size_t OLs, size_t OGs, size_t count)
{
    (void)zin_unused; (void)zout_unused; (void)tw_im; (void)Gs; (void)OGs; (void)tw_re;
    float S[256];  /* half-DFT spill: function-scope, L1-hot across iterations */
    size_t k = 0;
    for (; k + 4 <= count; k += 4) {
        { /* PASS 1.0: legs {a*8+0} -> S[0..3] */
        const __m256 z0 = _mm256_loadu_ps(&zin[2*((size_t)0*Ls + k)]);
        const __m256 z1 = _mm256_loadu_ps(&zin[2*((size_t)8*Ls + k)]);
        const __m256 z2 = _mm256_loadu_ps(&zin[2*((size_t)16*Ls + k)]);
        const __m256 z3 = _mm256_loadu_ps(&zin[2*((size_t)24*Ls + k)]);
        const __m256 z4 = _mm256_sub_ps(z0, z2);
        const __m256 z5 = _mm256_add_ps(z0, z2);
        const __m256 z6 = _mm256_sub_ps(z1, z3);
        const __m256 z7 = _mm256_add_ps(z1, z3);
        const __m256 z8 = _mm256_sub_ps(z5, z7);
        const __m256 z9 = _mm256_add_ps(z5, z7);
        const __m256 z11 = _mm256_fnmadd_ps(_ZW0_s, _mm256_permute_ps(z6, 0xB1), z4);
        const __m256 z12 = _mm256_fmadd_ps(_ZW0_s, _mm256_permute_ps(z6, 0xB1), z4);
        _mm256_storeu_ps(&S[0], z9);
        _mm256_storeu_ps(&S[8], z12);
        _mm256_storeu_ps(&S[16], z8);
        _mm256_storeu_ps(&S[24], z11);
        }
        { /* PASS 1.1: legs {a*8+1} -> S[4..7] */
        const __m256 z0 = _mm256_loadu_ps(&zin[2*((size_t)1*Ls + k)]);
        const __m256 z1 = _mm256_loadu_ps(&zin[2*((size_t)9*Ls + k)]);
        const __m256 z2 = _mm256_loadu_ps(&zin[2*((size_t)17*Ls + k)]);
        const __m256 z3 = _mm256_loadu_ps(&zin[2*((size_t)25*Ls + k)]);
        const __m256 z4 = _mm256_sub_ps(z0, z2);
        const __m256 z5 = _mm256_add_ps(z0, z2);
        const __m256 z6 = _mm256_sub_ps(z1, z3);
        const __m256 z7 = _mm256_add_ps(z1, z3);
        const __m256 z8 = _mm256_sub_ps(z5, z7);
        const __m256 z9 = _mm256_add_ps(z5, z7);
        const __m256 z11 = _mm256_fnmadd_ps(_ZW0_s, _mm256_permute_ps(z6, 0xB1), z4);
        const __m256 z12 = _mm256_fmadd_ps(_ZW0_s, _mm256_permute_ps(z6, 0xB1), z4);
        _mm256_storeu_ps(&S[32], z9);
        _mm256_storeu_ps(&S[40], z12);
        _mm256_storeu_ps(&S[48], z8);
        _mm256_storeu_ps(&S[56], z11);
        }
        { /* PASS 1.2: legs {a*8+2} -> S[8..11] */
        const __m256 z0 = _mm256_loadu_ps(&zin[2*((size_t)2*Ls + k)]);
        const __m256 z1 = _mm256_loadu_ps(&zin[2*((size_t)10*Ls + k)]);
        const __m256 z2 = _mm256_loadu_ps(&zin[2*((size_t)18*Ls + k)]);
        const __m256 z3 = _mm256_loadu_ps(&zin[2*((size_t)26*Ls + k)]);
        const __m256 z4 = _mm256_sub_ps(z0, z2);
        const __m256 z5 = _mm256_add_ps(z0, z2);
        const __m256 z6 = _mm256_sub_ps(z1, z3);
        const __m256 z7 = _mm256_add_ps(z1, z3);
        const __m256 z8 = _mm256_sub_ps(z5, z7);
        const __m256 z9 = _mm256_add_ps(z5, z7);
        const __m256 z11 = _mm256_fnmadd_ps(_ZW0_s, _mm256_permute_ps(z6, 0xB1), z4);
        const __m256 z12 = _mm256_fmadd_ps(_ZW0_s, _mm256_permute_ps(z6, 0xB1), z4);
        _mm256_storeu_ps(&S[64], z9);
        _mm256_storeu_ps(&S[72], z12);
        _mm256_storeu_ps(&S[80], z8);
        _mm256_storeu_ps(&S[88], z11);
        }
        { /* PASS 1.3: legs {a*8+3} -> S[12..15] */
        const __m256 z0 = _mm256_loadu_ps(&zin[2*((size_t)3*Ls + k)]);
        const __m256 z1 = _mm256_loadu_ps(&zin[2*((size_t)11*Ls + k)]);
        const __m256 z2 = _mm256_loadu_ps(&zin[2*((size_t)19*Ls + k)]);
        const __m256 z3 = _mm256_loadu_ps(&zin[2*((size_t)27*Ls + k)]);
        const __m256 z4 = _mm256_sub_ps(z0, z2);
        const __m256 z5 = _mm256_add_ps(z0, z2);
        const __m256 z6 = _mm256_sub_ps(z1, z3);
        const __m256 z7 = _mm256_add_ps(z1, z3);
        const __m256 z8 = _mm256_sub_ps(z5, z7);
        const __m256 z9 = _mm256_add_ps(z5, z7);
        const __m256 z11 = _mm256_fnmadd_ps(_ZW0_s, _mm256_permute_ps(z6, 0xB1), z4);
        const __m256 z12 = _mm256_fmadd_ps(_ZW0_s, _mm256_permute_ps(z6, 0xB1), z4);
        _mm256_storeu_ps(&S[96], z9);
        _mm256_storeu_ps(&S[104], z12);
        _mm256_storeu_ps(&S[112], z8);
        _mm256_storeu_ps(&S[120], z11);
        }
        { /* PASS 1.4: legs {a*8+4} -> S[16..19] */
        const __m256 z0 = _mm256_loadu_ps(&zin[2*((size_t)4*Ls + k)]);
        const __m256 z1 = _mm256_loadu_ps(&zin[2*((size_t)12*Ls + k)]);
        const __m256 z2 = _mm256_loadu_ps(&zin[2*((size_t)20*Ls + k)]);
        const __m256 z3 = _mm256_loadu_ps(&zin[2*((size_t)28*Ls + k)]);
        const __m256 z4 = _mm256_sub_ps(z0, z2);
        const __m256 z5 = _mm256_add_ps(z0, z2);
        const __m256 z6 = _mm256_sub_ps(z1, z3);
        const __m256 z7 = _mm256_add_ps(z1, z3);
        const __m256 z8 = _mm256_sub_ps(z5, z7);
        const __m256 z9 = _mm256_add_ps(z5, z7);
        const __m256 z11 = _mm256_fnmadd_ps(_ZW0_s, _mm256_permute_ps(z6, 0xB1), z4);
        const __m256 z12 = _mm256_fmadd_ps(_ZW0_s, _mm256_permute_ps(z6, 0xB1), z4);
        _mm256_storeu_ps(&S[128], z9);
        _mm256_storeu_ps(&S[136], z12);
        _mm256_storeu_ps(&S[144], z8);
        _mm256_storeu_ps(&S[152], z11);
        }
        { /* PASS 1.5: legs {a*8+5} -> S[20..23] */
        const __m256 z0 = _mm256_loadu_ps(&zin[2*((size_t)5*Ls + k)]);
        const __m256 z1 = _mm256_loadu_ps(&zin[2*((size_t)13*Ls + k)]);
        const __m256 z2 = _mm256_loadu_ps(&zin[2*((size_t)21*Ls + k)]);
        const __m256 z3 = _mm256_loadu_ps(&zin[2*((size_t)29*Ls + k)]);
        const __m256 z4 = _mm256_sub_ps(z0, z2);
        const __m256 z5 = _mm256_add_ps(z0, z2);
        const __m256 z6 = _mm256_sub_ps(z1, z3);
        const __m256 z7 = _mm256_add_ps(z1, z3);
        const __m256 z8 = _mm256_sub_ps(z5, z7);
        const __m256 z9 = _mm256_add_ps(z5, z7);
        const __m256 z11 = _mm256_fnmadd_ps(_ZW0_s, _mm256_permute_ps(z6, 0xB1), z4);
        const __m256 z12 = _mm256_fmadd_ps(_ZW0_s, _mm256_permute_ps(z6, 0xB1), z4);
        _mm256_storeu_ps(&S[160], z9);
        _mm256_storeu_ps(&S[168], z12);
        _mm256_storeu_ps(&S[176], z8);
        _mm256_storeu_ps(&S[184], z11);
        }
        { /* PASS 1.6: legs {a*8+6} -> S[24..27] */
        const __m256 z0 = _mm256_loadu_ps(&zin[2*((size_t)6*Ls + k)]);
        const __m256 z1 = _mm256_loadu_ps(&zin[2*((size_t)14*Ls + k)]);
        const __m256 z2 = _mm256_loadu_ps(&zin[2*((size_t)22*Ls + k)]);
        const __m256 z3 = _mm256_loadu_ps(&zin[2*((size_t)30*Ls + k)]);
        const __m256 z4 = _mm256_sub_ps(z0, z2);
        const __m256 z5 = _mm256_add_ps(z0, z2);
        const __m256 z6 = _mm256_sub_ps(z1, z3);
        const __m256 z7 = _mm256_add_ps(z1, z3);
        const __m256 z8 = _mm256_sub_ps(z5, z7);
        const __m256 z9 = _mm256_add_ps(z5, z7);
        const __m256 z11 = _mm256_fnmadd_ps(_ZW0_s, _mm256_permute_ps(z6, 0xB1), z4);
        const __m256 z12 = _mm256_fmadd_ps(_ZW0_s, _mm256_permute_ps(z6, 0xB1), z4);
        _mm256_storeu_ps(&S[192], z9);
        _mm256_storeu_ps(&S[200], z12);
        _mm256_storeu_ps(&S[208], z8);
        _mm256_storeu_ps(&S[216], z11);
        }
        { /* PASS 1.7: legs {a*8+7} -> S[28..31] */
        const __m256 z0 = _mm256_loadu_ps(&zin[2*((size_t)7*Ls + k)]);
        const __m256 z1 = _mm256_loadu_ps(&zin[2*((size_t)15*Ls + k)]);
        const __m256 z2 = _mm256_loadu_ps(&zin[2*((size_t)23*Ls + k)]);
        const __m256 z3 = _mm256_loadu_ps(&zin[2*((size_t)31*Ls + k)]);
        const __m256 z4 = _mm256_sub_ps(z0, z2);
        const __m256 z5 = _mm256_add_ps(z0, z2);
        const __m256 z6 = _mm256_sub_ps(z1, z3);
        const __m256 z7 = _mm256_add_ps(z1, z3);
        const __m256 z8 = _mm256_sub_ps(z5, z7);
        const __m256 z9 = _mm256_add_ps(z5, z7);
        const __m256 z11 = _mm256_fnmadd_ps(_ZW0_s, _mm256_permute_ps(z6, 0xB1), z4);
        const __m256 z12 = _mm256_fmadd_ps(_ZW0_s, _mm256_permute_ps(z6, 0xB1), z4);
        _mm256_storeu_ps(&S[224], z9);
        _mm256_storeu_ps(&S[232], z12);
        _mm256_storeu_ps(&S[240], z8);
        _mm256_storeu_ps(&S[248], z11);
        }
        { /* PASS 2.0: S[i*4+0] -> X[0 + 4*k2] */
        const __m256 z0 = _mm256_loadu_ps(&S[0]);
        const __m256 z1 = _mm256_loadu_ps(&S[32]);
        const __m256 z2 = _mm256_loadu_ps(&S[64]);
        const __m256 z3 = _mm256_loadu_ps(&S[96]);
        const __m256 z4 = _mm256_loadu_ps(&S[128]);
        const __m256 z5 = _mm256_loadu_ps(&S[160]);
        const __m256 z6 = _mm256_loadu_ps(&S[192]);
        const __m256 z7 = _mm256_loadu_ps(&S[224]);
        const __m256 z8 = _mm256_sub_ps(z0, z4);
        const __m256 z9 = _mm256_add_ps(z0, z4);
        const __m256 z17 = _mm256_sub_ps(z1, z5);
        const __m256 z18 = _mm256_add_ps(z1, z5);
        const __m256 z10 = _mm256_sub_ps(z2, z6);
        const __m256 z11 = _mm256_add_ps(z2, z6);
        const __m256 z12 = _mm256_sub_ps(z9, z11);
        const __m256 z13 = _mm256_add_ps(z9, z11);
        const __m256 z15 = _mm256_fnmadd_ps(_ZW0_s, _mm256_permute_ps(z10, 0xB1), z8);
        const __m256 z16 = _mm256_fmadd_ps(_ZW0_s, _mm256_permute_ps(z10, 0xB1), z8);
        const __m256 z19 = _mm256_sub_ps(z3, z7);
        const __m256 z20 = _mm256_add_ps(z3, z7);
        const __m256 z24 = _mm256_fnmadd_ps(_ZW0_s, _mm256_permute_ps(z19, 0xB1), z17);
        const __m256 z25 = _mm256_fmadd_ps(_ZW0_s, _mm256_permute_ps(z19, 0xB1), z17);
        const __m256 z21 = _mm256_sub_ps(z18, z20);
        const __m256 z35 = _mm256_xor_ps(_mm256_permute_ps(z24, 0xB1), _M_RE);
        const __m256 z22 = _mm256_add_ps(z18, z20);
        const __m256 z26 = _mm256_sub_ps(z13, z22);
        const __m256 z27 = _mm256_add_ps(z13, z22);
        const __m256 z33 = _mm256_fnmadd_ps(_ZW0_s, _mm256_permute_ps(z21, 0xB1), z12);
        const __m256 z34 = _mm256_fmadd_ps(_ZW0_s, _mm256_permute_ps(z21, 0xB1), z12);
        const __m256 z29 = _mm256_fmadd_ps(_ZW0_s, _mm256_permute_ps(z25, 0xB1), z25);
        const __m256 z30 = _mm256_fnmadd_ps(_mm256_set1_ps(0.707106769f), z29, z16);
        const __m256 z31 = _mm256_fmadd_ps(_mm256_set1_ps(0.707106769f), z29, z16);
        const __m256 z36 = _mm256_sub_ps(z35, z24);
        const __m256 z37 = _mm256_fnmadd_ps(_mm256_set1_ps(0.707106769f), z36, z15);
        const __m256 z38 = _mm256_fmadd_ps(_mm256_set1_ps(0.707106769f), z36, z15);
        _mm256_storeu_ps(&zout[2*((size_t)0*OLs + k)], z27);
        _mm256_storeu_ps(&zout[2*((size_t)4*OLs + k)], z31);
        _mm256_storeu_ps(&zout[2*((size_t)8*OLs + k)], z34);
        _mm256_storeu_ps(&zout[2*((size_t)12*OLs + k)], z38);
        _mm256_storeu_ps(&zout[2*((size_t)16*OLs + k)], z26);
        _mm256_storeu_ps(&zout[2*((size_t)20*OLs + k)], z30);
        _mm256_storeu_ps(&zout[2*((size_t)24*OLs + k)], z33);
        _mm256_storeu_ps(&zout[2*((size_t)28*OLs + k)], z37);
        }
        { /* PASS 2.1: S[i*4+1] -> X[1 + 4*k2] */
        const __m256 z0 = _mm256_loadu_ps(&S[8]);
        const __m256 z1 = _mm256_loadu_ps(&S[40]);
        const __m256 z2 = _mm256_loadu_ps(&S[72]);
        const __m256 z3 = _mm256_loadu_ps(&S[104]);
        const __m256 z4 = _mm256_loadu_ps(&S[136]);
        const __m256 z5 = _mm256_loadu_ps(&S[168]);
        const __m256 z6 = _mm256_loadu_ps(&S[200]);
        const __m256 z7 = _mm256_loadu_ps(&S[232]);
        const __m256 z8 = _mm256_fmadd_ps(_ZW1_c, z1, _mm256_mul_ps(_ZW1_s, _mm256_permute_ps(z1, 0xB1)));
        const __m256 z9 = _mm256_fmadd_ps(_ZW2_c, z2, _mm256_mul_ps(_ZW2_s, _mm256_permute_ps(z2, 0xB1)));
        const __m256 z10 = _mm256_fmadd_ps(_ZW3_c, z3, _mm256_mul_ps(_ZW3_s, _mm256_permute_ps(z3, 0xB1)));
        const __m256 z11 = _mm256_fmadd_ps(_ZW4_c, z4, _mm256_mul_ps(_ZW4_s, _mm256_permute_ps(z4, 0xB1)));
        const __m256 z15 = _mm256_sub_ps(z0, z11);
        const __m256 z16 = _mm256_add_ps(z0, z11);
        const __m256 z12 = _mm256_fmadd_ps(_ZW5_c, z5, _mm256_mul_ps(_ZW5_s, _mm256_permute_ps(z5, 0xB1)));
        const __m256 z24 = _mm256_sub_ps(z8, z12);
        const __m256 z25 = _mm256_add_ps(z8, z12);
        const __m256 z13 = _mm256_fmadd_ps(_ZW6_c, z6, _mm256_mul_ps(_ZW6_s, _mm256_permute_ps(z6, 0xB1)));
        const __m256 z17 = _mm256_sub_ps(z9, z13);
        const __m256 z18 = _mm256_add_ps(z9, z13);
        const __m256 z19 = _mm256_sub_ps(z16, z18);
        const __m256 z20 = _mm256_add_ps(z16, z18);
        const __m256 z22 = _mm256_fnmadd_ps(_ZW0_s, _mm256_permute_ps(z17, 0xB1), z15);
        const __m256 z23 = _mm256_fmadd_ps(_ZW0_s, _mm256_permute_ps(z17, 0xB1), z15);
        const __m256 z14 = _mm256_fmadd_ps(_ZW7_c, z7, _mm256_mul_ps(_ZW7_s, _mm256_permute_ps(z7, 0xB1)));
        const __m256 z26 = _mm256_sub_ps(z10, z14);
        const __m256 z27 = _mm256_add_ps(z10, z14);
        const __m256 z31 = _mm256_fnmadd_ps(_ZW0_s, _mm256_permute_ps(z26, 0xB1), z24);
        const __m256 z32 = _mm256_fmadd_ps(_ZW0_s, _mm256_permute_ps(z26, 0xB1), z24);
        const __m256 z28 = _mm256_sub_ps(z25, z27);
        const __m256 z42 = _mm256_xor_ps(_mm256_permute_ps(z31, 0xB1), _M_RE);
        const __m256 z29 = _mm256_add_ps(z25, z27);
        const __m256 z33 = _mm256_sub_ps(z20, z29);
        const __m256 z34 = _mm256_add_ps(z20, z29);
        const __m256 z40 = _mm256_fnmadd_ps(_ZW0_s, _mm256_permute_ps(z28, 0xB1), z19);
        const __m256 z41 = _mm256_fmadd_ps(_ZW0_s, _mm256_permute_ps(z28, 0xB1), z19);
        const __m256 z36 = _mm256_fmadd_ps(_ZW0_s, _mm256_permute_ps(z32, 0xB1), z32);
        const __m256 z37 = _mm256_fnmadd_ps(_mm256_set1_ps(0.707106769f), z36, z23);
        const __m256 z38 = _mm256_fmadd_ps(_mm256_set1_ps(0.707106769f), z36, z23);
        const __m256 z43 = _mm256_sub_ps(z42, z31);
        const __m256 z44 = _mm256_fnmadd_ps(_mm256_set1_ps(0.707106769f), z43, z22);
        const __m256 z45 = _mm256_fmadd_ps(_mm256_set1_ps(0.707106769f), z43, z22);
        _mm256_storeu_ps(&zout[2*((size_t)1*OLs + k)], z34);
        _mm256_storeu_ps(&zout[2*((size_t)5*OLs + k)], z38);
        _mm256_storeu_ps(&zout[2*((size_t)9*OLs + k)], z41);
        _mm256_storeu_ps(&zout[2*((size_t)13*OLs + k)], z45);
        _mm256_storeu_ps(&zout[2*((size_t)17*OLs + k)], z33);
        _mm256_storeu_ps(&zout[2*((size_t)21*OLs + k)], z37);
        _mm256_storeu_ps(&zout[2*((size_t)25*OLs + k)], z40);
        _mm256_storeu_ps(&zout[2*((size_t)29*OLs + k)], z44);
        }
        { /* PASS 2.2: S[i*4+2] -> X[2 + 4*k2] */
        const __m256 z0 = _mm256_loadu_ps(&S[16]);
        const __m256 z1 = _mm256_loadu_ps(&S[48]);
        const __m256 z2 = _mm256_loadu_ps(&S[80]);
        const __m256 z3 = _mm256_loadu_ps(&S[112]);
        const __m256 z4 = _mm256_loadu_ps(&S[144]);
        const __m256 z5 = _mm256_loadu_ps(&S[176]);
        const __m256 z6 = _mm256_loadu_ps(&S[208]);
        const __m256 z7 = _mm256_loadu_ps(&S[240]);
        const __m256 z8 = _mm256_fmadd_ps(_ZW2_c, z1, _mm256_mul_ps(_ZW2_s, _mm256_permute_ps(z1, 0xB1)));
        const __m256 z9 = _mm256_fmadd_ps(_ZW4_c, z2, _mm256_mul_ps(_ZW4_s, _mm256_permute_ps(z2, 0xB1)));
        const __m256 z10 = _mm256_fmadd_ps(_ZW6_c, z3, _mm256_mul_ps(_ZW6_s, _mm256_permute_ps(z3, 0xB1)));
        const __m256 z15 = _mm256_fnmadd_ps(_ZW0_s, _mm256_permute_ps(z4, 0xB1), z0);
        const __m256 z16 = _mm256_fmadd_ps(_ZW0_s, _mm256_permute_ps(z4, 0xB1), z0);
        const __m256 z12 = _mm256_fmadd_ps(_ZW8_c, z5, _mm256_mul_ps(_ZW8_s, _mm256_permute_ps(z5, 0xB1)));
        const __m256 z24 = _mm256_sub_ps(z8, z12);
        const __m256 z25 = _mm256_add_ps(z8, z12);
        const __m256 z13 = _mm256_fmadd_ps(_ZW9_c, z6, _mm256_mul_ps(_ZW9_s, _mm256_permute_ps(z6, 0xB1)));
        const __m256 z17 = _mm256_sub_ps(z9, z13);
        const __m256 z18 = _mm256_add_ps(z9, z13);
        const __m256 z19 = _mm256_sub_ps(z16, z18);
        const __m256 z20 = _mm256_add_ps(z16, z18);
        const __m256 z22 = _mm256_fnmadd_ps(_ZW0_s, _mm256_permute_ps(z17, 0xB1), z15);
        const __m256 z23 = _mm256_fmadd_ps(_ZW0_s, _mm256_permute_ps(z17, 0xB1), z15);
        const __m256 z14 = _mm256_fmadd_ps(_ZW10_c, z7, _mm256_mul_ps(_ZW10_s, _mm256_permute_ps(z7, 0xB1)));
        const __m256 z26 = _mm256_sub_ps(z10, z14);
        const __m256 z27 = _mm256_add_ps(z10, z14);
        const __m256 z31 = _mm256_fnmadd_ps(_ZW0_s, _mm256_permute_ps(z26, 0xB1), z24);
        const __m256 z32 = _mm256_fmadd_ps(_ZW0_s, _mm256_permute_ps(z26, 0xB1), z24);
        const __m256 z28 = _mm256_sub_ps(z25, z27);
        const __m256 z42 = _mm256_xor_ps(_mm256_permute_ps(z31, 0xB1), _M_RE);
        const __m256 z29 = _mm256_add_ps(z25, z27);
        const __m256 z33 = _mm256_sub_ps(z20, z29);
        const __m256 z34 = _mm256_add_ps(z20, z29);
        const __m256 z40 = _mm256_fnmadd_ps(_ZW0_s, _mm256_permute_ps(z28, 0xB1), z19);
        const __m256 z41 = _mm256_fmadd_ps(_ZW0_s, _mm256_permute_ps(z28, 0xB1), z19);
        const __m256 z36 = _mm256_fmadd_ps(_ZW0_s, _mm256_permute_ps(z32, 0xB1), z32);
        const __m256 z37 = _mm256_fnmadd_ps(_mm256_set1_ps(0.707106769f), z36, z23);
        const __m256 z38 = _mm256_fmadd_ps(_mm256_set1_ps(0.707106769f), z36, z23);
        const __m256 z43 = _mm256_sub_ps(z42, z31);
        const __m256 z44 = _mm256_fnmadd_ps(_mm256_set1_ps(0.707106769f), z43, z22);
        const __m256 z45 = _mm256_fmadd_ps(_mm256_set1_ps(0.707106769f), z43, z22);
        _mm256_storeu_ps(&zout[2*((size_t)2*OLs + k)], z34);
        _mm256_storeu_ps(&zout[2*((size_t)6*OLs + k)], z38);
        _mm256_storeu_ps(&zout[2*((size_t)10*OLs + k)], z41);
        _mm256_storeu_ps(&zout[2*((size_t)14*OLs + k)], z45);
        _mm256_storeu_ps(&zout[2*((size_t)18*OLs + k)], z33);
        _mm256_storeu_ps(&zout[2*((size_t)22*OLs + k)], z37);
        _mm256_storeu_ps(&zout[2*((size_t)26*OLs + k)], z40);
        _mm256_storeu_ps(&zout[2*((size_t)30*OLs + k)], z44);
        }
        { /* PASS 2.3: S[i*4+3] -> X[3 + 4*k2] */
        const __m256 z0 = _mm256_loadu_ps(&S[24]);
        const __m256 z1 = _mm256_loadu_ps(&S[56]);
        const __m256 z2 = _mm256_loadu_ps(&S[88]);
        const __m256 z3 = _mm256_loadu_ps(&S[120]);
        const __m256 z4 = _mm256_loadu_ps(&S[152]);
        const __m256 z5 = _mm256_loadu_ps(&S[184]);
        const __m256 z6 = _mm256_loadu_ps(&S[216]);
        const __m256 z7 = _mm256_loadu_ps(&S[248]);
        const __m256 z8 = _mm256_fmadd_ps(_ZW3_c, z1, _mm256_mul_ps(_ZW3_s, _mm256_permute_ps(z1, 0xB1)));
        const __m256 z9 = _mm256_fmadd_ps(_ZW6_c, z2, _mm256_mul_ps(_ZW6_s, _mm256_permute_ps(z2, 0xB1)));
        const __m256 z10 = _mm256_fmadd_ps(_ZW11_c, z3, _mm256_mul_ps(_ZW11_s, _mm256_permute_ps(z3, 0xB1)));
        const __m256 z11 = _mm256_fmadd_ps(_ZW9_c, z4, _mm256_mul_ps(_ZW9_s, _mm256_permute_ps(z4, 0xB1)));
        const __m256 z15 = _mm256_sub_ps(z0, z11);
        const __m256 z16 = _mm256_add_ps(z0, z11);
        const __m256 z12 = _mm256_fmadd_ps(_ZW12_c, z5, _mm256_mul_ps(_ZW12_s, _mm256_permute_ps(z5, 0xB1)));
        const __m256 z24 = _mm256_sub_ps(z8, z12);
        const __m256 z25 = _mm256_add_ps(z8, z12);
        const __m256 z13 = _mm256_fmadd_ps(_ZW13_c, z6, _mm256_mul_ps(_ZW13_s, _mm256_permute_ps(z6, 0xB1)));
        const __m256 z17 = _mm256_sub_ps(z9, z13);
        const __m256 z18 = _mm256_add_ps(z9, z13);
        const __m256 z19 = _mm256_sub_ps(z16, z18);
        const __m256 z20 = _mm256_add_ps(z16, z18);
        const __m256 z22 = _mm256_fnmadd_ps(_ZW0_s, _mm256_permute_ps(z17, 0xB1), z15);
        const __m256 z23 = _mm256_fmadd_ps(_ZW0_s, _mm256_permute_ps(z17, 0xB1), z15);
        const __m256 z14 = _mm256_fmadd_ps(_ZW14_c, z7, _mm256_mul_ps(_ZW14_s, _mm256_permute_ps(z7, 0xB1)));
        const __m256 z26 = _mm256_sub_ps(z10, z14);
        const __m256 z27 = _mm256_add_ps(z10, z14);
        const __m256 z31 = _mm256_fnmadd_ps(_ZW0_s, _mm256_permute_ps(z26, 0xB1), z24);
        const __m256 z32 = _mm256_fmadd_ps(_ZW0_s, _mm256_permute_ps(z26, 0xB1), z24);
        const __m256 z28 = _mm256_sub_ps(z25, z27);
        const __m256 z42 = _mm256_xor_ps(_mm256_permute_ps(z31, 0xB1), _M_RE);
        const __m256 z29 = _mm256_add_ps(z25, z27);
        const __m256 z33 = _mm256_sub_ps(z20, z29);
        const __m256 z34 = _mm256_add_ps(z20, z29);
        const __m256 z40 = _mm256_fnmadd_ps(_ZW0_s, _mm256_permute_ps(z28, 0xB1), z19);
        const __m256 z41 = _mm256_fmadd_ps(_ZW0_s, _mm256_permute_ps(z28, 0xB1), z19);
        const __m256 z36 = _mm256_fmadd_ps(_ZW0_s, _mm256_permute_ps(z32, 0xB1), z32);
        const __m256 z37 = _mm256_fnmadd_ps(_mm256_set1_ps(0.707106769f), z36, z23);
        const __m256 z38 = _mm256_fmadd_ps(_mm256_set1_ps(0.707106769f), z36, z23);
        const __m256 z43 = _mm256_sub_ps(z42, z31);
        const __m256 z44 = _mm256_fnmadd_ps(_mm256_set1_ps(0.707106769f), z43, z22);
        const __m256 z45 = _mm256_fmadd_ps(_mm256_set1_ps(0.707106769f), z43, z22);
        _mm256_storeu_ps(&zout[2*((size_t)3*OLs + k)], z34);
        _mm256_storeu_ps(&zout[2*((size_t)7*OLs + k)], z38);
        _mm256_storeu_ps(&zout[2*((size_t)11*OLs + k)], z41);
        _mm256_storeu_ps(&zout[2*((size_t)15*OLs + k)], z45);
        _mm256_storeu_ps(&zout[2*((size_t)19*OLs + k)], z33);
        _mm256_storeu_ps(&zout[2*((size_t)23*OLs + k)], z37);
        _mm256_storeu_ps(&zout[2*((size_t)27*OLs + k)], z40);
        _mm256_storeu_ps(&zout[2*((size_t)31*OLs + k)], z44);
        }
    }
    if (k + 2 <= count) {  /* FP32 tail: one 128-bit pass, 2 complex (the blocked passes) */
        { /* PASS 1.0: legs {a*8+0} -> S[0..3] */
        const __m128 z0 = _mm_loadu_ps(&zin[2*((size_t)0*Ls + k)]);
        const __m128 z1 = _mm_loadu_ps(&zin[2*((size_t)8*Ls + k)]);
        const __m128 z2 = _mm_loadu_ps(&zin[2*((size_t)16*Ls + k)]);
        const __m128 z3 = _mm_loadu_ps(&zin[2*((size_t)24*Ls + k)]);
        const __m128 z4 = _mm_sub_ps(z0, z2);
        const __m128 z5 = _mm_add_ps(z0, z2);
        const __m128 z6 = _mm_sub_ps(z1, z3);
        const __m128 z7 = _mm_add_ps(z1, z3);
        const __m128 z8 = _mm_sub_ps(z5, z7);
        const __m128 z9 = _mm_add_ps(z5, z7);
        const __m128 z11 = _mm_fnmadd_ps(_ZW15_s, _mm_permute_ps(z6, 0xB1), z4);
        const __m128 z12 = _mm_fmadd_ps(_ZW15_s, _mm_permute_ps(z6, 0xB1), z4);
        _mm_storeu_ps(&S[0], z9);
        _mm_storeu_ps(&S[8], z12);
        _mm_storeu_ps(&S[16], z8);
        _mm_storeu_ps(&S[24], z11);
        }
        { /* PASS 1.1: legs {a*8+1} -> S[4..7] */
        const __m128 z0 = _mm_loadu_ps(&zin[2*((size_t)1*Ls + k)]);
        const __m128 z1 = _mm_loadu_ps(&zin[2*((size_t)9*Ls + k)]);
        const __m128 z2 = _mm_loadu_ps(&zin[2*((size_t)17*Ls + k)]);
        const __m128 z3 = _mm_loadu_ps(&zin[2*((size_t)25*Ls + k)]);
        const __m128 z4 = _mm_sub_ps(z0, z2);
        const __m128 z5 = _mm_add_ps(z0, z2);
        const __m128 z6 = _mm_sub_ps(z1, z3);
        const __m128 z7 = _mm_add_ps(z1, z3);
        const __m128 z8 = _mm_sub_ps(z5, z7);
        const __m128 z9 = _mm_add_ps(z5, z7);
        const __m128 z11 = _mm_fnmadd_ps(_ZW15_s, _mm_permute_ps(z6, 0xB1), z4);
        const __m128 z12 = _mm_fmadd_ps(_ZW15_s, _mm_permute_ps(z6, 0xB1), z4);
        _mm_storeu_ps(&S[32], z9);
        _mm_storeu_ps(&S[40], z12);
        _mm_storeu_ps(&S[48], z8);
        _mm_storeu_ps(&S[56], z11);
        }
        { /* PASS 1.2: legs {a*8+2} -> S[8..11] */
        const __m128 z0 = _mm_loadu_ps(&zin[2*((size_t)2*Ls + k)]);
        const __m128 z1 = _mm_loadu_ps(&zin[2*((size_t)10*Ls + k)]);
        const __m128 z2 = _mm_loadu_ps(&zin[2*((size_t)18*Ls + k)]);
        const __m128 z3 = _mm_loadu_ps(&zin[2*((size_t)26*Ls + k)]);
        const __m128 z4 = _mm_sub_ps(z0, z2);
        const __m128 z5 = _mm_add_ps(z0, z2);
        const __m128 z6 = _mm_sub_ps(z1, z3);
        const __m128 z7 = _mm_add_ps(z1, z3);
        const __m128 z8 = _mm_sub_ps(z5, z7);
        const __m128 z9 = _mm_add_ps(z5, z7);
        const __m128 z11 = _mm_fnmadd_ps(_ZW15_s, _mm_permute_ps(z6, 0xB1), z4);
        const __m128 z12 = _mm_fmadd_ps(_ZW15_s, _mm_permute_ps(z6, 0xB1), z4);
        _mm_storeu_ps(&S[64], z9);
        _mm_storeu_ps(&S[72], z12);
        _mm_storeu_ps(&S[80], z8);
        _mm_storeu_ps(&S[88], z11);
        }
        { /* PASS 1.3: legs {a*8+3} -> S[12..15] */
        const __m128 z0 = _mm_loadu_ps(&zin[2*((size_t)3*Ls + k)]);
        const __m128 z1 = _mm_loadu_ps(&zin[2*((size_t)11*Ls + k)]);
        const __m128 z2 = _mm_loadu_ps(&zin[2*((size_t)19*Ls + k)]);
        const __m128 z3 = _mm_loadu_ps(&zin[2*((size_t)27*Ls + k)]);
        const __m128 z4 = _mm_sub_ps(z0, z2);
        const __m128 z5 = _mm_add_ps(z0, z2);
        const __m128 z6 = _mm_sub_ps(z1, z3);
        const __m128 z7 = _mm_add_ps(z1, z3);
        const __m128 z8 = _mm_sub_ps(z5, z7);
        const __m128 z9 = _mm_add_ps(z5, z7);
        const __m128 z11 = _mm_fnmadd_ps(_ZW15_s, _mm_permute_ps(z6, 0xB1), z4);
        const __m128 z12 = _mm_fmadd_ps(_ZW15_s, _mm_permute_ps(z6, 0xB1), z4);
        _mm_storeu_ps(&S[96], z9);
        _mm_storeu_ps(&S[104], z12);
        _mm_storeu_ps(&S[112], z8);
        _mm_storeu_ps(&S[120], z11);
        }
        { /* PASS 1.4: legs {a*8+4} -> S[16..19] */
        const __m128 z0 = _mm_loadu_ps(&zin[2*((size_t)4*Ls + k)]);
        const __m128 z1 = _mm_loadu_ps(&zin[2*((size_t)12*Ls + k)]);
        const __m128 z2 = _mm_loadu_ps(&zin[2*((size_t)20*Ls + k)]);
        const __m128 z3 = _mm_loadu_ps(&zin[2*((size_t)28*Ls + k)]);
        const __m128 z4 = _mm_sub_ps(z0, z2);
        const __m128 z5 = _mm_add_ps(z0, z2);
        const __m128 z6 = _mm_sub_ps(z1, z3);
        const __m128 z7 = _mm_add_ps(z1, z3);
        const __m128 z8 = _mm_sub_ps(z5, z7);
        const __m128 z9 = _mm_add_ps(z5, z7);
        const __m128 z11 = _mm_fnmadd_ps(_ZW15_s, _mm_permute_ps(z6, 0xB1), z4);
        const __m128 z12 = _mm_fmadd_ps(_ZW15_s, _mm_permute_ps(z6, 0xB1), z4);
        _mm_storeu_ps(&S[128], z9);
        _mm_storeu_ps(&S[136], z12);
        _mm_storeu_ps(&S[144], z8);
        _mm_storeu_ps(&S[152], z11);
        }
        { /* PASS 1.5: legs {a*8+5} -> S[20..23] */
        const __m128 z0 = _mm_loadu_ps(&zin[2*((size_t)5*Ls + k)]);
        const __m128 z1 = _mm_loadu_ps(&zin[2*((size_t)13*Ls + k)]);
        const __m128 z2 = _mm_loadu_ps(&zin[2*((size_t)21*Ls + k)]);
        const __m128 z3 = _mm_loadu_ps(&zin[2*((size_t)29*Ls + k)]);
        const __m128 z4 = _mm_sub_ps(z0, z2);
        const __m128 z5 = _mm_add_ps(z0, z2);
        const __m128 z6 = _mm_sub_ps(z1, z3);
        const __m128 z7 = _mm_add_ps(z1, z3);
        const __m128 z8 = _mm_sub_ps(z5, z7);
        const __m128 z9 = _mm_add_ps(z5, z7);
        const __m128 z11 = _mm_fnmadd_ps(_ZW15_s, _mm_permute_ps(z6, 0xB1), z4);
        const __m128 z12 = _mm_fmadd_ps(_ZW15_s, _mm_permute_ps(z6, 0xB1), z4);
        _mm_storeu_ps(&S[160], z9);
        _mm_storeu_ps(&S[168], z12);
        _mm_storeu_ps(&S[176], z8);
        _mm_storeu_ps(&S[184], z11);
        }
        { /* PASS 1.6: legs {a*8+6} -> S[24..27] */
        const __m128 z0 = _mm_loadu_ps(&zin[2*((size_t)6*Ls + k)]);
        const __m128 z1 = _mm_loadu_ps(&zin[2*((size_t)14*Ls + k)]);
        const __m128 z2 = _mm_loadu_ps(&zin[2*((size_t)22*Ls + k)]);
        const __m128 z3 = _mm_loadu_ps(&zin[2*((size_t)30*Ls + k)]);
        const __m128 z4 = _mm_sub_ps(z0, z2);
        const __m128 z5 = _mm_add_ps(z0, z2);
        const __m128 z6 = _mm_sub_ps(z1, z3);
        const __m128 z7 = _mm_add_ps(z1, z3);
        const __m128 z8 = _mm_sub_ps(z5, z7);
        const __m128 z9 = _mm_add_ps(z5, z7);
        const __m128 z11 = _mm_fnmadd_ps(_ZW15_s, _mm_permute_ps(z6, 0xB1), z4);
        const __m128 z12 = _mm_fmadd_ps(_ZW15_s, _mm_permute_ps(z6, 0xB1), z4);
        _mm_storeu_ps(&S[192], z9);
        _mm_storeu_ps(&S[200], z12);
        _mm_storeu_ps(&S[208], z8);
        _mm_storeu_ps(&S[216], z11);
        }
        { /* PASS 1.7: legs {a*8+7} -> S[28..31] */
        const __m128 z0 = _mm_loadu_ps(&zin[2*((size_t)7*Ls + k)]);
        const __m128 z1 = _mm_loadu_ps(&zin[2*((size_t)15*Ls + k)]);
        const __m128 z2 = _mm_loadu_ps(&zin[2*((size_t)23*Ls + k)]);
        const __m128 z3 = _mm_loadu_ps(&zin[2*((size_t)31*Ls + k)]);
        const __m128 z4 = _mm_sub_ps(z0, z2);
        const __m128 z5 = _mm_add_ps(z0, z2);
        const __m128 z6 = _mm_sub_ps(z1, z3);
        const __m128 z7 = _mm_add_ps(z1, z3);
        const __m128 z8 = _mm_sub_ps(z5, z7);
        const __m128 z9 = _mm_add_ps(z5, z7);
        const __m128 z11 = _mm_fnmadd_ps(_ZW15_s, _mm_permute_ps(z6, 0xB1), z4);
        const __m128 z12 = _mm_fmadd_ps(_ZW15_s, _mm_permute_ps(z6, 0xB1), z4);
        _mm_storeu_ps(&S[224], z9);
        _mm_storeu_ps(&S[232], z12);
        _mm_storeu_ps(&S[240], z8);
        _mm_storeu_ps(&S[248], z11);
        }
        { /* PASS 2.0: S[i*4+0] -> X[0 + 4*k2] */
        const __m128 z0 = _mm_loadu_ps(&S[0]);
        const __m128 z1 = _mm_loadu_ps(&S[32]);
        const __m128 z2 = _mm_loadu_ps(&S[64]);
        const __m128 z3 = _mm_loadu_ps(&S[96]);
        const __m128 z4 = _mm_loadu_ps(&S[128]);
        const __m128 z5 = _mm_loadu_ps(&S[160]);
        const __m128 z6 = _mm_loadu_ps(&S[192]);
        const __m128 z7 = _mm_loadu_ps(&S[224]);
        const __m128 z8 = _mm_sub_ps(z0, z4);
        const __m128 z9 = _mm_add_ps(z0, z4);
        const __m128 z17 = _mm_sub_ps(z1, z5);
        const __m128 z18 = _mm_add_ps(z1, z5);
        const __m128 z10 = _mm_sub_ps(z2, z6);
        const __m128 z11 = _mm_add_ps(z2, z6);
        const __m128 z12 = _mm_sub_ps(z9, z11);
        const __m128 z13 = _mm_add_ps(z9, z11);
        const __m128 z15 = _mm_fnmadd_ps(_ZW15_s, _mm_permute_ps(z10, 0xB1), z8);
        const __m128 z16 = _mm_fmadd_ps(_ZW15_s, _mm_permute_ps(z10, 0xB1), z8);
        const __m128 z19 = _mm_sub_ps(z3, z7);
        const __m128 z20 = _mm_add_ps(z3, z7);
        const __m128 z24 = _mm_fnmadd_ps(_ZW15_s, _mm_permute_ps(z19, 0xB1), z17);
        const __m128 z25 = _mm_fmadd_ps(_ZW15_s, _mm_permute_ps(z19, 0xB1), z17);
        const __m128 z21 = _mm_sub_ps(z18, z20);
        const __m128 z35 = _mm_xor_ps(_mm_permute_ps(z24, 0xB1), _M_RE_n);
        const __m128 z22 = _mm_add_ps(z18, z20);
        const __m128 z26 = _mm_sub_ps(z13, z22);
        const __m128 z27 = _mm_add_ps(z13, z22);
        const __m128 z33 = _mm_fnmadd_ps(_ZW15_s, _mm_permute_ps(z21, 0xB1), z12);
        const __m128 z34 = _mm_fmadd_ps(_ZW15_s, _mm_permute_ps(z21, 0xB1), z12);
        const __m128 z29 = _mm_fmadd_ps(_ZW15_s, _mm_permute_ps(z25, 0xB1), z25);
        const __m128 z30 = _mm_fnmadd_ps(_mm_set1_ps(0.707106769f), z29, z16);
        const __m128 z31 = _mm_fmadd_ps(_mm_set1_ps(0.707106769f), z29, z16);
        const __m128 z36 = _mm_sub_ps(z35, z24);
        const __m128 z37 = _mm_fnmadd_ps(_mm_set1_ps(0.707106769f), z36, z15);
        const __m128 z38 = _mm_fmadd_ps(_mm_set1_ps(0.707106769f), z36, z15);
        _mm_storeu_ps(&zout[2*((size_t)0*OLs + k)], z27);
        _mm_storeu_ps(&zout[2*((size_t)4*OLs + k)], z31);
        _mm_storeu_ps(&zout[2*((size_t)8*OLs + k)], z34);
        _mm_storeu_ps(&zout[2*((size_t)12*OLs + k)], z38);
        _mm_storeu_ps(&zout[2*((size_t)16*OLs + k)], z26);
        _mm_storeu_ps(&zout[2*((size_t)20*OLs + k)], z30);
        _mm_storeu_ps(&zout[2*((size_t)24*OLs + k)], z33);
        _mm_storeu_ps(&zout[2*((size_t)28*OLs + k)], z37);
        }
        { /* PASS 2.1: S[i*4+1] -> X[1 + 4*k2] */
        const __m128 z0 = _mm_loadu_ps(&S[8]);
        const __m128 z1 = _mm_loadu_ps(&S[40]);
        const __m128 z2 = _mm_loadu_ps(&S[72]);
        const __m128 z3 = _mm_loadu_ps(&S[104]);
        const __m128 z4 = _mm_loadu_ps(&S[136]);
        const __m128 z5 = _mm_loadu_ps(&S[168]);
        const __m128 z6 = _mm_loadu_ps(&S[200]);
        const __m128 z7 = _mm_loadu_ps(&S[232]);
        const __m128 z8 = _mm_fmadd_ps(_ZW16_c, z1, _mm_mul_ps(_ZW16_s, _mm_permute_ps(z1, 0xB1)));
        const __m128 z9 = _mm_fmadd_ps(_ZW17_c, z2, _mm_mul_ps(_ZW17_s, _mm_permute_ps(z2, 0xB1)));
        const __m128 z10 = _mm_fmadd_ps(_ZW18_c, z3, _mm_mul_ps(_ZW18_s, _mm_permute_ps(z3, 0xB1)));
        const __m128 z11 = _mm_fmadd_ps(_ZW19_c, z4, _mm_mul_ps(_ZW19_s, _mm_permute_ps(z4, 0xB1)));
        const __m128 z15 = _mm_sub_ps(z0, z11);
        const __m128 z16 = _mm_add_ps(z0, z11);
        const __m128 z12 = _mm_fmadd_ps(_ZW20_c, z5, _mm_mul_ps(_ZW20_s, _mm_permute_ps(z5, 0xB1)));
        const __m128 z24 = _mm_sub_ps(z8, z12);
        const __m128 z25 = _mm_add_ps(z8, z12);
        const __m128 z13 = _mm_fmadd_ps(_ZW21_c, z6, _mm_mul_ps(_ZW21_s, _mm_permute_ps(z6, 0xB1)));
        const __m128 z17 = _mm_sub_ps(z9, z13);
        const __m128 z18 = _mm_add_ps(z9, z13);
        const __m128 z19 = _mm_sub_ps(z16, z18);
        const __m128 z20 = _mm_add_ps(z16, z18);
        const __m128 z22 = _mm_fnmadd_ps(_ZW15_s, _mm_permute_ps(z17, 0xB1), z15);
        const __m128 z23 = _mm_fmadd_ps(_ZW15_s, _mm_permute_ps(z17, 0xB1), z15);
        const __m128 z14 = _mm_fmadd_ps(_ZW22_c, z7, _mm_mul_ps(_ZW22_s, _mm_permute_ps(z7, 0xB1)));
        const __m128 z26 = _mm_sub_ps(z10, z14);
        const __m128 z27 = _mm_add_ps(z10, z14);
        const __m128 z31 = _mm_fnmadd_ps(_ZW15_s, _mm_permute_ps(z26, 0xB1), z24);
        const __m128 z32 = _mm_fmadd_ps(_ZW15_s, _mm_permute_ps(z26, 0xB1), z24);
        const __m128 z28 = _mm_sub_ps(z25, z27);
        const __m128 z42 = _mm_xor_ps(_mm_permute_ps(z31, 0xB1), _M_RE_n);
        const __m128 z29 = _mm_add_ps(z25, z27);
        const __m128 z33 = _mm_sub_ps(z20, z29);
        const __m128 z34 = _mm_add_ps(z20, z29);
        const __m128 z40 = _mm_fnmadd_ps(_ZW15_s, _mm_permute_ps(z28, 0xB1), z19);
        const __m128 z41 = _mm_fmadd_ps(_ZW15_s, _mm_permute_ps(z28, 0xB1), z19);
        const __m128 z36 = _mm_fmadd_ps(_ZW15_s, _mm_permute_ps(z32, 0xB1), z32);
        const __m128 z37 = _mm_fnmadd_ps(_mm_set1_ps(0.707106769f), z36, z23);
        const __m128 z38 = _mm_fmadd_ps(_mm_set1_ps(0.707106769f), z36, z23);
        const __m128 z43 = _mm_sub_ps(z42, z31);
        const __m128 z44 = _mm_fnmadd_ps(_mm_set1_ps(0.707106769f), z43, z22);
        const __m128 z45 = _mm_fmadd_ps(_mm_set1_ps(0.707106769f), z43, z22);
        _mm_storeu_ps(&zout[2*((size_t)1*OLs + k)], z34);
        _mm_storeu_ps(&zout[2*((size_t)5*OLs + k)], z38);
        _mm_storeu_ps(&zout[2*((size_t)9*OLs + k)], z41);
        _mm_storeu_ps(&zout[2*((size_t)13*OLs + k)], z45);
        _mm_storeu_ps(&zout[2*((size_t)17*OLs + k)], z33);
        _mm_storeu_ps(&zout[2*((size_t)21*OLs + k)], z37);
        _mm_storeu_ps(&zout[2*((size_t)25*OLs + k)], z40);
        _mm_storeu_ps(&zout[2*((size_t)29*OLs + k)], z44);
        }
        { /* PASS 2.2: S[i*4+2] -> X[2 + 4*k2] */
        const __m128 z0 = _mm_loadu_ps(&S[16]);
        const __m128 z1 = _mm_loadu_ps(&S[48]);
        const __m128 z2 = _mm_loadu_ps(&S[80]);
        const __m128 z3 = _mm_loadu_ps(&S[112]);
        const __m128 z4 = _mm_loadu_ps(&S[144]);
        const __m128 z5 = _mm_loadu_ps(&S[176]);
        const __m128 z6 = _mm_loadu_ps(&S[208]);
        const __m128 z7 = _mm_loadu_ps(&S[240]);
        const __m128 z8 = _mm_fmadd_ps(_ZW17_c, z1, _mm_mul_ps(_ZW17_s, _mm_permute_ps(z1, 0xB1)));
        const __m128 z9 = _mm_fmadd_ps(_ZW19_c, z2, _mm_mul_ps(_ZW19_s, _mm_permute_ps(z2, 0xB1)));
        const __m128 z10 = _mm_fmadd_ps(_ZW21_c, z3, _mm_mul_ps(_ZW21_s, _mm_permute_ps(z3, 0xB1)));
        const __m128 z15 = _mm_fnmadd_ps(_ZW15_s, _mm_permute_ps(z4, 0xB1), z0);
        const __m128 z16 = _mm_fmadd_ps(_ZW15_s, _mm_permute_ps(z4, 0xB1), z0);
        const __m128 z12 = _mm_fmadd_ps(_ZW23_c, z5, _mm_mul_ps(_ZW23_s, _mm_permute_ps(z5, 0xB1)));
        const __m128 z24 = _mm_sub_ps(z8, z12);
        const __m128 z25 = _mm_add_ps(z8, z12);
        const __m128 z13 = _mm_fmadd_ps(_ZW24_c, z6, _mm_mul_ps(_ZW24_s, _mm_permute_ps(z6, 0xB1)));
        const __m128 z17 = _mm_sub_ps(z9, z13);
        const __m128 z18 = _mm_add_ps(z9, z13);
        const __m128 z19 = _mm_sub_ps(z16, z18);
        const __m128 z20 = _mm_add_ps(z16, z18);
        const __m128 z22 = _mm_fnmadd_ps(_ZW15_s, _mm_permute_ps(z17, 0xB1), z15);
        const __m128 z23 = _mm_fmadd_ps(_ZW15_s, _mm_permute_ps(z17, 0xB1), z15);
        const __m128 z14 = _mm_fmadd_ps(_ZW25_c, z7, _mm_mul_ps(_ZW25_s, _mm_permute_ps(z7, 0xB1)));
        const __m128 z26 = _mm_sub_ps(z10, z14);
        const __m128 z27 = _mm_add_ps(z10, z14);
        const __m128 z31 = _mm_fnmadd_ps(_ZW15_s, _mm_permute_ps(z26, 0xB1), z24);
        const __m128 z32 = _mm_fmadd_ps(_ZW15_s, _mm_permute_ps(z26, 0xB1), z24);
        const __m128 z28 = _mm_sub_ps(z25, z27);
        const __m128 z42 = _mm_xor_ps(_mm_permute_ps(z31, 0xB1), _M_RE_n);
        const __m128 z29 = _mm_add_ps(z25, z27);
        const __m128 z33 = _mm_sub_ps(z20, z29);
        const __m128 z34 = _mm_add_ps(z20, z29);
        const __m128 z40 = _mm_fnmadd_ps(_ZW15_s, _mm_permute_ps(z28, 0xB1), z19);
        const __m128 z41 = _mm_fmadd_ps(_ZW15_s, _mm_permute_ps(z28, 0xB1), z19);
        const __m128 z36 = _mm_fmadd_ps(_ZW15_s, _mm_permute_ps(z32, 0xB1), z32);
        const __m128 z37 = _mm_fnmadd_ps(_mm_set1_ps(0.707106769f), z36, z23);
        const __m128 z38 = _mm_fmadd_ps(_mm_set1_ps(0.707106769f), z36, z23);
        const __m128 z43 = _mm_sub_ps(z42, z31);
        const __m128 z44 = _mm_fnmadd_ps(_mm_set1_ps(0.707106769f), z43, z22);
        const __m128 z45 = _mm_fmadd_ps(_mm_set1_ps(0.707106769f), z43, z22);
        _mm_storeu_ps(&zout[2*((size_t)2*OLs + k)], z34);
        _mm_storeu_ps(&zout[2*((size_t)6*OLs + k)], z38);
        _mm_storeu_ps(&zout[2*((size_t)10*OLs + k)], z41);
        _mm_storeu_ps(&zout[2*((size_t)14*OLs + k)], z45);
        _mm_storeu_ps(&zout[2*((size_t)18*OLs + k)], z33);
        _mm_storeu_ps(&zout[2*((size_t)22*OLs + k)], z37);
        _mm_storeu_ps(&zout[2*((size_t)26*OLs + k)], z40);
        _mm_storeu_ps(&zout[2*((size_t)30*OLs + k)], z44);
        }
        { /* PASS 2.3: S[i*4+3] -> X[3 + 4*k2] */
        const __m128 z0 = _mm_loadu_ps(&S[24]);
        const __m128 z1 = _mm_loadu_ps(&S[56]);
        const __m128 z2 = _mm_loadu_ps(&S[88]);
        const __m128 z3 = _mm_loadu_ps(&S[120]);
        const __m128 z4 = _mm_loadu_ps(&S[152]);
        const __m128 z5 = _mm_loadu_ps(&S[184]);
        const __m128 z6 = _mm_loadu_ps(&S[216]);
        const __m128 z7 = _mm_loadu_ps(&S[248]);
        const __m128 z8 = _mm_fmadd_ps(_ZW18_c, z1, _mm_mul_ps(_ZW18_s, _mm_permute_ps(z1, 0xB1)));
        const __m128 z9 = _mm_fmadd_ps(_ZW21_c, z2, _mm_mul_ps(_ZW21_s, _mm_permute_ps(z2, 0xB1)));
        const __m128 z10 = _mm_fmadd_ps(_ZW26_c, z3, _mm_mul_ps(_ZW26_s, _mm_permute_ps(z3, 0xB1)));
        const __m128 z11 = _mm_fmadd_ps(_ZW24_c, z4, _mm_mul_ps(_ZW24_s, _mm_permute_ps(z4, 0xB1)));
        const __m128 z15 = _mm_sub_ps(z0, z11);
        const __m128 z16 = _mm_add_ps(z0, z11);
        const __m128 z12 = _mm_fmadd_ps(_ZW27_c, z5, _mm_mul_ps(_ZW27_s, _mm_permute_ps(z5, 0xB1)));
        const __m128 z24 = _mm_sub_ps(z8, z12);
        const __m128 z25 = _mm_add_ps(z8, z12);
        const __m128 z13 = _mm_fmadd_ps(_ZW28_c, z6, _mm_mul_ps(_ZW28_s, _mm_permute_ps(z6, 0xB1)));
        const __m128 z17 = _mm_sub_ps(z9, z13);
        const __m128 z18 = _mm_add_ps(z9, z13);
        const __m128 z19 = _mm_sub_ps(z16, z18);
        const __m128 z20 = _mm_add_ps(z16, z18);
        const __m128 z22 = _mm_fnmadd_ps(_ZW15_s, _mm_permute_ps(z17, 0xB1), z15);
        const __m128 z23 = _mm_fmadd_ps(_ZW15_s, _mm_permute_ps(z17, 0xB1), z15);
        const __m128 z14 = _mm_fmadd_ps(_ZW29_c, z7, _mm_mul_ps(_ZW29_s, _mm_permute_ps(z7, 0xB1)));
        const __m128 z26 = _mm_sub_ps(z10, z14);
        const __m128 z27 = _mm_add_ps(z10, z14);
        const __m128 z31 = _mm_fnmadd_ps(_ZW15_s, _mm_permute_ps(z26, 0xB1), z24);
        const __m128 z32 = _mm_fmadd_ps(_ZW15_s, _mm_permute_ps(z26, 0xB1), z24);
        const __m128 z28 = _mm_sub_ps(z25, z27);
        const __m128 z42 = _mm_xor_ps(_mm_permute_ps(z31, 0xB1), _M_RE_n);
        const __m128 z29 = _mm_add_ps(z25, z27);
        const __m128 z33 = _mm_sub_ps(z20, z29);
        const __m128 z34 = _mm_add_ps(z20, z29);
        const __m128 z40 = _mm_fnmadd_ps(_ZW15_s, _mm_permute_ps(z28, 0xB1), z19);
        const __m128 z41 = _mm_fmadd_ps(_ZW15_s, _mm_permute_ps(z28, 0xB1), z19);
        const __m128 z36 = _mm_fmadd_ps(_ZW15_s, _mm_permute_ps(z32, 0xB1), z32);
        const __m128 z37 = _mm_fnmadd_ps(_mm_set1_ps(0.707106769f), z36, z23);
        const __m128 z38 = _mm_fmadd_ps(_mm_set1_ps(0.707106769f), z36, z23);
        const __m128 z43 = _mm_sub_ps(z42, z31);
        const __m128 z44 = _mm_fnmadd_ps(_mm_set1_ps(0.707106769f), z43, z22);
        const __m128 z45 = _mm_fmadd_ps(_mm_set1_ps(0.707106769f), z43, z22);
        _mm_storeu_ps(&zout[2*((size_t)3*OLs + k)], z34);
        _mm_storeu_ps(&zout[2*((size_t)7*OLs + k)], z38);
        _mm_storeu_ps(&zout[2*((size_t)11*OLs + k)], z41);
        _mm_storeu_ps(&zout[2*((size_t)15*OLs + k)], z45);
        _mm_storeu_ps(&zout[2*((size_t)19*OLs + k)], z33);
        _mm_storeu_ps(&zout[2*((size_t)23*OLs + k)], z37);
        _mm_storeu_ps(&zout[2*((size_t)27*OLs + k)], z40);
        _mm_storeu_ps(&zout[2*((size_t)31*OLs + k)], z44);
        }
        k += 2;
    }
    if (k < count) {  /* FP32 tail: one 64-bit pass, the last complex (the blocked passes) */
        { /* PASS 1.0: legs {a*8+0} -> S[0..3] */
        const __m128 z0 = _mm_castsi128_ps(_mm_loadu_si64(&zin[2*((size_t)0*Ls + k)]));
        const __m128 z1 = _mm_castsi128_ps(_mm_loadu_si64(&zin[2*((size_t)8*Ls + k)]));
        const __m128 z2 = _mm_castsi128_ps(_mm_loadu_si64(&zin[2*((size_t)16*Ls + k)]));
        const __m128 z3 = _mm_castsi128_ps(_mm_loadu_si64(&zin[2*((size_t)24*Ls + k)]));
        const __m128 z4 = _mm_sub_ps(z0, z2);
        const __m128 z5 = _mm_add_ps(z0, z2);
        const __m128 z6 = _mm_sub_ps(z1, z3);
        const __m128 z7 = _mm_add_ps(z1, z3);
        const __m128 z8 = _mm_sub_ps(z5, z7);
        const __m128 z9 = _mm_add_ps(z5, z7);
        const __m128 z11 = _mm_fnmadd_ps(_ZW30_s, _mm_permute_ps(z6, 0xB1), z4);
        const __m128 z12 = _mm_fmadd_ps(_ZW30_s, _mm_permute_ps(z6, 0xB1), z4);
        _mm_storel_pi((__m64 *)&S[0], z9);
        _mm_storel_pi((__m64 *)&S[8], z12);
        _mm_storel_pi((__m64 *)&S[16], z8);
        _mm_storel_pi((__m64 *)&S[24], z11);
        }
        { /* PASS 1.1: legs {a*8+1} -> S[4..7] */
        const __m128 z0 = _mm_castsi128_ps(_mm_loadu_si64(&zin[2*((size_t)1*Ls + k)]));
        const __m128 z1 = _mm_castsi128_ps(_mm_loadu_si64(&zin[2*((size_t)9*Ls + k)]));
        const __m128 z2 = _mm_castsi128_ps(_mm_loadu_si64(&zin[2*((size_t)17*Ls + k)]));
        const __m128 z3 = _mm_castsi128_ps(_mm_loadu_si64(&zin[2*((size_t)25*Ls + k)]));
        const __m128 z4 = _mm_sub_ps(z0, z2);
        const __m128 z5 = _mm_add_ps(z0, z2);
        const __m128 z6 = _mm_sub_ps(z1, z3);
        const __m128 z7 = _mm_add_ps(z1, z3);
        const __m128 z8 = _mm_sub_ps(z5, z7);
        const __m128 z9 = _mm_add_ps(z5, z7);
        const __m128 z11 = _mm_fnmadd_ps(_ZW30_s, _mm_permute_ps(z6, 0xB1), z4);
        const __m128 z12 = _mm_fmadd_ps(_ZW30_s, _mm_permute_ps(z6, 0xB1), z4);
        _mm_storel_pi((__m64 *)&S[32], z9);
        _mm_storel_pi((__m64 *)&S[40], z12);
        _mm_storel_pi((__m64 *)&S[48], z8);
        _mm_storel_pi((__m64 *)&S[56], z11);
        }
        { /* PASS 1.2: legs {a*8+2} -> S[8..11] */
        const __m128 z0 = _mm_castsi128_ps(_mm_loadu_si64(&zin[2*((size_t)2*Ls + k)]));
        const __m128 z1 = _mm_castsi128_ps(_mm_loadu_si64(&zin[2*((size_t)10*Ls + k)]));
        const __m128 z2 = _mm_castsi128_ps(_mm_loadu_si64(&zin[2*((size_t)18*Ls + k)]));
        const __m128 z3 = _mm_castsi128_ps(_mm_loadu_si64(&zin[2*((size_t)26*Ls + k)]));
        const __m128 z4 = _mm_sub_ps(z0, z2);
        const __m128 z5 = _mm_add_ps(z0, z2);
        const __m128 z6 = _mm_sub_ps(z1, z3);
        const __m128 z7 = _mm_add_ps(z1, z3);
        const __m128 z8 = _mm_sub_ps(z5, z7);
        const __m128 z9 = _mm_add_ps(z5, z7);
        const __m128 z11 = _mm_fnmadd_ps(_ZW30_s, _mm_permute_ps(z6, 0xB1), z4);
        const __m128 z12 = _mm_fmadd_ps(_ZW30_s, _mm_permute_ps(z6, 0xB1), z4);
        _mm_storel_pi((__m64 *)&S[64], z9);
        _mm_storel_pi((__m64 *)&S[72], z12);
        _mm_storel_pi((__m64 *)&S[80], z8);
        _mm_storel_pi((__m64 *)&S[88], z11);
        }
        { /* PASS 1.3: legs {a*8+3} -> S[12..15] */
        const __m128 z0 = _mm_castsi128_ps(_mm_loadu_si64(&zin[2*((size_t)3*Ls + k)]));
        const __m128 z1 = _mm_castsi128_ps(_mm_loadu_si64(&zin[2*((size_t)11*Ls + k)]));
        const __m128 z2 = _mm_castsi128_ps(_mm_loadu_si64(&zin[2*((size_t)19*Ls + k)]));
        const __m128 z3 = _mm_castsi128_ps(_mm_loadu_si64(&zin[2*((size_t)27*Ls + k)]));
        const __m128 z4 = _mm_sub_ps(z0, z2);
        const __m128 z5 = _mm_add_ps(z0, z2);
        const __m128 z6 = _mm_sub_ps(z1, z3);
        const __m128 z7 = _mm_add_ps(z1, z3);
        const __m128 z8 = _mm_sub_ps(z5, z7);
        const __m128 z9 = _mm_add_ps(z5, z7);
        const __m128 z11 = _mm_fnmadd_ps(_ZW30_s, _mm_permute_ps(z6, 0xB1), z4);
        const __m128 z12 = _mm_fmadd_ps(_ZW30_s, _mm_permute_ps(z6, 0xB1), z4);
        _mm_storel_pi((__m64 *)&S[96], z9);
        _mm_storel_pi((__m64 *)&S[104], z12);
        _mm_storel_pi((__m64 *)&S[112], z8);
        _mm_storel_pi((__m64 *)&S[120], z11);
        }
        { /* PASS 1.4: legs {a*8+4} -> S[16..19] */
        const __m128 z0 = _mm_castsi128_ps(_mm_loadu_si64(&zin[2*((size_t)4*Ls + k)]));
        const __m128 z1 = _mm_castsi128_ps(_mm_loadu_si64(&zin[2*((size_t)12*Ls + k)]));
        const __m128 z2 = _mm_castsi128_ps(_mm_loadu_si64(&zin[2*((size_t)20*Ls + k)]));
        const __m128 z3 = _mm_castsi128_ps(_mm_loadu_si64(&zin[2*((size_t)28*Ls + k)]));
        const __m128 z4 = _mm_sub_ps(z0, z2);
        const __m128 z5 = _mm_add_ps(z0, z2);
        const __m128 z6 = _mm_sub_ps(z1, z3);
        const __m128 z7 = _mm_add_ps(z1, z3);
        const __m128 z8 = _mm_sub_ps(z5, z7);
        const __m128 z9 = _mm_add_ps(z5, z7);
        const __m128 z11 = _mm_fnmadd_ps(_ZW30_s, _mm_permute_ps(z6, 0xB1), z4);
        const __m128 z12 = _mm_fmadd_ps(_ZW30_s, _mm_permute_ps(z6, 0xB1), z4);
        _mm_storel_pi((__m64 *)&S[128], z9);
        _mm_storel_pi((__m64 *)&S[136], z12);
        _mm_storel_pi((__m64 *)&S[144], z8);
        _mm_storel_pi((__m64 *)&S[152], z11);
        }
        { /* PASS 1.5: legs {a*8+5} -> S[20..23] */
        const __m128 z0 = _mm_castsi128_ps(_mm_loadu_si64(&zin[2*((size_t)5*Ls + k)]));
        const __m128 z1 = _mm_castsi128_ps(_mm_loadu_si64(&zin[2*((size_t)13*Ls + k)]));
        const __m128 z2 = _mm_castsi128_ps(_mm_loadu_si64(&zin[2*((size_t)21*Ls + k)]));
        const __m128 z3 = _mm_castsi128_ps(_mm_loadu_si64(&zin[2*((size_t)29*Ls + k)]));
        const __m128 z4 = _mm_sub_ps(z0, z2);
        const __m128 z5 = _mm_add_ps(z0, z2);
        const __m128 z6 = _mm_sub_ps(z1, z3);
        const __m128 z7 = _mm_add_ps(z1, z3);
        const __m128 z8 = _mm_sub_ps(z5, z7);
        const __m128 z9 = _mm_add_ps(z5, z7);
        const __m128 z11 = _mm_fnmadd_ps(_ZW30_s, _mm_permute_ps(z6, 0xB1), z4);
        const __m128 z12 = _mm_fmadd_ps(_ZW30_s, _mm_permute_ps(z6, 0xB1), z4);
        _mm_storel_pi((__m64 *)&S[160], z9);
        _mm_storel_pi((__m64 *)&S[168], z12);
        _mm_storel_pi((__m64 *)&S[176], z8);
        _mm_storel_pi((__m64 *)&S[184], z11);
        }
        { /* PASS 1.6: legs {a*8+6} -> S[24..27] */
        const __m128 z0 = _mm_castsi128_ps(_mm_loadu_si64(&zin[2*((size_t)6*Ls + k)]));
        const __m128 z1 = _mm_castsi128_ps(_mm_loadu_si64(&zin[2*((size_t)14*Ls + k)]));
        const __m128 z2 = _mm_castsi128_ps(_mm_loadu_si64(&zin[2*((size_t)22*Ls + k)]));
        const __m128 z3 = _mm_castsi128_ps(_mm_loadu_si64(&zin[2*((size_t)30*Ls + k)]));
        const __m128 z4 = _mm_sub_ps(z0, z2);
        const __m128 z5 = _mm_add_ps(z0, z2);
        const __m128 z6 = _mm_sub_ps(z1, z3);
        const __m128 z7 = _mm_add_ps(z1, z3);
        const __m128 z8 = _mm_sub_ps(z5, z7);
        const __m128 z9 = _mm_add_ps(z5, z7);
        const __m128 z11 = _mm_fnmadd_ps(_ZW30_s, _mm_permute_ps(z6, 0xB1), z4);
        const __m128 z12 = _mm_fmadd_ps(_ZW30_s, _mm_permute_ps(z6, 0xB1), z4);
        _mm_storel_pi((__m64 *)&S[192], z9);
        _mm_storel_pi((__m64 *)&S[200], z12);
        _mm_storel_pi((__m64 *)&S[208], z8);
        _mm_storel_pi((__m64 *)&S[216], z11);
        }
        { /* PASS 1.7: legs {a*8+7} -> S[28..31] */
        const __m128 z0 = _mm_castsi128_ps(_mm_loadu_si64(&zin[2*((size_t)7*Ls + k)]));
        const __m128 z1 = _mm_castsi128_ps(_mm_loadu_si64(&zin[2*((size_t)15*Ls + k)]));
        const __m128 z2 = _mm_castsi128_ps(_mm_loadu_si64(&zin[2*((size_t)23*Ls + k)]));
        const __m128 z3 = _mm_castsi128_ps(_mm_loadu_si64(&zin[2*((size_t)31*Ls + k)]));
        const __m128 z4 = _mm_sub_ps(z0, z2);
        const __m128 z5 = _mm_add_ps(z0, z2);
        const __m128 z6 = _mm_sub_ps(z1, z3);
        const __m128 z7 = _mm_add_ps(z1, z3);
        const __m128 z8 = _mm_sub_ps(z5, z7);
        const __m128 z9 = _mm_add_ps(z5, z7);
        const __m128 z11 = _mm_fnmadd_ps(_ZW30_s, _mm_permute_ps(z6, 0xB1), z4);
        const __m128 z12 = _mm_fmadd_ps(_ZW30_s, _mm_permute_ps(z6, 0xB1), z4);
        _mm_storel_pi((__m64 *)&S[224], z9);
        _mm_storel_pi((__m64 *)&S[232], z12);
        _mm_storel_pi((__m64 *)&S[240], z8);
        _mm_storel_pi((__m64 *)&S[248], z11);
        }
        { /* PASS 2.0: S[i*4+0] -> X[0 + 4*k2] */
        const __m128 z0 = _mm_castsi128_ps(_mm_loadu_si64(&S[0]));
        const __m128 z1 = _mm_castsi128_ps(_mm_loadu_si64(&S[32]));
        const __m128 z2 = _mm_castsi128_ps(_mm_loadu_si64(&S[64]));
        const __m128 z3 = _mm_castsi128_ps(_mm_loadu_si64(&S[96]));
        const __m128 z4 = _mm_castsi128_ps(_mm_loadu_si64(&S[128]));
        const __m128 z5 = _mm_castsi128_ps(_mm_loadu_si64(&S[160]));
        const __m128 z6 = _mm_castsi128_ps(_mm_loadu_si64(&S[192]));
        const __m128 z7 = _mm_castsi128_ps(_mm_loadu_si64(&S[224]));
        const __m128 z8 = _mm_sub_ps(z0, z4);
        const __m128 z9 = _mm_add_ps(z0, z4);
        const __m128 z17 = _mm_sub_ps(z1, z5);
        const __m128 z18 = _mm_add_ps(z1, z5);
        const __m128 z10 = _mm_sub_ps(z2, z6);
        const __m128 z11 = _mm_add_ps(z2, z6);
        const __m128 z12 = _mm_sub_ps(z9, z11);
        const __m128 z13 = _mm_add_ps(z9, z11);
        const __m128 z15 = _mm_fnmadd_ps(_ZW30_s, _mm_permute_ps(z10, 0xB1), z8);
        const __m128 z16 = _mm_fmadd_ps(_ZW30_s, _mm_permute_ps(z10, 0xB1), z8);
        const __m128 z19 = _mm_sub_ps(z3, z7);
        const __m128 z20 = _mm_add_ps(z3, z7);
        const __m128 z24 = _mm_fnmadd_ps(_ZW30_s, _mm_permute_ps(z19, 0xB1), z17);
        const __m128 z25 = _mm_fmadd_ps(_ZW30_s, _mm_permute_ps(z19, 0xB1), z17);
        const __m128 z21 = _mm_sub_ps(z18, z20);
        const __m128 z35 = _mm_xor_ps(_mm_permute_ps(z24, 0xB1), _M_RE_n);
        const __m128 z22 = _mm_add_ps(z18, z20);
        const __m128 z26 = _mm_sub_ps(z13, z22);
        const __m128 z27 = _mm_add_ps(z13, z22);
        const __m128 z33 = _mm_fnmadd_ps(_ZW30_s, _mm_permute_ps(z21, 0xB1), z12);
        const __m128 z34 = _mm_fmadd_ps(_ZW30_s, _mm_permute_ps(z21, 0xB1), z12);
        const __m128 z29 = _mm_fmadd_ps(_ZW30_s, _mm_permute_ps(z25, 0xB1), z25);
        const __m128 z30 = _mm_fnmadd_ps(_mm_set1_ps(0.707106769f), z29, z16);
        const __m128 z31 = _mm_fmadd_ps(_mm_set1_ps(0.707106769f), z29, z16);
        const __m128 z36 = _mm_sub_ps(z35, z24);
        const __m128 z37 = _mm_fnmadd_ps(_mm_set1_ps(0.707106769f), z36, z15);
        const __m128 z38 = _mm_fmadd_ps(_mm_set1_ps(0.707106769f), z36, z15);
        _mm_storel_pi((__m64 *)&zout[2*((size_t)0*OLs + k)], z27);
        _mm_storel_pi((__m64 *)&zout[2*((size_t)4*OLs + k)], z31);
        _mm_storel_pi((__m64 *)&zout[2*((size_t)8*OLs + k)], z34);
        _mm_storel_pi((__m64 *)&zout[2*((size_t)12*OLs + k)], z38);
        _mm_storel_pi((__m64 *)&zout[2*((size_t)16*OLs + k)], z26);
        _mm_storel_pi((__m64 *)&zout[2*((size_t)20*OLs + k)], z30);
        _mm_storel_pi((__m64 *)&zout[2*((size_t)24*OLs + k)], z33);
        _mm_storel_pi((__m64 *)&zout[2*((size_t)28*OLs + k)], z37);
        }
        { /* PASS 2.1: S[i*4+1] -> X[1 + 4*k2] */
        const __m128 z0 = _mm_castsi128_ps(_mm_loadu_si64(&S[8]));
        const __m128 z1 = _mm_castsi128_ps(_mm_loadu_si64(&S[40]));
        const __m128 z2 = _mm_castsi128_ps(_mm_loadu_si64(&S[72]));
        const __m128 z3 = _mm_castsi128_ps(_mm_loadu_si64(&S[104]));
        const __m128 z4 = _mm_castsi128_ps(_mm_loadu_si64(&S[136]));
        const __m128 z5 = _mm_castsi128_ps(_mm_loadu_si64(&S[168]));
        const __m128 z6 = _mm_castsi128_ps(_mm_loadu_si64(&S[200]));
        const __m128 z7 = _mm_castsi128_ps(_mm_loadu_si64(&S[232]));
        const __m128 z8 = _mm_fmadd_ps(_ZW31_c, z1, _mm_mul_ps(_ZW31_s, _mm_permute_ps(z1, 0xB1)));
        const __m128 z9 = _mm_fmadd_ps(_ZW32_c, z2, _mm_mul_ps(_ZW32_s, _mm_permute_ps(z2, 0xB1)));
        const __m128 z10 = _mm_fmadd_ps(_ZW33_c, z3, _mm_mul_ps(_ZW33_s, _mm_permute_ps(z3, 0xB1)));
        const __m128 z11 = _mm_fmadd_ps(_ZW34_c, z4, _mm_mul_ps(_ZW34_s, _mm_permute_ps(z4, 0xB1)));
        const __m128 z15 = _mm_sub_ps(z0, z11);
        const __m128 z16 = _mm_add_ps(z0, z11);
        const __m128 z12 = _mm_fmadd_ps(_ZW35_c, z5, _mm_mul_ps(_ZW35_s, _mm_permute_ps(z5, 0xB1)));
        const __m128 z24 = _mm_sub_ps(z8, z12);
        const __m128 z25 = _mm_add_ps(z8, z12);
        const __m128 z13 = _mm_fmadd_ps(_ZW36_c, z6, _mm_mul_ps(_ZW36_s, _mm_permute_ps(z6, 0xB1)));
        const __m128 z17 = _mm_sub_ps(z9, z13);
        const __m128 z18 = _mm_add_ps(z9, z13);
        const __m128 z19 = _mm_sub_ps(z16, z18);
        const __m128 z20 = _mm_add_ps(z16, z18);
        const __m128 z22 = _mm_fnmadd_ps(_ZW30_s, _mm_permute_ps(z17, 0xB1), z15);
        const __m128 z23 = _mm_fmadd_ps(_ZW30_s, _mm_permute_ps(z17, 0xB1), z15);
        const __m128 z14 = _mm_fmadd_ps(_ZW37_c, z7, _mm_mul_ps(_ZW37_s, _mm_permute_ps(z7, 0xB1)));
        const __m128 z26 = _mm_sub_ps(z10, z14);
        const __m128 z27 = _mm_add_ps(z10, z14);
        const __m128 z31 = _mm_fnmadd_ps(_ZW30_s, _mm_permute_ps(z26, 0xB1), z24);
        const __m128 z32 = _mm_fmadd_ps(_ZW30_s, _mm_permute_ps(z26, 0xB1), z24);
        const __m128 z28 = _mm_sub_ps(z25, z27);
        const __m128 z42 = _mm_xor_ps(_mm_permute_ps(z31, 0xB1), _M_RE_n);
        const __m128 z29 = _mm_add_ps(z25, z27);
        const __m128 z33 = _mm_sub_ps(z20, z29);
        const __m128 z34 = _mm_add_ps(z20, z29);
        const __m128 z40 = _mm_fnmadd_ps(_ZW30_s, _mm_permute_ps(z28, 0xB1), z19);
        const __m128 z41 = _mm_fmadd_ps(_ZW30_s, _mm_permute_ps(z28, 0xB1), z19);
        const __m128 z36 = _mm_fmadd_ps(_ZW30_s, _mm_permute_ps(z32, 0xB1), z32);
        const __m128 z37 = _mm_fnmadd_ps(_mm_set1_ps(0.707106769f), z36, z23);
        const __m128 z38 = _mm_fmadd_ps(_mm_set1_ps(0.707106769f), z36, z23);
        const __m128 z43 = _mm_sub_ps(z42, z31);
        const __m128 z44 = _mm_fnmadd_ps(_mm_set1_ps(0.707106769f), z43, z22);
        const __m128 z45 = _mm_fmadd_ps(_mm_set1_ps(0.707106769f), z43, z22);
        _mm_storel_pi((__m64 *)&zout[2*((size_t)1*OLs + k)], z34);
        _mm_storel_pi((__m64 *)&zout[2*((size_t)5*OLs + k)], z38);
        _mm_storel_pi((__m64 *)&zout[2*((size_t)9*OLs + k)], z41);
        _mm_storel_pi((__m64 *)&zout[2*((size_t)13*OLs + k)], z45);
        _mm_storel_pi((__m64 *)&zout[2*((size_t)17*OLs + k)], z33);
        _mm_storel_pi((__m64 *)&zout[2*((size_t)21*OLs + k)], z37);
        _mm_storel_pi((__m64 *)&zout[2*((size_t)25*OLs + k)], z40);
        _mm_storel_pi((__m64 *)&zout[2*((size_t)29*OLs + k)], z44);
        }
        { /* PASS 2.2: S[i*4+2] -> X[2 + 4*k2] */
        const __m128 z0 = _mm_castsi128_ps(_mm_loadu_si64(&S[16]));
        const __m128 z1 = _mm_castsi128_ps(_mm_loadu_si64(&S[48]));
        const __m128 z2 = _mm_castsi128_ps(_mm_loadu_si64(&S[80]));
        const __m128 z3 = _mm_castsi128_ps(_mm_loadu_si64(&S[112]));
        const __m128 z4 = _mm_castsi128_ps(_mm_loadu_si64(&S[144]));
        const __m128 z5 = _mm_castsi128_ps(_mm_loadu_si64(&S[176]));
        const __m128 z6 = _mm_castsi128_ps(_mm_loadu_si64(&S[208]));
        const __m128 z7 = _mm_castsi128_ps(_mm_loadu_si64(&S[240]));
        const __m128 z8 = _mm_fmadd_ps(_ZW32_c, z1, _mm_mul_ps(_ZW32_s, _mm_permute_ps(z1, 0xB1)));
        const __m128 z9 = _mm_fmadd_ps(_ZW34_c, z2, _mm_mul_ps(_ZW34_s, _mm_permute_ps(z2, 0xB1)));
        const __m128 z10 = _mm_fmadd_ps(_ZW36_c, z3, _mm_mul_ps(_ZW36_s, _mm_permute_ps(z3, 0xB1)));
        const __m128 z15 = _mm_fnmadd_ps(_ZW30_s, _mm_permute_ps(z4, 0xB1), z0);
        const __m128 z16 = _mm_fmadd_ps(_ZW30_s, _mm_permute_ps(z4, 0xB1), z0);
        const __m128 z12 = _mm_fmadd_ps(_ZW38_c, z5, _mm_mul_ps(_ZW38_s, _mm_permute_ps(z5, 0xB1)));
        const __m128 z24 = _mm_sub_ps(z8, z12);
        const __m128 z25 = _mm_add_ps(z8, z12);
        const __m128 z13 = _mm_fmadd_ps(_ZW39_c, z6, _mm_mul_ps(_ZW39_s, _mm_permute_ps(z6, 0xB1)));
        const __m128 z17 = _mm_sub_ps(z9, z13);
        const __m128 z18 = _mm_add_ps(z9, z13);
        const __m128 z19 = _mm_sub_ps(z16, z18);
        const __m128 z20 = _mm_add_ps(z16, z18);
        const __m128 z22 = _mm_fnmadd_ps(_ZW30_s, _mm_permute_ps(z17, 0xB1), z15);
        const __m128 z23 = _mm_fmadd_ps(_ZW30_s, _mm_permute_ps(z17, 0xB1), z15);
        const __m128 z14 = _mm_fmadd_ps(_ZW40_c, z7, _mm_mul_ps(_ZW40_s, _mm_permute_ps(z7, 0xB1)));
        const __m128 z26 = _mm_sub_ps(z10, z14);
        const __m128 z27 = _mm_add_ps(z10, z14);
        const __m128 z31 = _mm_fnmadd_ps(_ZW30_s, _mm_permute_ps(z26, 0xB1), z24);
        const __m128 z32 = _mm_fmadd_ps(_ZW30_s, _mm_permute_ps(z26, 0xB1), z24);
        const __m128 z28 = _mm_sub_ps(z25, z27);
        const __m128 z42 = _mm_xor_ps(_mm_permute_ps(z31, 0xB1), _M_RE_n);
        const __m128 z29 = _mm_add_ps(z25, z27);
        const __m128 z33 = _mm_sub_ps(z20, z29);
        const __m128 z34 = _mm_add_ps(z20, z29);
        const __m128 z40 = _mm_fnmadd_ps(_ZW30_s, _mm_permute_ps(z28, 0xB1), z19);
        const __m128 z41 = _mm_fmadd_ps(_ZW30_s, _mm_permute_ps(z28, 0xB1), z19);
        const __m128 z36 = _mm_fmadd_ps(_ZW30_s, _mm_permute_ps(z32, 0xB1), z32);
        const __m128 z37 = _mm_fnmadd_ps(_mm_set1_ps(0.707106769f), z36, z23);
        const __m128 z38 = _mm_fmadd_ps(_mm_set1_ps(0.707106769f), z36, z23);
        const __m128 z43 = _mm_sub_ps(z42, z31);
        const __m128 z44 = _mm_fnmadd_ps(_mm_set1_ps(0.707106769f), z43, z22);
        const __m128 z45 = _mm_fmadd_ps(_mm_set1_ps(0.707106769f), z43, z22);
        _mm_storel_pi((__m64 *)&zout[2*((size_t)2*OLs + k)], z34);
        _mm_storel_pi((__m64 *)&zout[2*((size_t)6*OLs + k)], z38);
        _mm_storel_pi((__m64 *)&zout[2*((size_t)10*OLs + k)], z41);
        _mm_storel_pi((__m64 *)&zout[2*((size_t)14*OLs + k)], z45);
        _mm_storel_pi((__m64 *)&zout[2*((size_t)18*OLs + k)], z33);
        _mm_storel_pi((__m64 *)&zout[2*((size_t)22*OLs + k)], z37);
        _mm_storel_pi((__m64 *)&zout[2*((size_t)26*OLs + k)], z40);
        _mm_storel_pi((__m64 *)&zout[2*((size_t)30*OLs + k)], z44);
        }
        { /* PASS 2.3: S[i*4+3] -> X[3 + 4*k2] */
        const __m128 z0 = _mm_castsi128_ps(_mm_loadu_si64(&S[24]));
        const __m128 z1 = _mm_castsi128_ps(_mm_loadu_si64(&S[56]));
        const __m128 z2 = _mm_castsi128_ps(_mm_loadu_si64(&S[88]));
        const __m128 z3 = _mm_castsi128_ps(_mm_loadu_si64(&S[120]));
        const __m128 z4 = _mm_castsi128_ps(_mm_loadu_si64(&S[152]));
        const __m128 z5 = _mm_castsi128_ps(_mm_loadu_si64(&S[184]));
        const __m128 z6 = _mm_castsi128_ps(_mm_loadu_si64(&S[216]));
        const __m128 z7 = _mm_castsi128_ps(_mm_loadu_si64(&S[248]));
        const __m128 z8 = _mm_fmadd_ps(_ZW33_c, z1, _mm_mul_ps(_ZW33_s, _mm_permute_ps(z1, 0xB1)));
        const __m128 z9 = _mm_fmadd_ps(_ZW36_c, z2, _mm_mul_ps(_ZW36_s, _mm_permute_ps(z2, 0xB1)));
        const __m128 z10 = _mm_fmadd_ps(_ZW41_c, z3, _mm_mul_ps(_ZW41_s, _mm_permute_ps(z3, 0xB1)));
        const __m128 z11 = _mm_fmadd_ps(_ZW39_c, z4, _mm_mul_ps(_ZW39_s, _mm_permute_ps(z4, 0xB1)));
        const __m128 z15 = _mm_sub_ps(z0, z11);
        const __m128 z16 = _mm_add_ps(z0, z11);
        const __m128 z12 = _mm_fmadd_ps(_ZW42_c, z5, _mm_mul_ps(_ZW42_s, _mm_permute_ps(z5, 0xB1)));
        const __m128 z24 = _mm_sub_ps(z8, z12);
        const __m128 z25 = _mm_add_ps(z8, z12);
        const __m128 z13 = _mm_fmadd_ps(_ZW43_c, z6, _mm_mul_ps(_ZW43_s, _mm_permute_ps(z6, 0xB1)));
        const __m128 z17 = _mm_sub_ps(z9, z13);
        const __m128 z18 = _mm_add_ps(z9, z13);
        const __m128 z19 = _mm_sub_ps(z16, z18);
        const __m128 z20 = _mm_add_ps(z16, z18);
        const __m128 z22 = _mm_fnmadd_ps(_ZW30_s, _mm_permute_ps(z17, 0xB1), z15);
        const __m128 z23 = _mm_fmadd_ps(_ZW30_s, _mm_permute_ps(z17, 0xB1), z15);
        const __m128 z14 = _mm_fmadd_ps(_ZW44_c, z7, _mm_mul_ps(_ZW44_s, _mm_permute_ps(z7, 0xB1)));
        const __m128 z26 = _mm_sub_ps(z10, z14);
        const __m128 z27 = _mm_add_ps(z10, z14);
        const __m128 z31 = _mm_fnmadd_ps(_ZW30_s, _mm_permute_ps(z26, 0xB1), z24);
        const __m128 z32 = _mm_fmadd_ps(_ZW30_s, _mm_permute_ps(z26, 0xB1), z24);
        const __m128 z28 = _mm_sub_ps(z25, z27);
        const __m128 z42 = _mm_xor_ps(_mm_permute_ps(z31, 0xB1), _M_RE_n);
        const __m128 z29 = _mm_add_ps(z25, z27);
        const __m128 z33 = _mm_sub_ps(z20, z29);
        const __m128 z34 = _mm_add_ps(z20, z29);
        const __m128 z40 = _mm_fnmadd_ps(_ZW30_s, _mm_permute_ps(z28, 0xB1), z19);
        const __m128 z41 = _mm_fmadd_ps(_ZW30_s, _mm_permute_ps(z28, 0xB1), z19);
        const __m128 z36 = _mm_fmadd_ps(_ZW30_s, _mm_permute_ps(z32, 0xB1), z32);
        const __m128 z37 = _mm_fnmadd_ps(_mm_set1_ps(0.707106769f), z36, z23);
        const __m128 z38 = _mm_fmadd_ps(_mm_set1_ps(0.707106769f), z36, z23);
        const __m128 z43 = _mm_sub_ps(z42, z31);
        const __m128 z44 = _mm_fnmadd_ps(_mm_set1_ps(0.707106769f), z43, z22);
        const __m128 z45 = _mm_fmadd_ps(_mm_set1_ps(0.707106769f), z43, z22);
        _mm_storel_pi((__m64 *)&zout[2*((size_t)3*OLs + k)], z34);
        _mm_storel_pi((__m64 *)&zout[2*((size_t)7*OLs + k)], z38);
        _mm_storel_pi((__m64 *)&zout[2*((size_t)11*OLs + k)], z41);
        _mm_storel_pi((__m64 *)&zout[2*((size_t)15*OLs + k)], z45);
        _mm_storel_pi((__m64 *)&zout[2*((size_t)19*OLs + k)], z33);
        _mm_storel_pi((__m64 *)&zout[2*((size_t)23*OLs + k)], z37);
        _mm_storel_pi((__m64 *)&zout[2*((size_t)27*OLs + k)], z40);
        _mm_storel_pi((__m64 *)&zout[2*((size_t)31*OLs + k)], z44);
        }
    }
}
