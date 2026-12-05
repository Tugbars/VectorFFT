/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix16_z_n1tb44_fwd_avx512_f32 - a 16-point forward DFT on interleaved complex data, stored
 * transposed.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   For each of `count` columns k: the forward DFT of the 16 values zin[2*(l*Ls + k)], l = 0..15.
 *   Output p of column k goes to zout[2*(k*OLs + p)]. The outputs of one column are adjacent, so
 *   the next pass reads whole columns and no pass transposes. No twiddle table: tw_re and tw_im
 *   are not used.
 *   Any count of at least 1. The main loop takes 8 columns for each iteration; what it leaves:
 *   one column at a time, 64 bits for each leg.
 *   Blocked, 4 x 4: the kernel takes its transform in two passes inside itself. Pass 1 runs 4
 *   transforms of 4 points, each on the legs of one residue modulo 4, and parks their results in
 *   the array S[] on its stack; pass 2 runs the 4 transforms of 4 points across them, and stores.
 *   A pass holds at most 4 values, where a body of one pass holds 16 and the compiler moves the
 *   excess to and from the stack.
 *   --cil-port 50: 44 of the 87 plain additions and subtractions of the data are written as fused
 *   multiply-adds by 1, fmadd(b, 1, a), which gives the same bits and runs on the multiplier
 *   ports.
 *
 * Figures, one iteration of the main loop: 8 columns
 *   register width         512 bits (zmm): 16 floats in a register, 32 registers
 *   arithmetic             80: 23 add/sub, 8 mul, 49 fused multiply-add, 0 sign flips
 *   shuffles               74
 *   loads / stores         32 / 32
 *   values alive at once   20 at most, in the order written
 *   stack, GCC 16.2 -O3    1 store, 1 read (whole function, widest registers, S[] included)
 *
 * Made by
 *   gen_radix.exe 16 --cil-n1t --cil-blocked --cil-split 4.4 --cil-form-tag --cil-port 50 --isa avx512_f32 --uarch sapphire_rapids_avx512 --emit-c
 */
#include <immintrin.h>
#include <stddef.h>

static const __m512 _M_IM = { 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f };  /* negate im lanes: x*(-i) */
static const __m128 _M_IM_n = { 0.0f, -0.0f, 0.0f, -0.0f };  /* 128-bit tail twin (both narrow arms) */
static const __m512 _ZW0_c = { 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f };
static const __m512 _ZW0_s = { -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f };
static const __m512 _ZW1_c = { 0.923879504f, 0.923879504f, 0.923879504f, 0.923879504f, 0.923879504f, 0.923879504f, 0.923879504f, 0.923879504f, 0.923879504f, 0.923879504f, 0.923879504f, 0.923879504f, 0.923879504f, 0.923879504f, 0.923879504f, 0.923879504f };
static const __m512 _ZW1_s = { 0.382683426f, -0.382683426f, 0.382683426f, -0.382683426f, 0.382683426f, -0.382683426f, 0.382683426f, -0.382683426f, 0.382683426f, -0.382683426f, 0.382683426f, -0.382683426f, 0.382683426f, -0.382683426f, 0.382683426f, -0.382683426f };
static const __m128 _ZW10_c = { -0.923879504f, -0.923879504f };
static const __m128 _ZW10_s = { 0.382683426f, -0.382683426f };
static const __m512 _ZW2_c = { 0.707106769f, 0.707106769f, 0.707106769f, 0.707106769f, 0.707106769f, 0.707106769f, 0.707106769f, 0.707106769f, 0.707106769f, 0.707106769f, 0.707106769f, 0.707106769f, 0.707106769f, 0.707106769f, 0.707106769f, 0.707106769f };
static const __m512 _ZW2_s = { 0.707106769f, -0.707106769f, 0.707106769f, -0.707106769f, 0.707106769f, -0.707106769f, 0.707106769f, -0.707106769f, 0.707106769f, -0.707106769f, 0.707106769f, -0.707106769f, 0.707106769f, -0.707106769f, 0.707106769f, -0.707106769f };
static const __m512 _ZW3_c = { 0.382683426f, 0.382683426f, 0.382683426f, 0.382683426f, 0.382683426f, 0.382683426f, 0.382683426f, 0.382683426f, 0.382683426f, 0.382683426f, 0.382683426f, 0.382683426f, 0.382683426f, 0.382683426f, 0.382683426f, 0.382683426f };
static const __m512 _ZW3_s = { 0.923879504f, -0.923879504f, 0.923879504f, -0.923879504f, 0.923879504f, -0.923879504f, 0.923879504f, -0.923879504f, 0.923879504f, -0.923879504f, 0.923879504f, -0.923879504f, 0.923879504f, -0.923879504f, 0.923879504f, -0.923879504f };
static const __m512 _ZW4_c = { -0.707106769f, -0.707106769f, -0.707106769f, -0.707106769f, -0.707106769f, -0.707106769f, -0.707106769f, -0.707106769f, -0.707106769f, -0.707106769f, -0.707106769f, -0.707106769f, -0.707106769f, -0.707106769f, -0.707106769f, -0.707106769f };
static const __m512 _ZW4_s = { 0.707106769f, -0.707106769f, 0.707106769f, -0.707106769f, 0.707106769f, -0.707106769f, 0.707106769f, -0.707106769f, 0.707106769f, -0.707106769f, 0.707106769f, -0.707106769f, 0.707106769f, -0.707106769f, 0.707106769f, -0.707106769f };
static const __m512 _ZW5_c = { -0.923879504f, -0.923879504f, -0.923879504f, -0.923879504f, -0.923879504f, -0.923879504f, -0.923879504f, -0.923879504f, -0.923879504f, -0.923879504f, -0.923879504f, -0.923879504f, -0.923879504f, -0.923879504f, -0.923879504f, -0.923879504f };
static const __m512 _ZW5_s = { -0.382683426f, 0.382683426f, -0.382683426f, 0.382683426f, -0.382683426f, 0.382683426f, -0.382683426f, 0.382683426f, -0.382683426f, 0.382683426f, -0.382683426f, 0.382683426f, -0.382683426f, 0.382683426f, -0.382683426f, 0.382683426f };
static const __m128 _ZW6_c = { 1.0f, 1.0f };
static const __m128 _ZW6_s = { -1.0f, 1.0f };
static const __m128 _ZW7_c = { 0.923879504f, 0.923879504f };
static const __m128 _ZW7_s = { 0.382683426f, -0.382683426f };
static const __m128 _ZW8_c = { 0.382683426f, 0.382683426f };
static const __m128 _ZW8_s = { 0.923879504f, -0.923879504f };
static const __m128 _ZW9_c = { -0.382683426f, -0.382683426f };
static const __m128 _ZW9_s = { 0.923879504f, -0.923879504f };

__attribute__((target("avx512f,avx512dq,avx512vl,fma")))
void radix16_z_n1tb44_fwd_avx512_f32(
    const float * __restrict__ zin,
    const float * __restrict__ zin_unused,
    float       * __restrict__ zout,
    float       * __restrict__ zout_unused,
    const float * tw_re, const float * tw_im,
    size_t Ls, size_t Gs, size_t OLs, size_t OGs, size_t count)
{
    (void)zin_unused; (void)zout_unused; (void)tw_im; (void)Gs; (void)OGs; (void)tw_re;
    float S[256];  /* half-DFT spill: function-scope, L1-hot across iterations */
    size_t k = 0;
    for (; k + 8 <= count; k += 8) {
        { /* PASS 1.0: legs {a*4+0} -> S[0..3] */
        const __m512 z0 = _mm512_loadu_ps(&zin[2*((size_t)0*Ls + k)]);
        const __m512 z1 = _mm512_loadu_ps(&zin[2*((size_t)4*Ls + k)]);
        const __m512 z2 = _mm512_loadu_ps(&zin[2*((size_t)8*Ls + k)]);
        const __m512 z3 = _mm512_loadu_ps(&zin[2*((size_t)12*Ls + k)]);
        const __m512 z4 = _mm512_fnmadd_ps(z2, _ZW0_c, z0);
        const __m512 z5 = _mm512_add_ps(z0, z2);
        const __m512 z6 = _mm512_fnmadd_ps(z3, _ZW0_c, z1);
        const __m512 z7 = _mm512_add_ps(z1, z3);
        const __m512 z8 = _mm512_fnmadd_ps(z7, _ZW0_c, z5);
        const __m512 z9 = _mm512_add_ps(z5, z7);
        const __m512 z11 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z6, 0xB1), z4);
        const __m512 z12 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z6, 0xB1), z4);
        _mm512_storeu_ps(&S[0], z9);
        _mm512_storeu_ps(&S[16], z12);
        _mm512_storeu_ps(&S[32], z8);
        _mm512_storeu_ps(&S[48], z11);
        }
        { /* PASS 1.1: legs {a*4+1} -> S[4..7] */
        const __m512 z0 = _mm512_loadu_ps(&zin[2*((size_t)1*Ls + k)]);
        const __m512 z1 = _mm512_loadu_ps(&zin[2*((size_t)5*Ls + k)]);
        const __m512 z2 = _mm512_loadu_ps(&zin[2*((size_t)9*Ls + k)]);
        const __m512 z3 = _mm512_loadu_ps(&zin[2*((size_t)13*Ls + k)]);
        const __m512 z4 = _mm512_fnmadd_ps(z2, _ZW0_c, z0);
        const __m512 z5 = _mm512_add_ps(z0, z2);
        const __m512 z6 = _mm512_fnmadd_ps(z3, _ZW0_c, z1);
        const __m512 z7 = _mm512_add_ps(z1, z3);
        const __m512 z8 = _mm512_fnmadd_ps(z7, _ZW0_c, z5);
        const __m512 z9 = _mm512_add_ps(z5, z7);
        const __m512 z11 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z6, 0xB1), z4);
        const __m512 z12 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z6, 0xB1), z4);
        _mm512_storeu_ps(&S[64], z9);
        _mm512_storeu_ps(&S[80], z12);
        _mm512_storeu_ps(&S[96], z8);
        _mm512_storeu_ps(&S[112], z11);
        }
        { /* PASS 1.2: legs {a*4+2} -> S[8..11] */
        const __m512 z0 = _mm512_loadu_ps(&zin[2*((size_t)2*Ls + k)]);
        const __m512 z1 = _mm512_loadu_ps(&zin[2*((size_t)6*Ls + k)]);
        const __m512 z2 = _mm512_loadu_ps(&zin[2*((size_t)10*Ls + k)]);
        const __m512 z3 = _mm512_loadu_ps(&zin[2*((size_t)14*Ls + k)]);
        const __m512 z4 = _mm512_fnmadd_ps(z2, _ZW0_c, z0);
        const __m512 z5 = _mm512_add_ps(z0, z2);
        const __m512 z6 = _mm512_fnmadd_ps(z3, _ZW0_c, z1);
        const __m512 z7 = _mm512_add_ps(z1, z3);
        const __m512 z8 = _mm512_fnmadd_ps(z7, _ZW0_c, z5);
        const __m512 z9 = _mm512_add_ps(z5, z7);
        const __m512 z11 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z6, 0xB1), z4);
        const __m512 z12 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z6, 0xB1), z4);
        _mm512_storeu_ps(&S[128], z9);
        _mm512_storeu_ps(&S[144], z12);
        _mm512_storeu_ps(&S[160], z8);
        _mm512_storeu_ps(&S[176], z11);
        }
        { /* PASS 1.3: legs {a*4+3} -> S[12..15] */
        const __m512 z0 = _mm512_loadu_ps(&zin[2*((size_t)3*Ls + k)]);
        const __m512 z1 = _mm512_loadu_ps(&zin[2*((size_t)7*Ls + k)]);
        const __m512 z2 = _mm512_loadu_ps(&zin[2*((size_t)11*Ls + k)]);
        const __m512 z3 = _mm512_loadu_ps(&zin[2*((size_t)15*Ls + k)]);
        const __m512 z4 = _mm512_fnmadd_ps(z2, _ZW0_c, z0);
        const __m512 z5 = _mm512_add_ps(z0, z2);
        const __m512 z6 = _mm512_fnmadd_ps(z3, _ZW0_c, z1);
        const __m512 z7 = _mm512_add_ps(z1, z3);
        const __m512 z8 = _mm512_fnmadd_ps(z7, _ZW0_c, z5);
        const __m512 z9 = _mm512_add_ps(z5, z7);
        const __m512 z11 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z6, 0xB1), z4);
        const __m512 z12 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z6, 0xB1), z4);
        _mm512_storeu_ps(&S[192], z9);
        _mm512_storeu_ps(&S[208], z12);
        _mm512_storeu_ps(&S[224], z8);
        _mm512_storeu_ps(&S[240], z11);
        }
        { /* PASS 2.0..3 TURNED (all groups): S[i*4+g] -> columns k..k+7 */
        const __m512 z0 = _mm512_loadu_ps(&S[0]);
        const __m512 z1 = _mm512_loadu_ps(&S[64]);
        const __m512 z2 = _mm512_loadu_ps(&S[128]);
        const __m512 z3 = _mm512_loadu_ps(&S[192]);
        const __m512 z4 = _mm512_loadu_ps(&S[16]);
        const __m512 z5 = _mm512_loadu_ps(&S[80]);
        const __m512 z6 = _mm512_loadu_ps(&S[144]);
        const __m512 z7 = _mm512_loadu_ps(&S[208]);
        const __m512 z8 = _mm512_loadu_ps(&S[32]);
        const __m512 z9 = _mm512_loadu_ps(&S[96]);
        const __m512 z10 = _mm512_loadu_ps(&S[160]);
        const __m512 z11 = _mm512_loadu_ps(&S[224]);
        const __m512 z12 = _mm512_loadu_ps(&S[48]);
        const __m512 z13 = _mm512_loadu_ps(&S[112]);
        const __m512 z14 = _mm512_loadu_ps(&S[176]);
        const __m512 z15 = _mm512_loadu_ps(&S[240]);
        const __m512 z52 = _mm512_fnmadd_ps(z2, _ZW0_c, z0);
        const __m512 z53 = _mm512_add_ps(z0, z2);
        const __m512 z54 = _mm512_fnmadd_ps(z3, _ZW0_c, z1);
        const __m512 z55 = _mm512_add_ps(z1, z3);
        const __m512 z56 = _mm512_fnmadd_ps(z55, _ZW0_c, z53);
        const __m512 z57 = _mm512_add_ps(z53, z55);
        const __m512 z59 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z54, 0xB1), z52);
        const __m512 z60 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z54, 0xB1), z52);
        const __m512 z40 = _mm512_fmadd_ps(_ZW1_c, z5, _mm512_mul_ps(_ZW1_s, _mm512_permute_ps(z5, 0xB1)));
        const __m512 z41 = _mm512_fmadd_ps(_ZW2_c, z6, _mm512_mul_ps(_ZW2_s, _mm512_permute_ps(z6, 0xB1)));
        const __m512 z43 = _mm512_fnmadd_ps(z41, _ZW0_c, z4);
        const __m512 z44 = _mm512_add_ps(z4, z41);
        const __m512 z42 = _mm512_fmadd_ps(_ZW3_c, z7, _mm512_mul_ps(_ZW3_s, _mm512_permute_ps(z7, 0xB1)));
        const __m512 z45 = _mm512_fnmadd_ps(z42, _ZW0_c, z40);
        const __m512 z46 = _mm512_add_ps(z40, z42);
        const __m512 z47 = _mm512_fnmadd_ps(z46, _ZW0_c, z44);
        const __m512 z48 = _mm512_add_ps(z44, z46);
        const __m512 z50 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z45, 0xB1), z43);
        const __m512 z51 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z45, 0xB1), z43);
        const __m512 z28 = _mm512_fmadd_ps(_ZW2_c, z9, _mm512_mul_ps(_ZW2_s, _mm512_permute_ps(z9, 0xB1)));
        const __m512 z31 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z10, 0xB1), z8);
        const __m512 z32 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z10, 0xB1), z8);
        const __m512 z30 = _mm512_fmadd_ps(_ZW4_c, z11, _mm512_mul_ps(_ZW4_s, _mm512_permute_ps(z11, 0xB1)));
        const __m512 z33 = _mm512_fnmadd_ps(z30, _ZW0_c, z28);
        const __m512 z34 = _mm512_add_ps(z28, z30);
        const __m512 z35 = _mm512_fnmadd_ps(z34, _ZW0_c, z32);
        const __m512 z36 = _mm512_add_ps(z32, z34);
        const __m512 z38 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z33, 0xB1), z31);
        const __m512 z39 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z33, 0xB1), z31);
        const __m512 z16 = _mm512_fmadd_ps(_ZW3_c, z13, _mm512_mul_ps(_ZW3_s, _mm512_permute_ps(z13, 0xB1)));
        const __m512 z17 = _mm512_fmadd_ps(_ZW4_c, z14, _mm512_mul_ps(_ZW4_s, _mm512_permute_ps(z14, 0xB1)));
        const __m512 z19 = _mm512_fnmadd_ps(z17, _ZW0_c, z12);
        const __m512 z20 = _mm512_add_ps(z12, z17);
        const __m512 z18 = _mm512_fmadd_ps(_ZW5_c, z15, _mm512_mul_ps(_ZW5_s, _mm512_permute_ps(z15, 0xB1)));
        const __m512 z21 = _mm512_fnmadd_ps(z18, _ZW0_c, z16);
        const __m512 z22 = _mm512_add_ps(z16, z18);
        const __m512 z23 = _mm512_fnmadd_ps(z22, _ZW0_c, z20);
        const __m512 z24 = _mm512_add_ps(z20, z22);
        const __m512 z26 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z21, 0xB1), z19);
        const __m512 z27 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z21, 0xB1), z19);
        const __m512 z61 = _mm512_castpd_ps(_mm512_permutex2var_pd(_mm512_castps_pd(z57), _mm512_setr_epi64(0, 2, 4, 6, 8, 10, 12, 14), _mm512_castps_pd(z48)));
        const __m512 z63 = _mm512_castpd_ps(_mm512_permutex2var_pd(_mm512_castps_pd(z36), _mm512_setr_epi64(0, 2, 4, 6, 8, 10, 12, 14), _mm512_castps_pd(z24)));
        const __m512 z65 = _mm512_castpd_ps(_mm512_permutex2var_pd(_mm512_castps_pd(z60), _mm512_setr_epi64(0, 2, 4, 6, 8, 10, 12, 14), _mm512_castps_pd(z51)));
        const __m512 z67 = _mm512_castpd_ps(_mm512_permutex2var_pd(_mm512_castps_pd(z39), _mm512_setr_epi64(0, 2, 4, 6, 8, 10, 12, 14), _mm512_castps_pd(z27)));
        const __m512 z62 = _mm512_castpd_ps(_mm512_permutex2var_pd(_mm512_castps_pd(z57), _mm512_setr_epi64(1, 3, 5, 7, 9, 11, 13, 15), _mm512_castps_pd(z48)));
        const __m512 z64 = _mm512_castpd_ps(_mm512_permutex2var_pd(_mm512_castps_pd(z36), _mm512_setr_epi64(1, 3, 5, 7, 9, 11, 13, 15), _mm512_castps_pd(z24)));
        const __m512 z66 = _mm512_castpd_ps(_mm512_permutex2var_pd(_mm512_castps_pd(z60), _mm512_setr_epi64(1, 3, 5, 7, 9, 11, 13, 15), _mm512_castps_pd(z51)));
        const __m512 z68 = _mm512_castpd_ps(_mm512_permutex2var_pd(_mm512_castps_pd(z39), _mm512_setr_epi64(1, 3, 5, 7, 9, 11, 13, 15), _mm512_castps_pd(z27)));
        const __m512 z69 = _mm512_castpd_ps(_mm512_permutex2var_pd(_mm512_castps_pd(z61), _mm512_setr_epi64(0, 2, 4, 6, 8, 10, 12, 14), _mm512_castps_pd(z63)));
        const __m512 z71 = _mm512_castpd_ps(_mm512_permutex2var_pd(_mm512_castps_pd(z65), _mm512_setr_epi64(0, 2, 4, 6, 8, 10, 12, 14), _mm512_castps_pd(z67)));
        const __m512 z73 = _mm512_castpd_ps(_mm512_permutex2var_pd(_mm512_castps_pd(z62), _mm512_setr_epi64(0, 2, 4, 6, 8, 10, 12, 14), _mm512_castps_pd(z64)));
        const __m512 z75 = _mm512_castpd_ps(_mm512_permutex2var_pd(_mm512_castps_pd(z66), _mm512_setr_epi64(0, 2, 4, 6, 8, 10, 12, 14), _mm512_castps_pd(z68)));
        const __m512 z70 = _mm512_castpd_ps(_mm512_permutex2var_pd(_mm512_castps_pd(z61), _mm512_setr_epi64(1, 3, 5, 7, 9, 11, 13, 15), _mm512_castps_pd(z63)));
        const __m512 z72 = _mm512_castpd_ps(_mm512_permutex2var_pd(_mm512_castps_pd(z65), _mm512_setr_epi64(1, 3, 5, 7, 9, 11, 13, 15), _mm512_castps_pd(z67)));
        const __m512 z74 = _mm512_castpd_ps(_mm512_permutex2var_pd(_mm512_castps_pd(z62), _mm512_setr_epi64(1, 3, 5, 7, 9, 11, 13, 15), _mm512_castps_pd(z64)));
        const __m512 z76 = _mm512_castpd_ps(_mm512_permutex2var_pd(_mm512_castps_pd(z66), _mm512_setr_epi64(1, 3, 5, 7, 9, 11, 13, 15), _mm512_castps_pd(z68)));
        _mm512_storeu_ps(&zout[2*((size_t)k*OLs + 0)], _mm512_castpd_ps(_mm512_permutex2var_pd(_mm512_castps_pd(z69), _mm512_setr_epi64(0, 2, 4, 6, 8, 10, 12, 14), _mm512_castps_pd(z71))));
        _mm512_storeu_ps(&zout[2*(((size_t)k + 1)*OLs + 0)], _mm512_castpd_ps(_mm512_permutex2var_pd(_mm512_castps_pd(z73), _mm512_setr_epi64(0, 2, 4, 6, 8, 10, 12, 14), _mm512_castps_pd(z75))));
        _mm512_storeu_ps(&zout[2*(((size_t)k + 2)*OLs + 0)], _mm512_castpd_ps(_mm512_permutex2var_pd(_mm512_castps_pd(z70), _mm512_setr_epi64(0, 2, 4, 6, 8, 10, 12, 14), _mm512_castps_pd(z72))));
        _mm512_storeu_ps(&zout[2*(((size_t)k + 3)*OLs + 0)], _mm512_castpd_ps(_mm512_permutex2var_pd(_mm512_castps_pd(z74), _mm512_setr_epi64(0, 2, 4, 6, 8, 10, 12, 14), _mm512_castps_pd(z76))));
        _mm512_storeu_ps(&zout[2*(((size_t)k + 4)*OLs + 0)], _mm512_castpd_ps(_mm512_permutex2var_pd(_mm512_castps_pd(z69), _mm512_setr_epi64(1, 3, 5, 7, 9, 11, 13, 15), _mm512_castps_pd(z71))));
        _mm512_storeu_ps(&zout[2*(((size_t)k + 5)*OLs + 0)], _mm512_castpd_ps(_mm512_permutex2var_pd(_mm512_castps_pd(z73), _mm512_setr_epi64(1, 3, 5, 7, 9, 11, 13, 15), _mm512_castps_pd(z75))));
        _mm512_storeu_ps(&zout[2*(((size_t)k + 6)*OLs + 0)], _mm512_castpd_ps(_mm512_permutex2var_pd(_mm512_castps_pd(z70), _mm512_setr_epi64(1, 3, 5, 7, 9, 11, 13, 15), _mm512_castps_pd(z72))));
        _mm512_storeu_ps(&zout[2*(((size_t)k + 7)*OLs + 0)], _mm512_castpd_ps(_mm512_permutex2var_pd(_mm512_castps_pd(z74), _mm512_setr_epi64(1, 3, 5, 7, 9, 11, 13, 15), _mm512_castps_pd(z76))));
        const __m512 z93 = _mm512_castpd_ps(_mm512_permutex2var_pd(_mm512_castps_pd(z56), _mm512_setr_epi64(0, 2, 4, 6, 8, 10, 12, 14), _mm512_castps_pd(z47)));
        const __m512 z95 = _mm512_castpd_ps(_mm512_permutex2var_pd(_mm512_castps_pd(z35), _mm512_setr_epi64(0, 2, 4, 6, 8, 10, 12, 14), _mm512_castps_pd(z23)));
        const __m512 z97 = _mm512_castpd_ps(_mm512_permutex2var_pd(_mm512_castps_pd(z59), _mm512_setr_epi64(0, 2, 4, 6, 8, 10, 12, 14), _mm512_castps_pd(z50)));
        const __m512 z99 = _mm512_castpd_ps(_mm512_permutex2var_pd(_mm512_castps_pd(z38), _mm512_setr_epi64(0, 2, 4, 6, 8, 10, 12, 14), _mm512_castps_pd(z26)));
        const __m512 z94 = _mm512_castpd_ps(_mm512_permutex2var_pd(_mm512_castps_pd(z56), _mm512_setr_epi64(1, 3, 5, 7, 9, 11, 13, 15), _mm512_castps_pd(z47)));
        const __m512 z96 = _mm512_castpd_ps(_mm512_permutex2var_pd(_mm512_castps_pd(z35), _mm512_setr_epi64(1, 3, 5, 7, 9, 11, 13, 15), _mm512_castps_pd(z23)));
        const __m512 z98 = _mm512_castpd_ps(_mm512_permutex2var_pd(_mm512_castps_pd(z59), _mm512_setr_epi64(1, 3, 5, 7, 9, 11, 13, 15), _mm512_castps_pd(z50)));
        const __m512 z100 = _mm512_castpd_ps(_mm512_permutex2var_pd(_mm512_castps_pd(z38), _mm512_setr_epi64(1, 3, 5, 7, 9, 11, 13, 15), _mm512_castps_pd(z26)));
        const __m512 z101 = _mm512_castpd_ps(_mm512_permutex2var_pd(_mm512_castps_pd(z93), _mm512_setr_epi64(0, 2, 4, 6, 8, 10, 12, 14), _mm512_castps_pd(z95)));
        const __m512 z103 = _mm512_castpd_ps(_mm512_permutex2var_pd(_mm512_castps_pd(z97), _mm512_setr_epi64(0, 2, 4, 6, 8, 10, 12, 14), _mm512_castps_pd(z99)));
        const __m512 z105 = _mm512_castpd_ps(_mm512_permutex2var_pd(_mm512_castps_pd(z94), _mm512_setr_epi64(0, 2, 4, 6, 8, 10, 12, 14), _mm512_castps_pd(z96)));
        const __m512 z107 = _mm512_castpd_ps(_mm512_permutex2var_pd(_mm512_castps_pd(z98), _mm512_setr_epi64(0, 2, 4, 6, 8, 10, 12, 14), _mm512_castps_pd(z100)));
        const __m512 z102 = _mm512_castpd_ps(_mm512_permutex2var_pd(_mm512_castps_pd(z93), _mm512_setr_epi64(1, 3, 5, 7, 9, 11, 13, 15), _mm512_castps_pd(z95)));
        const __m512 z104 = _mm512_castpd_ps(_mm512_permutex2var_pd(_mm512_castps_pd(z97), _mm512_setr_epi64(1, 3, 5, 7, 9, 11, 13, 15), _mm512_castps_pd(z99)));
        const __m512 z106 = _mm512_castpd_ps(_mm512_permutex2var_pd(_mm512_castps_pd(z94), _mm512_setr_epi64(1, 3, 5, 7, 9, 11, 13, 15), _mm512_castps_pd(z96)));
        const __m512 z108 = _mm512_castpd_ps(_mm512_permutex2var_pd(_mm512_castps_pd(z98), _mm512_setr_epi64(1, 3, 5, 7, 9, 11, 13, 15), _mm512_castps_pd(z100)));
        _mm512_storeu_ps(&zout[2*((size_t)k*OLs + 8)], _mm512_castpd_ps(_mm512_permutex2var_pd(_mm512_castps_pd(z101), _mm512_setr_epi64(0, 2, 4, 6, 8, 10, 12, 14), _mm512_castps_pd(z103))));
        _mm512_storeu_ps(&zout[2*(((size_t)k + 1)*OLs + 8)], _mm512_castpd_ps(_mm512_permutex2var_pd(_mm512_castps_pd(z105), _mm512_setr_epi64(0, 2, 4, 6, 8, 10, 12, 14), _mm512_castps_pd(z107))));
        _mm512_storeu_ps(&zout[2*(((size_t)k + 2)*OLs + 8)], _mm512_castpd_ps(_mm512_permutex2var_pd(_mm512_castps_pd(z102), _mm512_setr_epi64(0, 2, 4, 6, 8, 10, 12, 14), _mm512_castps_pd(z104))));
        _mm512_storeu_ps(&zout[2*(((size_t)k + 3)*OLs + 8)], _mm512_castpd_ps(_mm512_permutex2var_pd(_mm512_castps_pd(z106), _mm512_setr_epi64(0, 2, 4, 6, 8, 10, 12, 14), _mm512_castps_pd(z108))));
        _mm512_storeu_ps(&zout[2*(((size_t)k + 4)*OLs + 8)], _mm512_castpd_ps(_mm512_permutex2var_pd(_mm512_castps_pd(z101), _mm512_setr_epi64(1, 3, 5, 7, 9, 11, 13, 15), _mm512_castps_pd(z103))));
        _mm512_storeu_ps(&zout[2*(((size_t)k + 5)*OLs + 8)], _mm512_castpd_ps(_mm512_permutex2var_pd(_mm512_castps_pd(z105), _mm512_setr_epi64(1, 3, 5, 7, 9, 11, 13, 15), _mm512_castps_pd(z107))));
        _mm512_storeu_ps(&zout[2*(((size_t)k + 6)*OLs + 8)], _mm512_castpd_ps(_mm512_permutex2var_pd(_mm512_castps_pd(z102), _mm512_setr_epi64(1, 3, 5, 7, 9, 11, 13, 15), _mm512_castps_pd(z104))));
        _mm512_storeu_ps(&zout[2*(((size_t)k + 7)*OLs + 8)], _mm512_castpd_ps(_mm512_permutex2var_pd(_mm512_castps_pd(z106), _mm512_setr_epi64(1, 3, 5, 7, 9, 11, 13, 15), _mm512_castps_pd(z108))));
        }
    }
    for (; k < count; ++k) {  /* FP32 tail: the leftover columns one at a time, one complex (64 bits) per leg */
        const __m128 z0 = _mm_castsi128_ps(_mm_loadu_si64(&zin[2*((size_t)0*Ls + k)]));
        const __m128 z1 = _mm_castsi128_ps(_mm_loadu_si64(&zin[2*((size_t)1*Ls + k)]));
        const __m128 z2 = _mm_castsi128_ps(_mm_loadu_si64(&zin[2*((size_t)2*Ls + k)]));
        const __m128 z3 = _mm_castsi128_ps(_mm_loadu_si64(&zin[2*((size_t)3*Ls + k)]));
        const __m128 z4 = _mm_castsi128_ps(_mm_loadu_si64(&zin[2*((size_t)4*Ls + k)]));
        const __m128 z5 = _mm_castsi128_ps(_mm_loadu_si64(&zin[2*((size_t)5*Ls + k)]));
        const __m128 z6 = _mm_castsi128_ps(_mm_loadu_si64(&zin[2*((size_t)6*Ls + k)]));
        const __m128 z7 = _mm_castsi128_ps(_mm_loadu_si64(&zin[2*((size_t)7*Ls + k)]));
        const __m128 z8 = _mm_castsi128_ps(_mm_loadu_si64(&zin[2*((size_t)8*Ls + k)]));
        const __m128 z9 = _mm_castsi128_ps(_mm_loadu_si64(&zin[2*((size_t)9*Ls + k)]));
        const __m128 z10 = _mm_castsi128_ps(_mm_loadu_si64(&zin[2*((size_t)10*Ls + k)]));
        const __m128 z11 = _mm_castsi128_ps(_mm_loadu_si64(&zin[2*((size_t)11*Ls + k)]));
        const __m128 z12 = _mm_castsi128_ps(_mm_loadu_si64(&zin[2*((size_t)12*Ls + k)]));
        const __m128 z13 = _mm_castsi128_ps(_mm_loadu_si64(&zin[2*((size_t)13*Ls + k)]));
        const __m128 z14 = _mm_castsi128_ps(_mm_loadu_si64(&zin[2*((size_t)14*Ls + k)]));
        const __m128 z15 = _mm_castsi128_ps(_mm_loadu_si64(&zin[2*((size_t)15*Ls + k)]));
        const __m128 z16 = _mm_fnmadd_ps(z8, _ZW6_c, z0);
        const __m128 z17 = _mm_add_ps(z0, z8);
        const __m128 z48 = _mm_fmadd_ps(z9, _ZW6_c, z1);
        const __m128 z47 = _mm_sub_ps(z1, z9);
        const __m128 z25 = _mm_fnmadd_ps(z10, _ZW6_c, z2);
        const __m128 z26 = _mm_add_ps(z2, z10);
        const __m128 z56 = _mm_fnmadd_ps(z11, _ZW6_c, z3);
        const __m128 z57 = _mm_add_ps(z3, z11);
        const __m128 z18 = _mm_fnmadd_ps(z12, _ZW6_c, z4);
        const __m128 z19 = _mm_add_ps(z4, z12);
        const __m128 z20 = _mm_fnmadd_ps(z19, _ZW6_c, z17);
        const __m128 z21 = _mm_add_ps(z17, z19);
        const __m128 z23 = _mm_fmadd_ps(_ZW6_s, _mm_permute_ps(z18, 0xB1), z16);
        const __m128 z24 = _mm_fnmadd_ps(_ZW6_s, _mm_permute_ps(z18, 0xB1), z16);
        const __m128 z49 = _mm_fnmadd_ps(z13, _ZW6_c, z5);
        const __m128 z50 = _mm_add_ps(z5, z13);
        const __m128 z51 = _mm_fnmadd_ps(z50, _ZW6_c, z48);
        const __m128 z52 = _mm_add_ps(z48, z50);
        const __m128 z54 = _mm_fmadd_ps(_ZW6_s, _mm_permute_ps(z49, 0xB1), z47);
        const __m128 z55 = _mm_fnmadd_ps(_ZW6_s, _mm_permute_ps(z49, 0xB1), z47);
        const __m128 z27 = _mm_fnmadd_ps(z14, _ZW6_c, z6);
        const __m128 z28 = _mm_add_ps(z6, z14);
        const __m128 z32 = _mm_fmadd_ps(_ZW6_s, _mm_permute_ps(z27, 0xB1), z25);
        const __m128 z33 = _mm_fnmadd_ps(_ZW6_s, _mm_permute_ps(z27, 0xB1), z25);
        const __m128 z29 = _mm_fnmadd_ps(z28, _ZW6_c, z26);
        const __m128 z43 = _mm_xor_ps(_mm_permute_ps(z32, 0xB1), _M_IM_n);
        const __m128 z30 = _mm_add_ps(z26, z28);
        const __m128 z37 = _mm_fnmadd_ps(_ZW6_s, _mm_permute_ps(z33, 0xB1), z33);
        const __m128 z44 = _mm_fnmadd_ps(z32, _ZW6_c, z43);
        const __m128 z34 = _mm_sub_ps(z21, z30);
        const __m128 z35 = _mm_fmadd_ps(z30, _ZW6_c, z21);
        const __m128 z38 = _mm_fnmadd_ps(_mm_set1_ps(0.707106769f), z37, z24);
        const __m128 z39 = _mm_fmadd_ps(_mm_set1_ps(0.707106769f), z37, z24);
        const __m128 z41 = _mm_fmadd_ps(_ZW6_s, _mm_permute_ps(z29, 0xB1), z20);
        const __m128 z42 = _mm_fnmadd_ps(_ZW6_s, _mm_permute_ps(z29, 0xB1), z20);
        const __m128 z45 = _mm_fnmadd_ps(_mm_set1_ps(0.707106769f), z44, z23);
        const __m128 z46 = _mm_fmadd_ps(_mm_set1_ps(0.707106769f), z44, z23);
        const __m128 z58 = _mm_sub_ps(z7, z15);
        const __m128 z59 = _mm_fmadd_ps(z15, _ZW6_c, z7);
        const __m128 z60 = _mm_sub_ps(z57, z59);
        const __m128 z63 = _mm_fmadd_ps(_ZW6_s, _mm_permute_ps(z58, 0xB1), z56);
        const __m128 z64 = _mm_fnmadd_ps(_ZW6_s, _mm_permute_ps(z58, 0xB1), z56);
        const __m128 z74 = _mm_xor_ps(_mm_permute_ps(z63, 0xB1), _M_IM_n);
        const __m128 z61 = _mm_fmadd_ps(z59, _ZW6_c, z57);
        const __m128 z68 = _mm_fnmadd_ps(_ZW6_s, _mm_permute_ps(z64, 0xB1), z64);
        const __m128 z72 = _mm_fmadd_ps(_ZW6_s, _mm_permute_ps(z60, 0xB1), z51);
        const __m128 z73 = _mm_fnmadd_ps(_ZW6_s, _mm_permute_ps(z60, 0xB1), z51);
        const __m128 z75 = _mm_sub_ps(z74, z63);
        const __m128 z65 = _mm_fnmadd_ps(z61, _ZW6_c, z52);
        const __m128 z69 = _mm_fnmadd_ps(_mm_set1_ps(0.707106769f), z68, z55);
        const __m128 z70 = _mm_fmadd_ps(_mm_set1_ps(0.707106769f), z68, z55);
        const __m128 z76 = _mm_fnmadd_ps(_mm_set1_ps(0.707106769f), z75, z54);
        const __m128 z77 = _mm_fmadd_ps(_mm_set1_ps(0.707106769f), z75, z54);
        const __m128 z96 = _mm_xor_ps(_mm_permute_ps(z72, 0xB1), _M_IM_n);
        const __m128 z66 = _mm_add_ps(z52, z61);
        const __m128 z78 = _mm_fnmadd_ps(z66, _ZW6_c, z35);
        const __m128 z79 = _mm_add_ps(z35, z66);
        const __m128 z80 = _mm_fmadd_ps(_ZW7_c, z70, _mm_mul_ps(_ZW7_s, _mm_permute_ps(z70, 0xB1)));
        const __m128 z81 = _mm_fnmadd_ps(z80, _ZW6_c, z39);
        const __m128 z82 = _mm_add_ps(z39, z80);
        const __m128 z87 = _mm_fmadd_ps(_ZW8_c, z77, _mm_mul_ps(_ZW8_s, _mm_permute_ps(z77, 0xB1)));
        const __m128 z88 = _mm_fnmadd_ps(z87, _ZW6_c, z46);
        const __m128 z89 = _mm_add_ps(z46, z87);
        const __m128 z91 = _mm_fmadd_ps(_ZW6_s, _mm_permute_ps(z65, 0xB1), z34);
        const __m128 z92 = _mm_fnmadd_ps(_ZW6_s, _mm_permute_ps(z65, 0xB1), z34);
        const __m128 z93 = _mm_fmadd_ps(_ZW9_c, z69, _mm_mul_ps(_ZW9_s, _mm_permute_ps(z69, 0xB1)));
        const __m128 z94 = _mm_fnmadd_ps(z93, _ZW6_c, z38);
        const __m128 z95 = _mm_add_ps(z38, z93);
        const __m128 z100 = _mm_fmadd_ps(_ZW10_c, z76, _mm_mul_ps(_ZW10_s, _mm_permute_ps(z76, 0xB1)));
        const __m128 z101 = _mm_fnmadd_ps(z100, _ZW6_c, z45);
        const __m128 z102 = _mm_add_ps(z45, z100);
        const __m128 z84 = _mm_fnmadd_ps(_ZW6_s, _mm_permute_ps(z73, 0xB1), z73);
        const __m128 z85 = _mm_fnmadd_ps(_mm_set1_ps(0.707106769f), z84, z42);
        const __m128 z86 = _mm_fmadd_ps(_mm_set1_ps(0.707106769f), z84, z42);
        const __m128 z97 = _mm_fnmadd_ps(z72, _ZW6_c, z96);
        const __m128 z98 = _mm_fnmadd_ps(_mm_set1_ps(0.707106769f), z97, z41);
        const __m128 z99 = _mm_fmadd_ps(_mm_set1_ps(0.707106769f), z97, z41);
        _mm_storel_pi((__m64 *)&zout[2*((size_t)k*OLs + 0)], z79);
        _mm_storel_pi((__m64 *)&zout[2*((size_t)k*OLs + 1)], z82);
        _mm_storel_pi((__m64 *)&zout[2*((size_t)k*OLs + 2)], z86);
        _mm_storel_pi((__m64 *)&zout[2*((size_t)k*OLs + 3)], z89);
        _mm_storel_pi((__m64 *)&zout[2*((size_t)k*OLs + 4)], z92);
        _mm_storel_pi((__m64 *)&zout[2*((size_t)k*OLs + 5)], z95);
        _mm_storel_pi((__m64 *)&zout[2*((size_t)k*OLs + 6)], z99);
        _mm_storel_pi((__m64 *)&zout[2*((size_t)k*OLs + 7)], z102);
        _mm_storel_pi((__m64 *)&zout[2*((size_t)k*OLs + 8)], z78);
        _mm_storel_pi((__m64 *)&zout[2*((size_t)k*OLs + 9)], z81);
        _mm_storel_pi((__m64 *)&zout[2*((size_t)k*OLs + 10)], z85);
        _mm_storel_pi((__m64 *)&zout[2*((size_t)k*OLs + 11)], z88);
        _mm_storel_pi((__m64 *)&zout[2*((size_t)k*OLs + 12)], z91);
        _mm_storel_pi((__m64 *)&zout[2*((size_t)k*OLs + 13)], z94);
        _mm_storel_pi((__m64 *)&zout[2*((size_t)k*OLs + 14)], z98);
        _mm_storel_pi((__m64 *)&zout[2*((size_t)k*OLs + 15)], z101);
    }
}
