/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix16_z_t2b_fwd_avx512_f32 - a 16-point forward DFT with twiddles.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   For each of `count` columns k: leg l, for l = 1..15, is multiplied by its twiddle, and then
 *   the forward DFT of the 16 legs zin[2*(l*Ls + k)] is taken. Output p of column k goes to
 *   zout[2*(p*OLs + k)]. zout may be zin: an iteration loads all its inputs before it stores.
 *   tw_re is a stream of twiddle records, one set for each group of 8 columns: for each leg 1..15
 *   one record of 32 values, the cosines of the columns, each twice, and then their sines with
 *   alternating sign, [c c ..][-s +s ..]. A set is 480 values, and the kernel reads the set of
 *   its group of columns. A twiddle costs one fused multiply-add and one swap of the real and the
 *   imaginary parts. tw_im is not used.
 *   Any count of at least 1. The main loop takes 8 columns for each iteration; what it leaves: 1
 *   to 7 columns in one masked 512-bit pass.
 *   Blocked: the kernel takes its transform in two passes inside itself, with the values between
 *   the passes in the array S[] on its stack, so that a pass holds half of the values of a body
 *   of one pass.
 *   --cil-port 50: 42 of the 82 plain additions and subtractions of the data are written as fused
 *   multiply-adds by 1, fmadd(b, 1, a), which gives the same bits and runs on the multiplier
 *   ports.
 *
 * Figures, one iteration of the main loop: 8 columns
 *   register width         512 bits (zmm): 16 floats in a register, 32 registers
 *   arithmetic             111: 20 add/sub, 19 mul, 69 fused multiply-add, 3 sign flips
 *   shuffles               39
 *   loads / stores         62 / 32
 *   values alive at once   10 at most, in the order written
 *   stack, GCC 16.2 -O3    0 stores, 0 reads (whole function, widest registers, S[] included)
 *
 * Made by
 *   gen_radix.exe 16 --cil-t2 --cil-blocked --cil-port 50 --isa avx512_f32 --uarch sapphire_rapids_avx512 --emit-c
 */
#include <immintrin.h>
#include <stddef.h>

static const __m512 _M_IM = { 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f };  /* negate im lanes: x*(-i) */
static const __m512 _ZW0_c = { 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f };
static const __m512 _ZW0_s = { -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f };
static const __m512 _ZW1_c = { 0.923879504f, 0.923879504f, 0.923879504f, 0.923879504f, 0.923879504f, 0.923879504f, 0.923879504f, 0.923879504f, 0.923879504f, 0.923879504f, 0.923879504f, 0.923879504f, 0.923879504f, 0.923879504f, 0.923879504f, 0.923879504f };
static const __m512 _ZW1_s = { 0.382683426f, -0.382683426f, 0.382683426f, -0.382683426f, 0.382683426f, -0.382683426f, 0.382683426f, -0.382683426f, 0.382683426f, -0.382683426f, 0.382683426f, -0.382683426f, 0.382683426f, -0.382683426f, 0.382683426f, -0.382683426f };
static const __m512 _ZW2_c = { 0.382683426f, 0.382683426f, 0.382683426f, 0.382683426f, 0.382683426f, 0.382683426f, 0.382683426f, 0.382683426f, 0.382683426f, 0.382683426f, 0.382683426f, 0.382683426f, 0.382683426f, 0.382683426f, 0.382683426f, 0.382683426f };
static const __m512 _ZW2_s = { 0.923879504f, -0.923879504f, 0.923879504f, -0.923879504f, 0.923879504f, -0.923879504f, 0.923879504f, -0.923879504f, 0.923879504f, -0.923879504f, 0.923879504f, -0.923879504f, 0.923879504f, -0.923879504f, 0.923879504f, -0.923879504f };
static const __m512 _ZW3_c = { -0.382683426f, -0.382683426f, -0.382683426f, -0.382683426f, -0.382683426f, -0.382683426f, -0.382683426f, -0.382683426f, -0.382683426f, -0.382683426f, -0.382683426f, -0.382683426f, -0.382683426f, -0.382683426f, -0.382683426f, -0.382683426f };
static const __m512 _ZW3_s = { 0.923879504f, -0.923879504f, 0.923879504f, -0.923879504f, 0.923879504f, -0.923879504f, 0.923879504f, -0.923879504f, 0.923879504f, -0.923879504f, 0.923879504f, -0.923879504f, 0.923879504f, -0.923879504f, 0.923879504f, -0.923879504f };
static const __m512 _ZW4_c = { -0.923879504f, -0.923879504f, -0.923879504f, -0.923879504f, -0.923879504f, -0.923879504f, -0.923879504f, -0.923879504f, -0.923879504f, -0.923879504f, -0.923879504f, -0.923879504f, -0.923879504f, -0.923879504f, -0.923879504f, -0.923879504f };
static const __m512 _ZW4_s = { 0.382683426f, -0.382683426f, 0.382683426f, -0.382683426f, 0.382683426f, -0.382683426f, 0.382683426f, -0.382683426f, 0.382683426f, -0.382683426f, 0.382683426f, -0.382683426f, 0.382683426f, -0.382683426f, 0.382683426f, -0.382683426f };

__attribute__((target("avx512f,avx512dq,avx512vl,fma")))
void radix16_z_t2b_fwd_avx512_f32(
    const float *            zin,
    const float *            zin_unused,
    float       *            zout,
    float       *            zout_unused,
    const float * tw_re, const float * tw_im,
    size_t Ls, size_t Gs, size_t OLs, size_t OGs, size_t count)
{
    (void)zin_unused; (void)zout_unused; (void)tw_im; (void)Gs; (void)OGs;
    float S[256];  /* half-DFT spill: function-scope, L1-hot across iterations */
    size_t k = 0;
    for (; k + 8 <= count; k += 8) {
        const float *twp = tw_re + (k / 8) * (size_t)480;
        { /* PASS 1.0: legs {a*2+0} -> S[0..7] */
        const __m512 z0 = _mm512_loadu_ps(&zin[2*((size_t)0*Ls + k)]);
        const __m512 z1 = _mm512_loadu_ps(&zin[2*((size_t)2*Ls + k)]);
        const __m512 z2 = _mm512_loadu_ps(&zin[2*((size_t)4*Ls + k)]);
        const __m512 z3 = _mm512_loadu_ps(&zin[2*((size_t)6*Ls + k)]);
        const __m512 z4 = _mm512_loadu_ps(&zin[2*((size_t)8*Ls + k)]);
        const __m512 z5 = _mm512_loadu_ps(&zin[2*((size_t)10*Ls + k)]);
        const __m512 z6 = _mm512_loadu_ps(&zin[2*((size_t)12*Ls + k)]);
        const __m512 z7 = _mm512_loadu_ps(&zin[2*((size_t)14*Ls + k)]);
        const __m512 z8 = _mm512_fmadd_ps(_mm512_loadu_ps(&twp[32]), z1, _mm512_mul_ps(_mm512_loadu_ps(&twp[48]), _mm512_permute_ps(z1, 0xB1)));
        const __m512 z9 = _mm512_fmadd_ps(_mm512_loadu_ps(&twp[96]), z2, _mm512_mul_ps(_mm512_loadu_ps(&twp[112]), _mm512_permute_ps(z2, 0xB1)));
        const __m512 z10 = _mm512_fmadd_ps(_mm512_loadu_ps(&twp[160]), z3, _mm512_mul_ps(_mm512_loadu_ps(&twp[176]), _mm512_permute_ps(z3, 0xB1)));
        const __m512 z11 = _mm512_fmadd_ps(_mm512_loadu_ps(&twp[224]), z4, _mm512_mul_ps(_mm512_loadu_ps(&twp[240]), _mm512_permute_ps(z4, 0xB1)));
        const __m512 z15 = _mm512_fnmadd_ps(z11, _ZW0_c, z0);
        const __m512 z16 = _mm512_add_ps(z0, z11);
        const __m512 z12 = _mm512_fmadd_ps(_mm512_loadu_ps(&twp[288]), z5, _mm512_mul_ps(_mm512_loadu_ps(&twp[304]), _mm512_permute_ps(z5, 0xB1)));
        const __m512 z24 = _mm512_fnmadd_ps(z12, _ZW0_c, z8);
        const __m512 z25 = _mm512_add_ps(z8, z12);
        const __m512 z13 = _mm512_fmadd_ps(_mm512_loadu_ps(&twp[352]), z6, _mm512_mul_ps(_mm512_loadu_ps(&twp[368]), _mm512_permute_ps(z6, 0xB1)));
        const __m512 z17 = _mm512_fnmadd_ps(z13, _ZW0_c, z9);
        const __m512 z18 = _mm512_add_ps(z9, z13);
        const __m512 z19 = _mm512_fnmadd_ps(z18, _ZW0_c, z16);
        const __m512 z20 = _mm512_add_ps(z16, z18);
        const __m512 z22 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z17, 0xB1), z15);
        const __m512 z23 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z17, 0xB1), z15);
        const __m512 z14 = _mm512_fmadd_ps(_mm512_loadu_ps(&twp[416]), z7, _mm512_mul_ps(_mm512_loadu_ps(&twp[432]), _mm512_permute_ps(z7, 0xB1)));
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
        { /* PASS 1.1: legs {a*2+1} -> S[8..15] */
        const __m512 z0 = _mm512_loadu_ps(&zin[2*((size_t)1*Ls + k)]);
        const __m512 z1 = _mm512_loadu_ps(&zin[2*((size_t)3*Ls + k)]);
        const __m512 z2 = _mm512_loadu_ps(&zin[2*((size_t)5*Ls + k)]);
        const __m512 z3 = _mm512_loadu_ps(&zin[2*((size_t)7*Ls + k)]);
        const __m512 z4 = _mm512_loadu_ps(&zin[2*((size_t)9*Ls + k)]);
        const __m512 z5 = _mm512_loadu_ps(&zin[2*((size_t)11*Ls + k)]);
        const __m512 z6 = _mm512_loadu_ps(&zin[2*((size_t)13*Ls + k)]);
        const __m512 z7 = _mm512_loadu_ps(&zin[2*((size_t)15*Ls + k)]);
        const __m512 z8 = _mm512_fmadd_ps(_mm512_loadu_ps(&twp[0]), z0, _mm512_mul_ps(_mm512_loadu_ps(&twp[16]), _mm512_permute_ps(z0, 0xB1)));
        const __m512 z9 = _mm512_fmadd_ps(_mm512_loadu_ps(&twp[64]), z1, _mm512_mul_ps(_mm512_loadu_ps(&twp[80]), _mm512_permute_ps(z1, 0xB1)));
        const __m512 z10 = _mm512_fmadd_ps(_mm512_loadu_ps(&twp[128]), z2, _mm512_mul_ps(_mm512_loadu_ps(&twp[144]), _mm512_permute_ps(z2, 0xB1)));
        const __m512 z11 = _mm512_fmadd_ps(_mm512_loadu_ps(&twp[192]), z3, _mm512_mul_ps(_mm512_loadu_ps(&twp[208]), _mm512_permute_ps(z3, 0xB1)));
        const __m512 z12 = _mm512_fmadd_ps(_mm512_loadu_ps(&twp[256]), z4, _mm512_mul_ps(_mm512_loadu_ps(&twp[272]), _mm512_permute_ps(z4, 0xB1)));
        const __m512 z16 = _mm512_sub_ps(z8, z12);
        const __m512 z17 = _mm512_fmadd_ps(z12, _ZW0_c, z8);
        const __m512 z13 = _mm512_fmadd_ps(_mm512_loadu_ps(&twp[320]), z5, _mm512_mul_ps(_mm512_loadu_ps(&twp[336]), _mm512_permute_ps(z5, 0xB1)));
        const __m512 z25 = _mm512_sub_ps(z9, z13);
        const __m512 z26 = _mm512_fmadd_ps(z13, _ZW0_c, z9);
        const __m512 z14 = _mm512_fmadd_ps(_mm512_loadu_ps(&twp[384]), z6, _mm512_mul_ps(_mm512_loadu_ps(&twp[400]), _mm512_permute_ps(z6, 0xB1)));
        const __m512 z18 = _mm512_sub_ps(z10, z14);
        const __m512 z19 = _mm512_fmadd_ps(z14, _ZW0_c, z10);
        const __m512 z20 = _mm512_sub_ps(z17, z19);
        const __m512 z21 = _mm512_fmadd_ps(z19, _ZW0_c, z17);
        const __m512 z23 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z18, 0xB1), z16);
        const __m512 z24 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z18, 0xB1), z16);
        const __m512 z15 = _mm512_fmadd_ps(_mm512_loadu_ps(&twp[448]), z7, _mm512_mul_ps(_mm512_loadu_ps(&twp[464]), _mm512_permute_ps(z7, 0xB1)));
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
        { /* PASS 2.0: S[i*8+0] -> X[0 + 8*k2] */
        const __m512 z0 = _mm512_loadu_ps(&S[0]);
        const __m512 z1 = _mm512_loadu_ps(&S[128]);
        const __m512 z2 = _mm512_fnmadd_ps(z1, _ZW0_c, z0);
        const __m512 z3 = _mm512_add_ps(z0, z1);
        _mm512_storeu_ps(&zout[2*((size_t)0*OLs + k)], z3);
        _mm512_storeu_ps(&zout[2*((size_t)8*OLs + k)], z2);
        }
        { /* PASS 2.1: S[i*8+1] -> X[1 + 8*k2] */
        const __m512 z0 = _mm512_loadu_ps(&S[16]);
        const __m512 z1 = _mm512_loadu_ps(&S[144]);
        const __m512 z2 = _mm512_fmadd_ps(_ZW1_c, z1, _mm512_mul_ps(_ZW1_s, _mm512_permute_ps(z1, 0xB1)));
        const __m512 z3 = _mm512_fnmadd_ps(z2, _ZW0_c, z0);
        const __m512 z4 = _mm512_add_ps(z0, z2);
        _mm512_storeu_ps(&zout[2*((size_t)1*OLs + k)], z4);
        _mm512_storeu_ps(&zout[2*((size_t)9*OLs + k)], z3);
        }
        { /* PASS 2.2: S[i*8+2] -> X[2 + 8*k2] */
        const __m512 z0 = _mm512_loadu_ps(&S[32]);
        const __m512 z1 = _mm512_loadu_ps(&S[160]);
        const __m512 z3 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z1, 0xB1), z1);
        const __m512 z4 = _mm512_fnmadd_ps(_mm512_set1_ps(0.707106769f), z3, z0);
        const __m512 z5 = _mm512_fmadd_ps(_mm512_set1_ps(0.707106769f), z3, z0);
        _mm512_storeu_ps(&zout[2*((size_t)2*OLs + k)], z5);
        _mm512_storeu_ps(&zout[2*((size_t)10*OLs + k)], z4);
        }
        { /* PASS 2.3: S[i*8+3] -> X[3 + 8*k2] */
        const __m512 z0 = _mm512_loadu_ps(&S[48]);
        const __m512 z1 = _mm512_loadu_ps(&S[176]);
        const __m512 z2 = _mm512_fmadd_ps(_ZW2_c, z1, _mm512_mul_ps(_ZW2_s, _mm512_permute_ps(z1, 0xB1)));
        const __m512 z3 = _mm512_fnmadd_ps(z2, _ZW0_c, z0);
        const __m512 z4 = _mm512_add_ps(z0, z2);
        _mm512_storeu_ps(&zout[2*((size_t)3*OLs + k)], z4);
        _mm512_storeu_ps(&zout[2*((size_t)11*OLs + k)], z3);
        }
        { /* PASS 2.4: S[i*8+4] -> X[4 + 8*k2] */
        const __m512 z0 = _mm512_loadu_ps(&S[64]);
        const __m512 z1 = _mm512_loadu_ps(&S[192]);
        const __m512 z3 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z1, 0xB1), z0);
        const __m512 z4 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z1, 0xB1), z0);
        _mm512_storeu_ps(&zout[2*((size_t)4*OLs + k)], z4);
        _mm512_storeu_ps(&zout[2*((size_t)12*OLs + k)], z3);
        }
        { /* PASS 2.5: S[i*8+5] -> X[5 + 8*k2] */
        const __m512 z0 = _mm512_loadu_ps(&S[80]);
        const __m512 z1 = _mm512_loadu_ps(&S[208]);
        const __m512 z2 = _mm512_fmadd_ps(_ZW3_c, z1, _mm512_mul_ps(_ZW3_s, _mm512_permute_ps(z1, 0xB1)));
        const __m512 z3 = _mm512_fnmadd_ps(z2, _ZW0_c, z0);
        const __m512 z4 = _mm512_add_ps(z0, z2);
        _mm512_storeu_ps(&zout[2*((size_t)5*OLs + k)], z4);
        _mm512_storeu_ps(&zout[2*((size_t)13*OLs + k)], z3);
        }
        { /* PASS 2.6: S[i*8+6] -> X[6 + 8*k2] */
        const __m512 z0 = _mm512_loadu_ps(&S[96]);
        const __m512 z1 = _mm512_loadu_ps(&S[224]);
        const __m512 z2 = _mm512_xor_ps(_mm512_permute_ps(z1, 0xB1), _M_IM);
        const __m512 z3 = _mm512_fnmadd_ps(z1, _ZW0_c, z2);
        const __m512 z4 = _mm512_fnmadd_ps(_mm512_set1_ps(0.707106769f), z3, z0);
        const __m512 z5 = _mm512_fmadd_ps(_mm512_set1_ps(0.707106769f), z3, z0);
        _mm512_storeu_ps(&zout[2*((size_t)6*OLs + k)], z5);
        _mm512_storeu_ps(&zout[2*((size_t)14*OLs + k)], z4);
        }
        { /* PASS 2.7: S[i*8+7] -> X[7 + 8*k2] */
        const __m512 z0 = _mm512_loadu_ps(&S[112]);
        const __m512 z1 = _mm512_loadu_ps(&S[240]);
        const __m512 z2 = _mm512_fmadd_ps(_ZW4_c, z1, _mm512_mul_ps(_ZW4_s, _mm512_permute_ps(z1, 0xB1)));
        const __m512 z3 = _mm512_sub_ps(z0, z2);
        const __m512 z4 = _mm512_fmadd_ps(z2, _ZW0_c, z0);
        _mm512_storeu_ps(&zout[2*((size_t)7*OLs + k)], z4);
        _mm512_storeu_ps(&zout[2*((size_t)15*OLs + k)], z3);
        }
    }
    if (k < count) {  /* FP32 tail: 1..7 leftover complex in ONE k-masked zmm pass */
        const __mmask16 _tm = (__mmask16)((1u << (2u * (unsigned)(count - k))) - 1u);
        const float *twp = tw_re + (k / 8) * (size_t)480;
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
        const __m512 z2 = _mm512_fmadd_ps(_mm512_maskz_loadu_ps(_tm, &twp[0]), z1, _mm512_mul_ps(_mm512_maskz_loadu_ps(_tm, &twp[16]), _mm512_permute_ps(z1, 0xB1)));
        const __m512 z4 = _mm512_fmadd_ps(_mm512_maskz_loadu_ps(_tm, &twp[32]), z3, _mm512_mul_ps(_mm512_maskz_loadu_ps(_tm, &twp[48]), _mm512_permute_ps(z3, 0xB1)));
        const __m512 z6 = _mm512_fmadd_ps(_mm512_maskz_loadu_ps(_tm, &twp[64]), z5, _mm512_mul_ps(_mm512_maskz_loadu_ps(_tm, &twp[80]), _mm512_permute_ps(z5, 0xB1)));
        const __m512 z8 = _mm512_fmadd_ps(_mm512_maskz_loadu_ps(_tm, &twp[96]), z7, _mm512_mul_ps(_mm512_maskz_loadu_ps(_tm, &twp[112]), _mm512_permute_ps(z7, 0xB1)));
        const __m512 z10 = _mm512_fmadd_ps(_mm512_maskz_loadu_ps(_tm, &twp[128]), z9, _mm512_mul_ps(_mm512_maskz_loadu_ps(_tm, &twp[144]), _mm512_permute_ps(z9, 0xB1)));
        const __m512 z12 = _mm512_fmadd_ps(_mm512_maskz_loadu_ps(_tm, &twp[160]), z11, _mm512_mul_ps(_mm512_maskz_loadu_ps(_tm, &twp[176]), _mm512_permute_ps(z11, 0xB1)));
        const __m512 z14 = _mm512_fmadd_ps(_mm512_maskz_loadu_ps(_tm, &twp[192]), z13, _mm512_mul_ps(_mm512_maskz_loadu_ps(_tm, &twp[208]), _mm512_permute_ps(z13, 0xB1)));
        const __m512 z16 = _mm512_fmadd_ps(_mm512_maskz_loadu_ps(_tm, &twp[224]), z15, _mm512_mul_ps(_mm512_maskz_loadu_ps(_tm, &twp[240]), _mm512_permute_ps(z15, 0xB1)));
        const __m512 z31 = _mm512_fnmadd_ps(z16, _ZW0_c, z0);
        const __m512 z32 = _mm512_add_ps(z0, z16);
        const __m512 z18 = _mm512_fmadd_ps(_mm512_maskz_loadu_ps(_tm, &twp[256]), z17, _mm512_mul_ps(_mm512_maskz_loadu_ps(_tm, &twp[272]), _mm512_permute_ps(z17, 0xB1)));
        const __m512 z63 = _mm512_fmadd_ps(z18, _ZW0_c, z2);
        const __m512 z62 = _mm512_sub_ps(z2, z18);
        const __m512 z20 = _mm512_fmadd_ps(_mm512_maskz_loadu_ps(_tm, &twp[288]), z19, _mm512_mul_ps(_mm512_maskz_loadu_ps(_tm, &twp[304]), _mm512_permute_ps(z19, 0xB1)));
        const __m512 z40 = _mm512_fnmadd_ps(z20, _ZW0_c, z4);
        const __m512 z41 = _mm512_add_ps(z4, z20);
        const __m512 z22 = _mm512_fmadd_ps(_mm512_maskz_loadu_ps(_tm, &twp[320]), z21, _mm512_mul_ps(_mm512_maskz_loadu_ps(_tm, &twp[336]), _mm512_permute_ps(z21, 0xB1)));
        const __m512 z71 = _mm512_fnmadd_ps(z22, _ZW0_c, z6);
        const __m512 z72 = _mm512_add_ps(z6, z22);
        const __m512 z24 = _mm512_fmadd_ps(_mm512_maskz_loadu_ps(_tm, &twp[352]), z23, _mm512_mul_ps(_mm512_maskz_loadu_ps(_tm, &twp[368]), _mm512_permute_ps(z23, 0xB1)));
        const __m512 z33 = _mm512_fnmadd_ps(z24, _ZW0_c, z8);
        const __m512 z34 = _mm512_add_ps(z8, z24);
        const __m512 z35 = _mm512_fnmadd_ps(z34, _ZW0_c, z32);
        const __m512 z36 = _mm512_add_ps(z32, z34);
        const __m512 z38 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z33, 0xB1), z31);
        const __m512 z39 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z33, 0xB1), z31);
        const __m512 z26 = _mm512_fmadd_ps(_mm512_maskz_loadu_ps(_tm, &twp[384]), z25, _mm512_mul_ps(_mm512_maskz_loadu_ps(_tm, &twp[400]), _mm512_permute_ps(z25, 0xB1)));
        const __m512 z64 = _mm512_fnmadd_ps(z26, _ZW0_c, z10);
        const __m512 z65 = _mm512_add_ps(z10, z26);
        const __m512 z66 = _mm512_fnmadd_ps(z65, _ZW0_c, z63);
        const __m512 z67 = _mm512_add_ps(z63, z65);
        const __m512 z69 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z64, 0xB1), z62);
        const __m512 z70 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z64, 0xB1), z62);
        const __m512 z28 = _mm512_fmadd_ps(_mm512_maskz_loadu_ps(_tm, &twp[416]), z27, _mm512_mul_ps(_mm512_maskz_loadu_ps(_tm, &twp[432]), _mm512_permute_ps(z27, 0xB1)));
        const __m512 z42 = _mm512_fnmadd_ps(z28, _ZW0_c, z12);
        const __m512 z43 = _mm512_add_ps(z12, z28);
        const __m512 z47 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z42, 0xB1), z40);
        const __m512 z48 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z42, 0xB1), z40);
        const __m512 z44 = _mm512_fnmadd_ps(z43, _ZW0_c, z41);
        const __m512 z58 = _mm512_xor_ps(_mm512_permute_ps(z47, 0xB1), _M_IM);
        const __m512 z45 = _mm512_add_ps(z41, z43);
        const __m512 z52 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z48, 0xB1), z48);
        const __m512 z59 = _mm512_fnmadd_ps(z47, _ZW0_c, z58);
        const __m512 z49 = _mm512_sub_ps(z36, z45);
        const __m512 z50 = _mm512_fmadd_ps(z45, _ZW0_c, z36);
        const __m512 z53 = _mm512_fnmadd_ps(_mm512_set1_ps(0.707106769f), z52, z39);
        const __m512 z54 = _mm512_fmadd_ps(_mm512_set1_ps(0.707106769f), z52, z39);
        const __m512 z56 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z44, 0xB1), z35);
        const __m512 z57 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z44, 0xB1), z35);
        const __m512 z60 = _mm512_fnmadd_ps(_mm512_set1_ps(0.707106769f), z59, z38);
        const __m512 z61 = _mm512_fmadd_ps(_mm512_set1_ps(0.707106769f), z59, z38);
        const __m512 z30 = _mm512_fmadd_ps(_mm512_maskz_loadu_ps(_tm, &twp[448]), z29, _mm512_mul_ps(_mm512_maskz_loadu_ps(_tm, &twp[464]), _mm512_permute_ps(z29, 0xB1)));
        const __m512 z73 = _mm512_sub_ps(z14, z30);
        const __m512 z74 = _mm512_fmadd_ps(z30, _ZW0_c, z14);
        const __m512 z75 = _mm512_sub_ps(z72, z74);
        const __m512 z78 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z73, 0xB1), z71);
        const __m512 z79 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z73, 0xB1), z71);
        const __m512 z89 = _mm512_xor_ps(_mm512_permute_ps(z78, 0xB1), _M_IM);
        const __m512 z76 = _mm512_fmadd_ps(z74, _ZW0_c, z72);
        const __m512 z83 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z79, 0xB1), z79);
        const __m512 z87 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z75, 0xB1), z66);
        const __m512 z88 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z75, 0xB1), z66);
        const __m512 z90 = _mm512_sub_ps(z89, z78);
        const __m512 z80 = _mm512_fnmadd_ps(z76, _ZW0_c, z67);
        const __m512 z84 = _mm512_fnmadd_ps(_mm512_set1_ps(0.707106769f), z83, z70);
        const __m512 z85 = _mm512_fmadd_ps(_mm512_set1_ps(0.707106769f), z83, z70);
        const __m512 z91 = _mm512_fnmadd_ps(_mm512_set1_ps(0.707106769f), z90, z69);
        const __m512 z92 = _mm512_fmadd_ps(_mm512_set1_ps(0.707106769f), z90, z69);
        const __m512 z111 = _mm512_xor_ps(_mm512_permute_ps(z87, 0xB1), _M_IM);
        const __m512 z81 = _mm512_add_ps(z67, z76);
        const __m512 z93 = _mm512_fnmadd_ps(z81, _ZW0_c, z50);
        const __m512 z94 = _mm512_add_ps(z50, z81);
        const __m512 z95 = _mm512_fmadd_ps(_ZW1_c, z85, _mm512_mul_ps(_ZW1_s, _mm512_permute_ps(z85, 0xB1)));
        const __m512 z96 = _mm512_fnmadd_ps(z95, _ZW0_c, z54);
        const __m512 z97 = _mm512_add_ps(z54, z95);
        const __m512 z102 = _mm512_fmadd_ps(_ZW2_c, z92, _mm512_mul_ps(_ZW2_s, _mm512_permute_ps(z92, 0xB1)));
        const __m512 z103 = _mm512_fnmadd_ps(z102, _ZW0_c, z61);
        const __m512 z104 = _mm512_add_ps(z61, z102);
        const __m512 z106 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z80, 0xB1), z49);
        const __m512 z107 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z80, 0xB1), z49);
        const __m512 z108 = _mm512_fmadd_ps(_ZW3_c, z84, _mm512_mul_ps(_ZW3_s, _mm512_permute_ps(z84, 0xB1)));
        const __m512 z109 = _mm512_fnmadd_ps(z108, _ZW0_c, z53);
        const __m512 z110 = _mm512_add_ps(z53, z108);
        const __m512 z115 = _mm512_fmadd_ps(_ZW4_c, z91, _mm512_mul_ps(_ZW4_s, _mm512_permute_ps(z91, 0xB1)));
        const __m512 z116 = _mm512_fnmadd_ps(z115, _ZW0_c, z60);
        const __m512 z117 = _mm512_add_ps(z60, z115);
        const __m512 z99 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z88, 0xB1), z88);
        const __m512 z100 = _mm512_fnmadd_ps(_mm512_set1_ps(0.707106769f), z99, z57);
        const __m512 z101 = _mm512_fmadd_ps(_mm512_set1_ps(0.707106769f), z99, z57);
        const __m512 z112 = _mm512_fnmadd_ps(z87, _ZW0_c, z111);
        const __m512 z113 = _mm512_fnmadd_ps(_mm512_set1_ps(0.707106769f), z112, z56);
        const __m512 z114 = _mm512_fmadd_ps(_mm512_set1_ps(0.707106769f), z112, z56);
        _mm512_mask_storeu_ps(&zout[2*((size_t)0*OLs + k)], _tm, z94);
        _mm512_mask_storeu_ps(&zout[2*((size_t)1*OLs + k)], _tm, z97);
        _mm512_mask_storeu_ps(&zout[2*((size_t)2*OLs + k)], _tm, z101);
        _mm512_mask_storeu_ps(&zout[2*((size_t)3*OLs + k)], _tm, z104);
        _mm512_mask_storeu_ps(&zout[2*((size_t)4*OLs + k)], _tm, z107);
        _mm512_mask_storeu_ps(&zout[2*((size_t)5*OLs + k)], _tm, z110);
        _mm512_mask_storeu_ps(&zout[2*((size_t)6*OLs + k)], _tm, z114);
        _mm512_mask_storeu_ps(&zout[2*((size_t)7*OLs + k)], _tm, z117);
        _mm512_mask_storeu_ps(&zout[2*((size_t)8*OLs + k)], _tm, z93);
        _mm512_mask_storeu_ps(&zout[2*((size_t)9*OLs + k)], _tm, z96);
        _mm512_mask_storeu_ps(&zout[2*((size_t)10*OLs + k)], _tm, z100);
        _mm512_mask_storeu_ps(&zout[2*((size_t)11*OLs + k)], _tm, z103);
        _mm512_mask_storeu_ps(&zout[2*((size_t)12*OLs + k)], _tm, z106);
        _mm512_mask_storeu_ps(&zout[2*((size_t)13*OLs + k)], _tm, z109);
        _mm512_mask_storeu_ps(&zout[2*((size_t)14*OLs + k)], _tm, z113);
        _mm512_mask_storeu_ps(&zout[2*((size_t)15*OLs + k)], _tm, z116);
    }
}
