/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix4_z_t2_bwd_avx512_f32 - a 4-point backward DFT with twiddles.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   For each of `count` columns k: the backward DFT of the 4 legs zin[2*(l*Ls + k)] is taken, and
 *   then output p, for p = 1..3, is multiplied by its twiddle. Output p of column k goes to
 *   zout[2*(p*OLs + k)]. The backward DFT is not normalized.
 *   tw_re is a stream of twiddle records, one set for each group of 8 columns: for each leg 1..3
 *   one record of 32 values, the cosines of the columns, each twice, and then their sines with
 *   alternating sign, [c c ..][-s +s ..]. A set is 96 values, and the kernel reads the set of its
 *   group of columns. A twiddle costs one fused multiply-add and one swap of the real and the
 *   imaginary parts. The caller passes the conjugated table: the conjugation is in the table, not
 *   in the kernel. tw_im is not used.
 *   Any count of at least 1. The main loop takes 8 columns for each iteration; what it leaves: 1
 *   to 7 columns in one masked 512-bit pass.
 *   --cil-port 50: 6 of the 12 plain additions and subtractions of the data are written as fused
 *   multiply-adds by 1, fmadd(b, 1, a), which gives the same bits and runs on the multiplier
 *   ports.
 *
 * Figures, one iteration of the main loop: 8 columns
 *   register width         512 bits (zmm): 16 floats in a register, 32 registers
 *   arithmetic             14: 3 add/sub, 3 mul, 8 fused multiply-add, 0 sign flips
 *   shuffles               5
 *   loads / stores         10 / 4
 *   values alive at once   5 at most, in the order written
 *   stack, GCC 16.2 -O3    0 stores, 0 reads (whole function, widest registers)
 *
 * Made by
 *   gen_radix.exe 4 --cil-t2 --cil-port 50 --cil-bwd --isa avx512_f32 --uarch sapphire_rapids_avx512 --emit-c
 */
#include <immintrin.h>
#include <stddef.h>

static const __m512 _M_RE = { -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f };  /* negate re lanes: x*(+i) */
static const __m512 _ZW0_c = { 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f };
static const __m512 _ZW0_s = { -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f };

__attribute__((target("avx512f,avx512dq,avx512vl,fma")))
void radix4_z_t2_bwd_avx512_f32(
    const float * __restrict__ zin,
    const float * __restrict__ zin_unused,
    float       * __restrict__ zout,
    float       * __restrict__ zout_unused,
    const float * tw_re, const float * tw_im,
    size_t Ls, size_t Gs, size_t OLs, size_t OGs, size_t count)
{
    (void)zin_unused; (void)zout_unused; (void)tw_im; (void)Gs; (void)OGs;
    size_t k = 0;
    for (; k + 8 <= count; k += 8) {
        const float *twp = tw_re + (k / 8) * (size_t)96;
        const __m512 z0 = _mm512_loadu_ps(&zin[2*((size_t)0*Ls + k)]);
        const __m512 z1 = _mm512_loadu_ps(&zin[2*((size_t)1*Ls + k)]);
        const __m512 z2 = _mm512_loadu_ps(&zin[2*((size_t)2*Ls + k)]);
        const __m512 z3 = _mm512_loadu_ps(&zin[2*((size_t)3*Ls + k)]);
        const __m512 z4 = _mm512_fnmadd_ps(z2, _ZW0_c, z0);
        const __m512 z5 = _mm512_add_ps(z0, z2);
        const __m512 z6 = _mm512_fnmadd_ps(z3, _ZW0_c, z1);
        const __m512 z7 = _mm512_add_ps(z1, z3);
        const __m512 z9 = _mm512_fmadd_ps(z7, _ZW0_c, z5);
        const __m512 z8 = _mm512_sub_ps(z5, z7);
        const __m512 z14 = _mm512_fmadd_ps(_mm512_loadu_ps(&twp[32]), z8, _mm512_mul_ps(_mm512_loadu_ps(&twp[48]), _mm512_permute_ps(z8, 0xB1)));
        const __m512 z11 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z6, 0xB1), z4);
        const __m512 z15 = _mm512_fmadd_ps(_mm512_loadu_ps(&twp[64]), z11, _mm512_mul_ps(_mm512_loadu_ps(&twp[80]), _mm512_permute_ps(z11, 0xB1)));
        const __m512 z12 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z6, 0xB1), z4);
        const __m512 z13 = _mm512_fmadd_ps(_mm512_loadu_ps(&twp[0]), z12, _mm512_mul_ps(_mm512_loadu_ps(&twp[16]), _mm512_permute_ps(z12, 0xB1)));
        _mm512_storeu_ps(&zout[2*((size_t)0*OLs + k)], z9);
        _mm512_storeu_ps(&zout[2*((size_t)1*OLs + k)], z13);
        _mm512_storeu_ps(&zout[2*((size_t)2*OLs + k)], z14);
        _mm512_storeu_ps(&zout[2*((size_t)3*OLs + k)], z15);
    }
    if (k < count) {  /* FP32 tail: 1..7 leftover complex in ONE k-masked zmm pass */
        const __mmask16 _tm = (__mmask16)((1u << (2u * (unsigned)(count - k))) - 1u);
        const float *twp = tw_re + (k / 8) * (size_t)96;
        const __m512 z0 = _mm512_maskz_loadu_ps(_tm, &zin[2*((size_t)0*Ls + k)]);
        const __m512 z1 = _mm512_maskz_loadu_ps(_tm, &zin[2*((size_t)1*Ls + k)]);
        const __m512 z2 = _mm512_maskz_loadu_ps(_tm, &zin[2*((size_t)2*Ls + k)]);
        const __m512 z3 = _mm512_maskz_loadu_ps(_tm, &zin[2*((size_t)3*Ls + k)]);
        const __m512 z4 = _mm512_fnmadd_ps(z2, _ZW0_c, z0);
        const __m512 z5 = _mm512_add_ps(z0, z2);
        const __m512 z6 = _mm512_fnmadd_ps(z3, _ZW0_c, z1);
        const __m512 z7 = _mm512_add_ps(z1, z3);
        const __m512 z9 = _mm512_fmadd_ps(z7, _ZW0_c, z5);
        const __m512 z8 = _mm512_sub_ps(z5, z7);
        const __m512 z14 = _mm512_fmadd_ps(_mm512_maskz_loadu_ps(_tm, &twp[32]), z8, _mm512_mul_ps(_mm512_maskz_loadu_ps(_tm, &twp[48]), _mm512_permute_ps(z8, 0xB1)));
        const __m512 z11 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z6, 0xB1), z4);
        const __m512 z15 = _mm512_fmadd_ps(_mm512_maskz_loadu_ps(_tm, &twp[64]), z11, _mm512_mul_ps(_mm512_maskz_loadu_ps(_tm, &twp[80]), _mm512_permute_ps(z11, 0xB1)));
        const __m512 z12 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z6, 0xB1), z4);
        const __m512 z13 = _mm512_fmadd_ps(_mm512_maskz_loadu_ps(_tm, &twp[0]), z12, _mm512_mul_ps(_mm512_maskz_loadu_ps(_tm, &twp[16]), _mm512_permute_ps(z12, 0xB1)));
        _mm512_mask_storeu_ps(&zout[2*((size_t)0*OLs + k)], _tm, z9);
        _mm512_mask_storeu_ps(&zout[2*((size_t)1*OLs + k)], _tm, z13);
        _mm512_mask_storeu_ps(&zout[2*((size_t)2*OLs + k)], _tm, z14);
        _mm512_mask_storeu_ps(&zout[2*((size_t)3*OLs + k)], _tm, z15);
    }
}
