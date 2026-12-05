/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix4_z_t2t_bwd_avx512_f32 - a 4-point backward DFT with twiddles, stored transposed.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   For each of `count` columns k: the backward DFT of the 4 legs zin[2*(l*Ls + k)] is taken, and
 *   then output p, for p = 1..3, is multiplied by its twiddle. Output p of column k goes to
 *   zout[2*(k*OLs + p)]. The outputs of one column are adjacent, so the next pass reads whole
 *   columns and no pass transposes. The backward DFT is not normalized.
 *   tw_re is a stream of twiddle records, one set for each group of 8 columns: for each leg 1..3
 *   one record of 32 values, the cosines of the columns, each twice, and then their sines with
 *   alternating sign, [c c ..][-s +s ..]. A set is 96 values, and the kernel reads the set of its
 *   group of columns. A twiddle costs one fused multiply-add and one swap of the real and the
 *   imaginary parts. The caller passes the conjugated table: the conjugation is in the table, not
 *   in the kernel. tw_im is not used.
 *   Any count of at least 1. The main loop takes 8 columns for each iteration; what it leaves:
 *   one column at a time, 64 bits for each leg.
 *   --cil-port 50: 6 of the 12 plain additions and subtractions of the data are written as fused
 *   multiply-adds by 1, fmadd(b, 1, a), which gives the same bits and runs on the multiplier
 *   ports.
 *
 * Figures, one iteration of the main loop: 8 columns
 *   register width         512 bits (zmm): 16 floats in a register, 32 registers
 *   arithmetic             14: 3 add/sub, 3 mul, 8 fused multiply-add, 0 sign flips
 *   shuffles               21
 *   loads / stores         10 / 8
 *   values alive at once   6 at most, in the order written
 *   stack, GCC 16.2 -O3    0 stores, 0 reads (whole function, widest registers)
 *
 * Made by
 *   gen_radix.exe 4 --cil-t2 --cil-turnst --cil-port 50 --cil-bwd --isa avx512_f32 --uarch sapphire_rapids_avx512 --emit-c
 */
#include <immintrin.h>
#include <stddef.h>

static const __m512 _M_RE = { -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f };  /* negate re lanes: x*(+i) */
static const __m128 _M_RE_n = { -0.0f, 0.0f, -0.0f, 0.0f };  /* 128-bit tail twin (both narrow arms) */
static const __m512 _ZW0_c = { 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f };
static const __m512 _ZW0_s = { -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f };
static const __m128 _ZW1_c = { 1.0f, 1.0f };
static const __m128 _ZW1_s = { -1.0f, 1.0f };

__attribute__((target("avx512f,avx512dq,avx512vl,fma")))
void radix4_z_t2t_bwd_avx512_f32(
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
        const __m512 z16 = _mm512_castpd_ps(_mm512_permutex2var_pd(_mm512_castps_pd(z9), _mm512_setr_epi64(0, 2, 4, 6, 8, 10, 12, 14), _mm512_castps_pd(z13)));
        const __m512 z18 = _mm512_castpd_ps(_mm512_permutex2var_pd(_mm512_castps_pd(z14), _mm512_setr_epi64(0, 2, 4, 6, 8, 10, 12, 14), _mm512_castps_pd(z15)));
        const __m512 z17 = _mm512_castpd_ps(_mm512_permutex2var_pd(_mm512_castps_pd(z9), _mm512_setr_epi64(1, 3, 5, 7, 9, 11, 13, 15), _mm512_castps_pd(z13)));
        const __m512 z19 = _mm512_castpd_ps(_mm512_permutex2var_pd(_mm512_castps_pd(z14), _mm512_setr_epi64(1, 3, 5, 7, 9, 11, 13, 15), _mm512_castps_pd(z15)));
        const __m512 z20 = _mm512_castpd_ps(_mm512_permutex2var_pd(_mm512_castps_pd(z16), _mm512_setr_epi64(0, 2, 4, 6, 8, 10, 12, 14), _mm512_castps_pd(z18)));
        const __m512 z22 = _mm512_castpd_ps(_mm512_permutex2var_pd(_mm512_castps_pd(z17), _mm512_setr_epi64(0, 2, 4, 6, 8, 10, 12, 14), _mm512_castps_pd(z19)));
        const __m512 z21 = _mm512_castpd_ps(_mm512_permutex2var_pd(_mm512_castps_pd(z16), _mm512_setr_epi64(1, 3, 5, 7, 9, 11, 13, 15), _mm512_castps_pd(z18)));
        const __m512 z23 = _mm512_castpd_ps(_mm512_permutex2var_pd(_mm512_castps_pd(z17), _mm512_setr_epi64(1, 3, 5, 7, 9, 11, 13, 15), _mm512_castps_pd(z19)));
        _mm256_storeu_ps(&zout[2*((size_t)k*OLs + 0)], _mm512_castps512_ps256(_mm512_castpd_ps(_mm512_permutex2var_pd(_mm512_castps_pd(z20), _mm512_setr_epi64(0, 2, 4, 6, 8, 10, 12, 14), _mm512_castps_pd(z20)))));
        _mm256_storeu_ps(&zout[2*(((size_t)k + 1)*OLs + 0)], _mm512_castps512_ps256(_mm512_castpd_ps(_mm512_permutex2var_pd(_mm512_castps_pd(z22), _mm512_setr_epi64(0, 2, 4, 6, 8, 10, 12, 14), _mm512_castps_pd(z22)))));
        _mm256_storeu_ps(&zout[2*(((size_t)k + 2)*OLs + 0)], _mm512_castps512_ps256(_mm512_castpd_ps(_mm512_permutex2var_pd(_mm512_castps_pd(z21), _mm512_setr_epi64(0, 2, 4, 6, 8, 10, 12, 14), _mm512_castps_pd(z21)))));
        _mm256_storeu_ps(&zout[2*(((size_t)k + 3)*OLs + 0)], _mm512_castps512_ps256(_mm512_castpd_ps(_mm512_permutex2var_pd(_mm512_castps_pd(z23), _mm512_setr_epi64(0, 2, 4, 6, 8, 10, 12, 14), _mm512_castps_pd(z23)))));
        _mm256_storeu_ps(&zout[2*(((size_t)k + 4)*OLs + 0)], _mm512_castps512_ps256(_mm512_castpd_ps(_mm512_permutex2var_pd(_mm512_castps_pd(z20), _mm512_setr_epi64(1, 3, 5, 7, 9, 11, 13, 15), _mm512_castps_pd(z20)))));
        _mm256_storeu_ps(&zout[2*(((size_t)k + 5)*OLs + 0)], _mm512_castps512_ps256(_mm512_castpd_ps(_mm512_permutex2var_pd(_mm512_castps_pd(z22), _mm512_setr_epi64(1, 3, 5, 7, 9, 11, 13, 15), _mm512_castps_pd(z22)))));
        _mm256_storeu_ps(&zout[2*(((size_t)k + 6)*OLs + 0)], _mm512_castps512_ps256(_mm512_castpd_ps(_mm512_permutex2var_pd(_mm512_castps_pd(z21), _mm512_setr_epi64(1, 3, 5, 7, 9, 11, 13, 15), _mm512_castps_pd(z21)))));
        _mm256_storeu_ps(&zout[2*(((size_t)k + 7)*OLs + 0)], _mm512_castps512_ps256(_mm512_castpd_ps(_mm512_permutex2var_pd(_mm512_castps_pd(z23), _mm512_setr_epi64(1, 3, 5, 7, 9, 11, 13, 15), _mm512_castps_pd(z23)))));
    }
    for (; k < count; ++k) {  /* FP32 tail: the leftover columns one at a time, one complex (64 bits) per leg */
        const float *twp = tw_re + (k / 8) * (size_t)96 + 2 * (k % 8);
        const __m128 z0 = _mm_castsi128_ps(_mm_loadu_si64(&zin[2*((size_t)0*Ls + k)]));
        const __m128 z1 = _mm_castsi128_ps(_mm_loadu_si64(&zin[2*((size_t)1*Ls + k)]));
        const __m128 z2 = _mm_castsi128_ps(_mm_loadu_si64(&zin[2*((size_t)2*Ls + k)]));
        const __m128 z3 = _mm_castsi128_ps(_mm_loadu_si64(&zin[2*((size_t)3*Ls + k)]));
        const __m128 z4 = _mm_fnmadd_ps(z2, _ZW1_c, z0);
        const __m128 z5 = _mm_add_ps(z0, z2);
        const __m128 z6 = _mm_fnmadd_ps(z3, _ZW1_c, z1);
        const __m128 z7 = _mm_add_ps(z1, z3);
        const __m128 z9 = _mm_fmadd_ps(z7, _ZW1_c, z5);
        const __m128 z8 = _mm_sub_ps(z5, z7);
        const __m128 z14 = _mm_fmadd_ps(_mm_castsi128_ps(_mm_loadu_si64(&twp[32])), z8, _mm_mul_ps(_mm_castsi128_ps(_mm_loadu_si64(&twp[48])), _mm_permute_ps(z8, 0xB1)));
        const __m128 z11 = _mm_fnmadd_ps(_ZW1_s, _mm_permute_ps(z6, 0xB1), z4);
        const __m128 z15 = _mm_fmadd_ps(_mm_castsi128_ps(_mm_loadu_si64(&twp[64])), z11, _mm_mul_ps(_mm_castsi128_ps(_mm_loadu_si64(&twp[80])), _mm_permute_ps(z11, 0xB1)));
        const __m128 z12 = _mm_fmadd_ps(_ZW1_s, _mm_permute_ps(z6, 0xB1), z4);
        const __m128 z13 = _mm_fmadd_ps(_mm_castsi128_ps(_mm_loadu_si64(&twp[0])), z12, _mm_mul_ps(_mm_castsi128_ps(_mm_loadu_si64(&twp[16])), _mm_permute_ps(z12, 0xB1)));
        _mm_storel_pi((__m64 *)&zout[2*((size_t)k*OLs + 0)], z9);
        _mm_storel_pi((__m64 *)&zout[2*((size_t)k*OLs + 1)], z13);
        _mm_storel_pi((__m64 *)&zout[2*((size_t)k*OLs + 2)], z14);
        _mm_storel_pi((__m64 *)&zout[2*((size_t)k*OLs + 3)], z15);
    }
}
