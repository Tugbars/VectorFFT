/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix4_z_t2_bwd_avx2_f32 - a 4-point backward DFT with twiddles.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   For each of `count` columns k: the backward DFT of the 4 legs zin[2*(l*Ls + k)] is taken, and
 *   then output p, for p = 1..3, is multiplied by its twiddle. Output p of column k goes to
 *   zout[2*(p*OLs + k)]. The backward DFT is not normalized.
 *   tw_re is a stream of twiddle records, one set for each group of 4 columns: for each leg 1..3
 *   one record of 16 values, the cosines of the columns, each twice, and then their sines with
 *   alternating sign, [c c ..][-s +s ..]. A set is 48 values, and the kernel reads the set of its
 *   group of columns. A twiddle costs one fused multiply-add and one swap of the real and the
 *   imaginary parts. The caller passes the conjugated table: the conjugation is in the table, not
 *   in the kernel. tw_im is not used.
 *   Any count of at least 1. The main loop takes 4 columns for each iteration; what it leaves:
 *   two columns in one 128-bit pass, and then one in a 64-bit pass.
 *   --cil-port 50: 9 of the 18 plain additions and subtractions of the data are written as fused
 *   multiply-adds by 1, fmadd(b, 1, a), which gives the same bits and runs on the multiplier
 *   ports.
 *
 * Figures, one iteration of the main loop: 4 columns
 *   register width         256 bits (ymm): 8 floats in a register, 16 registers
 *   arithmetic             14: 3 add/sub, 3 mul, 8 fused multiply-add, 0 sign flips
 *   shuffles               5
 *   loads / stores         10 / 4
 *   values alive at once   5 at most, in the order written
 *   stack, GCC 16.2 -O3    0 stores, 0 reads (whole function, widest registers)
 *
 * Made by
 *   gen_radix.exe 4 --cil-t2 --cil-port 50 --cil-bwd --isa avx2_f32 --uarch raptor_lake_avx2 --emit-c
 */
#include <immintrin.h>
#include <stddef.h>

static const __m256 _M_RE = { -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f };  /* negate re lanes: x*(+i) */
static const __m128 _M_RE_n = { -0.0f, 0.0f, -0.0f, 0.0f };  /* 128-bit tail twin (both narrow arms) */
static const __m256 _ZW0_c = { 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f };
static const __m256 _ZW0_s = { -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f };
static const __m128 _ZW1_c = { 1.0f, 1.0f, 1.0f, 1.0f };
static const __m128 _ZW1_s = { -1.0f, 1.0f, -1.0f, 1.0f };
static const __m128 _ZW2_c = { 1.0f, 1.0f };
static const __m128 _ZW2_s = { -1.0f, 1.0f };

__attribute__((target("avx2,fma")))
void radix4_z_t2_bwd_avx2_f32(
    const float * __restrict__ zin,
    const float * __restrict__ zin_unused,
    float       * __restrict__ zout,
    float       * __restrict__ zout_unused,
    const float * tw_re, const float * tw_im,
    size_t Ls, size_t Gs, size_t OLs, size_t OGs, size_t count)
{
    (void)zin_unused; (void)zout_unused; (void)tw_im; (void)Gs; (void)OGs;
    size_t k = 0;
    for (; k + 4 <= count; k += 4) {
        const float *twp = tw_re + (k / 4) * (size_t)48;
        const __m256 z0 = _mm256_loadu_ps(&zin[2*((size_t)0*Ls + k)]);
        const __m256 z1 = _mm256_loadu_ps(&zin[2*((size_t)1*Ls + k)]);
        const __m256 z2 = _mm256_loadu_ps(&zin[2*((size_t)2*Ls + k)]);
        const __m256 z3 = _mm256_loadu_ps(&zin[2*((size_t)3*Ls + k)]);
        const __m256 z4 = _mm256_fnmadd_ps(z2, _ZW0_c, z0);
        const __m256 z5 = _mm256_add_ps(z0, z2);
        const __m256 z6 = _mm256_fnmadd_ps(z3, _ZW0_c, z1);
        const __m256 z7 = _mm256_add_ps(z1, z3);
        const __m256 z9 = _mm256_fmadd_ps(z7, _ZW0_c, z5);
        const __m256 z8 = _mm256_sub_ps(z5, z7);
        const __m256 z14 = _mm256_fmadd_ps(_mm256_loadu_ps(&twp[16]), z8, _mm256_mul_ps(_mm256_loadu_ps(&twp[24]), _mm256_permute_ps(z8, 0xB1)));
        const __m256 z11 = _mm256_fnmadd_ps(_ZW0_s, _mm256_permute_ps(z6, 0xB1), z4);
        const __m256 z15 = _mm256_fmadd_ps(_mm256_loadu_ps(&twp[32]), z11, _mm256_mul_ps(_mm256_loadu_ps(&twp[40]), _mm256_permute_ps(z11, 0xB1)));
        const __m256 z12 = _mm256_fmadd_ps(_ZW0_s, _mm256_permute_ps(z6, 0xB1), z4);
        const __m256 z13 = _mm256_fmadd_ps(_mm256_loadu_ps(&twp[0]), z12, _mm256_mul_ps(_mm256_loadu_ps(&twp[8]), _mm256_permute_ps(z12, 0xB1)));
        _mm256_storeu_ps(&zout[2*((size_t)0*OLs + k)], z9);
        _mm256_storeu_ps(&zout[2*((size_t)1*OLs + k)], z13);
        _mm256_storeu_ps(&zout[2*((size_t)2*OLs + k)], z14);
        _mm256_storeu_ps(&zout[2*((size_t)3*OLs + k)], z15);
    }
    if (k + 2 <= count) {  /* FP32 tail: one 128-bit pass, 2 complex */
        const float *twp = tw_re + (k / 4) * (size_t)48 + 2 * (k % 4);
        const __m128 z0 = _mm_loadu_ps(&zin[2*((size_t)0*Ls + k)]);
        const __m128 z1 = _mm_loadu_ps(&zin[2*((size_t)1*Ls + k)]);
        const __m128 z2 = _mm_loadu_ps(&zin[2*((size_t)2*Ls + k)]);
        const __m128 z3 = _mm_loadu_ps(&zin[2*((size_t)3*Ls + k)]);
        const __m128 z4 = _mm_fnmadd_ps(z2, _ZW1_c, z0);
        const __m128 z5 = _mm_add_ps(z0, z2);
        const __m128 z6 = _mm_fnmadd_ps(z3, _ZW1_c, z1);
        const __m128 z7 = _mm_add_ps(z1, z3);
        const __m128 z9 = _mm_fmadd_ps(z7, _ZW1_c, z5);
        const __m128 z8 = _mm_sub_ps(z5, z7);
        const __m128 z14 = _mm_fmadd_ps(_mm_loadu_ps(&twp[16]), z8, _mm_mul_ps(_mm_loadu_ps(&twp[24]), _mm_permute_ps(z8, 0xB1)));
        const __m128 z11 = _mm_fnmadd_ps(_ZW1_s, _mm_permute_ps(z6, 0xB1), z4);
        const __m128 z15 = _mm_fmadd_ps(_mm_loadu_ps(&twp[32]), z11, _mm_mul_ps(_mm_loadu_ps(&twp[40]), _mm_permute_ps(z11, 0xB1)));
        const __m128 z12 = _mm_fmadd_ps(_ZW1_s, _mm_permute_ps(z6, 0xB1), z4);
        const __m128 z13 = _mm_fmadd_ps(_mm_loadu_ps(&twp[0]), z12, _mm_mul_ps(_mm_loadu_ps(&twp[8]), _mm_permute_ps(z12, 0xB1)));
        _mm_storeu_ps(&zout[2*((size_t)0*OLs + k)], z9);
        _mm_storeu_ps(&zout[2*((size_t)1*OLs + k)], z13);
        _mm_storeu_ps(&zout[2*((size_t)2*OLs + k)], z14);
        _mm_storeu_ps(&zout[2*((size_t)3*OLs + k)], z15);
        k += 2;
    }
    if (k < count) {  /* FP32 tail: one 64-bit pass, the last complex */
        const float *twp = tw_re + (k / 4) * (size_t)48 + 2 * (k % 4);
        const __m128 z0 = _mm_castsi128_ps(_mm_loadu_si64(&zin[2*((size_t)0*Ls + k)]));
        const __m128 z1 = _mm_castsi128_ps(_mm_loadu_si64(&zin[2*((size_t)1*Ls + k)]));
        const __m128 z2 = _mm_castsi128_ps(_mm_loadu_si64(&zin[2*((size_t)2*Ls + k)]));
        const __m128 z3 = _mm_castsi128_ps(_mm_loadu_si64(&zin[2*((size_t)3*Ls + k)]));
        const __m128 z4 = _mm_fnmadd_ps(z2, _ZW2_c, z0);
        const __m128 z5 = _mm_add_ps(z0, z2);
        const __m128 z6 = _mm_fnmadd_ps(z3, _ZW2_c, z1);
        const __m128 z7 = _mm_add_ps(z1, z3);
        const __m128 z9 = _mm_fmadd_ps(z7, _ZW2_c, z5);
        const __m128 z8 = _mm_sub_ps(z5, z7);
        const __m128 z14 = _mm_fmadd_ps(_mm_castsi128_ps(_mm_loadu_si64(&twp[16])), z8, _mm_mul_ps(_mm_castsi128_ps(_mm_loadu_si64(&twp[24])), _mm_permute_ps(z8, 0xB1)));
        const __m128 z11 = _mm_fnmadd_ps(_ZW2_s, _mm_permute_ps(z6, 0xB1), z4);
        const __m128 z15 = _mm_fmadd_ps(_mm_castsi128_ps(_mm_loadu_si64(&twp[32])), z11, _mm_mul_ps(_mm_castsi128_ps(_mm_loadu_si64(&twp[40])), _mm_permute_ps(z11, 0xB1)));
        const __m128 z12 = _mm_fmadd_ps(_ZW2_s, _mm_permute_ps(z6, 0xB1), z4);
        const __m128 z13 = _mm_fmadd_ps(_mm_castsi128_ps(_mm_loadu_si64(&twp[0])), z12, _mm_mul_ps(_mm_castsi128_ps(_mm_loadu_si64(&twp[8])), _mm_permute_ps(z12, 0xB1)));
        _mm_storel_pi((__m64 *)&zout[2*((size_t)0*OLs + k)], z9);
        _mm_storel_pi((__m64 *)&zout[2*((size_t)1*OLs + k)], z13);
        _mm_storel_pi((__m64 *)&zout[2*((size_t)2*OLs + k)], z14);
        _mm_storel_pi((__m64 *)&zout[2*((size_t)3*OLs + k)], z15);
    }
}
