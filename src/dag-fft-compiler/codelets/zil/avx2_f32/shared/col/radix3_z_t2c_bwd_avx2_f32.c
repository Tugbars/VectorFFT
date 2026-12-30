/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix3_z_t2c_bwd_avx2_f32 - one backward stage of radix 3, in place, with one twiddle for each
 * leg and group.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   One call is one stage, in place, over OGs groups that stand Gs apart. For group d the 3 legs
 *   start at zin + 2*(l*Ls + d*Gs), l = 0..2, and `count` is the number of adjacent columns of a
 *   group. Leg l, for l = 1..2, is multiplied by its twiddle, and then the backward DFT of the
 *   legs is taken. Output p goes to the place of leg p. The backward DFT is not normalized. A
 *   column chain of a 2D plan passes the digits of its stage as the groups, with Gs the distance
 *   between two rows; the flat chain passes its blocks.
 *   tw_re holds, for each group d and each leg 1..2, one record [c, s] of two floats: the twiddle
 *   c + i s, which the kernel broadcasts to all the columns. The caller builds the table,
 *   conjugated, and runs the stages of a chain in reverse. tw_im is not used.
 *   Any count of at least 1, for each group. The main loop takes 4 columns for each iteration;
 *   what it leaves: two columns in one 128-bit pass, and then one in a 64-bit pass.
 *
 * Figures, one iteration of the main loop: 4 columns
 *   register width         256 bits (ymm): 8 floats in a register, 16 registers
 *   arithmetic             12: 5 add/sub, 3 mul, 3 fused multiply-add, 1 sign flip
 *   shuffles               3
 *   loads / stores         3 / 3, and 4 broadcasts of a scalar
 *   values alive at once   4 at most, in the order written
 *   stack, compiler        not measured for this code
 *
 * Made by
 *   gen_radix.exe 3 --cil-t2c --cil-bwd --isa avx2_f32 --uarch raptor_lake_avx2 --emit-c
 */
#include <immintrin.h>
#include <stddef.h>

static const __m256 _M_RE = { -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f };  /* negate re lanes: x*(+i) */
static const __m128 _M_RE_n = { -0.0f, 0.0f, -0.0f, 0.0f };  /* 128-bit tail twin (both narrow arms) */
static const __m256 _ZW0_c = { 0.866025388f, 0.866025388f, 0.866025388f, 0.866025388f, 0.866025388f, 0.866025388f, 0.866025388f, 0.866025388f };
static const __m256 _ZW0_s = { -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f };
static const __m128 _ZW1_c = { 0.866025388f, 0.866025388f, 0.866025388f, 0.866025388f };
static const __m128 _ZW1_s = { -0.0f, 0.0f, -0.0f, 0.0f };
static const __m128 _ZW2_c = { 0.866025388f, 0.866025388f };
static const __m128 _ZW2_s = { -0.0f, 0.0f };

__attribute__((target("avx2,fma")))
void radix3_z_t2c_bwd_avx2_f32(
    const float *            zin,
    const float *            zin_unused,
    float       *            zout,
    float       *            zout_unused,
    const float * tw_re, const float * tw_im,
    size_t Ls, size_t Gs, size_t OLs, size_t OGs, size_t count)
{
    (void)zin_unused; (void)zout_unused; (void)tw_im;
    const float *twp = tw_re;
    for (size_t d = 0; d < OGs; d++) {
    size_t k = 0;
    for (; k + 4 <= count; k += 4) {
        const __m256 z0 = _mm256_loadu_ps(&zin[2*((size_t)0*Ls + k)]);
        const __m256 z1 = _mm256_loadu_ps(&zin[2*((size_t)1*Ls + k)]);
        const __m256 z3 = _mm256_loadu_ps(&zin[2*((size_t)2*Ls + k)]);
        const __m256 z2 = _mm256_fmaddsub_ps(z1, _mm256_set1_ps(twp[0]), _mm256_mul_ps(_mm256_set1_ps(twp[1]), _mm256_permute_ps(z1, 0xB1)));
        const __m256 z4 = _mm256_fmaddsub_ps(z3, _mm256_set1_ps(twp[2]), _mm256_mul_ps(_mm256_set1_ps(twp[3]), _mm256_permute_ps(z3, 0xB1)));
        const __m256 z6 = _mm256_sub_ps(z2, z4);
        const __m256 z5 = _mm256_add_ps(z2, z4);
        const __m256 z8 = _mm256_add_ps(z0, z5);
        const __m256 z7 = _mm256_xor_ps(_mm256_permute_ps(z6, 0xB1), _M_RE);
        const __m256 z9 = _mm256_fnmadd_ps(_mm256_set1_ps(0.5f), z5, z0);
        const __m256 z10 = _mm256_mul_ps(_ZW0_c, z7);
        const __m256 z11 = _mm256_sub_ps(z9, z10);
        const __m256 z12 = _mm256_add_ps(z9, z10);
        _mm256_storeu_ps(&zout[2*((size_t)0*OLs + k)], z8);
        _mm256_storeu_ps(&zout[2*((size_t)1*OLs + k)], z12);
        _mm256_storeu_ps(&zout[2*((size_t)2*OLs + k)], z11);
    }
    if (k + 2 <= count) {  /* FP32 tail: one 128-bit pass, 2 complex */
        const __m128 z0 = _mm_loadu_ps(&zin[2*((size_t)0*Ls + k)]);
        const __m128 z1 = _mm_loadu_ps(&zin[2*((size_t)1*Ls + k)]);
        const __m128 z3 = _mm_loadu_ps(&zin[2*((size_t)2*Ls + k)]);
        const __m128 z2 = _mm_fmaddsub_ps(z1, _mm_set1_ps(twp[0]), _mm_mul_ps(_mm_set1_ps(twp[1]), _mm_permute_ps(z1, 0xB1)));
        const __m128 z4 = _mm_fmaddsub_ps(z3, _mm_set1_ps(twp[2]), _mm_mul_ps(_mm_set1_ps(twp[3]), _mm_permute_ps(z3, 0xB1)));
        const __m128 z6 = _mm_sub_ps(z2, z4);
        const __m128 z5 = _mm_add_ps(z2, z4);
        const __m128 z8 = _mm_add_ps(z0, z5);
        const __m128 z7 = _mm_xor_ps(_mm_permute_ps(z6, 0xB1), _M_RE_n);
        const __m128 z9 = _mm_fnmadd_ps(_mm_set1_ps(0.5f), z5, z0);
        const __m128 z10 = _mm_mul_ps(_ZW1_c, z7);
        const __m128 z11 = _mm_sub_ps(z9, z10);
        const __m128 z12 = _mm_add_ps(z9, z10);
        _mm_storeu_ps(&zout[2*((size_t)0*OLs + k)], z8);
        _mm_storeu_ps(&zout[2*((size_t)1*OLs + k)], z12);
        _mm_storeu_ps(&zout[2*((size_t)2*OLs + k)], z11);
        k += 2;
    }
    if (k < count) {  /* FP32 tail: one 64-bit pass, the last complex */
        const __m128 z0 = _mm_castsi128_ps(_mm_loadu_si64(&zin[2*((size_t)0*Ls + k)]));
        const __m128 z1 = _mm_castsi128_ps(_mm_loadu_si64(&zin[2*((size_t)1*Ls + k)]));
        const __m128 z3 = _mm_castsi128_ps(_mm_loadu_si64(&zin[2*((size_t)2*Ls + k)]));
        const __m128 z2 = _mm_fmaddsub_ps(z1, _mm_set1_ps(twp[0]), _mm_mul_ps(_mm_set1_ps(twp[1]), _mm_permute_ps(z1, 0xB1)));
        const __m128 z4 = _mm_fmaddsub_ps(z3, _mm_set1_ps(twp[2]), _mm_mul_ps(_mm_set1_ps(twp[3]), _mm_permute_ps(z3, 0xB1)));
        const __m128 z6 = _mm_sub_ps(z2, z4);
        const __m128 z5 = _mm_add_ps(z2, z4);
        const __m128 z8 = _mm_add_ps(z0, z5);
        const __m128 z7 = _mm_xor_ps(_mm_permute_ps(z6, 0xB1), _M_RE_n);
        const __m128 z9 = _mm_fnmadd_ps(_mm_set1_ps(0.5f), z5, z0);
        const __m128 z10 = _mm_mul_ps(_ZW2_c, z7);
        const __m128 z11 = _mm_sub_ps(z9, z10);
        const __m128 z12 = _mm_add_ps(z9, z10);
        _mm_storel_pi((__m64 *)&zout[2*((size_t)0*OLs + k)], z8);
        _mm_storel_pi((__m64 *)&zout[2*((size_t)1*OLs + k)], z12);
        _mm_storel_pi((__m64 *)&zout[2*((size_t)2*OLs + k)], z11);
    }
    twp += 4;
    zin += 2 * Gs;
    zout += 2 * Gs;
    }
}
