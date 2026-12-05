/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix4_z_t2c_bwd_avx2_f32 - one backward stage of radix 4, in place, with one twiddle for each
 * leg and group.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   One call is one stage, in place, over OGs groups that stand Gs apart. For group d the 4 legs
 *   start at zin + 2*(l*Ls + d*Gs), l = 0..3, and `count` is the number of adjacent columns of a
 *   group. Leg l, for l = 1..3, is multiplied by its twiddle, and then the backward DFT of the
 *   legs is taken. Output p goes to the place of leg p. The backward DFT is not normalized. A
 *   column chain of a 2D plan passes the digits of its stage as the groups, with Gs the distance
 *   between two rows; the flat chain passes its blocks.
 *   tw_re holds, for each group d and each leg 1..3, one record [c, s] of two floats: the twiddle
 *   c + i s, which the kernel broadcasts to all the columns. The caller builds the table,
 *   conjugated, and runs the stages of a chain in reverse. tw_im is not used.
 *   Any count of at least 1, for each group. The main loop takes 4 columns for each iteration;
 *   what it leaves: two columns in one 128-bit pass, and then one in a 64-bit pass.
 *
 * Figures, one iteration of the main loop: 4 columns
 *   register width         256 bits (ymm): 8 floats in a register, 16 registers
 *   arithmetic             14: 6 add/sub, 3 mul, 5 fused multiply-add, 0 sign flips
 *   shuffles               5
 *   loads / stores         4 / 4, and 6 broadcasts of a scalar
 *   values alive at once   5 at most, in the order written
 *   stack, GCC 16.2 -O3    0 stores, 0 reads (whole function, widest registers)
 *
 * Made by
 *   gen_radix.exe 4 --cil-t2c --cil-bwd --isa avx2_f32 --uarch raptor_lake_avx2 --emit-c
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
void radix4_z_t2c_bwd_avx2_f32(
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
        const __m256 z5 = _mm256_loadu_ps(&zin[2*((size_t)3*Ls + k)]);
        const __m256 z2 = _mm256_fmaddsub_ps(z1, _mm256_set1_ps(twp[0]), _mm256_mul_ps(_mm256_set1_ps(twp[1]), _mm256_permute_ps(z1, 0xB1)));
        const __m256 z4 = _mm256_fmaddsub_ps(z3, _mm256_set1_ps(twp[2]), _mm256_mul_ps(_mm256_set1_ps(twp[3]), _mm256_permute_ps(z3, 0xB1)));
        const __m256 z7 = _mm256_sub_ps(z0, z4);
        const __m256 z8 = _mm256_add_ps(z0, z4);
        const __m256 z6 = _mm256_fmaddsub_ps(z5, _mm256_set1_ps(twp[4]), _mm256_mul_ps(_mm256_set1_ps(twp[5]), _mm256_permute_ps(z5, 0xB1)));
        const __m256 z9 = _mm256_sub_ps(z2, z6);
        const __m256 z10 = _mm256_add_ps(z2, z6);
        const __m256 z11 = _mm256_sub_ps(z8, z10);
        const __m256 z12 = _mm256_add_ps(z8, z10);
        const __m256 z14 = _mm256_fnmadd_ps(_ZW0_s, _mm256_permute_ps(z9, 0xB1), z7);
        const __m256 z15 = _mm256_fmadd_ps(_ZW0_s, _mm256_permute_ps(z9, 0xB1), z7);
        _mm256_storeu_ps(&zout[2*((size_t)0*OLs + k)], z12);
        _mm256_storeu_ps(&zout[2*((size_t)1*OLs + k)], z15);
        _mm256_storeu_ps(&zout[2*((size_t)2*OLs + k)], z11);
        _mm256_storeu_ps(&zout[2*((size_t)3*OLs + k)], z14);
    }
    if (k + 2 <= count) {  /* FP32 tail: one 128-bit pass, 2 complex */
        const __m128 z0 = _mm_loadu_ps(&zin[2*((size_t)0*Ls + k)]);
        const __m128 z1 = _mm_loadu_ps(&zin[2*((size_t)1*Ls + k)]);
        const __m128 z3 = _mm_loadu_ps(&zin[2*((size_t)2*Ls + k)]);
        const __m128 z5 = _mm_loadu_ps(&zin[2*((size_t)3*Ls + k)]);
        const __m128 z2 = _mm_fmaddsub_ps(z1, _mm_set1_ps(twp[0]), _mm_mul_ps(_mm_set1_ps(twp[1]), _mm_permute_ps(z1, 0xB1)));
        const __m128 z4 = _mm_fmaddsub_ps(z3, _mm_set1_ps(twp[2]), _mm_mul_ps(_mm_set1_ps(twp[3]), _mm_permute_ps(z3, 0xB1)));
        const __m128 z7 = _mm_sub_ps(z0, z4);
        const __m128 z8 = _mm_add_ps(z0, z4);
        const __m128 z6 = _mm_fmaddsub_ps(z5, _mm_set1_ps(twp[4]), _mm_mul_ps(_mm_set1_ps(twp[5]), _mm_permute_ps(z5, 0xB1)));
        const __m128 z9 = _mm_sub_ps(z2, z6);
        const __m128 z10 = _mm_add_ps(z2, z6);
        const __m128 z11 = _mm_sub_ps(z8, z10);
        const __m128 z12 = _mm_add_ps(z8, z10);
        const __m128 z14 = _mm_fnmadd_ps(_ZW1_s, _mm_permute_ps(z9, 0xB1), z7);
        const __m128 z15 = _mm_fmadd_ps(_ZW1_s, _mm_permute_ps(z9, 0xB1), z7);
        _mm_storeu_ps(&zout[2*((size_t)0*OLs + k)], z12);
        _mm_storeu_ps(&zout[2*((size_t)1*OLs + k)], z15);
        _mm_storeu_ps(&zout[2*((size_t)2*OLs + k)], z11);
        _mm_storeu_ps(&zout[2*((size_t)3*OLs + k)], z14);
        k += 2;
    }
    if (k < count) {  /* FP32 tail: one 64-bit pass, the last complex */
        const __m128 z0 = _mm_castsi128_ps(_mm_loadu_si64(&zin[2*((size_t)0*Ls + k)]));
        const __m128 z1 = _mm_castsi128_ps(_mm_loadu_si64(&zin[2*((size_t)1*Ls + k)]));
        const __m128 z3 = _mm_castsi128_ps(_mm_loadu_si64(&zin[2*((size_t)2*Ls + k)]));
        const __m128 z5 = _mm_castsi128_ps(_mm_loadu_si64(&zin[2*((size_t)3*Ls + k)]));
        const __m128 z2 = _mm_fmaddsub_ps(z1, _mm_set1_ps(twp[0]), _mm_mul_ps(_mm_set1_ps(twp[1]), _mm_permute_ps(z1, 0xB1)));
        const __m128 z4 = _mm_fmaddsub_ps(z3, _mm_set1_ps(twp[2]), _mm_mul_ps(_mm_set1_ps(twp[3]), _mm_permute_ps(z3, 0xB1)));
        const __m128 z7 = _mm_sub_ps(z0, z4);
        const __m128 z8 = _mm_add_ps(z0, z4);
        const __m128 z6 = _mm_fmaddsub_ps(z5, _mm_set1_ps(twp[4]), _mm_mul_ps(_mm_set1_ps(twp[5]), _mm_permute_ps(z5, 0xB1)));
        const __m128 z9 = _mm_sub_ps(z2, z6);
        const __m128 z10 = _mm_add_ps(z2, z6);
        const __m128 z11 = _mm_sub_ps(z8, z10);
        const __m128 z12 = _mm_add_ps(z8, z10);
        const __m128 z14 = _mm_fnmadd_ps(_ZW2_s, _mm_permute_ps(z9, 0xB1), z7);
        const __m128 z15 = _mm_fmadd_ps(_ZW2_s, _mm_permute_ps(z9, 0xB1), z7);
        _mm_storel_pi((__m64 *)&zout[2*((size_t)0*OLs + k)], z12);
        _mm_storel_pi((__m64 *)&zout[2*((size_t)1*OLs + k)], z15);
        _mm_storel_pi((__m64 *)&zout[2*((size_t)2*OLs + k)], z11);
        _mm_storel_pi((__m64 *)&zout[2*((size_t)3*OLs + k)], z14);
    }
    twp += 6;
    zin += 2 * Gs;
    zout += 2 * Gs;
    }
}
