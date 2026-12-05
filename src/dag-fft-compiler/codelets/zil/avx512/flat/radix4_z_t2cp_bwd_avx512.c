/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix4_z_t2cp_bwd_avx512 - one backward stage of radix 4, in place, with one twiddle for each
 * leg and group.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   One call is one stage, in place, over OGs groups that stand Gs apart. For group d the 4 legs
 *   start at zin + 2*(l*Ls + d*Gs), l = 0..3, and `count` is the number of adjacent columns of a
 *   group. The backward DFT of the legs is taken, and then output p, for p = 1..3, is multiplied
 *   by its twiddle. Output p goes to the place of leg p. The backward DFT is not normalized. A
 *   column chain of a 2D plan passes the digits of its stage as the groups, with Gs the distance
 *   between two rows; the flat chain passes its blocks.
 *   tw_re holds, for each group d and each leg 1..3, one record [c, s] of two doubles: the
 *   twiddle c + i s, which the kernel broadcasts to all the columns. The caller builds the table,
 *   conjugated, and runs the stages of a chain in reverse. tw_im is not used.
 *   Any count of at least 1, for each group. The main loop takes 4 columns for each iteration;
 *   what it leaves: three columns in one masked 512-bit pass; otherwise two in one 256-bit pass,
 *   and then one in a 128-bit pass.
 *
 * Figures, one iteration of the main loop: 4 columns
 *   register width         512 bits (zmm): 8 doubles in a register, 32 registers
 *   arithmetic             14: 6 add/sub, 3 mul, 5 fused multiply-add, 0 sign flips
 *   shuffles               5
 *   loads / stores         4 / 4, and 6 broadcasts of a scalar
 *   values alive at once   5 at most, in the order written
 *   stack, GCC 16.2 -O3    0 stores, 0 reads (whole function, widest registers)
 *
 * Made by
 *   gen_radix.exe 4 --cil-t2cp --cil-bwd --isa avx512 --uarch sapphire_rapids_avx512 --emit-c
 */
#include <immintrin.h>
#include <stddef.h>

static const __m512d _M_RE = { -0.0, 0.0, -0.0, 0.0, -0.0, 0.0, -0.0, 0.0 };  /* negate re lanes: x*(+i) */
static const __m128d _M_RE_n = { -0.0, 0.0 };  /* tail twin */
static const __m256d _M_RE_y = { -0.0, 0.0, -0.0, 0.0 };  /* ymm tail twin */
static const __m512d _ZW0_c = { 1, 1, 1, 1, 1, 1, 1, 1 };
static const __m512d _ZW0_s = { -1, 1, -1, 1, -1, 1, -1, 1 };
static const __m256d _ZW1_c = { 1, 1, 1, 1 };
static const __m256d _ZW1_s = { -1, 1, -1, 1 };
static const __m128d _ZW2_c = { 1, 1 };
static const __m128d _ZW2_s = { -1, 1 };

__attribute__((target("avx512f,avx512dq,avx512vl,fma")))
void radix4_z_t2cp_bwd_avx512(
    const double *            zin,
    const double *            zin_unused,
    double       *            zout,
    double       *            zout_unused,
    const double * tw_re, const double * tw_im,
    size_t Ls, size_t Gs, size_t OLs, size_t OGs, size_t count)
{
    (void)zin_unused; (void)zout_unused; (void)tw_im;
    const double *twp = tw_re;
    for (size_t d = 0; d < OGs; d++) {
    size_t k = 0;
    for (; k + 4 <= count; k += 4) {
        const __m512d z0 = _mm512_loadu_pd(&zin[2*((size_t)0*Ls + k)]);
        const __m512d z1 = _mm512_loadu_pd(&zin[2*((size_t)1*Ls + k)]);
        const __m512d z2 = _mm512_loadu_pd(&zin[2*((size_t)2*Ls + k)]);
        const __m512d z3 = _mm512_loadu_pd(&zin[2*((size_t)3*Ls + k)]);
        const __m512d z4 = _mm512_sub_pd(z0, z2);
        const __m512d z5 = _mm512_add_pd(z0, z2);
        const __m512d z6 = _mm512_sub_pd(z1, z3);
        const __m512d z7 = _mm512_add_pd(z1, z3);
        const __m512d z9 = _mm512_add_pd(z5, z7);
        const __m512d z8 = _mm512_sub_pd(z5, z7);
        const __m512d z14 = _mm512_fmaddsub_pd(z8, _mm512_set1_pd(twp[2]), _mm512_mul_pd(_mm512_set1_pd(twp[3]), _mm512_permute_pd(z8, 0x55)));
        const __m512d z11 = _mm512_fnmadd_pd(_ZW0_s, _mm512_permute_pd(z6, 0x55), z4);
        const __m512d z15 = _mm512_fmaddsub_pd(z11, _mm512_set1_pd(twp[4]), _mm512_mul_pd(_mm512_set1_pd(twp[5]), _mm512_permute_pd(z11, 0x55)));
        const __m512d z12 = _mm512_fmadd_pd(_ZW0_s, _mm512_permute_pd(z6, 0x55), z4);
        const __m512d z13 = _mm512_fmaddsub_pd(z12, _mm512_set1_pd(twp[0]), _mm512_mul_pd(_mm512_set1_pd(twp[1]), _mm512_permute_pd(z12, 0x55)));
        _mm512_storeu_pd(&zout[2*((size_t)0*OLs + k)], z9);
        _mm512_storeu_pd(&zout[2*((size_t)1*OLs + k)], z13);
        _mm512_storeu_pd(&zout[2*((size_t)2*OLs + k)], z14);
        _mm512_storeu_pd(&zout[2*((size_t)3*OLs + k)], z15);
    }
    if (count - k == 3) {  /* 3 leftover complex: ONE k-masked zmm pass (policy.h L10) */
        const __mmask8 _tm = (__mmask8)((1u << (2u * (unsigned)(count - k))) - 1u);
        const __m512d z0 = _mm512_maskz_loadu_pd(_tm, &zin[2*((size_t)0*Ls + k)]);
        const __m512d z1 = _mm512_maskz_loadu_pd(_tm, &zin[2*((size_t)1*Ls + k)]);
        const __m512d z2 = _mm512_maskz_loadu_pd(_tm, &zin[2*((size_t)2*Ls + k)]);
        const __m512d z3 = _mm512_maskz_loadu_pd(_tm, &zin[2*((size_t)3*Ls + k)]);
        const __m512d z4 = _mm512_sub_pd(z0, z2);
        const __m512d z5 = _mm512_add_pd(z0, z2);
        const __m512d z6 = _mm512_sub_pd(z1, z3);
        const __m512d z7 = _mm512_add_pd(z1, z3);
        const __m512d z9 = _mm512_add_pd(z5, z7);
        const __m512d z8 = _mm512_sub_pd(z5, z7);
        const __m512d z14 = _mm512_fmaddsub_pd(z8, _mm512_set1_pd(twp[2]), _mm512_mul_pd(_mm512_set1_pd(twp[3]), _mm512_permute_pd(z8, 0x55)));
        const __m512d z11 = _mm512_fnmadd_pd(_ZW0_s, _mm512_permute_pd(z6, 0x55), z4);
        const __m512d z15 = _mm512_fmaddsub_pd(z11, _mm512_set1_pd(twp[4]), _mm512_mul_pd(_mm512_set1_pd(twp[5]), _mm512_permute_pd(z11, 0x55)));
        const __m512d z12 = _mm512_fmadd_pd(_ZW0_s, _mm512_permute_pd(z6, 0x55), z4);
        const __m512d z13 = _mm512_fmaddsub_pd(z12, _mm512_set1_pd(twp[0]), _mm512_mul_pd(_mm512_set1_pd(twp[1]), _mm512_permute_pd(z12, 0x55)));
        _mm512_mask_storeu_pd(&zout[2*((size_t)0*OLs + k)], _tm, z9);
        _mm512_mask_storeu_pd(&zout[2*((size_t)1*OLs + k)], _tm, z13);
        _mm512_mask_storeu_pd(&zout[2*((size_t)2*OLs + k)], _tm, z14);
        _mm512_mask_storeu_pd(&zout[2*((size_t)3*OLs + k)], _tm, z15);
        k = count;
    }
    if (k + 2 <= count) {  /* ladder: ymm pass, 2 complex */
        const __m256d z0 = _mm256_loadu_pd(&zin[2*((size_t)0*Ls + k)]);
        const __m256d z1 = _mm256_loadu_pd(&zin[2*((size_t)1*Ls + k)]);
        const __m256d z2 = _mm256_loadu_pd(&zin[2*((size_t)2*Ls + k)]);
        const __m256d z3 = _mm256_loadu_pd(&zin[2*((size_t)3*Ls + k)]);
        const __m256d z4 = _mm256_sub_pd(z0, z2);
        const __m256d z5 = _mm256_add_pd(z0, z2);
        const __m256d z6 = _mm256_sub_pd(z1, z3);
        const __m256d z7 = _mm256_add_pd(z1, z3);
        const __m256d z9 = _mm256_add_pd(z5, z7);
        const __m256d z8 = _mm256_sub_pd(z5, z7);
        const __m256d z14 = _mm256_fmaddsub_pd(z8, _mm256_set1_pd(twp[2]), _mm256_mul_pd(_mm256_set1_pd(twp[3]), _mm256_permute_pd(z8, 0x5)));
        const __m256d z11 = _mm256_fnmadd_pd(_ZW1_s, _mm256_permute_pd(z6, 0x5), z4);
        const __m256d z15 = _mm256_fmaddsub_pd(z11, _mm256_set1_pd(twp[4]), _mm256_mul_pd(_mm256_set1_pd(twp[5]), _mm256_permute_pd(z11, 0x5)));
        const __m256d z12 = _mm256_fmadd_pd(_ZW1_s, _mm256_permute_pd(z6, 0x5), z4);
        const __m256d z13 = _mm256_fmaddsub_pd(z12, _mm256_set1_pd(twp[0]), _mm256_mul_pd(_mm256_set1_pd(twp[1]), _mm256_permute_pd(z12, 0x5)));
        _mm256_storeu_pd(&zout[2*((size_t)0*OLs + k)], z9);
        _mm256_storeu_pd(&zout[2*((size_t)1*OLs + k)], z13);
        _mm256_storeu_pd(&zout[2*((size_t)2*OLs + k)], z14);
        _mm256_storeu_pd(&zout[2*((size_t)3*OLs + k)], z15);
        k += 2;
    }
    if (k < count) {  /* ladder: xmm pass, 1 complex */
        const __m128d z0 = _mm_loadu_pd(&zin[2*((size_t)0*Ls + k)]);
        const __m128d z1 = _mm_loadu_pd(&zin[2*((size_t)1*Ls + k)]);
        const __m128d z2 = _mm_loadu_pd(&zin[2*((size_t)2*Ls + k)]);
        const __m128d z3 = _mm_loadu_pd(&zin[2*((size_t)3*Ls + k)]);
        const __m128d z4 = _mm_sub_pd(z0, z2);
        const __m128d z5 = _mm_add_pd(z0, z2);
        const __m128d z6 = _mm_sub_pd(z1, z3);
        const __m128d z7 = _mm_add_pd(z1, z3);
        const __m128d z9 = _mm_add_pd(z5, z7);
        const __m128d z8 = _mm_sub_pd(z5, z7);
        const __m128d z14 = _mm_fmaddsub_pd(z8, _mm_set1_pd(twp[2]), _mm_mul_pd(_mm_set1_pd(twp[3]), _mm_permute_pd(z8, 0x1)));
        const __m128d z11 = _mm_fnmadd_pd(_ZW2_s, _mm_permute_pd(z6, 0x1), z4);
        const __m128d z15 = _mm_fmaddsub_pd(z11, _mm_set1_pd(twp[4]), _mm_mul_pd(_mm_set1_pd(twp[5]), _mm_permute_pd(z11, 0x1)));
        const __m128d z12 = _mm_fmadd_pd(_ZW2_s, _mm_permute_pd(z6, 0x1), z4);
        const __m128d z13 = _mm_fmaddsub_pd(z12, _mm_set1_pd(twp[0]), _mm_mul_pd(_mm_set1_pd(twp[1]), _mm_permute_pd(z12, 0x1)));
        _mm_storeu_pd(&zout[2*((size_t)0*OLs + k)], z9);
        _mm_storeu_pd(&zout[2*((size_t)1*OLs + k)], z13);
        _mm_storeu_pd(&zout[2*((size_t)2*OLs + k)], z14);
        _mm_storeu_pd(&zout[2*((size_t)3*OLs + k)], z15);
    }
    twp += 6;
    zin += 2 * Gs;
    zout += 2 * Gs;
    }
}
