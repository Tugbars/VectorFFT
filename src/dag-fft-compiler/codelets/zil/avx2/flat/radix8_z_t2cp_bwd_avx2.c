/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix8_z_t2cp_bwd_avx2 - one backward stage of radix 8, in place, with one twiddle for each leg
 * and group.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   One call is one stage, in place, over OGs groups that stand Gs apart. For group d the 8 legs
 *   start at zin + 2*(l*Ls + d*Gs), l = 0..7, and `count` is the number of adjacent columns of a
 *   group. The backward DFT of the legs is taken, and then output p, for p = 1..7, is multiplied
 *   by its twiddle. Output p goes to the place of leg p. The backward DFT is not normalized. A
 *   column chain of a 2D plan passes the digits of its stage as the groups, with Gs the distance
 *   between two rows; the flat chain passes its blocks.
 *   tw_re holds, for each group d and each leg 1..7, one record [c, s] of two doubles: the
 *   twiddle c + i s, which the kernel broadcasts to all the columns. The caller builds the table,
 *   conjugated, and runs the stages of a chain in reverse. tw_im is not used.
 *   Any count of at least 1, for each group. The main loop takes 2 columns for each iteration;
 *   what it leaves: one column at a time in 128-bit vectors.
 *
 * Figures, one iteration of the main loop: 2 columns
 *   register width         256 bits (ymm): 4 doubles in a register, 16 registers
 *   arithmetic             41: 15 add/sub, 7 mul, 18 fused multiply-add, 1 sign flip
 *   shuffles               15
 *   loads / stores         8 / 8, and 14 broadcasts of a scalar
 *   values alive at once   10 at most, in the order written
 *   stack, GCC 16.2 -O3    0 stores, 0 reads (whole function, widest registers)
 *
 * Made by
 *   gen_radix.exe 8 --cil-t2cp --cil-bwd --isa avx2 --uarch raptor_lake_avx2 --emit-c
 */
#include <immintrin.h>
#include <stddef.h>

static const __m256d _M_RE = { -0.0, 0.0, -0.0, 0.0 };  /* negate re lanes: x*(+i) */
static const __m128d _M_RE_n = { -0.0, 0.0 };  /* tail twin */
static const __m256d _ZW0_c = { 1, 1, 1, 1 };
static const __m256d _ZW0_s = { -1, 1, -1, 1 };
static const __m128d _ZW1_c = { 1, 1 };
static const __m128d _ZW1_s = { -1, 1 };

__attribute__((target("avx2,fma")))
void radix8_z_t2cp_bwd_avx2(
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
    for (; k + 2 <= count; k += 2) {
        const __m256d z0 = _mm256_loadu_pd(&zin[2*((size_t)0*Ls + k)]);
        const __m256d z1 = _mm256_loadu_pd(&zin[2*((size_t)1*Ls + k)]);
        const __m256d z2 = _mm256_loadu_pd(&zin[2*((size_t)2*Ls + k)]);
        const __m256d z3 = _mm256_loadu_pd(&zin[2*((size_t)3*Ls + k)]);
        const __m256d z4 = _mm256_loadu_pd(&zin[2*((size_t)4*Ls + k)]);
        const __m256d z5 = _mm256_loadu_pd(&zin[2*((size_t)5*Ls + k)]);
        const __m256d z6 = _mm256_loadu_pd(&zin[2*((size_t)6*Ls + k)]);
        const __m256d z7 = _mm256_loadu_pd(&zin[2*((size_t)7*Ls + k)]);
        const __m256d z8 = _mm256_sub_pd(z0, z4);
        const __m256d z9 = _mm256_add_pd(z0, z4);
        const __m256d z17 = _mm256_sub_pd(z1, z5);
        const __m256d z18 = _mm256_add_pd(z1, z5);
        const __m256d z10 = _mm256_sub_pd(z2, z6);
        const __m256d z11 = _mm256_add_pd(z2, z6);
        const __m256d z12 = _mm256_sub_pd(z9, z11);
        const __m256d z13 = _mm256_add_pd(z9, z11);
        const __m256d z15 = _mm256_fnmadd_pd(_ZW0_s, _mm256_permute_pd(z10, 0x5), z8);
        const __m256d z16 = _mm256_fmadd_pd(_ZW0_s, _mm256_permute_pd(z10, 0x5), z8);
        const __m256d z19 = _mm256_sub_pd(z3, z7);
        const __m256d z20 = _mm256_add_pd(z3, z7);
        const __m256d z24 = _mm256_fnmadd_pd(_ZW0_s, _mm256_permute_pd(z19, 0x5), z17);
        const __m256d z25 = _mm256_fmadd_pd(_ZW0_s, _mm256_permute_pd(z19, 0x5), z17);
        const __m256d z21 = _mm256_sub_pd(z18, z20);
        const __m256d z35 = _mm256_xor_pd(_mm256_permute_pd(z24, 0x5), _M_RE);
        const __m256d z22 = _mm256_add_pd(z18, z20);
        const __m256d z27 = _mm256_add_pd(z13, z22);
        const __m256d z29 = _mm256_fmadd_pd(_ZW0_s, _mm256_permute_pd(z25, 0x5), z25);
        const __m256d z36 = _mm256_sub_pd(z35, z24);
        const __m256d z26 = _mm256_sub_pd(z13, z22);
        const __m256d z42 = _mm256_fmaddsub_pd(z26, _mm256_set1_pd(twp[6]), _mm256_mul_pd(_mm256_set1_pd(twp[7]), _mm256_permute_pd(z26, 0x5)));
        const __m256d z30 = _mm256_fnmadd_pd(_mm256_set1_pd(0.70710678118654757), z29, z16);
        const __m256d z43 = _mm256_fmaddsub_pd(z30, _mm256_set1_pd(twp[8]), _mm256_mul_pd(_mm256_set1_pd(twp[9]), _mm256_permute_pd(z30, 0x5)));
        const __m256d z31 = _mm256_fmadd_pd(_mm256_set1_pd(0.70710678118654757), z29, z16);
        const __m256d z39 = _mm256_fmaddsub_pd(z31, _mm256_set1_pd(twp[0]), _mm256_mul_pd(_mm256_set1_pd(twp[1]), _mm256_permute_pd(z31, 0x5)));
        const __m256d z33 = _mm256_fnmadd_pd(_ZW0_s, _mm256_permute_pd(z21, 0x5), z12);
        const __m256d z44 = _mm256_fmaddsub_pd(z33, _mm256_set1_pd(twp[10]), _mm256_mul_pd(_mm256_set1_pd(twp[11]), _mm256_permute_pd(z33, 0x5)));
        const __m256d z34 = _mm256_fmadd_pd(_ZW0_s, _mm256_permute_pd(z21, 0x5), z12);
        const __m256d z40 = _mm256_fmaddsub_pd(z34, _mm256_set1_pd(twp[2]), _mm256_mul_pd(_mm256_set1_pd(twp[3]), _mm256_permute_pd(z34, 0x5)));
        const __m256d z37 = _mm256_fnmadd_pd(_mm256_set1_pd(0.70710678118654757), z36, z15);
        const __m256d z45 = _mm256_fmaddsub_pd(z37, _mm256_set1_pd(twp[12]), _mm256_mul_pd(_mm256_set1_pd(twp[13]), _mm256_permute_pd(z37, 0x5)));
        const __m256d z38 = _mm256_fmadd_pd(_mm256_set1_pd(0.70710678118654757), z36, z15);
        const __m256d z41 = _mm256_fmaddsub_pd(z38, _mm256_set1_pd(twp[4]), _mm256_mul_pd(_mm256_set1_pd(twp[5]), _mm256_permute_pd(z38, 0x5)));
        _mm256_storeu_pd(&zout[2*((size_t)0*OLs + k)], z27);
        _mm256_storeu_pd(&zout[2*((size_t)1*OLs + k)], z39);
        _mm256_storeu_pd(&zout[2*((size_t)2*OLs + k)], z40);
        _mm256_storeu_pd(&zout[2*((size_t)3*OLs + k)], z41);
        _mm256_storeu_pd(&zout[2*((size_t)4*OLs + k)], z42);
        _mm256_storeu_pd(&zout[2*((size_t)5*OLs + k)], z43);
        _mm256_storeu_pd(&zout[2*((size_t)6*OLs + k)], z44);
        _mm256_storeu_pd(&zout[2*((size_t)7*OLs + k)], z45);
    }
    /* odd-count tail: same DAG at VEX-128, one complex per iteration */
    for (; k < count; ++k) {
        const __m128d z0 = _mm_loadu_pd(&zin[2*((size_t)0*Ls + k)]);
        const __m128d z1 = _mm_loadu_pd(&zin[2*((size_t)1*Ls + k)]);
        const __m128d z2 = _mm_loadu_pd(&zin[2*((size_t)2*Ls + k)]);
        const __m128d z3 = _mm_loadu_pd(&zin[2*((size_t)3*Ls + k)]);
        const __m128d z4 = _mm_loadu_pd(&zin[2*((size_t)4*Ls + k)]);
        const __m128d z5 = _mm_loadu_pd(&zin[2*((size_t)5*Ls + k)]);
        const __m128d z6 = _mm_loadu_pd(&zin[2*((size_t)6*Ls + k)]);
        const __m128d z7 = _mm_loadu_pd(&zin[2*((size_t)7*Ls + k)]);
        const __m128d z8 = _mm_sub_pd(z0, z4);
        const __m128d z9 = _mm_add_pd(z0, z4);
        const __m128d z17 = _mm_sub_pd(z1, z5);
        const __m128d z18 = _mm_add_pd(z1, z5);
        const __m128d z10 = _mm_sub_pd(z2, z6);
        const __m128d z11 = _mm_add_pd(z2, z6);
        const __m128d z12 = _mm_sub_pd(z9, z11);
        const __m128d z13 = _mm_add_pd(z9, z11);
        const __m128d z15 = _mm_fnmadd_pd(_ZW1_s, _mm_permute_pd(z10, 0x1), z8);
        const __m128d z16 = _mm_fmadd_pd(_ZW1_s, _mm_permute_pd(z10, 0x1), z8);
        const __m128d z19 = _mm_sub_pd(z3, z7);
        const __m128d z20 = _mm_add_pd(z3, z7);
        const __m128d z24 = _mm_fnmadd_pd(_ZW1_s, _mm_permute_pd(z19, 0x1), z17);
        const __m128d z25 = _mm_fmadd_pd(_ZW1_s, _mm_permute_pd(z19, 0x1), z17);
        const __m128d z21 = _mm_sub_pd(z18, z20);
        const __m128d z35 = _mm_xor_pd(_mm_permute_pd(z24, 0x1), _M_RE_n);
        const __m128d z22 = _mm_add_pd(z18, z20);
        const __m128d z27 = _mm_add_pd(z13, z22);
        const __m128d z29 = _mm_fmadd_pd(_ZW1_s, _mm_permute_pd(z25, 0x1), z25);
        const __m128d z36 = _mm_sub_pd(z35, z24);
        const __m128d z26 = _mm_sub_pd(z13, z22);
        const __m128d z42 = _mm_fmaddsub_pd(z26, _mm_set1_pd(twp[6]), _mm_mul_pd(_mm_set1_pd(twp[7]), _mm_permute_pd(z26, 0x1)));
        const __m128d z30 = _mm_fnmadd_pd(_mm_set1_pd(0.70710678118654757), z29, z16);
        const __m128d z43 = _mm_fmaddsub_pd(z30, _mm_set1_pd(twp[8]), _mm_mul_pd(_mm_set1_pd(twp[9]), _mm_permute_pd(z30, 0x1)));
        const __m128d z31 = _mm_fmadd_pd(_mm_set1_pd(0.70710678118654757), z29, z16);
        const __m128d z39 = _mm_fmaddsub_pd(z31, _mm_set1_pd(twp[0]), _mm_mul_pd(_mm_set1_pd(twp[1]), _mm_permute_pd(z31, 0x1)));
        const __m128d z33 = _mm_fnmadd_pd(_ZW1_s, _mm_permute_pd(z21, 0x1), z12);
        const __m128d z44 = _mm_fmaddsub_pd(z33, _mm_set1_pd(twp[10]), _mm_mul_pd(_mm_set1_pd(twp[11]), _mm_permute_pd(z33, 0x1)));
        const __m128d z34 = _mm_fmadd_pd(_ZW1_s, _mm_permute_pd(z21, 0x1), z12);
        const __m128d z40 = _mm_fmaddsub_pd(z34, _mm_set1_pd(twp[2]), _mm_mul_pd(_mm_set1_pd(twp[3]), _mm_permute_pd(z34, 0x1)));
        const __m128d z37 = _mm_fnmadd_pd(_mm_set1_pd(0.70710678118654757), z36, z15);
        const __m128d z45 = _mm_fmaddsub_pd(z37, _mm_set1_pd(twp[12]), _mm_mul_pd(_mm_set1_pd(twp[13]), _mm_permute_pd(z37, 0x1)));
        const __m128d z38 = _mm_fmadd_pd(_mm_set1_pd(0.70710678118654757), z36, z15);
        const __m128d z41 = _mm_fmaddsub_pd(z38, _mm_set1_pd(twp[4]), _mm_mul_pd(_mm_set1_pd(twp[5]), _mm_permute_pd(z38, 0x1)));
        _mm_storeu_pd(&zout[2*((size_t)0*OLs + k)], z27);
        _mm_storeu_pd(&zout[2*((size_t)1*OLs + k)], z39);
        _mm_storeu_pd(&zout[2*((size_t)2*OLs + k)], z40);
        _mm_storeu_pd(&zout[2*((size_t)3*OLs + k)], z41);
        _mm_storeu_pd(&zout[2*((size_t)4*OLs + k)], z42);
        _mm_storeu_pd(&zout[2*((size_t)5*OLs + k)], z43);
        _mm_storeu_pd(&zout[2*((size_t)6*OLs + k)], z44);
        _mm_storeu_pd(&zout[2*((size_t)7*OLs + k)], z45);
    }
    twp += 14;
    zin += 2 * Gs;
    zout += 2 * Gs;
    }
}
