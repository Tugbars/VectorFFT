/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix8_z_t2cp_bwd_avx512 - one backward stage of radix 8, in place, with one twiddle for each
 * leg and group.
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
 *   Any count of at least 1, for each group. The main loop takes 4 columns for each iteration;
 *   what it leaves: three columns in one masked 512-bit pass; otherwise two in one 256-bit pass,
 *   and then one in a 128-bit pass.
 *
 * Figures, one iteration of the main loop: 4 columns
 *   register width         512 bits (zmm): 8 doubles in a register, 32 registers
 *   arithmetic             41: 15 add/sub, 7 mul, 18 fused multiply-add, 1 sign flip
 *   shuffles               15
 *   loads / stores         8 / 8, and 14 broadcasts of a scalar
 *   values alive at once   10 at most, in the order written
 *   stack, GCC 16.2 -O3    0 stores, 0 reads (whole function, widest registers)
 *
 * Made by
 *   gen_radix.exe 8 --cil-t2cp --cil-bwd --isa avx512 --uarch sapphire_rapids_avx512 --emit-c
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
void radix8_z_t2cp_bwd_avx512(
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
        const __m512d z4 = _mm512_loadu_pd(&zin[2*((size_t)4*Ls + k)]);
        const __m512d z5 = _mm512_loadu_pd(&zin[2*((size_t)5*Ls + k)]);
        const __m512d z6 = _mm512_loadu_pd(&zin[2*((size_t)6*Ls + k)]);
        const __m512d z7 = _mm512_loadu_pd(&zin[2*((size_t)7*Ls + k)]);
        const __m512d z8 = _mm512_sub_pd(z0, z4);
        const __m512d z9 = _mm512_add_pd(z0, z4);
        const __m512d z17 = _mm512_sub_pd(z1, z5);
        const __m512d z18 = _mm512_add_pd(z1, z5);
        const __m512d z10 = _mm512_sub_pd(z2, z6);
        const __m512d z11 = _mm512_add_pd(z2, z6);
        const __m512d z12 = _mm512_sub_pd(z9, z11);
        const __m512d z13 = _mm512_add_pd(z9, z11);
        const __m512d z15 = _mm512_fnmadd_pd(_ZW0_s, _mm512_permute_pd(z10, 0x55), z8);
        const __m512d z16 = _mm512_fmadd_pd(_ZW0_s, _mm512_permute_pd(z10, 0x55), z8);
        const __m512d z19 = _mm512_sub_pd(z3, z7);
        const __m512d z20 = _mm512_add_pd(z3, z7);
        const __m512d z24 = _mm512_fnmadd_pd(_ZW0_s, _mm512_permute_pd(z19, 0x55), z17);
        const __m512d z25 = _mm512_fmadd_pd(_ZW0_s, _mm512_permute_pd(z19, 0x55), z17);
        const __m512d z21 = _mm512_sub_pd(z18, z20);
        const __m512d z35 = _mm512_xor_pd(_mm512_permute_pd(z24, 0x55), _M_RE);
        const __m512d z22 = _mm512_add_pd(z18, z20);
        const __m512d z27 = _mm512_add_pd(z13, z22);
        const __m512d z29 = _mm512_fmadd_pd(_ZW0_s, _mm512_permute_pd(z25, 0x55), z25);
        const __m512d z36 = _mm512_sub_pd(z35, z24);
        const __m512d z26 = _mm512_sub_pd(z13, z22);
        const __m512d z42 = _mm512_fmaddsub_pd(z26, _mm512_set1_pd(twp[6]), _mm512_mul_pd(_mm512_set1_pd(twp[7]), _mm512_permute_pd(z26, 0x55)));
        const __m512d z30 = _mm512_fnmadd_pd(_mm512_set1_pd(0.70710678118654757), z29, z16);
        const __m512d z43 = _mm512_fmaddsub_pd(z30, _mm512_set1_pd(twp[8]), _mm512_mul_pd(_mm512_set1_pd(twp[9]), _mm512_permute_pd(z30, 0x55)));
        const __m512d z31 = _mm512_fmadd_pd(_mm512_set1_pd(0.70710678118654757), z29, z16);
        const __m512d z39 = _mm512_fmaddsub_pd(z31, _mm512_set1_pd(twp[0]), _mm512_mul_pd(_mm512_set1_pd(twp[1]), _mm512_permute_pd(z31, 0x55)));
        const __m512d z33 = _mm512_fnmadd_pd(_ZW0_s, _mm512_permute_pd(z21, 0x55), z12);
        const __m512d z44 = _mm512_fmaddsub_pd(z33, _mm512_set1_pd(twp[10]), _mm512_mul_pd(_mm512_set1_pd(twp[11]), _mm512_permute_pd(z33, 0x55)));
        const __m512d z34 = _mm512_fmadd_pd(_ZW0_s, _mm512_permute_pd(z21, 0x55), z12);
        const __m512d z40 = _mm512_fmaddsub_pd(z34, _mm512_set1_pd(twp[2]), _mm512_mul_pd(_mm512_set1_pd(twp[3]), _mm512_permute_pd(z34, 0x55)));
        const __m512d z37 = _mm512_fnmadd_pd(_mm512_set1_pd(0.70710678118654757), z36, z15);
        const __m512d z45 = _mm512_fmaddsub_pd(z37, _mm512_set1_pd(twp[12]), _mm512_mul_pd(_mm512_set1_pd(twp[13]), _mm512_permute_pd(z37, 0x55)));
        const __m512d z38 = _mm512_fmadd_pd(_mm512_set1_pd(0.70710678118654757), z36, z15);
        const __m512d z41 = _mm512_fmaddsub_pd(z38, _mm512_set1_pd(twp[4]), _mm512_mul_pd(_mm512_set1_pd(twp[5]), _mm512_permute_pd(z38, 0x55)));
        _mm512_storeu_pd(&zout[2*((size_t)0*OLs + k)], z27);
        _mm512_storeu_pd(&zout[2*((size_t)1*OLs + k)], z39);
        _mm512_storeu_pd(&zout[2*((size_t)2*OLs + k)], z40);
        _mm512_storeu_pd(&zout[2*((size_t)3*OLs + k)], z41);
        _mm512_storeu_pd(&zout[2*((size_t)4*OLs + k)], z42);
        _mm512_storeu_pd(&zout[2*((size_t)5*OLs + k)], z43);
        _mm512_storeu_pd(&zout[2*((size_t)6*OLs + k)], z44);
        _mm512_storeu_pd(&zout[2*((size_t)7*OLs + k)], z45);
    }
    if (count - k == 3) {  /* 3 leftover complex: ONE k-masked zmm pass (policy.h L10) */
        const __mmask8 _tm = (__mmask8)((1u << (2u * (unsigned)(count - k))) - 1u);
        const __m512d z0 = _mm512_maskz_loadu_pd(_tm, &zin[2*((size_t)0*Ls + k)]);
        const __m512d z1 = _mm512_maskz_loadu_pd(_tm, &zin[2*((size_t)1*Ls + k)]);
        const __m512d z2 = _mm512_maskz_loadu_pd(_tm, &zin[2*((size_t)2*Ls + k)]);
        const __m512d z3 = _mm512_maskz_loadu_pd(_tm, &zin[2*((size_t)3*Ls + k)]);
        const __m512d z4 = _mm512_maskz_loadu_pd(_tm, &zin[2*((size_t)4*Ls + k)]);
        const __m512d z5 = _mm512_maskz_loadu_pd(_tm, &zin[2*((size_t)5*Ls + k)]);
        const __m512d z6 = _mm512_maskz_loadu_pd(_tm, &zin[2*((size_t)6*Ls + k)]);
        const __m512d z7 = _mm512_maskz_loadu_pd(_tm, &zin[2*((size_t)7*Ls + k)]);
        const __m512d z8 = _mm512_sub_pd(z0, z4);
        const __m512d z9 = _mm512_add_pd(z0, z4);
        const __m512d z17 = _mm512_sub_pd(z1, z5);
        const __m512d z18 = _mm512_add_pd(z1, z5);
        const __m512d z10 = _mm512_sub_pd(z2, z6);
        const __m512d z11 = _mm512_add_pd(z2, z6);
        const __m512d z12 = _mm512_sub_pd(z9, z11);
        const __m512d z13 = _mm512_add_pd(z9, z11);
        const __m512d z15 = _mm512_fnmadd_pd(_ZW0_s, _mm512_permute_pd(z10, 0x55), z8);
        const __m512d z16 = _mm512_fmadd_pd(_ZW0_s, _mm512_permute_pd(z10, 0x55), z8);
        const __m512d z19 = _mm512_sub_pd(z3, z7);
        const __m512d z20 = _mm512_add_pd(z3, z7);
        const __m512d z24 = _mm512_fnmadd_pd(_ZW0_s, _mm512_permute_pd(z19, 0x55), z17);
        const __m512d z25 = _mm512_fmadd_pd(_ZW0_s, _mm512_permute_pd(z19, 0x55), z17);
        const __m512d z21 = _mm512_sub_pd(z18, z20);
        const __m512d z35 = _mm512_xor_pd(_mm512_permute_pd(z24, 0x55), _M_RE);
        const __m512d z22 = _mm512_add_pd(z18, z20);
        const __m512d z27 = _mm512_add_pd(z13, z22);
        const __m512d z29 = _mm512_fmadd_pd(_ZW0_s, _mm512_permute_pd(z25, 0x55), z25);
        const __m512d z36 = _mm512_sub_pd(z35, z24);
        const __m512d z26 = _mm512_sub_pd(z13, z22);
        const __m512d z42 = _mm512_fmaddsub_pd(z26, _mm512_set1_pd(twp[6]), _mm512_mul_pd(_mm512_set1_pd(twp[7]), _mm512_permute_pd(z26, 0x55)));
        const __m512d z30 = _mm512_fnmadd_pd(_mm512_set1_pd(0.70710678118654757), z29, z16);
        const __m512d z43 = _mm512_fmaddsub_pd(z30, _mm512_set1_pd(twp[8]), _mm512_mul_pd(_mm512_set1_pd(twp[9]), _mm512_permute_pd(z30, 0x55)));
        const __m512d z31 = _mm512_fmadd_pd(_mm512_set1_pd(0.70710678118654757), z29, z16);
        const __m512d z39 = _mm512_fmaddsub_pd(z31, _mm512_set1_pd(twp[0]), _mm512_mul_pd(_mm512_set1_pd(twp[1]), _mm512_permute_pd(z31, 0x55)));
        const __m512d z33 = _mm512_fnmadd_pd(_ZW0_s, _mm512_permute_pd(z21, 0x55), z12);
        const __m512d z44 = _mm512_fmaddsub_pd(z33, _mm512_set1_pd(twp[10]), _mm512_mul_pd(_mm512_set1_pd(twp[11]), _mm512_permute_pd(z33, 0x55)));
        const __m512d z34 = _mm512_fmadd_pd(_ZW0_s, _mm512_permute_pd(z21, 0x55), z12);
        const __m512d z40 = _mm512_fmaddsub_pd(z34, _mm512_set1_pd(twp[2]), _mm512_mul_pd(_mm512_set1_pd(twp[3]), _mm512_permute_pd(z34, 0x55)));
        const __m512d z37 = _mm512_fnmadd_pd(_mm512_set1_pd(0.70710678118654757), z36, z15);
        const __m512d z45 = _mm512_fmaddsub_pd(z37, _mm512_set1_pd(twp[12]), _mm512_mul_pd(_mm512_set1_pd(twp[13]), _mm512_permute_pd(z37, 0x55)));
        const __m512d z38 = _mm512_fmadd_pd(_mm512_set1_pd(0.70710678118654757), z36, z15);
        const __m512d z41 = _mm512_fmaddsub_pd(z38, _mm512_set1_pd(twp[4]), _mm512_mul_pd(_mm512_set1_pd(twp[5]), _mm512_permute_pd(z38, 0x55)));
        _mm512_mask_storeu_pd(&zout[2*((size_t)0*OLs + k)], _tm, z27);
        _mm512_mask_storeu_pd(&zout[2*((size_t)1*OLs + k)], _tm, z39);
        _mm512_mask_storeu_pd(&zout[2*((size_t)2*OLs + k)], _tm, z40);
        _mm512_mask_storeu_pd(&zout[2*((size_t)3*OLs + k)], _tm, z41);
        _mm512_mask_storeu_pd(&zout[2*((size_t)4*OLs + k)], _tm, z42);
        _mm512_mask_storeu_pd(&zout[2*((size_t)5*OLs + k)], _tm, z43);
        _mm512_mask_storeu_pd(&zout[2*((size_t)6*OLs + k)], _tm, z44);
        _mm512_mask_storeu_pd(&zout[2*((size_t)7*OLs + k)], _tm, z45);
        k = count;
    }
    if (k + 2 <= count) {  /* ladder: ymm pass, 2 complex */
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
        const __m256d z15 = _mm256_fnmadd_pd(_ZW1_s, _mm256_permute_pd(z10, 0x5), z8);
        const __m256d z16 = _mm256_fmadd_pd(_ZW1_s, _mm256_permute_pd(z10, 0x5), z8);
        const __m256d z19 = _mm256_sub_pd(z3, z7);
        const __m256d z20 = _mm256_add_pd(z3, z7);
        const __m256d z24 = _mm256_fnmadd_pd(_ZW1_s, _mm256_permute_pd(z19, 0x5), z17);
        const __m256d z25 = _mm256_fmadd_pd(_ZW1_s, _mm256_permute_pd(z19, 0x5), z17);
        const __m256d z21 = _mm256_sub_pd(z18, z20);
        const __m256d z35 = _mm256_xor_pd(_mm256_permute_pd(z24, 0x5), _M_RE_y);
        const __m256d z22 = _mm256_add_pd(z18, z20);
        const __m256d z27 = _mm256_add_pd(z13, z22);
        const __m256d z29 = _mm256_fmadd_pd(_ZW1_s, _mm256_permute_pd(z25, 0x5), z25);
        const __m256d z36 = _mm256_sub_pd(z35, z24);
        const __m256d z26 = _mm256_sub_pd(z13, z22);
        const __m256d z42 = _mm256_fmaddsub_pd(z26, _mm256_set1_pd(twp[6]), _mm256_mul_pd(_mm256_set1_pd(twp[7]), _mm256_permute_pd(z26, 0x5)));
        const __m256d z30 = _mm256_fnmadd_pd(_mm256_set1_pd(0.70710678118654757), z29, z16);
        const __m256d z43 = _mm256_fmaddsub_pd(z30, _mm256_set1_pd(twp[8]), _mm256_mul_pd(_mm256_set1_pd(twp[9]), _mm256_permute_pd(z30, 0x5)));
        const __m256d z31 = _mm256_fmadd_pd(_mm256_set1_pd(0.70710678118654757), z29, z16);
        const __m256d z39 = _mm256_fmaddsub_pd(z31, _mm256_set1_pd(twp[0]), _mm256_mul_pd(_mm256_set1_pd(twp[1]), _mm256_permute_pd(z31, 0x5)));
        const __m256d z33 = _mm256_fnmadd_pd(_ZW1_s, _mm256_permute_pd(z21, 0x5), z12);
        const __m256d z44 = _mm256_fmaddsub_pd(z33, _mm256_set1_pd(twp[10]), _mm256_mul_pd(_mm256_set1_pd(twp[11]), _mm256_permute_pd(z33, 0x5)));
        const __m256d z34 = _mm256_fmadd_pd(_ZW1_s, _mm256_permute_pd(z21, 0x5), z12);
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
        k += 2;
    }
    if (k < count) {  /* ladder: xmm pass, 1 complex */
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
        const __m128d z15 = _mm_fnmadd_pd(_ZW2_s, _mm_permute_pd(z10, 0x1), z8);
        const __m128d z16 = _mm_fmadd_pd(_ZW2_s, _mm_permute_pd(z10, 0x1), z8);
        const __m128d z19 = _mm_sub_pd(z3, z7);
        const __m128d z20 = _mm_add_pd(z3, z7);
        const __m128d z24 = _mm_fnmadd_pd(_ZW2_s, _mm_permute_pd(z19, 0x1), z17);
        const __m128d z25 = _mm_fmadd_pd(_ZW2_s, _mm_permute_pd(z19, 0x1), z17);
        const __m128d z21 = _mm_sub_pd(z18, z20);
        const __m128d z35 = _mm_xor_pd(_mm_permute_pd(z24, 0x1), _M_RE_n);
        const __m128d z22 = _mm_add_pd(z18, z20);
        const __m128d z27 = _mm_add_pd(z13, z22);
        const __m128d z29 = _mm_fmadd_pd(_ZW2_s, _mm_permute_pd(z25, 0x1), z25);
        const __m128d z36 = _mm_sub_pd(z35, z24);
        const __m128d z26 = _mm_sub_pd(z13, z22);
        const __m128d z42 = _mm_fmaddsub_pd(z26, _mm_set1_pd(twp[6]), _mm_mul_pd(_mm_set1_pd(twp[7]), _mm_permute_pd(z26, 0x1)));
        const __m128d z30 = _mm_fnmadd_pd(_mm_set1_pd(0.70710678118654757), z29, z16);
        const __m128d z43 = _mm_fmaddsub_pd(z30, _mm_set1_pd(twp[8]), _mm_mul_pd(_mm_set1_pd(twp[9]), _mm_permute_pd(z30, 0x1)));
        const __m128d z31 = _mm_fmadd_pd(_mm_set1_pd(0.70710678118654757), z29, z16);
        const __m128d z39 = _mm_fmaddsub_pd(z31, _mm_set1_pd(twp[0]), _mm_mul_pd(_mm_set1_pd(twp[1]), _mm_permute_pd(z31, 0x1)));
        const __m128d z33 = _mm_fnmadd_pd(_ZW2_s, _mm_permute_pd(z21, 0x1), z12);
        const __m128d z44 = _mm_fmaddsub_pd(z33, _mm_set1_pd(twp[10]), _mm_mul_pd(_mm_set1_pd(twp[11]), _mm_permute_pd(z33, 0x1)));
        const __m128d z34 = _mm_fmadd_pd(_ZW2_s, _mm_permute_pd(z21, 0x1), z12);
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
