/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix8_z_n1rtan_bwd_avx512 - an 8-point backward DFT on interleaved complex data, without
 * twiddles.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   For each of `count` columns k: the backward DFT of the 8 values zin[2*(l*Ls + k)], l = 0..7.
 *   Output p of column k goes to zout[2*(p*OLs + k)]. The backward DFT is not normalized. No
 *   twiddle table: tw_re and tw_im are not used. zout may be zin: an iteration loads all its
 *   inputs before it stores.
 *   One call runs count / Ls rows: `count` is the total number of columns, the rows times Ls, and
 *   Ls is both the stride between the legs and the number of columns of a row. A row of the input
 *   starts Gs after the one before it, and a row of the output OGs after.
 *   Any count of at least 1. The main loop takes 4 columns for each iteration; what it leaves:
 *   three columns in one masked 512-bit pass; otherwise two in one 256-bit pass, and then one in
 *   a 128-bit pass.
 *   Tangent form: a rotation by a twiddle is taken as cos x (1 + i tan), so that the shear by the
 *   tangent is one fused multiply-add and the cosine is folded into the fused multiply-adds of
 *   the next butterfly. The butterflies then have no add or subtract without a multiply.
 *
 * Figures, one iteration of the main loop: 4 columns
 *   register width         512 bits (zmm): 8 doubles in a register, 32 registers
 *   arithmetic             26: 14 add/sub, 0 mul, 12 fused multiply-add, 0 sign flips
 *   shuffles               8
 *   loads / stores         8 / 8
 *   values alive at once   10 at most, in the order written
 *   stack, GCC 16.2 -O3    0 stores, 0 reads (whole function, widest registers)
 *
 * Made by
 *   gen_radix.exe 8 --cil-n1 --cil-tangent --cil-rowloop --cil-form-tag --cil-bwd --isa avx512 --uarch sapphire_rapids_avx512 --emit-c
 */
#include <immintrin.h>
#include <stddef.h>

static const __m512d _M_RE = { -0.0, 0.0, -0.0, 0.0, -0.0, 0.0, -0.0, 0.0 };  /* negate re lanes: x*(+i) */
static const __m128d _M_RE_n = { -0.0, 0.0 };  /* tail twin */
static const __m256d _M_RE_y = { -0.0, 0.0, -0.0, 0.0 };  /* ymm tail twin */
static const __m512d _ZW0_c = { 1, 1, 1, 1, 1, 1, 1, 1 };
static const __m512d _ZW0_s = { -1, 1, -1, 1, -1, 1, -1, 1 };
static const __m512d _ZW1_c = { 1, 1, 1, 1, 1, 1, 1, 1 };
static const __m512d _ZW1_s = { 1, -1, 1, -1, 1, -1, 1, -1 };
static const __m256d _ZW2_c = { 1, 1, 1, 1 };
static const __m256d _ZW2_s = { -1, 1, -1, 1 };
static const __m256d _ZW3_c = { 1, 1, 1, 1 };
static const __m256d _ZW3_s = { 1, -1, 1, -1 };
static const __m128d _ZW4_c = { 1, 1 };
static const __m128d _ZW4_s = { -1, 1 };
static const __m128d _ZW5_c = { 1, 1 };
static const __m128d _ZW5_s = { 1, -1 };

__attribute__((target("avx512f,avx512dq,avx512vl,fma")))
void radix8_z_n1rtan_bwd_avx512(
    const double *            zin,
    const double *            zin_unused,
    double       *            zout,
    double       *            zout_unused,
    const double * tw_re, const double * tw_im,
    size_t Ls, size_t Gs, size_t OLs, size_t OGs, size_t count)
{
    (void)zin_unused; (void)zout_unused; (void)tw_im; (void)Gs; (void)OGs; (void)tw_re;
    const size_t rows_ = count / Ls, cnt_ = Ls;   /* the ROW LOOP: rows x Ls lanes, in pitch Gs, out pitch OGs */
    for (size_t r_ = 0; r_ < rows_; r_++) {
    size_t k = 0;
    for (; k + 4 <= cnt_; k += 4) {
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
        const __m512d z21 = _mm512_sub_pd(z18, z20);
        const __m512d z24 = _mm512_fnmadd_pd(_ZW0_s, _mm512_permute_pd(z19, 0x55), z17);
        const __m512d z25 = _mm512_fmadd_pd(_ZW0_s, _mm512_permute_pd(z19, 0x55), z17);
        const __m512d z22 = _mm512_add_pd(z18, z20);
        const __m512d z26 = _mm512_sub_pd(z13, z22);
        const __m512d z27 = _mm512_add_pd(z13, z22);
        const __m512d z28 = _mm512_fmadd_pd(_ZW0_s, _mm512_permute_pd(z25, 0x55), z25);
        const __m512d z29 = _mm512_fnmadd_pd(_mm512_set1_pd(0.70710678118654757), z28, z16);
        const __m512d z30 = _mm512_fmadd_pd(_mm512_set1_pd(0.70710678118654757), z28, z16);
        const __m512d z32 = _mm512_fnmadd_pd(_ZW0_s, _mm512_permute_pd(z21, 0x55), z12);
        const __m512d z33 = _mm512_fmadd_pd(_ZW0_s, _mm512_permute_pd(z21, 0x55), z12);
        const __m512d z34 = _mm512_fmadd_pd(_ZW1_s, _mm512_permute_pd(z24, 0x55), z24);
        const __m512d z35 = _mm512_fmadd_pd(_mm512_set1_pd(0.70710678118654757), z34, z15);
        const __m512d z36 = _mm512_fnmadd_pd(_mm512_set1_pd(0.70710678118654757), z34, z15);
        _mm512_storeu_pd(&zout[2*((size_t)0*OLs + k)], z27);
        _mm512_storeu_pd(&zout[2*((size_t)1*OLs + k)], z30);
        _mm512_storeu_pd(&zout[2*((size_t)2*OLs + k)], z33);
        _mm512_storeu_pd(&zout[2*((size_t)3*OLs + k)], z36);
        _mm512_storeu_pd(&zout[2*((size_t)4*OLs + k)], z26);
        _mm512_storeu_pd(&zout[2*((size_t)5*OLs + k)], z29);
        _mm512_storeu_pd(&zout[2*((size_t)6*OLs + k)], z32);
        _mm512_storeu_pd(&zout[2*((size_t)7*OLs + k)], z35);
    }
    if (cnt_ - k == 3) {  /* 3 leftover complex: ONE k-masked zmm pass (policy.h L10) */
        const __mmask8 _tm = (__mmask8)((1u << (2u * (unsigned)(cnt_ - k))) - 1u);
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
        const __m512d z21 = _mm512_sub_pd(z18, z20);
        const __m512d z24 = _mm512_fnmadd_pd(_ZW0_s, _mm512_permute_pd(z19, 0x55), z17);
        const __m512d z25 = _mm512_fmadd_pd(_ZW0_s, _mm512_permute_pd(z19, 0x55), z17);
        const __m512d z22 = _mm512_add_pd(z18, z20);
        const __m512d z26 = _mm512_sub_pd(z13, z22);
        const __m512d z27 = _mm512_add_pd(z13, z22);
        const __m512d z28 = _mm512_fmadd_pd(_ZW0_s, _mm512_permute_pd(z25, 0x55), z25);
        const __m512d z29 = _mm512_fnmadd_pd(_mm512_set1_pd(0.70710678118654757), z28, z16);
        const __m512d z30 = _mm512_fmadd_pd(_mm512_set1_pd(0.70710678118654757), z28, z16);
        const __m512d z32 = _mm512_fnmadd_pd(_ZW0_s, _mm512_permute_pd(z21, 0x55), z12);
        const __m512d z33 = _mm512_fmadd_pd(_ZW0_s, _mm512_permute_pd(z21, 0x55), z12);
        const __m512d z34 = _mm512_fmadd_pd(_ZW1_s, _mm512_permute_pd(z24, 0x55), z24);
        const __m512d z35 = _mm512_fmadd_pd(_mm512_set1_pd(0.70710678118654757), z34, z15);
        const __m512d z36 = _mm512_fnmadd_pd(_mm512_set1_pd(0.70710678118654757), z34, z15);
        _mm512_mask_storeu_pd(&zout[2*((size_t)0*OLs + k)], _tm, z27);
        _mm512_mask_storeu_pd(&zout[2*((size_t)1*OLs + k)], _tm, z30);
        _mm512_mask_storeu_pd(&zout[2*((size_t)2*OLs + k)], _tm, z33);
        _mm512_mask_storeu_pd(&zout[2*((size_t)3*OLs + k)], _tm, z36);
        _mm512_mask_storeu_pd(&zout[2*((size_t)4*OLs + k)], _tm, z26);
        _mm512_mask_storeu_pd(&zout[2*((size_t)5*OLs + k)], _tm, z29);
        _mm512_mask_storeu_pd(&zout[2*((size_t)6*OLs + k)], _tm, z32);
        _mm512_mask_storeu_pd(&zout[2*((size_t)7*OLs + k)], _tm, z35);
        k = cnt_;
    }
    if (k + 2 <= cnt_) {  /* ladder: ymm pass, 2 complex */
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
        const __m256d z15 = _mm256_fnmadd_pd(_ZW2_s, _mm256_permute_pd(z10, 0x5), z8);
        const __m256d z16 = _mm256_fmadd_pd(_ZW2_s, _mm256_permute_pd(z10, 0x5), z8);
        const __m256d z19 = _mm256_sub_pd(z3, z7);
        const __m256d z20 = _mm256_add_pd(z3, z7);
        const __m256d z21 = _mm256_sub_pd(z18, z20);
        const __m256d z24 = _mm256_fnmadd_pd(_ZW2_s, _mm256_permute_pd(z19, 0x5), z17);
        const __m256d z25 = _mm256_fmadd_pd(_ZW2_s, _mm256_permute_pd(z19, 0x5), z17);
        const __m256d z22 = _mm256_add_pd(z18, z20);
        const __m256d z26 = _mm256_sub_pd(z13, z22);
        const __m256d z27 = _mm256_add_pd(z13, z22);
        const __m256d z28 = _mm256_fmadd_pd(_ZW2_s, _mm256_permute_pd(z25, 0x5), z25);
        const __m256d z29 = _mm256_fnmadd_pd(_mm256_set1_pd(0.70710678118654757), z28, z16);
        const __m256d z30 = _mm256_fmadd_pd(_mm256_set1_pd(0.70710678118654757), z28, z16);
        const __m256d z32 = _mm256_fnmadd_pd(_ZW2_s, _mm256_permute_pd(z21, 0x5), z12);
        const __m256d z33 = _mm256_fmadd_pd(_ZW2_s, _mm256_permute_pd(z21, 0x5), z12);
        const __m256d z34 = _mm256_fmadd_pd(_ZW3_s, _mm256_permute_pd(z24, 0x5), z24);
        const __m256d z35 = _mm256_fmadd_pd(_mm256_set1_pd(0.70710678118654757), z34, z15);
        const __m256d z36 = _mm256_fnmadd_pd(_mm256_set1_pd(0.70710678118654757), z34, z15);
        _mm256_storeu_pd(&zout[2*((size_t)0*OLs + k)], z27);
        _mm256_storeu_pd(&zout[2*((size_t)1*OLs + k)], z30);
        _mm256_storeu_pd(&zout[2*((size_t)2*OLs + k)], z33);
        _mm256_storeu_pd(&zout[2*((size_t)3*OLs + k)], z36);
        _mm256_storeu_pd(&zout[2*((size_t)4*OLs + k)], z26);
        _mm256_storeu_pd(&zout[2*((size_t)5*OLs + k)], z29);
        _mm256_storeu_pd(&zout[2*((size_t)6*OLs + k)], z32);
        _mm256_storeu_pd(&zout[2*((size_t)7*OLs + k)], z35);
        k += 2;
    }
    if (k < cnt_) {  /* ladder: xmm pass, 1 complex */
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
        const __m128d z15 = _mm_fnmadd_pd(_ZW4_s, _mm_permute_pd(z10, 0x1), z8);
        const __m128d z16 = _mm_fmadd_pd(_ZW4_s, _mm_permute_pd(z10, 0x1), z8);
        const __m128d z19 = _mm_sub_pd(z3, z7);
        const __m128d z20 = _mm_add_pd(z3, z7);
        const __m128d z21 = _mm_sub_pd(z18, z20);
        const __m128d z24 = _mm_fnmadd_pd(_ZW4_s, _mm_permute_pd(z19, 0x1), z17);
        const __m128d z25 = _mm_fmadd_pd(_ZW4_s, _mm_permute_pd(z19, 0x1), z17);
        const __m128d z22 = _mm_add_pd(z18, z20);
        const __m128d z26 = _mm_sub_pd(z13, z22);
        const __m128d z27 = _mm_add_pd(z13, z22);
        const __m128d z28 = _mm_fmadd_pd(_ZW4_s, _mm_permute_pd(z25, 0x1), z25);
        const __m128d z29 = _mm_fnmadd_pd(_mm_set1_pd(0.70710678118654757), z28, z16);
        const __m128d z30 = _mm_fmadd_pd(_mm_set1_pd(0.70710678118654757), z28, z16);
        const __m128d z32 = _mm_fnmadd_pd(_ZW4_s, _mm_permute_pd(z21, 0x1), z12);
        const __m128d z33 = _mm_fmadd_pd(_ZW4_s, _mm_permute_pd(z21, 0x1), z12);
        const __m128d z34 = _mm_fmadd_pd(_ZW5_s, _mm_permute_pd(z24, 0x1), z24);
        const __m128d z35 = _mm_fmadd_pd(_mm_set1_pd(0.70710678118654757), z34, z15);
        const __m128d z36 = _mm_fnmadd_pd(_mm_set1_pd(0.70710678118654757), z34, z15);
        _mm_storeu_pd(&zout[2*((size_t)0*OLs + k)], z27);
        _mm_storeu_pd(&zout[2*((size_t)1*OLs + k)], z30);
        _mm_storeu_pd(&zout[2*((size_t)2*OLs + k)], z33);
        _mm_storeu_pd(&zout[2*((size_t)3*OLs + k)], z36);
        _mm_storeu_pd(&zout[2*((size_t)4*OLs + k)], z26);
        _mm_storeu_pd(&zout[2*((size_t)5*OLs + k)], z29);
        _mm_storeu_pd(&zout[2*((size_t)6*OLs + k)], z32);
        _mm_storeu_pd(&zout[2*((size_t)7*OLs + k)], z35);
    }
    zin += 2 * Gs;
    zout += 2 * OGs;
    }
}
