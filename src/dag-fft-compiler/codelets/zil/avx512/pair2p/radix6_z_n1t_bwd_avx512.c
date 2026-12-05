/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix6_z_n1t_bwd_avx512 - a 6-point backward DFT on interleaved complex data, stored
 * transposed.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   For each of `count` columns k: the backward DFT of the 6 values zin[2*(l*Ls + k)], l = 0..5.
 *   Output p of column k goes to zout[2*(k*OLs + p)]. The outputs of one column are adjacent, so
 *   the next pass reads whole columns and no pass transposes. The backward DFT is not normalized.
 *   No twiddle table: tw_re and tw_im are not used.
 *   Any count of at least 1. The main loop takes 4 columns for each iteration; what it leaves:
 *   one column at a time in 128-bit vectors.
 *
 * Figures, one iteration of the main loop: 4 columns
 *   register width         512 bits (zmm): 8 doubles in a register, 32 registers
 *   arithmetic             26: 16 add/sub, 4 mul, 4 fused multiply-add, 2 sign flips
 *   shuffles               18
 *   loads / stores         6 / 8
 *   values alive at once   8 at most, in the order written
 *   stack, GCC 16.2 -O3    0 stores, 0 reads (whole function, widest registers)
 *
 * Made by
 *   gen_radix.exe 6 --cil-n1t --cil-bwd --isa avx512 --uarch sapphire_rapids_avx512 --emit-c
 */
#include <immintrin.h>
#include <stddef.h>

static const __m512d _M_RE = { -0.0, 0.0, -0.0, 0.0, -0.0, 0.0, -0.0, 0.0 };  /* negate re lanes: x*(+i) */
static const __m128d _M_RE_n = { -0.0, 0.0 };  /* tail twin */
static const __m512d _ZW0_c = { 0.86602540378443871, 0.86602540378443871, 0.86602540378443871, 0.86602540378443871, 0.86602540378443871, 0.86602540378443871, 0.86602540378443871, 0.86602540378443871 };
static const __m512d _ZW0_s = { -0, 0, -0, 0, -0, 0, -0, 0 };
static const __m512d _ZW1_c = { 0.50000000000000011, 0.50000000000000011, 0.50000000000000011, 0.50000000000000011, 0.50000000000000011, 0.50000000000000011, 0.50000000000000011, 0.50000000000000011 };
static const __m512d _ZW1_s = { -0.8660254037844386, 0.8660254037844386, -0.8660254037844386, 0.8660254037844386, -0.8660254037844386, 0.8660254037844386, -0.8660254037844386, 0.8660254037844386 };
static const __m512d _ZW2_c = { -0.49999999999999978, -0.49999999999999978, -0.49999999999999978, -0.49999999999999978, -0.49999999999999978, -0.49999999999999978, -0.49999999999999978, -0.49999999999999978 };
static const __m512d _ZW2_s = { -0.86602540378443871, 0.86602540378443871, -0.86602540378443871, 0.86602540378443871, -0.86602540378443871, 0.86602540378443871, -0.86602540378443871, 0.86602540378443871 };
static const __m128d _ZW3_c = { 0.86602540378443871, 0.86602540378443871 };
static const __m128d _ZW3_s = { -0, 0 };
static const __m128d _ZW4_c = { 0.50000000000000011, 0.50000000000000011 };
static const __m128d _ZW4_s = { -0.8660254037844386, 0.8660254037844386 };
static const __m128d _ZW5_c = { -0.49999999999999978, -0.49999999999999978 };
static const __m128d _ZW5_s = { -0.86602540378443871, 0.86602540378443871 };

__attribute__((target("avx512f,avx512dq,avx512vl,fma")))
void radix6_z_n1t_bwd_avx512(
    const double * __restrict__ zin,
    const double * __restrict__ zin_unused,
    double       * __restrict__ zout,
    double       * __restrict__ zout_unused,
    const double * tw_re, const double * tw_im,
    size_t Ls, size_t Gs, size_t OLs, size_t OGs, size_t count)
{
    (void)zin_unused; (void)zout_unused; (void)tw_im; (void)Gs; (void)OGs; (void)tw_re;
    size_t k = 0;
    for (; k + 4 <= count; k += 4) {
        const __m512d z0 = _mm512_loadu_pd(&zin[2*((size_t)0*Ls + k)]);
        const __m512d z1 = _mm512_loadu_pd(&zin[2*((size_t)1*Ls + k)]);
        const __m512d z2 = _mm512_loadu_pd(&zin[2*((size_t)2*Ls + k)]);
        const __m512d z3 = _mm512_loadu_pd(&zin[2*((size_t)3*Ls + k)]);
        const __m512d z4 = _mm512_loadu_pd(&zin[2*((size_t)4*Ls + k)]);
        const __m512d z5 = _mm512_loadu_pd(&zin[2*((size_t)5*Ls + k)]);
        const __m512d z7 = _mm512_sub_pd(z2, z4);
        const __m512d z6 = _mm512_add_pd(z2, z4);
        const __m512d z8 = _mm512_xor_pd(_mm512_permute_pd(z7, 0x55), _M_RE);
        const __m512d z10 = _mm512_fnmadd_pd(_mm512_set1_pd(0.49999999999999978), z6, z0);
        const __m512d z11 = _mm512_mul_pd(_ZW0_c, z8);
        const __m512d z9 = _mm512_add_pd(z0, z6);
        const __m512d z12 = _mm512_sub_pd(z10, z11);
        const __m512d z13 = _mm512_add_pd(z10, z11);
        const __m512d z15 = _mm512_sub_pd(z3, z5);
        const __m512d z14 = _mm512_add_pd(z3, z5);
        const __m512d z16 = _mm512_xor_pd(_mm512_permute_pd(z15, 0x55), _M_RE);
        const __m512d z18 = _mm512_fnmadd_pd(_mm512_set1_pd(0.49999999999999978), z14, z1);
        const __m512d z19 = _mm512_mul_pd(_ZW0_c, z16);
        const __m512d z20 = _mm512_sub_pd(z18, z19);
        const __m512d z21 = _mm512_add_pd(z18, z19);
        const __m512d z17 = _mm512_add_pd(z1, z14);
        const __m512d z22 = _mm512_sub_pd(z9, z17);
        const __m512d z23 = _mm512_add_pd(z9, z17);
        const __m512d z24 = _mm512_fmadd_pd(_ZW1_c, z21, _mm512_mul_pd(_ZW1_s, _mm512_permute_pd(z21, 0x55)));
        const __m512d z25 = _mm512_sub_pd(z13, z24);
        const __m512d z26 = _mm512_add_pd(z13, z24);
        const __m512d z27 = _mm512_fmadd_pd(_ZW2_c, z20, _mm512_mul_pd(_ZW2_s, _mm512_permute_pd(z20, 0x55)));
        const __m512d z28 = _mm512_sub_pd(z12, z27);
        const __m512d z29 = _mm512_add_pd(z12, z27);
        const __m512d z30 = _mm512_shuffle_f64x2(z23, z26, 0x88);
        const __m512d z32 = _mm512_shuffle_f64x2(z29, z22, 0x88);
        const __m512d z31 = _mm512_shuffle_f64x2(z23, z26, 0xDD);
        const __m512d z33 = _mm512_shuffle_f64x2(z29, z22, 0xDD);
        _mm512_storeu_pd(&zout[2*((size_t)k*OLs + 0)], _mm512_shuffle_f64x2(z30, z32, 0x88));
        _mm512_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + 0)], _mm512_shuffle_f64x2(z31, z33, 0x88));
        _mm512_storeu_pd(&zout[2*(((size_t)k + 2)*OLs + 0)], _mm512_shuffle_f64x2(z30, z32, 0xDD));
        _mm512_storeu_pd(&zout[2*(((size_t)k + 3)*OLs + 0)], _mm512_shuffle_f64x2(z31, z33, 0xDD));
        const __m512d z42 = _mm512_shuffle_f64x2(z25, z28, 0x88);
        const __m512d z43 = _mm512_shuffle_f64x2(z25, z28, 0xDD);
        _mm256_storeu_pd(&zout[2*((size_t)k*OLs + 4)], _mm512_castpd512_pd256(_mm512_shuffle_f64x2(z42, z42, 0x88)));
        _mm256_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + 4)], _mm512_castpd512_pd256(_mm512_shuffle_f64x2(z43, z43, 0x88)));
        _mm256_storeu_pd(&zout[2*(((size_t)k + 2)*OLs + 4)], _mm512_castpd512_pd256(_mm512_shuffle_f64x2(z42, z42, 0xDD)));
        _mm256_storeu_pd(&zout[2*(((size_t)k + 3)*OLs + 4)], _mm512_castpd512_pd256(_mm512_shuffle_f64x2(z43, z43, 0xDD)));
    }
    /* odd-count tail: same DAG at VEX-128, one complex per iteration */
    for (; k < count; ++k) {
        const __m128d z0 = _mm_loadu_pd(&zin[2*((size_t)0*Ls + k)]);
        const __m128d z1 = _mm_loadu_pd(&zin[2*((size_t)1*Ls + k)]);
        const __m128d z2 = _mm_loadu_pd(&zin[2*((size_t)2*Ls + k)]);
        const __m128d z3 = _mm_loadu_pd(&zin[2*((size_t)3*Ls + k)]);
        const __m128d z4 = _mm_loadu_pd(&zin[2*((size_t)4*Ls + k)]);
        const __m128d z5 = _mm_loadu_pd(&zin[2*((size_t)5*Ls + k)]);
        const __m128d z7 = _mm_sub_pd(z2, z4);
        const __m128d z6 = _mm_add_pd(z2, z4);
        const __m128d z8 = _mm_xor_pd(_mm_permute_pd(z7, 0x1), _M_RE_n);
        const __m128d z10 = _mm_fnmadd_pd(_mm_set1_pd(0.49999999999999978), z6, z0);
        const __m128d z11 = _mm_mul_pd(_ZW3_c, z8);
        const __m128d z9 = _mm_add_pd(z0, z6);
        const __m128d z12 = _mm_sub_pd(z10, z11);
        const __m128d z13 = _mm_add_pd(z10, z11);
        const __m128d z15 = _mm_sub_pd(z3, z5);
        const __m128d z14 = _mm_add_pd(z3, z5);
        const __m128d z16 = _mm_xor_pd(_mm_permute_pd(z15, 0x1), _M_RE_n);
        const __m128d z18 = _mm_fnmadd_pd(_mm_set1_pd(0.49999999999999978), z14, z1);
        const __m128d z19 = _mm_mul_pd(_ZW3_c, z16);
        const __m128d z20 = _mm_sub_pd(z18, z19);
        const __m128d z21 = _mm_add_pd(z18, z19);
        const __m128d z17 = _mm_add_pd(z1, z14);
        const __m128d z22 = _mm_sub_pd(z9, z17);
        const __m128d z23 = _mm_add_pd(z9, z17);
        const __m128d z24 = _mm_fmadd_pd(_ZW4_c, z21, _mm_mul_pd(_ZW4_s, _mm_permute_pd(z21, 0x1)));
        const __m128d z25 = _mm_sub_pd(z13, z24);
        const __m128d z26 = _mm_add_pd(z13, z24);
        const __m128d z27 = _mm_fmadd_pd(_ZW5_c, z20, _mm_mul_pd(_ZW5_s, _mm_permute_pd(z20, 0x1)));
        const __m128d z28 = _mm_sub_pd(z12, z27);
        const __m128d z29 = _mm_add_pd(z12, z27);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 0)], z23);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 1)], z26);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 2)], z29);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 3)], z22);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 4)], z25);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 5)], z28);
    }
}
