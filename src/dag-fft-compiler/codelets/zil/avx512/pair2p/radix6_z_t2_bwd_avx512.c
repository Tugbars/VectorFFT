/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix6_z_t2_bwd_avx512 - a 6-point backward DFT with twiddles.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   For each of `count` columns k: the backward DFT of the 6 legs zin[2*(l*Ls + k)] is taken, and
 *   then output p, for p = 1..5, is multiplied by its twiddle. Output p of column k goes to
 *   zout[2*(p*OLs + k)]. The backward DFT is not normalized.
 *   tw_re is a stream of twiddle records, one set for each group of 4 columns: for each leg 1..5
 *   one record of 16 values, the cosines of the columns, each twice, and then their sines with
 *   alternating sign, [c c ..][-s +s ..]. A set is 80 values, and the kernel reads the set of its
 *   group of columns. A twiddle costs one fused multiply-add and one swap of the real and the
 *   imaginary parts. The caller passes the conjugated table: the conjugation is in the table, not
 *   in the kernel. tw_im is not used.
 *   Any count of at least 1. The main loop takes 4 columns for each iteration; what it leaves:
 *   three columns in one masked 512-bit pass; otherwise two in one 256-bit pass, and then one in
 *   a 128-bit pass.
 *
 * Figures, one iteration of the main loop: 4 columns
 *   register width         512 bits (zmm): 8 doubles in a register, 32 registers
 *   arithmetic             36: 16 add/sub, 9 mul, 9 fused multiply-add, 2 sign flips
 *   shuffles               9
 *   loads / stores         16 / 6
 *   values alive at once   8 at most, in the order written
 *   stack, GCC 16.2 -O3    0 stores, 0 reads (whole function, widest registers)
 *
 * Made by
 *   gen_radix.exe 6 --cil-t2 --cil-bwd --isa avx512 --uarch sapphire_rapids_avx512 --emit-c
 */
#include <immintrin.h>
#include <stddef.h>

static const __m512d _M_RE = { -0.0, 0.0, -0.0, 0.0, -0.0, 0.0, -0.0, 0.0 };  /* negate re lanes: x*(+i) */
static const __m128d _M_RE_n = { -0.0, 0.0 };  /* tail twin */
static const __m256d _M_RE_y = { -0.0, 0.0, -0.0, 0.0 };  /* ymm tail twin */
static const __m512d _ZW0_c = { 0.86602540378443871, 0.86602540378443871, 0.86602540378443871, 0.86602540378443871, 0.86602540378443871, 0.86602540378443871, 0.86602540378443871, 0.86602540378443871 };
static const __m512d _ZW0_s = { -0, 0, -0, 0, -0, 0, -0, 0 };
static const __m512d _ZW1_c = { 0.50000000000000011, 0.50000000000000011, 0.50000000000000011, 0.50000000000000011, 0.50000000000000011, 0.50000000000000011, 0.50000000000000011, 0.50000000000000011 };
static const __m512d _ZW1_s = { -0.8660254037844386, 0.8660254037844386, -0.8660254037844386, 0.8660254037844386, -0.8660254037844386, 0.8660254037844386, -0.8660254037844386, 0.8660254037844386 };
static const __m512d _ZW2_c = { -0.49999999999999978, -0.49999999999999978, -0.49999999999999978, -0.49999999999999978, -0.49999999999999978, -0.49999999999999978, -0.49999999999999978, -0.49999999999999978 };
static const __m512d _ZW2_s = { -0.86602540378443871, 0.86602540378443871, -0.86602540378443871, 0.86602540378443871, -0.86602540378443871, 0.86602540378443871, -0.86602540378443871, 0.86602540378443871 };
static const __m256d _ZW3_c = { 0.86602540378443871, 0.86602540378443871, 0.86602540378443871, 0.86602540378443871 };
static const __m256d _ZW3_s = { -0, 0, -0, 0 };
static const __m256d _ZW4_c = { 0.50000000000000011, 0.50000000000000011, 0.50000000000000011, 0.50000000000000011 };
static const __m256d _ZW4_s = { -0.8660254037844386, 0.8660254037844386, -0.8660254037844386, 0.8660254037844386 };
static const __m256d _ZW5_c = { -0.49999999999999978, -0.49999999999999978, -0.49999999999999978, -0.49999999999999978 };
static const __m256d _ZW5_s = { -0.86602540378443871, 0.86602540378443871, -0.86602540378443871, 0.86602540378443871 };
static const __m128d _ZW6_c = { 0.86602540378443871, 0.86602540378443871 };
static const __m128d _ZW6_s = { -0, 0 };
static const __m128d _ZW7_c = { 0.50000000000000011, 0.50000000000000011 };
static const __m128d _ZW7_s = { -0.8660254037844386, 0.8660254037844386 };
static const __m128d _ZW8_c = { -0.49999999999999978, -0.49999999999999978 };
static const __m128d _ZW8_s = { -0.86602540378443871, 0.86602540378443871 };

__attribute__((target("avx512f,avx512dq,avx512vl,fma")))
void radix6_z_t2_bwd_avx512(
    const double * __restrict__ zin,
    const double * __restrict__ zin_unused,
    double       * __restrict__ zout,
    double       * __restrict__ zout_unused,
    const double * tw_re, const double * tw_im,
    size_t Ls, size_t Gs, size_t OLs, size_t OGs, size_t count)
{
    (void)zin_unused; (void)zout_unused; (void)tw_im; (void)Gs; (void)OGs;
    size_t k = 0;
    for (; k + 4 <= count; k += 4) {
        const double *twp = tw_re + (k / 4) * (size_t)80;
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
        const __m512d z23 = _mm512_add_pd(z9, z17);
        const __m512d z24 = _mm512_fmadd_pd(_ZW1_c, z21, _mm512_mul_pd(_ZW1_s, _mm512_permute_pd(z21, 0x55)));
        const __m512d z27 = _mm512_fmadd_pd(_ZW2_c, z20, _mm512_mul_pd(_ZW2_s, _mm512_permute_pd(z20, 0x55)));
        const __m512d z22 = _mm512_sub_pd(z9, z17);
        const __m512d z32 = _mm512_fmadd_pd(_mm512_loadu_pd(&twp[32]), z22, _mm512_mul_pd(_mm512_loadu_pd(&twp[40]), _mm512_permute_pd(z22, 0x55)));
        const __m512d z25 = _mm512_sub_pd(z13, z24);
        const __m512d z33 = _mm512_fmadd_pd(_mm512_loadu_pd(&twp[48]), z25, _mm512_mul_pd(_mm512_loadu_pd(&twp[56]), _mm512_permute_pd(z25, 0x55)));
        const __m512d z26 = _mm512_add_pd(z13, z24);
        const __m512d z30 = _mm512_fmadd_pd(_mm512_loadu_pd(&twp[0]), z26, _mm512_mul_pd(_mm512_loadu_pd(&twp[8]), _mm512_permute_pd(z26, 0x55)));
        const __m512d z28 = _mm512_sub_pd(z12, z27);
        const __m512d z34 = _mm512_fmadd_pd(_mm512_loadu_pd(&twp[64]), z28, _mm512_mul_pd(_mm512_loadu_pd(&twp[72]), _mm512_permute_pd(z28, 0x55)));
        const __m512d z29 = _mm512_add_pd(z12, z27);
        const __m512d z31 = _mm512_fmadd_pd(_mm512_loadu_pd(&twp[16]), z29, _mm512_mul_pd(_mm512_loadu_pd(&twp[24]), _mm512_permute_pd(z29, 0x55)));
        _mm512_storeu_pd(&zout[2*((size_t)0*OLs + k)], z23);
        _mm512_storeu_pd(&zout[2*((size_t)1*OLs + k)], z30);
        _mm512_storeu_pd(&zout[2*((size_t)2*OLs + k)], z31);
        _mm512_storeu_pd(&zout[2*((size_t)3*OLs + k)], z32);
        _mm512_storeu_pd(&zout[2*((size_t)4*OLs + k)], z33);
        _mm512_storeu_pd(&zout[2*((size_t)5*OLs + k)], z34);
    }
    if (count - k == 3) {  /* 3 leftover complex: ONE k-masked zmm pass (policy.h L10) */
        const __mmask8 _tm = (__mmask8)((1u << (2u * (unsigned)(count - k))) - 1u);
        const double *twp = tw_re + (k / 4) * (size_t)80;
        const __m512d z0 = _mm512_maskz_loadu_pd(_tm, &zin[2*((size_t)0*Ls + k)]);
        const __m512d z1 = _mm512_maskz_loadu_pd(_tm, &zin[2*((size_t)1*Ls + k)]);
        const __m512d z2 = _mm512_maskz_loadu_pd(_tm, &zin[2*((size_t)2*Ls + k)]);
        const __m512d z3 = _mm512_maskz_loadu_pd(_tm, &zin[2*((size_t)3*Ls + k)]);
        const __m512d z4 = _mm512_maskz_loadu_pd(_tm, &zin[2*((size_t)4*Ls + k)]);
        const __m512d z5 = _mm512_maskz_loadu_pd(_tm, &zin[2*((size_t)5*Ls + k)]);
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
        const __m512d z23 = _mm512_add_pd(z9, z17);
        const __m512d z24 = _mm512_fmadd_pd(_ZW1_c, z21, _mm512_mul_pd(_ZW1_s, _mm512_permute_pd(z21, 0x55)));
        const __m512d z27 = _mm512_fmadd_pd(_ZW2_c, z20, _mm512_mul_pd(_ZW2_s, _mm512_permute_pd(z20, 0x55)));
        const __m512d z22 = _mm512_sub_pd(z9, z17);
        const __m512d z32 = _mm512_fmadd_pd(_mm512_maskz_loadu_pd(_tm, &twp[32]), z22, _mm512_mul_pd(_mm512_maskz_loadu_pd(_tm, &twp[40]), _mm512_permute_pd(z22, 0x55)));
        const __m512d z25 = _mm512_sub_pd(z13, z24);
        const __m512d z33 = _mm512_fmadd_pd(_mm512_maskz_loadu_pd(_tm, &twp[48]), z25, _mm512_mul_pd(_mm512_maskz_loadu_pd(_tm, &twp[56]), _mm512_permute_pd(z25, 0x55)));
        const __m512d z26 = _mm512_add_pd(z13, z24);
        const __m512d z30 = _mm512_fmadd_pd(_mm512_maskz_loadu_pd(_tm, &twp[0]), z26, _mm512_mul_pd(_mm512_maskz_loadu_pd(_tm, &twp[8]), _mm512_permute_pd(z26, 0x55)));
        const __m512d z28 = _mm512_sub_pd(z12, z27);
        const __m512d z34 = _mm512_fmadd_pd(_mm512_maskz_loadu_pd(_tm, &twp[64]), z28, _mm512_mul_pd(_mm512_maskz_loadu_pd(_tm, &twp[72]), _mm512_permute_pd(z28, 0x55)));
        const __m512d z29 = _mm512_add_pd(z12, z27);
        const __m512d z31 = _mm512_fmadd_pd(_mm512_maskz_loadu_pd(_tm, &twp[16]), z29, _mm512_mul_pd(_mm512_maskz_loadu_pd(_tm, &twp[24]), _mm512_permute_pd(z29, 0x55)));
        _mm512_mask_storeu_pd(&zout[2*((size_t)0*OLs + k)], _tm, z23);
        _mm512_mask_storeu_pd(&zout[2*((size_t)1*OLs + k)], _tm, z30);
        _mm512_mask_storeu_pd(&zout[2*((size_t)2*OLs + k)], _tm, z31);
        _mm512_mask_storeu_pd(&zout[2*((size_t)3*OLs + k)], _tm, z32);
        _mm512_mask_storeu_pd(&zout[2*((size_t)4*OLs + k)], _tm, z33);
        _mm512_mask_storeu_pd(&zout[2*((size_t)5*OLs + k)], _tm, z34);
        k = count;
    }
    if (k + 2 <= count) {  /* ladder: ymm pass, 2 complex */
        const double *twp = tw_re + (k / 4) * (size_t)80 + 2 * (k % 4);
        const __m256d z0 = _mm256_loadu_pd(&zin[2*((size_t)0*Ls + k)]);
        const __m256d z1 = _mm256_loadu_pd(&zin[2*((size_t)1*Ls + k)]);
        const __m256d z2 = _mm256_loadu_pd(&zin[2*((size_t)2*Ls + k)]);
        const __m256d z3 = _mm256_loadu_pd(&zin[2*((size_t)3*Ls + k)]);
        const __m256d z4 = _mm256_loadu_pd(&zin[2*((size_t)4*Ls + k)]);
        const __m256d z5 = _mm256_loadu_pd(&zin[2*((size_t)5*Ls + k)]);
        const __m256d z7 = _mm256_sub_pd(z2, z4);
        const __m256d z6 = _mm256_add_pd(z2, z4);
        const __m256d z8 = _mm256_xor_pd(_mm256_permute_pd(z7, 0x5), _M_RE_y);
        const __m256d z10 = _mm256_fnmadd_pd(_mm256_set1_pd(0.49999999999999978), z6, z0);
        const __m256d z11 = _mm256_mul_pd(_ZW3_c, z8);
        const __m256d z9 = _mm256_add_pd(z0, z6);
        const __m256d z12 = _mm256_sub_pd(z10, z11);
        const __m256d z13 = _mm256_add_pd(z10, z11);
        const __m256d z15 = _mm256_sub_pd(z3, z5);
        const __m256d z14 = _mm256_add_pd(z3, z5);
        const __m256d z16 = _mm256_xor_pd(_mm256_permute_pd(z15, 0x5), _M_RE_y);
        const __m256d z18 = _mm256_fnmadd_pd(_mm256_set1_pd(0.49999999999999978), z14, z1);
        const __m256d z19 = _mm256_mul_pd(_ZW3_c, z16);
        const __m256d z20 = _mm256_sub_pd(z18, z19);
        const __m256d z21 = _mm256_add_pd(z18, z19);
        const __m256d z17 = _mm256_add_pd(z1, z14);
        const __m256d z23 = _mm256_add_pd(z9, z17);
        const __m256d z24 = _mm256_fmadd_pd(_ZW4_c, z21, _mm256_mul_pd(_ZW4_s, _mm256_permute_pd(z21, 0x5)));
        const __m256d z27 = _mm256_fmadd_pd(_ZW5_c, z20, _mm256_mul_pd(_ZW5_s, _mm256_permute_pd(z20, 0x5)));
        const __m256d z22 = _mm256_sub_pd(z9, z17);
        const __m256d z32 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[32]), z22, _mm256_mul_pd(_mm256_loadu_pd(&twp[40]), _mm256_permute_pd(z22, 0x5)));
        const __m256d z25 = _mm256_sub_pd(z13, z24);
        const __m256d z33 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[48]), z25, _mm256_mul_pd(_mm256_loadu_pd(&twp[56]), _mm256_permute_pd(z25, 0x5)));
        const __m256d z26 = _mm256_add_pd(z13, z24);
        const __m256d z30 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[0]), z26, _mm256_mul_pd(_mm256_loadu_pd(&twp[8]), _mm256_permute_pd(z26, 0x5)));
        const __m256d z28 = _mm256_sub_pd(z12, z27);
        const __m256d z34 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[64]), z28, _mm256_mul_pd(_mm256_loadu_pd(&twp[72]), _mm256_permute_pd(z28, 0x5)));
        const __m256d z29 = _mm256_add_pd(z12, z27);
        const __m256d z31 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[16]), z29, _mm256_mul_pd(_mm256_loadu_pd(&twp[24]), _mm256_permute_pd(z29, 0x5)));
        _mm256_storeu_pd(&zout[2*((size_t)0*OLs + k)], z23);
        _mm256_storeu_pd(&zout[2*((size_t)1*OLs + k)], z30);
        _mm256_storeu_pd(&zout[2*((size_t)2*OLs + k)], z31);
        _mm256_storeu_pd(&zout[2*((size_t)3*OLs + k)], z32);
        _mm256_storeu_pd(&zout[2*((size_t)4*OLs + k)], z33);
        _mm256_storeu_pd(&zout[2*((size_t)5*OLs + k)], z34);
        k += 2;
    }
    if (k < count) {  /* ladder: xmm pass, 1 complex */
        const double *twp = tw_re + (k / 4) * (size_t)80 + 2 * (k % 4);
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
        const __m128d z11 = _mm_mul_pd(_ZW6_c, z8);
        const __m128d z9 = _mm_add_pd(z0, z6);
        const __m128d z12 = _mm_sub_pd(z10, z11);
        const __m128d z13 = _mm_add_pd(z10, z11);
        const __m128d z15 = _mm_sub_pd(z3, z5);
        const __m128d z14 = _mm_add_pd(z3, z5);
        const __m128d z16 = _mm_xor_pd(_mm_permute_pd(z15, 0x1), _M_RE_n);
        const __m128d z18 = _mm_fnmadd_pd(_mm_set1_pd(0.49999999999999978), z14, z1);
        const __m128d z19 = _mm_mul_pd(_ZW6_c, z16);
        const __m128d z20 = _mm_sub_pd(z18, z19);
        const __m128d z21 = _mm_add_pd(z18, z19);
        const __m128d z17 = _mm_add_pd(z1, z14);
        const __m128d z23 = _mm_add_pd(z9, z17);
        const __m128d z24 = _mm_fmadd_pd(_ZW7_c, z21, _mm_mul_pd(_ZW7_s, _mm_permute_pd(z21, 0x1)));
        const __m128d z27 = _mm_fmadd_pd(_ZW8_c, z20, _mm_mul_pd(_ZW8_s, _mm_permute_pd(z20, 0x1)));
        const __m128d z22 = _mm_sub_pd(z9, z17);
        const __m128d z32 = _mm_fmadd_pd(_mm_loadu_pd(&twp[32]), z22, _mm_mul_pd(_mm_loadu_pd(&twp[40]), _mm_permute_pd(z22, 0x1)));
        const __m128d z25 = _mm_sub_pd(z13, z24);
        const __m128d z33 = _mm_fmadd_pd(_mm_loadu_pd(&twp[48]), z25, _mm_mul_pd(_mm_loadu_pd(&twp[56]), _mm_permute_pd(z25, 0x1)));
        const __m128d z26 = _mm_add_pd(z13, z24);
        const __m128d z30 = _mm_fmadd_pd(_mm_loadu_pd(&twp[0]), z26, _mm_mul_pd(_mm_loadu_pd(&twp[8]), _mm_permute_pd(z26, 0x1)));
        const __m128d z28 = _mm_sub_pd(z12, z27);
        const __m128d z34 = _mm_fmadd_pd(_mm_loadu_pd(&twp[64]), z28, _mm_mul_pd(_mm_loadu_pd(&twp[72]), _mm_permute_pd(z28, 0x1)));
        const __m128d z29 = _mm_add_pd(z12, z27);
        const __m128d z31 = _mm_fmadd_pd(_mm_loadu_pd(&twp[16]), z29, _mm_mul_pd(_mm_loadu_pd(&twp[24]), _mm_permute_pd(z29, 0x1)));
        _mm_storeu_pd(&zout[2*((size_t)0*OLs + k)], z23);
        _mm_storeu_pd(&zout[2*((size_t)1*OLs + k)], z30);
        _mm_storeu_pd(&zout[2*((size_t)2*OLs + k)], z31);
        _mm_storeu_pd(&zout[2*((size_t)3*OLs + k)], z32);
        _mm_storeu_pd(&zout[2*((size_t)4*OLs + k)], z33);
        _mm_storeu_pd(&zout[2*((size_t)5*OLs + k)], z34);
    }
}
