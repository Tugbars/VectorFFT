/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix6_z_t2h_bwd_avx512 - the first backward stage, of radix 6, of a real transform of N = R1 x
 * R2 points: from the half spectrum to the transforms of the packed columns.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   R1 = 6 is the radix of this stage. Its input is the half spectrum X[0..N/2]. For each column
 *   p the legs are the bins X[q*R2 + p], read directly for q below R1/2 and, conjugated, from the
 *   mirror bin above. The stage takes the backward DFT of the R1 legs, multiplies each output by
 *   its twiddle, and joins the two real results into the packed values at p and at the mirror R2
 *   - p. They are stored turned, column p and packed leg c at zout[2*(p*OLs + c)], for the
 *   backward kernel n1 of the next stage. Not normalized.
 *   tw_re holds the twiddle records: one set for each group of 4 of columns, in sequence, and
 *   then the set of the two columns that are their own mirrors, at index (count + 2) / 4. A set
 *   is 5 records of 16 values: the cosines of the columns, each twice, and then their sines with
 *   alternating sign. The caller passes them conjugated. Ls and OLs are the distances between the
 *   legs of the input and of the output. tw_im, Gs and OGs are not used.
 *   `count` is R2/2, the number of stored columns. The columns 1 to count - 1 run four for each
 *   iteration of the main loop, then two at 256 bits and a last one in 128-bit vectors. The
 *   columns 0 and count are their own mirrors: they run together, as one pass of two lanes at 256
 *   bits.
 *
 * Figures, one iteration of the main loop: 4 columns
 *   register width         512 bits (zmm): 8 doubles in a register, 32 registers
 *   arithmetic             60: 19 add/sub, 9 mul, 12 fused multiply-add, 20 sign flips
 *   shuffles               36
 *   loads / stores         19 / 24
 *   values alive at once   9 at most, in the order written
 *   stack, GCC 16.2 -O3    0 stores, 0 reads (whole function, widest registers)
 *
 * Made by
 *   gen_radix.exe 6 --cil-t2h --cil-bwd --isa avx512 --uarch sapphire_rapids_avx512 --emit-c
 */
#include <immintrin.h>
#include <stddef.h>

static const __m512d _M_IM = { 0.0, -0.0, 0.0, -0.0, 0.0, -0.0, 0.0, -0.0 };  /* negate im lanes: conj, x*(-i) */
static const __m256d _M_IM_y = { 0.0, -0.0, 0.0, -0.0 };  /* the 256-bit arms' twin */
static const __m128d _M_IM_n = { 0.0, -0.0 };  /* tail twin */
static const __m512d _M_RE = { -0.0, 0.0, -0.0, 0.0, -0.0, 0.0, -0.0, 0.0 };  /* negate re lanes: x*(+i) */
static const __m256d _M_RE_y = { -0.0, 0.0, -0.0, 0.0 };  /* the 256-bit arms' twin */
static const __m128d _M_RE_n = { -0.0, 0.0 };  /* tail twin */
static const __m256d _M_IMHI = { 0.0, 0.0, 0.0, -0.0 };  /* conj lane 1 only (the special gather) */
static const __m512d _ZW0_c = { 0.86602540378443871, 0.86602540378443871, 0.86602540378443871, 0.86602540378443871, 0.86602540378443871, 0.86602540378443871, 0.86602540378443871, 0.86602540378443871 };
static const __m512d _ZW0_s = { -0, 0, -0, 0, -0, 0, -0, 0 };
static const __m512d _ZW1_c = { 0.50000000000000011, 0.50000000000000011, 0.50000000000000011, 0.50000000000000011, 0.50000000000000011, 0.50000000000000011, 0.50000000000000011, 0.50000000000000011 };
static const __m512d _ZW1_s = { -0.8660254037844386, 0.8660254037844386, -0.8660254037844386, 0.8660254037844386, -0.8660254037844386, 0.8660254037844386, -0.8660254037844386, 0.8660254037844386 };
static const __m128d _ZW10_c = { -0.49999999999999978, -0.49999999999999978 };
static const __m128d _ZW10_s = { -0.86602540378443871, 0.86602540378443871 };
static const __m128d _ZW11_c = { 1, 1 };
static const __m128d _ZW11_s = { -1, 1 };
static const __m512d _ZW2_c = { -0.49999999999999978, -0.49999999999999978, -0.49999999999999978, -0.49999999999999978, -0.49999999999999978, -0.49999999999999978, -0.49999999999999978, -0.49999999999999978 };
static const __m512d _ZW2_s = { -0.86602540378443871, 0.86602540378443871, -0.86602540378443871, 0.86602540378443871, -0.86602540378443871, 0.86602540378443871, -0.86602540378443871, 0.86602540378443871 };
static const __m512d _ZW3_c = { 1, 1, 1, 1, 1, 1, 1, 1 };
static const __m512d _ZW3_s = { -1, 1, -1, 1, -1, 1, -1, 1 };
static const __m256d _ZW4_c = { 0.86602540378443871, 0.86602540378443871, 0.86602540378443871, 0.86602540378443871 };
static const __m256d _ZW4_s = { -0, 0, -0, 0 };
static const __m256d _ZW5_c = { 0.50000000000000011, 0.50000000000000011, 0.50000000000000011, 0.50000000000000011 };
static const __m256d _ZW5_s = { -0.8660254037844386, 0.8660254037844386, -0.8660254037844386, 0.8660254037844386 };
static const __m256d _ZW6_c = { -0.49999999999999978, -0.49999999999999978, -0.49999999999999978, -0.49999999999999978 };
static const __m256d _ZW6_s = { -0.86602540378443871, 0.86602540378443871, -0.86602540378443871, 0.86602540378443871 };
static const __m256d _ZW7_c = { 1, 1, 1, 1 };
static const __m256d _ZW7_s = { -1, 1, -1, 1 };
static const __m128d _ZW8_c = { 0.86602540378443871, 0.86602540378443871 };
static const __m128d _ZW8_s = { -0, 0 };
static const __m128d _ZW9_c = { 0.50000000000000011, 0.50000000000000011 };
static const __m128d _ZW9_s = { -0.8660254037844386, 0.8660254037844386 };

__attribute__((target("avx512f,avx512dq,avx512vl,fma")))
void radix6_z_t2h_bwd_avx512(
    const double * __restrict__ zin,
    const double * __restrict__ zin_unused,
    double       * __restrict__ zout,
    double       * __restrict__ zout_unused,
    const double * tw_re, const double * tw_im,
    size_t Ls, size_t Gs, size_t OLs, size_t OGs, size_t count)
{
    (void)zin_unused; (void)zout_unused; (void)tw_im; (void)Gs; (void)OGs;
    size_t k = 1;
    for (; k + 4 <= count; k += 4) {
        const double *twp = tw_re + ((k - 1) / 4) * (size_t)80;
        { /* the column quad (k .. k+3) */
        const __m512d z0 = _mm512_loadu_pd(&zin[2*((size_t)0*Ls + k)]);
        const __m512d z1 = _mm512_loadu_pd(&zin[2*((size_t)1*Ls + k)]);
        const __m512d z2 = _mm512_loadu_pd(&zin[2*((size_t)2*Ls + k)]);
        const __m512d z3 = _mm512_xor_pd(_mm512_shuffle_f64x2(_mm512_loadu_pd(&zin[2*((size_t)3*Ls - k - 3)]), _mm512_loadu_pd(&zin[2*((size_t)3*Ls - k - 3)]), 0x1B), _M_IM);
        const __m512d z4 = _mm512_xor_pd(_mm512_shuffle_f64x2(_mm512_loadu_pd(&zin[2*((size_t)2*Ls - k - 3)]), _mm512_loadu_pd(&zin[2*((size_t)2*Ls - k - 3)]), 0x1B), _M_IM);
        const __m512d z5 = _mm512_xor_pd(_mm512_shuffle_f64x2(_mm512_loadu_pd(&zin[2*((size_t)1*Ls - k - 3)]), _mm512_loadu_pd(&zin[2*((size_t)1*Ls - k - 3)]), 0x1B), _M_IM);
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
        const __m512d z24 = _mm512_fmadd_pd(_ZW1_c, z21, _mm512_mul_pd(_ZW1_s, _mm512_permute_pd(z21, 0x55)));
        const __m512d z27 = _mm512_fmadd_pd(_ZW2_c, z20, _mm512_mul_pd(_ZW2_s, _mm512_permute_pd(z20, 0x55)));
        const __m512d z22 = _mm512_sub_pd(z9, z17);
        const __m512d z26 = _mm512_add_pd(z13, z24);
        const __m512d z28 = _mm512_sub_pd(z12, z27);
        const __m512d z32 = _mm512_fmadd_pd(_mm512_loadu_pd(&twp[32]), z22, _mm512_mul_pd(_mm512_loadu_pd(&twp[40]), _mm512_permute_pd(z22, 0x55)));
        const __m512d z25 = _mm512_sub_pd(z13, z24);
        const __m512d z29 = _mm512_add_pd(z12, z27);
        const __m512d z30 = _mm512_fmadd_pd(_mm512_loadu_pd(&twp[0]), z26, _mm512_mul_pd(_mm512_loadu_pd(&twp[8]), _mm512_permute_pd(z26, 0x55)));
        const __m512d z34 = _mm512_fmadd_pd(_mm512_loadu_pd(&twp[64]), z28, _mm512_mul_pd(_mm512_loadu_pd(&twp[72]), _mm512_permute_pd(z28, 0x55)));
        const __m512d z23 = _mm512_add_pd(z9, z17);
        const __m512d z41 = _mm512_sub_pd(z23, _mm512_xor_pd(_mm512_permute_pd(z30, 0x55), _M_IM));
        const __m512d z31 = _mm512_fmadd_pd(_mm512_loadu_pd(&twp[16]), z29, _mm512_mul_pd(_mm512_loadu_pd(&twp[24]), _mm512_permute_pd(z29, 0x55)));
        const __m512d z38 = _mm512_fnmadd_pd(_ZW3_s, _mm512_permute_pd(z32, 0x55), z31);
        const __m512d z42 = _mm512_sub_pd(z31, _mm512_xor_pd(_mm512_permute_pd(z32, 0x55), _M_IM));
        const __m512d z33 = _mm512_fmadd_pd(_mm512_loadu_pd(&twp[48]), z25, _mm512_mul_pd(_mm512_loadu_pd(&twp[56]), _mm512_permute_pd(z25, 0x55)));
        const __m512d z43 = _mm512_sub_pd(z33, _mm512_xor_pd(_mm512_permute_pd(z34, 0x55), _M_IM));
        const __m512d z36 = _mm512_fnmadd_pd(_ZW3_s, _mm512_permute_pd(z30, 0x55), z23);
        const __m512d z40 = _mm512_fnmadd_pd(_ZW3_s, _mm512_permute_pd(z34, 0x55), z33);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 0)], _mm512_castpd512_pd128(z41));
        _mm_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + 0)], _mm512_extractf64x2_pd(z41, 1));
        _mm_storeu_pd(&zout[2*(((size_t)k + 2)*OLs + 0)], _mm512_extractf64x2_pd(z41, 2));
        _mm_storeu_pd(&zout[2*(((size_t)k + 3)*OLs + 0)], _mm512_extractf64x2_pd(z41, 3));
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 1)], _mm512_castpd512_pd128(z42));
        _mm_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + 1)], _mm512_extractf64x2_pd(z42, 1));
        _mm_storeu_pd(&zout[2*(((size_t)k + 2)*OLs + 1)], _mm512_extractf64x2_pd(z42, 2));
        _mm_storeu_pd(&zout[2*(((size_t)k + 3)*OLs + 1)], _mm512_extractf64x2_pd(z42, 3));
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 2)], _mm512_castpd512_pd128(z43));
        _mm_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + 2)], _mm512_extractf64x2_pd(z43, 1));
        _mm_storeu_pd(&zout[2*(((size_t)k + 2)*OLs + 2)], _mm512_extractf64x2_pd(z43, 2));
        _mm_storeu_pd(&zout[2*(((size_t)k + 3)*OLs + 2)], _mm512_extractf64x2_pd(z43, 3));
        _mm_storeu_pd(&zout[2*(((size_t)Ls - k - 0)*OLs + 0)], _mm_xor_pd(_mm512_castpd512_pd128(z36), _M_IM_n));
        _mm_storeu_pd(&zout[2*(((size_t)Ls - k - 1)*OLs + 0)], _mm_xor_pd(_mm512_extractf64x2_pd(z36, 1), _M_IM_n));
        _mm_storeu_pd(&zout[2*(((size_t)Ls - k - 2)*OLs + 0)], _mm_xor_pd(_mm512_extractf64x2_pd(z36, 2), _M_IM_n));
        _mm_storeu_pd(&zout[2*(((size_t)Ls - k - 3)*OLs + 0)], _mm_xor_pd(_mm512_extractf64x2_pd(z36, 3), _M_IM_n));
        _mm_storeu_pd(&zout[2*(((size_t)Ls - k - 0)*OLs + 1)], _mm_xor_pd(_mm512_castpd512_pd128(z38), _M_IM_n));
        _mm_storeu_pd(&zout[2*(((size_t)Ls - k - 1)*OLs + 1)], _mm_xor_pd(_mm512_extractf64x2_pd(z38, 1), _M_IM_n));
        _mm_storeu_pd(&zout[2*(((size_t)Ls - k - 2)*OLs + 1)], _mm_xor_pd(_mm512_extractf64x2_pd(z38, 2), _M_IM_n));
        _mm_storeu_pd(&zout[2*(((size_t)Ls - k - 3)*OLs + 1)], _mm_xor_pd(_mm512_extractf64x2_pd(z38, 3), _M_IM_n));
        _mm_storeu_pd(&zout[2*(((size_t)Ls - k - 0)*OLs + 2)], _mm_xor_pd(_mm512_castpd512_pd128(z40), _M_IM_n));
        _mm_storeu_pd(&zout[2*(((size_t)Ls - k - 1)*OLs + 2)], _mm_xor_pd(_mm512_extractf64x2_pd(z40, 1), _M_IM_n));
        _mm_storeu_pd(&zout[2*(((size_t)Ls - k - 2)*OLs + 2)], _mm_xor_pd(_mm512_extractf64x2_pd(z40, 2), _M_IM_n));
        _mm_storeu_pd(&zout[2*(((size_t)Ls - k - 3)*OLs + 2)], _mm_xor_pd(_mm512_extractf64x2_pd(z40, 3), _M_IM_n));
        }
    }
    if (k + 2 <= count) {  /* two regular columns: the same DAG at 256 bits, the record's lanes 0 and 1 */
        const double *twp = tw_re + ((k - 1) / 4) * (size_t)80;
        { /* a regular column pair at 256 bits */
        const __m256d z0 = _mm256_loadu_pd(&zin[2*((size_t)0*Ls + k)]);
        const __m256d z1 = _mm256_loadu_pd(&zin[2*((size_t)1*Ls + k)]);
        const __m256d z2 = _mm256_loadu_pd(&zin[2*((size_t)2*Ls + k)]);
        const __m256d z3 = _mm256_xor_pd(_mm256_permute4x64_pd(_mm256_loadu_pd(&zin[2*((size_t)3*Ls - k - 1)]), 0x4E), _M_IM_y);
        const __m256d z4 = _mm256_xor_pd(_mm256_permute4x64_pd(_mm256_loadu_pd(&zin[2*((size_t)2*Ls - k - 1)]), 0x4E), _M_IM_y);
        const __m256d z5 = _mm256_xor_pd(_mm256_permute4x64_pd(_mm256_loadu_pd(&zin[2*((size_t)1*Ls - k - 1)]), 0x4E), _M_IM_y);
        const __m256d z7 = _mm256_sub_pd(z2, z4);
        const __m256d z6 = _mm256_add_pd(z2, z4);
        const __m256d z8 = _mm256_xor_pd(_mm256_permute_pd(z7, 0x5), _M_RE_y);
        const __m256d z10 = _mm256_fnmadd_pd(_mm256_set1_pd(0.49999999999999978), z6, z0);
        const __m256d z11 = _mm256_mul_pd(_ZW4_c, z8);
        const __m256d z9 = _mm256_add_pd(z0, z6);
        const __m256d z13 = _mm256_add_pd(z10, z11);
        const __m256d z12 = _mm256_sub_pd(z10, z11);
        const __m256d z15 = _mm256_sub_pd(z3, z5);
        const __m256d z14 = _mm256_add_pd(z3, z5);
        const __m256d z16 = _mm256_xor_pd(_mm256_permute_pd(z15, 0x5), _M_RE_y);
        const __m256d z18 = _mm256_fnmadd_pd(_mm256_set1_pd(0.49999999999999978), z14, z1);
        const __m256d z19 = _mm256_mul_pd(_ZW4_c, z16);
        const __m256d z21 = _mm256_add_pd(z18, z19);
        const __m256d z17 = _mm256_add_pd(z1, z14);
        const __m256d z20 = _mm256_sub_pd(z18, z19);
        const __m256d z24 = _mm256_fmadd_pd(_ZW5_c, z21, _mm256_mul_pd(_ZW5_s, _mm256_permute_pd(z21, 0x5)));
        const __m256d z22 = _mm256_sub_pd(z9, z17);
        const __m256d z27 = _mm256_fmadd_pd(_ZW6_c, z20, _mm256_mul_pd(_ZW6_s, _mm256_permute_pd(z20, 0x5)));
        const __m256d z26 = _mm256_add_pd(z13, z24);
        const __m256d z32 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[32]), z22, _mm256_mul_pd(_mm256_loadu_pd(&twp[40]), _mm256_permute_pd(z22, 0x5)));
        const __m256d z28 = _mm256_sub_pd(z12, z27);
        const __m256d z29 = _mm256_add_pd(z12, z27);
        const __m256d z30 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[0]), z26, _mm256_mul_pd(_mm256_loadu_pd(&twp[8]), _mm256_permute_pd(z26, 0x5)));
        const __m256d z23 = _mm256_add_pd(z9, z17);
        const __m256d z25 = _mm256_sub_pd(z13, z24);
        const __m256d z31 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[16]), z29, _mm256_mul_pd(_mm256_loadu_pd(&twp[24]), _mm256_permute_pd(z29, 0x5)));
        const __m256d z34 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[64]), z28, _mm256_mul_pd(_mm256_loadu_pd(&twp[72]), _mm256_permute_pd(z28, 0x5)));
        const __m256d z33 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[48]), z25, _mm256_mul_pd(_mm256_loadu_pd(&twp[56]), _mm256_permute_pd(z25, 0x5)));
        const __m256d z43 = _mm256_addsub_pd(z33, _mm256_permute_pd(z34, 0x5));
        const __m256d z36 = _mm256_fnmadd_pd(_ZW7_s, _mm256_permute_pd(z30, 0x5), z23);
        const __m256d z38 = _mm256_fnmadd_pd(_ZW7_s, _mm256_permute_pd(z32, 0x5), z31);
        const __m256d z46 = _mm256_permute2f128_pd(z36, z38, 0x20);
        const __m256d z47 = _mm256_permute2f128_pd(z36, z38, 0x31);
        const __m256d z40 = _mm256_fnmadd_pd(_ZW7_s, _mm256_permute_pd(z34, 0x5), z33);
        const __m256d z41 = _mm256_addsub_pd(z23, _mm256_permute_pd(z30, 0x5));
        const __m256d z42 = _mm256_addsub_pd(z31, _mm256_permute_pd(z32, 0x5));
        const __m256d z44 = _mm256_permute2f128_pd(z41, z42, 0x20);
        const __m256d z45 = _mm256_permute2f128_pd(z41, z42, 0x31);
        _mm256_storeu_pd(&zout[2*((size_t)k*OLs + 0)], z44);
        _mm256_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + 0)], z45);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 2)], _mm256_castpd256_pd128(z43));
        _mm_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + 2)], _mm256_extractf128_pd(z43, 1));
        _mm256_storeu_pd(&zout[2*(((size_t)Ls - k - 0)*OLs + 0)], _mm256_xor_pd(z46, _M_IM_y));
        _mm256_storeu_pd(&zout[2*(((size_t)Ls - k - 1)*OLs + 0)], _mm256_xor_pd(z47, _M_IM_y));
        _mm_storeu_pd(&zout[2*(((size_t)Ls - k - 0)*OLs + 2)], _mm_xor_pd(_mm256_castpd256_pd128(z40), _M_IM_n));
        _mm_storeu_pd(&zout[2*(((size_t)Ls - k - 1)*OLs + 2)], _mm_xor_pd(_mm256_extractf128_pd(z40, 1), _M_IM_n));
        }
        k += 2;
    }
    if (k < count) {  /* the last regular column: the same DAG at VEX-128, at its lane of the record */
        const double *twp = tw_re + ((k - 1) / 4) * (size_t)80 + 2 * ((k - 1) % 4);
        { /* the last regular column at VEX-128 */
        const __m128d z0 = _mm_loadu_pd(&zin[2*((size_t)0*Ls + k)]);
        const __m128d z1 = _mm_loadu_pd(&zin[2*((size_t)1*Ls + k)]);
        const __m128d z2 = _mm_loadu_pd(&zin[2*((size_t)2*Ls + k)]);
        const __m128d z3 = _mm_xor_pd(_mm_loadu_pd(&zin[2*((size_t)3*Ls - k - 0)]), _M_IM_n);
        const __m128d z4 = _mm_xor_pd(_mm_loadu_pd(&zin[2*((size_t)2*Ls - k - 0)]), _M_IM_n);
        const __m128d z5 = _mm_xor_pd(_mm_loadu_pd(&zin[2*((size_t)1*Ls - k - 0)]), _M_IM_n);
        const __m128d z7 = _mm_sub_pd(z2, z4);
        const __m128d z6 = _mm_add_pd(z2, z4);
        const __m128d z8 = _mm_xor_pd(_mm_permute_pd(z7, 0x1), _M_RE_n);
        const __m128d z10 = _mm_fnmadd_pd(_mm_set1_pd(0.49999999999999978), z6, z0);
        const __m128d z11 = _mm_mul_pd(_ZW8_c, z8);
        const __m128d z9 = _mm_add_pd(z0, z6);
        const __m128d z12 = _mm_sub_pd(z10, z11);
        const __m128d z13 = _mm_add_pd(z10, z11);
        const __m128d z15 = _mm_sub_pd(z3, z5);
        const __m128d z14 = _mm_add_pd(z3, z5);
        const __m128d z16 = _mm_xor_pd(_mm_permute_pd(z15, 0x1), _M_RE_n);
        const __m128d z18 = _mm_fnmadd_pd(_mm_set1_pd(0.49999999999999978), z14, z1);
        const __m128d z19 = _mm_mul_pd(_ZW8_c, z16);
        const __m128d z20 = _mm_sub_pd(z18, z19);
        const __m128d z21 = _mm_add_pd(z18, z19);
        const __m128d z17 = _mm_add_pd(z1, z14);
        const __m128d z24 = _mm_fmadd_pd(_ZW9_c, z21, _mm_mul_pd(_ZW9_s, _mm_permute_pd(z21, 0x1)));
        const __m128d z27 = _mm_fmadd_pd(_ZW10_c, z20, _mm_mul_pd(_ZW10_s, _mm_permute_pd(z20, 0x1)));
        const __m128d z22 = _mm_sub_pd(z9, z17);
        const __m128d z26 = _mm_add_pd(z13, z24);
        const __m128d z28 = _mm_sub_pd(z12, z27);
        const __m128d z32 = _mm_fmadd_pd(_mm_loadu_pd(&twp[32]), z22, _mm_mul_pd(_mm_loadu_pd(&twp[40]), _mm_permute_pd(z22, 0x1)));
        const __m128d z25 = _mm_sub_pd(z13, z24);
        const __m128d z29 = _mm_add_pd(z12, z27);
        const __m128d z30 = _mm_fmadd_pd(_mm_loadu_pd(&twp[0]), z26, _mm_mul_pd(_mm_loadu_pd(&twp[8]), _mm_permute_pd(z26, 0x1)));
        const __m128d z34 = _mm_fmadd_pd(_mm_loadu_pd(&twp[64]), z28, _mm_mul_pd(_mm_loadu_pd(&twp[72]), _mm_permute_pd(z28, 0x1)));
        const __m128d z23 = _mm_add_pd(z9, z17);
        const __m128d z41 = _mm_addsub_pd(z23, _mm_permute_pd(z30, 0x1));
        const __m128d z31 = _mm_fmadd_pd(_mm_loadu_pd(&twp[16]), z29, _mm_mul_pd(_mm_loadu_pd(&twp[24]), _mm_permute_pd(z29, 0x1)));
        const __m128d z38 = _mm_fnmadd_pd(_ZW11_s, _mm_permute_pd(z32, 0x1), z31);
        const __m128d z42 = _mm_addsub_pd(z31, _mm_permute_pd(z32, 0x1));
        const __m128d z33 = _mm_fmadd_pd(_mm_loadu_pd(&twp[48]), z25, _mm_mul_pd(_mm_loadu_pd(&twp[56]), _mm_permute_pd(z25, 0x1)));
        const __m128d z43 = _mm_addsub_pd(z33, _mm_permute_pd(z34, 0x1));
        const __m128d z36 = _mm_fnmadd_pd(_ZW11_s, _mm_permute_pd(z30, 0x1), z23);
        const __m128d z40 = _mm_fnmadd_pd(_ZW11_s, _mm_permute_pd(z34, 0x1), z33);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 0)], z41);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 1)], z42);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 2)], z43);
        _mm_storeu_pd(&zout[2*(((size_t)Ls - k - 0)*OLs + 0)], _mm_xor_pd(z36, _M_IM_n));
        _mm_storeu_pd(&zout[2*(((size_t)Ls - k - 0)*OLs + 1)], _mm_xor_pd(z38, _M_IM_n));
        _mm_storeu_pd(&zout[2*(((size_t)Ls - k - 0)*OLs + 2)], _mm_xor_pd(z40, _M_IM_n));
        }
    }
    {  /* the self-mirrored columns 0 and count: one 2-lane pass at 256 bits */
        const double *twp = tw_re + ((count + 2) / 4) * (size_t)80;
        { /* the self-mirrored columns 0 and count */
        const __m256d z0 = _mm256_insertf128_pd(_mm256_castpd128_pd256(_mm_loadu_pd(&zin[2*((size_t)0*Ls)])), _mm_loadu_pd(&zin[2*((size_t)0*Ls + count)]), 1);
        const __m256d z1 = _mm256_insertf128_pd(_mm256_castpd128_pd256(_mm_loadu_pd(&zin[2*((size_t)1*Ls)])), _mm_loadu_pd(&zin[2*((size_t)1*Ls + count)]), 1);
        const __m256d z2 = _mm256_insertf128_pd(_mm256_castpd128_pd256(_mm_loadu_pd(&zin[2*((size_t)2*Ls)])), _mm_loadu_pd(&zin[2*((size_t)2*Ls + count)]), 1);
        const __m256d z3 = _mm256_xor_pd(_mm256_insertf128_pd(_mm256_castpd128_pd256(_mm_loadu_pd(&zin[2*((size_t)3*Ls)])), _mm_loadu_pd(&zin[2*((size_t)2*Ls + count)]), 1), _M_IMHI);
        const __m256d z4 = _mm256_xor_pd(_mm256_insertf128_pd(_mm256_castpd128_pd256(_mm_loadu_pd(&zin[2*((size_t)2*Ls)])), _mm_loadu_pd(&zin[2*((size_t)1*Ls + count)]), 1), _M_IM_y);
        const __m256d z5 = _mm256_xor_pd(_mm256_insertf128_pd(_mm256_castpd128_pd256(_mm_loadu_pd(&zin[2*((size_t)1*Ls)])), _mm_loadu_pd(&zin[2*((size_t)0*Ls + count)]), 1), _M_IM_y);
        const __m256d z7 = _mm256_sub_pd(z2, z4);
        const __m256d z6 = _mm256_add_pd(z2, z4);
        const __m256d z8 = _mm256_xor_pd(_mm256_permute_pd(z7, 0x5), _M_RE_y);
        const __m256d z10 = _mm256_fnmadd_pd(_mm256_set1_pd(0.49999999999999978), z6, z0);
        const __m256d z11 = _mm256_mul_pd(_ZW4_c, z8);
        const __m256d z9 = _mm256_add_pd(z0, z6);
        const __m256d z12 = _mm256_sub_pd(z10, z11);
        const __m256d z13 = _mm256_add_pd(z10, z11);
        const __m256d z15 = _mm256_sub_pd(z3, z5);
        const __m256d z14 = _mm256_add_pd(z3, z5);
        const __m256d z16 = _mm256_xor_pd(_mm256_permute_pd(z15, 0x5), _M_RE_y);
        const __m256d z18 = _mm256_fnmadd_pd(_mm256_set1_pd(0.49999999999999978), z14, z1);
        const __m256d z19 = _mm256_mul_pd(_ZW4_c, z16);
        const __m256d z20 = _mm256_sub_pd(z18, z19);
        const __m256d z21 = _mm256_add_pd(z18, z19);
        const __m256d z17 = _mm256_add_pd(z1, z14);
        const __m256d z23 = _mm256_add_pd(z9, z17);
        const __m256d z24 = _mm256_fmadd_pd(_ZW5_c, z21, _mm256_mul_pd(_ZW5_s, _mm256_permute_pd(z21, 0x5)));
        const __m256d z27 = _mm256_fmadd_pd(_ZW6_c, z20, _mm256_mul_pd(_ZW6_s, _mm256_permute_pd(z20, 0x5)));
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
        { const __m256d _u = _mm256_unpacklo_pd(z23, z30);
          _mm_storeu_pd(&zout[2*((size_t)0)], _mm256_castpd256_pd128(_u));
          _mm_storeu_pd(&zout[2*((size_t)count*OLs + 0)], _mm256_extractf128_pd(_u, 1)); }
        { const __m256d _u = _mm256_unpacklo_pd(z31, z32);
          _mm_storeu_pd(&zout[2*((size_t)1)], _mm256_castpd256_pd128(_u));
          _mm_storeu_pd(&zout[2*((size_t)count*OLs + 1)], _mm256_extractf128_pd(_u, 1)); }
        { const __m256d _u = _mm256_unpacklo_pd(z33, z34);
          _mm_storeu_pd(&zout[2*((size_t)2)], _mm256_castpd256_pd128(_u));
          _mm_storeu_pd(&zout[2*((size_t)count*OLs + 2)], _mm256_extractf128_pd(_u, 1)); }
        }
    }
}
