/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix10_z_t2m_fwd_avx512 - the last forward stage, of radix 10, of a real transform of N = R1 x
 * R2 points: from the half spectra of the real columns to the half spectrum.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   R1 = 10 is the radix of this stage. Its input is the plane that the real first stage (r2z)
 *   left: R1 rows, Ls apart, each the half spectrum of one real column of R2 points, with R2/2
 *   slots stored. For each column p this stage multiplies each leg by its twiddle and takes the
 *   forward DFT of the R1 legs. Output q goes to X[q*R2 + p] for q below R1/2, and otherwise,
 *   conjugated, to the mirror X[(R1 - q)*R2 - p], which lies in the unused half of a row. The
 *   result is the half spectrum X[0..N/2], the bins that a real input does not repeat. The stage
 *   works in place: zout may be zin.
 *   tw_re holds the twiddle records: one set for each group of 4 of columns, in sequence, and
 *   then the set of the two columns that are their own mirrors, at index (count + 2) / 4. A set
 *   is 9 records of 16 values: the cosines of the columns, each twice, and then their sines with
 *   alternating sign. Ls and OLs are the distances between the legs of the input and of the
 *   output. tw_im, Gs and OGs are not used.
 *   `count` is R2/2, the number of stored columns. The columns 1 to count - 1 run four for each
 *   iteration of the main loop, then two at 256 bits and a last one in 128-bit vectors. The
 *   columns 0 and count are their own mirrors: they run together, as one pass of two lanes at 256
 *   bits.
 *
 * Figures, one iteration of the main loop: 4 columns
 *   register width         512 bits (zmm): 8 doubles in a register, 32 registers
 *   arithmetic             77: 22 add/sub, 13 mul, 33 fused multiply-add, 9 sign flips
 *   shuffles               22
 *   loads / stores         28 / 10
 *   values alive at once   13 at most, in the order written
 *   stack, GCC 16.2 -O3    8 stores, 4 reads (whole function, widest registers)
 *
 * Made by
 *   gen_radix.exe 10 --cil-t2m --isa avx512 --uarch sapphire_rapids_avx512 --emit-c
 */
#include <immintrin.h>
#include <stddef.h>

static const __m512d _M_IM = { 0.0, -0.0, 0.0, -0.0, 0.0, -0.0, 0.0, -0.0 };  /* negate im lanes: conj, x*(-i) */
static const __m256d _M_IM_y = { 0.0, -0.0, 0.0, -0.0 };  /* the 256-bit arms' twin */
static const __m128d _M_IM_n = { 0.0, -0.0 };  /* tail twin */
static const __m512d _ZW0_c = { 0.80901699437494745, 0.80901699437494745, 0.80901699437494745, 0.80901699437494745, 0.80901699437494745, 0.80901699437494745, 0.80901699437494745, 0.80901699437494745 };
static const __m512d _ZW0_s = { 0.58778525229247314, -0.58778525229247314, 0.58778525229247314, -0.58778525229247314, 0.58778525229247314, -0.58778525229247314, 0.58778525229247314, -0.58778525229247314 };
static const __m512d _ZW1_c = { 0.30901699437494745, 0.30901699437494745, 0.30901699437494745, 0.30901699437494745, 0.30901699437494745, 0.30901699437494745, 0.30901699437494745, 0.30901699437494745 };
static const __m512d _ZW1_s = { 0.95105651629515353, -0.95105651629515353, 0.95105651629515353, -0.95105651629515353, 0.95105651629515353, -0.95105651629515353, 0.95105651629515353, -0.95105651629515353 };
static const __m128d _ZW10_c = { -0.30901699437494734, -0.30901699437494734 };
static const __m128d _ZW10_s = { 0.95105651629515364, -0.95105651629515364 };
static const __m128d _ZW11_c = { -0.80901699437494734, -0.80901699437494734 };
static const __m128d _ZW11_s = { 0.58778525229247325, -0.58778525229247325 };
static const __m512d _ZW2_c = { -0.30901699437494734, -0.30901699437494734, -0.30901699437494734, -0.30901699437494734, -0.30901699437494734, -0.30901699437494734, -0.30901699437494734, -0.30901699437494734 };
static const __m512d _ZW2_s = { 0.95105651629515364, -0.95105651629515364, 0.95105651629515364, -0.95105651629515364, 0.95105651629515364, -0.95105651629515364, 0.95105651629515364, -0.95105651629515364 };
static const __m512d _ZW3_c = { -0.80901699437494734, -0.80901699437494734, -0.80901699437494734, -0.80901699437494734, -0.80901699437494734, -0.80901699437494734, -0.80901699437494734, -0.80901699437494734 };
static const __m512d _ZW3_s = { 0.58778525229247325, -0.58778525229247325, 0.58778525229247325, -0.58778525229247325, 0.58778525229247325, -0.58778525229247325, 0.58778525229247325, -0.58778525229247325 };
static const __m256d _ZW4_c = { 0.80901699437494745, 0.80901699437494745, 0.80901699437494745, 0.80901699437494745 };
static const __m256d _ZW4_s = { 0.58778525229247314, -0.58778525229247314, 0.58778525229247314, -0.58778525229247314 };
static const __m256d _ZW5_c = { 0.30901699437494745, 0.30901699437494745, 0.30901699437494745, 0.30901699437494745 };
static const __m256d _ZW5_s = { 0.95105651629515353, -0.95105651629515353, 0.95105651629515353, -0.95105651629515353 };
static const __m256d _ZW6_c = { -0.30901699437494734, -0.30901699437494734, -0.30901699437494734, -0.30901699437494734 };
static const __m256d _ZW6_s = { 0.95105651629515364, -0.95105651629515364, 0.95105651629515364, -0.95105651629515364 };
static const __m256d _ZW7_c = { -0.80901699437494734, -0.80901699437494734, -0.80901699437494734, -0.80901699437494734 };
static const __m256d _ZW7_s = { 0.58778525229247325, -0.58778525229247325, 0.58778525229247325, -0.58778525229247325 };
static const __m128d _ZW8_c = { 0.80901699437494745, 0.80901699437494745 };
static const __m128d _ZW8_s = { 0.58778525229247314, -0.58778525229247314 };
static const __m128d _ZW9_c = { 0.30901699437494745, 0.30901699437494745 };
static const __m128d _ZW9_s = { 0.95105651629515353, -0.95105651629515353 };

__attribute__((target("avx512f,avx512dq,avx512vl,fma")))
void radix10_z_t2m_fwd_avx512(
    const double *            zin,
    const double *            zin_unused,
    double       *            zout,
    double       *            zout_unused,
    const double * tw_re, const double * tw_im,
    size_t Ls, size_t Gs, size_t OLs, size_t OGs, size_t count)
{
    (void)zin_unused; (void)zout_unused; (void)tw_im; (void)Gs; (void)OGs;
    size_t k = 1;
    for (; k + 4 <= count; k += 4) {
        const double *twp = tw_re + ((k - 1) / 4) * (size_t)144;
        { /* the column quad (k .. k+3) */
        const __m512d z0 = _mm512_loadu_pd(&zin[2*((size_t)0*Ls + k)]);
        const __m512d z1 = _mm512_loadu_pd(&zin[2*((size_t)1*Ls + k)]);
        const __m512d z3 = _mm512_loadu_pd(&zin[2*((size_t)2*Ls + k)]);
        const __m512d z5 = _mm512_loadu_pd(&zin[2*((size_t)3*Ls + k)]);
        const __m512d z7 = _mm512_loadu_pd(&zin[2*((size_t)4*Ls + k)]);
        const __m512d z9 = _mm512_loadu_pd(&zin[2*((size_t)5*Ls + k)]);
        const __m512d z11 = _mm512_loadu_pd(&zin[2*((size_t)6*Ls + k)]);
        const __m512d z13 = _mm512_loadu_pd(&zin[2*((size_t)7*Ls + k)]);
        const __m512d z15 = _mm512_loadu_pd(&zin[2*((size_t)8*Ls + k)]);
        const __m512d z17 = _mm512_loadu_pd(&zin[2*((size_t)9*Ls + k)]);
        const __m512d z2 = _mm512_fmadd_pd(_mm512_loadu_pd(&twp[0]), z1, _mm512_mul_pd(_mm512_loadu_pd(&twp[8]), _mm512_permute_pd(z1, 0x55)));
        const __m512d z4 = _mm512_fmadd_pd(_mm512_loadu_pd(&twp[16]), z3, _mm512_mul_pd(_mm512_loadu_pd(&twp[24]), _mm512_permute_pd(z3, 0x55)));
        const __m512d z6 = _mm512_fmadd_pd(_mm512_loadu_pd(&twp[32]), z5, _mm512_mul_pd(_mm512_loadu_pd(&twp[40]), _mm512_permute_pd(z5, 0x55)));
        const __m512d z8 = _mm512_fmadd_pd(_mm512_loadu_pd(&twp[48]), z7, _mm512_mul_pd(_mm512_loadu_pd(&twp[56]), _mm512_permute_pd(z7, 0x55)));
        const __m512d z10 = _mm512_fmadd_pd(_mm512_loadu_pd(&twp[64]), z9, _mm512_mul_pd(_mm512_loadu_pd(&twp[72]), _mm512_permute_pd(z9, 0x55)));
        const __m512d z12 = _mm512_fmadd_pd(_mm512_loadu_pd(&twp[80]), z11, _mm512_mul_pd(_mm512_loadu_pd(&twp[88]), _mm512_permute_pd(z11, 0x55)));
        const __m512d z23 = _mm512_sub_pd(z8, z12);
        const __m512d z20 = _mm512_add_pd(z8, z12);
        const __m512d z24 = _mm512_xor_pd(_mm512_permute_pd(z23, 0x55), _M_IM);
        const __m512d z14 = _mm512_fmadd_pd(_mm512_loadu_pd(&twp[96]), z13, _mm512_mul_pd(_mm512_loadu_pd(&twp[104]), _mm512_permute_pd(z13, 0x55)));
        const __m512d z41 = _mm512_sub_pd(z10, z14);
        const __m512d z38 = _mm512_add_pd(z10, z14);
        const __m512d z42 = _mm512_xor_pd(_mm512_permute_pd(z41, 0x55), _M_IM);
        const __m512d z16 = _mm512_fmadd_pd(_mm512_loadu_pd(&twp[112]), z15, _mm512_mul_pd(_mm512_loadu_pd(&twp[120]), _mm512_permute_pd(z15, 0x55)));
        const __m512d z19 = _mm512_add_pd(z4, z16);
        const __m512d z21 = _mm512_sub_pd(z4, z16);
        const __m512d z22 = _mm512_xor_pd(_mm512_permute_pd(z21, 0x55), _M_IM);
        const __m512d z27 = _mm512_fmadd_pd(_mm512_set1_pd(0.30901699437494745), z19, z0);
        const __m512d z32 = _mm512_fnmadd_pd(_mm512_set1_pd(0.80901699437494734), z19, z0);
        const __m512d z25 = _mm512_add_pd(z0, z19);
        const __m512d z28 = _mm512_fnmadd_pd(_mm512_set1_pd(0.80901699437494734), z20, z27);
        const __m512d z29 = _mm512_fmadd_pd(_mm512_set1_pd(0.61803398874989501), z24, z22);
        const __m512d z33 = _mm512_fmadd_pd(_mm512_set1_pd(0.30901699437494723), z20, z32);
        const __m512d z34 = _mm512_fnmadd_pd(_mm512_set1_pd(0.6180339887498949), z22, z24);
        const __m512d z26 = _mm512_add_pd(z25, z20);
        const __m512d z30 = _mm512_fnmadd_pd(_mm512_set1_pd(0.95105651629515353), z29, z28);
        const __m512d z31 = _mm512_fmadd_pd(_mm512_set1_pd(0.95105651629515353), z29, z28);
        const __m512d z35 = _mm512_fmadd_pd(_mm512_set1_pd(0.95105651629515364), z34, z33);
        const __m512d z36 = _mm512_fnmadd_pd(_mm512_set1_pd(0.95105651629515364), z34, z33);
        const __m512d z18 = _mm512_fmadd_pd(_mm512_loadu_pd(&twp[128]), z17, _mm512_mul_pd(_mm512_loadu_pd(&twp[136]), _mm512_permute_pd(z17, 0x55)));
        const __m512d z37 = _mm512_add_pd(z6, z18);
        const __m512d z39 = _mm512_sub_pd(z6, z18);
        const __m512d z40 = _mm512_xor_pd(_mm512_permute_pd(z39, 0x55), _M_IM);
        const __m512d z45 = _mm512_fmadd_pd(_mm512_set1_pd(0.30901699437494745), z37, z2);
        const __m512d z50 = _mm512_fnmadd_pd(_mm512_set1_pd(0.80901699437494734), z37, z2);
        const __m512d z46 = _mm512_fnmadd_pd(_mm512_set1_pd(0.80901699437494734), z38, z45);
        const __m512d z47 = _mm512_fmadd_pd(_mm512_set1_pd(0.61803398874989501), z42, z40);
        const __m512d z51 = _mm512_fmadd_pd(_mm512_set1_pd(0.30901699437494723), z38, z50);
        const __m512d z52 = _mm512_fnmadd_pd(_mm512_set1_pd(0.6180339887498949), z40, z42);
        const __m512d z43 = _mm512_add_pd(z2, z37);
        const __m512d z48 = _mm512_fnmadd_pd(_mm512_set1_pd(0.95105651629515353), z47, z46);
        const __m512d z49 = _mm512_fmadd_pd(_mm512_set1_pd(0.95105651629515353), z47, z46);
        const __m512d z53 = _mm512_fmadd_pd(_mm512_set1_pd(0.95105651629515364), z52, z51);
        const __m512d z54 = _mm512_fnmadd_pd(_mm512_set1_pd(0.95105651629515364), z52, z51);
        const __m512d z44 = _mm512_add_pd(z43, z38);
        const __m512d z55 = _mm512_sub_pd(z26, z44);
        const __m512d z56 = _mm512_add_pd(z26, z44);
        const __m512d z57 = _mm512_fmadd_pd(_ZW0_c, z49, _mm512_mul_pd(_ZW0_s, _mm512_permute_pd(z49, 0x55)));
        const __m512d z58 = _mm512_sub_pd(z31, z57);
        const __m512d z59 = _mm512_add_pd(z31, z57);
        const __m512d z60 = _mm512_fmadd_pd(_ZW1_c, z54, _mm512_mul_pd(_ZW1_s, _mm512_permute_pd(z54, 0x55)));
        const __m512d z61 = _mm512_sub_pd(z36, z60);
        const __m512d z62 = _mm512_add_pd(z36, z60);
        const __m512d z63 = _mm512_fmadd_pd(_ZW2_c, z53, _mm512_mul_pd(_ZW2_s, _mm512_permute_pd(z53, 0x55)));
        const __m512d z64 = _mm512_sub_pd(z35, z63);
        const __m512d z65 = _mm512_add_pd(z35, z63);
        const __m512d z66 = _mm512_fmadd_pd(_ZW3_c, z48, _mm512_mul_pd(_ZW3_s, _mm512_permute_pd(z48, 0x55)));
        const __m512d z67 = _mm512_sub_pd(z30, z66);
        const __m512d z68 = _mm512_add_pd(z30, z66);
        _mm512_storeu_pd(&zout[2*((size_t)0*OLs + k)], z56);
        _mm512_storeu_pd(&zout[2*((size_t)1*OLs + k)], z59);
        _mm512_storeu_pd(&zout[2*((size_t)2*OLs + k)], z62);
        _mm512_storeu_pd(&zout[2*((size_t)3*OLs + k)], z65);
        _mm512_storeu_pd(&zout[2*((size_t)4*OLs + k)], z68);
        _mm512_storeu_pd(&zout[2*((size_t)5*OLs - k - 3)], _mm512_xor_pd(_mm512_shuffle_f64x2(z55, z55, 0x1B), _M_IM));
        _mm512_storeu_pd(&zout[2*((size_t)4*OLs - k - 3)], _mm512_xor_pd(_mm512_shuffle_f64x2(z58, z58, 0x1B), _M_IM));
        _mm512_storeu_pd(&zout[2*((size_t)3*OLs - k - 3)], _mm512_xor_pd(_mm512_shuffle_f64x2(z61, z61, 0x1B), _M_IM));
        _mm512_storeu_pd(&zout[2*((size_t)2*OLs - k - 3)], _mm512_xor_pd(_mm512_shuffle_f64x2(z64, z64, 0x1B), _M_IM));
        _mm512_storeu_pd(&zout[2*((size_t)1*OLs - k - 3)], _mm512_xor_pd(_mm512_shuffle_f64x2(z67, z67, 0x1B), _M_IM));
        }
    }
    if (k + 2 <= count) {  /* two regular columns: the same DAG at 256 bits, the record's lanes 0 and 1 */
        const double *twp = tw_re + ((k - 1) / 4) * (size_t)144;
        { /* a regular column pair at 256 bits */
        const __m256d z0 = _mm256_loadu_pd(&zin[2*((size_t)0*Ls + k)]);
        const __m256d z1 = _mm256_loadu_pd(&zin[2*((size_t)1*Ls + k)]);
        const __m256d z3 = _mm256_loadu_pd(&zin[2*((size_t)2*Ls + k)]);
        const __m256d z5 = _mm256_loadu_pd(&zin[2*((size_t)3*Ls + k)]);
        const __m256d z7 = _mm256_loadu_pd(&zin[2*((size_t)4*Ls + k)]);
        const __m256d z9 = _mm256_loadu_pd(&zin[2*((size_t)5*Ls + k)]);
        const __m256d z11 = _mm256_loadu_pd(&zin[2*((size_t)6*Ls + k)]);
        const __m256d z13 = _mm256_loadu_pd(&zin[2*((size_t)7*Ls + k)]);
        const __m256d z15 = _mm256_loadu_pd(&zin[2*((size_t)8*Ls + k)]);
        const __m256d z17 = _mm256_loadu_pd(&zin[2*((size_t)9*Ls + k)]);
        const __m256d z2 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[0]), z1, _mm256_mul_pd(_mm256_loadu_pd(&twp[8]), _mm256_permute_pd(z1, 0x5)));
        const __m256d z4 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[16]), z3, _mm256_mul_pd(_mm256_loadu_pd(&twp[24]), _mm256_permute_pd(z3, 0x5)));
        const __m256d z6 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[32]), z5, _mm256_mul_pd(_mm256_loadu_pd(&twp[40]), _mm256_permute_pd(z5, 0x5)));
        const __m256d z8 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[48]), z7, _mm256_mul_pd(_mm256_loadu_pd(&twp[56]), _mm256_permute_pd(z7, 0x5)));
        const __m256d z10 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[64]), z9, _mm256_mul_pd(_mm256_loadu_pd(&twp[72]), _mm256_permute_pd(z9, 0x5)));
        const __m256d z12 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[80]), z11, _mm256_mul_pd(_mm256_loadu_pd(&twp[88]), _mm256_permute_pd(z11, 0x5)));
        const __m256d z23 = _mm256_sub_pd(z8, z12);
        const __m256d z20 = _mm256_add_pd(z8, z12);
        const __m256d z24 = _mm256_xor_pd(_mm256_permute_pd(z23, 0x5), _M_IM_y);
        const __m256d z14 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[96]), z13, _mm256_mul_pd(_mm256_loadu_pd(&twp[104]), _mm256_permute_pd(z13, 0x5)));
        const __m256d z41 = _mm256_sub_pd(z10, z14);
        const __m256d z38 = _mm256_add_pd(z10, z14);
        const __m256d z42 = _mm256_xor_pd(_mm256_permute_pd(z41, 0x5), _M_IM_y);
        const __m256d z16 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[112]), z15, _mm256_mul_pd(_mm256_loadu_pd(&twp[120]), _mm256_permute_pd(z15, 0x5)));
        const __m256d z19 = _mm256_add_pd(z4, z16);
        const __m256d z21 = _mm256_sub_pd(z4, z16);
        const __m256d z22 = _mm256_xor_pd(_mm256_permute_pd(z21, 0x5), _M_IM_y);
        const __m256d z27 = _mm256_fmadd_pd(_mm256_set1_pd(0.30901699437494745), z19, z0);
        const __m256d z32 = _mm256_fnmadd_pd(_mm256_set1_pd(0.80901699437494734), z19, z0);
        const __m256d z25 = _mm256_add_pd(z0, z19);
        const __m256d z28 = _mm256_fnmadd_pd(_mm256_set1_pd(0.80901699437494734), z20, z27);
        const __m256d z29 = _mm256_fmadd_pd(_mm256_set1_pd(0.61803398874989501), z24, z22);
        const __m256d z33 = _mm256_fmadd_pd(_mm256_set1_pd(0.30901699437494723), z20, z32);
        const __m256d z34 = _mm256_fnmadd_pd(_mm256_set1_pd(0.6180339887498949), z22, z24);
        const __m256d z26 = _mm256_add_pd(z25, z20);
        const __m256d z30 = _mm256_fnmadd_pd(_mm256_set1_pd(0.95105651629515353), z29, z28);
        const __m256d z31 = _mm256_fmadd_pd(_mm256_set1_pd(0.95105651629515353), z29, z28);
        const __m256d z35 = _mm256_fmadd_pd(_mm256_set1_pd(0.95105651629515364), z34, z33);
        const __m256d z36 = _mm256_fnmadd_pd(_mm256_set1_pd(0.95105651629515364), z34, z33);
        const __m256d z18 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[128]), z17, _mm256_mul_pd(_mm256_loadu_pd(&twp[136]), _mm256_permute_pd(z17, 0x5)));
        const __m256d z37 = _mm256_add_pd(z6, z18);
        const __m256d z39 = _mm256_sub_pd(z6, z18);
        const __m256d z40 = _mm256_xor_pd(_mm256_permute_pd(z39, 0x5), _M_IM_y);
        const __m256d z45 = _mm256_fmadd_pd(_mm256_set1_pd(0.30901699437494745), z37, z2);
        const __m256d z50 = _mm256_fnmadd_pd(_mm256_set1_pd(0.80901699437494734), z37, z2);
        const __m256d z46 = _mm256_fnmadd_pd(_mm256_set1_pd(0.80901699437494734), z38, z45);
        const __m256d z47 = _mm256_fmadd_pd(_mm256_set1_pd(0.61803398874989501), z42, z40);
        const __m256d z51 = _mm256_fmadd_pd(_mm256_set1_pd(0.30901699437494723), z38, z50);
        const __m256d z52 = _mm256_fnmadd_pd(_mm256_set1_pd(0.6180339887498949), z40, z42);
        const __m256d z43 = _mm256_add_pd(z2, z37);
        const __m256d z48 = _mm256_fnmadd_pd(_mm256_set1_pd(0.95105651629515353), z47, z46);
        const __m256d z49 = _mm256_fmadd_pd(_mm256_set1_pd(0.95105651629515353), z47, z46);
        const __m256d z53 = _mm256_fmadd_pd(_mm256_set1_pd(0.95105651629515364), z52, z51);
        const __m256d z54 = _mm256_fnmadd_pd(_mm256_set1_pd(0.95105651629515364), z52, z51);
        const __m256d z44 = _mm256_add_pd(z43, z38);
        const __m256d z55 = _mm256_sub_pd(z26, z44);
        const __m256d z56 = _mm256_add_pd(z26, z44);
        const __m256d z57 = _mm256_fmadd_pd(_ZW4_c, z49, _mm256_mul_pd(_ZW4_s, _mm256_permute_pd(z49, 0x5)));
        const __m256d z58 = _mm256_sub_pd(z31, z57);
        const __m256d z59 = _mm256_add_pd(z31, z57);
        const __m256d z60 = _mm256_fmadd_pd(_ZW5_c, z54, _mm256_mul_pd(_ZW5_s, _mm256_permute_pd(z54, 0x5)));
        const __m256d z61 = _mm256_sub_pd(z36, z60);
        const __m256d z62 = _mm256_add_pd(z36, z60);
        const __m256d z63 = _mm256_fmadd_pd(_ZW6_c, z53, _mm256_mul_pd(_ZW6_s, _mm256_permute_pd(z53, 0x5)));
        const __m256d z64 = _mm256_sub_pd(z35, z63);
        const __m256d z65 = _mm256_add_pd(z35, z63);
        const __m256d z66 = _mm256_fmadd_pd(_ZW7_c, z48, _mm256_mul_pd(_ZW7_s, _mm256_permute_pd(z48, 0x5)));
        const __m256d z67 = _mm256_sub_pd(z30, z66);
        const __m256d z68 = _mm256_add_pd(z30, z66);
        _mm256_storeu_pd(&zout[2*((size_t)0*OLs + k)], z56);
        _mm256_storeu_pd(&zout[2*((size_t)1*OLs + k)], z59);
        _mm256_storeu_pd(&zout[2*((size_t)2*OLs + k)], z62);
        _mm256_storeu_pd(&zout[2*((size_t)3*OLs + k)], z65);
        _mm256_storeu_pd(&zout[2*((size_t)4*OLs + k)], z68);
        _mm256_storeu_pd(&zout[2*((size_t)5*OLs - k - 1)], _mm256_xor_pd(_mm256_permute4x64_pd(z55, 0x4E), _M_IM_y));
        _mm256_storeu_pd(&zout[2*((size_t)4*OLs - k - 1)], _mm256_xor_pd(_mm256_permute4x64_pd(z58, 0x4E), _M_IM_y));
        _mm256_storeu_pd(&zout[2*((size_t)3*OLs - k - 1)], _mm256_xor_pd(_mm256_permute4x64_pd(z61, 0x4E), _M_IM_y));
        _mm256_storeu_pd(&zout[2*((size_t)2*OLs - k - 1)], _mm256_xor_pd(_mm256_permute4x64_pd(z64, 0x4E), _M_IM_y));
        _mm256_storeu_pd(&zout[2*((size_t)1*OLs - k - 1)], _mm256_xor_pd(_mm256_permute4x64_pd(z67, 0x4E), _M_IM_y));
        }
        k += 2;
    }
    if (k < count) {  /* the last regular column: the same DAG at VEX-128, at its lane of the record */
        const double *twp = tw_re + ((k - 1) / 4) * (size_t)144 + 2 * ((k - 1) % 4);
        { /* the last regular column at VEX-128 */
        const __m128d z0 = _mm_loadu_pd(&zin[2*((size_t)0*Ls + k)]);
        const __m128d z1 = _mm_loadu_pd(&zin[2*((size_t)1*Ls + k)]);
        const __m128d z3 = _mm_loadu_pd(&zin[2*((size_t)2*Ls + k)]);
        const __m128d z5 = _mm_loadu_pd(&zin[2*((size_t)3*Ls + k)]);
        const __m128d z7 = _mm_loadu_pd(&zin[2*((size_t)4*Ls + k)]);
        const __m128d z9 = _mm_loadu_pd(&zin[2*((size_t)5*Ls + k)]);
        const __m128d z11 = _mm_loadu_pd(&zin[2*((size_t)6*Ls + k)]);
        const __m128d z13 = _mm_loadu_pd(&zin[2*((size_t)7*Ls + k)]);
        const __m128d z15 = _mm_loadu_pd(&zin[2*((size_t)8*Ls + k)]);
        const __m128d z17 = _mm_loadu_pd(&zin[2*((size_t)9*Ls + k)]);
        const __m128d z2 = _mm_fmadd_pd(_mm_loadu_pd(&twp[0]), z1, _mm_mul_pd(_mm_loadu_pd(&twp[8]), _mm_permute_pd(z1, 0x1)));
        const __m128d z4 = _mm_fmadd_pd(_mm_loadu_pd(&twp[16]), z3, _mm_mul_pd(_mm_loadu_pd(&twp[24]), _mm_permute_pd(z3, 0x1)));
        const __m128d z6 = _mm_fmadd_pd(_mm_loadu_pd(&twp[32]), z5, _mm_mul_pd(_mm_loadu_pd(&twp[40]), _mm_permute_pd(z5, 0x1)));
        const __m128d z8 = _mm_fmadd_pd(_mm_loadu_pd(&twp[48]), z7, _mm_mul_pd(_mm_loadu_pd(&twp[56]), _mm_permute_pd(z7, 0x1)));
        const __m128d z10 = _mm_fmadd_pd(_mm_loadu_pd(&twp[64]), z9, _mm_mul_pd(_mm_loadu_pd(&twp[72]), _mm_permute_pd(z9, 0x1)));
        const __m128d z12 = _mm_fmadd_pd(_mm_loadu_pd(&twp[80]), z11, _mm_mul_pd(_mm_loadu_pd(&twp[88]), _mm_permute_pd(z11, 0x1)));
        const __m128d z23 = _mm_sub_pd(z8, z12);
        const __m128d z20 = _mm_add_pd(z8, z12);
        const __m128d z24 = _mm_xor_pd(_mm_permute_pd(z23, 0x1), _M_IM_n);
        const __m128d z14 = _mm_fmadd_pd(_mm_loadu_pd(&twp[96]), z13, _mm_mul_pd(_mm_loadu_pd(&twp[104]), _mm_permute_pd(z13, 0x1)));
        const __m128d z41 = _mm_sub_pd(z10, z14);
        const __m128d z38 = _mm_add_pd(z10, z14);
        const __m128d z42 = _mm_xor_pd(_mm_permute_pd(z41, 0x1), _M_IM_n);
        const __m128d z16 = _mm_fmadd_pd(_mm_loadu_pd(&twp[112]), z15, _mm_mul_pd(_mm_loadu_pd(&twp[120]), _mm_permute_pd(z15, 0x1)));
        const __m128d z19 = _mm_add_pd(z4, z16);
        const __m128d z21 = _mm_sub_pd(z4, z16);
        const __m128d z22 = _mm_xor_pd(_mm_permute_pd(z21, 0x1), _M_IM_n);
        const __m128d z27 = _mm_fmadd_pd(_mm_set1_pd(0.30901699437494745), z19, z0);
        const __m128d z32 = _mm_fnmadd_pd(_mm_set1_pd(0.80901699437494734), z19, z0);
        const __m128d z25 = _mm_add_pd(z0, z19);
        const __m128d z28 = _mm_fnmadd_pd(_mm_set1_pd(0.80901699437494734), z20, z27);
        const __m128d z29 = _mm_fmadd_pd(_mm_set1_pd(0.61803398874989501), z24, z22);
        const __m128d z33 = _mm_fmadd_pd(_mm_set1_pd(0.30901699437494723), z20, z32);
        const __m128d z34 = _mm_fnmadd_pd(_mm_set1_pd(0.6180339887498949), z22, z24);
        const __m128d z26 = _mm_add_pd(z25, z20);
        const __m128d z30 = _mm_fnmadd_pd(_mm_set1_pd(0.95105651629515353), z29, z28);
        const __m128d z31 = _mm_fmadd_pd(_mm_set1_pd(0.95105651629515353), z29, z28);
        const __m128d z35 = _mm_fmadd_pd(_mm_set1_pd(0.95105651629515364), z34, z33);
        const __m128d z36 = _mm_fnmadd_pd(_mm_set1_pd(0.95105651629515364), z34, z33);
        const __m128d z18 = _mm_fmadd_pd(_mm_loadu_pd(&twp[128]), z17, _mm_mul_pd(_mm_loadu_pd(&twp[136]), _mm_permute_pd(z17, 0x1)));
        const __m128d z37 = _mm_add_pd(z6, z18);
        const __m128d z39 = _mm_sub_pd(z6, z18);
        const __m128d z40 = _mm_xor_pd(_mm_permute_pd(z39, 0x1), _M_IM_n);
        const __m128d z45 = _mm_fmadd_pd(_mm_set1_pd(0.30901699437494745), z37, z2);
        const __m128d z50 = _mm_fnmadd_pd(_mm_set1_pd(0.80901699437494734), z37, z2);
        const __m128d z46 = _mm_fnmadd_pd(_mm_set1_pd(0.80901699437494734), z38, z45);
        const __m128d z47 = _mm_fmadd_pd(_mm_set1_pd(0.61803398874989501), z42, z40);
        const __m128d z51 = _mm_fmadd_pd(_mm_set1_pd(0.30901699437494723), z38, z50);
        const __m128d z52 = _mm_fnmadd_pd(_mm_set1_pd(0.6180339887498949), z40, z42);
        const __m128d z43 = _mm_add_pd(z2, z37);
        const __m128d z48 = _mm_fnmadd_pd(_mm_set1_pd(0.95105651629515353), z47, z46);
        const __m128d z49 = _mm_fmadd_pd(_mm_set1_pd(0.95105651629515353), z47, z46);
        const __m128d z53 = _mm_fmadd_pd(_mm_set1_pd(0.95105651629515364), z52, z51);
        const __m128d z54 = _mm_fnmadd_pd(_mm_set1_pd(0.95105651629515364), z52, z51);
        const __m128d z44 = _mm_add_pd(z43, z38);
        const __m128d z55 = _mm_sub_pd(z26, z44);
        const __m128d z56 = _mm_add_pd(z26, z44);
        const __m128d z57 = _mm_fmadd_pd(_ZW8_c, z49, _mm_mul_pd(_ZW8_s, _mm_permute_pd(z49, 0x1)));
        const __m128d z58 = _mm_sub_pd(z31, z57);
        const __m128d z59 = _mm_add_pd(z31, z57);
        const __m128d z60 = _mm_fmadd_pd(_ZW9_c, z54, _mm_mul_pd(_ZW9_s, _mm_permute_pd(z54, 0x1)));
        const __m128d z61 = _mm_sub_pd(z36, z60);
        const __m128d z62 = _mm_add_pd(z36, z60);
        const __m128d z63 = _mm_fmadd_pd(_ZW10_c, z53, _mm_mul_pd(_ZW10_s, _mm_permute_pd(z53, 0x1)));
        const __m128d z64 = _mm_sub_pd(z35, z63);
        const __m128d z65 = _mm_add_pd(z35, z63);
        const __m128d z66 = _mm_fmadd_pd(_ZW11_c, z48, _mm_mul_pd(_ZW11_s, _mm_permute_pd(z48, 0x1)));
        const __m128d z67 = _mm_sub_pd(z30, z66);
        const __m128d z68 = _mm_add_pd(z30, z66);
        _mm_storeu_pd(&zout[2*((size_t)0*OLs + k)], z56);
        _mm_storeu_pd(&zout[2*((size_t)1*OLs + k)], z59);
        _mm_storeu_pd(&zout[2*((size_t)2*OLs + k)], z62);
        _mm_storeu_pd(&zout[2*((size_t)3*OLs + k)], z65);
        _mm_storeu_pd(&zout[2*((size_t)4*OLs + k)], z68);
        _mm_storeu_pd(&zout[2*((size_t)5*OLs - k - 0)], _mm_xor_pd(z55, _M_IM_n));
        _mm_storeu_pd(&zout[2*((size_t)4*OLs - k - 0)], _mm_xor_pd(z58, _M_IM_n));
        _mm_storeu_pd(&zout[2*((size_t)3*OLs - k - 0)], _mm_xor_pd(z61, _M_IM_n));
        _mm_storeu_pd(&zout[2*((size_t)2*OLs - k - 0)], _mm_xor_pd(z64, _M_IM_n));
        _mm_storeu_pd(&zout[2*((size_t)1*OLs - k - 0)], _mm_xor_pd(z67, _M_IM_n));
        }
    }
    {  /* the self-mirrored columns 0 and count: one 2-lane pass at 256 bits */
        const double *twp = tw_re + ((count + 2) / 4) * (size_t)144;
        { /* the self-mirrored columns 0 and count */
        const __m256d z0 = _mm256_blend_pd(_mm256_permute4x64_pd(_mm256_castpd128_pd256(_mm_loadu_pd(&zin[2*((size_t)0*Ls)])), 0x50), _mm256_setzero_pd(), 0xA);
        const __m256d z1 = _mm256_blend_pd(_mm256_permute4x64_pd(_mm256_castpd128_pd256(_mm_loadu_pd(&zin[2*((size_t)1*Ls)])), 0x50), _mm256_setzero_pd(), 0xA);
        const __m256d z3 = _mm256_blend_pd(_mm256_permute4x64_pd(_mm256_castpd128_pd256(_mm_loadu_pd(&zin[2*((size_t)2*Ls)])), 0x50), _mm256_setzero_pd(), 0xA);
        const __m256d z5 = _mm256_blend_pd(_mm256_permute4x64_pd(_mm256_castpd128_pd256(_mm_loadu_pd(&zin[2*((size_t)3*Ls)])), 0x50), _mm256_setzero_pd(), 0xA);
        const __m256d z7 = _mm256_blend_pd(_mm256_permute4x64_pd(_mm256_castpd128_pd256(_mm_loadu_pd(&zin[2*((size_t)4*Ls)])), 0x50), _mm256_setzero_pd(), 0xA);
        const __m256d z9 = _mm256_blend_pd(_mm256_permute4x64_pd(_mm256_castpd128_pd256(_mm_loadu_pd(&zin[2*((size_t)5*Ls)])), 0x50), _mm256_setzero_pd(), 0xA);
        const __m256d z11 = _mm256_blend_pd(_mm256_permute4x64_pd(_mm256_castpd128_pd256(_mm_loadu_pd(&zin[2*((size_t)6*Ls)])), 0x50), _mm256_setzero_pd(), 0xA);
        const __m256d z13 = _mm256_blend_pd(_mm256_permute4x64_pd(_mm256_castpd128_pd256(_mm_loadu_pd(&zin[2*((size_t)7*Ls)])), 0x50), _mm256_setzero_pd(), 0xA);
        const __m256d z15 = _mm256_blend_pd(_mm256_permute4x64_pd(_mm256_castpd128_pd256(_mm_loadu_pd(&zin[2*((size_t)8*Ls)])), 0x50), _mm256_setzero_pd(), 0xA);
        const __m256d z17 = _mm256_blend_pd(_mm256_permute4x64_pd(_mm256_castpd128_pd256(_mm_loadu_pd(&zin[2*((size_t)9*Ls)])), 0x50), _mm256_setzero_pd(), 0xA);
        const __m256d z2 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[0]), z1, _mm256_mul_pd(_mm256_loadu_pd(&twp[8]), _mm256_permute_pd(z1, 0x5)));
        const __m256d z4 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[16]), z3, _mm256_mul_pd(_mm256_loadu_pd(&twp[24]), _mm256_permute_pd(z3, 0x5)));
        const __m256d z6 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[32]), z5, _mm256_mul_pd(_mm256_loadu_pd(&twp[40]), _mm256_permute_pd(z5, 0x5)));
        const __m256d z8 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[48]), z7, _mm256_mul_pd(_mm256_loadu_pd(&twp[56]), _mm256_permute_pd(z7, 0x5)));
        const __m256d z10 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[64]), z9, _mm256_mul_pd(_mm256_loadu_pd(&twp[72]), _mm256_permute_pd(z9, 0x5)));
        const __m256d z12 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[80]), z11, _mm256_mul_pd(_mm256_loadu_pd(&twp[88]), _mm256_permute_pd(z11, 0x5)));
        const __m256d z23 = _mm256_sub_pd(z8, z12);
        const __m256d z20 = _mm256_add_pd(z8, z12);
        const __m256d z24 = _mm256_xor_pd(_mm256_permute_pd(z23, 0x5), _M_IM_y);
        const __m256d z14 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[96]), z13, _mm256_mul_pd(_mm256_loadu_pd(&twp[104]), _mm256_permute_pd(z13, 0x5)));
        const __m256d z41 = _mm256_sub_pd(z10, z14);
        const __m256d z38 = _mm256_add_pd(z10, z14);
        const __m256d z42 = _mm256_xor_pd(_mm256_permute_pd(z41, 0x5), _M_IM_y);
        const __m256d z16 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[112]), z15, _mm256_mul_pd(_mm256_loadu_pd(&twp[120]), _mm256_permute_pd(z15, 0x5)));
        const __m256d z19 = _mm256_add_pd(z4, z16);
        const __m256d z21 = _mm256_sub_pd(z4, z16);
        const __m256d z22 = _mm256_xor_pd(_mm256_permute_pd(z21, 0x5), _M_IM_y);
        const __m256d z27 = _mm256_fmadd_pd(_mm256_set1_pd(0.30901699437494745), z19, z0);
        const __m256d z32 = _mm256_fnmadd_pd(_mm256_set1_pd(0.80901699437494734), z19, z0);
        const __m256d z25 = _mm256_add_pd(z0, z19);
        const __m256d z28 = _mm256_fnmadd_pd(_mm256_set1_pd(0.80901699437494734), z20, z27);
        const __m256d z29 = _mm256_fmadd_pd(_mm256_set1_pd(0.61803398874989501), z24, z22);
        const __m256d z33 = _mm256_fmadd_pd(_mm256_set1_pd(0.30901699437494723), z20, z32);
        const __m256d z34 = _mm256_fnmadd_pd(_mm256_set1_pd(0.6180339887498949), z22, z24);
        const __m256d z26 = _mm256_add_pd(z25, z20);
        const __m256d z30 = _mm256_fnmadd_pd(_mm256_set1_pd(0.95105651629515353), z29, z28);
        const __m256d z31 = _mm256_fmadd_pd(_mm256_set1_pd(0.95105651629515353), z29, z28);
        const __m256d z35 = _mm256_fmadd_pd(_mm256_set1_pd(0.95105651629515364), z34, z33);
        const __m256d z36 = _mm256_fnmadd_pd(_mm256_set1_pd(0.95105651629515364), z34, z33);
        const __m256d z18 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[128]), z17, _mm256_mul_pd(_mm256_loadu_pd(&twp[136]), _mm256_permute_pd(z17, 0x5)));
        const __m256d z37 = _mm256_add_pd(z6, z18);
        const __m256d z39 = _mm256_sub_pd(z6, z18);
        const __m256d z40 = _mm256_xor_pd(_mm256_permute_pd(z39, 0x5), _M_IM_y);
        const __m256d z45 = _mm256_fmadd_pd(_mm256_set1_pd(0.30901699437494745), z37, z2);
        const __m256d z50 = _mm256_fnmadd_pd(_mm256_set1_pd(0.80901699437494734), z37, z2);
        const __m256d z46 = _mm256_fnmadd_pd(_mm256_set1_pd(0.80901699437494734), z38, z45);
        const __m256d z47 = _mm256_fmadd_pd(_mm256_set1_pd(0.61803398874989501), z42, z40);
        const __m256d z51 = _mm256_fmadd_pd(_mm256_set1_pd(0.30901699437494723), z38, z50);
        const __m256d z52 = _mm256_fnmadd_pd(_mm256_set1_pd(0.6180339887498949), z40, z42);
        const __m256d z43 = _mm256_add_pd(z2, z37);
        const __m256d z48 = _mm256_fnmadd_pd(_mm256_set1_pd(0.95105651629515353), z47, z46);
        const __m256d z49 = _mm256_fmadd_pd(_mm256_set1_pd(0.95105651629515353), z47, z46);
        const __m256d z53 = _mm256_fmadd_pd(_mm256_set1_pd(0.95105651629515364), z52, z51);
        const __m256d z54 = _mm256_fnmadd_pd(_mm256_set1_pd(0.95105651629515364), z52, z51);
        const __m256d z44 = _mm256_add_pd(z43, z38);
        const __m256d z55 = _mm256_sub_pd(z26, z44);
        const __m256d z56 = _mm256_add_pd(z26, z44);
        const __m256d z57 = _mm256_fmadd_pd(_ZW4_c, z49, _mm256_mul_pd(_ZW4_s, _mm256_permute_pd(z49, 0x5)));
        const __m256d z58 = _mm256_sub_pd(z31, z57);
        const __m256d z59 = _mm256_add_pd(z31, z57);
        const __m256d z60 = _mm256_fmadd_pd(_ZW5_c, z54, _mm256_mul_pd(_ZW5_s, _mm256_permute_pd(z54, 0x5)));
        const __m256d z61 = _mm256_sub_pd(z36, z60);
        const __m256d z62 = _mm256_add_pd(z36, z60);
        const __m256d z63 = _mm256_fmadd_pd(_ZW6_c, z53, _mm256_mul_pd(_ZW6_s, _mm256_permute_pd(z53, 0x5)));
        const __m256d z64 = _mm256_sub_pd(z35, z63);
        const __m256d z65 = _mm256_add_pd(z35, z63);
        const __m256d z66 = _mm256_fmadd_pd(_ZW7_c, z48, _mm256_mul_pd(_ZW7_s, _mm256_permute_pd(z48, 0x5)));
        const __m256d z67 = _mm256_sub_pd(z30, z66);
        const __m256d z68 = _mm256_add_pd(z30, z66);
        _mm_storeu_pd(&zout[2*((size_t)0*OLs)], _mm256_castpd256_pd128(z56));
        _mm_storeu_pd(&zout[2*((size_t)0*OLs + count)], _mm256_extractf128_pd(z56, 1));
        _mm_storeu_pd(&zout[2*((size_t)1*OLs)], _mm256_castpd256_pd128(z59));
        _mm_storeu_pd(&zout[2*((size_t)1*OLs + count)], _mm256_extractf128_pd(z59, 1));
        _mm_storeu_pd(&zout[2*((size_t)2*OLs)], _mm256_castpd256_pd128(z62));
        _mm_storeu_pd(&zout[2*((size_t)2*OLs + count)], _mm256_extractf128_pd(z62, 1));
        _mm_storeu_pd(&zout[2*((size_t)3*OLs)], _mm256_castpd256_pd128(z65));
        _mm_storeu_pd(&zout[2*((size_t)3*OLs + count)], _mm256_extractf128_pd(z65, 1));
        _mm_storeu_pd(&zout[2*((size_t)4*OLs)], _mm256_castpd256_pd128(z68));
        _mm_storeu_pd(&zout[2*((size_t)4*OLs + count)], _mm256_extractf128_pd(z68, 1));
        _mm_storeu_pd(&zout[2*((size_t)5*OLs)], _mm256_castpd256_pd128(z55));
        }
    }
}
