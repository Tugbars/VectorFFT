/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix8_z_t2h_bwd_avx2 - the first backward stage, of radix 8, of a real transform of N = R1 x
 * R2 points: from the half spectrum to the transforms of the packed columns.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   R1 = 8 is the radix of this stage. Its input is the half spectrum X[0..N/2]. For each column
 *   p the legs are the bins X[q*R2 + p], read directly for q below R1/2 and, conjugated, from the
 *   mirror bin above. The stage takes the backward DFT of the R1 legs, multiplies each output by
 *   its twiddle, and joins the two real results into the packed values at p and at the mirror R2
 *   - p. They are stored turned, column p and packed leg c at zout[2*(p*OLs + c)], for the
 *   backward kernel n1 of the next stage. Not normalized.
 *   tw_re holds the twiddle records: one set for each pair of columns, in sequence, and then the
 *   set of the two columns that are their own mirrors, at index count / 2. A set is 7 records of
 *   8 values: the cosines of the columns, each twice, and then their sines with alternating sign.
 *   The caller passes them conjugated. Ls and OLs are the distances between the legs of the input
 *   and of the output. tw_im, Gs and OGs are not used.
 *   `count` is R2/2, the number of stored columns. The columns 1 to count - 1 run two for each
 *   iteration of the main loop, and a last one in 128-bit vectors. The columns 0 and count are
 *   their own mirrors: they run together, as one pass of two lanes.
 *
 * Figures, one iteration of the main loop: 2 columns
 *   register width         256 bits (ymm): 4 doubles in a register, 16 registers
 *   arithmetic             57: 19 add/sub, 7 mul, 22 fused multiply-add, 9 sign flips
 *   shuffles               35
 *   loads / stores         22 / 8
 *   values alive at once   13 at most, in the order written
 *   stack, GCC 16.2 -O3    3 stores, 3 reads (whole function, widest registers)
 *
 * Made by
 *   gen_radix.exe 8 --cil-t2h --cil-bwd --isa avx2 --uarch raptor_lake_avx2 --emit-c
 */
#include <immintrin.h>
#include <stddef.h>

static const __m256d _M_IM = { 0.0, -0.0, 0.0, -0.0 };  /* negate im lanes: conj, x*(-i) */
static const __m128d _M_IM_n = { 0.0, -0.0 };  /* tail twin */
static const __m256d _M_RE = { -0.0, 0.0, -0.0, 0.0 };  /* negate re lanes: x*(+i) */
static const __m128d _M_RE_n = { -0.0, 0.0 };  /* tail twin */
static const __m256d _M_IMHI = { 0.0, 0.0, 0.0, -0.0 };  /* conj lane 1 only (the special gather) */
static const __m256d _ZW0_c = { 1, 1, 1, 1 };
static const __m256d _ZW0_s = { -1, 1, -1, 1 };
static const __m128d _ZW1_c = { 1, 1 };
static const __m128d _ZW1_s = { -1, 1 };

__attribute__((target("avx2,fma")))
void radix8_z_t2h_bwd_avx2(
    const double * __restrict__ zin,
    const double * __restrict__ zin_unused,
    double       * __restrict__ zout,
    double       * __restrict__ zout_unused,
    const double * tw_re, const double * tw_im,
    size_t Ls, size_t Gs, size_t OLs, size_t OGs, size_t count)
{
    (void)zin_unused; (void)zout_unused; (void)tw_im; (void)Gs; (void)OGs;
    size_t k = 1;
    for (; k + 2 <= count; k += 2) {
        const double *twp = tw_re + ((k - 1) / 2) * (size_t)56;
        { /* the column pair (k, k+1) */
        const __m256d z0 = _mm256_loadu_pd(&zin[2*((size_t)0*Ls + k)]);
        const __m256d z1 = _mm256_loadu_pd(&zin[2*((size_t)1*Ls + k)]);
        const __m256d z2 = _mm256_loadu_pd(&zin[2*((size_t)2*Ls + k)]);
        const __m256d z3 = _mm256_loadu_pd(&zin[2*((size_t)3*Ls + k)]);
        const __m256d z4 = _mm256_xor_pd(_mm256_permute4x64_pd(_mm256_loadu_pd(&zin[2*((size_t)4*Ls - k - 1)]), 0x4E), _M_IM);
        const __m256d z5 = _mm256_xor_pd(_mm256_permute4x64_pd(_mm256_loadu_pd(&zin[2*((size_t)3*Ls - k - 1)]), 0x4E), _M_IM);
        const __m256d z6 = _mm256_xor_pd(_mm256_permute4x64_pd(_mm256_loadu_pd(&zin[2*((size_t)2*Ls - k - 1)]), 0x4E), _M_IM);
        const __m256d z7 = _mm256_xor_pd(_mm256_permute4x64_pd(_mm256_loadu_pd(&zin[2*((size_t)1*Ls - k - 1)]), 0x4E), _M_IM);
        const __m256d z8 = _mm256_sub_pd(z0, z4);
        const __m256d z9 = _mm256_add_pd(z0, z4);
        const __m256d z17 = _mm256_sub_pd(z1, z5);
        const __m256d z18 = _mm256_add_pd(z1, z5);
        const __m256d z10 = _mm256_sub_pd(z2, z6);
        const __m256d z11 = _mm256_add_pd(z2, z6);
        const __m256d z15 = _mm256_fnmadd_pd(_ZW0_s, _mm256_permute_pd(z10, 0x5), z8);
        const __m256d z16 = _mm256_fmadd_pd(_ZW0_s, _mm256_permute_pd(z10, 0x5), z8);
        const __m256d z12 = _mm256_sub_pd(z9, z11);
        const __m256d z13 = _mm256_add_pd(z9, z11);
        const __m256d z19 = _mm256_sub_pd(z3, z7);
        const __m256d z24 = _mm256_fnmadd_pd(_ZW0_s, _mm256_permute_pd(z19, 0x5), z17);
        const __m256d z25 = _mm256_fmadd_pd(_ZW0_s, _mm256_permute_pd(z19, 0x5), z17);
        const __m256d z20 = _mm256_add_pd(z3, z7);
        const __m256d z35 = _mm256_xor_pd(_mm256_permute_pd(z24, 0x5), _M_RE);
        const __m256d z21 = _mm256_sub_pd(z18, z20);
        const __m256d z29 = _mm256_fmadd_pd(_ZW0_s, _mm256_permute_pd(z25, 0x5), z25);
        const __m256d z36 = _mm256_sub_pd(z35, z24);
        const __m256d z22 = _mm256_add_pd(z18, z20);
        const __m256d z30 = _mm256_fnmadd_pd(_mm256_set1_pd(0.70710678118654757), z29, z16);
        const __m256d z31 = _mm256_fmadd_pd(_mm256_set1_pd(0.70710678118654757), z29, z16);
        const __m256d z37 = _mm256_fnmadd_pd(_mm256_set1_pd(0.70710678118654757), z36, z15);
        const __m256d z38 = _mm256_fmadd_pd(_mm256_set1_pd(0.70710678118654757), z36, z15);
        const __m256d z26 = _mm256_sub_pd(z13, z22);
        const __m256d z33 = _mm256_fnmadd_pd(_ZW0_s, _mm256_permute_pd(z21, 0x5), z12);
        const __m256d z34 = _mm256_fmadd_pd(_ZW0_s, _mm256_permute_pd(z21, 0x5), z12);
        const __m256d z39 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[0]), z31, _mm256_mul_pd(_mm256_loadu_pd(&twp[4]), _mm256_permute_pd(z31, 0x5)));
        const __m256d z41 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[16]), z38, _mm256_mul_pd(_mm256_loadu_pd(&twp[20]), _mm256_permute_pd(z38, 0x5)));
        const __m256d z43 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[32]), z30, _mm256_mul_pd(_mm256_loadu_pd(&twp[36]), _mm256_permute_pd(z30, 0x5)));
        const __m256d z45 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[48]), z37, _mm256_mul_pd(_mm256_loadu_pd(&twp[52]), _mm256_permute_pd(z37, 0x5)));
        const __m256d z27 = _mm256_add_pd(z13, z22);
        const __m256d z40 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[8]), z34, _mm256_mul_pd(_mm256_loadu_pd(&twp[12]), _mm256_permute_pd(z34, 0x5)));
        const __m256d z42 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[24]), z26, _mm256_mul_pd(_mm256_loadu_pd(&twp[28]), _mm256_permute_pd(z26, 0x5)));
        const __m256d z44 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[40]), z33, _mm256_mul_pd(_mm256_loadu_pd(&twp[44]), _mm256_permute_pd(z33, 0x5)));
        const __m256d z47 = _mm256_fnmadd_pd(_ZW0_s, _mm256_permute_pd(z39, 0x5), z27);
        const __m256d z49 = _mm256_fnmadd_pd(_ZW0_s, _mm256_permute_pd(z41, 0x5), z40);
        const __m256d z62 = _mm256_permute2f128_pd(z47, z49, 0x20);
        const __m256d z63 = _mm256_permute2f128_pd(z47, z49, 0x31);
        const __m256d z51 = _mm256_fnmadd_pd(_ZW0_s, _mm256_permute_pd(z43, 0x5), z42);
        const __m256d z53 = _mm256_fnmadd_pd(_ZW0_s, _mm256_permute_pd(z45, 0x5), z44);
        const __m256d z64 = _mm256_permute2f128_pd(z51, z53, 0x20);
        const __m256d z65 = _mm256_permute2f128_pd(z51, z53, 0x31);
        const __m256d z54 = _mm256_addsub_pd(z27, _mm256_permute_pd(z39, 0x5));
        const __m256d z55 = _mm256_addsub_pd(z40, _mm256_permute_pd(z41, 0x5));
        const __m256d z58 = _mm256_permute2f128_pd(z54, z55, 0x20);
        const __m256d z59 = _mm256_permute2f128_pd(z54, z55, 0x31);
        const __m256d z56 = _mm256_addsub_pd(z42, _mm256_permute_pd(z43, 0x5));
        const __m256d z57 = _mm256_addsub_pd(z44, _mm256_permute_pd(z45, 0x5));
        const __m256d z60 = _mm256_permute2f128_pd(z56, z57, 0x20);
        const __m256d z61 = _mm256_permute2f128_pd(z56, z57, 0x31);
        _mm256_storeu_pd(&zout[2*((size_t)k*OLs + 0)], z58);
        _mm256_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + 0)], z59);
        _mm256_storeu_pd(&zout[2*((size_t)k*OLs + 2)], z60);
        _mm256_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + 2)], z61);
        _mm256_storeu_pd(&zout[2*(((size_t)Ls - k - 0)*OLs + 0)], _mm256_xor_pd(z62, _M_IM));
        _mm256_storeu_pd(&zout[2*(((size_t)Ls - k - 1)*OLs + 0)], _mm256_xor_pd(z63, _M_IM));
        _mm256_storeu_pd(&zout[2*(((size_t)Ls - k - 0)*OLs + 2)], _mm256_xor_pd(z64, _M_IM));
        _mm256_storeu_pd(&zout[2*(((size_t)Ls - k - 1)*OLs + 2)], _mm256_xor_pd(z65, _M_IM));
        }
    }
    if (k < count) {  /* the last regular column: the same DAG at VEX-128 */
        const double *twp = tw_re + ((k - 1) / 2) * (size_t)56;
        { /* the last regular column at VEX-128 */
        const __m128d z0 = _mm_loadu_pd(&zin[2*((size_t)0*Ls + k)]);
        const __m128d z1 = _mm_loadu_pd(&zin[2*((size_t)1*Ls + k)]);
        const __m128d z2 = _mm_loadu_pd(&zin[2*((size_t)2*Ls + k)]);
        const __m128d z3 = _mm_loadu_pd(&zin[2*((size_t)3*Ls + k)]);
        const __m128d z4 = _mm_xor_pd(_mm_loadu_pd(&zin[2*((size_t)4*Ls - k - 0)]), _M_IM_n);
        const __m128d z5 = _mm_xor_pd(_mm_loadu_pd(&zin[2*((size_t)3*Ls - k - 0)]), _M_IM_n);
        const __m128d z6 = _mm_xor_pd(_mm_loadu_pd(&zin[2*((size_t)2*Ls - k - 0)]), _M_IM_n);
        const __m128d z7 = _mm_xor_pd(_mm_loadu_pd(&zin[2*((size_t)1*Ls - k - 0)]), _M_IM_n);
        const __m128d z8 = _mm_sub_pd(z0, z4);
        const __m128d z9 = _mm_add_pd(z0, z4);
        const __m128d z17 = _mm_sub_pd(z1, z5);
        const __m128d z18 = _mm_add_pd(z1, z5);
        const __m128d z10 = _mm_sub_pd(z2, z6);
        const __m128d z11 = _mm_add_pd(z2, z6);
        const __m128d z15 = _mm_fnmadd_pd(_ZW1_s, _mm_permute_pd(z10, 0x1), z8);
        const __m128d z16 = _mm_fmadd_pd(_ZW1_s, _mm_permute_pd(z10, 0x1), z8);
        const __m128d z12 = _mm_sub_pd(z9, z11);
        const __m128d z13 = _mm_add_pd(z9, z11);
        const __m128d z19 = _mm_sub_pd(z3, z7);
        const __m128d z24 = _mm_fnmadd_pd(_ZW1_s, _mm_permute_pd(z19, 0x1), z17);
        const __m128d z25 = _mm_fmadd_pd(_ZW1_s, _mm_permute_pd(z19, 0x1), z17);
        const __m128d z20 = _mm_add_pd(z3, z7);
        const __m128d z35 = _mm_xor_pd(_mm_permute_pd(z24, 0x1), _M_RE_n);
        const __m128d z21 = _mm_sub_pd(z18, z20);
        const __m128d z29 = _mm_fmadd_pd(_ZW1_s, _mm_permute_pd(z25, 0x1), z25);
        const __m128d z36 = _mm_sub_pd(z35, z24);
        const __m128d z22 = _mm_add_pd(z18, z20);
        const __m128d z30 = _mm_fnmadd_pd(_mm_set1_pd(0.70710678118654757), z29, z16);
        const __m128d z31 = _mm_fmadd_pd(_mm_set1_pd(0.70710678118654757), z29, z16);
        const __m128d z37 = _mm_fnmadd_pd(_mm_set1_pd(0.70710678118654757), z36, z15);
        const __m128d z38 = _mm_fmadd_pd(_mm_set1_pd(0.70710678118654757), z36, z15);
        const __m128d z26 = _mm_sub_pd(z13, z22);
        const __m128d z33 = _mm_fnmadd_pd(_ZW1_s, _mm_permute_pd(z21, 0x1), z12);
        const __m128d z34 = _mm_fmadd_pd(_ZW1_s, _mm_permute_pd(z21, 0x1), z12);
        const __m128d z39 = _mm_fmadd_pd(_mm_loadu_pd(&twp[0]), z31, _mm_mul_pd(_mm_loadu_pd(&twp[4]), _mm_permute_pd(z31, 0x1)));
        const __m128d z41 = _mm_fmadd_pd(_mm_loadu_pd(&twp[16]), z38, _mm_mul_pd(_mm_loadu_pd(&twp[20]), _mm_permute_pd(z38, 0x1)));
        const __m128d z43 = _mm_fmadd_pd(_mm_loadu_pd(&twp[32]), z30, _mm_mul_pd(_mm_loadu_pd(&twp[36]), _mm_permute_pd(z30, 0x1)));
        const __m128d z45 = _mm_fmadd_pd(_mm_loadu_pd(&twp[48]), z37, _mm_mul_pd(_mm_loadu_pd(&twp[52]), _mm_permute_pd(z37, 0x1)));
        const __m128d z27 = _mm_add_pd(z13, z22);
        const __m128d z54 = _mm_addsub_pd(z27, _mm_permute_pd(z39, 0x1));
        const __m128d z40 = _mm_fmadd_pd(_mm_loadu_pd(&twp[8]), z34, _mm_mul_pd(_mm_loadu_pd(&twp[12]), _mm_permute_pd(z34, 0x1)));
        const __m128d z55 = _mm_addsub_pd(z40, _mm_permute_pd(z41, 0x1));
        const __m128d z42 = _mm_fmadd_pd(_mm_loadu_pd(&twp[24]), z26, _mm_mul_pd(_mm_loadu_pd(&twp[28]), _mm_permute_pd(z26, 0x1)));
        const __m128d z56 = _mm_addsub_pd(z42, _mm_permute_pd(z43, 0x1));
        const __m128d z44 = _mm_fmadd_pd(_mm_loadu_pd(&twp[40]), z33, _mm_mul_pd(_mm_loadu_pd(&twp[44]), _mm_permute_pd(z33, 0x1)));
        const __m128d z57 = _mm_addsub_pd(z44, _mm_permute_pd(z45, 0x1));
        const __m128d z47 = _mm_fnmadd_pd(_ZW1_s, _mm_permute_pd(z39, 0x1), z27);
        const __m128d z49 = _mm_fnmadd_pd(_ZW1_s, _mm_permute_pd(z41, 0x1), z40);
        const __m128d z51 = _mm_fnmadd_pd(_ZW1_s, _mm_permute_pd(z43, 0x1), z42);
        const __m128d z53 = _mm_fnmadd_pd(_ZW1_s, _mm_permute_pd(z45, 0x1), z44);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 0)], z54);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 1)], z55);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 2)], z56);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 3)], z57);
        _mm_storeu_pd(&zout[2*(((size_t)Ls - k - 0)*OLs + 0)], _mm_xor_pd(z47, _M_IM_n));
        _mm_storeu_pd(&zout[2*(((size_t)Ls - k - 0)*OLs + 1)], _mm_xor_pd(z49, _M_IM_n));
        _mm_storeu_pd(&zout[2*(((size_t)Ls - k - 0)*OLs + 2)], _mm_xor_pd(z51, _M_IM_n));
        _mm_storeu_pd(&zout[2*(((size_t)Ls - k - 0)*OLs + 3)], _mm_xor_pd(z53, _M_IM_n));
        }
    }
    {  /* the self-mirrored columns 0 and count: one 2-lane pass */
        const double *twp = tw_re + (count / 2) * (size_t)56;
        { /* the self-mirrored columns 0 and count */
        const __m256d z0 = _mm256_insertf128_pd(_mm256_castpd128_pd256(_mm_loadu_pd(&zin[2*((size_t)0*Ls)])), _mm_loadu_pd(&zin[2*((size_t)0*Ls + count)]), 1);
        const __m256d z1 = _mm256_insertf128_pd(_mm256_castpd128_pd256(_mm_loadu_pd(&zin[2*((size_t)1*Ls)])), _mm_loadu_pd(&zin[2*((size_t)1*Ls + count)]), 1);
        const __m256d z2 = _mm256_insertf128_pd(_mm256_castpd128_pd256(_mm_loadu_pd(&zin[2*((size_t)2*Ls)])), _mm_loadu_pd(&zin[2*((size_t)2*Ls + count)]), 1);
        const __m256d z3 = _mm256_insertf128_pd(_mm256_castpd128_pd256(_mm_loadu_pd(&zin[2*((size_t)3*Ls)])), _mm_loadu_pd(&zin[2*((size_t)3*Ls + count)]), 1);
        const __m256d z4 = _mm256_xor_pd(_mm256_insertf128_pd(_mm256_castpd128_pd256(_mm_loadu_pd(&zin[2*((size_t)4*Ls)])), _mm_loadu_pd(&zin[2*((size_t)3*Ls + count)]), 1), _M_IMHI);
        const __m256d z5 = _mm256_xor_pd(_mm256_insertf128_pd(_mm256_castpd128_pd256(_mm_loadu_pd(&zin[2*((size_t)3*Ls)])), _mm_loadu_pd(&zin[2*((size_t)2*Ls + count)]), 1), _M_IM);
        const __m256d z6 = _mm256_xor_pd(_mm256_insertf128_pd(_mm256_castpd128_pd256(_mm_loadu_pd(&zin[2*((size_t)2*Ls)])), _mm_loadu_pd(&zin[2*((size_t)1*Ls + count)]), 1), _M_IM);
        const __m256d z7 = _mm256_xor_pd(_mm256_insertf128_pd(_mm256_castpd128_pd256(_mm_loadu_pd(&zin[2*((size_t)1*Ls)])), _mm_loadu_pd(&zin[2*((size_t)0*Ls + count)]), 1), _M_IM);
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
        const __m256d z42 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[24]), z26, _mm256_mul_pd(_mm256_loadu_pd(&twp[28]), _mm256_permute_pd(z26, 0x5)));
        const __m256d z30 = _mm256_fnmadd_pd(_mm256_set1_pd(0.70710678118654757), z29, z16);
        const __m256d z43 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[32]), z30, _mm256_mul_pd(_mm256_loadu_pd(&twp[36]), _mm256_permute_pd(z30, 0x5)));
        const __m256d z31 = _mm256_fmadd_pd(_mm256_set1_pd(0.70710678118654757), z29, z16);
        const __m256d z39 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[0]), z31, _mm256_mul_pd(_mm256_loadu_pd(&twp[4]), _mm256_permute_pd(z31, 0x5)));
        const __m256d z33 = _mm256_fnmadd_pd(_ZW0_s, _mm256_permute_pd(z21, 0x5), z12);
        const __m256d z44 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[40]), z33, _mm256_mul_pd(_mm256_loadu_pd(&twp[44]), _mm256_permute_pd(z33, 0x5)));
        const __m256d z34 = _mm256_fmadd_pd(_ZW0_s, _mm256_permute_pd(z21, 0x5), z12);
        const __m256d z40 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[8]), z34, _mm256_mul_pd(_mm256_loadu_pd(&twp[12]), _mm256_permute_pd(z34, 0x5)));
        const __m256d z37 = _mm256_fnmadd_pd(_mm256_set1_pd(0.70710678118654757), z36, z15);
        const __m256d z45 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[48]), z37, _mm256_mul_pd(_mm256_loadu_pd(&twp[52]), _mm256_permute_pd(z37, 0x5)));
        const __m256d z38 = _mm256_fmadd_pd(_mm256_set1_pd(0.70710678118654757), z36, z15);
        const __m256d z41 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[16]), z38, _mm256_mul_pd(_mm256_loadu_pd(&twp[20]), _mm256_permute_pd(z38, 0x5)));
        { const __m256d _u = _mm256_unpacklo_pd(z27, z39);
          _mm_storeu_pd(&zout[2*((size_t)0)], _mm256_castpd256_pd128(_u));
          _mm_storeu_pd(&zout[2*((size_t)count*OLs + 0)], _mm256_extractf128_pd(_u, 1)); }
        { const __m256d _u = _mm256_unpacklo_pd(z40, z41);
          _mm_storeu_pd(&zout[2*((size_t)1)], _mm256_castpd256_pd128(_u));
          _mm_storeu_pd(&zout[2*((size_t)count*OLs + 1)], _mm256_extractf128_pd(_u, 1)); }
        { const __m256d _u = _mm256_unpacklo_pd(z42, z43);
          _mm_storeu_pd(&zout[2*((size_t)2)], _mm256_castpd256_pd128(_u));
          _mm_storeu_pd(&zout[2*((size_t)count*OLs + 2)], _mm256_extractf128_pd(_u, 1)); }
        { const __m256d _u = _mm256_unpacklo_pd(z44, z45);
          _mm_storeu_pd(&zout[2*((size_t)3)], _mm256_castpd256_pd128(_u));
          _mm_storeu_pd(&zout[2*((size_t)count*OLs + 3)], _mm256_extractf128_pd(_u, 1)); }
        }
    }
}
