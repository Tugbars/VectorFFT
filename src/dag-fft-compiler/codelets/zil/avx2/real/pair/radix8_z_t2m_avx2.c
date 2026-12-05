/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix8_z_t2m_fwd_avx2 - the last forward stage, of radix 8, of a real transform of N = R1 x R2
 * points: from the half spectra of the real columns to the half spectrum.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   R1 = 8 is the radix of this stage. Its input is the plane that the real first stage (r2z)
 *   left: R1 rows, Ls apart, each the half spectrum of one real column of R2 points, with R2/2
 *   slots stored. For each column p this stage multiplies each leg by its twiddle and takes the
 *   forward DFT of the R1 legs. Output q goes to X[q*R2 + p] for q below R1/2, and otherwise,
 *   conjugated, to the mirror X[(R1 - q)*R2 - p], which lies in the unused half of a row. The
 *   result is the half spectrum X[0..N/2], the bins that a real input does not repeat. The stage
 *   works in place: zout may be zin.
 *   tw_re holds the twiddle records: one set for each pair of columns, in sequence, and then the
 *   set of the two columns that are their own mirrors, at index count / 2. A set is 7 records of
 *   8 values: the cosines of the columns, each twice, and then their sines with alternating sign.
 *   Ls and OLs are the distances between the legs of the input and of the output. tw_im, Gs and
 *   OGs are not used.
 *   `count` is R2/2, the number of stored columns. The columns 1 to count - 1 run two for each
 *   iteration of the main loop, and a last one in 128-bit vectors. The columns 0 and count are
 *   their own mirrors: they run together, as one pass of two lanes.
 *
 * Figures, one iteration of the main loop: 2 columns
 *   register width         256 bits (ymm): 4 doubles in a register, 16 registers
 *   arithmetic             45: 15 add/sub, 7 mul, 18 fused multiply-add, 5 sign flips
 *   shuffles               19
 *   loads / stores         22 / 8
 *   values alive at once   10 at most, in the order written
 *   stack, GCC 16.2 -O3    0 stores, 0 reads (whole function, widest registers)
 *
 * Made by
 *   gen_radix.exe 8 --cil-t2m --isa avx2 --uarch raptor_lake_avx2 --emit-c
 */
#include <immintrin.h>
#include <stddef.h>

static const __m256d _M_IM = { 0.0, -0.0, 0.0, -0.0 };  /* negate im lanes: conj, x*(-i) */
static const __m128d _M_IM_n = { 0.0, -0.0 };  /* tail twin */
static const __m256d _ZW0_c = { 1, 1, 1, 1 };
static const __m256d _ZW0_s = { -1, 1, -1, 1 };
static const __m128d _ZW1_c = { 1, 1 };
static const __m128d _ZW1_s = { -1, 1 };

__attribute__((target("avx2,fma")))
void radix8_z_t2m_fwd_avx2(
    const double *            zin,
    const double *            zin_unused,
    double       *            zout,
    double       *            zout_unused,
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
        const __m256d z3 = _mm256_loadu_pd(&zin[2*((size_t)2*Ls + k)]);
        const __m256d z5 = _mm256_loadu_pd(&zin[2*((size_t)3*Ls + k)]);
        const __m256d z7 = _mm256_loadu_pd(&zin[2*((size_t)4*Ls + k)]);
        const __m256d z9 = _mm256_loadu_pd(&zin[2*((size_t)5*Ls + k)]);
        const __m256d z11 = _mm256_loadu_pd(&zin[2*((size_t)6*Ls + k)]);
        const __m256d z13 = _mm256_loadu_pd(&zin[2*((size_t)7*Ls + k)]);
        const __m256d z2 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[0]), z1, _mm256_mul_pd(_mm256_loadu_pd(&twp[4]), _mm256_permute_pd(z1, 0x5)));
        const __m256d z4 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[8]), z3, _mm256_mul_pd(_mm256_loadu_pd(&twp[12]), _mm256_permute_pd(z3, 0x5)));
        const __m256d z6 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[16]), z5, _mm256_mul_pd(_mm256_loadu_pd(&twp[20]), _mm256_permute_pd(z5, 0x5)));
        const __m256d z8 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[24]), z7, _mm256_mul_pd(_mm256_loadu_pd(&twp[28]), _mm256_permute_pd(z7, 0x5)));
        const __m256d z15 = _mm256_sub_pd(z0, z8);
        const __m256d z16 = _mm256_add_pd(z0, z8);
        const __m256d z10 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[32]), z9, _mm256_mul_pd(_mm256_loadu_pd(&twp[36]), _mm256_permute_pd(z9, 0x5)));
        const __m256d z24 = _mm256_sub_pd(z2, z10);
        const __m256d z25 = _mm256_add_pd(z2, z10);
        const __m256d z12 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[40]), z11, _mm256_mul_pd(_mm256_loadu_pd(&twp[44]), _mm256_permute_pd(z11, 0x5)));
        const __m256d z17 = _mm256_sub_pd(z4, z12);
        const __m256d z18 = _mm256_add_pd(z4, z12);
        const __m256d z19 = _mm256_sub_pd(z16, z18);
        const __m256d z20 = _mm256_add_pd(z16, z18);
        const __m256d z22 = _mm256_fmadd_pd(_ZW0_s, _mm256_permute_pd(z17, 0x5), z15);
        const __m256d z23 = _mm256_fnmadd_pd(_ZW0_s, _mm256_permute_pd(z17, 0x5), z15);
        const __m256d z14 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[48]), z13, _mm256_mul_pd(_mm256_loadu_pd(&twp[52]), _mm256_permute_pd(z13, 0x5)));
        const __m256d z26 = _mm256_sub_pd(z6, z14);
        const __m256d z27 = _mm256_add_pd(z6, z14);
        const __m256d z31 = _mm256_fmadd_pd(_ZW0_s, _mm256_permute_pd(z26, 0x5), z24);
        const __m256d z32 = _mm256_fnmadd_pd(_ZW0_s, _mm256_permute_pd(z26, 0x5), z24);
        const __m256d z28 = _mm256_sub_pd(z25, z27);
        const __m256d z42 = _mm256_xor_pd(_mm256_permute_pd(z31, 0x5), _M_IM);
        const __m256d z29 = _mm256_add_pd(z25, z27);
        const __m256d z33 = _mm256_sub_pd(z20, z29);
        const __m256d z34 = _mm256_add_pd(z20, z29);
        const __m256d z40 = _mm256_fmadd_pd(_ZW0_s, _mm256_permute_pd(z28, 0x5), z19);
        const __m256d z41 = _mm256_fnmadd_pd(_ZW0_s, _mm256_permute_pd(z28, 0x5), z19);
        const __m256d z36 = _mm256_fnmadd_pd(_ZW0_s, _mm256_permute_pd(z32, 0x5), z32);
        const __m256d z37 = _mm256_fnmadd_pd(_mm256_set1_pd(0.70710678118654757), z36, z23);
        const __m256d z38 = _mm256_fmadd_pd(_mm256_set1_pd(0.70710678118654757), z36, z23);
        const __m256d z43 = _mm256_sub_pd(z42, z31);
        const __m256d z44 = _mm256_fnmadd_pd(_mm256_set1_pd(0.70710678118654757), z43, z22);
        const __m256d z45 = _mm256_fmadd_pd(_mm256_set1_pd(0.70710678118654757), z43, z22);
        _mm256_storeu_pd(&zout[2*((size_t)0*OLs + k)], z34);
        _mm256_storeu_pd(&zout[2*((size_t)1*OLs + k)], z38);
        _mm256_storeu_pd(&zout[2*((size_t)2*OLs + k)], z41);
        _mm256_storeu_pd(&zout[2*((size_t)3*OLs + k)], z45);
        _mm256_storeu_pd(&zout[2*((size_t)4*OLs - k - 1)], _mm256_xor_pd(_mm256_permute4x64_pd(z33, 0x4E), _M_IM));
        _mm256_storeu_pd(&zout[2*((size_t)3*OLs - k - 1)], _mm256_xor_pd(_mm256_permute4x64_pd(z37, 0x4E), _M_IM));
        _mm256_storeu_pd(&zout[2*((size_t)2*OLs - k - 1)], _mm256_xor_pd(_mm256_permute4x64_pd(z40, 0x4E), _M_IM));
        _mm256_storeu_pd(&zout[2*((size_t)1*OLs - k - 1)], _mm256_xor_pd(_mm256_permute4x64_pd(z44, 0x4E), _M_IM));
        }
    }
    if (k < count) {  /* the last regular column: the same DAG at VEX-128 */
        const double *twp = tw_re + ((k - 1) / 2) * (size_t)56;
        { /* the last regular column at VEX-128 */
        const __m128d z0 = _mm_loadu_pd(&zin[2*((size_t)0*Ls + k)]);
        const __m128d z1 = _mm_loadu_pd(&zin[2*((size_t)1*Ls + k)]);
        const __m128d z3 = _mm_loadu_pd(&zin[2*((size_t)2*Ls + k)]);
        const __m128d z5 = _mm_loadu_pd(&zin[2*((size_t)3*Ls + k)]);
        const __m128d z7 = _mm_loadu_pd(&zin[2*((size_t)4*Ls + k)]);
        const __m128d z9 = _mm_loadu_pd(&zin[2*((size_t)5*Ls + k)]);
        const __m128d z11 = _mm_loadu_pd(&zin[2*((size_t)6*Ls + k)]);
        const __m128d z13 = _mm_loadu_pd(&zin[2*((size_t)7*Ls + k)]);
        const __m128d z2 = _mm_fmadd_pd(_mm_loadu_pd(&twp[0]), z1, _mm_mul_pd(_mm_loadu_pd(&twp[4]), _mm_permute_pd(z1, 0x1)));
        const __m128d z4 = _mm_fmadd_pd(_mm_loadu_pd(&twp[8]), z3, _mm_mul_pd(_mm_loadu_pd(&twp[12]), _mm_permute_pd(z3, 0x1)));
        const __m128d z6 = _mm_fmadd_pd(_mm_loadu_pd(&twp[16]), z5, _mm_mul_pd(_mm_loadu_pd(&twp[20]), _mm_permute_pd(z5, 0x1)));
        const __m128d z8 = _mm_fmadd_pd(_mm_loadu_pd(&twp[24]), z7, _mm_mul_pd(_mm_loadu_pd(&twp[28]), _mm_permute_pd(z7, 0x1)));
        const __m128d z15 = _mm_sub_pd(z0, z8);
        const __m128d z16 = _mm_add_pd(z0, z8);
        const __m128d z10 = _mm_fmadd_pd(_mm_loadu_pd(&twp[32]), z9, _mm_mul_pd(_mm_loadu_pd(&twp[36]), _mm_permute_pd(z9, 0x1)));
        const __m128d z24 = _mm_sub_pd(z2, z10);
        const __m128d z25 = _mm_add_pd(z2, z10);
        const __m128d z12 = _mm_fmadd_pd(_mm_loadu_pd(&twp[40]), z11, _mm_mul_pd(_mm_loadu_pd(&twp[44]), _mm_permute_pd(z11, 0x1)));
        const __m128d z17 = _mm_sub_pd(z4, z12);
        const __m128d z18 = _mm_add_pd(z4, z12);
        const __m128d z19 = _mm_sub_pd(z16, z18);
        const __m128d z20 = _mm_add_pd(z16, z18);
        const __m128d z22 = _mm_fmadd_pd(_ZW1_s, _mm_permute_pd(z17, 0x1), z15);
        const __m128d z23 = _mm_fnmadd_pd(_ZW1_s, _mm_permute_pd(z17, 0x1), z15);
        const __m128d z14 = _mm_fmadd_pd(_mm_loadu_pd(&twp[48]), z13, _mm_mul_pd(_mm_loadu_pd(&twp[52]), _mm_permute_pd(z13, 0x1)));
        const __m128d z26 = _mm_sub_pd(z6, z14);
        const __m128d z27 = _mm_add_pd(z6, z14);
        const __m128d z31 = _mm_fmadd_pd(_ZW1_s, _mm_permute_pd(z26, 0x1), z24);
        const __m128d z32 = _mm_fnmadd_pd(_ZW1_s, _mm_permute_pd(z26, 0x1), z24);
        const __m128d z28 = _mm_sub_pd(z25, z27);
        const __m128d z42 = _mm_xor_pd(_mm_permute_pd(z31, 0x1), _M_IM_n);
        const __m128d z29 = _mm_add_pd(z25, z27);
        const __m128d z33 = _mm_sub_pd(z20, z29);
        const __m128d z34 = _mm_add_pd(z20, z29);
        const __m128d z40 = _mm_fmadd_pd(_ZW1_s, _mm_permute_pd(z28, 0x1), z19);
        const __m128d z41 = _mm_fnmadd_pd(_ZW1_s, _mm_permute_pd(z28, 0x1), z19);
        const __m128d z36 = _mm_fnmadd_pd(_ZW1_s, _mm_permute_pd(z32, 0x1), z32);
        const __m128d z37 = _mm_fnmadd_pd(_mm_set1_pd(0.70710678118654757), z36, z23);
        const __m128d z38 = _mm_fmadd_pd(_mm_set1_pd(0.70710678118654757), z36, z23);
        const __m128d z43 = _mm_sub_pd(z42, z31);
        const __m128d z44 = _mm_fnmadd_pd(_mm_set1_pd(0.70710678118654757), z43, z22);
        const __m128d z45 = _mm_fmadd_pd(_mm_set1_pd(0.70710678118654757), z43, z22);
        _mm_storeu_pd(&zout[2*((size_t)0*OLs + k)], z34);
        _mm_storeu_pd(&zout[2*((size_t)1*OLs + k)], z38);
        _mm_storeu_pd(&zout[2*((size_t)2*OLs + k)], z41);
        _mm_storeu_pd(&zout[2*((size_t)3*OLs + k)], z45);
        _mm_storeu_pd(&zout[2*((size_t)4*OLs - k - 0)], _mm_xor_pd(z33, _M_IM_n));
        _mm_storeu_pd(&zout[2*((size_t)3*OLs - k - 0)], _mm_xor_pd(z37, _M_IM_n));
        _mm_storeu_pd(&zout[2*((size_t)2*OLs - k - 0)], _mm_xor_pd(z40, _M_IM_n));
        _mm_storeu_pd(&zout[2*((size_t)1*OLs - k - 0)], _mm_xor_pd(z44, _M_IM_n));
        }
    }
    {  /* the self-mirrored columns 0 and count: one 2-lane pass */
        const double *twp = tw_re + (count / 2) * (size_t)56;
        { /* the self-mirrored columns 0 and count */
        const __m256d z0 = _mm256_blend_pd(_mm256_permute4x64_pd(_mm256_castpd128_pd256(_mm_loadu_pd(&zin[2*((size_t)0*Ls)])), 0x50), _mm256_setzero_pd(), 0xA);
        const __m256d z1 = _mm256_blend_pd(_mm256_permute4x64_pd(_mm256_castpd128_pd256(_mm_loadu_pd(&zin[2*((size_t)1*Ls)])), 0x50), _mm256_setzero_pd(), 0xA);
        const __m256d z3 = _mm256_blend_pd(_mm256_permute4x64_pd(_mm256_castpd128_pd256(_mm_loadu_pd(&zin[2*((size_t)2*Ls)])), 0x50), _mm256_setzero_pd(), 0xA);
        const __m256d z5 = _mm256_blend_pd(_mm256_permute4x64_pd(_mm256_castpd128_pd256(_mm_loadu_pd(&zin[2*((size_t)3*Ls)])), 0x50), _mm256_setzero_pd(), 0xA);
        const __m256d z7 = _mm256_blend_pd(_mm256_permute4x64_pd(_mm256_castpd128_pd256(_mm_loadu_pd(&zin[2*((size_t)4*Ls)])), 0x50), _mm256_setzero_pd(), 0xA);
        const __m256d z9 = _mm256_blend_pd(_mm256_permute4x64_pd(_mm256_castpd128_pd256(_mm_loadu_pd(&zin[2*((size_t)5*Ls)])), 0x50), _mm256_setzero_pd(), 0xA);
        const __m256d z11 = _mm256_blend_pd(_mm256_permute4x64_pd(_mm256_castpd128_pd256(_mm_loadu_pd(&zin[2*((size_t)6*Ls)])), 0x50), _mm256_setzero_pd(), 0xA);
        const __m256d z13 = _mm256_blend_pd(_mm256_permute4x64_pd(_mm256_castpd128_pd256(_mm_loadu_pd(&zin[2*((size_t)7*Ls)])), 0x50), _mm256_setzero_pd(), 0xA);
        const __m256d z2 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[0]), z1, _mm256_mul_pd(_mm256_loadu_pd(&twp[4]), _mm256_permute_pd(z1, 0x5)));
        const __m256d z4 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[8]), z3, _mm256_mul_pd(_mm256_loadu_pd(&twp[12]), _mm256_permute_pd(z3, 0x5)));
        const __m256d z6 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[16]), z5, _mm256_mul_pd(_mm256_loadu_pd(&twp[20]), _mm256_permute_pd(z5, 0x5)));
        const __m256d z8 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[24]), z7, _mm256_mul_pd(_mm256_loadu_pd(&twp[28]), _mm256_permute_pd(z7, 0x5)));
        const __m256d z15 = _mm256_sub_pd(z0, z8);
        const __m256d z16 = _mm256_add_pd(z0, z8);
        const __m256d z10 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[32]), z9, _mm256_mul_pd(_mm256_loadu_pd(&twp[36]), _mm256_permute_pd(z9, 0x5)));
        const __m256d z24 = _mm256_sub_pd(z2, z10);
        const __m256d z25 = _mm256_add_pd(z2, z10);
        const __m256d z12 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[40]), z11, _mm256_mul_pd(_mm256_loadu_pd(&twp[44]), _mm256_permute_pd(z11, 0x5)));
        const __m256d z17 = _mm256_sub_pd(z4, z12);
        const __m256d z18 = _mm256_add_pd(z4, z12);
        const __m256d z19 = _mm256_sub_pd(z16, z18);
        const __m256d z20 = _mm256_add_pd(z16, z18);
        const __m256d z22 = _mm256_fmadd_pd(_ZW0_s, _mm256_permute_pd(z17, 0x5), z15);
        const __m256d z23 = _mm256_fnmadd_pd(_ZW0_s, _mm256_permute_pd(z17, 0x5), z15);
        const __m256d z14 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[48]), z13, _mm256_mul_pd(_mm256_loadu_pd(&twp[52]), _mm256_permute_pd(z13, 0x5)));
        const __m256d z26 = _mm256_sub_pd(z6, z14);
        const __m256d z27 = _mm256_add_pd(z6, z14);
        const __m256d z31 = _mm256_fmadd_pd(_ZW0_s, _mm256_permute_pd(z26, 0x5), z24);
        const __m256d z32 = _mm256_fnmadd_pd(_ZW0_s, _mm256_permute_pd(z26, 0x5), z24);
        const __m256d z28 = _mm256_sub_pd(z25, z27);
        const __m256d z42 = _mm256_xor_pd(_mm256_permute_pd(z31, 0x5), _M_IM);
        const __m256d z29 = _mm256_add_pd(z25, z27);
        const __m256d z33 = _mm256_sub_pd(z20, z29);
        const __m256d z34 = _mm256_add_pd(z20, z29);
        const __m256d z40 = _mm256_fmadd_pd(_ZW0_s, _mm256_permute_pd(z28, 0x5), z19);
        const __m256d z41 = _mm256_fnmadd_pd(_ZW0_s, _mm256_permute_pd(z28, 0x5), z19);
        const __m256d z36 = _mm256_fnmadd_pd(_ZW0_s, _mm256_permute_pd(z32, 0x5), z32);
        const __m256d z37 = _mm256_fnmadd_pd(_mm256_set1_pd(0.70710678118654757), z36, z23);
        const __m256d z38 = _mm256_fmadd_pd(_mm256_set1_pd(0.70710678118654757), z36, z23);
        const __m256d z43 = _mm256_sub_pd(z42, z31);
        const __m256d z44 = _mm256_fnmadd_pd(_mm256_set1_pd(0.70710678118654757), z43, z22);
        const __m256d z45 = _mm256_fmadd_pd(_mm256_set1_pd(0.70710678118654757), z43, z22);
        _mm_storeu_pd(&zout[2*((size_t)0*OLs)], _mm256_castpd256_pd128(z34));
        _mm_storeu_pd(&zout[2*((size_t)0*OLs + count)], _mm256_extractf128_pd(z34, 1));
        _mm_storeu_pd(&zout[2*((size_t)1*OLs)], _mm256_castpd256_pd128(z38));
        _mm_storeu_pd(&zout[2*((size_t)1*OLs + count)], _mm256_extractf128_pd(z38, 1));
        _mm_storeu_pd(&zout[2*((size_t)2*OLs)], _mm256_castpd256_pd128(z41));
        _mm_storeu_pd(&zout[2*((size_t)2*OLs + count)], _mm256_extractf128_pd(z41, 1));
        _mm_storeu_pd(&zout[2*((size_t)3*OLs)], _mm256_castpd256_pd128(z45));
        _mm_storeu_pd(&zout[2*((size_t)3*OLs + count)], _mm256_extractf128_pd(z45, 1));
        _mm_storeu_pd(&zout[2*((size_t)4*OLs)], _mm256_castpd256_pd128(z33));
        }
    }
}
