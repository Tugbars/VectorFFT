/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix4_z_t2m_fwd_avx2 - the last forward stage, of radix 4, of a real transform of N = R1 x R2
 * points: from the half spectra of the real columns to the half spectrum.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   R1 = 4 is the radix of this stage. Its input is the plane that the real first stage (r2z)
 *   left: R1 rows, Ls apart, each the half spectrum of one real column of R2 points, with R2/2
 *   slots stored. For each column p this stage multiplies each leg by its twiddle and takes the
 *   forward DFT of the R1 legs. Output q goes to X[q*R2 + p] for q below R1/2, and otherwise,
 *   conjugated, to the mirror X[(R1 - q)*R2 - p], which lies in the unused half of a row. The
 *   result is the half spectrum X[0..N/2], the bins that a real input does not repeat. The stage
 *   works in place: zout may be zin.
 *   tw_re holds the twiddle records: one set for each pair of columns, in sequence, and then the
 *   set of the two columns that are their own mirrors, at index count / 2. A set is 3 records of
 *   8 values: the cosines of the columns, each twice, and then their sines with alternating sign.
 *   Ls and OLs are the distances between the legs of the input and of the output. tw_im, Gs and
 *   OGs are not used.
 *   `count` is R2/2, the number of stored columns. The columns 1 to count - 1 run two for each
 *   iteration of the main loop, and a last one in 128-bit vectors. The columns 0 and count are
 *   their own mirrors: they run together, as one pass of two lanes.
 *
 * Figures, one iteration of the main loop: 2 columns
 *   register width         256 bits (ymm): 4 doubles in a register, 16 registers
 *   arithmetic             16: 6 add/sub, 3 mul, 5 fused multiply-add, 2 sign flips
 *   shuffles               7
 *   loads / stores         10 / 4
 *   values alive at once   5 at most, in the order written
 *   stack, GCC 16.2 -O3    0 stores, 0 reads (whole function, widest registers)
 *
 * Made by
 *   gen_radix.exe 4 --cil-t2m --isa avx2 --uarch raptor_lake_avx2 --emit-c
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
void radix4_z_t2m_fwd_avx2(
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
        const double *twp = tw_re + ((k - 1) / 2) * (size_t)24;
        { /* the column pair (k, k+1) */
        const __m256d z0 = _mm256_loadu_pd(&zin[2*((size_t)0*Ls + k)]);
        const __m256d z1 = _mm256_loadu_pd(&zin[2*((size_t)1*Ls + k)]);
        const __m256d z3 = _mm256_loadu_pd(&zin[2*((size_t)2*Ls + k)]);
        const __m256d z5 = _mm256_loadu_pd(&zin[2*((size_t)3*Ls + k)]);
        const __m256d z2 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[0]), z1, _mm256_mul_pd(_mm256_loadu_pd(&twp[4]), _mm256_permute_pd(z1, 0x5)));
        const __m256d z4 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[8]), z3, _mm256_mul_pd(_mm256_loadu_pd(&twp[12]), _mm256_permute_pd(z3, 0x5)));
        const __m256d z7 = _mm256_sub_pd(z0, z4);
        const __m256d z8 = _mm256_add_pd(z0, z4);
        const __m256d z6 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[16]), z5, _mm256_mul_pd(_mm256_loadu_pd(&twp[20]), _mm256_permute_pd(z5, 0x5)));
        const __m256d z9 = _mm256_sub_pd(z2, z6);
        const __m256d z10 = _mm256_add_pd(z2, z6);
        const __m256d z11 = _mm256_sub_pd(z8, z10);
        const __m256d z12 = _mm256_add_pd(z8, z10);
        const __m256d z14 = _mm256_fmadd_pd(_ZW0_s, _mm256_permute_pd(z9, 0x5), z7);
        const __m256d z15 = _mm256_fnmadd_pd(_ZW0_s, _mm256_permute_pd(z9, 0x5), z7);
        _mm256_storeu_pd(&zout[2*((size_t)0*OLs + k)], z12);
        _mm256_storeu_pd(&zout[2*((size_t)1*OLs + k)], z15);
        _mm256_storeu_pd(&zout[2*((size_t)2*OLs - k - 1)], _mm256_xor_pd(_mm256_permute4x64_pd(z11, 0x4E), _M_IM));
        _mm256_storeu_pd(&zout[2*((size_t)1*OLs - k - 1)], _mm256_xor_pd(_mm256_permute4x64_pd(z14, 0x4E), _M_IM));
        }
    }
    if (k < count) {  /* the last regular column: the same DAG at VEX-128 */
        const double *twp = tw_re + ((k - 1) / 2) * (size_t)24;
        { /* the last regular column at VEX-128 */
        const __m128d z0 = _mm_loadu_pd(&zin[2*((size_t)0*Ls + k)]);
        const __m128d z1 = _mm_loadu_pd(&zin[2*((size_t)1*Ls + k)]);
        const __m128d z3 = _mm_loadu_pd(&zin[2*((size_t)2*Ls + k)]);
        const __m128d z5 = _mm_loadu_pd(&zin[2*((size_t)3*Ls + k)]);
        const __m128d z2 = _mm_fmadd_pd(_mm_loadu_pd(&twp[0]), z1, _mm_mul_pd(_mm_loadu_pd(&twp[4]), _mm_permute_pd(z1, 0x1)));
        const __m128d z4 = _mm_fmadd_pd(_mm_loadu_pd(&twp[8]), z3, _mm_mul_pd(_mm_loadu_pd(&twp[12]), _mm_permute_pd(z3, 0x1)));
        const __m128d z7 = _mm_sub_pd(z0, z4);
        const __m128d z8 = _mm_add_pd(z0, z4);
        const __m128d z6 = _mm_fmadd_pd(_mm_loadu_pd(&twp[16]), z5, _mm_mul_pd(_mm_loadu_pd(&twp[20]), _mm_permute_pd(z5, 0x1)));
        const __m128d z9 = _mm_sub_pd(z2, z6);
        const __m128d z10 = _mm_add_pd(z2, z6);
        const __m128d z11 = _mm_sub_pd(z8, z10);
        const __m128d z12 = _mm_add_pd(z8, z10);
        const __m128d z14 = _mm_fmadd_pd(_ZW1_s, _mm_permute_pd(z9, 0x1), z7);
        const __m128d z15 = _mm_fnmadd_pd(_ZW1_s, _mm_permute_pd(z9, 0x1), z7);
        _mm_storeu_pd(&zout[2*((size_t)0*OLs + k)], z12);
        _mm_storeu_pd(&zout[2*((size_t)1*OLs + k)], z15);
        _mm_storeu_pd(&zout[2*((size_t)2*OLs - k - 0)], _mm_xor_pd(z11, _M_IM_n));
        _mm_storeu_pd(&zout[2*((size_t)1*OLs - k - 0)], _mm_xor_pd(z14, _M_IM_n));
        }
    }
    {  /* the self-mirrored columns 0 and count: one 2-lane pass */
        const double *twp = tw_re + (count / 2) * (size_t)24;
        { /* the self-mirrored columns 0 and count */
        const __m256d z0 = _mm256_blend_pd(_mm256_permute4x64_pd(_mm256_castpd128_pd256(_mm_loadu_pd(&zin[2*((size_t)0*Ls)])), 0x50), _mm256_setzero_pd(), 0xA);
        const __m256d z1 = _mm256_blend_pd(_mm256_permute4x64_pd(_mm256_castpd128_pd256(_mm_loadu_pd(&zin[2*((size_t)1*Ls)])), 0x50), _mm256_setzero_pd(), 0xA);
        const __m256d z3 = _mm256_blend_pd(_mm256_permute4x64_pd(_mm256_castpd128_pd256(_mm_loadu_pd(&zin[2*((size_t)2*Ls)])), 0x50), _mm256_setzero_pd(), 0xA);
        const __m256d z5 = _mm256_blend_pd(_mm256_permute4x64_pd(_mm256_castpd128_pd256(_mm_loadu_pd(&zin[2*((size_t)3*Ls)])), 0x50), _mm256_setzero_pd(), 0xA);
        const __m256d z2 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[0]), z1, _mm256_mul_pd(_mm256_loadu_pd(&twp[4]), _mm256_permute_pd(z1, 0x5)));
        const __m256d z4 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[8]), z3, _mm256_mul_pd(_mm256_loadu_pd(&twp[12]), _mm256_permute_pd(z3, 0x5)));
        const __m256d z7 = _mm256_sub_pd(z0, z4);
        const __m256d z8 = _mm256_add_pd(z0, z4);
        const __m256d z6 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[16]), z5, _mm256_mul_pd(_mm256_loadu_pd(&twp[20]), _mm256_permute_pd(z5, 0x5)));
        const __m256d z9 = _mm256_sub_pd(z2, z6);
        const __m256d z10 = _mm256_add_pd(z2, z6);
        const __m256d z11 = _mm256_sub_pd(z8, z10);
        const __m256d z12 = _mm256_add_pd(z8, z10);
        const __m256d z14 = _mm256_fmadd_pd(_ZW0_s, _mm256_permute_pd(z9, 0x5), z7);
        const __m256d z15 = _mm256_fnmadd_pd(_ZW0_s, _mm256_permute_pd(z9, 0x5), z7);
        _mm_storeu_pd(&zout[2*((size_t)0*OLs)], _mm256_castpd256_pd128(z12));
        _mm_storeu_pd(&zout[2*((size_t)0*OLs + count)], _mm256_extractf128_pd(z12, 1));
        _mm_storeu_pd(&zout[2*((size_t)1*OLs)], _mm256_castpd256_pd128(z15));
        _mm_storeu_pd(&zout[2*((size_t)1*OLs + count)], _mm256_extractf128_pd(z15, 1));
        _mm_storeu_pd(&zout[2*((size_t)2*OLs)], _mm256_castpd256_pd128(z11));
        }
    }
}
