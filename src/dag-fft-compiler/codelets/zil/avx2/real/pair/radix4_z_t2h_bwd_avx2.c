/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix4_z_t2h_bwd_avx2 - the first backward stage, of radix 4, of a real transform of N = R1 x
 * R2 points: from the half spectrum to the transforms of the packed columns.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   R1 = 4 is the radix of this stage. Its input is the half spectrum X[0..N/2]. For each column
 *   p the legs are the bins X[q*R2 + p], read directly for q below R1/2 and, conjugated, from the
 *   mirror bin above. The stage takes the backward DFT of the R1 legs, multiplies each output by
 *   its twiddle, and joins the two real results into the packed values at p and at the mirror R2
 *   - p. They are stored turned, column p and packed leg c at zout[2*(p*OLs + c)], for the
 *   backward kernel n1 of the next stage. Not normalized.
 *   tw_re holds the twiddle records: one set for each pair of columns, in sequence, and then the
 *   set of the two columns that are their own mirrors, at index count / 2. A set is 3 records of
 *   8 values: the cosines of the columns, each twice, and then their sines with alternating sign.
 *   The caller passes them conjugated. Ls and OLs are the distances between the legs of the input
 *   and of the output. tw_im, Gs and OGs are not used.
 *   `count` is R2/2, the number of stored columns. The columns 1 to count - 1 run two for each
 *   iteration of the main loop, and a last one in 128-bit vectors. The columns 0 and count are
 *   their own mirrors: they run together, as one pass of two lanes.
 *
 * Figures, one iteration of the main loop: 2 columns
 *   register width         256 bits (ymm): 4 doubles in a register, 16 registers
 *   arithmetic             22: 8 add/sub, 3 mul, 7 fused multiply-add, 4 sign flips
 *   shuffles               15
 *   loads / stores         10 / 4
 *   values alive at once   7 at most, in the order written
 *   stack, GCC 16.2 -O3    0 stores, 0 reads (whole function, widest registers)
 *
 * Made by
 *   gen_radix.exe 4 --cil-t2h --cil-bwd --isa avx2 --uarch raptor_lake_avx2 --emit-c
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
void radix4_z_t2h_bwd_avx2(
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
        const double *twp = tw_re + ((k - 1) / 2) * (size_t)24;
        { /* the column pair (k, k+1) */
        const __m256d z0 = _mm256_loadu_pd(&zin[2*((size_t)0*Ls + k)]);
        const __m256d z1 = _mm256_loadu_pd(&zin[2*((size_t)1*Ls + k)]);
        const __m256d z2 = _mm256_xor_pd(_mm256_permute4x64_pd(_mm256_loadu_pd(&zin[2*((size_t)2*Ls - k - 1)]), 0x4E), _M_IM);
        const __m256d z3 = _mm256_xor_pd(_mm256_permute4x64_pd(_mm256_loadu_pd(&zin[2*((size_t)1*Ls - k - 1)]), 0x4E), _M_IM);
        const __m256d z4 = _mm256_sub_pd(z0, z2);
        const __m256d z5 = _mm256_add_pd(z0, z2);
        const __m256d z6 = _mm256_sub_pd(z1, z3);
        const __m256d z7 = _mm256_add_pd(z1, z3);
        const __m256d z11 = _mm256_fnmadd_pd(_ZW0_s, _mm256_permute_pd(z6, 0x5), z4);
        const __m256d z12 = _mm256_fmadd_pd(_ZW0_s, _mm256_permute_pd(z6, 0x5), z4);
        const __m256d z8 = _mm256_sub_pd(z5, z7);
        const __m256d z13 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[0]), z12, _mm256_mul_pd(_mm256_loadu_pd(&twp[4]), _mm256_permute_pd(z12, 0x5)));
        const __m256d z15 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[16]), z11, _mm256_mul_pd(_mm256_loadu_pd(&twp[20]), _mm256_permute_pd(z11, 0x5)));
        const __m256d z9 = _mm256_add_pd(z5, z7);
        const __m256d z14 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[8]), z8, _mm256_mul_pd(_mm256_loadu_pd(&twp[12]), _mm256_permute_pd(z8, 0x5)));
        const __m256d z17 = _mm256_fnmadd_pd(_ZW0_s, _mm256_permute_pd(z13, 0x5), z9);
        const __m256d z19 = _mm256_fnmadd_pd(_ZW0_s, _mm256_permute_pd(z15, 0x5), z14);
        const __m256d z24 = _mm256_permute2f128_pd(z17, z19, 0x20);
        const __m256d z25 = _mm256_permute2f128_pd(z17, z19, 0x31);
        const __m256d z20 = _mm256_addsub_pd(z9, _mm256_permute_pd(z13, 0x5));
        const __m256d z21 = _mm256_addsub_pd(z14, _mm256_permute_pd(z15, 0x5));
        const __m256d z22 = _mm256_permute2f128_pd(z20, z21, 0x20);
        const __m256d z23 = _mm256_permute2f128_pd(z20, z21, 0x31);
        _mm256_storeu_pd(&zout[2*((size_t)k*OLs + 0)], z22);
        _mm256_storeu_pd(&zout[2*(((size_t)k + 1)*OLs + 0)], z23);
        _mm256_storeu_pd(&zout[2*(((size_t)Ls - k - 0)*OLs + 0)], _mm256_xor_pd(z24, _M_IM));
        _mm256_storeu_pd(&zout[2*(((size_t)Ls - k - 1)*OLs + 0)], _mm256_xor_pd(z25, _M_IM));
        }
    }
    if (k < count) {  /* the last regular column: the same DAG at VEX-128 */
        const double *twp = tw_re + ((k - 1) / 2) * (size_t)24;
        { /* the last regular column at VEX-128 */
        const __m128d z0 = _mm_loadu_pd(&zin[2*((size_t)0*Ls + k)]);
        const __m128d z1 = _mm_loadu_pd(&zin[2*((size_t)1*Ls + k)]);
        const __m128d z2 = _mm_xor_pd(_mm_loadu_pd(&zin[2*((size_t)2*Ls - k - 0)]), _M_IM_n);
        const __m128d z3 = _mm_xor_pd(_mm_loadu_pd(&zin[2*((size_t)1*Ls - k - 0)]), _M_IM_n);
        const __m128d z4 = _mm_sub_pd(z0, z2);
        const __m128d z5 = _mm_add_pd(z0, z2);
        const __m128d z6 = _mm_sub_pd(z1, z3);
        const __m128d z7 = _mm_add_pd(z1, z3);
        const __m128d z11 = _mm_fnmadd_pd(_ZW1_s, _mm_permute_pd(z6, 0x1), z4);
        const __m128d z12 = _mm_fmadd_pd(_ZW1_s, _mm_permute_pd(z6, 0x1), z4);
        const __m128d z8 = _mm_sub_pd(z5, z7);
        const __m128d z13 = _mm_fmadd_pd(_mm_loadu_pd(&twp[0]), z12, _mm_mul_pd(_mm_loadu_pd(&twp[4]), _mm_permute_pd(z12, 0x1)));
        const __m128d z15 = _mm_fmadd_pd(_mm_loadu_pd(&twp[16]), z11, _mm_mul_pd(_mm_loadu_pd(&twp[20]), _mm_permute_pd(z11, 0x1)));
        const __m128d z9 = _mm_add_pd(z5, z7);
        const __m128d z20 = _mm_addsub_pd(z9, _mm_permute_pd(z13, 0x1));
        const __m128d z14 = _mm_fmadd_pd(_mm_loadu_pd(&twp[8]), z8, _mm_mul_pd(_mm_loadu_pd(&twp[12]), _mm_permute_pd(z8, 0x1)));
        const __m128d z21 = _mm_addsub_pd(z14, _mm_permute_pd(z15, 0x1));
        const __m128d z17 = _mm_fnmadd_pd(_ZW1_s, _mm_permute_pd(z13, 0x1), z9);
        const __m128d z19 = _mm_fnmadd_pd(_ZW1_s, _mm_permute_pd(z15, 0x1), z14);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 0)], z20);
        _mm_storeu_pd(&zout[2*((size_t)k*OLs + 1)], z21);
        _mm_storeu_pd(&zout[2*(((size_t)Ls - k - 0)*OLs + 0)], _mm_xor_pd(z17, _M_IM_n));
        _mm_storeu_pd(&zout[2*(((size_t)Ls - k - 0)*OLs + 1)], _mm_xor_pd(z19, _M_IM_n));
        }
    }
    {  /* the self-mirrored columns 0 and count: one 2-lane pass */
        const double *twp = tw_re + (count / 2) * (size_t)24;
        { /* the self-mirrored columns 0 and count */
        const __m256d z0 = _mm256_insertf128_pd(_mm256_castpd128_pd256(_mm_loadu_pd(&zin[2*((size_t)0*Ls)])), _mm_loadu_pd(&zin[2*((size_t)0*Ls + count)]), 1);
        const __m256d z1 = _mm256_insertf128_pd(_mm256_castpd128_pd256(_mm_loadu_pd(&zin[2*((size_t)1*Ls)])), _mm_loadu_pd(&zin[2*((size_t)1*Ls + count)]), 1);
        const __m256d z2 = _mm256_xor_pd(_mm256_insertf128_pd(_mm256_castpd128_pd256(_mm_loadu_pd(&zin[2*((size_t)2*Ls)])), _mm_loadu_pd(&zin[2*((size_t)1*Ls + count)]), 1), _M_IMHI);
        const __m256d z3 = _mm256_xor_pd(_mm256_insertf128_pd(_mm256_castpd128_pd256(_mm_loadu_pd(&zin[2*((size_t)1*Ls)])), _mm_loadu_pd(&zin[2*((size_t)0*Ls + count)]), 1), _M_IM);
        const __m256d z4 = _mm256_sub_pd(z0, z2);
        const __m256d z5 = _mm256_add_pd(z0, z2);
        const __m256d z6 = _mm256_sub_pd(z1, z3);
        const __m256d z7 = _mm256_add_pd(z1, z3);
        const __m256d z9 = _mm256_add_pd(z5, z7);
        const __m256d z8 = _mm256_sub_pd(z5, z7);
        const __m256d z14 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[8]), z8, _mm256_mul_pd(_mm256_loadu_pd(&twp[12]), _mm256_permute_pd(z8, 0x5)));
        const __m256d z11 = _mm256_fnmadd_pd(_ZW0_s, _mm256_permute_pd(z6, 0x5), z4);
        const __m256d z15 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[16]), z11, _mm256_mul_pd(_mm256_loadu_pd(&twp[20]), _mm256_permute_pd(z11, 0x5)));
        const __m256d z12 = _mm256_fmadd_pd(_ZW0_s, _mm256_permute_pd(z6, 0x5), z4);
        const __m256d z13 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[0]), z12, _mm256_mul_pd(_mm256_loadu_pd(&twp[4]), _mm256_permute_pd(z12, 0x5)));
        { const __m256d _u = _mm256_unpacklo_pd(z9, z13);
          _mm_storeu_pd(&zout[2*((size_t)0)], _mm256_castpd256_pd128(_u));
          _mm_storeu_pd(&zout[2*((size_t)count*OLs + 0)], _mm256_extractf128_pd(_u, 1)); }
        { const __m256d _u = _mm256_unpacklo_pd(z14, z15);
          _mm_storeu_pd(&zout[2*((size_t)1)], _mm256_castpd256_pd128(_u));
          _mm_storeu_pd(&zout[2*((size_t)count*OLs + 1)], _mm256_extractf128_pd(_u, 1)); }
        }
    }
}
