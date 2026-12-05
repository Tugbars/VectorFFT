/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix5_z_r1c_fwd_avx512 - the first stage, of radix 5, of a real flat chain: the forward DFT of
 * 5 real points down each column.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   For each of `count` adjacent columns k: the forward DFT of the 5 real values zin[l*Ls + k], l
 *   = 0..4, in real arithmetic. The output of a real input repeats itself, so only the outputs
 *   0..2 exist. Output 0 is real, and goes to zout[k]. Output p, for p = 1..2, is complex, and
 *   goes to zout[2*p*OLs + 2*k]: block p of the plane of the complex flat chain, whose stages
 *   then run on these blocks as they stand. The second half of block 0 is not used.
 *   Out of place only: the outputs of a block land on columns that the loop has not read yet. No
 *   twiddle table: tw_re, tw_im, Gs and OGs are not used.
 *   Any count. The main loop takes 8 columns for each iteration, then four at 256 bits; then two
 *   in 128-bit vectors, and then a single last column.
 *
 * Figures, one iteration of the main loop: 8 real columns
 *   register width         512 bits (zmm): 8 doubles in a register, 32 registers
 *   arithmetic             14: 6 add/sub, 2 mul, 6 fused multiply-add, 0 sign flips
 *   shuffles               12
 *   loads / stores         5 / 5
 *   values alive at once   8 at most, in the order written
 *   stack, GCC 16.2 -O3    0 stores, 0 reads (whole function, widest registers)
 *
 * Made by
 *   gen_radix.exe 5 --cil-r1c --isa avx512 --uarch sapphire_rapids_avx512 --emit-c
 */
#include <immintrin.h>
#include <stddef.h>

static const __m512d _ZW0_c = { -0.95105651629515353, -0.95105651629515353, -0.95105651629515353, -0.95105651629515353, -0.95105651629515353, -0.95105651629515353, -0.95105651629515353, -0.95105651629515353 };
static const __m512d _ZW0_s = { -0, 0, -0, 0, -0, 0, -0, 0 };
static const __m512d _ZW1_c = { -0.58778525229247325, -0.58778525229247325, -0.58778525229247325, -0.58778525229247325, -0.58778525229247325, -0.58778525229247325, -0.58778525229247325, -0.58778525229247325 };
static const __m512d _ZW1_s = { -0, 0, -0, 0, -0, 0, -0, 0 };
static const __m256d _ZW2_c = { -0.95105651629515353, -0.95105651629515353, -0.95105651629515353, -0.95105651629515353 };
static const __m256d _ZW2_s = { -0, 0, -0, 0 };
static const __m256d _ZW3_c = { -0.58778525229247325, -0.58778525229247325, -0.58778525229247325, -0.58778525229247325 };
static const __m256d _ZW3_s = { -0, 0, -0, 0 };
static const __m128d _ZW4_c = { -0.95105651629515353, -0.95105651629515353 };
static const __m128d _ZW4_s = { -0, 0 };
static const __m128d _ZW5_c = { -0.58778525229247325, -0.58778525229247325 };
static const __m128d _ZW5_s = { -0, 0 };

__attribute__((target("avx512f,avx512dq,avx512vl,fma")))
void radix5_z_r1c_fwd_avx512(
    const double * __restrict__ zin,
    const double * __restrict__ zin_unused,
    double       * __restrict__ zout,
    double       * __restrict__ zout_unused,
    const double * tw_re, const double * tw_im,
    size_t Ls, size_t Gs, size_t OLs, size_t OGs, size_t count)
{
    (void)zin_unused; (void)zout_unused; (void)tw_re; (void)tw_im; (void)Gs; (void)OGs;
    size_t k = 0;
    for (; k + 8 <= count; k += 8) {
        { /* eight real columns */
        const __m512d z0 = _mm512_loadu_pd(&zin[(size_t)0*Ls + k]);
        const __m512d z1 = _mm512_loadu_pd(&zin[(size_t)1*Ls + k]);
        const __m512d z2 = _mm512_loadu_pd(&zin[(size_t)2*Ls + k]);
        const __m512d z3 = _mm512_loadu_pd(&zin[(size_t)3*Ls + k]);
        const __m512d z4 = _mm512_loadu_pd(&zin[(size_t)4*Ls + k]);
        const __m512d z6 = _mm512_add_pd(z2, z3);
        const __m512d z8 = _mm512_sub_pd(z2, z3);
        const __m512d z5 = _mm512_add_pd(z1, z4);
        const __m512d z7 = _mm512_sub_pd(z1, z4);
        const __m512d z11 = _mm512_fmadd_pd(_mm512_set1_pd(0.30901699437494745), z5, z0);
        const __m512d z12 = _mm512_mul_pd(_ZW0_c, z7);
        const __m512d z15 = _mm512_fmadd_pd(_mm512_set1_pd(-0.80901699437494734), z5, z0);
        const __m512d z16 = _mm512_mul_pd(_ZW1_c, z7);
        const __m512d z13 = _mm512_fmadd_pd(_mm512_set1_pd(-0.80901699437494734), z6, z11);
        const __m512d z14 = _mm512_fmadd_pd(_mm512_set1_pd(-0.58778525229247325), z8, z12);
        const __m512d z17 = _mm512_fmadd_pd(_mm512_set1_pd(0.30901699437494723), z6, z15);
        const __m512d z18 = _mm512_fmadd_pd(_mm512_set1_pd(0.95105651629515364), z8, z16);
        const __m512d z19 = _mm512_unpacklo_pd(z13, z14);
        const __m512d z20 = _mm512_unpackhi_pd(z13, z14);
        const __m512d z25 = _mm512_unpacklo_pd(z17, z18);
        const __m512d z26 = _mm512_unpackhi_pd(z17, z18);
        const __m512d z9 = _mm512_add_pd(z0, z5);
        const __m512d z10 = _mm512_add_pd(z9, z6);
        const __m512d z21 = _mm512_shuffle_f64x2(z19, z20, 0x88);
        const __m512d z22 = _mm512_shuffle_f64x2(z19, z20, 0xDD);
        const __m512d z23 = _mm512_shuffle_f64x2(z21, z22, 0x88);
        const __m512d z24 = _mm512_shuffle_f64x2(z21, z22, 0xDD);
        const __m512d z27 = _mm512_shuffle_f64x2(z25, z26, 0x88);
        const __m512d z28 = _mm512_shuffle_f64x2(z25, z26, 0xDD);
        const __m512d z29 = _mm512_shuffle_f64x2(z27, z28, 0x88);
        const __m512d z30 = _mm512_shuffle_f64x2(z27, z28, 0xDD);
        _mm512_storeu_pd(&zout[(size_t)0*OLs + k], z10);
        _mm512_storeu_pd(&zout[(size_t)2*OLs + 2*k + 0], z23);
        _mm512_storeu_pd(&zout[(size_t)2*OLs + 2*k + 8], z24);
        _mm512_storeu_pd(&zout[(size_t)4*OLs + 2*k + 0], z29);
        _mm512_storeu_pd(&zout[(size_t)4*OLs + 2*k + 8], z30);
        }
    }
    if (k + 4 <= count) {  /* four columns at 256 bits */
        { /* four columns at 256 bits */
        const __m256d z0 = _mm256_loadu_pd(&zin[(size_t)0*Ls + k]);
        const __m256d z1 = _mm256_loadu_pd(&zin[(size_t)1*Ls + k]);
        const __m256d z2 = _mm256_loadu_pd(&zin[(size_t)2*Ls + k]);
        const __m256d z3 = _mm256_loadu_pd(&zin[(size_t)3*Ls + k]);
        const __m256d z4 = _mm256_loadu_pd(&zin[(size_t)4*Ls + k]);
        const __m256d z6 = _mm256_add_pd(z2, z3);
        const __m256d z8 = _mm256_sub_pd(z2, z3);
        const __m256d z5 = _mm256_add_pd(z1, z4);
        const __m256d z7 = _mm256_sub_pd(z1, z4);
        const __m256d z11 = _mm256_fmadd_pd(_mm256_set1_pd(0.30901699437494745), z5, z0);
        const __m256d z12 = _mm256_mul_pd(_ZW2_c, z7);
        const __m256d z15 = _mm256_fmadd_pd(_mm256_set1_pd(-0.80901699437494734), z5, z0);
        const __m256d z16 = _mm256_mul_pd(_ZW3_c, z7);
        const __m256d z13 = _mm256_fmadd_pd(_mm256_set1_pd(-0.80901699437494734), z6, z11);
        const __m256d z14 = _mm256_fmadd_pd(_mm256_set1_pd(-0.58778525229247325), z8, z12);
        const __m256d z17 = _mm256_fmadd_pd(_mm256_set1_pd(0.30901699437494723), z6, z15);
        const __m256d z18 = _mm256_fmadd_pd(_mm256_set1_pd(0.95105651629515364), z8, z16);
        const __m256d z9 = _mm256_add_pd(z0, z5);
        const __m256d z10 = _mm256_add_pd(z9, z6);
        const __m256d z19 = _mm256_unpacklo_pd(z13, z14);
        const __m256d z20 = _mm256_unpackhi_pd(z13, z14);
        const __m256d z21 = _mm256_permute2f128_pd(z19, z20, 0x20);
        const __m256d z22 = _mm256_permute2f128_pd(z19, z20, 0x31);
        const __m256d z23 = _mm256_unpacklo_pd(z17, z18);
        const __m256d z24 = _mm256_unpackhi_pd(z17, z18);
        const __m256d z25 = _mm256_permute2f128_pd(z23, z24, 0x20);
        const __m256d z26 = _mm256_permute2f128_pd(z23, z24, 0x31);
        _mm256_storeu_pd(&zout[(size_t)0*OLs + k], z10);
        _mm256_storeu_pd(&zout[(size_t)2*OLs + 2*k + 0], z21);
        _mm256_storeu_pd(&zout[(size_t)2*OLs + 2*k + 4], z22);
        _mm256_storeu_pd(&zout[(size_t)4*OLs + 2*k + 0], z25);
        _mm256_storeu_pd(&zout[(size_t)4*OLs + 2*k + 4], z26);
        }
        k += 4;
    }
    if (k + 2 <= count) {  /* two columns at VEX-128 */
        { /* two columns at VEX-128 */
        const __m128d z0 = _mm_loadu_pd(&zin[(size_t)0*Ls + k]);
        const __m128d z1 = _mm_loadu_pd(&zin[(size_t)1*Ls + k]);
        const __m128d z2 = _mm_loadu_pd(&zin[(size_t)2*Ls + k]);
        const __m128d z3 = _mm_loadu_pd(&zin[(size_t)3*Ls + k]);
        const __m128d z4 = _mm_loadu_pd(&zin[(size_t)4*Ls + k]);
        const __m128d z6 = _mm_add_pd(z2, z3);
        const __m128d z8 = _mm_sub_pd(z2, z3);
        const __m128d z5 = _mm_add_pd(z1, z4);
        const __m128d z7 = _mm_sub_pd(z1, z4);
        const __m128d z11 = _mm_fmadd_pd(_mm_set1_pd(0.30901699437494745), z5, z0);
        const __m128d z12 = _mm_mul_pd(_ZW4_c, z7);
        const __m128d z15 = _mm_fmadd_pd(_mm_set1_pd(-0.80901699437494734), z5, z0);
        const __m128d z16 = _mm_mul_pd(_ZW5_c, z7);
        const __m128d z9 = _mm_add_pd(z0, z5);
        const __m128d z10 = _mm_add_pd(z9, z6);
        const __m128d z13 = _mm_fmadd_pd(_mm_set1_pd(-0.80901699437494734), z6, z11);
        const __m128d z14 = _mm_fmadd_pd(_mm_set1_pd(-0.58778525229247325), z8, z12);
        const __m128d z19 = _mm_unpacklo_pd(z13, z14);
        const __m128d z20 = _mm_unpackhi_pd(z13, z14);
        const __m128d z17 = _mm_fmadd_pd(_mm_set1_pd(0.30901699437494723), z6, z15);
        const __m128d z18 = _mm_fmadd_pd(_mm_set1_pd(0.95105651629515364), z8, z16);
        const __m128d z21 = _mm_unpacklo_pd(z17, z18);
        const __m128d z22 = _mm_unpackhi_pd(z17, z18);
        _mm_storeu_pd(&zout[(size_t)0*OLs + k], z10);
        _mm_storeu_pd(&zout[(size_t)2*OLs + 2*k + 0], z19);
        _mm_storeu_pd(&zout[(size_t)2*OLs + 2*k + 2], z20);
        _mm_storeu_pd(&zout[(size_t)4*OLs + 2*k + 0], z21);
        _mm_storeu_pd(&zout[(size_t)4*OLs + 2*k + 2], z22);
        }
        k += 2;
    }
    if (k < count) {  /* the last lone column */
        { /* the last lone column */
        const __m128d z0 = _mm_load_sd(&zin[(size_t)0*Ls + k]);
        const __m128d z1 = _mm_load_sd(&zin[(size_t)1*Ls + k]);
        const __m128d z2 = _mm_load_sd(&zin[(size_t)2*Ls + k]);
        const __m128d z3 = _mm_load_sd(&zin[(size_t)3*Ls + k]);
        const __m128d z4 = _mm_load_sd(&zin[(size_t)4*Ls + k]);
        const __m128d z6 = _mm_add_pd(z2, z3);
        const __m128d z8 = _mm_sub_pd(z2, z3);
        const __m128d z5 = _mm_add_pd(z1, z4);
        const __m128d z7 = _mm_sub_pd(z1, z4);
        const __m128d z11 = _mm_fmadd_pd(_mm_set1_pd(0.30901699437494745), z5, z0);
        const __m128d z12 = _mm_mul_pd(_ZW4_c, z7);
        const __m128d z15 = _mm_fmadd_pd(_mm_set1_pd(-0.80901699437494734), z5, z0);
        const __m128d z16 = _mm_mul_pd(_ZW5_c, z7);
        const __m128d z9 = _mm_add_pd(z0, z5);
        const __m128d z10 = _mm_add_pd(z9, z6);
        const __m128d z13 = _mm_fmadd_pd(_mm_set1_pd(-0.80901699437494734), z6, z11);
        const __m128d z14 = _mm_fmadd_pd(_mm_set1_pd(-0.58778525229247325), z8, z12);
        const __m128d z19 = _mm_unpacklo_pd(z13, z14);
        const __m128d z17 = _mm_fmadd_pd(_mm_set1_pd(0.30901699437494723), z6, z15);
        const __m128d z18 = _mm_fmadd_pd(_mm_set1_pd(0.95105651629515364), z8, z16);
        const __m128d z20 = _mm_unpacklo_pd(z17, z18);
        _mm_store_sd(&zout[(size_t)0*OLs + k], z10);
        _mm_storeu_pd(&zout[(size_t)2*OLs + 2*k + 0], z19);
        _mm_storeu_pd(&zout[(size_t)4*OLs + 2*k + 0], z20);
        }
    }
}
