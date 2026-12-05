/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix8_z_t2_fwd_avx2_f32 - an 8-point forward DFT with twiddles.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   For each of `count` columns k: leg l, for l = 1..7, is multiplied by its twiddle, and then
 *   the forward DFT of the 8 legs zin[2*(l*Ls + k)] is taken. Output p of column k goes to
 *   zout[2*(p*OLs + k)]. zout may be zin: an iteration loads all its inputs before it stores.
 *   tw_re is a stream of twiddle records, one set for each group of 4 columns: for each leg 1..7
 *   one record of 16 values, the cosines of the columns, each twice, and then their sines with
 *   alternating sign, [c c ..][-s +s ..]. A set is 112 values, and the kernel reads the set of
 *   its group of columns. A twiddle costs one fused multiply-add and one swap of the real and the
 *   imaginary parts. tw_im is not used.
 *   Any count of at least 1. The main loop takes 4 columns for each iteration; what it leaves:
 *   two columns in one 128-bit pass, and then one in a 64-bit pass.
 *   --cil-port 50: 24 of the 45 plain additions and subtractions of the data are written as fused
 *   multiply-adds by 1, fmadd(b, 1, a), which gives the same bits and runs on the multiplier
 *   ports.
 *
 * Figures, one iteration of the main loop: 4 columns
 *   register width         256 bits (ymm): 8 floats in a register, 16 registers
 *   arithmetic             41: 7 add/sub, 7 mul, 26 fused multiply-add, 1 sign flip
 *   shuffles               15
 *   loads / stores         22 / 8
 *   values alive at once   10 at most, in the order written
 *   stack, GCC 16.2 -O3    1 store, 1 read (whole function, widest registers)
 *
 * Made by
 *   gen_radix.exe 8 --cil-t2 --cil-port 50 --isa avx2_f32 --uarch raptor_lake_avx2 --emit-c
 */
#include <immintrin.h>
#include <stddef.h>

static const __m256 _M_IM = { 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f };  /* negate im lanes: x*(-i) */
static const __m128 _M_IM_n = { 0.0f, -0.0f, 0.0f, -0.0f };  /* 128-bit tail twin (both narrow arms) */
static const __m256 _ZW0_c = { 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f };
static const __m256 _ZW0_s = { -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f };
static const __m128 _ZW1_c = { 1.0f, 1.0f, 1.0f, 1.0f };
static const __m128 _ZW1_s = { -1.0f, 1.0f, -1.0f, 1.0f };
static const __m128 _ZW2_c = { 1.0f, 1.0f };
static const __m128 _ZW2_s = { -1.0f, 1.0f };

__attribute__((target("avx2,fma")))
void radix8_z_t2_fwd_avx2_f32(
    const float *            zin,
    const float *            zin_unused,
    float       *            zout,
    float       *            zout_unused,
    const float * tw_re, const float * tw_im,
    size_t Ls, size_t Gs, size_t OLs, size_t OGs, size_t count)
{
    (void)zin_unused; (void)zout_unused; (void)tw_im; (void)Gs; (void)OGs;
    size_t k = 0;
    for (; k + 4 <= count; k += 4) {
        const float *twp = tw_re + (k / 4) * (size_t)112;
        const __m256 z0 = _mm256_loadu_ps(&zin[2*((size_t)0*Ls + k)]);
        const __m256 z1 = _mm256_loadu_ps(&zin[2*((size_t)1*Ls + k)]);
        const __m256 z3 = _mm256_loadu_ps(&zin[2*((size_t)2*Ls + k)]);
        const __m256 z5 = _mm256_loadu_ps(&zin[2*((size_t)3*Ls + k)]);
        const __m256 z7 = _mm256_loadu_ps(&zin[2*((size_t)4*Ls + k)]);
        const __m256 z9 = _mm256_loadu_ps(&zin[2*((size_t)5*Ls + k)]);
        const __m256 z11 = _mm256_loadu_ps(&zin[2*((size_t)6*Ls + k)]);
        const __m256 z13 = _mm256_loadu_ps(&zin[2*((size_t)7*Ls + k)]);
        const __m256 z2 = _mm256_fmadd_ps(_mm256_loadu_ps(&twp[0]), z1, _mm256_mul_ps(_mm256_loadu_ps(&twp[8]), _mm256_permute_ps(z1, 0xB1)));
        const __m256 z4 = _mm256_fmadd_ps(_mm256_loadu_ps(&twp[16]), z3, _mm256_mul_ps(_mm256_loadu_ps(&twp[24]), _mm256_permute_ps(z3, 0xB1)));
        const __m256 z6 = _mm256_fmadd_ps(_mm256_loadu_ps(&twp[32]), z5, _mm256_mul_ps(_mm256_loadu_ps(&twp[40]), _mm256_permute_ps(z5, 0xB1)));
        const __m256 z8 = _mm256_fmadd_ps(_mm256_loadu_ps(&twp[48]), z7, _mm256_mul_ps(_mm256_loadu_ps(&twp[56]), _mm256_permute_ps(z7, 0xB1)));
        const __m256 z15 = _mm256_fnmadd_ps(z8, _ZW0_c, z0);
        const __m256 z16 = _mm256_add_ps(z0, z8);
        const __m256 z10 = _mm256_fmadd_ps(_mm256_loadu_ps(&twp[64]), z9, _mm256_mul_ps(_mm256_loadu_ps(&twp[72]), _mm256_permute_ps(z9, 0xB1)));
        const __m256 z24 = _mm256_fnmadd_ps(z10, _ZW0_c, z2);
        const __m256 z25 = _mm256_add_ps(z2, z10);
        const __m256 z12 = _mm256_fmadd_ps(_mm256_loadu_ps(&twp[80]), z11, _mm256_mul_ps(_mm256_loadu_ps(&twp[88]), _mm256_permute_ps(z11, 0xB1)));
        const __m256 z17 = _mm256_fnmadd_ps(z12, _ZW0_c, z4);
        const __m256 z18 = _mm256_add_ps(z4, z12);
        const __m256 z19 = _mm256_fnmadd_ps(z18, _ZW0_c, z16);
        const __m256 z20 = _mm256_add_ps(z16, z18);
        const __m256 z22 = _mm256_fmadd_ps(_ZW0_s, _mm256_permute_ps(z17, 0xB1), z15);
        const __m256 z23 = _mm256_fnmadd_ps(_ZW0_s, _mm256_permute_ps(z17, 0xB1), z15);
        const __m256 z14 = _mm256_fmadd_ps(_mm256_loadu_ps(&twp[96]), z13, _mm256_mul_ps(_mm256_loadu_ps(&twp[104]), _mm256_permute_ps(z13, 0xB1)));
        const __m256 z26 = _mm256_fnmadd_ps(z14, _ZW0_c, z6);
        const __m256 z27 = _mm256_add_ps(z6, z14);
        const __m256 z31 = _mm256_fmadd_ps(_ZW0_s, _mm256_permute_ps(z26, 0xB1), z24);
        const __m256 z32 = _mm256_fnmadd_ps(_ZW0_s, _mm256_permute_ps(z26, 0xB1), z24);
        const __m256 z28 = _mm256_fnmadd_ps(z27, _ZW0_c, z25);
        const __m256 z42 = _mm256_xor_ps(_mm256_permute_ps(z31, 0xB1), _M_IM);
        const __m256 z29 = _mm256_add_ps(z25, z27);
        const __m256 z33 = _mm256_fnmadd_ps(z29, _ZW0_c, z20);
        const __m256 z34 = _mm256_add_ps(z20, z29);
        const __m256 z40 = _mm256_fmadd_ps(_ZW0_s, _mm256_permute_ps(z28, 0xB1), z19);
        const __m256 z41 = _mm256_fnmadd_ps(_ZW0_s, _mm256_permute_ps(z28, 0xB1), z19);
        const __m256 z36 = _mm256_fnmadd_ps(_ZW0_s, _mm256_permute_ps(z32, 0xB1), z32);
        const __m256 z37 = _mm256_fnmadd_ps(_mm256_set1_ps(0.707106769f), z36, z23);
        const __m256 z38 = _mm256_fmadd_ps(_mm256_set1_ps(0.707106769f), z36, z23);
        const __m256 z43 = _mm256_fnmadd_ps(z31, _ZW0_c, z42);
        const __m256 z44 = _mm256_fnmadd_ps(_mm256_set1_ps(0.707106769f), z43, z22);
        const __m256 z45 = _mm256_fmadd_ps(_mm256_set1_ps(0.707106769f), z43, z22);
        _mm256_storeu_ps(&zout[2*((size_t)0*OLs + k)], z34);
        _mm256_storeu_ps(&zout[2*((size_t)1*OLs + k)], z38);
        _mm256_storeu_ps(&zout[2*((size_t)2*OLs + k)], z41);
        _mm256_storeu_ps(&zout[2*((size_t)3*OLs + k)], z45);
        _mm256_storeu_ps(&zout[2*((size_t)4*OLs + k)], z33);
        _mm256_storeu_ps(&zout[2*((size_t)5*OLs + k)], z37);
        _mm256_storeu_ps(&zout[2*((size_t)6*OLs + k)], z40);
        _mm256_storeu_ps(&zout[2*((size_t)7*OLs + k)], z44);
    }
    if (k + 2 <= count) {  /* FP32 tail: one 128-bit pass, 2 complex */
        const float *twp = tw_re + (k / 4) * (size_t)112 + 2 * (k % 4);
        const __m128 z0 = _mm_loadu_ps(&zin[2*((size_t)0*Ls + k)]);
        const __m128 z1 = _mm_loadu_ps(&zin[2*((size_t)1*Ls + k)]);
        const __m128 z3 = _mm_loadu_ps(&zin[2*((size_t)2*Ls + k)]);
        const __m128 z5 = _mm_loadu_ps(&zin[2*((size_t)3*Ls + k)]);
        const __m128 z7 = _mm_loadu_ps(&zin[2*((size_t)4*Ls + k)]);
        const __m128 z9 = _mm_loadu_ps(&zin[2*((size_t)5*Ls + k)]);
        const __m128 z11 = _mm_loadu_ps(&zin[2*((size_t)6*Ls + k)]);
        const __m128 z13 = _mm_loadu_ps(&zin[2*((size_t)7*Ls + k)]);
        const __m128 z2 = _mm_fmadd_ps(_mm_loadu_ps(&twp[0]), z1, _mm_mul_ps(_mm_loadu_ps(&twp[8]), _mm_permute_ps(z1, 0xB1)));
        const __m128 z4 = _mm_fmadd_ps(_mm_loadu_ps(&twp[16]), z3, _mm_mul_ps(_mm_loadu_ps(&twp[24]), _mm_permute_ps(z3, 0xB1)));
        const __m128 z6 = _mm_fmadd_ps(_mm_loadu_ps(&twp[32]), z5, _mm_mul_ps(_mm_loadu_ps(&twp[40]), _mm_permute_ps(z5, 0xB1)));
        const __m128 z8 = _mm_fmadd_ps(_mm_loadu_ps(&twp[48]), z7, _mm_mul_ps(_mm_loadu_ps(&twp[56]), _mm_permute_ps(z7, 0xB1)));
        const __m128 z15 = _mm_fnmadd_ps(z8, _ZW1_c, z0);
        const __m128 z16 = _mm_add_ps(z0, z8);
        const __m128 z10 = _mm_fmadd_ps(_mm_loadu_ps(&twp[64]), z9, _mm_mul_ps(_mm_loadu_ps(&twp[72]), _mm_permute_ps(z9, 0xB1)));
        const __m128 z24 = _mm_fnmadd_ps(z10, _ZW1_c, z2);
        const __m128 z25 = _mm_add_ps(z2, z10);
        const __m128 z12 = _mm_fmadd_ps(_mm_loadu_ps(&twp[80]), z11, _mm_mul_ps(_mm_loadu_ps(&twp[88]), _mm_permute_ps(z11, 0xB1)));
        const __m128 z17 = _mm_fnmadd_ps(z12, _ZW1_c, z4);
        const __m128 z18 = _mm_add_ps(z4, z12);
        const __m128 z19 = _mm_fnmadd_ps(z18, _ZW1_c, z16);
        const __m128 z20 = _mm_add_ps(z16, z18);
        const __m128 z22 = _mm_fmadd_ps(_ZW1_s, _mm_permute_ps(z17, 0xB1), z15);
        const __m128 z23 = _mm_fnmadd_ps(_ZW1_s, _mm_permute_ps(z17, 0xB1), z15);
        const __m128 z14 = _mm_fmadd_ps(_mm_loadu_ps(&twp[96]), z13, _mm_mul_ps(_mm_loadu_ps(&twp[104]), _mm_permute_ps(z13, 0xB1)));
        const __m128 z26 = _mm_fnmadd_ps(z14, _ZW1_c, z6);
        const __m128 z27 = _mm_add_ps(z6, z14);
        const __m128 z31 = _mm_fmadd_ps(_ZW1_s, _mm_permute_ps(z26, 0xB1), z24);
        const __m128 z32 = _mm_fnmadd_ps(_ZW1_s, _mm_permute_ps(z26, 0xB1), z24);
        const __m128 z28 = _mm_fnmadd_ps(z27, _ZW1_c, z25);
        const __m128 z42 = _mm_xor_ps(_mm_permute_ps(z31, 0xB1), _M_IM_n);
        const __m128 z29 = _mm_add_ps(z25, z27);
        const __m128 z33 = _mm_fnmadd_ps(z29, _ZW1_c, z20);
        const __m128 z34 = _mm_add_ps(z20, z29);
        const __m128 z40 = _mm_fmadd_ps(_ZW1_s, _mm_permute_ps(z28, 0xB1), z19);
        const __m128 z41 = _mm_fnmadd_ps(_ZW1_s, _mm_permute_ps(z28, 0xB1), z19);
        const __m128 z36 = _mm_fnmadd_ps(_ZW1_s, _mm_permute_ps(z32, 0xB1), z32);
        const __m128 z37 = _mm_fnmadd_ps(_mm_set1_ps(0.707106769f), z36, z23);
        const __m128 z38 = _mm_fmadd_ps(_mm_set1_ps(0.707106769f), z36, z23);
        const __m128 z43 = _mm_fnmadd_ps(z31, _ZW1_c, z42);
        const __m128 z44 = _mm_fnmadd_ps(_mm_set1_ps(0.707106769f), z43, z22);
        const __m128 z45 = _mm_fmadd_ps(_mm_set1_ps(0.707106769f), z43, z22);
        _mm_storeu_ps(&zout[2*((size_t)0*OLs + k)], z34);
        _mm_storeu_ps(&zout[2*((size_t)1*OLs + k)], z38);
        _mm_storeu_ps(&zout[2*((size_t)2*OLs + k)], z41);
        _mm_storeu_ps(&zout[2*((size_t)3*OLs + k)], z45);
        _mm_storeu_ps(&zout[2*((size_t)4*OLs + k)], z33);
        _mm_storeu_ps(&zout[2*((size_t)5*OLs + k)], z37);
        _mm_storeu_ps(&zout[2*((size_t)6*OLs + k)], z40);
        _mm_storeu_ps(&zout[2*((size_t)7*OLs + k)], z44);
        k += 2;
    }
    if (k < count) {  /* FP32 tail: one 64-bit pass, the last complex */
        const float *twp = tw_re + (k / 4) * (size_t)112 + 2 * (k % 4);
        const __m128 z0 = _mm_castsi128_ps(_mm_loadu_si64(&zin[2*((size_t)0*Ls + k)]));
        const __m128 z1 = _mm_castsi128_ps(_mm_loadu_si64(&zin[2*((size_t)1*Ls + k)]));
        const __m128 z3 = _mm_castsi128_ps(_mm_loadu_si64(&zin[2*((size_t)2*Ls + k)]));
        const __m128 z5 = _mm_castsi128_ps(_mm_loadu_si64(&zin[2*((size_t)3*Ls + k)]));
        const __m128 z7 = _mm_castsi128_ps(_mm_loadu_si64(&zin[2*((size_t)4*Ls + k)]));
        const __m128 z9 = _mm_castsi128_ps(_mm_loadu_si64(&zin[2*((size_t)5*Ls + k)]));
        const __m128 z11 = _mm_castsi128_ps(_mm_loadu_si64(&zin[2*((size_t)6*Ls + k)]));
        const __m128 z13 = _mm_castsi128_ps(_mm_loadu_si64(&zin[2*((size_t)7*Ls + k)]));
        const __m128 z2 = _mm_fmadd_ps(_mm_castsi128_ps(_mm_loadu_si64(&twp[0])), z1, _mm_mul_ps(_mm_castsi128_ps(_mm_loadu_si64(&twp[8])), _mm_permute_ps(z1, 0xB1)));
        const __m128 z4 = _mm_fmadd_ps(_mm_castsi128_ps(_mm_loadu_si64(&twp[16])), z3, _mm_mul_ps(_mm_castsi128_ps(_mm_loadu_si64(&twp[24])), _mm_permute_ps(z3, 0xB1)));
        const __m128 z6 = _mm_fmadd_ps(_mm_castsi128_ps(_mm_loadu_si64(&twp[32])), z5, _mm_mul_ps(_mm_castsi128_ps(_mm_loadu_si64(&twp[40])), _mm_permute_ps(z5, 0xB1)));
        const __m128 z8 = _mm_fmadd_ps(_mm_castsi128_ps(_mm_loadu_si64(&twp[48])), z7, _mm_mul_ps(_mm_castsi128_ps(_mm_loadu_si64(&twp[56])), _mm_permute_ps(z7, 0xB1)));
        const __m128 z15 = _mm_fnmadd_ps(z8, _ZW2_c, z0);
        const __m128 z16 = _mm_add_ps(z0, z8);
        const __m128 z10 = _mm_fmadd_ps(_mm_castsi128_ps(_mm_loadu_si64(&twp[64])), z9, _mm_mul_ps(_mm_castsi128_ps(_mm_loadu_si64(&twp[72])), _mm_permute_ps(z9, 0xB1)));
        const __m128 z24 = _mm_fnmadd_ps(z10, _ZW2_c, z2);
        const __m128 z25 = _mm_add_ps(z2, z10);
        const __m128 z12 = _mm_fmadd_ps(_mm_castsi128_ps(_mm_loadu_si64(&twp[80])), z11, _mm_mul_ps(_mm_castsi128_ps(_mm_loadu_si64(&twp[88])), _mm_permute_ps(z11, 0xB1)));
        const __m128 z17 = _mm_fnmadd_ps(z12, _ZW2_c, z4);
        const __m128 z18 = _mm_add_ps(z4, z12);
        const __m128 z19 = _mm_fnmadd_ps(z18, _ZW2_c, z16);
        const __m128 z20 = _mm_add_ps(z16, z18);
        const __m128 z22 = _mm_fmadd_ps(_ZW2_s, _mm_permute_ps(z17, 0xB1), z15);
        const __m128 z23 = _mm_fnmadd_ps(_ZW2_s, _mm_permute_ps(z17, 0xB1), z15);
        const __m128 z14 = _mm_fmadd_ps(_mm_castsi128_ps(_mm_loadu_si64(&twp[96])), z13, _mm_mul_ps(_mm_castsi128_ps(_mm_loadu_si64(&twp[104])), _mm_permute_ps(z13, 0xB1)));
        const __m128 z26 = _mm_fnmadd_ps(z14, _ZW2_c, z6);
        const __m128 z27 = _mm_add_ps(z6, z14);
        const __m128 z31 = _mm_fmadd_ps(_ZW2_s, _mm_permute_ps(z26, 0xB1), z24);
        const __m128 z32 = _mm_fnmadd_ps(_ZW2_s, _mm_permute_ps(z26, 0xB1), z24);
        const __m128 z28 = _mm_fnmadd_ps(z27, _ZW2_c, z25);
        const __m128 z42 = _mm_xor_ps(_mm_permute_ps(z31, 0xB1), _M_IM_n);
        const __m128 z29 = _mm_add_ps(z25, z27);
        const __m128 z33 = _mm_fnmadd_ps(z29, _ZW2_c, z20);
        const __m128 z34 = _mm_add_ps(z20, z29);
        const __m128 z40 = _mm_fmadd_ps(_ZW2_s, _mm_permute_ps(z28, 0xB1), z19);
        const __m128 z41 = _mm_fnmadd_ps(_ZW2_s, _mm_permute_ps(z28, 0xB1), z19);
        const __m128 z36 = _mm_fnmadd_ps(_ZW2_s, _mm_permute_ps(z32, 0xB1), z32);
        const __m128 z37 = _mm_fnmadd_ps(_mm_set1_ps(0.707106769f), z36, z23);
        const __m128 z38 = _mm_fmadd_ps(_mm_set1_ps(0.707106769f), z36, z23);
        const __m128 z43 = _mm_fnmadd_ps(z31, _ZW2_c, z42);
        const __m128 z44 = _mm_fnmadd_ps(_mm_set1_ps(0.707106769f), z43, z22);
        const __m128 z45 = _mm_fmadd_ps(_mm_set1_ps(0.707106769f), z43, z22);
        _mm_storel_pi((__m64 *)&zout[2*((size_t)0*OLs + k)], z34);
        _mm_storel_pi((__m64 *)&zout[2*((size_t)1*OLs + k)], z38);
        _mm_storel_pi((__m64 *)&zout[2*((size_t)2*OLs + k)], z41);
        _mm_storel_pi((__m64 *)&zout[2*((size_t)3*OLs + k)], z45);
        _mm_storel_pi((__m64 *)&zout[2*((size_t)4*OLs + k)], z33);
        _mm_storel_pi((__m64 *)&zout[2*((size_t)5*OLs + k)], z37);
        _mm_storel_pi((__m64 *)&zout[2*((size_t)6*OLs + k)], z40);
        _mm_storel_pi((__m64 *)&zout[2*((size_t)7*OLs + k)], z44);
    }
}
