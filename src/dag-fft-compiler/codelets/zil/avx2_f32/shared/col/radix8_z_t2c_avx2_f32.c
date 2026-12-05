/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix8_z_t2c_fwd_avx2_f32 - one forward stage of radix 8, in place, with one twiddle for each
 * leg and group.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   One call is one stage, in place, over OGs groups that stand Gs apart. For group d the 8 legs
 *   start at zin + 2*(l*Ls + d*Gs), l = 0..7, and `count` is the number of adjacent columns of a
 *   group. The forward DFT of the legs is taken, and then output p, for p = 1..7, is multiplied
 *   by its twiddle. Output p goes to the place of leg p. A column chain of a 2D plan passes the
 *   digits of its stage as the groups, with Gs the distance between two rows; the flat chain
 *   passes its blocks.
 *   tw_re holds, for each group d and each leg 1..7, one record [c, s] of two floats: the twiddle
 *   c + i s, which the kernel broadcasts to all the columns. The caller builds the table. tw_im
 *   is not used.
 *   Any count of at least 1, for each group. The main loop takes 4 columns for each iteration;
 *   what it leaves: two columns in one 128-bit pass, and then one in a 64-bit pass.
 *
 * Figures, one iteration of the main loop: 4 columns
 *   register width         256 bits (ymm): 8 floats in a register, 16 registers
 *   arithmetic             41: 15 add/sub, 7 mul, 18 fused multiply-add, 1 sign flip
 *   shuffles               15
 *   loads / stores         8 / 8, and 14 broadcasts of a scalar
 *   values alive at once   10 at most, in the order written
 *   stack, GCC 16.2 -O3    1 store, 0 reads (whole function, widest registers)
 *
 * Made by
 *   gen_radix.exe 8 --cil-t2c --isa avx2_f32 --uarch raptor_lake_avx2 --emit-c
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
void radix8_z_t2c_fwd_avx2_f32(
    const float *            zin,
    const float *            zin_unused,
    float       *            zout,
    float       *            zout_unused,
    const float * tw_re, const float * tw_im,
    size_t Ls, size_t Gs, size_t OLs, size_t OGs, size_t count)
{
    (void)zin_unused; (void)zout_unused; (void)tw_im;
    const float *twp = tw_re;
    for (size_t d = 0; d < OGs; d++) {
    size_t k = 0;
    for (; k + 4 <= count; k += 4) {
        const __m256 z0 = _mm256_loadu_ps(&zin[2*((size_t)0*Ls + k)]);
        const __m256 z1 = _mm256_loadu_ps(&zin[2*((size_t)1*Ls + k)]);
        const __m256 z2 = _mm256_loadu_ps(&zin[2*((size_t)2*Ls + k)]);
        const __m256 z3 = _mm256_loadu_ps(&zin[2*((size_t)3*Ls + k)]);
        const __m256 z4 = _mm256_loadu_ps(&zin[2*((size_t)4*Ls + k)]);
        const __m256 z5 = _mm256_loadu_ps(&zin[2*((size_t)5*Ls + k)]);
        const __m256 z6 = _mm256_loadu_ps(&zin[2*((size_t)6*Ls + k)]);
        const __m256 z7 = _mm256_loadu_ps(&zin[2*((size_t)7*Ls + k)]);
        const __m256 z8 = _mm256_sub_ps(z0, z4);
        const __m256 z9 = _mm256_add_ps(z0, z4);
        const __m256 z17 = _mm256_sub_ps(z1, z5);
        const __m256 z18 = _mm256_add_ps(z1, z5);
        const __m256 z10 = _mm256_sub_ps(z2, z6);
        const __m256 z11 = _mm256_add_ps(z2, z6);
        const __m256 z12 = _mm256_sub_ps(z9, z11);
        const __m256 z13 = _mm256_add_ps(z9, z11);
        const __m256 z15 = _mm256_fmadd_ps(_ZW0_s, _mm256_permute_ps(z10, 0xB1), z8);
        const __m256 z16 = _mm256_fnmadd_ps(_ZW0_s, _mm256_permute_ps(z10, 0xB1), z8);
        const __m256 z19 = _mm256_sub_ps(z3, z7);
        const __m256 z20 = _mm256_add_ps(z3, z7);
        const __m256 z24 = _mm256_fmadd_ps(_ZW0_s, _mm256_permute_ps(z19, 0xB1), z17);
        const __m256 z25 = _mm256_fnmadd_ps(_ZW0_s, _mm256_permute_ps(z19, 0xB1), z17);
        const __m256 z21 = _mm256_sub_ps(z18, z20);
        const __m256 z35 = _mm256_xor_ps(_mm256_permute_ps(z24, 0xB1), _M_IM);
        const __m256 z22 = _mm256_add_ps(z18, z20);
        const __m256 z27 = _mm256_add_ps(z13, z22);
        const __m256 z29 = _mm256_fnmadd_ps(_ZW0_s, _mm256_permute_ps(z25, 0xB1), z25);
        const __m256 z36 = _mm256_sub_ps(z35, z24);
        const __m256 z26 = _mm256_sub_ps(z13, z22);
        const __m256 z42 = _mm256_fmaddsub_ps(z26, _mm256_set1_ps(twp[6]), _mm256_mul_ps(_mm256_set1_ps(twp[7]), _mm256_permute_ps(z26, 0xB1)));
        const __m256 z30 = _mm256_fnmadd_ps(_mm256_set1_ps(0.707106769f), z29, z16);
        const __m256 z43 = _mm256_fmaddsub_ps(z30, _mm256_set1_ps(twp[8]), _mm256_mul_ps(_mm256_set1_ps(twp[9]), _mm256_permute_ps(z30, 0xB1)));
        const __m256 z31 = _mm256_fmadd_ps(_mm256_set1_ps(0.707106769f), z29, z16);
        const __m256 z39 = _mm256_fmaddsub_ps(z31, _mm256_set1_ps(twp[0]), _mm256_mul_ps(_mm256_set1_ps(twp[1]), _mm256_permute_ps(z31, 0xB1)));
        const __m256 z33 = _mm256_fmadd_ps(_ZW0_s, _mm256_permute_ps(z21, 0xB1), z12);
        const __m256 z44 = _mm256_fmaddsub_ps(z33, _mm256_set1_ps(twp[10]), _mm256_mul_ps(_mm256_set1_ps(twp[11]), _mm256_permute_ps(z33, 0xB1)));
        const __m256 z34 = _mm256_fnmadd_ps(_ZW0_s, _mm256_permute_ps(z21, 0xB1), z12);
        const __m256 z40 = _mm256_fmaddsub_ps(z34, _mm256_set1_ps(twp[2]), _mm256_mul_ps(_mm256_set1_ps(twp[3]), _mm256_permute_ps(z34, 0xB1)));
        const __m256 z37 = _mm256_fnmadd_ps(_mm256_set1_ps(0.707106769f), z36, z15);
        const __m256 z45 = _mm256_fmaddsub_ps(z37, _mm256_set1_ps(twp[12]), _mm256_mul_ps(_mm256_set1_ps(twp[13]), _mm256_permute_ps(z37, 0xB1)));
        const __m256 z38 = _mm256_fmadd_ps(_mm256_set1_ps(0.707106769f), z36, z15);
        const __m256 z41 = _mm256_fmaddsub_ps(z38, _mm256_set1_ps(twp[4]), _mm256_mul_ps(_mm256_set1_ps(twp[5]), _mm256_permute_ps(z38, 0xB1)));
        _mm256_storeu_ps(&zout[2*((size_t)0*OLs + k)], z27);
        _mm256_storeu_ps(&zout[2*((size_t)1*OLs + k)], z39);
        _mm256_storeu_ps(&zout[2*((size_t)2*OLs + k)], z40);
        _mm256_storeu_ps(&zout[2*((size_t)3*OLs + k)], z41);
        _mm256_storeu_ps(&zout[2*((size_t)4*OLs + k)], z42);
        _mm256_storeu_ps(&zout[2*((size_t)5*OLs + k)], z43);
        _mm256_storeu_ps(&zout[2*((size_t)6*OLs + k)], z44);
        _mm256_storeu_ps(&zout[2*((size_t)7*OLs + k)], z45);
    }
    if (k + 2 <= count) {  /* FP32 tail: one 128-bit pass, 2 complex */
        const __m128 z0 = _mm_loadu_ps(&zin[2*((size_t)0*Ls + k)]);
        const __m128 z1 = _mm_loadu_ps(&zin[2*((size_t)1*Ls + k)]);
        const __m128 z2 = _mm_loadu_ps(&zin[2*((size_t)2*Ls + k)]);
        const __m128 z3 = _mm_loadu_ps(&zin[2*((size_t)3*Ls + k)]);
        const __m128 z4 = _mm_loadu_ps(&zin[2*((size_t)4*Ls + k)]);
        const __m128 z5 = _mm_loadu_ps(&zin[2*((size_t)5*Ls + k)]);
        const __m128 z6 = _mm_loadu_ps(&zin[2*((size_t)6*Ls + k)]);
        const __m128 z7 = _mm_loadu_ps(&zin[2*((size_t)7*Ls + k)]);
        const __m128 z8 = _mm_sub_ps(z0, z4);
        const __m128 z9 = _mm_add_ps(z0, z4);
        const __m128 z17 = _mm_sub_ps(z1, z5);
        const __m128 z18 = _mm_add_ps(z1, z5);
        const __m128 z10 = _mm_sub_ps(z2, z6);
        const __m128 z11 = _mm_add_ps(z2, z6);
        const __m128 z12 = _mm_sub_ps(z9, z11);
        const __m128 z13 = _mm_add_ps(z9, z11);
        const __m128 z15 = _mm_fmadd_ps(_ZW1_s, _mm_permute_ps(z10, 0xB1), z8);
        const __m128 z16 = _mm_fnmadd_ps(_ZW1_s, _mm_permute_ps(z10, 0xB1), z8);
        const __m128 z19 = _mm_sub_ps(z3, z7);
        const __m128 z20 = _mm_add_ps(z3, z7);
        const __m128 z24 = _mm_fmadd_ps(_ZW1_s, _mm_permute_ps(z19, 0xB1), z17);
        const __m128 z25 = _mm_fnmadd_ps(_ZW1_s, _mm_permute_ps(z19, 0xB1), z17);
        const __m128 z21 = _mm_sub_ps(z18, z20);
        const __m128 z35 = _mm_xor_ps(_mm_permute_ps(z24, 0xB1), _M_IM_n);
        const __m128 z22 = _mm_add_ps(z18, z20);
        const __m128 z27 = _mm_add_ps(z13, z22);
        const __m128 z29 = _mm_fnmadd_ps(_ZW1_s, _mm_permute_ps(z25, 0xB1), z25);
        const __m128 z36 = _mm_sub_ps(z35, z24);
        const __m128 z26 = _mm_sub_ps(z13, z22);
        const __m128 z42 = _mm_fmaddsub_ps(z26, _mm_set1_ps(twp[6]), _mm_mul_ps(_mm_set1_ps(twp[7]), _mm_permute_ps(z26, 0xB1)));
        const __m128 z30 = _mm_fnmadd_ps(_mm_set1_ps(0.707106769f), z29, z16);
        const __m128 z43 = _mm_fmaddsub_ps(z30, _mm_set1_ps(twp[8]), _mm_mul_ps(_mm_set1_ps(twp[9]), _mm_permute_ps(z30, 0xB1)));
        const __m128 z31 = _mm_fmadd_ps(_mm_set1_ps(0.707106769f), z29, z16);
        const __m128 z39 = _mm_fmaddsub_ps(z31, _mm_set1_ps(twp[0]), _mm_mul_ps(_mm_set1_ps(twp[1]), _mm_permute_ps(z31, 0xB1)));
        const __m128 z33 = _mm_fmadd_ps(_ZW1_s, _mm_permute_ps(z21, 0xB1), z12);
        const __m128 z44 = _mm_fmaddsub_ps(z33, _mm_set1_ps(twp[10]), _mm_mul_ps(_mm_set1_ps(twp[11]), _mm_permute_ps(z33, 0xB1)));
        const __m128 z34 = _mm_fnmadd_ps(_ZW1_s, _mm_permute_ps(z21, 0xB1), z12);
        const __m128 z40 = _mm_fmaddsub_ps(z34, _mm_set1_ps(twp[2]), _mm_mul_ps(_mm_set1_ps(twp[3]), _mm_permute_ps(z34, 0xB1)));
        const __m128 z37 = _mm_fnmadd_ps(_mm_set1_ps(0.707106769f), z36, z15);
        const __m128 z45 = _mm_fmaddsub_ps(z37, _mm_set1_ps(twp[12]), _mm_mul_ps(_mm_set1_ps(twp[13]), _mm_permute_ps(z37, 0xB1)));
        const __m128 z38 = _mm_fmadd_ps(_mm_set1_ps(0.707106769f), z36, z15);
        const __m128 z41 = _mm_fmaddsub_ps(z38, _mm_set1_ps(twp[4]), _mm_mul_ps(_mm_set1_ps(twp[5]), _mm_permute_ps(z38, 0xB1)));
        _mm_storeu_ps(&zout[2*((size_t)0*OLs + k)], z27);
        _mm_storeu_ps(&zout[2*((size_t)1*OLs + k)], z39);
        _mm_storeu_ps(&zout[2*((size_t)2*OLs + k)], z40);
        _mm_storeu_ps(&zout[2*((size_t)3*OLs + k)], z41);
        _mm_storeu_ps(&zout[2*((size_t)4*OLs + k)], z42);
        _mm_storeu_ps(&zout[2*((size_t)5*OLs + k)], z43);
        _mm_storeu_ps(&zout[2*((size_t)6*OLs + k)], z44);
        _mm_storeu_ps(&zout[2*((size_t)7*OLs + k)], z45);
        k += 2;
    }
    if (k < count) {  /* FP32 tail: one 64-bit pass, the last complex */
        const __m128 z0 = _mm_castsi128_ps(_mm_loadu_si64(&zin[2*((size_t)0*Ls + k)]));
        const __m128 z1 = _mm_castsi128_ps(_mm_loadu_si64(&zin[2*((size_t)1*Ls + k)]));
        const __m128 z2 = _mm_castsi128_ps(_mm_loadu_si64(&zin[2*((size_t)2*Ls + k)]));
        const __m128 z3 = _mm_castsi128_ps(_mm_loadu_si64(&zin[2*((size_t)3*Ls + k)]));
        const __m128 z4 = _mm_castsi128_ps(_mm_loadu_si64(&zin[2*((size_t)4*Ls + k)]));
        const __m128 z5 = _mm_castsi128_ps(_mm_loadu_si64(&zin[2*((size_t)5*Ls + k)]));
        const __m128 z6 = _mm_castsi128_ps(_mm_loadu_si64(&zin[2*((size_t)6*Ls + k)]));
        const __m128 z7 = _mm_castsi128_ps(_mm_loadu_si64(&zin[2*((size_t)7*Ls + k)]));
        const __m128 z8 = _mm_sub_ps(z0, z4);
        const __m128 z9 = _mm_add_ps(z0, z4);
        const __m128 z17 = _mm_sub_ps(z1, z5);
        const __m128 z18 = _mm_add_ps(z1, z5);
        const __m128 z10 = _mm_sub_ps(z2, z6);
        const __m128 z11 = _mm_add_ps(z2, z6);
        const __m128 z12 = _mm_sub_ps(z9, z11);
        const __m128 z13 = _mm_add_ps(z9, z11);
        const __m128 z15 = _mm_fmadd_ps(_ZW2_s, _mm_permute_ps(z10, 0xB1), z8);
        const __m128 z16 = _mm_fnmadd_ps(_ZW2_s, _mm_permute_ps(z10, 0xB1), z8);
        const __m128 z19 = _mm_sub_ps(z3, z7);
        const __m128 z20 = _mm_add_ps(z3, z7);
        const __m128 z24 = _mm_fmadd_ps(_ZW2_s, _mm_permute_ps(z19, 0xB1), z17);
        const __m128 z25 = _mm_fnmadd_ps(_ZW2_s, _mm_permute_ps(z19, 0xB1), z17);
        const __m128 z21 = _mm_sub_ps(z18, z20);
        const __m128 z35 = _mm_xor_ps(_mm_permute_ps(z24, 0xB1), _M_IM_n);
        const __m128 z22 = _mm_add_ps(z18, z20);
        const __m128 z27 = _mm_add_ps(z13, z22);
        const __m128 z29 = _mm_fnmadd_ps(_ZW2_s, _mm_permute_ps(z25, 0xB1), z25);
        const __m128 z36 = _mm_sub_ps(z35, z24);
        const __m128 z26 = _mm_sub_ps(z13, z22);
        const __m128 z42 = _mm_fmaddsub_ps(z26, _mm_set1_ps(twp[6]), _mm_mul_ps(_mm_set1_ps(twp[7]), _mm_permute_ps(z26, 0xB1)));
        const __m128 z30 = _mm_fnmadd_ps(_mm_set1_ps(0.707106769f), z29, z16);
        const __m128 z43 = _mm_fmaddsub_ps(z30, _mm_set1_ps(twp[8]), _mm_mul_ps(_mm_set1_ps(twp[9]), _mm_permute_ps(z30, 0xB1)));
        const __m128 z31 = _mm_fmadd_ps(_mm_set1_ps(0.707106769f), z29, z16);
        const __m128 z39 = _mm_fmaddsub_ps(z31, _mm_set1_ps(twp[0]), _mm_mul_ps(_mm_set1_ps(twp[1]), _mm_permute_ps(z31, 0xB1)));
        const __m128 z33 = _mm_fmadd_ps(_ZW2_s, _mm_permute_ps(z21, 0xB1), z12);
        const __m128 z44 = _mm_fmaddsub_ps(z33, _mm_set1_ps(twp[10]), _mm_mul_ps(_mm_set1_ps(twp[11]), _mm_permute_ps(z33, 0xB1)));
        const __m128 z34 = _mm_fnmadd_ps(_ZW2_s, _mm_permute_ps(z21, 0xB1), z12);
        const __m128 z40 = _mm_fmaddsub_ps(z34, _mm_set1_ps(twp[2]), _mm_mul_ps(_mm_set1_ps(twp[3]), _mm_permute_ps(z34, 0xB1)));
        const __m128 z37 = _mm_fnmadd_ps(_mm_set1_ps(0.707106769f), z36, z15);
        const __m128 z45 = _mm_fmaddsub_ps(z37, _mm_set1_ps(twp[12]), _mm_mul_ps(_mm_set1_ps(twp[13]), _mm_permute_ps(z37, 0xB1)));
        const __m128 z38 = _mm_fmadd_ps(_mm_set1_ps(0.707106769f), z36, z15);
        const __m128 z41 = _mm_fmaddsub_ps(z38, _mm_set1_ps(twp[4]), _mm_mul_ps(_mm_set1_ps(twp[5]), _mm_permute_ps(z38, 0xB1)));
        _mm_storel_pi((__m64 *)&zout[2*((size_t)0*OLs + k)], z27);
        _mm_storel_pi((__m64 *)&zout[2*((size_t)1*OLs + k)], z39);
        _mm_storel_pi((__m64 *)&zout[2*((size_t)2*OLs + k)], z40);
        _mm_storel_pi((__m64 *)&zout[2*((size_t)3*OLs + k)], z41);
        _mm_storel_pi((__m64 *)&zout[2*((size_t)4*OLs + k)], z42);
        _mm_storel_pi((__m64 *)&zout[2*((size_t)5*OLs + k)], z43);
        _mm_storel_pi((__m64 *)&zout[2*((size_t)6*OLs + k)], z44);
        _mm_storel_pi((__m64 *)&zout[2*((size_t)7*OLs + k)], z45);
    }
    twp += 14;
    zin += 2 * Gs;
    zout += 2 * Gs;
    }
}
