/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix32_z_rowb44_bwd_avx2 - a 32-point backward DFT of each row of a batch.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   Each of `count` rows is one whole transform of 32 adjacent points: row k starts at zin +
 *   2*k*Gs. Its output goes to the row that starts at zout + 2*k*OGs. Natural order in and out.
 *   No twiddle table: tw_re and tw_im are not used, and neither are Ls and OLs. zout may be zin.
 *   The backward DFT is not normalized.
 *   A lane is a point of the row: the row is 16 adjacent vectors, and nothing is gathered. Stage
 *   1 is the transform of 16 points across those vectors, all lanes alike, taken as 4 transforms
 *   of 4 points whose results wait in the array S[] on the stack. Then one transpose of 2 x 2
 *   complex values for each block of 2 registers puts the outputs of stage 1 in the lanes. The
 *   twiddles between the stages vary with the lane, and are constants of the file. Stage 2 is the
 *   transform of 2 points across each block.
 *   The loop takes one row for each iteration, so any count is legal.
 *
 * Figures, one iteration of the loop: one row
 *   register width         256 bits (ymm): 4 doubles in a register, 16 registers
 *   arithmetic             112: 62 add/sub, 16 mul, 34 fused multiply-add, 0 sign flips
 *   shuffles               66
 *   loads / stores         32 / 48
 *   values alive at once   6 at most, in the order written
 *   stack, GCC 16.2 -O3    4 stores, 4 reads (whole function, widest registers, S[] included)
 *
 * Made by
 *   gen_radix.exe 32 --cil-row --cil-split 4.4 --cil-bwd --isa avx2 --uarch raptor_lake_avx2 --emit-c
 */
#include <immintrin.h>
#include <stddef.h>

static const __m256d _M_RE = { -0.0, 0.0, -0.0, 0.0 };  /* negate re lanes: x*(+i) */
static const __m256d _ZW0_c = { 1, 1, 1, 1 };
static const __m256d _ZW0_s = { -1, 1, -1, 1 };
static const __m256d _ZW1_c = { 1, 1, 0.70710678118654757, 0.70710678118654757 };
static const __m256d _ZW1_s = { -0, 0, -0.70710678118654746, 0.70710678118654746 };
static const __m256d _ZW10_c = { -0.38268343236508973, -0.38268343236508973, -0.92387953251128674, -0.92387953251128674 };
static const __m256d _ZW10_s = { -0.92387953251128674, 0.92387953251128674, -0.38268343236508989, 0.38268343236508989 };
static const __m256d _ZW11_c = { -0.92387953251128685, -0.92387953251128685, -0.92387953251128685, -0.92387953251128685 };
static const __m256d _ZW11_s = { 0.38268343236508967, -0.38268343236508967, 0.38268343236508967, -0.38268343236508967 };
static const __m256d _ZW12_c = { 0.83146961230254524, 0.83146961230254524, 0.19509032201612833, 0.19509032201612833 };
static const __m256d _ZW12_s = { -0.55557023301960218, 0.55557023301960218, -0.98078528040323043, 0.98078528040323043 };
static const __m256d _ZW13_c = { -0.55557023301960196, -0.55557023301960196, -0.98078528040323043, -0.98078528040323043 };
static const __m256d _ZW13_s = { -0.83146961230254546, 0.83146961230254546, -0.19509032201612861, 0.19509032201612861 };
static const __m256d _ZW2_c = { 6.123233995736766e-17, 6.123233995736766e-17, -0.70710678118654746, -0.70710678118654746 };
static const __m256d _ZW2_s = { -1, 1, -0.70710678118654757, 0.70710678118654757 };
static const __m256d _ZW3_c = { 0.92387953251128674, 0.92387953251128674, 0.92387953251128674, 0.92387953251128674 };
static const __m256d _ZW3_s = { -0.38268343236508978, 0.38268343236508978, -0.38268343236508978, 0.38268343236508978 };
static const __m256d _ZW4_c = { 0.70710678118654757, 0.70710678118654757, 0.70710678118654757, 0.70710678118654757 };
static const __m256d _ZW4_s = { -0.70710678118654746, 0.70710678118654746, -0.70710678118654746, 0.70710678118654746 };
static const __m256d _ZW5_c = { 0.38268343236508984, 0.38268343236508984, 0.38268343236508984, 0.38268343236508984 };
static const __m256d _ZW5_s = { -0.92387953251128674, 0.92387953251128674, -0.92387953251128674, 0.92387953251128674 };
static const __m256d _ZW6_c = { 0.98078528040323043, 0.98078528040323043, 0.55557023301960229, 0.55557023301960229 };
static const __m256d _ZW6_s = { -0.19509032201612825, 0.19509032201612825, -0.83146961230254524, 0.83146961230254524 };
static const __m256d _ZW7_c = { -0.19509032201612819, -0.19509032201612819, -0.83146961230254535, -0.83146961230254535 };
static const __m256d _ZW7_s = { -0.98078528040323043, 0.98078528040323043, -0.55557023301960218, 0.55557023301960218 };
static const __m256d _ZW8_c = { -0.70710678118654746, -0.70710678118654746, -0.70710678118654746, -0.70710678118654746 };
static const __m256d _ZW8_s = { -0.70710678118654757, 0.70710678118654757, -0.70710678118654757, 0.70710678118654757 };
static const __m256d _ZW9_c = { 0.92387953251128674, 0.92387953251128674, 0.38268343236508984, 0.38268343236508984 };
static const __m256d _ZW9_s = { -0.38268343236508978, 0.38268343236508978, -0.92387953251128674, 0.92387953251128674 };

__attribute__((target("avx2,fma")))
void radix32_z_rowb44_bwd_avx2(
    const double *            zin,
    const double *            zin_unused,
    double       *            zout,
    double       *            zout_unused,
    const double * tw_re, const double * tw_im,
    size_t Ls, size_t Gs, size_t OLs, size_t OGs, size_t count)
{
    (void)zin_unused; (void)zout_unused; (void)tw_re; (void)tw_im; (void)Ls; (void)OLs;
    double S[64];  /* stage 1's parked sub-DFTs: function-scope, L1-hot across rows */
    size_t k = 0;
    for (; k < count; ++k) {
        { /* PASS 1a.0: vectors {a*4+0} -> S[0..3] */
        const __m256d z0 = _mm256_loadu_pd(&zin[2*((size_t)k*Gs + 0)]);
        const __m256d z1 = _mm256_loadu_pd(&zin[2*((size_t)k*Gs + 8)]);
        const __m256d z2 = _mm256_loadu_pd(&zin[2*((size_t)k*Gs + 16)]);
        const __m256d z3 = _mm256_loadu_pd(&zin[2*((size_t)k*Gs + 24)]);
        const __m256d z4 = _mm256_sub_pd(z0, z2);
        const __m256d z5 = _mm256_add_pd(z0, z2);
        const __m256d z6 = _mm256_sub_pd(z1, z3);
        const __m256d z7 = _mm256_add_pd(z1, z3);
        const __m256d z8 = _mm256_sub_pd(z5, z7);
        const __m256d z9 = _mm256_add_pd(z5, z7);
        const __m256d z11 = _mm256_fnmadd_pd(_ZW0_s, _mm256_permute_pd(z6, 0x5), z4);
        const __m256d z12 = _mm256_fmadd_pd(_ZW0_s, _mm256_permute_pd(z6, 0x5), z4);
        _mm256_storeu_pd(&S[0], z9);
        _mm256_storeu_pd(&S[4], z12);
        _mm256_storeu_pd(&S[8], z8);
        _mm256_storeu_pd(&S[12], z11);
        }
        { /* PASS 1a.1: vectors {a*4+1} -> S[4..7] */
        const __m256d z0 = _mm256_loadu_pd(&zin[2*((size_t)k*Gs + 2)]);
        const __m256d z1 = _mm256_loadu_pd(&zin[2*((size_t)k*Gs + 10)]);
        const __m256d z2 = _mm256_loadu_pd(&zin[2*((size_t)k*Gs + 18)]);
        const __m256d z3 = _mm256_loadu_pd(&zin[2*((size_t)k*Gs + 26)]);
        const __m256d z4 = _mm256_sub_pd(z0, z2);
        const __m256d z5 = _mm256_add_pd(z0, z2);
        const __m256d z6 = _mm256_sub_pd(z1, z3);
        const __m256d z7 = _mm256_add_pd(z1, z3);
        const __m256d z8 = _mm256_sub_pd(z5, z7);
        const __m256d z9 = _mm256_add_pd(z5, z7);
        const __m256d z11 = _mm256_fnmadd_pd(_ZW0_s, _mm256_permute_pd(z6, 0x5), z4);
        const __m256d z12 = _mm256_fmadd_pd(_ZW0_s, _mm256_permute_pd(z6, 0x5), z4);
        _mm256_storeu_pd(&S[16], z9);
        _mm256_storeu_pd(&S[20], z12);
        _mm256_storeu_pd(&S[24], z8);
        _mm256_storeu_pd(&S[28], z11);
        }
        { /* PASS 1a.2: vectors {a*4+2} -> S[8..11] */
        const __m256d z0 = _mm256_loadu_pd(&zin[2*((size_t)k*Gs + 4)]);
        const __m256d z1 = _mm256_loadu_pd(&zin[2*((size_t)k*Gs + 12)]);
        const __m256d z2 = _mm256_loadu_pd(&zin[2*((size_t)k*Gs + 20)]);
        const __m256d z3 = _mm256_loadu_pd(&zin[2*((size_t)k*Gs + 28)]);
        const __m256d z4 = _mm256_sub_pd(z0, z2);
        const __m256d z5 = _mm256_add_pd(z0, z2);
        const __m256d z6 = _mm256_sub_pd(z1, z3);
        const __m256d z7 = _mm256_add_pd(z1, z3);
        const __m256d z8 = _mm256_sub_pd(z5, z7);
        const __m256d z9 = _mm256_add_pd(z5, z7);
        const __m256d z11 = _mm256_fnmadd_pd(_ZW0_s, _mm256_permute_pd(z6, 0x5), z4);
        const __m256d z12 = _mm256_fmadd_pd(_ZW0_s, _mm256_permute_pd(z6, 0x5), z4);
        _mm256_storeu_pd(&S[32], z9);
        _mm256_storeu_pd(&S[36], z12);
        _mm256_storeu_pd(&S[40], z8);
        _mm256_storeu_pd(&S[44], z11);
        }
        { /* PASS 1a.3: vectors {a*4+3} -> S[12..15] */
        const __m256d z0 = _mm256_loadu_pd(&zin[2*((size_t)k*Gs + 6)]);
        const __m256d z1 = _mm256_loadu_pd(&zin[2*((size_t)k*Gs + 14)]);
        const __m256d z2 = _mm256_loadu_pd(&zin[2*((size_t)k*Gs + 22)]);
        const __m256d z3 = _mm256_loadu_pd(&zin[2*((size_t)k*Gs + 30)]);
        const __m256d z4 = _mm256_sub_pd(z0, z2);
        const __m256d z5 = _mm256_add_pd(z0, z2);
        const __m256d z6 = _mm256_sub_pd(z1, z3);
        const __m256d z7 = _mm256_add_pd(z1, z3);
        const __m256d z8 = _mm256_sub_pd(z5, z7);
        const __m256d z9 = _mm256_add_pd(z5, z7);
        const __m256d z11 = _mm256_fnmadd_pd(_ZW0_s, _mm256_permute_pd(z6, 0x5), z4);
        const __m256d z12 = _mm256_fmadd_pd(_ZW0_s, _mm256_permute_pd(z6, 0x5), z4);
        _mm256_storeu_pd(&S[48], z9);
        _mm256_storeu_pd(&S[52], z12);
        _mm256_storeu_pd(&S[56], z8);
        _mm256_storeu_pd(&S[60], z11);
        }
        { /* PASS 1b.0 + stage 2: S[i*4+0] -> X[0 + 4*k' + 16*k2], lanes 4 apart */
        const __m256d z0 = _mm256_loadu_pd(&S[0]);
        const __m256d z1 = _mm256_loadu_pd(&S[16]);
        const __m256d z2 = _mm256_loadu_pd(&S[32]);
        const __m256d z3 = _mm256_loadu_pd(&S[48]);
        const __m256d z4 = _mm256_sub_pd(z0, z2);
        const __m256d z5 = _mm256_add_pd(z0, z2);
        const __m256d z6 = _mm256_sub_pd(z1, z3);
        const __m256d z7 = _mm256_add_pd(z1, z3);
        const __m256d z8 = _mm256_sub_pd(z5, z7);
        const __m256d z9 = _mm256_add_pd(z5, z7);
        const __m256d z11 = _mm256_fnmadd_pd(_ZW0_s, _mm256_permute_pd(z6, 0x5), z4);
        const __m256d z12 = _mm256_fmadd_pd(_ZW0_s, _mm256_permute_pd(z6, 0x5), z4);
        const __m256d z14 = _mm256_permute2f128_pd(z9, z12, 0x31);
        const __m256d z19 = _mm256_permute2f128_pd(z8, z11, 0x31);
        const __m256d z13 = _mm256_permute2f128_pd(z9, z12, 0x20);
        const __m256d z15 = _mm256_fmadd_pd(_ZW1_c, z14, _mm256_mul_pd(_ZW1_s, _mm256_permute_pd(z14, 0x5)));
        const __m256d z16 = _mm256_sub_pd(z13, z15);
        const __m256d z17 = _mm256_add_pd(z13, z15);
        const __m256d z18 = _mm256_permute2f128_pd(z8, z11, 0x20);
        const __m256d z20 = _mm256_fmadd_pd(_ZW2_c, z19, _mm256_mul_pd(_ZW2_s, _mm256_permute_pd(z19, 0x5)));
        const __m256d z21 = _mm256_sub_pd(z18, z20);
        const __m256d z22 = _mm256_add_pd(z18, z20);
        _mm_storeu_pd(&zout[2*((size_t)k*OGs + 0)], _mm256_castpd256_pd128(z17));
        _mm_storeu_pd(&zout[2*((size_t)k*OGs + 4)], _mm256_extractf128_pd(z17, 1));
        _mm_storeu_pd(&zout[2*((size_t)k*OGs + 16)], _mm256_castpd256_pd128(z16));
        _mm_storeu_pd(&zout[2*((size_t)k*OGs + 20)], _mm256_extractf128_pd(z16, 1));
        _mm_storeu_pd(&zout[2*((size_t)k*OGs + 8)], _mm256_castpd256_pd128(z22));
        _mm_storeu_pd(&zout[2*((size_t)k*OGs + 12)], _mm256_extractf128_pd(z22, 1));
        _mm_storeu_pd(&zout[2*((size_t)k*OGs + 24)], _mm256_castpd256_pd128(z21));
        _mm_storeu_pd(&zout[2*((size_t)k*OGs + 28)], _mm256_extractf128_pd(z21, 1));
        }
        { /* PASS 1b.1 + stage 2: S[i*4+1] -> X[1 + 4*k' + 16*k2], lanes 4 apart */
        const __m256d z0 = _mm256_loadu_pd(&S[4]);
        const __m256d z1 = _mm256_loadu_pd(&S[20]);
        const __m256d z2 = _mm256_loadu_pd(&S[36]);
        const __m256d z3 = _mm256_loadu_pd(&S[52]);
        const __m256d z4 = _mm256_fmadd_pd(_ZW3_c, z1, _mm256_mul_pd(_ZW3_s, _mm256_permute_pd(z1, 0x5)));
        const __m256d z5 = _mm256_fmadd_pd(_ZW4_c, z2, _mm256_mul_pd(_ZW4_s, _mm256_permute_pd(z2, 0x5)));
        const __m256d z7 = _mm256_sub_pd(z0, z5);
        const __m256d z8 = _mm256_add_pd(z0, z5);
        const __m256d z6 = _mm256_fmadd_pd(_ZW5_c, z3, _mm256_mul_pd(_ZW5_s, _mm256_permute_pd(z3, 0x5)));
        const __m256d z9 = _mm256_sub_pd(z4, z6);
        const __m256d z10 = _mm256_add_pd(z4, z6);
        const __m256d z11 = _mm256_sub_pd(z8, z10);
        const __m256d z12 = _mm256_add_pd(z8, z10);
        const __m256d z14 = _mm256_fnmadd_pd(_ZW0_s, _mm256_permute_pd(z9, 0x5), z7);
        const __m256d z15 = _mm256_fmadd_pd(_ZW0_s, _mm256_permute_pd(z9, 0x5), z7);
        const __m256d z17 = _mm256_permute2f128_pd(z12, z15, 0x31);
        const __m256d z22 = _mm256_permute2f128_pd(z11, z14, 0x31);
        const __m256d z16 = _mm256_permute2f128_pd(z12, z15, 0x20);
        const __m256d z18 = _mm256_fmadd_pd(_ZW6_c, z17, _mm256_mul_pd(_ZW6_s, _mm256_permute_pd(z17, 0x5)));
        const __m256d z19 = _mm256_sub_pd(z16, z18);
        const __m256d z20 = _mm256_add_pd(z16, z18);
        const __m256d z21 = _mm256_permute2f128_pd(z11, z14, 0x20);
        const __m256d z23 = _mm256_fmadd_pd(_ZW7_c, z22, _mm256_mul_pd(_ZW7_s, _mm256_permute_pd(z22, 0x5)));
        const __m256d z24 = _mm256_sub_pd(z21, z23);
        const __m256d z25 = _mm256_add_pd(z21, z23);
        _mm_storeu_pd(&zout[2*((size_t)k*OGs + 1)], _mm256_castpd256_pd128(z20));
        _mm_storeu_pd(&zout[2*((size_t)k*OGs + 5)], _mm256_extractf128_pd(z20, 1));
        _mm_storeu_pd(&zout[2*((size_t)k*OGs + 17)], _mm256_castpd256_pd128(z19));
        _mm_storeu_pd(&zout[2*((size_t)k*OGs + 21)], _mm256_extractf128_pd(z19, 1));
        _mm_storeu_pd(&zout[2*((size_t)k*OGs + 9)], _mm256_castpd256_pd128(z25));
        _mm_storeu_pd(&zout[2*((size_t)k*OGs + 13)], _mm256_extractf128_pd(z25, 1));
        _mm_storeu_pd(&zout[2*((size_t)k*OGs + 25)], _mm256_castpd256_pd128(z24));
        _mm_storeu_pd(&zout[2*((size_t)k*OGs + 29)], _mm256_extractf128_pd(z24, 1));
        }
        { /* PASS 1b.2 + stage 2: S[i*4+2] -> X[2 + 4*k' + 16*k2], lanes 4 apart */
        const __m256d z0 = _mm256_loadu_pd(&S[8]);
        const __m256d z1 = _mm256_loadu_pd(&S[24]);
        const __m256d z2 = _mm256_loadu_pd(&S[40]);
        const __m256d z3 = _mm256_loadu_pd(&S[56]);
        const __m256d z4 = _mm256_fmadd_pd(_ZW4_c, z1, _mm256_mul_pd(_ZW4_s, _mm256_permute_pd(z1, 0x5)));
        const __m256d z7 = _mm256_fnmadd_pd(_ZW0_s, _mm256_permute_pd(z2, 0x5), z0);
        const __m256d z8 = _mm256_fmadd_pd(_ZW0_s, _mm256_permute_pd(z2, 0x5), z0);
        const __m256d z6 = _mm256_fmadd_pd(_ZW8_c, z3, _mm256_mul_pd(_ZW8_s, _mm256_permute_pd(z3, 0x5)));
        const __m256d z9 = _mm256_sub_pd(z4, z6);
        const __m256d z10 = _mm256_add_pd(z4, z6);
        const __m256d z11 = _mm256_sub_pd(z8, z10);
        const __m256d z12 = _mm256_add_pd(z8, z10);
        const __m256d z14 = _mm256_fnmadd_pd(_ZW0_s, _mm256_permute_pd(z9, 0x5), z7);
        const __m256d z15 = _mm256_fmadd_pd(_ZW0_s, _mm256_permute_pd(z9, 0x5), z7);
        const __m256d z17 = _mm256_permute2f128_pd(z12, z15, 0x31);
        const __m256d z22 = _mm256_permute2f128_pd(z11, z14, 0x31);
        const __m256d z16 = _mm256_permute2f128_pd(z12, z15, 0x20);
        const __m256d z18 = _mm256_fmadd_pd(_ZW9_c, z17, _mm256_mul_pd(_ZW9_s, _mm256_permute_pd(z17, 0x5)));
        const __m256d z19 = _mm256_sub_pd(z16, z18);
        const __m256d z20 = _mm256_add_pd(z16, z18);
        const __m256d z21 = _mm256_permute2f128_pd(z11, z14, 0x20);
        const __m256d z23 = _mm256_fmadd_pd(_ZW10_c, z22, _mm256_mul_pd(_ZW10_s, _mm256_permute_pd(z22, 0x5)));
        const __m256d z24 = _mm256_sub_pd(z21, z23);
        const __m256d z25 = _mm256_add_pd(z21, z23);
        _mm_storeu_pd(&zout[2*((size_t)k*OGs + 2)], _mm256_castpd256_pd128(z20));
        _mm_storeu_pd(&zout[2*((size_t)k*OGs + 6)], _mm256_extractf128_pd(z20, 1));
        _mm_storeu_pd(&zout[2*((size_t)k*OGs + 18)], _mm256_castpd256_pd128(z19));
        _mm_storeu_pd(&zout[2*((size_t)k*OGs + 22)], _mm256_extractf128_pd(z19, 1));
        _mm_storeu_pd(&zout[2*((size_t)k*OGs + 10)], _mm256_castpd256_pd128(z25));
        _mm_storeu_pd(&zout[2*((size_t)k*OGs + 14)], _mm256_extractf128_pd(z25, 1));
        _mm_storeu_pd(&zout[2*((size_t)k*OGs + 26)], _mm256_castpd256_pd128(z24));
        _mm_storeu_pd(&zout[2*((size_t)k*OGs + 30)], _mm256_extractf128_pd(z24, 1));
        }
        { /* PASS 1b.3 + stage 2: S[i*4+3] -> X[3 + 4*k' + 16*k2], lanes 4 apart */
        const __m256d z0 = _mm256_loadu_pd(&S[12]);
        const __m256d z1 = _mm256_loadu_pd(&S[28]);
        const __m256d z2 = _mm256_loadu_pd(&S[44]);
        const __m256d z3 = _mm256_loadu_pd(&S[60]);
        const __m256d z4 = _mm256_fmadd_pd(_ZW5_c, z1, _mm256_mul_pd(_ZW5_s, _mm256_permute_pd(z1, 0x5)));
        const __m256d z5 = _mm256_fmadd_pd(_ZW8_c, z2, _mm256_mul_pd(_ZW8_s, _mm256_permute_pd(z2, 0x5)));
        const __m256d z7 = _mm256_sub_pd(z0, z5);
        const __m256d z8 = _mm256_add_pd(z0, z5);
        const __m256d z6 = _mm256_fmadd_pd(_ZW11_c, z3, _mm256_mul_pd(_ZW11_s, _mm256_permute_pd(z3, 0x5)));
        const __m256d z9 = _mm256_sub_pd(z4, z6);
        const __m256d z10 = _mm256_add_pd(z4, z6);
        const __m256d z11 = _mm256_sub_pd(z8, z10);
        const __m256d z12 = _mm256_add_pd(z8, z10);
        const __m256d z14 = _mm256_fnmadd_pd(_ZW0_s, _mm256_permute_pd(z9, 0x5), z7);
        const __m256d z15 = _mm256_fmadd_pd(_ZW0_s, _mm256_permute_pd(z9, 0x5), z7);
        const __m256d z17 = _mm256_permute2f128_pd(z12, z15, 0x31);
        const __m256d z22 = _mm256_permute2f128_pd(z11, z14, 0x31);
        const __m256d z16 = _mm256_permute2f128_pd(z12, z15, 0x20);
        const __m256d z18 = _mm256_fmadd_pd(_ZW12_c, z17, _mm256_mul_pd(_ZW12_s, _mm256_permute_pd(z17, 0x5)));
        const __m256d z19 = _mm256_sub_pd(z16, z18);
        const __m256d z20 = _mm256_add_pd(z16, z18);
        const __m256d z21 = _mm256_permute2f128_pd(z11, z14, 0x20);
        const __m256d z23 = _mm256_fmadd_pd(_ZW13_c, z22, _mm256_mul_pd(_ZW13_s, _mm256_permute_pd(z22, 0x5)));
        const __m256d z24 = _mm256_sub_pd(z21, z23);
        const __m256d z25 = _mm256_add_pd(z21, z23);
        _mm_storeu_pd(&zout[2*((size_t)k*OGs + 3)], _mm256_castpd256_pd128(z20));
        _mm_storeu_pd(&zout[2*((size_t)k*OGs + 7)], _mm256_extractf128_pd(z20, 1));
        _mm_storeu_pd(&zout[2*((size_t)k*OGs + 19)], _mm256_castpd256_pd128(z19));
        _mm_storeu_pd(&zout[2*((size_t)k*OGs + 23)], _mm256_extractf128_pd(z19, 1));
        _mm_storeu_pd(&zout[2*((size_t)k*OGs + 11)], _mm256_castpd256_pd128(z25));
        _mm_storeu_pd(&zout[2*((size_t)k*OGs + 15)], _mm256_extractf128_pd(z25, 1));
        _mm_storeu_pd(&zout[2*((size_t)k*OGs + 27)], _mm256_castpd256_pd128(z24));
        _mm_storeu_pd(&zout[2*((size_t)k*OGs + 31)], _mm256_extractf128_pd(z24, 1));
        }
    }
}
