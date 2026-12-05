/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix64_z_rowb48_bwd_avx2 - a 64-point backward DFT of each row of a batch.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   Each of `count` rows is one whole transform of 64 adjacent points: row k starts at zin +
 *   2*k*Gs. Its output goes to the row that starts at zout + 2*k*OGs. Natural order in and out.
 *   No twiddle table: tw_re and tw_im are not used, and neither are Ls and OLs. zout may be zin.
 *   The backward DFT is not normalized.
 *   A lane is a point of the row: the row is 32 adjacent vectors, and nothing is gathered. Stage
 *   1 is the transform of 32 points across those vectors, all lanes alike, taken as 4 transforms
 *   of 8 points whose results wait in the array S[] on the stack. Then one transpose of 2 x 2
 *   complex values for each block of 2 registers puts the outputs of stage 1 in the lanes. The
 *   twiddles between the stages vary with the lane, and are constants of the file. Stage 2 is the
 *   transform of 2 points across each block.
 *   The loop takes one row for each iteration, so any count is legal.
 *
 * Figures, one iteration of the loop: one row
 *   register width         256 bits (ymm): 4 doubles in a register, 16 registers
 *   arithmetic             276: 138 add/sub, 36 mul, 98 fused multiply-add, 4 sign flips
 *   shuffles               150
 *   loads / stores         64 / 96
 *   values alive at once   10 at most, in the order written
 *   stack, GCC 16.2 -O3    23 stores, 25 reads (whole function, widest registers, S[] included)
 *
 * Made by
 *   gen_radix.exe 64 --cil-row --cil-split 4.8 --cil-bwd --isa avx2 --uarch raptor_lake_avx2 --emit-c
 */
#include <immintrin.h>
#include <stddef.h>

static const __m256d _M_RE = { -0.0, 0.0, -0.0, 0.0 };  /* negate re lanes: x*(+i) */
static const __m256d _ZW0_c = { 1, 1, 1, 1 };
static const __m256d _ZW0_s = { -1, 1, -1, 1 };
static const __m256d _ZW1_c = { 1, 1, 0.70710678118654757, 0.70710678118654757 };
static const __m256d _ZW1_s = { -0, 0, -0.70710678118654746, 0.70710678118654746 };
static const __m256d _ZW10_c = { 0.98078528040323043, 0.98078528040323043, 0.55557023301960229, 0.55557023301960229 };
static const __m256d _ZW10_s = { -0.19509032201612825, 0.19509032201612825, -0.83146961230254524, 0.83146961230254524 };
static const __m256d _ZW11_c = { -0.19509032201612819, -0.19509032201612819, -0.83146961230254535, -0.83146961230254535 };
static const __m256d _ZW11_s = { -0.98078528040323043, 0.98078528040323043, -0.55557023301960218, 0.55557023301960218 };
static const __m256d _ZW12_c = { -0.19509032201612819, -0.19509032201612819, -0.19509032201612819, -0.19509032201612819 };
static const __m256d _ZW12_s = { -0.98078528040323043, 0.98078528040323043, -0.98078528040323043, 0.98078528040323043 };
static const __m256d _ZW13_c = { 0.95694033573220882, 0.95694033573220882, 0.47139673682599781, 0.47139673682599781 };
static const __m256d _ZW13_s = { -0.29028467725446233, 0.29028467725446233, -0.88192126434835494, 0.88192126434835494 };
static const __m256d _ZW14_c = { -0.29028467725446216, -0.29028467725446216, -0.88192126434835494, -0.88192126434835494 };
static const __m256d _ZW14_s = { -0.95694033573220894, 0.95694033573220894, -0.47139673682599786, 0.47139673682599786 };
static const __m256d _ZW15_c = { -0.70710678118654746, -0.70710678118654746, -0.70710678118654746, -0.70710678118654746 };
static const __m256d _ZW15_s = { -0.70710678118654757, 0.70710678118654757, -0.70710678118654757, 0.70710678118654757 };
static const __m256d _ZW16_c = { 0.92387953251128674, 0.92387953251128674, 0.38268343236508984, 0.38268343236508984 };
static const __m256d _ZW16_s = { -0.38268343236508978, 0.38268343236508978, -0.92387953251128674, 0.92387953251128674 };
static const __m256d _ZW17_c = { -0.38268343236508973, -0.38268343236508973, -0.92387953251128674, -0.92387953251128674 };
static const __m256d _ZW17_s = { -0.92387953251128674, 0.92387953251128674, -0.38268343236508989, 0.38268343236508989 };
static const __m256d _ZW18_c = { 0.55557023301960229, 0.55557023301960229, 0.55557023301960229, 0.55557023301960229 };
static const __m256d _ZW18_s = { -0.83146961230254524, 0.83146961230254524, -0.83146961230254524, 0.83146961230254524 };
static const __m256d _ZW19_c = { -0.38268343236508973, -0.38268343236508973, -0.38268343236508973, -0.38268343236508973 };
static const __m256d _ZW19_s = { -0.92387953251128674, 0.92387953251128674, -0.92387953251128674, 0.92387953251128674 };
static const __m256d _ZW2_c = { 6.123233995736766e-17, 6.123233995736766e-17, -0.70710678118654746, -0.70710678118654746 };
static const __m256d _ZW2_s = { -1, 1, -0.70710678118654757, 0.70710678118654757 };
static const __m256d _ZW20_c = { -0.98078528040323043, -0.98078528040323043, -0.98078528040323043, -0.98078528040323043 };
static const __m256d _ZW20_s = { -0.19509032201612861, 0.19509032201612861, -0.19509032201612861, 0.19509032201612861 };
static const __m256d _ZW21_c = { 0.88192126434835505, 0.88192126434835505, 0.29028467725446233, 0.29028467725446233 };
static const __m256d _ZW21_s = { -0.47139673682599764, 0.47139673682599764, -0.95694033573220894, 0.95694033573220894 };
static const __m256d _ZW22_c = { -0.4713967368259977, -0.4713967368259977, -0.95694033573220882, -0.95694033573220882 };
static const __m256d _ZW22_s = { -0.88192126434835505, 0.88192126434835505, -0.29028467725446239, 0.29028467725446239 };
static const __m256d _ZW23_c = { -0.92387953251128685, -0.92387953251128685, -0.92387953251128685, -0.92387953251128685 };
static const __m256d _ZW23_s = { 0.38268343236508967, -0.38268343236508967, 0.38268343236508967, -0.38268343236508967 };
static const __m256d _ZW24_c = { 0.83146961230254524, 0.83146961230254524, 0.19509032201612833, 0.19509032201612833 };
static const __m256d _ZW24_s = { -0.55557023301960218, 0.55557023301960218, -0.98078528040323043, 0.98078528040323043 };
static const __m256d _ZW25_c = { -0.55557023301960196, -0.55557023301960196, -0.98078528040323043, -0.98078528040323043 };
static const __m256d _ZW25_s = { -0.83146961230254546, 0.83146961230254546, -0.19509032201612861, 0.19509032201612861 };
static const __m256d _ZW26_c = { 0.19509032201612833, 0.19509032201612833, 0.19509032201612833, 0.19509032201612833 };
static const __m256d _ZW26_s = { -0.98078528040323043, 0.98078528040323043, -0.98078528040323043, 0.98078528040323043 };
static const __m256d _ZW27_c = { -0.92387953251128674, -0.92387953251128674, -0.92387953251128674, -0.92387953251128674 };
static const __m256d _ZW27_s = { -0.38268343236508989, 0.38268343236508989, -0.38268343236508989, 0.38268343236508989 };
static const __m256d _ZW28_c = { -0.55557023301960218, -0.55557023301960218, -0.55557023301960218, -0.55557023301960218 };
static const __m256d _ZW28_s = { 0.83146961230254524, -0.83146961230254524, 0.83146961230254524, -0.83146961230254524 };
static const __m256d _ZW29_c = { 0.77301045336273699, 0.77301045336273699, 0.09801714032956077, 0.09801714032956077 };
static const __m256d _ZW29_s = { -0.63439328416364549, 0.63439328416364549, -0.99518472667219682, 0.99518472667219682 };
static const __m256d _ZW3_c = { 0.98078528040323043, 0.98078528040323043, 0.98078528040323043, 0.98078528040323043 };
static const __m256d _ZW3_s = { -0.19509032201612825, 0.19509032201612825, -0.19509032201612825, 0.19509032201612825 };
static const __m256d _ZW30_c = { -0.63439328416364538, -0.63439328416364538, -0.99518472667219682, -0.99518472667219682 };
static const __m256d _ZW30_s = { -0.7730104533627371, 0.7730104533627371, -0.098017140329560826, 0.098017140329560826 };
static const __m256d _ZW4_c = { 0.92387953251128674, 0.92387953251128674, 0.92387953251128674, 0.92387953251128674 };
static const __m256d _ZW4_s = { -0.38268343236508978, 0.38268343236508978, -0.38268343236508978, 0.38268343236508978 };
static const __m256d _ZW5_c = { 0.83146961230254524, 0.83146961230254524, 0.83146961230254524, 0.83146961230254524 };
static const __m256d _ZW5_s = { -0.55557023301960218, 0.55557023301960218, -0.55557023301960218, 0.55557023301960218 };
static const __m256d _ZW6_c = { 0.99518472667219693, 0.99518472667219693, 0.63439328416364549, 0.63439328416364549 };
static const __m256d _ZW6_s = { -0.098017140329560604, 0.098017140329560604, -0.77301045336273699, 0.77301045336273699 };
static const __m256d _ZW7_c = { -0.098017140329560645, -0.098017140329560645, -0.77301045336273699, -0.77301045336273699 };
static const __m256d _ZW7_s = { -0.99518472667219693, 0.99518472667219693, -0.63439328416364549, 0.63439328416364549 };
static const __m256d _ZW8_c = { 0.70710678118654757, 0.70710678118654757, 0.70710678118654757, 0.70710678118654757 };
static const __m256d _ZW8_s = { -0.70710678118654746, 0.70710678118654746, -0.70710678118654746, 0.70710678118654746 };
static const __m256d _ZW9_c = { 0.38268343236508984, 0.38268343236508984, 0.38268343236508984, 0.38268343236508984 };
static const __m256d _ZW9_s = { -0.92387953251128674, 0.92387953251128674, -0.92387953251128674, 0.92387953251128674 };

__attribute__((target("avx2,fma")))
void radix64_z_rowb48_bwd_avx2(
    const double *            zin,
    const double *            zin_unused,
    double       *            zout,
    double       *            zout_unused,
    const double * tw_re, const double * tw_im,
    size_t Ls, size_t Gs, size_t OLs, size_t OGs, size_t count)
{
    (void)zin_unused; (void)zout_unused; (void)tw_re; (void)tw_im; (void)Ls; (void)OLs;
    double S[128];  /* stage 1's parked sub-DFTs: function-scope, L1-hot across rows */
    size_t k = 0;
    for (; k < count; ++k) {
        { /* PASS 1a.0: vectors {a*4+0} -> S[0..7] */
        const __m256d z0 = _mm256_loadu_pd(&zin[2*((size_t)k*Gs + 0)]);
        const __m256d z1 = _mm256_loadu_pd(&zin[2*((size_t)k*Gs + 8)]);
        const __m256d z2 = _mm256_loadu_pd(&zin[2*((size_t)k*Gs + 16)]);
        const __m256d z3 = _mm256_loadu_pd(&zin[2*((size_t)k*Gs + 24)]);
        const __m256d z4 = _mm256_loadu_pd(&zin[2*((size_t)k*Gs + 32)]);
        const __m256d z5 = _mm256_loadu_pd(&zin[2*((size_t)k*Gs + 40)]);
        const __m256d z6 = _mm256_loadu_pd(&zin[2*((size_t)k*Gs + 48)]);
        const __m256d z7 = _mm256_loadu_pd(&zin[2*((size_t)k*Gs + 56)]);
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
        const __m256d z26 = _mm256_sub_pd(z13, z22);
        const __m256d z27 = _mm256_add_pd(z13, z22);
        const __m256d z33 = _mm256_fnmadd_pd(_ZW0_s, _mm256_permute_pd(z21, 0x5), z12);
        const __m256d z34 = _mm256_fmadd_pd(_ZW0_s, _mm256_permute_pd(z21, 0x5), z12);
        const __m256d z29 = _mm256_fmadd_pd(_ZW0_s, _mm256_permute_pd(z25, 0x5), z25);
        const __m256d z30 = _mm256_fnmadd_pd(_mm256_set1_pd(0.70710678118654757), z29, z16);
        const __m256d z31 = _mm256_fmadd_pd(_mm256_set1_pd(0.70710678118654757), z29, z16);
        const __m256d z36 = _mm256_sub_pd(z35, z24);
        const __m256d z37 = _mm256_fnmadd_pd(_mm256_set1_pd(0.70710678118654757), z36, z15);
        const __m256d z38 = _mm256_fmadd_pd(_mm256_set1_pd(0.70710678118654757), z36, z15);
        _mm256_storeu_pd(&S[0], z27);
        _mm256_storeu_pd(&S[4], z31);
        _mm256_storeu_pd(&S[8], z34);
        _mm256_storeu_pd(&S[12], z38);
        _mm256_storeu_pd(&S[16], z26);
        _mm256_storeu_pd(&S[20], z30);
        _mm256_storeu_pd(&S[24], z33);
        _mm256_storeu_pd(&S[28], z37);
        }
        { /* PASS 1a.1: vectors {a*4+1} -> S[8..15] */
        const __m256d z0 = _mm256_loadu_pd(&zin[2*((size_t)k*Gs + 2)]);
        const __m256d z1 = _mm256_loadu_pd(&zin[2*((size_t)k*Gs + 10)]);
        const __m256d z2 = _mm256_loadu_pd(&zin[2*((size_t)k*Gs + 18)]);
        const __m256d z3 = _mm256_loadu_pd(&zin[2*((size_t)k*Gs + 26)]);
        const __m256d z4 = _mm256_loadu_pd(&zin[2*((size_t)k*Gs + 34)]);
        const __m256d z5 = _mm256_loadu_pd(&zin[2*((size_t)k*Gs + 42)]);
        const __m256d z6 = _mm256_loadu_pd(&zin[2*((size_t)k*Gs + 50)]);
        const __m256d z7 = _mm256_loadu_pd(&zin[2*((size_t)k*Gs + 58)]);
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
        const __m256d z26 = _mm256_sub_pd(z13, z22);
        const __m256d z27 = _mm256_add_pd(z13, z22);
        const __m256d z33 = _mm256_fnmadd_pd(_ZW0_s, _mm256_permute_pd(z21, 0x5), z12);
        const __m256d z34 = _mm256_fmadd_pd(_ZW0_s, _mm256_permute_pd(z21, 0x5), z12);
        const __m256d z29 = _mm256_fmadd_pd(_ZW0_s, _mm256_permute_pd(z25, 0x5), z25);
        const __m256d z30 = _mm256_fnmadd_pd(_mm256_set1_pd(0.70710678118654757), z29, z16);
        const __m256d z31 = _mm256_fmadd_pd(_mm256_set1_pd(0.70710678118654757), z29, z16);
        const __m256d z36 = _mm256_sub_pd(z35, z24);
        const __m256d z37 = _mm256_fnmadd_pd(_mm256_set1_pd(0.70710678118654757), z36, z15);
        const __m256d z38 = _mm256_fmadd_pd(_mm256_set1_pd(0.70710678118654757), z36, z15);
        _mm256_storeu_pd(&S[32], z27);
        _mm256_storeu_pd(&S[36], z31);
        _mm256_storeu_pd(&S[40], z34);
        _mm256_storeu_pd(&S[44], z38);
        _mm256_storeu_pd(&S[48], z26);
        _mm256_storeu_pd(&S[52], z30);
        _mm256_storeu_pd(&S[56], z33);
        _mm256_storeu_pd(&S[60], z37);
        }
        { /* PASS 1a.2: vectors {a*4+2} -> S[16..23] */
        const __m256d z0 = _mm256_loadu_pd(&zin[2*((size_t)k*Gs + 4)]);
        const __m256d z1 = _mm256_loadu_pd(&zin[2*((size_t)k*Gs + 12)]);
        const __m256d z2 = _mm256_loadu_pd(&zin[2*((size_t)k*Gs + 20)]);
        const __m256d z3 = _mm256_loadu_pd(&zin[2*((size_t)k*Gs + 28)]);
        const __m256d z4 = _mm256_loadu_pd(&zin[2*((size_t)k*Gs + 36)]);
        const __m256d z5 = _mm256_loadu_pd(&zin[2*((size_t)k*Gs + 44)]);
        const __m256d z6 = _mm256_loadu_pd(&zin[2*((size_t)k*Gs + 52)]);
        const __m256d z7 = _mm256_loadu_pd(&zin[2*((size_t)k*Gs + 60)]);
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
        const __m256d z26 = _mm256_sub_pd(z13, z22);
        const __m256d z27 = _mm256_add_pd(z13, z22);
        const __m256d z33 = _mm256_fnmadd_pd(_ZW0_s, _mm256_permute_pd(z21, 0x5), z12);
        const __m256d z34 = _mm256_fmadd_pd(_ZW0_s, _mm256_permute_pd(z21, 0x5), z12);
        const __m256d z29 = _mm256_fmadd_pd(_ZW0_s, _mm256_permute_pd(z25, 0x5), z25);
        const __m256d z30 = _mm256_fnmadd_pd(_mm256_set1_pd(0.70710678118654757), z29, z16);
        const __m256d z31 = _mm256_fmadd_pd(_mm256_set1_pd(0.70710678118654757), z29, z16);
        const __m256d z36 = _mm256_sub_pd(z35, z24);
        const __m256d z37 = _mm256_fnmadd_pd(_mm256_set1_pd(0.70710678118654757), z36, z15);
        const __m256d z38 = _mm256_fmadd_pd(_mm256_set1_pd(0.70710678118654757), z36, z15);
        _mm256_storeu_pd(&S[64], z27);
        _mm256_storeu_pd(&S[68], z31);
        _mm256_storeu_pd(&S[72], z34);
        _mm256_storeu_pd(&S[76], z38);
        _mm256_storeu_pd(&S[80], z26);
        _mm256_storeu_pd(&S[84], z30);
        _mm256_storeu_pd(&S[88], z33);
        _mm256_storeu_pd(&S[92], z37);
        }
        { /* PASS 1a.3: vectors {a*4+3} -> S[24..31] */
        const __m256d z0 = _mm256_loadu_pd(&zin[2*((size_t)k*Gs + 6)]);
        const __m256d z1 = _mm256_loadu_pd(&zin[2*((size_t)k*Gs + 14)]);
        const __m256d z2 = _mm256_loadu_pd(&zin[2*((size_t)k*Gs + 22)]);
        const __m256d z3 = _mm256_loadu_pd(&zin[2*((size_t)k*Gs + 30)]);
        const __m256d z4 = _mm256_loadu_pd(&zin[2*((size_t)k*Gs + 38)]);
        const __m256d z5 = _mm256_loadu_pd(&zin[2*((size_t)k*Gs + 46)]);
        const __m256d z6 = _mm256_loadu_pd(&zin[2*((size_t)k*Gs + 54)]);
        const __m256d z7 = _mm256_loadu_pd(&zin[2*((size_t)k*Gs + 62)]);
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
        const __m256d z26 = _mm256_sub_pd(z13, z22);
        const __m256d z27 = _mm256_add_pd(z13, z22);
        const __m256d z33 = _mm256_fnmadd_pd(_ZW0_s, _mm256_permute_pd(z21, 0x5), z12);
        const __m256d z34 = _mm256_fmadd_pd(_ZW0_s, _mm256_permute_pd(z21, 0x5), z12);
        const __m256d z29 = _mm256_fmadd_pd(_ZW0_s, _mm256_permute_pd(z25, 0x5), z25);
        const __m256d z30 = _mm256_fnmadd_pd(_mm256_set1_pd(0.70710678118654757), z29, z16);
        const __m256d z31 = _mm256_fmadd_pd(_mm256_set1_pd(0.70710678118654757), z29, z16);
        const __m256d z36 = _mm256_sub_pd(z35, z24);
        const __m256d z37 = _mm256_fnmadd_pd(_mm256_set1_pd(0.70710678118654757), z36, z15);
        const __m256d z38 = _mm256_fmadd_pd(_mm256_set1_pd(0.70710678118654757), z36, z15);
        _mm256_storeu_pd(&S[96], z27);
        _mm256_storeu_pd(&S[100], z31);
        _mm256_storeu_pd(&S[104], z34);
        _mm256_storeu_pd(&S[108], z38);
        _mm256_storeu_pd(&S[112], z26);
        _mm256_storeu_pd(&S[116], z30);
        _mm256_storeu_pd(&S[120], z33);
        _mm256_storeu_pd(&S[124], z37);
        }
        { /* PASS 1b.0 + stage 2: S[i*8+0] -> X[0 + 8*k' + 32*k2], lanes 8 apart */
        const __m256d z0 = _mm256_loadu_pd(&S[0]);
        const __m256d z1 = _mm256_loadu_pd(&S[32]);
        const __m256d z2 = _mm256_loadu_pd(&S[64]);
        const __m256d z3 = _mm256_loadu_pd(&S[96]);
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
        _mm_storeu_pd(&zout[2*((size_t)k*OGs + 8)], _mm256_extractf128_pd(z17, 1));
        _mm_storeu_pd(&zout[2*((size_t)k*OGs + 32)], _mm256_castpd256_pd128(z16));
        _mm_storeu_pd(&zout[2*((size_t)k*OGs + 40)], _mm256_extractf128_pd(z16, 1));
        _mm_storeu_pd(&zout[2*((size_t)k*OGs + 16)], _mm256_castpd256_pd128(z22));
        _mm_storeu_pd(&zout[2*((size_t)k*OGs + 24)], _mm256_extractf128_pd(z22, 1));
        _mm_storeu_pd(&zout[2*((size_t)k*OGs + 48)], _mm256_castpd256_pd128(z21));
        _mm_storeu_pd(&zout[2*((size_t)k*OGs + 56)], _mm256_extractf128_pd(z21, 1));
        }
        { /* PASS 1b.1 + stage 2: S[i*8+1] -> X[1 + 8*k' + 32*k2], lanes 8 apart */
        const __m256d z0 = _mm256_loadu_pd(&S[4]);
        const __m256d z1 = _mm256_loadu_pd(&S[36]);
        const __m256d z2 = _mm256_loadu_pd(&S[68]);
        const __m256d z3 = _mm256_loadu_pd(&S[100]);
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
        _mm_storeu_pd(&zout[2*((size_t)k*OGs + 9)], _mm256_extractf128_pd(z20, 1));
        _mm_storeu_pd(&zout[2*((size_t)k*OGs + 33)], _mm256_castpd256_pd128(z19));
        _mm_storeu_pd(&zout[2*((size_t)k*OGs + 41)], _mm256_extractf128_pd(z19, 1));
        _mm_storeu_pd(&zout[2*((size_t)k*OGs + 17)], _mm256_castpd256_pd128(z25));
        _mm_storeu_pd(&zout[2*((size_t)k*OGs + 25)], _mm256_extractf128_pd(z25, 1));
        _mm_storeu_pd(&zout[2*((size_t)k*OGs + 49)], _mm256_castpd256_pd128(z24));
        _mm_storeu_pd(&zout[2*((size_t)k*OGs + 57)], _mm256_extractf128_pd(z24, 1));
        }
        { /* PASS 1b.2 + stage 2: S[i*8+2] -> X[2 + 8*k' + 32*k2], lanes 8 apart */
        const __m256d z0 = _mm256_loadu_pd(&S[8]);
        const __m256d z1 = _mm256_loadu_pd(&S[40]);
        const __m256d z2 = _mm256_loadu_pd(&S[72]);
        const __m256d z3 = _mm256_loadu_pd(&S[104]);
        const __m256d z4 = _mm256_fmadd_pd(_ZW4_c, z1, _mm256_mul_pd(_ZW4_s, _mm256_permute_pd(z1, 0x5)));
        const __m256d z5 = _mm256_fmadd_pd(_ZW8_c, z2, _mm256_mul_pd(_ZW8_s, _mm256_permute_pd(z2, 0x5)));
        const __m256d z7 = _mm256_sub_pd(z0, z5);
        const __m256d z8 = _mm256_add_pd(z0, z5);
        const __m256d z6 = _mm256_fmadd_pd(_ZW9_c, z3, _mm256_mul_pd(_ZW9_s, _mm256_permute_pd(z3, 0x5)));
        const __m256d z9 = _mm256_sub_pd(z4, z6);
        const __m256d z10 = _mm256_add_pd(z4, z6);
        const __m256d z11 = _mm256_sub_pd(z8, z10);
        const __m256d z12 = _mm256_add_pd(z8, z10);
        const __m256d z14 = _mm256_fnmadd_pd(_ZW0_s, _mm256_permute_pd(z9, 0x5), z7);
        const __m256d z15 = _mm256_fmadd_pd(_ZW0_s, _mm256_permute_pd(z9, 0x5), z7);
        const __m256d z17 = _mm256_permute2f128_pd(z12, z15, 0x31);
        const __m256d z22 = _mm256_permute2f128_pd(z11, z14, 0x31);
        const __m256d z16 = _mm256_permute2f128_pd(z12, z15, 0x20);
        const __m256d z18 = _mm256_fmadd_pd(_ZW10_c, z17, _mm256_mul_pd(_ZW10_s, _mm256_permute_pd(z17, 0x5)));
        const __m256d z19 = _mm256_sub_pd(z16, z18);
        const __m256d z20 = _mm256_add_pd(z16, z18);
        const __m256d z21 = _mm256_permute2f128_pd(z11, z14, 0x20);
        const __m256d z23 = _mm256_fmadd_pd(_ZW11_c, z22, _mm256_mul_pd(_ZW11_s, _mm256_permute_pd(z22, 0x5)));
        const __m256d z24 = _mm256_sub_pd(z21, z23);
        const __m256d z25 = _mm256_add_pd(z21, z23);
        _mm_storeu_pd(&zout[2*((size_t)k*OGs + 2)], _mm256_castpd256_pd128(z20));
        _mm_storeu_pd(&zout[2*((size_t)k*OGs + 10)], _mm256_extractf128_pd(z20, 1));
        _mm_storeu_pd(&zout[2*((size_t)k*OGs + 34)], _mm256_castpd256_pd128(z19));
        _mm_storeu_pd(&zout[2*((size_t)k*OGs + 42)], _mm256_extractf128_pd(z19, 1));
        _mm_storeu_pd(&zout[2*((size_t)k*OGs + 18)], _mm256_castpd256_pd128(z25));
        _mm_storeu_pd(&zout[2*((size_t)k*OGs + 26)], _mm256_extractf128_pd(z25, 1));
        _mm_storeu_pd(&zout[2*((size_t)k*OGs + 50)], _mm256_castpd256_pd128(z24));
        _mm_storeu_pd(&zout[2*((size_t)k*OGs + 58)], _mm256_extractf128_pd(z24, 1));
        }
        { /* PASS 1b.3 + stage 2: S[i*8+3] -> X[3 + 8*k' + 32*k2], lanes 8 apart */
        const __m256d z0 = _mm256_loadu_pd(&S[12]);
        const __m256d z1 = _mm256_loadu_pd(&S[44]);
        const __m256d z2 = _mm256_loadu_pd(&S[76]);
        const __m256d z3 = _mm256_loadu_pd(&S[108]);
        const __m256d z4 = _mm256_fmadd_pd(_ZW5_c, z1, _mm256_mul_pd(_ZW5_s, _mm256_permute_pd(z1, 0x5)));
        const __m256d z5 = _mm256_fmadd_pd(_ZW9_c, z2, _mm256_mul_pd(_ZW9_s, _mm256_permute_pd(z2, 0x5)));
        const __m256d z7 = _mm256_sub_pd(z0, z5);
        const __m256d z8 = _mm256_add_pd(z0, z5);
        const __m256d z6 = _mm256_fmadd_pd(_ZW12_c, z3, _mm256_mul_pd(_ZW12_s, _mm256_permute_pd(z3, 0x5)));
        const __m256d z9 = _mm256_sub_pd(z4, z6);
        const __m256d z10 = _mm256_add_pd(z4, z6);
        const __m256d z11 = _mm256_sub_pd(z8, z10);
        const __m256d z12 = _mm256_add_pd(z8, z10);
        const __m256d z14 = _mm256_fnmadd_pd(_ZW0_s, _mm256_permute_pd(z9, 0x5), z7);
        const __m256d z15 = _mm256_fmadd_pd(_ZW0_s, _mm256_permute_pd(z9, 0x5), z7);
        const __m256d z17 = _mm256_permute2f128_pd(z12, z15, 0x31);
        const __m256d z22 = _mm256_permute2f128_pd(z11, z14, 0x31);
        const __m256d z16 = _mm256_permute2f128_pd(z12, z15, 0x20);
        const __m256d z18 = _mm256_fmadd_pd(_ZW13_c, z17, _mm256_mul_pd(_ZW13_s, _mm256_permute_pd(z17, 0x5)));
        const __m256d z19 = _mm256_sub_pd(z16, z18);
        const __m256d z20 = _mm256_add_pd(z16, z18);
        const __m256d z21 = _mm256_permute2f128_pd(z11, z14, 0x20);
        const __m256d z23 = _mm256_fmadd_pd(_ZW14_c, z22, _mm256_mul_pd(_ZW14_s, _mm256_permute_pd(z22, 0x5)));
        const __m256d z24 = _mm256_sub_pd(z21, z23);
        const __m256d z25 = _mm256_add_pd(z21, z23);
        _mm_storeu_pd(&zout[2*((size_t)k*OGs + 3)], _mm256_castpd256_pd128(z20));
        _mm_storeu_pd(&zout[2*((size_t)k*OGs + 11)], _mm256_extractf128_pd(z20, 1));
        _mm_storeu_pd(&zout[2*((size_t)k*OGs + 35)], _mm256_castpd256_pd128(z19));
        _mm_storeu_pd(&zout[2*((size_t)k*OGs + 43)], _mm256_extractf128_pd(z19, 1));
        _mm_storeu_pd(&zout[2*((size_t)k*OGs + 19)], _mm256_castpd256_pd128(z25));
        _mm_storeu_pd(&zout[2*((size_t)k*OGs + 27)], _mm256_extractf128_pd(z25, 1));
        _mm_storeu_pd(&zout[2*((size_t)k*OGs + 51)], _mm256_castpd256_pd128(z24));
        _mm_storeu_pd(&zout[2*((size_t)k*OGs + 59)], _mm256_extractf128_pd(z24, 1));
        }
        { /* PASS 1b.4 + stage 2: S[i*8+4] -> X[4 + 8*k' + 32*k2], lanes 8 apart */
        const __m256d z0 = _mm256_loadu_pd(&S[16]);
        const __m256d z1 = _mm256_loadu_pd(&S[48]);
        const __m256d z2 = _mm256_loadu_pd(&S[80]);
        const __m256d z3 = _mm256_loadu_pd(&S[112]);
        const __m256d z4 = _mm256_fmadd_pd(_ZW8_c, z1, _mm256_mul_pd(_ZW8_s, _mm256_permute_pd(z1, 0x5)));
        const __m256d z7 = _mm256_fnmadd_pd(_ZW0_s, _mm256_permute_pd(z2, 0x5), z0);
        const __m256d z8 = _mm256_fmadd_pd(_ZW0_s, _mm256_permute_pd(z2, 0x5), z0);
        const __m256d z6 = _mm256_fmadd_pd(_ZW15_c, z3, _mm256_mul_pd(_ZW15_s, _mm256_permute_pd(z3, 0x5)));
        const __m256d z9 = _mm256_sub_pd(z4, z6);
        const __m256d z10 = _mm256_add_pd(z4, z6);
        const __m256d z11 = _mm256_sub_pd(z8, z10);
        const __m256d z12 = _mm256_add_pd(z8, z10);
        const __m256d z14 = _mm256_fnmadd_pd(_ZW0_s, _mm256_permute_pd(z9, 0x5), z7);
        const __m256d z15 = _mm256_fmadd_pd(_ZW0_s, _mm256_permute_pd(z9, 0x5), z7);
        const __m256d z17 = _mm256_permute2f128_pd(z12, z15, 0x31);
        const __m256d z22 = _mm256_permute2f128_pd(z11, z14, 0x31);
        const __m256d z16 = _mm256_permute2f128_pd(z12, z15, 0x20);
        const __m256d z18 = _mm256_fmadd_pd(_ZW16_c, z17, _mm256_mul_pd(_ZW16_s, _mm256_permute_pd(z17, 0x5)));
        const __m256d z19 = _mm256_sub_pd(z16, z18);
        const __m256d z20 = _mm256_add_pd(z16, z18);
        const __m256d z21 = _mm256_permute2f128_pd(z11, z14, 0x20);
        const __m256d z23 = _mm256_fmadd_pd(_ZW17_c, z22, _mm256_mul_pd(_ZW17_s, _mm256_permute_pd(z22, 0x5)));
        const __m256d z24 = _mm256_sub_pd(z21, z23);
        const __m256d z25 = _mm256_add_pd(z21, z23);
        _mm_storeu_pd(&zout[2*((size_t)k*OGs + 4)], _mm256_castpd256_pd128(z20));
        _mm_storeu_pd(&zout[2*((size_t)k*OGs + 12)], _mm256_extractf128_pd(z20, 1));
        _mm_storeu_pd(&zout[2*((size_t)k*OGs + 36)], _mm256_castpd256_pd128(z19));
        _mm_storeu_pd(&zout[2*((size_t)k*OGs + 44)], _mm256_extractf128_pd(z19, 1));
        _mm_storeu_pd(&zout[2*((size_t)k*OGs + 20)], _mm256_castpd256_pd128(z25));
        _mm_storeu_pd(&zout[2*((size_t)k*OGs + 28)], _mm256_extractf128_pd(z25, 1));
        _mm_storeu_pd(&zout[2*((size_t)k*OGs + 52)], _mm256_castpd256_pd128(z24));
        _mm_storeu_pd(&zout[2*((size_t)k*OGs + 60)], _mm256_extractf128_pd(z24, 1));
        }
        { /* PASS 1b.5 + stage 2: S[i*8+5] -> X[5 + 8*k' + 32*k2], lanes 8 apart */
        const __m256d z0 = _mm256_loadu_pd(&S[20]);
        const __m256d z1 = _mm256_loadu_pd(&S[52]);
        const __m256d z2 = _mm256_loadu_pd(&S[84]);
        const __m256d z3 = _mm256_loadu_pd(&S[116]);
        const __m256d z4 = _mm256_fmadd_pd(_ZW18_c, z1, _mm256_mul_pd(_ZW18_s, _mm256_permute_pd(z1, 0x5)));
        const __m256d z5 = _mm256_fmadd_pd(_ZW19_c, z2, _mm256_mul_pd(_ZW19_s, _mm256_permute_pd(z2, 0x5)));
        const __m256d z7 = _mm256_sub_pd(z0, z5);
        const __m256d z8 = _mm256_add_pd(z0, z5);
        const __m256d z6 = _mm256_fmadd_pd(_ZW20_c, z3, _mm256_mul_pd(_ZW20_s, _mm256_permute_pd(z3, 0x5)));
        const __m256d z9 = _mm256_sub_pd(z4, z6);
        const __m256d z10 = _mm256_add_pd(z4, z6);
        const __m256d z11 = _mm256_sub_pd(z8, z10);
        const __m256d z12 = _mm256_add_pd(z8, z10);
        const __m256d z14 = _mm256_fnmadd_pd(_ZW0_s, _mm256_permute_pd(z9, 0x5), z7);
        const __m256d z15 = _mm256_fmadd_pd(_ZW0_s, _mm256_permute_pd(z9, 0x5), z7);
        const __m256d z17 = _mm256_permute2f128_pd(z12, z15, 0x31);
        const __m256d z22 = _mm256_permute2f128_pd(z11, z14, 0x31);
        const __m256d z16 = _mm256_permute2f128_pd(z12, z15, 0x20);
        const __m256d z18 = _mm256_fmadd_pd(_ZW21_c, z17, _mm256_mul_pd(_ZW21_s, _mm256_permute_pd(z17, 0x5)));
        const __m256d z19 = _mm256_sub_pd(z16, z18);
        const __m256d z20 = _mm256_add_pd(z16, z18);
        const __m256d z21 = _mm256_permute2f128_pd(z11, z14, 0x20);
        const __m256d z23 = _mm256_fmadd_pd(_ZW22_c, z22, _mm256_mul_pd(_ZW22_s, _mm256_permute_pd(z22, 0x5)));
        const __m256d z24 = _mm256_sub_pd(z21, z23);
        const __m256d z25 = _mm256_add_pd(z21, z23);
        _mm_storeu_pd(&zout[2*((size_t)k*OGs + 5)], _mm256_castpd256_pd128(z20));
        _mm_storeu_pd(&zout[2*((size_t)k*OGs + 13)], _mm256_extractf128_pd(z20, 1));
        _mm_storeu_pd(&zout[2*((size_t)k*OGs + 37)], _mm256_castpd256_pd128(z19));
        _mm_storeu_pd(&zout[2*((size_t)k*OGs + 45)], _mm256_extractf128_pd(z19, 1));
        _mm_storeu_pd(&zout[2*((size_t)k*OGs + 21)], _mm256_castpd256_pd128(z25));
        _mm_storeu_pd(&zout[2*((size_t)k*OGs + 29)], _mm256_extractf128_pd(z25, 1));
        _mm_storeu_pd(&zout[2*((size_t)k*OGs + 53)], _mm256_castpd256_pd128(z24));
        _mm_storeu_pd(&zout[2*((size_t)k*OGs + 61)], _mm256_extractf128_pd(z24, 1));
        }
        { /* PASS 1b.6 + stage 2: S[i*8+6] -> X[6 + 8*k' + 32*k2], lanes 8 apart */
        const __m256d z0 = _mm256_loadu_pd(&S[24]);
        const __m256d z1 = _mm256_loadu_pd(&S[56]);
        const __m256d z2 = _mm256_loadu_pd(&S[88]);
        const __m256d z3 = _mm256_loadu_pd(&S[120]);
        const __m256d z4 = _mm256_fmadd_pd(_ZW9_c, z1, _mm256_mul_pd(_ZW9_s, _mm256_permute_pd(z1, 0x5)));
        const __m256d z5 = _mm256_fmadd_pd(_ZW15_c, z2, _mm256_mul_pd(_ZW15_s, _mm256_permute_pd(z2, 0x5)));
        const __m256d z7 = _mm256_sub_pd(z0, z5);
        const __m256d z8 = _mm256_add_pd(z0, z5);
        const __m256d z6 = _mm256_fmadd_pd(_ZW23_c, z3, _mm256_mul_pd(_ZW23_s, _mm256_permute_pd(z3, 0x5)));
        const __m256d z9 = _mm256_sub_pd(z4, z6);
        const __m256d z10 = _mm256_add_pd(z4, z6);
        const __m256d z11 = _mm256_sub_pd(z8, z10);
        const __m256d z12 = _mm256_add_pd(z8, z10);
        const __m256d z14 = _mm256_fnmadd_pd(_ZW0_s, _mm256_permute_pd(z9, 0x5), z7);
        const __m256d z15 = _mm256_fmadd_pd(_ZW0_s, _mm256_permute_pd(z9, 0x5), z7);
        const __m256d z17 = _mm256_permute2f128_pd(z12, z15, 0x31);
        const __m256d z22 = _mm256_permute2f128_pd(z11, z14, 0x31);
        const __m256d z16 = _mm256_permute2f128_pd(z12, z15, 0x20);
        const __m256d z18 = _mm256_fmadd_pd(_ZW24_c, z17, _mm256_mul_pd(_ZW24_s, _mm256_permute_pd(z17, 0x5)));
        const __m256d z19 = _mm256_sub_pd(z16, z18);
        const __m256d z20 = _mm256_add_pd(z16, z18);
        const __m256d z21 = _mm256_permute2f128_pd(z11, z14, 0x20);
        const __m256d z23 = _mm256_fmadd_pd(_ZW25_c, z22, _mm256_mul_pd(_ZW25_s, _mm256_permute_pd(z22, 0x5)));
        const __m256d z24 = _mm256_sub_pd(z21, z23);
        const __m256d z25 = _mm256_add_pd(z21, z23);
        _mm_storeu_pd(&zout[2*((size_t)k*OGs + 6)], _mm256_castpd256_pd128(z20));
        _mm_storeu_pd(&zout[2*((size_t)k*OGs + 14)], _mm256_extractf128_pd(z20, 1));
        _mm_storeu_pd(&zout[2*((size_t)k*OGs + 38)], _mm256_castpd256_pd128(z19));
        _mm_storeu_pd(&zout[2*((size_t)k*OGs + 46)], _mm256_extractf128_pd(z19, 1));
        _mm_storeu_pd(&zout[2*((size_t)k*OGs + 22)], _mm256_castpd256_pd128(z25));
        _mm_storeu_pd(&zout[2*((size_t)k*OGs + 30)], _mm256_extractf128_pd(z25, 1));
        _mm_storeu_pd(&zout[2*((size_t)k*OGs + 54)], _mm256_castpd256_pd128(z24));
        _mm_storeu_pd(&zout[2*((size_t)k*OGs + 62)], _mm256_extractf128_pd(z24, 1));
        }
        { /* PASS 1b.7 + stage 2: S[i*8+7] -> X[7 + 8*k' + 32*k2], lanes 8 apart */
        const __m256d z0 = _mm256_loadu_pd(&S[28]);
        const __m256d z1 = _mm256_loadu_pd(&S[60]);
        const __m256d z2 = _mm256_loadu_pd(&S[92]);
        const __m256d z3 = _mm256_loadu_pd(&S[124]);
        const __m256d z4 = _mm256_fmadd_pd(_ZW26_c, z1, _mm256_mul_pd(_ZW26_s, _mm256_permute_pd(z1, 0x5)));
        const __m256d z5 = _mm256_fmadd_pd(_ZW27_c, z2, _mm256_mul_pd(_ZW27_s, _mm256_permute_pd(z2, 0x5)));
        const __m256d z7 = _mm256_sub_pd(z0, z5);
        const __m256d z8 = _mm256_add_pd(z0, z5);
        const __m256d z6 = _mm256_fmadd_pd(_ZW28_c, z3, _mm256_mul_pd(_ZW28_s, _mm256_permute_pd(z3, 0x5)));
        const __m256d z9 = _mm256_sub_pd(z4, z6);
        const __m256d z10 = _mm256_add_pd(z4, z6);
        const __m256d z11 = _mm256_sub_pd(z8, z10);
        const __m256d z12 = _mm256_add_pd(z8, z10);
        const __m256d z14 = _mm256_fnmadd_pd(_ZW0_s, _mm256_permute_pd(z9, 0x5), z7);
        const __m256d z15 = _mm256_fmadd_pd(_ZW0_s, _mm256_permute_pd(z9, 0x5), z7);
        const __m256d z17 = _mm256_permute2f128_pd(z12, z15, 0x31);
        const __m256d z22 = _mm256_permute2f128_pd(z11, z14, 0x31);
        const __m256d z16 = _mm256_permute2f128_pd(z12, z15, 0x20);
        const __m256d z18 = _mm256_fmadd_pd(_ZW29_c, z17, _mm256_mul_pd(_ZW29_s, _mm256_permute_pd(z17, 0x5)));
        const __m256d z19 = _mm256_sub_pd(z16, z18);
        const __m256d z20 = _mm256_add_pd(z16, z18);
        const __m256d z21 = _mm256_permute2f128_pd(z11, z14, 0x20);
        const __m256d z23 = _mm256_fmadd_pd(_ZW30_c, z22, _mm256_mul_pd(_ZW30_s, _mm256_permute_pd(z22, 0x5)));
        const __m256d z24 = _mm256_sub_pd(z21, z23);
        const __m256d z25 = _mm256_add_pd(z21, z23);
        _mm_storeu_pd(&zout[2*((size_t)k*OGs + 7)], _mm256_castpd256_pd128(z20));
        _mm_storeu_pd(&zout[2*((size_t)k*OGs + 15)], _mm256_extractf128_pd(z20, 1));
        _mm_storeu_pd(&zout[2*((size_t)k*OGs + 39)], _mm256_castpd256_pd128(z19));
        _mm_storeu_pd(&zout[2*((size_t)k*OGs + 47)], _mm256_extractf128_pd(z19, 1));
        _mm_storeu_pd(&zout[2*((size_t)k*OGs + 23)], _mm256_castpd256_pd128(z25));
        _mm_storeu_pd(&zout[2*((size_t)k*OGs + 31)], _mm256_extractf128_pd(z25, 1));
        _mm_storeu_pd(&zout[2*((size_t)k*OGs + 55)], _mm256_castpd256_pd128(z24));
        _mm_storeu_pd(&zout[2*((size_t)k*OGs + 63)], _mm256_extractf128_pd(z24, 1));
        }
    }
}
