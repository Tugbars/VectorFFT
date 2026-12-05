/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix32_z_t2cb84_bwd_avx2 - one backward stage of radix 32, in place, with one twiddle for each
 * leg and group.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   One call is one stage, in place, over OGs groups that stand Gs apart. For group d the 32 legs
 *   start at zin + 2*(l*Ls + d*Gs), l = 0..31, and `count` is the number of adjacent columns of a
 *   group. Leg l, for l = 1..31, is multiplied by its twiddle, and then the backward DFT of the
 *   legs is taken. Output p goes to the place of leg p. The backward DFT is not normalized. A
 *   column chain of a 2D plan passes the digits of its stage as the groups, with Gs the distance
 *   between two rows; the flat chain passes its blocks.
 *   tw_re holds, for each group d and each leg 1..31, one record [c, s] of two doubles: the
 *   twiddle c + i s, which the kernel broadcasts to all the columns. The caller builds the table,
 *   conjugated, and runs the stages of a chain in reverse. tw_im is not used.
 *   Any count of at least 1, for each group. The main loop takes 2 columns for each iteration;
 *   what it leaves: one column at a time in 128-bit vectors.
 *   Blocked, 8 x 4: the kernel takes its transform in two passes inside itself. Pass 1 runs 8
 *   transforms of 4 points, each on the legs of one residue modulo 8, and parks their results in
 *   the array S[] on its stack; pass 2 runs the 4 transforms of 8 points across them, and stores.
 *   A pass holds at most 8 values, where a body of one pass holds 32 and the compiler moves the
 *   excess to and from the stack.
 *
 * Figures, one iteration of the main loop: 2 columns
 *   register width         256 bits (ymm): 4 doubles in a register, 16 registers
 *   arithmetic             274: 106 add/sub, 51 mul, 113 fused multiply-add, 4 sign flips
 *   shuffles               101
 *   loads / stores         64 / 64, and 62 broadcasts of a scalar
 *   values alive at once   10 at most, in the order written
 *   stack, GCC 16.2 -O3    34 stores, 25 reads (whole function, widest registers, S[] included)
 *
 * Made by
 *   gen_radix.exe 32 --cil-t2c --cil-blocked --cil-split 8.4 --cil-form-tag --cil-bwd --isa avx2 --uarch raptor_lake_avx2 --emit-c
 */
#include <immintrin.h>
#include <stddef.h>

static const __m256d _M_RE = { -0.0, 0.0, -0.0, 0.0 };  /* negate re lanes: x*(+i) */
static const __m128d _M_RE_n = { -0.0, 0.0 };  /* tail twin */
static const __m256d _ZW0_c = { 1, 1, 1, 1 };
static const __m256d _ZW0_s = { -1, 1, -1, 1 };
static const __m256d _ZW1_c = { 0.98078528040323043, 0.98078528040323043, 0.98078528040323043, 0.98078528040323043 };
static const __m256d _ZW1_s = { -0.19509032201612825, 0.19509032201612825, -0.19509032201612825, 0.19509032201612825 };
static const __m256d _ZW10_c = { -0.92387953251128674, -0.92387953251128674, -0.92387953251128674, -0.92387953251128674 };
static const __m256d _ZW10_s = { -0.38268343236508989, 0.38268343236508989, -0.38268343236508989, 0.38268343236508989 };
static const __m256d _ZW11_c = { -0.19509032201612819, -0.19509032201612819, -0.19509032201612819, -0.19509032201612819 };
static const __m256d _ZW11_s = { -0.98078528040323043, 0.98078528040323043, -0.98078528040323043, 0.98078528040323043 };
static const __m256d _ZW12_c = { -0.98078528040323043, -0.98078528040323043, -0.98078528040323043, -0.98078528040323043 };
static const __m256d _ZW12_s = { -0.19509032201612861, 0.19509032201612861, -0.19509032201612861, 0.19509032201612861 };
static const __m256d _ZW13_c = { -0.92387953251128685, -0.92387953251128685, -0.92387953251128685, -0.92387953251128685 };
static const __m256d _ZW13_s = { 0.38268343236508967, -0.38268343236508967, 0.38268343236508967, -0.38268343236508967 };
static const __m256d _ZW14_c = { -0.55557023301960218, -0.55557023301960218, -0.55557023301960218, -0.55557023301960218 };
static const __m256d _ZW14_s = { 0.83146961230254524, -0.83146961230254524, 0.83146961230254524, -0.83146961230254524 };
static const __m128d _ZW15_c = { 1, 1 };
static const __m128d _ZW15_s = { -1, 1 };
static const __m128d _ZW16_c = { 0.92387953251128674, 0.92387953251128674 };
static const __m128d _ZW16_s = { -0.38268343236508978, 0.38268343236508978 };
static const __m128d _ZW17_c = { 0.38268343236508984, 0.38268343236508984 };
static const __m128d _ZW17_s = { -0.92387953251128674, 0.92387953251128674 };
static const __m128d _ZW18_c = { -0.38268343236508973, -0.38268343236508973 };
static const __m128d _ZW18_s = { -0.92387953251128674, 0.92387953251128674 };
static const __m128d _ZW19_c = { -0.92387953251128674, -0.92387953251128674 };
static const __m128d _ZW19_s = { -0.38268343236508989, 0.38268343236508989 };
static const __m256d _ZW2_c = { 0.92387953251128674, 0.92387953251128674, 0.92387953251128674, 0.92387953251128674 };
static const __m256d _ZW2_s = { -0.38268343236508978, 0.38268343236508978, -0.38268343236508978, 0.38268343236508978 };
static const __m128d _ZW20_c = { 0.98078528040323043, 0.98078528040323043 };
static const __m128d _ZW20_s = { -0.19509032201612825, 0.19509032201612825 };
static const __m128d _ZW21_c = { 0.83146961230254524, 0.83146961230254524 };
static const __m128d _ZW21_s = { -0.55557023301960218, 0.55557023301960218 };
static const __m128d _ZW22_c = { 0.55557023301960229, 0.55557023301960229 };
static const __m128d _ZW22_s = { -0.83146961230254524, 0.83146961230254524 };
static const __m128d _ZW23_c = { 0.19509032201612833, 0.19509032201612833 };
static const __m128d _ZW23_s = { -0.98078528040323043, 0.98078528040323043 };
static const __m128d _ZW24_c = { -0.19509032201612819, -0.19509032201612819 };
static const __m128d _ZW24_s = { -0.98078528040323043, 0.98078528040323043 };
static const __m128d _ZW25_c = { -0.55557023301960196, -0.55557023301960196 };
static const __m128d _ZW25_s = { -0.83146961230254546, 0.83146961230254546 };
static const __m128d _ZW26_c = { -0.83146961230254535, -0.83146961230254535 };
static const __m128d _ZW26_s = { -0.55557023301960218, 0.55557023301960218 };
static const __m128d _ZW27_c = { -0.98078528040323043, -0.98078528040323043 };
static const __m128d _ZW27_s = { -0.19509032201612861, 0.19509032201612861 };
static const __m256d _ZW3_c = { 0.83146961230254524, 0.83146961230254524, 0.83146961230254524, 0.83146961230254524 };
static const __m256d _ZW3_s = { -0.55557023301960218, 0.55557023301960218, -0.55557023301960218, 0.55557023301960218 };
static const __m256d _ZW4_c = { 0.70710678118654757, 0.70710678118654757, 0.70710678118654757, 0.70710678118654757 };
static const __m256d _ZW4_s = { -0.70710678118654746, 0.70710678118654746, -0.70710678118654746, 0.70710678118654746 };
static const __m256d _ZW5_c = { 0.55557023301960229, 0.55557023301960229, 0.55557023301960229, 0.55557023301960229 };
static const __m256d _ZW5_s = { -0.83146961230254524, 0.83146961230254524, -0.83146961230254524, 0.83146961230254524 };
static const __m256d _ZW6_c = { 0.38268343236508984, 0.38268343236508984, 0.38268343236508984, 0.38268343236508984 };
static const __m256d _ZW6_s = { -0.92387953251128674, 0.92387953251128674, -0.92387953251128674, 0.92387953251128674 };
static const __m256d _ZW7_c = { 0.19509032201612833, 0.19509032201612833, 0.19509032201612833, 0.19509032201612833 };
static const __m256d _ZW7_s = { -0.98078528040323043, 0.98078528040323043, -0.98078528040323043, 0.98078528040323043 };
static const __m256d _ZW8_c = { -0.38268343236508973, -0.38268343236508973, -0.38268343236508973, -0.38268343236508973 };
static const __m256d _ZW8_s = { -0.92387953251128674, 0.92387953251128674, -0.92387953251128674, 0.92387953251128674 };
static const __m256d _ZW9_c = { -0.70710678118654746, -0.70710678118654746, -0.70710678118654746, -0.70710678118654746 };
static const __m256d _ZW9_s = { -0.70710678118654757, 0.70710678118654757, -0.70710678118654757, 0.70710678118654757 };

__attribute__((target("avx2,fma")))
void radix32_z_t2cb84_bwd_avx2(
    const double *            zin,
    const double *            zin_unused,
    double       *            zout,
    double       *            zout_unused,
    const double * tw_re, const double * tw_im,
    size_t Ls, size_t Gs, size_t OLs, size_t OGs, size_t count)
{
    (void)zin_unused; (void)zout_unused; (void)tw_im;
    double S[128];  /* half-DFT spill: function-scope, L1-hot across iterations */
    const double *twp = tw_re;
    for (size_t d = 0; d < OGs; d++) {
    size_t k = 0;
    for (; k + 2 <= count; k += 2) {
        { /* PASS 1.0: legs {a*8+0} -> S[0..3] */
        const __m256d z0 = _mm256_loadu_pd(&zin[2*((size_t)0*Ls + k)]);
        const __m256d z1 = _mm256_loadu_pd(&zin[2*((size_t)8*Ls + k)]);
        const __m256d z2 = _mm256_loadu_pd(&zin[2*((size_t)16*Ls + k)]);
        const __m256d z3 = _mm256_loadu_pd(&zin[2*((size_t)24*Ls + k)]);
        const __m256d z4 = _mm256_fmaddsub_pd(z1, _mm256_set1_pd(twp[14]), _mm256_mul_pd(_mm256_set1_pd(twp[15]), _mm256_permute_pd(z1, 0x5)));
        const __m256d z5 = _mm256_fmaddsub_pd(z2, _mm256_set1_pd(twp[30]), _mm256_mul_pd(_mm256_set1_pd(twp[31]), _mm256_permute_pd(z2, 0x5)));
        const __m256d z7 = _mm256_sub_pd(z0, z5);
        const __m256d z8 = _mm256_add_pd(z0, z5);
        const __m256d z6 = _mm256_fmaddsub_pd(z3, _mm256_set1_pd(twp[46]), _mm256_mul_pd(_mm256_set1_pd(twp[47]), _mm256_permute_pd(z3, 0x5)));
        const __m256d z9 = _mm256_sub_pd(z4, z6);
        const __m256d z10 = _mm256_add_pd(z4, z6);
        const __m256d z11 = _mm256_sub_pd(z8, z10);
        const __m256d z12 = _mm256_add_pd(z8, z10);
        const __m256d z14 = _mm256_fnmadd_pd(_ZW0_s, _mm256_permute_pd(z9, 0x5), z7);
        const __m256d z15 = _mm256_fmadd_pd(_ZW0_s, _mm256_permute_pd(z9, 0x5), z7);
        _mm256_storeu_pd(&S[0], z12);
        _mm256_storeu_pd(&S[4], z15);
        _mm256_storeu_pd(&S[8], z11);
        _mm256_storeu_pd(&S[12], z14);
        }
        { /* PASS 1.1: legs {a*8+1} -> S[4..7] */
        const __m256d z0 = _mm256_loadu_pd(&zin[2*((size_t)1*Ls + k)]);
        const __m256d z1 = _mm256_loadu_pd(&zin[2*((size_t)9*Ls + k)]);
        const __m256d z2 = _mm256_loadu_pd(&zin[2*((size_t)17*Ls + k)]);
        const __m256d z3 = _mm256_loadu_pd(&zin[2*((size_t)25*Ls + k)]);
        const __m256d z4 = _mm256_fmaddsub_pd(z0, _mm256_set1_pd(twp[0]), _mm256_mul_pd(_mm256_set1_pd(twp[1]), _mm256_permute_pd(z0, 0x5)));
        const __m256d z5 = _mm256_fmaddsub_pd(z1, _mm256_set1_pd(twp[16]), _mm256_mul_pd(_mm256_set1_pd(twp[17]), _mm256_permute_pd(z1, 0x5)));
        const __m256d z6 = _mm256_fmaddsub_pd(z2, _mm256_set1_pd(twp[32]), _mm256_mul_pd(_mm256_set1_pd(twp[33]), _mm256_permute_pd(z2, 0x5)));
        const __m256d z8 = _mm256_sub_pd(z4, z6);
        const __m256d z9 = _mm256_add_pd(z4, z6);
        const __m256d z7 = _mm256_fmaddsub_pd(z3, _mm256_set1_pd(twp[48]), _mm256_mul_pd(_mm256_set1_pd(twp[49]), _mm256_permute_pd(z3, 0x5)));
        const __m256d z10 = _mm256_sub_pd(z5, z7);
        const __m256d z11 = _mm256_add_pd(z5, z7);
        const __m256d z12 = _mm256_sub_pd(z9, z11);
        const __m256d z13 = _mm256_add_pd(z9, z11);
        const __m256d z15 = _mm256_fnmadd_pd(_ZW0_s, _mm256_permute_pd(z10, 0x5), z8);
        const __m256d z16 = _mm256_fmadd_pd(_ZW0_s, _mm256_permute_pd(z10, 0x5), z8);
        _mm256_storeu_pd(&S[16], z13);
        _mm256_storeu_pd(&S[20], z16);
        _mm256_storeu_pd(&S[24], z12);
        _mm256_storeu_pd(&S[28], z15);
        }
        { /* PASS 1.2: legs {a*8+2} -> S[8..11] */
        const __m256d z0 = _mm256_loadu_pd(&zin[2*((size_t)2*Ls + k)]);
        const __m256d z1 = _mm256_loadu_pd(&zin[2*((size_t)10*Ls + k)]);
        const __m256d z2 = _mm256_loadu_pd(&zin[2*((size_t)18*Ls + k)]);
        const __m256d z3 = _mm256_loadu_pd(&zin[2*((size_t)26*Ls + k)]);
        const __m256d z4 = _mm256_fmaddsub_pd(z0, _mm256_set1_pd(twp[2]), _mm256_mul_pd(_mm256_set1_pd(twp[3]), _mm256_permute_pd(z0, 0x5)));
        const __m256d z5 = _mm256_fmaddsub_pd(z1, _mm256_set1_pd(twp[18]), _mm256_mul_pd(_mm256_set1_pd(twp[19]), _mm256_permute_pd(z1, 0x5)));
        const __m256d z6 = _mm256_fmaddsub_pd(z2, _mm256_set1_pd(twp[34]), _mm256_mul_pd(_mm256_set1_pd(twp[35]), _mm256_permute_pd(z2, 0x5)));
        const __m256d z8 = _mm256_sub_pd(z4, z6);
        const __m256d z9 = _mm256_add_pd(z4, z6);
        const __m256d z7 = _mm256_fmaddsub_pd(z3, _mm256_set1_pd(twp[50]), _mm256_mul_pd(_mm256_set1_pd(twp[51]), _mm256_permute_pd(z3, 0x5)));
        const __m256d z10 = _mm256_sub_pd(z5, z7);
        const __m256d z11 = _mm256_add_pd(z5, z7);
        const __m256d z12 = _mm256_sub_pd(z9, z11);
        const __m256d z13 = _mm256_add_pd(z9, z11);
        const __m256d z15 = _mm256_fnmadd_pd(_ZW0_s, _mm256_permute_pd(z10, 0x5), z8);
        const __m256d z16 = _mm256_fmadd_pd(_ZW0_s, _mm256_permute_pd(z10, 0x5), z8);
        _mm256_storeu_pd(&S[32], z13);
        _mm256_storeu_pd(&S[36], z16);
        _mm256_storeu_pd(&S[40], z12);
        _mm256_storeu_pd(&S[44], z15);
        }
        { /* PASS 1.3: legs {a*8+3} -> S[12..15] */
        const __m256d z0 = _mm256_loadu_pd(&zin[2*((size_t)3*Ls + k)]);
        const __m256d z1 = _mm256_loadu_pd(&zin[2*((size_t)11*Ls + k)]);
        const __m256d z2 = _mm256_loadu_pd(&zin[2*((size_t)19*Ls + k)]);
        const __m256d z3 = _mm256_loadu_pd(&zin[2*((size_t)27*Ls + k)]);
        const __m256d z4 = _mm256_fmaddsub_pd(z0, _mm256_set1_pd(twp[4]), _mm256_mul_pd(_mm256_set1_pd(twp[5]), _mm256_permute_pd(z0, 0x5)));
        const __m256d z5 = _mm256_fmaddsub_pd(z1, _mm256_set1_pd(twp[20]), _mm256_mul_pd(_mm256_set1_pd(twp[21]), _mm256_permute_pd(z1, 0x5)));
        const __m256d z6 = _mm256_fmaddsub_pd(z2, _mm256_set1_pd(twp[36]), _mm256_mul_pd(_mm256_set1_pd(twp[37]), _mm256_permute_pd(z2, 0x5)));
        const __m256d z8 = _mm256_sub_pd(z4, z6);
        const __m256d z9 = _mm256_add_pd(z4, z6);
        const __m256d z7 = _mm256_fmaddsub_pd(z3, _mm256_set1_pd(twp[52]), _mm256_mul_pd(_mm256_set1_pd(twp[53]), _mm256_permute_pd(z3, 0x5)));
        const __m256d z10 = _mm256_sub_pd(z5, z7);
        const __m256d z11 = _mm256_add_pd(z5, z7);
        const __m256d z12 = _mm256_sub_pd(z9, z11);
        const __m256d z13 = _mm256_add_pd(z9, z11);
        const __m256d z15 = _mm256_fnmadd_pd(_ZW0_s, _mm256_permute_pd(z10, 0x5), z8);
        const __m256d z16 = _mm256_fmadd_pd(_ZW0_s, _mm256_permute_pd(z10, 0x5), z8);
        _mm256_storeu_pd(&S[48], z13);
        _mm256_storeu_pd(&S[52], z16);
        _mm256_storeu_pd(&S[56], z12);
        _mm256_storeu_pd(&S[60], z15);
        }
        { /* PASS 1.4: legs {a*8+4} -> S[16..19] */
        const __m256d z0 = _mm256_loadu_pd(&zin[2*((size_t)4*Ls + k)]);
        const __m256d z1 = _mm256_loadu_pd(&zin[2*((size_t)12*Ls + k)]);
        const __m256d z2 = _mm256_loadu_pd(&zin[2*((size_t)20*Ls + k)]);
        const __m256d z3 = _mm256_loadu_pd(&zin[2*((size_t)28*Ls + k)]);
        const __m256d z4 = _mm256_fmaddsub_pd(z0, _mm256_set1_pd(twp[6]), _mm256_mul_pd(_mm256_set1_pd(twp[7]), _mm256_permute_pd(z0, 0x5)));
        const __m256d z5 = _mm256_fmaddsub_pd(z1, _mm256_set1_pd(twp[22]), _mm256_mul_pd(_mm256_set1_pd(twp[23]), _mm256_permute_pd(z1, 0x5)));
        const __m256d z6 = _mm256_fmaddsub_pd(z2, _mm256_set1_pd(twp[38]), _mm256_mul_pd(_mm256_set1_pd(twp[39]), _mm256_permute_pd(z2, 0x5)));
        const __m256d z8 = _mm256_sub_pd(z4, z6);
        const __m256d z9 = _mm256_add_pd(z4, z6);
        const __m256d z7 = _mm256_fmaddsub_pd(z3, _mm256_set1_pd(twp[54]), _mm256_mul_pd(_mm256_set1_pd(twp[55]), _mm256_permute_pd(z3, 0x5)));
        const __m256d z10 = _mm256_sub_pd(z5, z7);
        const __m256d z11 = _mm256_add_pd(z5, z7);
        const __m256d z12 = _mm256_sub_pd(z9, z11);
        const __m256d z13 = _mm256_add_pd(z9, z11);
        const __m256d z15 = _mm256_fnmadd_pd(_ZW0_s, _mm256_permute_pd(z10, 0x5), z8);
        const __m256d z16 = _mm256_fmadd_pd(_ZW0_s, _mm256_permute_pd(z10, 0x5), z8);
        _mm256_storeu_pd(&S[64], z13);
        _mm256_storeu_pd(&S[68], z16);
        _mm256_storeu_pd(&S[72], z12);
        _mm256_storeu_pd(&S[76], z15);
        }
        { /* PASS 1.5: legs {a*8+5} -> S[20..23] */
        const __m256d z0 = _mm256_loadu_pd(&zin[2*((size_t)5*Ls + k)]);
        const __m256d z1 = _mm256_loadu_pd(&zin[2*((size_t)13*Ls + k)]);
        const __m256d z2 = _mm256_loadu_pd(&zin[2*((size_t)21*Ls + k)]);
        const __m256d z3 = _mm256_loadu_pd(&zin[2*((size_t)29*Ls + k)]);
        const __m256d z4 = _mm256_fmaddsub_pd(z0, _mm256_set1_pd(twp[8]), _mm256_mul_pd(_mm256_set1_pd(twp[9]), _mm256_permute_pd(z0, 0x5)));
        const __m256d z5 = _mm256_fmaddsub_pd(z1, _mm256_set1_pd(twp[24]), _mm256_mul_pd(_mm256_set1_pd(twp[25]), _mm256_permute_pd(z1, 0x5)));
        const __m256d z6 = _mm256_fmaddsub_pd(z2, _mm256_set1_pd(twp[40]), _mm256_mul_pd(_mm256_set1_pd(twp[41]), _mm256_permute_pd(z2, 0x5)));
        const __m256d z8 = _mm256_sub_pd(z4, z6);
        const __m256d z9 = _mm256_add_pd(z4, z6);
        const __m256d z7 = _mm256_fmaddsub_pd(z3, _mm256_set1_pd(twp[56]), _mm256_mul_pd(_mm256_set1_pd(twp[57]), _mm256_permute_pd(z3, 0x5)));
        const __m256d z10 = _mm256_sub_pd(z5, z7);
        const __m256d z11 = _mm256_add_pd(z5, z7);
        const __m256d z12 = _mm256_sub_pd(z9, z11);
        const __m256d z13 = _mm256_add_pd(z9, z11);
        const __m256d z15 = _mm256_fnmadd_pd(_ZW0_s, _mm256_permute_pd(z10, 0x5), z8);
        const __m256d z16 = _mm256_fmadd_pd(_ZW0_s, _mm256_permute_pd(z10, 0x5), z8);
        _mm256_storeu_pd(&S[80], z13);
        _mm256_storeu_pd(&S[84], z16);
        _mm256_storeu_pd(&S[88], z12);
        _mm256_storeu_pd(&S[92], z15);
        }
        { /* PASS 1.6: legs {a*8+6} -> S[24..27] */
        const __m256d z0 = _mm256_loadu_pd(&zin[2*((size_t)6*Ls + k)]);
        const __m256d z1 = _mm256_loadu_pd(&zin[2*((size_t)14*Ls + k)]);
        const __m256d z2 = _mm256_loadu_pd(&zin[2*((size_t)22*Ls + k)]);
        const __m256d z3 = _mm256_loadu_pd(&zin[2*((size_t)30*Ls + k)]);
        const __m256d z4 = _mm256_fmaddsub_pd(z0, _mm256_set1_pd(twp[10]), _mm256_mul_pd(_mm256_set1_pd(twp[11]), _mm256_permute_pd(z0, 0x5)));
        const __m256d z5 = _mm256_fmaddsub_pd(z1, _mm256_set1_pd(twp[26]), _mm256_mul_pd(_mm256_set1_pd(twp[27]), _mm256_permute_pd(z1, 0x5)));
        const __m256d z6 = _mm256_fmaddsub_pd(z2, _mm256_set1_pd(twp[42]), _mm256_mul_pd(_mm256_set1_pd(twp[43]), _mm256_permute_pd(z2, 0x5)));
        const __m256d z8 = _mm256_sub_pd(z4, z6);
        const __m256d z9 = _mm256_add_pd(z4, z6);
        const __m256d z7 = _mm256_fmaddsub_pd(z3, _mm256_set1_pd(twp[58]), _mm256_mul_pd(_mm256_set1_pd(twp[59]), _mm256_permute_pd(z3, 0x5)));
        const __m256d z10 = _mm256_sub_pd(z5, z7);
        const __m256d z11 = _mm256_add_pd(z5, z7);
        const __m256d z12 = _mm256_sub_pd(z9, z11);
        const __m256d z13 = _mm256_add_pd(z9, z11);
        const __m256d z15 = _mm256_fnmadd_pd(_ZW0_s, _mm256_permute_pd(z10, 0x5), z8);
        const __m256d z16 = _mm256_fmadd_pd(_ZW0_s, _mm256_permute_pd(z10, 0x5), z8);
        _mm256_storeu_pd(&S[96], z13);
        _mm256_storeu_pd(&S[100], z16);
        _mm256_storeu_pd(&S[104], z12);
        _mm256_storeu_pd(&S[108], z15);
        }
        { /* PASS 1.7: legs {a*8+7} -> S[28..31] */
        const __m256d z0 = _mm256_loadu_pd(&zin[2*((size_t)7*Ls + k)]);
        const __m256d z1 = _mm256_loadu_pd(&zin[2*((size_t)15*Ls + k)]);
        const __m256d z2 = _mm256_loadu_pd(&zin[2*((size_t)23*Ls + k)]);
        const __m256d z3 = _mm256_loadu_pd(&zin[2*((size_t)31*Ls + k)]);
        const __m256d z4 = _mm256_fmaddsub_pd(z0, _mm256_set1_pd(twp[12]), _mm256_mul_pd(_mm256_set1_pd(twp[13]), _mm256_permute_pd(z0, 0x5)));
        const __m256d z5 = _mm256_fmaddsub_pd(z1, _mm256_set1_pd(twp[28]), _mm256_mul_pd(_mm256_set1_pd(twp[29]), _mm256_permute_pd(z1, 0x5)));
        const __m256d z6 = _mm256_fmaddsub_pd(z2, _mm256_set1_pd(twp[44]), _mm256_mul_pd(_mm256_set1_pd(twp[45]), _mm256_permute_pd(z2, 0x5)));
        const __m256d z8 = _mm256_sub_pd(z4, z6);
        const __m256d z9 = _mm256_add_pd(z4, z6);
        const __m256d z7 = _mm256_fmaddsub_pd(z3, _mm256_set1_pd(twp[60]), _mm256_mul_pd(_mm256_set1_pd(twp[61]), _mm256_permute_pd(z3, 0x5)));
        const __m256d z10 = _mm256_sub_pd(z5, z7);
        const __m256d z11 = _mm256_add_pd(z5, z7);
        const __m256d z12 = _mm256_sub_pd(z9, z11);
        const __m256d z13 = _mm256_add_pd(z9, z11);
        const __m256d z15 = _mm256_fnmadd_pd(_ZW0_s, _mm256_permute_pd(z10, 0x5), z8);
        const __m256d z16 = _mm256_fmadd_pd(_ZW0_s, _mm256_permute_pd(z10, 0x5), z8);
        _mm256_storeu_pd(&S[112], z13);
        _mm256_storeu_pd(&S[116], z16);
        _mm256_storeu_pd(&S[120], z12);
        _mm256_storeu_pd(&S[124], z15);
        }
        { /* PASS 2.0: S[i*4+0] -> X[0 + 4*k2] */
        const __m256d z0 = _mm256_loadu_pd(&S[0]);
        const __m256d z1 = _mm256_loadu_pd(&S[16]);
        const __m256d z2 = _mm256_loadu_pd(&S[32]);
        const __m256d z3 = _mm256_loadu_pd(&S[48]);
        const __m256d z4 = _mm256_loadu_pd(&S[64]);
        const __m256d z5 = _mm256_loadu_pd(&S[80]);
        const __m256d z6 = _mm256_loadu_pd(&S[96]);
        const __m256d z7 = _mm256_loadu_pd(&S[112]);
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
        _mm256_storeu_pd(&zout[2*((size_t)0*OLs + k)], z27);
        _mm256_storeu_pd(&zout[2*((size_t)4*OLs + k)], z31);
        _mm256_storeu_pd(&zout[2*((size_t)8*OLs + k)], z34);
        _mm256_storeu_pd(&zout[2*((size_t)12*OLs + k)], z38);
        _mm256_storeu_pd(&zout[2*((size_t)16*OLs + k)], z26);
        _mm256_storeu_pd(&zout[2*((size_t)20*OLs + k)], z30);
        _mm256_storeu_pd(&zout[2*((size_t)24*OLs + k)], z33);
        _mm256_storeu_pd(&zout[2*((size_t)28*OLs + k)], z37);
        }
        { /* PASS 2.1: S[i*4+1] -> X[1 + 4*k2] */
        const __m256d z0 = _mm256_loadu_pd(&S[4]);
        const __m256d z1 = _mm256_loadu_pd(&S[20]);
        const __m256d z2 = _mm256_loadu_pd(&S[36]);
        const __m256d z3 = _mm256_loadu_pd(&S[52]);
        const __m256d z4 = _mm256_loadu_pd(&S[68]);
        const __m256d z5 = _mm256_loadu_pd(&S[84]);
        const __m256d z6 = _mm256_loadu_pd(&S[100]);
        const __m256d z7 = _mm256_loadu_pd(&S[116]);
        const __m256d z8 = _mm256_fmadd_pd(_ZW1_c, z1, _mm256_mul_pd(_ZW1_s, _mm256_permute_pd(z1, 0x5)));
        const __m256d z9 = _mm256_fmadd_pd(_ZW2_c, z2, _mm256_mul_pd(_ZW2_s, _mm256_permute_pd(z2, 0x5)));
        const __m256d z10 = _mm256_fmadd_pd(_ZW3_c, z3, _mm256_mul_pd(_ZW3_s, _mm256_permute_pd(z3, 0x5)));
        const __m256d z11 = _mm256_fmadd_pd(_ZW4_c, z4, _mm256_mul_pd(_ZW4_s, _mm256_permute_pd(z4, 0x5)));
        const __m256d z15 = _mm256_sub_pd(z0, z11);
        const __m256d z16 = _mm256_add_pd(z0, z11);
        const __m256d z12 = _mm256_fmadd_pd(_ZW5_c, z5, _mm256_mul_pd(_ZW5_s, _mm256_permute_pd(z5, 0x5)));
        const __m256d z24 = _mm256_sub_pd(z8, z12);
        const __m256d z25 = _mm256_add_pd(z8, z12);
        const __m256d z13 = _mm256_fmadd_pd(_ZW6_c, z6, _mm256_mul_pd(_ZW6_s, _mm256_permute_pd(z6, 0x5)));
        const __m256d z17 = _mm256_sub_pd(z9, z13);
        const __m256d z18 = _mm256_add_pd(z9, z13);
        const __m256d z19 = _mm256_sub_pd(z16, z18);
        const __m256d z20 = _mm256_add_pd(z16, z18);
        const __m256d z22 = _mm256_fnmadd_pd(_ZW0_s, _mm256_permute_pd(z17, 0x5), z15);
        const __m256d z23 = _mm256_fmadd_pd(_ZW0_s, _mm256_permute_pd(z17, 0x5), z15);
        const __m256d z14 = _mm256_fmadd_pd(_ZW7_c, z7, _mm256_mul_pd(_ZW7_s, _mm256_permute_pd(z7, 0x5)));
        const __m256d z26 = _mm256_sub_pd(z10, z14);
        const __m256d z27 = _mm256_add_pd(z10, z14);
        const __m256d z31 = _mm256_fnmadd_pd(_ZW0_s, _mm256_permute_pd(z26, 0x5), z24);
        const __m256d z32 = _mm256_fmadd_pd(_ZW0_s, _mm256_permute_pd(z26, 0x5), z24);
        const __m256d z28 = _mm256_sub_pd(z25, z27);
        const __m256d z42 = _mm256_xor_pd(_mm256_permute_pd(z31, 0x5), _M_RE);
        const __m256d z29 = _mm256_add_pd(z25, z27);
        const __m256d z33 = _mm256_sub_pd(z20, z29);
        const __m256d z34 = _mm256_add_pd(z20, z29);
        const __m256d z40 = _mm256_fnmadd_pd(_ZW0_s, _mm256_permute_pd(z28, 0x5), z19);
        const __m256d z41 = _mm256_fmadd_pd(_ZW0_s, _mm256_permute_pd(z28, 0x5), z19);
        const __m256d z36 = _mm256_fmadd_pd(_ZW0_s, _mm256_permute_pd(z32, 0x5), z32);
        const __m256d z37 = _mm256_fnmadd_pd(_mm256_set1_pd(0.70710678118654757), z36, z23);
        const __m256d z38 = _mm256_fmadd_pd(_mm256_set1_pd(0.70710678118654757), z36, z23);
        const __m256d z43 = _mm256_sub_pd(z42, z31);
        const __m256d z44 = _mm256_fnmadd_pd(_mm256_set1_pd(0.70710678118654757), z43, z22);
        const __m256d z45 = _mm256_fmadd_pd(_mm256_set1_pd(0.70710678118654757), z43, z22);
        _mm256_storeu_pd(&zout[2*((size_t)1*OLs + k)], z34);
        _mm256_storeu_pd(&zout[2*((size_t)5*OLs + k)], z38);
        _mm256_storeu_pd(&zout[2*((size_t)9*OLs + k)], z41);
        _mm256_storeu_pd(&zout[2*((size_t)13*OLs + k)], z45);
        _mm256_storeu_pd(&zout[2*((size_t)17*OLs + k)], z33);
        _mm256_storeu_pd(&zout[2*((size_t)21*OLs + k)], z37);
        _mm256_storeu_pd(&zout[2*((size_t)25*OLs + k)], z40);
        _mm256_storeu_pd(&zout[2*((size_t)29*OLs + k)], z44);
        }
        { /* PASS 2.2: S[i*4+2] -> X[2 + 4*k2] */
        const __m256d z0 = _mm256_loadu_pd(&S[8]);
        const __m256d z1 = _mm256_loadu_pd(&S[24]);
        const __m256d z2 = _mm256_loadu_pd(&S[40]);
        const __m256d z3 = _mm256_loadu_pd(&S[56]);
        const __m256d z4 = _mm256_loadu_pd(&S[72]);
        const __m256d z5 = _mm256_loadu_pd(&S[88]);
        const __m256d z6 = _mm256_loadu_pd(&S[104]);
        const __m256d z7 = _mm256_loadu_pd(&S[120]);
        const __m256d z8 = _mm256_fmadd_pd(_ZW2_c, z1, _mm256_mul_pd(_ZW2_s, _mm256_permute_pd(z1, 0x5)));
        const __m256d z9 = _mm256_fmadd_pd(_ZW4_c, z2, _mm256_mul_pd(_ZW4_s, _mm256_permute_pd(z2, 0x5)));
        const __m256d z10 = _mm256_fmadd_pd(_ZW6_c, z3, _mm256_mul_pd(_ZW6_s, _mm256_permute_pd(z3, 0x5)));
        const __m256d z15 = _mm256_fnmadd_pd(_ZW0_s, _mm256_permute_pd(z4, 0x5), z0);
        const __m256d z16 = _mm256_fmadd_pd(_ZW0_s, _mm256_permute_pd(z4, 0x5), z0);
        const __m256d z12 = _mm256_fmadd_pd(_ZW8_c, z5, _mm256_mul_pd(_ZW8_s, _mm256_permute_pd(z5, 0x5)));
        const __m256d z24 = _mm256_sub_pd(z8, z12);
        const __m256d z25 = _mm256_add_pd(z8, z12);
        const __m256d z13 = _mm256_fmadd_pd(_ZW9_c, z6, _mm256_mul_pd(_ZW9_s, _mm256_permute_pd(z6, 0x5)));
        const __m256d z17 = _mm256_sub_pd(z9, z13);
        const __m256d z18 = _mm256_add_pd(z9, z13);
        const __m256d z19 = _mm256_sub_pd(z16, z18);
        const __m256d z20 = _mm256_add_pd(z16, z18);
        const __m256d z22 = _mm256_fnmadd_pd(_ZW0_s, _mm256_permute_pd(z17, 0x5), z15);
        const __m256d z23 = _mm256_fmadd_pd(_ZW0_s, _mm256_permute_pd(z17, 0x5), z15);
        const __m256d z14 = _mm256_fmadd_pd(_ZW10_c, z7, _mm256_mul_pd(_ZW10_s, _mm256_permute_pd(z7, 0x5)));
        const __m256d z26 = _mm256_sub_pd(z10, z14);
        const __m256d z27 = _mm256_add_pd(z10, z14);
        const __m256d z31 = _mm256_fnmadd_pd(_ZW0_s, _mm256_permute_pd(z26, 0x5), z24);
        const __m256d z32 = _mm256_fmadd_pd(_ZW0_s, _mm256_permute_pd(z26, 0x5), z24);
        const __m256d z28 = _mm256_sub_pd(z25, z27);
        const __m256d z42 = _mm256_xor_pd(_mm256_permute_pd(z31, 0x5), _M_RE);
        const __m256d z29 = _mm256_add_pd(z25, z27);
        const __m256d z33 = _mm256_sub_pd(z20, z29);
        const __m256d z34 = _mm256_add_pd(z20, z29);
        const __m256d z40 = _mm256_fnmadd_pd(_ZW0_s, _mm256_permute_pd(z28, 0x5), z19);
        const __m256d z41 = _mm256_fmadd_pd(_ZW0_s, _mm256_permute_pd(z28, 0x5), z19);
        const __m256d z36 = _mm256_fmadd_pd(_ZW0_s, _mm256_permute_pd(z32, 0x5), z32);
        const __m256d z37 = _mm256_fnmadd_pd(_mm256_set1_pd(0.70710678118654757), z36, z23);
        const __m256d z38 = _mm256_fmadd_pd(_mm256_set1_pd(0.70710678118654757), z36, z23);
        const __m256d z43 = _mm256_sub_pd(z42, z31);
        const __m256d z44 = _mm256_fnmadd_pd(_mm256_set1_pd(0.70710678118654757), z43, z22);
        const __m256d z45 = _mm256_fmadd_pd(_mm256_set1_pd(0.70710678118654757), z43, z22);
        _mm256_storeu_pd(&zout[2*((size_t)2*OLs + k)], z34);
        _mm256_storeu_pd(&zout[2*((size_t)6*OLs + k)], z38);
        _mm256_storeu_pd(&zout[2*((size_t)10*OLs + k)], z41);
        _mm256_storeu_pd(&zout[2*((size_t)14*OLs + k)], z45);
        _mm256_storeu_pd(&zout[2*((size_t)18*OLs + k)], z33);
        _mm256_storeu_pd(&zout[2*((size_t)22*OLs + k)], z37);
        _mm256_storeu_pd(&zout[2*((size_t)26*OLs + k)], z40);
        _mm256_storeu_pd(&zout[2*((size_t)30*OLs + k)], z44);
        }
        { /* PASS 2.3: S[i*4+3] -> X[3 + 4*k2] */
        const __m256d z0 = _mm256_loadu_pd(&S[12]);
        const __m256d z1 = _mm256_loadu_pd(&S[28]);
        const __m256d z2 = _mm256_loadu_pd(&S[44]);
        const __m256d z3 = _mm256_loadu_pd(&S[60]);
        const __m256d z4 = _mm256_loadu_pd(&S[76]);
        const __m256d z5 = _mm256_loadu_pd(&S[92]);
        const __m256d z6 = _mm256_loadu_pd(&S[108]);
        const __m256d z7 = _mm256_loadu_pd(&S[124]);
        const __m256d z8 = _mm256_fmadd_pd(_ZW3_c, z1, _mm256_mul_pd(_ZW3_s, _mm256_permute_pd(z1, 0x5)));
        const __m256d z9 = _mm256_fmadd_pd(_ZW6_c, z2, _mm256_mul_pd(_ZW6_s, _mm256_permute_pd(z2, 0x5)));
        const __m256d z10 = _mm256_fmadd_pd(_ZW11_c, z3, _mm256_mul_pd(_ZW11_s, _mm256_permute_pd(z3, 0x5)));
        const __m256d z11 = _mm256_fmadd_pd(_ZW9_c, z4, _mm256_mul_pd(_ZW9_s, _mm256_permute_pd(z4, 0x5)));
        const __m256d z15 = _mm256_sub_pd(z0, z11);
        const __m256d z16 = _mm256_add_pd(z0, z11);
        const __m256d z12 = _mm256_fmadd_pd(_ZW12_c, z5, _mm256_mul_pd(_ZW12_s, _mm256_permute_pd(z5, 0x5)));
        const __m256d z24 = _mm256_sub_pd(z8, z12);
        const __m256d z25 = _mm256_add_pd(z8, z12);
        const __m256d z13 = _mm256_fmadd_pd(_ZW13_c, z6, _mm256_mul_pd(_ZW13_s, _mm256_permute_pd(z6, 0x5)));
        const __m256d z17 = _mm256_sub_pd(z9, z13);
        const __m256d z18 = _mm256_add_pd(z9, z13);
        const __m256d z19 = _mm256_sub_pd(z16, z18);
        const __m256d z20 = _mm256_add_pd(z16, z18);
        const __m256d z22 = _mm256_fnmadd_pd(_ZW0_s, _mm256_permute_pd(z17, 0x5), z15);
        const __m256d z23 = _mm256_fmadd_pd(_ZW0_s, _mm256_permute_pd(z17, 0x5), z15);
        const __m256d z14 = _mm256_fmadd_pd(_ZW14_c, z7, _mm256_mul_pd(_ZW14_s, _mm256_permute_pd(z7, 0x5)));
        const __m256d z26 = _mm256_sub_pd(z10, z14);
        const __m256d z27 = _mm256_add_pd(z10, z14);
        const __m256d z31 = _mm256_fnmadd_pd(_ZW0_s, _mm256_permute_pd(z26, 0x5), z24);
        const __m256d z32 = _mm256_fmadd_pd(_ZW0_s, _mm256_permute_pd(z26, 0x5), z24);
        const __m256d z28 = _mm256_sub_pd(z25, z27);
        const __m256d z42 = _mm256_xor_pd(_mm256_permute_pd(z31, 0x5), _M_RE);
        const __m256d z29 = _mm256_add_pd(z25, z27);
        const __m256d z33 = _mm256_sub_pd(z20, z29);
        const __m256d z34 = _mm256_add_pd(z20, z29);
        const __m256d z40 = _mm256_fnmadd_pd(_ZW0_s, _mm256_permute_pd(z28, 0x5), z19);
        const __m256d z41 = _mm256_fmadd_pd(_ZW0_s, _mm256_permute_pd(z28, 0x5), z19);
        const __m256d z36 = _mm256_fmadd_pd(_ZW0_s, _mm256_permute_pd(z32, 0x5), z32);
        const __m256d z37 = _mm256_fnmadd_pd(_mm256_set1_pd(0.70710678118654757), z36, z23);
        const __m256d z38 = _mm256_fmadd_pd(_mm256_set1_pd(0.70710678118654757), z36, z23);
        const __m256d z43 = _mm256_sub_pd(z42, z31);
        const __m256d z44 = _mm256_fnmadd_pd(_mm256_set1_pd(0.70710678118654757), z43, z22);
        const __m256d z45 = _mm256_fmadd_pd(_mm256_set1_pd(0.70710678118654757), z43, z22);
        _mm256_storeu_pd(&zout[2*((size_t)3*OLs + k)], z34);
        _mm256_storeu_pd(&zout[2*((size_t)7*OLs + k)], z38);
        _mm256_storeu_pd(&zout[2*((size_t)11*OLs + k)], z41);
        _mm256_storeu_pd(&zout[2*((size_t)15*OLs + k)], z45);
        _mm256_storeu_pd(&zout[2*((size_t)19*OLs + k)], z33);
        _mm256_storeu_pd(&zout[2*((size_t)23*OLs + k)], z37);
        _mm256_storeu_pd(&zout[2*((size_t)27*OLs + k)], z40);
        _mm256_storeu_pd(&zout[2*((size_t)31*OLs + k)], z44);
        }
    }
    /* odd-count tail: same DAG at VEX-128, one complex per iteration */
    for (; k < count; ++k) {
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
        const __m128d z19 = _mm_loadu_pd(&zin[2*((size_t)10*Ls + k)]);
        const __m128d z21 = _mm_loadu_pd(&zin[2*((size_t)11*Ls + k)]);
        const __m128d z23 = _mm_loadu_pd(&zin[2*((size_t)12*Ls + k)]);
        const __m128d z25 = _mm_loadu_pd(&zin[2*((size_t)13*Ls + k)]);
        const __m128d z27 = _mm_loadu_pd(&zin[2*((size_t)14*Ls + k)]);
        const __m128d z29 = _mm_loadu_pd(&zin[2*((size_t)15*Ls + k)]);
        const __m128d z31 = _mm_loadu_pd(&zin[2*((size_t)16*Ls + k)]);
        const __m128d z33 = _mm_loadu_pd(&zin[2*((size_t)17*Ls + k)]);
        const __m128d z35 = _mm_loadu_pd(&zin[2*((size_t)18*Ls + k)]);
        const __m128d z37 = _mm_loadu_pd(&zin[2*((size_t)19*Ls + k)]);
        const __m128d z39 = _mm_loadu_pd(&zin[2*((size_t)20*Ls + k)]);
        const __m128d z41 = _mm_loadu_pd(&zin[2*((size_t)21*Ls + k)]);
        const __m128d z43 = _mm_loadu_pd(&zin[2*((size_t)22*Ls + k)]);
        const __m128d z45 = _mm_loadu_pd(&zin[2*((size_t)23*Ls + k)]);
        const __m128d z47 = _mm_loadu_pd(&zin[2*((size_t)24*Ls + k)]);
        const __m128d z49 = _mm_loadu_pd(&zin[2*((size_t)25*Ls + k)]);
        const __m128d z51 = _mm_loadu_pd(&zin[2*((size_t)26*Ls + k)]);
        const __m128d z53 = _mm_loadu_pd(&zin[2*((size_t)27*Ls + k)]);
        const __m128d z55 = _mm_loadu_pd(&zin[2*((size_t)28*Ls + k)]);
        const __m128d z57 = _mm_loadu_pd(&zin[2*((size_t)29*Ls + k)]);
        const __m128d z59 = _mm_loadu_pd(&zin[2*((size_t)30*Ls + k)]);
        const __m128d z61 = _mm_loadu_pd(&zin[2*((size_t)31*Ls + k)]);
        const __m128d z2 = _mm_fmaddsub_pd(z1, _mm_set1_pd(twp[0]), _mm_mul_pd(_mm_set1_pd(twp[1]), _mm_permute_pd(z1, 0x1)));
        const __m128d z4 = _mm_fmaddsub_pd(z3, _mm_set1_pd(twp[2]), _mm_mul_pd(_mm_set1_pd(twp[3]), _mm_permute_pd(z3, 0x1)));
        const __m128d z6 = _mm_fmaddsub_pd(z5, _mm_set1_pd(twp[4]), _mm_mul_pd(_mm_set1_pd(twp[5]), _mm_permute_pd(z5, 0x1)));
        const __m128d z8 = _mm_fmaddsub_pd(z7, _mm_set1_pd(twp[6]), _mm_mul_pd(_mm_set1_pd(twp[7]), _mm_permute_pd(z7, 0x1)));
        const __m128d z10 = _mm_fmaddsub_pd(z9, _mm_set1_pd(twp[8]), _mm_mul_pd(_mm_set1_pd(twp[9]), _mm_permute_pd(z9, 0x1)));
        const __m128d z12 = _mm_fmaddsub_pd(z11, _mm_set1_pd(twp[10]), _mm_mul_pd(_mm_set1_pd(twp[11]), _mm_permute_pd(z11, 0x1)));
        const __m128d z14 = _mm_fmaddsub_pd(z13, _mm_set1_pd(twp[12]), _mm_mul_pd(_mm_set1_pd(twp[13]), _mm_permute_pd(z13, 0x1)));
        const __m128d z16 = _mm_fmaddsub_pd(z15, _mm_set1_pd(twp[14]), _mm_mul_pd(_mm_set1_pd(twp[15]), _mm_permute_pd(z15, 0x1)));
        const __m128d z18 = _mm_fmaddsub_pd(z17, _mm_set1_pd(twp[16]), _mm_mul_pd(_mm_set1_pd(twp[17]), _mm_permute_pd(z17, 0x1)));
        const __m128d z20 = _mm_fmaddsub_pd(z19, _mm_set1_pd(twp[18]), _mm_mul_pd(_mm_set1_pd(twp[19]), _mm_permute_pd(z19, 0x1)));
        const __m128d z22 = _mm_fmaddsub_pd(z21, _mm_set1_pd(twp[20]), _mm_mul_pd(_mm_set1_pd(twp[21]), _mm_permute_pd(z21, 0x1)));
        const __m128d z24 = _mm_fmaddsub_pd(z23, _mm_set1_pd(twp[22]), _mm_mul_pd(_mm_set1_pd(twp[23]), _mm_permute_pd(z23, 0x1)));
        const __m128d z26 = _mm_fmaddsub_pd(z25, _mm_set1_pd(twp[24]), _mm_mul_pd(_mm_set1_pd(twp[25]), _mm_permute_pd(z25, 0x1)));
        const __m128d z28 = _mm_fmaddsub_pd(z27, _mm_set1_pd(twp[26]), _mm_mul_pd(_mm_set1_pd(twp[27]), _mm_permute_pd(z27, 0x1)));
        const __m128d z30 = _mm_fmaddsub_pd(z29, _mm_set1_pd(twp[28]), _mm_mul_pd(_mm_set1_pd(twp[29]), _mm_permute_pd(z29, 0x1)));
        const __m128d z32 = _mm_fmaddsub_pd(z31, _mm_set1_pd(twp[30]), _mm_mul_pd(_mm_set1_pd(twp[31]), _mm_permute_pd(z31, 0x1)));
        const __m128d z63 = _mm_sub_pd(z0, z32);
        const __m128d z64 = _mm_add_pd(z0, z32);
        const __m128d z34 = _mm_fmaddsub_pd(z33, _mm_set1_pd(twp[32]), _mm_mul_pd(_mm_set1_pd(twp[33]), _mm_permute_pd(z33, 0x1)));
        const __m128d z151 = _mm_add_pd(z2, z34);
        const __m128d z150 = _mm_sub_pd(z2, z34);
        const __m128d z36 = _mm_fmaddsub_pd(z35, _mm_set1_pd(twp[34]), _mm_mul_pd(_mm_set1_pd(twp[35]), _mm_permute_pd(z35, 0x1)));
        const __m128d z95 = _mm_add_pd(z4, z36);
        const __m128d z94 = _mm_sub_pd(z4, z36);
        const __m128d z38 = _mm_fmaddsub_pd(z37, _mm_set1_pd(twp[36]), _mm_mul_pd(_mm_set1_pd(twp[37]), _mm_permute_pd(z37, 0x1)));
        const __m128d z182 = _mm_add_pd(z6, z38);
        const __m128d z181 = _mm_sub_pd(z6, z38);
        const __m128d z40 = _mm_fmaddsub_pd(z39, _mm_set1_pd(twp[38]), _mm_mul_pd(_mm_set1_pd(twp[39]), _mm_permute_pd(z39, 0x1)));
        const __m128d z72 = _mm_sub_pd(z8, z40);
        const __m128d z73 = _mm_add_pd(z8, z40);
        const __m128d z42 = _mm_fmaddsub_pd(z41, _mm_set1_pd(twp[40]), _mm_mul_pd(_mm_set1_pd(twp[41]), _mm_permute_pd(z41, 0x1)));
        const __m128d z159 = _mm_sub_pd(z10, z42);
        const __m128d z160 = _mm_add_pd(z10, z42);
        const __m128d z44 = _mm_fmaddsub_pd(z43, _mm_set1_pd(twp[42]), _mm_mul_pd(_mm_set1_pd(twp[43]), _mm_permute_pd(z43, 0x1)));
        const __m128d z103 = _mm_sub_pd(z12, z44);
        const __m128d z104 = _mm_add_pd(z12, z44);
        const __m128d z46 = _mm_fmaddsub_pd(z45, _mm_set1_pd(twp[44]), _mm_mul_pd(_mm_set1_pd(twp[45]), _mm_permute_pd(z45, 0x1)));
        const __m128d z190 = _mm_sub_pd(z14, z46);
        const __m128d z191 = _mm_add_pd(z14, z46);
        const __m128d z48 = _mm_fmaddsub_pd(z47, _mm_set1_pd(twp[46]), _mm_mul_pd(_mm_set1_pd(twp[47]), _mm_permute_pd(z47, 0x1)));
        const __m128d z65 = _mm_sub_pd(z16, z48);
        const __m128d z66 = _mm_add_pd(z16, z48);
        const __m128d z67 = _mm_sub_pd(z64, z66);
        const __m128d z68 = _mm_add_pd(z64, z66);
        const __m128d z70 = _mm_fnmadd_pd(_ZW15_s, _mm_permute_pd(z65, 0x1), z63);
        const __m128d z71 = _mm_fmadd_pd(_ZW15_s, _mm_permute_pd(z65, 0x1), z63);
        const __m128d z50 = _mm_fmaddsub_pd(z49, _mm_set1_pd(twp[48]), _mm_mul_pd(_mm_set1_pd(twp[49]), _mm_permute_pd(z49, 0x1)));
        const __m128d z152 = _mm_sub_pd(z18, z50);
        const __m128d z153 = _mm_add_pd(z18, z50);
        const __m128d z155 = _mm_add_pd(z151, z153);
        const __m128d z154 = _mm_sub_pd(z151, z153);
        const __m128d z157 = _mm_fnmadd_pd(_ZW15_s, _mm_permute_pd(z152, 0x1), z150);
        const __m128d z158 = _mm_fmadd_pd(_ZW15_s, _mm_permute_pd(z152, 0x1), z150);
        const __m128d z52 = _mm_fmaddsub_pd(z51, _mm_set1_pd(twp[50]), _mm_mul_pd(_mm_set1_pd(twp[51]), _mm_permute_pd(z51, 0x1)));
        const __m128d z96 = _mm_sub_pd(z20, z52);
        const __m128d z97 = _mm_add_pd(z20, z52);
        const __m128d z98 = _mm_sub_pd(z95, z97);
        const __m128d z99 = _mm_add_pd(z95, z97);
        const __m128d z101 = _mm_fnmadd_pd(_ZW15_s, _mm_permute_pd(z96, 0x1), z94);
        const __m128d z102 = _mm_fmadd_pd(_ZW15_s, _mm_permute_pd(z96, 0x1), z94);
        const __m128d z54 = _mm_fmaddsub_pd(z53, _mm_set1_pd(twp[52]), _mm_mul_pd(_mm_set1_pd(twp[53]), _mm_permute_pd(z53, 0x1)));
        const __m128d z183 = _mm_sub_pd(z22, z54);
        const __m128d z184 = _mm_add_pd(z22, z54);
        const __m128d z185 = _mm_sub_pd(z182, z184);
        const __m128d z186 = _mm_add_pd(z182, z184);
        const __m128d z188 = _mm_fnmadd_pd(_ZW15_s, _mm_permute_pd(z183, 0x1), z181);
        const __m128d z189 = _mm_fmadd_pd(_ZW15_s, _mm_permute_pd(z183, 0x1), z181);
        const __m128d z56 = _mm_fmaddsub_pd(z55, _mm_set1_pd(twp[54]), _mm_mul_pd(_mm_set1_pd(twp[55]), _mm_permute_pd(z55, 0x1)));
        const __m128d z74 = _mm_sub_pd(z24, z56);
        const __m128d z75 = _mm_add_pd(z24, z56);
        const __m128d z79 = _mm_fnmadd_pd(_ZW15_s, _mm_permute_pd(z74, 0x1), z72);
        const __m128d z80 = _mm_fmadd_pd(_ZW15_s, _mm_permute_pd(z74, 0x1), z72);
        const __m128d z76 = _mm_sub_pd(z73, z75);
        const __m128d z90 = _mm_xor_pd(_mm_permute_pd(z79, 0x1), _M_RE_n);
        const __m128d z77 = _mm_add_pd(z73, z75);
        const __m128d z84 = _mm_fmadd_pd(_ZW15_s, _mm_permute_pd(z80, 0x1), z80);
        const __m128d z91 = _mm_sub_pd(z90, z79);
        const __m128d z81 = _mm_sub_pd(z68, z77);
        const __m128d z82 = _mm_add_pd(z68, z77);
        const __m128d z85 = _mm_fnmadd_pd(_mm_set1_pd(0.70710678118654757), z84, z71);
        const __m128d z86 = _mm_fmadd_pd(_mm_set1_pd(0.70710678118654757), z84, z71);
        const __m128d z88 = _mm_fnmadd_pd(_ZW15_s, _mm_permute_pd(z76, 0x1), z67);
        const __m128d z89 = _mm_fmadd_pd(_ZW15_s, _mm_permute_pd(z76, 0x1), z67);
        const __m128d z92 = _mm_fnmadd_pd(_mm_set1_pd(0.70710678118654757), z91, z70);
        const __m128d z93 = _mm_fmadd_pd(_mm_set1_pd(0.70710678118654757), z91, z70);
        const __m128d z58 = _mm_fmaddsub_pd(z57, _mm_set1_pd(twp[56]), _mm_mul_pd(_mm_set1_pd(twp[57]), _mm_permute_pd(z57, 0x1)));
        const __m128d z161 = _mm_sub_pd(z26, z58);
        const __m128d z162 = _mm_add_pd(z26, z58);
        const __m128d z166 = _mm_fnmadd_pd(_ZW15_s, _mm_permute_pd(z161, 0x1), z159);
        const __m128d z167 = _mm_fmadd_pd(_ZW15_s, _mm_permute_pd(z161, 0x1), z159);
        const __m128d z163 = _mm_sub_pd(z160, z162);
        const __m128d z164 = _mm_add_pd(z160, z162);
        const __m128d z177 = _mm_xor_pd(_mm_permute_pd(z166, 0x1), _M_RE_n);
        const __m128d z168 = _mm_sub_pd(z155, z164);
        const __m128d z171 = _mm_fmadd_pd(_ZW15_s, _mm_permute_pd(z167, 0x1), z167);
        const __m128d z178 = _mm_sub_pd(z177, z166);
        const __m128d z169 = _mm_add_pd(z155, z164);
        const __m128d z172 = _mm_fnmadd_pd(_mm_set1_pd(0.70710678118654757), z171, z158);
        const __m128d z173 = _mm_fmadd_pd(_mm_set1_pd(0.70710678118654757), z171, z158);
        const __m128d z175 = _mm_fnmadd_pd(_ZW15_s, _mm_permute_pd(z163, 0x1), z154);
        const __m128d z176 = _mm_fmadd_pd(_ZW15_s, _mm_permute_pd(z163, 0x1), z154);
        const __m128d z179 = _mm_fnmadd_pd(_mm_set1_pd(0.70710678118654757), z178, z157);
        const __m128d z180 = _mm_fmadd_pd(_mm_set1_pd(0.70710678118654757), z178, z157);
        const __m128d z60 = _mm_fmaddsub_pd(z59, _mm_set1_pd(twp[58]), _mm_mul_pd(_mm_set1_pd(twp[59]), _mm_permute_pd(z59, 0x1)));
        const __m128d z105 = _mm_sub_pd(z28, z60);
        const __m128d z106 = _mm_add_pd(z28, z60);
        const __m128d z107 = _mm_sub_pd(z104, z106);
        const __m128d z110 = _mm_fnmadd_pd(_ZW15_s, _mm_permute_pd(z105, 0x1), z103);
        const __m128d z111 = _mm_fmadd_pd(_ZW15_s, _mm_permute_pd(z105, 0x1), z103);
        const __m128d z121 = _mm_xor_pd(_mm_permute_pd(z110, 0x1), _M_RE_n);
        const __m128d z108 = _mm_add_pd(z104, z106);
        const __m128d z115 = _mm_fmadd_pd(_ZW15_s, _mm_permute_pd(z111, 0x1), z111);
        const __m128d z119 = _mm_fnmadd_pd(_ZW15_s, _mm_permute_pd(z107, 0x1), z98);
        const __m128d z120 = _mm_fmadd_pd(_ZW15_s, _mm_permute_pd(z107, 0x1), z98);
        const __m128d z122 = _mm_sub_pd(z121, z110);
        const __m128d z112 = _mm_sub_pd(z99, z108);
        const __m128d z116 = _mm_fnmadd_pd(_mm_set1_pd(0.70710678118654757), z115, z102);
        const __m128d z117 = _mm_fmadd_pd(_mm_set1_pd(0.70710678118654757), z115, z102);
        const __m128d z123 = _mm_fnmadd_pd(_mm_set1_pd(0.70710678118654757), z122, z101);
        const __m128d z124 = _mm_fmadd_pd(_mm_set1_pd(0.70710678118654757), z122, z101);
        const __m128d z143 = _mm_xor_pd(_mm_permute_pd(z119, 0x1), _M_RE_n);
        const __m128d z113 = _mm_add_pd(z99, z108);
        const __m128d z127 = _mm_fmadd_pd(_ZW16_c, z117, _mm_mul_pd(_ZW16_s, _mm_permute_pd(z117, 0x1)));
        const __m128d z134 = _mm_fmadd_pd(_ZW17_c, z124, _mm_mul_pd(_ZW17_s, _mm_permute_pd(z124, 0x1)));
        const __m128d z140 = _mm_fmadd_pd(_ZW18_c, z116, _mm_mul_pd(_ZW18_s, _mm_permute_pd(z116, 0x1)));
        const __m128d z147 = _mm_fmadd_pd(_ZW19_c, z123, _mm_mul_pd(_ZW19_s, _mm_permute_pd(z123, 0x1)));
        const __m128d z131 = _mm_fmadd_pd(_ZW15_s, _mm_permute_pd(z120, 0x1), z120);
        const __m128d z144 = _mm_sub_pd(z143, z119);
        const __m128d z125 = _mm_sub_pd(z82, z113);
        const __m128d z126 = _mm_add_pd(z82, z113);
        const __m128d z128 = _mm_sub_pd(z86, z127);
        const __m128d z129 = _mm_add_pd(z86, z127);
        const __m128d z132 = _mm_fnmadd_pd(_mm_set1_pd(0.70710678118654757), z131, z89);
        const __m128d z133 = _mm_fmadd_pd(_mm_set1_pd(0.70710678118654757), z131, z89);
        const __m128d z135 = _mm_sub_pd(z93, z134);
        const __m128d z136 = _mm_add_pd(z93, z134);
        const __m128d z138 = _mm_fnmadd_pd(_ZW15_s, _mm_permute_pd(z112, 0x1), z81);
        const __m128d z139 = _mm_fmadd_pd(_ZW15_s, _mm_permute_pd(z112, 0x1), z81);
        const __m128d z141 = _mm_sub_pd(z85, z140);
        const __m128d z142 = _mm_add_pd(z85, z140);
        const __m128d z145 = _mm_fnmadd_pd(_mm_set1_pd(0.70710678118654757), z144, z88);
        const __m128d z146 = _mm_fmadd_pd(_mm_set1_pd(0.70710678118654757), z144, z88);
        const __m128d z148 = _mm_sub_pd(z92, z147);
        const __m128d z149 = _mm_add_pd(z92, z147);
        const __m128d z62 = _mm_fmaddsub_pd(z61, _mm_set1_pd(twp[60]), _mm_mul_pd(_mm_set1_pd(twp[61]), _mm_permute_pd(z61, 0x1)));
        const __m128d z192 = _mm_sub_pd(z30, z62);
        const __m128d z193 = _mm_add_pd(z30, z62);
        const __m128d z194 = _mm_sub_pd(z191, z193);
        const __m128d z197 = _mm_fnmadd_pd(_ZW15_s, _mm_permute_pd(z192, 0x1), z190);
        const __m128d z198 = _mm_fmadd_pd(_ZW15_s, _mm_permute_pd(z192, 0x1), z190);
        const __m128d z195 = _mm_add_pd(z191, z193);
        const __m128d z208 = _mm_xor_pd(_mm_permute_pd(z197, 0x1), _M_RE_n);
        const __m128d z199 = _mm_sub_pd(z186, z195);
        const __m128d z202 = _mm_fmadd_pd(_ZW15_s, _mm_permute_pd(z198, 0x1), z198);
        const __m128d z206 = _mm_fnmadd_pd(_ZW15_s, _mm_permute_pd(z194, 0x1), z185);
        const __m128d z207 = _mm_fmadd_pd(_ZW15_s, _mm_permute_pd(z194, 0x1), z185);
        const __m128d z209 = _mm_sub_pd(z208, z197);
        const __m128d z203 = _mm_fnmadd_pd(_mm_set1_pd(0.70710678118654757), z202, z189);
        const __m128d z204 = _mm_fmadd_pd(_mm_set1_pd(0.70710678118654757), z202, z189);
        const __m128d z210 = _mm_fnmadd_pd(_mm_set1_pd(0.70710678118654757), z209, z188);
        const __m128d z211 = _mm_fmadd_pd(_mm_set1_pd(0.70710678118654757), z209, z188);
        const __m128d z230 = _mm_xor_pd(_mm_permute_pd(z206, 0x1), _M_RE_n);
        const __m128d z200 = _mm_add_pd(z186, z195);
        const __m128d z214 = _mm_fmadd_pd(_ZW16_c, z204, _mm_mul_pd(_ZW16_s, _mm_permute_pd(z204, 0x1)));
        const __m128d z221 = _mm_fmadd_pd(_ZW17_c, z211, _mm_mul_pd(_ZW17_s, _mm_permute_pd(z211, 0x1)));
        const __m128d z227 = _mm_fmadd_pd(_ZW18_c, z203, _mm_mul_pd(_ZW18_s, _mm_permute_pd(z203, 0x1)));
        const __m128d z234 = _mm_fmadd_pd(_ZW19_c, z210, _mm_mul_pd(_ZW19_s, _mm_permute_pd(z210, 0x1)));
        const __m128d z218 = _mm_fmadd_pd(_ZW15_s, _mm_permute_pd(z207, 0x1), z207);
        const __m128d z225 = _mm_fnmadd_pd(_ZW15_s, _mm_permute_pd(z199, 0x1), z168);
        const __m128d z226 = _mm_fmadd_pd(_ZW15_s, _mm_permute_pd(z199, 0x1), z168);
        const __m128d z231 = _mm_sub_pd(z230, z206);
        const __m128d z212 = _mm_sub_pd(z169, z200);
        const __m128d z215 = _mm_sub_pd(z173, z214);
        const __m128d z216 = _mm_add_pd(z173, z214);
        const __m128d z219 = _mm_fnmadd_pd(_mm_set1_pd(0.70710678118654757), z218, z176);
        const __m128d z220 = _mm_fmadd_pd(_mm_set1_pd(0.70710678118654757), z218, z176);
        const __m128d z222 = _mm_sub_pd(z180, z221);
        const __m128d z223 = _mm_add_pd(z180, z221);
        const __m128d z228 = _mm_sub_pd(z172, z227);
        const __m128d z229 = _mm_add_pd(z172, z227);
        const __m128d z232 = _mm_fnmadd_pd(_mm_set1_pd(0.70710678118654757), z231, z175);
        const __m128d z233 = _mm_fmadd_pd(_mm_set1_pd(0.70710678118654757), z231, z175);
        const __m128d z235 = _mm_sub_pd(z179, z234);
        const __m128d z236 = _mm_add_pd(z179, z234);
        const __m128d z273 = _mm_xor_pd(_mm_permute_pd(z225, 0x1), _M_RE_n);
        const __m128d z213 = _mm_add_pd(z169, z200);
        const __m128d z237 = _mm_sub_pd(z126, z213);
        const __m128d z238 = _mm_add_pd(z126, z213);
        const __m128d z239 = _mm_fmadd_pd(_ZW20_c, z216, _mm_mul_pd(_ZW20_s, _mm_permute_pd(z216, 0x1)));
        const __m128d z240 = _mm_sub_pd(z129, z239);
        const __m128d z241 = _mm_add_pd(z129, z239);
        const __m128d z242 = _mm_fmadd_pd(_ZW16_c, z220, _mm_mul_pd(_ZW16_s, _mm_permute_pd(z220, 0x1)));
        const __m128d z243 = _mm_sub_pd(z133, z242);
        const __m128d z244 = _mm_add_pd(z133, z242);
        const __m128d z245 = _mm_fmadd_pd(_ZW21_c, z223, _mm_mul_pd(_ZW21_s, _mm_permute_pd(z223, 0x1)));
        const __m128d z246 = _mm_sub_pd(z136, z245);
        const __m128d z247 = _mm_add_pd(z136, z245);
        const __m128d z252 = _mm_fmadd_pd(_ZW22_c, z229, _mm_mul_pd(_ZW22_s, _mm_permute_pd(z229, 0x1)));
        const __m128d z253 = _mm_sub_pd(z142, z252);
        const __m128d z254 = _mm_add_pd(z142, z252);
        const __m128d z255 = _mm_fmadd_pd(_ZW17_c, z233, _mm_mul_pd(_ZW17_s, _mm_permute_pd(z233, 0x1)));
        const __m128d z256 = _mm_sub_pd(z146, z255);
        const __m128d z257 = _mm_add_pd(z146, z255);
        const __m128d z258 = _mm_fmadd_pd(_ZW23_c, z236, _mm_mul_pd(_ZW23_s, _mm_permute_pd(z236, 0x1)));
        const __m128d z259 = _mm_sub_pd(z149, z258);
        const __m128d z260 = _mm_add_pd(z149, z258);
        const __m128d z262 = _mm_fnmadd_pd(_ZW15_s, _mm_permute_pd(z212, 0x1), z125);
        const __m128d z263 = _mm_fmadd_pd(_ZW15_s, _mm_permute_pd(z212, 0x1), z125);
        const __m128d z264 = _mm_fmadd_pd(_ZW24_c, z215, _mm_mul_pd(_ZW24_s, _mm_permute_pd(z215, 0x1)));
        const __m128d z265 = _mm_sub_pd(z128, z264);
        const __m128d z266 = _mm_add_pd(z128, z264);
        const __m128d z267 = _mm_fmadd_pd(_ZW18_c, z219, _mm_mul_pd(_ZW18_s, _mm_permute_pd(z219, 0x1)));
        const __m128d z268 = _mm_sub_pd(z132, z267);
        const __m128d z269 = _mm_add_pd(z132, z267);
        const __m128d z270 = _mm_fmadd_pd(_ZW25_c, z222, _mm_mul_pd(_ZW25_s, _mm_permute_pd(z222, 0x1)));
        const __m128d z271 = _mm_sub_pd(z135, z270);
        const __m128d z272 = _mm_add_pd(z135, z270);
        const __m128d z277 = _mm_fmadd_pd(_ZW26_c, z228, _mm_mul_pd(_ZW26_s, _mm_permute_pd(z228, 0x1)));
        const __m128d z278 = _mm_sub_pd(z141, z277);
        const __m128d z279 = _mm_add_pd(z141, z277);
        const __m128d z280 = _mm_fmadd_pd(_ZW19_c, z232, _mm_mul_pd(_ZW19_s, _mm_permute_pd(z232, 0x1)));
        const __m128d z281 = _mm_sub_pd(z145, z280);
        const __m128d z282 = _mm_add_pd(z145, z280);
        const __m128d z283 = _mm_fmadd_pd(_ZW27_c, z235, _mm_mul_pd(_ZW27_s, _mm_permute_pd(z235, 0x1)));
        const __m128d z284 = _mm_sub_pd(z148, z283);
        const __m128d z285 = _mm_add_pd(z148, z283);
        const __m128d z249 = _mm_fmadd_pd(_ZW15_s, _mm_permute_pd(z226, 0x1), z226);
        const __m128d z250 = _mm_fnmadd_pd(_mm_set1_pd(0.70710678118654757), z249, z139);
        const __m128d z251 = _mm_fmadd_pd(_mm_set1_pd(0.70710678118654757), z249, z139);
        const __m128d z274 = _mm_sub_pd(z273, z225);
        const __m128d z275 = _mm_fnmadd_pd(_mm_set1_pd(0.70710678118654757), z274, z138);
        const __m128d z276 = _mm_fmadd_pd(_mm_set1_pd(0.70710678118654757), z274, z138);
        _mm_storeu_pd(&zout[2*((size_t)0*OLs + k)], z238);
        _mm_storeu_pd(&zout[2*((size_t)1*OLs + k)], z241);
        _mm_storeu_pd(&zout[2*((size_t)2*OLs + k)], z244);
        _mm_storeu_pd(&zout[2*((size_t)3*OLs + k)], z247);
        _mm_storeu_pd(&zout[2*((size_t)4*OLs + k)], z251);
        _mm_storeu_pd(&zout[2*((size_t)5*OLs + k)], z254);
        _mm_storeu_pd(&zout[2*((size_t)6*OLs + k)], z257);
        _mm_storeu_pd(&zout[2*((size_t)7*OLs + k)], z260);
        _mm_storeu_pd(&zout[2*((size_t)8*OLs + k)], z263);
        _mm_storeu_pd(&zout[2*((size_t)9*OLs + k)], z266);
        _mm_storeu_pd(&zout[2*((size_t)10*OLs + k)], z269);
        _mm_storeu_pd(&zout[2*((size_t)11*OLs + k)], z272);
        _mm_storeu_pd(&zout[2*((size_t)12*OLs + k)], z276);
        _mm_storeu_pd(&zout[2*((size_t)13*OLs + k)], z279);
        _mm_storeu_pd(&zout[2*((size_t)14*OLs + k)], z282);
        _mm_storeu_pd(&zout[2*((size_t)15*OLs + k)], z285);
        _mm_storeu_pd(&zout[2*((size_t)16*OLs + k)], z237);
        _mm_storeu_pd(&zout[2*((size_t)17*OLs + k)], z240);
        _mm_storeu_pd(&zout[2*((size_t)18*OLs + k)], z243);
        _mm_storeu_pd(&zout[2*((size_t)19*OLs + k)], z246);
        _mm_storeu_pd(&zout[2*((size_t)20*OLs + k)], z250);
        _mm_storeu_pd(&zout[2*((size_t)21*OLs + k)], z253);
        _mm_storeu_pd(&zout[2*((size_t)22*OLs + k)], z256);
        _mm_storeu_pd(&zout[2*((size_t)23*OLs + k)], z259);
        _mm_storeu_pd(&zout[2*((size_t)24*OLs + k)], z262);
        _mm_storeu_pd(&zout[2*((size_t)25*OLs + k)], z265);
        _mm_storeu_pd(&zout[2*((size_t)26*OLs + k)], z268);
        _mm_storeu_pd(&zout[2*((size_t)27*OLs + k)], z271);
        _mm_storeu_pd(&zout[2*((size_t)28*OLs + k)], z275);
        _mm_storeu_pd(&zout[2*((size_t)29*OLs + k)], z278);
        _mm_storeu_pd(&zout[2*((size_t)30*OLs + k)], z281);
        _mm_storeu_pd(&zout[2*((size_t)31*OLs + k)], z284);
    }
    twp += 62;
    zin += 2 * Gs;
    zout += 2 * Gs;
    }
}
