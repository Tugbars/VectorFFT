/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix32_z_n1cb84h_fwd_avx2 - a 32-point forward DFT down the columns of a plane, without
 * twiddles.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   For each of `count` adjacent columns k of a plane whose rows are Ls apart: the forward DFT of
 *   the 32 values zin[2*(l*Ls + k)], l = 0..31. Output p of column k goes to zout[2*(p*OLs + k)].
 *   No twiddle table: tw_re and tw_im are not used. The stage works in place: zout may be zin.
 *   Any count of at least 1. The main loop takes 2 columns for each iteration; what it leaves:
 *   the last column in 128-bit vectors, with the same passes.
 *   Blocked, 8 x 4: the kernel takes its transform in two passes inside itself. Pass 1 runs 8
 *   transforms of 4 points, each on the legs of one residue modulo 8, and parks their results in
 *   the array S[] on its stack; pass 2 runs the 4 transforms of 8 points across them, and stores.
 *   A pass holds at most 8 values, where a body of one pass holds 32 and the compiler moves the
 *   excess to and from the stack.
 *   The stores to the plane leave as two 128-bit halves. On a plane with an odd number of columns
 *   in a row, a 256-bit store of two columns crosses a cache line on every other row; a 128-bit
 *   store of one complex value never does.
 *
 * Figures, one iteration of the main loop: 2 columns
 *   register width         256 bits (ymm): 4 doubles in a register, 16 registers
 *   arithmetic             212: 106 add/sub, 20 mul, 82 fused multiply-add, 4 sign flips
 *   shuffles               102
 *   loads / stores         64 / 96
 *   values alive at once   10 at most, in the order written
 *   stack, GCC 16.2 -O3    37 stores, 25 reads (whole function, widest registers, S[] included)
 *
 * Made by
 *   gen_radix.exe 32 --cil-n1c --cil-blocked --cil-split 8.4 --cil-form-tag --cil-st128 --isa avx2 --uarch raptor_lake_avx2 --emit-c
 */
#include <immintrin.h>
#include <stddef.h>

static const __m256d _M_IM = { 0.0, -0.0, 0.0, -0.0 };  /* negate im lanes: x*(-i) */
static const __m128d _M_IM_n = { 0.0, -0.0 };  /* tail twin */
static const __m256d _ZW0_c = { 1, 1, 1, 1 };
static const __m256d _ZW0_s = { -1, 1, -1, 1 };
static const __m256d _ZW1_c = { 0.98078528040323043, 0.98078528040323043, 0.98078528040323043, 0.98078528040323043 };
static const __m256d _ZW1_s = { 0.19509032201612825, -0.19509032201612825, 0.19509032201612825, -0.19509032201612825 };
static const __m256d _ZW10_c = { -0.92387953251128674, -0.92387953251128674, -0.92387953251128674, -0.92387953251128674 };
static const __m256d _ZW10_s = { 0.38268343236508989, -0.38268343236508989, 0.38268343236508989, -0.38268343236508989 };
static const __m256d _ZW11_c = { -0.19509032201612819, -0.19509032201612819, -0.19509032201612819, -0.19509032201612819 };
static const __m256d _ZW11_s = { 0.98078528040323043, -0.98078528040323043, 0.98078528040323043, -0.98078528040323043 };
static const __m256d _ZW12_c = { -0.98078528040323043, -0.98078528040323043, -0.98078528040323043, -0.98078528040323043 };
static const __m256d _ZW12_s = { 0.19509032201612861, -0.19509032201612861, 0.19509032201612861, -0.19509032201612861 };
static const __m256d _ZW13_c = { -0.92387953251128685, -0.92387953251128685, -0.92387953251128685, -0.92387953251128685 };
static const __m256d _ZW13_s = { -0.38268343236508967, 0.38268343236508967, -0.38268343236508967, 0.38268343236508967 };
static const __m256d _ZW14_c = { -0.55557023301960218, -0.55557023301960218, -0.55557023301960218, -0.55557023301960218 };
static const __m256d _ZW14_s = { -0.83146961230254524, 0.83146961230254524, -0.83146961230254524, 0.83146961230254524 };
static const __m128d _ZW15_c = { 1, 1 };
static const __m128d _ZW15_s = { -1, 1 };
static const __m128d _ZW16_c = { 0.98078528040323043, 0.98078528040323043 };
static const __m128d _ZW16_s = { 0.19509032201612825, -0.19509032201612825 };
static const __m128d _ZW17_c = { 0.92387953251128674, 0.92387953251128674 };
static const __m128d _ZW17_s = { 0.38268343236508978, -0.38268343236508978 };
static const __m128d _ZW18_c = { 0.83146961230254524, 0.83146961230254524 };
static const __m128d _ZW18_s = { 0.55557023301960218, -0.55557023301960218 };
static const __m128d _ZW19_c = { 0.70710678118654757, 0.70710678118654757 };
static const __m128d _ZW19_s = { 0.70710678118654746, -0.70710678118654746 };
static const __m256d _ZW2_c = { 0.92387953251128674, 0.92387953251128674, 0.92387953251128674, 0.92387953251128674 };
static const __m256d _ZW2_s = { 0.38268343236508978, -0.38268343236508978, 0.38268343236508978, -0.38268343236508978 };
static const __m128d _ZW20_c = { 0.55557023301960229, 0.55557023301960229 };
static const __m128d _ZW20_s = { 0.83146961230254524, -0.83146961230254524 };
static const __m128d _ZW21_c = { 0.38268343236508984, 0.38268343236508984 };
static const __m128d _ZW21_s = { 0.92387953251128674, -0.92387953251128674 };
static const __m128d _ZW22_c = { 0.19509032201612833, 0.19509032201612833 };
static const __m128d _ZW22_s = { 0.98078528040323043, -0.98078528040323043 };
static const __m128d _ZW23_c = { -0.38268343236508973, -0.38268343236508973 };
static const __m128d _ZW23_s = { 0.92387953251128674, -0.92387953251128674 };
static const __m128d _ZW24_c = { -0.70710678118654746, -0.70710678118654746 };
static const __m128d _ZW24_s = { 0.70710678118654757, -0.70710678118654757 };
static const __m128d _ZW25_c = { -0.92387953251128674, -0.92387953251128674 };
static const __m128d _ZW25_s = { 0.38268343236508989, -0.38268343236508989 };
static const __m128d _ZW26_c = { -0.19509032201612819, -0.19509032201612819 };
static const __m128d _ZW26_s = { 0.98078528040323043, -0.98078528040323043 };
static const __m128d _ZW27_c = { -0.98078528040323043, -0.98078528040323043 };
static const __m128d _ZW27_s = { 0.19509032201612861, -0.19509032201612861 };
static const __m128d _ZW28_c = { -0.92387953251128685, -0.92387953251128685 };
static const __m128d _ZW28_s = { -0.38268343236508967, 0.38268343236508967 };
static const __m128d _ZW29_c = { -0.55557023301960218, -0.55557023301960218 };
static const __m128d _ZW29_s = { -0.83146961230254524, 0.83146961230254524 };
static const __m256d _ZW3_c = { 0.83146961230254524, 0.83146961230254524, 0.83146961230254524, 0.83146961230254524 };
static const __m256d _ZW3_s = { 0.55557023301960218, -0.55557023301960218, 0.55557023301960218, -0.55557023301960218 };
static const __m256d _ZW4_c = { 0.70710678118654757, 0.70710678118654757, 0.70710678118654757, 0.70710678118654757 };
static const __m256d _ZW4_s = { 0.70710678118654746, -0.70710678118654746, 0.70710678118654746, -0.70710678118654746 };
static const __m256d _ZW5_c = { 0.55557023301960229, 0.55557023301960229, 0.55557023301960229, 0.55557023301960229 };
static const __m256d _ZW5_s = { 0.83146961230254524, -0.83146961230254524, 0.83146961230254524, -0.83146961230254524 };
static const __m256d _ZW6_c = { 0.38268343236508984, 0.38268343236508984, 0.38268343236508984, 0.38268343236508984 };
static const __m256d _ZW6_s = { 0.92387953251128674, -0.92387953251128674, 0.92387953251128674, -0.92387953251128674 };
static const __m256d _ZW7_c = { 0.19509032201612833, 0.19509032201612833, 0.19509032201612833, 0.19509032201612833 };
static const __m256d _ZW7_s = { 0.98078528040323043, -0.98078528040323043, 0.98078528040323043, -0.98078528040323043 };
static const __m256d _ZW8_c = { -0.38268343236508973, -0.38268343236508973, -0.38268343236508973, -0.38268343236508973 };
static const __m256d _ZW8_s = { 0.92387953251128674, -0.92387953251128674, 0.92387953251128674, -0.92387953251128674 };
static const __m256d _ZW9_c = { -0.70710678118654746, -0.70710678118654746, -0.70710678118654746, -0.70710678118654746 };
static const __m256d _ZW9_s = { 0.70710678118654757, -0.70710678118654757, 0.70710678118654757, -0.70710678118654757 };

__attribute__((target("avx2,fma")))
void radix32_z_n1cb84h_fwd_avx2(
    const double *            zin,
    const double *            zin_unused,
    double       *            zout,
    double       *            zout_unused,
    const double * tw_re, const double * tw_im,
    size_t Ls, size_t Gs, size_t OLs, size_t OGs, size_t count)
{
    (void)zin_unused; (void)zout_unused; (void)tw_im; (void)Gs; (void)OGs; (void)tw_re;
    double S[128];  /* half-DFT spill: function-scope, L1-hot across iterations */
    size_t k = 0;
    for (; k + 2 <= count; k += 2) {
        { /* PASS 1.0: legs {a*8+0} -> S[0..3] */
        const __m256d z0 = _mm256_loadu_pd(&zin[2*((size_t)0*Ls + k)]);
        const __m256d z1 = _mm256_loadu_pd(&zin[2*((size_t)8*Ls + k)]);
        const __m256d z2 = _mm256_loadu_pd(&zin[2*((size_t)16*Ls + k)]);
        const __m256d z3 = _mm256_loadu_pd(&zin[2*((size_t)24*Ls + k)]);
        const __m256d z4 = _mm256_sub_pd(z0, z2);
        const __m256d z5 = _mm256_add_pd(z0, z2);
        const __m256d z6 = _mm256_sub_pd(z1, z3);
        const __m256d z7 = _mm256_add_pd(z1, z3);
        const __m256d z8 = _mm256_sub_pd(z5, z7);
        const __m256d z9 = _mm256_add_pd(z5, z7);
        const __m256d z11 = _mm256_fmadd_pd(_ZW0_s, _mm256_permute_pd(z6, 0x5), z4);
        const __m256d z12 = _mm256_fnmadd_pd(_ZW0_s, _mm256_permute_pd(z6, 0x5), z4);
        _mm256_storeu_pd(&S[0], z9);
        _mm256_storeu_pd(&S[4], z12);
        _mm256_storeu_pd(&S[8], z8);
        _mm256_storeu_pd(&S[12], z11);
        }
        { /* PASS 1.1: legs {a*8+1} -> S[4..7] */
        const __m256d z0 = _mm256_loadu_pd(&zin[2*((size_t)1*Ls + k)]);
        const __m256d z1 = _mm256_loadu_pd(&zin[2*((size_t)9*Ls + k)]);
        const __m256d z2 = _mm256_loadu_pd(&zin[2*((size_t)17*Ls + k)]);
        const __m256d z3 = _mm256_loadu_pd(&zin[2*((size_t)25*Ls + k)]);
        const __m256d z4 = _mm256_sub_pd(z0, z2);
        const __m256d z5 = _mm256_add_pd(z0, z2);
        const __m256d z6 = _mm256_sub_pd(z1, z3);
        const __m256d z7 = _mm256_add_pd(z1, z3);
        const __m256d z8 = _mm256_sub_pd(z5, z7);
        const __m256d z9 = _mm256_add_pd(z5, z7);
        const __m256d z11 = _mm256_fmadd_pd(_ZW0_s, _mm256_permute_pd(z6, 0x5), z4);
        const __m256d z12 = _mm256_fnmadd_pd(_ZW0_s, _mm256_permute_pd(z6, 0x5), z4);
        _mm256_storeu_pd(&S[16], z9);
        _mm256_storeu_pd(&S[20], z12);
        _mm256_storeu_pd(&S[24], z8);
        _mm256_storeu_pd(&S[28], z11);
        }
        { /* PASS 1.2: legs {a*8+2} -> S[8..11] */
        const __m256d z0 = _mm256_loadu_pd(&zin[2*((size_t)2*Ls + k)]);
        const __m256d z1 = _mm256_loadu_pd(&zin[2*((size_t)10*Ls + k)]);
        const __m256d z2 = _mm256_loadu_pd(&zin[2*((size_t)18*Ls + k)]);
        const __m256d z3 = _mm256_loadu_pd(&zin[2*((size_t)26*Ls + k)]);
        const __m256d z4 = _mm256_sub_pd(z0, z2);
        const __m256d z5 = _mm256_add_pd(z0, z2);
        const __m256d z6 = _mm256_sub_pd(z1, z3);
        const __m256d z7 = _mm256_add_pd(z1, z3);
        const __m256d z8 = _mm256_sub_pd(z5, z7);
        const __m256d z9 = _mm256_add_pd(z5, z7);
        const __m256d z11 = _mm256_fmadd_pd(_ZW0_s, _mm256_permute_pd(z6, 0x5), z4);
        const __m256d z12 = _mm256_fnmadd_pd(_ZW0_s, _mm256_permute_pd(z6, 0x5), z4);
        _mm256_storeu_pd(&S[32], z9);
        _mm256_storeu_pd(&S[36], z12);
        _mm256_storeu_pd(&S[40], z8);
        _mm256_storeu_pd(&S[44], z11);
        }
        { /* PASS 1.3: legs {a*8+3} -> S[12..15] */
        const __m256d z0 = _mm256_loadu_pd(&zin[2*((size_t)3*Ls + k)]);
        const __m256d z1 = _mm256_loadu_pd(&zin[2*((size_t)11*Ls + k)]);
        const __m256d z2 = _mm256_loadu_pd(&zin[2*((size_t)19*Ls + k)]);
        const __m256d z3 = _mm256_loadu_pd(&zin[2*((size_t)27*Ls + k)]);
        const __m256d z4 = _mm256_sub_pd(z0, z2);
        const __m256d z5 = _mm256_add_pd(z0, z2);
        const __m256d z6 = _mm256_sub_pd(z1, z3);
        const __m256d z7 = _mm256_add_pd(z1, z3);
        const __m256d z8 = _mm256_sub_pd(z5, z7);
        const __m256d z9 = _mm256_add_pd(z5, z7);
        const __m256d z11 = _mm256_fmadd_pd(_ZW0_s, _mm256_permute_pd(z6, 0x5), z4);
        const __m256d z12 = _mm256_fnmadd_pd(_ZW0_s, _mm256_permute_pd(z6, 0x5), z4);
        _mm256_storeu_pd(&S[48], z9);
        _mm256_storeu_pd(&S[52], z12);
        _mm256_storeu_pd(&S[56], z8);
        _mm256_storeu_pd(&S[60], z11);
        }
        { /* PASS 1.4: legs {a*8+4} -> S[16..19] */
        const __m256d z0 = _mm256_loadu_pd(&zin[2*((size_t)4*Ls + k)]);
        const __m256d z1 = _mm256_loadu_pd(&zin[2*((size_t)12*Ls + k)]);
        const __m256d z2 = _mm256_loadu_pd(&zin[2*((size_t)20*Ls + k)]);
        const __m256d z3 = _mm256_loadu_pd(&zin[2*((size_t)28*Ls + k)]);
        const __m256d z4 = _mm256_sub_pd(z0, z2);
        const __m256d z5 = _mm256_add_pd(z0, z2);
        const __m256d z6 = _mm256_sub_pd(z1, z3);
        const __m256d z7 = _mm256_add_pd(z1, z3);
        const __m256d z8 = _mm256_sub_pd(z5, z7);
        const __m256d z9 = _mm256_add_pd(z5, z7);
        const __m256d z11 = _mm256_fmadd_pd(_ZW0_s, _mm256_permute_pd(z6, 0x5), z4);
        const __m256d z12 = _mm256_fnmadd_pd(_ZW0_s, _mm256_permute_pd(z6, 0x5), z4);
        _mm256_storeu_pd(&S[64], z9);
        _mm256_storeu_pd(&S[68], z12);
        _mm256_storeu_pd(&S[72], z8);
        _mm256_storeu_pd(&S[76], z11);
        }
        { /* PASS 1.5: legs {a*8+5} -> S[20..23] */
        const __m256d z0 = _mm256_loadu_pd(&zin[2*((size_t)5*Ls + k)]);
        const __m256d z1 = _mm256_loadu_pd(&zin[2*((size_t)13*Ls + k)]);
        const __m256d z2 = _mm256_loadu_pd(&zin[2*((size_t)21*Ls + k)]);
        const __m256d z3 = _mm256_loadu_pd(&zin[2*((size_t)29*Ls + k)]);
        const __m256d z4 = _mm256_sub_pd(z0, z2);
        const __m256d z5 = _mm256_add_pd(z0, z2);
        const __m256d z6 = _mm256_sub_pd(z1, z3);
        const __m256d z7 = _mm256_add_pd(z1, z3);
        const __m256d z8 = _mm256_sub_pd(z5, z7);
        const __m256d z9 = _mm256_add_pd(z5, z7);
        const __m256d z11 = _mm256_fmadd_pd(_ZW0_s, _mm256_permute_pd(z6, 0x5), z4);
        const __m256d z12 = _mm256_fnmadd_pd(_ZW0_s, _mm256_permute_pd(z6, 0x5), z4);
        _mm256_storeu_pd(&S[80], z9);
        _mm256_storeu_pd(&S[84], z12);
        _mm256_storeu_pd(&S[88], z8);
        _mm256_storeu_pd(&S[92], z11);
        }
        { /* PASS 1.6: legs {a*8+6} -> S[24..27] */
        const __m256d z0 = _mm256_loadu_pd(&zin[2*((size_t)6*Ls + k)]);
        const __m256d z1 = _mm256_loadu_pd(&zin[2*((size_t)14*Ls + k)]);
        const __m256d z2 = _mm256_loadu_pd(&zin[2*((size_t)22*Ls + k)]);
        const __m256d z3 = _mm256_loadu_pd(&zin[2*((size_t)30*Ls + k)]);
        const __m256d z4 = _mm256_sub_pd(z0, z2);
        const __m256d z5 = _mm256_add_pd(z0, z2);
        const __m256d z6 = _mm256_sub_pd(z1, z3);
        const __m256d z7 = _mm256_add_pd(z1, z3);
        const __m256d z8 = _mm256_sub_pd(z5, z7);
        const __m256d z9 = _mm256_add_pd(z5, z7);
        const __m256d z11 = _mm256_fmadd_pd(_ZW0_s, _mm256_permute_pd(z6, 0x5), z4);
        const __m256d z12 = _mm256_fnmadd_pd(_ZW0_s, _mm256_permute_pd(z6, 0x5), z4);
        _mm256_storeu_pd(&S[96], z9);
        _mm256_storeu_pd(&S[100], z12);
        _mm256_storeu_pd(&S[104], z8);
        _mm256_storeu_pd(&S[108], z11);
        }
        { /* PASS 1.7: legs {a*8+7} -> S[28..31] */
        const __m256d z0 = _mm256_loadu_pd(&zin[2*((size_t)7*Ls + k)]);
        const __m256d z1 = _mm256_loadu_pd(&zin[2*((size_t)15*Ls + k)]);
        const __m256d z2 = _mm256_loadu_pd(&zin[2*((size_t)23*Ls + k)]);
        const __m256d z3 = _mm256_loadu_pd(&zin[2*((size_t)31*Ls + k)]);
        const __m256d z4 = _mm256_sub_pd(z0, z2);
        const __m256d z5 = _mm256_add_pd(z0, z2);
        const __m256d z6 = _mm256_sub_pd(z1, z3);
        const __m256d z7 = _mm256_add_pd(z1, z3);
        const __m256d z8 = _mm256_sub_pd(z5, z7);
        const __m256d z9 = _mm256_add_pd(z5, z7);
        const __m256d z11 = _mm256_fmadd_pd(_ZW0_s, _mm256_permute_pd(z6, 0x5), z4);
        const __m256d z12 = _mm256_fnmadd_pd(_ZW0_s, _mm256_permute_pd(z6, 0x5), z4);
        _mm256_storeu_pd(&S[112], z9);
        _mm256_storeu_pd(&S[116], z12);
        _mm256_storeu_pd(&S[120], z8);
        _mm256_storeu_pd(&S[124], z11);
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
        const __m256d z15 = _mm256_fmadd_pd(_ZW0_s, _mm256_permute_pd(z10, 0x5), z8);
        const __m256d z16 = _mm256_fnmadd_pd(_ZW0_s, _mm256_permute_pd(z10, 0x5), z8);
        const __m256d z19 = _mm256_sub_pd(z3, z7);
        const __m256d z20 = _mm256_add_pd(z3, z7);
        const __m256d z24 = _mm256_fmadd_pd(_ZW0_s, _mm256_permute_pd(z19, 0x5), z17);
        const __m256d z25 = _mm256_fnmadd_pd(_ZW0_s, _mm256_permute_pd(z19, 0x5), z17);
        const __m256d z21 = _mm256_sub_pd(z18, z20);
        const __m256d z35 = _mm256_xor_pd(_mm256_permute_pd(z24, 0x5), _M_IM);
        const __m256d z22 = _mm256_add_pd(z18, z20);
        const __m256d z26 = _mm256_sub_pd(z13, z22);
        const __m256d z27 = _mm256_add_pd(z13, z22);
        const __m256d z33 = _mm256_fmadd_pd(_ZW0_s, _mm256_permute_pd(z21, 0x5), z12);
        const __m256d z34 = _mm256_fnmadd_pd(_ZW0_s, _mm256_permute_pd(z21, 0x5), z12);
        const __m256d z29 = _mm256_fnmadd_pd(_ZW0_s, _mm256_permute_pd(z25, 0x5), z25);
        const __m256d z30 = _mm256_fnmadd_pd(_mm256_set1_pd(0.70710678118654757), z29, z16);
        const __m256d z31 = _mm256_fmadd_pd(_mm256_set1_pd(0.70710678118654757), z29, z16);
        const __m256d z36 = _mm256_sub_pd(z35, z24);
        const __m256d z37 = _mm256_fnmadd_pd(_mm256_set1_pd(0.70710678118654757), z36, z15);
        const __m256d z38 = _mm256_fmadd_pd(_mm256_set1_pd(0.70710678118654757), z36, z15);
        _mm_storeu_pd(&zout[2*((size_t)0*OLs + k)], _mm256_castpd256_pd128(z27)); _mm_storeu_pd(&zout[2*((size_t)0*OLs + k)] + 2, _mm256_extractf128_pd(z27, 1));
        _mm_storeu_pd(&zout[2*((size_t)4*OLs + k)], _mm256_castpd256_pd128(z31)); _mm_storeu_pd(&zout[2*((size_t)4*OLs + k)] + 2, _mm256_extractf128_pd(z31, 1));
        _mm_storeu_pd(&zout[2*((size_t)8*OLs + k)], _mm256_castpd256_pd128(z34)); _mm_storeu_pd(&zout[2*((size_t)8*OLs + k)] + 2, _mm256_extractf128_pd(z34, 1));
        _mm_storeu_pd(&zout[2*((size_t)12*OLs + k)], _mm256_castpd256_pd128(z38)); _mm_storeu_pd(&zout[2*((size_t)12*OLs + k)] + 2, _mm256_extractf128_pd(z38, 1));
        _mm_storeu_pd(&zout[2*((size_t)16*OLs + k)], _mm256_castpd256_pd128(z26)); _mm_storeu_pd(&zout[2*((size_t)16*OLs + k)] + 2, _mm256_extractf128_pd(z26, 1));
        _mm_storeu_pd(&zout[2*((size_t)20*OLs + k)], _mm256_castpd256_pd128(z30)); _mm_storeu_pd(&zout[2*((size_t)20*OLs + k)] + 2, _mm256_extractf128_pd(z30, 1));
        _mm_storeu_pd(&zout[2*((size_t)24*OLs + k)], _mm256_castpd256_pd128(z33)); _mm_storeu_pd(&zout[2*((size_t)24*OLs + k)] + 2, _mm256_extractf128_pd(z33, 1));
        _mm_storeu_pd(&zout[2*((size_t)28*OLs + k)], _mm256_castpd256_pd128(z37)); _mm_storeu_pd(&zout[2*((size_t)28*OLs + k)] + 2, _mm256_extractf128_pd(z37, 1));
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
        const __m256d z22 = _mm256_fmadd_pd(_ZW0_s, _mm256_permute_pd(z17, 0x5), z15);
        const __m256d z23 = _mm256_fnmadd_pd(_ZW0_s, _mm256_permute_pd(z17, 0x5), z15);
        const __m256d z14 = _mm256_fmadd_pd(_ZW7_c, z7, _mm256_mul_pd(_ZW7_s, _mm256_permute_pd(z7, 0x5)));
        const __m256d z26 = _mm256_sub_pd(z10, z14);
        const __m256d z27 = _mm256_add_pd(z10, z14);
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
        _mm_storeu_pd(&zout[2*((size_t)1*OLs + k)], _mm256_castpd256_pd128(z34)); _mm_storeu_pd(&zout[2*((size_t)1*OLs + k)] + 2, _mm256_extractf128_pd(z34, 1));
        _mm_storeu_pd(&zout[2*((size_t)5*OLs + k)], _mm256_castpd256_pd128(z38)); _mm_storeu_pd(&zout[2*((size_t)5*OLs + k)] + 2, _mm256_extractf128_pd(z38, 1));
        _mm_storeu_pd(&zout[2*((size_t)9*OLs + k)], _mm256_castpd256_pd128(z41)); _mm_storeu_pd(&zout[2*((size_t)9*OLs + k)] + 2, _mm256_extractf128_pd(z41, 1));
        _mm_storeu_pd(&zout[2*((size_t)13*OLs + k)], _mm256_castpd256_pd128(z45)); _mm_storeu_pd(&zout[2*((size_t)13*OLs + k)] + 2, _mm256_extractf128_pd(z45, 1));
        _mm_storeu_pd(&zout[2*((size_t)17*OLs + k)], _mm256_castpd256_pd128(z33)); _mm_storeu_pd(&zout[2*((size_t)17*OLs + k)] + 2, _mm256_extractf128_pd(z33, 1));
        _mm_storeu_pd(&zout[2*((size_t)21*OLs + k)], _mm256_castpd256_pd128(z37)); _mm_storeu_pd(&zout[2*((size_t)21*OLs + k)] + 2, _mm256_extractf128_pd(z37, 1));
        _mm_storeu_pd(&zout[2*((size_t)25*OLs + k)], _mm256_castpd256_pd128(z40)); _mm_storeu_pd(&zout[2*((size_t)25*OLs + k)] + 2, _mm256_extractf128_pd(z40, 1));
        _mm_storeu_pd(&zout[2*((size_t)29*OLs + k)], _mm256_castpd256_pd128(z44)); _mm_storeu_pd(&zout[2*((size_t)29*OLs + k)] + 2, _mm256_extractf128_pd(z44, 1));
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
        const __m256d z15 = _mm256_fmadd_pd(_ZW0_s, _mm256_permute_pd(z4, 0x5), z0);
        const __m256d z16 = _mm256_fnmadd_pd(_ZW0_s, _mm256_permute_pd(z4, 0x5), z0);
        const __m256d z12 = _mm256_fmadd_pd(_ZW8_c, z5, _mm256_mul_pd(_ZW8_s, _mm256_permute_pd(z5, 0x5)));
        const __m256d z24 = _mm256_sub_pd(z8, z12);
        const __m256d z25 = _mm256_add_pd(z8, z12);
        const __m256d z13 = _mm256_fmadd_pd(_ZW9_c, z6, _mm256_mul_pd(_ZW9_s, _mm256_permute_pd(z6, 0x5)));
        const __m256d z17 = _mm256_sub_pd(z9, z13);
        const __m256d z18 = _mm256_add_pd(z9, z13);
        const __m256d z19 = _mm256_sub_pd(z16, z18);
        const __m256d z20 = _mm256_add_pd(z16, z18);
        const __m256d z22 = _mm256_fmadd_pd(_ZW0_s, _mm256_permute_pd(z17, 0x5), z15);
        const __m256d z23 = _mm256_fnmadd_pd(_ZW0_s, _mm256_permute_pd(z17, 0x5), z15);
        const __m256d z14 = _mm256_fmadd_pd(_ZW10_c, z7, _mm256_mul_pd(_ZW10_s, _mm256_permute_pd(z7, 0x5)));
        const __m256d z26 = _mm256_sub_pd(z10, z14);
        const __m256d z27 = _mm256_add_pd(z10, z14);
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
        _mm_storeu_pd(&zout[2*((size_t)2*OLs + k)], _mm256_castpd256_pd128(z34)); _mm_storeu_pd(&zout[2*((size_t)2*OLs + k)] + 2, _mm256_extractf128_pd(z34, 1));
        _mm_storeu_pd(&zout[2*((size_t)6*OLs + k)], _mm256_castpd256_pd128(z38)); _mm_storeu_pd(&zout[2*((size_t)6*OLs + k)] + 2, _mm256_extractf128_pd(z38, 1));
        _mm_storeu_pd(&zout[2*((size_t)10*OLs + k)], _mm256_castpd256_pd128(z41)); _mm_storeu_pd(&zout[2*((size_t)10*OLs + k)] + 2, _mm256_extractf128_pd(z41, 1));
        _mm_storeu_pd(&zout[2*((size_t)14*OLs + k)], _mm256_castpd256_pd128(z45)); _mm_storeu_pd(&zout[2*((size_t)14*OLs + k)] + 2, _mm256_extractf128_pd(z45, 1));
        _mm_storeu_pd(&zout[2*((size_t)18*OLs + k)], _mm256_castpd256_pd128(z33)); _mm_storeu_pd(&zout[2*((size_t)18*OLs + k)] + 2, _mm256_extractf128_pd(z33, 1));
        _mm_storeu_pd(&zout[2*((size_t)22*OLs + k)], _mm256_castpd256_pd128(z37)); _mm_storeu_pd(&zout[2*((size_t)22*OLs + k)] + 2, _mm256_extractf128_pd(z37, 1));
        _mm_storeu_pd(&zout[2*((size_t)26*OLs + k)], _mm256_castpd256_pd128(z40)); _mm_storeu_pd(&zout[2*((size_t)26*OLs + k)] + 2, _mm256_extractf128_pd(z40, 1));
        _mm_storeu_pd(&zout[2*((size_t)30*OLs + k)], _mm256_castpd256_pd128(z44)); _mm_storeu_pd(&zout[2*((size_t)30*OLs + k)] + 2, _mm256_extractf128_pd(z44, 1));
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
        const __m256d z22 = _mm256_fmadd_pd(_ZW0_s, _mm256_permute_pd(z17, 0x5), z15);
        const __m256d z23 = _mm256_fnmadd_pd(_ZW0_s, _mm256_permute_pd(z17, 0x5), z15);
        const __m256d z14 = _mm256_fmadd_pd(_ZW14_c, z7, _mm256_mul_pd(_ZW14_s, _mm256_permute_pd(z7, 0x5)));
        const __m256d z26 = _mm256_sub_pd(z10, z14);
        const __m256d z27 = _mm256_add_pd(z10, z14);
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
        _mm_storeu_pd(&zout[2*((size_t)3*OLs + k)], _mm256_castpd256_pd128(z34)); _mm_storeu_pd(&zout[2*((size_t)3*OLs + k)] + 2, _mm256_extractf128_pd(z34, 1));
        _mm_storeu_pd(&zout[2*((size_t)7*OLs + k)], _mm256_castpd256_pd128(z38)); _mm_storeu_pd(&zout[2*((size_t)7*OLs + k)] + 2, _mm256_extractf128_pd(z38, 1));
        _mm_storeu_pd(&zout[2*((size_t)11*OLs + k)], _mm256_castpd256_pd128(z41)); _mm_storeu_pd(&zout[2*((size_t)11*OLs + k)] + 2, _mm256_extractf128_pd(z41, 1));
        _mm_storeu_pd(&zout[2*((size_t)15*OLs + k)], _mm256_castpd256_pd128(z45)); _mm_storeu_pd(&zout[2*((size_t)15*OLs + k)] + 2, _mm256_extractf128_pd(z45, 1));
        _mm_storeu_pd(&zout[2*((size_t)19*OLs + k)], _mm256_castpd256_pd128(z33)); _mm_storeu_pd(&zout[2*((size_t)19*OLs + k)] + 2, _mm256_extractf128_pd(z33, 1));
        _mm_storeu_pd(&zout[2*((size_t)23*OLs + k)], _mm256_castpd256_pd128(z37)); _mm_storeu_pd(&zout[2*((size_t)23*OLs + k)] + 2, _mm256_extractf128_pd(z37, 1));
        _mm_storeu_pd(&zout[2*((size_t)27*OLs + k)], _mm256_castpd256_pd128(z40)); _mm_storeu_pd(&zout[2*((size_t)27*OLs + k)] + 2, _mm256_extractf128_pd(z40, 1));
        _mm_storeu_pd(&zout[2*((size_t)31*OLs + k)], _mm256_castpd256_pd128(z44)); _mm_storeu_pd(&zout[2*((size_t)31*OLs + k)] + 2, _mm256_extractf128_pd(z44, 1));
        }
    }
    if (k < count) {  /* the lone column: the blocked passes at VEX-128, one complex */
        { /* PASS 1.0: legs {a*8+0} -> S[0..3] */
        const __m128d z0 = _mm_loadu_pd(&zin[2*((size_t)0*Ls + k)]);
        const __m128d z1 = _mm_loadu_pd(&zin[2*((size_t)8*Ls + k)]);
        const __m128d z2 = _mm_loadu_pd(&zin[2*((size_t)16*Ls + k)]);
        const __m128d z3 = _mm_loadu_pd(&zin[2*((size_t)24*Ls + k)]);
        const __m128d z4 = _mm_sub_pd(z0, z2);
        const __m128d z5 = _mm_add_pd(z0, z2);
        const __m128d z6 = _mm_sub_pd(z1, z3);
        const __m128d z7 = _mm_add_pd(z1, z3);
        const __m128d z8 = _mm_sub_pd(z5, z7);
        const __m128d z9 = _mm_add_pd(z5, z7);
        const __m128d z11 = _mm_fmadd_pd(_ZW15_s, _mm_permute_pd(z6, 0x1), z4);
        const __m128d z12 = _mm_fnmadd_pd(_ZW15_s, _mm_permute_pd(z6, 0x1), z4);
        _mm_storeu_pd(&S[0], z9);
        _mm_storeu_pd(&S[4], z12);
        _mm_storeu_pd(&S[8], z8);
        _mm_storeu_pd(&S[12], z11);
        }
        { /* PASS 1.1: legs {a*8+1} -> S[4..7] */
        const __m128d z0 = _mm_loadu_pd(&zin[2*((size_t)1*Ls + k)]);
        const __m128d z1 = _mm_loadu_pd(&zin[2*((size_t)9*Ls + k)]);
        const __m128d z2 = _mm_loadu_pd(&zin[2*((size_t)17*Ls + k)]);
        const __m128d z3 = _mm_loadu_pd(&zin[2*((size_t)25*Ls + k)]);
        const __m128d z4 = _mm_sub_pd(z0, z2);
        const __m128d z5 = _mm_add_pd(z0, z2);
        const __m128d z6 = _mm_sub_pd(z1, z3);
        const __m128d z7 = _mm_add_pd(z1, z3);
        const __m128d z8 = _mm_sub_pd(z5, z7);
        const __m128d z9 = _mm_add_pd(z5, z7);
        const __m128d z11 = _mm_fmadd_pd(_ZW15_s, _mm_permute_pd(z6, 0x1), z4);
        const __m128d z12 = _mm_fnmadd_pd(_ZW15_s, _mm_permute_pd(z6, 0x1), z4);
        _mm_storeu_pd(&S[16], z9);
        _mm_storeu_pd(&S[20], z12);
        _mm_storeu_pd(&S[24], z8);
        _mm_storeu_pd(&S[28], z11);
        }
        { /* PASS 1.2: legs {a*8+2} -> S[8..11] */
        const __m128d z0 = _mm_loadu_pd(&zin[2*((size_t)2*Ls + k)]);
        const __m128d z1 = _mm_loadu_pd(&zin[2*((size_t)10*Ls + k)]);
        const __m128d z2 = _mm_loadu_pd(&zin[2*((size_t)18*Ls + k)]);
        const __m128d z3 = _mm_loadu_pd(&zin[2*((size_t)26*Ls + k)]);
        const __m128d z4 = _mm_sub_pd(z0, z2);
        const __m128d z5 = _mm_add_pd(z0, z2);
        const __m128d z6 = _mm_sub_pd(z1, z3);
        const __m128d z7 = _mm_add_pd(z1, z3);
        const __m128d z8 = _mm_sub_pd(z5, z7);
        const __m128d z9 = _mm_add_pd(z5, z7);
        const __m128d z11 = _mm_fmadd_pd(_ZW15_s, _mm_permute_pd(z6, 0x1), z4);
        const __m128d z12 = _mm_fnmadd_pd(_ZW15_s, _mm_permute_pd(z6, 0x1), z4);
        _mm_storeu_pd(&S[32], z9);
        _mm_storeu_pd(&S[36], z12);
        _mm_storeu_pd(&S[40], z8);
        _mm_storeu_pd(&S[44], z11);
        }
        { /* PASS 1.3: legs {a*8+3} -> S[12..15] */
        const __m128d z0 = _mm_loadu_pd(&zin[2*((size_t)3*Ls + k)]);
        const __m128d z1 = _mm_loadu_pd(&zin[2*((size_t)11*Ls + k)]);
        const __m128d z2 = _mm_loadu_pd(&zin[2*((size_t)19*Ls + k)]);
        const __m128d z3 = _mm_loadu_pd(&zin[2*((size_t)27*Ls + k)]);
        const __m128d z4 = _mm_sub_pd(z0, z2);
        const __m128d z5 = _mm_add_pd(z0, z2);
        const __m128d z6 = _mm_sub_pd(z1, z3);
        const __m128d z7 = _mm_add_pd(z1, z3);
        const __m128d z8 = _mm_sub_pd(z5, z7);
        const __m128d z9 = _mm_add_pd(z5, z7);
        const __m128d z11 = _mm_fmadd_pd(_ZW15_s, _mm_permute_pd(z6, 0x1), z4);
        const __m128d z12 = _mm_fnmadd_pd(_ZW15_s, _mm_permute_pd(z6, 0x1), z4);
        _mm_storeu_pd(&S[48], z9);
        _mm_storeu_pd(&S[52], z12);
        _mm_storeu_pd(&S[56], z8);
        _mm_storeu_pd(&S[60], z11);
        }
        { /* PASS 1.4: legs {a*8+4} -> S[16..19] */
        const __m128d z0 = _mm_loadu_pd(&zin[2*((size_t)4*Ls + k)]);
        const __m128d z1 = _mm_loadu_pd(&zin[2*((size_t)12*Ls + k)]);
        const __m128d z2 = _mm_loadu_pd(&zin[2*((size_t)20*Ls + k)]);
        const __m128d z3 = _mm_loadu_pd(&zin[2*((size_t)28*Ls + k)]);
        const __m128d z4 = _mm_sub_pd(z0, z2);
        const __m128d z5 = _mm_add_pd(z0, z2);
        const __m128d z6 = _mm_sub_pd(z1, z3);
        const __m128d z7 = _mm_add_pd(z1, z3);
        const __m128d z8 = _mm_sub_pd(z5, z7);
        const __m128d z9 = _mm_add_pd(z5, z7);
        const __m128d z11 = _mm_fmadd_pd(_ZW15_s, _mm_permute_pd(z6, 0x1), z4);
        const __m128d z12 = _mm_fnmadd_pd(_ZW15_s, _mm_permute_pd(z6, 0x1), z4);
        _mm_storeu_pd(&S[64], z9);
        _mm_storeu_pd(&S[68], z12);
        _mm_storeu_pd(&S[72], z8);
        _mm_storeu_pd(&S[76], z11);
        }
        { /* PASS 1.5: legs {a*8+5} -> S[20..23] */
        const __m128d z0 = _mm_loadu_pd(&zin[2*((size_t)5*Ls + k)]);
        const __m128d z1 = _mm_loadu_pd(&zin[2*((size_t)13*Ls + k)]);
        const __m128d z2 = _mm_loadu_pd(&zin[2*((size_t)21*Ls + k)]);
        const __m128d z3 = _mm_loadu_pd(&zin[2*((size_t)29*Ls + k)]);
        const __m128d z4 = _mm_sub_pd(z0, z2);
        const __m128d z5 = _mm_add_pd(z0, z2);
        const __m128d z6 = _mm_sub_pd(z1, z3);
        const __m128d z7 = _mm_add_pd(z1, z3);
        const __m128d z8 = _mm_sub_pd(z5, z7);
        const __m128d z9 = _mm_add_pd(z5, z7);
        const __m128d z11 = _mm_fmadd_pd(_ZW15_s, _mm_permute_pd(z6, 0x1), z4);
        const __m128d z12 = _mm_fnmadd_pd(_ZW15_s, _mm_permute_pd(z6, 0x1), z4);
        _mm_storeu_pd(&S[80], z9);
        _mm_storeu_pd(&S[84], z12);
        _mm_storeu_pd(&S[88], z8);
        _mm_storeu_pd(&S[92], z11);
        }
        { /* PASS 1.6: legs {a*8+6} -> S[24..27] */
        const __m128d z0 = _mm_loadu_pd(&zin[2*((size_t)6*Ls + k)]);
        const __m128d z1 = _mm_loadu_pd(&zin[2*((size_t)14*Ls + k)]);
        const __m128d z2 = _mm_loadu_pd(&zin[2*((size_t)22*Ls + k)]);
        const __m128d z3 = _mm_loadu_pd(&zin[2*((size_t)30*Ls + k)]);
        const __m128d z4 = _mm_sub_pd(z0, z2);
        const __m128d z5 = _mm_add_pd(z0, z2);
        const __m128d z6 = _mm_sub_pd(z1, z3);
        const __m128d z7 = _mm_add_pd(z1, z3);
        const __m128d z8 = _mm_sub_pd(z5, z7);
        const __m128d z9 = _mm_add_pd(z5, z7);
        const __m128d z11 = _mm_fmadd_pd(_ZW15_s, _mm_permute_pd(z6, 0x1), z4);
        const __m128d z12 = _mm_fnmadd_pd(_ZW15_s, _mm_permute_pd(z6, 0x1), z4);
        _mm_storeu_pd(&S[96], z9);
        _mm_storeu_pd(&S[100], z12);
        _mm_storeu_pd(&S[104], z8);
        _mm_storeu_pd(&S[108], z11);
        }
        { /* PASS 1.7: legs {a*8+7} -> S[28..31] */
        const __m128d z0 = _mm_loadu_pd(&zin[2*((size_t)7*Ls + k)]);
        const __m128d z1 = _mm_loadu_pd(&zin[2*((size_t)15*Ls + k)]);
        const __m128d z2 = _mm_loadu_pd(&zin[2*((size_t)23*Ls + k)]);
        const __m128d z3 = _mm_loadu_pd(&zin[2*((size_t)31*Ls + k)]);
        const __m128d z4 = _mm_sub_pd(z0, z2);
        const __m128d z5 = _mm_add_pd(z0, z2);
        const __m128d z6 = _mm_sub_pd(z1, z3);
        const __m128d z7 = _mm_add_pd(z1, z3);
        const __m128d z8 = _mm_sub_pd(z5, z7);
        const __m128d z9 = _mm_add_pd(z5, z7);
        const __m128d z11 = _mm_fmadd_pd(_ZW15_s, _mm_permute_pd(z6, 0x1), z4);
        const __m128d z12 = _mm_fnmadd_pd(_ZW15_s, _mm_permute_pd(z6, 0x1), z4);
        _mm_storeu_pd(&S[112], z9);
        _mm_storeu_pd(&S[116], z12);
        _mm_storeu_pd(&S[120], z8);
        _mm_storeu_pd(&S[124], z11);
        }
        { /* PASS 2.0: S[i*4+0] -> X[0 + 4*k2] */
        const __m128d z0 = _mm_loadu_pd(&S[0]);
        const __m128d z1 = _mm_loadu_pd(&S[16]);
        const __m128d z2 = _mm_loadu_pd(&S[32]);
        const __m128d z3 = _mm_loadu_pd(&S[48]);
        const __m128d z4 = _mm_loadu_pd(&S[64]);
        const __m128d z5 = _mm_loadu_pd(&S[80]);
        const __m128d z6 = _mm_loadu_pd(&S[96]);
        const __m128d z7 = _mm_loadu_pd(&S[112]);
        const __m128d z8 = _mm_sub_pd(z0, z4);
        const __m128d z9 = _mm_add_pd(z0, z4);
        const __m128d z17 = _mm_sub_pd(z1, z5);
        const __m128d z18 = _mm_add_pd(z1, z5);
        const __m128d z10 = _mm_sub_pd(z2, z6);
        const __m128d z11 = _mm_add_pd(z2, z6);
        const __m128d z12 = _mm_sub_pd(z9, z11);
        const __m128d z13 = _mm_add_pd(z9, z11);
        const __m128d z15 = _mm_fmadd_pd(_ZW15_s, _mm_permute_pd(z10, 0x1), z8);
        const __m128d z16 = _mm_fnmadd_pd(_ZW15_s, _mm_permute_pd(z10, 0x1), z8);
        const __m128d z19 = _mm_sub_pd(z3, z7);
        const __m128d z20 = _mm_add_pd(z3, z7);
        const __m128d z24 = _mm_fmadd_pd(_ZW15_s, _mm_permute_pd(z19, 0x1), z17);
        const __m128d z25 = _mm_fnmadd_pd(_ZW15_s, _mm_permute_pd(z19, 0x1), z17);
        const __m128d z21 = _mm_sub_pd(z18, z20);
        const __m128d z35 = _mm_xor_pd(_mm_permute_pd(z24, 0x1), _M_IM_n);
        const __m128d z22 = _mm_add_pd(z18, z20);
        const __m128d z26 = _mm_sub_pd(z13, z22);
        const __m128d z27 = _mm_add_pd(z13, z22);
        const __m128d z33 = _mm_fmadd_pd(_ZW15_s, _mm_permute_pd(z21, 0x1), z12);
        const __m128d z34 = _mm_fnmadd_pd(_ZW15_s, _mm_permute_pd(z21, 0x1), z12);
        const __m128d z29 = _mm_fnmadd_pd(_ZW15_s, _mm_permute_pd(z25, 0x1), z25);
        const __m128d z30 = _mm_fnmadd_pd(_mm_set1_pd(0.70710678118654757), z29, z16);
        const __m128d z31 = _mm_fmadd_pd(_mm_set1_pd(0.70710678118654757), z29, z16);
        const __m128d z36 = _mm_sub_pd(z35, z24);
        const __m128d z37 = _mm_fnmadd_pd(_mm_set1_pd(0.70710678118654757), z36, z15);
        const __m128d z38 = _mm_fmadd_pd(_mm_set1_pd(0.70710678118654757), z36, z15);
        _mm_storeu_pd(&zout[2*((size_t)0*OLs + k)], z27);
        _mm_storeu_pd(&zout[2*((size_t)4*OLs + k)], z31);
        _mm_storeu_pd(&zout[2*((size_t)8*OLs + k)], z34);
        _mm_storeu_pd(&zout[2*((size_t)12*OLs + k)], z38);
        _mm_storeu_pd(&zout[2*((size_t)16*OLs + k)], z26);
        _mm_storeu_pd(&zout[2*((size_t)20*OLs + k)], z30);
        _mm_storeu_pd(&zout[2*((size_t)24*OLs + k)], z33);
        _mm_storeu_pd(&zout[2*((size_t)28*OLs + k)], z37);
        }
        { /* PASS 2.1: S[i*4+1] -> X[1 + 4*k2] */
        const __m128d z0 = _mm_loadu_pd(&S[4]);
        const __m128d z1 = _mm_loadu_pd(&S[20]);
        const __m128d z2 = _mm_loadu_pd(&S[36]);
        const __m128d z3 = _mm_loadu_pd(&S[52]);
        const __m128d z4 = _mm_loadu_pd(&S[68]);
        const __m128d z5 = _mm_loadu_pd(&S[84]);
        const __m128d z6 = _mm_loadu_pd(&S[100]);
        const __m128d z7 = _mm_loadu_pd(&S[116]);
        const __m128d z8 = _mm_fmadd_pd(_ZW16_c, z1, _mm_mul_pd(_ZW16_s, _mm_permute_pd(z1, 0x1)));
        const __m128d z9 = _mm_fmadd_pd(_ZW17_c, z2, _mm_mul_pd(_ZW17_s, _mm_permute_pd(z2, 0x1)));
        const __m128d z10 = _mm_fmadd_pd(_ZW18_c, z3, _mm_mul_pd(_ZW18_s, _mm_permute_pd(z3, 0x1)));
        const __m128d z11 = _mm_fmadd_pd(_ZW19_c, z4, _mm_mul_pd(_ZW19_s, _mm_permute_pd(z4, 0x1)));
        const __m128d z15 = _mm_sub_pd(z0, z11);
        const __m128d z16 = _mm_add_pd(z0, z11);
        const __m128d z12 = _mm_fmadd_pd(_ZW20_c, z5, _mm_mul_pd(_ZW20_s, _mm_permute_pd(z5, 0x1)));
        const __m128d z24 = _mm_sub_pd(z8, z12);
        const __m128d z25 = _mm_add_pd(z8, z12);
        const __m128d z13 = _mm_fmadd_pd(_ZW21_c, z6, _mm_mul_pd(_ZW21_s, _mm_permute_pd(z6, 0x1)));
        const __m128d z17 = _mm_sub_pd(z9, z13);
        const __m128d z18 = _mm_add_pd(z9, z13);
        const __m128d z19 = _mm_sub_pd(z16, z18);
        const __m128d z20 = _mm_add_pd(z16, z18);
        const __m128d z22 = _mm_fmadd_pd(_ZW15_s, _mm_permute_pd(z17, 0x1), z15);
        const __m128d z23 = _mm_fnmadd_pd(_ZW15_s, _mm_permute_pd(z17, 0x1), z15);
        const __m128d z14 = _mm_fmadd_pd(_ZW22_c, z7, _mm_mul_pd(_ZW22_s, _mm_permute_pd(z7, 0x1)));
        const __m128d z26 = _mm_sub_pd(z10, z14);
        const __m128d z27 = _mm_add_pd(z10, z14);
        const __m128d z31 = _mm_fmadd_pd(_ZW15_s, _mm_permute_pd(z26, 0x1), z24);
        const __m128d z32 = _mm_fnmadd_pd(_ZW15_s, _mm_permute_pd(z26, 0x1), z24);
        const __m128d z28 = _mm_sub_pd(z25, z27);
        const __m128d z42 = _mm_xor_pd(_mm_permute_pd(z31, 0x1), _M_IM_n);
        const __m128d z29 = _mm_add_pd(z25, z27);
        const __m128d z33 = _mm_sub_pd(z20, z29);
        const __m128d z34 = _mm_add_pd(z20, z29);
        const __m128d z40 = _mm_fmadd_pd(_ZW15_s, _mm_permute_pd(z28, 0x1), z19);
        const __m128d z41 = _mm_fnmadd_pd(_ZW15_s, _mm_permute_pd(z28, 0x1), z19);
        const __m128d z36 = _mm_fnmadd_pd(_ZW15_s, _mm_permute_pd(z32, 0x1), z32);
        const __m128d z37 = _mm_fnmadd_pd(_mm_set1_pd(0.70710678118654757), z36, z23);
        const __m128d z38 = _mm_fmadd_pd(_mm_set1_pd(0.70710678118654757), z36, z23);
        const __m128d z43 = _mm_sub_pd(z42, z31);
        const __m128d z44 = _mm_fnmadd_pd(_mm_set1_pd(0.70710678118654757), z43, z22);
        const __m128d z45 = _mm_fmadd_pd(_mm_set1_pd(0.70710678118654757), z43, z22);
        _mm_storeu_pd(&zout[2*((size_t)1*OLs + k)], z34);
        _mm_storeu_pd(&zout[2*((size_t)5*OLs + k)], z38);
        _mm_storeu_pd(&zout[2*((size_t)9*OLs + k)], z41);
        _mm_storeu_pd(&zout[2*((size_t)13*OLs + k)], z45);
        _mm_storeu_pd(&zout[2*((size_t)17*OLs + k)], z33);
        _mm_storeu_pd(&zout[2*((size_t)21*OLs + k)], z37);
        _mm_storeu_pd(&zout[2*((size_t)25*OLs + k)], z40);
        _mm_storeu_pd(&zout[2*((size_t)29*OLs + k)], z44);
        }
        { /* PASS 2.2: S[i*4+2] -> X[2 + 4*k2] */
        const __m128d z0 = _mm_loadu_pd(&S[8]);
        const __m128d z1 = _mm_loadu_pd(&S[24]);
        const __m128d z2 = _mm_loadu_pd(&S[40]);
        const __m128d z3 = _mm_loadu_pd(&S[56]);
        const __m128d z4 = _mm_loadu_pd(&S[72]);
        const __m128d z5 = _mm_loadu_pd(&S[88]);
        const __m128d z6 = _mm_loadu_pd(&S[104]);
        const __m128d z7 = _mm_loadu_pd(&S[120]);
        const __m128d z8 = _mm_fmadd_pd(_ZW17_c, z1, _mm_mul_pd(_ZW17_s, _mm_permute_pd(z1, 0x1)));
        const __m128d z9 = _mm_fmadd_pd(_ZW19_c, z2, _mm_mul_pd(_ZW19_s, _mm_permute_pd(z2, 0x1)));
        const __m128d z10 = _mm_fmadd_pd(_ZW21_c, z3, _mm_mul_pd(_ZW21_s, _mm_permute_pd(z3, 0x1)));
        const __m128d z15 = _mm_fmadd_pd(_ZW15_s, _mm_permute_pd(z4, 0x1), z0);
        const __m128d z16 = _mm_fnmadd_pd(_ZW15_s, _mm_permute_pd(z4, 0x1), z0);
        const __m128d z12 = _mm_fmadd_pd(_ZW23_c, z5, _mm_mul_pd(_ZW23_s, _mm_permute_pd(z5, 0x1)));
        const __m128d z24 = _mm_sub_pd(z8, z12);
        const __m128d z25 = _mm_add_pd(z8, z12);
        const __m128d z13 = _mm_fmadd_pd(_ZW24_c, z6, _mm_mul_pd(_ZW24_s, _mm_permute_pd(z6, 0x1)));
        const __m128d z17 = _mm_sub_pd(z9, z13);
        const __m128d z18 = _mm_add_pd(z9, z13);
        const __m128d z19 = _mm_sub_pd(z16, z18);
        const __m128d z20 = _mm_add_pd(z16, z18);
        const __m128d z22 = _mm_fmadd_pd(_ZW15_s, _mm_permute_pd(z17, 0x1), z15);
        const __m128d z23 = _mm_fnmadd_pd(_ZW15_s, _mm_permute_pd(z17, 0x1), z15);
        const __m128d z14 = _mm_fmadd_pd(_ZW25_c, z7, _mm_mul_pd(_ZW25_s, _mm_permute_pd(z7, 0x1)));
        const __m128d z26 = _mm_sub_pd(z10, z14);
        const __m128d z27 = _mm_add_pd(z10, z14);
        const __m128d z31 = _mm_fmadd_pd(_ZW15_s, _mm_permute_pd(z26, 0x1), z24);
        const __m128d z32 = _mm_fnmadd_pd(_ZW15_s, _mm_permute_pd(z26, 0x1), z24);
        const __m128d z28 = _mm_sub_pd(z25, z27);
        const __m128d z42 = _mm_xor_pd(_mm_permute_pd(z31, 0x1), _M_IM_n);
        const __m128d z29 = _mm_add_pd(z25, z27);
        const __m128d z33 = _mm_sub_pd(z20, z29);
        const __m128d z34 = _mm_add_pd(z20, z29);
        const __m128d z40 = _mm_fmadd_pd(_ZW15_s, _mm_permute_pd(z28, 0x1), z19);
        const __m128d z41 = _mm_fnmadd_pd(_ZW15_s, _mm_permute_pd(z28, 0x1), z19);
        const __m128d z36 = _mm_fnmadd_pd(_ZW15_s, _mm_permute_pd(z32, 0x1), z32);
        const __m128d z37 = _mm_fnmadd_pd(_mm_set1_pd(0.70710678118654757), z36, z23);
        const __m128d z38 = _mm_fmadd_pd(_mm_set1_pd(0.70710678118654757), z36, z23);
        const __m128d z43 = _mm_sub_pd(z42, z31);
        const __m128d z44 = _mm_fnmadd_pd(_mm_set1_pd(0.70710678118654757), z43, z22);
        const __m128d z45 = _mm_fmadd_pd(_mm_set1_pd(0.70710678118654757), z43, z22);
        _mm_storeu_pd(&zout[2*((size_t)2*OLs + k)], z34);
        _mm_storeu_pd(&zout[2*((size_t)6*OLs + k)], z38);
        _mm_storeu_pd(&zout[2*((size_t)10*OLs + k)], z41);
        _mm_storeu_pd(&zout[2*((size_t)14*OLs + k)], z45);
        _mm_storeu_pd(&zout[2*((size_t)18*OLs + k)], z33);
        _mm_storeu_pd(&zout[2*((size_t)22*OLs + k)], z37);
        _mm_storeu_pd(&zout[2*((size_t)26*OLs + k)], z40);
        _mm_storeu_pd(&zout[2*((size_t)30*OLs + k)], z44);
        }
        { /* PASS 2.3: S[i*4+3] -> X[3 + 4*k2] */
        const __m128d z0 = _mm_loadu_pd(&S[12]);
        const __m128d z1 = _mm_loadu_pd(&S[28]);
        const __m128d z2 = _mm_loadu_pd(&S[44]);
        const __m128d z3 = _mm_loadu_pd(&S[60]);
        const __m128d z4 = _mm_loadu_pd(&S[76]);
        const __m128d z5 = _mm_loadu_pd(&S[92]);
        const __m128d z6 = _mm_loadu_pd(&S[108]);
        const __m128d z7 = _mm_loadu_pd(&S[124]);
        const __m128d z8 = _mm_fmadd_pd(_ZW18_c, z1, _mm_mul_pd(_ZW18_s, _mm_permute_pd(z1, 0x1)));
        const __m128d z9 = _mm_fmadd_pd(_ZW21_c, z2, _mm_mul_pd(_ZW21_s, _mm_permute_pd(z2, 0x1)));
        const __m128d z10 = _mm_fmadd_pd(_ZW26_c, z3, _mm_mul_pd(_ZW26_s, _mm_permute_pd(z3, 0x1)));
        const __m128d z11 = _mm_fmadd_pd(_ZW24_c, z4, _mm_mul_pd(_ZW24_s, _mm_permute_pd(z4, 0x1)));
        const __m128d z15 = _mm_sub_pd(z0, z11);
        const __m128d z16 = _mm_add_pd(z0, z11);
        const __m128d z12 = _mm_fmadd_pd(_ZW27_c, z5, _mm_mul_pd(_ZW27_s, _mm_permute_pd(z5, 0x1)));
        const __m128d z24 = _mm_sub_pd(z8, z12);
        const __m128d z25 = _mm_add_pd(z8, z12);
        const __m128d z13 = _mm_fmadd_pd(_ZW28_c, z6, _mm_mul_pd(_ZW28_s, _mm_permute_pd(z6, 0x1)));
        const __m128d z17 = _mm_sub_pd(z9, z13);
        const __m128d z18 = _mm_add_pd(z9, z13);
        const __m128d z19 = _mm_sub_pd(z16, z18);
        const __m128d z20 = _mm_add_pd(z16, z18);
        const __m128d z22 = _mm_fmadd_pd(_ZW15_s, _mm_permute_pd(z17, 0x1), z15);
        const __m128d z23 = _mm_fnmadd_pd(_ZW15_s, _mm_permute_pd(z17, 0x1), z15);
        const __m128d z14 = _mm_fmadd_pd(_ZW29_c, z7, _mm_mul_pd(_ZW29_s, _mm_permute_pd(z7, 0x1)));
        const __m128d z26 = _mm_sub_pd(z10, z14);
        const __m128d z27 = _mm_add_pd(z10, z14);
        const __m128d z31 = _mm_fmadd_pd(_ZW15_s, _mm_permute_pd(z26, 0x1), z24);
        const __m128d z32 = _mm_fnmadd_pd(_ZW15_s, _mm_permute_pd(z26, 0x1), z24);
        const __m128d z28 = _mm_sub_pd(z25, z27);
        const __m128d z42 = _mm_xor_pd(_mm_permute_pd(z31, 0x1), _M_IM_n);
        const __m128d z29 = _mm_add_pd(z25, z27);
        const __m128d z33 = _mm_sub_pd(z20, z29);
        const __m128d z34 = _mm_add_pd(z20, z29);
        const __m128d z40 = _mm_fmadd_pd(_ZW15_s, _mm_permute_pd(z28, 0x1), z19);
        const __m128d z41 = _mm_fnmadd_pd(_ZW15_s, _mm_permute_pd(z28, 0x1), z19);
        const __m128d z36 = _mm_fnmadd_pd(_ZW15_s, _mm_permute_pd(z32, 0x1), z32);
        const __m128d z37 = _mm_fnmadd_pd(_mm_set1_pd(0.70710678118654757), z36, z23);
        const __m128d z38 = _mm_fmadd_pd(_mm_set1_pd(0.70710678118654757), z36, z23);
        const __m128d z43 = _mm_sub_pd(z42, z31);
        const __m128d z44 = _mm_fnmadd_pd(_mm_set1_pd(0.70710678118654757), z43, z22);
        const __m128d z45 = _mm_fmadd_pd(_mm_set1_pd(0.70710678118654757), z43, z22);
        _mm_storeu_pd(&zout[2*((size_t)3*OLs + k)], z34);
        _mm_storeu_pd(&zout[2*((size_t)7*OLs + k)], z38);
        _mm_storeu_pd(&zout[2*((size_t)11*OLs + k)], z41);
        _mm_storeu_pd(&zout[2*((size_t)15*OLs + k)], z45);
        _mm_storeu_pd(&zout[2*((size_t)19*OLs + k)], z33);
        _mm_storeu_pd(&zout[2*((size_t)23*OLs + k)], z37);
        _mm_storeu_pd(&zout[2*((size_t)27*OLs + k)], z40);
        _mm_storeu_pd(&zout[2*((size_t)31*OLs + k)], z44);
        }
    }
}
