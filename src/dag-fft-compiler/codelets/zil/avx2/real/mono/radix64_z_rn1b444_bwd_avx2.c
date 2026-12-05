/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix64_z_rn1b444_bwd_avx2 - the whole backward transform to 64 real points.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   For each of `count` columns k: the backward DFT that gives 64 real values. Its input is the
 *   half spectrum, bin p at zin[2*(p*Ls + k)] for p = 0..32; a bin above 32 is the conjugate of
 *   its mirror. The real output l goes to zout[l*OLs + k], l = 0..63. Not normalized. No twiddle
 *   table. With count = 1 the kernel is one whole real transform.
 *   Any count of at least 1. The main loop takes 2 columns for each iteration; what it leaves:
 *   the last column in 128-bit vectors, with the same passes.
 *   Blocked, 4 x 4 x 4: the kernel takes its transform in three passes inside itself, with the
 *   values between the passes in the array S[] on its stack. No pass holds more than 4 values,
 *   where a body of one pass holds 64.
 *
 * Figures, one iteration of the main loop: 2 columns
 *   register width         256 bits (ymm): 4 doubles in a register, 16 registers
 *   arithmetic             567: 278 add/sub, 76 mul, 182 fused multiply-add, 31 sign flips
 *   shuffles               246
 *   loads / stores         192 / 256
 *   values alive at once   5 at most, in the order written
 *   stack, GCC 16.2 -O3    169 stores, 160 reads (whole function, widest registers, S[] included)
 *
 * Made by
 *   gen_radix.exe 64 --cil-rn1 --cil-blocked --cil-split3 4.4.4 --cil-form-tag --cil-bwd --isa avx2 --uarch raptor_lake_avx2 --emit-c
 */
#include <immintrin.h>
#include <stddef.h>

static const __m256d _M_RE = { -0.0, 0.0, -0.0, 0.0 };  /* negate re lanes: x*(+i) */
static const __m128d _M_RE_n = { -0.0, 0.0 };  /* tail twin */
static const __m256d _ZW0_c = { 1, 1, 1, 1 };
static const __m256d _ZW0_s = { -1, 1, -1, 1 };
static const __m256d _ZW1_c = { 0.92387953251128674, 0.92387953251128674, 0.92387953251128674, 0.92387953251128674 };
static const __m256d _ZW1_s = { -0.38268343236508978, 0.38268343236508978, -0.38268343236508978, 0.38268343236508978 };
static const __m256d _ZW10_c = { 0.63439328416364549, 0.63439328416364549, 0.63439328416364549, 0.63439328416364549 };
static const __m256d _ZW10_s = { -0.77301045336273699, 0.77301045336273699, -0.77301045336273699, 0.77301045336273699 };
static const __m256d _ZW11_c = { 0.88192126434835505, 0.88192126434835505, 0.88192126434835505, 0.88192126434835505 };
static const __m256d _ZW11_s = { -0.47139673682599764, 0.47139673682599764, -0.47139673682599764, 0.47139673682599764 };
static const __m256d _ZW12_c = { 0.55557023301960229, 0.55557023301960229, 0.55557023301960229, 0.55557023301960229 };
static const __m256d _ZW12_s = { -0.83146961230254524, 0.83146961230254524, -0.83146961230254524, 0.83146961230254524 };
static const __m256d _ZW13_c = { 0.09801714032956077, 0.09801714032956077, 0.09801714032956077, 0.09801714032956077 };
static const __m256d _ZW13_s = { -0.99518472667219682, 0.99518472667219682, -0.99518472667219682, 0.99518472667219682 };
static const __m256d _ZW14_c = { -0.19509032201612819, -0.19509032201612819, -0.19509032201612819, -0.19509032201612819 };
static const __m256d _ZW14_s = { -0.98078528040323043, 0.98078528040323043, -0.98078528040323043, 0.98078528040323043 };
static const __m256d _ZW15_c = { 0.77301045336273699, 0.77301045336273699, 0.77301045336273699, 0.77301045336273699 };
static const __m256d _ZW15_s = { -0.63439328416364549, 0.63439328416364549, -0.63439328416364549, 0.63439328416364549 };
static const __m256d _ZW16_c = { 0.19509032201612833, 0.19509032201612833, 0.19509032201612833, 0.19509032201612833 };
static const __m256d _ZW16_s = { -0.98078528040323043, 0.98078528040323043, -0.98078528040323043, 0.98078528040323043 };
static const __m256d _ZW17_c = { -0.4713967368259977, -0.4713967368259977, -0.4713967368259977, -0.4713967368259977 };
static const __m256d _ZW17_s = { -0.88192126434835505, 0.88192126434835505, -0.88192126434835505, 0.88192126434835505 };
static const __m256d _ZW18_c = { -0.88192126434835494, -0.88192126434835494, -0.88192126434835494, -0.88192126434835494 };
static const __m256d _ZW18_s = { -0.47139673682599786, 0.47139673682599786, -0.47139673682599786, 0.47139673682599786 };
static const __m256d _ZW19_c = { -0.38268343236508973, -0.38268343236508973, -0.38268343236508973, -0.38268343236508973 };
static const __m256d _ZW19_s = { -0.92387953251128674, 0.92387953251128674, -0.92387953251128674, 0.92387953251128674 };
static const __m256d _ZW2_c = { 0.70710678118654757, 0.70710678118654757, 0.70710678118654757, 0.70710678118654757 };
static const __m256d _ZW2_s = { -0.70710678118654746, 0.70710678118654746, -0.70710678118654746, 0.70710678118654746 };
static const __m256d _ZW20_c = { -0.98078528040323043, -0.98078528040323043, -0.98078528040323043, -0.98078528040323043 };
static const __m256d _ZW20_s = { -0.19509032201612861, 0.19509032201612861, -0.19509032201612861, 0.19509032201612861 };
static const __m256d _ZW21_c = { 0.47139673682599781, 0.47139673682599781, 0.47139673682599781, 0.47139673682599781 };
static const __m256d _ZW21_s = { -0.88192126434835494, 0.88192126434835494, -0.88192126434835494, 0.88192126434835494 };
static const __m256d _ZW22_c = { -0.55557023301960196, -0.55557023301960196, -0.55557023301960196, -0.55557023301960196 };
static const __m256d _ZW22_s = { -0.83146961230254546, 0.83146961230254546, -0.83146961230254546, 0.83146961230254546 };
static const __m256d _ZW23_c = { -0.99518472667219693, -0.99518472667219693, -0.99518472667219693, -0.99518472667219693 };
static const __m256d _ZW23_s = { 0.09801714032956059, -0.09801714032956059, 0.09801714032956059, -0.09801714032956059 };
static const __m256d _ZW24_c = { 0.29028467725446233, 0.29028467725446233, 0.29028467725446233, 0.29028467725446233 };
static const __m256d _ZW24_s = { -0.95694033573220894, 0.95694033573220894, -0.95694033573220894, 0.95694033573220894 };
static const __m256d _ZW25_c = { -0.83146961230254535, -0.83146961230254535, -0.83146961230254535, -0.83146961230254535 };
static const __m256d _ZW25_s = { -0.55557023301960218, 0.55557023301960218, -0.55557023301960218, 0.55557023301960218 };
static const __m256d _ZW26_c = { -0.7730104533627371, -0.7730104533627371, -0.7730104533627371, -0.7730104533627371 };
static const __m256d _ZW26_s = { 0.63439328416364527, -0.63439328416364527, 0.63439328416364527, -0.63439328416364527 };
static const __m256d _ZW27_c = { -0.92387953251128674, -0.92387953251128674, -0.92387953251128674, -0.92387953251128674 };
static const __m256d _ZW27_s = { -0.38268343236508989, 0.38268343236508989, -0.38268343236508989, 0.38268343236508989 };
static const __m256d _ZW28_c = { -0.55557023301960218, -0.55557023301960218, -0.55557023301960218, -0.55557023301960218 };
static const __m256d _ZW28_s = { 0.83146961230254524, -0.83146961230254524, 0.83146961230254524, -0.83146961230254524 };
static const __m256d _ZW29_c = { -0.29028467725446244, -0.29028467725446244, -0.29028467725446244, -0.29028467725446244 };
static const __m256d _ZW29_s = { 0.95694033573220882, -0.95694033573220882, 0.95694033573220882, -0.95694033573220882 };
static const __m256d _ZW3_c = { 0.38268343236508984, 0.38268343236508984, 0.38268343236508984, 0.38268343236508984 };
static const __m256d _ZW3_s = { -0.92387953251128674, 0.92387953251128674, -0.92387953251128674, 0.92387953251128674 };
static const __m128d _ZW30_c = { 1, 1 };
static const __m128d _ZW30_s = { -1, 1 };
static const __m128d _ZW31_c = { 0.92387953251128674, 0.92387953251128674 };
static const __m128d _ZW31_s = { -0.38268343236508978, 0.38268343236508978 };
static const __m128d _ZW32_c = { 0.70710678118654757, 0.70710678118654757 };
static const __m128d _ZW32_s = { -0.70710678118654746, 0.70710678118654746 };
static const __m128d _ZW33_c = { 0.38268343236508984, 0.38268343236508984 };
static const __m128d _ZW33_s = { -0.92387953251128674, 0.92387953251128674 };
static const __m128d _ZW34_c = { -0.70710678118654746, -0.70710678118654746 };
static const __m128d _ZW34_s = { -0.70710678118654757, 0.70710678118654757 };
static const __m128d _ZW35_c = { -0.92387953251128685, -0.92387953251128685 };
static const __m128d _ZW35_s = { 0.38268343236508967, -0.38268343236508967 };
static const __m128d _ZW36_c = { 0.99518472667219693, 0.99518472667219693 };
static const __m128d _ZW36_s = { -0.098017140329560604, 0.098017140329560604 };
static const __m128d _ZW37_c = { 0.98078528040323043, 0.98078528040323043 };
static const __m128d _ZW37_s = { -0.19509032201612825, 0.19509032201612825 };
static const __m128d _ZW38_c = { 0.95694033573220882, 0.95694033573220882 };
static const __m128d _ZW38_s = { -0.29028467725446233, 0.29028467725446233 };
static const __m128d _ZW39_c = { 0.83146961230254524, 0.83146961230254524 };
static const __m128d _ZW39_s = { -0.55557023301960218, 0.55557023301960218 };
static const __m256d _ZW4_c = { -0.70710678118654746, -0.70710678118654746, -0.70710678118654746, -0.70710678118654746 };
static const __m256d _ZW4_s = { -0.70710678118654757, 0.70710678118654757, -0.70710678118654757, 0.70710678118654757 };
static const __m128d _ZW40_c = { 0.63439328416364549, 0.63439328416364549 };
static const __m128d _ZW40_s = { -0.77301045336273699, 0.77301045336273699 };
static const __m128d _ZW41_c = { 0.88192126434835505, 0.88192126434835505 };
static const __m128d _ZW41_s = { -0.47139673682599764, 0.47139673682599764 };
static const __m128d _ZW42_c = { 0.55557023301960229, 0.55557023301960229 };
static const __m128d _ZW42_s = { -0.83146961230254524, 0.83146961230254524 };
static const __m128d _ZW43_c = { 0.09801714032956077, 0.09801714032956077 };
static const __m128d _ZW43_s = { -0.99518472667219682, 0.99518472667219682 };
static const __m128d _ZW44_c = { -0.19509032201612819, -0.19509032201612819 };
static const __m128d _ZW44_s = { -0.98078528040323043, 0.98078528040323043 };
static const __m128d _ZW45_c = { 0.77301045336273699, 0.77301045336273699 };
static const __m128d _ZW45_s = { -0.63439328416364549, 0.63439328416364549 };
static const __m128d _ZW46_c = { 0.19509032201612833, 0.19509032201612833 };
static const __m128d _ZW46_s = { -0.98078528040323043, 0.98078528040323043 };
static const __m128d _ZW47_c = { -0.4713967368259977, -0.4713967368259977 };
static const __m128d _ZW47_s = { -0.88192126434835505, 0.88192126434835505 };
static const __m128d _ZW48_c = { -0.88192126434835494, -0.88192126434835494 };
static const __m128d _ZW48_s = { -0.47139673682599786, 0.47139673682599786 };
static const __m128d _ZW49_c = { -0.38268343236508973, -0.38268343236508973 };
static const __m128d _ZW49_s = { -0.92387953251128674, 0.92387953251128674 };
static const __m256d _ZW5_c = { -0.92387953251128685, -0.92387953251128685, -0.92387953251128685, -0.92387953251128685 };
static const __m256d _ZW5_s = { 0.38268343236508967, -0.38268343236508967, 0.38268343236508967, -0.38268343236508967 };
static const __m128d _ZW50_c = { -0.98078528040323043, -0.98078528040323043 };
static const __m128d _ZW50_s = { -0.19509032201612861, 0.19509032201612861 };
static const __m128d _ZW51_c = { 0.47139673682599781, 0.47139673682599781 };
static const __m128d _ZW51_s = { -0.88192126434835494, 0.88192126434835494 };
static const __m128d _ZW52_c = { -0.55557023301960196, -0.55557023301960196 };
static const __m128d _ZW52_s = { -0.83146961230254546, 0.83146961230254546 };
static const __m128d _ZW53_c = { -0.99518472667219693, -0.99518472667219693 };
static const __m128d _ZW53_s = { 0.09801714032956059, -0.09801714032956059 };
static const __m128d _ZW54_c = { 0.29028467725446233, 0.29028467725446233 };
static const __m128d _ZW54_s = { -0.95694033573220894, 0.95694033573220894 };
static const __m128d _ZW55_c = { -0.83146961230254535, -0.83146961230254535 };
static const __m128d _ZW55_s = { -0.55557023301960218, 0.55557023301960218 };
static const __m128d _ZW56_c = { -0.7730104533627371, -0.7730104533627371 };
static const __m128d _ZW56_s = { 0.63439328416364527, -0.63439328416364527 };
static const __m128d _ZW57_c = { -0.92387953251128674, -0.92387953251128674 };
static const __m128d _ZW57_s = { -0.38268343236508989, 0.38268343236508989 };
static const __m128d _ZW58_c = { -0.55557023301960218, -0.55557023301960218 };
static const __m128d _ZW58_s = { 0.83146961230254524, -0.83146961230254524 };
static const __m128d _ZW59_c = { -0.29028467725446244, -0.29028467725446244 };
static const __m128d _ZW59_s = { 0.95694033573220882, -0.95694033573220882 };
static const __m256d _ZW6_c = { 0.99518472667219693, 0.99518472667219693, 0.99518472667219693, 0.99518472667219693 };
static const __m256d _ZW6_s = { -0.098017140329560604, 0.098017140329560604, -0.098017140329560604, 0.098017140329560604 };
static const __m256d _ZW7_c = { 0.98078528040323043, 0.98078528040323043, 0.98078528040323043, 0.98078528040323043 };
static const __m256d _ZW7_s = { -0.19509032201612825, 0.19509032201612825, -0.19509032201612825, 0.19509032201612825 };
static const __m256d _ZW8_c = { 0.95694033573220882, 0.95694033573220882, 0.95694033573220882, 0.95694033573220882 };
static const __m256d _ZW8_s = { -0.29028467725446233, 0.29028467725446233, -0.29028467725446233, 0.29028467725446233 };
static const __m256d _ZW9_c = { 0.83146961230254524, 0.83146961230254524, 0.83146961230254524, 0.83146961230254524 };
static const __m256d _ZW9_s = { -0.55557023301960218, 0.55557023301960218, -0.55557023301960218, 0.55557023301960218 };

__attribute__((target("avx2,fma")))
void radix64_z_rn1b444_bwd_avx2(
    const double *            zin,
    const double *            zin_unused,
    double       *            zout,
    double       *            zout_unused,
    const double * tw_re, const double * tw_im,
    size_t Ls, size_t Gs, size_t OLs, size_t OGs, size_t count)
{
    (void)zin_unused; (void)zout_unused; (void)tw_im; (void)Gs; (void)OGs; (void)tw_re;
    double S[256];  /* half-DFT spill: function-scope, L1-hot across iterations */
    size_t k = 0;
    for (; k + 2 <= count; k += 2) {
        { /* PASS 1a.0.0: legs {(b*4+0)*4+0} -> S[0..3] */
        const __m256d z0 = _mm256_loadu_pd(&zin[2*((size_t)0*Ls + k)]);
        const __m256d z1 = _mm256_loadu_pd(&zin[2*((size_t)16*Ls + k)]);
        const __m256d z2 = _mm256_loadu_pd(&zin[2*((size_t)32*Ls + k)]);
        const __m256d z3 = _mm256_xor_pd(_mm256_loadu_pd(&zin[2*((size_t)16*Ls + k)]), _mm256_setr_pd(0.0, -0.0, 0.0, -0.0));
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
        { /* PASS 1a.0.1: legs {(b*4+1)*4+0} -> S[4..7] */
        const __m256d z0 = _mm256_loadu_pd(&zin[2*((size_t)4*Ls + k)]);
        const __m256d z1 = _mm256_loadu_pd(&zin[2*((size_t)20*Ls + k)]);
        const __m256d z2 = _mm256_xor_pd(_mm256_loadu_pd(&zin[2*((size_t)28*Ls + k)]), _mm256_setr_pd(0.0, -0.0, 0.0, -0.0));
        const __m256d z3 = _mm256_xor_pd(_mm256_loadu_pd(&zin[2*((size_t)12*Ls + k)]), _mm256_setr_pd(0.0, -0.0, 0.0, -0.0));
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
        { /* PASS 1a.0.2: legs {(b*4+2)*4+0} -> S[8..11] */
        const __m256d z0 = _mm256_loadu_pd(&zin[2*((size_t)8*Ls + k)]);
        const __m256d z1 = _mm256_loadu_pd(&zin[2*((size_t)24*Ls + k)]);
        const __m256d z2 = _mm256_xor_pd(_mm256_loadu_pd(&zin[2*((size_t)24*Ls + k)]), _mm256_setr_pd(0.0, -0.0, 0.0, -0.0));
        const __m256d z3 = _mm256_xor_pd(_mm256_loadu_pd(&zin[2*((size_t)8*Ls + k)]), _mm256_setr_pd(0.0, -0.0, 0.0, -0.0));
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
        { /* PASS 1a.0.3: legs {(b*4+3)*4+0} -> S[12..15] */
        const __m256d z0 = _mm256_loadu_pd(&zin[2*((size_t)12*Ls + k)]);
        const __m256d z1 = _mm256_loadu_pd(&zin[2*((size_t)28*Ls + k)]);
        const __m256d z2 = _mm256_xor_pd(_mm256_loadu_pd(&zin[2*((size_t)20*Ls + k)]), _mm256_setr_pd(0.0, -0.0, 0.0, -0.0));
        const __m256d z3 = _mm256_xor_pd(_mm256_loadu_pd(&zin[2*((size_t)4*Ls + k)]), _mm256_setr_pd(0.0, -0.0, 0.0, -0.0));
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
        { /* PASS 1a.1.0: legs {(b*4+0)*4+1} -> S[16..19] */
        const __m256d z0 = _mm256_loadu_pd(&zin[2*((size_t)1*Ls + k)]);
        const __m256d z1 = _mm256_loadu_pd(&zin[2*((size_t)17*Ls + k)]);
        const __m256d z2 = _mm256_xor_pd(_mm256_loadu_pd(&zin[2*((size_t)31*Ls + k)]), _mm256_setr_pd(0.0, -0.0, 0.0, -0.0));
        const __m256d z3 = _mm256_xor_pd(_mm256_loadu_pd(&zin[2*((size_t)15*Ls + k)]), _mm256_setr_pd(0.0, -0.0, 0.0, -0.0));
        const __m256d z4 = _mm256_sub_pd(z0, z2);
        const __m256d z5 = _mm256_add_pd(z0, z2);
        const __m256d z6 = _mm256_sub_pd(z1, z3);
        const __m256d z7 = _mm256_add_pd(z1, z3);
        const __m256d z8 = _mm256_sub_pd(z5, z7);
        const __m256d z9 = _mm256_add_pd(z5, z7);
        const __m256d z11 = _mm256_fnmadd_pd(_ZW0_s, _mm256_permute_pd(z6, 0x5), z4);
        const __m256d z12 = _mm256_fmadd_pd(_ZW0_s, _mm256_permute_pd(z6, 0x5), z4);
        _mm256_storeu_pd(&S[64], z9);
        _mm256_storeu_pd(&S[68], z12);
        _mm256_storeu_pd(&S[72], z8);
        _mm256_storeu_pd(&S[76], z11);
        }
        { /* PASS 1a.1.1: legs {(b*4+1)*4+1} -> S[20..23] */
        const __m256d z0 = _mm256_loadu_pd(&zin[2*((size_t)5*Ls + k)]);
        const __m256d z1 = _mm256_loadu_pd(&zin[2*((size_t)21*Ls + k)]);
        const __m256d z2 = _mm256_xor_pd(_mm256_loadu_pd(&zin[2*((size_t)27*Ls + k)]), _mm256_setr_pd(0.0, -0.0, 0.0, -0.0));
        const __m256d z3 = _mm256_xor_pd(_mm256_loadu_pd(&zin[2*((size_t)11*Ls + k)]), _mm256_setr_pd(0.0, -0.0, 0.0, -0.0));
        const __m256d z4 = _mm256_sub_pd(z0, z2);
        const __m256d z5 = _mm256_add_pd(z0, z2);
        const __m256d z6 = _mm256_sub_pd(z1, z3);
        const __m256d z7 = _mm256_add_pd(z1, z3);
        const __m256d z8 = _mm256_sub_pd(z5, z7);
        const __m256d z9 = _mm256_add_pd(z5, z7);
        const __m256d z11 = _mm256_fnmadd_pd(_ZW0_s, _mm256_permute_pd(z6, 0x5), z4);
        const __m256d z12 = _mm256_fmadd_pd(_ZW0_s, _mm256_permute_pd(z6, 0x5), z4);
        _mm256_storeu_pd(&S[80], z9);
        _mm256_storeu_pd(&S[84], z12);
        _mm256_storeu_pd(&S[88], z8);
        _mm256_storeu_pd(&S[92], z11);
        }
        { /* PASS 1a.1.2: legs {(b*4+2)*4+1} -> S[24..27] */
        const __m256d z0 = _mm256_loadu_pd(&zin[2*((size_t)9*Ls + k)]);
        const __m256d z1 = _mm256_loadu_pd(&zin[2*((size_t)25*Ls + k)]);
        const __m256d z2 = _mm256_xor_pd(_mm256_loadu_pd(&zin[2*((size_t)23*Ls + k)]), _mm256_setr_pd(0.0, -0.0, 0.0, -0.0));
        const __m256d z3 = _mm256_xor_pd(_mm256_loadu_pd(&zin[2*((size_t)7*Ls + k)]), _mm256_setr_pd(0.0, -0.0, 0.0, -0.0));
        const __m256d z4 = _mm256_sub_pd(z0, z2);
        const __m256d z5 = _mm256_add_pd(z0, z2);
        const __m256d z6 = _mm256_sub_pd(z1, z3);
        const __m256d z7 = _mm256_add_pd(z1, z3);
        const __m256d z8 = _mm256_sub_pd(z5, z7);
        const __m256d z9 = _mm256_add_pd(z5, z7);
        const __m256d z11 = _mm256_fnmadd_pd(_ZW0_s, _mm256_permute_pd(z6, 0x5), z4);
        const __m256d z12 = _mm256_fmadd_pd(_ZW0_s, _mm256_permute_pd(z6, 0x5), z4);
        _mm256_storeu_pd(&S[96], z9);
        _mm256_storeu_pd(&S[100], z12);
        _mm256_storeu_pd(&S[104], z8);
        _mm256_storeu_pd(&S[108], z11);
        }
        { /* PASS 1a.1.3: legs {(b*4+3)*4+1} -> S[28..31] */
        const __m256d z0 = _mm256_loadu_pd(&zin[2*((size_t)13*Ls + k)]);
        const __m256d z1 = _mm256_loadu_pd(&zin[2*((size_t)29*Ls + k)]);
        const __m256d z2 = _mm256_xor_pd(_mm256_loadu_pd(&zin[2*((size_t)19*Ls + k)]), _mm256_setr_pd(0.0, -0.0, 0.0, -0.0));
        const __m256d z3 = _mm256_xor_pd(_mm256_loadu_pd(&zin[2*((size_t)3*Ls + k)]), _mm256_setr_pd(0.0, -0.0, 0.0, -0.0));
        const __m256d z4 = _mm256_sub_pd(z0, z2);
        const __m256d z5 = _mm256_add_pd(z0, z2);
        const __m256d z6 = _mm256_sub_pd(z1, z3);
        const __m256d z7 = _mm256_add_pd(z1, z3);
        const __m256d z8 = _mm256_sub_pd(z5, z7);
        const __m256d z9 = _mm256_add_pd(z5, z7);
        const __m256d z11 = _mm256_fnmadd_pd(_ZW0_s, _mm256_permute_pd(z6, 0x5), z4);
        const __m256d z12 = _mm256_fmadd_pd(_ZW0_s, _mm256_permute_pd(z6, 0x5), z4);
        _mm256_storeu_pd(&S[112], z9);
        _mm256_storeu_pd(&S[116], z12);
        _mm256_storeu_pd(&S[120], z8);
        _mm256_storeu_pd(&S[124], z11);
        }
        { /* PASS 1a.2.0: legs {(b*4+0)*4+2} -> S[32..35] */
        const __m256d z0 = _mm256_loadu_pd(&zin[2*((size_t)2*Ls + k)]);
        const __m256d z1 = _mm256_loadu_pd(&zin[2*((size_t)18*Ls + k)]);
        const __m256d z2 = _mm256_xor_pd(_mm256_loadu_pd(&zin[2*((size_t)30*Ls + k)]), _mm256_setr_pd(0.0, -0.0, 0.0, -0.0));
        const __m256d z3 = _mm256_xor_pd(_mm256_loadu_pd(&zin[2*((size_t)14*Ls + k)]), _mm256_setr_pd(0.0, -0.0, 0.0, -0.0));
        const __m256d z4 = _mm256_sub_pd(z0, z2);
        const __m256d z5 = _mm256_add_pd(z0, z2);
        const __m256d z6 = _mm256_sub_pd(z1, z3);
        const __m256d z7 = _mm256_add_pd(z1, z3);
        const __m256d z8 = _mm256_sub_pd(z5, z7);
        const __m256d z9 = _mm256_add_pd(z5, z7);
        const __m256d z11 = _mm256_fnmadd_pd(_ZW0_s, _mm256_permute_pd(z6, 0x5), z4);
        const __m256d z12 = _mm256_fmadd_pd(_ZW0_s, _mm256_permute_pd(z6, 0x5), z4);
        _mm256_storeu_pd(&S[128], z9);
        _mm256_storeu_pd(&S[132], z12);
        _mm256_storeu_pd(&S[136], z8);
        _mm256_storeu_pd(&S[140], z11);
        }
        { /* PASS 1a.2.1: legs {(b*4+1)*4+2} -> S[36..39] */
        const __m256d z0 = _mm256_loadu_pd(&zin[2*((size_t)6*Ls + k)]);
        const __m256d z1 = _mm256_loadu_pd(&zin[2*((size_t)22*Ls + k)]);
        const __m256d z2 = _mm256_xor_pd(_mm256_loadu_pd(&zin[2*((size_t)26*Ls + k)]), _mm256_setr_pd(0.0, -0.0, 0.0, -0.0));
        const __m256d z3 = _mm256_xor_pd(_mm256_loadu_pd(&zin[2*((size_t)10*Ls + k)]), _mm256_setr_pd(0.0, -0.0, 0.0, -0.0));
        const __m256d z4 = _mm256_sub_pd(z0, z2);
        const __m256d z5 = _mm256_add_pd(z0, z2);
        const __m256d z6 = _mm256_sub_pd(z1, z3);
        const __m256d z7 = _mm256_add_pd(z1, z3);
        const __m256d z8 = _mm256_sub_pd(z5, z7);
        const __m256d z9 = _mm256_add_pd(z5, z7);
        const __m256d z11 = _mm256_fnmadd_pd(_ZW0_s, _mm256_permute_pd(z6, 0x5), z4);
        const __m256d z12 = _mm256_fmadd_pd(_ZW0_s, _mm256_permute_pd(z6, 0x5), z4);
        _mm256_storeu_pd(&S[144], z9);
        _mm256_storeu_pd(&S[148], z12);
        _mm256_storeu_pd(&S[152], z8);
        _mm256_storeu_pd(&S[156], z11);
        }
        { /* PASS 1a.2.2: legs {(b*4+2)*4+2} -> S[40..43] */
        const __m256d z0 = _mm256_loadu_pd(&zin[2*((size_t)10*Ls + k)]);
        const __m256d z1 = _mm256_loadu_pd(&zin[2*((size_t)26*Ls + k)]);
        const __m256d z2 = _mm256_xor_pd(_mm256_loadu_pd(&zin[2*((size_t)22*Ls + k)]), _mm256_setr_pd(0.0, -0.0, 0.0, -0.0));
        const __m256d z3 = _mm256_xor_pd(_mm256_loadu_pd(&zin[2*((size_t)6*Ls + k)]), _mm256_setr_pd(0.0, -0.0, 0.0, -0.0));
        const __m256d z4 = _mm256_sub_pd(z0, z2);
        const __m256d z5 = _mm256_add_pd(z0, z2);
        const __m256d z6 = _mm256_sub_pd(z1, z3);
        const __m256d z7 = _mm256_add_pd(z1, z3);
        const __m256d z8 = _mm256_sub_pd(z5, z7);
        const __m256d z9 = _mm256_add_pd(z5, z7);
        const __m256d z11 = _mm256_fnmadd_pd(_ZW0_s, _mm256_permute_pd(z6, 0x5), z4);
        const __m256d z12 = _mm256_fmadd_pd(_ZW0_s, _mm256_permute_pd(z6, 0x5), z4);
        _mm256_storeu_pd(&S[160], z9);
        _mm256_storeu_pd(&S[164], z12);
        _mm256_storeu_pd(&S[168], z8);
        _mm256_storeu_pd(&S[172], z11);
        }
        { /* PASS 1a.2.3: legs {(b*4+3)*4+2} -> S[44..47] */
        const __m256d z0 = _mm256_loadu_pd(&zin[2*((size_t)14*Ls + k)]);
        const __m256d z1 = _mm256_loadu_pd(&zin[2*((size_t)30*Ls + k)]);
        const __m256d z2 = _mm256_xor_pd(_mm256_loadu_pd(&zin[2*((size_t)18*Ls + k)]), _mm256_setr_pd(0.0, -0.0, 0.0, -0.0));
        const __m256d z3 = _mm256_xor_pd(_mm256_loadu_pd(&zin[2*((size_t)2*Ls + k)]), _mm256_setr_pd(0.0, -0.0, 0.0, -0.0));
        const __m256d z4 = _mm256_sub_pd(z0, z2);
        const __m256d z5 = _mm256_add_pd(z0, z2);
        const __m256d z6 = _mm256_sub_pd(z1, z3);
        const __m256d z7 = _mm256_add_pd(z1, z3);
        const __m256d z8 = _mm256_sub_pd(z5, z7);
        const __m256d z9 = _mm256_add_pd(z5, z7);
        const __m256d z11 = _mm256_fnmadd_pd(_ZW0_s, _mm256_permute_pd(z6, 0x5), z4);
        const __m256d z12 = _mm256_fmadd_pd(_ZW0_s, _mm256_permute_pd(z6, 0x5), z4);
        _mm256_storeu_pd(&S[176], z9);
        _mm256_storeu_pd(&S[180], z12);
        _mm256_storeu_pd(&S[184], z8);
        _mm256_storeu_pd(&S[188], z11);
        }
        { /* PASS 1a.3.0: legs {(b*4+0)*4+3} -> S[48..51] */
        const __m256d z0 = _mm256_loadu_pd(&zin[2*((size_t)3*Ls + k)]);
        const __m256d z1 = _mm256_loadu_pd(&zin[2*((size_t)19*Ls + k)]);
        const __m256d z2 = _mm256_xor_pd(_mm256_loadu_pd(&zin[2*((size_t)29*Ls + k)]), _mm256_setr_pd(0.0, -0.0, 0.0, -0.0));
        const __m256d z3 = _mm256_xor_pd(_mm256_loadu_pd(&zin[2*((size_t)13*Ls + k)]), _mm256_setr_pd(0.0, -0.0, 0.0, -0.0));
        const __m256d z4 = _mm256_sub_pd(z0, z2);
        const __m256d z5 = _mm256_add_pd(z0, z2);
        const __m256d z6 = _mm256_sub_pd(z1, z3);
        const __m256d z7 = _mm256_add_pd(z1, z3);
        const __m256d z8 = _mm256_sub_pd(z5, z7);
        const __m256d z9 = _mm256_add_pd(z5, z7);
        const __m256d z11 = _mm256_fnmadd_pd(_ZW0_s, _mm256_permute_pd(z6, 0x5), z4);
        const __m256d z12 = _mm256_fmadd_pd(_ZW0_s, _mm256_permute_pd(z6, 0x5), z4);
        _mm256_storeu_pd(&S[192], z9);
        _mm256_storeu_pd(&S[196], z12);
        _mm256_storeu_pd(&S[200], z8);
        _mm256_storeu_pd(&S[204], z11);
        }
        { /* PASS 1a.3.1: legs {(b*4+1)*4+3} -> S[52..55] */
        const __m256d z0 = _mm256_loadu_pd(&zin[2*((size_t)7*Ls + k)]);
        const __m256d z1 = _mm256_loadu_pd(&zin[2*((size_t)23*Ls + k)]);
        const __m256d z2 = _mm256_xor_pd(_mm256_loadu_pd(&zin[2*((size_t)25*Ls + k)]), _mm256_setr_pd(0.0, -0.0, 0.0, -0.0));
        const __m256d z3 = _mm256_xor_pd(_mm256_loadu_pd(&zin[2*((size_t)9*Ls + k)]), _mm256_setr_pd(0.0, -0.0, 0.0, -0.0));
        const __m256d z4 = _mm256_sub_pd(z0, z2);
        const __m256d z5 = _mm256_add_pd(z0, z2);
        const __m256d z6 = _mm256_sub_pd(z1, z3);
        const __m256d z7 = _mm256_add_pd(z1, z3);
        const __m256d z8 = _mm256_sub_pd(z5, z7);
        const __m256d z9 = _mm256_add_pd(z5, z7);
        const __m256d z11 = _mm256_fnmadd_pd(_ZW0_s, _mm256_permute_pd(z6, 0x5), z4);
        const __m256d z12 = _mm256_fmadd_pd(_ZW0_s, _mm256_permute_pd(z6, 0x5), z4);
        _mm256_storeu_pd(&S[208], z9);
        _mm256_storeu_pd(&S[212], z12);
        _mm256_storeu_pd(&S[216], z8);
        _mm256_storeu_pd(&S[220], z11);
        }
        { /* PASS 1a.3.2: legs {(b*4+2)*4+3} -> S[56..59] */
        const __m256d z0 = _mm256_loadu_pd(&zin[2*((size_t)11*Ls + k)]);
        const __m256d z1 = _mm256_loadu_pd(&zin[2*((size_t)27*Ls + k)]);
        const __m256d z2 = _mm256_xor_pd(_mm256_loadu_pd(&zin[2*((size_t)21*Ls + k)]), _mm256_setr_pd(0.0, -0.0, 0.0, -0.0));
        const __m256d z3 = _mm256_xor_pd(_mm256_loadu_pd(&zin[2*((size_t)5*Ls + k)]), _mm256_setr_pd(0.0, -0.0, 0.0, -0.0));
        const __m256d z4 = _mm256_sub_pd(z0, z2);
        const __m256d z5 = _mm256_add_pd(z0, z2);
        const __m256d z6 = _mm256_sub_pd(z1, z3);
        const __m256d z7 = _mm256_add_pd(z1, z3);
        const __m256d z8 = _mm256_sub_pd(z5, z7);
        const __m256d z9 = _mm256_add_pd(z5, z7);
        const __m256d z11 = _mm256_fnmadd_pd(_ZW0_s, _mm256_permute_pd(z6, 0x5), z4);
        const __m256d z12 = _mm256_fmadd_pd(_ZW0_s, _mm256_permute_pd(z6, 0x5), z4);
        _mm256_storeu_pd(&S[224], z9);
        _mm256_storeu_pd(&S[228], z12);
        _mm256_storeu_pd(&S[232], z8);
        _mm256_storeu_pd(&S[236], z11);
        }
        { /* PASS 1a.3.3: legs {(b*4+3)*4+3} -> S[60..63] */
        const __m256d z0 = _mm256_loadu_pd(&zin[2*((size_t)15*Ls + k)]);
        const __m256d z1 = _mm256_loadu_pd(&zin[2*((size_t)31*Ls + k)]);
        const __m256d z2 = _mm256_xor_pd(_mm256_loadu_pd(&zin[2*((size_t)17*Ls + k)]), _mm256_setr_pd(0.0, -0.0, 0.0, -0.0));
        const __m256d z3 = _mm256_xor_pd(_mm256_loadu_pd(&zin[2*((size_t)1*Ls + k)]), _mm256_setr_pd(0.0, -0.0, 0.0, -0.0));
        const __m256d z4 = _mm256_sub_pd(z0, z2);
        const __m256d z5 = _mm256_add_pd(z0, z2);
        const __m256d z6 = _mm256_sub_pd(z1, z3);
        const __m256d z7 = _mm256_add_pd(z1, z3);
        const __m256d z8 = _mm256_sub_pd(z5, z7);
        const __m256d z9 = _mm256_add_pd(z5, z7);
        const __m256d z11 = _mm256_fnmadd_pd(_ZW0_s, _mm256_permute_pd(z6, 0x5), z4);
        const __m256d z12 = _mm256_fmadd_pd(_ZW0_s, _mm256_permute_pd(z6, 0x5), z4);
        _mm256_storeu_pd(&S[240], z9);
        _mm256_storeu_pd(&S[244], z12);
        _mm256_storeu_pd(&S[248], z8);
        _mm256_storeu_pd(&S[252], z11);
        }
        { /* PASS 1b.0.0: S[0 + c*4 + 0] -> S[0 + 0 + 4*k] */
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
        _mm256_storeu_pd(&S[0], z9);
        _mm256_storeu_pd(&S[16], z12);
        _mm256_storeu_pd(&S[32], z8);
        _mm256_storeu_pd(&S[48], z11);
        }
        { /* PASS 1b.0.1: S[0 + c*4 + 1] -> S[0 + 1 + 4*k] */
        const __m256d z0 = _mm256_loadu_pd(&S[4]);
        const __m256d z1 = _mm256_loadu_pd(&S[20]);
        const __m256d z2 = _mm256_loadu_pd(&S[36]);
        const __m256d z3 = _mm256_loadu_pd(&S[52]);
        const __m256d z4 = _mm256_fmadd_pd(_ZW1_c, z1, _mm256_mul_pd(_ZW1_s, _mm256_permute_pd(z1, 0x5)));
        const __m256d z5 = _mm256_fmadd_pd(_ZW2_c, z2, _mm256_mul_pd(_ZW2_s, _mm256_permute_pd(z2, 0x5)));
        const __m256d z7 = _mm256_sub_pd(z0, z5);
        const __m256d z8 = _mm256_add_pd(z0, z5);
        const __m256d z6 = _mm256_fmadd_pd(_ZW3_c, z3, _mm256_mul_pd(_ZW3_s, _mm256_permute_pd(z3, 0x5)));
        const __m256d z9 = _mm256_sub_pd(z4, z6);
        const __m256d z10 = _mm256_add_pd(z4, z6);
        const __m256d z11 = _mm256_sub_pd(z8, z10);
        const __m256d z12 = _mm256_add_pd(z8, z10);
        const __m256d z14 = _mm256_fnmadd_pd(_ZW0_s, _mm256_permute_pd(z9, 0x5), z7);
        const __m256d z15 = _mm256_fmadd_pd(_ZW0_s, _mm256_permute_pd(z9, 0x5), z7);
        _mm256_storeu_pd(&S[4], z12);
        _mm256_storeu_pd(&S[20], z15);
        _mm256_storeu_pd(&S[36], z11);
        _mm256_storeu_pd(&S[52], z14);
        }
        { /* PASS 1b.0.2: S[0 + c*4 + 2] -> S[0 + 2 + 4*k] */
        const __m256d z0 = _mm256_loadu_pd(&S[8]);
        const __m256d z1 = _mm256_loadu_pd(&S[24]);
        const __m256d z2 = _mm256_loadu_pd(&S[40]);
        const __m256d z3 = _mm256_loadu_pd(&S[56]);
        const __m256d z4 = _mm256_fmadd_pd(_ZW2_c, z1, _mm256_mul_pd(_ZW2_s, _mm256_permute_pd(z1, 0x5)));
        const __m256d z7 = _mm256_fnmadd_pd(_ZW0_s, _mm256_permute_pd(z2, 0x5), z0);
        const __m256d z8 = _mm256_fmadd_pd(_ZW0_s, _mm256_permute_pd(z2, 0x5), z0);
        const __m256d z6 = _mm256_fmadd_pd(_ZW4_c, z3, _mm256_mul_pd(_ZW4_s, _mm256_permute_pd(z3, 0x5)));
        const __m256d z9 = _mm256_sub_pd(z4, z6);
        const __m256d z10 = _mm256_add_pd(z4, z6);
        const __m256d z11 = _mm256_sub_pd(z8, z10);
        const __m256d z12 = _mm256_add_pd(z8, z10);
        const __m256d z14 = _mm256_fnmadd_pd(_ZW0_s, _mm256_permute_pd(z9, 0x5), z7);
        const __m256d z15 = _mm256_fmadd_pd(_ZW0_s, _mm256_permute_pd(z9, 0x5), z7);
        _mm256_storeu_pd(&S[8], z12);
        _mm256_storeu_pd(&S[24], z15);
        _mm256_storeu_pd(&S[40], z11);
        _mm256_storeu_pd(&S[56], z14);
        }
        { /* PASS 1b.0.3: S[0 + c*4 + 3] -> S[0 + 3 + 4*k] */
        const __m256d z0 = _mm256_loadu_pd(&S[12]);
        const __m256d z1 = _mm256_loadu_pd(&S[28]);
        const __m256d z2 = _mm256_loadu_pd(&S[44]);
        const __m256d z3 = _mm256_loadu_pd(&S[60]);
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
        _mm256_storeu_pd(&S[12], z12);
        _mm256_storeu_pd(&S[28], z15);
        _mm256_storeu_pd(&S[44], z11);
        _mm256_storeu_pd(&S[60], z14);
        }
        { /* PASS 1b.1.0: S[16 + c*4 + 0] -> S[16 + 0 + 4*k] */
        const __m256d z0 = _mm256_loadu_pd(&S[64]);
        const __m256d z1 = _mm256_loadu_pd(&S[80]);
        const __m256d z2 = _mm256_loadu_pd(&S[96]);
        const __m256d z3 = _mm256_loadu_pd(&S[112]);
        const __m256d z4 = _mm256_sub_pd(z0, z2);
        const __m256d z5 = _mm256_add_pd(z0, z2);
        const __m256d z6 = _mm256_sub_pd(z1, z3);
        const __m256d z7 = _mm256_add_pd(z1, z3);
        const __m256d z8 = _mm256_sub_pd(z5, z7);
        const __m256d z9 = _mm256_add_pd(z5, z7);
        const __m256d z11 = _mm256_fnmadd_pd(_ZW0_s, _mm256_permute_pd(z6, 0x5), z4);
        const __m256d z12 = _mm256_fmadd_pd(_ZW0_s, _mm256_permute_pd(z6, 0x5), z4);
        _mm256_storeu_pd(&S[64], z9);
        _mm256_storeu_pd(&S[80], z12);
        _mm256_storeu_pd(&S[96], z8);
        _mm256_storeu_pd(&S[112], z11);
        }
        { /* PASS 1b.1.1: S[16 + c*4 + 1] -> S[16 + 1 + 4*k] */
        const __m256d z0 = _mm256_loadu_pd(&S[68]);
        const __m256d z1 = _mm256_loadu_pd(&S[84]);
        const __m256d z2 = _mm256_loadu_pd(&S[100]);
        const __m256d z3 = _mm256_loadu_pd(&S[116]);
        const __m256d z4 = _mm256_fmadd_pd(_ZW1_c, z1, _mm256_mul_pd(_ZW1_s, _mm256_permute_pd(z1, 0x5)));
        const __m256d z5 = _mm256_fmadd_pd(_ZW2_c, z2, _mm256_mul_pd(_ZW2_s, _mm256_permute_pd(z2, 0x5)));
        const __m256d z7 = _mm256_sub_pd(z0, z5);
        const __m256d z8 = _mm256_add_pd(z0, z5);
        const __m256d z6 = _mm256_fmadd_pd(_ZW3_c, z3, _mm256_mul_pd(_ZW3_s, _mm256_permute_pd(z3, 0x5)));
        const __m256d z9 = _mm256_sub_pd(z4, z6);
        const __m256d z10 = _mm256_add_pd(z4, z6);
        const __m256d z11 = _mm256_sub_pd(z8, z10);
        const __m256d z12 = _mm256_add_pd(z8, z10);
        const __m256d z14 = _mm256_fnmadd_pd(_ZW0_s, _mm256_permute_pd(z9, 0x5), z7);
        const __m256d z15 = _mm256_fmadd_pd(_ZW0_s, _mm256_permute_pd(z9, 0x5), z7);
        _mm256_storeu_pd(&S[68], z12);
        _mm256_storeu_pd(&S[84], z15);
        _mm256_storeu_pd(&S[100], z11);
        _mm256_storeu_pd(&S[116], z14);
        }
        { /* PASS 1b.1.2: S[16 + c*4 + 2] -> S[16 + 2 + 4*k] */
        const __m256d z0 = _mm256_loadu_pd(&S[72]);
        const __m256d z1 = _mm256_loadu_pd(&S[88]);
        const __m256d z2 = _mm256_loadu_pd(&S[104]);
        const __m256d z3 = _mm256_loadu_pd(&S[120]);
        const __m256d z4 = _mm256_fmadd_pd(_ZW2_c, z1, _mm256_mul_pd(_ZW2_s, _mm256_permute_pd(z1, 0x5)));
        const __m256d z7 = _mm256_fnmadd_pd(_ZW0_s, _mm256_permute_pd(z2, 0x5), z0);
        const __m256d z8 = _mm256_fmadd_pd(_ZW0_s, _mm256_permute_pd(z2, 0x5), z0);
        const __m256d z6 = _mm256_fmadd_pd(_ZW4_c, z3, _mm256_mul_pd(_ZW4_s, _mm256_permute_pd(z3, 0x5)));
        const __m256d z9 = _mm256_sub_pd(z4, z6);
        const __m256d z10 = _mm256_add_pd(z4, z6);
        const __m256d z11 = _mm256_sub_pd(z8, z10);
        const __m256d z12 = _mm256_add_pd(z8, z10);
        const __m256d z14 = _mm256_fnmadd_pd(_ZW0_s, _mm256_permute_pd(z9, 0x5), z7);
        const __m256d z15 = _mm256_fmadd_pd(_ZW0_s, _mm256_permute_pd(z9, 0x5), z7);
        _mm256_storeu_pd(&S[72], z12);
        _mm256_storeu_pd(&S[88], z15);
        _mm256_storeu_pd(&S[104], z11);
        _mm256_storeu_pd(&S[120], z14);
        }
        { /* PASS 1b.1.3: S[16 + c*4 + 3] -> S[16 + 3 + 4*k] */
        const __m256d z0 = _mm256_loadu_pd(&S[76]);
        const __m256d z1 = _mm256_loadu_pd(&S[92]);
        const __m256d z2 = _mm256_loadu_pd(&S[108]);
        const __m256d z3 = _mm256_loadu_pd(&S[124]);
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
        _mm256_storeu_pd(&S[76], z12);
        _mm256_storeu_pd(&S[92], z15);
        _mm256_storeu_pd(&S[108], z11);
        _mm256_storeu_pd(&S[124], z14);
        }
        { /* PASS 1b.2.0: S[32 + c*4 + 0] -> S[32 + 0 + 4*k] */
        const __m256d z0 = _mm256_loadu_pd(&S[128]);
        const __m256d z1 = _mm256_loadu_pd(&S[144]);
        const __m256d z2 = _mm256_loadu_pd(&S[160]);
        const __m256d z3 = _mm256_loadu_pd(&S[176]);
        const __m256d z4 = _mm256_sub_pd(z0, z2);
        const __m256d z5 = _mm256_add_pd(z0, z2);
        const __m256d z6 = _mm256_sub_pd(z1, z3);
        const __m256d z7 = _mm256_add_pd(z1, z3);
        const __m256d z8 = _mm256_sub_pd(z5, z7);
        const __m256d z9 = _mm256_add_pd(z5, z7);
        const __m256d z11 = _mm256_fnmadd_pd(_ZW0_s, _mm256_permute_pd(z6, 0x5), z4);
        const __m256d z12 = _mm256_fmadd_pd(_ZW0_s, _mm256_permute_pd(z6, 0x5), z4);
        _mm256_storeu_pd(&S[128], z9);
        _mm256_storeu_pd(&S[144], z12);
        _mm256_storeu_pd(&S[160], z8);
        _mm256_storeu_pd(&S[176], z11);
        }
        { /* PASS 1b.2.1: S[32 + c*4 + 1] -> S[32 + 1 + 4*k] */
        const __m256d z0 = _mm256_loadu_pd(&S[132]);
        const __m256d z1 = _mm256_loadu_pd(&S[148]);
        const __m256d z2 = _mm256_loadu_pd(&S[164]);
        const __m256d z3 = _mm256_loadu_pd(&S[180]);
        const __m256d z4 = _mm256_fmadd_pd(_ZW1_c, z1, _mm256_mul_pd(_ZW1_s, _mm256_permute_pd(z1, 0x5)));
        const __m256d z5 = _mm256_fmadd_pd(_ZW2_c, z2, _mm256_mul_pd(_ZW2_s, _mm256_permute_pd(z2, 0x5)));
        const __m256d z7 = _mm256_sub_pd(z0, z5);
        const __m256d z8 = _mm256_add_pd(z0, z5);
        const __m256d z6 = _mm256_fmadd_pd(_ZW3_c, z3, _mm256_mul_pd(_ZW3_s, _mm256_permute_pd(z3, 0x5)));
        const __m256d z9 = _mm256_sub_pd(z4, z6);
        const __m256d z10 = _mm256_add_pd(z4, z6);
        const __m256d z11 = _mm256_sub_pd(z8, z10);
        const __m256d z12 = _mm256_add_pd(z8, z10);
        const __m256d z14 = _mm256_fnmadd_pd(_ZW0_s, _mm256_permute_pd(z9, 0x5), z7);
        const __m256d z15 = _mm256_fmadd_pd(_ZW0_s, _mm256_permute_pd(z9, 0x5), z7);
        _mm256_storeu_pd(&S[132], z12);
        _mm256_storeu_pd(&S[148], z15);
        _mm256_storeu_pd(&S[164], z11);
        _mm256_storeu_pd(&S[180], z14);
        }
        { /* PASS 1b.2.2: S[32 + c*4 + 2] -> S[32 + 2 + 4*k] */
        const __m256d z0 = _mm256_loadu_pd(&S[136]);
        const __m256d z1 = _mm256_loadu_pd(&S[152]);
        const __m256d z2 = _mm256_loadu_pd(&S[168]);
        const __m256d z3 = _mm256_loadu_pd(&S[184]);
        const __m256d z4 = _mm256_fmadd_pd(_ZW2_c, z1, _mm256_mul_pd(_ZW2_s, _mm256_permute_pd(z1, 0x5)));
        const __m256d z7 = _mm256_fnmadd_pd(_ZW0_s, _mm256_permute_pd(z2, 0x5), z0);
        const __m256d z8 = _mm256_fmadd_pd(_ZW0_s, _mm256_permute_pd(z2, 0x5), z0);
        const __m256d z6 = _mm256_fmadd_pd(_ZW4_c, z3, _mm256_mul_pd(_ZW4_s, _mm256_permute_pd(z3, 0x5)));
        const __m256d z9 = _mm256_sub_pd(z4, z6);
        const __m256d z10 = _mm256_add_pd(z4, z6);
        const __m256d z11 = _mm256_sub_pd(z8, z10);
        const __m256d z12 = _mm256_add_pd(z8, z10);
        const __m256d z14 = _mm256_fnmadd_pd(_ZW0_s, _mm256_permute_pd(z9, 0x5), z7);
        const __m256d z15 = _mm256_fmadd_pd(_ZW0_s, _mm256_permute_pd(z9, 0x5), z7);
        _mm256_storeu_pd(&S[136], z12);
        _mm256_storeu_pd(&S[152], z15);
        _mm256_storeu_pd(&S[168], z11);
        _mm256_storeu_pd(&S[184], z14);
        }
        { /* PASS 1b.2.3: S[32 + c*4 + 3] -> S[32 + 3 + 4*k] */
        const __m256d z0 = _mm256_loadu_pd(&S[140]);
        const __m256d z1 = _mm256_loadu_pd(&S[156]);
        const __m256d z2 = _mm256_loadu_pd(&S[172]);
        const __m256d z3 = _mm256_loadu_pd(&S[188]);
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
        _mm256_storeu_pd(&S[140], z12);
        _mm256_storeu_pd(&S[156], z15);
        _mm256_storeu_pd(&S[172], z11);
        _mm256_storeu_pd(&S[188], z14);
        }
        { /* PASS 1b.3.0: S[48 + c*4 + 0] -> S[48 + 0 + 4*k] */
        const __m256d z0 = _mm256_loadu_pd(&S[192]);
        const __m256d z1 = _mm256_loadu_pd(&S[208]);
        const __m256d z2 = _mm256_loadu_pd(&S[224]);
        const __m256d z3 = _mm256_loadu_pd(&S[240]);
        const __m256d z4 = _mm256_sub_pd(z0, z2);
        const __m256d z5 = _mm256_add_pd(z0, z2);
        const __m256d z6 = _mm256_sub_pd(z1, z3);
        const __m256d z7 = _mm256_add_pd(z1, z3);
        const __m256d z8 = _mm256_sub_pd(z5, z7);
        const __m256d z9 = _mm256_add_pd(z5, z7);
        const __m256d z11 = _mm256_fnmadd_pd(_ZW0_s, _mm256_permute_pd(z6, 0x5), z4);
        const __m256d z12 = _mm256_fmadd_pd(_ZW0_s, _mm256_permute_pd(z6, 0x5), z4);
        _mm256_storeu_pd(&S[192], z9);
        _mm256_storeu_pd(&S[208], z12);
        _mm256_storeu_pd(&S[224], z8);
        _mm256_storeu_pd(&S[240], z11);
        }
        { /* PASS 1b.3.1: S[48 + c*4 + 1] -> S[48 + 1 + 4*k] */
        const __m256d z0 = _mm256_loadu_pd(&S[196]);
        const __m256d z1 = _mm256_loadu_pd(&S[212]);
        const __m256d z2 = _mm256_loadu_pd(&S[228]);
        const __m256d z3 = _mm256_loadu_pd(&S[244]);
        const __m256d z4 = _mm256_fmadd_pd(_ZW1_c, z1, _mm256_mul_pd(_ZW1_s, _mm256_permute_pd(z1, 0x5)));
        const __m256d z5 = _mm256_fmadd_pd(_ZW2_c, z2, _mm256_mul_pd(_ZW2_s, _mm256_permute_pd(z2, 0x5)));
        const __m256d z7 = _mm256_sub_pd(z0, z5);
        const __m256d z8 = _mm256_add_pd(z0, z5);
        const __m256d z6 = _mm256_fmadd_pd(_ZW3_c, z3, _mm256_mul_pd(_ZW3_s, _mm256_permute_pd(z3, 0x5)));
        const __m256d z9 = _mm256_sub_pd(z4, z6);
        const __m256d z10 = _mm256_add_pd(z4, z6);
        const __m256d z11 = _mm256_sub_pd(z8, z10);
        const __m256d z12 = _mm256_add_pd(z8, z10);
        const __m256d z14 = _mm256_fnmadd_pd(_ZW0_s, _mm256_permute_pd(z9, 0x5), z7);
        const __m256d z15 = _mm256_fmadd_pd(_ZW0_s, _mm256_permute_pd(z9, 0x5), z7);
        _mm256_storeu_pd(&S[196], z12);
        _mm256_storeu_pd(&S[212], z15);
        _mm256_storeu_pd(&S[228], z11);
        _mm256_storeu_pd(&S[244], z14);
        }
        { /* PASS 1b.3.2: S[48 + c*4 + 2] -> S[48 + 2 + 4*k] */
        const __m256d z0 = _mm256_loadu_pd(&S[200]);
        const __m256d z1 = _mm256_loadu_pd(&S[216]);
        const __m256d z2 = _mm256_loadu_pd(&S[232]);
        const __m256d z3 = _mm256_loadu_pd(&S[248]);
        const __m256d z4 = _mm256_fmadd_pd(_ZW2_c, z1, _mm256_mul_pd(_ZW2_s, _mm256_permute_pd(z1, 0x5)));
        const __m256d z7 = _mm256_fnmadd_pd(_ZW0_s, _mm256_permute_pd(z2, 0x5), z0);
        const __m256d z8 = _mm256_fmadd_pd(_ZW0_s, _mm256_permute_pd(z2, 0x5), z0);
        const __m256d z6 = _mm256_fmadd_pd(_ZW4_c, z3, _mm256_mul_pd(_ZW4_s, _mm256_permute_pd(z3, 0x5)));
        const __m256d z9 = _mm256_sub_pd(z4, z6);
        const __m256d z10 = _mm256_add_pd(z4, z6);
        const __m256d z11 = _mm256_sub_pd(z8, z10);
        const __m256d z12 = _mm256_add_pd(z8, z10);
        const __m256d z14 = _mm256_fnmadd_pd(_ZW0_s, _mm256_permute_pd(z9, 0x5), z7);
        const __m256d z15 = _mm256_fmadd_pd(_ZW0_s, _mm256_permute_pd(z9, 0x5), z7);
        _mm256_storeu_pd(&S[200], z12);
        _mm256_storeu_pd(&S[216], z15);
        _mm256_storeu_pd(&S[232], z11);
        _mm256_storeu_pd(&S[248], z14);
        }
        { /* PASS 1b.3.3: S[48 + c*4 + 3] -> S[48 + 3 + 4*k] */
        const __m256d z0 = _mm256_loadu_pd(&S[204]);
        const __m256d z1 = _mm256_loadu_pd(&S[220]);
        const __m256d z2 = _mm256_loadu_pd(&S[236]);
        const __m256d z3 = _mm256_loadu_pd(&S[252]);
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
        _mm256_storeu_pd(&S[204], z12);
        _mm256_storeu_pd(&S[220], z15);
        _mm256_storeu_pd(&S[236], z11);
        _mm256_storeu_pd(&S[252], z14);
        }
        { /* PASS 2.0: S[i*16+0] -> X[0 + 16*k2] */
        const __m256d z0 = _mm256_loadu_pd(&S[0]);
        const __m256d z1 = _mm256_loadu_pd(&S[64]);
        const __m256d z2 = _mm256_loadu_pd(&S[128]);
        const __m256d z3 = _mm256_loadu_pd(&S[192]);
        const __m256d z4 = _mm256_sub_pd(z0, z2);
        const __m256d z5 = _mm256_add_pd(z0, z2);
        const __m256d z6 = _mm256_sub_pd(z1, z3);
        const __m256d z7 = _mm256_add_pd(z1, z3);
        const __m256d z8 = _mm256_sub_pd(z5, z7);
        const __m256d z9 = _mm256_add_pd(z5, z7);
        const __m256d z11 = _mm256_fnmadd_pd(_ZW0_s, _mm256_permute_pd(z6, 0x5), z4);
        const __m256d z12 = _mm256_fmadd_pd(_ZW0_s, _mm256_permute_pd(z6, 0x5), z4);
        _mm_store_sd(&zout[(size_t)0*OLs + k], _mm256_castpd256_pd128(z9)); _mm_store_sd(&zout[(size_t)0*OLs + k + 1], _mm256_extractf128_pd(z9, 1));
        _mm_store_sd(&zout[(size_t)16*OLs + k], _mm256_castpd256_pd128(z12)); _mm_store_sd(&zout[(size_t)16*OLs + k + 1], _mm256_extractf128_pd(z12, 1));
        _mm_store_sd(&zout[(size_t)32*OLs + k], _mm256_castpd256_pd128(z8)); _mm_store_sd(&zout[(size_t)32*OLs + k + 1], _mm256_extractf128_pd(z8, 1));
        _mm_store_sd(&zout[(size_t)48*OLs + k], _mm256_castpd256_pd128(z11)); _mm_store_sd(&zout[(size_t)48*OLs + k + 1], _mm256_extractf128_pd(z11, 1));
        }
        { /* PASS 2.1: S[i*16+1] -> X[1 + 16*k2] */
        const __m256d z0 = _mm256_loadu_pd(&S[4]);
        const __m256d z1 = _mm256_loadu_pd(&S[68]);
        const __m256d z2 = _mm256_loadu_pd(&S[132]);
        const __m256d z3 = _mm256_loadu_pd(&S[196]);
        const __m256d z4 = _mm256_fmadd_pd(_ZW6_c, z1, _mm256_mul_pd(_ZW6_s, _mm256_permute_pd(z1, 0x5)));
        const __m256d z5 = _mm256_fmadd_pd(_ZW7_c, z2, _mm256_mul_pd(_ZW7_s, _mm256_permute_pd(z2, 0x5)));
        const __m256d z7 = _mm256_sub_pd(z0, z5);
        const __m256d z8 = _mm256_add_pd(z0, z5);
        const __m256d z6 = _mm256_fmadd_pd(_ZW8_c, z3, _mm256_mul_pd(_ZW8_s, _mm256_permute_pd(z3, 0x5)));
        const __m256d z9 = _mm256_sub_pd(z4, z6);
        const __m256d z10 = _mm256_add_pd(z4, z6);
        const __m256d z11 = _mm256_sub_pd(z8, z10);
        const __m256d z12 = _mm256_add_pd(z8, z10);
        const __m256d z14 = _mm256_fnmadd_pd(_ZW0_s, _mm256_permute_pd(z9, 0x5), z7);
        const __m256d z15 = _mm256_fmadd_pd(_ZW0_s, _mm256_permute_pd(z9, 0x5), z7);
        _mm_store_sd(&zout[(size_t)1*OLs + k], _mm256_castpd256_pd128(z12)); _mm_store_sd(&zout[(size_t)1*OLs + k + 1], _mm256_extractf128_pd(z12, 1));
        _mm_store_sd(&zout[(size_t)17*OLs + k], _mm256_castpd256_pd128(z15)); _mm_store_sd(&zout[(size_t)17*OLs + k + 1], _mm256_extractf128_pd(z15, 1));
        _mm_store_sd(&zout[(size_t)33*OLs + k], _mm256_castpd256_pd128(z11)); _mm_store_sd(&zout[(size_t)33*OLs + k + 1], _mm256_extractf128_pd(z11, 1));
        _mm_store_sd(&zout[(size_t)49*OLs + k], _mm256_castpd256_pd128(z14)); _mm_store_sd(&zout[(size_t)49*OLs + k + 1], _mm256_extractf128_pd(z14, 1));
        }
        { /* PASS 2.2: S[i*16+2] -> X[2 + 16*k2] */
        const __m256d z0 = _mm256_loadu_pd(&S[8]);
        const __m256d z1 = _mm256_loadu_pd(&S[72]);
        const __m256d z2 = _mm256_loadu_pd(&S[136]);
        const __m256d z3 = _mm256_loadu_pd(&S[200]);
        const __m256d z4 = _mm256_fmadd_pd(_ZW7_c, z1, _mm256_mul_pd(_ZW7_s, _mm256_permute_pd(z1, 0x5)));
        const __m256d z5 = _mm256_fmadd_pd(_ZW1_c, z2, _mm256_mul_pd(_ZW1_s, _mm256_permute_pd(z2, 0x5)));
        const __m256d z7 = _mm256_sub_pd(z0, z5);
        const __m256d z8 = _mm256_add_pd(z0, z5);
        const __m256d z6 = _mm256_fmadd_pd(_ZW9_c, z3, _mm256_mul_pd(_ZW9_s, _mm256_permute_pd(z3, 0x5)));
        const __m256d z9 = _mm256_sub_pd(z4, z6);
        const __m256d z10 = _mm256_add_pd(z4, z6);
        const __m256d z11 = _mm256_sub_pd(z8, z10);
        const __m256d z12 = _mm256_add_pd(z8, z10);
        const __m256d z14 = _mm256_fnmadd_pd(_ZW0_s, _mm256_permute_pd(z9, 0x5), z7);
        const __m256d z15 = _mm256_fmadd_pd(_ZW0_s, _mm256_permute_pd(z9, 0x5), z7);
        _mm_store_sd(&zout[(size_t)2*OLs + k], _mm256_castpd256_pd128(z12)); _mm_store_sd(&zout[(size_t)2*OLs + k + 1], _mm256_extractf128_pd(z12, 1));
        _mm_store_sd(&zout[(size_t)18*OLs + k], _mm256_castpd256_pd128(z15)); _mm_store_sd(&zout[(size_t)18*OLs + k + 1], _mm256_extractf128_pd(z15, 1));
        _mm_store_sd(&zout[(size_t)34*OLs + k], _mm256_castpd256_pd128(z11)); _mm_store_sd(&zout[(size_t)34*OLs + k + 1], _mm256_extractf128_pd(z11, 1));
        _mm_store_sd(&zout[(size_t)50*OLs + k], _mm256_castpd256_pd128(z14)); _mm_store_sd(&zout[(size_t)50*OLs + k + 1], _mm256_extractf128_pd(z14, 1));
        }
        { /* PASS 2.3: S[i*16+3] -> X[3 + 16*k2] */
        const __m256d z0 = _mm256_loadu_pd(&S[12]);
        const __m256d z1 = _mm256_loadu_pd(&S[76]);
        const __m256d z2 = _mm256_loadu_pd(&S[140]);
        const __m256d z3 = _mm256_loadu_pd(&S[204]);
        const __m256d z4 = _mm256_fmadd_pd(_ZW8_c, z1, _mm256_mul_pd(_ZW8_s, _mm256_permute_pd(z1, 0x5)));
        const __m256d z5 = _mm256_fmadd_pd(_ZW9_c, z2, _mm256_mul_pd(_ZW9_s, _mm256_permute_pd(z2, 0x5)));
        const __m256d z7 = _mm256_sub_pd(z0, z5);
        const __m256d z8 = _mm256_add_pd(z0, z5);
        const __m256d z6 = _mm256_fmadd_pd(_ZW10_c, z3, _mm256_mul_pd(_ZW10_s, _mm256_permute_pd(z3, 0x5)));
        const __m256d z9 = _mm256_sub_pd(z4, z6);
        const __m256d z10 = _mm256_add_pd(z4, z6);
        const __m256d z11 = _mm256_sub_pd(z8, z10);
        const __m256d z12 = _mm256_add_pd(z8, z10);
        const __m256d z14 = _mm256_fnmadd_pd(_ZW0_s, _mm256_permute_pd(z9, 0x5), z7);
        const __m256d z15 = _mm256_fmadd_pd(_ZW0_s, _mm256_permute_pd(z9, 0x5), z7);
        _mm_store_sd(&zout[(size_t)3*OLs + k], _mm256_castpd256_pd128(z12)); _mm_store_sd(&zout[(size_t)3*OLs + k + 1], _mm256_extractf128_pd(z12, 1));
        _mm_store_sd(&zout[(size_t)19*OLs + k], _mm256_castpd256_pd128(z15)); _mm_store_sd(&zout[(size_t)19*OLs + k + 1], _mm256_extractf128_pd(z15, 1));
        _mm_store_sd(&zout[(size_t)35*OLs + k], _mm256_castpd256_pd128(z11)); _mm_store_sd(&zout[(size_t)35*OLs + k + 1], _mm256_extractf128_pd(z11, 1));
        _mm_store_sd(&zout[(size_t)51*OLs + k], _mm256_castpd256_pd128(z14)); _mm_store_sd(&zout[(size_t)51*OLs + k + 1], _mm256_extractf128_pd(z14, 1));
        }
        { /* PASS 2.4: S[i*16+4] -> X[4 + 16*k2] */
        const __m256d z0 = _mm256_loadu_pd(&S[16]);
        const __m256d z1 = _mm256_loadu_pd(&S[80]);
        const __m256d z2 = _mm256_loadu_pd(&S[144]);
        const __m256d z3 = _mm256_loadu_pd(&S[208]);
        const __m256d z4 = _mm256_fmadd_pd(_ZW1_c, z1, _mm256_mul_pd(_ZW1_s, _mm256_permute_pd(z1, 0x5)));
        const __m256d z5 = _mm256_fmadd_pd(_ZW2_c, z2, _mm256_mul_pd(_ZW2_s, _mm256_permute_pd(z2, 0x5)));
        const __m256d z7 = _mm256_sub_pd(z0, z5);
        const __m256d z8 = _mm256_add_pd(z0, z5);
        const __m256d z6 = _mm256_fmadd_pd(_ZW3_c, z3, _mm256_mul_pd(_ZW3_s, _mm256_permute_pd(z3, 0x5)));
        const __m256d z9 = _mm256_sub_pd(z4, z6);
        const __m256d z10 = _mm256_add_pd(z4, z6);
        const __m256d z11 = _mm256_sub_pd(z8, z10);
        const __m256d z12 = _mm256_add_pd(z8, z10);
        const __m256d z14 = _mm256_fnmadd_pd(_ZW0_s, _mm256_permute_pd(z9, 0x5), z7);
        const __m256d z15 = _mm256_fmadd_pd(_ZW0_s, _mm256_permute_pd(z9, 0x5), z7);
        _mm_store_sd(&zout[(size_t)4*OLs + k], _mm256_castpd256_pd128(z12)); _mm_store_sd(&zout[(size_t)4*OLs + k + 1], _mm256_extractf128_pd(z12, 1));
        _mm_store_sd(&zout[(size_t)20*OLs + k], _mm256_castpd256_pd128(z15)); _mm_store_sd(&zout[(size_t)20*OLs + k + 1], _mm256_extractf128_pd(z15, 1));
        _mm_store_sd(&zout[(size_t)36*OLs + k], _mm256_castpd256_pd128(z11)); _mm_store_sd(&zout[(size_t)36*OLs + k + 1], _mm256_extractf128_pd(z11, 1));
        _mm_store_sd(&zout[(size_t)52*OLs + k], _mm256_castpd256_pd128(z14)); _mm_store_sd(&zout[(size_t)52*OLs + k + 1], _mm256_extractf128_pd(z14, 1));
        }
        { /* PASS 2.5: S[i*16+5] -> X[5 + 16*k2] */
        const __m256d z0 = _mm256_loadu_pd(&S[20]);
        const __m256d z1 = _mm256_loadu_pd(&S[84]);
        const __m256d z2 = _mm256_loadu_pd(&S[148]);
        const __m256d z3 = _mm256_loadu_pd(&S[212]);
        const __m256d z4 = _mm256_fmadd_pd(_ZW11_c, z1, _mm256_mul_pd(_ZW11_s, _mm256_permute_pd(z1, 0x5)));
        const __m256d z5 = _mm256_fmadd_pd(_ZW12_c, z2, _mm256_mul_pd(_ZW12_s, _mm256_permute_pd(z2, 0x5)));
        const __m256d z7 = _mm256_sub_pd(z0, z5);
        const __m256d z8 = _mm256_add_pd(z0, z5);
        const __m256d z6 = _mm256_fmadd_pd(_ZW13_c, z3, _mm256_mul_pd(_ZW13_s, _mm256_permute_pd(z3, 0x5)));
        const __m256d z9 = _mm256_sub_pd(z4, z6);
        const __m256d z10 = _mm256_add_pd(z4, z6);
        const __m256d z11 = _mm256_sub_pd(z8, z10);
        const __m256d z12 = _mm256_add_pd(z8, z10);
        const __m256d z14 = _mm256_fnmadd_pd(_ZW0_s, _mm256_permute_pd(z9, 0x5), z7);
        const __m256d z15 = _mm256_fmadd_pd(_ZW0_s, _mm256_permute_pd(z9, 0x5), z7);
        _mm_store_sd(&zout[(size_t)5*OLs + k], _mm256_castpd256_pd128(z12)); _mm_store_sd(&zout[(size_t)5*OLs + k + 1], _mm256_extractf128_pd(z12, 1));
        _mm_store_sd(&zout[(size_t)21*OLs + k], _mm256_castpd256_pd128(z15)); _mm_store_sd(&zout[(size_t)21*OLs + k + 1], _mm256_extractf128_pd(z15, 1));
        _mm_store_sd(&zout[(size_t)37*OLs + k], _mm256_castpd256_pd128(z11)); _mm_store_sd(&zout[(size_t)37*OLs + k + 1], _mm256_extractf128_pd(z11, 1));
        _mm_store_sd(&zout[(size_t)53*OLs + k], _mm256_castpd256_pd128(z14)); _mm_store_sd(&zout[(size_t)53*OLs + k + 1], _mm256_extractf128_pd(z14, 1));
        }
        { /* PASS 2.6: S[i*16+6] -> X[6 + 16*k2] */
        const __m256d z0 = _mm256_loadu_pd(&S[24]);
        const __m256d z1 = _mm256_loadu_pd(&S[88]);
        const __m256d z2 = _mm256_loadu_pd(&S[152]);
        const __m256d z3 = _mm256_loadu_pd(&S[216]);
        const __m256d z4 = _mm256_fmadd_pd(_ZW9_c, z1, _mm256_mul_pd(_ZW9_s, _mm256_permute_pd(z1, 0x5)));
        const __m256d z5 = _mm256_fmadd_pd(_ZW3_c, z2, _mm256_mul_pd(_ZW3_s, _mm256_permute_pd(z2, 0x5)));
        const __m256d z7 = _mm256_sub_pd(z0, z5);
        const __m256d z8 = _mm256_add_pd(z0, z5);
        const __m256d z6 = _mm256_fmadd_pd(_ZW14_c, z3, _mm256_mul_pd(_ZW14_s, _mm256_permute_pd(z3, 0x5)));
        const __m256d z9 = _mm256_sub_pd(z4, z6);
        const __m256d z10 = _mm256_add_pd(z4, z6);
        const __m256d z11 = _mm256_sub_pd(z8, z10);
        const __m256d z12 = _mm256_add_pd(z8, z10);
        const __m256d z14 = _mm256_fnmadd_pd(_ZW0_s, _mm256_permute_pd(z9, 0x5), z7);
        const __m256d z15 = _mm256_fmadd_pd(_ZW0_s, _mm256_permute_pd(z9, 0x5), z7);
        _mm_store_sd(&zout[(size_t)6*OLs + k], _mm256_castpd256_pd128(z12)); _mm_store_sd(&zout[(size_t)6*OLs + k + 1], _mm256_extractf128_pd(z12, 1));
        _mm_store_sd(&zout[(size_t)22*OLs + k], _mm256_castpd256_pd128(z15)); _mm_store_sd(&zout[(size_t)22*OLs + k + 1], _mm256_extractf128_pd(z15, 1));
        _mm_store_sd(&zout[(size_t)38*OLs + k], _mm256_castpd256_pd128(z11)); _mm_store_sd(&zout[(size_t)38*OLs + k + 1], _mm256_extractf128_pd(z11, 1));
        _mm_store_sd(&zout[(size_t)54*OLs + k], _mm256_castpd256_pd128(z14)); _mm_store_sd(&zout[(size_t)54*OLs + k + 1], _mm256_extractf128_pd(z14, 1));
        }
        { /* PASS 2.7: S[i*16+7] -> X[7 + 16*k2] */
        const __m256d z0 = _mm256_loadu_pd(&S[28]);
        const __m256d z1 = _mm256_loadu_pd(&S[92]);
        const __m256d z2 = _mm256_loadu_pd(&S[156]);
        const __m256d z3 = _mm256_loadu_pd(&S[220]);
        const __m256d z4 = _mm256_fmadd_pd(_ZW15_c, z1, _mm256_mul_pd(_ZW15_s, _mm256_permute_pd(z1, 0x5)));
        const __m256d z5 = _mm256_fmadd_pd(_ZW16_c, z2, _mm256_mul_pd(_ZW16_s, _mm256_permute_pd(z2, 0x5)));
        const __m256d z7 = _mm256_sub_pd(z0, z5);
        const __m256d z8 = _mm256_add_pd(z0, z5);
        const __m256d z6 = _mm256_fmadd_pd(_ZW17_c, z3, _mm256_mul_pd(_ZW17_s, _mm256_permute_pd(z3, 0x5)));
        const __m256d z9 = _mm256_sub_pd(z4, z6);
        const __m256d z10 = _mm256_add_pd(z4, z6);
        const __m256d z11 = _mm256_sub_pd(z8, z10);
        const __m256d z12 = _mm256_add_pd(z8, z10);
        const __m256d z14 = _mm256_fnmadd_pd(_ZW0_s, _mm256_permute_pd(z9, 0x5), z7);
        const __m256d z15 = _mm256_fmadd_pd(_ZW0_s, _mm256_permute_pd(z9, 0x5), z7);
        _mm_store_sd(&zout[(size_t)7*OLs + k], _mm256_castpd256_pd128(z12)); _mm_store_sd(&zout[(size_t)7*OLs + k + 1], _mm256_extractf128_pd(z12, 1));
        _mm_store_sd(&zout[(size_t)23*OLs + k], _mm256_castpd256_pd128(z15)); _mm_store_sd(&zout[(size_t)23*OLs + k + 1], _mm256_extractf128_pd(z15, 1));
        _mm_store_sd(&zout[(size_t)39*OLs + k], _mm256_castpd256_pd128(z11)); _mm_store_sd(&zout[(size_t)39*OLs + k + 1], _mm256_extractf128_pd(z11, 1));
        _mm_store_sd(&zout[(size_t)55*OLs + k], _mm256_castpd256_pd128(z14)); _mm_store_sd(&zout[(size_t)55*OLs + k + 1], _mm256_extractf128_pd(z14, 1));
        }
        { /* PASS 2.8: S[i*16+8] -> X[8 + 16*k2] */
        const __m256d z0 = _mm256_loadu_pd(&S[32]);
        const __m256d z1 = _mm256_loadu_pd(&S[96]);
        const __m256d z2 = _mm256_loadu_pd(&S[160]);
        const __m256d z3 = _mm256_loadu_pd(&S[224]);
        const __m256d z4 = _mm256_fmadd_pd(_ZW2_c, z1, _mm256_mul_pd(_ZW2_s, _mm256_permute_pd(z1, 0x5)));
        const __m256d z7 = _mm256_fnmadd_pd(_ZW0_s, _mm256_permute_pd(z2, 0x5), z0);
        const __m256d z8 = _mm256_fmadd_pd(_ZW0_s, _mm256_permute_pd(z2, 0x5), z0);
        const __m256d z6 = _mm256_fmadd_pd(_ZW4_c, z3, _mm256_mul_pd(_ZW4_s, _mm256_permute_pd(z3, 0x5)));
        const __m256d z9 = _mm256_sub_pd(z4, z6);
        const __m256d z10 = _mm256_add_pd(z4, z6);
        const __m256d z11 = _mm256_sub_pd(z8, z10);
        const __m256d z12 = _mm256_add_pd(z8, z10);
        const __m256d z14 = _mm256_fnmadd_pd(_ZW0_s, _mm256_permute_pd(z9, 0x5), z7);
        const __m256d z15 = _mm256_fmadd_pd(_ZW0_s, _mm256_permute_pd(z9, 0x5), z7);
        _mm_store_sd(&zout[(size_t)8*OLs + k], _mm256_castpd256_pd128(z12)); _mm_store_sd(&zout[(size_t)8*OLs + k + 1], _mm256_extractf128_pd(z12, 1));
        _mm_store_sd(&zout[(size_t)24*OLs + k], _mm256_castpd256_pd128(z15)); _mm_store_sd(&zout[(size_t)24*OLs + k + 1], _mm256_extractf128_pd(z15, 1));
        _mm_store_sd(&zout[(size_t)40*OLs + k], _mm256_castpd256_pd128(z11)); _mm_store_sd(&zout[(size_t)40*OLs + k + 1], _mm256_extractf128_pd(z11, 1));
        _mm_store_sd(&zout[(size_t)56*OLs + k], _mm256_castpd256_pd128(z14)); _mm_store_sd(&zout[(size_t)56*OLs + k + 1], _mm256_extractf128_pd(z14, 1));
        }
        { /* PASS 2.9: S[i*16+9] -> X[9 + 16*k2] */
        const __m256d z0 = _mm256_loadu_pd(&S[36]);
        const __m256d z1 = _mm256_loadu_pd(&S[100]);
        const __m256d z2 = _mm256_loadu_pd(&S[164]);
        const __m256d z3 = _mm256_loadu_pd(&S[228]);
        const __m256d z4 = _mm256_fmadd_pd(_ZW10_c, z1, _mm256_mul_pd(_ZW10_s, _mm256_permute_pd(z1, 0x5)));
        const __m256d z5 = _mm256_fmadd_pd(_ZW14_c, z2, _mm256_mul_pd(_ZW14_s, _mm256_permute_pd(z2, 0x5)));
        const __m256d z7 = _mm256_sub_pd(z0, z5);
        const __m256d z8 = _mm256_add_pd(z0, z5);
        const __m256d z6 = _mm256_fmadd_pd(_ZW18_c, z3, _mm256_mul_pd(_ZW18_s, _mm256_permute_pd(z3, 0x5)));
        const __m256d z9 = _mm256_sub_pd(z4, z6);
        const __m256d z10 = _mm256_add_pd(z4, z6);
        const __m256d z11 = _mm256_sub_pd(z8, z10);
        const __m256d z12 = _mm256_add_pd(z8, z10);
        const __m256d z14 = _mm256_fnmadd_pd(_ZW0_s, _mm256_permute_pd(z9, 0x5), z7);
        const __m256d z15 = _mm256_fmadd_pd(_ZW0_s, _mm256_permute_pd(z9, 0x5), z7);
        _mm_store_sd(&zout[(size_t)9*OLs + k], _mm256_castpd256_pd128(z12)); _mm_store_sd(&zout[(size_t)9*OLs + k + 1], _mm256_extractf128_pd(z12, 1));
        _mm_store_sd(&zout[(size_t)25*OLs + k], _mm256_castpd256_pd128(z15)); _mm_store_sd(&zout[(size_t)25*OLs + k + 1], _mm256_extractf128_pd(z15, 1));
        _mm_store_sd(&zout[(size_t)41*OLs + k], _mm256_castpd256_pd128(z11)); _mm_store_sd(&zout[(size_t)41*OLs + k + 1], _mm256_extractf128_pd(z11, 1));
        _mm_store_sd(&zout[(size_t)57*OLs + k], _mm256_castpd256_pd128(z14)); _mm_store_sd(&zout[(size_t)57*OLs + k + 1], _mm256_extractf128_pd(z14, 1));
        }
        { /* PASS 2.10: S[i*16+10] -> X[10 + 16*k2] */
        const __m256d z0 = _mm256_loadu_pd(&S[40]);
        const __m256d z1 = _mm256_loadu_pd(&S[104]);
        const __m256d z2 = _mm256_loadu_pd(&S[168]);
        const __m256d z3 = _mm256_loadu_pd(&S[232]);
        const __m256d z4 = _mm256_fmadd_pd(_ZW12_c, z1, _mm256_mul_pd(_ZW12_s, _mm256_permute_pd(z1, 0x5)));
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
        _mm_store_sd(&zout[(size_t)10*OLs + k], _mm256_castpd256_pd128(z12)); _mm_store_sd(&zout[(size_t)10*OLs + k + 1], _mm256_extractf128_pd(z12, 1));
        _mm_store_sd(&zout[(size_t)26*OLs + k], _mm256_castpd256_pd128(z15)); _mm_store_sd(&zout[(size_t)26*OLs + k + 1], _mm256_extractf128_pd(z15, 1));
        _mm_store_sd(&zout[(size_t)42*OLs + k], _mm256_castpd256_pd128(z11)); _mm_store_sd(&zout[(size_t)42*OLs + k + 1], _mm256_extractf128_pd(z11, 1));
        _mm_store_sd(&zout[(size_t)58*OLs + k], _mm256_castpd256_pd128(z14)); _mm_store_sd(&zout[(size_t)58*OLs + k + 1], _mm256_extractf128_pd(z14, 1));
        }
        { /* PASS 2.11: S[i*16+11] -> X[11 + 16*k2] */
        const __m256d z0 = _mm256_loadu_pd(&S[44]);
        const __m256d z1 = _mm256_loadu_pd(&S[108]);
        const __m256d z2 = _mm256_loadu_pd(&S[172]);
        const __m256d z3 = _mm256_loadu_pd(&S[236]);
        const __m256d z4 = _mm256_fmadd_pd(_ZW21_c, z1, _mm256_mul_pd(_ZW21_s, _mm256_permute_pd(z1, 0x5)));
        const __m256d z5 = _mm256_fmadd_pd(_ZW22_c, z2, _mm256_mul_pd(_ZW22_s, _mm256_permute_pd(z2, 0x5)));
        const __m256d z7 = _mm256_sub_pd(z0, z5);
        const __m256d z8 = _mm256_add_pd(z0, z5);
        const __m256d z6 = _mm256_fmadd_pd(_ZW23_c, z3, _mm256_mul_pd(_ZW23_s, _mm256_permute_pd(z3, 0x5)));
        const __m256d z9 = _mm256_sub_pd(z4, z6);
        const __m256d z10 = _mm256_add_pd(z4, z6);
        const __m256d z11 = _mm256_sub_pd(z8, z10);
        const __m256d z12 = _mm256_add_pd(z8, z10);
        const __m256d z14 = _mm256_fnmadd_pd(_ZW0_s, _mm256_permute_pd(z9, 0x5), z7);
        const __m256d z15 = _mm256_fmadd_pd(_ZW0_s, _mm256_permute_pd(z9, 0x5), z7);
        _mm_store_sd(&zout[(size_t)11*OLs + k], _mm256_castpd256_pd128(z12)); _mm_store_sd(&zout[(size_t)11*OLs + k + 1], _mm256_extractf128_pd(z12, 1));
        _mm_store_sd(&zout[(size_t)27*OLs + k], _mm256_castpd256_pd128(z15)); _mm_store_sd(&zout[(size_t)27*OLs + k + 1], _mm256_extractf128_pd(z15, 1));
        _mm_store_sd(&zout[(size_t)43*OLs + k], _mm256_castpd256_pd128(z11)); _mm_store_sd(&zout[(size_t)43*OLs + k + 1], _mm256_extractf128_pd(z11, 1));
        _mm_store_sd(&zout[(size_t)59*OLs + k], _mm256_castpd256_pd128(z14)); _mm_store_sd(&zout[(size_t)59*OLs + k + 1], _mm256_extractf128_pd(z14, 1));
        }
        { /* PASS 2.12: S[i*16+12] -> X[12 + 16*k2] */
        const __m256d z0 = _mm256_loadu_pd(&S[48]);
        const __m256d z1 = _mm256_loadu_pd(&S[112]);
        const __m256d z2 = _mm256_loadu_pd(&S[176]);
        const __m256d z3 = _mm256_loadu_pd(&S[240]);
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
        _mm_store_sd(&zout[(size_t)12*OLs + k], _mm256_castpd256_pd128(z12)); _mm_store_sd(&zout[(size_t)12*OLs + k + 1], _mm256_extractf128_pd(z12, 1));
        _mm_store_sd(&zout[(size_t)28*OLs + k], _mm256_castpd256_pd128(z15)); _mm_store_sd(&zout[(size_t)28*OLs + k + 1], _mm256_extractf128_pd(z15, 1));
        _mm_store_sd(&zout[(size_t)44*OLs + k], _mm256_castpd256_pd128(z11)); _mm_store_sd(&zout[(size_t)44*OLs + k + 1], _mm256_extractf128_pd(z11, 1));
        _mm_store_sd(&zout[(size_t)60*OLs + k], _mm256_castpd256_pd128(z14)); _mm_store_sd(&zout[(size_t)60*OLs + k + 1], _mm256_extractf128_pd(z14, 1));
        }
        { /* PASS 2.13: S[i*16+13] -> X[13 + 16*k2] */
        const __m256d z0 = _mm256_loadu_pd(&S[52]);
        const __m256d z1 = _mm256_loadu_pd(&S[116]);
        const __m256d z2 = _mm256_loadu_pd(&S[180]);
        const __m256d z3 = _mm256_loadu_pd(&S[244]);
        const __m256d z4 = _mm256_fmadd_pd(_ZW24_c, z1, _mm256_mul_pd(_ZW24_s, _mm256_permute_pd(z1, 0x5)));
        const __m256d z5 = _mm256_fmadd_pd(_ZW25_c, z2, _mm256_mul_pd(_ZW25_s, _mm256_permute_pd(z2, 0x5)));
        const __m256d z7 = _mm256_sub_pd(z0, z5);
        const __m256d z8 = _mm256_add_pd(z0, z5);
        const __m256d z6 = _mm256_fmadd_pd(_ZW26_c, z3, _mm256_mul_pd(_ZW26_s, _mm256_permute_pd(z3, 0x5)));
        const __m256d z9 = _mm256_sub_pd(z4, z6);
        const __m256d z10 = _mm256_add_pd(z4, z6);
        const __m256d z11 = _mm256_sub_pd(z8, z10);
        const __m256d z12 = _mm256_add_pd(z8, z10);
        const __m256d z14 = _mm256_fnmadd_pd(_ZW0_s, _mm256_permute_pd(z9, 0x5), z7);
        const __m256d z15 = _mm256_fmadd_pd(_ZW0_s, _mm256_permute_pd(z9, 0x5), z7);
        _mm_store_sd(&zout[(size_t)13*OLs + k], _mm256_castpd256_pd128(z12)); _mm_store_sd(&zout[(size_t)13*OLs + k + 1], _mm256_extractf128_pd(z12, 1));
        _mm_store_sd(&zout[(size_t)29*OLs + k], _mm256_castpd256_pd128(z15)); _mm_store_sd(&zout[(size_t)29*OLs + k + 1], _mm256_extractf128_pd(z15, 1));
        _mm_store_sd(&zout[(size_t)45*OLs + k], _mm256_castpd256_pd128(z11)); _mm_store_sd(&zout[(size_t)45*OLs + k + 1], _mm256_extractf128_pd(z11, 1));
        _mm_store_sd(&zout[(size_t)61*OLs + k], _mm256_castpd256_pd128(z14)); _mm_store_sd(&zout[(size_t)61*OLs + k + 1], _mm256_extractf128_pd(z14, 1));
        }
        { /* PASS 2.14: S[i*16+14] -> X[14 + 16*k2] */
        const __m256d z0 = _mm256_loadu_pd(&S[56]);
        const __m256d z1 = _mm256_loadu_pd(&S[120]);
        const __m256d z2 = _mm256_loadu_pd(&S[184]);
        const __m256d z3 = _mm256_loadu_pd(&S[248]);
        const __m256d z4 = _mm256_fmadd_pd(_ZW16_c, z1, _mm256_mul_pd(_ZW16_s, _mm256_permute_pd(z1, 0x5)));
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
        _mm_store_sd(&zout[(size_t)14*OLs + k], _mm256_castpd256_pd128(z12)); _mm_store_sd(&zout[(size_t)14*OLs + k + 1], _mm256_extractf128_pd(z12, 1));
        _mm_store_sd(&zout[(size_t)30*OLs + k], _mm256_castpd256_pd128(z15)); _mm_store_sd(&zout[(size_t)30*OLs + k + 1], _mm256_extractf128_pd(z15, 1));
        _mm_store_sd(&zout[(size_t)46*OLs + k], _mm256_castpd256_pd128(z11)); _mm_store_sd(&zout[(size_t)46*OLs + k + 1], _mm256_extractf128_pd(z11, 1));
        _mm_store_sd(&zout[(size_t)62*OLs + k], _mm256_castpd256_pd128(z14)); _mm_store_sd(&zout[(size_t)62*OLs + k + 1], _mm256_extractf128_pd(z14, 1));
        }
        { /* PASS 2.15: S[i*16+15] -> X[15 + 16*k2] */
        const __m256d z0 = _mm256_loadu_pd(&S[60]);
        const __m256d z1 = _mm256_loadu_pd(&S[124]);
        const __m256d z2 = _mm256_loadu_pd(&S[188]);
        const __m256d z3 = _mm256_loadu_pd(&S[252]);
        const __m256d z4 = _mm256_fmadd_pd(_ZW13_c, z1, _mm256_mul_pd(_ZW13_s, _mm256_permute_pd(z1, 0x5)));
        const __m256d z5 = _mm256_fmadd_pd(_ZW20_c, z2, _mm256_mul_pd(_ZW20_s, _mm256_permute_pd(z2, 0x5)));
        const __m256d z7 = _mm256_sub_pd(z0, z5);
        const __m256d z8 = _mm256_add_pd(z0, z5);
        const __m256d z6 = _mm256_fmadd_pd(_ZW29_c, z3, _mm256_mul_pd(_ZW29_s, _mm256_permute_pd(z3, 0x5)));
        const __m256d z9 = _mm256_sub_pd(z4, z6);
        const __m256d z10 = _mm256_add_pd(z4, z6);
        const __m256d z11 = _mm256_sub_pd(z8, z10);
        const __m256d z12 = _mm256_add_pd(z8, z10);
        const __m256d z14 = _mm256_fnmadd_pd(_ZW0_s, _mm256_permute_pd(z9, 0x5), z7);
        const __m256d z15 = _mm256_fmadd_pd(_ZW0_s, _mm256_permute_pd(z9, 0x5), z7);
        _mm_store_sd(&zout[(size_t)15*OLs + k], _mm256_castpd256_pd128(z12)); _mm_store_sd(&zout[(size_t)15*OLs + k + 1], _mm256_extractf128_pd(z12, 1));
        _mm_store_sd(&zout[(size_t)31*OLs + k], _mm256_castpd256_pd128(z15)); _mm_store_sd(&zout[(size_t)31*OLs + k + 1], _mm256_extractf128_pd(z15, 1));
        _mm_store_sd(&zout[(size_t)47*OLs + k], _mm256_castpd256_pd128(z11)); _mm_store_sd(&zout[(size_t)47*OLs + k + 1], _mm256_extractf128_pd(z11, 1));
        _mm_store_sd(&zout[(size_t)63*OLs + k], _mm256_castpd256_pd128(z14)); _mm_store_sd(&zout[(size_t)63*OLs + k + 1], _mm256_extractf128_pd(z14, 1));
        }
    }
    if (k < count) {  /* the lone column: the blocked passes at VEX-128, one complex */
        { /* PASS 1a.0.0: legs {(b*4+0)*4+0} -> S[0..3] */
        const __m128d z0 = _mm_loadu_pd(&zin[2*((size_t)0*Ls + k)]);
        const __m128d z1 = _mm_loadu_pd(&zin[2*((size_t)16*Ls + k)]);
        const __m128d z2 = _mm_loadu_pd(&zin[2*((size_t)32*Ls + k)]);
        const __m128d z3 = _mm_xor_pd(_mm_loadu_pd(&zin[2*((size_t)16*Ls + k)]), _mm_setr_pd(0.0, -0.0));
        const __m128d z4 = _mm_sub_pd(z0, z2);
        const __m128d z5 = _mm_add_pd(z0, z2);
        const __m128d z6 = _mm_sub_pd(z1, z3);
        const __m128d z7 = _mm_add_pd(z1, z3);
        const __m128d z8 = _mm_sub_pd(z5, z7);
        const __m128d z9 = _mm_add_pd(z5, z7);
        const __m128d z11 = _mm_fnmadd_pd(_ZW30_s, _mm_permute_pd(z6, 0x1), z4);
        const __m128d z12 = _mm_fmadd_pd(_ZW30_s, _mm_permute_pd(z6, 0x1), z4);
        _mm_storeu_pd(&S[0], z9);
        _mm_storeu_pd(&S[4], z12);
        _mm_storeu_pd(&S[8], z8);
        _mm_storeu_pd(&S[12], z11);
        }
        { /* PASS 1a.0.1: legs {(b*4+1)*4+0} -> S[4..7] */
        const __m128d z0 = _mm_loadu_pd(&zin[2*((size_t)4*Ls + k)]);
        const __m128d z1 = _mm_loadu_pd(&zin[2*((size_t)20*Ls + k)]);
        const __m128d z2 = _mm_xor_pd(_mm_loadu_pd(&zin[2*((size_t)28*Ls + k)]), _mm_setr_pd(0.0, -0.0));
        const __m128d z3 = _mm_xor_pd(_mm_loadu_pd(&zin[2*((size_t)12*Ls + k)]), _mm_setr_pd(0.0, -0.0));
        const __m128d z4 = _mm_sub_pd(z0, z2);
        const __m128d z5 = _mm_add_pd(z0, z2);
        const __m128d z6 = _mm_sub_pd(z1, z3);
        const __m128d z7 = _mm_add_pd(z1, z3);
        const __m128d z8 = _mm_sub_pd(z5, z7);
        const __m128d z9 = _mm_add_pd(z5, z7);
        const __m128d z11 = _mm_fnmadd_pd(_ZW30_s, _mm_permute_pd(z6, 0x1), z4);
        const __m128d z12 = _mm_fmadd_pd(_ZW30_s, _mm_permute_pd(z6, 0x1), z4);
        _mm_storeu_pd(&S[16], z9);
        _mm_storeu_pd(&S[20], z12);
        _mm_storeu_pd(&S[24], z8);
        _mm_storeu_pd(&S[28], z11);
        }
        { /* PASS 1a.0.2: legs {(b*4+2)*4+0} -> S[8..11] */
        const __m128d z0 = _mm_loadu_pd(&zin[2*((size_t)8*Ls + k)]);
        const __m128d z1 = _mm_loadu_pd(&zin[2*((size_t)24*Ls + k)]);
        const __m128d z2 = _mm_xor_pd(_mm_loadu_pd(&zin[2*((size_t)24*Ls + k)]), _mm_setr_pd(0.0, -0.0));
        const __m128d z3 = _mm_xor_pd(_mm_loadu_pd(&zin[2*((size_t)8*Ls + k)]), _mm_setr_pd(0.0, -0.0));
        const __m128d z4 = _mm_sub_pd(z0, z2);
        const __m128d z5 = _mm_add_pd(z0, z2);
        const __m128d z6 = _mm_sub_pd(z1, z3);
        const __m128d z7 = _mm_add_pd(z1, z3);
        const __m128d z8 = _mm_sub_pd(z5, z7);
        const __m128d z9 = _mm_add_pd(z5, z7);
        const __m128d z11 = _mm_fnmadd_pd(_ZW30_s, _mm_permute_pd(z6, 0x1), z4);
        const __m128d z12 = _mm_fmadd_pd(_ZW30_s, _mm_permute_pd(z6, 0x1), z4);
        _mm_storeu_pd(&S[32], z9);
        _mm_storeu_pd(&S[36], z12);
        _mm_storeu_pd(&S[40], z8);
        _mm_storeu_pd(&S[44], z11);
        }
        { /* PASS 1a.0.3: legs {(b*4+3)*4+0} -> S[12..15] */
        const __m128d z0 = _mm_loadu_pd(&zin[2*((size_t)12*Ls + k)]);
        const __m128d z1 = _mm_loadu_pd(&zin[2*((size_t)28*Ls + k)]);
        const __m128d z2 = _mm_xor_pd(_mm_loadu_pd(&zin[2*((size_t)20*Ls + k)]), _mm_setr_pd(0.0, -0.0));
        const __m128d z3 = _mm_xor_pd(_mm_loadu_pd(&zin[2*((size_t)4*Ls + k)]), _mm_setr_pd(0.0, -0.0));
        const __m128d z4 = _mm_sub_pd(z0, z2);
        const __m128d z5 = _mm_add_pd(z0, z2);
        const __m128d z6 = _mm_sub_pd(z1, z3);
        const __m128d z7 = _mm_add_pd(z1, z3);
        const __m128d z8 = _mm_sub_pd(z5, z7);
        const __m128d z9 = _mm_add_pd(z5, z7);
        const __m128d z11 = _mm_fnmadd_pd(_ZW30_s, _mm_permute_pd(z6, 0x1), z4);
        const __m128d z12 = _mm_fmadd_pd(_ZW30_s, _mm_permute_pd(z6, 0x1), z4);
        _mm_storeu_pd(&S[48], z9);
        _mm_storeu_pd(&S[52], z12);
        _mm_storeu_pd(&S[56], z8);
        _mm_storeu_pd(&S[60], z11);
        }
        { /* PASS 1a.1.0: legs {(b*4+0)*4+1} -> S[16..19] */
        const __m128d z0 = _mm_loadu_pd(&zin[2*((size_t)1*Ls + k)]);
        const __m128d z1 = _mm_loadu_pd(&zin[2*((size_t)17*Ls + k)]);
        const __m128d z2 = _mm_xor_pd(_mm_loadu_pd(&zin[2*((size_t)31*Ls + k)]), _mm_setr_pd(0.0, -0.0));
        const __m128d z3 = _mm_xor_pd(_mm_loadu_pd(&zin[2*((size_t)15*Ls + k)]), _mm_setr_pd(0.0, -0.0));
        const __m128d z4 = _mm_sub_pd(z0, z2);
        const __m128d z5 = _mm_add_pd(z0, z2);
        const __m128d z6 = _mm_sub_pd(z1, z3);
        const __m128d z7 = _mm_add_pd(z1, z3);
        const __m128d z8 = _mm_sub_pd(z5, z7);
        const __m128d z9 = _mm_add_pd(z5, z7);
        const __m128d z11 = _mm_fnmadd_pd(_ZW30_s, _mm_permute_pd(z6, 0x1), z4);
        const __m128d z12 = _mm_fmadd_pd(_ZW30_s, _mm_permute_pd(z6, 0x1), z4);
        _mm_storeu_pd(&S[64], z9);
        _mm_storeu_pd(&S[68], z12);
        _mm_storeu_pd(&S[72], z8);
        _mm_storeu_pd(&S[76], z11);
        }
        { /* PASS 1a.1.1: legs {(b*4+1)*4+1} -> S[20..23] */
        const __m128d z0 = _mm_loadu_pd(&zin[2*((size_t)5*Ls + k)]);
        const __m128d z1 = _mm_loadu_pd(&zin[2*((size_t)21*Ls + k)]);
        const __m128d z2 = _mm_xor_pd(_mm_loadu_pd(&zin[2*((size_t)27*Ls + k)]), _mm_setr_pd(0.0, -0.0));
        const __m128d z3 = _mm_xor_pd(_mm_loadu_pd(&zin[2*((size_t)11*Ls + k)]), _mm_setr_pd(0.0, -0.0));
        const __m128d z4 = _mm_sub_pd(z0, z2);
        const __m128d z5 = _mm_add_pd(z0, z2);
        const __m128d z6 = _mm_sub_pd(z1, z3);
        const __m128d z7 = _mm_add_pd(z1, z3);
        const __m128d z8 = _mm_sub_pd(z5, z7);
        const __m128d z9 = _mm_add_pd(z5, z7);
        const __m128d z11 = _mm_fnmadd_pd(_ZW30_s, _mm_permute_pd(z6, 0x1), z4);
        const __m128d z12 = _mm_fmadd_pd(_ZW30_s, _mm_permute_pd(z6, 0x1), z4);
        _mm_storeu_pd(&S[80], z9);
        _mm_storeu_pd(&S[84], z12);
        _mm_storeu_pd(&S[88], z8);
        _mm_storeu_pd(&S[92], z11);
        }
        { /* PASS 1a.1.2: legs {(b*4+2)*4+1} -> S[24..27] */
        const __m128d z0 = _mm_loadu_pd(&zin[2*((size_t)9*Ls + k)]);
        const __m128d z1 = _mm_loadu_pd(&zin[2*((size_t)25*Ls + k)]);
        const __m128d z2 = _mm_xor_pd(_mm_loadu_pd(&zin[2*((size_t)23*Ls + k)]), _mm_setr_pd(0.0, -0.0));
        const __m128d z3 = _mm_xor_pd(_mm_loadu_pd(&zin[2*((size_t)7*Ls + k)]), _mm_setr_pd(0.0, -0.0));
        const __m128d z4 = _mm_sub_pd(z0, z2);
        const __m128d z5 = _mm_add_pd(z0, z2);
        const __m128d z6 = _mm_sub_pd(z1, z3);
        const __m128d z7 = _mm_add_pd(z1, z3);
        const __m128d z8 = _mm_sub_pd(z5, z7);
        const __m128d z9 = _mm_add_pd(z5, z7);
        const __m128d z11 = _mm_fnmadd_pd(_ZW30_s, _mm_permute_pd(z6, 0x1), z4);
        const __m128d z12 = _mm_fmadd_pd(_ZW30_s, _mm_permute_pd(z6, 0x1), z4);
        _mm_storeu_pd(&S[96], z9);
        _mm_storeu_pd(&S[100], z12);
        _mm_storeu_pd(&S[104], z8);
        _mm_storeu_pd(&S[108], z11);
        }
        { /* PASS 1a.1.3: legs {(b*4+3)*4+1} -> S[28..31] */
        const __m128d z0 = _mm_loadu_pd(&zin[2*((size_t)13*Ls + k)]);
        const __m128d z1 = _mm_loadu_pd(&zin[2*((size_t)29*Ls + k)]);
        const __m128d z2 = _mm_xor_pd(_mm_loadu_pd(&zin[2*((size_t)19*Ls + k)]), _mm_setr_pd(0.0, -0.0));
        const __m128d z3 = _mm_xor_pd(_mm_loadu_pd(&zin[2*((size_t)3*Ls + k)]), _mm_setr_pd(0.0, -0.0));
        const __m128d z4 = _mm_sub_pd(z0, z2);
        const __m128d z5 = _mm_add_pd(z0, z2);
        const __m128d z6 = _mm_sub_pd(z1, z3);
        const __m128d z7 = _mm_add_pd(z1, z3);
        const __m128d z8 = _mm_sub_pd(z5, z7);
        const __m128d z9 = _mm_add_pd(z5, z7);
        const __m128d z11 = _mm_fnmadd_pd(_ZW30_s, _mm_permute_pd(z6, 0x1), z4);
        const __m128d z12 = _mm_fmadd_pd(_ZW30_s, _mm_permute_pd(z6, 0x1), z4);
        _mm_storeu_pd(&S[112], z9);
        _mm_storeu_pd(&S[116], z12);
        _mm_storeu_pd(&S[120], z8);
        _mm_storeu_pd(&S[124], z11);
        }
        { /* PASS 1a.2.0: legs {(b*4+0)*4+2} -> S[32..35] */
        const __m128d z0 = _mm_loadu_pd(&zin[2*((size_t)2*Ls + k)]);
        const __m128d z1 = _mm_loadu_pd(&zin[2*((size_t)18*Ls + k)]);
        const __m128d z2 = _mm_xor_pd(_mm_loadu_pd(&zin[2*((size_t)30*Ls + k)]), _mm_setr_pd(0.0, -0.0));
        const __m128d z3 = _mm_xor_pd(_mm_loadu_pd(&zin[2*((size_t)14*Ls + k)]), _mm_setr_pd(0.0, -0.0));
        const __m128d z4 = _mm_sub_pd(z0, z2);
        const __m128d z5 = _mm_add_pd(z0, z2);
        const __m128d z6 = _mm_sub_pd(z1, z3);
        const __m128d z7 = _mm_add_pd(z1, z3);
        const __m128d z8 = _mm_sub_pd(z5, z7);
        const __m128d z9 = _mm_add_pd(z5, z7);
        const __m128d z11 = _mm_fnmadd_pd(_ZW30_s, _mm_permute_pd(z6, 0x1), z4);
        const __m128d z12 = _mm_fmadd_pd(_ZW30_s, _mm_permute_pd(z6, 0x1), z4);
        _mm_storeu_pd(&S[128], z9);
        _mm_storeu_pd(&S[132], z12);
        _mm_storeu_pd(&S[136], z8);
        _mm_storeu_pd(&S[140], z11);
        }
        { /* PASS 1a.2.1: legs {(b*4+1)*4+2} -> S[36..39] */
        const __m128d z0 = _mm_loadu_pd(&zin[2*((size_t)6*Ls + k)]);
        const __m128d z1 = _mm_loadu_pd(&zin[2*((size_t)22*Ls + k)]);
        const __m128d z2 = _mm_xor_pd(_mm_loadu_pd(&zin[2*((size_t)26*Ls + k)]), _mm_setr_pd(0.0, -0.0));
        const __m128d z3 = _mm_xor_pd(_mm_loadu_pd(&zin[2*((size_t)10*Ls + k)]), _mm_setr_pd(0.0, -0.0));
        const __m128d z4 = _mm_sub_pd(z0, z2);
        const __m128d z5 = _mm_add_pd(z0, z2);
        const __m128d z6 = _mm_sub_pd(z1, z3);
        const __m128d z7 = _mm_add_pd(z1, z3);
        const __m128d z8 = _mm_sub_pd(z5, z7);
        const __m128d z9 = _mm_add_pd(z5, z7);
        const __m128d z11 = _mm_fnmadd_pd(_ZW30_s, _mm_permute_pd(z6, 0x1), z4);
        const __m128d z12 = _mm_fmadd_pd(_ZW30_s, _mm_permute_pd(z6, 0x1), z4);
        _mm_storeu_pd(&S[144], z9);
        _mm_storeu_pd(&S[148], z12);
        _mm_storeu_pd(&S[152], z8);
        _mm_storeu_pd(&S[156], z11);
        }
        { /* PASS 1a.2.2: legs {(b*4+2)*4+2} -> S[40..43] */
        const __m128d z0 = _mm_loadu_pd(&zin[2*((size_t)10*Ls + k)]);
        const __m128d z1 = _mm_loadu_pd(&zin[2*((size_t)26*Ls + k)]);
        const __m128d z2 = _mm_xor_pd(_mm_loadu_pd(&zin[2*((size_t)22*Ls + k)]), _mm_setr_pd(0.0, -0.0));
        const __m128d z3 = _mm_xor_pd(_mm_loadu_pd(&zin[2*((size_t)6*Ls + k)]), _mm_setr_pd(0.0, -0.0));
        const __m128d z4 = _mm_sub_pd(z0, z2);
        const __m128d z5 = _mm_add_pd(z0, z2);
        const __m128d z6 = _mm_sub_pd(z1, z3);
        const __m128d z7 = _mm_add_pd(z1, z3);
        const __m128d z8 = _mm_sub_pd(z5, z7);
        const __m128d z9 = _mm_add_pd(z5, z7);
        const __m128d z11 = _mm_fnmadd_pd(_ZW30_s, _mm_permute_pd(z6, 0x1), z4);
        const __m128d z12 = _mm_fmadd_pd(_ZW30_s, _mm_permute_pd(z6, 0x1), z4);
        _mm_storeu_pd(&S[160], z9);
        _mm_storeu_pd(&S[164], z12);
        _mm_storeu_pd(&S[168], z8);
        _mm_storeu_pd(&S[172], z11);
        }
        { /* PASS 1a.2.3: legs {(b*4+3)*4+2} -> S[44..47] */
        const __m128d z0 = _mm_loadu_pd(&zin[2*((size_t)14*Ls + k)]);
        const __m128d z1 = _mm_loadu_pd(&zin[2*((size_t)30*Ls + k)]);
        const __m128d z2 = _mm_xor_pd(_mm_loadu_pd(&zin[2*((size_t)18*Ls + k)]), _mm_setr_pd(0.0, -0.0));
        const __m128d z3 = _mm_xor_pd(_mm_loadu_pd(&zin[2*((size_t)2*Ls + k)]), _mm_setr_pd(0.0, -0.0));
        const __m128d z4 = _mm_sub_pd(z0, z2);
        const __m128d z5 = _mm_add_pd(z0, z2);
        const __m128d z6 = _mm_sub_pd(z1, z3);
        const __m128d z7 = _mm_add_pd(z1, z3);
        const __m128d z8 = _mm_sub_pd(z5, z7);
        const __m128d z9 = _mm_add_pd(z5, z7);
        const __m128d z11 = _mm_fnmadd_pd(_ZW30_s, _mm_permute_pd(z6, 0x1), z4);
        const __m128d z12 = _mm_fmadd_pd(_ZW30_s, _mm_permute_pd(z6, 0x1), z4);
        _mm_storeu_pd(&S[176], z9);
        _mm_storeu_pd(&S[180], z12);
        _mm_storeu_pd(&S[184], z8);
        _mm_storeu_pd(&S[188], z11);
        }
        { /* PASS 1a.3.0: legs {(b*4+0)*4+3} -> S[48..51] */
        const __m128d z0 = _mm_loadu_pd(&zin[2*((size_t)3*Ls + k)]);
        const __m128d z1 = _mm_loadu_pd(&zin[2*((size_t)19*Ls + k)]);
        const __m128d z2 = _mm_xor_pd(_mm_loadu_pd(&zin[2*((size_t)29*Ls + k)]), _mm_setr_pd(0.0, -0.0));
        const __m128d z3 = _mm_xor_pd(_mm_loadu_pd(&zin[2*((size_t)13*Ls + k)]), _mm_setr_pd(0.0, -0.0));
        const __m128d z4 = _mm_sub_pd(z0, z2);
        const __m128d z5 = _mm_add_pd(z0, z2);
        const __m128d z6 = _mm_sub_pd(z1, z3);
        const __m128d z7 = _mm_add_pd(z1, z3);
        const __m128d z8 = _mm_sub_pd(z5, z7);
        const __m128d z9 = _mm_add_pd(z5, z7);
        const __m128d z11 = _mm_fnmadd_pd(_ZW30_s, _mm_permute_pd(z6, 0x1), z4);
        const __m128d z12 = _mm_fmadd_pd(_ZW30_s, _mm_permute_pd(z6, 0x1), z4);
        _mm_storeu_pd(&S[192], z9);
        _mm_storeu_pd(&S[196], z12);
        _mm_storeu_pd(&S[200], z8);
        _mm_storeu_pd(&S[204], z11);
        }
        { /* PASS 1a.3.1: legs {(b*4+1)*4+3} -> S[52..55] */
        const __m128d z0 = _mm_loadu_pd(&zin[2*((size_t)7*Ls + k)]);
        const __m128d z1 = _mm_loadu_pd(&zin[2*((size_t)23*Ls + k)]);
        const __m128d z2 = _mm_xor_pd(_mm_loadu_pd(&zin[2*((size_t)25*Ls + k)]), _mm_setr_pd(0.0, -0.0));
        const __m128d z3 = _mm_xor_pd(_mm_loadu_pd(&zin[2*((size_t)9*Ls + k)]), _mm_setr_pd(0.0, -0.0));
        const __m128d z4 = _mm_sub_pd(z0, z2);
        const __m128d z5 = _mm_add_pd(z0, z2);
        const __m128d z6 = _mm_sub_pd(z1, z3);
        const __m128d z7 = _mm_add_pd(z1, z3);
        const __m128d z8 = _mm_sub_pd(z5, z7);
        const __m128d z9 = _mm_add_pd(z5, z7);
        const __m128d z11 = _mm_fnmadd_pd(_ZW30_s, _mm_permute_pd(z6, 0x1), z4);
        const __m128d z12 = _mm_fmadd_pd(_ZW30_s, _mm_permute_pd(z6, 0x1), z4);
        _mm_storeu_pd(&S[208], z9);
        _mm_storeu_pd(&S[212], z12);
        _mm_storeu_pd(&S[216], z8);
        _mm_storeu_pd(&S[220], z11);
        }
        { /* PASS 1a.3.2: legs {(b*4+2)*4+3} -> S[56..59] */
        const __m128d z0 = _mm_loadu_pd(&zin[2*((size_t)11*Ls + k)]);
        const __m128d z1 = _mm_loadu_pd(&zin[2*((size_t)27*Ls + k)]);
        const __m128d z2 = _mm_xor_pd(_mm_loadu_pd(&zin[2*((size_t)21*Ls + k)]), _mm_setr_pd(0.0, -0.0));
        const __m128d z3 = _mm_xor_pd(_mm_loadu_pd(&zin[2*((size_t)5*Ls + k)]), _mm_setr_pd(0.0, -0.0));
        const __m128d z4 = _mm_sub_pd(z0, z2);
        const __m128d z5 = _mm_add_pd(z0, z2);
        const __m128d z6 = _mm_sub_pd(z1, z3);
        const __m128d z7 = _mm_add_pd(z1, z3);
        const __m128d z8 = _mm_sub_pd(z5, z7);
        const __m128d z9 = _mm_add_pd(z5, z7);
        const __m128d z11 = _mm_fnmadd_pd(_ZW30_s, _mm_permute_pd(z6, 0x1), z4);
        const __m128d z12 = _mm_fmadd_pd(_ZW30_s, _mm_permute_pd(z6, 0x1), z4);
        _mm_storeu_pd(&S[224], z9);
        _mm_storeu_pd(&S[228], z12);
        _mm_storeu_pd(&S[232], z8);
        _mm_storeu_pd(&S[236], z11);
        }
        { /* PASS 1a.3.3: legs {(b*4+3)*4+3} -> S[60..63] */
        const __m128d z0 = _mm_loadu_pd(&zin[2*((size_t)15*Ls + k)]);
        const __m128d z1 = _mm_loadu_pd(&zin[2*((size_t)31*Ls + k)]);
        const __m128d z2 = _mm_xor_pd(_mm_loadu_pd(&zin[2*((size_t)17*Ls + k)]), _mm_setr_pd(0.0, -0.0));
        const __m128d z3 = _mm_xor_pd(_mm_loadu_pd(&zin[2*((size_t)1*Ls + k)]), _mm_setr_pd(0.0, -0.0));
        const __m128d z4 = _mm_sub_pd(z0, z2);
        const __m128d z5 = _mm_add_pd(z0, z2);
        const __m128d z6 = _mm_sub_pd(z1, z3);
        const __m128d z7 = _mm_add_pd(z1, z3);
        const __m128d z8 = _mm_sub_pd(z5, z7);
        const __m128d z9 = _mm_add_pd(z5, z7);
        const __m128d z11 = _mm_fnmadd_pd(_ZW30_s, _mm_permute_pd(z6, 0x1), z4);
        const __m128d z12 = _mm_fmadd_pd(_ZW30_s, _mm_permute_pd(z6, 0x1), z4);
        _mm_storeu_pd(&S[240], z9);
        _mm_storeu_pd(&S[244], z12);
        _mm_storeu_pd(&S[248], z8);
        _mm_storeu_pd(&S[252], z11);
        }
        { /* PASS 1b.0.0: S[0 + c*4 + 0] -> S[0 + 0 + 4*k] */
        const __m128d z0 = _mm_loadu_pd(&S[0]);
        const __m128d z1 = _mm_loadu_pd(&S[16]);
        const __m128d z2 = _mm_loadu_pd(&S[32]);
        const __m128d z3 = _mm_loadu_pd(&S[48]);
        const __m128d z4 = _mm_sub_pd(z0, z2);
        const __m128d z5 = _mm_add_pd(z0, z2);
        const __m128d z6 = _mm_sub_pd(z1, z3);
        const __m128d z7 = _mm_add_pd(z1, z3);
        const __m128d z8 = _mm_sub_pd(z5, z7);
        const __m128d z9 = _mm_add_pd(z5, z7);
        const __m128d z11 = _mm_fnmadd_pd(_ZW30_s, _mm_permute_pd(z6, 0x1), z4);
        const __m128d z12 = _mm_fmadd_pd(_ZW30_s, _mm_permute_pd(z6, 0x1), z4);
        _mm_storeu_pd(&S[0], z9);
        _mm_storeu_pd(&S[16], z12);
        _mm_storeu_pd(&S[32], z8);
        _mm_storeu_pd(&S[48], z11);
        }
        { /* PASS 1b.0.1: S[0 + c*4 + 1] -> S[0 + 1 + 4*k] */
        const __m128d z0 = _mm_loadu_pd(&S[4]);
        const __m128d z1 = _mm_loadu_pd(&S[20]);
        const __m128d z2 = _mm_loadu_pd(&S[36]);
        const __m128d z3 = _mm_loadu_pd(&S[52]);
        const __m128d z4 = _mm_fmadd_pd(_ZW31_c, z1, _mm_mul_pd(_ZW31_s, _mm_permute_pd(z1, 0x1)));
        const __m128d z5 = _mm_fmadd_pd(_ZW32_c, z2, _mm_mul_pd(_ZW32_s, _mm_permute_pd(z2, 0x1)));
        const __m128d z7 = _mm_sub_pd(z0, z5);
        const __m128d z8 = _mm_add_pd(z0, z5);
        const __m128d z6 = _mm_fmadd_pd(_ZW33_c, z3, _mm_mul_pd(_ZW33_s, _mm_permute_pd(z3, 0x1)));
        const __m128d z9 = _mm_sub_pd(z4, z6);
        const __m128d z10 = _mm_add_pd(z4, z6);
        const __m128d z11 = _mm_sub_pd(z8, z10);
        const __m128d z12 = _mm_add_pd(z8, z10);
        const __m128d z14 = _mm_fnmadd_pd(_ZW30_s, _mm_permute_pd(z9, 0x1), z7);
        const __m128d z15 = _mm_fmadd_pd(_ZW30_s, _mm_permute_pd(z9, 0x1), z7);
        _mm_storeu_pd(&S[4], z12);
        _mm_storeu_pd(&S[20], z15);
        _mm_storeu_pd(&S[36], z11);
        _mm_storeu_pd(&S[52], z14);
        }
        { /* PASS 1b.0.2: S[0 + c*4 + 2] -> S[0 + 2 + 4*k] */
        const __m128d z0 = _mm_loadu_pd(&S[8]);
        const __m128d z1 = _mm_loadu_pd(&S[24]);
        const __m128d z2 = _mm_loadu_pd(&S[40]);
        const __m128d z3 = _mm_loadu_pd(&S[56]);
        const __m128d z4 = _mm_fmadd_pd(_ZW32_c, z1, _mm_mul_pd(_ZW32_s, _mm_permute_pd(z1, 0x1)));
        const __m128d z7 = _mm_fnmadd_pd(_ZW30_s, _mm_permute_pd(z2, 0x1), z0);
        const __m128d z8 = _mm_fmadd_pd(_ZW30_s, _mm_permute_pd(z2, 0x1), z0);
        const __m128d z6 = _mm_fmadd_pd(_ZW34_c, z3, _mm_mul_pd(_ZW34_s, _mm_permute_pd(z3, 0x1)));
        const __m128d z9 = _mm_sub_pd(z4, z6);
        const __m128d z10 = _mm_add_pd(z4, z6);
        const __m128d z11 = _mm_sub_pd(z8, z10);
        const __m128d z12 = _mm_add_pd(z8, z10);
        const __m128d z14 = _mm_fnmadd_pd(_ZW30_s, _mm_permute_pd(z9, 0x1), z7);
        const __m128d z15 = _mm_fmadd_pd(_ZW30_s, _mm_permute_pd(z9, 0x1), z7);
        _mm_storeu_pd(&S[8], z12);
        _mm_storeu_pd(&S[24], z15);
        _mm_storeu_pd(&S[40], z11);
        _mm_storeu_pd(&S[56], z14);
        }
        { /* PASS 1b.0.3: S[0 + c*4 + 3] -> S[0 + 3 + 4*k] */
        const __m128d z0 = _mm_loadu_pd(&S[12]);
        const __m128d z1 = _mm_loadu_pd(&S[28]);
        const __m128d z2 = _mm_loadu_pd(&S[44]);
        const __m128d z3 = _mm_loadu_pd(&S[60]);
        const __m128d z4 = _mm_fmadd_pd(_ZW33_c, z1, _mm_mul_pd(_ZW33_s, _mm_permute_pd(z1, 0x1)));
        const __m128d z5 = _mm_fmadd_pd(_ZW34_c, z2, _mm_mul_pd(_ZW34_s, _mm_permute_pd(z2, 0x1)));
        const __m128d z7 = _mm_sub_pd(z0, z5);
        const __m128d z8 = _mm_add_pd(z0, z5);
        const __m128d z6 = _mm_fmadd_pd(_ZW35_c, z3, _mm_mul_pd(_ZW35_s, _mm_permute_pd(z3, 0x1)));
        const __m128d z9 = _mm_sub_pd(z4, z6);
        const __m128d z10 = _mm_add_pd(z4, z6);
        const __m128d z11 = _mm_sub_pd(z8, z10);
        const __m128d z12 = _mm_add_pd(z8, z10);
        const __m128d z14 = _mm_fnmadd_pd(_ZW30_s, _mm_permute_pd(z9, 0x1), z7);
        const __m128d z15 = _mm_fmadd_pd(_ZW30_s, _mm_permute_pd(z9, 0x1), z7);
        _mm_storeu_pd(&S[12], z12);
        _mm_storeu_pd(&S[28], z15);
        _mm_storeu_pd(&S[44], z11);
        _mm_storeu_pd(&S[60], z14);
        }
        { /* PASS 1b.1.0: S[16 + c*4 + 0] -> S[16 + 0 + 4*k] */
        const __m128d z0 = _mm_loadu_pd(&S[64]);
        const __m128d z1 = _mm_loadu_pd(&S[80]);
        const __m128d z2 = _mm_loadu_pd(&S[96]);
        const __m128d z3 = _mm_loadu_pd(&S[112]);
        const __m128d z4 = _mm_sub_pd(z0, z2);
        const __m128d z5 = _mm_add_pd(z0, z2);
        const __m128d z6 = _mm_sub_pd(z1, z3);
        const __m128d z7 = _mm_add_pd(z1, z3);
        const __m128d z8 = _mm_sub_pd(z5, z7);
        const __m128d z9 = _mm_add_pd(z5, z7);
        const __m128d z11 = _mm_fnmadd_pd(_ZW30_s, _mm_permute_pd(z6, 0x1), z4);
        const __m128d z12 = _mm_fmadd_pd(_ZW30_s, _mm_permute_pd(z6, 0x1), z4);
        _mm_storeu_pd(&S[64], z9);
        _mm_storeu_pd(&S[80], z12);
        _mm_storeu_pd(&S[96], z8);
        _mm_storeu_pd(&S[112], z11);
        }
        { /* PASS 1b.1.1: S[16 + c*4 + 1] -> S[16 + 1 + 4*k] */
        const __m128d z0 = _mm_loadu_pd(&S[68]);
        const __m128d z1 = _mm_loadu_pd(&S[84]);
        const __m128d z2 = _mm_loadu_pd(&S[100]);
        const __m128d z3 = _mm_loadu_pd(&S[116]);
        const __m128d z4 = _mm_fmadd_pd(_ZW31_c, z1, _mm_mul_pd(_ZW31_s, _mm_permute_pd(z1, 0x1)));
        const __m128d z5 = _mm_fmadd_pd(_ZW32_c, z2, _mm_mul_pd(_ZW32_s, _mm_permute_pd(z2, 0x1)));
        const __m128d z7 = _mm_sub_pd(z0, z5);
        const __m128d z8 = _mm_add_pd(z0, z5);
        const __m128d z6 = _mm_fmadd_pd(_ZW33_c, z3, _mm_mul_pd(_ZW33_s, _mm_permute_pd(z3, 0x1)));
        const __m128d z9 = _mm_sub_pd(z4, z6);
        const __m128d z10 = _mm_add_pd(z4, z6);
        const __m128d z11 = _mm_sub_pd(z8, z10);
        const __m128d z12 = _mm_add_pd(z8, z10);
        const __m128d z14 = _mm_fnmadd_pd(_ZW30_s, _mm_permute_pd(z9, 0x1), z7);
        const __m128d z15 = _mm_fmadd_pd(_ZW30_s, _mm_permute_pd(z9, 0x1), z7);
        _mm_storeu_pd(&S[68], z12);
        _mm_storeu_pd(&S[84], z15);
        _mm_storeu_pd(&S[100], z11);
        _mm_storeu_pd(&S[116], z14);
        }
        { /* PASS 1b.1.2: S[16 + c*4 + 2] -> S[16 + 2 + 4*k] */
        const __m128d z0 = _mm_loadu_pd(&S[72]);
        const __m128d z1 = _mm_loadu_pd(&S[88]);
        const __m128d z2 = _mm_loadu_pd(&S[104]);
        const __m128d z3 = _mm_loadu_pd(&S[120]);
        const __m128d z4 = _mm_fmadd_pd(_ZW32_c, z1, _mm_mul_pd(_ZW32_s, _mm_permute_pd(z1, 0x1)));
        const __m128d z7 = _mm_fnmadd_pd(_ZW30_s, _mm_permute_pd(z2, 0x1), z0);
        const __m128d z8 = _mm_fmadd_pd(_ZW30_s, _mm_permute_pd(z2, 0x1), z0);
        const __m128d z6 = _mm_fmadd_pd(_ZW34_c, z3, _mm_mul_pd(_ZW34_s, _mm_permute_pd(z3, 0x1)));
        const __m128d z9 = _mm_sub_pd(z4, z6);
        const __m128d z10 = _mm_add_pd(z4, z6);
        const __m128d z11 = _mm_sub_pd(z8, z10);
        const __m128d z12 = _mm_add_pd(z8, z10);
        const __m128d z14 = _mm_fnmadd_pd(_ZW30_s, _mm_permute_pd(z9, 0x1), z7);
        const __m128d z15 = _mm_fmadd_pd(_ZW30_s, _mm_permute_pd(z9, 0x1), z7);
        _mm_storeu_pd(&S[72], z12);
        _mm_storeu_pd(&S[88], z15);
        _mm_storeu_pd(&S[104], z11);
        _mm_storeu_pd(&S[120], z14);
        }
        { /* PASS 1b.1.3: S[16 + c*4 + 3] -> S[16 + 3 + 4*k] */
        const __m128d z0 = _mm_loadu_pd(&S[76]);
        const __m128d z1 = _mm_loadu_pd(&S[92]);
        const __m128d z2 = _mm_loadu_pd(&S[108]);
        const __m128d z3 = _mm_loadu_pd(&S[124]);
        const __m128d z4 = _mm_fmadd_pd(_ZW33_c, z1, _mm_mul_pd(_ZW33_s, _mm_permute_pd(z1, 0x1)));
        const __m128d z5 = _mm_fmadd_pd(_ZW34_c, z2, _mm_mul_pd(_ZW34_s, _mm_permute_pd(z2, 0x1)));
        const __m128d z7 = _mm_sub_pd(z0, z5);
        const __m128d z8 = _mm_add_pd(z0, z5);
        const __m128d z6 = _mm_fmadd_pd(_ZW35_c, z3, _mm_mul_pd(_ZW35_s, _mm_permute_pd(z3, 0x1)));
        const __m128d z9 = _mm_sub_pd(z4, z6);
        const __m128d z10 = _mm_add_pd(z4, z6);
        const __m128d z11 = _mm_sub_pd(z8, z10);
        const __m128d z12 = _mm_add_pd(z8, z10);
        const __m128d z14 = _mm_fnmadd_pd(_ZW30_s, _mm_permute_pd(z9, 0x1), z7);
        const __m128d z15 = _mm_fmadd_pd(_ZW30_s, _mm_permute_pd(z9, 0x1), z7);
        _mm_storeu_pd(&S[76], z12);
        _mm_storeu_pd(&S[92], z15);
        _mm_storeu_pd(&S[108], z11);
        _mm_storeu_pd(&S[124], z14);
        }
        { /* PASS 1b.2.0: S[32 + c*4 + 0] -> S[32 + 0 + 4*k] */
        const __m128d z0 = _mm_loadu_pd(&S[128]);
        const __m128d z1 = _mm_loadu_pd(&S[144]);
        const __m128d z2 = _mm_loadu_pd(&S[160]);
        const __m128d z3 = _mm_loadu_pd(&S[176]);
        const __m128d z4 = _mm_sub_pd(z0, z2);
        const __m128d z5 = _mm_add_pd(z0, z2);
        const __m128d z6 = _mm_sub_pd(z1, z3);
        const __m128d z7 = _mm_add_pd(z1, z3);
        const __m128d z8 = _mm_sub_pd(z5, z7);
        const __m128d z9 = _mm_add_pd(z5, z7);
        const __m128d z11 = _mm_fnmadd_pd(_ZW30_s, _mm_permute_pd(z6, 0x1), z4);
        const __m128d z12 = _mm_fmadd_pd(_ZW30_s, _mm_permute_pd(z6, 0x1), z4);
        _mm_storeu_pd(&S[128], z9);
        _mm_storeu_pd(&S[144], z12);
        _mm_storeu_pd(&S[160], z8);
        _mm_storeu_pd(&S[176], z11);
        }
        { /* PASS 1b.2.1: S[32 + c*4 + 1] -> S[32 + 1 + 4*k] */
        const __m128d z0 = _mm_loadu_pd(&S[132]);
        const __m128d z1 = _mm_loadu_pd(&S[148]);
        const __m128d z2 = _mm_loadu_pd(&S[164]);
        const __m128d z3 = _mm_loadu_pd(&S[180]);
        const __m128d z4 = _mm_fmadd_pd(_ZW31_c, z1, _mm_mul_pd(_ZW31_s, _mm_permute_pd(z1, 0x1)));
        const __m128d z5 = _mm_fmadd_pd(_ZW32_c, z2, _mm_mul_pd(_ZW32_s, _mm_permute_pd(z2, 0x1)));
        const __m128d z7 = _mm_sub_pd(z0, z5);
        const __m128d z8 = _mm_add_pd(z0, z5);
        const __m128d z6 = _mm_fmadd_pd(_ZW33_c, z3, _mm_mul_pd(_ZW33_s, _mm_permute_pd(z3, 0x1)));
        const __m128d z9 = _mm_sub_pd(z4, z6);
        const __m128d z10 = _mm_add_pd(z4, z6);
        const __m128d z11 = _mm_sub_pd(z8, z10);
        const __m128d z12 = _mm_add_pd(z8, z10);
        const __m128d z14 = _mm_fnmadd_pd(_ZW30_s, _mm_permute_pd(z9, 0x1), z7);
        const __m128d z15 = _mm_fmadd_pd(_ZW30_s, _mm_permute_pd(z9, 0x1), z7);
        _mm_storeu_pd(&S[132], z12);
        _mm_storeu_pd(&S[148], z15);
        _mm_storeu_pd(&S[164], z11);
        _mm_storeu_pd(&S[180], z14);
        }
        { /* PASS 1b.2.2: S[32 + c*4 + 2] -> S[32 + 2 + 4*k] */
        const __m128d z0 = _mm_loadu_pd(&S[136]);
        const __m128d z1 = _mm_loadu_pd(&S[152]);
        const __m128d z2 = _mm_loadu_pd(&S[168]);
        const __m128d z3 = _mm_loadu_pd(&S[184]);
        const __m128d z4 = _mm_fmadd_pd(_ZW32_c, z1, _mm_mul_pd(_ZW32_s, _mm_permute_pd(z1, 0x1)));
        const __m128d z7 = _mm_fnmadd_pd(_ZW30_s, _mm_permute_pd(z2, 0x1), z0);
        const __m128d z8 = _mm_fmadd_pd(_ZW30_s, _mm_permute_pd(z2, 0x1), z0);
        const __m128d z6 = _mm_fmadd_pd(_ZW34_c, z3, _mm_mul_pd(_ZW34_s, _mm_permute_pd(z3, 0x1)));
        const __m128d z9 = _mm_sub_pd(z4, z6);
        const __m128d z10 = _mm_add_pd(z4, z6);
        const __m128d z11 = _mm_sub_pd(z8, z10);
        const __m128d z12 = _mm_add_pd(z8, z10);
        const __m128d z14 = _mm_fnmadd_pd(_ZW30_s, _mm_permute_pd(z9, 0x1), z7);
        const __m128d z15 = _mm_fmadd_pd(_ZW30_s, _mm_permute_pd(z9, 0x1), z7);
        _mm_storeu_pd(&S[136], z12);
        _mm_storeu_pd(&S[152], z15);
        _mm_storeu_pd(&S[168], z11);
        _mm_storeu_pd(&S[184], z14);
        }
        { /* PASS 1b.2.3: S[32 + c*4 + 3] -> S[32 + 3 + 4*k] */
        const __m128d z0 = _mm_loadu_pd(&S[140]);
        const __m128d z1 = _mm_loadu_pd(&S[156]);
        const __m128d z2 = _mm_loadu_pd(&S[172]);
        const __m128d z3 = _mm_loadu_pd(&S[188]);
        const __m128d z4 = _mm_fmadd_pd(_ZW33_c, z1, _mm_mul_pd(_ZW33_s, _mm_permute_pd(z1, 0x1)));
        const __m128d z5 = _mm_fmadd_pd(_ZW34_c, z2, _mm_mul_pd(_ZW34_s, _mm_permute_pd(z2, 0x1)));
        const __m128d z7 = _mm_sub_pd(z0, z5);
        const __m128d z8 = _mm_add_pd(z0, z5);
        const __m128d z6 = _mm_fmadd_pd(_ZW35_c, z3, _mm_mul_pd(_ZW35_s, _mm_permute_pd(z3, 0x1)));
        const __m128d z9 = _mm_sub_pd(z4, z6);
        const __m128d z10 = _mm_add_pd(z4, z6);
        const __m128d z11 = _mm_sub_pd(z8, z10);
        const __m128d z12 = _mm_add_pd(z8, z10);
        const __m128d z14 = _mm_fnmadd_pd(_ZW30_s, _mm_permute_pd(z9, 0x1), z7);
        const __m128d z15 = _mm_fmadd_pd(_ZW30_s, _mm_permute_pd(z9, 0x1), z7);
        _mm_storeu_pd(&S[140], z12);
        _mm_storeu_pd(&S[156], z15);
        _mm_storeu_pd(&S[172], z11);
        _mm_storeu_pd(&S[188], z14);
        }
        { /* PASS 1b.3.0: S[48 + c*4 + 0] -> S[48 + 0 + 4*k] */
        const __m128d z0 = _mm_loadu_pd(&S[192]);
        const __m128d z1 = _mm_loadu_pd(&S[208]);
        const __m128d z2 = _mm_loadu_pd(&S[224]);
        const __m128d z3 = _mm_loadu_pd(&S[240]);
        const __m128d z4 = _mm_sub_pd(z0, z2);
        const __m128d z5 = _mm_add_pd(z0, z2);
        const __m128d z6 = _mm_sub_pd(z1, z3);
        const __m128d z7 = _mm_add_pd(z1, z3);
        const __m128d z8 = _mm_sub_pd(z5, z7);
        const __m128d z9 = _mm_add_pd(z5, z7);
        const __m128d z11 = _mm_fnmadd_pd(_ZW30_s, _mm_permute_pd(z6, 0x1), z4);
        const __m128d z12 = _mm_fmadd_pd(_ZW30_s, _mm_permute_pd(z6, 0x1), z4);
        _mm_storeu_pd(&S[192], z9);
        _mm_storeu_pd(&S[208], z12);
        _mm_storeu_pd(&S[224], z8);
        _mm_storeu_pd(&S[240], z11);
        }
        { /* PASS 1b.3.1: S[48 + c*4 + 1] -> S[48 + 1 + 4*k] */
        const __m128d z0 = _mm_loadu_pd(&S[196]);
        const __m128d z1 = _mm_loadu_pd(&S[212]);
        const __m128d z2 = _mm_loadu_pd(&S[228]);
        const __m128d z3 = _mm_loadu_pd(&S[244]);
        const __m128d z4 = _mm_fmadd_pd(_ZW31_c, z1, _mm_mul_pd(_ZW31_s, _mm_permute_pd(z1, 0x1)));
        const __m128d z5 = _mm_fmadd_pd(_ZW32_c, z2, _mm_mul_pd(_ZW32_s, _mm_permute_pd(z2, 0x1)));
        const __m128d z7 = _mm_sub_pd(z0, z5);
        const __m128d z8 = _mm_add_pd(z0, z5);
        const __m128d z6 = _mm_fmadd_pd(_ZW33_c, z3, _mm_mul_pd(_ZW33_s, _mm_permute_pd(z3, 0x1)));
        const __m128d z9 = _mm_sub_pd(z4, z6);
        const __m128d z10 = _mm_add_pd(z4, z6);
        const __m128d z11 = _mm_sub_pd(z8, z10);
        const __m128d z12 = _mm_add_pd(z8, z10);
        const __m128d z14 = _mm_fnmadd_pd(_ZW30_s, _mm_permute_pd(z9, 0x1), z7);
        const __m128d z15 = _mm_fmadd_pd(_ZW30_s, _mm_permute_pd(z9, 0x1), z7);
        _mm_storeu_pd(&S[196], z12);
        _mm_storeu_pd(&S[212], z15);
        _mm_storeu_pd(&S[228], z11);
        _mm_storeu_pd(&S[244], z14);
        }
        { /* PASS 1b.3.2: S[48 + c*4 + 2] -> S[48 + 2 + 4*k] */
        const __m128d z0 = _mm_loadu_pd(&S[200]);
        const __m128d z1 = _mm_loadu_pd(&S[216]);
        const __m128d z2 = _mm_loadu_pd(&S[232]);
        const __m128d z3 = _mm_loadu_pd(&S[248]);
        const __m128d z4 = _mm_fmadd_pd(_ZW32_c, z1, _mm_mul_pd(_ZW32_s, _mm_permute_pd(z1, 0x1)));
        const __m128d z7 = _mm_fnmadd_pd(_ZW30_s, _mm_permute_pd(z2, 0x1), z0);
        const __m128d z8 = _mm_fmadd_pd(_ZW30_s, _mm_permute_pd(z2, 0x1), z0);
        const __m128d z6 = _mm_fmadd_pd(_ZW34_c, z3, _mm_mul_pd(_ZW34_s, _mm_permute_pd(z3, 0x1)));
        const __m128d z9 = _mm_sub_pd(z4, z6);
        const __m128d z10 = _mm_add_pd(z4, z6);
        const __m128d z11 = _mm_sub_pd(z8, z10);
        const __m128d z12 = _mm_add_pd(z8, z10);
        const __m128d z14 = _mm_fnmadd_pd(_ZW30_s, _mm_permute_pd(z9, 0x1), z7);
        const __m128d z15 = _mm_fmadd_pd(_ZW30_s, _mm_permute_pd(z9, 0x1), z7);
        _mm_storeu_pd(&S[200], z12);
        _mm_storeu_pd(&S[216], z15);
        _mm_storeu_pd(&S[232], z11);
        _mm_storeu_pd(&S[248], z14);
        }
        { /* PASS 1b.3.3: S[48 + c*4 + 3] -> S[48 + 3 + 4*k] */
        const __m128d z0 = _mm_loadu_pd(&S[204]);
        const __m128d z1 = _mm_loadu_pd(&S[220]);
        const __m128d z2 = _mm_loadu_pd(&S[236]);
        const __m128d z3 = _mm_loadu_pd(&S[252]);
        const __m128d z4 = _mm_fmadd_pd(_ZW33_c, z1, _mm_mul_pd(_ZW33_s, _mm_permute_pd(z1, 0x1)));
        const __m128d z5 = _mm_fmadd_pd(_ZW34_c, z2, _mm_mul_pd(_ZW34_s, _mm_permute_pd(z2, 0x1)));
        const __m128d z7 = _mm_sub_pd(z0, z5);
        const __m128d z8 = _mm_add_pd(z0, z5);
        const __m128d z6 = _mm_fmadd_pd(_ZW35_c, z3, _mm_mul_pd(_ZW35_s, _mm_permute_pd(z3, 0x1)));
        const __m128d z9 = _mm_sub_pd(z4, z6);
        const __m128d z10 = _mm_add_pd(z4, z6);
        const __m128d z11 = _mm_sub_pd(z8, z10);
        const __m128d z12 = _mm_add_pd(z8, z10);
        const __m128d z14 = _mm_fnmadd_pd(_ZW30_s, _mm_permute_pd(z9, 0x1), z7);
        const __m128d z15 = _mm_fmadd_pd(_ZW30_s, _mm_permute_pd(z9, 0x1), z7);
        _mm_storeu_pd(&S[204], z12);
        _mm_storeu_pd(&S[220], z15);
        _mm_storeu_pd(&S[236], z11);
        _mm_storeu_pd(&S[252], z14);
        }
        { /* PASS 2.0: S[i*16+0] -> X[0 + 16*k2] */
        const __m128d z0 = _mm_loadu_pd(&S[0]);
        const __m128d z1 = _mm_loadu_pd(&S[64]);
        const __m128d z2 = _mm_loadu_pd(&S[128]);
        const __m128d z3 = _mm_loadu_pd(&S[192]);
        const __m128d z4 = _mm_sub_pd(z0, z2);
        const __m128d z5 = _mm_add_pd(z0, z2);
        const __m128d z6 = _mm_sub_pd(z1, z3);
        const __m128d z7 = _mm_add_pd(z1, z3);
        const __m128d z8 = _mm_sub_pd(z5, z7);
        const __m128d z9 = _mm_add_pd(z5, z7);
        const __m128d z11 = _mm_fnmadd_pd(_ZW30_s, _mm_permute_pd(z6, 0x1), z4);
        const __m128d z12 = _mm_fmadd_pd(_ZW30_s, _mm_permute_pd(z6, 0x1), z4);
        _mm_store_sd(&zout[(size_t)0*OLs + k], z9);
        _mm_store_sd(&zout[(size_t)16*OLs + k], z12);
        _mm_store_sd(&zout[(size_t)32*OLs + k], z8);
        _mm_store_sd(&zout[(size_t)48*OLs + k], z11);
        }
        { /* PASS 2.1: S[i*16+1] -> X[1 + 16*k2] */
        const __m128d z0 = _mm_loadu_pd(&S[4]);
        const __m128d z1 = _mm_loadu_pd(&S[68]);
        const __m128d z2 = _mm_loadu_pd(&S[132]);
        const __m128d z3 = _mm_loadu_pd(&S[196]);
        const __m128d z4 = _mm_fmadd_pd(_ZW36_c, z1, _mm_mul_pd(_ZW36_s, _mm_permute_pd(z1, 0x1)));
        const __m128d z5 = _mm_fmadd_pd(_ZW37_c, z2, _mm_mul_pd(_ZW37_s, _mm_permute_pd(z2, 0x1)));
        const __m128d z7 = _mm_sub_pd(z0, z5);
        const __m128d z8 = _mm_add_pd(z0, z5);
        const __m128d z6 = _mm_fmadd_pd(_ZW38_c, z3, _mm_mul_pd(_ZW38_s, _mm_permute_pd(z3, 0x1)));
        const __m128d z9 = _mm_sub_pd(z4, z6);
        const __m128d z10 = _mm_add_pd(z4, z6);
        const __m128d z11 = _mm_sub_pd(z8, z10);
        const __m128d z12 = _mm_add_pd(z8, z10);
        const __m128d z14 = _mm_fnmadd_pd(_ZW30_s, _mm_permute_pd(z9, 0x1), z7);
        const __m128d z15 = _mm_fmadd_pd(_ZW30_s, _mm_permute_pd(z9, 0x1), z7);
        _mm_store_sd(&zout[(size_t)1*OLs + k], z12);
        _mm_store_sd(&zout[(size_t)17*OLs + k], z15);
        _mm_store_sd(&zout[(size_t)33*OLs + k], z11);
        _mm_store_sd(&zout[(size_t)49*OLs + k], z14);
        }
        { /* PASS 2.2: S[i*16+2] -> X[2 + 16*k2] */
        const __m128d z0 = _mm_loadu_pd(&S[8]);
        const __m128d z1 = _mm_loadu_pd(&S[72]);
        const __m128d z2 = _mm_loadu_pd(&S[136]);
        const __m128d z3 = _mm_loadu_pd(&S[200]);
        const __m128d z4 = _mm_fmadd_pd(_ZW37_c, z1, _mm_mul_pd(_ZW37_s, _mm_permute_pd(z1, 0x1)));
        const __m128d z5 = _mm_fmadd_pd(_ZW31_c, z2, _mm_mul_pd(_ZW31_s, _mm_permute_pd(z2, 0x1)));
        const __m128d z7 = _mm_sub_pd(z0, z5);
        const __m128d z8 = _mm_add_pd(z0, z5);
        const __m128d z6 = _mm_fmadd_pd(_ZW39_c, z3, _mm_mul_pd(_ZW39_s, _mm_permute_pd(z3, 0x1)));
        const __m128d z9 = _mm_sub_pd(z4, z6);
        const __m128d z10 = _mm_add_pd(z4, z6);
        const __m128d z11 = _mm_sub_pd(z8, z10);
        const __m128d z12 = _mm_add_pd(z8, z10);
        const __m128d z14 = _mm_fnmadd_pd(_ZW30_s, _mm_permute_pd(z9, 0x1), z7);
        const __m128d z15 = _mm_fmadd_pd(_ZW30_s, _mm_permute_pd(z9, 0x1), z7);
        _mm_store_sd(&zout[(size_t)2*OLs + k], z12);
        _mm_store_sd(&zout[(size_t)18*OLs + k], z15);
        _mm_store_sd(&zout[(size_t)34*OLs + k], z11);
        _mm_store_sd(&zout[(size_t)50*OLs + k], z14);
        }
        { /* PASS 2.3: S[i*16+3] -> X[3 + 16*k2] */
        const __m128d z0 = _mm_loadu_pd(&S[12]);
        const __m128d z1 = _mm_loadu_pd(&S[76]);
        const __m128d z2 = _mm_loadu_pd(&S[140]);
        const __m128d z3 = _mm_loadu_pd(&S[204]);
        const __m128d z4 = _mm_fmadd_pd(_ZW38_c, z1, _mm_mul_pd(_ZW38_s, _mm_permute_pd(z1, 0x1)));
        const __m128d z5 = _mm_fmadd_pd(_ZW39_c, z2, _mm_mul_pd(_ZW39_s, _mm_permute_pd(z2, 0x1)));
        const __m128d z7 = _mm_sub_pd(z0, z5);
        const __m128d z8 = _mm_add_pd(z0, z5);
        const __m128d z6 = _mm_fmadd_pd(_ZW40_c, z3, _mm_mul_pd(_ZW40_s, _mm_permute_pd(z3, 0x1)));
        const __m128d z9 = _mm_sub_pd(z4, z6);
        const __m128d z10 = _mm_add_pd(z4, z6);
        const __m128d z11 = _mm_sub_pd(z8, z10);
        const __m128d z12 = _mm_add_pd(z8, z10);
        const __m128d z14 = _mm_fnmadd_pd(_ZW30_s, _mm_permute_pd(z9, 0x1), z7);
        const __m128d z15 = _mm_fmadd_pd(_ZW30_s, _mm_permute_pd(z9, 0x1), z7);
        _mm_store_sd(&zout[(size_t)3*OLs + k], z12);
        _mm_store_sd(&zout[(size_t)19*OLs + k], z15);
        _mm_store_sd(&zout[(size_t)35*OLs + k], z11);
        _mm_store_sd(&zout[(size_t)51*OLs + k], z14);
        }
        { /* PASS 2.4: S[i*16+4] -> X[4 + 16*k2] */
        const __m128d z0 = _mm_loadu_pd(&S[16]);
        const __m128d z1 = _mm_loadu_pd(&S[80]);
        const __m128d z2 = _mm_loadu_pd(&S[144]);
        const __m128d z3 = _mm_loadu_pd(&S[208]);
        const __m128d z4 = _mm_fmadd_pd(_ZW31_c, z1, _mm_mul_pd(_ZW31_s, _mm_permute_pd(z1, 0x1)));
        const __m128d z5 = _mm_fmadd_pd(_ZW32_c, z2, _mm_mul_pd(_ZW32_s, _mm_permute_pd(z2, 0x1)));
        const __m128d z7 = _mm_sub_pd(z0, z5);
        const __m128d z8 = _mm_add_pd(z0, z5);
        const __m128d z6 = _mm_fmadd_pd(_ZW33_c, z3, _mm_mul_pd(_ZW33_s, _mm_permute_pd(z3, 0x1)));
        const __m128d z9 = _mm_sub_pd(z4, z6);
        const __m128d z10 = _mm_add_pd(z4, z6);
        const __m128d z11 = _mm_sub_pd(z8, z10);
        const __m128d z12 = _mm_add_pd(z8, z10);
        const __m128d z14 = _mm_fnmadd_pd(_ZW30_s, _mm_permute_pd(z9, 0x1), z7);
        const __m128d z15 = _mm_fmadd_pd(_ZW30_s, _mm_permute_pd(z9, 0x1), z7);
        _mm_store_sd(&zout[(size_t)4*OLs + k], z12);
        _mm_store_sd(&zout[(size_t)20*OLs + k], z15);
        _mm_store_sd(&zout[(size_t)36*OLs + k], z11);
        _mm_store_sd(&zout[(size_t)52*OLs + k], z14);
        }
        { /* PASS 2.5: S[i*16+5] -> X[5 + 16*k2] */
        const __m128d z0 = _mm_loadu_pd(&S[20]);
        const __m128d z1 = _mm_loadu_pd(&S[84]);
        const __m128d z2 = _mm_loadu_pd(&S[148]);
        const __m128d z3 = _mm_loadu_pd(&S[212]);
        const __m128d z4 = _mm_fmadd_pd(_ZW41_c, z1, _mm_mul_pd(_ZW41_s, _mm_permute_pd(z1, 0x1)));
        const __m128d z5 = _mm_fmadd_pd(_ZW42_c, z2, _mm_mul_pd(_ZW42_s, _mm_permute_pd(z2, 0x1)));
        const __m128d z7 = _mm_sub_pd(z0, z5);
        const __m128d z8 = _mm_add_pd(z0, z5);
        const __m128d z6 = _mm_fmadd_pd(_ZW43_c, z3, _mm_mul_pd(_ZW43_s, _mm_permute_pd(z3, 0x1)));
        const __m128d z9 = _mm_sub_pd(z4, z6);
        const __m128d z10 = _mm_add_pd(z4, z6);
        const __m128d z11 = _mm_sub_pd(z8, z10);
        const __m128d z12 = _mm_add_pd(z8, z10);
        const __m128d z14 = _mm_fnmadd_pd(_ZW30_s, _mm_permute_pd(z9, 0x1), z7);
        const __m128d z15 = _mm_fmadd_pd(_ZW30_s, _mm_permute_pd(z9, 0x1), z7);
        _mm_store_sd(&zout[(size_t)5*OLs + k], z12);
        _mm_store_sd(&zout[(size_t)21*OLs + k], z15);
        _mm_store_sd(&zout[(size_t)37*OLs + k], z11);
        _mm_store_sd(&zout[(size_t)53*OLs + k], z14);
        }
        { /* PASS 2.6: S[i*16+6] -> X[6 + 16*k2] */
        const __m128d z0 = _mm_loadu_pd(&S[24]);
        const __m128d z1 = _mm_loadu_pd(&S[88]);
        const __m128d z2 = _mm_loadu_pd(&S[152]);
        const __m128d z3 = _mm_loadu_pd(&S[216]);
        const __m128d z4 = _mm_fmadd_pd(_ZW39_c, z1, _mm_mul_pd(_ZW39_s, _mm_permute_pd(z1, 0x1)));
        const __m128d z5 = _mm_fmadd_pd(_ZW33_c, z2, _mm_mul_pd(_ZW33_s, _mm_permute_pd(z2, 0x1)));
        const __m128d z7 = _mm_sub_pd(z0, z5);
        const __m128d z8 = _mm_add_pd(z0, z5);
        const __m128d z6 = _mm_fmadd_pd(_ZW44_c, z3, _mm_mul_pd(_ZW44_s, _mm_permute_pd(z3, 0x1)));
        const __m128d z9 = _mm_sub_pd(z4, z6);
        const __m128d z10 = _mm_add_pd(z4, z6);
        const __m128d z11 = _mm_sub_pd(z8, z10);
        const __m128d z12 = _mm_add_pd(z8, z10);
        const __m128d z14 = _mm_fnmadd_pd(_ZW30_s, _mm_permute_pd(z9, 0x1), z7);
        const __m128d z15 = _mm_fmadd_pd(_ZW30_s, _mm_permute_pd(z9, 0x1), z7);
        _mm_store_sd(&zout[(size_t)6*OLs + k], z12);
        _mm_store_sd(&zout[(size_t)22*OLs + k], z15);
        _mm_store_sd(&zout[(size_t)38*OLs + k], z11);
        _mm_store_sd(&zout[(size_t)54*OLs + k], z14);
        }
        { /* PASS 2.7: S[i*16+7] -> X[7 + 16*k2] */
        const __m128d z0 = _mm_loadu_pd(&S[28]);
        const __m128d z1 = _mm_loadu_pd(&S[92]);
        const __m128d z2 = _mm_loadu_pd(&S[156]);
        const __m128d z3 = _mm_loadu_pd(&S[220]);
        const __m128d z4 = _mm_fmadd_pd(_ZW45_c, z1, _mm_mul_pd(_ZW45_s, _mm_permute_pd(z1, 0x1)));
        const __m128d z5 = _mm_fmadd_pd(_ZW46_c, z2, _mm_mul_pd(_ZW46_s, _mm_permute_pd(z2, 0x1)));
        const __m128d z7 = _mm_sub_pd(z0, z5);
        const __m128d z8 = _mm_add_pd(z0, z5);
        const __m128d z6 = _mm_fmadd_pd(_ZW47_c, z3, _mm_mul_pd(_ZW47_s, _mm_permute_pd(z3, 0x1)));
        const __m128d z9 = _mm_sub_pd(z4, z6);
        const __m128d z10 = _mm_add_pd(z4, z6);
        const __m128d z11 = _mm_sub_pd(z8, z10);
        const __m128d z12 = _mm_add_pd(z8, z10);
        const __m128d z14 = _mm_fnmadd_pd(_ZW30_s, _mm_permute_pd(z9, 0x1), z7);
        const __m128d z15 = _mm_fmadd_pd(_ZW30_s, _mm_permute_pd(z9, 0x1), z7);
        _mm_store_sd(&zout[(size_t)7*OLs + k], z12);
        _mm_store_sd(&zout[(size_t)23*OLs + k], z15);
        _mm_store_sd(&zout[(size_t)39*OLs + k], z11);
        _mm_store_sd(&zout[(size_t)55*OLs + k], z14);
        }
        { /* PASS 2.8: S[i*16+8] -> X[8 + 16*k2] */
        const __m128d z0 = _mm_loadu_pd(&S[32]);
        const __m128d z1 = _mm_loadu_pd(&S[96]);
        const __m128d z2 = _mm_loadu_pd(&S[160]);
        const __m128d z3 = _mm_loadu_pd(&S[224]);
        const __m128d z4 = _mm_fmadd_pd(_ZW32_c, z1, _mm_mul_pd(_ZW32_s, _mm_permute_pd(z1, 0x1)));
        const __m128d z7 = _mm_fnmadd_pd(_ZW30_s, _mm_permute_pd(z2, 0x1), z0);
        const __m128d z8 = _mm_fmadd_pd(_ZW30_s, _mm_permute_pd(z2, 0x1), z0);
        const __m128d z6 = _mm_fmadd_pd(_ZW34_c, z3, _mm_mul_pd(_ZW34_s, _mm_permute_pd(z3, 0x1)));
        const __m128d z9 = _mm_sub_pd(z4, z6);
        const __m128d z10 = _mm_add_pd(z4, z6);
        const __m128d z11 = _mm_sub_pd(z8, z10);
        const __m128d z12 = _mm_add_pd(z8, z10);
        const __m128d z14 = _mm_fnmadd_pd(_ZW30_s, _mm_permute_pd(z9, 0x1), z7);
        const __m128d z15 = _mm_fmadd_pd(_ZW30_s, _mm_permute_pd(z9, 0x1), z7);
        _mm_store_sd(&zout[(size_t)8*OLs + k], z12);
        _mm_store_sd(&zout[(size_t)24*OLs + k], z15);
        _mm_store_sd(&zout[(size_t)40*OLs + k], z11);
        _mm_store_sd(&zout[(size_t)56*OLs + k], z14);
        }
        { /* PASS 2.9: S[i*16+9] -> X[9 + 16*k2] */
        const __m128d z0 = _mm_loadu_pd(&S[36]);
        const __m128d z1 = _mm_loadu_pd(&S[100]);
        const __m128d z2 = _mm_loadu_pd(&S[164]);
        const __m128d z3 = _mm_loadu_pd(&S[228]);
        const __m128d z4 = _mm_fmadd_pd(_ZW40_c, z1, _mm_mul_pd(_ZW40_s, _mm_permute_pd(z1, 0x1)));
        const __m128d z5 = _mm_fmadd_pd(_ZW44_c, z2, _mm_mul_pd(_ZW44_s, _mm_permute_pd(z2, 0x1)));
        const __m128d z7 = _mm_sub_pd(z0, z5);
        const __m128d z8 = _mm_add_pd(z0, z5);
        const __m128d z6 = _mm_fmadd_pd(_ZW48_c, z3, _mm_mul_pd(_ZW48_s, _mm_permute_pd(z3, 0x1)));
        const __m128d z9 = _mm_sub_pd(z4, z6);
        const __m128d z10 = _mm_add_pd(z4, z6);
        const __m128d z11 = _mm_sub_pd(z8, z10);
        const __m128d z12 = _mm_add_pd(z8, z10);
        const __m128d z14 = _mm_fnmadd_pd(_ZW30_s, _mm_permute_pd(z9, 0x1), z7);
        const __m128d z15 = _mm_fmadd_pd(_ZW30_s, _mm_permute_pd(z9, 0x1), z7);
        _mm_store_sd(&zout[(size_t)9*OLs + k], z12);
        _mm_store_sd(&zout[(size_t)25*OLs + k], z15);
        _mm_store_sd(&zout[(size_t)41*OLs + k], z11);
        _mm_store_sd(&zout[(size_t)57*OLs + k], z14);
        }
        { /* PASS 2.10: S[i*16+10] -> X[10 + 16*k2] */
        const __m128d z0 = _mm_loadu_pd(&S[40]);
        const __m128d z1 = _mm_loadu_pd(&S[104]);
        const __m128d z2 = _mm_loadu_pd(&S[168]);
        const __m128d z3 = _mm_loadu_pd(&S[232]);
        const __m128d z4 = _mm_fmadd_pd(_ZW42_c, z1, _mm_mul_pd(_ZW42_s, _mm_permute_pd(z1, 0x1)));
        const __m128d z5 = _mm_fmadd_pd(_ZW49_c, z2, _mm_mul_pd(_ZW49_s, _mm_permute_pd(z2, 0x1)));
        const __m128d z7 = _mm_sub_pd(z0, z5);
        const __m128d z8 = _mm_add_pd(z0, z5);
        const __m128d z6 = _mm_fmadd_pd(_ZW50_c, z3, _mm_mul_pd(_ZW50_s, _mm_permute_pd(z3, 0x1)));
        const __m128d z9 = _mm_sub_pd(z4, z6);
        const __m128d z10 = _mm_add_pd(z4, z6);
        const __m128d z11 = _mm_sub_pd(z8, z10);
        const __m128d z12 = _mm_add_pd(z8, z10);
        const __m128d z14 = _mm_fnmadd_pd(_ZW30_s, _mm_permute_pd(z9, 0x1), z7);
        const __m128d z15 = _mm_fmadd_pd(_ZW30_s, _mm_permute_pd(z9, 0x1), z7);
        _mm_store_sd(&zout[(size_t)10*OLs + k], z12);
        _mm_store_sd(&zout[(size_t)26*OLs + k], z15);
        _mm_store_sd(&zout[(size_t)42*OLs + k], z11);
        _mm_store_sd(&zout[(size_t)58*OLs + k], z14);
        }
        { /* PASS 2.11: S[i*16+11] -> X[11 + 16*k2] */
        const __m128d z0 = _mm_loadu_pd(&S[44]);
        const __m128d z1 = _mm_loadu_pd(&S[108]);
        const __m128d z2 = _mm_loadu_pd(&S[172]);
        const __m128d z3 = _mm_loadu_pd(&S[236]);
        const __m128d z4 = _mm_fmadd_pd(_ZW51_c, z1, _mm_mul_pd(_ZW51_s, _mm_permute_pd(z1, 0x1)));
        const __m128d z5 = _mm_fmadd_pd(_ZW52_c, z2, _mm_mul_pd(_ZW52_s, _mm_permute_pd(z2, 0x1)));
        const __m128d z7 = _mm_sub_pd(z0, z5);
        const __m128d z8 = _mm_add_pd(z0, z5);
        const __m128d z6 = _mm_fmadd_pd(_ZW53_c, z3, _mm_mul_pd(_ZW53_s, _mm_permute_pd(z3, 0x1)));
        const __m128d z9 = _mm_sub_pd(z4, z6);
        const __m128d z10 = _mm_add_pd(z4, z6);
        const __m128d z11 = _mm_sub_pd(z8, z10);
        const __m128d z12 = _mm_add_pd(z8, z10);
        const __m128d z14 = _mm_fnmadd_pd(_ZW30_s, _mm_permute_pd(z9, 0x1), z7);
        const __m128d z15 = _mm_fmadd_pd(_ZW30_s, _mm_permute_pd(z9, 0x1), z7);
        _mm_store_sd(&zout[(size_t)11*OLs + k], z12);
        _mm_store_sd(&zout[(size_t)27*OLs + k], z15);
        _mm_store_sd(&zout[(size_t)43*OLs + k], z11);
        _mm_store_sd(&zout[(size_t)59*OLs + k], z14);
        }
        { /* PASS 2.12: S[i*16+12] -> X[12 + 16*k2] */
        const __m128d z0 = _mm_loadu_pd(&S[48]);
        const __m128d z1 = _mm_loadu_pd(&S[112]);
        const __m128d z2 = _mm_loadu_pd(&S[176]);
        const __m128d z3 = _mm_loadu_pd(&S[240]);
        const __m128d z4 = _mm_fmadd_pd(_ZW33_c, z1, _mm_mul_pd(_ZW33_s, _mm_permute_pd(z1, 0x1)));
        const __m128d z5 = _mm_fmadd_pd(_ZW34_c, z2, _mm_mul_pd(_ZW34_s, _mm_permute_pd(z2, 0x1)));
        const __m128d z7 = _mm_sub_pd(z0, z5);
        const __m128d z8 = _mm_add_pd(z0, z5);
        const __m128d z6 = _mm_fmadd_pd(_ZW35_c, z3, _mm_mul_pd(_ZW35_s, _mm_permute_pd(z3, 0x1)));
        const __m128d z9 = _mm_sub_pd(z4, z6);
        const __m128d z10 = _mm_add_pd(z4, z6);
        const __m128d z11 = _mm_sub_pd(z8, z10);
        const __m128d z12 = _mm_add_pd(z8, z10);
        const __m128d z14 = _mm_fnmadd_pd(_ZW30_s, _mm_permute_pd(z9, 0x1), z7);
        const __m128d z15 = _mm_fmadd_pd(_ZW30_s, _mm_permute_pd(z9, 0x1), z7);
        _mm_store_sd(&zout[(size_t)12*OLs + k], z12);
        _mm_store_sd(&zout[(size_t)28*OLs + k], z15);
        _mm_store_sd(&zout[(size_t)44*OLs + k], z11);
        _mm_store_sd(&zout[(size_t)60*OLs + k], z14);
        }
        { /* PASS 2.13: S[i*16+13] -> X[13 + 16*k2] */
        const __m128d z0 = _mm_loadu_pd(&S[52]);
        const __m128d z1 = _mm_loadu_pd(&S[116]);
        const __m128d z2 = _mm_loadu_pd(&S[180]);
        const __m128d z3 = _mm_loadu_pd(&S[244]);
        const __m128d z4 = _mm_fmadd_pd(_ZW54_c, z1, _mm_mul_pd(_ZW54_s, _mm_permute_pd(z1, 0x1)));
        const __m128d z5 = _mm_fmadd_pd(_ZW55_c, z2, _mm_mul_pd(_ZW55_s, _mm_permute_pd(z2, 0x1)));
        const __m128d z7 = _mm_sub_pd(z0, z5);
        const __m128d z8 = _mm_add_pd(z0, z5);
        const __m128d z6 = _mm_fmadd_pd(_ZW56_c, z3, _mm_mul_pd(_ZW56_s, _mm_permute_pd(z3, 0x1)));
        const __m128d z9 = _mm_sub_pd(z4, z6);
        const __m128d z10 = _mm_add_pd(z4, z6);
        const __m128d z11 = _mm_sub_pd(z8, z10);
        const __m128d z12 = _mm_add_pd(z8, z10);
        const __m128d z14 = _mm_fnmadd_pd(_ZW30_s, _mm_permute_pd(z9, 0x1), z7);
        const __m128d z15 = _mm_fmadd_pd(_ZW30_s, _mm_permute_pd(z9, 0x1), z7);
        _mm_store_sd(&zout[(size_t)13*OLs + k], z12);
        _mm_store_sd(&zout[(size_t)29*OLs + k], z15);
        _mm_store_sd(&zout[(size_t)45*OLs + k], z11);
        _mm_store_sd(&zout[(size_t)61*OLs + k], z14);
        }
        { /* PASS 2.14: S[i*16+14] -> X[14 + 16*k2] */
        const __m128d z0 = _mm_loadu_pd(&S[56]);
        const __m128d z1 = _mm_loadu_pd(&S[120]);
        const __m128d z2 = _mm_loadu_pd(&S[184]);
        const __m128d z3 = _mm_loadu_pd(&S[248]);
        const __m128d z4 = _mm_fmadd_pd(_ZW46_c, z1, _mm_mul_pd(_ZW46_s, _mm_permute_pd(z1, 0x1)));
        const __m128d z5 = _mm_fmadd_pd(_ZW57_c, z2, _mm_mul_pd(_ZW57_s, _mm_permute_pd(z2, 0x1)));
        const __m128d z7 = _mm_sub_pd(z0, z5);
        const __m128d z8 = _mm_add_pd(z0, z5);
        const __m128d z6 = _mm_fmadd_pd(_ZW58_c, z3, _mm_mul_pd(_ZW58_s, _mm_permute_pd(z3, 0x1)));
        const __m128d z9 = _mm_sub_pd(z4, z6);
        const __m128d z10 = _mm_add_pd(z4, z6);
        const __m128d z11 = _mm_sub_pd(z8, z10);
        const __m128d z12 = _mm_add_pd(z8, z10);
        const __m128d z14 = _mm_fnmadd_pd(_ZW30_s, _mm_permute_pd(z9, 0x1), z7);
        const __m128d z15 = _mm_fmadd_pd(_ZW30_s, _mm_permute_pd(z9, 0x1), z7);
        _mm_store_sd(&zout[(size_t)14*OLs + k], z12);
        _mm_store_sd(&zout[(size_t)30*OLs + k], z15);
        _mm_store_sd(&zout[(size_t)46*OLs + k], z11);
        _mm_store_sd(&zout[(size_t)62*OLs + k], z14);
        }
        { /* PASS 2.15: S[i*16+15] -> X[15 + 16*k2] */
        const __m128d z0 = _mm_loadu_pd(&S[60]);
        const __m128d z1 = _mm_loadu_pd(&S[124]);
        const __m128d z2 = _mm_loadu_pd(&S[188]);
        const __m128d z3 = _mm_loadu_pd(&S[252]);
        const __m128d z4 = _mm_fmadd_pd(_ZW43_c, z1, _mm_mul_pd(_ZW43_s, _mm_permute_pd(z1, 0x1)));
        const __m128d z5 = _mm_fmadd_pd(_ZW50_c, z2, _mm_mul_pd(_ZW50_s, _mm_permute_pd(z2, 0x1)));
        const __m128d z7 = _mm_sub_pd(z0, z5);
        const __m128d z8 = _mm_add_pd(z0, z5);
        const __m128d z6 = _mm_fmadd_pd(_ZW59_c, z3, _mm_mul_pd(_ZW59_s, _mm_permute_pd(z3, 0x1)));
        const __m128d z9 = _mm_sub_pd(z4, z6);
        const __m128d z10 = _mm_add_pd(z4, z6);
        const __m128d z11 = _mm_sub_pd(z8, z10);
        const __m128d z12 = _mm_add_pd(z8, z10);
        const __m128d z14 = _mm_fnmadd_pd(_ZW30_s, _mm_permute_pd(z9, 0x1), z7);
        const __m128d z15 = _mm_fmadd_pd(_ZW30_s, _mm_permute_pd(z9, 0x1), z7);
        _mm_store_sd(&zout[(size_t)15*OLs + k], z12);
        _mm_store_sd(&zout[(size_t)31*OLs + k], z15);
        _mm_store_sd(&zout[(size_t)47*OLs + k], z11);
        _mm_store_sd(&zout[(size_t)63*OLs + k], z14);
        }
    }
}
