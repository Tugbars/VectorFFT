/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix128_z_rowb48_bwd_avx512 - a 128-point backward DFT of each row of a batch.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   Each of `count` rows is one whole transform of 128 adjacent points: row k starts at zin +
 *   2*k*Gs. Its output goes to the row that starts at zout + 2*k*OGs. Natural order in and out.
 *   No twiddle table: tw_re and tw_im are not used, and neither are Ls and OLs. zout may be zin.
 *   The backward DFT is not normalized.
 *   A lane is a point of the row: the row is 32 adjacent vectors, and nothing is gathered. Stage
 *   1 is the transform of 32 points across those vectors, all lanes alike, taken as 4 transforms
 *   of 8 points whose results wait in the array S[] on the stack. Then one transpose of 4 x 4
 *   complex values for each block of 4 registers puts the outputs of stage 1 in the lanes. The
 *   twiddles between the stages vary with the lane, and are constants of the file. Stage 2 is the
 *   transform of 4 points across each block.
 *   The loop takes one row for each iteration, so any count is legal.
 *
 * Figures, one iteration of the loop: one row
 *   register width         512 bits (zmm): 8 doubles in a register, 32 registers
 *   arithmetic             324: 154 add/sub, 44 mul, 122 fused multiply-add, 4 sign flips
 *   shuffles               270
 *   loads / stores         64 / 160
 *   values alive at once   10 at most, in the order written
 *   stack, GCC 16.2 -O3    11 stores, 9 reads (whole function, widest registers, S[] included)
 *
 * Made by
 *   gen_radix.exe 128 --cil-row --cil-split 4.8 --cil-bwd --isa avx512 --uarch sapphire_rapids_avx512 --emit-c
 */
#include <immintrin.h>
#include <stddef.h>

static const __m512d _M_RE = { -0.0, 0.0, -0.0, 0.0, -0.0, 0.0, -0.0, 0.0 };  /* negate re lanes: x*(+i) */
static const __m512d _ZW0_c = { 1, 1, 1, 1, 1, 1, 1, 1 };
static const __m512d _ZW0_s = { -1, 1, -1, 1, -1, 1, -1, 1 };
static const __m512d _ZW1_c = { 1, 1, 0.92387953251128674, 0.92387953251128674, 0.70710678118654757, 0.70710678118654757, 0.38268343236508984, 0.38268343236508984 };
static const __m512d _ZW1_s = { -0, 0, -0.38268343236508978, 0.38268343236508978, -0.70710678118654746, 0.70710678118654746, -0.92387953251128674, 0.92387953251128674 };
static const __m512d _ZW10_c = { 0.70710678118654757, 0.70710678118654757, 0.70710678118654757, 0.70710678118654757, 0.70710678118654757, 0.70710678118654757, 0.70710678118654757, 0.70710678118654757 };
static const __m512d _ZW10_s = { -0.70710678118654746, 0.70710678118654746, -0.70710678118654746, 0.70710678118654746, -0.70710678118654746, 0.70710678118654746, -0.70710678118654746, 0.70710678118654746 };
static const __m512d _ZW11_c = { 0.38268343236508984, 0.38268343236508984, 0.38268343236508984, 0.38268343236508984, 0.38268343236508984, 0.38268343236508984, 0.38268343236508984, 0.38268343236508984 };
static const __m512d _ZW11_s = { -0.92387953251128674, 0.92387953251128674, -0.92387953251128674, 0.92387953251128674, -0.92387953251128674, 0.92387953251128674, -0.92387953251128674, 0.92387953251128674 };
static const __m512d _ZW12_c = { 0.99518472667219693, 0.99518472667219693, 0.88192126434835505, 0.88192126434835505, 0.63439328416364549, 0.63439328416364549, 0.29028467725446233, 0.29028467725446233 };
static const __m512d _ZW12_s = { -0.098017140329560604, 0.098017140329560604, -0.47139673682599764, 0.47139673682599764, -0.77301045336273699, 0.77301045336273699, -0.95694033573220894, 0.95694033573220894 };
static const __m512d _ZW13_c = { 0.95694033573220882, 0.95694033573220882, 0.09801714032956077, 0.09801714032956077, -0.88192126434835494, -0.88192126434835494, -0.7730104533627371, -0.7730104533627371 };
static const __m512d _ZW13_s = { -0.29028467725446233, 0.29028467725446233, -0.99518472667219682, 0.99518472667219682, -0.47139673682599786, 0.47139673682599786, 0.63439328416364527, -0.63439328416364527 };
static const __m512d _ZW14_c = { 0.98078528040323043, 0.98078528040323043, 0.55557023301960229, 0.55557023301960229, -0.19509032201612819, -0.19509032201612819, -0.83146961230254535, -0.83146961230254535 };
static const __m512d _ZW14_s = { -0.19509032201612825, 0.19509032201612825, -0.83146961230254524, 0.83146961230254524, -0.98078528040323043, 0.98078528040323043, -0.55557023301960218, 0.55557023301960218 };
static const __m512d _ZW15_c = { -0.19509032201612819, -0.19509032201612819, -0.19509032201612819, -0.19509032201612819, -0.19509032201612819, -0.19509032201612819, -0.19509032201612819, -0.19509032201612819 };
static const __m512d _ZW15_s = { -0.98078528040323043, 0.98078528040323043, -0.98078528040323043, 0.98078528040323043, -0.98078528040323043, 0.98078528040323043, -0.98078528040323043, 0.98078528040323043 };
static const __m512d _ZW16_c = { 0.98917650996478101, 0.98917650996478101, 0.85772861000027212, 0.85772861000027212, 0.59569930449243347, 0.59569930449243347, 0.24298017990326398, 0.24298017990326398 };
static const __m512d _ZW16_s = { -0.14673047445536175, 0.14673047445536175, -0.51410274419322166, 0.51410274419322166, -0.80320753148064483, 0.80320753148064483, -0.97003125319454397, 0.97003125319454397 };
static const __m512d _ZW17_c = { 0.90398929312344334, 0.90398929312344334, -0.049067674327418008, -0.049067674327418008, -0.9415440651830207, -0.9415440651830207, -0.67155895484701866, -0.67155895484701866 };
static const __m512d _ZW17_s = { -0.42755509343028208, 0.42755509343028208, -0.99879545620517241, 0.99879545620517241, -0.33688985339222033, 0.33688985339222033, 0.74095112535495888, -0.74095112535495888 };
static const __m512d _ZW18_c = { 0.95694033573220882, 0.95694033573220882, 0.47139673682599781, 0.47139673682599781, -0.29028467725446216, -0.29028467725446216, -0.88192126434835494, -0.88192126434835494 };
static const __m512d _ZW18_s = { -0.29028467725446233, 0.29028467725446233, -0.88192126434835494, 0.88192126434835494, -0.95694033573220894, 0.95694033573220894, -0.47139673682599786, 0.47139673682599786 };
static const __m512d _ZW19_c = { -0.70710678118654746, -0.70710678118654746, -0.70710678118654746, -0.70710678118654746, -0.70710678118654746, -0.70710678118654746, -0.70710678118654746, -0.70710678118654746 };
static const __m512d _ZW19_s = { -0.70710678118654757, 0.70710678118654757, -0.70710678118654757, 0.70710678118654757, -0.70710678118654757, 0.70710678118654757, -0.70710678118654757, 0.70710678118654757 };
static const __m512d _ZW2_c = { 1, 1, 0.38268343236508984, 0.38268343236508984, -0.70710678118654746, -0.70710678118654746, -0.92387953251128685, -0.92387953251128685 };
static const __m512d _ZW2_s = { -0, 0, -0.92387953251128674, 0.92387953251128674, -0.70710678118654757, 0.70710678118654757, 0.38268343236508967, -0.38268343236508967 };
static const __m512d _ZW20_c = { 0.98078528040323043, 0.98078528040323043, 0.83146961230254524, 0.83146961230254524, 0.55557023301960229, 0.55557023301960229, 0.19509032201612833, 0.19509032201612833 };
static const __m512d _ZW20_s = { -0.19509032201612825, 0.19509032201612825, -0.55557023301960218, 0.55557023301960218, -0.83146961230254524, 0.83146961230254524, -0.98078528040323043, 0.98078528040323043 };
static const __m512d _ZW21_c = { 0.83146961230254524, 0.83146961230254524, -0.19509032201612819, -0.19509032201612819, -0.98078528040323043, -0.98078528040323043, -0.55557023301960218, -0.55557023301960218 };
static const __m512d _ZW21_s = { -0.55557023301960218, 0.55557023301960218, -0.98078528040323043, 0.98078528040323043, -0.19509032201612861, 0.19509032201612861, 0.83146961230254524, -0.83146961230254524 };
static const __m512d _ZW22_c = { 0.92387953251128674, 0.92387953251128674, 0.38268343236508984, 0.38268343236508984, -0.38268343236508973, -0.38268343236508973, -0.92387953251128674, -0.92387953251128674 };
static const __m512d _ZW22_s = { -0.38268343236508978, 0.38268343236508978, -0.92387953251128674, 0.92387953251128674, -0.92387953251128674, 0.92387953251128674, -0.38268343236508989, 0.38268343236508989 };
static const __m512d _ZW23_c = { 0.55557023301960229, 0.55557023301960229, 0.55557023301960229, 0.55557023301960229, 0.55557023301960229, 0.55557023301960229, 0.55557023301960229, 0.55557023301960229 };
static const __m512d _ZW23_s = { -0.83146961230254524, 0.83146961230254524, -0.83146961230254524, 0.83146961230254524, -0.83146961230254524, 0.83146961230254524, -0.83146961230254524, 0.83146961230254524 };
static const __m512d _ZW24_c = { -0.38268343236508973, -0.38268343236508973, -0.38268343236508973, -0.38268343236508973, -0.38268343236508973, -0.38268343236508973, -0.38268343236508973, -0.38268343236508973 };
static const __m512d _ZW24_s = { -0.92387953251128674, 0.92387953251128674, -0.92387953251128674, 0.92387953251128674, -0.92387953251128674, 0.92387953251128674, -0.92387953251128674, 0.92387953251128674 };
static const __m512d _ZW25_c = { -0.98078528040323043, -0.98078528040323043, -0.98078528040323043, -0.98078528040323043, -0.98078528040323043, -0.98078528040323043, -0.98078528040323043, -0.98078528040323043 };
static const __m512d _ZW25_s = { -0.19509032201612861, 0.19509032201612861, -0.19509032201612861, 0.19509032201612861, -0.19509032201612861, 0.19509032201612861, -0.19509032201612861, 0.19509032201612861 };
static const __m512d _ZW26_c = { 0.97003125319454397, 0.97003125319454397, 0.80320753148064494, 0.80320753148064494, 0.51410274419322166, 0.51410274419322166, 0.14673047445536175, 0.14673047445536175 };
static const __m512d _ZW26_s = { -0.24298017990326387, 0.24298017990326387, -0.59569930449243336, 0.59569930449243336, -0.85772861000027212, 0.85772861000027212, -0.98917650996478101, 0.98917650996478101 };
static const __m512d _ZW27_c = { 0.74095112535495911, 0.74095112535495911, -0.33688985339221994, -0.33688985339221994, -0.99879545620517241, -0.99879545620517241, -0.42755509343028247, -0.42755509343028247 };
static const __m512d _ZW27_s = { -0.67155895484701833, 0.67155895484701833, -0.94154406518302081, 0.94154406518302081, -0.049067674327417966, 0.049067674327417966, 0.90398929312344312, -0.90398929312344312 };
static const __m512d _ZW28_c = { 0.88192126434835505, 0.88192126434835505, 0.29028467725446233, 0.29028467725446233, -0.4713967368259977, -0.4713967368259977, -0.95694033573220882, -0.95694033573220882 };
static const __m512d _ZW28_s = { -0.47139673682599764, 0.47139673682599764, -0.95694033573220894, 0.95694033573220894, -0.88192126434835505, 0.88192126434835505, -0.29028467725446239, 0.29028467725446239 };
static const __m512d _ZW29_c = { -0.92387953251128685, -0.92387953251128685, -0.92387953251128685, -0.92387953251128685, -0.92387953251128685, -0.92387953251128685, -0.92387953251128685, -0.92387953251128685 };
static const __m512d _ZW29_s = { 0.38268343236508967, -0.38268343236508967, 0.38268343236508967, -0.38268343236508967, 0.38268343236508967, -0.38268343236508967, 0.38268343236508967, -0.38268343236508967 };
static const __m512d _ZW3_c = { 1, 1, 0.70710678118654757, 0.70710678118654757, 6.123233995736766e-17, 6.123233995736766e-17, -0.70710678118654746, -0.70710678118654746 };
static const __m512d _ZW3_s = { -0, 0, -0.70710678118654746, 0.70710678118654746, -1, 1, -0.70710678118654757, 0.70710678118654757 };
static const __m512d _ZW30_c = { 0.95694033573220882, 0.95694033573220882, 0.77301045336273699, 0.77301045336273699, 0.47139673682599781, 0.47139673682599781, 0.09801714032956077, 0.09801714032956077 };
static const __m512d _ZW30_s = { -0.29028467725446233, 0.29028467725446233, -0.63439328416364549, 0.63439328416364549, -0.88192126434835494, 0.88192126434835494, -0.99518472667219682, 0.99518472667219682 };
static const __m512d _ZW31_c = { 0.63439328416364549, 0.63439328416364549, -0.4713967368259977, -0.4713967368259977, -0.99518472667219693, -0.99518472667219693, -0.29028467725446244, -0.29028467725446244 };
static const __m512d _ZW31_s = { -0.77301045336273699, 0.77301045336273699, -0.88192126434835505, 0.88192126434835505, 0.09801714032956059, -0.09801714032956059, 0.95694033573220882, -0.95694033573220882 };
static const __m512d _ZW32_c = { 0.83146961230254524, 0.83146961230254524, 0.19509032201612833, 0.19509032201612833, -0.55557023301960196, -0.55557023301960196, -0.98078528040323043, -0.98078528040323043 };
static const __m512d _ZW32_s = { -0.55557023301960218, 0.55557023301960218, -0.98078528040323043, 0.98078528040323043, -0.83146961230254546, 0.83146961230254546, -0.19509032201612861, 0.19509032201612861 };
static const __m512d _ZW33_c = { 0.19509032201612833, 0.19509032201612833, 0.19509032201612833, 0.19509032201612833, 0.19509032201612833, 0.19509032201612833, 0.19509032201612833, 0.19509032201612833 };
static const __m512d _ZW33_s = { -0.98078528040323043, 0.98078528040323043, -0.98078528040323043, 0.98078528040323043, -0.98078528040323043, 0.98078528040323043, -0.98078528040323043, 0.98078528040323043 };
static const __m512d _ZW34_c = { -0.92387953251128674, -0.92387953251128674, -0.92387953251128674, -0.92387953251128674, -0.92387953251128674, -0.92387953251128674, -0.92387953251128674, -0.92387953251128674 };
static const __m512d _ZW34_s = { -0.38268343236508989, 0.38268343236508989, -0.38268343236508989, 0.38268343236508989, -0.38268343236508989, 0.38268343236508989, -0.38268343236508989, 0.38268343236508989 };
static const __m512d _ZW35_c = { -0.55557023301960218, -0.55557023301960218, -0.55557023301960218, -0.55557023301960218, -0.55557023301960218, -0.55557023301960218, -0.55557023301960218, -0.55557023301960218 };
static const __m512d _ZW35_s = { 0.83146961230254524, -0.83146961230254524, 0.83146961230254524, -0.83146961230254524, 0.83146961230254524, -0.83146961230254524, 0.83146961230254524, -0.83146961230254524 };
static const __m512d _ZW36_c = { 0.94154406518302081, 0.94154406518302081, 0.74095112535495911, 0.74095112535495911, 0.4275550934302822, 0.4275550934302822, 0.049067674327418126, 0.049067674327418126 };
static const __m512d _ZW36_s = { -0.33688985339222005, 0.33688985339222005, -0.67155895484701833, 0.67155895484701833, -0.90398929312344334, 0.90398929312344334, -0.99879545620517241, 0.99879545620517241 };
static const __m512d _ZW37_c = { 0.51410274419322166, 0.51410274419322166, -0.59569930449243336, -0.59569930449243336, -0.97003125319454397, -0.97003125319454397, -0.1467304744553623, -0.1467304744553623 };
static const __m512d _ZW37_s = { -0.85772861000027212, 0.85772861000027212, -0.80320753148064494, 0.80320753148064494, 0.24298017990326382, -0.24298017990326382, 0.9891765099647809, -0.9891765099647809 };
static const __m512d _ZW38_c = { 0.77301045336273699, 0.77301045336273699, 0.09801714032956077, 0.09801714032956077, -0.63439328416364538, -0.63439328416364538, -0.99518472667219682, -0.99518472667219682 };
static const __m512d _ZW38_s = { -0.63439328416364549, 0.63439328416364549, -0.99518472667219682, 0.99518472667219682, -0.7730104533627371, 0.7730104533627371, -0.098017140329560826, 0.098017140329560826 };
static const __m512d _ZW4_c = { 0.98078528040323043, 0.98078528040323043, 0.98078528040323043, 0.98078528040323043, 0.98078528040323043, 0.98078528040323043, 0.98078528040323043, 0.98078528040323043 };
static const __m512d _ZW4_s = { -0.19509032201612825, 0.19509032201612825, -0.19509032201612825, 0.19509032201612825, -0.19509032201612825, 0.19509032201612825, -0.19509032201612825, 0.19509032201612825 };
static const __m512d _ZW5_c = { 0.92387953251128674, 0.92387953251128674, 0.92387953251128674, 0.92387953251128674, 0.92387953251128674, 0.92387953251128674, 0.92387953251128674, 0.92387953251128674 };
static const __m512d _ZW5_s = { -0.38268343236508978, 0.38268343236508978, -0.38268343236508978, 0.38268343236508978, -0.38268343236508978, 0.38268343236508978, -0.38268343236508978, 0.38268343236508978 };
static const __m512d _ZW6_c = { 0.83146961230254524, 0.83146961230254524, 0.83146961230254524, 0.83146961230254524, 0.83146961230254524, 0.83146961230254524, 0.83146961230254524, 0.83146961230254524 };
static const __m512d _ZW6_s = { -0.55557023301960218, 0.55557023301960218, -0.55557023301960218, 0.55557023301960218, -0.55557023301960218, 0.55557023301960218, -0.55557023301960218, 0.55557023301960218 };
static const __m512d _ZW7_c = { 0.99879545620517241, 0.99879545620517241, 0.90398929312344334, 0.90398929312344334, 0.67155895484701833, 0.67155895484701833, 0.33688985339222005, 0.33688985339222005 };
static const __m512d _ZW7_s = { -0.049067674327418015, 0.049067674327418015, -0.42755509343028208, 0.42755509343028208, -0.74095112535495911, 0.74095112535495911, -0.94154406518302081, 0.94154406518302081 };
static const __m512d _ZW8_c = { 0.98917650996478101, 0.98917650996478101, 0.24298017990326398, 0.24298017990326398, -0.80320753148064483, -0.80320753148064483, -0.85772861000027212, -0.85772861000027212 };
static const __m512d _ZW8_s = { -0.14673047445536175, 0.14673047445536175, -0.97003125319454397, 0.97003125319454397, -0.59569930449243347, 0.59569930449243347, 0.51410274419322155, -0.51410274419322155 };
static const __m512d _ZW9_c = { 0.99518472667219693, 0.99518472667219693, 0.63439328416364549, 0.63439328416364549, -0.098017140329560645, -0.098017140329560645, -0.77301045336273699, -0.77301045336273699 };
static const __m512d _ZW9_s = { -0.098017140329560604, 0.098017140329560604, -0.77301045336273699, 0.77301045336273699, -0.99518472667219693, 0.99518472667219693, -0.63439328416364549, 0.63439328416364549 };

__attribute__((target("avx512f,avx512dq,avx512vl,fma")))
void radix128_z_rowb48_bwd_avx512(
    const double *            zin,
    const double *            zin_unused,
    double       *            zout,
    double       *            zout_unused,
    const double * tw_re, const double * tw_im,
    size_t Ls, size_t Gs, size_t OLs, size_t OGs, size_t count)
{
    (void)zin_unused; (void)zout_unused; (void)tw_re; (void)tw_im; (void)Ls; (void)OLs;
    double S[256];  /* stage 1's parked sub-DFTs: function-scope, L1-hot across rows */
    size_t k = 0;
    for (; k < count; ++k) {
        { /* PASS 1a.0: vectors {a*4+0} -> S[0..7] */
        const __m512d z0 = _mm512_loadu_pd(&zin[2*((size_t)k*Gs + 0)]);
        const __m512d z1 = _mm512_loadu_pd(&zin[2*((size_t)k*Gs + 16)]);
        const __m512d z2 = _mm512_loadu_pd(&zin[2*((size_t)k*Gs + 32)]);
        const __m512d z3 = _mm512_loadu_pd(&zin[2*((size_t)k*Gs + 48)]);
        const __m512d z4 = _mm512_loadu_pd(&zin[2*((size_t)k*Gs + 64)]);
        const __m512d z5 = _mm512_loadu_pd(&zin[2*((size_t)k*Gs + 80)]);
        const __m512d z6 = _mm512_loadu_pd(&zin[2*((size_t)k*Gs + 96)]);
        const __m512d z7 = _mm512_loadu_pd(&zin[2*((size_t)k*Gs + 112)]);
        const __m512d z8 = _mm512_sub_pd(z0, z4);
        const __m512d z9 = _mm512_add_pd(z0, z4);
        const __m512d z17 = _mm512_sub_pd(z1, z5);
        const __m512d z18 = _mm512_add_pd(z1, z5);
        const __m512d z10 = _mm512_sub_pd(z2, z6);
        const __m512d z11 = _mm512_add_pd(z2, z6);
        const __m512d z12 = _mm512_sub_pd(z9, z11);
        const __m512d z13 = _mm512_add_pd(z9, z11);
        const __m512d z15 = _mm512_fnmadd_pd(_ZW0_s, _mm512_permute_pd(z10, 0x55), z8);
        const __m512d z16 = _mm512_fmadd_pd(_ZW0_s, _mm512_permute_pd(z10, 0x55), z8);
        const __m512d z19 = _mm512_sub_pd(z3, z7);
        const __m512d z20 = _mm512_add_pd(z3, z7);
        const __m512d z24 = _mm512_fnmadd_pd(_ZW0_s, _mm512_permute_pd(z19, 0x55), z17);
        const __m512d z25 = _mm512_fmadd_pd(_ZW0_s, _mm512_permute_pd(z19, 0x55), z17);
        const __m512d z21 = _mm512_sub_pd(z18, z20);
        const __m512d z35 = _mm512_xor_pd(_mm512_permute_pd(z24, 0x55), _M_RE);
        const __m512d z22 = _mm512_add_pd(z18, z20);
        const __m512d z26 = _mm512_sub_pd(z13, z22);
        const __m512d z27 = _mm512_add_pd(z13, z22);
        const __m512d z33 = _mm512_fnmadd_pd(_ZW0_s, _mm512_permute_pd(z21, 0x55), z12);
        const __m512d z34 = _mm512_fmadd_pd(_ZW0_s, _mm512_permute_pd(z21, 0x55), z12);
        const __m512d z29 = _mm512_fmadd_pd(_ZW0_s, _mm512_permute_pd(z25, 0x55), z25);
        const __m512d z30 = _mm512_fnmadd_pd(_mm512_set1_pd(0.70710678118654757), z29, z16);
        const __m512d z31 = _mm512_fmadd_pd(_mm512_set1_pd(0.70710678118654757), z29, z16);
        const __m512d z36 = _mm512_sub_pd(z35, z24);
        const __m512d z37 = _mm512_fnmadd_pd(_mm512_set1_pd(0.70710678118654757), z36, z15);
        const __m512d z38 = _mm512_fmadd_pd(_mm512_set1_pd(0.70710678118654757), z36, z15);
        _mm512_storeu_pd(&S[0], z27);
        _mm512_storeu_pd(&S[8], z31);
        _mm512_storeu_pd(&S[16], z34);
        _mm512_storeu_pd(&S[24], z38);
        _mm512_storeu_pd(&S[32], z26);
        _mm512_storeu_pd(&S[40], z30);
        _mm512_storeu_pd(&S[48], z33);
        _mm512_storeu_pd(&S[56], z37);
        }
        { /* PASS 1a.1: vectors {a*4+1} -> S[8..15] */
        const __m512d z0 = _mm512_loadu_pd(&zin[2*((size_t)k*Gs + 4)]);
        const __m512d z1 = _mm512_loadu_pd(&zin[2*((size_t)k*Gs + 20)]);
        const __m512d z2 = _mm512_loadu_pd(&zin[2*((size_t)k*Gs + 36)]);
        const __m512d z3 = _mm512_loadu_pd(&zin[2*((size_t)k*Gs + 52)]);
        const __m512d z4 = _mm512_loadu_pd(&zin[2*((size_t)k*Gs + 68)]);
        const __m512d z5 = _mm512_loadu_pd(&zin[2*((size_t)k*Gs + 84)]);
        const __m512d z6 = _mm512_loadu_pd(&zin[2*((size_t)k*Gs + 100)]);
        const __m512d z7 = _mm512_loadu_pd(&zin[2*((size_t)k*Gs + 116)]);
        const __m512d z8 = _mm512_sub_pd(z0, z4);
        const __m512d z9 = _mm512_add_pd(z0, z4);
        const __m512d z17 = _mm512_sub_pd(z1, z5);
        const __m512d z18 = _mm512_add_pd(z1, z5);
        const __m512d z10 = _mm512_sub_pd(z2, z6);
        const __m512d z11 = _mm512_add_pd(z2, z6);
        const __m512d z12 = _mm512_sub_pd(z9, z11);
        const __m512d z13 = _mm512_add_pd(z9, z11);
        const __m512d z15 = _mm512_fnmadd_pd(_ZW0_s, _mm512_permute_pd(z10, 0x55), z8);
        const __m512d z16 = _mm512_fmadd_pd(_ZW0_s, _mm512_permute_pd(z10, 0x55), z8);
        const __m512d z19 = _mm512_sub_pd(z3, z7);
        const __m512d z20 = _mm512_add_pd(z3, z7);
        const __m512d z24 = _mm512_fnmadd_pd(_ZW0_s, _mm512_permute_pd(z19, 0x55), z17);
        const __m512d z25 = _mm512_fmadd_pd(_ZW0_s, _mm512_permute_pd(z19, 0x55), z17);
        const __m512d z21 = _mm512_sub_pd(z18, z20);
        const __m512d z35 = _mm512_xor_pd(_mm512_permute_pd(z24, 0x55), _M_RE);
        const __m512d z22 = _mm512_add_pd(z18, z20);
        const __m512d z26 = _mm512_sub_pd(z13, z22);
        const __m512d z27 = _mm512_add_pd(z13, z22);
        const __m512d z33 = _mm512_fnmadd_pd(_ZW0_s, _mm512_permute_pd(z21, 0x55), z12);
        const __m512d z34 = _mm512_fmadd_pd(_ZW0_s, _mm512_permute_pd(z21, 0x55), z12);
        const __m512d z29 = _mm512_fmadd_pd(_ZW0_s, _mm512_permute_pd(z25, 0x55), z25);
        const __m512d z30 = _mm512_fnmadd_pd(_mm512_set1_pd(0.70710678118654757), z29, z16);
        const __m512d z31 = _mm512_fmadd_pd(_mm512_set1_pd(0.70710678118654757), z29, z16);
        const __m512d z36 = _mm512_sub_pd(z35, z24);
        const __m512d z37 = _mm512_fnmadd_pd(_mm512_set1_pd(0.70710678118654757), z36, z15);
        const __m512d z38 = _mm512_fmadd_pd(_mm512_set1_pd(0.70710678118654757), z36, z15);
        _mm512_storeu_pd(&S[64], z27);
        _mm512_storeu_pd(&S[72], z31);
        _mm512_storeu_pd(&S[80], z34);
        _mm512_storeu_pd(&S[88], z38);
        _mm512_storeu_pd(&S[96], z26);
        _mm512_storeu_pd(&S[104], z30);
        _mm512_storeu_pd(&S[112], z33);
        _mm512_storeu_pd(&S[120], z37);
        }
        { /* PASS 1a.2: vectors {a*4+2} -> S[16..23] */
        const __m512d z0 = _mm512_loadu_pd(&zin[2*((size_t)k*Gs + 8)]);
        const __m512d z1 = _mm512_loadu_pd(&zin[2*((size_t)k*Gs + 24)]);
        const __m512d z2 = _mm512_loadu_pd(&zin[2*((size_t)k*Gs + 40)]);
        const __m512d z3 = _mm512_loadu_pd(&zin[2*((size_t)k*Gs + 56)]);
        const __m512d z4 = _mm512_loadu_pd(&zin[2*((size_t)k*Gs + 72)]);
        const __m512d z5 = _mm512_loadu_pd(&zin[2*((size_t)k*Gs + 88)]);
        const __m512d z6 = _mm512_loadu_pd(&zin[2*((size_t)k*Gs + 104)]);
        const __m512d z7 = _mm512_loadu_pd(&zin[2*((size_t)k*Gs + 120)]);
        const __m512d z8 = _mm512_sub_pd(z0, z4);
        const __m512d z9 = _mm512_add_pd(z0, z4);
        const __m512d z17 = _mm512_sub_pd(z1, z5);
        const __m512d z18 = _mm512_add_pd(z1, z5);
        const __m512d z10 = _mm512_sub_pd(z2, z6);
        const __m512d z11 = _mm512_add_pd(z2, z6);
        const __m512d z12 = _mm512_sub_pd(z9, z11);
        const __m512d z13 = _mm512_add_pd(z9, z11);
        const __m512d z15 = _mm512_fnmadd_pd(_ZW0_s, _mm512_permute_pd(z10, 0x55), z8);
        const __m512d z16 = _mm512_fmadd_pd(_ZW0_s, _mm512_permute_pd(z10, 0x55), z8);
        const __m512d z19 = _mm512_sub_pd(z3, z7);
        const __m512d z20 = _mm512_add_pd(z3, z7);
        const __m512d z24 = _mm512_fnmadd_pd(_ZW0_s, _mm512_permute_pd(z19, 0x55), z17);
        const __m512d z25 = _mm512_fmadd_pd(_ZW0_s, _mm512_permute_pd(z19, 0x55), z17);
        const __m512d z21 = _mm512_sub_pd(z18, z20);
        const __m512d z35 = _mm512_xor_pd(_mm512_permute_pd(z24, 0x55), _M_RE);
        const __m512d z22 = _mm512_add_pd(z18, z20);
        const __m512d z26 = _mm512_sub_pd(z13, z22);
        const __m512d z27 = _mm512_add_pd(z13, z22);
        const __m512d z33 = _mm512_fnmadd_pd(_ZW0_s, _mm512_permute_pd(z21, 0x55), z12);
        const __m512d z34 = _mm512_fmadd_pd(_ZW0_s, _mm512_permute_pd(z21, 0x55), z12);
        const __m512d z29 = _mm512_fmadd_pd(_ZW0_s, _mm512_permute_pd(z25, 0x55), z25);
        const __m512d z30 = _mm512_fnmadd_pd(_mm512_set1_pd(0.70710678118654757), z29, z16);
        const __m512d z31 = _mm512_fmadd_pd(_mm512_set1_pd(0.70710678118654757), z29, z16);
        const __m512d z36 = _mm512_sub_pd(z35, z24);
        const __m512d z37 = _mm512_fnmadd_pd(_mm512_set1_pd(0.70710678118654757), z36, z15);
        const __m512d z38 = _mm512_fmadd_pd(_mm512_set1_pd(0.70710678118654757), z36, z15);
        _mm512_storeu_pd(&S[128], z27);
        _mm512_storeu_pd(&S[136], z31);
        _mm512_storeu_pd(&S[144], z34);
        _mm512_storeu_pd(&S[152], z38);
        _mm512_storeu_pd(&S[160], z26);
        _mm512_storeu_pd(&S[168], z30);
        _mm512_storeu_pd(&S[176], z33);
        _mm512_storeu_pd(&S[184], z37);
        }
        { /* PASS 1a.3: vectors {a*4+3} -> S[24..31] */
        const __m512d z0 = _mm512_loadu_pd(&zin[2*((size_t)k*Gs + 12)]);
        const __m512d z1 = _mm512_loadu_pd(&zin[2*((size_t)k*Gs + 28)]);
        const __m512d z2 = _mm512_loadu_pd(&zin[2*((size_t)k*Gs + 44)]);
        const __m512d z3 = _mm512_loadu_pd(&zin[2*((size_t)k*Gs + 60)]);
        const __m512d z4 = _mm512_loadu_pd(&zin[2*((size_t)k*Gs + 76)]);
        const __m512d z5 = _mm512_loadu_pd(&zin[2*((size_t)k*Gs + 92)]);
        const __m512d z6 = _mm512_loadu_pd(&zin[2*((size_t)k*Gs + 108)]);
        const __m512d z7 = _mm512_loadu_pd(&zin[2*((size_t)k*Gs + 124)]);
        const __m512d z8 = _mm512_sub_pd(z0, z4);
        const __m512d z9 = _mm512_add_pd(z0, z4);
        const __m512d z17 = _mm512_sub_pd(z1, z5);
        const __m512d z18 = _mm512_add_pd(z1, z5);
        const __m512d z10 = _mm512_sub_pd(z2, z6);
        const __m512d z11 = _mm512_add_pd(z2, z6);
        const __m512d z12 = _mm512_sub_pd(z9, z11);
        const __m512d z13 = _mm512_add_pd(z9, z11);
        const __m512d z15 = _mm512_fnmadd_pd(_ZW0_s, _mm512_permute_pd(z10, 0x55), z8);
        const __m512d z16 = _mm512_fmadd_pd(_ZW0_s, _mm512_permute_pd(z10, 0x55), z8);
        const __m512d z19 = _mm512_sub_pd(z3, z7);
        const __m512d z20 = _mm512_add_pd(z3, z7);
        const __m512d z24 = _mm512_fnmadd_pd(_ZW0_s, _mm512_permute_pd(z19, 0x55), z17);
        const __m512d z25 = _mm512_fmadd_pd(_ZW0_s, _mm512_permute_pd(z19, 0x55), z17);
        const __m512d z21 = _mm512_sub_pd(z18, z20);
        const __m512d z35 = _mm512_xor_pd(_mm512_permute_pd(z24, 0x55), _M_RE);
        const __m512d z22 = _mm512_add_pd(z18, z20);
        const __m512d z26 = _mm512_sub_pd(z13, z22);
        const __m512d z27 = _mm512_add_pd(z13, z22);
        const __m512d z33 = _mm512_fnmadd_pd(_ZW0_s, _mm512_permute_pd(z21, 0x55), z12);
        const __m512d z34 = _mm512_fmadd_pd(_ZW0_s, _mm512_permute_pd(z21, 0x55), z12);
        const __m512d z29 = _mm512_fmadd_pd(_ZW0_s, _mm512_permute_pd(z25, 0x55), z25);
        const __m512d z30 = _mm512_fnmadd_pd(_mm512_set1_pd(0.70710678118654757), z29, z16);
        const __m512d z31 = _mm512_fmadd_pd(_mm512_set1_pd(0.70710678118654757), z29, z16);
        const __m512d z36 = _mm512_sub_pd(z35, z24);
        const __m512d z37 = _mm512_fnmadd_pd(_mm512_set1_pd(0.70710678118654757), z36, z15);
        const __m512d z38 = _mm512_fmadd_pd(_mm512_set1_pd(0.70710678118654757), z36, z15);
        _mm512_storeu_pd(&S[192], z27);
        _mm512_storeu_pd(&S[200], z31);
        _mm512_storeu_pd(&S[208], z34);
        _mm512_storeu_pd(&S[216], z38);
        _mm512_storeu_pd(&S[224], z26);
        _mm512_storeu_pd(&S[232], z30);
        _mm512_storeu_pd(&S[240], z33);
        _mm512_storeu_pd(&S[248], z37);
        }
        { /* PASS 1b.0 + stage 2: S[i*8+0] -> X[0 + 8*k' + 32*k2], lanes 8 apart */
        const __m512d z0 = _mm512_loadu_pd(&S[0]);
        const __m512d z1 = _mm512_loadu_pd(&S[64]);
        const __m512d z2 = _mm512_loadu_pd(&S[128]);
        const __m512d z3 = _mm512_loadu_pd(&S[192]);
        const __m512d z4 = _mm512_sub_pd(z0, z2);
        const __m512d z5 = _mm512_add_pd(z0, z2);
        const __m512d z6 = _mm512_sub_pd(z1, z3);
        const __m512d z7 = _mm512_add_pd(z1, z3);
        const __m512d z8 = _mm512_sub_pd(z5, z7);
        const __m512d z9 = _mm512_add_pd(z5, z7);
        const __m512d z11 = _mm512_fnmadd_pd(_ZW0_s, _mm512_permute_pd(z6, 0x55), z4);
        const __m512d z12 = _mm512_fmadd_pd(_ZW0_s, _mm512_permute_pd(z6, 0x55), z4);
        const __m512d z14 = _mm512_shuffle_f64x2(z9, z12, 0xDD);
        const __m512d z16 = _mm512_shuffle_f64x2(z8, z11, 0xDD);
        const __m512d z13 = _mm512_shuffle_f64x2(z9, z12, 0x88);
        const __m512d z15 = _mm512_shuffle_f64x2(z8, z11, 0x88);
        const __m512d z19 = _mm512_shuffle_f64x2(z14, z16, 0x88);
        const __m512d z20 = _mm512_shuffle_f64x2(z14, z16, 0xDD);
        const __m512d z18 = _mm512_shuffle_f64x2(z13, z15, 0xDD);
        const __m512d z21 = _mm512_fmadd_pd(_ZW1_c, z19, _mm512_mul_pd(_ZW1_s, _mm512_permute_pd(z19, 0x55)));
        const __m512d z23 = _mm512_fmadd_pd(_ZW2_c, z20, _mm512_mul_pd(_ZW2_s, _mm512_permute_pd(z20, 0x55)));
        const __m512d z17 = _mm512_shuffle_f64x2(z13, z15, 0x88);
        const __m512d z22 = _mm512_fmadd_pd(_ZW3_c, z18, _mm512_mul_pd(_ZW3_s, _mm512_permute_pd(z18, 0x55)));
        const __m512d z26 = _mm512_sub_pd(z21, z23);
        const __m512d z24 = _mm512_sub_pd(z17, z22);
        const __m512d z25 = _mm512_add_pd(z17, z22);
        const __m512d z27 = _mm512_add_pd(z21, z23);
        const __m512d z28 = _mm512_sub_pd(z25, z27);
        const __m512d z29 = _mm512_add_pd(z25, z27);
        const __m512d z31 = _mm512_fnmadd_pd(_ZW0_s, _mm512_permute_pd(z26, 0x55), z24);
        const __m512d z32 = _mm512_fmadd_pd(_ZW0_s, _mm512_permute_pd(z26, 0x55), z24);
        _mm_storeu_pd(&zout[2*((size_t)k*OGs + 0)], _mm512_castpd512_pd128(z29));
        _mm_storeu_pd(&zout[2*((size_t)k*OGs + 8)], _mm512_extractf64x2_pd(z29, 1));
        _mm_storeu_pd(&zout[2*((size_t)k*OGs + 16)], _mm512_extractf64x2_pd(z29, 2));
        _mm_storeu_pd(&zout[2*((size_t)k*OGs + 24)], _mm512_extractf64x2_pd(z29, 3));
        _mm_storeu_pd(&zout[2*((size_t)k*OGs + 32)], _mm512_castpd512_pd128(z32));
        _mm_storeu_pd(&zout[2*((size_t)k*OGs + 40)], _mm512_extractf64x2_pd(z32, 1));
        _mm_storeu_pd(&zout[2*((size_t)k*OGs + 48)], _mm512_extractf64x2_pd(z32, 2));
        _mm_storeu_pd(&zout[2*((size_t)k*OGs + 56)], _mm512_extractf64x2_pd(z32, 3));
        _mm_storeu_pd(&zout[2*((size_t)k*OGs + 64)], _mm512_castpd512_pd128(z28));
        _mm_storeu_pd(&zout[2*((size_t)k*OGs + 72)], _mm512_extractf64x2_pd(z28, 1));
        _mm_storeu_pd(&zout[2*((size_t)k*OGs + 80)], _mm512_extractf64x2_pd(z28, 2));
        _mm_storeu_pd(&zout[2*((size_t)k*OGs + 88)], _mm512_extractf64x2_pd(z28, 3));
        _mm_storeu_pd(&zout[2*((size_t)k*OGs + 96)], _mm512_castpd512_pd128(z31));
        _mm_storeu_pd(&zout[2*((size_t)k*OGs + 104)], _mm512_extractf64x2_pd(z31, 1));
        _mm_storeu_pd(&zout[2*((size_t)k*OGs + 112)], _mm512_extractf64x2_pd(z31, 2));
        _mm_storeu_pd(&zout[2*((size_t)k*OGs + 120)], _mm512_extractf64x2_pd(z31, 3));
        }
        { /* PASS 1b.1 + stage 2: S[i*8+1] -> X[1 + 8*k' + 32*k2], lanes 8 apart */
        const __m512d z0 = _mm512_loadu_pd(&S[8]);
        const __m512d z1 = _mm512_loadu_pd(&S[72]);
        const __m512d z2 = _mm512_loadu_pd(&S[136]);
        const __m512d z3 = _mm512_loadu_pd(&S[200]);
        const __m512d z4 = _mm512_fmadd_pd(_ZW4_c, z1, _mm512_mul_pd(_ZW4_s, _mm512_permute_pd(z1, 0x55)));
        const __m512d z5 = _mm512_fmadd_pd(_ZW5_c, z2, _mm512_mul_pd(_ZW5_s, _mm512_permute_pd(z2, 0x55)));
        const __m512d z7 = _mm512_sub_pd(z0, z5);
        const __m512d z8 = _mm512_add_pd(z0, z5);
        const __m512d z6 = _mm512_fmadd_pd(_ZW6_c, z3, _mm512_mul_pd(_ZW6_s, _mm512_permute_pd(z3, 0x55)));
        const __m512d z9 = _mm512_sub_pd(z4, z6);
        const __m512d z10 = _mm512_add_pd(z4, z6);
        const __m512d z11 = _mm512_sub_pd(z8, z10);
        const __m512d z12 = _mm512_add_pd(z8, z10);
        const __m512d z14 = _mm512_fnmadd_pd(_ZW0_s, _mm512_permute_pd(z9, 0x55), z7);
        const __m512d z15 = _mm512_fmadd_pd(_ZW0_s, _mm512_permute_pd(z9, 0x55), z7);
        const __m512d z17 = _mm512_shuffle_f64x2(z12, z15, 0xDD);
        const __m512d z19 = _mm512_shuffle_f64x2(z11, z14, 0xDD);
        const __m512d z16 = _mm512_shuffle_f64x2(z12, z15, 0x88);
        const __m512d z18 = _mm512_shuffle_f64x2(z11, z14, 0x88);
        const __m512d z22 = _mm512_shuffle_f64x2(z17, z19, 0x88);
        const __m512d z23 = _mm512_shuffle_f64x2(z17, z19, 0xDD);
        const __m512d z21 = _mm512_shuffle_f64x2(z16, z18, 0xDD);
        const __m512d z24 = _mm512_fmadd_pd(_ZW7_c, z22, _mm512_mul_pd(_ZW7_s, _mm512_permute_pd(z22, 0x55)));
        const __m512d z26 = _mm512_fmadd_pd(_ZW8_c, z23, _mm512_mul_pd(_ZW8_s, _mm512_permute_pd(z23, 0x55)));
        const __m512d z20 = _mm512_shuffle_f64x2(z16, z18, 0x88);
        const __m512d z25 = _mm512_fmadd_pd(_ZW9_c, z21, _mm512_mul_pd(_ZW9_s, _mm512_permute_pd(z21, 0x55)));
        const __m512d z29 = _mm512_sub_pd(z24, z26);
        const __m512d z27 = _mm512_sub_pd(z20, z25);
        const __m512d z28 = _mm512_add_pd(z20, z25);
        const __m512d z30 = _mm512_add_pd(z24, z26);
        const __m512d z31 = _mm512_sub_pd(z28, z30);
        const __m512d z32 = _mm512_add_pd(z28, z30);
        const __m512d z34 = _mm512_fnmadd_pd(_ZW0_s, _mm512_permute_pd(z29, 0x55), z27);
        const __m512d z35 = _mm512_fmadd_pd(_ZW0_s, _mm512_permute_pd(z29, 0x55), z27);
        _mm_storeu_pd(&zout[2*((size_t)k*OGs + 1)], _mm512_castpd512_pd128(z32));
        _mm_storeu_pd(&zout[2*((size_t)k*OGs + 9)], _mm512_extractf64x2_pd(z32, 1));
        _mm_storeu_pd(&zout[2*((size_t)k*OGs + 17)], _mm512_extractf64x2_pd(z32, 2));
        _mm_storeu_pd(&zout[2*((size_t)k*OGs + 25)], _mm512_extractf64x2_pd(z32, 3));
        _mm_storeu_pd(&zout[2*((size_t)k*OGs + 33)], _mm512_castpd512_pd128(z35));
        _mm_storeu_pd(&zout[2*((size_t)k*OGs + 41)], _mm512_extractf64x2_pd(z35, 1));
        _mm_storeu_pd(&zout[2*((size_t)k*OGs + 49)], _mm512_extractf64x2_pd(z35, 2));
        _mm_storeu_pd(&zout[2*((size_t)k*OGs + 57)], _mm512_extractf64x2_pd(z35, 3));
        _mm_storeu_pd(&zout[2*((size_t)k*OGs + 65)], _mm512_castpd512_pd128(z31));
        _mm_storeu_pd(&zout[2*((size_t)k*OGs + 73)], _mm512_extractf64x2_pd(z31, 1));
        _mm_storeu_pd(&zout[2*((size_t)k*OGs + 81)], _mm512_extractf64x2_pd(z31, 2));
        _mm_storeu_pd(&zout[2*((size_t)k*OGs + 89)], _mm512_extractf64x2_pd(z31, 3));
        _mm_storeu_pd(&zout[2*((size_t)k*OGs + 97)], _mm512_castpd512_pd128(z34));
        _mm_storeu_pd(&zout[2*((size_t)k*OGs + 105)], _mm512_extractf64x2_pd(z34, 1));
        _mm_storeu_pd(&zout[2*((size_t)k*OGs + 113)], _mm512_extractf64x2_pd(z34, 2));
        _mm_storeu_pd(&zout[2*((size_t)k*OGs + 121)], _mm512_extractf64x2_pd(z34, 3));
        }
        { /* PASS 1b.2 + stage 2: S[i*8+2] -> X[2 + 8*k' + 32*k2], lanes 8 apart */
        const __m512d z0 = _mm512_loadu_pd(&S[16]);
        const __m512d z1 = _mm512_loadu_pd(&S[80]);
        const __m512d z2 = _mm512_loadu_pd(&S[144]);
        const __m512d z3 = _mm512_loadu_pd(&S[208]);
        const __m512d z4 = _mm512_fmadd_pd(_ZW5_c, z1, _mm512_mul_pd(_ZW5_s, _mm512_permute_pd(z1, 0x55)));
        const __m512d z5 = _mm512_fmadd_pd(_ZW10_c, z2, _mm512_mul_pd(_ZW10_s, _mm512_permute_pd(z2, 0x55)));
        const __m512d z7 = _mm512_sub_pd(z0, z5);
        const __m512d z8 = _mm512_add_pd(z0, z5);
        const __m512d z6 = _mm512_fmadd_pd(_ZW11_c, z3, _mm512_mul_pd(_ZW11_s, _mm512_permute_pd(z3, 0x55)));
        const __m512d z9 = _mm512_sub_pd(z4, z6);
        const __m512d z10 = _mm512_add_pd(z4, z6);
        const __m512d z11 = _mm512_sub_pd(z8, z10);
        const __m512d z12 = _mm512_add_pd(z8, z10);
        const __m512d z14 = _mm512_fnmadd_pd(_ZW0_s, _mm512_permute_pd(z9, 0x55), z7);
        const __m512d z15 = _mm512_fmadd_pd(_ZW0_s, _mm512_permute_pd(z9, 0x55), z7);
        const __m512d z17 = _mm512_shuffle_f64x2(z12, z15, 0xDD);
        const __m512d z19 = _mm512_shuffle_f64x2(z11, z14, 0xDD);
        const __m512d z16 = _mm512_shuffle_f64x2(z12, z15, 0x88);
        const __m512d z18 = _mm512_shuffle_f64x2(z11, z14, 0x88);
        const __m512d z22 = _mm512_shuffle_f64x2(z17, z19, 0x88);
        const __m512d z23 = _mm512_shuffle_f64x2(z17, z19, 0xDD);
        const __m512d z21 = _mm512_shuffle_f64x2(z16, z18, 0xDD);
        const __m512d z24 = _mm512_fmadd_pd(_ZW12_c, z22, _mm512_mul_pd(_ZW12_s, _mm512_permute_pd(z22, 0x55)));
        const __m512d z26 = _mm512_fmadd_pd(_ZW13_c, z23, _mm512_mul_pd(_ZW13_s, _mm512_permute_pd(z23, 0x55)));
        const __m512d z20 = _mm512_shuffle_f64x2(z16, z18, 0x88);
        const __m512d z25 = _mm512_fmadd_pd(_ZW14_c, z21, _mm512_mul_pd(_ZW14_s, _mm512_permute_pd(z21, 0x55)));
        const __m512d z29 = _mm512_sub_pd(z24, z26);
        const __m512d z27 = _mm512_sub_pd(z20, z25);
        const __m512d z28 = _mm512_add_pd(z20, z25);
        const __m512d z30 = _mm512_add_pd(z24, z26);
        const __m512d z31 = _mm512_sub_pd(z28, z30);
        const __m512d z32 = _mm512_add_pd(z28, z30);
        const __m512d z34 = _mm512_fnmadd_pd(_ZW0_s, _mm512_permute_pd(z29, 0x55), z27);
        const __m512d z35 = _mm512_fmadd_pd(_ZW0_s, _mm512_permute_pd(z29, 0x55), z27);
        _mm_storeu_pd(&zout[2*((size_t)k*OGs + 2)], _mm512_castpd512_pd128(z32));
        _mm_storeu_pd(&zout[2*((size_t)k*OGs + 10)], _mm512_extractf64x2_pd(z32, 1));
        _mm_storeu_pd(&zout[2*((size_t)k*OGs + 18)], _mm512_extractf64x2_pd(z32, 2));
        _mm_storeu_pd(&zout[2*((size_t)k*OGs + 26)], _mm512_extractf64x2_pd(z32, 3));
        _mm_storeu_pd(&zout[2*((size_t)k*OGs + 34)], _mm512_castpd512_pd128(z35));
        _mm_storeu_pd(&zout[2*((size_t)k*OGs + 42)], _mm512_extractf64x2_pd(z35, 1));
        _mm_storeu_pd(&zout[2*((size_t)k*OGs + 50)], _mm512_extractf64x2_pd(z35, 2));
        _mm_storeu_pd(&zout[2*((size_t)k*OGs + 58)], _mm512_extractf64x2_pd(z35, 3));
        _mm_storeu_pd(&zout[2*((size_t)k*OGs + 66)], _mm512_castpd512_pd128(z31));
        _mm_storeu_pd(&zout[2*((size_t)k*OGs + 74)], _mm512_extractf64x2_pd(z31, 1));
        _mm_storeu_pd(&zout[2*((size_t)k*OGs + 82)], _mm512_extractf64x2_pd(z31, 2));
        _mm_storeu_pd(&zout[2*((size_t)k*OGs + 90)], _mm512_extractf64x2_pd(z31, 3));
        _mm_storeu_pd(&zout[2*((size_t)k*OGs + 98)], _mm512_castpd512_pd128(z34));
        _mm_storeu_pd(&zout[2*((size_t)k*OGs + 106)], _mm512_extractf64x2_pd(z34, 1));
        _mm_storeu_pd(&zout[2*((size_t)k*OGs + 114)], _mm512_extractf64x2_pd(z34, 2));
        _mm_storeu_pd(&zout[2*((size_t)k*OGs + 122)], _mm512_extractf64x2_pd(z34, 3));
        }
        { /* PASS 1b.3 + stage 2: S[i*8+3] -> X[3 + 8*k' + 32*k2], lanes 8 apart */
        const __m512d z0 = _mm512_loadu_pd(&S[24]);
        const __m512d z1 = _mm512_loadu_pd(&S[88]);
        const __m512d z2 = _mm512_loadu_pd(&S[152]);
        const __m512d z3 = _mm512_loadu_pd(&S[216]);
        const __m512d z4 = _mm512_fmadd_pd(_ZW6_c, z1, _mm512_mul_pd(_ZW6_s, _mm512_permute_pd(z1, 0x55)));
        const __m512d z5 = _mm512_fmadd_pd(_ZW11_c, z2, _mm512_mul_pd(_ZW11_s, _mm512_permute_pd(z2, 0x55)));
        const __m512d z7 = _mm512_sub_pd(z0, z5);
        const __m512d z8 = _mm512_add_pd(z0, z5);
        const __m512d z6 = _mm512_fmadd_pd(_ZW15_c, z3, _mm512_mul_pd(_ZW15_s, _mm512_permute_pd(z3, 0x55)));
        const __m512d z9 = _mm512_sub_pd(z4, z6);
        const __m512d z10 = _mm512_add_pd(z4, z6);
        const __m512d z11 = _mm512_sub_pd(z8, z10);
        const __m512d z12 = _mm512_add_pd(z8, z10);
        const __m512d z14 = _mm512_fnmadd_pd(_ZW0_s, _mm512_permute_pd(z9, 0x55), z7);
        const __m512d z15 = _mm512_fmadd_pd(_ZW0_s, _mm512_permute_pd(z9, 0x55), z7);
        const __m512d z17 = _mm512_shuffle_f64x2(z12, z15, 0xDD);
        const __m512d z19 = _mm512_shuffle_f64x2(z11, z14, 0xDD);
        const __m512d z16 = _mm512_shuffle_f64x2(z12, z15, 0x88);
        const __m512d z18 = _mm512_shuffle_f64x2(z11, z14, 0x88);
        const __m512d z22 = _mm512_shuffle_f64x2(z17, z19, 0x88);
        const __m512d z23 = _mm512_shuffle_f64x2(z17, z19, 0xDD);
        const __m512d z21 = _mm512_shuffle_f64x2(z16, z18, 0xDD);
        const __m512d z24 = _mm512_fmadd_pd(_ZW16_c, z22, _mm512_mul_pd(_ZW16_s, _mm512_permute_pd(z22, 0x55)));
        const __m512d z26 = _mm512_fmadd_pd(_ZW17_c, z23, _mm512_mul_pd(_ZW17_s, _mm512_permute_pd(z23, 0x55)));
        const __m512d z20 = _mm512_shuffle_f64x2(z16, z18, 0x88);
        const __m512d z25 = _mm512_fmadd_pd(_ZW18_c, z21, _mm512_mul_pd(_ZW18_s, _mm512_permute_pd(z21, 0x55)));
        const __m512d z29 = _mm512_sub_pd(z24, z26);
        const __m512d z27 = _mm512_sub_pd(z20, z25);
        const __m512d z28 = _mm512_add_pd(z20, z25);
        const __m512d z30 = _mm512_add_pd(z24, z26);
        const __m512d z31 = _mm512_sub_pd(z28, z30);
        const __m512d z32 = _mm512_add_pd(z28, z30);
        const __m512d z34 = _mm512_fnmadd_pd(_ZW0_s, _mm512_permute_pd(z29, 0x55), z27);
        const __m512d z35 = _mm512_fmadd_pd(_ZW0_s, _mm512_permute_pd(z29, 0x55), z27);
        _mm_storeu_pd(&zout[2*((size_t)k*OGs + 3)], _mm512_castpd512_pd128(z32));
        _mm_storeu_pd(&zout[2*((size_t)k*OGs + 11)], _mm512_extractf64x2_pd(z32, 1));
        _mm_storeu_pd(&zout[2*((size_t)k*OGs + 19)], _mm512_extractf64x2_pd(z32, 2));
        _mm_storeu_pd(&zout[2*((size_t)k*OGs + 27)], _mm512_extractf64x2_pd(z32, 3));
        _mm_storeu_pd(&zout[2*((size_t)k*OGs + 35)], _mm512_castpd512_pd128(z35));
        _mm_storeu_pd(&zout[2*((size_t)k*OGs + 43)], _mm512_extractf64x2_pd(z35, 1));
        _mm_storeu_pd(&zout[2*((size_t)k*OGs + 51)], _mm512_extractf64x2_pd(z35, 2));
        _mm_storeu_pd(&zout[2*((size_t)k*OGs + 59)], _mm512_extractf64x2_pd(z35, 3));
        _mm_storeu_pd(&zout[2*((size_t)k*OGs + 67)], _mm512_castpd512_pd128(z31));
        _mm_storeu_pd(&zout[2*((size_t)k*OGs + 75)], _mm512_extractf64x2_pd(z31, 1));
        _mm_storeu_pd(&zout[2*((size_t)k*OGs + 83)], _mm512_extractf64x2_pd(z31, 2));
        _mm_storeu_pd(&zout[2*((size_t)k*OGs + 91)], _mm512_extractf64x2_pd(z31, 3));
        _mm_storeu_pd(&zout[2*((size_t)k*OGs + 99)], _mm512_castpd512_pd128(z34));
        _mm_storeu_pd(&zout[2*((size_t)k*OGs + 107)], _mm512_extractf64x2_pd(z34, 1));
        _mm_storeu_pd(&zout[2*((size_t)k*OGs + 115)], _mm512_extractf64x2_pd(z34, 2));
        _mm_storeu_pd(&zout[2*((size_t)k*OGs + 123)], _mm512_extractf64x2_pd(z34, 3));
        }
        { /* PASS 1b.4 + stage 2: S[i*8+4] -> X[4 + 8*k' + 32*k2], lanes 8 apart */
        const __m512d z0 = _mm512_loadu_pd(&S[32]);
        const __m512d z1 = _mm512_loadu_pd(&S[96]);
        const __m512d z2 = _mm512_loadu_pd(&S[160]);
        const __m512d z3 = _mm512_loadu_pd(&S[224]);
        const __m512d z4 = _mm512_fmadd_pd(_ZW10_c, z1, _mm512_mul_pd(_ZW10_s, _mm512_permute_pd(z1, 0x55)));
        const __m512d z7 = _mm512_fnmadd_pd(_ZW0_s, _mm512_permute_pd(z2, 0x55), z0);
        const __m512d z8 = _mm512_fmadd_pd(_ZW0_s, _mm512_permute_pd(z2, 0x55), z0);
        const __m512d z6 = _mm512_fmadd_pd(_ZW19_c, z3, _mm512_mul_pd(_ZW19_s, _mm512_permute_pd(z3, 0x55)));
        const __m512d z9 = _mm512_sub_pd(z4, z6);
        const __m512d z10 = _mm512_add_pd(z4, z6);
        const __m512d z11 = _mm512_sub_pd(z8, z10);
        const __m512d z12 = _mm512_add_pd(z8, z10);
        const __m512d z14 = _mm512_fnmadd_pd(_ZW0_s, _mm512_permute_pd(z9, 0x55), z7);
        const __m512d z15 = _mm512_fmadd_pd(_ZW0_s, _mm512_permute_pd(z9, 0x55), z7);
        const __m512d z17 = _mm512_shuffle_f64x2(z12, z15, 0xDD);
        const __m512d z19 = _mm512_shuffle_f64x2(z11, z14, 0xDD);
        const __m512d z16 = _mm512_shuffle_f64x2(z12, z15, 0x88);
        const __m512d z18 = _mm512_shuffle_f64x2(z11, z14, 0x88);
        const __m512d z22 = _mm512_shuffle_f64x2(z17, z19, 0x88);
        const __m512d z23 = _mm512_shuffle_f64x2(z17, z19, 0xDD);
        const __m512d z21 = _mm512_shuffle_f64x2(z16, z18, 0xDD);
        const __m512d z24 = _mm512_fmadd_pd(_ZW20_c, z22, _mm512_mul_pd(_ZW20_s, _mm512_permute_pd(z22, 0x55)));
        const __m512d z26 = _mm512_fmadd_pd(_ZW21_c, z23, _mm512_mul_pd(_ZW21_s, _mm512_permute_pd(z23, 0x55)));
        const __m512d z20 = _mm512_shuffle_f64x2(z16, z18, 0x88);
        const __m512d z25 = _mm512_fmadd_pd(_ZW22_c, z21, _mm512_mul_pd(_ZW22_s, _mm512_permute_pd(z21, 0x55)));
        const __m512d z29 = _mm512_sub_pd(z24, z26);
        const __m512d z27 = _mm512_sub_pd(z20, z25);
        const __m512d z28 = _mm512_add_pd(z20, z25);
        const __m512d z30 = _mm512_add_pd(z24, z26);
        const __m512d z31 = _mm512_sub_pd(z28, z30);
        const __m512d z32 = _mm512_add_pd(z28, z30);
        const __m512d z34 = _mm512_fnmadd_pd(_ZW0_s, _mm512_permute_pd(z29, 0x55), z27);
        const __m512d z35 = _mm512_fmadd_pd(_ZW0_s, _mm512_permute_pd(z29, 0x55), z27);
        _mm_storeu_pd(&zout[2*((size_t)k*OGs + 4)], _mm512_castpd512_pd128(z32));
        _mm_storeu_pd(&zout[2*((size_t)k*OGs + 12)], _mm512_extractf64x2_pd(z32, 1));
        _mm_storeu_pd(&zout[2*((size_t)k*OGs + 20)], _mm512_extractf64x2_pd(z32, 2));
        _mm_storeu_pd(&zout[2*((size_t)k*OGs + 28)], _mm512_extractf64x2_pd(z32, 3));
        _mm_storeu_pd(&zout[2*((size_t)k*OGs + 36)], _mm512_castpd512_pd128(z35));
        _mm_storeu_pd(&zout[2*((size_t)k*OGs + 44)], _mm512_extractf64x2_pd(z35, 1));
        _mm_storeu_pd(&zout[2*((size_t)k*OGs + 52)], _mm512_extractf64x2_pd(z35, 2));
        _mm_storeu_pd(&zout[2*((size_t)k*OGs + 60)], _mm512_extractf64x2_pd(z35, 3));
        _mm_storeu_pd(&zout[2*((size_t)k*OGs + 68)], _mm512_castpd512_pd128(z31));
        _mm_storeu_pd(&zout[2*((size_t)k*OGs + 76)], _mm512_extractf64x2_pd(z31, 1));
        _mm_storeu_pd(&zout[2*((size_t)k*OGs + 84)], _mm512_extractf64x2_pd(z31, 2));
        _mm_storeu_pd(&zout[2*((size_t)k*OGs + 92)], _mm512_extractf64x2_pd(z31, 3));
        _mm_storeu_pd(&zout[2*((size_t)k*OGs + 100)], _mm512_castpd512_pd128(z34));
        _mm_storeu_pd(&zout[2*((size_t)k*OGs + 108)], _mm512_extractf64x2_pd(z34, 1));
        _mm_storeu_pd(&zout[2*((size_t)k*OGs + 116)], _mm512_extractf64x2_pd(z34, 2));
        _mm_storeu_pd(&zout[2*((size_t)k*OGs + 124)], _mm512_extractf64x2_pd(z34, 3));
        }
        { /* PASS 1b.5 + stage 2: S[i*8+5] -> X[5 + 8*k' + 32*k2], lanes 8 apart */
        const __m512d z0 = _mm512_loadu_pd(&S[40]);
        const __m512d z1 = _mm512_loadu_pd(&S[104]);
        const __m512d z2 = _mm512_loadu_pd(&S[168]);
        const __m512d z3 = _mm512_loadu_pd(&S[232]);
        const __m512d z4 = _mm512_fmadd_pd(_ZW23_c, z1, _mm512_mul_pd(_ZW23_s, _mm512_permute_pd(z1, 0x55)));
        const __m512d z5 = _mm512_fmadd_pd(_ZW24_c, z2, _mm512_mul_pd(_ZW24_s, _mm512_permute_pd(z2, 0x55)));
        const __m512d z7 = _mm512_sub_pd(z0, z5);
        const __m512d z8 = _mm512_add_pd(z0, z5);
        const __m512d z6 = _mm512_fmadd_pd(_ZW25_c, z3, _mm512_mul_pd(_ZW25_s, _mm512_permute_pd(z3, 0x55)));
        const __m512d z9 = _mm512_sub_pd(z4, z6);
        const __m512d z10 = _mm512_add_pd(z4, z6);
        const __m512d z11 = _mm512_sub_pd(z8, z10);
        const __m512d z12 = _mm512_add_pd(z8, z10);
        const __m512d z14 = _mm512_fnmadd_pd(_ZW0_s, _mm512_permute_pd(z9, 0x55), z7);
        const __m512d z15 = _mm512_fmadd_pd(_ZW0_s, _mm512_permute_pd(z9, 0x55), z7);
        const __m512d z17 = _mm512_shuffle_f64x2(z12, z15, 0xDD);
        const __m512d z19 = _mm512_shuffle_f64x2(z11, z14, 0xDD);
        const __m512d z16 = _mm512_shuffle_f64x2(z12, z15, 0x88);
        const __m512d z18 = _mm512_shuffle_f64x2(z11, z14, 0x88);
        const __m512d z22 = _mm512_shuffle_f64x2(z17, z19, 0x88);
        const __m512d z23 = _mm512_shuffle_f64x2(z17, z19, 0xDD);
        const __m512d z21 = _mm512_shuffle_f64x2(z16, z18, 0xDD);
        const __m512d z24 = _mm512_fmadd_pd(_ZW26_c, z22, _mm512_mul_pd(_ZW26_s, _mm512_permute_pd(z22, 0x55)));
        const __m512d z26 = _mm512_fmadd_pd(_ZW27_c, z23, _mm512_mul_pd(_ZW27_s, _mm512_permute_pd(z23, 0x55)));
        const __m512d z20 = _mm512_shuffle_f64x2(z16, z18, 0x88);
        const __m512d z25 = _mm512_fmadd_pd(_ZW28_c, z21, _mm512_mul_pd(_ZW28_s, _mm512_permute_pd(z21, 0x55)));
        const __m512d z29 = _mm512_sub_pd(z24, z26);
        const __m512d z27 = _mm512_sub_pd(z20, z25);
        const __m512d z28 = _mm512_add_pd(z20, z25);
        const __m512d z30 = _mm512_add_pd(z24, z26);
        const __m512d z31 = _mm512_sub_pd(z28, z30);
        const __m512d z32 = _mm512_add_pd(z28, z30);
        const __m512d z34 = _mm512_fnmadd_pd(_ZW0_s, _mm512_permute_pd(z29, 0x55), z27);
        const __m512d z35 = _mm512_fmadd_pd(_ZW0_s, _mm512_permute_pd(z29, 0x55), z27);
        _mm_storeu_pd(&zout[2*((size_t)k*OGs + 5)], _mm512_castpd512_pd128(z32));
        _mm_storeu_pd(&zout[2*((size_t)k*OGs + 13)], _mm512_extractf64x2_pd(z32, 1));
        _mm_storeu_pd(&zout[2*((size_t)k*OGs + 21)], _mm512_extractf64x2_pd(z32, 2));
        _mm_storeu_pd(&zout[2*((size_t)k*OGs + 29)], _mm512_extractf64x2_pd(z32, 3));
        _mm_storeu_pd(&zout[2*((size_t)k*OGs + 37)], _mm512_castpd512_pd128(z35));
        _mm_storeu_pd(&zout[2*((size_t)k*OGs + 45)], _mm512_extractf64x2_pd(z35, 1));
        _mm_storeu_pd(&zout[2*((size_t)k*OGs + 53)], _mm512_extractf64x2_pd(z35, 2));
        _mm_storeu_pd(&zout[2*((size_t)k*OGs + 61)], _mm512_extractf64x2_pd(z35, 3));
        _mm_storeu_pd(&zout[2*((size_t)k*OGs + 69)], _mm512_castpd512_pd128(z31));
        _mm_storeu_pd(&zout[2*((size_t)k*OGs + 77)], _mm512_extractf64x2_pd(z31, 1));
        _mm_storeu_pd(&zout[2*((size_t)k*OGs + 85)], _mm512_extractf64x2_pd(z31, 2));
        _mm_storeu_pd(&zout[2*((size_t)k*OGs + 93)], _mm512_extractf64x2_pd(z31, 3));
        _mm_storeu_pd(&zout[2*((size_t)k*OGs + 101)], _mm512_castpd512_pd128(z34));
        _mm_storeu_pd(&zout[2*((size_t)k*OGs + 109)], _mm512_extractf64x2_pd(z34, 1));
        _mm_storeu_pd(&zout[2*((size_t)k*OGs + 117)], _mm512_extractf64x2_pd(z34, 2));
        _mm_storeu_pd(&zout[2*((size_t)k*OGs + 125)], _mm512_extractf64x2_pd(z34, 3));
        }
        { /* PASS 1b.6 + stage 2: S[i*8+6] -> X[6 + 8*k' + 32*k2], lanes 8 apart */
        const __m512d z0 = _mm512_loadu_pd(&S[48]);
        const __m512d z1 = _mm512_loadu_pd(&S[112]);
        const __m512d z2 = _mm512_loadu_pd(&S[176]);
        const __m512d z3 = _mm512_loadu_pd(&S[240]);
        const __m512d z4 = _mm512_fmadd_pd(_ZW11_c, z1, _mm512_mul_pd(_ZW11_s, _mm512_permute_pd(z1, 0x55)));
        const __m512d z5 = _mm512_fmadd_pd(_ZW19_c, z2, _mm512_mul_pd(_ZW19_s, _mm512_permute_pd(z2, 0x55)));
        const __m512d z7 = _mm512_sub_pd(z0, z5);
        const __m512d z8 = _mm512_add_pd(z0, z5);
        const __m512d z6 = _mm512_fmadd_pd(_ZW29_c, z3, _mm512_mul_pd(_ZW29_s, _mm512_permute_pd(z3, 0x55)));
        const __m512d z9 = _mm512_sub_pd(z4, z6);
        const __m512d z10 = _mm512_add_pd(z4, z6);
        const __m512d z11 = _mm512_sub_pd(z8, z10);
        const __m512d z12 = _mm512_add_pd(z8, z10);
        const __m512d z14 = _mm512_fnmadd_pd(_ZW0_s, _mm512_permute_pd(z9, 0x55), z7);
        const __m512d z15 = _mm512_fmadd_pd(_ZW0_s, _mm512_permute_pd(z9, 0x55), z7);
        const __m512d z17 = _mm512_shuffle_f64x2(z12, z15, 0xDD);
        const __m512d z19 = _mm512_shuffle_f64x2(z11, z14, 0xDD);
        const __m512d z16 = _mm512_shuffle_f64x2(z12, z15, 0x88);
        const __m512d z18 = _mm512_shuffle_f64x2(z11, z14, 0x88);
        const __m512d z22 = _mm512_shuffle_f64x2(z17, z19, 0x88);
        const __m512d z23 = _mm512_shuffle_f64x2(z17, z19, 0xDD);
        const __m512d z21 = _mm512_shuffle_f64x2(z16, z18, 0xDD);
        const __m512d z24 = _mm512_fmadd_pd(_ZW30_c, z22, _mm512_mul_pd(_ZW30_s, _mm512_permute_pd(z22, 0x55)));
        const __m512d z26 = _mm512_fmadd_pd(_ZW31_c, z23, _mm512_mul_pd(_ZW31_s, _mm512_permute_pd(z23, 0x55)));
        const __m512d z20 = _mm512_shuffle_f64x2(z16, z18, 0x88);
        const __m512d z25 = _mm512_fmadd_pd(_ZW32_c, z21, _mm512_mul_pd(_ZW32_s, _mm512_permute_pd(z21, 0x55)));
        const __m512d z29 = _mm512_sub_pd(z24, z26);
        const __m512d z27 = _mm512_sub_pd(z20, z25);
        const __m512d z28 = _mm512_add_pd(z20, z25);
        const __m512d z30 = _mm512_add_pd(z24, z26);
        const __m512d z31 = _mm512_sub_pd(z28, z30);
        const __m512d z32 = _mm512_add_pd(z28, z30);
        const __m512d z34 = _mm512_fnmadd_pd(_ZW0_s, _mm512_permute_pd(z29, 0x55), z27);
        const __m512d z35 = _mm512_fmadd_pd(_ZW0_s, _mm512_permute_pd(z29, 0x55), z27);
        _mm_storeu_pd(&zout[2*((size_t)k*OGs + 6)], _mm512_castpd512_pd128(z32));
        _mm_storeu_pd(&zout[2*((size_t)k*OGs + 14)], _mm512_extractf64x2_pd(z32, 1));
        _mm_storeu_pd(&zout[2*((size_t)k*OGs + 22)], _mm512_extractf64x2_pd(z32, 2));
        _mm_storeu_pd(&zout[2*((size_t)k*OGs + 30)], _mm512_extractf64x2_pd(z32, 3));
        _mm_storeu_pd(&zout[2*((size_t)k*OGs + 38)], _mm512_castpd512_pd128(z35));
        _mm_storeu_pd(&zout[2*((size_t)k*OGs + 46)], _mm512_extractf64x2_pd(z35, 1));
        _mm_storeu_pd(&zout[2*((size_t)k*OGs + 54)], _mm512_extractf64x2_pd(z35, 2));
        _mm_storeu_pd(&zout[2*((size_t)k*OGs + 62)], _mm512_extractf64x2_pd(z35, 3));
        _mm_storeu_pd(&zout[2*((size_t)k*OGs + 70)], _mm512_castpd512_pd128(z31));
        _mm_storeu_pd(&zout[2*((size_t)k*OGs + 78)], _mm512_extractf64x2_pd(z31, 1));
        _mm_storeu_pd(&zout[2*((size_t)k*OGs + 86)], _mm512_extractf64x2_pd(z31, 2));
        _mm_storeu_pd(&zout[2*((size_t)k*OGs + 94)], _mm512_extractf64x2_pd(z31, 3));
        _mm_storeu_pd(&zout[2*((size_t)k*OGs + 102)], _mm512_castpd512_pd128(z34));
        _mm_storeu_pd(&zout[2*((size_t)k*OGs + 110)], _mm512_extractf64x2_pd(z34, 1));
        _mm_storeu_pd(&zout[2*((size_t)k*OGs + 118)], _mm512_extractf64x2_pd(z34, 2));
        _mm_storeu_pd(&zout[2*((size_t)k*OGs + 126)], _mm512_extractf64x2_pd(z34, 3));
        }
        { /* PASS 1b.7 + stage 2: S[i*8+7] -> X[7 + 8*k' + 32*k2], lanes 8 apart */
        const __m512d z0 = _mm512_loadu_pd(&S[56]);
        const __m512d z1 = _mm512_loadu_pd(&S[120]);
        const __m512d z2 = _mm512_loadu_pd(&S[184]);
        const __m512d z3 = _mm512_loadu_pd(&S[248]);
        const __m512d z4 = _mm512_fmadd_pd(_ZW33_c, z1, _mm512_mul_pd(_ZW33_s, _mm512_permute_pd(z1, 0x55)));
        const __m512d z5 = _mm512_fmadd_pd(_ZW34_c, z2, _mm512_mul_pd(_ZW34_s, _mm512_permute_pd(z2, 0x55)));
        const __m512d z7 = _mm512_sub_pd(z0, z5);
        const __m512d z8 = _mm512_add_pd(z0, z5);
        const __m512d z6 = _mm512_fmadd_pd(_ZW35_c, z3, _mm512_mul_pd(_ZW35_s, _mm512_permute_pd(z3, 0x55)));
        const __m512d z9 = _mm512_sub_pd(z4, z6);
        const __m512d z10 = _mm512_add_pd(z4, z6);
        const __m512d z11 = _mm512_sub_pd(z8, z10);
        const __m512d z12 = _mm512_add_pd(z8, z10);
        const __m512d z14 = _mm512_fnmadd_pd(_ZW0_s, _mm512_permute_pd(z9, 0x55), z7);
        const __m512d z15 = _mm512_fmadd_pd(_ZW0_s, _mm512_permute_pd(z9, 0x55), z7);
        const __m512d z17 = _mm512_shuffle_f64x2(z12, z15, 0xDD);
        const __m512d z19 = _mm512_shuffle_f64x2(z11, z14, 0xDD);
        const __m512d z16 = _mm512_shuffle_f64x2(z12, z15, 0x88);
        const __m512d z18 = _mm512_shuffle_f64x2(z11, z14, 0x88);
        const __m512d z22 = _mm512_shuffle_f64x2(z17, z19, 0x88);
        const __m512d z23 = _mm512_shuffle_f64x2(z17, z19, 0xDD);
        const __m512d z21 = _mm512_shuffle_f64x2(z16, z18, 0xDD);
        const __m512d z24 = _mm512_fmadd_pd(_ZW36_c, z22, _mm512_mul_pd(_ZW36_s, _mm512_permute_pd(z22, 0x55)));
        const __m512d z26 = _mm512_fmadd_pd(_ZW37_c, z23, _mm512_mul_pd(_ZW37_s, _mm512_permute_pd(z23, 0x55)));
        const __m512d z20 = _mm512_shuffle_f64x2(z16, z18, 0x88);
        const __m512d z25 = _mm512_fmadd_pd(_ZW38_c, z21, _mm512_mul_pd(_ZW38_s, _mm512_permute_pd(z21, 0x55)));
        const __m512d z29 = _mm512_sub_pd(z24, z26);
        const __m512d z27 = _mm512_sub_pd(z20, z25);
        const __m512d z28 = _mm512_add_pd(z20, z25);
        const __m512d z30 = _mm512_add_pd(z24, z26);
        const __m512d z31 = _mm512_sub_pd(z28, z30);
        const __m512d z32 = _mm512_add_pd(z28, z30);
        const __m512d z34 = _mm512_fnmadd_pd(_ZW0_s, _mm512_permute_pd(z29, 0x55), z27);
        const __m512d z35 = _mm512_fmadd_pd(_ZW0_s, _mm512_permute_pd(z29, 0x55), z27);
        _mm_storeu_pd(&zout[2*((size_t)k*OGs + 7)], _mm512_castpd512_pd128(z32));
        _mm_storeu_pd(&zout[2*((size_t)k*OGs + 15)], _mm512_extractf64x2_pd(z32, 1));
        _mm_storeu_pd(&zout[2*((size_t)k*OGs + 23)], _mm512_extractf64x2_pd(z32, 2));
        _mm_storeu_pd(&zout[2*((size_t)k*OGs + 31)], _mm512_extractf64x2_pd(z32, 3));
        _mm_storeu_pd(&zout[2*((size_t)k*OGs + 39)], _mm512_castpd512_pd128(z35));
        _mm_storeu_pd(&zout[2*((size_t)k*OGs + 47)], _mm512_extractf64x2_pd(z35, 1));
        _mm_storeu_pd(&zout[2*((size_t)k*OGs + 55)], _mm512_extractf64x2_pd(z35, 2));
        _mm_storeu_pd(&zout[2*((size_t)k*OGs + 63)], _mm512_extractf64x2_pd(z35, 3));
        _mm_storeu_pd(&zout[2*((size_t)k*OGs + 71)], _mm512_castpd512_pd128(z31));
        _mm_storeu_pd(&zout[2*((size_t)k*OGs + 79)], _mm512_extractf64x2_pd(z31, 1));
        _mm_storeu_pd(&zout[2*((size_t)k*OGs + 87)], _mm512_extractf64x2_pd(z31, 2));
        _mm_storeu_pd(&zout[2*((size_t)k*OGs + 95)], _mm512_extractf64x2_pd(z31, 3));
        _mm_storeu_pd(&zout[2*((size_t)k*OGs + 103)], _mm512_castpd512_pd128(z34));
        _mm_storeu_pd(&zout[2*((size_t)k*OGs + 111)], _mm512_extractf64x2_pd(z34, 1));
        _mm_storeu_pd(&zout[2*((size_t)k*OGs + 119)], _mm512_extractf64x2_pd(z34, 2));
        _mm_storeu_pd(&zout[2*((size_t)k*OGs + 127)], _mm512_extractf64x2_pd(z34, 3));
        }
    }
}
