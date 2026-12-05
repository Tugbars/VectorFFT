/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix16_z_t2csgn_fwd_avx512 - a 16-point forward DFT with twiddles that the kernel generates,
 * on columns that stand a stride apart, for all the groups of a stage in one call.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   For each of `count` columns k: leg l, for l = 1..15, is multiplied by its twiddle, and then
 *   the forward DFT of the 16 legs zin[2*(l*Ls + k*Gs)] is taken. Output p of column k goes to
 *   zout[2*(p*OLs + k*OGs)]. A column is one block of a stage of the flat chain: the columns
 *   stand Gs apart in the input and OGs apart in the output. zout may be zin: an iteration loads
 *   all its inputs before it stores.
 *   The twiddles are generated from two tables. tw_re, for the stage: for each group of 4
 *   columns, one record for each base twiddle of the radix (4 of them), with the step of the
 *   twiddle from column to column raised to the base. tw_im, for the call: the twiddle of the
 *   first column raised to each base. The kernel forms a base twiddle as the product of the two,
 *   and the twiddles of the other legs from the bases. A record is 16 values: the cosines of the
 *   columns, each twice, then their sines with alternating sign.
 *   The exported function runs a whole stage in one call: Gs groups of `count` columns. Group g
 *   reads its columns from zin + 2*g*count*16*Ls and writes them at zout + 2*obase[g*count],
 *   where obase is a table of positions that is passed as the second argument; its part of tw_im
 *   starts 64*g values in. All this is repeated for the Ls positions inside a block. When the
 *   fourth argument is not null it is a table of group numbers, and the groups run in that
 *   sequence: the caller passes the sequence of the output positions, so that consecutive groups
 *   fill adjacent cache lines of the output.
 *   Any count of at least 1. The main loop takes 4 columns for each iteration; what it leaves:
 *   two columns in one 256-bit pass, and then one in a 128-bit pass.
 *
 * Figures, one iteration of the main loop: 4 columns
 *   register width         512 bits (zmm): 8 doubles in a register, 32 registers
 *   arithmetic             171: 41 add/sub, 49 mul, 78 fused multiply-add, 3 sign flips
 *   shuffles               71
 *   loads / stores         40 / 32
 *   values alive at once   46 at most, in the order written
 *   stack, GCC 16.2 -O3    26 stores, 25 reads (whole function, widest registers)
 *
 * Made by
 *   gen_radix.exe 16 --cil-t2csgn --isa avx512 --uarch sapphire_rapids_avx512 --emit-c
 */
#include <immintrin.h>
#include <stddef.h>

static const __m512d _M_IM = { 0.0, -0.0, 0.0, -0.0, 0.0, -0.0, 0.0, -0.0 };  /* negate im lanes: x*(-i) */
static const __m128d _M_IM_n = { 0.0, -0.0 };  /* tail twin */
static const __m256d _M_IM_y = { 0.0, -0.0, 0.0, -0.0 };  /* ymm tail twin */
static const __m512d _ZW0_c = { 1, 1, 1, 1, 1, 1, 1, 1 };
static const __m512d _ZW0_s = { -1, 1, -1, 1, -1, 1, -1, 1 };
static const __m512d _ZW1_c = { 0.92387953251128674, 0.92387953251128674, 0.92387953251128674, 0.92387953251128674, 0.92387953251128674, 0.92387953251128674, 0.92387953251128674, 0.92387953251128674 };
static const __m512d _ZW1_s = { 0.38268343236508978, -0.38268343236508978, 0.38268343236508978, -0.38268343236508978, 0.38268343236508978, -0.38268343236508978, 0.38268343236508978, -0.38268343236508978 };
static const __m128d _ZW10_c = { 1, 1 };
static const __m128d _ZW10_s = { -1, 1 };
static const __m128d _ZW11_c = { 0.92387953251128674, 0.92387953251128674 };
static const __m128d _ZW11_s = { 0.38268343236508978, -0.38268343236508978 };
static const __m128d _ZW12_c = { 0.38268343236508984, 0.38268343236508984 };
static const __m128d _ZW12_s = { 0.92387953251128674, -0.92387953251128674 };
static const __m128d _ZW13_c = { -0.38268343236508973, -0.38268343236508973 };
static const __m128d _ZW13_s = { 0.92387953251128674, -0.92387953251128674 };
static const __m128d _ZW14_c = { -0.92387953251128674, -0.92387953251128674 };
static const __m128d _ZW14_s = { 0.38268343236508989, -0.38268343236508989 };
static const __m512d _ZW2_c = { 0.38268343236508984, 0.38268343236508984, 0.38268343236508984, 0.38268343236508984, 0.38268343236508984, 0.38268343236508984, 0.38268343236508984, 0.38268343236508984 };
static const __m512d _ZW2_s = { 0.92387953251128674, -0.92387953251128674, 0.92387953251128674, -0.92387953251128674, 0.92387953251128674, -0.92387953251128674, 0.92387953251128674, -0.92387953251128674 };
static const __m512d _ZW3_c = { -0.38268343236508973, -0.38268343236508973, -0.38268343236508973, -0.38268343236508973, -0.38268343236508973, -0.38268343236508973, -0.38268343236508973, -0.38268343236508973 };
static const __m512d _ZW3_s = { 0.92387953251128674, -0.92387953251128674, 0.92387953251128674, -0.92387953251128674, 0.92387953251128674, -0.92387953251128674, 0.92387953251128674, -0.92387953251128674 };
static const __m512d _ZW4_c = { -0.92387953251128674, -0.92387953251128674, -0.92387953251128674, -0.92387953251128674, -0.92387953251128674, -0.92387953251128674, -0.92387953251128674, -0.92387953251128674 };
static const __m512d _ZW4_s = { 0.38268343236508989, -0.38268343236508989, 0.38268343236508989, -0.38268343236508989, 0.38268343236508989, -0.38268343236508989, 0.38268343236508989, -0.38268343236508989 };
static const __m256d _ZW5_c = { 1, 1, 1, 1 };
static const __m256d _ZW5_s = { -1, 1, -1, 1 };
static const __m256d _ZW6_c = { 0.92387953251128674, 0.92387953251128674, 0.92387953251128674, 0.92387953251128674 };
static const __m256d _ZW6_s = { 0.38268343236508978, -0.38268343236508978, 0.38268343236508978, -0.38268343236508978 };
static const __m256d _ZW7_c = { 0.38268343236508984, 0.38268343236508984, 0.38268343236508984, 0.38268343236508984 };
static const __m256d _ZW7_s = { 0.92387953251128674, -0.92387953251128674, 0.92387953251128674, -0.92387953251128674 };
static const __m256d _ZW8_c = { -0.38268343236508973, -0.38268343236508973, -0.38268343236508973, -0.38268343236508973 };
static const __m256d _ZW8_s = { 0.92387953251128674, -0.92387953251128674, 0.92387953251128674, -0.92387953251128674 };
static const __m256d _ZW9_c = { -0.92387953251128674, -0.92387953251128674, -0.92387953251128674, -0.92387953251128674 };
static const __m256d _ZW9_s = { 0.38268343236508989, -0.38268343236508989, 0.38268343236508989, -0.38268343236508989 };

static __attribute__((always_inline)) inline void _t2csgn16_body(
    const double *            zin,
    const double *            zin_unused,
    double       *            zout,
    double       *            zout_unused,
    const double * tw_re, const double * tw_im,
    size_t Ls, size_t Gs, size_t OLs, size_t OGs, size_t count)
{
    (void)zin_unused; (void)zout_unused; (void)tw_im; (void)Gs; (void)OGs;
    const __m512d _wgc0 = _mm512_loadu_pd(&tw_im[0]);
    const __m512d _wgs0 = _mm512_loadu_pd(&tw_im[8]);
    const __m512d _wgc1 = _mm512_loadu_pd(&tw_im[16]);
    const __m512d _wgs1 = _mm512_loadu_pd(&tw_im[24]);
    const __m512d _wgc2 = _mm512_loadu_pd(&tw_im[32]);
    const __m512d _wgs2 = _mm512_loadu_pd(&tw_im[40]);
    const __m512d _wgc3 = _mm512_loadu_pd(&tw_im[48]);
    const __m512d _wgs3 = _mm512_loadu_pd(&tw_im[56]);
    size_t k = 0;
    for (; k + 4 <= count; k += 4) {
        const double *twp = tw_re + (k / 4) * (size_t)64;
        const __m512d _t1c0 = _mm512_loadu_pd(&twp[0]);
        const __m512d _t1s0 = _mm512_loadu_pd(&twp[8]);
        const __m512d _wc1 = _mm512_fnmadd_pd(_t1s0, _wgs0, _mm512_mul_pd(_t1c0, _wgc0));
        const __m512d _ws1 = _mm512_fmadd_pd(_t1c0, _wgs0, _mm512_mul_pd(_t1s0, _wgc0));
        const __m512d _t1c1 = _mm512_loadu_pd(&twp[16]);
        const __m512d _t1s1 = _mm512_loadu_pd(&twp[24]);
        const __m512d _wc2 = _mm512_fnmadd_pd(_t1s1, _wgs1, _mm512_mul_pd(_t1c1, _wgc1));
        const __m512d _ws2 = _mm512_fmadd_pd(_t1c1, _wgs1, _mm512_mul_pd(_t1s1, _wgc1));
        const __m512d _t1c2 = _mm512_loadu_pd(&twp[32]);
        const __m512d _t1s2 = _mm512_loadu_pd(&twp[40]);
        const __m512d _wc4 = _mm512_fnmadd_pd(_t1s2, _wgs2, _mm512_mul_pd(_t1c2, _wgc2));
        const __m512d _ws4 = _mm512_fmadd_pd(_t1c2, _wgs2, _mm512_mul_pd(_t1s2, _wgc2));
        const __m512d _t1c3 = _mm512_loadu_pd(&twp[48]);
        const __m512d _t1s3 = _mm512_loadu_pd(&twp[56]);
        const __m512d _wc8 = _mm512_fnmadd_pd(_t1s3, _wgs3, _mm512_mul_pd(_t1c3, _wgc3));
        const __m512d _ws8 = _mm512_fmadd_pd(_t1c3, _wgs3, _mm512_mul_pd(_t1s3, _wgc3));
        const __m512d _wc3 = _mm512_fnmadd_pd(_ws2, _ws1, _mm512_mul_pd(_wc2, _wc1));
        const __m512d _ws3 = _mm512_fmadd_pd(_wc2, _ws1, _mm512_mul_pd(_ws2, _wc1));
        const __m512d _wc5 = _mm512_fnmadd_pd(_ws4, _ws1, _mm512_mul_pd(_wc4, _wc1));
        const __m512d _ws5 = _mm512_fmadd_pd(_wc4, _ws1, _mm512_mul_pd(_ws4, _wc1));
        const __m512d _wc6 = _mm512_fnmadd_pd(_ws4, _ws2, _mm512_mul_pd(_wc4, _wc2));
        const __m512d _ws6 = _mm512_fmadd_pd(_wc4, _ws2, _mm512_mul_pd(_ws4, _wc2));
        const __m512d _wc7 = _mm512_fnmadd_pd(_ws4, _ws3, _mm512_mul_pd(_wc4, _wc3));
        const __m512d _ws7 = _mm512_fmadd_pd(_wc4, _ws3, _mm512_mul_pd(_ws4, _wc3));
        const __m512d _wc9 = _mm512_fnmadd_pd(_ws8, _ws1, _mm512_mul_pd(_wc8, _wc1));
        const __m512d _ws9 = _mm512_fmadd_pd(_wc8, _ws1, _mm512_mul_pd(_ws8, _wc1));
        const __m512d _wc10 = _mm512_fnmadd_pd(_ws8, _ws2, _mm512_mul_pd(_wc8, _wc2));
        const __m512d _ws10 = _mm512_fmadd_pd(_wc8, _ws2, _mm512_mul_pd(_ws8, _wc2));
        const __m512d _wc11 = _mm512_fnmadd_pd(_ws8, _ws3, _mm512_mul_pd(_wc8, _wc3));
        const __m512d _ws11 = _mm512_fmadd_pd(_wc8, _ws3, _mm512_mul_pd(_ws8, _wc3));
        const __m512d _wc12 = _mm512_fnmadd_pd(_ws8, _ws4, _mm512_mul_pd(_wc8, _wc4));
        const __m512d _ws12 = _mm512_fmadd_pd(_wc8, _ws4, _mm512_mul_pd(_ws8, _wc4));
        const __m512d _wc13 = _mm512_fnmadd_pd(_ws8, _ws5, _mm512_mul_pd(_wc8, _wc5));
        const __m512d _ws13 = _mm512_fmadd_pd(_wc8, _ws5, _mm512_mul_pd(_ws8, _wc5));
        const __m512d _wc14 = _mm512_fnmadd_pd(_ws8, _ws6, _mm512_mul_pd(_wc8, _wc6));
        const __m512d _ws14 = _mm512_fmadd_pd(_wc8, _ws6, _mm512_mul_pd(_ws8, _wc6));
        const __m512d _wc15 = _mm512_fnmadd_pd(_ws8, _ws7, _mm512_mul_pd(_wc8, _wc7));
        const __m512d _ws15 = _mm512_fmadd_pd(_wc8, _ws7, _mm512_mul_pd(_ws8, _wc7));
        /* gen2/log2: 4 bases = T1[pair] x T2, 11 legs derived */
        const __m512d z0 = _mm512_insertf64x4(_mm512_castpd256_pd512(_mm256_loadu2_m128d(&zin[2*((size_t)0*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)0*Ls + (size_t)k*Gs)])), _mm256_loadu2_m128d(&zin[2*((size_t)0*Ls + ((size_t)k + 3)*Gs)], &zin[2*((size_t)0*Ls + ((size_t)k + 2)*Gs)]), 1);
        const __m512d z1 = _mm512_insertf64x4(_mm512_castpd256_pd512(_mm256_loadu2_m128d(&zin[2*((size_t)1*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)1*Ls + (size_t)k*Gs)])), _mm256_loadu2_m128d(&zin[2*((size_t)1*Ls + ((size_t)k + 3)*Gs)], &zin[2*((size_t)1*Ls + ((size_t)k + 2)*Gs)]), 1);
        const __m512d z3 = _mm512_insertf64x4(_mm512_castpd256_pd512(_mm256_loadu2_m128d(&zin[2*((size_t)2*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)2*Ls + (size_t)k*Gs)])), _mm256_loadu2_m128d(&zin[2*((size_t)2*Ls + ((size_t)k + 3)*Gs)], &zin[2*((size_t)2*Ls + ((size_t)k + 2)*Gs)]), 1);
        const __m512d z5 = _mm512_insertf64x4(_mm512_castpd256_pd512(_mm256_loadu2_m128d(&zin[2*((size_t)3*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)3*Ls + (size_t)k*Gs)])), _mm256_loadu2_m128d(&zin[2*((size_t)3*Ls + ((size_t)k + 3)*Gs)], &zin[2*((size_t)3*Ls + ((size_t)k + 2)*Gs)]), 1);
        const __m512d z7 = _mm512_insertf64x4(_mm512_castpd256_pd512(_mm256_loadu2_m128d(&zin[2*((size_t)4*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)4*Ls + (size_t)k*Gs)])), _mm256_loadu2_m128d(&zin[2*((size_t)4*Ls + ((size_t)k + 3)*Gs)], &zin[2*((size_t)4*Ls + ((size_t)k + 2)*Gs)]), 1);
        const __m512d z9 = _mm512_insertf64x4(_mm512_castpd256_pd512(_mm256_loadu2_m128d(&zin[2*((size_t)5*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)5*Ls + (size_t)k*Gs)])), _mm256_loadu2_m128d(&zin[2*((size_t)5*Ls + ((size_t)k + 3)*Gs)], &zin[2*((size_t)5*Ls + ((size_t)k + 2)*Gs)]), 1);
        const __m512d z11 = _mm512_insertf64x4(_mm512_castpd256_pd512(_mm256_loadu2_m128d(&zin[2*((size_t)6*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)6*Ls + (size_t)k*Gs)])), _mm256_loadu2_m128d(&zin[2*((size_t)6*Ls + ((size_t)k + 3)*Gs)], &zin[2*((size_t)6*Ls + ((size_t)k + 2)*Gs)]), 1);
        const __m512d z13 = _mm512_insertf64x4(_mm512_castpd256_pd512(_mm256_loadu2_m128d(&zin[2*((size_t)7*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)7*Ls + (size_t)k*Gs)])), _mm256_loadu2_m128d(&zin[2*((size_t)7*Ls + ((size_t)k + 3)*Gs)], &zin[2*((size_t)7*Ls + ((size_t)k + 2)*Gs)]), 1);
        const __m512d z15 = _mm512_insertf64x4(_mm512_castpd256_pd512(_mm256_loadu2_m128d(&zin[2*((size_t)8*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)8*Ls + (size_t)k*Gs)])), _mm256_loadu2_m128d(&zin[2*((size_t)8*Ls + ((size_t)k + 3)*Gs)], &zin[2*((size_t)8*Ls + ((size_t)k + 2)*Gs)]), 1);
        const __m512d z17 = _mm512_insertf64x4(_mm512_castpd256_pd512(_mm256_loadu2_m128d(&zin[2*((size_t)9*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)9*Ls + (size_t)k*Gs)])), _mm256_loadu2_m128d(&zin[2*((size_t)9*Ls + ((size_t)k + 3)*Gs)], &zin[2*((size_t)9*Ls + ((size_t)k + 2)*Gs)]), 1);
        const __m512d z19 = _mm512_insertf64x4(_mm512_castpd256_pd512(_mm256_loadu2_m128d(&zin[2*((size_t)10*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)10*Ls + (size_t)k*Gs)])), _mm256_loadu2_m128d(&zin[2*((size_t)10*Ls + ((size_t)k + 3)*Gs)], &zin[2*((size_t)10*Ls + ((size_t)k + 2)*Gs)]), 1);
        const __m512d z21 = _mm512_insertf64x4(_mm512_castpd256_pd512(_mm256_loadu2_m128d(&zin[2*((size_t)11*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)11*Ls + (size_t)k*Gs)])), _mm256_loadu2_m128d(&zin[2*((size_t)11*Ls + ((size_t)k + 3)*Gs)], &zin[2*((size_t)11*Ls + ((size_t)k + 2)*Gs)]), 1);
        const __m512d z23 = _mm512_insertf64x4(_mm512_castpd256_pd512(_mm256_loadu2_m128d(&zin[2*((size_t)12*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)12*Ls + (size_t)k*Gs)])), _mm256_loadu2_m128d(&zin[2*((size_t)12*Ls + ((size_t)k + 3)*Gs)], &zin[2*((size_t)12*Ls + ((size_t)k + 2)*Gs)]), 1);
        const __m512d z25 = _mm512_insertf64x4(_mm512_castpd256_pd512(_mm256_loadu2_m128d(&zin[2*((size_t)13*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)13*Ls + (size_t)k*Gs)])), _mm256_loadu2_m128d(&zin[2*((size_t)13*Ls + ((size_t)k + 3)*Gs)], &zin[2*((size_t)13*Ls + ((size_t)k + 2)*Gs)]), 1);
        const __m512d z27 = _mm512_insertf64x4(_mm512_castpd256_pd512(_mm256_loadu2_m128d(&zin[2*((size_t)14*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)14*Ls + (size_t)k*Gs)])), _mm256_loadu2_m128d(&zin[2*((size_t)14*Ls + ((size_t)k + 3)*Gs)], &zin[2*((size_t)14*Ls + ((size_t)k + 2)*Gs)]), 1);
        const __m512d z29 = _mm512_insertf64x4(_mm512_castpd256_pd512(_mm256_loadu2_m128d(&zin[2*((size_t)15*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)15*Ls + (size_t)k*Gs)])), _mm256_loadu2_m128d(&zin[2*((size_t)15*Ls + ((size_t)k + 3)*Gs)], &zin[2*((size_t)15*Ls + ((size_t)k + 2)*Gs)]), 1);
        const __m512d z2 = _mm512_fmadd_pd(_wc1, z1, _mm512_mul_pd(_ws1, _mm512_permute_pd(z1, 0x55)));
        const __m512d z4 = _mm512_fmadd_pd(_wc2, z3, _mm512_mul_pd(_ws2, _mm512_permute_pd(z3, 0x55)));
        const __m512d z6 = _mm512_fmadd_pd(_wc3, z5, _mm512_mul_pd(_ws3, _mm512_permute_pd(z5, 0x55)));
        const __m512d z8 = _mm512_fmadd_pd(_wc4, z7, _mm512_mul_pd(_ws4, _mm512_permute_pd(z7, 0x55)));
        const __m512d z10 = _mm512_fmadd_pd(_wc5, z9, _mm512_mul_pd(_ws5, _mm512_permute_pd(z9, 0x55)));
        const __m512d z12 = _mm512_fmadd_pd(_wc6, z11, _mm512_mul_pd(_ws6, _mm512_permute_pd(z11, 0x55)));
        const __m512d z14 = _mm512_fmadd_pd(_wc7, z13, _mm512_mul_pd(_ws7, _mm512_permute_pd(z13, 0x55)));
        const __m512d z16 = _mm512_fmadd_pd(_wc8, z15, _mm512_mul_pd(_ws8, _mm512_permute_pd(z15, 0x55)));
        const __m512d z31 = _mm512_sub_pd(z0, z16);
        const __m512d z32 = _mm512_add_pd(z0, z16);
        const __m512d z18 = _mm512_fmadd_pd(_wc9, z17, _mm512_mul_pd(_ws9, _mm512_permute_pd(z17, 0x55)));
        const __m512d z63 = _mm512_add_pd(z2, z18);
        const __m512d z62 = _mm512_sub_pd(z2, z18);
        const __m512d z20 = _mm512_fmadd_pd(_wc10, z19, _mm512_mul_pd(_ws10, _mm512_permute_pd(z19, 0x55)));
        const __m512d z40 = _mm512_sub_pd(z4, z20);
        const __m512d z41 = _mm512_add_pd(z4, z20);
        const __m512d z22 = _mm512_fmadd_pd(_wc11, z21, _mm512_mul_pd(_ws11, _mm512_permute_pd(z21, 0x55)));
        const __m512d z71 = _mm512_sub_pd(z6, z22);
        const __m512d z72 = _mm512_add_pd(z6, z22);
        const __m512d z24 = _mm512_fmadd_pd(_wc12, z23, _mm512_mul_pd(_ws12, _mm512_permute_pd(z23, 0x55)));
        const __m512d z33 = _mm512_sub_pd(z8, z24);
        const __m512d z34 = _mm512_add_pd(z8, z24);
        const __m512d z35 = _mm512_sub_pd(z32, z34);
        const __m512d z36 = _mm512_add_pd(z32, z34);
        const __m512d z38 = _mm512_fmadd_pd(_ZW0_s, _mm512_permute_pd(z33, 0x55), z31);
        const __m512d z39 = _mm512_fnmadd_pd(_ZW0_s, _mm512_permute_pd(z33, 0x55), z31);
        const __m512d z26 = _mm512_fmadd_pd(_wc13, z25, _mm512_mul_pd(_ws13, _mm512_permute_pd(z25, 0x55)));
        const __m512d z64 = _mm512_sub_pd(z10, z26);
        const __m512d z65 = _mm512_add_pd(z10, z26);
        const __m512d z66 = _mm512_sub_pd(z63, z65);
        const __m512d z67 = _mm512_add_pd(z63, z65);
        const __m512d z69 = _mm512_fmadd_pd(_ZW0_s, _mm512_permute_pd(z64, 0x55), z62);
        const __m512d z70 = _mm512_fnmadd_pd(_ZW0_s, _mm512_permute_pd(z64, 0x55), z62);
        const __m512d z28 = _mm512_fmadd_pd(_wc14, z27, _mm512_mul_pd(_ws14, _mm512_permute_pd(z27, 0x55)));
        const __m512d z42 = _mm512_sub_pd(z12, z28);
        const __m512d z43 = _mm512_add_pd(z12, z28);
        const __m512d z47 = _mm512_fmadd_pd(_ZW0_s, _mm512_permute_pd(z42, 0x55), z40);
        const __m512d z48 = _mm512_fnmadd_pd(_ZW0_s, _mm512_permute_pd(z42, 0x55), z40);
        const __m512d z44 = _mm512_sub_pd(z41, z43);
        const __m512d z58 = _mm512_xor_pd(_mm512_permute_pd(z47, 0x55), _M_IM);
        const __m512d z45 = _mm512_add_pd(z41, z43);
        const __m512d z52 = _mm512_fnmadd_pd(_ZW0_s, _mm512_permute_pd(z48, 0x55), z48);
        const __m512d z59 = _mm512_sub_pd(z58, z47);
        const __m512d z49 = _mm512_sub_pd(z36, z45);
        const __m512d z50 = _mm512_add_pd(z36, z45);
        const __m512d z53 = _mm512_fnmadd_pd(_mm512_set1_pd(0.70710678118654757), z52, z39);
        const __m512d z54 = _mm512_fmadd_pd(_mm512_set1_pd(0.70710678118654757), z52, z39);
        const __m512d z56 = _mm512_fmadd_pd(_ZW0_s, _mm512_permute_pd(z44, 0x55), z35);
        const __m512d z57 = _mm512_fnmadd_pd(_ZW0_s, _mm512_permute_pd(z44, 0x55), z35);
        const __m512d z60 = _mm512_fnmadd_pd(_mm512_set1_pd(0.70710678118654757), z59, z38);
        const __m512d z61 = _mm512_fmadd_pd(_mm512_set1_pd(0.70710678118654757), z59, z38);
        const __m512d z30 = _mm512_fmadd_pd(_wc15, z29, _mm512_mul_pd(_ws15, _mm512_permute_pd(z29, 0x55)));
        const __m512d z73 = _mm512_sub_pd(z14, z30);
        const __m512d z74 = _mm512_add_pd(z14, z30);
        const __m512d z75 = _mm512_sub_pd(z72, z74);
        const __m512d z78 = _mm512_fmadd_pd(_ZW0_s, _mm512_permute_pd(z73, 0x55), z71);
        const __m512d z79 = _mm512_fnmadd_pd(_ZW0_s, _mm512_permute_pd(z73, 0x55), z71);
        const __m512d z89 = _mm512_xor_pd(_mm512_permute_pd(z78, 0x55), _M_IM);
        const __m512d z76 = _mm512_add_pd(z72, z74);
        const __m512d z83 = _mm512_fnmadd_pd(_ZW0_s, _mm512_permute_pd(z79, 0x55), z79);
        const __m512d z87 = _mm512_fmadd_pd(_ZW0_s, _mm512_permute_pd(z75, 0x55), z66);
        const __m512d z88 = _mm512_fnmadd_pd(_ZW0_s, _mm512_permute_pd(z75, 0x55), z66);
        const __m512d z90 = _mm512_sub_pd(z89, z78);
        const __m512d z80 = _mm512_sub_pd(z67, z76);
        const __m512d z84 = _mm512_fnmadd_pd(_mm512_set1_pd(0.70710678118654757), z83, z70);
        const __m512d z85 = _mm512_fmadd_pd(_mm512_set1_pd(0.70710678118654757), z83, z70);
        const __m512d z91 = _mm512_fnmadd_pd(_mm512_set1_pd(0.70710678118654757), z90, z69);
        const __m512d z92 = _mm512_fmadd_pd(_mm512_set1_pd(0.70710678118654757), z90, z69);
        const __m512d z111 = _mm512_xor_pd(_mm512_permute_pd(z87, 0x55), _M_IM);
        const __m512d z81 = _mm512_add_pd(z67, z76);
        const __m512d z93 = _mm512_sub_pd(z50, z81);
        const __m512d z94 = _mm512_add_pd(z50, z81);
        const __m512d z95 = _mm512_fmadd_pd(_ZW1_c, z85, _mm512_mul_pd(_ZW1_s, _mm512_permute_pd(z85, 0x55)));
        const __m512d z96 = _mm512_sub_pd(z54, z95);
        const __m512d z97 = _mm512_add_pd(z54, z95);
        const __m512d z102 = _mm512_fmadd_pd(_ZW2_c, z92, _mm512_mul_pd(_ZW2_s, _mm512_permute_pd(z92, 0x55)));
        const __m512d z103 = _mm512_sub_pd(z61, z102);
        const __m512d z104 = _mm512_add_pd(z61, z102);
        const __m512d z106 = _mm512_fmadd_pd(_ZW0_s, _mm512_permute_pd(z80, 0x55), z49);
        const __m512d z107 = _mm512_fnmadd_pd(_ZW0_s, _mm512_permute_pd(z80, 0x55), z49);
        const __m512d z108 = _mm512_fmadd_pd(_ZW3_c, z84, _mm512_mul_pd(_ZW3_s, _mm512_permute_pd(z84, 0x55)));
        const __m512d z109 = _mm512_sub_pd(z53, z108);
        const __m512d z110 = _mm512_add_pd(z53, z108);
        const __m512d z115 = _mm512_fmadd_pd(_ZW4_c, z91, _mm512_mul_pd(_ZW4_s, _mm512_permute_pd(z91, 0x55)));
        const __m512d z116 = _mm512_sub_pd(z60, z115);
        const __m512d z117 = _mm512_add_pd(z60, z115);
        const __m512d z99 = _mm512_fnmadd_pd(_ZW0_s, _mm512_permute_pd(z88, 0x55), z88);
        const __m512d z100 = _mm512_fnmadd_pd(_mm512_set1_pd(0.70710678118654757), z99, z57);
        const __m512d z101 = _mm512_fmadd_pd(_mm512_set1_pd(0.70710678118654757), z99, z57);
        const __m512d z112 = _mm512_sub_pd(z111, z87);
        const __m512d z113 = _mm512_fnmadd_pd(_mm512_set1_pd(0.70710678118654757), z112, z56);
        const __m512d z114 = _mm512_fmadd_pd(_mm512_set1_pd(0.70710678118654757), z112, z56);
        { const __m512d _cv = z94; _mm256_storeu2_m128d(&zout[2*((size_t)0*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)0*OLs + (size_t)k*OGs)], _mm512_castpd512_pd256(_cv)); _mm256_storeu2_m128d(&zout[2*((size_t)0*OLs + ((size_t)k + 3)*OGs)], &zout[2*((size_t)0*OLs + ((size_t)k + 2)*OGs)], _mm512_extractf64x4_pd(_cv, 1)); };
        { const __m512d _cv = z97; _mm256_storeu2_m128d(&zout[2*((size_t)1*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)1*OLs + (size_t)k*OGs)], _mm512_castpd512_pd256(_cv)); _mm256_storeu2_m128d(&zout[2*((size_t)1*OLs + ((size_t)k + 3)*OGs)], &zout[2*((size_t)1*OLs + ((size_t)k + 2)*OGs)], _mm512_extractf64x4_pd(_cv, 1)); };
        { const __m512d _cv = z101; _mm256_storeu2_m128d(&zout[2*((size_t)2*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)2*OLs + (size_t)k*OGs)], _mm512_castpd512_pd256(_cv)); _mm256_storeu2_m128d(&zout[2*((size_t)2*OLs + ((size_t)k + 3)*OGs)], &zout[2*((size_t)2*OLs + ((size_t)k + 2)*OGs)], _mm512_extractf64x4_pd(_cv, 1)); };
        { const __m512d _cv = z104; _mm256_storeu2_m128d(&zout[2*((size_t)3*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)3*OLs + (size_t)k*OGs)], _mm512_castpd512_pd256(_cv)); _mm256_storeu2_m128d(&zout[2*((size_t)3*OLs + ((size_t)k + 3)*OGs)], &zout[2*((size_t)3*OLs + ((size_t)k + 2)*OGs)], _mm512_extractf64x4_pd(_cv, 1)); };
        { const __m512d _cv = z107; _mm256_storeu2_m128d(&zout[2*((size_t)4*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)4*OLs + (size_t)k*OGs)], _mm512_castpd512_pd256(_cv)); _mm256_storeu2_m128d(&zout[2*((size_t)4*OLs + ((size_t)k + 3)*OGs)], &zout[2*((size_t)4*OLs + ((size_t)k + 2)*OGs)], _mm512_extractf64x4_pd(_cv, 1)); };
        { const __m512d _cv = z110; _mm256_storeu2_m128d(&zout[2*((size_t)5*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)5*OLs + (size_t)k*OGs)], _mm512_castpd512_pd256(_cv)); _mm256_storeu2_m128d(&zout[2*((size_t)5*OLs + ((size_t)k + 3)*OGs)], &zout[2*((size_t)5*OLs + ((size_t)k + 2)*OGs)], _mm512_extractf64x4_pd(_cv, 1)); };
        { const __m512d _cv = z114; _mm256_storeu2_m128d(&zout[2*((size_t)6*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)6*OLs + (size_t)k*OGs)], _mm512_castpd512_pd256(_cv)); _mm256_storeu2_m128d(&zout[2*((size_t)6*OLs + ((size_t)k + 3)*OGs)], &zout[2*((size_t)6*OLs + ((size_t)k + 2)*OGs)], _mm512_extractf64x4_pd(_cv, 1)); };
        { const __m512d _cv = z117; _mm256_storeu2_m128d(&zout[2*((size_t)7*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)7*OLs + (size_t)k*OGs)], _mm512_castpd512_pd256(_cv)); _mm256_storeu2_m128d(&zout[2*((size_t)7*OLs + ((size_t)k + 3)*OGs)], &zout[2*((size_t)7*OLs + ((size_t)k + 2)*OGs)], _mm512_extractf64x4_pd(_cv, 1)); };
        { const __m512d _cv = z93; _mm256_storeu2_m128d(&zout[2*((size_t)8*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)8*OLs + (size_t)k*OGs)], _mm512_castpd512_pd256(_cv)); _mm256_storeu2_m128d(&zout[2*((size_t)8*OLs + ((size_t)k + 3)*OGs)], &zout[2*((size_t)8*OLs + ((size_t)k + 2)*OGs)], _mm512_extractf64x4_pd(_cv, 1)); };
        { const __m512d _cv = z96; _mm256_storeu2_m128d(&zout[2*((size_t)9*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)9*OLs + (size_t)k*OGs)], _mm512_castpd512_pd256(_cv)); _mm256_storeu2_m128d(&zout[2*((size_t)9*OLs + ((size_t)k + 3)*OGs)], &zout[2*((size_t)9*OLs + ((size_t)k + 2)*OGs)], _mm512_extractf64x4_pd(_cv, 1)); };
        { const __m512d _cv = z100; _mm256_storeu2_m128d(&zout[2*((size_t)10*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)10*OLs + (size_t)k*OGs)], _mm512_castpd512_pd256(_cv)); _mm256_storeu2_m128d(&zout[2*((size_t)10*OLs + ((size_t)k + 3)*OGs)], &zout[2*((size_t)10*OLs + ((size_t)k + 2)*OGs)], _mm512_extractf64x4_pd(_cv, 1)); };
        { const __m512d _cv = z103; _mm256_storeu2_m128d(&zout[2*((size_t)11*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)11*OLs + (size_t)k*OGs)], _mm512_castpd512_pd256(_cv)); _mm256_storeu2_m128d(&zout[2*((size_t)11*OLs + ((size_t)k + 3)*OGs)], &zout[2*((size_t)11*OLs + ((size_t)k + 2)*OGs)], _mm512_extractf64x4_pd(_cv, 1)); };
        { const __m512d _cv = z106; _mm256_storeu2_m128d(&zout[2*((size_t)12*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)12*OLs + (size_t)k*OGs)], _mm512_castpd512_pd256(_cv)); _mm256_storeu2_m128d(&zout[2*((size_t)12*OLs + ((size_t)k + 3)*OGs)], &zout[2*((size_t)12*OLs + ((size_t)k + 2)*OGs)], _mm512_extractf64x4_pd(_cv, 1)); };
        { const __m512d _cv = z109; _mm256_storeu2_m128d(&zout[2*((size_t)13*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)13*OLs + (size_t)k*OGs)], _mm512_castpd512_pd256(_cv)); _mm256_storeu2_m128d(&zout[2*((size_t)13*OLs + ((size_t)k + 3)*OGs)], &zout[2*((size_t)13*OLs + ((size_t)k + 2)*OGs)], _mm512_extractf64x4_pd(_cv, 1)); };
        { const __m512d _cv = z113; _mm256_storeu2_m128d(&zout[2*((size_t)14*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)14*OLs + (size_t)k*OGs)], _mm512_castpd512_pd256(_cv)); _mm256_storeu2_m128d(&zout[2*((size_t)14*OLs + ((size_t)k + 3)*OGs)], &zout[2*((size_t)14*OLs + ((size_t)k + 2)*OGs)], _mm512_extractf64x4_pd(_cv, 1)); };
        { const __m512d _cv = z116; _mm256_storeu2_m128d(&zout[2*((size_t)15*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)15*OLs + (size_t)k*OGs)], _mm512_castpd512_pd256(_cv)); _mm256_storeu2_m128d(&zout[2*((size_t)15*OLs + ((size_t)k + 3)*OGs)], &zout[2*((size_t)15*OLs + ((size_t)k + 2)*OGs)], _mm512_extractf64x4_pd(_cv, 1)); };
    }
    const __m256d _wgc0_y = _mm256_loadu_pd(&tw_im[0]);
    const __m256d _wgs0_y = _mm256_loadu_pd(&tw_im[8]);
    const __m256d _wgc1_y = _mm256_loadu_pd(&tw_im[16]);
    const __m256d _wgs1_y = _mm256_loadu_pd(&tw_im[24]);
    const __m256d _wgc2_y = _mm256_loadu_pd(&tw_im[32]);
    const __m256d _wgs2_y = _mm256_loadu_pd(&tw_im[40]);
    const __m256d _wgc3_y = _mm256_loadu_pd(&tw_im[48]);
    const __m256d _wgs3_y = _mm256_loadu_pd(&tw_im[56]);
    const __m128d _wgc0_n = _mm_loadu_pd(&tw_im[0]);
    const __m128d _wgs0_n = _mm_loadu_pd(&tw_im[8]);
    const __m128d _wgc1_n = _mm_loadu_pd(&tw_im[16]);
    const __m128d _wgs1_n = _mm_loadu_pd(&tw_im[24]);
    const __m128d _wgc2_n = _mm_loadu_pd(&tw_im[32]);
    const __m128d _wgs2_n = _mm_loadu_pd(&tw_im[40]);
    const __m128d _wgc3_n = _mm_loadu_pd(&tw_im[48]);
    const __m128d _wgs3_n = _mm_loadu_pd(&tw_im[56]);
    if (k + 2 <= count) {  /* ladder: ymm pass, 2 complex */
        const double *twp = tw_re + (k / 4) * (size_t)64 + 2 * (k % 4);
        const __m256d _t1c0_y = _mm256_loadu_pd(&twp[0]);
        const __m256d _t1s0_y = _mm256_loadu_pd(&twp[8]);
        const __m256d _wc1_y = _mm256_fnmadd_pd(_t1s0_y, _wgs0_y, _mm256_mul_pd(_t1c0_y, _wgc0_y));
        const __m256d _ws1_y = _mm256_fmadd_pd(_t1c0_y, _wgs0_y, _mm256_mul_pd(_t1s0_y, _wgc0_y));
        const __m256d _t1c1_y = _mm256_loadu_pd(&twp[16]);
        const __m256d _t1s1_y = _mm256_loadu_pd(&twp[24]);
        const __m256d _wc2_y = _mm256_fnmadd_pd(_t1s1_y, _wgs1_y, _mm256_mul_pd(_t1c1_y, _wgc1_y));
        const __m256d _ws2_y = _mm256_fmadd_pd(_t1c1_y, _wgs1_y, _mm256_mul_pd(_t1s1_y, _wgc1_y));
        const __m256d _t1c2_y = _mm256_loadu_pd(&twp[32]);
        const __m256d _t1s2_y = _mm256_loadu_pd(&twp[40]);
        const __m256d _wc4_y = _mm256_fnmadd_pd(_t1s2_y, _wgs2_y, _mm256_mul_pd(_t1c2_y, _wgc2_y));
        const __m256d _ws4_y = _mm256_fmadd_pd(_t1c2_y, _wgs2_y, _mm256_mul_pd(_t1s2_y, _wgc2_y));
        const __m256d _t1c3_y = _mm256_loadu_pd(&twp[48]);
        const __m256d _t1s3_y = _mm256_loadu_pd(&twp[56]);
        const __m256d _wc8_y = _mm256_fnmadd_pd(_t1s3_y, _wgs3_y, _mm256_mul_pd(_t1c3_y, _wgc3_y));
        const __m256d _ws8_y = _mm256_fmadd_pd(_t1c3_y, _wgs3_y, _mm256_mul_pd(_t1s3_y, _wgc3_y));
        const __m256d _wc3_y = _mm256_fnmadd_pd(_ws2_y, _ws1_y, _mm256_mul_pd(_wc2_y, _wc1_y));
        const __m256d _ws3_y = _mm256_fmadd_pd(_wc2_y, _ws1_y, _mm256_mul_pd(_ws2_y, _wc1_y));
        const __m256d _wc5_y = _mm256_fnmadd_pd(_ws4_y, _ws1_y, _mm256_mul_pd(_wc4_y, _wc1_y));
        const __m256d _ws5_y = _mm256_fmadd_pd(_wc4_y, _ws1_y, _mm256_mul_pd(_ws4_y, _wc1_y));
        const __m256d _wc6_y = _mm256_fnmadd_pd(_ws4_y, _ws2_y, _mm256_mul_pd(_wc4_y, _wc2_y));
        const __m256d _ws6_y = _mm256_fmadd_pd(_wc4_y, _ws2_y, _mm256_mul_pd(_ws4_y, _wc2_y));
        const __m256d _wc7_y = _mm256_fnmadd_pd(_ws4_y, _ws3_y, _mm256_mul_pd(_wc4_y, _wc3_y));
        const __m256d _ws7_y = _mm256_fmadd_pd(_wc4_y, _ws3_y, _mm256_mul_pd(_ws4_y, _wc3_y));
        const __m256d _wc9_y = _mm256_fnmadd_pd(_ws8_y, _ws1_y, _mm256_mul_pd(_wc8_y, _wc1_y));
        const __m256d _ws9_y = _mm256_fmadd_pd(_wc8_y, _ws1_y, _mm256_mul_pd(_ws8_y, _wc1_y));
        const __m256d _wc10_y = _mm256_fnmadd_pd(_ws8_y, _ws2_y, _mm256_mul_pd(_wc8_y, _wc2_y));
        const __m256d _ws10_y = _mm256_fmadd_pd(_wc8_y, _ws2_y, _mm256_mul_pd(_ws8_y, _wc2_y));
        const __m256d _wc11_y = _mm256_fnmadd_pd(_ws8_y, _ws3_y, _mm256_mul_pd(_wc8_y, _wc3_y));
        const __m256d _ws11_y = _mm256_fmadd_pd(_wc8_y, _ws3_y, _mm256_mul_pd(_ws8_y, _wc3_y));
        const __m256d _wc12_y = _mm256_fnmadd_pd(_ws8_y, _ws4_y, _mm256_mul_pd(_wc8_y, _wc4_y));
        const __m256d _ws12_y = _mm256_fmadd_pd(_wc8_y, _ws4_y, _mm256_mul_pd(_ws8_y, _wc4_y));
        const __m256d _wc13_y = _mm256_fnmadd_pd(_ws8_y, _ws5_y, _mm256_mul_pd(_wc8_y, _wc5_y));
        const __m256d _ws13_y = _mm256_fmadd_pd(_wc8_y, _ws5_y, _mm256_mul_pd(_ws8_y, _wc5_y));
        const __m256d _wc14_y = _mm256_fnmadd_pd(_ws8_y, _ws6_y, _mm256_mul_pd(_wc8_y, _wc6_y));
        const __m256d _ws14_y = _mm256_fmadd_pd(_wc8_y, _ws6_y, _mm256_mul_pd(_ws8_y, _wc6_y));
        const __m256d _wc15_y = _mm256_fnmadd_pd(_ws8_y, _ws7_y, _mm256_mul_pd(_wc8_y, _wc7_y));
        const __m256d _ws15_y = _mm256_fmadd_pd(_wc8_y, _ws7_y, _mm256_mul_pd(_ws8_y, _wc7_y));
        /* gen2/log2: 4 bases = T1[pair] x T2, 11 legs derived */
        const __m256d z0 = _mm256_loadu2_m128d(&zin[2*((size_t)0*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)0*Ls + (size_t)k*Gs)]);
        const __m256d z1 = _mm256_loadu2_m128d(&zin[2*((size_t)1*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)1*Ls + (size_t)k*Gs)]);
        const __m256d z3 = _mm256_loadu2_m128d(&zin[2*((size_t)2*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)2*Ls + (size_t)k*Gs)]);
        const __m256d z5 = _mm256_loadu2_m128d(&zin[2*((size_t)3*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)3*Ls + (size_t)k*Gs)]);
        const __m256d z7 = _mm256_loadu2_m128d(&zin[2*((size_t)4*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)4*Ls + (size_t)k*Gs)]);
        const __m256d z9 = _mm256_loadu2_m128d(&zin[2*((size_t)5*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)5*Ls + (size_t)k*Gs)]);
        const __m256d z11 = _mm256_loadu2_m128d(&zin[2*((size_t)6*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)6*Ls + (size_t)k*Gs)]);
        const __m256d z13 = _mm256_loadu2_m128d(&zin[2*((size_t)7*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)7*Ls + (size_t)k*Gs)]);
        const __m256d z15 = _mm256_loadu2_m128d(&zin[2*((size_t)8*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)8*Ls + (size_t)k*Gs)]);
        const __m256d z17 = _mm256_loadu2_m128d(&zin[2*((size_t)9*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)9*Ls + (size_t)k*Gs)]);
        const __m256d z19 = _mm256_loadu2_m128d(&zin[2*((size_t)10*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)10*Ls + (size_t)k*Gs)]);
        const __m256d z21 = _mm256_loadu2_m128d(&zin[2*((size_t)11*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)11*Ls + (size_t)k*Gs)]);
        const __m256d z23 = _mm256_loadu2_m128d(&zin[2*((size_t)12*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)12*Ls + (size_t)k*Gs)]);
        const __m256d z25 = _mm256_loadu2_m128d(&zin[2*((size_t)13*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)13*Ls + (size_t)k*Gs)]);
        const __m256d z27 = _mm256_loadu2_m128d(&zin[2*((size_t)14*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)14*Ls + (size_t)k*Gs)]);
        const __m256d z29 = _mm256_loadu2_m128d(&zin[2*((size_t)15*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)15*Ls + (size_t)k*Gs)]);
        const __m256d z2 = _mm256_fmadd_pd(_wc1_y, z1, _mm256_mul_pd(_ws1_y, _mm256_permute_pd(z1, 0x5)));
        const __m256d z4 = _mm256_fmadd_pd(_wc2_y, z3, _mm256_mul_pd(_ws2_y, _mm256_permute_pd(z3, 0x5)));
        const __m256d z6 = _mm256_fmadd_pd(_wc3_y, z5, _mm256_mul_pd(_ws3_y, _mm256_permute_pd(z5, 0x5)));
        const __m256d z8 = _mm256_fmadd_pd(_wc4_y, z7, _mm256_mul_pd(_ws4_y, _mm256_permute_pd(z7, 0x5)));
        const __m256d z10 = _mm256_fmadd_pd(_wc5_y, z9, _mm256_mul_pd(_ws5_y, _mm256_permute_pd(z9, 0x5)));
        const __m256d z12 = _mm256_fmadd_pd(_wc6_y, z11, _mm256_mul_pd(_ws6_y, _mm256_permute_pd(z11, 0x5)));
        const __m256d z14 = _mm256_fmadd_pd(_wc7_y, z13, _mm256_mul_pd(_ws7_y, _mm256_permute_pd(z13, 0x5)));
        const __m256d z16 = _mm256_fmadd_pd(_wc8_y, z15, _mm256_mul_pd(_ws8_y, _mm256_permute_pd(z15, 0x5)));
        const __m256d z31 = _mm256_sub_pd(z0, z16);
        const __m256d z32 = _mm256_add_pd(z0, z16);
        const __m256d z18 = _mm256_fmadd_pd(_wc9_y, z17, _mm256_mul_pd(_ws9_y, _mm256_permute_pd(z17, 0x5)));
        const __m256d z63 = _mm256_add_pd(z2, z18);
        const __m256d z62 = _mm256_sub_pd(z2, z18);
        const __m256d z20 = _mm256_fmadd_pd(_wc10_y, z19, _mm256_mul_pd(_ws10_y, _mm256_permute_pd(z19, 0x5)));
        const __m256d z40 = _mm256_sub_pd(z4, z20);
        const __m256d z41 = _mm256_add_pd(z4, z20);
        const __m256d z22 = _mm256_fmadd_pd(_wc11_y, z21, _mm256_mul_pd(_ws11_y, _mm256_permute_pd(z21, 0x5)));
        const __m256d z71 = _mm256_sub_pd(z6, z22);
        const __m256d z72 = _mm256_add_pd(z6, z22);
        const __m256d z24 = _mm256_fmadd_pd(_wc12_y, z23, _mm256_mul_pd(_ws12_y, _mm256_permute_pd(z23, 0x5)));
        const __m256d z33 = _mm256_sub_pd(z8, z24);
        const __m256d z34 = _mm256_add_pd(z8, z24);
        const __m256d z35 = _mm256_sub_pd(z32, z34);
        const __m256d z36 = _mm256_add_pd(z32, z34);
        const __m256d z38 = _mm256_fmadd_pd(_ZW5_s, _mm256_permute_pd(z33, 0x5), z31);
        const __m256d z39 = _mm256_fnmadd_pd(_ZW5_s, _mm256_permute_pd(z33, 0x5), z31);
        const __m256d z26 = _mm256_fmadd_pd(_wc13_y, z25, _mm256_mul_pd(_ws13_y, _mm256_permute_pd(z25, 0x5)));
        const __m256d z64 = _mm256_sub_pd(z10, z26);
        const __m256d z65 = _mm256_add_pd(z10, z26);
        const __m256d z66 = _mm256_sub_pd(z63, z65);
        const __m256d z67 = _mm256_add_pd(z63, z65);
        const __m256d z69 = _mm256_fmadd_pd(_ZW5_s, _mm256_permute_pd(z64, 0x5), z62);
        const __m256d z70 = _mm256_fnmadd_pd(_ZW5_s, _mm256_permute_pd(z64, 0x5), z62);
        const __m256d z28 = _mm256_fmadd_pd(_wc14_y, z27, _mm256_mul_pd(_ws14_y, _mm256_permute_pd(z27, 0x5)));
        const __m256d z42 = _mm256_sub_pd(z12, z28);
        const __m256d z43 = _mm256_add_pd(z12, z28);
        const __m256d z47 = _mm256_fmadd_pd(_ZW5_s, _mm256_permute_pd(z42, 0x5), z40);
        const __m256d z48 = _mm256_fnmadd_pd(_ZW5_s, _mm256_permute_pd(z42, 0x5), z40);
        const __m256d z44 = _mm256_sub_pd(z41, z43);
        const __m256d z58 = _mm256_xor_pd(_mm256_permute_pd(z47, 0x5), _M_IM_y);
        const __m256d z45 = _mm256_add_pd(z41, z43);
        const __m256d z52 = _mm256_fnmadd_pd(_ZW5_s, _mm256_permute_pd(z48, 0x5), z48);
        const __m256d z59 = _mm256_sub_pd(z58, z47);
        const __m256d z49 = _mm256_sub_pd(z36, z45);
        const __m256d z50 = _mm256_add_pd(z36, z45);
        const __m256d z53 = _mm256_fnmadd_pd(_mm256_set1_pd(0.70710678118654757), z52, z39);
        const __m256d z54 = _mm256_fmadd_pd(_mm256_set1_pd(0.70710678118654757), z52, z39);
        const __m256d z56 = _mm256_fmadd_pd(_ZW5_s, _mm256_permute_pd(z44, 0x5), z35);
        const __m256d z57 = _mm256_fnmadd_pd(_ZW5_s, _mm256_permute_pd(z44, 0x5), z35);
        const __m256d z60 = _mm256_fnmadd_pd(_mm256_set1_pd(0.70710678118654757), z59, z38);
        const __m256d z61 = _mm256_fmadd_pd(_mm256_set1_pd(0.70710678118654757), z59, z38);
        const __m256d z30 = _mm256_fmadd_pd(_wc15_y, z29, _mm256_mul_pd(_ws15_y, _mm256_permute_pd(z29, 0x5)));
        const __m256d z73 = _mm256_sub_pd(z14, z30);
        const __m256d z74 = _mm256_add_pd(z14, z30);
        const __m256d z75 = _mm256_sub_pd(z72, z74);
        const __m256d z78 = _mm256_fmadd_pd(_ZW5_s, _mm256_permute_pd(z73, 0x5), z71);
        const __m256d z79 = _mm256_fnmadd_pd(_ZW5_s, _mm256_permute_pd(z73, 0x5), z71);
        const __m256d z89 = _mm256_xor_pd(_mm256_permute_pd(z78, 0x5), _M_IM_y);
        const __m256d z76 = _mm256_add_pd(z72, z74);
        const __m256d z83 = _mm256_fnmadd_pd(_ZW5_s, _mm256_permute_pd(z79, 0x5), z79);
        const __m256d z87 = _mm256_fmadd_pd(_ZW5_s, _mm256_permute_pd(z75, 0x5), z66);
        const __m256d z88 = _mm256_fnmadd_pd(_ZW5_s, _mm256_permute_pd(z75, 0x5), z66);
        const __m256d z90 = _mm256_sub_pd(z89, z78);
        const __m256d z80 = _mm256_sub_pd(z67, z76);
        const __m256d z84 = _mm256_fnmadd_pd(_mm256_set1_pd(0.70710678118654757), z83, z70);
        const __m256d z85 = _mm256_fmadd_pd(_mm256_set1_pd(0.70710678118654757), z83, z70);
        const __m256d z91 = _mm256_fnmadd_pd(_mm256_set1_pd(0.70710678118654757), z90, z69);
        const __m256d z92 = _mm256_fmadd_pd(_mm256_set1_pd(0.70710678118654757), z90, z69);
        const __m256d z111 = _mm256_xor_pd(_mm256_permute_pd(z87, 0x5), _M_IM_y);
        const __m256d z81 = _mm256_add_pd(z67, z76);
        const __m256d z93 = _mm256_sub_pd(z50, z81);
        const __m256d z94 = _mm256_add_pd(z50, z81);
        const __m256d z95 = _mm256_fmadd_pd(_ZW6_c, z85, _mm256_mul_pd(_ZW6_s, _mm256_permute_pd(z85, 0x5)));
        const __m256d z96 = _mm256_sub_pd(z54, z95);
        const __m256d z97 = _mm256_add_pd(z54, z95);
        const __m256d z102 = _mm256_fmadd_pd(_ZW7_c, z92, _mm256_mul_pd(_ZW7_s, _mm256_permute_pd(z92, 0x5)));
        const __m256d z103 = _mm256_sub_pd(z61, z102);
        const __m256d z104 = _mm256_add_pd(z61, z102);
        const __m256d z106 = _mm256_fmadd_pd(_ZW5_s, _mm256_permute_pd(z80, 0x5), z49);
        const __m256d z107 = _mm256_fnmadd_pd(_ZW5_s, _mm256_permute_pd(z80, 0x5), z49);
        const __m256d z108 = _mm256_fmadd_pd(_ZW8_c, z84, _mm256_mul_pd(_ZW8_s, _mm256_permute_pd(z84, 0x5)));
        const __m256d z109 = _mm256_sub_pd(z53, z108);
        const __m256d z110 = _mm256_add_pd(z53, z108);
        const __m256d z115 = _mm256_fmadd_pd(_ZW9_c, z91, _mm256_mul_pd(_ZW9_s, _mm256_permute_pd(z91, 0x5)));
        const __m256d z116 = _mm256_sub_pd(z60, z115);
        const __m256d z117 = _mm256_add_pd(z60, z115);
        const __m256d z99 = _mm256_fnmadd_pd(_ZW5_s, _mm256_permute_pd(z88, 0x5), z88);
        const __m256d z100 = _mm256_fnmadd_pd(_mm256_set1_pd(0.70710678118654757), z99, z57);
        const __m256d z101 = _mm256_fmadd_pd(_mm256_set1_pd(0.70710678118654757), z99, z57);
        const __m256d z112 = _mm256_sub_pd(z111, z87);
        const __m256d z113 = _mm256_fnmadd_pd(_mm256_set1_pd(0.70710678118654757), z112, z56);
        const __m256d z114 = _mm256_fmadd_pd(_mm256_set1_pd(0.70710678118654757), z112, z56);
        _mm256_storeu2_m128d(&zout[2*((size_t)0*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)0*OLs + (size_t)k*OGs)], z94);
        _mm256_storeu2_m128d(&zout[2*((size_t)1*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)1*OLs + (size_t)k*OGs)], z97);
        _mm256_storeu2_m128d(&zout[2*((size_t)2*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)2*OLs + (size_t)k*OGs)], z101);
        _mm256_storeu2_m128d(&zout[2*((size_t)3*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)3*OLs + (size_t)k*OGs)], z104);
        _mm256_storeu2_m128d(&zout[2*((size_t)4*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)4*OLs + (size_t)k*OGs)], z107);
        _mm256_storeu2_m128d(&zout[2*((size_t)5*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)5*OLs + (size_t)k*OGs)], z110);
        _mm256_storeu2_m128d(&zout[2*((size_t)6*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)6*OLs + (size_t)k*OGs)], z114);
        _mm256_storeu2_m128d(&zout[2*((size_t)7*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)7*OLs + (size_t)k*OGs)], z117);
        _mm256_storeu2_m128d(&zout[2*((size_t)8*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)8*OLs + (size_t)k*OGs)], z93);
        _mm256_storeu2_m128d(&zout[2*((size_t)9*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)9*OLs + (size_t)k*OGs)], z96);
        _mm256_storeu2_m128d(&zout[2*((size_t)10*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)10*OLs + (size_t)k*OGs)], z100);
        _mm256_storeu2_m128d(&zout[2*((size_t)11*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)11*OLs + (size_t)k*OGs)], z103);
        _mm256_storeu2_m128d(&zout[2*((size_t)12*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)12*OLs + (size_t)k*OGs)], z106);
        _mm256_storeu2_m128d(&zout[2*((size_t)13*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)13*OLs + (size_t)k*OGs)], z109);
        _mm256_storeu2_m128d(&zout[2*((size_t)14*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)14*OLs + (size_t)k*OGs)], z113);
        _mm256_storeu2_m128d(&zout[2*((size_t)15*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)15*OLs + (size_t)k*OGs)], z116);
        k += 2;
    }
    if (k < count) {  /* ladder: xmm pass, 1 complex */
        const double *twp = tw_re + (k / 4) * (size_t)64 + 2 * (k % 4);
        const __m128d _t1c0_n = _mm_loadu_pd(&twp[0]);
        const __m128d _t1s0_n = _mm_loadu_pd(&twp[8]);
        const __m128d _wc1_n = _mm_fnmadd_pd(_t1s0_n, _wgs0_n, _mm_mul_pd(_t1c0_n, _wgc0_n));
        const __m128d _ws1_n = _mm_fmadd_pd(_t1c0_n, _wgs0_n, _mm_mul_pd(_t1s0_n, _wgc0_n));
        const __m128d _t1c1_n = _mm_loadu_pd(&twp[16]);
        const __m128d _t1s1_n = _mm_loadu_pd(&twp[24]);
        const __m128d _wc2_n = _mm_fnmadd_pd(_t1s1_n, _wgs1_n, _mm_mul_pd(_t1c1_n, _wgc1_n));
        const __m128d _ws2_n = _mm_fmadd_pd(_t1c1_n, _wgs1_n, _mm_mul_pd(_t1s1_n, _wgc1_n));
        const __m128d _t1c2_n = _mm_loadu_pd(&twp[32]);
        const __m128d _t1s2_n = _mm_loadu_pd(&twp[40]);
        const __m128d _wc4_n = _mm_fnmadd_pd(_t1s2_n, _wgs2_n, _mm_mul_pd(_t1c2_n, _wgc2_n));
        const __m128d _ws4_n = _mm_fmadd_pd(_t1c2_n, _wgs2_n, _mm_mul_pd(_t1s2_n, _wgc2_n));
        const __m128d _t1c3_n = _mm_loadu_pd(&twp[48]);
        const __m128d _t1s3_n = _mm_loadu_pd(&twp[56]);
        const __m128d _wc8_n = _mm_fnmadd_pd(_t1s3_n, _wgs3_n, _mm_mul_pd(_t1c3_n, _wgc3_n));
        const __m128d _ws8_n = _mm_fmadd_pd(_t1c3_n, _wgs3_n, _mm_mul_pd(_t1s3_n, _wgc3_n));
        const __m128d _wc3_n = _mm_fnmadd_pd(_ws2_n, _ws1_n, _mm_mul_pd(_wc2_n, _wc1_n));
        const __m128d _ws3_n = _mm_fmadd_pd(_wc2_n, _ws1_n, _mm_mul_pd(_ws2_n, _wc1_n));
        const __m128d _wc5_n = _mm_fnmadd_pd(_ws4_n, _ws1_n, _mm_mul_pd(_wc4_n, _wc1_n));
        const __m128d _ws5_n = _mm_fmadd_pd(_wc4_n, _ws1_n, _mm_mul_pd(_ws4_n, _wc1_n));
        const __m128d _wc6_n = _mm_fnmadd_pd(_ws4_n, _ws2_n, _mm_mul_pd(_wc4_n, _wc2_n));
        const __m128d _ws6_n = _mm_fmadd_pd(_wc4_n, _ws2_n, _mm_mul_pd(_ws4_n, _wc2_n));
        const __m128d _wc7_n = _mm_fnmadd_pd(_ws4_n, _ws3_n, _mm_mul_pd(_wc4_n, _wc3_n));
        const __m128d _ws7_n = _mm_fmadd_pd(_wc4_n, _ws3_n, _mm_mul_pd(_ws4_n, _wc3_n));
        const __m128d _wc9_n = _mm_fnmadd_pd(_ws8_n, _ws1_n, _mm_mul_pd(_wc8_n, _wc1_n));
        const __m128d _ws9_n = _mm_fmadd_pd(_wc8_n, _ws1_n, _mm_mul_pd(_ws8_n, _wc1_n));
        const __m128d _wc10_n = _mm_fnmadd_pd(_ws8_n, _ws2_n, _mm_mul_pd(_wc8_n, _wc2_n));
        const __m128d _ws10_n = _mm_fmadd_pd(_wc8_n, _ws2_n, _mm_mul_pd(_ws8_n, _wc2_n));
        const __m128d _wc11_n = _mm_fnmadd_pd(_ws8_n, _ws3_n, _mm_mul_pd(_wc8_n, _wc3_n));
        const __m128d _ws11_n = _mm_fmadd_pd(_wc8_n, _ws3_n, _mm_mul_pd(_ws8_n, _wc3_n));
        const __m128d _wc12_n = _mm_fnmadd_pd(_ws8_n, _ws4_n, _mm_mul_pd(_wc8_n, _wc4_n));
        const __m128d _ws12_n = _mm_fmadd_pd(_wc8_n, _ws4_n, _mm_mul_pd(_ws8_n, _wc4_n));
        const __m128d _wc13_n = _mm_fnmadd_pd(_ws8_n, _ws5_n, _mm_mul_pd(_wc8_n, _wc5_n));
        const __m128d _ws13_n = _mm_fmadd_pd(_wc8_n, _ws5_n, _mm_mul_pd(_ws8_n, _wc5_n));
        const __m128d _wc14_n = _mm_fnmadd_pd(_ws8_n, _ws6_n, _mm_mul_pd(_wc8_n, _wc6_n));
        const __m128d _ws14_n = _mm_fmadd_pd(_wc8_n, _ws6_n, _mm_mul_pd(_ws8_n, _wc6_n));
        const __m128d _wc15_n = _mm_fnmadd_pd(_ws8_n, _ws7_n, _mm_mul_pd(_wc8_n, _wc7_n));
        const __m128d _ws15_n = _mm_fmadd_pd(_wc8_n, _ws7_n, _mm_mul_pd(_ws8_n, _wc7_n));
        /* gen2/log2: 4 bases = T1[pair] x T2, 11 legs derived */
        const __m128d z0 = _mm_loadu_pd(&zin[2*((size_t)0*Ls + (size_t)k*Gs)]);
        const __m128d z1 = _mm_loadu_pd(&zin[2*((size_t)1*Ls + (size_t)k*Gs)]);
        const __m128d z3 = _mm_loadu_pd(&zin[2*((size_t)2*Ls + (size_t)k*Gs)]);
        const __m128d z5 = _mm_loadu_pd(&zin[2*((size_t)3*Ls + (size_t)k*Gs)]);
        const __m128d z7 = _mm_loadu_pd(&zin[2*((size_t)4*Ls + (size_t)k*Gs)]);
        const __m128d z9 = _mm_loadu_pd(&zin[2*((size_t)5*Ls + (size_t)k*Gs)]);
        const __m128d z11 = _mm_loadu_pd(&zin[2*((size_t)6*Ls + (size_t)k*Gs)]);
        const __m128d z13 = _mm_loadu_pd(&zin[2*((size_t)7*Ls + (size_t)k*Gs)]);
        const __m128d z15 = _mm_loadu_pd(&zin[2*((size_t)8*Ls + (size_t)k*Gs)]);
        const __m128d z17 = _mm_loadu_pd(&zin[2*((size_t)9*Ls + (size_t)k*Gs)]);
        const __m128d z19 = _mm_loadu_pd(&zin[2*((size_t)10*Ls + (size_t)k*Gs)]);
        const __m128d z21 = _mm_loadu_pd(&zin[2*((size_t)11*Ls + (size_t)k*Gs)]);
        const __m128d z23 = _mm_loadu_pd(&zin[2*((size_t)12*Ls + (size_t)k*Gs)]);
        const __m128d z25 = _mm_loadu_pd(&zin[2*((size_t)13*Ls + (size_t)k*Gs)]);
        const __m128d z27 = _mm_loadu_pd(&zin[2*((size_t)14*Ls + (size_t)k*Gs)]);
        const __m128d z29 = _mm_loadu_pd(&zin[2*((size_t)15*Ls + (size_t)k*Gs)]);
        const __m128d z2 = _mm_fmadd_pd(_wc1_n, z1, _mm_mul_pd(_ws1_n, _mm_permute_pd(z1, 0x1)));
        const __m128d z4 = _mm_fmadd_pd(_wc2_n, z3, _mm_mul_pd(_ws2_n, _mm_permute_pd(z3, 0x1)));
        const __m128d z6 = _mm_fmadd_pd(_wc3_n, z5, _mm_mul_pd(_ws3_n, _mm_permute_pd(z5, 0x1)));
        const __m128d z8 = _mm_fmadd_pd(_wc4_n, z7, _mm_mul_pd(_ws4_n, _mm_permute_pd(z7, 0x1)));
        const __m128d z10 = _mm_fmadd_pd(_wc5_n, z9, _mm_mul_pd(_ws5_n, _mm_permute_pd(z9, 0x1)));
        const __m128d z12 = _mm_fmadd_pd(_wc6_n, z11, _mm_mul_pd(_ws6_n, _mm_permute_pd(z11, 0x1)));
        const __m128d z14 = _mm_fmadd_pd(_wc7_n, z13, _mm_mul_pd(_ws7_n, _mm_permute_pd(z13, 0x1)));
        const __m128d z16 = _mm_fmadd_pd(_wc8_n, z15, _mm_mul_pd(_ws8_n, _mm_permute_pd(z15, 0x1)));
        const __m128d z31 = _mm_sub_pd(z0, z16);
        const __m128d z32 = _mm_add_pd(z0, z16);
        const __m128d z18 = _mm_fmadd_pd(_wc9_n, z17, _mm_mul_pd(_ws9_n, _mm_permute_pd(z17, 0x1)));
        const __m128d z63 = _mm_add_pd(z2, z18);
        const __m128d z62 = _mm_sub_pd(z2, z18);
        const __m128d z20 = _mm_fmadd_pd(_wc10_n, z19, _mm_mul_pd(_ws10_n, _mm_permute_pd(z19, 0x1)));
        const __m128d z40 = _mm_sub_pd(z4, z20);
        const __m128d z41 = _mm_add_pd(z4, z20);
        const __m128d z22 = _mm_fmadd_pd(_wc11_n, z21, _mm_mul_pd(_ws11_n, _mm_permute_pd(z21, 0x1)));
        const __m128d z71 = _mm_sub_pd(z6, z22);
        const __m128d z72 = _mm_add_pd(z6, z22);
        const __m128d z24 = _mm_fmadd_pd(_wc12_n, z23, _mm_mul_pd(_ws12_n, _mm_permute_pd(z23, 0x1)));
        const __m128d z33 = _mm_sub_pd(z8, z24);
        const __m128d z34 = _mm_add_pd(z8, z24);
        const __m128d z35 = _mm_sub_pd(z32, z34);
        const __m128d z36 = _mm_add_pd(z32, z34);
        const __m128d z38 = _mm_fmadd_pd(_ZW10_s, _mm_permute_pd(z33, 0x1), z31);
        const __m128d z39 = _mm_fnmadd_pd(_ZW10_s, _mm_permute_pd(z33, 0x1), z31);
        const __m128d z26 = _mm_fmadd_pd(_wc13_n, z25, _mm_mul_pd(_ws13_n, _mm_permute_pd(z25, 0x1)));
        const __m128d z64 = _mm_sub_pd(z10, z26);
        const __m128d z65 = _mm_add_pd(z10, z26);
        const __m128d z66 = _mm_sub_pd(z63, z65);
        const __m128d z67 = _mm_add_pd(z63, z65);
        const __m128d z69 = _mm_fmadd_pd(_ZW10_s, _mm_permute_pd(z64, 0x1), z62);
        const __m128d z70 = _mm_fnmadd_pd(_ZW10_s, _mm_permute_pd(z64, 0x1), z62);
        const __m128d z28 = _mm_fmadd_pd(_wc14_n, z27, _mm_mul_pd(_ws14_n, _mm_permute_pd(z27, 0x1)));
        const __m128d z42 = _mm_sub_pd(z12, z28);
        const __m128d z43 = _mm_add_pd(z12, z28);
        const __m128d z47 = _mm_fmadd_pd(_ZW10_s, _mm_permute_pd(z42, 0x1), z40);
        const __m128d z48 = _mm_fnmadd_pd(_ZW10_s, _mm_permute_pd(z42, 0x1), z40);
        const __m128d z44 = _mm_sub_pd(z41, z43);
        const __m128d z58 = _mm_xor_pd(_mm_permute_pd(z47, 0x1), _M_IM_n);
        const __m128d z45 = _mm_add_pd(z41, z43);
        const __m128d z52 = _mm_fnmadd_pd(_ZW10_s, _mm_permute_pd(z48, 0x1), z48);
        const __m128d z59 = _mm_sub_pd(z58, z47);
        const __m128d z49 = _mm_sub_pd(z36, z45);
        const __m128d z50 = _mm_add_pd(z36, z45);
        const __m128d z53 = _mm_fnmadd_pd(_mm_set1_pd(0.70710678118654757), z52, z39);
        const __m128d z54 = _mm_fmadd_pd(_mm_set1_pd(0.70710678118654757), z52, z39);
        const __m128d z56 = _mm_fmadd_pd(_ZW10_s, _mm_permute_pd(z44, 0x1), z35);
        const __m128d z57 = _mm_fnmadd_pd(_ZW10_s, _mm_permute_pd(z44, 0x1), z35);
        const __m128d z60 = _mm_fnmadd_pd(_mm_set1_pd(0.70710678118654757), z59, z38);
        const __m128d z61 = _mm_fmadd_pd(_mm_set1_pd(0.70710678118654757), z59, z38);
        const __m128d z30 = _mm_fmadd_pd(_wc15_n, z29, _mm_mul_pd(_ws15_n, _mm_permute_pd(z29, 0x1)));
        const __m128d z73 = _mm_sub_pd(z14, z30);
        const __m128d z74 = _mm_add_pd(z14, z30);
        const __m128d z75 = _mm_sub_pd(z72, z74);
        const __m128d z78 = _mm_fmadd_pd(_ZW10_s, _mm_permute_pd(z73, 0x1), z71);
        const __m128d z79 = _mm_fnmadd_pd(_ZW10_s, _mm_permute_pd(z73, 0x1), z71);
        const __m128d z89 = _mm_xor_pd(_mm_permute_pd(z78, 0x1), _M_IM_n);
        const __m128d z76 = _mm_add_pd(z72, z74);
        const __m128d z83 = _mm_fnmadd_pd(_ZW10_s, _mm_permute_pd(z79, 0x1), z79);
        const __m128d z87 = _mm_fmadd_pd(_ZW10_s, _mm_permute_pd(z75, 0x1), z66);
        const __m128d z88 = _mm_fnmadd_pd(_ZW10_s, _mm_permute_pd(z75, 0x1), z66);
        const __m128d z90 = _mm_sub_pd(z89, z78);
        const __m128d z80 = _mm_sub_pd(z67, z76);
        const __m128d z84 = _mm_fnmadd_pd(_mm_set1_pd(0.70710678118654757), z83, z70);
        const __m128d z85 = _mm_fmadd_pd(_mm_set1_pd(0.70710678118654757), z83, z70);
        const __m128d z91 = _mm_fnmadd_pd(_mm_set1_pd(0.70710678118654757), z90, z69);
        const __m128d z92 = _mm_fmadd_pd(_mm_set1_pd(0.70710678118654757), z90, z69);
        const __m128d z111 = _mm_xor_pd(_mm_permute_pd(z87, 0x1), _M_IM_n);
        const __m128d z81 = _mm_add_pd(z67, z76);
        const __m128d z93 = _mm_sub_pd(z50, z81);
        const __m128d z94 = _mm_add_pd(z50, z81);
        const __m128d z95 = _mm_fmadd_pd(_ZW11_c, z85, _mm_mul_pd(_ZW11_s, _mm_permute_pd(z85, 0x1)));
        const __m128d z96 = _mm_sub_pd(z54, z95);
        const __m128d z97 = _mm_add_pd(z54, z95);
        const __m128d z102 = _mm_fmadd_pd(_ZW12_c, z92, _mm_mul_pd(_ZW12_s, _mm_permute_pd(z92, 0x1)));
        const __m128d z103 = _mm_sub_pd(z61, z102);
        const __m128d z104 = _mm_add_pd(z61, z102);
        const __m128d z106 = _mm_fmadd_pd(_ZW10_s, _mm_permute_pd(z80, 0x1), z49);
        const __m128d z107 = _mm_fnmadd_pd(_ZW10_s, _mm_permute_pd(z80, 0x1), z49);
        const __m128d z108 = _mm_fmadd_pd(_ZW13_c, z84, _mm_mul_pd(_ZW13_s, _mm_permute_pd(z84, 0x1)));
        const __m128d z109 = _mm_sub_pd(z53, z108);
        const __m128d z110 = _mm_add_pd(z53, z108);
        const __m128d z115 = _mm_fmadd_pd(_ZW14_c, z91, _mm_mul_pd(_ZW14_s, _mm_permute_pd(z91, 0x1)));
        const __m128d z116 = _mm_sub_pd(z60, z115);
        const __m128d z117 = _mm_add_pd(z60, z115);
        const __m128d z99 = _mm_fnmadd_pd(_ZW10_s, _mm_permute_pd(z88, 0x1), z88);
        const __m128d z100 = _mm_fnmadd_pd(_mm_set1_pd(0.70710678118654757), z99, z57);
        const __m128d z101 = _mm_fmadd_pd(_mm_set1_pd(0.70710678118654757), z99, z57);
        const __m128d z112 = _mm_sub_pd(z111, z87);
        const __m128d z113 = _mm_fnmadd_pd(_mm_set1_pd(0.70710678118654757), z112, z56);
        const __m128d z114 = _mm_fmadd_pd(_mm_set1_pd(0.70710678118654757), z112, z56);
        _mm_storeu_pd(&zout[2*((size_t)0*OLs + (size_t)k*OGs)], z94);
        _mm_storeu_pd(&zout[2*((size_t)1*OLs + (size_t)k*OGs)], z97);
        _mm_storeu_pd(&zout[2*((size_t)2*OLs + (size_t)k*OGs)], z101);
        _mm_storeu_pd(&zout[2*((size_t)3*OLs + (size_t)k*OGs)], z104);
        _mm_storeu_pd(&zout[2*((size_t)4*OLs + (size_t)k*OGs)], z107);
        _mm_storeu_pd(&zout[2*((size_t)5*OLs + (size_t)k*OGs)], z110);
        _mm_storeu_pd(&zout[2*((size_t)6*OLs + (size_t)k*OGs)], z114);
        _mm_storeu_pd(&zout[2*((size_t)7*OLs + (size_t)k*OGs)], z117);
        _mm_storeu_pd(&zout[2*((size_t)8*OLs + (size_t)k*OGs)], z93);
        _mm_storeu_pd(&zout[2*((size_t)9*OLs + (size_t)k*OGs)], z96);
        _mm_storeu_pd(&zout[2*((size_t)10*OLs + (size_t)k*OGs)], z100);
        _mm_storeu_pd(&zout[2*((size_t)11*OLs + (size_t)k*OGs)], z103);
        _mm_storeu_pd(&zout[2*((size_t)12*OLs + (size_t)k*OGs)], z106);
        _mm_storeu_pd(&zout[2*((size_t)13*OLs + (size_t)k*OGs)], z109);
        _mm_storeu_pd(&zout[2*((size_t)14*OLs + (size_t)k*OGs)], z113);
        _mm_storeu_pd(&zout[2*((size_t)15*OLs + (size_t)k*OGs)], z116);
    }
}

__attribute__((target("avx512f,avx512dq,avx512vl,fma")))
void radix16_z_t2csgn_fwd_avx512(
    const double *            zin,
    const double *            zin_unused,
    double       *            zout,
    double       *            zout_unused,
    const double * tw_re, const double * tw_im,
    size_t Ls, size_t Gs, size_t OLs, size_t OGs, size_t count)
{
    /* t2csgn: in-kernel group loop over the natural-base table (zin_unused = obase, stride count); Gs = groups; one call per stage. zout_unused, when non-null, is the GROUP ORDER (size_t per group): the loop walks the groups in that order — the driver passes natural-base order so consecutive groups fill adjacent output lines (one write-allocate per line instead of one per complex); the input reads scatter instead, one contiguous block each. */
    const size_t *obase = (const size_t *)zin_unused;
    const size_t *gord = (const size_t *)zout_unused;
    for (size_t gq = 0; gq < Gs; gq++) {
        const size_t g = gord ? gord[gq] : gq;
        for (size_t c = 0; c < Ls; c++)
            _t2csgn16_body(zin + 2 * (g * count * 16 * Ls + c), 0,
                           zout + 2 * (obase[g * count] + c), 0,
                           tw_re, tw_im + 64 * g, Ls, 16 * Ls, OLs, OGs, count);
    }
}
