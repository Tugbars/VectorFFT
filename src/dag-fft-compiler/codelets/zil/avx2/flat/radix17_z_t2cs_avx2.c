/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix17_z_t2cs_fwd_avx2 - a 17-point forward DFT with twiddles, on columns that stand a stride
 * apart.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   For each of `count` columns k: leg l, for l = 1..16, is multiplied by its twiddle, and then
 *   the forward DFT of the 17 legs zin[2*(l*Ls + k*Gs)] is taken. Output p of column k goes to
 *   zout[2*(p*OLs + k*OGs)]. A column is one block of a stage of the flat chain: the columns
 *   stand Gs apart in the input and OGs apart in the output. zout may be zin: an iteration loads
 *   all its inputs before it stores.
 *   tw_re is a stream of twiddle records, one set for each group of 2 columns: for each leg 1..16
 *   one record of 8 values, the cosines of the columns, each twice, and then their sines with
 *   alternating sign, [c c ..][-s +s ..]. A set is 128 values, and the kernel reads the set of
 *   its group of columns. A twiddle costs one fused multiply-add and one swap of the real and the
 *   imaginary parts. tw_im is not used.
 *   Any count of at least 1. The main loop takes 2 columns for each iteration; what it leaves:
 *   the last column in 128-bit vectors, with the same passes.
 *   The odd transform is taken in passes. Pass 1 forms the sums and the differences of the pairs
 *   of legs l and 17 - l, stores output 0, and parks the pairs in the array S[] on the stack. The
 *   later passes each take a block of 6 pairs of outputs p and 17 - p and read the parked values
 *   back. So the kernel holds about 12 values at once, where a body of one pass opens the sums of
 *   all 17 outputs together. Pass 1 loads the legs pair by pair.
 *
 * Figures, one iteration of the main loop: 2 columns
 *   register width         256 bits (ymm): 4 doubles in a register, 16 registers
 *   arithmetic             96: 40 add/sub, 16 mul, 32 fused multiply-add, 8 sign flips
 *   shuffles               24
 *   loads / stores         55 / 34, and 16 broadcasts of a scalar
 *   values alive at once   10 at most, in the order written
 *   stack, GCC 16.2 -O3    52 stores, 33 reads (whole function, widest registers, S[] included)
 *
 * Made by
 *   gen_radix.exe 17 --cil-t2cs --isa avx2 --uarch raptor_lake_avx2 --emit-c
 */
#include <immintrin.h>
#include <stddef.h>

static const __m256d _M_IM = { 0.0, -0.0, 0.0, -0.0 };  /* negate im lanes: x*(-i) */
static const __m128d _M_IM_n = { 0.0, -0.0 };  /* tail twin */
/* odd blocked: the weights of output m (row m-1) at term i (column i), cos / sin of 2*pi*((i+1)*m mod 17)/17 */
static const double _ODDC_17[8][8] = {
  { 0.93247222940435581, 0.73900891722065909, 0.44573835577653831, 0.092268359463302016, -0.27366299007208289, -0.60263463637925629, -0.85021713572961399, -0.98297309968390179 },
  { 0.73900891722065909, 0.092268359463302016, -0.60263463637925629, -0.98297309968390179, -0.8502171357296141, -0.27366299007208311, 0.4457383557765377, 0.93247222940435581 },
  { 0.44573835577653831, -0.60263463637925629, -0.98297309968390179, -0.27366299007208311, 0.73900891722065853, 0.93247222940435581, 0.092268359463302016, -0.85021713572961399 },
  { 0.092268359463302016, -0.98297309968390179, -0.27366299007208311, 0.93247222940435581, 0.44573835577653831, -0.85021713572961399, -0.60263463637925718, 0.73900891722065853 },
  { -0.27366299007208289, -0.8502171357296141, 0.73900891722065853, 0.44573835577653831, -0.98297309968390179, 0.092268359463302432, 0.93247222940435581, -0.60263463637925629 },
  { -0.60263463637925629, -0.27366299007208311, 0.93247222940435581, -0.85021713572961399, 0.092268359463302432, 0.73900891722065909, -0.98297309968390179, 0.4457383557765377 },
  { -0.85021713572961399, 0.4457383557765377, 0.092268359463302016, -0.60263463637925718, 0.93247222940435581, -0.98297309968390179, 0.73900891722065853, -0.27366299007208289 },
  { -0.98297309968390179, 0.93247222940435581, -0.85021713572961399, 0.73900891722065853, -0.60263463637925629, 0.4457383557765377, -0.27366299007208289, 0.092268359463302432 }
};
static const double _ODDS_17[8][8] = {
  { 0.36124166618715292, 0.67369564364655721, 0.89516329135506234, 0.99573417629503447, 0.96182564317281904, 0.7980172272802396, 0.52643216287735606, 0.18374951781657037 },
  { 0.67369564364655721, 0.99573417629503447, 0.7980172272802396, 0.18374951781657037, -0.52643216287735584, -0.96182564317281904, -0.89516329135506256, -0.36124166618715303 },
  { 0.89516329135506234, 0.7980172272802396, -0.18374951781657012, -0.96182564317281904, -0.67369564364655776, 0.36124166618715292, 0.99573417629503447, 0.52643216287735606 },
  { 0.99573417629503447, 0.18374951781657037, -0.96182564317281904, -0.36124166618715303, 0.89516329135506234, 0.52643216287735606, -0.79801722728023894, -0.67369564364655776 },
  { 0.96182564317281904, -0.52643216287735584, -0.67369564364655776, 0.89516329135506234, 0.18374951781657037, -0.99573417629503447, 0.36124166618715292, 0.7980172272802396 },
  { 0.7980172272802396, -0.96182564317281904, 0.36124166618715292, 0.52643216287735606, -0.99573417629503447, 0.67369564364655721, 0.18374951781657037, -0.89516329135506256 },
  { 0.52643216287735606, -0.89516329135506256, 0.99573417629503447, -0.79801722728023894, 0.36124166618715292, 0.18374951781657037, -0.67369564364655776, 0.96182564317281904 },
  { 0.18374951781657037, -0.36124166618715303, 0.52643216287735606, -0.67369564364655776, 0.7980172272802396, -0.89516329135506256, 0.96182564317281904, -0.99573417629503447 }
};

__attribute__((target("avx2,fma")))
void radix17_z_t2cs_fwd_avx2(
    const double *            zin,
    const double *            zin_unused,
    double       *            zout,
    double       *            zout_unused,
    const double * tw_re, const double * tw_im,
    size_t Ls, size_t Gs, size_t OLs, size_t OGs, size_t count)
{
    (void)zin_unused; (void)zout_unused; (void)tw_im; (void)Gs; (void)OGs;
    double S[68];  /* half-DFT spill: function-scope, L1-hot across iterations */
    size_t k = 0;
    for (; k + 2 <= count; k += 2) {
        const double *twp = tw_re + (k / 2) * (size_t)128;
        { /* ODD PASS 1 (pair order): legs -> X[0], pairs -> S[0..16] */
        const __m256d z0 = _mm256_loadu2_m128d(&zin[2*((size_t)0*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)0*Ls + (size_t)k*Gs)]);
        _mm256_storeu_pd(&S[0], z0);
        const __m256d z1 = _mm256_loadu2_m128d(&zin[2*((size_t)1*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)1*Ls + (size_t)k*Gs)]);
        const __m256d z17 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[0]), z1, _mm256_mul_pd(_mm256_loadu_pd(&twp[4]), _mm256_permute_pd(z1, 0x5)));
        const __m256d z16 = _mm256_loadu2_m128d(&zin[2*((size_t)16*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)16*Ls + (size_t)k*Gs)]);
        const __m256d z32 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[120]), z16, _mm256_mul_pd(_mm256_loadu_pd(&twp[124]), _mm256_permute_pd(z16, 0x5)));
        const __m256d z33 = _mm256_add_pd(z17, z32);
        _mm256_storeu_pd(&S[4], z33);
        const __m256d z41 = _mm256_sub_pd(z17, z32);
        const __m256d z42 = _mm256_xor_pd(_mm256_permute_pd(z41, 0x5), _M_IM);
        _mm256_storeu_pd(&S[36], z42);
        const __m256d z60 = _mm256_add_pd(z0, z33);
        const __m256d z2 = _mm256_loadu2_m128d(&zin[2*((size_t)2*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)2*Ls + (size_t)k*Gs)]);
        const __m256d z18 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[8]), z2, _mm256_mul_pd(_mm256_loadu_pd(&twp[12]), _mm256_permute_pd(z2, 0x5)));
        const __m256d z15 = _mm256_loadu2_m128d(&zin[2*((size_t)15*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)15*Ls + (size_t)k*Gs)]);
        const __m256d z31 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[112]), z15, _mm256_mul_pd(_mm256_loadu_pd(&twp[116]), _mm256_permute_pd(z15, 0x5)));
        const __m256d z34 = _mm256_add_pd(z18, z31);
        _mm256_storeu_pd(&S[8], z34);
        const __m256d z43 = _mm256_sub_pd(z18, z31);
        const __m256d z44 = _mm256_xor_pd(_mm256_permute_pd(z43, 0x5), _M_IM);
        _mm256_storeu_pd(&S[40], z44);
        const __m256d z63 = _mm256_add_pd(z60, z34);
        const __m256d z3 = _mm256_loadu2_m128d(&zin[2*((size_t)3*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)3*Ls + (size_t)k*Gs)]);
        const __m256d z19 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[16]), z3, _mm256_mul_pd(_mm256_loadu_pd(&twp[20]), _mm256_permute_pd(z3, 0x5)));
        const __m256d z14 = _mm256_loadu2_m128d(&zin[2*((size_t)14*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)14*Ls + (size_t)k*Gs)]);
        const __m256d z30 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[104]), z14, _mm256_mul_pd(_mm256_loadu_pd(&twp[108]), _mm256_permute_pd(z14, 0x5)));
        const __m256d z35 = _mm256_add_pd(z19, z30);
        _mm256_storeu_pd(&S[12], z35);
        const __m256d z45 = _mm256_sub_pd(z19, z30);
        const __m256d z46 = _mm256_xor_pd(_mm256_permute_pd(z45, 0x5), _M_IM);
        _mm256_storeu_pd(&S[44], z46);
        const __m256d z66 = _mm256_add_pd(z63, z35);
        const __m256d z4 = _mm256_loadu2_m128d(&zin[2*((size_t)4*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)4*Ls + (size_t)k*Gs)]);
        const __m256d z20 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[24]), z4, _mm256_mul_pd(_mm256_loadu_pd(&twp[28]), _mm256_permute_pd(z4, 0x5)));
        const __m256d z13 = _mm256_loadu2_m128d(&zin[2*((size_t)13*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)13*Ls + (size_t)k*Gs)]);
        const __m256d z29 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[96]), z13, _mm256_mul_pd(_mm256_loadu_pd(&twp[100]), _mm256_permute_pd(z13, 0x5)));
        const __m256d z36 = _mm256_add_pd(z20, z29);
        _mm256_storeu_pd(&S[16], z36);
        const __m256d z47 = _mm256_sub_pd(z20, z29);
        const __m256d z48 = _mm256_xor_pd(_mm256_permute_pd(z47, 0x5), _M_IM);
        _mm256_storeu_pd(&S[48], z48);
        const __m256d z69 = _mm256_add_pd(z66, z36);
        const __m256d z5 = _mm256_loadu2_m128d(&zin[2*((size_t)5*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)5*Ls + (size_t)k*Gs)]);
        const __m256d z21 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[32]), z5, _mm256_mul_pd(_mm256_loadu_pd(&twp[36]), _mm256_permute_pd(z5, 0x5)));
        const __m256d z12 = _mm256_loadu2_m128d(&zin[2*((size_t)12*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)12*Ls + (size_t)k*Gs)]);
        const __m256d z28 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[88]), z12, _mm256_mul_pd(_mm256_loadu_pd(&twp[92]), _mm256_permute_pd(z12, 0x5)));
        const __m256d z37 = _mm256_add_pd(z21, z28);
        _mm256_storeu_pd(&S[20], z37);
        const __m256d z49 = _mm256_sub_pd(z21, z28);
        const __m256d z50 = _mm256_xor_pd(_mm256_permute_pd(z49, 0x5), _M_IM);
        _mm256_storeu_pd(&S[52], z50);
        const __m256d z72 = _mm256_add_pd(z69, z37);
        const __m256d z6 = _mm256_loadu2_m128d(&zin[2*((size_t)6*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)6*Ls + (size_t)k*Gs)]);
        const __m256d z22 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[40]), z6, _mm256_mul_pd(_mm256_loadu_pd(&twp[44]), _mm256_permute_pd(z6, 0x5)));
        const __m256d z11 = _mm256_loadu2_m128d(&zin[2*((size_t)11*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)11*Ls + (size_t)k*Gs)]);
        const __m256d z27 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[80]), z11, _mm256_mul_pd(_mm256_loadu_pd(&twp[84]), _mm256_permute_pd(z11, 0x5)));
        const __m256d z38 = _mm256_add_pd(z22, z27);
        _mm256_storeu_pd(&S[24], z38);
        const __m256d z51 = _mm256_sub_pd(z22, z27);
        const __m256d z52 = _mm256_xor_pd(_mm256_permute_pd(z51, 0x5), _M_IM);
        _mm256_storeu_pd(&S[56], z52);
        const __m256d z75 = _mm256_add_pd(z72, z38);
        const __m256d z7 = _mm256_loadu2_m128d(&zin[2*((size_t)7*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)7*Ls + (size_t)k*Gs)]);
        const __m256d z23 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[48]), z7, _mm256_mul_pd(_mm256_loadu_pd(&twp[52]), _mm256_permute_pd(z7, 0x5)));
        const __m256d z10 = _mm256_loadu2_m128d(&zin[2*((size_t)10*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)10*Ls + (size_t)k*Gs)]);
        const __m256d z26 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[72]), z10, _mm256_mul_pd(_mm256_loadu_pd(&twp[76]), _mm256_permute_pd(z10, 0x5)));
        const __m256d z39 = _mm256_add_pd(z23, z26);
        _mm256_storeu_pd(&S[28], z39);
        const __m256d z53 = _mm256_sub_pd(z23, z26);
        const __m256d z54 = _mm256_xor_pd(_mm256_permute_pd(z53, 0x5), _M_IM);
        _mm256_storeu_pd(&S[60], z54);
        const __m256d z78 = _mm256_add_pd(z75, z39);
        const __m256d z8 = _mm256_loadu2_m128d(&zin[2*((size_t)8*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)8*Ls + (size_t)k*Gs)]);
        const __m256d z24 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[56]), z8, _mm256_mul_pd(_mm256_loadu_pd(&twp[60]), _mm256_permute_pd(z8, 0x5)));
        const __m256d z9 = _mm256_loadu2_m128d(&zin[2*((size_t)9*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)9*Ls + (size_t)k*Gs)]);
        const __m256d z25 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[64]), z9, _mm256_mul_pd(_mm256_loadu_pd(&twp[68]), _mm256_permute_pd(z9, 0x5)));
        const __m256d z40 = _mm256_add_pd(z24, z25);
        _mm256_storeu_pd(&S[32], z40);
        const __m256d z55 = _mm256_sub_pd(z24, z25);
        const __m256d z56 = _mm256_xor_pd(_mm256_permute_pd(z55, 0x5), _M_IM);
        _mm256_storeu_pd(&S[64], z56);
        const __m256d z81 = _mm256_add_pd(z78, z40);
        _mm256_storeu2_m128d(&zout[2*((size_t)0*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)0*OLs + (size_t)k*OGs)], z81);
        }
        { /* ODD PASS 2: output pairs m = 1..4, term loop over S[] */
        const __m256d x0 = _mm256_loadu_pd(&S[0]);
        __m256d p0 = x0;
        __m256d q0 = _mm256_set1_pd(0.0);
        __m256d p1 = x0;
        __m256d q1 = _mm256_set1_pd(0.0);
        __m256d p2 = x0;
        __m256d q2 = _mm256_set1_pd(0.0);
        __m256d p3 = x0;
        __m256d q3 = _mm256_set1_pd(0.0);
        for (int i = 0; i < 8; i++) {
            const __m256d sv = _mm256_loadu_pd(&S[4 * (1 + i)]);
            const __m256d rv = _mm256_loadu_pd(&S[4 * (9 + i)]);
            p0 = _mm256_fmadd_pd(_mm256_set1_pd(_ODDC_17[0][i]), sv, p0);
            q0 = _mm256_fmadd_pd(_mm256_set1_pd(_ODDS_17[0][i]), rv, q0);
            p1 = _mm256_fmadd_pd(_mm256_set1_pd(_ODDC_17[1][i]), sv, p1);
            q1 = _mm256_fmadd_pd(_mm256_set1_pd(_ODDS_17[1][i]), rv, q1);
            p2 = _mm256_fmadd_pd(_mm256_set1_pd(_ODDC_17[2][i]), sv, p2);
            q2 = _mm256_fmadd_pd(_mm256_set1_pd(_ODDS_17[2][i]), rv, q2);
            p3 = _mm256_fmadd_pd(_mm256_set1_pd(_ODDC_17[3][i]), sv, p3);
            q3 = _mm256_fmadd_pd(_mm256_set1_pd(_ODDS_17[3][i]), rv, q3);
        }
        const __m256d a0 = _mm256_add_pd(p0, q0);
        const __m256d b0 = _mm256_sub_pd(p0, q0);
        const __m256d oa0 = a0;
        _mm256_storeu2_m128d(&zout[2*((size_t)1*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)1*OLs + (size_t)k*OGs)], oa0);
        const __m256d ob0 = b0;
        _mm256_storeu2_m128d(&zout[2*((size_t)16*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)16*OLs + (size_t)k*OGs)], ob0);
        const __m256d a1 = _mm256_add_pd(p1, q1);
        const __m256d b1 = _mm256_sub_pd(p1, q1);
        const __m256d oa1 = a1;
        _mm256_storeu2_m128d(&zout[2*((size_t)2*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)2*OLs + (size_t)k*OGs)], oa1);
        const __m256d ob1 = b1;
        _mm256_storeu2_m128d(&zout[2*((size_t)15*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)15*OLs + (size_t)k*OGs)], ob1);
        const __m256d a2 = _mm256_add_pd(p2, q2);
        const __m256d b2 = _mm256_sub_pd(p2, q2);
        const __m256d oa2 = a2;
        _mm256_storeu2_m128d(&zout[2*((size_t)3*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)3*OLs + (size_t)k*OGs)], oa2);
        const __m256d ob2 = b2;
        _mm256_storeu2_m128d(&zout[2*((size_t)14*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)14*OLs + (size_t)k*OGs)], ob2);
        const __m256d a3 = _mm256_add_pd(p3, q3);
        const __m256d b3 = _mm256_sub_pd(p3, q3);
        const __m256d oa3 = a3;
        _mm256_storeu2_m128d(&zout[2*((size_t)4*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)4*OLs + (size_t)k*OGs)], oa3);
        const __m256d ob3 = b3;
        _mm256_storeu2_m128d(&zout[2*((size_t)13*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)13*OLs + (size_t)k*OGs)], ob3);
        }
        { /* ODD PASS 2: output pairs m = 5..8, term loop over S[] */
        const __m256d x0 = _mm256_loadu_pd(&S[0]);
        __m256d p0 = x0;
        __m256d q0 = _mm256_set1_pd(0.0);
        __m256d p1 = x0;
        __m256d q1 = _mm256_set1_pd(0.0);
        __m256d p2 = x0;
        __m256d q2 = _mm256_set1_pd(0.0);
        __m256d p3 = x0;
        __m256d q3 = _mm256_set1_pd(0.0);
        for (int i = 0; i < 8; i++) {
            const __m256d sv = _mm256_loadu_pd(&S[4 * (1 + i)]);
            const __m256d rv = _mm256_loadu_pd(&S[4 * (9 + i)]);
            p0 = _mm256_fmadd_pd(_mm256_set1_pd(_ODDC_17[4][i]), sv, p0);
            q0 = _mm256_fmadd_pd(_mm256_set1_pd(_ODDS_17[4][i]), rv, q0);
            p1 = _mm256_fmadd_pd(_mm256_set1_pd(_ODDC_17[5][i]), sv, p1);
            q1 = _mm256_fmadd_pd(_mm256_set1_pd(_ODDS_17[5][i]), rv, q1);
            p2 = _mm256_fmadd_pd(_mm256_set1_pd(_ODDC_17[6][i]), sv, p2);
            q2 = _mm256_fmadd_pd(_mm256_set1_pd(_ODDS_17[6][i]), rv, q2);
            p3 = _mm256_fmadd_pd(_mm256_set1_pd(_ODDC_17[7][i]), sv, p3);
            q3 = _mm256_fmadd_pd(_mm256_set1_pd(_ODDS_17[7][i]), rv, q3);
        }
        const __m256d a0 = _mm256_add_pd(p0, q0);
        const __m256d b0 = _mm256_sub_pd(p0, q0);
        const __m256d oa0 = a0;
        _mm256_storeu2_m128d(&zout[2*((size_t)5*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)5*OLs + (size_t)k*OGs)], oa0);
        const __m256d ob0 = b0;
        _mm256_storeu2_m128d(&zout[2*((size_t)12*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)12*OLs + (size_t)k*OGs)], ob0);
        const __m256d a1 = _mm256_add_pd(p1, q1);
        const __m256d b1 = _mm256_sub_pd(p1, q1);
        const __m256d oa1 = a1;
        _mm256_storeu2_m128d(&zout[2*((size_t)6*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)6*OLs + (size_t)k*OGs)], oa1);
        const __m256d ob1 = b1;
        _mm256_storeu2_m128d(&zout[2*((size_t)11*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)11*OLs + (size_t)k*OGs)], ob1);
        const __m256d a2 = _mm256_add_pd(p2, q2);
        const __m256d b2 = _mm256_sub_pd(p2, q2);
        const __m256d oa2 = a2;
        _mm256_storeu2_m128d(&zout[2*((size_t)7*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)7*OLs + (size_t)k*OGs)], oa2);
        const __m256d ob2 = b2;
        _mm256_storeu2_m128d(&zout[2*((size_t)10*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)10*OLs + (size_t)k*OGs)], ob2);
        const __m256d a3 = _mm256_add_pd(p3, q3);
        const __m256d b3 = _mm256_sub_pd(p3, q3);
        const __m256d oa3 = a3;
        _mm256_storeu2_m128d(&zout[2*((size_t)8*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)8*OLs + (size_t)k*OGs)], oa3);
        const __m256d ob3 = b3;
        _mm256_storeu2_m128d(&zout[2*((size_t)9*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)9*OLs + (size_t)k*OGs)], ob3);
        }
    }
    if (k < count) {  /* the odd blocked passes at VEX-128, one complex */
        const double *twp = tw_re + (k / 2) * (size_t)128;
        { /* ODD PASS 1 (pair order): legs -> X[0], pairs -> S[0..16] */
        const __m128d z0 = _mm_loadu_pd(&zin[2*((size_t)0*Ls + (size_t)k*Gs)]);
        _mm_storeu_pd(&S[0], z0);
        const __m128d z1 = _mm_loadu_pd(&zin[2*((size_t)1*Ls + (size_t)k*Gs)]);
        const __m128d z17 = _mm_fmadd_pd(_mm_loadu_pd(&twp[0]), z1, _mm_mul_pd(_mm_loadu_pd(&twp[4]), _mm_permute_pd(z1, 0x1)));
        const __m128d z16 = _mm_loadu_pd(&zin[2*((size_t)16*Ls + (size_t)k*Gs)]);
        const __m128d z32 = _mm_fmadd_pd(_mm_loadu_pd(&twp[120]), z16, _mm_mul_pd(_mm_loadu_pd(&twp[124]), _mm_permute_pd(z16, 0x1)));
        const __m128d z33 = _mm_add_pd(z17, z32);
        _mm_storeu_pd(&S[4], z33);
        const __m128d z41 = _mm_sub_pd(z17, z32);
        const __m128d z42 = _mm_xor_pd(_mm_permute_pd(z41, 0x1), _M_IM_n);
        _mm_storeu_pd(&S[36], z42);
        const __m128d z60 = _mm_add_pd(z0, z33);
        const __m128d z2 = _mm_loadu_pd(&zin[2*((size_t)2*Ls + (size_t)k*Gs)]);
        const __m128d z18 = _mm_fmadd_pd(_mm_loadu_pd(&twp[8]), z2, _mm_mul_pd(_mm_loadu_pd(&twp[12]), _mm_permute_pd(z2, 0x1)));
        const __m128d z15 = _mm_loadu_pd(&zin[2*((size_t)15*Ls + (size_t)k*Gs)]);
        const __m128d z31 = _mm_fmadd_pd(_mm_loadu_pd(&twp[112]), z15, _mm_mul_pd(_mm_loadu_pd(&twp[116]), _mm_permute_pd(z15, 0x1)));
        const __m128d z34 = _mm_add_pd(z18, z31);
        _mm_storeu_pd(&S[8], z34);
        const __m128d z43 = _mm_sub_pd(z18, z31);
        const __m128d z44 = _mm_xor_pd(_mm_permute_pd(z43, 0x1), _M_IM_n);
        _mm_storeu_pd(&S[40], z44);
        const __m128d z63 = _mm_add_pd(z60, z34);
        const __m128d z3 = _mm_loadu_pd(&zin[2*((size_t)3*Ls + (size_t)k*Gs)]);
        const __m128d z19 = _mm_fmadd_pd(_mm_loadu_pd(&twp[16]), z3, _mm_mul_pd(_mm_loadu_pd(&twp[20]), _mm_permute_pd(z3, 0x1)));
        const __m128d z14 = _mm_loadu_pd(&zin[2*((size_t)14*Ls + (size_t)k*Gs)]);
        const __m128d z30 = _mm_fmadd_pd(_mm_loadu_pd(&twp[104]), z14, _mm_mul_pd(_mm_loadu_pd(&twp[108]), _mm_permute_pd(z14, 0x1)));
        const __m128d z35 = _mm_add_pd(z19, z30);
        _mm_storeu_pd(&S[12], z35);
        const __m128d z45 = _mm_sub_pd(z19, z30);
        const __m128d z46 = _mm_xor_pd(_mm_permute_pd(z45, 0x1), _M_IM_n);
        _mm_storeu_pd(&S[44], z46);
        const __m128d z66 = _mm_add_pd(z63, z35);
        const __m128d z4 = _mm_loadu_pd(&zin[2*((size_t)4*Ls + (size_t)k*Gs)]);
        const __m128d z20 = _mm_fmadd_pd(_mm_loadu_pd(&twp[24]), z4, _mm_mul_pd(_mm_loadu_pd(&twp[28]), _mm_permute_pd(z4, 0x1)));
        const __m128d z13 = _mm_loadu_pd(&zin[2*((size_t)13*Ls + (size_t)k*Gs)]);
        const __m128d z29 = _mm_fmadd_pd(_mm_loadu_pd(&twp[96]), z13, _mm_mul_pd(_mm_loadu_pd(&twp[100]), _mm_permute_pd(z13, 0x1)));
        const __m128d z36 = _mm_add_pd(z20, z29);
        _mm_storeu_pd(&S[16], z36);
        const __m128d z47 = _mm_sub_pd(z20, z29);
        const __m128d z48 = _mm_xor_pd(_mm_permute_pd(z47, 0x1), _M_IM_n);
        _mm_storeu_pd(&S[48], z48);
        const __m128d z69 = _mm_add_pd(z66, z36);
        const __m128d z5 = _mm_loadu_pd(&zin[2*((size_t)5*Ls + (size_t)k*Gs)]);
        const __m128d z21 = _mm_fmadd_pd(_mm_loadu_pd(&twp[32]), z5, _mm_mul_pd(_mm_loadu_pd(&twp[36]), _mm_permute_pd(z5, 0x1)));
        const __m128d z12 = _mm_loadu_pd(&zin[2*((size_t)12*Ls + (size_t)k*Gs)]);
        const __m128d z28 = _mm_fmadd_pd(_mm_loadu_pd(&twp[88]), z12, _mm_mul_pd(_mm_loadu_pd(&twp[92]), _mm_permute_pd(z12, 0x1)));
        const __m128d z37 = _mm_add_pd(z21, z28);
        _mm_storeu_pd(&S[20], z37);
        const __m128d z49 = _mm_sub_pd(z21, z28);
        const __m128d z50 = _mm_xor_pd(_mm_permute_pd(z49, 0x1), _M_IM_n);
        _mm_storeu_pd(&S[52], z50);
        const __m128d z72 = _mm_add_pd(z69, z37);
        const __m128d z6 = _mm_loadu_pd(&zin[2*((size_t)6*Ls + (size_t)k*Gs)]);
        const __m128d z22 = _mm_fmadd_pd(_mm_loadu_pd(&twp[40]), z6, _mm_mul_pd(_mm_loadu_pd(&twp[44]), _mm_permute_pd(z6, 0x1)));
        const __m128d z11 = _mm_loadu_pd(&zin[2*((size_t)11*Ls + (size_t)k*Gs)]);
        const __m128d z27 = _mm_fmadd_pd(_mm_loadu_pd(&twp[80]), z11, _mm_mul_pd(_mm_loadu_pd(&twp[84]), _mm_permute_pd(z11, 0x1)));
        const __m128d z38 = _mm_add_pd(z22, z27);
        _mm_storeu_pd(&S[24], z38);
        const __m128d z51 = _mm_sub_pd(z22, z27);
        const __m128d z52 = _mm_xor_pd(_mm_permute_pd(z51, 0x1), _M_IM_n);
        _mm_storeu_pd(&S[56], z52);
        const __m128d z75 = _mm_add_pd(z72, z38);
        const __m128d z7 = _mm_loadu_pd(&zin[2*((size_t)7*Ls + (size_t)k*Gs)]);
        const __m128d z23 = _mm_fmadd_pd(_mm_loadu_pd(&twp[48]), z7, _mm_mul_pd(_mm_loadu_pd(&twp[52]), _mm_permute_pd(z7, 0x1)));
        const __m128d z10 = _mm_loadu_pd(&zin[2*((size_t)10*Ls + (size_t)k*Gs)]);
        const __m128d z26 = _mm_fmadd_pd(_mm_loadu_pd(&twp[72]), z10, _mm_mul_pd(_mm_loadu_pd(&twp[76]), _mm_permute_pd(z10, 0x1)));
        const __m128d z39 = _mm_add_pd(z23, z26);
        _mm_storeu_pd(&S[28], z39);
        const __m128d z53 = _mm_sub_pd(z23, z26);
        const __m128d z54 = _mm_xor_pd(_mm_permute_pd(z53, 0x1), _M_IM_n);
        _mm_storeu_pd(&S[60], z54);
        const __m128d z78 = _mm_add_pd(z75, z39);
        const __m128d z8 = _mm_loadu_pd(&zin[2*((size_t)8*Ls + (size_t)k*Gs)]);
        const __m128d z24 = _mm_fmadd_pd(_mm_loadu_pd(&twp[56]), z8, _mm_mul_pd(_mm_loadu_pd(&twp[60]), _mm_permute_pd(z8, 0x1)));
        const __m128d z9 = _mm_loadu_pd(&zin[2*((size_t)9*Ls + (size_t)k*Gs)]);
        const __m128d z25 = _mm_fmadd_pd(_mm_loadu_pd(&twp[64]), z9, _mm_mul_pd(_mm_loadu_pd(&twp[68]), _mm_permute_pd(z9, 0x1)));
        const __m128d z40 = _mm_add_pd(z24, z25);
        _mm_storeu_pd(&S[32], z40);
        const __m128d z55 = _mm_sub_pd(z24, z25);
        const __m128d z56 = _mm_xor_pd(_mm_permute_pd(z55, 0x1), _M_IM_n);
        _mm_storeu_pd(&S[64], z56);
        const __m128d z81 = _mm_add_pd(z78, z40);
        _mm_storeu_pd(&zout[2*((size_t)0*OLs + (size_t)k*OGs)], z81);
        }
        { /* ODD PASS 2: output pairs m = 1..4, term loop over S[] */
        const __m128d x0 = _mm_loadu_pd(&S[0]);
        __m128d p0 = x0;
        __m128d q0 = _mm_set1_pd(0.0);
        __m128d p1 = x0;
        __m128d q1 = _mm_set1_pd(0.0);
        __m128d p2 = x0;
        __m128d q2 = _mm_set1_pd(0.0);
        __m128d p3 = x0;
        __m128d q3 = _mm_set1_pd(0.0);
        for (int i = 0; i < 8; i++) {
            const __m128d sv = _mm_loadu_pd(&S[4 * (1 + i)]);
            const __m128d rv = _mm_loadu_pd(&S[4 * (9 + i)]);
            p0 = _mm_fmadd_pd(_mm_set1_pd(_ODDC_17[0][i]), sv, p0);
            q0 = _mm_fmadd_pd(_mm_set1_pd(_ODDS_17[0][i]), rv, q0);
            p1 = _mm_fmadd_pd(_mm_set1_pd(_ODDC_17[1][i]), sv, p1);
            q1 = _mm_fmadd_pd(_mm_set1_pd(_ODDS_17[1][i]), rv, q1);
            p2 = _mm_fmadd_pd(_mm_set1_pd(_ODDC_17[2][i]), sv, p2);
            q2 = _mm_fmadd_pd(_mm_set1_pd(_ODDS_17[2][i]), rv, q2);
            p3 = _mm_fmadd_pd(_mm_set1_pd(_ODDC_17[3][i]), sv, p3);
            q3 = _mm_fmadd_pd(_mm_set1_pd(_ODDS_17[3][i]), rv, q3);
        }
        const __m128d a0 = _mm_add_pd(p0, q0);
        const __m128d b0 = _mm_sub_pd(p0, q0);
        const __m128d oa0 = a0;
        _mm_storeu_pd(&zout[2*((size_t)1*OLs + (size_t)k*OGs)], oa0);
        const __m128d ob0 = b0;
        _mm_storeu_pd(&zout[2*((size_t)16*OLs + (size_t)k*OGs)], ob0);
        const __m128d a1 = _mm_add_pd(p1, q1);
        const __m128d b1 = _mm_sub_pd(p1, q1);
        const __m128d oa1 = a1;
        _mm_storeu_pd(&zout[2*((size_t)2*OLs + (size_t)k*OGs)], oa1);
        const __m128d ob1 = b1;
        _mm_storeu_pd(&zout[2*((size_t)15*OLs + (size_t)k*OGs)], ob1);
        const __m128d a2 = _mm_add_pd(p2, q2);
        const __m128d b2 = _mm_sub_pd(p2, q2);
        const __m128d oa2 = a2;
        _mm_storeu_pd(&zout[2*((size_t)3*OLs + (size_t)k*OGs)], oa2);
        const __m128d ob2 = b2;
        _mm_storeu_pd(&zout[2*((size_t)14*OLs + (size_t)k*OGs)], ob2);
        const __m128d a3 = _mm_add_pd(p3, q3);
        const __m128d b3 = _mm_sub_pd(p3, q3);
        const __m128d oa3 = a3;
        _mm_storeu_pd(&zout[2*((size_t)4*OLs + (size_t)k*OGs)], oa3);
        const __m128d ob3 = b3;
        _mm_storeu_pd(&zout[2*((size_t)13*OLs + (size_t)k*OGs)], ob3);
        }
        { /* ODD PASS 2: output pairs m = 5..8, term loop over S[] */
        const __m128d x0 = _mm_loadu_pd(&S[0]);
        __m128d p0 = x0;
        __m128d q0 = _mm_set1_pd(0.0);
        __m128d p1 = x0;
        __m128d q1 = _mm_set1_pd(0.0);
        __m128d p2 = x0;
        __m128d q2 = _mm_set1_pd(0.0);
        __m128d p3 = x0;
        __m128d q3 = _mm_set1_pd(0.0);
        for (int i = 0; i < 8; i++) {
            const __m128d sv = _mm_loadu_pd(&S[4 * (1 + i)]);
            const __m128d rv = _mm_loadu_pd(&S[4 * (9 + i)]);
            p0 = _mm_fmadd_pd(_mm_set1_pd(_ODDC_17[4][i]), sv, p0);
            q0 = _mm_fmadd_pd(_mm_set1_pd(_ODDS_17[4][i]), rv, q0);
            p1 = _mm_fmadd_pd(_mm_set1_pd(_ODDC_17[5][i]), sv, p1);
            q1 = _mm_fmadd_pd(_mm_set1_pd(_ODDS_17[5][i]), rv, q1);
            p2 = _mm_fmadd_pd(_mm_set1_pd(_ODDC_17[6][i]), sv, p2);
            q2 = _mm_fmadd_pd(_mm_set1_pd(_ODDS_17[6][i]), rv, q2);
            p3 = _mm_fmadd_pd(_mm_set1_pd(_ODDC_17[7][i]), sv, p3);
            q3 = _mm_fmadd_pd(_mm_set1_pd(_ODDS_17[7][i]), rv, q3);
        }
        const __m128d a0 = _mm_add_pd(p0, q0);
        const __m128d b0 = _mm_sub_pd(p0, q0);
        const __m128d oa0 = a0;
        _mm_storeu_pd(&zout[2*((size_t)5*OLs + (size_t)k*OGs)], oa0);
        const __m128d ob0 = b0;
        _mm_storeu_pd(&zout[2*((size_t)12*OLs + (size_t)k*OGs)], ob0);
        const __m128d a1 = _mm_add_pd(p1, q1);
        const __m128d b1 = _mm_sub_pd(p1, q1);
        const __m128d oa1 = a1;
        _mm_storeu_pd(&zout[2*((size_t)6*OLs + (size_t)k*OGs)], oa1);
        const __m128d ob1 = b1;
        _mm_storeu_pd(&zout[2*((size_t)11*OLs + (size_t)k*OGs)], ob1);
        const __m128d a2 = _mm_add_pd(p2, q2);
        const __m128d b2 = _mm_sub_pd(p2, q2);
        const __m128d oa2 = a2;
        _mm_storeu_pd(&zout[2*((size_t)7*OLs + (size_t)k*OGs)], oa2);
        const __m128d ob2 = b2;
        _mm_storeu_pd(&zout[2*((size_t)10*OLs + (size_t)k*OGs)], ob2);
        const __m128d a3 = _mm_add_pd(p3, q3);
        const __m128d b3 = _mm_sub_pd(p3, q3);
        const __m128d oa3 = a3;
        _mm_storeu_pd(&zout[2*((size_t)8*OLs + (size_t)k*OGs)], oa3);
        const __m128d ob3 = b3;
        _mm_storeu_pd(&zout[2*((size_t)9*OLs + (size_t)k*OGs)], ob3);
        }
    }
}
