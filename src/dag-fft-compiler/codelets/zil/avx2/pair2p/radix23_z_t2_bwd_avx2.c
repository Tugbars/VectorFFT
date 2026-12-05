/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix23_z_t2_bwd_avx2 - a 23-point backward DFT with twiddles.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   For each of `count` columns k: the backward DFT of the 23 legs zin[2*(l*Ls + k)] is taken,
 *   and then output p, for p = 1..22, is multiplied by its twiddle. Output p of column k goes to
 *   zout[2*(p*OLs + k)]. The backward DFT is not normalized.
 *   tw_re is a stream of twiddle records, one set for each group of 2 columns: for each leg 1..22
 *   one record of 8 values, the cosines of the columns, each twice, and then their sines with
 *   alternating sign, [c c ..][-s +s ..]. A set is 176 values, and the kernel reads the set of
 *   its group of columns. A twiddle costs one fused multiply-add and one swap of the real and the
 *   imaginary parts. The caller passes the conjugated table: the conjugation is in the table, not
 *   in the kernel. tw_im is not used.
 *   Any count of at least 1. The main loop takes 2 columns for each iteration; what it leaves:
 *   the last column in 128-bit vectors, with the same passes.
 *   The odd transform is taken in passes. Pass 1 forms the sums and the differences of the pairs
 *   of legs l and 23 - l, stores output 0, and parks the pairs in the array S[] on the stack. The
 *   later passes each take a block of 6 pairs of outputs p and 23 - p and read the parked values
 *   back. So the kernel holds about 12 values at once, where a body of one pass opens the sums of
 *   all 23 outputs together. Pass 1 loads the legs pair by pair. The loops over the parked values
 *   are kept as loops, and S[] is aligned to 64 bytes.
 *
 * Figures, one iteration of the main loop: 2 columns
 *   register width         256 bits (ymm): 4 doubles in a register, 16 registers
 *   arithmetic             132: 55 add/sub, 22 mul, 44 fused multiply-add, 11 sign flips
 *   shuffles               33
 *   loads / stores         73 / 46, and 22 broadcasts of a scalar
 *   values alive at once   14 at most, in the order written
 *   stack, GCC 16.2 -O3    1 store, 1 read (whole function, widest registers, S[] included)
 *
 * Made by
 *   gen_radix.exe 23 --cil-t2 --cil-bwd --isa avx2 --uarch raptor_lake_avx2 --emit-c
 */
#include <immintrin.h>
#include <stddef.h>

static const __m256d _M_RE = { -0.0, 0.0, -0.0, 0.0 };  /* negate re lanes: x*(+i) */
static const __m128d _M_RE_n = { -0.0, 0.0 };  /* tail twin */
/* odd blocked: the weights of output m (row m-1) at term i (column i), cos / sin of 2*pi*((i+1)*m mod 23)/23 */
static const double _ODDC_23[11][11] = {
  { 0.96291728734779924, 0.85441940454648857, 0.68255314321865412, 0.4600650377311522, 0.20345601305263375, -0.068242413364670879, -0.33487961217098616, -0.57668032211486708, -0.77571129070441969, -0.91721130150545305, -0.99068594603633064 },
  { 0.85441940454648857, 0.4600650377311522, -0.068242413364670879, -0.57668032211486708, -0.91721130150545305, -0.99068594603633076, -0.7757112907044198, -0.33487961217098638, 0.20345601305263331, 0.68255314321865423, 0.96291728734779902 },
  { 0.68255314321865412, -0.068242413364670879, -0.77571129070441969, -0.99068594603633076, -0.57668032211486719, 0.20345601305263331, 0.85441940454648857, 0.96291728734779924, 0.4600650377311522, -0.33487961217098616, -0.91721130150545305 },
  { 0.4600650377311522, -0.57668032211486708, -0.99068594603633076, -0.33487961217098638, 0.68255314321865423, 0.96291728734779924, 0.20345601305263375, -0.77571129070441969, -0.91721130150545294, -0.068242413364670462, 0.85441940454648857 },
  { 0.20345601305263375, -0.91721130150545305, -0.57668032211486719, 0.68255314321865423, 0.85441940454648857, -0.33487961217098616, -0.99068594603633076, -0.068242413364670462, 0.96291728734779902, 0.4600650377311522, -0.77571129070441969 },
  { -0.068242413364670879, -0.99068594603633076, 0.20345601305263331, 0.96291728734779924, -0.33487961217098616, -0.91721130150545294, 0.46006503773115159, 0.85441940454648857, -0.57668032211486708, -0.7757112907044198, 0.68255314321865423 },
  { -0.33487961217098616, -0.7757112907044198, 0.85441940454648857, 0.20345601305263375, -0.99068594603633076, 0.46006503773115159, 0.68255314321865412, -0.91721130150545305, -0.068242413364670462, 0.96291728734779924, -0.57668032211486708 },
  { -0.57668032211486708, -0.33487961217098638, 0.96291728734779924, -0.77571129070441969, -0.068242413364670462, 0.85441940454648857, -0.91721130150545305, 0.20345601305263331, 0.68255314321865412, -0.99068594603633064, 0.46006503773115159 },
  { -0.77571129070441969, 0.20345601305263331, 0.4600650377311522, -0.91721130150545294, 0.96291728734779902, -0.57668032211486708, -0.068242413364670462, 0.68255314321865412, -0.99068594603633076, 0.85441940454648857, -0.33487961217098616 },
  { -0.91721130150545305, 0.68255314321865423, -0.33487961217098616, -0.068242413364670462, 0.4600650377311522, -0.7757112907044198, 0.96291728734779924, -0.99068594603633064, 0.85441940454648857, -0.57668032211486708, 0.20345601305263331 },
  { -0.99068594603633064, 0.96291728734779902, -0.91721130150545305, 0.85441940454648857, -0.77571129070441969, 0.68255314321865423, -0.57668032211486708, 0.46006503773115159, -0.33487961217098616, 0.20345601305263331, -0.068242413364670879 }
};
static const double _ODDS_23[11][11] = {
  { 0.26979677115702427, 0.51958395003543356, 0.73083596427812403, 0.88788521840237522, 0.97908408768232291, 0.99766876919053915, 0.94226092211882051, 0.81696989301044209, 0.63108794432605297, 0.3984010898462414, 0.13616664909624709 },
  { 0.51958395003543356, 0.88788521840237522, 0.99766876919053915, 0.81696989301044209, 0.3984010898462414, -0.1361666490962464, -0.63108794432605275, -0.9422609221188204, -0.97908408768232302, -0.73083596427812403, -0.26979677115702522 },
  { 0.73083596427812403, 0.99766876919053915, 0.63108794432605297, -0.1361666490962464, -0.81696989301044198, -0.97908408768232302, -0.51958395003543356, 0.26979677115702427, 0.88788521840237522, 0.94226092211882051, 0.3984010898462414 },
  { 0.88788521840237522, 0.81696989301044209, -0.1361666490962464, -0.9422609221188204, -0.73083596427812403, 0.26979677115702427, 0.97908408768232291, 0.63108794432605297, -0.39840108984624156, -0.99766876919053926, -0.51958395003543356 },
  { 0.97908408768232291, 0.3984010898462414, -0.81696989301044198, -0.73083596427812403, 0.51958395003543356, 0.94226092211882051, -0.1361666490962464, -0.99766876919053926, -0.26979677115702522, 0.88788521840237522, 0.63108794432605297 },
  { 0.99766876919053915, -0.1361666490962464, -0.97908408768232302, 0.26979677115702427, 0.94226092211882051, -0.39840108984624156, -0.88788521840237555, 0.51958395003543356, 0.81696989301044209, -0.63108794432605275, -0.73083596427812403 },
  { 0.94226092211882051, -0.63108794432605275, -0.51958395003543356, 0.97908408768232291, -0.1361666490962464, -0.88788521840237555, 0.73083596427812403, 0.3984010898462414, -0.99766876919053926, 0.26979677115702427, 0.81696989301044209 },
  { 0.81696989301044209, -0.9422609221188204, 0.26979677115702427, 0.63108794432605297, -0.99766876919053926, 0.51958395003543356, 0.3984010898462414, -0.97908408768232302, 0.73083596427812403, 0.13616664909624709, -0.88788521840237555 },
  { 0.63108794432605297, -0.97908408768232302, 0.88788521840237522, -0.39840108984624156, -0.26979677115702522, 0.81696989301044209, -0.99766876919053926, 0.73083596427812403, -0.1361666490962464, -0.51958395003543356, 0.94226092211882051 },
  { 0.3984010898462414, -0.73083596427812403, 0.94226092211882051, -0.99766876919053926, 0.88788521840237522, -0.63108794432605275, 0.26979677115702427, 0.13616664909624709, -0.51958395003543356, 0.81696989301044209, -0.97908408768232302 },
  { 0.13616664909624709, -0.26979677115702522, 0.3984010898462414, -0.51958395003543356, 0.63108794432605297, -0.73083596427812403, 0.81696989301044209, -0.88788521840237555, 0.94226092211882051, -0.97908408768232302, 0.99766876919053915 }
};

__attribute__((target("avx2,fma")))
void radix23_z_t2_bwd_avx2(
    const double * __restrict__ zin,
    const double * __restrict__ zin_unused,
    double       * __restrict__ zout,
    double       * __restrict__ zout_unused,
    const double * tw_re, const double * tw_im,
    size_t Ls, size_t Gs, size_t OLs, size_t OGs, size_t count)
{
    (void)zin_unused; (void)zout_unused; (void)tw_im; (void)Gs; (void)OGs;
    double S[92] __attribute__((aligned(64)));  /* half-DFT spill: function-scope, L1-hot across iterations */
    size_t k = 0;
    for (; k + 2 <= count; k += 2) {
        const double *twp = tw_re + (k / 2) * (size_t)176;
        { /* ODD PASS 1 (pair order): legs -> X[0], pairs -> S[0..22] */
        const __m256d z0 = _mm256_loadu_pd(&zin[2*((size_t)0*Ls + k)]);
        _mm256_storeu_pd(&S[0], z0);
        const __m256d z1 = _mm256_loadu_pd(&zin[2*((size_t)1*Ls + k)]);
        const __m256d z22 = _mm256_loadu_pd(&zin[2*((size_t)22*Ls + k)]);
        const __m256d z23 = _mm256_add_pd(z1, z22);
        _mm256_storeu_pd(&S[4], z23);
        const __m256d z34 = _mm256_sub_pd(z1, z22);
        const __m256d z35 = _mm256_xor_pd(_mm256_permute_pd(z34, 0x5), _M_RE);
        _mm256_storeu_pd(&S[48], z35);
        const __m256d z59 = _mm256_add_pd(z0, z23);
        const __m256d z2 = _mm256_loadu_pd(&zin[2*((size_t)2*Ls + k)]);
        const __m256d z21 = _mm256_loadu_pd(&zin[2*((size_t)21*Ls + k)]);
        const __m256d z24 = _mm256_add_pd(z2, z21);
        _mm256_storeu_pd(&S[8], z24);
        const __m256d z36 = _mm256_sub_pd(z2, z21);
        const __m256d z37 = _mm256_xor_pd(_mm256_permute_pd(z36, 0x5), _M_RE);
        _mm256_storeu_pd(&S[52], z37);
        const __m256d z62 = _mm256_add_pd(z59, z24);
        const __m256d z3 = _mm256_loadu_pd(&zin[2*((size_t)3*Ls + k)]);
        const __m256d z20 = _mm256_loadu_pd(&zin[2*((size_t)20*Ls + k)]);
        const __m256d z25 = _mm256_add_pd(z3, z20);
        _mm256_storeu_pd(&S[12], z25);
        const __m256d z38 = _mm256_sub_pd(z3, z20);
        const __m256d z39 = _mm256_xor_pd(_mm256_permute_pd(z38, 0x5), _M_RE);
        _mm256_storeu_pd(&S[56], z39);
        const __m256d z65 = _mm256_add_pd(z62, z25);
        const __m256d z4 = _mm256_loadu_pd(&zin[2*((size_t)4*Ls + k)]);
        const __m256d z19 = _mm256_loadu_pd(&zin[2*((size_t)19*Ls + k)]);
        const __m256d z26 = _mm256_add_pd(z4, z19);
        _mm256_storeu_pd(&S[16], z26);
        const __m256d z40 = _mm256_sub_pd(z4, z19);
        const __m256d z41 = _mm256_xor_pd(_mm256_permute_pd(z40, 0x5), _M_RE);
        _mm256_storeu_pd(&S[60], z41);
        const __m256d z68 = _mm256_add_pd(z65, z26);
        const __m256d z5 = _mm256_loadu_pd(&zin[2*((size_t)5*Ls + k)]);
        const __m256d z18 = _mm256_loadu_pd(&zin[2*((size_t)18*Ls + k)]);
        const __m256d z27 = _mm256_add_pd(z5, z18);
        _mm256_storeu_pd(&S[20], z27);
        const __m256d z42 = _mm256_sub_pd(z5, z18);
        const __m256d z43 = _mm256_xor_pd(_mm256_permute_pd(z42, 0x5), _M_RE);
        _mm256_storeu_pd(&S[64], z43);
        const __m256d z71 = _mm256_add_pd(z68, z27);
        const __m256d z6 = _mm256_loadu_pd(&zin[2*((size_t)6*Ls + k)]);
        const __m256d z17 = _mm256_loadu_pd(&zin[2*((size_t)17*Ls + k)]);
        const __m256d z28 = _mm256_add_pd(z6, z17);
        _mm256_storeu_pd(&S[24], z28);
        const __m256d z44 = _mm256_sub_pd(z6, z17);
        const __m256d z45 = _mm256_xor_pd(_mm256_permute_pd(z44, 0x5), _M_RE);
        _mm256_storeu_pd(&S[68], z45);
        const __m256d z74 = _mm256_add_pd(z71, z28);
        const __m256d z7 = _mm256_loadu_pd(&zin[2*((size_t)7*Ls + k)]);
        const __m256d z16 = _mm256_loadu_pd(&zin[2*((size_t)16*Ls + k)]);
        const __m256d z29 = _mm256_add_pd(z7, z16);
        _mm256_storeu_pd(&S[28], z29);
        const __m256d z46 = _mm256_sub_pd(z7, z16);
        const __m256d z47 = _mm256_xor_pd(_mm256_permute_pd(z46, 0x5), _M_RE);
        _mm256_storeu_pd(&S[72], z47);
        const __m256d z77 = _mm256_add_pd(z74, z29);
        const __m256d z8 = _mm256_loadu_pd(&zin[2*((size_t)8*Ls + k)]);
        const __m256d z15 = _mm256_loadu_pd(&zin[2*((size_t)15*Ls + k)]);
        const __m256d z30 = _mm256_add_pd(z8, z15);
        _mm256_storeu_pd(&S[32], z30);
        const __m256d z48 = _mm256_sub_pd(z8, z15);
        const __m256d z49 = _mm256_xor_pd(_mm256_permute_pd(z48, 0x5), _M_RE);
        _mm256_storeu_pd(&S[76], z49);
        const __m256d z80 = _mm256_add_pd(z77, z30);
        const __m256d z9 = _mm256_loadu_pd(&zin[2*((size_t)9*Ls + k)]);
        const __m256d z14 = _mm256_loadu_pd(&zin[2*((size_t)14*Ls + k)]);
        const __m256d z31 = _mm256_add_pd(z9, z14);
        _mm256_storeu_pd(&S[36], z31);
        const __m256d z50 = _mm256_sub_pd(z9, z14);
        const __m256d z51 = _mm256_xor_pd(_mm256_permute_pd(z50, 0x5), _M_RE);
        _mm256_storeu_pd(&S[80], z51);
        const __m256d z83 = _mm256_add_pd(z80, z31);
        const __m256d z10 = _mm256_loadu_pd(&zin[2*((size_t)10*Ls + k)]);
        const __m256d z13 = _mm256_loadu_pd(&zin[2*((size_t)13*Ls + k)]);
        const __m256d z32 = _mm256_add_pd(z10, z13);
        _mm256_storeu_pd(&S[40], z32);
        const __m256d z52 = _mm256_sub_pd(z10, z13);
        const __m256d z53 = _mm256_xor_pd(_mm256_permute_pd(z52, 0x5), _M_RE);
        _mm256_storeu_pd(&S[84], z53);
        const __m256d z86 = _mm256_add_pd(z83, z32);
        const __m256d z11 = _mm256_loadu_pd(&zin[2*((size_t)11*Ls + k)]);
        const __m256d z12 = _mm256_loadu_pd(&zin[2*((size_t)12*Ls + k)]);
        const __m256d z33 = _mm256_add_pd(z11, z12);
        _mm256_storeu_pd(&S[44], z33);
        const __m256d z54 = _mm256_sub_pd(z11, z12);
        const __m256d z55 = _mm256_xor_pd(_mm256_permute_pd(z54, 0x5), _M_RE);
        _mm256_storeu_pd(&S[88], z55);
        const __m256d z89 = _mm256_add_pd(z86, z33);
        _mm256_storeu_pd(&zout[2*((size_t)0*OLs + k)], z89);
        }
        { /* ODD PASS 2: output pairs m = 1..6, term loop over S[] */
        const __m256d x0 = _mm256_loadu_pd(&S[0]);
        __m256d p0 = x0;
        __m256d q0 = _mm256_set1_pd(0.0);
        __m256d p1 = x0;
        __m256d q1 = _mm256_set1_pd(0.0);
        __m256d p2 = x0;
        __m256d q2 = _mm256_set1_pd(0.0);
        __m256d p3 = x0;
        __m256d q3 = _mm256_set1_pd(0.0);
        __m256d p4 = x0;
        __m256d q4 = _mm256_set1_pd(0.0);
        __m256d p5 = x0;
        __m256d q5 = _mm256_set1_pd(0.0);
        #pragma GCC unroll 1
        for (int i = 0; i < 11; i++) {
            const __m256d sv = _mm256_loadu_pd(&S[4 * (1 + i)]);
            const __m256d rv = _mm256_loadu_pd(&S[4 * (12 + i)]);
            p0 = _mm256_fmadd_pd(_mm256_set1_pd(_ODDC_23[0][i]), sv, p0);
            q0 = _mm256_fmadd_pd(_mm256_set1_pd(_ODDS_23[0][i]), rv, q0);
            p1 = _mm256_fmadd_pd(_mm256_set1_pd(_ODDC_23[1][i]), sv, p1);
            q1 = _mm256_fmadd_pd(_mm256_set1_pd(_ODDS_23[1][i]), rv, q1);
            p2 = _mm256_fmadd_pd(_mm256_set1_pd(_ODDC_23[2][i]), sv, p2);
            q2 = _mm256_fmadd_pd(_mm256_set1_pd(_ODDS_23[2][i]), rv, q2);
            p3 = _mm256_fmadd_pd(_mm256_set1_pd(_ODDC_23[3][i]), sv, p3);
            q3 = _mm256_fmadd_pd(_mm256_set1_pd(_ODDS_23[3][i]), rv, q3);
            p4 = _mm256_fmadd_pd(_mm256_set1_pd(_ODDC_23[4][i]), sv, p4);
            q4 = _mm256_fmadd_pd(_mm256_set1_pd(_ODDS_23[4][i]), rv, q4);
            p5 = _mm256_fmadd_pd(_mm256_set1_pd(_ODDC_23[5][i]), sv, p5);
            q5 = _mm256_fmadd_pd(_mm256_set1_pd(_ODDS_23[5][i]), rv, q5);
        }
        const __m256d a0 = _mm256_add_pd(p0, q0);
        const __m256d b0 = _mm256_sub_pd(p0, q0);
        const __m256d oa0 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[0]), a0, _mm256_mul_pd(_mm256_loadu_pd(&twp[4]), _mm256_permute_pd(a0, 0x5)));
        _mm256_storeu_pd(&zout[2*((size_t)1*OLs + k)], oa0);
        const __m256d ob0 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[168]), b0, _mm256_mul_pd(_mm256_loadu_pd(&twp[172]), _mm256_permute_pd(b0, 0x5)));
        _mm256_storeu_pd(&zout[2*((size_t)22*OLs + k)], ob0);
        const __m256d a1 = _mm256_add_pd(p1, q1);
        const __m256d b1 = _mm256_sub_pd(p1, q1);
        const __m256d oa1 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[8]), a1, _mm256_mul_pd(_mm256_loadu_pd(&twp[12]), _mm256_permute_pd(a1, 0x5)));
        _mm256_storeu_pd(&zout[2*((size_t)2*OLs + k)], oa1);
        const __m256d ob1 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[160]), b1, _mm256_mul_pd(_mm256_loadu_pd(&twp[164]), _mm256_permute_pd(b1, 0x5)));
        _mm256_storeu_pd(&zout[2*((size_t)21*OLs + k)], ob1);
        const __m256d a2 = _mm256_add_pd(p2, q2);
        const __m256d b2 = _mm256_sub_pd(p2, q2);
        const __m256d oa2 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[16]), a2, _mm256_mul_pd(_mm256_loadu_pd(&twp[20]), _mm256_permute_pd(a2, 0x5)));
        _mm256_storeu_pd(&zout[2*((size_t)3*OLs + k)], oa2);
        const __m256d ob2 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[152]), b2, _mm256_mul_pd(_mm256_loadu_pd(&twp[156]), _mm256_permute_pd(b2, 0x5)));
        _mm256_storeu_pd(&zout[2*((size_t)20*OLs + k)], ob2);
        const __m256d a3 = _mm256_add_pd(p3, q3);
        const __m256d b3 = _mm256_sub_pd(p3, q3);
        const __m256d oa3 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[24]), a3, _mm256_mul_pd(_mm256_loadu_pd(&twp[28]), _mm256_permute_pd(a3, 0x5)));
        _mm256_storeu_pd(&zout[2*((size_t)4*OLs + k)], oa3);
        const __m256d ob3 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[144]), b3, _mm256_mul_pd(_mm256_loadu_pd(&twp[148]), _mm256_permute_pd(b3, 0x5)));
        _mm256_storeu_pd(&zout[2*((size_t)19*OLs + k)], ob3);
        const __m256d a4 = _mm256_add_pd(p4, q4);
        const __m256d b4 = _mm256_sub_pd(p4, q4);
        const __m256d oa4 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[32]), a4, _mm256_mul_pd(_mm256_loadu_pd(&twp[36]), _mm256_permute_pd(a4, 0x5)));
        _mm256_storeu_pd(&zout[2*((size_t)5*OLs + k)], oa4);
        const __m256d ob4 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[136]), b4, _mm256_mul_pd(_mm256_loadu_pd(&twp[140]), _mm256_permute_pd(b4, 0x5)));
        _mm256_storeu_pd(&zout[2*((size_t)18*OLs + k)], ob4);
        const __m256d a5 = _mm256_add_pd(p5, q5);
        const __m256d b5 = _mm256_sub_pd(p5, q5);
        const __m256d oa5 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[40]), a5, _mm256_mul_pd(_mm256_loadu_pd(&twp[44]), _mm256_permute_pd(a5, 0x5)));
        _mm256_storeu_pd(&zout[2*((size_t)6*OLs + k)], oa5);
        const __m256d ob5 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[128]), b5, _mm256_mul_pd(_mm256_loadu_pd(&twp[132]), _mm256_permute_pd(b5, 0x5)));
        _mm256_storeu_pd(&zout[2*((size_t)17*OLs + k)], ob5);
        }
        { /* ODD PASS 2: output pairs m = 7..11, term loop over S[] */
        const __m256d x0 = _mm256_loadu_pd(&S[0]);
        __m256d p0 = x0;
        __m256d q0 = _mm256_set1_pd(0.0);
        __m256d p1 = x0;
        __m256d q1 = _mm256_set1_pd(0.0);
        __m256d p2 = x0;
        __m256d q2 = _mm256_set1_pd(0.0);
        __m256d p3 = x0;
        __m256d q3 = _mm256_set1_pd(0.0);
        __m256d p4 = x0;
        __m256d q4 = _mm256_set1_pd(0.0);
        #pragma GCC unroll 1
        for (int i = 0; i < 11; i++) {
            const __m256d sv = _mm256_loadu_pd(&S[4 * (1 + i)]);
            const __m256d rv = _mm256_loadu_pd(&S[4 * (12 + i)]);
            p0 = _mm256_fmadd_pd(_mm256_set1_pd(_ODDC_23[6][i]), sv, p0);
            q0 = _mm256_fmadd_pd(_mm256_set1_pd(_ODDS_23[6][i]), rv, q0);
            p1 = _mm256_fmadd_pd(_mm256_set1_pd(_ODDC_23[7][i]), sv, p1);
            q1 = _mm256_fmadd_pd(_mm256_set1_pd(_ODDS_23[7][i]), rv, q1);
            p2 = _mm256_fmadd_pd(_mm256_set1_pd(_ODDC_23[8][i]), sv, p2);
            q2 = _mm256_fmadd_pd(_mm256_set1_pd(_ODDS_23[8][i]), rv, q2);
            p3 = _mm256_fmadd_pd(_mm256_set1_pd(_ODDC_23[9][i]), sv, p3);
            q3 = _mm256_fmadd_pd(_mm256_set1_pd(_ODDS_23[9][i]), rv, q3);
            p4 = _mm256_fmadd_pd(_mm256_set1_pd(_ODDC_23[10][i]), sv, p4);
            q4 = _mm256_fmadd_pd(_mm256_set1_pd(_ODDS_23[10][i]), rv, q4);
        }
        const __m256d a0 = _mm256_add_pd(p0, q0);
        const __m256d b0 = _mm256_sub_pd(p0, q0);
        const __m256d oa0 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[48]), a0, _mm256_mul_pd(_mm256_loadu_pd(&twp[52]), _mm256_permute_pd(a0, 0x5)));
        _mm256_storeu_pd(&zout[2*((size_t)7*OLs + k)], oa0);
        const __m256d ob0 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[120]), b0, _mm256_mul_pd(_mm256_loadu_pd(&twp[124]), _mm256_permute_pd(b0, 0x5)));
        _mm256_storeu_pd(&zout[2*((size_t)16*OLs + k)], ob0);
        const __m256d a1 = _mm256_add_pd(p1, q1);
        const __m256d b1 = _mm256_sub_pd(p1, q1);
        const __m256d oa1 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[56]), a1, _mm256_mul_pd(_mm256_loadu_pd(&twp[60]), _mm256_permute_pd(a1, 0x5)));
        _mm256_storeu_pd(&zout[2*((size_t)8*OLs + k)], oa1);
        const __m256d ob1 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[112]), b1, _mm256_mul_pd(_mm256_loadu_pd(&twp[116]), _mm256_permute_pd(b1, 0x5)));
        _mm256_storeu_pd(&zout[2*((size_t)15*OLs + k)], ob1);
        const __m256d a2 = _mm256_add_pd(p2, q2);
        const __m256d b2 = _mm256_sub_pd(p2, q2);
        const __m256d oa2 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[64]), a2, _mm256_mul_pd(_mm256_loadu_pd(&twp[68]), _mm256_permute_pd(a2, 0x5)));
        _mm256_storeu_pd(&zout[2*((size_t)9*OLs + k)], oa2);
        const __m256d ob2 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[104]), b2, _mm256_mul_pd(_mm256_loadu_pd(&twp[108]), _mm256_permute_pd(b2, 0x5)));
        _mm256_storeu_pd(&zout[2*((size_t)14*OLs + k)], ob2);
        const __m256d a3 = _mm256_add_pd(p3, q3);
        const __m256d b3 = _mm256_sub_pd(p3, q3);
        const __m256d oa3 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[72]), a3, _mm256_mul_pd(_mm256_loadu_pd(&twp[76]), _mm256_permute_pd(a3, 0x5)));
        _mm256_storeu_pd(&zout[2*((size_t)10*OLs + k)], oa3);
        const __m256d ob3 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[96]), b3, _mm256_mul_pd(_mm256_loadu_pd(&twp[100]), _mm256_permute_pd(b3, 0x5)));
        _mm256_storeu_pd(&zout[2*((size_t)13*OLs + k)], ob3);
        const __m256d a4 = _mm256_add_pd(p4, q4);
        const __m256d b4 = _mm256_sub_pd(p4, q4);
        const __m256d oa4 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[80]), a4, _mm256_mul_pd(_mm256_loadu_pd(&twp[84]), _mm256_permute_pd(a4, 0x5)));
        _mm256_storeu_pd(&zout[2*((size_t)11*OLs + k)], oa4);
        const __m256d ob4 = _mm256_fmadd_pd(_mm256_loadu_pd(&twp[88]), b4, _mm256_mul_pd(_mm256_loadu_pd(&twp[92]), _mm256_permute_pd(b4, 0x5)));
        _mm256_storeu_pd(&zout[2*((size_t)12*OLs + k)], ob4);
        }
    }
    if (k < count) {  /* the odd blocked passes at VEX-128, one complex */
        const double *twp = tw_re + (k / 2) * (size_t)176;
        { /* ODD PASS 1 (pair order): legs -> X[0], pairs -> S[0..22] */
        const __m128d z0 = _mm_loadu_pd(&zin[2*((size_t)0*Ls + k)]);
        _mm_storeu_pd(&S[0], z0);
        const __m128d z1 = _mm_loadu_pd(&zin[2*((size_t)1*Ls + k)]);
        const __m128d z22 = _mm_loadu_pd(&zin[2*((size_t)22*Ls + k)]);
        const __m128d z23 = _mm_add_pd(z1, z22);
        _mm_storeu_pd(&S[4], z23);
        const __m128d z34 = _mm_sub_pd(z1, z22);
        const __m128d z35 = _mm_xor_pd(_mm_permute_pd(z34, 0x1), _M_RE_n);
        _mm_storeu_pd(&S[48], z35);
        const __m128d z59 = _mm_add_pd(z0, z23);
        const __m128d z2 = _mm_loadu_pd(&zin[2*((size_t)2*Ls + k)]);
        const __m128d z21 = _mm_loadu_pd(&zin[2*((size_t)21*Ls + k)]);
        const __m128d z24 = _mm_add_pd(z2, z21);
        _mm_storeu_pd(&S[8], z24);
        const __m128d z36 = _mm_sub_pd(z2, z21);
        const __m128d z37 = _mm_xor_pd(_mm_permute_pd(z36, 0x1), _M_RE_n);
        _mm_storeu_pd(&S[52], z37);
        const __m128d z62 = _mm_add_pd(z59, z24);
        const __m128d z3 = _mm_loadu_pd(&zin[2*((size_t)3*Ls + k)]);
        const __m128d z20 = _mm_loadu_pd(&zin[2*((size_t)20*Ls + k)]);
        const __m128d z25 = _mm_add_pd(z3, z20);
        _mm_storeu_pd(&S[12], z25);
        const __m128d z38 = _mm_sub_pd(z3, z20);
        const __m128d z39 = _mm_xor_pd(_mm_permute_pd(z38, 0x1), _M_RE_n);
        _mm_storeu_pd(&S[56], z39);
        const __m128d z65 = _mm_add_pd(z62, z25);
        const __m128d z4 = _mm_loadu_pd(&zin[2*((size_t)4*Ls + k)]);
        const __m128d z19 = _mm_loadu_pd(&zin[2*((size_t)19*Ls + k)]);
        const __m128d z26 = _mm_add_pd(z4, z19);
        _mm_storeu_pd(&S[16], z26);
        const __m128d z40 = _mm_sub_pd(z4, z19);
        const __m128d z41 = _mm_xor_pd(_mm_permute_pd(z40, 0x1), _M_RE_n);
        _mm_storeu_pd(&S[60], z41);
        const __m128d z68 = _mm_add_pd(z65, z26);
        const __m128d z5 = _mm_loadu_pd(&zin[2*((size_t)5*Ls + k)]);
        const __m128d z18 = _mm_loadu_pd(&zin[2*((size_t)18*Ls + k)]);
        const __m128d z27 = _mm_add_pd(z5, z18);
        _mm_storeu_pd(&S[20], z27);
        const __m128d z42 = _mm_sub_pd(z5, z18);
        const __m128d z43 = _mm_xor_pd(_mm_permute_pd(z42, 0x1), _M_RE_n);
        _mm_storeu_pd(&S[64], z43);
        const __m128d z71 = _mm_add_pd(z68, z27);
        const __m128d z6 = _mm_loadu_pd(&zin[2*((size_t)6*Ls + k)]);
        const __m128d z17 = _mm_loadu_pd(&zin[2*((size_t)17*Ls + k)]);
        const __m128d z28 = _mm_add_pd(z6, z17);
        _mm_storeu_pd(&S[24], z28);
        const __m128d z44 = _mm_sub_pd(z6, z17);
        const __m128d z45 = _mm_xor_pd(_mm_permute_pd(z44, 0x1), _M_RE_n);
        _mm_storeu_pd(&S[68], z45);
        const __m128d z74 = _mm_add_pd(z71, z28);
        const __m128d z7 = _mm_loadu_pd(&zin[2*((size_t)7*Ls + k)]);
        const __m128d z16 = _mm_loadu_pd(&zin[2*((size_t)16*Ls + k)]);
        const __m128d z29 = _mm_add_pd(z7, z16);
        _mm_storeu_pd(&S[28], z29);
        const __m128d z46 = _mm_sub_pd(z7, z16);
        const __m128d z47 = _mm_xor_pd(_mm_permute_pd(z46, 0x1), _M_RE_n);
        _mm_storeu_pd(&S[72], z47);
        const __m128d z77 = _mm_add_pd(z74, z29);
        const __m128d z8 = _mm_loadu_pd(&zin[2*((size_t)8*Ls + k)]);
        const __m128d z15 = _mm_loadu_pd(&zin[2*((size_t)15*Ls + k)]);
        const __m128d z30 = _mm_add_pd(z8, z15);
        _mm_storeu_pd(&S[32], z30);
        const __m128d z48 = _mm_sub_pd(z8, z15);
        const __m128d z49 = _mm_xor_pd(_mm_permute_pd(z48, 0x1), _M_RE_n);
        _mm_storeu_pd(&S[76], z49);
        const __m128d z80 = _mm_add_pd(z77, z30);
        const __m128d z9 = _mm_loadu_pd(&zin[2*((size_t)9*Ls + k)]);
        const __m128d z14 = _mm_loadu_pd(&zin[2*((size_t)14*Ls + k)]);
        const __m128d z31 = _mm_add_pd(z9, z14);
        _mm_storeu_pd(&S[36], z31);
        const __m128d z50 = _mm_sub_pd(z9, z14);
        const __m128d z51 = _mm_xor_pd(_mm_permute_pd(z50, 0x1), _M_RE_n);
        _mm_storeu_pd(&S[80], z51);
        const __m128d z83 = _mm_add_pd(z80, z31);
        const __m128d z10 = _mm_loadu_pd(&zin[2*((size_t)10*Ls + k)]);
        const __m128d z13 = _mm_loadu_pd(&zin[2*((size_t)13*Ls + k)]);
        const __m128d z32 = _mm_add_pd(z10, z13);
        _mm_storeu_pd(&S[40], z32);
        const __m128d z52 = _mm_sub_pd(z10, z13);
        const __m128d z53 = _mm_xor_pd(_mm_permute_pd(z52, 0x1), _M_RE_n);
        _mm_storeu_pd(&S[84], z53);
        const __m128d z86 = _mm_add_pd(z83, z32);
        const __m128d z11 = _mm_loadu_pd(&zin[2*((size_t)11*Ls + k)]);
        const __m128d z12 = _mm_loadu_pd(&zin[2*((size_t)12*Ls + k)]);
        const __m128d z33 = _mm_add_pd(z11, z12);
        _mm_storeu_pd(&S[44], z33);
        const __m128d z54 = _mm_sub_pd(z11, z12);
        const __m128d z55 = _mm_xor_pd(_mm_permute_pd(z54, 0x1), _M_RE_n);
        _mm_storeu_pd(&S[88], z55);
        const __m128d z89 = _mm_add_pd(z86, z33);
        _mm_storeu_pd(&zout[2*((size_t)0*OLs + k)], z89);
        }
        { /* ODD PASS 2: output pairs m = 1..6, term loop over S[] */
        const __m128d x0 = _mm_loadu_pd(&S[0]);
        __m128d p0 = x0;
        __m128d q0 = _mm_set1_pd(0.0);
        __m128d p1 = x0;
        __m128d q1 = _mm_set1_pd(0.0);
        __m128d p2 = x0;
        __m128d q2 = _mm_set1_pd(0.0);
        __m128d p3 = x0;
        __m128d q3 = _mm_set1_pd(0.0);
        __m128d p4 = x0;
        __m128d q4 = _mm_set1_pd(0.0);
        __m128d p5 = x0;
        __m128d q5 = _mm_set1_pd(0.0);
        #pragma GCC unroll 1
        for (int i = 0; i < 11; i++) {
            const __m128d sv = _mm_loadu_pd(&S[4 * (1 + i)]);
            const __m128d rv = _mm_loadu_pd(&S[4 * (12 + i)]);
            p0 = _mm_fmadd_pd(_mm_set1_pd(_ODDC_23[0][i]), sv, p0);
            q0 = _mm_fmadd_pd(_mm_set1_pd(_ODDS_23[0][i]), rv, q0);
            p1 = _mm_fmadd_pd(_mm_set1_pd(_ODDC_23[1][i]), sv, p1);
            q1 = _mm_fmadd_pd(_mm_set1_pd(_ODDS_23[1][i]), rv, q1);
            p2 = _mm_fmadd_pd(_mm_set1_pd(_ODDC_23[2][i]), sv, p2);
            q2 = _mm_fmadd_pd(_mm_set1_pd(_ODDS_23[2][i]), rv, q2);
            p3 = _mm_fmadd_pd(_mm_set1_pd(_ODDC_23[3][i]), sv, p3);
            q3 = _mm_fmadd_pd(_mm_set1_pd(_ODDS_23[3][i]), rv, q3);
            p4 = _mm_fmadd_pd(_mm_set1_pd(_ODDC_23[4][i]), sv, p4);
            q4 = _mm_fmadd_pd(_mm_set1_pd(_ODDS_23[4][i]), rv, q4);
            p5 = _mm_fmadd_pd(_mm_set1_pd(_ODDC_23[5][i]), sv, p5);
            q5 = _mm_fmadd_pd(_mm_set1_pd(_ODDS_23[5][i]), rv, q5);
        }
        const __m128d a0 = _mm_add_pd(p0, q0);
        const __m128d b0 = _mm_sub_pd(p0, q0);
        const __m128d oa0 = _mm_fmadd_pd(_mm_loadu_pd(&twp[0]), a0, _mm_mul_pd(_mm_loadu_pd(&twp[4]), _mm_permute_pd(a0, 0x1)));
        _mm_storeu_pd(&zout[2*((size_t)1*OLs + k)], oa0);
        const __m128d ob0 = _mm_fmadd_pd(_mm_loadu_pd(&twp[168]), b0, _mm_mul_pd(_mm_loadu_pd(&twp[172]), _mm_permute_pd(b0, 0x1)));
        _mm_storeu_pd(&zout[2*((size_t)22*OLs + k)], ob0);
        const __m128d a1 = _mm_add_pd(p1, q1);
        const __m128d b1 = _mm_sub_pd(p1, q1);
        const __m128d oa1 = _mm_fmadd_pd(_mm_loadu_pd(&twp[8]), a1, _mm_mul_pd(_mm_loadu_pd(&twp[12]), _mm_permute_pd(a1, 0x1)));
        _mm_storeu_pd(&zout[2*((size_t)2*OLs + k)], oa1);
        const __m128d ob1 = _mm_fmadd_pd(_mm_loadu_pd(&twp[160]), b1, _mm_mul_pd(_mm_loadu_pd(&twp[164]), _mm_permute_pd(b1, 0x1)));
        _mm_storeu_pd(&zout[2*((size_t)21*OLs + k)], ob1);
        const __m128d a2 = _mm_add_pd(p2, q2);
        const __m128d b2 = _mm_sub_pd(p2, q2);
        const __m128d oa2 = _mm_fmadd_pd(_mm_loadu_pd(&twp[16]), a2, _mm_mul_pd(_mm_loadu_pd(&twp[20]), _mm_permute_pd(a2, 0x1)));
        _mm_storeu_pd(&zout[2*((size_t)3*OLs + k)], oa2);
        const __m128d ob2 = _mm_fmadd_pd(_mm_loadu_pd(&twp[152]), b2, _mm_mul_pd(_mm_loadu_pd(&twp[156]), _mm_permute_pd(b2, 0x1)));
        _mm_storeu_pd(&zout[2*((size_t)20*OLs + k)], ob2);
        const __m128d a3 = _mm_add_pd(p3, q3);
        const __m128d b3 = _mm_sub_pd(p3, q3);
        const __m128d oa3 = _mm_fmadd_pd(_mm_loadu_pd(&twp[24]), a3, _mm_mul_pd(_mm_loadu_pd(&twp[28]), _mm_permute_pd(a3, 0x1)));
        _mm_storeu_pd(&zout[2*((size_t)4*OLs + k)], oa3);
        const __m128d ob3 = _mm_fmadd_pd(_mm_loadu_pd(&twp[144]), b3, _mm_mul_pd(_mm_loadu_pd(&twp[148]), _mm_permute_pd(b3, 0x1)));
        _mm_storeu_pd(&zout[2*((size_t)19*OLs + k)], ob3);
        const __m128d a4 = _mm_add_pd(p4, q4);
        const __m128d b4 = _mm_sub_pd(p4, q4);
        const __m128d oa4 = _mm_fmadd_pd(_mm_loadu_pd(&twp[32]), a4, _mm_mul_pd(_mm_loadu_pd(&twp[36]), _mm_permute_pd(a4, 0x1)));
        _mm_storeu_pd(&zout[2*((size_t)5*OLs + k)], oa4);
        const __m128d ob4 = _mm_fmadd_pd(_mm_loadu_pd(&twp[136]), b4, _mm_mul_pd(_mm_loadu_pd(&twp[140]), _mm_permute_pd(b4, 0x1)));
        _mm_storeu_pd(&zout[2*((size_t)18*OLs + k)], ob4);
        const __m128d a5 = _mm_add_pd(p5, q5);
        const __m128d b5 = _mm_sub_pd(p5, q5);
        const __m128d oa5 = _mm_fmadd_pd(_mm_loadu_pd(&twp[40]), a5, _mm_mul_pd(_mm_loadu_pd(&twp[44]), _mm_permute_pd(a5, 0x1)));
        _mm_storeu_pd(&zout[2*((size_t)6*OLs + k)], oa5);
        const __m128d ob5 = _mm_fmadd_pd(_mm_loadu_pd(&twp[128]), b5, _mm_mul_pd(_mm_loadu_pd(&twp[132]), _mm_permute_pd(b5, 0x1)));
        _mm_storeu_pd(&zout[2*((size_t)17*OLs + k)], ob5);
        }
        { /* ODD PASS 2: output pairs m = 7..11, term loop over S[] */
        const __m128d x0 = _mm_loadu_pd(&S[0]);
        __m128d p0 = x0;
        __m128d q0 = _mm_set1_pd(0.0);
        __m128d p1 = x0;
        __m128d q1 = _mm_set1_pd(0.0);
        __m128d p2 = x0;
        __m128d q2 = _mm_set1_pd(0.0);
        __m128d p3 = x0;
        __m128d q3 = _mm_set1_pd(0.0);
        __m128d p4 = x0;
        __m128d q4 = _mm_set1_pd(0.0);
        #pragma GCC unroll 1
        for (int i = 0; i < 11; i++) {
            const __m128d sv = _mm_loadu_pd(&S[4 * (1 + i)]);
            const __m128d rv = _mm_loadu_pd(&S[4 * (12 + i)]);
            p0 = _mm_fmadd_pd(_mm_set1_pd(_ODDC_23[6][i]), sv, p0);
            q0 = _mm_fmadd_pd(_mm_set1_pd(_ODDS_23[6][i]), rv, q0);
            p1 = _mm_fmadd_pd(_mm_set1_pd(_ODDC_23[7][i]), sv, p1);
            q1 = _mm_fmadd_pd(_mm_set1_pd(_ODDS_23[7][i]), rv, q1);
            p2 = _mm_fmadd_pd(_mm_set1_pd(_ODDC_23[8][i]), sv, p2);
            q2 = _mm_fmadd_pd(_mm_set1_pd(_ODDS_23[8][i]), rv, q2);
            p3 = _mm_fmadd_pd(_mm_set1_pd(_ODDC_23[9][i]), sv, p3);
            q3 = _mm_fmadd_pd(_mm_set1_pd(_ODDS_23[9][i]), rv, q3);
            p4 = _mm_fmadd_pd(_mm_set1_pd(_ODDC_23[10][i]), sv, p4);
            q4 = _mm_fmadd_pd(_mm_set1_pd(_ODDS_23[10][i]), rv, q4);
        }
        const __m128d a0 = _mm_add_pd(p0, q0);
        const __m128d b0 = _mm_sub_pd(p0, q0);
        const __m128d oa0 = _mm_fmadd_pd(_mm_loadu_pd(&twp[48]), a0, _mm_mul_pd(_mm_loadu_pd(&twp[52]), _mm_permute_pd(a0, 0x1)));
        _mm_storeu_pd(&zout[2*((size_t)7*OLs + k)], oa0);
        const __m128d ob0 = _mm_fmadd_pd(_mm_loadu_pd(&twp[120]), b0, _mm_mul_pd(_mm_loadu_pd(&twp[124]), _mm_permute_pd(b0, 0x1)));
        _mm_storeu_pd(&zout[2*((size_t)16*OLs + k)], ob0);
        const __m128d a1 = _mm_add_pd(p1, q1);
        const __m128d b1 = _mm_sub_pd(p1, q1);
        const __m128d oa1 = _mm_fmadd_pd(_mm_loadu_pd(&twp[56]), a1, _mm_mul_pd(_mm_loadu_pd(&twp[60]), _mm_permute_pd(a1, 0x1)));
        _mm_storeu_pd(&zout[2*((size_t)8*OLs + k)], oa1);
        const __m128d ob1 = _mm_fmadd_pd(_mm_loadu_pd(&twp[112]), b1, _mm_mul_pd(_mm_loadu_pd(&twp[116]), _mm_permute_pd(b1, 0x1)));
        _mm_storeu_pd(&zout[2*((size_t)15*OLs + k)], ob1);
        const __m128d a2 = _mm_add_pd(p2, q2);
        const __m128d b2 = _mm_sub_pd(p2, q2);
        const __m128d oa2 = _mm_fmadd_pd(_mm_loadu_pd(&twp[64]), a2, _mm_mul_pd(_mm_loadu_pd(&twp[68]), _mm_permute_pd(a2, 0x1)));
        _mm_storeu_pd(&zout[2*((size_t)9*OLs + k)], oa2);
        const __m128d ob2 = _mm_fmadd_pd(_mm_loadu_pd(&twp[104]), b2, _mm_mul_pd(_mm_loadu_pd(&twp[108]), _mm_permute_pd(b2, 0x1)));
        _mm_storeu_pd(&zout[2*((size_t)14*OLs + k)], ob2);
        const __m128d a3 = _mm_add_pd(p3, q3);
        const __m128d b3 = _mm_sub_pd(p3, q3);
        const __m128d oa3 = _mm_fmadd_pd(_mm_loadu_pd(&twp[72]), a3, _mm_mul_pd(_mm_loadu_pd(&twp[76]), _mm_permute_pd(a3, 0x1)));
        _mm_storeu_pd(&zout[2*((size_t)10*OLs + k)], oa3);
        const __m128d ob3 = _mm_fmadd_pd(_mm_loadu_pd(&twp[96]), b3, _mm_mul_pd(_mm_loadu_pd(&twp[100]), _mm_permute_pd(b3, 0x1)));
        _mm_storeu_pd(&zout[2*((size_t)13*OLs + k)], ob3);
        const __m128d a4 = _mm_add_pd(p4, q4);
        const __m128d b4 = _mm_sub_pd(p4, q4);
        const __m128d oa4 = _mm_fmadd_pd(_mm_loadu_pd(&twp[80]), a4, _mm_mul_pd(_mm_loadu_pd(&twp[84]), _mm_permute_pd(a4, 0x1)));
        _mm_storeu_pd(&zout[2*((size_t)11*OLs + k)], oa4);
        const __m128d ob4 = _mm_fmadd_pd(_mm_loadu_pd(&twp[88]), b4, _mm_mul_pd(_mm_loadu_pd(&twp[92]), _mm_permute_pd(b4, 0x1)));
        _mm_storeu_pd(&zout[2*((size_t)12*OLs + k)], ob4);
        }
    }
}
