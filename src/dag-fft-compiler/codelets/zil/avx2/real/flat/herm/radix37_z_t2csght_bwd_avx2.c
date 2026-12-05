/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix37_z_t2csght_bwd_avx2 - a 37-point backward DFT with twiddles that the kernel generates,
 * on columns that stand a stride apart, for all the groups of a stage in one call, at the edge of
 * a half spectrum.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   For each of `count` columns k: the backward DFT of the 37 legs zin[2*(l*Ls + k*Gs)] is taken,
 *   and then output p, for p = 1..36, is multiplied by its twiddle. Output p of column k goes to
 *   zout[2*(p*OLs + k*OGs)]. A column is one block of a stage of the flat chain: the columns
 *   stand Gs apart in the input and OGs apart in the output. The backward DFT is not normalized.
 *   The twiddles are generated from two tables. tw_re, for the stage: for each group of 2
 *   columns, one record for each base twiddle of the radix (4 of them), with the step of the
 *   twiddle from column to column raised to the base. tw_im, for the call: the twiddle of the
 *   first column raised to each base. The kernel forms a base twiddle as the product of the two,
 *   and the twiddles of the other legs from the bases. A record is 8 values: the cosines of the
 *   columns, each twice, then their sines with alternating sign.
 *   The exported function runs a whole stage in one call: Gs groups of `count` columns. Group g
 *   reads its columns from zin + 2*g*count*37*Ls and writes them at zout + 2*obase[g*count],
 *   where obase is a table of positions that is passed as the second argument; its part of tw_im
 *   starts 32*g values in. All this is repeated for the Ls positions inside a block. This is the
 *   first backward stage of a real transform: the loads read the half spectrum, and an input of
 *   the other half is the conjugate of its mirror, which the fourth argument locates.
 *   Any count of at least 1. The main loop takes 2 columns for each iteration; what it leaves:
 *   the last column in 128-bit vectors, with the same passes.
 *   The odd transform is taken in passes. Pass 1 forms the sums and the differences of the pairs
 *   of legs l and 37 - l, stores output 0, and parks the pairs in the array S[] on the stack. The
 *   later passes each take a block of 6 pairs of outputs p and 37 - p and read the parked values
 *   back. So the kernel holds about 12 values at once, where a body of one pass opens the sums of
 *   all 37 outputs together. Pass 1 loads the legs pair by pair. The loops over the parked values
 *   are kept as loops, and S[] is aligned to 64 bytes.
 *
 * Figures, one iteration of the main loop: 2 columns
 *   register width         256 bits (ymm): 4 doubles in a register, 16 registers
 *   arithmetic             380: 90 add/sub, 108 mul, 144 fused multiply-add, 38 sign flips
 *   shuffles               55
 *   loads / stores         57 / 74, and 36 broadcasts of a scalar
 *   values alive at once   86 at most, in the order written
 *   stack, GCC 16.2 -O3    88 stores, 123 reads (whole function, widest registers, S[] included)
 *
 * Made by
 *   gen_radix.exe 37 --cil-t2csght --cil-bwd --isa avx2 --uarch raptor_lake_avx2 --emit-c
 */
#include <immintrin.h>
#include <stddef.h>

static const __m256d _M_IM = { 0.0, -0.0, 0.0, -0.0 };  /* conj at the mirror */
static const __m128d _M_IM_n = { 0.0, -0.0 };  /* tail twin */
static const __m256d _M_RE = { -0.0, 0.0, -0.0, 0.0 };  /* negate re lanes: x*(+i) */
static const __m128d _M_RE_n = { -0.0, 0.0 };  /* tail twin */
/* odd blocked: the weights of output m (row m-1) at term i (column i), cos / sin of 2*pi*((i+1)*m mod 37)/37 */
static const double _ODDC_37[18][18] = {
  { 0.98561591034770846, 0.94287744546108421, 0.87301411316118815, 0.77803575431843952, 0.66067472339008149, 0.52430728355723166, 0.37285647778030861, 0.21067926999572642, 0.042441203196148462, -0.12701781974687876, -0.2928227712765501, -0.45020374481767339, -0.59463317630428658, -0.72195609395452442, -0.82850964924384207, -0.91122849038813558, -0.96773294693349887, -0.99639748854252652 },
  { 0.94287744546108421, 0.77803575431843952, 0.52430728355723166, 0.21067926999572642, -0.12701781974687876, -0.45020374481767339, -0.72195609395452442, -0.91122849038813558, -0.99639748854252652, -0.96773294693349887, -0.82850964924384241, -0.59463317630428647, -0.29282277127655032, 0.042441203196148219, 0.37285647778030839, 0.66067472339008115, 0.87301411316118838, 0.98561591034770835 },
  { 0.87301411316118815, 0.52430728355723166, 0.042441203196148462, -0.45020374481767339, -0.82850964924384207, -0.99639748854252652, -0.91122849038813569, -0.59463317630428647, -0.1270178197468792, 0.37285647778030839, 0.77803575431843952, 0.98561591034770835, 0.94287744546108421, 0.66067472339008149, 0.21067926999572642, -0.2928227712765501, -0.72195609395452442, -0.96773294693349887 },
  { 0.77803575431843952, 0.21067926999572642, -0.45020374481767339, -0.91122849038813558, -0.96773294693349887, -0.59463317630428647, 0.042441203196148219, 0.66067472339008115, 0.98561591034770835, 0.87301411316118815, 0.37285647778030861, -0.2928227712765501, -0.82850964924384207, -0.99639748854252652, -0.72195609395452465, -0.1270178197468792, 0.52430728355723111, 0.9428774454610841 },
  { 0.66067472339008149, -0.12701781974687876, -0.82850964924384207, -0.96773294693349887, -0.45020374481767361, 0.37285647778030839, 0.9428774454610841, 0.87301411316118815, 0.21067926999572642, -0.59463317630428658, -0.99639748854252652, -0.72195609395452465, 0.042441203196148219, 0.77803575431843952, 0.98561591034770846, 0.52430728355723166, -0.2928227712765501, -0.91122849038813558 },
  { 0.52430728355723166, -0.45020374481767339, -0.99639748854252652, -0.59463317630428647, 0.37285647778030839, 0.98561591034770835, 0.66067472339008149, -0.2928227712765501, -0.96773294693349887, -0.72195609395452465, 0.21067926999572661, 0.9428774454610841, 0.77803575431843952, -0.12701781974687876, -0.91122849038813558, -0.82850964924384241, 0.042441203196148219, 0.87301411316118838 },
  { 0.37285647778030861, -0.72195609395452442, -0.91122849038813569, 0.042441203196148219, 0.9428774454610841, 0.66067472339008149, -0.45020374481767339, -0.99639748854252652, -0.29282277127655032, 0.77803575431843952, 0.87301411316118815, -0.12701781974687876, -0.96773294693349887, -0.59463317630428647, 0.52430728355723111, 0.98561591034770846, 0.21067926999572642, -0.82850964924384207 },
  { 0.21067926999572642, -0.91122849038813558, -0.59463317630428647, 0.66067472339008115, 0.87301411316118815, -0.2928227712765501, -0.99639748854252652, -0.1270178197468792, 0.9428774454610841, 0.52430728355723166, -0.72195609395452442, -0.82850964924384241, 0.37285647778030839, 0.98561591034770846, 0.042441203196148462, -0.96773294693349887, -0.45020374481767361, 0.77803575431843952 },
  { 0.042441203196148462, -0.99639748854252652, -0.1270178197468792, 0.98561591034770835, 0.21067926999572642, -0.96773294693349887, -0.29282277127655032, 0.9428774454610841, 0.37285647778030861, -0.91122849038813558, -0.45020374481767361, 0.87301411316118838, 0.52430728355723166, -0.82850964924384207, -0.59463317630428647, 0.77803575431843952, 0.66067472339008149, -0.72195609395452442 },
  { -0.12701781974687876, -0.96773294693349887, 0.37285647778030839, 0.87301411316118815, -0.59463317630428658, -0.72195609395452465, 0.77803575431843952, 0.52430728355723166, -0.91122849038813558, -0.29282277127655032, 0.98561591034770835, 0.042441203196148462, -0.99639748854252652, 0.21067926999572661, 0.94287744546108421, -0.45020374481767339, -0.82850964924384241, 0.66067472339008115 },
  { -0.2928227712765501, -0.82850964924384241, 0.77803575431843952, 0.37285647778030861, -0.99639748854252652, 0.21067926999572661, 0.87301411316118815, -0.72195609395452442, -0.45020374481767361, 0.98561591034770835, -0.12701781974687876, -0.91122849038813569, 0.66067472339008115, 0.52430728355723166, -0.96773294693349887, 0.042441203196148219, 0.94287744546108421, -0.59463317630428658 },
  { -0.45020374481767339, -0.59463317630428647, 0.98561591034770835, -0.2928227712765501, -0.72195609395452465, 0.9428774454610841, -0.12701781974687876, -0.82850964924384241, 0.87301411316118838, 0.042441203196148462, -0.91122849038813569, 0.77803575431843952, 0.21067926999572642, -0.96773294693349887, 0.66067472339008115, 0.37285647778030861, -0.99639748854252652, 0.52430728355723111 },
  { -0.59463317630428658, -0.29282277127655032, 0.94287744546108421, -0.82850964924384207, 0.042441203196148219, 0.77803575431843952, -0.96773294693349887, 0.37285647778030839, 0.52430728355723166, -0.99639748854252652, 0.66067472339008115, 0.21067926999572642, -0.91122849038813569, 0.87301411316118838, -0.12701781974687876, -0.72195609395452465, 0.98561591034770835, -0.45020374481767339 },
  { -0.72195609395452442, 0.042441203196148219, 0.66067472339008149, -0.99639748854252652, 0.77803575431843952, -0.12701781974687876, -0.59463317630428647, 0.98561591034770846, -0.82850964924384207, 0.21067926999572661, 0.52430728355723166, -0.96773294693349887, 0.87301411316118838, -0.2928227712765501, -0.45020374481767361, 0.94287744546108421, -0.91122849038813558, 0.37285647778030839 },
  { -0.82850964924384207, 0.37285647778030839, 0.21067926999572642, -0.72195609395452465, 0.98561591034770846, -0.91122849038813558, 0.52430728355723111, 0.042441203196148462, -0.59463317630428647, 0.94287744546108421, -0.96773294693349887, 0.66067472339008115, -0.12701781974687876, -0.45020374481767361, 0.87301411316118815, -0.99639748854252652, 0.77803575431843952, -0.2928227712765501 },
  { -0.91122849038813558, 0.66067472339008115, -0.2928227712765501, -0.1270178197468792, 0.52430728355723166, -0.82850964924384241, 0.98561591034770846, -0.96773294693349887, 0.77803575431843952, -0.45020374481767339, 0.042441203196148219, 0.37285647778030861, -0.72195609395452465, 0.94287744546108421, -0.99639748854252652, 0.87301411316118838, -0.59463317630428658, 0.21067926999572661 },
  { -0.96773294693349887, 0.87301411316118838, -0.72195609395452442, 0.52430728355723111, -0.2928227712765501, 0.042441203196148219, 0.21067926999572642, -0.45020374481767361, 0.66067472339008149, -0.82850964924384241, 0.94287744546108421, -0.99639748854252652, 0.98561591034770835, -0.91122849038813558, 0.77803575431843952, -0.59463317630428658, 0.37285647778030839, -0.12701781974687876 },
  { -0.99639748854252652, 0.98561591034770835, -0.96773294693349887, 0.9428774454610841, -0.91122849038813558, 0.87301411316118838, -0.82850964924384207, 0.77803575431843952, -0.72195609395452442, 0.66067472339008115, -0.59463317630428658, 0.52430728355723111, -0.45020374481767339, 0.37285647778030839, -0.2928227712765501, 0.21067926999572661, -0.12701781974687876, 0.042441203196148219 }
};
static const double _ODDS_37[18][18] = {
  { 0.16900082032184907, 0.33313979474205757, 0.48769494381363454, 0.62821999729564226, 0.75067230525272433, 0.85152913773331129, 0.92788902729650935, 0.97755523894768614, 0.99909896620468142, 0.99190043525887683, 0.95616673473925107, 0.89292585814956849, 0.80399713036694054, 0.6919388689775462, 0.55997478613759544, 0.41190124824399282, 0.25197806138512502, 0.084805924475509498 },
  { 0.33313979474205757, 0.62821999729564226, 0.85152913773331129, 0.97755523894768614, 0.99190043525887683, 0.89292585814956849, 0.6919388689775462, 0.41190124824399282, 0.084805924475509498, -0.25197806138512518, -0.55997478613759488, -0.80399713036694065, -0.95616673473925096, -0.99909896620468153, -0.92788902729650946, -0.75067230525272455, -0.48769494381363421, -0.16900082032184968 },
  { 0.48769494381363454, 0.85152913773331129, 0.99909896620468142, 0.89292585814956849, 0.55997478613759544, 0.084805924475509498, -0.4119012482439926, -0.80399713036694065, -0.99190043525887683, -0.92788902729650946, -0.62821999729564226, -0.16900082032184968, 0.33313979474205757, 0.75067230525272433, 0.97755523894768614, 0.95616673473925107, 0.6919388689775462, 0.25197806138512502 },
  { 0.62821999729564226, 0.97755523894768614, 0.89292585814956849, 0.41190124824399282, -0.25197806138512518, -0.80399713036694065, -0.99909896620468153, -0.75067230525272455, -0.16900082032184968, 0.48769494381363454, 0.92788902729650935, 0.95616673473925107, 0.55997478613759544, -0.084805924475508818, -0.69193886897754608, -0.99190043525887683, -0.85152913773331174, -0.33313979474205768 },
  { 0.75067230525272433, 0.99190043525887683, 0.55997478613759544, -0.25197806138512518, -0.89292585814956837, -0.92788902729650946, -0.33313979474205768, 0.48769494381363454, 0.97755523894768614, 0.80399713036694054, 0.084805924475509498, -0.69193886897754608, -0.99909896620468153, -0.62821999729564226, 0.16900082032184907, 0.85152913773331129, 0.95616673473925107, 0.41190124824399282 },
  { 0.85152913773331129, 0.89292585814956849, 0.084805924475509498, -0.80399713036694065, -0.92788902729650946, -0.16900082032184968, 0.75067230525272433, 0.95616673473925107, 0.25197806138512502, -0.69193886897754608, -0.97755523894768614, -0.33313979474205768, 0.62821999729564226, 0.99190043525887683, 0.41190124824399282, -0.55997478613759488, -0.99909896620468153, -0.48769494381363421 },
  { 0.92788902729650935, 0.6919388689775462, -0.4119012482439926, -0.99909896620468153, -0.33313979474205768, 0.75067230525272433, 0.89292585814956849, -0.084805924475508818, -0.95616673473925096, -0.62821999729564226, 0.48769494381363454, 0.99190043525887683, 0.25197806138512502, -0.80399713036694065, -0.85152913773331174, 0.16900082032184907, 0.97755523894768614, 0.55997478613759544 },
  { 0.97755523894768614, 0.41190124824399282, -0.80399713036694065, -0.75067230525272455, 0.48769494381363454, 0.95616673473925107, -0.084805924475508818, -0.99190043525887683, -0.33313979474205768, 0.85152913773331129, 0.6919388689775462, -0.55997478613759488, -0.92788902729650946, 0.16900082032184907, 0.99909896620468142, 0.25197806138512502, -0.89292585814956837, -0.62821999729564226 },
  { 0.99909896620468142, 0.084805924475509498, -0.99190043525887683, -0.16900082032184968, 0.97755523894768614, 0.25197806138512502, -0.95616673473925096, -0.33313979474205768, 0.92788902729650935, 0.41190124824399282, -0.89292585814956837, -0.48769494381363421, 0.85152913773331129, 0.55997478613759544, -0.80399713036694065, -0.62821999729564226, 0.75067230525272433, 0.6919388689775462 },
  { 0.99190043525887683, -0.25197806138512518, -0.92788902729650946, 0.48769494381363454, 0.80399713036694054, -0.69193886897754608, -0.62821999729564226, 0.85152913773331129, 0.41190124824399282, -0.95616673473925096, -0.16900082032184968, 0.99909896620468142, -0.084805924475508818, -0.97755523894768614, 0.33313979474205757, 0.89292585814956849, -0.55997478613759488, -0.75067230525272455 },
  { 0.95616673473925107, -0.55997478613759488, -0.62821999729564226, 0.92788902729650935, 0.084805924475509498, -0.97755523894768614, 0.48769494381363454, 0.6919388689775462, -0.89292585814956837, -0.16900082032184968, 0.99190043525887683, -0.4119012482439926, -0.75067230525272455, 0.85152913773331129, 0.25197806138512502, -0.99909896620468153, 0.33313979474205757, 0.80399713036694054 },
  { 0.89292585814956849, -0.80399713036694065, -0.16900082032184968, 0.95616673473925107, -0.69193886897754608, -0.33313979474205768, 0.99190043525887683, -0.55997478613759488, -0.48769494381363421, 0.99909896620468142, -0.4119012482439926, -0.62821999729564226, 0.97755523894768614, -0.25197806138512518, -0.75067230525272455, 0.92788902729650935, -0.084805924475508818, -0.85152913773331174 },
  { 0.80399713036694054, -0.95616673473925096, 0.33313979474205757, 0.55997478613759544, -0.99909896620468153, 0.62821999729564226, 0.25197806138512502, -0.92788902729650946, 0.85152913773331129, -0.084805924475508818, -0.75067230525272455, 0.97755523894768614, -0.4119012482439926, -0.48769494381363421, 0.99190043525887683, -0.69193886897754608, -0.16900082032184968, 0.89292585814956849 },
  { 0.6919388689775462, -0.99909896620468153, 0.75067230525272433, -0.084805924475508818, -0.62821999729564226, 0.99190043525887683, -0.80399713036694065, 0.16900082032184907, 0.55997478613759544, -0.97755523894768614, 0.85152913773331129, -0.25197806138512518, -0.48769494381363421, 0.95616673473925107, -0.89292585814956837, 0.33313979474205757, 0.41190124824399282, -0.92788902729650946 },
  { 0.55997478613759544, -0.92788902729650946, 0.97755523894768614, -0.69193886897754608, 0.16900082032184907, 0.41190124824399282, -0.85152913773331174, 0.99909896620468142, -0.80399713036694065, 0.33313979474205757, 0.25197806138512502, -0.75067230525272455, 0.99190043525887683, -0.89292585814956837, 0.48769494381363454, 0.084805924475509498, -0.62821999729564226, 0.95616673473925107 },
  { 0.41190124824399282, -0.75067230525272455, 0.95616673473925107, -0.99190043525887683, 0.85152913773331129, -0.55997478613759488, 0.16900082032184907, 0.25197806138512502, -0.62821999729564226, 0.89292585814956849, -0.99909896620468153, 0.92788902729650935, -0.69193886897754608, 0.33313979474205757, 0.084805924475509498, -0.48769494381363421, 0.80399713036694054, -0.97755523894768614 },
  { 0.25197806138512502, -0.48769494381363421, 0.6919388689775462, -0.85152913773331174, 0.95616673473925107, -0.99909896620468153, 0.97755523894768614, -0.89292585814956837, 0.75067230525272433, -0.55997478613759488, 0.33313979474205757, -0.084805924475508818, -0.16900082032184968, 0.41190124824399282, -0.62821999729564226, 0.80399713036694054, -0.92788902729650946, 0.99190043525887683 },
  { 0.084805924475509498, -0.16900082032184968, 0.25197806138512502, -0.33313979474205768, 0.41190124824399282, -0.48769494381363421, 0.55997478613759544, -0.62821999729564226, 0.6919388689775462, -0.75067230525272455, 0.80399713036694054, -0.85152913773331174, 0.89292585814956849, -0.92788902729650946, 0.95616673473925107, -0.97755523894768614, 0.99190043525887683, -0.99909896620468153 }
};

static __attribute__((always_inline)) inline void _t2csght37_body(
    const double * __restrict__ zin,
    const double * __restrict__ zin_unused,
    double       * __restrict__ zout,
    double       * __restrict__ zout_unused,
    const double * tw_re, const double * tw_im,
    size_t Ls, size_t Gs, size_t OLs, size_t OGs, size_t count)
{
    (void)zin_unused; (void)zout_unused; (void)tw_im; (void)Gs; (void)OGs;
    const size_t _d0 = (size_t)(zin - zout_unused) / 2;   /* this column's place in the half spectrum */
    double S[148] __attribute__((aligned(64)));  /* half-DFT spill: function-scope, L1-hot across iterations */
    const __m256d _wgc0 = _mm256_loadu_pd(&tw_im[0]);
    const __m256d _wgs0 = _mm256_loadu_pd(&tw_im[4]);
    const __m256d _wgc1 = _mm256_loadu_pd(&tw_im[8]);
    const __m256d _wgs1 = _mm256_loadu_pd(&tw_im[12]);
    const __m256d _wgc2 = _mm256_loadu_pd(&tw_im[16]);
    const __m256d _wgs2 = _mm256_loadu_pd(&tw_im[20]);
    const __m256d _wgc3 = _mm256_loadu_pd(&tw_im[24]);
    const __m256d _wgs3 = _mm256_loadu_pd(&tw_im[28]);
    size_t k = 0;
    for (; k + 2 <= count; k += 2) {
        const double *twp = tw_re + (k / 2) * (size_t)32;
        const __m256d _t1c0 = _mm256_loadu_pd(&twp[0]);
        const __m256d _t1s0 = _mm256_loadu_pd(&twp[4]);
        const __m256d _wc1 = _mm256_fnmadd_pd(_t1s0, _wgs0, _mm256_mul_pd(_t1c0, _wgc0));
        const __m256d _ws1 = _mm256_fmadd_pd(_t1c0, _wgs0, _mm256_mul_pd(_t1s0, _wgc0));
        const __m256d _t1c1 = _mm256_loadu_pd(&twp[8]);
        const __m256d _t1s1 = _mm256_loadu_pd(&twp[12]);
        const __m256d _wc3 = _mm256_fnmadd_pd(_t1s1, _wgs1, _mm256_mul_pd(_t1c1, _wgc1));
        const __m256d _ws3 = _mm256_fmadd_pd(_t1c1, _wgs1, _mm256_mul_pd(_t1s1, _wgc1));
        const __m256d _t1c2 = _mm256_loadu_pd(&twp[16]);
        const __m256d _t1s2 = _mm256_loadu_pd(&twp[20]);
        const __m256d _wc9 = _mm256_fnmadd_pd(_t1s2, _wgs2, _mm256_mul_pd(_t1c2, _wgc2));
        const __m256d _ws9 = _mm256_fmadd_pd(_t1c2, _wgs2, _mm256_mul_pd(_t1s2, _wgc2));
        const __m256d _t1c3 = _mm256_loadu_pd(&twp[24]);
        const __m256d _t1s3 = _mm256_loadu_pd(&twp[28]);
        const __m256d _wc27 = _mm256_fnmadd_pd(_t1s3, _wgs3, _mm256_mul_pd(_t1c3, _wgc3));
        const __m256d _ws27 = _mm256_fmadd_pd(_t1c3, _wgs3, _mm256_mul_pd(_t1s3, _wgc3));
        const __m256d _wc2 = _mm256_fmadd_pd(_ws1, _ws3, _mm256_mul_pd(_wc1, _wc3));
        const __m256d _ws2 = _mm256_fnmadd_pd(_ws1, _wc3, _mm256_mul_pd(_wc1, _ws3));
        const __m256d _wc4 = _mm256_fnmadd_pd(_ws1, _ws3, _mm256_mul_pd(_wc1, _wc3));
        const __m256d _ws4 = _mm256_fmadd_pd(_wc1, _ws3, _mm256_mul_pd(_ws1, _wc3));
        const __m256d _wc5 = _mm256_fmadd_pd(_ws4, _ws9, _mm256_mul_pd(_wc4, _wc9));
        const __m256d _ws5 = _mm256_fnmadd_pd(_ws4, _wc9, _mm256_mul_pd(_wc4, _ws9));
        const __m256d _wc6 = _mm256_fmadd_pd(_ws3, _ws9, _mm256_mul_pd(_wc3, _wc9));
        const __m256d _ws6 = _mm256_fnmadd_pd(_ws3, _wc9, _mm256_mul_pd(_wc3, _ws9));
        const __m256d _wc7 = _mm256_fmadd_pd(_ws2, _ws9, _mm256_mul_pd(_wc2, _wc9));
        const __m256d _ws7 = _mm256_fnmadd_pd(_ws2, _wc9, _mm256_mul_pd(_wc2, _ws9));
        const __m256d _wc8 = _mm256_fmadd_pd(_ws1, _ws9, _mm256_mul_pd(_wc1, _wc9));
        const __m256d _ws8 = _mm256_fnmadd_pd(_ws1, _wc9, _mm256_mul_pd(_wc1, _ws9));
        const __m256d _wc10 = _mm256_fnmadd_pd(_ws1, _ws9, _mm256_mul_pd(_wc1, _wc9));
        const __m256d _ws10 = _mm256_fmadd_pd(_wc1, _ws9, _mm256_mul_pd(_ws1, _wc9));
        const __m256d _wc11 = _mm256_fnmadd_pd(_ws2, _ws9, _mm256_mul_pd(_wc2, _wc9));
        const __m256d _ws11 = _mm256_fmadd_pd(_wc2, _ws9, _mm256_mul_pd(_ws2, _wc9));
        const __m256d _wc12 = _mm256_fnmadd_pd(_ws3, _ws9, _mm256_mul_pd(_wc3, _wc9));
        const __m256d _ws12 = _mm256_fmadd_pd(_wc3, _ws9, _mm256_mul_pd(_ws3, _wc9));
        const __m256d _wc13 = _mm256_fnmadd_pd(_ws4, _ws9, _mm256_mul_pd(_wc4, _wc9));
        const __m256d _ws13 = _mm256_fmadd_pd(_wc4, _ws9, _mm256_mul_pd(_ws4, _wc9));
        const __m256d _wc14 = _mm256_fmadd_pd(_ws13, _ws27, _mm256_mul_pd(_wc13, _wc27));
        const __m256d _ws14 = _mm256_fnmadd_pd(_ws13, _wc27, _mm256_mul_pd(_wc13, _ws27));
        const __m256d _wc15 = _mm256_fmadd_pd(_ws12, _ws27, _mm256_mul_pd(_wc12, _wc27));
        const __m256d _ws15 = _mm256_fnmadd_pd(_ws12, _wc27, _mm256_mul_pd(_wc12, _ws27));
        const __m256d _wc16 = _mm256_fmadd_pd(_ws11, _ws27, _mm256_mul_pd(_wc11, _wc27));
        const __m256d _ws16 = _mm256_fnmadd_pd(_ws11, _wc27, _mm256_mul_pd(_wc11, _ws27));
        const __m256d _wc17 = _mm256_fmadd_pd(_ws10, _ws27, _mm256_mul_pd(_wc10, _wc27));
        const __m256d _ws17 = _mm256_fnmadd_pd(_ws10, _wc27, _mm256_mul_pd(_wc10, _ws27));
        const __m256d _wc18 = _mm256_fmadd_pd(_ws9, _ws27, _mm256_mul_pd(_wc9, _wc27));
        const __m256d _ws18 = _mm256_fnmadd_pd(_ws9, _wc27, _mm256_mul_pd(_wc9, _ws27));
        const __m256d _wc19 = _mm256_fmadd_pd(_ws8, _ws27, _mm256_mul_pd(_wc8, _wc27));
        const __m256d _ws19 = _mm256_fnmadd_pd(_ws8, _wc27, _mm256_mul_pd(_wc8, _ws27));
        const __m256d _wc20 = _mm256_fmadd_pd(_ws7, _ws27, _mm256_mul_pd(_wc7, _wc27));
        const __m256d _ws20 = _mm256_fnmadd_pd(_ws7, _wc27, _mm256_mul_pd(_wc7, _ws27));
        const __m256d _wc21 = _mm256_fmadd_pd(_ws6, _ws27, _mm256_mul_pd(_wc6, _wc27));
        const __m256d _ws21 = _mm256_fnmadd_pd(_ws6, _wc27, _mm256_mul_pd(_wc6, _ws27));
        const __m256d _wc22 = _mm256_fmadd_pd(_ws5, _ws27, _mm256_mul_pd(_wc5, _wc27));
        const __m256d _ws22 = _mm256_fnmadd_pd(_ws5, _wc27, _mm256_mul_pd(_wc5, _ws27));
        const __m256d _wc23 = _mm256_fmadd_pd(_ws4, _ws27, _mm256_mul_pd(_wc4, _wc27));
        const __m256d _ws23 = _mm256_fnmadd_pd(_ws4, _wc27, _mm256_mul_pd(_wc4, _ws27));
        const __m256d _wc24 = _mm256_fmadd_pd(_ws3, _ws27, _mm256_mul_pd(_wc3, _wc27));
        const __m256d _ws24 = _mm256_fnmadd_pd(_ws3, _wc27, _mm256_mul_pd(_wc3, _ws27));
        const __m256d _wc25 = _mm256_fmadd_pd(_ws2, _ws27, _mm256_mul_pd(_wc2, _wc27));
        const __m256d _ws25 = _mm256_fnmadd_pd(_ws2, _wc27, _mm256_mul_pd(_wc2, _ws27));
        const __m256d _wc26 = _mm256_fmadd_pd(_ws1, _ws27, _mm256_mul_pd(_wc1, _wc27));
        const __m256d _ws26 = _mm256_fnmadd_pd(_ws1, _wc27, _mm256_mul_pd(_wc1, _ws27));
        const __m256d _wc28 = _mm256_fnmadd_pd(_ws1, _ws27, _mm256_mul_pd(_wc1, _wc27));
        const __m256d _ws28 = _mm256_fmadd_pd(_wc1, _ws27, _mm256_mul_pd(_ws1, _wc27));
        const __m256d _wc29 = _mm256_fnmadd_pd(_ws2, _ws27, _mm256_mul_pd(_wc2, _wc27));
        const __m256d _ws29 = _mm256_fmadd_pd(_wc2, _ws27, _mm256_mul_pd(_ws2, _wc27));
        const __m256d _wc30 = _mm256_fnmadd_pd(_ws3, _ws27, _mm256_mul_pd(_wc3, _wc27));
        const __m256d _ws30 = _mm256_fmadd_pd(_wc3, _ws27, _mm256_mul_pd(_ws3, _wc27));
        const __m256d _wc31 = _mm256_fnmadd_pd(_ws4, _ws27, _mm256_mul_pd(_wc4, _wc27));
        const __m256d _ws31 = _mm256_fmadd_pd(_wc4, _ws27, _mm256_mul_pd(_ws4, _wc27));
        const __m256d _wc32 = _mm256_fnmadd_pd(_ws5, _ws27, _mm256_mul_pd(_wc5, _wc27));
        const __m256d _ws32 = _mm256_fmadd_pd(_wc5, _ws27, _mm256_mul_pd(_ws5, _wc27));
        const __m256d _wc33 = _mm256_fnmadd_pd(_ws6, _ws27, _mm256_mul_pd(_wc6, _wc27));
        const __m256d _ws33 = _mm256_fmadd_pd(_wc6, _ws27, _mm256_mul_pd(_ws6, _wc27));
        const __m256d _wc34 = _mm256_fnmadd_pd(_ws7, _ws27, _mm256_mul_pd(_wc7, _wc27));
        const __m256d _ws34 = _mm256_fmadd_pd(_wc7, _ws27, _mm256_mul_pd(_ws7, _wc27));
        const __m256d _wc35 = _mm256_fnmadd_pd(_ws8, _ws27, _mm256_mul_pd(_wc8, _wc27));
        const __m256d _ws35 = _mm256_fmadd_pd(_wc8, _ws27, _mm256_mul_pd(_ws8, _wc27));
        const __m256d _wc36 = _mm256_fnmadd_pd(_ws9, _ws27, _mm256_mul_pd(_wc9, _wc27));
        const __m256d _ws36 = _mm256_fmadd_pd(_wc9, _ws27, _mm256_mul_pd(_ws9, _wc27));
        /* gen2/log3: 4 bases = T1[pair] x T2, 32 legs derived */
        { /* ODD PASS 1 (pair order): legs -> X[0], pairs -> S[0..36] */
        const __m256d z0 = _mm256_loadu2_m128d(&zin[2*((size_t)0*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)0*Ls + (size_t)k*Gs)]);
        _mm256_storeu_pd(&S[0], z0);
        const __m256d z1 = _mm256_loadu2_m128d(&zin[2*((size_t)1*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)1*Ls + (size_t)k*Gs)]);
        const __m256d z36 = _mm256_xor_pd(_mm256_loadu2_m128d(zin_unused - 2*(_d0 + ((size_t)k + 1)*Gs + (size_t)36*Ls), zin_unused - 2*(_d0 + (size_t)k*Gs + (size_t)36*Ls)), _M_IM);
        const __m256d z37 = _mm256_add_pd(z1, z36);
        _mm256_storeu_pd(&S[4], z37);
        const __m256d z55 = _mm256_sub_pd(z1, z36);
        const __m256d z56 = _mm256_xor_pd(_mm256_permute_pd(z55, 0x5), _M_RE);
        _mm256_storeu_pd(&S[76], z56);
        const __m256d z94 = _mm256_add_pd(z0, z37);
        const __m256d z2 = _mm256_loadu2_m128d(&zin[2*((size_t)2*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)2*Ls + (size_t)k*Gs)]);
        const __m256d z35 = _mm256_xor_pd(_mm256_loadu2_m128d(zin_unused - 2*(_d0 + ((size_t)k + 1)*Gs + (size_t)35*Ls), zin_unused - 2*(_d0 + (size_t)k*Gs + (size_t)35*Ls)), _M_IM);
        const __m256d z38 = _mm256_add_pd(z2, z35);
        _mm256_storeu_pd(&S[8], z38);
        const __m256d z57 = _mm256_sub_pd(z2, z35);
        const __m256d z58 = _mm256_xor_pd(_mm256_permute_pd(z57, 0x5), _M_RE);
        _mm256_storeu_pd(&S[80], z58);
        const __m256d z97 = _mm256_add_pd(z94, z38);
        const __m256d z3 = _mm256_loadu2_m128d(&zin[2*((size_t)3*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)3*Ls + (size_t)k*Gs)]);
        const __m256d z34 = _mm256_xor_pd(_mm256_loadu2_m128d(zin_unused - 2*(_d0 + ((size_t)k + 1)*Gs + (size_t)34*Ls), zin_unused - 2*(_d0 + (size_t)k*Gs + (size_t)34*Ls)), _M_IM);
        const __m256d z39 = _mm256_add_pd(z3, z34);
        _mm256_storeu_pd(&S[12], z39);
        const __m256d z59 = _mm256_sub_pd(z3, z34);
        const __m256d z60 = _mm256_xor_pd(_mm256_permute_pd(z59, 0x5), _M_RE);
        _mm256_storeu_pd(&S[84], z60);
        const __m256d z100 = _mm256_add_pd(z97, z39);
        const __m256d z4 = _mm256_loadu2_m128d(&zin[2*((size_t)4*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)4*Ls + (size_t)k*Gs)]);
        const __m256d z33 = _mm256_xor_pd(_mm256_loadu2_m128d(zin_unused - 2*(_d0 + ((size_t)k + 1)*Gs + (size_t)33*Ls), zin_unused - 2*(_d0 + (size_t)k*Gs + (size_t)33*Ls)), _M_IM);
        const __m256d z40 = _mm256_add_pd(z4, z33);
        _mm256_storeu_pd(&S[16], z40);
        const __m256d z61 = _mm256_sub_pd(z4, z33);
        const __m256d z62 = _mm256_xor_pd(_mm256_permute_pd(z61, 0x5), _M_RE);
        _mm256_storeu_pd(&S[88], z62);
        const __m256d z103 = _mm256_add_pd(z100, z40);
        const __m256d z5 = _mm256_loadu2_m128d(&zin[2*((size_t)5*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)5*Ls + (size_t)k*Gs)]);
        const __m256d z32 = _mm256_xor_pd(_mm256_loadu2_m128d(zin_unused - 2*(_d0 + ((size_t)k + 1)*Gs + (size_t)32*Ls), zin_unused - 2*(_d0 + (size_t)k*Gs + (size_t)32*Ls)), _M_IM);
        const __m256d z41 = _mm256_add_pd(z5, z32);
        _mm256_storeu_pd(&S[20], z41);
        const __m256d z63 = _mm256_sub_pd(z5, z32);
        const __m256d z64 = _mm256_xor_pd(_mm256_permute_pd(z63, 0x5), _M_RE);
        _mm256_storeu_pd(&S[92], z64);
        const __m256d z106 = _mm256_add_pd(z103, z41);
        const __m256d z6 = _mm256_loadu2_m128d(&zin[2*((size_t)6*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)6*Ls + (size_t)k*Gs)]);
        const __m256d z31 = _mm256_xor_pd(_mm256_loadu2_m128d(zin_unused - 2*(_d0 + ((size_t)k + 1)*Gs + (size_t)31*Ls), zin_unused - 2*(_d0 + (size_t)k*Gs + (size_t)31*Ls)), _M_IM);
        const __m256d z42 = _mm256_add_pd(z6, z31);
        _mm256_storeu_pd(&S[24], z42);
        const __m256d z65 = _mm256_sub_pd(z6, z31);
        const __m256d z66 = _mm256_xor_pd(_mm256_permute_pd(z65, 0x5), _M_RE);
        _mm256_storeu_pd(&S[96], z66);
        const __m256d z109 = _mm256_add_pd(z106, z42);
        const __m256d z7 = _mm256_loadu2_m128d(&zin[2*((size_t)7*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)7*Ls + (size_t)k*Gs)]);
        const __m256d z30 = _mm256_xor_pd(_mm256_loadu2_m128d(zin_unused - 2*(_d0 + ((size_t)k + 1)*Gs + (size_t)30*Ls), zin_unused - 2*(_d0 + (size_t)k*Gs + (size_t)30*Ls)), _M_IM);
        const __m256d z43 = _mm256_add_pd(z7, z30);
        _mm256_storeu_pd(&S[28], z43);
        const __m256d z67 = _mm256_sub_pd(z7, z30);
        const __m256d z68 = _mm256_xor_pd(_mm256_permute_pd(z67, 0x5), _M_RE);
        _mm256_storeu_pd(&S[100], z68);
        const __m256d z112 = _mm256_add_pd(z109, z43);
        const __m256d z8 = _mm256_loadu2_m128d(&zin[2*((size_t)8*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)8*Ls + (size_t)k*Gs)]);
        const __m256d z29 = _mm256_xor_pd(_mm256_loadu2_m128d(zin_unused - 2*(_d0 + ((size_t)k + 1)*Gs + (size_t)29*Ls), zin_unused - 2*(_d0 + (size_t)k*Gs + (size_t)29*Ls)), _M_IM);
        const __m256d z44 = _mm256_add_pd(z8, z29);
        _mm256_storeu_pd(&S[32], z44);
        const __m256d z69 = _mm256_sub_pd(z8, z29);
        const __m256d z70 = _mm256_xor_pd(_mm256_permute_pd(z69, 0x5), _M_RE);
        _mm256_storeu_pd(&S[104], z70);
        const __m256d z115 = _mm256_add_pd(z112, z44);
        const __m256d z9 = _mm256_loadu2_m128d(&zin[2*((size_t)9*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)9*Ls + (size_t)k*Gs)]);
        const __m256d z28 = _mm256_xor_pd(_mm256_loadu2_m128d(zin_unused - 2*(_d0 + ((size_t)k + 1)*Gs + (size_t)28*Ls), zin_unused - 2*(_d0 + (size_t)k*Gs + (size_t)28*Ls)), _M_IM);
        const __m256d z45 = _mm256_add_pd(z9, z28);
        _mm256_storeu_pd(&S[36], z45);
        const __m256d z71 = _mm256_sub_pd(z9, z28);
        const __m256d z72 = _mm256_xor_pd(_mm256_permute_pd(z71, 0x5), _M_RE);
        _mm256_storeu_pd(&S[108], z72);
        const __m256d z118 = _mm256_add_pd(z115, z45);
        const __m256d z10 = _mm256_loadu2_m128d(&zin[2*((size_t)10*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)10*Ls + (size_t)k*Gs)]);
        const __m256d z27 = _mm256_xor_pd(_mm256_loadu2_m128d(zin_unused - 2*(_d0 + ((size_t)k + 1)*Gs + (size_t)27*Ls), zin_unused - 2*(_d0 + (size_t)k*Gs + (size_t)27*Ls)), _M_IM);
        const __m256d z46 = _mm256_add_pd(z10, z27);
        _mm256_storeu_pd(&S[40], z46);
        const __m256d z73 = _mm256_sub_pd(z10, z27);
        const __m256d z74 = _mm256_xor_pd(_mm256_permute_pd(z73, 0x5), _M_RE);
        _mm256_storeu_pd(&S[112], z74);
        const __m256d z121 = _mm256_add_pd(z118, z46);
        const __m256d z11 = _mm256_loadu2_m128d(&zin[2*((size_t)11*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)11*Ls + (size_t)k*Gs)]);
        const __m256d z26 = _mm256_xor_pd(_mm256_loadu2_m128d(zin_unused - 2*(_d0 + ((size_t)k + 1)*Gs + (size_t)26*Ls), zin_unused - 2*(_d0 + (size_t)k*Gs + (size_t)26*Ls)), _M_IM);
        const __m256d z47 = _mm256_add_pd(z11, z26);
        _mm256_storeu_pd(&S[44], z47);
        const __m256d z75 = _mm256_sub_pd(z11, z26);
        const __m256d z76 = _mm256_xor_pd(_mm256_permute_pd(z75, 0x5), _M_RE);
        _mm256_storeu_pd(&S[116], z76);
        const __m256d z124 = _mm256_add_pd(z121, z47);
        const __m256d z12 = _mm256_loadu2_m128d(&zin[2*((size_t)12*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)12*Ls + (size_t)k*Gs)]);
        const __m256d z25 = _mm256_xor_pd(_mm256_loadu2_m128d(zin_unused - 2*(_d0 + ((size_t)k + 1)*Gs + (size_t)25*Ls), zin_unused - 2*(_d0 + (size_t)k*Gs + (size_t)25*Ls)), _M_IM);
        const __m256d z48 = _mm256_add_pd(z12, z25);
        _mm256_storeu_pd(&S[48], z48);
        const __m256d z77 = _mm256_sub_pd(z12, z25);
        const __m256d z78 = _mm256_xor_pd(_mm256_permute_pd(z77, 0x5), _M_RE);
        _mm256_storeu_pd(&S[120], z78);
        const __m256d z127 = _mm256_add_pd(z124, z48);
        const __m256d z13 = _mm256_loadu2_m128d(&zin[2*((size_t)13*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)13*Ls + (size_t)k*Gs)]);
        const __m256d z24 = _mm256_xor_pd(_mm256_loadu2_m128d(zin_unused - 2*(_d0 + ((size_t)k + 1)*Gs + (size_t)24*Ls), zin_unused - 2*(_d0 + (size_t)k*Gs + (size_t)24*Ls)), _M_IM);
        const __m256d z49 = _mm256_add_pd(z13, z24);
        _mm256_storeu_pd(&S[52], z49);
        const __m256d z79 = _mm256_sub_pd(z13, z24);
        const __m256d z80 = _mm256_xor_pd(_mm256_permute_pd(z79, 0x5), _M_RE);
        _mm256_storeu_pd(&S[124], z80);
        const __m256d z130 = _mm256_add_pd(z127, z49);
        const __m256d z14 = _mm256_loadu2_m128d(&zin[2*((size_t)14*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)14*Ls + (size_t)k*Gs)]);
        const __m256d z23 = _mm256_xor_pd(_mm256_loadu2_m128d(zin_unused - 2*(_d0 + ((size_t)k + 1)*Gs + (size_t)23*Ls), zin_unused - 2*(_d0 + (size_t)k*Gs + (size_t)23*Ls)), _M_IM);
        const __m256d z50 = _mm256_add_pd(z14, z23);
        _mm256_storeu_pd(&S[56], z50);
        const __m256d z81 = _mm256_sub_pd(z14, z23);
        const __m256d z82 = _mm256_xor_pd(_mm256_permute_pd(z81, 0x5), _M_RE);
        _mm256_storeu_pd(&S[128], z82);
        const __m256d z133 = _mm256_add_pd(z130, z50);
        const __m256d z15 = _mm256_loadu2_m128d(&zin[2*((size_t)15*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)15*Ls + (size_t)k*Gs)]);
        const __m256d z22 = _mm256_xor_pd(_mm256_loadu2_m128d(zin_unused - 2*(_d0 + ((size_t)k + 1)*Gs + (size_t)22*Ls), zin_unused - 2*(_d0 + (size_t)k*Gs + (size_t)22*Ls)), _M_IM);
        const __m256d z51 = _mm256_add_pd(z15, z22);
        _mm256_storeu_pd(&S[60], z51);
        const __m256d z83 = _mm256_sub_pd(z15, z22);
        const __m256d z84 = _mm256_xor_pd(_mm256_permute_pd(z83, 0x5), _M_RE);
        _mm256_storeu_pd(&S[132], z84);
        const __m256d z136 = _mm256_add_pd(z133, z51);
        const __m256d z16 = _mm256_loadu2_m128d(&zin[2*((size_t)16*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)16*Ls + (size_t)k*Gs)]);
        const __m256d z21 = _mm256_xor_pd(_mm256_loadu2_m128d(zin_unused - 2*(_d0 + ((size_t)k + 1)*Gs + (size_t)21*Ls), zin_unused - 2*(_d0 + (size_t)k*Gs + (size_t)21*Ls)), _M_IM);
        const __m256d z52 = _mm256_add_pd(z16, z21);
        _mm256_storeu_pd(&S[64], z52);
        const __m256d z85 = _mm256_sub_pd(z16, z21);
        const __m256d z86 = _mm256_xor_pd(_mm256_permute_pd(z85, 0x5), _M_RE);
        _mm256_storeu_pd(&S[136], z86);
        const __m256d z139 = _mm256_add_pd(z136, z52);
        const __m256d z17 = _mm256_loadu2_m128d(&zin[2*((size_t)17*Ls + ((size_t)k + 1)*Gs)], &zin[2*((size_t)17*Ls + (size_t)k*Gs)]);
        const __m256d z20 = _mm256_xor_pd(_mm256_loadu2_m128d(zin_unused - 2*(_d0 + ((size_t)k + 1)*Gs + (size_t)20*Ls), zin_unused - 2*(_d0 + (size_t)k*Gs + (size_t)20*Ls)), _M_IM);
        const __m256d z53 = _mm256_add_pd(z17, z20);
        _mm256_storeu_pd(&S[68], z53);
        const __m256d z87 = _mm256_sub_pd(z17, z20);
        const __m256d z88 = _mm256_xor_pd(_mm256_permute_pd(z87, 0x5), _M_RE);
        _mm256_storeu_pd(&S[140], z88);
        const __m256d z142 = _mm256_add_pd(z139, z53);
        const __m256d z18 = ({ const size_t _dk = _d0 + (size_t)k*Gs, _dk1 = _d0 + ((size_t)k + 1)*Gs; const __m128d _c0 = (2*_dk < Ls) ? _mm_loadu_pd(&zin[2*((size_t)18*Ls + (size_t)k*Gs)]) : _mm_xor_pd(_mm_loadu_pd(zin_unused - 2*(_dk + (size_t)18*Ls)), _M_IM_n); const __m128d _c1 = (2*_dk1 < Ls) ? _mm_loadu_pd(&zin[2*((size_t)18*Ls + ((size_t)k + 1)*Gs)]) : _mm_xor_pd(_mm_loadu_pd(zin_unused - 2*(_dk1 + (size_t)18*Ls)), _M_IM_n); _mm256_insertf128_pd(_mm256_castpd128_pd256(_c0), _c1, 1); });
        const __m256d z19 = _mm256_xor_pd(_mm256_loadu2_m128d(zin_unused - 2*(_d0 + ((size_t)k + 1)*Gs + (size_t)19*Ls), zin_unused - 2*(_d0 + (size_t)k*Gs + (size_t)19*Ls)), _M_IM);
        const __m256d z54 = _mm256_add_pd(z18, z19);
        _mm256_storeu_pd(&S[72], z54);
        const __m256d z89 = _mm256_sub_pd(z18, z19);
        const __m256d z90 = _mm256_xor_pd(_mm256_permute_pd(z89, 0x5), _M_RE);
        _mm256_storeu_pd(&S[144], z90);
        const __m256d z145 = _mm256_add_pd(z142, z54);
        _mm256_storeu2_m128d(&zout[2*((size_t)0*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)0*OLs + (size_t)k*OGs)], z145);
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
        for (int i = 0; i < 18; i++) {
            const __m256d sv = _mm256_loadu_pd(&S[4 * (1 + i)]);
            const __m256d rv = _mm256_loadu_pd(&S[4 * (19 + i)]);
            p0 = _mm256_fmadd_pd(_mm256_set1_pd(_ODDC_37[0][i]), sv, p0);
            q0 = _mm256_fmadd_pd(_mm256_set1_pd(_ODDS_37[0][i]), rv, q0);
            p1 = _mm256_fmadd_pd(_mm256_set1_pd(_ODDC_37[1][i]), sv, p1);
            q1 = _mm256_fmadd_pd(_mm256_set1_pd(_ODDS_37[1][i]), rv, q1);
            p2 = _mm256_fmadd_pd(_mm256_set1_pd(_ODDC_37[2][i]), sv, p2);
            q2 = _mm256_fmadd_pd(_mm256_set1_pd(_ODDS_37[2][i]), rv, q2);
            p3 = _mm256_fmadd_pd(_mm256_set1_pd(_ODDC_37[3][i]), sv, p3);
            q3 = _mm256_fmadd_pd(_mm256_set1_pd(_ODDS_37[3][i]), rv, q3);
            p4 = _mm256_fmadd_pd(_mm256_set1_pd(_ODDC_37[4][i]), sv, p4);
            q4 = _mm256_fmadd_pd(_mm256_set1_pd(_ODDS_37[4][i]), rv, q4);
            p5 = _mm256_fmadd_pd(_mm256_set1_pd(_ODDC_37[5][i]), sv, p5);
            q5 = _mm256_fmadd_pd(_mm256_set1_pd(_ODDS_37[5][i]), rv, q5);
        }
        const __m256d a0 = _mm256_add_pd(p0, q0);
        const __m256d b0 = _mm256_sub_pd(p0, q0);
        const __m256d oa0 = _mm256_fmadd_pd(_wc1, a0, _mm256_mul_pd(_ws1, _mm256_permute_pd(a0, 0x5)));
        _mm256_storeu2_m128d(&zout[2*((size_t)1*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)1*OLs + (size_t)k*OGs)], oa0);
        const __m256d ob0 = _mm256_fmadd_pd(_wc36, b0, _mm256_mul_pd(_ws36, _mm256_permute_pd(b0, 0x5)));
        _mm256_storeu2_m128d(&zout[2*((size_t)36*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)36*OLs + (size_t)k*OGs)], ob0);
        const __m256d a1 = _mm256_add_pd(p1, q1);
        const __m256d b1 = _mm256_sub_pd(p1, q1);
        const __m256d oa1 = _mm256_fmadd_pd(_wc2, a1, _mm256_mul_pd(_ws2, _mm256_permute_pd(a1, 0x5)));
        _mm256_storeu2_m128d(&zout[2*((size_t)2*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)2*OLs + (size_t)k*OGs)], oa1);
        const __m256d ob1 = _mm256_fmadd_pd(_wc35, b1, _mm256_mul_pd(_ws35, _mm256_permute_pd(b1, 0x5)));
        _mm256_storeu2_m128d(&zout[2*((size_t)35*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)35*OLs + (size_t)k*OGs)], ob1);
        const __m256d a2 = _mm256_add_pd(p2, q2);
        const __m256d b2 = _mm256_sub_pd(p2, q2);
        const __m256d oa2 = _mm256_fmadd_pd(_wc3, a2, _mm256_mul_pd(_ws3, _mm256_permute_pd(a2, 0x5)));
        _mm256_storeu2_m128d(&zout[2*((size_t)3*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)3*OLs + (size_t)k*OGs)], oa2);
        const __m256d ob2 = _mm256_fmadd_pd(_wc34, b2, _mm256_mul_pd(_ws34, _mm256_permute_pd(b2, 0x5)));
        _mm256_storeu2_m128d(&zout[2*((size_t)34*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)34*OLs + (size_t)k*OGs)], ob2);
        const __m256d a3 = _mm256_add_pd(p3, q3);
        const __m256d b3 = _mm256_sub_pd(p3, q3);
        const __m256d oa3 = _mm256_fmadd_pd(_wc4, a3, _mm256_mul_pd(_ws4, _mm256_permute_pd(a3, 0x5)));
        _mm256_storeu2_m128d(&zout[2*((size_t)4*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)4*OLs + (size_t)k*OGs)], oa3);
        const __m256d ob3 = _mm256_fmadd_pd(_wc33, b3, _mm256_mul_pd(_ws33, _mm256_permute_pd(b3, 0x5)));
        _mm256_storeu2_m128d(&zout[2*((size_t)33*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)33*OLs + (size_t)k*OGs)], ob3);
        const __m256d a4 = _mm256_add_pd(p4, q4);
        const __m256d b4 = _mm256_sub_pd(p4, q4);
        const __m256d oa4 = _mm256_fmadd_pd(_wc5, a4, _mm256_mul_pd(_ws5, _mm256_permute_pd(a4, 0x5)));
        _mm256_storeu2_m128d(&zout[2*((size_t)5*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)5*OLs + (size_t)k*OGs)], oa4);
        const __m256d ob4 = _mm256_fmadd_pd(_wc32, b4, _mm256_mul_pd(_ws32, _mm256_permute_pd(b4, 0x5)));
        _mm256_storeu2_m128d(&zout[2*((size_t)32*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)32*OLs + (size_t)k*OGs)], ob4);
        const __m256d a5 = _mm256_add_pd(p5, q5);
        const __m256d b5 = _mm256_sub_pd(p5, q5);
        const __m256d oa5 = _mm256_fmadd_pd(_wc6, a5, _mm256_mul_pd(_ws6, _mm256_permute_pd(a5, 0x5)));
        _mm256_storeu2_m128d(&zout[2*((size_t)6*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)6*OLs + (size_t)k*OGs)], oa5);
        const __m256d ob5 = _mm256_fmadd_pd(_wc31, b5, _mm256_mul_pd(_ws31, _mm256_permute_pd(b5, 0x5)));
        _mm256_storeu2_m128d(&zout[2*((size_t)31*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)31*OLs + (size_t)k*OGs)], ob5);
        }
        { /* ODD PASS 2: output pairs m = 7..12, term loop over S[] */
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
        for (int i = 0; i < 18; i++) {
            const __m256d sv = _mm256_loadu_pd(&S[4 * (1 + i)]);
            const __m256d rv = _mm256_loadu_pd(&S[4 * (19 + i)]);
            p0 = _mm256_fmadd_pd(_mm256_set1_pd(_ODDC_37[6][i]), sv, p0);
            q0 = _mm256_fmadd_pd(_mm256_set1_pd(_ODDS_37[6][i]), rv, q0);
            p1 = _mm256_fmadd_pd(_mm256_set1_pd(_ODDC_37[7][i]), sv, p1);
            q1 = _mm256_fmadd_pd(_mm256_set1_pd(_ODDS_37[7][i]), rv, q1);
            p2 = _mm256_fmadd_pd(_mm256_set1_pd(_ODDC_37[8][i]), sv, p2);
            q2 = _mm256_fmadd_pd(_mm256_set1_pd(_ODDS_37[8][i]), rv, q2);
            p3 = _mm256_fmadd_pd(_mm256_set1_pd(_ODDC_37[9][i]), sv, p3);
            q3 = _mm256_fmadd_pd(_mm256_set1_pd(_ODDS_37[9][i]), rv, q3);
            p4 = _mm256_fmadd_pd(_mm256_set1_pd(_ODDC_37[10][i]), sv, p4);
            q4 = _mm256_fmadd_pd(_mm256_set1_pd(_ODDS_37[10][i]), rv, q4);
            p5 = _mm256_fmadd_pd(_mm256_set1_pd(_ODDC_37[11][i]), sv, p5);
            q5 = _mm256_fmadd_pd(_mm256_set1_pd(_ODDS_37[11][i]), rv, q5);
        }
        const __m256d a0 = _mm256_add_pd(p0, q0);
        const __m256d b0 = _mm256_sub_pd(p0, q0);
        const __m256d oa0 = _mm256_fmadd_pd(_wc7, a0, _mm256_mul_pd(_ws7, _mm256_permute_pd(a0, 0x5)));
        _mm256_storeu2_m128d(&zout[2*((size_t)7*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)7*OLs + (size_t)k*OGs)], oa0);
        const __m256d ob0 = _mm256_fmadd_pd(_wc30, b0, _mm256_mul_pd(_ws30, _mm256_permute_pd(b0, 0x5)));
        _mm256_storeu2_m128d(&zout[2*((size_t)30*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)30*OLs + (size_t)k*OGs)], ob0);
        const __m256d a1 = _mm256_add_pd(p1, q1);
        const __m256d b1 = _mm256_sub_pd(p1, q1);
        const __m256d oa1 = _mm256_fmadd_pd(_wc8, a1, _mm256_mul_pd(_ws8, _mm256_permute_pd(a1, 0x5)));
        _mm256_storeu2_m128d(&zout[2*((size_t)8*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)8*OLs + (size_t)k*OGs)], oa1);
        const __m256d ob1 = _mm256_fmadd_pd(_wc29, b1, _mm256_mul_pd(_ws29, _mm256_permute_pd(b1, 0x5)));
        _mm256_storeu2_m128d(&zout[2*((size_t)29*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)29*OLs + (size_t)k*OGs)], ob1);
        const __m256d a2 = _mm256_add_pd(p2, q2);
        const __m256d b2 = _mm256_sub_pd(p2, q2);
        const __m256d oa2 = _mm256_fmadd_pd(_wc9, a2, _mm256_mul_pd(_ws9, _mm256_permute_pd(a2, 0x5)));
        _mm256_storeu2_m128d(&zout[2*((size_t)9*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)9*OLs + (size_t)k*OGs)], oa2);
        const __m256d ob2 = _mm256_fmadd_pd(_wc28, b2, _mm256_mul_pd(_ws28, _mm256_permute_pd(b2, 0x5)));
        _mm256_storeu2_m128d(&zout[2*((size_t)28*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)28*OLs + (size_t)k*OGs)], ob2);
        const __m256d a3 = _mm256_add_pd(p3, q3);
        const __m256d b3 = _mm256_sub_pd(p3, q3);
        const __m256d oa3 = _mm256_fmadd_pd(_wc10, a3, _mm256_mul_pd(_ws10, _mm256_permute_pd(a3, 0x5)));
        _mm256_storeu2_m128d(&zout[2*((size_t)10*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)10*OLs + (size_t)k*OGs)], oa3);
        const __m256d ob3 = _mm256_fmadd_pd(_wc27, b3, _mm256_mul_pd(_ws27, _mm256_permute_pd(b3, 0x5)));
        _mm256_storeu2_m128d(&zout[2*((size_t)27*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)27*OLs + (size_t)k*OGs)], ob3);
        const __m256d a4 = _mm256_add_pd(p4, q4);
        const __m256d b4 = _mm256_sub_pd(p4, q4);
        const __m256d oa4 = _mm256_fmadd_pd(_wc11, a4, _mm256_mul_pd(_ws11, _mm256_permute_pd(a4, 0x5)));
        _mm256_storeu2_m128d(&zout[2*((size_t)11*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)11*OLs + (size_t)k*OGs)], oa4);
        const __m256d ob4 = _mm256_fmadd_pd(_wc26, b4, _mm256_mul_pd(_ws26, _mm256_permute_pd(b4, 0x5)));
        _mm256_storeu2_m128d(&zout[2*((size_t)26*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)26*OLs + (size_t)k*OGs)], ob4);
        const __m256d a5 = _mm256_add_pd(p5, q5);
        const __m256d b5 = _mm256_sub_pd(p5, q5);
        const __m256d oa5 = _mm256_fmadd_pd(_wc12, a5, _mm256_mul_pd(_ws12, _mm256_permute_pd(a5, 0x5)));
        _mm256_storeu2_m128d(&zout[2*((size_t)12*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)12*OLs + (size_t)k*OGs)], oa5);
        const __m256d ob5 = _mm256_fmadd_pd(_wc25, b5, _mm256_mul_pd(_ws25, _mm256_permute_pd(b5, 0x5)));
        _mm256_storeu2_m128d(&zout[2*((size_t)25*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)25*OLs + (size_t)k*OGs)], ob5);
        }
        { /* ODD PASS 2: output pairs m = 13..18, term loop over S[] */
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
        for (int i = 0; i < 18; i++) {
            const __m256d sv = _mm256_loadu_pd(&S[4 * (1 + i)]);
            const __m256d rv = _mm256_loadu_pd(&S[4 * (19 + i)]);
            p0 = _mm256_fmadd_pd(_mm256_set1_pd(_ODDC_37[12][i]), sv, p0);
            q0 = _mm256_fmadd_pd(_mm256_set1_pd(_ODDS_37[12][i]), rv, q0);
            p1 = _mm256_fmadd_pd(_mm256_set1_pd(_ODDC_37[13][i]), sv, p1);
            q1 = _mm256_fmadd_pd(_mm256_set1_pd(_ODDS_37[13][i]), rv, q1);
            p2 = _mm256_fmadd_pd(_mm256_set1_pd(_ODDC_37[14][i]), sv, p2);
            q2 = _mm256_fmadd_pd(_mm256_set1_pd(_ODDS_37[14][i]), rv, q2);
            p3 = _mm256_fmadd_pd(_mm256_set1_pd(_ODDC_37[15][i]), sv, p3);
            q3 = _mm256_fmadd_pd(_mm256_set1_pd(_ODDS_37[15][i]), rv, q3);
            p4 = _mm256_fmadd_pd(_mm256_set1_pd(_ODDC_37[16][i]), sv, p4);
            q4 = _mm256_fmadd_pd(_mm256_set1_pd(_ODDS_37[16][i]), rv, q4);
            p5 = _mm256_fmadd_pd(_mm256_set1_pd(_ODDC_37[17][i]), sv, p5);
            q5 = _mm256_fmadd_pd(_mm256_set1_pd(_ODDS_37[17][i]), rv, q5);
        }
        const __m256d a0 = _mm256_add_pd(p0, q0);
        const __m256d b0 = _mm256_sub_pd(p0, q0);
        const __m256d oa0 = _mm256_fmadd_pd(_wc13, a0, _mm256_mul_pd(_ws13, _mm256_permute_pd(a0, 0x5)));
        _mm256_storeu2_m128d(&zout[2*((size_t)13*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)13*OLs + (size_t)k*OGs)], oa0);
        const __m256d ob0 = _mm256_fmadd_pd(_wc24, b0, _mm256_mul_pd(_ws24, _mm256_permute_pd(b0, 0x5)));
        _mm256_storeu2_m128d(&zout[2*((size_t)24*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)24*OLs + (size_t)k*OGs)], ob0);
        const __m256d a1 = _mm256_add_pd(p1, q1);
        const __m256d b1 = _mm256_sub_pd(p1, q1);
        const __m256d oa1 = _mm256_fmadd_pd(_wc14, a1, _mm256_mul_pd(_ws14, _mm256_permute_pd(a1, 0x5)));
        _mm256_storeu2_m128d(&zout[2*((size_t)14*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)14*OLs + (size_t)k*OGs)], oa1);
        const __m256d ob1 = _mm256_fmadd_pd(_wc23, b1, _mm256_mul_pd(_ws23, _mm256_permute_pd(b1, 0x5)));
        _mm256_storeu2_m128d(&zout[2*((size_t)23*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)23*OLs + (size_t)k*OGs)], ob1);
        const __m256d a2 = _mm256_add_pd(p2, q2);
        const __m256d b2 = _mm256_sub_pd(p2, q2);
        const __m256d oa2 = _mm256_fmadd_pd(_wc15, a2, _mm256_mul_pd(_ws15, _mm256_permute_pd(a2, 0x5)));
        _mm256_storeu2_m128d(&zout[2*((size_t)15*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)15*OLs + (size_t)k*OGs)], oa2);
        const __m256d ob2 = _mm256_fmadd_pd(_wc22, b2, _mm256_mul_pd(_ws22, _mm256_permute_pd(b2, 0x5)));
        _mm256_storeu2_m128d(&zout[2*((size_t)22*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)22*OLs + (size_t)k*OGs)], ob2);
        const __m256d a3 = _mm256_add_pd(p3, q3);
        const __m256d b3 = _mm256_sub_pd(p3, q3);
        const __m256d oa3 = _mm256_fmadd_pd(_wc16, a3, _mm256_mul_pd(_ws16, _mm256_permute_pd(a3, 0x5)));
        _mm256_storeu2_m128d(&zout[2*((size_t)16*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)16*OLs + (size_t)k*OGs)], oa3);
        const __m256d ob3 = _mm256_fmadd_pd(_wc21, b3, _mm256_mul_pd(_ws21, _mm256_permute_pd(b3, 0x5)));
        _mm256_storeu2_m128d(&zout[2*((size_t)21*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)21*OLs + (size_t)k*OGs)], ob3);
        const __m256d a4 = _mm256_add_pd(p4, q4);
        const __m256d b4 = _mm256_sub_pd(p4, q4);
        const __m256d oa4 = _mm256_fmadd_pd(_wc17, a4, _mm256_mul_pd(_ws17, _mm256_permute_pd(a4, 0x5)));
        _mm256_storeu2_m128d(&zout[2*((size_t)17*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)17*OLs + (size_t)k*OGs)], oa4);
        const __m256d ob4 = _mm256_fmadd_pd(_wc20, b4, _mm256_mul_pd(_ws20, _mm256_permute_pd(b4, 0x5)));
        _mm256_storeu2_m128d(&zout[2*((size_t)20*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)20*OLs + (size_t)k*OGs)], ob4);
        const __m256d a5 = _mm256_add_pd(p5, q5);
        const __m256d b5 = _mm256_sub_pd(p5, q5);
        const __m256d oa5 = _mm256_fmadd_pd(_wc18, a5, _mm256_mul_pd(_ws18, _mm256_permute_pd(a5, 0x5)));
        _mm256_storeu2_m128d(&zout[2*((size_t)18*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)18*OLs + (size_t)k*OGs)], oa5);
        const __m256d ob5 = _mm256_fmadd_pd(_wc19, b5, _mm256_mul_pd(_ws19, _mm256_permute_pd(b5, 0x5)));
        _mm256_storeu2_m128d(&zout[2*((size_t)19*OLs + ((size_t)k + 1)*OGs)], &zout[2*((size_t)19*OLs + (size_t)k*OGs)], ob5);
        }
    }
    const __m128d _wgc0_n = _mm_loadu_pd(&tw_im[0]);
    const __m128d _wgs0_n = _mm_loadu_pd(&tw_im[4]);
    const __m128d _wgc1_n = _mm_loadu_pd(&tw_im[8]);
    const __m128d _wgs1_n = _mm_loadu_pd(&tw_im[12]);
    const __m128d _wgc2_n = _mm_loadu_pd(&tw_im[16]);
    const __m128d _wgs2_n = _mm_loadu_pd(&tw_im[20]);
    const __m128d _wgc3_n = _mm_loadu_pd(&tw_im[24]);
    const __m128d _wgs3_n = _mm_loadu_pd(&tw_im[28]);
    if (k < count) {  /* the odd blocked passes at VEX-128, one complex */
        const double *twp = tw_re + (k / 2) * (size_t)32;
        const __m128d _t1c0_n = _mm_loadu_pd(&twp[0]);
        const __m128d _t1s0_n = _mm_loadu_pd(&twp[4]);
        const __m128d _wc1_n = _mm_fnmadd_pd(_t1s0_n, _wgs0_n, _mm_mul_pd(_t1c0_n, _wgc0_n));
        const __m128d _ws1_n = _mm_fmadd_pd(_t1c0_n, _wgs0_n, _mm_mul_pd(_t1s0_n, _wgc0_n));
        const __m128d _t1c1_n = _mm_loadu_pd(&twp[8]);
        const __m128d _t1s1_n = _mm_loadu_pd(&twp[12]);
        const __m128d _wc3_n = _mm_fnmadd_pd(_t1s1_n, _wgs1_n, _mm_mul_pd(_t1c1_n, _wgc1_n));
        const __m128d _ws3_n = _mm_fmadd_pd(_t1c1_n, _wgs1_n, _mm_mul_pd(_t1s1_n, _wgc1_n));
        const __m128d _t1c2_n = _mm_loadu_pd(&twp[16]);
        const __m128d _t1s2_n = _mm_loadu_pd(&twp[20]);
        const __m128d _wc9_n = _mm_fnmadd_pd(_t1s2_n, _wgs2_n, _mm_mul_pd(_t1c2_n, _wgc2_n));
        const __m128d _ws9_n = _mm_fmadd_pd(_t1c2_n, _wgs2_n, _mm_mul_pd(_t1s2_n, _wgc2_n));
        const __m128d _t1c3_n = _mm_loadu_pd(&twp[24]);
        const __m128d _t1s3_n = _mm_loadu_pd(&twp[28]);
        const __m128d _wc27_n = _mm_fnmadd_pd(_t1s3_n, _wgs3_n, _mm_mul_pd(_t1c3_n, _wgc3_n));
        const __m128d _ws27_n = _mm_fmadd_pd(_t1c3_n, _wgs3_n, _mm_mul_pd(_t1s3_n, _wgc3_n));
        const __m128d _wc2_n = _mm_fmadd_pd(_ws1_n, _ws3_n, _mm_mul_pd(_wc1_n, _wc3_n));
        const __m128d _ws2_n = _mm_fnmadd_pd(_ws1_n, _wc3_n, _mm_mul_pd(_wc1_n, _ws3_n));
        const __m128d _wc4_n = _mm_fnmadd_pd(_ws1_n, _ws3_n, _mm_mul_pd(_wc1_n, _wc3_n));
        const __m128d _ws4_n = _mm_fmadd_pd(_wc1_n, _ws3_n, _mm_mul_pd(_ws1_n, _wc3_n));
        const __m128d _wc5_n = _mm_fmadd_pd(_ws4_n, _ws9_n, _mm_mul_pd(_wc4_n, _wc9_n));
        const __m128d _ws5_n = _mm_fnmadd_pd(_ws4_n, _wc9_n, _mm_mul_pd(_wc4_n, _ws9_n));
        const __m128d _wc6_n = _mm_fmadd_pd(_ws3_n, _ws9_n, _mm_mul_pd(_wc3_n, _wc9_n));
        const __m128d _ws6_n = _mm_fnmadd_pd(_ws3_n, _wc9_n, _mm_mul_pd(_wc3_n, _ws9_n));
        const __m128d _wc7_n = _mm_fmadd_pd(_ws2_n, _ws9_n, _mm_mul_pd(_wc2_n, _wc9_n));
        const __m128d _ws7_n = _mm_fnmadd_pd(_ws2_n, _wc9_n, _mm_mul_pd(_wc2_n, _ws9_n));
        const __m128d _wc8_n = _mm_fmadd_pd(_ws1_n, _ws9_n, _mm_mul_pd(_wc1_n, _wc9_n));
        const __m128d _ws8_n = _mm_fnmadd_pd(_ws1_n, _wc9_n, _mm_mul_pd(_wc1_n, _ws9_n));
        const __m128d _wc10_n = _mm_fnmadd_pd(_ws1_n, _ws9_n, _mm_mul_pd(_wc1_n, _wc9_n));
        const __m128d _ws10_n = _mm_fmadd_pd(_wc1_n, _ws9_n, _mm_mul_pd(_ws1_n, _wc9_n));
        const __m128d _wc11_n = _mm_fnmadd_pd(_ws2_n, _ws9_n, _mm_mul_pd(_wc2_n, _wc9_n));
        const __m128d _ws11_n = _mm_fmadd_pd(_wc2_n, _ws9_n, _mm_mul_pd(_ws2_n, _wc9_n));
        const __m128d _wc12_n = _mm_fnmadd_pd(_ws3_n, _ws9_n, _mm_mul_pd(_wc3_n, _wc9_n));
        const __m128d _ws12_n = _mm_fmadd_pd(_wc3_n, _ws9_n, _mm_mul_pd(_ws3_n, _wc9_n));
        const __m128d _wc13_n = _mm_fnmadd_pd(_ws4_n, _ws9_n, _mm_mul_pd(_wc4_n, _wc9_n));
        const __m128d _ws13_n = _mm_fmadd_pd(_wc4_n, _ws9_n, _mm_mul_pd(_ws4_n, _wc9_n));
        const __m128d _wc14_n = _mm_fmadd_pd(_ws13_n, _ws27_n, _mm_mul_pd(_wc13_n, _wc27_n));
        const __m128d _ws14_n = _mm_fnmadd_pd(_ws13_n, _wc27_n, _mm_mul_pd(_wc13_n, _ws27_n));
        const __m128d _wc15_n = _mm_fmadd_pd(_ws12_n, _ws27_n, _mm_mul_pd(_wc12_n, _wc27_n));
        const __m128d _ws15_n = _mm_fnmadd_pd(_ws12_n, _wc27_n, _mm_mul_pd(_wc12_n, _ws27_n));
        const __m128d _wc16_n = _mm_fmadd_pd(_ws11_n, _ws27_n, _mm_mul_pd(_wc11_n, _wc27_n));
        const __m128d _ws16_n = _mm_fnmadd_pd(_ws11_n, _wc27_n, _mm_mul_pd(_wc11_n, _ws27_n));
        const __m128d _wc17_n = _mm_fmadd_pd(_ws10_n, _ws27_n, _mm_mul_pd(_wc10_n, _wc27_n));
        const __m128d _ws17_n = _mm_fnmadd_pd(_ws10_n, _wc27_n, _mm_mul_pd(_wc10_n, _ws27_n));
        const __m128d _wc18_n = _mm_fmadd_pd(_ws9_n, _ws27_n, _mm_mul_pd(_wc9_n, _wc27_n));
        const __m128d _ws18_n = _mm_fnmadd_pd(_ws9_n, _wc27_n, _mm_mul_pd(_wc9_n, _ws27_n));
        const __m128d _wc19_n = _mm_fmadd_pd(_ws8_n, _ws27_n, _mm_mul_pd(_wc8_n, _wc27_n));
        const __m128d _ws19_n = _mm_fnmadd_pd(_ws8_n, _wc27_n, _mm_mul_pd(_wc8_n, _ws27_n));
        const __m128d _wc20_n = _mm_fmadd_pd(_ws7_n, _ws27_n, _mm_mul_pd(_wc7_n, _wc27_n));
        const __m128d _ws20_n = _mm_fnmadd_pd(_ws7_n, _wc27_n, _mm_mul_pd(_wc7_n, _ws27_n));
        const __m128d _wc21_n = _mm_fmadd_pd(_ws6_n, _ws27_n, _mm_mul_pd(_wc6_n, _wc27_n));
        const __m128d _ws21_n = _mm_fnmadd_pd(_ws6_n, _wc27_n, _mm_mul_pd(_wc6_n, _ws27_n));
        const __m128d _wc22_n = _mm_fmadd_pd(_ws5_n, _ws27_n, _mm_mul_pd(_wc5_n, _wc27_n));
        const __m128d _ws22_n = _mm_fnmadd_pd(_ws5_n, _wc27_n, _mm_mul_pd(_wc5_n, _ws27_n));
        const __m128d _wc23_n = _mm_fmadd_pd(_ws4_n, _ws27_n, _mm_mul_pd(_wc4_n, _wc27_n));
        const __m128d _ws23_n = _mm_fnmadd_pd(_ws4_n, _wc27_n, _mm_mul_pd(_wc4_n, _ws27_n));
        const __m128d _wc24_n = _mm_fmadd_pd(_ws3_n, _ws27_n, _mm_mul_pd(_wc3_n, _wc27_n));
        const __m128d _ws24_n = _mm_fnmadd_pd(_ws3_n, _wc27_n, _mm_mul_pd(_wc3_n, _ws27_n));
        const __m128d _wc25_n = _mm_fmadd_pd(_ws2_n, _ws27_n, _mm_mul_pd(_wc2_n, _wc27_n));
        const __m128d _ws25_n = _mm_fnmadd_pd(_ws2_n, _wc27_n, _mm_mul_pd(_wc2_n, _ws27_n));
        const __m128d _wc26_n = _mm_fmadd_pd(_ws1_n, _ws27_n, _mm_mul_pd(_wc1_n, _wc27_n));
        const __m128d _ws26_n = _mm_fnmadd_pd(_ws1_n, _wc27_n, _mm_mul_pd(_wc1_n, _ws27_n));
        const __m128d _wc28_n = _mm_fnmadd_pd(_ws1_n, _ws27_n, _mm_mul_pd(_wc1_n, _wc27_n));
        const __m128d _ws28_n = _mm_fmadd_pd(_wc1_n, _ws27_n, _mm_mul_pd(_ws1_n, _wc27_n));
        const __m128d _wc29_n = _mm_fnmadd_pd(_ws2_n, _ws27_n, _mm_mul_pd(_wc2_n, _wc27_n));
        const __m128d _ws29_n = _mm_fmadd_pd(_wc2_n, _ws27_n, _mm_mul_pd(_ws2_n, _wc27_n));
        const __m128d _wc30_n = _mm_fnmadd_pd(_ws3_n, _ws27_n, _mm_mul_pd(_wc3_n, _wc27_n));
        const __m128d _ws30_n = _mm_fmadd_pd(_wc3_n, _ws27_n, _mm_mul_pd(_ws3_n, _wc27_n));
        const __m128d _wc31_n = _mm_fnmadd_pd(_ws4_n, _ws27_n, _mm_mul_pd(_wc4_n, _wc27_n));
        const __m128d _ws31_n = _mm_fmadd_pd(_wc4_n, _ws27_n, _mm_mul_pd(_ws4_n, _wc27_n));
        const __m128d _wc32_n = _mm_fnmadd_pd(_ws5_n, _ws27_n, _mm_mul_pd(_wc5_n, _wc27_n));
        const __m128d _ws32_n = _mm_fmadd_pd(_wc5_n, _ws27_n, _mm_mul_pd(_ws5_n, _wc27_n));
        const __m128d _wc33_n = _mm_fnmadd_pd(_ws6_n, _ws27_n, _mm_mul_pd(_wc6_n, _wc27_n));
        const __m128d _ws33_n = _mm_fmadd_pd(_wc6_n, _ws27_n, _mm_mul_pd(_ws6_n, _wc27_n));
        const __m128d _wc34_n = _mm_fnmadd_pd(_ws7_n, _ws27_n, _mm_mul_pd(_wc7_n, _wc27_n));
        const __m128d _ws34_n = _mm_fmadd_pd(_wc7_n, _ws27_n, _mm_mul_pd(_ws7_n, _wc27_n));
        const __m128d _wc35_n = _mm_fnmadd_pd(_ws8_n, _ws27_n, _mm_mul_pd(_wc8_n, _wc27_n));
        const __m128d _ws35_n = _mm_fmadd_pd(_wc8_n, _ws27_n, _mm_mul_pd(_ws8_n, _wc27_n));
        const __m128d _wc36_n = _mm_fnmadd_pd(_ws9_n, _ws27_n, _mm_mul_pd(_wc9_n, _wc27_n));
        const __m128d _ws36_n = _mm_fmadd_pd(_wc9_n, _ws27_n, _mm_mul_pd(_ws9_n, _wc27_n));
        /* gen2/log3: 4 bases = T1[pair] x T2, 32 legs derived */
        { /* ODD PASS 1 (pair order): legs -> X[0], pairs -> S[0..36] */
        const __m128d z0 = _mm_loadu_pd(&zin[2*((size_t)0*Ls + (size_t)k*Gs)]);
        _mm_storeu_pd(&S[0], z0);
        const __m128d z1 = _mm_loadu_pd(&zin[2*((size_t)1*Ls + (size_t)k*Gs)]);
        const __m128d z36 = _mm_xor_pd(_mm_loadu_pd(zin_unused - 2*(_d0 + (size_t)k*Gs + (size_t)36*Ls)), _M_IM_n);
        const __m128d z37 = _mm_add_pd(z1, z36);
        _mm_storeu_pd(&S[4], z37);
        const __m128d z55 = _mm_sub_pd(z1, z36);
        const __m128d z56 = _mm_xor_pd(_mm_permute_pd(z55, 0x1), _M_RE_n);
        _mm_storeu_pd(&S[76], z56);
        const __m128d z94 = _mm_add_pd(z0, z37);
        const __m128d z2 = _mm_loadu_pd(&zin[2*((size_t)2*Ls + (size_t)k*Gs)]);
        const __m128d z35 = _mm_xor_pd(_mm_loadu_pd(zin_unused - 2*(_d0 + (size_t)k*Gs + (size_t)35*Ls)), _M_IM_n);
        const __m128d z38 = _mm_add_pd(z2, z35);
        _mm_storeu_pd(&S[8], z38);
        const __m128d z57 = _mm_sub_pd(z2, z35);
        const __m128d z58 = _mm_xor_pd(_mm_permute_pd(z57, 0x1), _M_RE_n);
        _mm_storeu_pd(&S[80], z58);
        const __m128d z97 = _mm_add_pd(z94, z38);
        const __m128d z3 = _mm_loadu_pd(&zin[2*((size_t)3*Ls + (size_t)k*Gs)]);
        const __m128d z34 = _mm_xor_pd(_mm_loadu_pd(zin_unused - 2*(_d0 + (size_t)k*Gs + (size_t)34*Ls)), _M_IM_n);
        const __m128d z39 = _mm_add_pd(z3, z34);
        _mm_storeu_pd(&S[12], z39);
        const __m128d z59 = _mm_sub_pd(z3, z34);
        const __m128d z60 = _mm_xor_pd(_mm_permute_pd(z59, 0x1), _M_RE_n);
        _mm_storeu_pd(&S[84], z60);
        const __m128d z100 = _mm_add_pd(z97, z39);
        const __m128d z4 = _mm_loadu_pd(&zin[2*((size_t)4*Ls + (size_t)k*Gs)]);
        const __m128d z33 = _mm_xor_pd(_mm_loadu_pd(zin_unused - 2*(_d0 + (size_t)k*Gs + (size_t)33*Ls)), _M_IM_n);
        const __m128d z40 = _mm_add_pd(z4, z33);
        _mm_storeu_pd(&S[16], z40);
        const __m128d z61 = _mm_sub_pd(z4, z33);
        const __m128d z62 = _mm_xor_pd(_mm_permute_pd(z61, 0x1), _M_RE_n);
        _mm_storeu_pd(&S[88], z62);
        const __m128d z103 = _mm_add_pd(z100, z40);
        const __m128d z5 = _mm_loadu_pd(&zin[2*((size_t)5*Ls + (size_t)k*Gs)]);
        const __m128d z32 = _mm_xor_pd(_mm_loadu_pd(zin_unused - 2*(_d0 + (size_t)k*Gs + (size_t)32*Ls)), _M_IM_n);
        const __m128d z41 = _mm_add_pd(z5, z32);
        _mm_storeu_pd(&S[20], z41);
        const __m128d z63 = _mm_sub_pd(z5, z32);
        const __m128d z64 = _mm_xor_pd(_mm_permute_pd(z63, 0x1), _M_RE_n);
        _mm_storeu_pd(&S[92], z64);
        const __m128d z106 = _mm_add_pd(z103, z41);
        const __m128d z6 = _mm_loadu_pd(&zin[2*((size_t)6*Ls + (size_t)k*Gs)]);
        const __m128d z31 = _mm_xor_pd(_mm_loadu_pd(zin_unused - 2*(_d0 + (size_t)k*Gs + (size_t)31*Ls)), _M_IM_n);
        const __m128d z42 = _mm_add_pd(z6, z31);
        _mm_storeu_pd(&S[24], z42);
        const __m128d z65 = _mm_sub_pd(z6, z31);
        const __m128d z66 = _mm_xor_pd(_mm_permute_pd(z65, 0x1), _M_RE_n);
        _mm_storeu_pd(&S[96], z66);
        const __m128d z109 = _mm_add_pd(z106, z42);
        const __m128d z7 = _mm_loadu_pd(&zin[2*((size_t)7*Ls + (size_t)k*Gs)]);
        const __m128d z30 = _mm_xor_pd(_mm_loadu_pd(zin_unused - 2*(_d0 + (size_t)k*Gs + (size_t)30*Ls)), _M_IM_n);
        const __m128d z43 = _mm_add_pd(z7, z30);
        _mm_storeu_pd(&S[28], z43);
        const __m128d z67 = _mm_sub_pd(z7, z30);
        const __m128d z68 = _mm_xor_pd(_mm_permute_pd(z67, 0x1), _M_RE_n);
        _mm_storeu_pd(&S[100], z68);
        const __m128d z112 = _mm_add_pd(z109, z43);
        const __m128d z8 = _mm_loadu_pd(&zin[2*((size_t)8*Ls + (size_t)k*Gs)]);
        const __m128d z29 = _mm_xor_pd(_mm_loadu_pd(zin_unused - 2*(_d0 + (size_t)k*Gs + (size_t)29*Ls)), _M_IM_n);
        const __m128d z44 = _mm_add_pd(z8, z29);
        _mm_storeu_pd(&S[32], z44);
        const __m128d z69 = _mm_sub_pd(z8, z29);
        const __m128d z70 = _mm_xor_pd(_mm_permute_pd(z69, 0x1), _M_RE_n);
        _mm_storeu_pd(&S[104], z70);
        const __m128d z115 = _mm_add_pd(z112, z44);
        const __m128d z9 = _mm_loadu_pd(&zin[2*((size_t)9*Ls + (size_t)k*Gs)]);
        const __m128d z28 = _mm_xor_pd(_mm_loadu_pd(zin_unused - 2*(_d0 + (size_t)k*Gs + (size_t)28*Ls)), _M_IM_n);
        const __m128d z45 = _mm_add_pd(z9, z28);
        _mm_storeu_pd(&S[36], z45);
        const __m128d z71 = _mm_sub_pd(z9, z28);
        const __m128d z72 = _mm_xor_pd(_mm_permute_pd(z71, 0x1), _M_RE_n);
        _mm_storeu_pd(&S[108], z72);
        const __m128d z118 = _mm_add_pd(z115, z45);
        const __m128d z10 = _mm_loadu_pd(&zin[2*((size_t)10*Ls + (size_t)k*Gs)]);
        const __m128d z27 = _mm_xor_pd(_mm_loadu_pd(zin_unused - 2*(_d0 + (size_t)k*Gs + (size_t)27*Ls)), _M_IM_n);
        const __m128d z46 = _mm_add_pd(z10, z27);
        _mm_storeu_pd(&S[40], z46);
        const __m128d z73 = _mm_sub_pd(z10, z27);
        const __m128d z74 = _mm_xor_pd(_mm_permute_pd(z73, 0x1), _M_RE_n);
        _mm_storeu_pd(&S[112], z74);
        const __m128d z121 = _mm_add_pd(z118, z46);
        const __m128d z11 = _mm_loadu_pd(&zin[2*((size_t)11*Ls + (size_t)k*Gs)]);
        const __m128d z26 = _mm_xor_pd(_mm_loadu_pd(zin_unused - 2*(_d0 + (size_t)k*Gs + (size_t)26*Ls)), _M_IM_n);
        const __m128d z47 = _mm_add_pd(z11, z26);
        _mm_storeu_pd(&S[44], z47);
        const __m128d z75 = _mm_sub_pd(z11, z26);
        const __m128d z76 = _mm_xor_pd(_mm_permute_pd(z75, 0x1), _M_RE_n);
        _mm_storeu_pd(&S[116], z76);
        const __m128d z124 = _mm_add_pd(z121, z47);
        const __m128d z12 = _mm_loadu_pd(&zin[2*((size_t)12*Ls + (size_t)k*Gs)]);
        const __m128d z25 = _mm_xor_pd(_mm_loadu_pd(zin_unused - 2*(_d0 + (size_t)k*Gs + (size_t)25*Ls)), _M_IM_n);
        const __m128d z48 = _mm_add_pd(z12, z25);
        _mm_storeu_pd(&S[48], z48);
        const __m128d z77 = _mm_sub_pd(z12, z25);
        const __m128d z78 = _mm_xor_pd(_mm_permute_pd(z77, 0x1), _M_RE_n);
        _mm_storeu_pd(&S[120], z78);
        const __m128d z127 = _mm_add_pd(z124, z48);
        const __m128d z13 = _mm_loadu_pd(&zin[2*((size_t)13*Ls + (size_t)k*Gs)]);
        const __m128d z24 = _mm_xor_pd(_mm_loadu_pd(zin_unused - 2*(_d0 + (size_t)k*Gs + (size_t)24*Ls)), _M_IM_n);
        const __m128d z49 = _mm_add_pd(z13, z24);
        _mm_storeu_pd(&S[52], z49);
        const __m128d z79 = _mm_sub_pd(z13, z24);
        const __m128d z80 = _mm_xor_pd(_mm_permute_pd(z79, 0x1), _M_RE_n);
        _mm_storeu_pd(&S[124], z80);
        const __m128d z130 = _mm_add_pd(z127, z49);
        const __m128d z14 = _mm_loadu_pd(&zin[2*((size_t)14*Ls + (size_t)k*Gs)]);
        const __m128d z23 = _mm_xor_pd(_mm_loadu_pd(zin_unused - 2*(_d0 + (size_t)k*Gs + (size_t)23*Ls)), _M_IM_n);
        const __m128d z50 = _mm_add_pd(z14, z23);
        _mm_storeu_pd(&S[56], z50);
        const __m128d z81 = _mm_sub_pd(z14, z23);
        const __m128d z82 = _mm_xor_pd(_mm_permute_pd(z81, 0x1), _M_RE_n);
        _mm_storeu_pd(&S[128], z82);
        const __m128d z133 = _mm_add_pd(z130, z50);
        const __m128d z15 = _mm_loadu_pd(&zin[2*((size_t)15*Ls + (size_t)k*Gs)]);
        const __m128d z22 = _mm_xor_pd(_mm_loadu_pd(zin_unused - 2*(_d0 + (size_t)k*Gs + (size_t)22*Ls)), _M_IM_n);
        const __m128d z51 = _mm_add_pd(z15, z22);
        _mm_storeu_pd(&S[60], z51);
        const __m128d z83 = _mm_sub_pd(z15, z22);
        const __m128d z84 = _mm_xor_pd(_mm_permute_pd(z83, 0x1), _M_RE_n);
        _mm_storeu_pd(&S[132], z84);
        const __m128d z136 = _mm_add_pd(z133, z51);
        const __m128d z16 = _mm_loadu_pd(&zin[2*((size_t)16*Ls + (size_t)k*Gs)]);
        const __m128d z21 = _mm_xor_pd(_mm_loadu_pd(zin_unused - 2*(_d0 + (size_t)k*Gs + (size_t)21*Ls)), _M_IM_n);
        const __m128d z52 = _mm_add_pd(z16, z21);
        _mm_storeu_pd(&S[64], z52);
        const __m128d z85 = _mm_sub_pd(z16, z21);
        const __m128d z86 = _mm_xor_pd(_mm_permute_pd(z85, 0x1), _M_RE_n);
        _mm_storeu_pd(&S[136], z86);
        const __m128d z139 = _mm_add_pd(z136, z52);
        const __m128d z17 = _mm_loadu_pd(&zin[2*((size_t)17*Ls + (size_t)k*Gs)]);
        const __m128d z20 = _mm_xor_pd(_mm_loadu_pd(zin_unused - 2*(_d0 + (size_t)k*Gs + (size_t)20*Ls)), _M_IM_n);
        const __m128d z53 = _mm_add_pd(z17, z20);
        _mm_storeu_pd(&S[68], z53);
        const __m128d z87 = _mm_sub_pd(z17, z20);
        const __m128d z88 = _mm_xor_pd(_mm_permute_pd(z87, 0x1), _M_RE_n);
        _mm_storeu_pd(&S[140], z88);
        const __m128d z142 = _mm_add_pd(z139, z53);
        const __m128d z18 = ((2*(_d0 + (size_t)k*Gs) < Ls) ? _mm_loadu_pd(&zin[2*((size_t)18*Ls + (size_t)k*Gs)]) : _mm_xor_pd(_mm_loadu_pd(zin_unused - 2*(_d0 + (size_t)k*Gs + (size_t)18*Ls)), _M_IM_n));
        const __m128d z19 = _mm_xor_pd(_mm_loadu_pd(zin_unused - 2*(_d0 + (size_t)k*Gs + (size_t)19*Ls)), _M_IM_n);
        const __m128d z54 = _mm_add_pd(z18, z19);
        _mm_storeu_pd(&S[72], z54);
        const __m128d z89 = _mm_sub_pd(z18, z19);
        const __m128d z90 = _mm_xor_pd(_mm_permute_pd(z89, 0x1), _M_RE_n);
        _mm_storeu_pd(&S[144], z90);
        const __m128d z145 = _mm_add_pd(z142, z54);
        _mm_storeu_pd(&zout[2*((size_t)0*OLs + (size_t)k*OGs)], z145);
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
        for (int i = 0; i < 18; i++) {
            const __m128d sv = _mm_loadu_pd(&S[4 * (1 + i)]);
            const __m128d rv = _mm_loadu_pd(&S[4 * (19 + i)]);
            p0 = _mm_fmadd_pd(_mm_set1_pd(_ODDC_37[0][i]), sv, p0);
            q0 = _mm_fmadd_pd(_mm_set1_pd(_ODDS_37[0][i]), rv, q0);
            p1 = _mm_fmadd_pd(_mm_set1_pd(_ODDC_37[1][i]), sv, p1);
            q1 = _mm_fmadd_pd(_mm_set1_pd(_ODDS_37[1][i]), rv, q1);
            p2 = _mm_fmadd_pd(_mm_set1_pd(_ODDC_37[2][i]), sv, p2);
            q2 = _mm_fmadd_pd(_mm_set1_pd(_ODDS_37[2][i]), rv, q2);
            p3 = _mm_fmadd_pd(_mm_set1_pd(_ODDC_37[3][i]), sv, p3);
            q3 = _mm_fmadd_pd(_mm_set1_pd(_ODDS_37[3][i]), rv, q3);
            p4 = _mm_fmadd_pd(_mm_set1_pd(_ODDC_37[4][i]), sv, p4);
            q4 = _mm_fmadd_pd(_mm_set1_pd(_ODDS_37[4][i]), rv, q4);
            p5 = _mm_fmadd_pd(_mm_set1_pd(_ODDC_37[5][i]), sv, p5);
            q5 = _mm_fmadd_pd(_mm_set1_pd(_ODDS_37[5][i]), rv, q5);
        }
        const __m128d a0 = _mm_add_pd(p0, q0);
        const __m128d b0 = _mm_sub_pd(p0, q0);
        const __m128d oa0 = _mm_fmadd_pd(_wc1_n, a0, _mm_mul_pd(_ws1_n, _mm_permute_pd(a0, 0x1)));
        _mm_storeu_pd(&zout[2*((size_t)1*OLs + (size_t)k*OGs)], oa0);
        const __m128d ob0 = _mm_fmadd_pd(_wc36_n, b0, _mm_mul_pd(_ws36_n, _mm_permute_pd(b0, 0x1)));
        _mm_storeu_pd(&zout[2*((size_t)36*OLs + (size_t)k*OGs)], ob0);
        const __m128d a1 = _mm_add_pd(p1, q1);
        const __m128d b1 = _mm_sub_pd(p1, q1);
        const __m128d oa1 = _mm_fmadd_pd(_wc2_n, a1, _mm_mul_pd(_ws2_n, _mm_permute_pd(a1, 0x1)));
        _mm_storeu_pd(&zout[2*((size_t)2*OLs + (size_t)k*OGs)], oa1);
        const __m128d ob1 = _mm_fmadd_pd(_wc35_n, b1, _mm_mul_pd(_ws35_n, _mm_permute_pd(b1, 0x1)));
        _mm_storeu_pd(&zout[2*((size_t)35*OLs + (size_t)k*OGs)], ob1);
        const __m128d a2 = _mm_add_pd(p2, q2);
        const __m128d b2 = _mm_sub_pd(p2, q2);
        const __m128d oa2 = _mm_fmadd_pd(_wc3_n, a2, _mm_mul_pd(_ws3_n, _mm_permute_pd(a2, 0x1)));
        _mm_storeu_pd(&zout[2*((size_t)3*OLs + (size_t)k*OGs)], oa2);
        const __m128d ob2 = _mm_fmadd_pd(_wc34_n, b2, _mm_mul_pd(_ws34_n, _mm_permute_pd(b2, 0x1)));
        _mm_storeu_pd(&zout[2*((size_t)34*OLs + (size_t)k*OGs)], ob2);
        const __m128d a3 = _mm_add_pd(p3, q3);
        const __m128d b3 = _mm_sub_pd(p3, q3);
        const __m128d oa3 = _mm_fmadd_pd(_wc4_n, a3, _mm_mul_pd(_ws4_n, _mm_permute_pd(a3, 0x1)));
        _mm_storeu_pd(&zout[2*((size_t)4*OLs + (size_t)k*OGs)], oa3);
        const __m128d ob3 = _mm_fmadd_pd(_wc33_n, b3, _mm_mul_pd(_ws33_n, _mm_permute_pd(b3, 0x1)));
        _mm_storeu_pd(&zout[2*((size_t)33*OLs + (size_t)k*OGs)], ob3);
        const __m128d a4 = _mm_add_pd(p4, q4);
        const __m128d b4 = _mm_sub_pd(p4, q4);
        const __m128d oa4 = _mm_fmadd_pd(_wc5_n, a4, _mm_mul_pd(_ws5_n, _mm_permute_pd(a4, 0x1)));
        _mm_storeu_pd(&zout[2*((size_t)5*OLs + (size_t)k*OGs)], oa4);
        const __m128d ob4 = _mm_fmadd_pd(_wc32_n, b4, _mm_mul_pd(_ws32_n, _mm_permute_pd(b4, 0x1)));
        _mm_storeu_pd(&zout[2*((size_t)32*OLs + (size_t)k*OGs)], ob4);
        const __m128d a5 = _mm_add_pd(p5, q5);
        const __m128d b5 = _mm_sub_pd(p5, q5);
        const __m128d oa5 = _mm_fmadd_pd(_wc6_n, a5, _mm_mul_pd(_ws6_n, _mm_permute_pd(a5, 0x1)));
        _mm_storeu_pd(&zout[2*((size_t)6*OLs + (size_t)k*OGs)], oa5);
        const __m128d ob5 = _mm_fmadd_pd(_wc31_n, b5, _mm_mul_pd(_ws31_n, _mm_permute_pd(b5, 0x1)));
        _mm_storeu_pd(&zout[2*((size_t)31*OLs + (size_t)k*OGs)], ob5);
        }
        { /* ODD PASS 2: output pairs m = 7..12, term loop over S[] */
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
        for (int i = 0; i < 18; i++) {
            const __m128d sv = _mm_loadu_pd(&S[4 * (1 + i)]);
            const __m128d rv = _mm_loadu_pd(&S[4 * (19 + i)]);
            p0 = _mm_fmadd_pd(_mm_set1_pd(_ODDC_37[6][i]), sv, p0);
            q0 = _mm_fmadd_pd(_mm_set1_pd(_ODDS_37[6][i]), rv, q0);
            p1 = _mm_fmadd_pd(_mm_set1_pd(_ODDC_37[7][i]), sv, p1);
            q1 = _mm_fmadd_pd(_mm_set1_pd(_ODDS_37[7][i]), rv, q1);
            p2 = _mm_fmadd_pd(_mm_set1_pd(_ODDC_37[8][i]), sv, p2);
            q2 = _mm_fmadd_pd(_mm_set1_pd(_ODDS_37[8][i]), rv, q2);
            p3 = _mm_fmadd_pd(_mm_set1_pd(_ODDC_37[9][i]), sv, p3);
            q3 = _mm_fmadd_pd(_mm_set1_pd(_ODDS_37[9][i]), rv, q3);
            p4 = _mm_fmadd_pd(_mm_set1_pd(_ODDC_37[10][i]), sv, p4);
            q4 = _mm_fmadd_pd(_mm_set1_pd(_ODDS_37[10][i]), rv, q4);
            p5 = _mm_fmadd_pd(_mm_set1_pd(_ODDC_37[11][i]), sv, p5);
            q5 = _mm_fmadd_pd(_mm_set1_pd(_ODDS_37[11][i]), rv, q5);
        }
        const __m128d a0 = _mm_add_pd(p0, q0);
        const __m128d b0 = _mm_sub_pd(p0, q0);
        const __m128d oa0 = _mm_fmadd_pd(_wc7_n, a0, _mm_mul_pd(_ws7_n, _mm_permute_pd(a0, 0x1)));
        _mm_storeu_pd(&zout[2*((size_t)7*OLs + (size_t)k*OGs)], oa0);
        const __m128d ob0 = _mm_fmadd_pd(_wc30_n, b0, _mm_mul_pd(_ws30_n, _mm_permute_pd(b0, 0x1)));
        _mm_storeu_pd(&zout[2*((size_t)30*OLs + (size_t)k*OGs)], ob0);
        const __m128d a1 = _mm_add_pd(p1, q1);
        const __m128d b1 = _mm_sub_pd(p1, q1);
        const __m128d oa1 = _mm_fmadd_pd(_wc8_n, a1, _mm_mul_pd(_ws8_n, _mm_permute_pd(a1, 0x1)));
        _mm_storeu_pd(&zout[2*((size_t)8*OLs + (size_t)k*OGs)], oa1);
        const __m128d ob1 = _mm_fmadd_pd(_wc29_n, b1, _mm_mul_pd(_ws29_n, _mm_permute_pd(b1, 0x1)));
        _mm_storeu_pd(&zout[2*((size_t)29*OLs + (size_t)k*OGs)], ob1);
        const __m128d a2 = _mm_add_pd(p2, q2);
        const __m128d b2 = _mm_sub_pd(p2, q2);
        const __m128d oa2 = _mm_fmadd_pd(_wc9_n, a2, _mm_mul_pd(_ws9_n, _mm_permute_pd(a2, 0x1)));
        _mm_storeu_pd(&zout[2*((size_t)9*OLs + (size_t)k*OGs)], oa2);
        const __m128d ob2 = _mm_fmadd_pd(_wc28_n, b2, _mm_mul_pd(_ws28_n, _mm_permute_pd(b2, 0x1)));
        _mm_storeu_pd(&zout[2*((size_t)28*OLs + (size_t)k*OGs)], ob2);
        const __m128d a3 = _mm_add_pd(p3, q3);
        const __m128d b3 = _mm_sub_pd(p3, q3);
        const __m128d oa3 = _mm_fmadd_pd(_wc10_n, a3, _mm_mul_pd(_ws10_n, _mm_permute_pd(a3, 0x1)));
        _mm_storeu_pd(&zout[2*((size_t)10*OLs + (size_t)k*OGs)], oa3);
        const __m128d ob3 = _mm_fmadd_pd(_wc27_n, b3, _mm_mul_pd(_ws27_n, _mm_permute_pd(b3, 0x1)));
        _mm_storeu_pd(&zout[2*((size_t)27*OLs + (size_t)k*OGs)], ob3);
        const __m128d a4 = _mm_add_pd(p4, q4);
        const __m128d b4 = _mm_sub_pd(p4, q4);
        const __m128d oa4 = _mm_fmadd_pd(_wc11_n, a4, _mm_mul_pd(_ws11_n, _mm_permute_pd(a4, 0x1)));
        _mm_storeu_pd(&zout[2*((size_t)11*OLs + (size_t)k*OGs)], oa4);
        const __m128d ob4 = _mm_fmadd_pd(_wc26_n, b4, _mm_mul_pd(_ws26_n, _mm_permute_pd(b4, 0x1)));
        _mm_storeu_pd(&zout[2*((size_t)26*OLs + (size_t)k*OGs)], ob4);
        const __m128d a5 = _mm_add_pd(p5, q5);
        const __m128d b5 = _mm_sub_pd(p5, q5);
        const __m128d oa5 = _mm_fmadd_pd(_wc12_n, a5, _mm_mul_pd(_ws12_n, _mm_permute_pd(a5, 0x1)));
        _mm_storeu_pd(&zout[2*((size_t)12*OLs + (size_t)k*OGs)], oa5);
        const __m128d ob5 = _mm_fmadd_pd(_wc25_n, b5, _mm_mul_pd(_ws25_n, _mm_permute_pd(b5, 0x1)));
        _mm_storeu_pd(&zout[2*((size_t)25*OLs + (size_t)k*OGs)], ob5);
        }
        { /* ODD PASS 2: output pairs m = 13..18, term loop over S[] */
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
        for (int i = 0; i < 18; i++) {
            const __m128d sv = _mm_loadu_pd(&S[4 * (1 + i)]);
            const __m128d rv = _mm_loadu_pd(&S[4 * (19 + i)]);
            p0 = _mm_fmadd_pd(_mm_set1_pd(_ODDC_37[12][i]), sv, p0);
            q0 = _mm_fmadd_pd(_mm_set1_pd(_ODDS_37[12][i]), rv, q0);
            p1 = _mm_fmadd_pd(_mm_set1_pd(_ODDC_37[13][i]), sv, p1);
            q1 = _mm_fmadd_pd(_mm_set1_pd(_ODDS_37[13][i]), rv, q1);
            p2 = _mm_fmadd_pd(_mm_set1_pd(_ODDC_37[14][i]), sv, p2);
            q2 = _mm_fmadd_pd(_mm_set1_pd(_ODDS_37[14][i]), rv, q2);
            p3 = _mm_fmadd_pd(_mm_set1_pd(_ODDC_37[15][i]), sv, p3);
            q3 = _mm_fmadd_pd(_mm_set1_pd(_ODDS_37[15][i]), rv, q3);
            p4 = _mm_fmadd_pd(_mm_set1_pd(_ODDC_37[16][i]), sv, p4);
            q4 = _mm_fmadd_pd(_mm_set1_pd(_ODDS_37[16][i]), rv, q4);
            p5 = _mm_fmadd_pd(_mm_set1_pd(_ODDC_37[17][i]), sv, p5);
            q5 = _mm_fmadd_pd(_mm_set1_pd(_ODDS_37[17][i]), rv, q5);
        }
        const __m128d a0 = _mm_add_pd(p0, q0);
        const __m128d b0 = _mm_sub_pd(p0, q0);
        const __m128d oa0 = _mm_fmadd_pd(_wc13_n, a0, _mm_mul_pd(_ws13_n, _mm_permute_pd(a0, 0x1)));
        _mm_storeu_pd(&zout[2*((size_t)13*OLs + (size_t)k*OGs)], oa0);
        const __m128d ob0 = _mm_fmadd_pd(_wc24_n, b0, _mm_mul_pd(_ws24_n, _mm_permute_pd(b0, 0x1)));
        _mm_storeu_pd(&zout[2*((size_t)24*OLs + (size_t)k*OGs)], ob0);
        const __m128d a1 = _mm_add_pd(p1, q1);
        const __m128d b1 = _mm_sub_pd(p1, q1);
        const __m128d oa1 = _mm_fmadd_pd(_wc14_n, a1, _mm_mul_pd(_ws14_n, _mm_permute_pd(a1, 0x1)));
        _mm_storeu_pd(&zout[2*((size_t)14*OLs + (size_t)k*OGs)], oa1);
        const __m128d ob1 = _mm_fmadd_pd(_wc23_n, b1, _mm_mul_pd(_ws23_n, _mm_permute_pd(b1, 0x1)));
        _mm_storeu_pd(&zout[2*((size_t)23*OLs + (size_t)k*OGs)], ob1);
        const __m128d a2 = _mm_add_pd(p2, q2);
        const __m128d b2 = _mm_sub_pd(p2, q2);
        const __m128d oa2 = _mm_fmadd_pd(_wc15_n, a2, _mm_mul_pd(_ws15_n, _mm_permute_pd(a2, 0x1)));
        _mm_storeu_pd(&zout[2*((size_t)15*OLs + (size_t)k*OGs)], oa2);
        const __m128d ob2 = _mm_fmadd_pd(_wc22_n, b2, _mm_mul_pd(_ws22_n, _mm_permute_pd(b2, 0x1)));
        _mm_storeu_pd(&zout[2*((size_t)22*OLs + (size_t)k*OGs)], ob2);
        const __m128d a3 = _mm_add_pd(p3, q3);
        const __m128d b3 = _mm_sub_pd(p3, q3);
        const __m128d oa3 = _mm_fmadd_pd(_wc16_n, a3, _mm_mul_pd(_ws16_n, _mm_permute_pd(a3, 0x1)));
        _mm_storeu_pd(&zout[2*((size_t)16*OLs + (size_t)k*OGs)], oa3);
        const __m128d ob3 = _mm_fmadd_pd(_wc21_n, b3, _mm_mul_pd(_ws21_n, _mm_permute_pd(b3, 0x1)));
        _mm_storeu_pd(&zout[2*((size_t)21*OLs + (size_t)k*OGs)], ob3);
        const __m128d a4 = _mm_add_pd(p4, q4);
        const __m128d b4 = _mm_sub_pd(p4, q4);
        const __m128d oa4 = _mm_fmadd_pd(_wc17_n, a4, _mm_mul_pd(_ws17_n, _mm_permute_pd(a4, 0x1)));
        _mm_storeu_pd(&zout[2*((size_t)17*OLs + (size_t)k*OGs)], oa4);
        const __m128d ob4 = _mm_fmadd_pd(_wc20_n, b4, _mm_mul_pd(_ws20_n, _mm_permute_pd(b4, 0x1)));
        _mm_storeu_pd(&zout[2*((size_t)20*OLs + (size_t)k*OGs)], ob4);
        const __m128d a5 = _mm_add_pd(p5, q5);
        const __m128d b5 = _mm_sub_pd(p5, q5);
        const __m128d oa5 = _mm_fmadd_pd(_wc18_n, a5, _mm_mul_pd(_ws18_n, _mm_permute_pd(a5, 0x1)));
        _mm_storeu_pd(&zout[2*((size_t)18*OLs + (size_t)k*OGs)], oa5);
        const __m128d ob5 = _mm_fmadd_pd(_wc19_n, b5, _mm_mul_pd(_ws19_n, _mm_permute_pd(b5, 0x1)));
        _mm_storeu_pd(&zout[2*((size_t)19*OLs + (size_t)k*OGs)], ob5);
        }
    }
}

__attribute__((target("avx2,fma")))
void radix37_z_t2csght_bwd_avx2(
    const double *            zin,
    const double *            zin_unused,
    double       *            zout,
    double       *            zout_unused,
    const double * tw_re, const double * tw_im,
    size_t Ls, size_t Gs, size_t OLs, size_t OGs, size_t count)
{
    /* t2csght: the transposed group loop reading the HALF SPECTRUM: zin = the caller's spectrum, zin_unused = obase (its natural bases, scaled, stride count), zout_unused = its mirror base (in + 2N); Ls / OLs = the leg stride and column pitch there; the blocks go out in block order (a last stage: one column per block, leg stride 1, column pitch R). Gs = groups; one call per stage. */
    const size_t *obase = (const size_t *)zin_unused;
    for (size_t g = 0; g < Gs; g++)   /* a last stage: one column per block */
        _t2csght37_body(zin + 2 * obase[g * count], zout_unused,
                        zout + 2 * (g * count * 37), zin,
                        tw_re, tw_im + 32 * g, Ls, OLs, 1, 37, count);
}
