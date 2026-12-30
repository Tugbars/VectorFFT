/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/*!
 * @file il2p.h
 * @brief The pair and the three-stage chain: a transform of N = R1 x R2, or of R2 x A x B, in
 *        two or three passes of kernels, interleaved from end to end. Also the lookups
 *        through which the engines find their kernels.
 *
 * How the pair works. The first pass runs a kernel of radix R2 without twiddles on R1
 * columns, and its stores write the result transposed. The second pass runs a kernel of
 * radix R1 with twiddles on R2 columns.
 * @verbatim
 *   first pass, radix R2    count = R1, input stride R1, output stride R2. The transpose is
 *                           in the stores: element (leg p, column k) lands at
 *                           mid[2 (k R2 + p)].
 *   second pass, radix R1   count = R2, strides R2. It reads what the first pass wrote with
 *                           leg = k and column = p, and takes its twiddles from a stream.
 * @endverbatim
 * A leg is one of the R inputs of a kernel; a column is one of the `count` independent
 * transforms of one call.
 *
 * Why no split arrays between the passes. Every intermediate stays interleaved: re, im, re,
 * im. Converting to two arrays between the passes and back costs more than two passes can
 * win by it, as long as the data of the transform fits the L1 data cache, and the pair is
 * the engine of those lengths.
 *
 * The twiddle stream of the second pass. For each pair of columns and each leg l from 1 to
 * R1 - 1 there is one record of 8 values, the cosines of the two columns and then their
 * sines with alternating sign:
 * @verbatim
 *   [ c(k), c(k), c(k+1), c(k+1) ] [ -s(k), +s(k), -s(k+1), +s(k+1) ]    angle -2 pi l k / N
 * @endverbatim
 * The kernel applies it with one fused multiply-add and one swap of the real and imaginary
 * parts. The backward transform runs the same kernel code on a conjugated table: the
 * conjugation is in the table and not in the kernel.
 *
 * The kernel kinds that this file looks up, by the tag in their names:
 * @verbatim
 *   n1t      no twiddles, transposed stores: the first pass of the pair (called leaf)
 *   t2       twiddles from a stream: the second pass of the pair (called mid)
 *   n1       no twiddles, natural order: the last backward stage
 *   t2t      backward: butterflies, then the twiddle, then transposed stores
 *   t2tg     t2t whose output groups stand a stride apart: the middle of a backward chain
 *   n1c t2c  the kernels of a column pass of a 2D plan
 *   t2cp t2cs t2csg t2csgn msz
 *            the kernels of the flat chain (il/rank1/il_flatdit.h)
 *   b...     a blocked form: the kernel does its own transform in two passes inside itself
 *   fcp_column_first fcp_column_later
 *            the stages of FCP over the columns of a plane, in the float library (il/rank1/il_flatcp.h)
 * @endverbatim
 */
#ifndef VFFT_IL2P_H
#define VFFT_IL2P_H
#include "vfft_prec.h" // vfft_real: double, or float in the float library

#include "tw_exact.h" // cos and sin of 2 pi p / n, rounded once, for the twiddle tables
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#include "common/math/pi.h"

#include "common/support/zalloc.h" // aligned allocation

/*! The signature of every interleaved kernel: (zin, unused, zout, unused, tw_re, tw_im, Ls,
 *  Gs, OLs, OGs, count). Ls and OLs are the strides between the legs of the input and of the
 *  output, in complex elements; Gs and OGs are the strides between groups, for the kinds that
 *  use them; count is the number of columns. Two kinds read the second argument: t2csgn takes a
 *  table there, and fcp_column_first the address of its first leg, or NULL
 *  (vfft_il2p_first_col_fn). */
typedef void (*vfft_il2p_fn)(const vfft_real *, const vfft_real *, vfft_real *, vfft_real *,
                             const vfft_real *, const vfft_real *,
                             size_t, size_t, size_t, size_t, size_t);

/* The kernels are declared by a generated header (il/isa/il_isa.h picks the one for the
 * vector width of the build): an extern declaration for each kernel, and for each kind a list
 * of the radices that exist. The lookups below expand those lists, so "the kernel exists" and
 * "a lookup can find it" cannot drift apart. A few kernels are not in the generated lists and
 * are declared by hand below: the tangent kernels, and the blocked forward kernels of radix
 * 16, 32 and 64. */
#include "il_isa.h"
#include "il_solo_registry.h" // the one-kernel transforms
#ifdef VFFT_FCP_REGISTRY_H
#include VFFT_FCP_REGISTRY_H // the float library: FCP, whose butterflies run over columns too
#endif


/* The blocked kernels with twiddles (tag b). A blocked kernel does its own transform of radix
 * R in two passes inside the kernel, m x p, so that it holds at most max(m, p) values at
 * once where the plain kernel holds R. At radix 32 the plain kernel needs more values than
 * there are vector registers and keeps moving them to and from the stack; the blocked form
 * needs almost none of that, and is faster. The tag names the split: t2b48 is 4 x 8.
 *
 * Which form a plan uses is never set by hand: it is measured for each length and stored in
 * the row (il_kv; the forms are listed further down). A create times nothing. These are
 * forward kernels; the backward blocked forms are the t2t kernels (vfft_il2p_t2t_bwd_v_fn).
 * A blocked kernel has a narrow remainder pass for the columns that its wide loop leaves, so
 * any count is legal. */
#define VFFT_IL2P_DECL_T2B(SYM) \
  extern void SYM( \
      const vfft_real *, const vfft_real *, vfft_real *, vfft_real *, \
      const vfft_real *, const vfft_real *, size_t, size_t, size_t, size_t, size_t);
VFFT_IL_DECL(VFFT_IL_SYM(radix16_z_t2b_fwd))
VFFT_IL_DECL(VFFT_IL_SYM(radix32_z_t2b_fwd))
VFFT_IL_DECL(VFFT_IL_SYM(radix32_z_t2b48_fwd))
/* Radix 64: the forward counterparts of the backward 8 x 8 and 4 x 16 kernels. The plain
 * kernel of radix 64 spends more of its time on the stack than any other; blocking as 8 x 8
 * removes most of that. */
VFFT_IL2P_DECL_T2B(radix64_z_t2b88_fwd_avx2)
VFFT_IL2P_DECL_T2B(radix64_z_t2b416_fwd_avx2)
#undef VFFT_IL2P_DECL_T2B

/* The kernels without twiddles and with transposed stores (n1t) are declared by the generated
 * header, for three classes of radix: the powers of two 4 to 64; the even composites 6, 10
 * and 12, for pairs like 36 = 6 x 6 and 144 = 12 x 12; and the odd radices 3 to 27, for pairs
 * of odd lengths like 45 = 9 x 5 and 225 = 15 x 15, where both counts are odd and the narrow
 * remainder pass serves the last column.
 *
 * Their blocked forms (n1tb) are declared here. They are forward kernels, candidates of the
 * race like the blocked kernels with twiddles. n1tb, 2 x 16, gives the same bits as n1t;
 * n1tb48, 4 x 8, and the two of radix 64 differ from it in the last digits. */
VFFT_IL_DECL(VFFT_IL_SYM(radix32_z_n1tb_fwd))
VFFT_IL_DECL(VFFT_IL_SYM(radix32_z_n1tb48_fwd))
extern void radix64_z_n1tb88_fwd_avx2(
    const vfft_real *, const vfft_real *, vfft_real *, vfft_real *,
    const vfft_real *, const vfft_real *, size_t, size_t, size_t, size_t, size_t);
extern void radix64_z_n1tb416_fwd_avx2(
    const vfft_real *, const vfft_real *, vfft_real *, vfft_real *,
    const vfft_real *, const vfft_real *, size_t, size_t, size_t, size_t, size_t);

/*! Looks up the kernel of the first pass of a pair (n1t: no twiddles, transposed stores), or
 *  0 when radix R has none. The lists hold the radices that exist in both directions, so
 *  every pair that a search finds through these two lookups has all of its kernels. */
static inline vfft_il2p_fn vfft_il2p_leaf_fn(int R, int bwd)
{
    switch (R) {
#define C(R) case R: return bwd ? VFFT_IL_SYM(radix##R##_z_n1t_bwd) : VFFT_IL_SYM(radix##R##_z_n1t_fwd);
    VFFT_IL_N1T_PAIR_RADICES(C)
#undef C
    default: return 0;
    }
}
/*! Looks up the kernel of the second pass of a pair (t2: twiddles from a stream), or 0. The
 *  odd radices serve the pairs of odd lengths and the odd factors of the three-stage chain. */

static inline vfft_il2p_fn vfft_il2p_mid_fn(int R, int bwd)
{
    switch (R) {
#define C(R) case R: return bwd ? VFFT_IL_SYM(radix##R##_z_t2_bwd) : VFFT_IL_SYM(radix##R##_z_t2_fwd);
    VFFT_IL_T2_PAIR_RADICES(C)
#undef C
    default: return 0;
    }
}

/*! Looks up t2tg: the backward kernel with twiddles whose transposed stores place the output
 *  groups a stride apart. It is the middle stage of the backward three-stage chain, where the
 *  groups of different calls interleave. */

static inline vfft_il2p_fn vfft_il2p_t2tg_bwd_fn(int R)
{
    switch (R) {
#define C(R) case R: return VFFT_IL_SYM(radix##R##_z_t2tg_bwd);
    VFFT_IL_T2TG_BWD_RADICES(C)
#undef C
    default: return 0;
    }
}

/*! Looks up t2cp: the forward kernel that applies its twiddle before its butterflies. It is
 *  the stage kernel of the flat chain (il/rank1/il_flatdit.h). The twiddle records are one
 *  for each digit, and one call serves one digit. Forward only: the backward stage of the
 *  flat chain is the kernel t2c, which is the transpose of this one already. */
static inline vfft_il2p_fn vfft_il2p_t2cp_fn(int R)
{
    switch (R) {
#ifdef VFFT_IL_T2CP_FWD_RADICES
#define C(R) case R: return VFFT_IL_SYM(radix##R##_z_t2cp_fwd);
    VFFT_IL_T2CP_FWD_RADICES(C)
#undef C
#endif
    default: return 0;
    }
}

/*! Looks up the forward stage kernel of the lane-major column pass of natural order: the
 *  column stage with its twiddle before the butterflies, because that pass runs its stages in
 *  reverse, in place. For each radix it is the body that exists for that use: the blocked
 *  bodies at 32 and 64, the factored bodies of the odd composites 15, 21, 25 and 27, and the
 *  plain t2cp elsewhere. The backward stage of that pass is the backward t2c. */
static inline vfft_il2p_fn vfft_il2p_t2cp_col_fn(int R)
{
    switch (R) {
#ifdef VFFT_IL_T2CBP48_FWD_RADICES
#define C(R_) case R_: return VFFT_IL_SYM(radix##R_##_z_t2cbp48_fwd);
    VFFT_IL_T2CBP48_FWD_RADICES(C)
#undef C
#endif
#ifdef VFFT_IL_T2CBP88_FWD_RADICES
#define C(R_) case R_: return VFFT_IL_SYM(radix##R_##_z_t2cbp88_fwd);
    VFFT_IL_T2CBP88_FWD_RADICES(C)
#undef C
#endif
#ifdef VFFT_IL_T2CP_CT_FWD_RADICES
#define C(R_) case R_: return VFFT_IL_SYM(radix##R_##_z_t2cp_ct_fwd);
    VFFT_IL_T2CP_CT_FWD_RADICES(C)
#undef C
#endif
    default: break;
    }
    return vfft_il2p_t2cp_fn(R);
}

/*! Looks up the column stage of FCP, the flat chain of the float library, in both directions
 *  (il/rank1/il_flatcp.h). Its twiddle comes before its butterfly too, but its digits are signed, so the
 *  result of a chain stands in other rows than with the kernel above (il/rank2/il2d_srow.h). Its
 *  table is that of vfft_fcp_column_table, one for both directions. The double library has no such
 *  kernel, and gets 0 for every radix. */
static inline vfft_il2p_fn vfft_il2p_signed_col_fn(int R, int bwd)
{
    (void)bwd;
    switch (R) {
#ifdef VFFT_FCP_COLUMN_LATER_RADICES
#define C(R_) case R_: return bwd ? VFFT_IL_SYM(radix##R_##_fcp_column_later_bwd) : VFFT_IL_SYM(radix##R_##_fcp_column_later_fwd);
    VFFT_FCP_COLUMN_LATER_RADICES(C)
#undef C
#endif
    default: return 0;
    }
}

/*! Looks up t2cs: the kernel with twiddles for columns that stand a stride apart. A column is
 *  one block, and lane j of a vector comes from block k + j; adjacent blocks have different
 *  twiddles, so the records are for pairs of blocks. It serves the stages of the flat chain
 *  whose runs are shorter than a vector, at full vector width. Forward only. */
static inline vfft_il2p_fn vfft_il2p_t2cs_fn(int R)
{
    switch (R) {
#ifdef VFFT_IL_T2CS_FWD_RADICES
#define C(R) case R: return VFFT_IL_SYM(radix##R##_z_t2cs_fwd);
    VFFT_IL_T2CS_FWD_RADICES(C)
#undef C
#endif
    default: return 0;
    }
}

/*! Looks up msz: a kernel for a middle stage of odd radix that is interleaved at its edges and
 *  works on separate real and imaginary values in its registers, with no shuffles inside. Its
 *  lanes come out unordered, which the stage after it accounts for. One call serves a whole
 *  stage: Gs is the number of blocks, Ls = count = D with count a multiple of 4, and tw_re
 *  holds R - 1 records of [c x 4][s x 4] for each block. It works in place on zout and does
 *  not read zin. */
static inline vfft_il2p_fn vfft_il2p_msz_fn(int R)
{
    switch (R) {
#ifdef VFFT_IL_MSZ_FWD_RADICES
#define C(R) case R: return VFFT_IL_SYM(radix##R##_z_msz_fwd);
    VFFT_IL_MSZ_FWD_RADICES(C)
#undef C
#endif
    default: return 0;
    }
}

/*! The backward counterparts of the kernels of the flat chain: this one and the two after it.
 *  The backward flat chain runs the same stages in the same sequence, with inverse
 *  butterflies and with tables that the driver conjugates. */
static inline vfft_il2p_fn vfft_il2p_msz_bwd_fn(int R)
{
    switch (R) {
#ifdef VFFT_IL_MSZ_BWD_RADICES
#define C(R) case R: return VFFT_IL_SYM(radix##R##_z_msz_bwd);
    VFFT_IL_MSZ_BWD_RADICES(C)
#undef C
#endif
    default: return 0;
    }
}
static inline vfft_il2p_fn vfft_il2p_t2csg_bwd_fn(int R)
{
    switch (R) {
#ifdef VFFT_IL_T2CSG_BWD_RADICES
#define C(R) case R: return VFFT_IL_SYM(radix##R##_z_t2csg_bwd);
    VFFT_IL_T2CSG_BWD_RADICES(C)
#undef C
#endif
    default: return 0;
    }
}
static inline vfft_il2p_fn vfft_il2p_t2csgn_bwd_fn(int R)
{
    switch (R) {
#ifdef VFFT_IL_T2CSGN_BWD_RADICES
#define C(R) case R: return VFFT_IL_SYM(radix##R##_z_t2csgn_bwd);
    VFFT_IL_T2CSGN_BWD_RADICES(C)
#undef C
#endif
    default: return 0;
    }
}

/*! The transposed backward counterparts: this one and the three after it. The flat chain of
 *  scrambled order undoes its order by running the stages in reverse, each transposed: the
 *  inverse butterflies first, then the conjugated twiddle on the outputs. They take the same
 *  arguments and tables as the forward kinds that they transpose. */
static inline vfft_il2p_fn vfft_il2p_t2cp_bwd_fn(int R)
{
    switch (R) {
#ifdef VFFT_IL_T2CP_BWD_RADICES
#define C(R) case R: return VFFT_IL_SYM(radix##R##_z_t2cp_bwd);
    VFFT_IL_T2CP_BWD_RADICES(C)
#undef C
#endif
    default: return 0;
    }
}
static inline vfft_il2p_fn vfft_il2p_mszt_bwd_fn(int R)
{
    switch (R) {
#ifdef VFFT_IL_MSZT_BWD_RADICES
#define C(R) case R: return VFFT_IL_SYM(radix##R##_z_mszt_bwd);
    VFFT_IL_MSZT_BWD_RADICES(C)
#undef C
#endif
    default: return 0;
    }
}
static inline vfft_il2p_fn vfft_il2p_t2csgt_bwd_fn(int R)
{
    switch (R) {
#ifdef VFFT_IL_T2CSGT_BWD_RADICES
#define C(R) case R: return VFFT_IL_SYM(radix##R##_z_t2csgt_bwd);
    VFFT_IL_T2CSGT_BWD_RADICES(C)
#undef C
#endif
    default: return 0;
    }
}
static inline vfft_il2p_fn vfft_il2p_t2csgnt_bwd_fn(int R)
{
    switch (R) {
#ifdef VFFT_IL_T2CSGNT_BWD_RADICES
#define C(R) case R: return VFFT_IL_SYM(radix##R##_z_t2csgnt_bwd);
    VFFT_IL_T2CSGNT_BWD_RADICES(C)
#undef C
#endif
    default: return 0;
    }
}

/*! Looks up t2csgn: t2csg with the loop over groups inside the kernel, driven by a table of
 *  output positions. One call serves a whole stage: the second argument is that table, one
 *  entry for each block, and Gs is the number of groups. It is the last stage of the flat
 *  chain where the count is 1. Forward only. */
static inline vfft_il2p_fn vfft_il2p_t2csgn_fn(int R)
{
    switch (R) {
#ifdef VFFT_IL_T2CSGN_FWD_RADICES
#define C(R) case R: return VFFT_IL_SYM(radix##R##_z_t2csgn_fwd);
    VFFT_IL_T2CSGN_FWD_RADICES(C)
#undef C
#endif
    default: return 0;
    }
}

/*! Looks up t2csg: t2cs with twiddles that the kernel generates. For each pair of columns the
 *  kernel forms a few base twiddles as products of two short tables, T1 for the pair (tw_re)
 *  and T2 for the call (tw_im), and derives the twiddles of all legs from those bases
 *  (vfft_il2p_gen2_bases). The driver then hands over tables of about 2 nb sqrt(N) records
 *  where a stream would have N. Forward only. */
static inline vfft_il2p_fn vfft_il2p_t2csg_fn(int R)
{
    switch (R) {
#ifdef VFFT_IL_T2CSG_FWD_RADICES
#define C(R) case R: return VFFT_IL_SYM(radix##R##_z_t2csg_fwd);
    VFFT_IL_T2CSG_FWD_RADICES(C)
#undef C
#endif
    default: return 0;
    }
}

//! The most base twiddles that a kernel with generated twiddles carries.
#define VFFT_IL_GEN2_MAX_BASES 8
/*!
 * @brief Gives the base powers from which a kernel of radix R generates its twiddles.
 *
 * A t2csg kernel gets, for each base t, two records that were each rounded once, and forms
 * W^(b[t]) as their product; the twiddles of the other legs are products of a few bases. So
 * no leg carries the error of a long chain of multiplications: one base squared up a ladder
 * would give leg j an error j times as large. Two sets of bases are in use:
 * @verbatim
 *   powers of 3, capped at R - 1   every radix up to 15, and 17, 21, 25, 37
 *   powers of 2                    16 and the larger primes
 * @endverbatim
 * The generator holds the same table (gen2_default_policy), and the two must agree base for
 * base: a difference makes the kernel misread its tables.
 *
 * @param R  the radix
 * @param b  receives the bases, ascending; room for VFFT_IL_GEN2_MAX_BASES
 * @return how many bases
 */
static inline int vfft_il2p_gen2_bases(int R, int *b)
{
    int n = 0;
    switch (R) {
    case 16: case 19: case 23: case 27: case 29: case 31: case 41: case 43: case 47: { //! powers of 2
        int p;
        for (p = 1; p <= R - 1; p *= 2) b[n++] = p;
        return n;
    }
    default: { //! powers of 3, capped at R - 1
        int i = 0, pi = 1, sum = 0, t;
        while (sum < R - 1) { i++; sum += pi; pi *= 3; }
        for (t = 0; t < i; t++) {
            int p = 1, e;
            for (e = 0; e < t; e++) p *= 3;
            b[n++] = p < R - 1 ? p : R - 1;
        }
        return n;
    }
    }
}

/*! Looks up the plain backward kernel without twiddles (n1: natural order in and out), the
 *  second stage of the unfused backward pair below. The kernel of vfft_il2p_leaf_fn differs
 *  from it by its transposed stores, that of vfft_il2p_mid_fn by its twiddles. */

static inline vfft_il2p_fn vfft_il2p_n1_bwd_fn(int R)
{
    switch (R) {
#define C(R) case R: return VFFT_IL_SYM(radix##R##_z_n1_bwd);
    VFFT_IL_N1_BWD_RADICES(C)
#undef C
    default: return 0;
    }
}

/*! Looks up the butterfly of the first stage of FCP over columns: a kernel without twiddles for the
 *  column passes of the float library. Its second argument is the address of the first leg where that leg
 *  does not stand before the others, or NULL. The double library has no such kernel, and gets 0. */
static inline vfft_il2p_fn vfft_il2p_first_col_fn(int R, int bwd)
{
    (void)bwd;
    switch (R) {
#ifdef VFFT_FCP_COLUMN_FIRST_RADICES
#define C(R) case R: return bwd ? VFFT_IL_SYM(radix##R##_fcp_column_first_bwd) : VFFT_IL_SYM(radix##R##_fcp_column_first_fwd);
    VFFT_FCP_COLUMN_FIRST_RADICES(C)
#undef C
#endif
    default: return 0;
    }
}

/*! Looks up n1c: the kernel without twiddles for a column pass of a 2D plan, in both
 *  directions. Its columns are adjacent columns of the plane, and it may run with its output
 *  on its input, which a column pass needs. It also serves as the in-place one-kernel
 *  transform, which is why it exists at radix 2, 6, 10 and 12 too. The second argument has to
 *  be NULL: the kernels of the float library read it. */
static inline vfft_il2p_fn vfft_il2p_n1c_fn(int R, int bwd)
{
#ifdef VFFT_FCP_COLUMN_FIRST_RADICES
    //! The float library: the butterfly of the first stage of FCP, for every radix that has one.
    if (vfft_il2p_first_col_fn(R, 0))
        return vfft_il2p_first_col_fn(R, bwd);
#endif
    /* Which body serves each radix: the plain one at 4, 8 and 16; a blocked one at 32 (4 x 8)
     * and at 64 (8 x 8), where the plain body does not fit the registers. */
    switch (R) {
    case 32: return bwd ? VFFT_IL_SYM(radix32_z_n1cb48_bwd)
                        : VFFT_IL_SYM(radix32_z_n1cb48_fwd);
    case 64: return bwd ? VFFT_IL_SYM(radix64_z_n1cb88_bwd)
                        : VFFT_IL_SYM(radix64_z_n1cb88_fwd);
    default: break;
    }
#ifdef VFFT_IL_N1CCONJ_PAIR_RADICES
    /* A radix that exists in the form that keeps the cosine and the sine parts apart (n1cconj)
     * is served by that form. A build without such a list keeps the body below. */
    switch (R) {
#define C(R) case R: return bwd ? VFFT_IL_SYM(radix##R##_z_n1cconj_bwd) : VFFT_IL_SYM(radix##R##_z_n1cconj_fwd);
    VFFT_IL_N1CCONJ_PAIR_RADICES(C)
#undef C
    default: break;
    }
#endif
#ifdef VFFT_IL_N1C_CT_PAIR_RADICES
    /* The odd composites 15, 21, 25 and 27 have one body, the factored one (n1c_ct: 15 as
     * 3 x 5, and so on). It needs no array on the stack, and is faster than the direct kernel
     * that it replaced. */
    switch (R) {
#define C(R) case R: return bwd ? VFFT_IL_SYM(radix##R##_z_n1c_ct_bwd) : VFFT_IL_SYM(radix##R##_z_n1c_ct_fwd);
    VFFT_IL_N1C_CT_PAIR_RADICES(C)
#undef C
    default: break;
    }
#endif
    /* Every other radix comes from the generated list, never from a list written here: a
     * kernel that exists and that this switch left out would ship and never be used. */
    switch (R) {
#define C(R) case R: return bwd ? VFFT_IL_SYM(radix##R##_z_n1c_bwd) : VFFT_IL_SYM(radix##R##_z_n1c_fwd);
    VFFT_IL_N1C_PAIR_RADICES(C)
#undef C
    default: return 0;
    }
}

/*! Looks up t2c: the kernel with twiddles for a column stage of a 2D plan, in both
 *  directions. It works in place, one stage at a time, with one twiddle record for each digit
 *  and leg, which the kernel broadcasts where it uses it. Ls = D x N2, Gs = N2 (the row
 *  pitch), OGs = D. The driver builds the table; backward uses a conjugated table with the
 *  same kernel. */
static inline vfft_il2p_fn vfft_il2p_t2c_fn(int R, int bwd)
{
    /* Which body serves each radix: the plain one at 4 and 8; at 16 the blocked 4 x 4 body,
     * its only one (the plain stage held 40 vectors at once, far more than the registers);
     * at 32 the blocked 4 x 8; at 64 the blocked 8 x 8. */
    switch (R) {
#ifdef VFFT_IL_T2CB44_PAIR_RADICES // radix 16: the blocked 4 x 4 body, where the generated list has it
#define C(R_) case R_: return bwd ? VFFT_IL_SYM(radix##R_##_z_t2cb44_bwd) : VFFT_IL_SYM(radix##R_##_z_t2cb44_fwd);
    VFFT_IL_T2CB44_PAIR_RADICES(C)
#undef C
#endif
    case 32: return bwd ? VFFT_IL_SYM(radix32_z_t2cb48_bwd)
                        : VFFT_IL_SYM(radix32_z_t2cb48_fwd);
    case 64: return bwd ? VFFT_IL_SYM(radix64_z_t2cb88_bwd)
                        : VFFT_IL_SYM(radix64_z_t2cb88_fwd);
    default: break;
    }
#ifdef VFFT_IL_T2C_CT_PAIR_RADICES
    //! The odd composites 15, 21, 25 and 27: the factored body, as for n1c above.
    switch (R) {
#define C(R) case R: return bwd ? VFFT_IL_SYM(radix##R##_z_t2c_ct_bwd) : VFFT_IL_SYM(radix##R##_z_t2c_ct_fwd);
    VFFT_IL_T2C_CT_PAIR_RADICES(C)
#undef C
    default: break;
    }
#endif
    //! Every other radix from the generated list, as for n1c above.
    switch (R) {
#define C(R) case R: return bwd ? VFFT_IL_SYM(radix##R##_z_t2c_bwd) : VFFT_IL_SYM(radix##R##_z_t2c_fwd);
    VFFT_IL_T2C_PAIR_RADICES(C)
#undef C
    default: return 0;
    }
}

//! The most forms of one column kernel.
#define VFFT_IL2P_COL_MAXFORMS 4
/*!
 * @brief Lists the forms of the column kernels of radix R, by name.
 *
 * At radix 32 and 64 the column kernels exist in more than one blocked form. Which is
 * fastest is measured for each plan and each stage, stored by name on the row of the 2D
 * chain, and found again through the lookups below. Every other radix has one body, named
 * "-".
 *
 * The last forward stage (n1c) has a second choice: the same body with its stores to the
 * plane as two halves of 128 bits (the names that end in h). A column pass on a plane with
 * an odd row pitch, as the spectrum plane of a 2D real plan has, would otherwise split a
 * 256-bit store across a cache line on every other row. The stages with twiddles have one
 * store form: the halves cost them more than they save. The half-store kernels are forward
 * kernels; the backward of such a form is the kernel with whole stores.
 *
 * @param R      the radix
 * @param half   1 to list the half-store forms too
 * @param names  receives the names; names[0] is the form that serves when none is named.
 *               Room for VFFT_IL2P_COL_MAXFORMS.
 * @return how many names
 */
static inline int vfft_il2p_col_forms(int R, int half, const char **names /* [VFFT_IL2P_COL_MAXFORMS] */)
{
    int n;
    switch (R) {
    case 32: names[0] = "b48"; names[1] = "b84"; n = 2; break;
    case 64: names[0] = "b88"; n = 1; break; //! 4 x 16 is not offered: it never wins
    default: names[0] = "-";   n = 1; break;
    }
#if defined(VFFT_IL_N1CH_FWD_RADICES)
    //! The half-store form of each form that has one; a build without such kernels lists none.
    if (half)
    {
        switch (R) {
        case 32:
#define C(R_) if (R == R_) names[n++] = "b48h";
            VFFT_IL_N1CB48H_FWD_RADICES(C)
#undef C
#define C(R_) if (R == R_) names[n++] = "b84h";
            VFFT_IL_N1CB84H_FWD_RADICES(C)
#undef C
            break;
        case 64:
#define C(R_) if (R == R_) names[n++] = "b88h";
            VFFT_IL_N1CB88H_FWD_RADICES(C)
#undef C
            break;
        default:
        {
            int has = 0;
#define C(R_) if (R == R_) has = 1;
            VFFT_IL_N1CH_FWD_RADICES(C)
#ifdef VFFT_IL_N1C_CTH_FWD_RADICES // the half-store form of the factored body (15, 21, 25, 27)
            VFFT_IL_N1C_CTH_FWD_RADICES(C)
#endif
#undef C
            if (has) names[n++] = "h";
        }
        }
    }
#else
    (void)half;
#endif
    return n;
}
//! Looks up the column kernel without twiddles by the name of its form; 0 when there is none.
static inline vfft_il2p_fn vfft_il2p_n1c_form_fn(int R, const char *form,
                                                 int bwd)
{
    //! A half-store form names a forward kernel: its backward is the kernel with whole stores.
    if (bwd && form && form[0] && form[strlen(form) - 1] == 'h')
    {
        char base[8];
        const size_t l = strlen(form) - 1;
        if (l >= sizeof base) return 0;
        memcpy(base, form, l);
        base[l] = 0;
        return vfft_il2p_n1c_form_fn(R, l ? base : "-", 1);
    }
    if (!form || !strcmp(form, "-")) return vfft_il2p_n1c_fn(R, bwd);
    if (R == 32 && !strcmp(form, "b48"))
        return bwd ? VFFT_IL_SYM(radix32_z_n1cb48_bwd) : VFFT_IL_SYM(radix32_z_n1cb48_fwd);
    if (R == 32 && !strcmp(form, "b84"))
        return bwd ? VFFT_IL_SYM(radix32_z_n1cb84_bwd) : VFFT_IL_SYM(radix32_z_n1cb84_fwd);
    if (R == 64 && !strcmp(form, "b88"))
        return bwd ? VFFT_IL_SYM(radix64_z_n1cb88_bwd) : VFFT_IL_SYM(radix64_z_n1cb88_fwd);
#if defined(VFFT_IL_N1CH_FWD_RADICES)
    /* The forward half-store kernels, each from the list of its kind. A backward lookup was
     * answered above. */
#define C(R_) if (R == R_ && !strcmp(form, "b48h")) return VFFT_IL_SYM(radix##R_##_z_n1cb48h_fwd);
    VFFT_IL_N1CB48H_FWD_RADICES(C)
#undef C
#define C(R_) if (R == R_ && !strcmp(form, "b84h")) return VFFT_IL_SYM(radix##R_##_z_n1cb84h_fwd);
    VFFT_IL_N1CB84H_FWD_RADICES(C)
#undef C
#define C(R_) if (R == R_ && !strcmp(form, "b88h")) return VFFT_IL_SYM(radix##R_##_z_n1cb88h_fwd);
    VFFT_IL_N1CB88H_FWD_RADICES(C)
#undef C
    if (!strcmp(form, "h"))
        switch (R) {
#define C(R_) case R_: return VFFT_IL_SYM(radix##R_##_z_n1ch_fwd);
        VFFT_IL_N1CH_FWD_RADICES(C)
#undef C
#ifdef VFFT_IL_N1C_CTH_FWD_RADICES // the half-store form of the factored body
#define C(R_) case R_: return VFFT_IL_SYM(radix##R_##_z_n1c_cth_fwd);
        VFFT_IL_N1C_CTH_FWD_RADICES(C)
#undef C
#endif
        default: return 0;
        }
#endif
    return 0;
}
//! Looks up the column kernel with twiddles by the name of its form; 0 when there is none.
static inline vfft_il2p_fn vfft_il2p_t2c_form_fn(int R, const char *form,
                                                 int bwd)
{
    if (!form || !strcmp(form, "-")) return vfft_il2p_t2c_fn(R, bwd);
    if (R == 32 && !strcmp(form, "b48"))
        return bwd ? VFFT_IL_SYM(radix32_z_t2cb48_bwd) : VFFT_IL_SYM(radix32_z_t2cb48_fwd);
    if (R == 32 && !strcmp(form, "b84"))
        return bwd ? VFFT_IL_SYM(radix32_z_t2cb84_bwd) : VFFT_IL_SYM(radix32_z_t2cb84_fwd);
    if (R == 64 && !strcmp(form, "b88"))
        return bwd ? VFFT_IL_SYM(radix64_z_t2cb88_bwd) : VFFT_IL_SYM(radix64_z_t2cb88_fwd);
    return 0;
}

//! The most forms of a one-kernel column pass.
#define VFFT_IL2P_COL_MAXLEAF 2
/*!
 * @brief Looks up a kernel that is the whole column pass of a plane of N rows.
 *
 * One kernel without twiddles at radix N transforms the columns in natural order and in
 * place, with no second plane. Radix 128 exists only blocked, in two forms: b816, two passes
 * of 8 x 16, the faster on few columns; and b448, three passes of 4 x 4 x 8, with a third of
 * the stack traffic, the faster on many. These are not radices of a chain: the column plan
 * of a 2D real transform measures them against its chain (il/rank2/il2d_real_plan.h).
 *
 * @param N     the number of rows
 * @param form  the name of the form
 * @return the forward kernel, or 0
 */
static inline vfft_il2p_fn vfft_il2p_col_leaf_fn(int N, const char *form)
{
    if (!form)
        return 0;
#ifdef VFFT_IL_N1CB816_FWD_RADICES
    if (!strcmp(form, "b816"))
        switch (N) {
#define C(R_) case R_: return VFFT_IL_SYM(radix##R_##_z_n1cb816_fwd);
        VFFT_IL_N1CB816_FWD_RADICES(C)
#undef C
        default: return 0;
        }
#endif
#ifdef VFFT_IL_N1CB448_FWD_RADICES
    if (!strcmp(form, "b448"))
        switch (N) {
#define C(R_) case R_: return VFFT_IL_SYM(radix##R_##_z_n1cb448_fwd);
        VFFT_IL_N1CB448_FWD_RADICES(C)
#undef C
        default: return 0;
        }
#endif
    (void)N;
    return 0;
}
//! Lists the forms of the one-kernel column pass that exist for N rows.
static inline int vfft_il2p_col_leaf_forms(int N, const char **names /* [VFFT_IL2P_COL_MAXLEAF] */)
{
    static const char *const all[VFFT_IL2P_COL_MAXLEAF] = { "b816", "b448" };
    int i, n = 0;
    for (i = 0; i < VFFT_IL2P_COL_MAXLEAF; i++)
        if (vfft_il2p_col_leaf_fn(N, all[i]))
            names[n++] = all[i];
    return n;
}
//! The same backward: the inverse column transform of N rows in one kernel, in natural order.
static inline vfft_il2p_fn vfft_il2p_col_leaf_bwd_fn(int N, const char *form)
{
    if (!form)
        return 0;
#ifdef VFFT_IL_N1CB816_BWD_RADICES
    if (!strcmp(form, "b816"))
        switch (N) {
#define C(R_) case R_: return VFFT_IL_SYM(radix##R_##_z_n1cb816_bwd);
        VFFT_IL_N1CB816_BWD_RADICES(C)
#undef C
        default: return 0;
        }
#endif
#ifdef VFFT_IL_N1CB448_BWD_RADICES
    if (!strcmp(form, "b448"))
        switch (N) {
#define C(R_) case R_: return VFFT_IL_SYM(radix##R_##_z_n1cb448_bwd);
        VFFT_IL_N1CB448_BWD_RADICES(C)
#undef C
        default: return 0;
        }
#endif
    (void)N;
    return 0;
}
//! Lists the backward forms that exist for N rows.
static inline int vfft_il2p_col_leaf_bwd_forms(int N, const char **names /* [VFFT_IL2P_COL_MAXLEAF] */)
{
    static const char *const all[VFFT_IL2P_COL_MAXLEAF] = { "b816", "b448" };
    int i, n = 0;
    for (i = 0; i < VFFT_IL2P_COL_MAXLEAF; i++)
        if (vfft_il2p_col_leaf_bwd_fn(N, all[i]))
            names[n++] = all[i];
    return n;
}

/* Every backward transform here has the shape of t2t: the butterflies, then the twiddle, then
 * transposed stores. There is no backward kernel that applies its twiddle first and stores
 * straight: it is slower at every radix up to 32. Where a backward stage needs its output
 * groups a stride apart, that is a store form of t2t (t2tg) and not a kind of its own. */

/*! Looks up t2t: the backward kernel that applies its twiddle after its butterflies and stores
 *  transposed. It is the first stage of the backward pair, which runs the kernel of radix R1
 *  first. Its three properties (the twiddle after, the transposed store, and the strides that
 *  the driver passes) follow from the derivation of the backward transform: change one, and
 *  the result is wrong, not slower. */

static inline vfft_il2p_fn vfft_il2p_t2t_bwd_fn(int R)
{
    switch (R) {
#define C(R) case R: return VFFT_IL_SYM(radix##R##_z_t2t_bwd);
    VFFT_IL_T2T_BWD_RADICES(C)
#undef C
    default: return 0;
    }
}

//! The plan of a pair.
typedef struct {
    int N, R1, R2;
    vfft_real *mid;              //!< the work buffer between the passes: N complex elements
    vfft_real *tw, *twb;         //!< the twiddle streams of the second pass: forward, and conjugated for backward
    vfft_il2p_fn leaf_f, leaf_b; //!< the kernels of the first pass, radix R2 (n1t)
    vfft_il2p_fn mid_f,  mid_b;  //!< the kernels of the second pass, radix R1 (t2)
    vfft_il2p_fn n1_b;           //!< the plain backward kernel of radix R1: stage 2 of the unfused backward pair
    /*! The backward pair: t2t at radix R1, then the plain backward kernel at radix R2. Not at
     *  R1: using n1_b there gives a wrong result. */
    vfft_il2p_fn t2t_b;          //!< stage 1: radix R1
    vfft_il2p_fn n1_b_r2;        //!< stage 2: radix R2
} vfft_il2p_plan_t;

//! Destroys the plan of a pair.
static inline void vfft_il2p_destroy(vfft_il2p_plan_t *p)
{
    if (!p) return;
    vfft_apart_free(p->mid);
    vfft_aligned_free(p->tw);
    vfft_aligned_free(p->twb);
    free(p);
}

/* The tangent kernels (form 3). They compute the same transforms with other arithmetic inside:
 * a rotation is written as cos(t) (1 - i tan(t)), the multiplication by the tangent is done
 * first, and the cosine is folded into the fused multiply-add of the butterfly that uses the
 * value. That moves additions from the ports that add to the ports that multiply and add. At
 * radix 32 the kernel with twiddles is radix32_z_t2bw32, and the one without is
 * radix32_z_n1tbw32, which stores in 128-bit halves. */
VFFT_IL_DECL(VFFT_IL_SYM(radix8_z_t2tan_fwd))
VFFT_IL_DECL(VFFT_IL_SYM(radix8_z_n1ttan_fwd))
VFFT_IL_DECL(VFFT_IL_SYM(radix16_z_t2tan_fwd))
VFFT_IL_DECL(VFFT_IL_SYM(radix16_z_n1ttan_fwd))
/* The backward tangent kernels. The one with twiddles has transposed stores, as the backward
 * pair needs. They are form 3 of the backward lookups below; the race of the backward forms
 * offers them, and the measurement decides. */
VFFT_IL_DECL(VFFT_IL_SYM(radix8_z_t2ttan_bwd))
VFFT_IL_DECL(VFFT_IL_SYM(radix8_z_n1tan_bwd))
VFFT_IL_DECL(VFFT_IL_SYM(radix16_z_t2ttan_bwd))
VFFT_IL_DECL(VFFT_IL_SYM(radix16_z_n1tan_bwd))
/* The backward kernel without twiddles of radix 32 with tangent arithmetic, on the blocked
 * split 2 x 16; and the two forward tangent kernels of radix 32. */
VFFT_IL_DECL(VFFT_IL_SYM(radix32_z_n1btan216_bwd))
VFFT_IL_DECL(VFFT_IL_SYM(radix32_z_t2bw32_fwd))
VFFT_IL_DECL(VFFT_IL_SYM(radix32_z_n1tbw32_fwd))

/* The forms of a kernel, by number. The lookups below only find a kernel by radix and form.
 * They choose nothing, read no environment and time nothing: which form a plan uses is
 * stored in its row (il_kv) and applied after the create, and the measurement behind it is
 * the planner's.
 *
 *   0   the plain kernel: the lookup returns 0, and the caller keeps what it has
 *   1   blocked 2 x 16 (radix 64: 4 x 16)
 *   2   blocked 4 x 8 (radix 64: 8 x 8)
 *   3   tangent arithmetic
 *   4   tangent arithmetic with the other store form
 *   5   an odd composite radix factored into two passes (the kernels tagged _ct)
 *
 * A radix and form without a kernel returns 0. The parameter count_ok is not read: every
 * blocked kernel has a remainder pass for an odd count. It stays for a form without one. */

/* The kernels of form 4: the tangent arithmetic of form 3 with another store form. Which
 * store form is faster depends on the plan, so both are candidates. */
VFFT_IL_DECL(VFFT_IL_SYM(radix32_z_n1tbw32t256_fwd))
VFFT_IL_DECL(VFFT_IL_SYM(radix16_z_t2tanm128_fwd))
VFFT_IL_DECL(VFFT_IL_SYM(radix32_z_t2bw32m128_fwd))

//! Looks up a form of the forward kernel with twiddles of radix R1; 0 when there is none.
static inline vfft_il2p_fn vfft_il2p_mid_v_fn(int R1, int variant, int count_ok)
{
    (void)count_ok;                                             //! not read: see the note on the forms above
    if (!variant) return 0;
#ifndef VFFT_FLOAT                                              // the float library has no tangent kernels
    if (variant == 3) {                                         //! tangent arithmetic
        if (R1 == 8)  return VFFT_IL_SYM(radix8_z_t2tan_fwd);   //! a plain kernel: it serves an odd count
        if (R1 == 16) return VFFT_IL_SYM(radix16_z_t2tan_fwd);  //! a plain kernel too
        if (R1 == 32) return VFFT_IL_SYM(radix32_z_t2bw32_fwd); //! blocked
        return 0;
    }
    /* Tangent arithmetic with stores in 128-bit halves. It seldom wins, and stays a candidate:
     * another machine may prefer it. */
    if (variant == 4) {
        if (R1 == 16) return VFFT_IL_SYM(radix16_z_t2tanm128_fwd); //! a plain kernel
        if (R1 == 32) return VFFT_IL_SYM(radix32_z_t2bw32m128_fwd);
        return 0;
    }
#endif
    if (variant == 5)
    {
        /* An odd composite radix factored into two passes (9 as 3 x 3, 15 as 3 x 5, 21 as
         * 3 x 7, 25 as 5 x 5, 27 as 3 x 9), where the plain kernel computes the transform
         * directly. Only odd composites have such a kernel. It is a form and not the default,
         * because it does not win at every radix: it loses at 9. */
        switch (R1)
        {
#define C(R) case R: return VFFT_IL_SYM(radix##R##_z_t2_ct_fwd);
            VFFT_IL_T2_CT_FWD_RADICES(C)
#undef C
        default: return 0;
        }
    }
    if (R1 == 16 && variant == 1) return VFFT_IL_SYM(radix16_z_t2b_fwd);
    if (R1 == 32 && variant == 1) return VFFT_IL_SYM(radix32_z_t2b_fwd);
    if (R1 == 32 && variant == 2) return VFFT_IL_SYM(radix32_z_t2b48_fwd);
    /* Radix 64: form 1 is 4 x 16 and form 2 is 8 x 8, the same numbers as on the backward
     * side, so that a form code means one thing in both directions. */
    if (R1 == 64 && variant == 1) return VFFT_IL_SYM(radix64_z_t2b416_fwd);
    if (R1 == 64 && variant == 2) return VFFT_IL_SYM(radix64_z_t2b88_fwd);
    return 0;
}

/* The blocked kernel without twiddles of radix 16, split 4 x 4: the fastest of its three
 * splits. The same factorization the other way round, 8 x 2, is slower than the plain
 * kernel, which is why a split is measured and not derived. It is a candidate and not the
 * default: radix 16 fits the registers, so the plain kernel stays unless the blocked one
 * wins. It also gives radix 16 a blocked form in both places of a pair. */
VFFT_IL_DECL(VFFT_IL_SYM(radix16_z_n1tb44_fwd))

//! Looks up a form of the forward kernel without twiddles of radix R2; 0 when there is none.
static inline vfft_il2p_fn vfft_il2p_leaf_v_fn(int R2, int variant, int count_ok)
{
    (void)count_ok;                                              //! not read: see the note on the forms above
    if (!variant) return 0;
#ifndef VFFT_FLOAT                                               // the float library has no tangent kernels
    if (variant == 3) {                                          //! tangent arithmetic
        if (R2 == 8)  return VFFT_IL_SYM(radix8_z_n1ttan_fwd);   //! a plain kernel: it serves an odd count
        if (R2 == 16) return VFFT_IL_SYM(radix16_z_n1ttan_fwd);  //! a plain kernel too
        if (R2 == 32) return VFFT_IL_SYM(radix32_z_n1tbw32_fwd); //! blocked, with stores in 128-bit halves
        return 0;
    }
    if (variant == 4) {                                          //! tangent arithmetic with 256-bit stores
        if (R2 == 32) return VFFT_IL_SYM(radix32_z_n1tbw32t256_fwd);
        return 0;
    }
#endif
    if (variant == 5)
    {
        //! An odd composite radix factored into two passes: see vfft_il2p_mid_v_fn.
        switch (R2)
        {
#define C(R) case R: return VFFT_IL_SYM(radix##R##_z_n1t_ct_fwd);
            VFFT_IL_N1T_CT_FWD_RADICES(C)
#undef C
        default: return 0;
        }
    }
    if (R2 == 32 && variant == 1) return VFFT_IL_SYM(radix32_z_n1tb_fwd);
    if (R2 == 32 && variant == 2) return VFFT_IL_SYM(radix32_z_n1tb48_fwd);
    /* Radix 64: the same numbers as for the kernel with twiddles. Which split is the faster
     * here depends on the count, so both stay candidates. */
    if (R2 == 64 && variant == 1) return VFFT_IL_SYM(radix64_z_n1tb416_fwd);
    if (R2 == 64 && variant == 2) return VFFT_IL_SYM(radix64_z_n1tb88_fwd);
    if (R2 == 16 && variant == 1) return VFFT_IL_SYM(radix16_z_n1tb44_fwd); //! 4 x 4
    return 0;
}

/*! The form code of a pair in a row: the form of the kernel with twiddles in the low four
 *  bits, the form of the kernel without in the next four. The value 0xF asks for the plain
 *  kernel where a blocked one is installed by default, so that a machine on which the blocked
 *  kernels are slower can say so in its row. */
#define VFFT_IL_KV_MID(kv)   ((kv) & 0xf)
#define VFFT_IL_KV_LEAF(kv)  (((kv) >> 4) & 0xf)
#define VFFT_IL_KV_PACK(m,l) (((m) & 0xf) | (((l) & 0xf) << 4))
#define VFFT_IL_KV_MONO      0xf

/*! Looks up a form of the backward kernel with twiddles (t2t) of radix R; 0 when there is
 *  none. The numbers are those of the forward side: 1 is 2 x 16 (radix 64: 4 x 16), 2 is
 *  4 x 8 (radix 64: 8 x 8). The backward transform needs the same choice of blocked kernels
 *  as the forward one: without it, the backward of a pair of radix 32 runs much slower than
 *  its forward. */
static inline vfft_il2p_fn vfft_il2p_t2t_bwd_v_fn(int R, int variant, int count_ok)
{
    (void)count_ok; //! not read: see the note on the forms above
    if (!variant) return 0;
    /* Form 3, tangent arithmetic, at radix 8 and 16. These kernels have transposed stores, as
     * the first stage of the backward pair needs: a tangent kernel with straight stores would
     * build and compute a wrong result. Radix 32 has none. */
#ifndef VFFT_FLOAT // the float library has no tangent kernels
    if (R == 8  && variant == 3) return VFFT_IL_SYM(radix8_z_t2ttan_bwd);
    if (R == 16 && variant == 3) return VFFT_IL_SYM(radix16_z_t2ttan_bwd);
#endif
    if (R == 32 && variant == 1) return VFFT_IL_SYM(radix32_z_t2bt216_bwd);
    if (R == 32 && variant == 2) return VFFT_IL_SYM(radix32_z_t2bt48_bwd);
    if (R == 64 && variant == 1) return VFFT_IL_SYM(radix64_z_t2bt416_bwd);
    if (R == 64 && variant == 2) return VFFT_IL_SYM(radix64_z_t2bt88_bwd);
    /* Form 5: an odd composite radix factored into two passes (15, 21, 25, 27). The extra pass
     * is paid for by needing fewer values at once, so it gains where the direct kernel
     * overflows the registers. The generated list says which radices have it; 9 has none,
     * because the direct kernel fits the registers there and the factored one is slower. */
    if (variant == 5)
    {
        switch (R) {
#define C(RR) case RR: return VFFT_IL_SYM(radix##RR##_z_t2t_ct_bwd);
            VFFT_IL_T2T_CT_BWD_RADICES(C)
#undef C
        default: break;
        }
        return 0;
    }
    return 0;
}

//! Looks up a form of the backward kernel without twiddles of radix R; 0 when there is none.
static inline vfft_il2p_fn vfft_il2p_n1_bwd_v_fn(int R, int variant, int count_ok)
{
    (void)count_ok; //! not read: see the note on the forms above
    if (!variant) return 0;
    // Form 3, tangent arithmetic; at radix 32 on the blocked split 2 x 16.
#ifndef VFFT_FLOAT  // the float library has no tangent kernels
    if (R == 8  && variant == 3) return VFFT_IL_SYM(radix8_z_n1tan_bwd);
    if (R == 16 && variant == 3) return VFFT_IL_SYM(radix16_z_n1tan_bwd);
    if (R == 32 && variant == 3) return VFFT_IL_SYM(radix32_z_n1btan216_bwd);
#endif
    if (R == 32 && variant == 1) return VFFT_IL_SYM(radix32_z_n1b216_bwd);
    if (R == 32 && variant == 2) return VFFT_IL_SYM(radix32_z_n1b48_bwd);
    if (R == 64 && variant == 1) return VFFT_IL_SYM(radix64_z_n1b416_bwd);
    if (R == 64 && variant == 2) return VFFT_IL_SYM(radix64_z_n1b88_bwd);
    //! Form 5: an odd composite radix factored into two passes, as in vfft_il2p_t2t_bwd_v_fn.
    if (variant == 5)
    {
        switch (R) {
#define C(RR) case RR: return VFFT_IL_SYM(radix##RR##_z_n1_ct_bwd);
            VFFT_IL_N1_CT_BWD_RADICES(C)
#undef C
        default: break;
        }
        return 0;
    }
    return 0;
}

/*! Installs the blocked backward kernels at radix 32 and above. The plain kernels of those
 *  radices need more values than there are registers, so the blocked ones are the default
 *  there, and not a choice to measure. Radix 16 is left out: it fits the registers. The
 *  environment variable VFFT_NO_ILBLK switches this off, in both directions. A row with
 *  backward forms overrides it. */
static inline void vfft_il2p_apply_blocked_default_bwd(vfft_il2p_plan_t *p)
{
    if (!p || vfft_dev_switch("VFFT_NO_ILBLK")) return;
    if (p->R1 >= 32) {
        vfft_il2p_fn t = vfft_il2p_t2t_bwd_v_fn(p->R1, 2, 1); //! 4 x 8
        if (!t) t = vfft_il2p_t2t_bwd_v_fn(p->R1, 1, 1);      //! 2 x 16
        if (t) p->t2t_b = t;
    }
    if (p->R2 >= 32) {
        vfft_il2p_fn n = vfft_il2p_n1_bwd_v_fn(p->R2, 2, 1);  //! 4 x 8
        if (!n) n = vfft_il2p_n1_bwd_v_fn(p->R2, 1, 1);       //! 2 x 16
        if (n) p->n1_b_r2 = n;
    }
}

/*! Installs the blocked forward kernels at radix 32 and above: 4 x 8 where it exists, else
 *  2 x 16. Of the two, 4 x 8 holds fewer values at once, and is the faster in the second
 *  pass. Radix 16 is not under the rule: it fits the registers, and whether a blocked form
 *  wins there is for the measurement. VFFT_NO_ILBLK switches the rule off; it tests nothing
 *  and times nothing. The forms of a row (il_kv) override it, after the create. */
static inline void vfft_il2p_apply_blocked_default(vfft_il2p_plan_t *p)
{
    if (!p || vfft_dev_switch("VFFT_NO_ILBLK")) return;
    if (p->R1 >= 32) {
        vfft_il2p_fn m = vfft_il2p_mid_v_fn(p->R1, 2, 1);  //! 4 x 8
        if (!m) m = vfft_il2p_mid_v_fn(p->R1, 1, 1);       //! 2 x 16
        if (m) p->mid_f = m;
    }
    if (p->R2 >= 32) {
        vfft_il2p_fn l = vfft_il2p_leaf_v_fn(p->R2, 2, 1); //! 4 x 8
        if (!l) l = vfft_il2p_leaf_v_fn(p->R2, 1, 1);      //! 2 x 16
        if (l) p->leaf_f = l;
    }
}

/*!
 * @brief Puts the forward kernel forms of a form code on a built pair.
 *
 * This is the one place that says what a form code means. The create that replays a row and
 * the planner that measures a candidate both call it, so that a candidate is measured with
 * exactly the kernels that its row will later install.
 *
 * The return value keeps a row honest. If a form without a kernel were ignored, a candidate
 * labelled with that form would be measured with the installed kernel, and the race could
 * record the form for a kernel that never ran. So the planner refuses a candidate for which
 * this returns -1.
 *
 * @param p   the pair
 * @param kv  the form code: 0 leaves the pair as the create built it. In each half, 0 leaves
 *            that kernel, VFFT_IL_KV_MONO puts the plain kernel back, and any other value is
 *            the number of a form.
 * @return 0 when every form that was asked for has a kernel; -1 when one has none. The plan
 *         can still run: that kernel stays as it was.
 */
static inline int vfft_il2p_apply_kv_forms(vfft_il2p_plan_t *p, int kv)
{
    if (!p) return -1;
    if (!kv) return 0; //! 0: leave the pair as it is
    const int mv = VFFT_IL_KV_MID(kv), lv = VFFT_IL_KV_LEAF(kv);
    int ok = 0;
    if (mv == VFFT_IL_KV_MONO)
    {
        vfft_il2p_fn m = vfft_il2p_mid_fn(p->R1, 0);
        if (m) p->mid_f = m; else ok = -1;
    }
    else if (mv)
    {
        vfft_il2p_fn m = vfft_il2p_mid_v_fn(p->R1, mv, (p->R2 & 1) == 0);
        if (m) p->mid_f = m; else ok = -1;
    }
    if (lv == VFFT_IL_KV_MONO)
    {
        vfft_il2p_fn l = vfft_il2p_leaf_fn(p->R2, 0);
        if (l) p->leaf_f = l; else ok = -1;
    }
    else if (lv)
    {
        vfft_il2p_fn l = vfft_il2p_leaf_v_fn(p->R2, lv, (p->R1 & 1) == 0);
        if (l) p->leaf_f = l; else ok = -1;
    }
    return ok;
}
/*!
 * @brief Puts the backward kernel forms of a form code on a built pair.
 *
 * The code has the same two halves as the forward one, because the backward transform runs
 * the same two radices: the low half is stage 1, t2t at radix R1, which runs with count R2;
 * the high half is stage 2, the kernel without twiddles at radix R2, which runs with count
 * R1. The code comes from the row of the backward direction, not from more bits of il_kv:
 * the two directions choose independently. As on the forward side, a form without a kernel
 * returns -1, and the planner refuses the candidate: backward forms are fewer, and ignoring
 * a missing one would let two different codes build the same plan.
 *
 * @param p    the pair
 * @param bkv  the backward form code; 0 leaves the pair as it is
 * @return 0 when every form that was asked for has a kernel; -1 when one has none
 */
static inline int vfft_il2p_apply_kv_forms_bwd(vfft_il2p_plan_t *p, int bkv)
{
    if (!p) return -1;
    if (!bkv) return 0; //! 0: leave the pair as it is
    const int s1 = VFFT_IL_KV_MID(bkv), s2 = VFFT_IL_KV_LEAF(bkv);
    int ok = 0;
    if (s1 == VFFT_IL_KV_MONO)
    {
        vfft_il2p_fn t = vfft_il2p_t2t_bwd_fn(p->R1);
        if (t) p->t2t_b = t; else ok = -1;
    }
    else if (s1)
    {
        vfft_il2p_fn t = vfft_il2p_t2t_bwd_v_fn(p->R1, s1, (p->R2 & 1) == 0);
        if (t) p->t2t_b = t; else ok = -1;
    }
    if (s2 == VFFT_IL_KV_MONO)
    {
        vfft_il2p_fn n = vfft_il2p_n1_bwd_fn(p->R2);
        if (n) p->n1_b_r2 = n; else ok = -1;
    }
    else if (s2)
    {
        vfft_il2p_fn n = vfft_il2p_n1_bwd_v_fn(p->R2, s2, (p->R1 & 1) == 0);
        if (n) p->n1_b_r2 = n; else ok = -1;
    }
    return ok;
}


/*!
 * @brief Lists the forms in which the kernel with twiddles of radix R1 is measured.
 *
 * The pair and the three-stage chain list their candidates from these two functions, so both
 * offer the same forms in the same sequence.
 * @verbatim
 *   radix 32   2 (4 x 8, installed), 1 (2 x 16), 3 (tangent), 4 (tangent, half stores)
 *   radix 64   2 (8 x 8, installed), 1 (4 x 16)
 *   radix 16   0 (plain, installed), 3 (tangent), 4 (tangent, half stores), 1 (blocked)
 *   radix 8    0, 3
 *   others     0, and 5 where an odd composite has a factored kernel
 * @endverbatim
 * From radix 32 the plain kernel is not listed: it does not fit the registers.
 *
 * @param R1   the radix
 * @param msv  receives the forms; at most 4
 * @param dm   receives the form that the create installs
 * @return how many forms
 */
static inline int vfft_il2p_mid_arm_pool(int R1, int *msv, int *dm)
{
    int nm = 0;
    if (R1 == 32)
    { *dm = 2; msv[nm++] = 2; msv[nm++] = 1; msv[nm++] = 3; msv[nm++] = 4; }
    else if (R1 == 64)
    { *dm = 2; msv[nm++] = 2; msv[nm++] = 1; }
    else if (R1 == 16)
    { *dm = 0; msv[nm++] = 0; msv[nm++] = 3; msv[nm++] = 4; msv[nm++] = 1; }
    else if (R1 == 8)
    { *dm = 0; msv[nm++] = 0; msv[nm++] = 3; }
    else
    {   *dm = 0; msv[nm++] = 0;
        if ((R1 & 1) && vfft_il2p_mid_v_fn(R1, 5, 1))
            msv[nm++] = 5;
    }
#ifdef VFFT_FLOAT
    //! The float library: only the forms that have a kernel.
    {
        int i, k = 0;
        for (i = 0; i < nm; i++)
            if (msv[i] == 0 || vfft_il2p_mid_v_fn(R1, msv[i], 1))
                msv[k++] = msv[i];
        nm = k;
        if (*dm && !vfft_il2p_mid_v_fn(R1, *dm, 1))
            *dm = 0;
    }
#endif
    return nm;
}
/*! The same for the kernel without twiddles of radix R2: radix 32 {2, 1, 3, 4}; radix 64
 *  {2, 1}, which must be measured, because the faster split changes with the count; radix 16
 *  {0, 1 (4 x 4), 3}; radix 8 {0, 3}; others 0, and 5 where it exists. */
static inline int vfft_il2p_leaf_arm_pool(int R2, int *lsv, int *dl)
{
    int nl = 0;
    if (R2 == 32)
    { *dl = 2; lsv[nl++] = 2; lsv[nl++] = 1; lsv[nl++] = 3; lsv[nl++] = 4; }
    else if (R2 == 64)
    { *dl = 2; lsv[nl++] = 2; lsv[nl++] = 1; }
    else if (R2 == 16)
    { *dl = 0; lsv[nl++] = 0; lsv[nl++] = 1; lsv[nl++] = 3; }
    else if (R2 == 8)
    { *dl = 0; lsv[nl++] = 0; lsv[nl++] = 3; }
    else
    {   *dl = 0; lsv[nl++] = 0;
        if ((R2 & 1) && vfft_il2p_leaf_v_fn(R2, 5, 1))
            lsv[nl++] = 5;
    }
#ifdef VFFT_FLOAT
    //! The float library: only the forms that have a kernel.
    {
        int i, k = 0;
        for (i = 0; i < nl; i++)
            if (lsv[i] == 0 || vfft_il2p_leaf_v_fn(R2, lsv[i], 1))
                lsv[k++] = lsv[i];
        nl = k;
        if (*dl && !vfft_il2p_leaf_v_fn(R2, *dl, 1))
            *dl = 0;
    }
#endif
    return nl;
}

/*!
 * @brief Creates the plan of a pair, N = R1 x R2.
 *
 * It returns NULL when a kernel of the pair is missing, so that no caller holds a plan that
 * cannot run. The counts need not be even: every plain kernel has a remainder pass for an
 * odd count, so a pair of odd radices (45 = 9 x 5) is a plan. The create must succeed for
 * every pair that a search can find through the kernel lookups: whether the kernels exist is
 * its only test, and it is the same test that the searches make.
 *
 * @param N   the length
 * @param R1  the radix of the second pass
 * @param R2  the radix of the first pass
 * @return the plan, or NULL
 */
static inline vfft_il2p_plan_t *vfft_il2p_create(int N, int R1, int R2)
{
    if (N <= 0 || R1 < 3 || R2 < 3 || (long)R1 * (long)R2 != (long)N) return 0;
    vfft_il2p_fn lf = vfft_il2p_leaf_fn(R2, 0), lb = vfft_il2p_leaf_fn(R2, 1);
    vfft_il2p_fn mf = vfft_il2p_mid_fn(R1, 0),  mb = vfft_il2p_mid_fn(R1, 1);
    if (!lf || !lb || !mf || !mb) return 0;
    //! The plain backward kernel of radix R1 may be missing: only the unfused form needs it.
    vfft_il2p_fn nb = vfft_il2p_n1_bwd_fn(R1);
    vfft_il2p_fn tt = vfft_il2p_t2t_bwd_fn(R1);
    vfft_il2p_fn nb2 = vfft_il2p_n1_bwd_fn(R2); //! stage 2 of the backward pair is of radix R2

    vfft_il2p_plan_t *p = (vfft_il2p_plan_t *)vfft_plain_calloc(1, sizeof(*p));
    if (!p) return 0;
    p->N = N; p->R1 = R1; p->R2 = R2;
    p->leaf_f = lf; p->leaf_b = lb; p->mid_f = mf; p->mid_b = mb;
    p->n1_b = nb;
    p->t2t_b = tt;
    p->n1_b_r2 = nb2;

    /* The table has a record for every pair of columns, rounded up: with an odd R2, the last
     * column reads the first half of one more record. The second half of that record, for a
     * column that does not exist, holds valid values that are never read. */
#if VFFT_IL_VW >= 8
    size_t ntw = vfft_vtw512_pair2p_doubles(R1, R2);
#else
    size_t npair = ((size_t)R2 + 1u) / 2u;
    size_t ntw = npair * (size_t)(R1 - 1) * 8u;
#endif
    /* The work buffer is written whole and read back by every transform, and a threaded 2D plan
     * runs one copy of this plan on each worker. So it is allocated apart from the buffers of
     * the other copies (vfft_apart_alloc, common/support/zalloc.h). */
    p->mid = (vfft_real *)vfft_apart_alloc((size_t)N * 2u * sizeof(vfft_real));
    p->tw  = (vfft_real *)vfft_aligned_alloc(ntw * sizeof(vfft_real));
    p->twb = (vfft_real *)vfft_aligned_alloc(ntw * sizeof(vfft_real));
    if (!p->mid || !p->tw || !p->twb) { vfft_il2p_destroy(p); return 0; }

#if VFFT_IL_VW >= 8
    vfft_vtw512_pair2p_fill(p->tw, R1, R2, N, 0);
    vfft_vtw512_pair2p_fill(p->twb, R1, R2, N, 1); //! backward: the conjugated table
#else
    for (size_t pp = 0; pp < npair; pp++)
        for (int l = 1; l < R1; l++) {
            size_t off = (pp * (size_t)(R1 - 1) + (size_t)(l - 1)) * 8u;
            vfft_real *rf = p->tw + off, *rb = p->twb + off;
            for (int j = 0; j < 2; j++) {
                double c, s; //! the angle is -2 pi l k / N with k = 2 pp + j, so its sine is -s
                vfft_cs2pi_exact((long long)l * (long long)(2u * pp + (size_t)j), (long long)N, &c, &s);
                s = -s;
                rf[2 * j] = c;      rf[2 * j + 1] = c;
                rf[4 + 2 * j] = -s; rf[4 + 2 * j + 1] = s;
                //! Backward: the table is conjugated, and the kernel is the same.
                rb[2 * j] = c;      rb[2 * j + 1] = c;
                rb[4 + 2 * j] = s;  rb[4 + 2 * j + 1] = -s;
            }
        }
#endif
    vfft_il2p_apply_blocked_default(p);
    vfft_il2p_apply_blocked_default_bwd(p);
    return p;
}

/*! Tells whether two buffers of N complex elements do not overlap at all. The pair runs
 *  without its work buffer only then: its first pass reads the input while it writes the
 *  output, transposed. "Not equal" would not do: two buffers that overlap in part are not
 *  equal, and the first pass would corrupt them. A partial overlap takes the path through the
 *  work buffer, which is always right. */
static inline int vfft_il2p_planes_disjoint(const vfft_real *zin, const vfft_real *zout,
                                            size_t N)
{
    return (zout + 2u * N <= zin) || (zin + 2u * N <= zout);
}

/*!
 * @brief Runs a pair forward.
 *
 * Only the first pass moves data to other positions: it reads element (leg j, column k) and
 * stores it transposed, so its output must not be its input. The second pass reads and
 * writes the same positions, and can run in place on what the first pass wrote. So when the
 * caller's two buffers do not overlap, the first pass writes straight into the output and
 * the second pass finishes there. The work buffer is then not touched, and the data in use
 * is the input and the output, where it would be the input, the work buffer and the output.
 * Only an in-place call needs the work buffer.
 *
 * @param p     the pair
 * @param zin   the input, N complex elements
 * @param zout  the output; it may be zin
 */
static inline void vfft_il2p_execute_fwd(const vfft_il2p_plan_t *p,
                                         const vfft_real *zin, vfft_real *zout)
{
    const size_t R1 = (size_t)p->R1, R2 = (size_t)p->R2;
    if (vfft_il2p_planes_disjoint(zin, zout, R1 * R2))
    {
        p->leaf_f(zin,  0, zout, 0, 0,     0, R1, 0, R2, 0, R1);
        p->mid_f (zout, 0, zout, 0, p->tw, 0, R2, 0, R2, 0, R2);
        return;
    }
    p->leaf_f(zin, 0, p->mid, 0, 0, 0, R1, 0, R2, 0, R1);
    p->mid_f(p->mid, 0, zout, 0, p->tw, 0, R2, 0, R2, 0, R2);
}

/*!
 * @brief Runs a pair backward in the unfused form: the reference, and the form for a build
 *        without the backward kernels with twiddles.
 *
 * Three steps: the backward first-pass kernel of radix R2, called exactly as the forward
 * one; then a multiplication of every element by its conjugated twiddle, before the second
 * stage; then the plain backward kernel of radix R1, with Ls = OLs = count = R2. The
 * transpose stays where the forward transform put it.
 *
 * The twiddle must be applied before the second stage, not after it: the composition that
 * applies it after has the same stages, radices, strides and table, and is wrong. To check
 * a change here, use a pair with R1 different from R2 (128 = 8 x 16, 512 = 16 x 32): with
 * equal radices the two compositions coincide, and a test cannot tell them apart.
 *
 * @param p     the pair
 * @param zin   the input
 * @param zout  the output
 * @return 0, or -1 when this build has no plain backward kernel of radix R1
 */
static inline int vfft_il2p_execute_bwd_fdiag(const vfft_il2p_plan_t *p,
                                              const vfft_real *zin, vfft_real *zout)
{
    const size_t R1 = (size_t)p->R1, R2 = (size_t)p->R2;
    if (!p->n1_b) return -1;

    //! Stage 1: the backward first-pass kernel, called as the forward one.
    p->leaf_b(zin, 0, p->mid, 0, 0, 0, R1, 0, R2, 0, R1);

    /* The twiddles, read from the records that the second pass of the forward pair reads: for
     * each group of VFFT_IL_TWPER columns and each leg l from 1 to R1 - 1, one record of
     * VFFT_IL_TWREC values, the cosines first and then the sines. From the backward table the
     * factor is c - i s, which is e^(+2 pi i l col / N). Leg 0 has the factor 1. */
    for (size_t l = 1; l < R1; l++)
        for (size_t col = 0; col < R2; col++) {
            const vfft_real *rb =
                p->twb + ((col / VFFT_IL_TWPER) * (R1 - 1) + (l - 1)) * VFFT_IL_TWREC;
            const size_t j = col % VFFT_IL_TWPER;
            const double c = rb[2 * j], s = rb[VFFT_IL_VW + 2 * j];
            vfft_real *z = p->mid + 2 * (l * R2 + col);
            const double xr = z[0], xi = z[1];
            z[0] = c * xr + s * xi;
            z[1] = c * xi - s * xr;
        }

    //! Stage 2: the plain backward kernel; the twiddle is applied already.
    p->n1_b(p->mid, 0, zout, 0, 0, 0, R2, 0, R2, 0, R2);
    return 0;
}

/*!
 * @brief Runs a pair backward: the kernel of radix R1 first, then that of radix R2.
 *
 * It follows from writing the inverse transform as
 * @verbatim
 *   x[a R1 + b] = SUM_k  e^(+2 pi i a k / R2)  e^(+2 pi i b k / N)  S(b, k)
 *   S(b, k)     = SUM_j  X[j R2 + k]  e^(+2 pi i b j / R1)
 * @endverbatim
 * Stage 1 computes S, an inverse transform of radix R1. The middle factor is the twiddle.
 * Stage 2 is the inverse transform of radix R2 over k.
 *
 * Three things follow from the formula and are not choices; changing any one of them gives a
 * wrong result. The twiddle is applied after the butterflies of stage 1, because its factor
 * depends on b, the output leg of that stage. The stores of stage 1 are transposed. The
 * strides and counts are exactly those below. Note that stage 2 is the kernel without
 * twiddles at radix R2, and not at R1.
 *
 * The table is the conjugated table of the plan, read as the unfused form reads it, and
 * exactly as much of it as the create allocates.
 *
 * @param p     the pair
 * @param zin   the input
 * @param zout  the output; it may be zin
 * @return 0, or -1 when this build lacks one of the two kernels
 */
static inline int vfft_il2p_execute_bwd_t2t(const vfft_il2p_plan_t *p,
                                            const vfft_real *zin, vfft_real *zout)
{
    const size_t R1 = (size_t)p->R1, R2 = (size_t)p->R2;
    if (!p->t2t_b || !p->n1_b_r2) return -1;
    /* As in the forward pair: the first stage stores transposed and needs an output that is
     * not its input; the second stage runs in place. */
    if (vfft_il2p_planes_disjoint(zin, zout, R1 * R2))
    {
        p->t2t_b  (zin,  0, zout, 0, p->twb, 0, R2, 0, R1, 0, R2);
        p->n1_b_r2(zout, 0, zout, 0, 0,      0, R1, 0, R1, 0, R1);
        return 0;
    }
    p->t2t_b(zin, 0, p->mid, 0, p->twb, 0, R2, 0, R1, 0, R2);
    p->n1_b_r2(p->mid, 0, zout, 0, 0, 0, R1, 0, R1, 0, R1);
    return 0;
}

/*! Runs a pair backward: the form with t2t, and the unfused form only where this build lacks
 *  the kernels of the first. The unfused form is there for correctness, not for speed. */
static inline int vfft_il2p_execute_bwd(const vfft_il2p_plan_t *p,
                                        const vfft_real *zin, vfft_real *zout)
{
    if (vfft_il2p_execute_bwd_t2t(p, zin, zout) == 0) return 0;
    return vfft_il2p_execute_bwd_fdiag(p, zin, zout);
}
/*! Tells whether vfft_il2p_execute_bwd can run on this plan: one of its two forms has its
 *  kernels. It then never returns -1. */
static inline int vfft_il2p_bwd_resolves(const vfft_il2p_plan_t *p)
{
    return (p->t2t_b && p->n1_b_r2) || p->n1_b;
}

/*!
 * @brief The plan of a three-stage chain: N = R2 x A x B, interleaved from end to end.
 *
 * Why three stages. A pair needs N = R1 x R2 with a kernel for both radices. The chain cuts
 * R1 into A x B over two stages with twiddles, so a length whose factors do not fit two
 * kernels still has a plan of this kind. The columns that the vectors run over are those of
 * the first stage: the count is R2 in both stages with twiddles and R1 in the first stage.
 * Odd counts are legal.
 * @verbatim
 *   Forward
 *     1   n1t(R2), one call      zin (Ls = R1) to mid1 (OLs = R2), count R1
 *     2   t2(B), A calls c       mid1 + 2 c R2 (Ls = A R2) to mid2 + 2 c R2 (OLs = A R2),
 *                                count R2; one table, for a block of R2 columns
 *     3   t2(A), B calls b       mid2 + 2 b A R2 (Ls = R2) to zout + 2 b R2 (OLs = B R2),
 *                                count R2; the part for block b of one large table
 *   Backward
 *     1   t2 (A), B calls b      zin + 2 b R2 (Ls = B R2) to mid2 + 2 b A R2 (OLs = R2),
 *                                count R2; the large table, conjugated
 *     2   t2tg (B), A calls c    mid2 + 2 c R2 (Ls = A R2) to mid1 + 2 c (OLs = R1,
 *                                OGs = A), count R2; the table of a block, conjugated
 *     3   n1 (R2), one call      mid1 (Ls = R1) to zout (OLs = R1), count R1; natural
 *                                order, not normalized
 * @endverbatim
 * The twiddle of forward stage 3 takes the column index over all B x R2 columns, from one
 * table: leaving out the factor that depends on the block gives a wrong result. A call with
 * zin equal to zout is safe in both directions: each stage reads all of its input before the
 * next one writes.
 *
 * The chain (R2, A, B) is an input of the plan. vfft_il3p_default_chain gives a legal chain
 * for a length that was not measured; the measured choice is the planner's.
 */
typedef struct {
    int N, R2, A, B;           //!< R1 = A x B
    vfft_real *mid1, *mid2;    //!< the two work buffers, N complex elements each
    vfft_real *twB, *twA;      //!< forward: the table of stage 2; the large table of stage 3
    vfft_real *twAc, *twBc;    //!< backward: the large table of stage 1 and the table of stage 2, conjugated
    vfft_il2p_fn leaf_f, n1_b; //!< radix R2: n1t forward; n1 backward
    vfft_il2p_fn tA_f, tB_f;   //!< the forward kernels with twiddles of radix A and of radix B
    vfft_il2p_fn tA_b, tBg_b;  //!< backward: t2 of radix A; t2tg of radix B
} vfft_il3p_plan_t;

//! Destroys the plan of a three-stage chain.
static inline void vfft_il3p_destroy(vfft_il3p_plan_t *p)
{
    if (!p) return;
    vfft_apart_free(p->mid1);
    vfft_apart_free(p->mid2);
    vfft_aligned_free(p->twB);
    vfft_aligned_free(p->twA);
    vfft_aligned_free(p->twAc);
    vfft_aligned_free(p->twBc);
    free(p);
}

/*! The number of records for `cols` columns in a table of the three-stage chain: one for each
 *  pair of columns, rounded up. */
static inline size_t _vfft_il3p_vtw2_recs(int cols)
{
#if VFFT_IL_VW >= 8
    return vfft_vtw512_il3p_recs(cols);
#else
    return ((size_t)cols + 1u) / 2u;
#endif
}
/*!
 * @brief Builds a twiddle table of the three-stage chain.
 *
 * The records are those of the pair: for pair pp and leg l, the cosines and then the sines
 * of the angle -2 pi l k / modulus. They are laid out block by block, because a kernel call
 * pairs columns from its own first column: with an odd number of columns, a boundary between
 * blocks would fall inside a pair in one global layout. Each block has a record for every
 * pair, rounded up, so the last column of an odd block has its record. k is the column index
 * over all blocks.
 *
 * @param legs     the radix of the stage
 * @param blocks   the number of blocks
 * @param cols     the columns in a block
 * @param modulus  the modulus of the angle
 * @param conj     1 for the conjugated table
 * @return the table, or 0 when out of memory
 */
static inline vfft_real *_vfft_il3p_vtw2(int legs, int blocks, int cols,
                                      int modulus, int conj)
{
#if VFFT_IL_VW >= 8
    vfft_real *tw512 = (vfft_real *)vfft_aligned_alloc(vfft_vtw512_il3p_doubles(legs, blocks, cols)
                                              * sizeof(vfft_real));
    if (tw512) vfft_vtw512_il3p_fill(tw512, legs, blocks, cols, modulus, conj);
    return tw512;
#endif
    const size_t npair = _vfft_il3p_vtw2_recs(cols);
    size_t nrec = (size_t)blocks * npair * (size_t)(legs - 1);
    vfft_real *tw = (vfft_real *)vfft_aligned_alloc(nrec * 8u * sizeof(vfft_real));
    if (!tw) return 0;
    for (int blk = 0; blk < blocks; blk++)
        for (size_t pp = 0; pp < npair; pp++)
            for (int l = 1; l < legs; l++) {
                vfft_real *rf = tw + (((size_t)blk * npair + pp) * (legs - 1)
                                   + (size_t)(l - 1)) * 8u;
                for (int j = 0; j < 2; j++) {
                    double cc, ss, s; //! the angle is -2 pi l k / modulus, so its sine is -ss
                    vfft_cs2pi_exact((long long)l * ((long long)blk * cols + (2 * pp + j)),
                                     (long long)modulus, &cc, &ss);
                    s = conj ? -ss : ss;
                    rf[2 * j] = cc;
                    rf[2 * j + 1] = cc;
                    rf[4 + 2 * j] = s;
                    rf[4 + 2 * j + 1] = -s;
                }
            }
    return tw;
}

/*!
 * @brief Gives a legal three-stage chain for a length that was not measured.
 *
 * It is a default by rule and not a measured plan. It takes a first-stage radix R2 that has
 * kernels (powers of two first, then even composites, then odd radices) whose cofactor
 * R1 = N / R2 can be cut into A x B with kernels for both: an odd cofactor with the smallest
 * A first; else its odd part times its power of two; else with an even composite B (6, 10 or
 * 12) that takes a single factor 2, which serves lengths like 200 = 4 x (5 x 10).
 *
 * @param N   the length
 * @param R2  receives the radix of the first stage
 * @param A   receives the radix of forward stage 3
 * @param B   receives the radix of forward stage 2
 * @return 1, or 0 when N has no chain; a cofactor that is a power of two is left to the pair
 */
static inline int vfft_il3p_default_chain(int N, int *R2, int *A, int *B)
{
    //! The even first-stage radices first, then the odd ones.
    static const int LEAF[] = { 32, 16, 8, 4, 12, 10, 6,
                                47, 43, 41, 37, 31, 29, 27, 25, 23, 21, 19, 17, 15, 13, 11, 9, 7, 5, 3 };
    static const int ECB[]  = { 12, 10, 6 };
    for (int i = 0; i < (int)(sizeof LEAF / sizeof LEAF[0]); i++) {
        int r2 = LEAF[i];
        if (N % r2) continue;
        int R1 = N / r2;
        if (R1 < 9) continue;         //! A and B are at least 3 each
        int o = R1;
        while ((o & 1) == 0) o >>= 1; //! the odd part
        int pb = R1 / o;              //! the power of two
        if (o == 1) continue;         //! a power of two: left to the pair
        if (pb == 1) {
            //! An odd cofactor: cut as A x B over the odd kernels, the smallest A first.
            for (int a = 3; a * a <= R1; a += 2) {
                int b = R1 / a;
                if (R1 % a || b < 3) continue;
                if (!vfft_il2p_mid_fn(a, 0) || !vfft_il2p_mid_fn(a, 1)) continue;
                if (!vfft_il2p_mid_fn(b, 0) || !vfft_il2p_t2tg_bwd_fn(b)) continue;
                *R2 = r2; *A = a; *B = b;
                return 1;
            }
            continue;
        }
        if (pb >= 4 &&
            vfft_il2p_mid_fn(o, 0) && vfft_il2p_mid_fn(o, 1) &&
            vfft_il2p_mid_fn(pb, 0) && vfft_il2p_t2tg_bwd_fn(pb)) {
            *R2 = r2; *A = o; *B = pb;
            return 1;
        }
        /* A cofactor with a single factor 2, or an odd part without a kernel: an even composite
         * B takes the factor 2. */
        for (int j = 0; j < 3; j++) {
            int b = ECB[j];
            if (R1 % b) continue;
            int a = R1 / b;
            if (a < 3) continue; //! no stage of radix 2
            if (!vfft_il2p_mid_fn(a, 0) || !vfft_il2p_mid_fn(a, 1)) continue;
            if (!vfft_il2p_mid_fn(b, 0) || !vfft_il2p_t2tg_bwd_fn(b)) continue;
            *R2 = r2; *A = a; *B = b;
            return 1;
        }
    }
    return 0;
}

/*! Creates the plan of a three-stage chain. Returns NULL when a kernel is missing or a table
 *  cannot be allocated, so that a row that names a chain always names a plan that runs. */
static inline vfft_il3p_plan_t *vfft_il3p_create(int N, int R2, int A, int B)
{
    const int R1 = A * B;
    if (N <= 0 || (long)R1 * (long)R2 != (long)N) return 0;
    /* The counts need not be even: every kernel here has a remainder pass for an odd count,
     * and the tables are laid out block by block, so a chain of odd radices
     * (1215 = 15 x 9 x 9) is a plan. */
    vfft_il2p_fn lf  = vfft_il2p_leaf_fn(R2, 0);
    vfft_il2p_fn nb  = vfft_il2p_n1_bwd_fn(R2);
    vfft_il2p_fn af  = vfft_il2p_mid_fn(A, 0), ab = vfft_il2p_mid_fn(A, 1);
    vfft_il2p_fn bf  = vfft_il2p_mid_fn(B, 0);
    vfft_il2p_fn btg = vfft_il2p_t2tg_bwd_fn(B);
    if (!lf || !nb || !af || !ab || !bf || !btg) return 0;

    vfft_il3p_plan_t *p = (vfft_il3p_plan_t *)vfft_plain_calloc(1, sizeof(*p));
    if (!p) return 0;
    p->N = N; p->R2 = R2; p->A = A; p->B = B;
    p->leaf_f = lf; p->n1_b = nb;
    p->tA_f = af; p->tB_f = bf;
    p->tA_b = ab; p->tBg_b = btg;
    //! The work buffers: apart from those of another worker's copy, as in the pair.
    p->mid1 = (vfft_real *)vfft_apart_alloc((size_t)N * 2u * sizeof(vfft_real));
    p->mid2 = (vfft_real *)vfft_apart_alloc((size_t)N * 2u * sizeof(vfft_real));
    /* The stage of radix B: its A blocks of R2 columns share the table of one block, because
     * the angle depends on the column within the block only (modulus B x R2). The stage of
     * radix A: B blocks of R2 columns, with the column index over all blocks (modulus N). */
    p->twB  = _vfft_il3p_vtw2(B, 1, R2, B * R2, 0);
    p->twA  = _vfft_il3p_vtw2(A, B, R2, N, 0);
    p->twAc = _vfft_il3p_vtw2(A, B, R2, N, 1);
    p->twBc = _vfft_il3p_vtw2(B, 1, R2, B * R2, 1);
    if (!p->mid1 || !p->mid2 || !p->twB || !p->twA || !p->twAc || !p->twBc) {
        vfft_il3p_destroy(p);
        return 0;
    }
    /* The blocked kernels are installed at radix 32 and above in every place, by the rule of
     * the pair (vfft_il2p_apply_blocked_default): the rule is about a kernel, not about an
     * engine. The forms of a row override it (vfft_il3p_apply_kv_forms). */
    if (!vfft_dev_switch("VFFT_NO_ILBLK")) {
        if (R2 >= 32) {
            vfft_il2p_fn bl = vfft_il2p_leaf_v_fn(R2, 2, 1);    //! 4 x 8
            vfft_il2p_fn nb2 = vfft_il2p_n1_bwd_v_fn(R2, 2, 1); //! the backward kernel of radix R2
            if (!bl) bl = vfft_il2p_leaf_v_fn(R2, 1, 1);        //! 2 x 16
            if (!nb2) nb2 = vfft_il2p_n1_bwd_v_fn(R2, 1, 1);
            if (bl) p->leaf_f = bl;
            if (nb2) p->n1_b = nb2;                             //! as in vfft_il2p_apply_blocked_default_bwd
        }
        if (A >= 32) {
            vfft_il2p_fn m = vfft_il2p_mid_v_fn(A, 2, 1);
            if (!m) m = vfft_il2p_mid_v_fn(A, 1, 1);
            if (m) p->tA_f = m;
        }
        if (B >= 32) {
            vfft_il2p_fn m = vfft_il2p_mid_v_fn(B, 2, 1);
            if (!m) m = vfft_il2p_mid_v_fn(B, 1, 1);
            if (m) p->tB_f = m;
        }
    }
    return p;
}

/*! The form code of a three-stage chain in a row: three forms of four bits each, for the
 *  kernel of radix A, the kernel of radix B and the kernel of radix R2. In each, 0 leaves the
 *  installed kernel, 0xF asks for the plain kernel, and any other value is a form number of
 *  vfft_il2p_mid_v_fn or vfft_il2p_leaf_v_fn. */
#define VFFT_IL_C3KV_A(kv)        ((kv) & 0xf)
#define VFFT_IL_C3KV_B(kv)        (((kv) >> 4) & 0xf)
#define VFFT_IL_C3KV_LEAF(kv)     (((kv) >> 8) & 0xf)
#define VFFT_IL_C3KV_PACK(a, b, l) (((a) & 0xf) | (((b) & 0xf) << 4) | (((l) & 0xf) << 8))
/*! Puts the backward kernel forms of a form code on a three-stage chain. Only the kernel of
 *  radix R2 has backward forms: a code that names a form for A or B names a kernel that does
 *  not exist, and returns -1. */
static inline int vfft_il3p_apply_kv_forms_bwd(vfft_il3p_plan_t *p, int bkv)
{
    if (!p) return -1;
    if (!bkv) return 0;
    if (VFFT_IL_C3KV_A(bkv) || VFFT_IL_C3KV_B(bkv)) return -1;
    {
        const int v = VFFT_IL_C3KV_LEAF(bkv);
        if (v == VFFT_IL_KV_MONO) { vfft_il2p_fn n = vfft_il2p_n1_bwd_fn(p->R2); if (!n) return -1; p->n1_b = n; }
        else if (v) { vfft_il2p_fn n = vfft_il2p_n1_bwd_v_fn(p->R2, v, ((p->A * p->B) & 1) == 0); if (!n) return -1; p->n1_b = n; }
    }
    return 0;
}
//! Puts the forward kernel forms of a form code on a chain; -1 when a form has no kernel.
static inline int vfft_il3p_apply_kv_forms(vfft_il3p_plan_t *p, int kv)
{
    int ok = 0;
    if (!p) return -1;
    if (!kv) return 0;
    {
        const int v = VFFT_IL_C3KV_A(kv);
        if (v == VFFT_IL_KV_MONO) { vfft_il2p_fn m = vfft_il2p_mid_fn(p->A, 0); if (m) p->tA_f = m; else ok = -1; }
        else if (v) { vfft_il2p_fn m = vfft_il2p_mid_v_fn(p->A, v, (p->R2 & 1) == 0); if (m) p->tA_f = m; else ok = -1; }
    }
    {
        const int v = VFFT_IL_C3KV_B(kv);
        if (v == VFFT_IL_KV_MONO) { vfft_il2p_fn m = vfft_il2p_mid_fn(p->B, 0); if (m) p->tB_f = m; else ok = -1; }
        else if (v) { vfft_il2p_fn m = vfft_il2p_mid_v_fn(p->B, v, (p->R2 & 1) == 0); if (m) p->tB_f = m; else ok = -1; }
    }
    {
        const int v = VFFT_IL_C3KV_LEAF(kv);
        if (v == VFFT_IL_KV_MONO) { vfft_il2p_fn l = vfft_il2p_leaf_fn(p->R2, 0); if (l) p->leaf_f = l; else ok = -1; }
        else if (v) { vfft_il2p_fn l = vfft_il2p_leaf_v_fn(p->R2, v, ((p->A * p->B) & 1) == 0); if (l) p->leaf_f = l; else ok = -1; }
    }
    return ok;
}

//! Runs a three-stage chain forward: the three stages listed at vfft_il3p_plan_t.
static inline void vfft_il3p_execute_fwd(const vfft_il3p_plan_t *p,
                                         const vfft_real *zin, vfft_real *zout)
{
    const size_t R2 = (size_t)p->R2, A = (size_t)p->A, B = (size_t)p->B;
    const size_t R1 = A * B;
    p->leaf_f(zin, 0, p->mid1, 0, 0, 0, R1, 0, R2, 0, R1);
    for (size_t c = 0; c < A; c++)
        p->tB_f(p->mid1 + 2 * c * R2, 0, p->mid2 + 2 * c * R2, 0,
                p->twB, 0, A * R2, 0, A * R2, 0, R2);
    for (size_t b = 0; b < B; b++)
        p->tA_f(p->mid2 + 2 * b * A * R2, 0, zout + 2 * b * R2, 0,
                p->twA + b * _vfft_il3p_vtw2_recs(p->R2) * (A - 1) * VFFT_IL_TWREC, 0,
                R2, 0, B * R2, 0, R2);
}

//! Runs a three-stage chain backward.
static inline void vfft_il3p_execute_bwd(const vfft_il3p_plan_t *p,
                                         const vfft_real *zin, vfft_real *zout)
{
    const size_t R2 = (size_t)p->R2, A = (size_t)p->A, B = (size_t)p->B;
    const size_t R1 = A * B;
    for (size_t b = 0; b < B; b++)
        p->tA_b(zin + 2 * b * R2, 0, p->mid2 + 2 * b * A * R2, 0,
                p->twAc + b * _vfft_il3p_vtw2_recs(p->R2) * (A - 1) * VFFT_IL_TWREC, 0,
                B * R2, 0, R2, 0, R2);
    for (size_t c = 0; c < A; c++)
        p->tBg_b(p->mid2 + 2 * c * R2, 0, p->mid1 + 2 * c, 0,
                 p->twBc, 0, A * R2, 0, R1, A, R2);
    p->n1_b(p->mid1, 0, zout, 0, 0, 0, R1, 0, R1, 0, R1);
}

#endif // VFFT_IL2P_H
