/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/*!
 * @file il_solo_registry.h
 * @brief The kernels of the one-kernel transform and of the row passes: the functions that
 *        return the kernel for a length and a form.
 *
 * A one-kernel transform is the whole 1D interleaved transform of N points in one kernel
 * call. This file holds the lookups through which the engines and the planner get such a
 * kernel, for the vector width of the build: the kernels for one transform (n1, and n1c for
 * in place), the kernel for a batch of transforms that stand a pitch apart (n1ccs), and the
 * row kernels of the 2D engine. The names of the kernels come from the generated lists of
 * il/isa/il_isa.h.
 */
#ifndef VFFT_IL_SOLO_REGISTRY_H
#define VFFT_IL_SOLO_REGISTRY_H

#include "common/abi/codelet_abi.h" // vfft_oop11_fn: the type of a kernel
/* The 64-point transform as 8 x 8, in one kernel, for the interleaved layout. The backward
 * kernel is the forward computation with the real and the imaginary parts exchanged at the
 * loads and at the stores; it is not normalized. Arguments: (zin, unused, zout, unused, ...). */
#include "il_isa.h" // the lists and the names of the kernels, for the vector width of the build
#ifndef VFFT_FLOAT  // the double library only: the float library has no form 1
VFFT_IL_DECL(VFFT_IL_SYM(vfft_k1_mono64_8x8_il_fwd))
VFFT_IL_DECL(VFFT_IL_SYM(vfft_k1_mono64_8x8_il_bwd))
#endif

/* The one-kernel transform, for the short lengths.
 *
 * Its kernel is the whole transform of N points in one call: natural order in and out, no
 * twiddle table. It is the kind n1, called for one column: Ls = OLs = 1, count = 1. There is
 * one at every radix of VFFT_IL_N1_PAIR_RADICES, 2 to 64.
 *
 * The forms, which the planner measures and a row records as il_kv:
 *   form 0     radixN_z_n1: every N of the list
 *   form 1     the double library: mono64_8x8_il, the 64-point transform as 8 x 8 in one
 *              kernel (N = 64 only)
 *   form 1 on  the float library: the fused kernels radixN_z_mono<A>x<M> (N = 2 to 1024;
 *              see below)
 *
 * Out of place takes the n1 kernels, which are declared with restrict. In place takes the
 * n1c kernels (vfft_k1_mono_ilc_fn): the same arithmetic without restrict, so that one
 * buffer for input and output is legal. There is an n1c at every N of the list. */

#ifdef VFFT_FLOAT
/*!
 * @brief Returns the fused kernel of a form, for out of place; the float library only.
 *
 * A fused kernel, radixN_z_mono<A>x<M>, is the whole transform in one call: natural order in
 * and out, with no table to build. Two generated lists name them, as X(N, form, tag). The
 * form number is the position in the list, and it is what a row records.
 * @verbatim
 *   VFFT_IL_MONO_FUSED      the kernel of the form, out of place
 *   VFFT_IL_MONO_FUSED_IP   the kernel that runs the form in place. It is the same kernel
 *                           where that one loads everything before it stores: the small
 *                           kernels, and those that hold the transform in registers.
 *                           Otherwise it is a second kernel, with the work plane on its
 *                           own stack (the i in the tag): the first kernel of such a size
 *                           uses zout as its work plane, and so runs out of place only.
 * @endverbatim
 */
static inline vfft_oop11_fn vfft_k1_mono_il_fused_fn(int N, int form, int bwd)
{
#define C(R, F, tag) \
    if (N == R && form == F) return bwd ? VFFT_IL_SYM(radix##R##_z_##tag##_bwd) : VFFT_IL_SYM(radix##R##_z_##tag##_fwd);
    VFFT_IL_MONO_FUSED(C)
#undef C
    (void)N; (void)form; (void)bwd;
    return 0;
}
//! Returns the kernel that runs a fused form in place; the float library only.
static inline vfft_oop11_fn vfft_k1_mono_il_fused_ip_fn(int N, int form, int bwd)
{
#define C(R, F, tag) \
    if (N == R && form == F) return bwd ? VFFT_IL_SYM(radix##R##_z_##tag##_bwd) : VFFT_IL_SYM(radix##R##_z_##tag##_fwd);
    VFFT_IL_MONO_FUSED_IP(C)
#undef C
    (void)N; (void)form; (void)bwd;
    return 0;
}
//! Returns the highest fused form at N; 0 when there is none.
static inline int vfft_k1_mono_il_nfused(int N)
{
    int n = 0;
#define C(R, F, tag) if (N == R && F > n) n = F;
    VFFT_IL_MONO_FUSED(C)
#undef C
    (void)N;
    return n;
}
#endif

//! Returns the number of forms of the one-kernel transform at N; 0 when N has no kernel.
static inline int vfft_k1_mono_il_nforms(int N)
{
#ifdef VFFT_FLOAT
    if (vfft_k1_mono_il_nfused(N))
        return 1 + vfft_k1_mono_il_nfused(N); //! form 0 (n1, where N has one) and the fused forms
#endif
    switch (N)
    {
#define C(R) case R:
    VFFT_IL_N1_PAIR_RADICES(C)
#undef C
#ifdef VFFT_FLOAT
        return 1;
#else
        return N == 64 ? 2 : 1;
#endif
    default: return 0;
    }
}

//! Returns the kernel of a form at N, for out of place; 0 when there is none.
static inline vfft_oop11_fn vfft_k1_mono_il_form_fn(int N, int form, int bwd)
{
#ifndef VFFT_FLOAT
    if (form == 1)
        return N == 64 ? (bwd ? VFFT_IL_SYM(vfft_k1_mono64_8x8_il_bwd)
                              : VFFT_IL_SYM(vfft_k1_mono64_8x8_il_fwd))
                       : 0;
#else
    if (form >= 1)
        return vfft_k1_mono_il_fused_fn(N, form, bwd);
#endif
    if (form != 0) return 0;
    switch (N)
    {
#define C(R) case R: return bwd ? VFFT_IL_SYM(radix##R##_z_n1_bwd) : VFFT_IL_SYM(radix##R##_z_n1_fwd);
    VFFT_IL_N1_PAIR_RADICES(C)
#undef C
    default: return 0;
    }
}

//! Returns the kernel of form 0. It also tells whether N has a one-kernel transform at all.
static inline vfft_oop11_fn vfft_k1_mono_il_fn(int N, int bwd)
{
    return vfft_k1_mono_il_form_fn(N, 0, bwd);
}

//! Returns the in-place kernel of form 0: n1c, which allows one buffer for input and output.
static inline vfft_oop11_fn vfft_k1_mono_ilc_fn(int N, int bwd)
{
#ifdef VFFT_IL_N1CCONJ_PAIR_RADICES
    /* A radix that exists in the form that keeps the cosine and the sine parts apart (n1cconj)
     * is served by that form, as it is by vfft_il2p_n1c_fn in the double library. */
    switch (N)
    {
#define C(R) case R: return bwd ? VFFT_IL_SYM(radix##R##_z_n1cconj_bwd) : VFFT_IL_SYM(radix##R##_z_n1cconj_fwd);
    VFFT_IL_N1CCONJ_PAIR_RADICES(C)
#undef C
    default: break;
    }
#endif
#ifdef VFFT_IL_N1C_CT_PAIR_RADICES
    /* The odd composites 15, 21, 25 and 27 have the factored kernel (n1c_ct: 15 as 3 x 5,
     * and so on), here as in vfft_il2p_n1c_fn. */
    switch (N)
    {
#define C(R) case R: return bwd ? VFFT_IL_SYM(radix##R##_z_n1c_ct_bwd) : VFFT_IL_SYM(radix##R##_z_n1c_ct_fwd);
    VFFT_IL_N1C_CT_PAIR_RADICES(C)
#undef C
    default: break;
    }
#endif
    switch (N)
    {
#define C(R) case R: return bwd ? VFFT_IL_SYM(radix##R##_z_n1c_bwd) : VFFT_IL_SYM(radix##R##_z_n1c_fwd);
    VFFT_IL_N1C_PAIR_RADICES(C)
#undef C
    default: return 0;
    }
}

/*! Returns the in-place kernel of a form itself, which the planner measures as an in-place
 *  candidate: for form 0, n1c; for a fused form of the float library, the kernel that
 *  VFFT_IL_MONO_FUSED_IP names. 0 when the form has none. */
static inline vfft_oop11_fn vfft_k1_mono_il_ip_own_fn(int N, int form, int bwd)
{
    if (form == 0) return vfft_k1_mono_ilc_fn(N, bwd);
#ifdef VFFT_FLOAT
    return vfft_k1_mono_il_fused_ip_fn(N, form, bwd);
#else
    return 0;
#endif
}

/*! Returns the in-place kernel for the form of a stored row: that of the form itself, or
 *  else the n1c of the length. */
static inline vfft_oop11_fn vfft_k1_mono_il_ip_fn(int N, int form, int bwd)
{
    vfft_oop11_fn f = vfft_k1_mono_il_ip_own_fn(N, form, bwd);
    return f ? f : vfft_k1_mono_ilc_fn(N, bwd);
}

/*! Returns the kernel for a call with one buffer on an out-of-place plan whose forward kernel
 *  is bound_fwd: the in-place kernel of that form. For a fused form of the float library it
 *  is the form's own, which may be the bound kernel itself, and the caller then needs no
 *  second kernel. Otherwise it is the n1c of the length. 0 when the length has none. */
static inline vfft_oop11_fn vfft_k1_mono_il_alias_fn(int N, vfft_oop11_fn bound_fwd, int bwd)
{
#ifdef VFFT_FLOAT
#define C(R, F, tag) \
    if (N == R && bound_fwd == VFFT_IL_SYM(radix##R##_z_##tag##_fwd)) return vfft_k1_mono_il_fused_ip_fn(N, F, bwd);
    VFFT_IL_MONO_FUSED(C)
#undef C
#endif
    (void)bound_fwd;
    return vfft_k1_mono_ilc_fn(N, bwd);
}

/*!
 * @brief Returns the kernel for a batch of whole transforms: n1ccs.
 *
 * It is n1c with its columns a stride apart: each lane is one whole transform of R points,
 * and the transforms stand Gs apart (the rows of a plane, or the transforms of a batch).
 * The lanes of a vector hold different transforms, through loads and stores of halves. In
 * place, natural order, both directions. The call:
 * @verbatim
 *   fn(z, NULL, z, NULL, NULL, NULL, 1, pitch, 1, pitch, count)
 * @endverbatim
 * Ls = OLs = 1, because the legs of one transform are adjacent. At the odd composites 15,
 * 21, 25 and 27 the kernel is the factored one, n1ccs_ct, as for vfft_il2p_n1c_fn. Returns
 * NULL where the generated lists have no pair of kernels for R.
 */
static inline vfft_oop11_fn vfft_il_n1ccs_fn(int R, int bwd)
{
#ifdef VFFT_IL_N1CCS_CT_PAIR_RADICES
    switch (R)
    {
#define C(r) case r: return bwd ? VFFT_IL_SYM(radix##r##_z_n1ccs_ct_bwd) : VFFT_IL_SYM(radix##r##_z_n1ccs_ct_fwd);
    VFFT_IL_N1CCS_CT_PAIR_RADICES(C)
#undef C
    default: break;
    }
#endif
    switch (R)
    {
#define C(r) case r: return bwd ? VFFT_IL_SYM(radix##r##_z_n1ccs_bwd) : VFFT_IL_SYM(radix##r##_z_n1ccs_fwd);
    VFFT_IL_N1CCS_PAIR_RADICES(C)
#undef C
    default: return 0;
    }
}

/*!
 * @brief Returns the row kernel of the 2D engine for a row pass with ordinary stores.
 *
 * For each radix the generated list VFFT_IL_ROW_CHOICE names one kernel: the fastest of
 * these kinds for that radix.
 * @verbatim
 *   row       one row for each iteration; a lane is a point of the row. Stage 1 runs
 *             across the registers, then one transpose of the registers for each block,
 *             then stage 2 across the block. rowb<m1><p1> is this kind with stage 1 in
 *             parts, through an array S[].
 *   rowswap   a lane is a row, as in n1ccs, with loads of whole vectors and swaps of
 *             128-bit halves in the place of loads of halves
 *   n1ccs     loads of halves
 * @endverbatim
 * The float library has one kind, row<A>x<M> and with 256-bit vectors in the AVX-512 build
 * row<A>x<M>y: the whole-transform kernel of the length, A points by M, inside a loop over the rows.
 * Those of 2 and 4 points take two rows for each iteration, and those of 2, 4 and 8 points have no
 * stage across the registers.
 *
 * The call is that of n1ccs:
 * @verbatim
 *   fn(z, NULL, z, NULL, NULL, NULL, 1, pitch, 1, pitch, rows)
 * @endverbatim
 * row and rowswap take OLs = 1 only (rowswap: Ls = OLs = 1). A pass with turned stores
 * takes vfft_il_rowt_fn. Returns NULL where the radix has no row kernel.
 */
static inline vfft_oop11_fn vfft_il_row_fn(int R, int bwd)
{
    switch (R)
    {
#define C(r, tag) case r: return bwd ? VFFT_IL_SYM(radix##r##_z_##tag##_bwd) : VFFT_IL_SYM(radix##r##_z_##tag##_fwd);
    VFFT_IL_ROW_CHOICE(C)
#undef C
    default: return 0;
    }
}

/*! Tells whether the row kernel of a radix works on a part of the row at a time: the tag
 *  rowb<m1><p1>, whose stage 1 goes through the array S[]. 0 for a kernel that holds the
 *  whole row (row, rowswap, n1ccs), and for no kernel. vfft_policy_il2d_row_fixed reads it:
 *  a kernel that holds a whole row of more points than half of the registers hold (16 at
 *  256 bits, 64 at 512 bits; twice that in float) is measured, not taken by rule. The generator
 *  writes the tags (emit_row in c2c_il.ml): "swap"? "row" "b<m1><p1>"? "t"?. No kernel of the float
 *  library has a stage in parts: its tags are row<A>x<M> and row<A>x<M>y (emit_k1_f32 and
 *  emit_k1_f32_small). */
static inline int vfft_il_row_split(int R)
{
    switch (R)
    {
#define C(r, tag) case r: return (#tag)[0] == 'r' && (#tag)[3] == 'b';
    VFFT_IL_ROW_CHOICE(C)
#undef C
    default: return 0;
    }
}

/*!
 * @brief Returns the row kernel for a row pass with turned stores.
 *
 * The same kinds of kernel, storing point l of row k at zout[2 (l OLs + k OGs)]: OLs is the
 * distance between the points in the buffer of the turn, and OGs = 1. Their names end in t:
 * rowswapt, rowb44t, rowb48t. For each radix the generated list VFFT_IL_ROWT_CHOICE names
 * the fastest of them, or else n1ccs, whose stores take those distances as they are. The
 * call:
 * @verbatim
 *   fn(z, NULL, buffer, NULL, NULL, NULL, 1, pitch, P, 1, rows)
 * @endverbatim
 */
static inline vfft_oop11_fn vfft_il_rowt_fn(int R, int bwd)
{
    switch (R)
    {
#define C(r, tag) case r: return bwd ? VFFT_IL_SYM(radix##r##_z_##tag##_bwd) : VFFT_IL_SYM(radix##r##_z_##tag##_fwd);
    VFFT_IL_ROWT_CHOICE(C)
#undef C
    default: return 0;
    }
}

#endif // VFFT_IL_SOLO_REGISTRY_H
