/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/*!
 * @file il2d_cols.h
 * @brief The column pass of the interleaved plans: its chains, its twiddle tables, and the
 *        walks that run it.
 *
 * What is here: the pieces that take everything they need as arguments. The listing of the
 * candidate chains of a length, and their kernels; the building of the tables; and the walks
 * over the columns: the whole plane, a range of columns, the banded walk, natural order, and
 * the Bluestein of the column axis. An execute and the races of a create run the same walks.
 *
 * What is not here, on purpose; both are in il/rank2/il2d_tier.h:
 * @verbatim
 *   the races   _il2d_race_chains, _il2d_axis_race, _il2d_real_wlrace and the races of the
 *               threaded forms. They carry the rules of a create and the recording, and
 *               belong with the writing of the wisdom store, not with the kernels.
 *   the plan    Anything that reads a plan structure (_il2d_real_wl_cut reads h->N,
 *               h->il2d_col.nst and h->il2d_col.L).
 * @endverbatim
 * Forward declarations. The chain builders call _il2d_build_tables, which is defined at the
 * end of this file, and the Bluestein builder calls back into the column pass.
 *
 * The candidates are complete. VFFT_IL2D_POOL_MAX is the room for them, above the most
 * chains that a length in reach has (for lengths up to 200000: 720, at N1 = 196560; in the
 * float library 780, at N1 = 194040), and the race takes them in heats
 * (il/rank2/il2d_tier.h). If the room were ever passed, the chains
 * left out would be reported, and not dropped without a word. A list that is cut is a biased
 * list: the listing goes through the largest radices first, so a cut leaves out the chains
 * that open with small radices, and every result after it would be skewed.
 */
#ifndef VFFT_TRANSFORMS_FFT2D_IL2D_COLS_H
#define VFFT_TRANSFORMS_FFT2D_IL2D_COLS_H

#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "il2p.h"                // vfft_il2p_fn, and the lookups of the column kernels
#include "il2d_col.h"            // VFFT_IL_SCR_PAD, and the row pitch of the natural pass
#include "tw_exact.h"            // cos and sin of 2 pi p / n, rounded once, for the tables
#include "fft2d_real_il.h"       // _il2d_row_cmul, for the Bluestein pass
#include "common/support/diag.h" // _vfft_warn: the chain builder reports what it refuses

/*! Tells whether the row of a complex plane is that of the plan in place (place=ip;
 *  VFFT_POLICY_IL_ND_IP_ROWS). The child plane of a four-step has the one row, place=oop: the
 *  four-step times it in its role, and writes that row. */
static inline int _il2d_ip_row(const vfft_cfg_t *cfg)
{
    return VFFT_POLICY_IL_ND_IP_ROWS && cfg->placement == VFFT_INPLACE && !_k1fs_child_is(cfg->n[0], cfg->n[1]);
}

/*!
 * @brief Builds the twiddle tables of a chain (defined at the end of the file).
 *
 * The chains. _il2d_enum_rec lists every ordered way to write N1 as a product of the column
 * radices, within VFFT_IL2D_CHAIN_REACH stages, or, for a length with none there, at the
 * fewest stages that give N1. Those are the candidates: the race picks one, and the wisdom
 * store records it. _il2d_env_chain reads the chain that VFFT_IL2D_CHAIN forces, and nothing
 * else: a chain is raced, and never derived by a rule. The stages 0 .. m-2 of a chain take
 * the kernels with twiddles (t2c), and the last one the kernel without (n1c).
 *
 * The tables. For each stage with twiddles, one record for each digit d in [0, D) and each
 * leg r in 1 .. R-1: the pair [Re w, Im w] (il/isa/il_isa.h) of
 * w = e^(sign 2 pi i d r / L). Forward, the sign is -1; the backward table is the conjugate.
 * The kernels of the two directions have the same shape: the conjugation is in the table.
 * il/rank2/il2d_proto.h is a scalar model of this algebra.
 */
static int _il2d_build_tables(int N1, int nst, const int *Rs, int *Ls,
                              vfft_real **tf, vfft_real **tb);

/* A Rader stage at stage 0 of a column chain (il/rank1/il_rader_stage.h). A first radix at or
 * above VFFT_IL2D_RADER_MIN is a prime above the kernels, and the Rader engine serves it
 * over the columns of the plane: f[0] and b[0] are NULL, and tf[0] and tb[0] are the
 * direction tags of the engine. The walks reach the engine through the hooks below, which
 * are only declared here; il_rader_stage.h sets them. A translation unit without that file
 * builds no such chain: the lookup of the kernels refuses it. */
#define VFFT_IL2D_RADER_MIN 48
/*! Tells a Rader radix: odd, and above the kernels. 64 is a kernel radix, and every prime
 *  above 47 is odd. */
#define VFFT_IL2D_RADER_RADIX(R) ((R) >= VFFT_IL2D_RADER_MIN && ((R) & 1))
/*! Runs stage 0 over the digits [d0, d0 + nd) and the lanes [sk, sk + w) of src, with row
 *  pitch spitch, into the lanes [dk, dk + w) of dst, with row pitch dpitch. The p rows of
 *  digit d are the rows l D0 + d. The tag gives the direction. */
static void (*_il2d_rd0_hook)(const void *tab, const vfft_real *src, size_t spitch, vfft_real *dst,
                              size_t dpitch, size_t sk, size_t dk, size_t w, size_t d0, size_t nd);
static int (*_il2d_rd0_ok_hook)(int p);       //!< 1 = the engine serves the prime p
static int (*_il2d_rd0_prime_hook)(int L);    //!< the prime that a chain of L takes as its Rader stage, or 0
static void (*_il2d_rd0_free_hook)(void *rd); //!< frees an engine
/*! Returns a direction tag for a set of tables whose stage 0 is the prime p at N1: a small
 *  block (vfft_aligned_alloc) that names the engine which the column builder attached for
 *  this (p, N1). It is freed with the tables of the set, as any table is. NULL with *oom
 *  unchanged: no engine is attached, and the stage runs with NULL slots. NULL with *oom = 1:
 *  there was no memory, and the set is not built. */
static void *(*_il2d_rd0_tag_hook)(int N1, int p, int bwd, int *oom);

//! Returns the product of the m radices of a chain.
static long _il2d_chain_prod(const int *Rs, int m)
{
    long p = 1;
    int i;
    for (i = 0; i < m; i++)
        p *= Rs[i];
    return p;
}

/*! Finds the kernels of a chain, forward and backward: with twiddles (t2c) for every stage
 *  but the last, without (n1c) for the last. Returns 0 when a kernel is missing. */
static int _il2d_resolve(const int *Rs, int m, vfft_il2p_fn *ff,
                         vfft_il2p_fn *fb)
{
    int s;
    for (s = 0; s < m; s++)
    {
        const int last = (s == m - 1);
        //! A Rader stage has no kernel: the builder attaches the engine.
        if (s == 0 && VFFT_IL2D_RADER_RADIX(Rs[0]))
        {
            if (!_il2d_rd0_ok_hook || !_il2d_rd0_ok_hook(Rs[0]))
                return 0;
            ff[0] = fb[0] = NULL;
            continue;
        }
        ff[s] = last ? vfft_il2p_n1c_fn(Rs[s], 0) : vfft_il2p_t2c_fn(Rs[s], 0);
        fb[s] = last ? vfft_il2p_n1c_fn(Rs[s], 1) : vfft_il2p_t2c_fn(Rs[s], 1);
        if (!ff[s] || !fb[s])
            return 0;
    }
    return 1;
}

/*! Applies the kernel forms of the stages: "b48.-.b84" has one name for each stage, and "-"
 *  stands for a stage with one form only. The named kernels take the place of the default
 *  ones. Returns 0 when a name is no form of the radix of its stage, or when the list has
 *  another length than the chain. */
static int _il2d_apply_forms(const int *Rs, int m, const char *forms,
                             vfft_il2p_fn *ff, vfft_il2p_fn *fb)
{
    const char *p = forms;
    int s;
    if (!forms || !*forms)
        return 1;
    for (s = 0; s < m; s++)
    {
        char nm[8];
        int l = 0;
        while (*p && *p != '.' && l < 7)
            nm[l++] = *p++;
        nm[l] = 0;
        if (!l || (*p && *p != '.'))
            return 0;
        if (*p == '.')
            p++;
        if (strcmp(nm, "-"))
        {
            const int last = (s == m - 1);
            vfft_il2p_fn f = last ? vfft_il2p_n1c_form_fn(Rs[s], nm, 0)
                                  : vfft_il2p_t2c_form_fn(Rs[s], nm, 0);
            vfft_il2p_fn b = last ? vfft_il2p_n1c_form_fn(Rs[s], nm, 1)
                                  : vfft_il2p_t2c_form_fn(Rs[s], nm, 1);
            if (!f || !b)
                return 0;
            ff[s] = f;
            fb[s] = b;
        }
    }
    return *p == 0; //! exactly m names
}

/* The listing of the chains: every ordered way to write N1 as a product of the column radices
 * within the reach (VFFT_IL2D_CHAIN_REACH stages; for a length with none there, the fewest
 * stages that give it, up to VFFT_IL2D_CHAIN_MAX), stored up to VFFT_IL2D_POOL_MAX
 * (il/planning/policy_il.h). _il2d_enum_rec_to is the recursion, _il2d_enum_rec_body applies
 * the reach, and _il2d_enum_rec is what callers use: it reports a list that did not fit
 * itself, so that no caller has to remember to. */

/*! Tells a column radix that has a kernel without twiddles and none with. Such a radix can only
 *  close a chain. */
static int _il2d_pool_closing_only(int R)
{
#define C(r) if (R == (r)) return 1;
    VFFT_IL2D_COL_CLOSING_RADICES(C)
#undef C
    return 0;
}
//! The recursion: every chain of L from stage `depth` on, with at most maxd stages in all.
static void _il2d_enum_rec_to(int L, int depth, int maxd, int *cur, int (*out)[8],
                              int *lens, int *n, int *dropped)
{
#define _IL2D_POOL_R(r) r,
    static const int POOL[] = { 64, 32, 16, 8, 4,
                                /* The odd radices (il/planning/policy_il.h), for an odd N1:
                                 * each has a kernel with twiddles and one without them. */
                                VFFT_IL2D_COL_ODD_RADICES(_IL2D_POOL_R)
                                /* The radices with no kernel with twiddles: legal as the
                                 * last stage only. Without them a column length of
                                 * 2 x prime has no chain, and takes the Bluestein. */
                                VFFT_IL2D_COL_CLOSING_RADICES(_IL2D_POOL_R) };
#undef _IL2D_POOL_R
    int p;
    if (L == 1)
    {
        if (depth == 0)
            return;
        if (*n >= VFFT_IL2D_POOL_MAX)
        {
            (*dropped)++;
            return;
        }
        memcpy(out[*n], cur, 8 * sizeof(int));
        lens[*n] = depth;
        (*n)++;
        return;
    }
    if (depth >= maxd)
        return;
    for (p = 0; p < (int)(sizeof POOL / sizeof POOL[0]); p++)
        if (L % POOL[p] == 0)
        {
            /* A radix with no kernel with twiddles closes the chain or stays out. It cannot be
             * an earlier stage, and the lookup of the kernels would refuse the chain later:
             * listing it would only fill the room with chains that are never built. */
            if (_il2d_pool_closing_only(POOL[p]) && L != POOL[p])
                continue;
            cur[depth] = POOL[p];
            _il2d_enum_rec_to(L / POOL[p], depth + 1, maxd, cur, out, lens, n,
                              dropped);
        }
}
/*! Applies the reach (VFFT_IL2D_CHAIN_REACH, il/planning/policy_il.h): every chain of L from
 *  stage `depth` on within the reach; the stages before `depth` are the caller's, such as the
 *  Rader prime at stage 0. An L with no chain there takes every chain at the fewest stages
 *  that give it, up to VFFT_IL2D_CHAIN_MAX: at the next depth the list holds exactly the
 *  chains of that many stages, since none has fewer. */
static void _il2d_enum_rec_body(int L, int depth, int *cur, int (*out)[8],
                                int *lens, int *n, int *dropped)
{
    const int n0 = *n, d0 = *dropped;
    int maxd;
    for (maxd = VFFT_IL2D_CHAIN_REACH; maxd <= VFFT_IL2D_CHAIN_MAX; maxd++)
    {
        _il2d_enum_rec_to(L, depth, maxd, cur, out, lens, n, dropped);
        if (*n > n0 || *dropped > d0)
            return;
    }
}
static void _il2d_enum_rec_w(int L, int depth, int *cur, int (*out)[8], int *lens, int *n, int *dropped,
                             int warn);
//! Lists the candidate chains of L, and reports a list that did not fit.
static void _il2d_enum_rec(int L, int depth, int *cur, int (*out)[8],
                           int *lens, int *n, int *dropped)
{
    _il2d_enum_rec_w(L, depth, cur, out, lens, n, dropped, 1);
}
/*! Tells whether a column of N1 has any chain: the list of _il2d_enum_rec, with a Rader stage
 *  where it applies, is not empty. The four-step asks this of its splits
 *  (_k1fs_col_chainable, il/rank1/k1_fourstep.h). It is a test and builds nothing, so a full
 *  list is a yes, and nothing is reported. */
static int _il2d_col_chains(int N1)
{
    static int cand[VFFT_IL2D_POOL_MAX][8]; //! static: used in a create, one at a time
    static int cl[VFFT_IL2D_POOL_MAX];
    int cur[8], n = 0, dropped = 0;
    _il2d_enum_rec_w(N1, 0, cur, cand, cl, &n, &dropped, 0);
    return n > 0 || dropped > 0;
}
//! The same listing; with warn = 0 nothing is reported when the list does not fit.
static void _il2d_enum_rec_w(int L, int depth, int *cur, int (*out)[8], int *lens, int *n, int *dropped,
                             int warn)
{
    /* The chains with a Rader stage. An N1 whose part above the kernels is one prime p, where
     * the engine can build p (_ilrd_chain_prime in il/rank1/il_rader_stage.h), takes p as
     * stage 0, the Rader stage, with the chains of N1 / p after it, or the chain [p] alone
     * for a prime N1. No kernel radix holds p, so such an N1 has no other chain than these. */
    const int rp = (depth == 0 && _il2d_rd0_prime_hook) ? _il2d_rd0_prime_hook(L) : 0;
    if (rp)
    {
        cur[0] = rp;
        if (L == rp)
        {
            if (*n < VFFT_IL2D_POOL_MAX)
            {
                memcpy(out[*n], cur, 8 * sizeof(int));
                lens[*n] = 1;
                (*n)++;
            }
            else
                (*dropped)++;
        }
        else
            _il2d_enum_rec_body(L / rp, 1, cur, out, lens, n, dropped);
    }
    else
        _il2d_enum_rec_body(L, depth, cur, out, lens, n, dropped);
    if (warn && depth == 0 && *dropped)
        _vfft_warn("il2d chain pool storage (%d) exceeded (%d candidate(s) dropped) "
                   "at N1=%d -- the race saw a truncated pool",
                   VFFT_IL2D_POOL_MAX, *dropped, L);
}

/*!
 * @brief Runs the stages [s_lo, s_hi) of a column chain over a range of rows.
 *
 * The column pass is the same code for an execute and for the chain race of a create, so the
 * race times exactly what serves. Forward, the stages run from 0 to nst-1: decimation in
 * frequency, from natural order to the scrambled order of the chain. Backward (reverse not
 * 0) is the Hermitian transpose: the stages from nst-1 down to 0, each with its conjugate
 * twiddle before its butterfly (the backward t2c kernels). It takes the scrambled order and
 * gives natural order, so the backward pass undoes the forward pass of the same chain,
 * whatever the chain.
 *
 * @param src      the first row of the range in the source
 * @param dst      the first row of the range in the destination; the stages after the first
 *                 run in place there
 * @param nrows    the rows of the range: N1 for the whole plane, the width of a band for the
 *                 banded walk. Every block of a stage in [s_lo, s_hi) fits in the range,
 *                 because the cut of a banded walk is a stage whose L_s divides the band.
 * @param pitch    the row pitch, in complex values
 * @param cnt      the lanes: the complex values of a row that are transformed
 * @param s_lo     the first stage
 * @param s_hi     one past the last stage
 * @param Rst      the radices of the chain
 * @param Lst      the sub-lengths of the stages
 * @param fns      the kernels of the direction
 * @param tabs     the tables of the direction
 * @param reverse  1 for the backward order
 */
static void _il2d_col_stages2(const vfft_real *src, vfft_real *dst, int nrows,
                              size_t pitch, size_t cnt, int s_lo,
                              int s_hi, const int *Rst, const int *Lst,
                              vfft_il2p_fn const *fns,
                              vfft_real *const *tabs, int reverse)
{
    int si;
    for (si = s_lo; si < s_hi; si++)
    {
        const int s = reverse ? s_hi - 1 - (si - s_lo) : si;
        const int R = Rst[s], D = Lst[s] / R;
        const vfft_real *s0 = (si == s_lo) ? src : dst;
        int b;
        //! A Rader stage at stage 0, over the lanes of the plane.
        if (s == 0 && !fns[0])
        {
            _il2d_rd0_hook((const void *)tabs[0], s0, pitch, dst, pitch, 0, 0, cnt, 0, (size_t)D);
            continue;
        }
        for (b = 0; b < nrows / Lst[s]; b++)
        {
            const size_t off = 2 * (size_t)b * Lst[s] * pitch;
            if (D == 1)
                fns[s](s0 + off, NULL, dst + off, NULL, NULL, NULL,
                       pitch, 0, pitch, 0, cnt);
            else
                fns[s](s0 + off, NULL, dst + off, NULL, tabs[s], NULL,
                       (size_t)D * pitch, pitch, (size_t)D * pitch,
                       (size_t)D, cnt);
        }
    }
}

//! The same, with the lanes equal to the row pitch: whole rows.
static void _il2d_col_stages(const vfft_real *src, vfft_real *dst, int nrows,
                             size_t rn, int s_lo, int s_hi,
                             const int *Rst, const int *Lst,
                             vfft_il2p_fn const *fns, vfft_real *const *tabs,
                             int reverse)
{
    _il2d_col_stages2(src, dst, nrows, rn, rn, s_lo, s_hi, Rst, Lst, fns,
                      tabs, reverse);
}

/*! Runs one stage across two row pitches: stage s over nrows rows from src, with row pitch
 *  spitch, into dst, with row pitch dpitch, for cnt lanes. A stage kernel steps its input
 *  and its output by one pitch for each digit, so two pitches need a loop over the digits
 *  here, with the table moved on by the records of one digit: (R - 1) records, in the layout
 *  of _il2d_build_tables. It is the same kernel, the same table and the same values as the
 *  call for a whole block: the same bits. With equal pitches it is that call. The kernels
 *  and the table give the direction. */
static void _il2d_col_stage_x(const vfft_real *src, size_t spitch, vfft_real *dst, size_t dpitch, int nrows,
                              size_t cnt, int s, const int *Rst, const int *Lst, vfft_il2p_fn const *fns,
                              vfft_real *const *tabs)
{
    const int R = Rst[s], D = Lst[s] / R;
    int b, d;
    if (spitch == dpitch)
    {
        _il2d_col_stages2(src, dst, nrows, spitch, cnt, s, s + 1, Rst, Lst, fns, tabs, 0);
        return;
    }
    //! A Rader stage takes the two pitches itself.
    if (s == 0 && !fns[0])
    {
        _il2d_rd0_hook((const void *)tabs[0], src, spitch, dst, dpitch, 0, 0, cnt, 0, (size_t)D);
        return;
    }
    for (b = 0; b < nrows / Lst[s]; b++)
        for (d = 0; d < D; d++)
        {
            const size_t row = (size_t)b * Lst[s] + (size_t)d;
            if (D == 1)
                fns[s](src + 2 * row * spitch, NULL, dst + 2 * row * dpitch, NULL, NULL, NULL,
                       spitch, 0, dpitch, 0, cnt);
            else
                fns[s](src + 2 * row * spitch, NULL, dst + 2 * row * dpitch, NULL,
                       tabs[s] + (size_t)d * (R - 1) * VFFT_IL_T2CREC, NULL,
                       (size_t)D * spitch, spitch, (size_t)D * dpitch, 1, cnt);
        }
}
/*! Runs the stages [s_lo, s_hi) as _il2d_col_stages2 does, with src at spitch and dst at
 *  dpitch: the first stage that runs crosses the pitches, from src into dst, and the others
 *  run in place on dst. */
static void _il2d_col_stages_x(const vfft_real *src, size_t spitch, vfft_real *dst, size_t dpitch, int nrows,
                               size_t cnt, int s_lo, int s_hi, const int *Rst, const int *Lst,
                               vfft_il2p_fn const *fns, vfft_real *const *tabs, int reverse)
{
    if (s_lo >= s_hi)
        return;
    if (spitch == dpitch)
    {
        _il2d_col_stages2(src, dst, nrows, spitch, cnt, s_lo, s_hi, Rst, Lst, fns, tabs, reverse);
        return;
    }
    _il2d_col_stage_x(src, spitch, dst, dpitch, nrows, cnt, reverse ? s_hi - 1 : s_lo, Rst, Lst, fns, tabs);
    if (reverse)
        _il2d_col_stages2(dst, dst, nrows, dpitch, cnt, s_lo, s_hi - 1, Rst, Lst, fns, tabs, 1);
    else
        _il2d_col_stages2(dst, dst, nrows, dpitch, cnt, s_lo + 1, s_hi, Rst, Lst, fns, tabs, 0);
}

/*!
 * @brief Copies one row of w complex values, for the staging of the last stage in natural
 *        order.
 *
 * Why the last stage is staged. Its R output rows lie N1 / R rows apart, which is megabytes
 * on a large plane, and map to the same sets of the L1 and the L2: stored at their stride,
 * the R streams throw one another out line by line, and the pass is several times slower
 * than the scrambled pass on a plane past the caches. Staged, the last stage writes R rows
 * one after another into a block of its worker, and each row then leaves as one sequential
 * stream. Backward, each natural row is copied in sequentially before the stage reads it.
 * The kernels see the same values in the same order: the same bits as the stage at its
 * stride.
 *
 * A caller with stage = NULL runs the last stage at its stride: the walks that carry no
 * staging (the real plans, the 3D plans), and the threaded form whose race chose the stride
 * (nls=0). The rows of the staging lie stp complex values apart: the natural pass's own
 * pitch (VFFT_IL2D_NAT_PITCH, il/rank2/il2d_col.h), or the row itself.
 *
 * nt = 1 says that the row is finished, because its row plan already ran in the staging: it
 * is stored past the cache. Otherwise it is copied through the cache, and the row pass reads
 * it back from the L2.
 */
static void _il2d_row_stream(vfft_real *dst, const vfft_real *src, size_t w, int nt)
{
#ifdef VFFT_FLOAT
    if (nt)
        vfftf__copy(dst, src, 2 * w, 1); //! whole vectors past the cache where aligned
    else
        memcpy(dst, src, 2 * w * sizeof(vfft_real));
#else
    /* Two complex values in a store. The last value of an odd row goes alone: a store of four
     * doubles there would write the first element of the next row. */
    if (nt && (((uintptr_t)dst | (uintptr_t)src) & 31) == 0)
    {
        size_t q = 0;
#if defined(__AVX512F__)
        //! Four complex values in a store, where both rows lie on a 64-byte boundary.
        if ((((uintptr_t)dst | (uintptr_t)src) & 63) == 0)
            for (; q + 8 <= 2 * w; q += 8)
                _mm512_stream_pd(dst + q, _mm512_load_pd(src + q));
#endif
        for (; q + 4 <= 2 * w; q += 4)
            _mm256_stream_pd(dst + q, _mm256_load_pd(src + q));
        if (q < 2 * w)
            _mm_stream_pd(dst + q, _mm_load_pd(src + q));
    }
    else
        memcpy(dst, src, 2 * w * sizeof(vfft_real));
#endif
}
/*! Sends the R rows of a finished block from the staging to their natural rows,
 *  nrow0 + r nstride_rows, for the lanes [k_lo, k_lo + w). */
static void _il2d_nat_stage_out(const vfft_real *stage, vfft_real *dst, size_t nrow0,
                                size_t nstride_rows, int R, size_t rn, size_t k_lo, size_t w, size_t stp, int nt)
{
    int r;
    for (r = 0; r < R; r++)
        _il2d_row_stream(dst + 2 * ((nrow0 + (size_t)r * nstride_rows) * rn + k_lo),
                         stage + 2 * (size_t)r * stp, w, nt);
    if (nt) _mm_sfence();
}
/*! Sends a finished block to the rows (N1 - i) mod N1 of its natural rows
 *  i = nrow0 + r nstride_rows: the backward transform through the walk of the forward one.
 *  The inverse DFT along the column axis is the forward DFT with its output index negated,
 *  so a natural backward pass runs the shape and the kernels of the forward one, and only
 *  the addresses of this step differ. */
static void _il2d_nat_stage_out_rev(const vfft_real *stage, vfft_real *dst, size_t nrow0,
                                    size_t nstride_rows, int R, size_t rn, size_t k_lo, size_t w, size_t stp,
                                    int nt, size_t N1)
{
    int r;
    for (r = 0; r < R; r++)
    {
        const size_t i = nrow0 + (size_t)r * nstride_rows;
        const size_t j = i ? N1 - i : 0;
        _il2d_row_stream(dst + 2 * (j * rn + k_lo), stage + 2 * (size_t)r * stp, w, nt);
    }
    if (nt) _mm_sfence();
}
/*! Copies the R natural rows of a block into the staging, one row at a time. Mixing the
 *  streams of the rows, and prefetching the next row, change nothing here: this phase
 *  already reads the plane as fast as one core reads memory. */
static void _il2d_nat_stage_in(vfft_real *stage, const vfft_real *src, size_t nrow0,
                               size_t nstride_rows, int R, size_t rn, size_t k_lo, size_t w, size_t stp)
{
    int r;
    for (r = 0; r < R; r++)
        memcpy(stage + 2 * (size_t)r * stp,
               src + 2 * ((nrow0 + (size_t)r * nstride_rows) * rn + k_lo),
               2 * w * sizeof(vfft_real));
}
/*! Runs the last stage of block b through the staging, for the lanes [k_lo, k_lo + w). The
 *  rows of the plane before the last stage lie sp complex values apart, those of the
 *  staging stp, and those of the natural plane rn. */
static void _il2d_nat_leaf_block_st(const vfft_real *from, vfft_real *to, int N1, size_t rn, size_t sp,
                                    int Rl, vfft_il2p_fn fn, const int *perm, size_t b,
                                    size_t k_lo, size_t w, size_t stp, int reverse, vfft_real *stage)
{
    const size_t nstride_rows = (size_t)(N1 / Rl);
    const size_t coff = 2 * (b * (size_t)Rl * sp + k_lo);
    const size_t nrow0 = (size_t)perm[b * (size_t)Rl];
    if (!reverse)
    {
        fn(from + coff, NULL, stage, NULL, NULL, NULL, sp, 0, stp, 0, w);
        //! The rows run later: through the cache.
        _il2d_nat_stage_out(stage, to, nrow0, nstride_rows, Rl, rn, k_lo, w, stp, 0);
    }
    else
    {
        _il2d_nat_stage_in(stage, from, nrow0, nstride_rows, Rl, rn, k_lo, w, stp);
        fn(stage, NULL, to + coff, NULL, NULL, NULL, stp, 0, sp, 0, w);
    }
}
/*! Runs the last stage in natural order over the blocks [blo, bhi). Forward, it sends the R
 *  rows of block b from the plane before the last stage to the natural rows
 *  perm[b R] + r (N1 / R); backward, it gathers them back into that plane, in the scrambled
 *  order of the chain. The blocks own separate sets of natural rows, because perm is a
 *  one-to-one map: so any split of the blocks over threads gives the same bits as one
 *  thread. Forward, `from` is the scratch plane and `to` the destination; backward, `from`
 *  is the natural source and `to` the scratch. sp is the row pitch of the scratch (that of
 *  the natural plane is rn); the staging, where one is given, lies at sp as well. */
static void _il2d_nat_leaf_range(const vfft_real *from, vfft_real *to, int N1,
                                 size_t rn, size_t sp, int Rl, vfft_il2p_fn fn,
                                 const int *perm, size_t blo, size_t bhi,
                                 int reverse, vfft_real *stage)
{
    const size_t nstride = (size_t)(N1 / Rl) * rn;
    size_t b;
    if (stage)
    {
        for (b = blo; b < bhi; b++)
            _il2d_nat_leaf_block_st(from, to, N1, rn, sp, Rl, fn, perm, b, 0, rn, sp, reverse, stage);
        return;
    }
    for (b = blo; b < bhi; b++)
    {
        const size_t coff = 2 * b * (size_t)Rl * sp;
        const size_t noff = 2 * (size_t)perm[b * (size_t)Rl] * rn;
        if (!reverse)
            fn(from + coff, NULL, to + noff, NULL, NULL, NULL, sp, 0,
               nstride, 0, rn);
        else
            fn(from + noff, NULL, to + coff, NULL, NULL, NULL, nstride, 0,
               sp, 0, rn);
    }
}

/*! Runs the whole chain over the columns [k_lo, k_hi) only. The columns are independent in
 *  every stage, so this only limits the loops: the same bits as the whole pass. It is the
 *  unit of work of the threaded strips. */
static void _il2d_col_pass_range(const vfft_real *src, vfft_real *dst, int N1,
                                 size_t rn, size_t k_lo, size_t k_hi,
                                 int nst, const int *Rst, const int *Lst,
                                 vfft_il2p_fn const *fns,
                                 vfft_real *const *tabs, int reverse)
{
    int si;
    const size_t w = k_hi - k_lo;
    if (!w)
        return;
    for (si = 0; si < nst; si++)
    {
        const int s = reverse ? nst - 1 - si : si;
        const int R = Rst[s], D = Lst[s] / R;
        const vfft_real *s0 = (si == 0) ? src : dst;
        int b;
        //! A Rader stage at stage 0, over the lanes [k_lo, k_hi).
        if (s == 0 && !fns[0])
        {
            _il2d_rd0_hook((const void *)tabs[0], s0, rn, dst, rn, k_lo, k_lo, w, 0, (size_t)D);
            continue;
        }
        for (b = 0; b < N1 / Lst[s]; b++)
        {
            const size_t off = 2 * ((size_t)b * Lst[s] * rn + k_lo);
            if (D == 1)
                fns[s](s0 + off, NULL, dst + off, NULL, NULL, NULL,
                       rn, 0, rn, 0, w);
            else
                fns[s](s0 + off, NULL, dst + off, NULL, tabs[s], NULL,
                       (size_t)D * rn, rn, (size_t)D * rn, (size_t)D, w);
        }
    }
}

/*! Runs a scrambled chain over one strip [k, k + w) through a scratch with the pitch of the
 *  strip: the dense form that _il2d_col_pass_nat_strip is for a natural chain. The strip is
 *  copied into scr, with row pitch w, which fits the L2; the plain walk runs in place there;
 *  and the strip is copied back. The rows land where the walk in place puts them, and the
 *  kernels see the same values: the same bits as the walk on the plane. The two copies are
 *  the size of a strip. */
static void _il2d_col_pass_scr_strip(const vfft_real *src, vfft_real *dst, int N1, size_t rn, size_t k, size_t w,
                                     int nst, const int *Rst, const int *Lst, vfft_il2p_fn const *fns,
                                     vfft_real *const *tabs, int reverse, vfft_real *scr)
{
    size_t r;
    if (!w)
        return;
    for (r = 0; r < (size_t)N1; r++)
        memcpy(scr + 2 * r * w, src + 2 * (r * rn + k), 2 * w * sizeof(vfft_real));
    _il2d_col_pass_range(scr, scr, N1, w, 0, w, nst, Rst, Lst, fns, tabs, reverse);
    for (r = 0; r < (size_t)N1; r++)
        memcpy(dst + 2 * (r * rn + k), scr + 2 * r * w, 2 * w * sizeof(vfft_real));
}

//! Runs the whole chain over the plane in tiles of wc columns; wc = 0 or above rn is one tile.
static void _il2d_col_pass(const vfft_real *src, vfft_real *dst, int N1,
                           size_t rn, size_t wc, int nst, const int *Rst,
                           const int *Lst, vfft_il2p_fn const *fns,
                           vfft_real *const *tabs, int reverse)
{
    size_t k0;
    int si;
    if (wc == 0 || wc > rn)
        wc = rn;
    for (k0 = 0; k0 < rn; k0 += wc)
    {
        const size_t w = (rn - k0 < wc) ? rn - k0 : wc;
        for (si = 0; si < nst; si++)
        {
            const int s = reverse ? nst - 1 - si : si;
            const int R = Rst[s], D = Lst[s] / R;
            const vfft_real *s0 = (si == 0) ? src : dst;
            int b;
            //! A Rader stage at stage 0, over the lanes of the tile.
            if (s == 0 && !fns[0])
            {
                _il2d_rd0_hook((const void *)tabs[0], s0, rn, dst, rn, k0, k0, w, 0, (size_t)D);
                continue;
            }
            for (b = 0; b < N1 / Lst[s]; b++)
            {
                const size_t off = 2 * ((size_t)b * Lst[s] * rn + k0);
                if (D == 1)
                    fns[s](s0 + off, NULL, dst + off, NULL, NULL, NULL,
                           rn, 0, rn, 0, w);
                else
                    fns[s](s0 + off, NULL, dst + off, NULL, tabs[s], NULL,
                           (size_t)D * rn, rn, (size_t)D * rn, (size_t)D,
                           w);
            }
        }
    }
}

/*! Reads the chain that the environment forces, and nothing else. VFFT_IL2D_CHAIN="64.16",
 *  radices joined by dots with the product N1, is the way to set the chain by hand: it beats
 *  the wisdom store, and its result is never recorded. Returns 1 with Rs, nst, ff and fb
 *  filled; 0 when the variable is not set, or names a chain that is not valid, which is
 *  reported. On 0 the caller races, exactly as it would with no variable.
 *
 *  There is no chain by a rule to fall back on. A length with one candidate goes through
 *  the same race as any other, and is recorded. A race in which no candidate can be built
 *  has no chain: the axis takes the Bluestein, or the create refuses. */
static int _il2d_env_chain(int N1, int *Rs, vfft_il2p_fn *ff,
                           vfft_il2p_fn *fb, int *nst)
{
    const char *ce = vfft_dev_switch("VFFT_IL2D_CHAIN");
    const char *p;
    long prod = 1;
    int m = 0;
    if (!ce || !*ce)
        return 0;
    p = ce;
    while (*p && m < 8)
    {
        char *end;
        long r = strtol(p, &end, 10);
        if (end == p || r < 2)
            break;
        Rs[m++] = (int)r;
        prod *= r;
        p = (*end == '.') ? end + 1 : end;
        if (*end != '.' && *end != '\0')
            break;
        if (*end == '\0')
        {
            p = end;
            break;
        }
    }
    if (*p == '\0' && m > 0 && prod == N1 && _il2d_resolve(Rs, m, ff, fb))
    {
        *nst = m;
        return 1;
    }
    _vfft_warn("VFFT_IL2D_CHAIN=\"%s\" invalid for N1=%d "
               "(product/radix mismatch) -- ignored, the cell races",
               ce, N1);
    return 0;
}

/*! Builds the permutation of natural order: perm[j] is the natural row of row j in the
 *  scrambled order of the chain, which is a digit reversal in the mixed radices of the
 *  chain. Returns NULL when the result fails the two properties that the redirection of the
 *  last stage needs (see inside), or when memory runs out: the create then refuses, and
 *  never serves a wrong order. */
static int *_il2d_nat_perm(const int *Rs, int nst, int N1)
{
    /* Each stage leaves its digit in the same slot. Stage s puts the frequency digit
     * f_s = (f / prod_{u<s} R_u) mod R_s at the row weight D_s = L_s / R_s, so the row in
     * scrambled order is j = sum f_s D_s. The D_s are the nested weights of j in the mixed
     * radices, so inverting gives
     *     perm[j] = sum_s ((j / D_s) mod R_s) prod_{u<s} R_u.
     * The last stage (D = 1) gives (j mod R_last) (N1 / R_last): within a block of the last
     * stage, the natural rows are one stride apart. The redirection needs that, and it is
     * checked below, together with perm being one-to-one. */
    int *perm = (int *)vfft_plain_malloc((size_t)N1 * sizeof(int));
    int D[8], W[8];
    int s2, j, L = N1, w = 1;
    if (!perm || nst < 2 || nst > 8)
    {
        free(perm);
        return NULL;
    }
    for (s2 = 0; s2 < nst; s2++)
    {
        //! No radix at this stage, as for a Bluestein or a turned axis: no permutation.
        if (Rs[s2] <= 0)
        {
            free(perm);
            return NULL;
        }
        D[s2] = L / Rs[s2];
        W[s2] = w;
        w *= Rs[s2];
        L = D[s2];
    }
    for (j = 0; j < N1; j++)
    {
        int nat = 0;
        for (s2 = 0; s2 < nst; s2++)
            nat += ((j / D[s2]) % Rs[s2]) * W[s2];
        perm[j] = nat;
    }
    //! The two checks: the rows of a block one stride apart, and a one-to-one map.
    {
        const int Rl = Rs[nst - 1], stride = N1 / Rl;
        char *seen = (char *)vfft_plain_calloc((size_t)N1, 1);
        int ok = (seen != NULL);
        for (j = 0; j < N1 && ok; j++)
        {
            if (perm[j] != perm[j - j % Rl] + (j % Rl) * stride)
                ok = 0;
            else if (perm[j] < 0 || perm[j] >= N1 || seen[perm[j]])
                ok = 0;
            else
                seen[perm[j]] = 1;
        }
        free(seen);
        if (!ok)
        {
            free(perm);
            return NULL;
        }
    }
    return perm;
}

/*! The column pass in natural order, over the whole plane and without bands: the ordinary
 *  stages, with the last stage redirected. Forward, the last stage stores the rows of block
 *  b at perm[b R], with the output stride (N1 / R) rn. Backward, the Hermitian transpose
 *  with the last stage first, it gathers its legs from the natural positions through the
 *  input stride: the exact mirror. sp is the row pitch of the buffers that the pass owns,
 *  the plane before the last stage (scr) and the staging: rn, or the pitch of
 *  VFFT_IL2D_NAT_PITCH (il/rank2/il2d_col.h), the natural pass's own. */
static void _il2d_col_pass_nat(const vfft_real *src, vfft_real *dst, int N1,
                               size_t rn, size_t sp, int nst, const int *Rst,
                               const int *Lst, vfft_il2p_fn const *fns,
                               vfft_real *const *tabs, int reverse,
                               const int *perm, vfft_real *scr, vfft_real *stage)
{
    /* Forward: the stages 0 .. nst-2 run from src into scr (stage 0 moves the data out of
     * place, and the others work in place on scr); the last stage reads scr and sends its
     * rows to dst, at the output base perm[b R] with the stride (N1 / R) rn. Backward is the
     * mirror: the last stage gathers from the natural src into scr, in the scrambled order;
     * the middle stages run in place; and stage 0 writes from scr into dst. The kernels take
     * separate bases for input and output, so there is no copy pass anywhere. The redirected
     * stage never shares a plane with stages that still read it. The stage that moves
     * between the caller's plane and scr crosses the two pitches (_il2d_col_stage_x). */
    const int Rl = Rst[nst - 1];
    if (!reverse)
    {
        _il2d_col_stages_x(src, rn, scr, sp, N1, rn, 0, nst - 1, Rst, Lst, fns, tabs, 0);
        _il2d_nat_leaf_range(scr, dst, N1, rn, sp, Rl, fns[nst - 1], perm, 0,
                             (size_t)(N1 / Rl), 0, stage);
    }
    else
    {
        _il2d_nat_leaf_range(src, scr, N1, rn, sp, Rl, fns[nst - 1], perm, 0,
                             (size_t)(N1 / Rl), 1, stage);
        _il2d_col_stages2(scr, scr, N1, sp, rn, 1, nst - 1, Rst, Lst, fns, tabs, 1);
        _il2d_col_stage_x(scr, sp, dst, rn, N1, rn, 0, Rst, Lst, fns, tabs);
    }
}

/*! The natural pass over a range of columns [k_lo, k_hi): the strips of the threaded natural
 *  form. Every stage, the last one included, treats the columns independently, so a strip
 *  only limits the loops of _il2d_col_pass_nat: the same bases moved by 2 k_lo, and
 *  k_hi - k_lo lanes. The scratch plane is shared, but the columns are separate. */
static void _il2d_col_pass_nat_range(const vfft_real *src, vfft_real *dst,
                                     int N1, size_t rn, size_t k_lo,
                                     size_t k_hi, int nst, const int *Rst,
                                     const int *Lst,
                                     vfft_il2p_fn const *fns,
                                     vfft_real *const *tabs, int reverse,
                                     const int *perm, vfft_real *scr, vfft_real *stage)
{
    const int Rl = Rst[nst - 1];
    const size_t nstride = (size_t)(N1 / Rl) * rn;
    const size_t w = k_hi - k_lo;
    const int st = (stage != NULL);
    int s, b;
    if (!w)
        return;
    if (!reverse)
    {
        for (s = 0; s < nst - 1; s++)
        {
            const int R = Rst[s], D = Lst[s] / R;
            const vfft_real *s0 = (s == 0) ? src : scr;
            //! A Rader stage at stage 0, over the lanes of the strip.
            if (s == 0 && !fns[0])
            {
                _il2d_rd0_hook((const void *)tabs[0], s0, rn, scr, rn, k_lo, k_lo, w, 0, (size_t)D);
                continue;
            }
            for (b = 0; b < N1 / Lst[s]; b++)
            {
                const size_t off = 2 * ((size_t)b * Lst[s] * rn + k_lo);
                fns[s](s0 + off, NULL, scr + off, NULL, tabs[s], NULL,
                       (size_t)D * rn, rn, (size_t)D * rn, (size_t)D, w);
            }
        }
        for (b = 0; b < N1 / Rl; b++)
            if (st)
                _il2d_nat_leaf_block_st(scr, dst, N1, rn, rn, Rl, fns[nst - 1], perm, (size_t)b, k_lo, w, w, 0, stage);
            else
                fns[nst - 1](scr + 2 * ((size_t)b * Rl * rn + k_lo), NULL,
                             dst + 2 * ((size_t)perm[b * Rl] * rn + k_lo),
                             NULL, NULL, NULL, rn, 0, nstride, 0, w);
    }
    else
    {
        for (b = 0; b < N1 / Rl; b++)
            if (st)
                _il2d_nat_leaf_block_st(src, scr, N1, rn, rn, Rl, fns[nst - 1], perm, (size_t)b, k_lo, w, w, 1, stage);
            else
                fns[nst - 1](src + 2 * ((size_t)perm[b * Rl] * rn + k_lo),
                             NULL, scr + 2 * ((size_t)b * Rl * rn + k_lo),
                             NULL, NULL, NULL, nstride, 0, rn, 0, w);
        for (s = nst - 2; s >= 0; s--)
        {
            const int R = Rst[s], D = Lst[s] / R;
            vfft_real *out = (s == 0) ? dst : scr;
            //! A Rader stage at stage 0, backward, over the lanes of the strip.
            if (s == 0 && !fns[0])
            {
                _il2d_rd0_hook((const void *)tabs[0], scr, rn, out, rn, k_lo, k_lo, w, 0, (size_t)D);
                continue;
            }
            for (b = 0; b < N1 / Lst[s]; b++)
            {
                const size_t off = 2 * ((size_t)b * Lst[s] * rn + k_lo);
                fns[s](scr + off, NULL, out + off, NULL, tabs[s], NULL,
                       (size_t)D * rn, rn, (size_t)D * rn, (size_t)D, w);
            }
        }
    }
}

/*! Returns the row pitch of the dense strip scratch, in complex values, for a strip of w
 *  lanes: w, and one cache line more where a row of w complex values is a multiple of 512
 *  bytes. At such a pitch, the rows that a radix-8 stage touches, 8 rows apart, lie a
 *  multiple of 4 KB apart: one set of the L1, and the same low 12 bits of the address.
 *  Whether the stores to the scratch then stall the loads from the plane depends on where
 *  the two buffers happen to start, so the same strip runs fast or half again as slow from
 *  one placement to the next; with the line it is steadily faster. A narrower row keeps its
 *  pitch: there the line would cost a quarter or more of the scratch, and gains nothing.
 *  Every builder of a strip scratch sizes its rows for its widest strip and the line
 *  (_il2d_scr_cap; VFFT_IL_SCR_PAD, il/rank2/il2d_col.h, is one cache line). */
static inline size_t _il2d_scr_pitch(size_t w)
{
    return (w * 2 * sizeof(vfft_real)) % 512 == 0 ? w + VFFT_IL_SCR_PAD : w;
}
/*! Returns the complex values that a row of a strip scratch is sized for: every strip up to
 *  swcap lanes, at its pitch. */
static inline size_t _il2d_scr_cap(size_t swcap)
{
    return swcap + VFFT_IL_SCR_PAD;
}

/*! Fetches the cache lines of n reals from p on into the L1 data cache, ahead of their use.
 *  With own they are fetched for writing: a line that another core wrote last then arrives
 *  exclusive, where a line that is read first and written later crosses twice. */
static inline void _il2d_lines_fetch(const vfft_real *p, size_t n, int own)
{
#if defined(__GNUC__) || defined(__clang__)
    const char *c = (const char *)((uintptr_t)p & ~(uintptr_t)63), *e = (const char *)(p + n);
    if (own)
        for (; c < e; c += 64)
            __builtin_prefetch(c, 1, 3); //! PREFETCHW: every AVX2 CPU since Broadwell has it
    else
        for (; c < e; c += 64)
            __builtin_prefetch(c, 0, 3);
#else
    (void)p;
    (void)n;
    (void)own;
#endif
}
//! Fetches the columns [k, k + w) of R rows of a plane: row, row + step, row + 2 step, ...
static inline void _il2d_group_fetch(const vfft_real *plane, size_t rn, size_t k, size_t w,
                                     size_t row, size_t step, int R, int own)
{
    int r;
    for (r = 0; r < R; r++)
        _il2d_lines_fetch(plane + 2 * ((row + (size_t)r * step) * rn + k), 2 * w, own);
}

/*! Returns the reals of the staging of _il2d_digit_past, which serves every radix. */
static inline size_t _il2d_past_cap(void)
{
    size_t n = 0, v;
    int R;
    for (R = 2; R <= 64; R *= 2)
    {
        v = 2 * (size_t)R * _il2d_scr_cap(vfft_policy_il2d_past_run(R));
        if (v > n)
            n = v;
    }
    return n;
}
/*! Runs one digit of a stage over w columns, and stores its R rows past the cache. The rows are
 *  finished: this pass over the data does not read them again. The kernel puts a few columns of them
 *  into the staging, and each row goes on from there in whole lines. Stores of the kernel itself
 *  past the cache would open R lines at once, and a core has no buffers for so many.
 *
 *  The pitches are those of the kernel: the input rows lie is apart, the output rows os. tab is the
 *  table of this digit; NULL for a stage without twiddles. The caller issues the store fence. */
static void _il2d_digit_past(vfft_il2p_fn fn, const vfft_real *in, size_t is, const vfft_real *tab,
                             vfft_real *out, size_t os, int R, size_t w, vfft_real *stage)
{
    const size_t u = vfft_policy_il2d_past_run(R);
    size_t k, r;
    for (k = 0; k < w; k += u)
    {
        const size_t n = w - k < u ? w - k : u, sp = _il2d_scr_pitch(n);
        fn(in + 2 * k, NULL, stage, NULL, tab, NULL, is, 0, sp, tab != NULL, n);
        for (r = 0; r < (size_t)R; r++)
            _il2d_row_stream(out + 2 * (r * os + k), stage + 2 * r * sp, n, 1);
    }
}

/*! The natural pass over one strip [k, k + w), through a scratch with the pitch of the strip.
 *  scr is a dense block of N1 x w, with the row pitch sp = _il2d_scr_pitch(w), that stays in
 *  the L1 or the L2: the reordering happens in cache, and the strip is written back in
 *  natural order. It works in place, because every row of the strip is read into scr before
 *  any row of it is written. A stage kernel steps its input and its output by one pitch for
 *  each digit, so the change of pitch in stage 0, from rn to sp, is a loop over the digits
 *  here, with the table moved on by the records of one digit ((R - 1) records, in the layout
 *  of _il2d_build_tables). The middle stages run in place on scr, at the pitch sp. The last
 *  stage sends its rows from scr to dst (forward), or gathers them from src into scr
 *  (backward), through its separate strides. The kernels, the tables and the values are
 *  those of _il2d_col_pass_nat: the same bits. It needs nst >= 2.
 *
 *  With `ahead`, the rows of the plane that the next call of the kernel reads or writes, in
 *  stage 0 and in the last stage, are fetched before each call
 *  (vfft_policy_il2d_fetch_next); those that are written, before the first call as well.
 *
 *  With a staging, the stage that writes the plane stores past the cache (_il2d_digit_past; the
 *  caller issues the store fence). NULL: it stores through the cache. */
static void _il2d_col_pass_nat_strip(const vfft_real *src, vfft_real *dst, int N1,
                                     size_t rn, size_t k, size_t w, int nst,
                                     const int *Rst, const int *Lst,
                                     vfft_il2p_fn const *fns,
                                     vfft_real *const *tabs, int reverse,
                                     const int *perm, vfft_real *scr, int ahead, vfft_real *stage)
{
    const int Rl = Rst[nst - 1], nb = N1 / Rl, past = VFFT_POLICY_IL_PAST && stage;
    const size_t nstride = (size_t)nb * rn, sp = _il2d_scr_pitch(w);
    const int R0 = Rst[0], D0 = Lst[0] / R0;
    const size_t cx = 2 * sizeof(vfft_real);
    const int a0 = ahead && vfft_policy_il2d_fetch_next(R0, (size_t)D0 * rn * cx, rn * cx, w * cx); //! stage 0
    const int al = ahead && vfft_policy_il2d_fetch_next(Rl, nstride * cx, rn * cx, w * cx);         //! the last stage
    int s, b, d;
    if (!w)
        return;
    if (!reverse)
    {
        if (!fns[0]) //! a Rader stage: the lanes [k, k + w) into the strip
            _il2d_rd0_hook((const void *)tabs[0], src, rn, scr, sp, k, 0, w, 0, (size_t)D0);
        else
        for (b = 0; b < N1 / Lst[0]; b++)
            for (d = 0; d < D0; d++)
            {
                const size_t row = (size_t)b * Lst[0] + (size_t)d;
                if (a0 && d + 1 < D0)
                    _il2d_group_fetch(src, rn, k, w, row + 1, (size_t)D0, R0, 0);
                fns[0](src + 2 * (row * rn + k), NULL, scr + 2 * row * sp, NULL,
                       tabs[0] + (size_t)d * (R0 - 1) * VFFT_IL_T2CREC, NULL,
                       (size_t)D0 * rn, rn, (size_t)D0 * sp, 1, w);
            }
        for (s = 1; s < nst - 1; s++)
        {
            const int R = Rst[s], D = Lst[s] / R;
            for (b = 0; b < N1 / Lst[s]; b++)
            {
                const size_t off = 2 * (size_t)b * Lst[s] * sp;
                fns[s](scr + off, NULL, scr + off, NULL, tabs[s], NULL,
                       (size_t)D * sp, sp, (size_t)D * sp, (size_t)D, w);
            }
        }
        if (al && !past)
            _il2d_group_fetch(dst, rn, k, w, (size_t)perm[0], (size_t)nb, Rl, 1);
        for (b = 0; b < nb; b++)
        {
            if (past)
            {
                _il2d_digit_past(fns[nst - 1], scr + 2 * (size_t)b * Rl * sp, sp, NULL,
                                 dst + 2 * ((size_t)perm[b * Rl] * rn + k), nstride, Rl, w, stage);
                continue;
            }
            if (al && b + 1 < nb)
                _il2d_group_fetch(dst, rn, k, w, (size_t)perm[(b + 1) * Rl], (size_t)nb, Rl, 1);
            fns[nst - 1](scr + 2 * (size_t)b * Rl * sp, NULL,
                         dst + 2 * ((size_t)perm[b * Rl] * rn + k), NULL,
                         NULL, NULL, sp, 0, nstride, 0, w);
        }
    }
    else
    {
        for (b = 0; b < nb; b++)
        {
            if (al && b + 1 < nb)
                _il2d_group_fetch(src, rn, k, w, (size_t)perm[(b + 1) * Rl], (size_t)nb, Rl, 0);
            fns[nst - 1](src + 2 * ((size_t)perm[b * Rl] * rn + k), NULL,
                         scr + 2 * (size_t)b * Rl * sp, NULL, NULL, NULL,
                         nstride, 0, sp, 0, w);
        }
        for (s = nst - 2; s >= 1; s--)
        {
            const int R = Rst[s], D = Lst[s] / R;
            for (b = 0; b < N1 / Lst[s]; b++)
            {
                const size_t off = 2 * (size_t)b * Lst[s] * sp;
                fns[s](scr + off, NULL, scr + off, NULL, tabs[s], NULL,
                       (size_t)D * sp, sp, (size_t)D * sp, (size_t)D, w);
            }
        }
        if (!fns[0]) //! a Rader stage, backward: the strip to the lanes
            _il2d_rd0_hook((const void *)tabs[0], scr, sp, dst, rn, 0, k, w, 0, (size_t)D0);
        else
        for (b = 0; b < N1 / Lst[0]; b++)
            for (d = 0; d < D0; d++)
            {
                const size_t row = (size_t)b * Lst[0] + (size_t)d;
                if (past)
                {
                    _il2d_digit_past(fns[0], scr + 2 * row * sp, (size_t)D0 * sp, tabs[0] + (size_t)d * (R0 - 1) * VFFT_IL_T2CREC,
                                     dst + 2 * (row * rn + k), (size_t)D0 * rn, R0, w, stage);
                    continue;
                }
                if (a0 && d == 0)
                    _il2d_group_fetch(dst, rn, k, w, row, (size_t)D0, R0, 1);
                if (a0 && d + 1 < D0)
                    _il2d_group_fetch(dst, rn, k, w, row + 1, (size_t)D0, R0, 1);
                fns[0](scr + 2 * row * sp, NULL, dst + 2 * (row * rn + k), NULL,
                       tabs[0] + (size_t)d * (R0 - 1) * VFFT_IL_T2CREC, NULL,
                       (size_t)D0 * sp, sp, (size_t)D0 * rn, 1, w);
            }
    }
}

/*! The natural pass over one tile [k, k + w), forward. The columns of the tile are copied
 *  into a dense scratch of N1 x w, with row pitch w; every stage but the last runs in place
 *  there with the ordinary calls for a block, so the whole chain works in cache; and the
 *  last stage sends its rows from scr to the natural rows of dst. The plane is read once and
 *  written once, and there is no second plane: the natural pass through the plane before
 *  the last stage costs well over half again as much as the pass in place, once that plane
 *  and the scratch leave the L1. It works in place, because the tile is read whole before
 *  any row of it is written. The copy is the move that the strip form above folds into
 *  stage 0, at one kernel call for each row digit; here it is one vector loop, and stage 0
 *  keeps its one call for each block. The kernels, the tables and the values are those of
 *  _il2d_col_pass_nat: the same bits. It needs nst >= 2. */
static void _il2d_col_pass_nat_tile(const vfft_real *src, vfft_real *dst, int N1,
                                    size_t rn, size_t k, size_t w, int nst,
                                    const int *Rst, const int *Lst,
                                    vfft_il2p_fn const *fns,
                                    vfft_real *const *tabs, const int *perm,
                                    vfft_real *scr)
{
    const int Rl = Rst[nst - 1];
    const size_t nstride = (size_t)(N1 / Rl) * rn, w2 = 2 * w;
    int s, b, r;
    if (!w)
        return;
    for (r = 0; r < N1; r++)
    {
        const vfft_real *sp = src + 2 * ((size_t)r * rn + k);
        vfft_real *dp = scr + (size_t)r * w2;
        size_t q = 0;
#if defined(VFFT_FLOAT)
        vfftf__copy(dp, sp, w2, 0);
        q = w2;
#elif defined(__AVX2__)
#if defined(__AVX512F__)
        for (; q + 8 <= w2; q += 8)
            _mm512_storeu_pd(dp + q, _mm512_loadu_pd(sp + q));
#endif
        for (; q + 4 <= w2; q += 4)
            _mm256_storeu_pd(dp + q, _mm256_loadu_pd(sp + q));
        if (q < w2)
            _mm_storeu_pd(dp + q, _mm_loadu_pd(sp + q));
#else
        for (; q < w2; q++)
            dp[q] = sp[q];
#endif
    }
    for (s = 0; s < nst - 1; s++)
    {
        const int R = Rst[s], D = Lst[s] / R;
        //! A Rader stage at stage 0, in place on the dense tile.
        if (s == 0 && !fns[0])
        {
            _il2d_rd0_hook((const void *)tabs[0], scr, w, scr, w, 0, 0, w, 0, (size_t)D);
            continue;
        }
        for (b = 0; b < N1 / Lst[s]; b++)
        {
            const size_t off = 2 * (size_t)b * Lst[s] * w;
            fns[s](scr + off, NULL, scr + off, NULL, tabs[s], NULL,
                   (size_t)D * w, w, (size_t)D * w, (size_t)D, w);
        }
    }
    for (b = 0; b < N1 / Rl; b++)
        fns[nst - 1](scr + 2 * (size_t)b * Rl * w, NULL,
                     dst + 2 * ((size_t)perm[b * Rl] * rn + k), NULL,
                     NULL, NULL, w, 0, nstride, 0, w);
}

/* The Bluestein of the column axis. One implementation serves three users: a complex plan
 * whose N1 has no chain; the race between a chain and the Bluestein (both exist for an odd
 * N1 that has a chain); and the real plans, where rn is N2/2 + 1. The steps are linear over
 * the columns, for any number of them. */

static void _il2d_col_pass(const vfft_real *src, vfft_real *dst, int N1,
                           size_t rn, size_t wc, int nst, const int *Rst,
                           const int *Lst, vfft_il2p_fn const *fns,
                           vfft_real *const *tabs, int reverse);
static int _il2d_build_tables(int N1, int nst, const int *Rs, int *Ls,
                              vfft_real **tf, vfft_real **tb);
/*! The provider of the inner chain of the Bluestein. The create of a 2D plan and that of a
 *  3D plan set a function here that fills the column chain of length M from the wisdom
 *  store: the row of the (M, N2) chain, which is raced and recorded there when it is
 *  absent. With NULL, or a provider that gives nothing, there is no chain of M, and no rule
 *  makes one. It is set at the entry of each create, of which one runs at a time. The
 *  provider returns 1 with the chain, 0 for none, and -1 when memory ran out for the planes
 *  of its chain race, with the reason recorded. */
typedef int (*_il2d_blu_chain_fn)(int M, int *Rs, int *nst, char *forms,
                                  size_t fsz);
static _il2d_blu_chain_fn _il2d_blu_chain_hook = 0;

/*!
 * @brief Builds the Bluestein of a column axis into the caller's arrays: the chain of M, its
 *        tables, the chirps, the kernels of the convolution, and the scratch plane.
 *
 * rn is the width of a row of the plane in complex values: N2, or N2/2 + 1 for a real plan.
 * M is found in 64 bits: an M that does not fit an int has no chain, because no column chain
 * is that long.
 *
 * @return M, above 0; or 0. With oom given, *oom = 1 says that the 0 means that memory ran
 *         out (for the planes of the inner chain race, the tables of the chain of M, or the
 *         chirps, the kernels and the scratch; the reason is recorded), so that the caller
 *         refuses with that cause and does not read it as "no Bluestein".
 */
static int _il2d_blu_build(int N1, size_t rn, int *Rs, int *Ls,
                           vfft_il2p_fn *ff, vfft_il2p_fn *fb,
                           vfft_real **tf, vfft_real **tb, int *nst,
                           vfft_real **chf, vfft_real **chb, vfft_real **kf,
                           vfft_real **kb, vfft_real **scr, int *oom)
{
    int M, s2, ok = 0, served = 0, hk = 0;
    long long Mll = 16;
    vfft_real *za = NULL, *zb2 = NULL;
    char forms[64] = "";
    *chf = *chb = *kf = *kb = *scr = NULL;
    if (oom) *oom = 0;
    /* The products of this method are written for double vectors alone (_il2d_row_cmul). In the
     * float library an axis without a chain takes the turned pass (il2d_turned_f32.h). */
    if (VFFT_CX_BYTES == 8)
        return 0;
    while (Mll < 2LL * N1 - 1)
        Mll <<= 1;
    if (Mll > INT_MAX)
        return 0;
    M = (int)Mll;
    if (_il2d_blu_chain_hook)
        hk = _il2d_blu_chain_hook(M, Rs, nst, forms, sizeof forms);
    //! The inner chain race ran out of memory; its reason is recorded.
    if (hk < 0)
    {
        if (oom) *oom = 1;
        return 0;
    }
    if (hk)
        served = _il2d_resolve(Rs, *nst, ff, fb) && //! checked like any other chain
                 _il2d_apply_forms(Rs, *nst, forms, ff, fb);
    if (!served)
        return 0;                                   //! no provider, or no chain from it
    //! The chain of M is a power of two, with no Rader stage: only an allocation can fail.
    if (_il2d_build_tables(M, *nst, Rs, Ls, tf, tb))
    {
        if (oom) *oom = 1;
        _vfft_warn("vfft_create: IL column pass %dx%zu: out of memory (the Bluestein column route's tables at M=%d)",
                   N1, rn, M);
        return 0;
    }
    *chf = (vfft_real *)vfft_aligned_alloc(2 * (size_t)N1 * sizeof(vfft_real));
    *chb = (vfft_real *)vfft_aligned_alloc(2 * (size_t)N1 * sizeof(vfft_real));
    *kf = (vfft_real *)vfft_aligned_alloc(2 * (size_t)M * sizeof(vfft_real));
    *kb = (vfft_real *)vfft_aligned_alloc(2 * (size_t)M * sizeof(vfft_real));
    *scr = (vfft_real *)vfft_aligned_alloc(2 * (size_t)M * rn * sizeof(vfft_real));
    za = (vfft_real *)vfft_aligned_calloc(2 * (size_t)M, sizeof(vfft_real));
    zb2 = (vfft_real *)vfft_aligned_alloc(2 * (size_t)M * sizeof(vfft_real));
    if (*chf && *chb && *kf && *kb && *scr && za && zb2)
    {
        int r, d2;
        for (r = 0; r < N1; r++)
        {
            const long long m2 = ((long long)r * r) % (2LL * N1);
            double c, s; //! the angle is -pi m2 / N1 = -2 pi m2 / (2 N1): its sine is -s
            vfft_cs2pi_exact(m2, 2LL * N1, &c, &s);
            (*chf)[2 * r] = c;
            (*chf)[2 * r + 1] = -s;
            (*chb)[2 * r] = c;
            (*chb)[2 * r + 1] = s;
        }
        for (d2 = 0; d2 < 2; d2++)
        {
            const vfft_real *ch = d2 ? *chb : *chf;
            vfft_real *kern = d2 ? *kb : *kf;
            const double inv = 1.0 / (double)M;
            memset(za, 0, 2 * (size_t)M * sizeof(vfft_real));
            za[0] = ch[0];
            za[1] = -ch[1];
            for (r = 1; r < N1; r++)
            {
                za[2 * r] = ch[2 * r];
                za[2 * r + 1] = -ch[2 * r + 1];
                za[2 * (M - r)] = ch[2 * r];
                za[2 * (M - r) + 1] = -ch[2 * r + 1];
            }
            _il2d_col_pass(za, zb2, M, 1, 1, *nst, Rs, Ls, ff, tf, 0);
            for (s2 = 0; s2 < 2 * M; s2++)
                kern[s2] = zb2[s2] * inv;
        }
        ok = 1;
    }
    vfft_aligned_free(za);
    vfft_aligned_free(zb2);
    //! The chirps, the kernels or the scratch of M x rn could not be allocated.
    if (!ok)
    {
        if (oom) *oom = 1;
        _vfft_warn("vfft_create: IL column pass %dx%zu: out of memory (the Bluestein column route at M=%d needs %.1f MB)",
                   N1, rn, M, (2.0 * (double)M * (double)rn + 4.0 * (double)M + 4.0 * (double)N1) * sizeof(vfft_real) / 1048576.0);
        vfft_aligned_free(*chf); vfft_aligned_free(*chb); vfft_aligned_free(*kf); vfft_aligned_free(*kb); vfft_aligned_free(*scr);
        *chf = *chb = *kf = *kb = *scr = NULL;
        for (s2 = 0; s2 < *nst; s2++)
        {
            vfft_aligned_free(tf[s2]); tf[s2] = NULL;
            vfft_aligned_free(tb[s2]); tb[s2] = NULL;
        }
        return 0;
    }
    return M;
}

/*! Runs the Bluestein over a window of columns [c0, c1) of a plane of rn columns. Every step
 *  works on each column alone: the products with the chirp and with the kernel go row by
 *  row over the columns, and the column passes of the chain of M take a range of columns.
 *  So a window is a unit of work of its own, and the windows share scr without overlap: the
 *  threaded column walk splits the plane into them. */
static void _il2d_blu_cols_range(const vfft_real *src, vfft_real *dst, int N1,
                                 size_t rn, size_t c0, size_t c1, int M,
                                 int nst, const int *Rs, const int *Ls,
                                 vfft_il2p_fn const *ff,
                                 vfft_il2p_fn const *fb,
                                 vfft_real *const *tf, vfft_real *const *tb,
                                 const vfft_real *ch, const vfft_real *kn,
                                 vfft_real *scr)
{
    const size_t wc = c1 - c0;
    long r2;
    if (c1 <= c0) return;
    for (r2 = N1; r2 < M; r2++) //! the rows of zeros, for this window
        memset(scr + 2 * ((size_t)r2 * rn + c0), 0, 2 * wc * sizeof(vfft_real));
    for (r2 = 0; r2 < N1; r2++)
        _il2d_row_cmul(scr + 2 * ((size_t)r2 * rn + c0),
                       src + 2 * ((size_t)r2 * rn + c0), ch[2 * r2],
                       ch[2 * r2 + 1], wc);
    _il2d_col_pass_range(scr, scr, M, rn, c0, c1, nst, Rs, Ls, ff, tf, 0);
    for (r2 = 0; r2 < M; r2++)
        _il2d_row_cmul(scr + 2 * ((size_t)r2 * rn + c0),
                       scr + 2 * ((size_t)r2 * rn + c0), kn[2 * r2],
                       kn[2 * r2 + 1], wc);
    _il2d_col_pass_range(scr, scr, M, rn, c0, c1, nst, Rs, Ls, fb, tb, 1);
    for (r2 = 0; r2 < N1; r2++)
        _il2d_row_cmul(dst + 2 * ((size_t)r2 * rn + c0),
                       scr + 2 * ((size_t)r2 * rn + c0), ch[2 * r2],
                       ch[2 * r2 + 1], wc);
}

/*! Runs the Bluestein of the column axis over a plane of N1 x rn. The branches of an execute
 *  and the race both call this. For the inverse transform, the caller passes the conjugate
 *  chirp and kernel. src and dst may be the same. */
static void _il2d_blu_cols(const vfft_real *src, vfft_real *dst, int N1,
                           size_t rn, int M, int nst, const int *Rs,
                           const int *Ls, vfft_il2p_fn const *ff,
                           vfft_il2p_fn const *fb, vfft_real *const *tf,
                           vfft_real *const *tb, const vfft_real *ch,
                           const vfft_real *kn, vfft_real *scr)
{
    _il2d_blu_cols_range(src, dst, N1, rn, 0, rn, M, nst, Rs, Ls, ff, fb,
                         tf, tb, ch, kn, scr);
}

//! Builds the twiddle tables of a chain: see its declaration above. Returns 0, or -1.
static int _il2d_build_tables(int N1, int nst, const int *Rs, int *Ls,
                              vfft_real **tf, vfft_real **tb)
{
    int s, L = N1;
    for (s = 0; s < nst; s++)
        tf[s] = tb[s] = NULL;
    for (s = 0; s < nst; s++)
    {
        const int R = Rs[s], D = L / R;
        Ls[s] = L;
        /* A Rader stage carries its own twiddles. Where a column pass is being built, its slots
         * take the direction tags of the engine, which are blocks of this set of tables.
         * Elsewhere, as for the nested inner chain of the 1D engine or the inner chain of a
         * column engine itself, the stage runs through its nested engine, with NULL slots. */
        if (s == 0 && VFFT_IL2D_RADER_RADIX(R))
        {
            int none = 0;
            tf[s] = _il2d_rd0_tag_hook ? (vfft_real *)_il2d_rd0_tag_hook(N1, R, 0, &none) : NULL;
            tb[s] = _il2d_rd0_tag_hook ? (vfft_real *)_il2d_rd0_tag_hook(N1, R, 1, &none) : NULL;
            if (none)
                goto oom;
            L /= R;
            continue;
        }
        if (D > 1) //! the last stage has no table
        {
            //! One record for each digit d and leg r (il/isa/il_isa.h), over the span L.
            tf[s] = (vfft_real *)vfft_aligned_alloc(vfft_il_t2c_doubles((size_t)D, R) * sizeof(vfft_real));
            tb[s] = (vfft_real *)vfft_aligned_alloc(vfft_il_t2c_doubles((size_t)D, R) * sizeof(vfft_real));
            if (!tf[s] || !tb[s])
                goto oom;
            vfft_il_t2c_fill(tf[s], (size_t)D, R, (size_t)L, NULL, NULL, 0);
            vfft_il_t2c_fill(tb[s], (size_t)D, R, (size_t)L, NULL, NULL, 1); //! the conjugate
        }
        L /= R;
    }
    return 0;
oom:
    //! No caller holds the tables of half a chain.
    for (s = 0; s < nst; s++)
    {
        vfft_aligned_free(tf[s]);
        vfft_aligned_free(tb[s]);
        tf[s] = tb[s] = NULL;
    }
    return -1;
}

#endif // VFFT_TRANSFORMS_FFT2D_IL2D_COLS_H
