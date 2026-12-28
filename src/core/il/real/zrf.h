/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/*!
 * @file zrf.h
 * @brief The real flat chain: the real transform of an odd N on the stages of the complex flat
 *        chain, with real input that is never widened to complex.
 *
 * The first stage of the flat chain (il/rank1/il_flatdit.h) transforms across the most
 * significant digit: R0 legs, D0 = N/R0 apart, on D0 contiguous columns. On real input that
 * stage is the real DFT of R0 points of each column, and its output is Hermitian in the
 * digit p: only p = 0 .. h exist, with h = (R0 - 1)/2.
 * @verbatim
 *   digit 0   a real run of D0: the same problem, R0 times smaller. It goes down one
 *             level, with the next radix of the chain for its first stage, until the run
 *             has a one-kernel real transform (il/real/zrm.h), which writes its bins
 *             straight to their natural places, N/run apart
 *   digit p   (1 .. h) a complex run of D0: exactly the state of the complex flat chain
 *             after its own first stage, for block p. The stages 1 and on of the complex
 *             plan run on the blocks 1 .. h as they are (a contiguous range of the units
 *             of every stage), in scrambled order, in place on the plane of the level
 * @endverbatim
 * Two kinds of kernels belong to this engine (codelets/zil/<isa>/real/flat):
 * @verbatim
 *   r1c      the first stage of a level: real legs in; digit 0 as reals at plane[k], and
 *            digit p as complex values in block p of the complex plane (at p D + k). So
 *            no pointer is shifted and no block is copied. The plane of a level is
 *            (R + 1) D doubles; the second half of block 0 is unused
 *   t2csgh   the last stage: the kernel t2csgn, which loops over the groups itself, with
 *            a Hermitian store. Block p holds the bins that are congruent to p mod R0;
 *            R2C wants the bins 0 .. N/2, with a bin f above N/2 as the conjugate at
 *            N - f. The legs of the stage are the bins of one block (leg l is the natural
 *            base plus l Nj/Rl, scaled by N/Nj to the bins of the caller). So the kernel
 *            writes the legs below Rl/2 to their places, the legs above Rl/2 conjugated
 *            at the mirror, and the middle leg by its bin: straight into the half
 *            spectrum, with no pass that reorders. Backward, t2csght reads the half
 *            spectrum in the same way, into the order of the blocks of the plane (the
 *            transposed first stage of scrambled order)
 * @endverbatim
 * Every stage works on (N - D0)/2 complex values, where the complex transform of the widened
 * input works on N.
 *
 * The tiles are those of the complex flat chain, and its check decides which widths can be
 * used. A level with a tile width runs its stages from the cut on tile by tile (one block of
 * the stage at the cut at a time), so that the stages of a tile find it in the L1. The plan
 * is given a budget for the width, and each level takes the widest span of a stage that
 * fits in it. A tile holds the bins that are congruent to Q modulo P, where Q is the index
 * of its slow digits and P the count of the tiles of the whole plane: bins spread evenly
 * over the half spectrum, with its direct legs at the residue Q and its mirrored legs at the
 * residue P - Q. The tiles are walked in ascending min(Q, P - Q). So consecutive tiles fill
 * the same output lines while those are still in the cache, and a contiguous range of the
 * walk has a contiguous set of residues: the workers of the threaded form
 * (il/real/zrf_mt.h) write separate lines.
 *
 * Both placements are one sequence. R2C: the first stage of the first level reads the whole
 * input before any last stage writes. C2R: every level has read the spectrum before the
 * first-stage kernel of the first level writes the output. Without normalization:
 * c2r(r2c(x)) = N x.
 *
 * The plan is given the chain, the switch of the kernel form msz, and the budget of the tile
 * width. The race of an odd length tries them at create, and records eng=zrf
 * (il/real/odd_build.h, il/wisdom/wisdom2_real_il.h). The level at which the one-kernel real
 * transform takes over follows from the chain: the first run that has such a kernel. The
 * threaded forms are in il/real/zrf_mt.h.
 */
#ifndef VFFT_ZRF_H
#define VFFT_ZRF_H

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <immintrin.h>

#include "il_flatdit.h" // the complex flat chain: plan, create, lists of calls, execute
#include "zrm.h"        // the one-kernel real transform: the last level

#define VFFT_ZRF_MAX_LV VFFT_ILFD_MAX_K

//! Returns the kernel of the first stage of a level (r1c) at radix R, or 0 when there is none.
static inline vfft_il2p_fn vfft_zrf_leaf_fn(int R, int bwd)
{
    switch (R)
    {
#if defined(VFFT_IL_R1C_PAIR_RADICES)
#define C(R_) case R_: return bwd ? VFFT_IL_SYM(radix##R_##_z_r1c_bwd) : VFFT_IL_SYM(radix##R_##_z_r1c_fwd);
    VFFT_IL_R1C_PAIR_RADICES(C)
#undef C
#endif
    default: (void)bwd; return 0;
    }
}
//! Returns the kernel of the Hermitian last stage at radix R: t2csgh forward, t2csght backward.
static inline vfft_il2p_fn vfft_zrf_last_fn(int R, int bwd)
{
    switch (R)
    {
#if defined(VFFT_IL_T2CSGH_FWD_RADICES) && defined(VFFT_IL_T2CSGHT_BWD_RADICES)
#define C(R_) case R_: return bwd ? VFFT_IL_SYM(radix##R_##_z_t2csght_bwd) : VFFT_IL_SYM(radix##R_##_z_t2csgh_fwd);
    VFFT_IL_T2CSGH_FWD_RADICES(C)
#undef C
#endif
    default: (void)bwd; return 0;
    }
}

/*! One level: a real run of Nj = R D through its first stage, and then the complex stages on
 *  the blocks 1 .. h of its plane, the last of them into the half spectrum. */
typedef struct {
    int R, h, ns;         //!< the radix of the first stage, its digits 1 .. h, the complex stages
    size_t Nj, D;
    vfft_il2p_fn lf, lb;  //!< r1c, forward and backward
    vfft_ilfd_plan_t *fd; //!< the complex flat chain of Nj, scrambled: its tables and calls
    /*! The calls of its stages on the plane of the level: cf in the order of the stages, and ct
     *  the transposed backward ones in their order. A wide call is cut to the blocks 1 .. h,
     *  and runs once (t = 1). A tiled call is the call of the complex plan for one tile, and
     *  runs for each tile t of [t0, t1). nwide is the count of the leading wide calls of the
     *  forward list (all of them, without tiles); the first ns - nwide calls of the backward
     *  list are the tiled ones. cf[ns-1] and ct[0] are the Hermitian last stage: their
     *  spectrum side is the buffer of the caller, addressed through hb, and the base of the
     *  mirror is passed at the call (_zrf_call_herm). */
    vfft_ilfd_call_t cf[VFFT_ILFD_MAX_K], ct[VFFT_ILFD_MAX_K];
    int nwide;
    /*! The tile width, in complex values (0: no tiles), and the tiles of the blocks 1 .. h, in
     *  the numbering of the tiles of the whole plane. */
    size_t tw, t0, t1;
    double *t2;           //!< a tail form at stage 1: the group bases of block 1, then conjugated
    double *plane;        //!< (R + 1) D doubles
    size_t *hb;           //!< last stage: the natural base of each block, in the caller's bins
    uint32_t *tord;       //!< the tiles of [t0, t1) as walked: ascending min(Q, P - Q)
    size_t n2;            //!< 2N: the base of the mirror, in doubles from the caller's buffer
} _zrf_level_t;

//! The plan of the real flat chain.
typedef struct vfft_zrf_s {
    int N, K, J;          //!< J levels, and then the one-kernel real transform
    int R[VFFT_ILFD_MAX_K];
    int nomsz;            //!< 1: the kernel form msz is off (given to the plan)
    int tile;             //!< the budget of the tile width, in complex values; 0: no tiles
    /*! The threaded form (il/real/zrf_mt.h): 1 first level, 2 levels; set for mt_t threads. It
     *  is raced at the thread count of the plan, and recorded on the row of the threaded plan. */
    int mt, mt_t;
    int mt_lv;            //!< its threaded levels, the leading ones; the rest run serial
    //! For each worker and each threaded level: its range of the walk.
    size_t mt_lo[64][VFFT_ZRF_MAX_LV], mt_hi[64][VFFT_ZRF_MAX_LV];
    _zrf_level_t lv[VFFT_ZRF_MAX_LV];
    vfft_oop11_fn mf, mb; //!< the one-kernel real transform of the last run
    size_t NJ, MJ;        //!< its length, and the stride of its bins, N / NJ
} vfft_zrf_plan_t;

//! Frees the plan.
static inline void vfft_zrf_destroy(vfft_zrf_plan_t *p)
{
    int j;
    if (!p) return;
    for (j = 0; j < VFFT_ZRF_MAX_LV; j++)
    {
        vfft_ilfd_destroy(p->lv[j].fd);
        vfft_aligned_free(p->lv[j].t2);
        vfft_aligned_free(p->lv[j].plane);
        free(p->lv[j].hb);
        free(p->lv[j].tord);
    }
    free(p);
}

//! Points a call of the complex plan at the plane of the level, which is passed as zin and zout.
static inline void _zrf_rebase_rec(vfft_ilfd_call_t *c)
{
    if (c->in_sel != _ILFD_NUL) c->in_sel = _ILFD_ZIN;
    c->out_sel = _ILFD_ZOUT;
}

/*! Cuts a call of a stage of the complex plan to the blocks of the first digit 1 .. h; the
 *  call then runs with t = 1, which moves its bases past block 0. bpt is the count of the
 *  blocks of the stage for one first digit. A tail form at stage 1 packs the R0 blocks of
 *  its one group into lanes: there the cut is a range of columns (count = h, from block 1),
 *  and the group bases become those of block 1 (t2one); the stream of the pairs is relative
 *  to the first column, and stays. Returns 0 for a call that cannot be cut. */
static inline int _zrf_range_rec(const vfft_ilfd_plan_t *p, int s, size_t h, const double *t2one,
                                 vfft_ilfd_call_t *c)
{
    const size_t bpt = p->nblk[s] / (size_t)p->R[0];
    const size_t recs = (size_t)(p->R[s] - 1) * VFFT_IL_TWREC;
    const size_t w = 2 * p->D[0]; //! one block of the first digit, in doubles
    _zrf_rebase_rec(c);
    c->in_tstep = c->out_tstep = c->tw_tstep = c->t2_tstep = c->a1_tstep = c->g_tstep = 0;
    if (c->op == _ILFD_ONE)
    {
        //! t2csgn: it reads by the relative group, and writes by the table of absolute bases.
        if (c->a1)
        {
            if (s == 1) { c->count = h; c->Gs = 1; c->in_tstep = c->out_tstep = w; c->t2 = t2one; }
            else
            {
                const size_t gpt = bpt / c->count;
                c->Gs = h * gpt; c->in_tstep = w; c->a1_tstep = gpt * c->count; c->t2_tstep = gpt * (size_t)p->t2nb[s] * VFFT_IL_TWREC;
            }
        }
        //! The other forms: msz (it has no input pointer), and t2cp.
        else if (c->in_sel == _ILFD_NUL) { c->Gs = h * bpt; c->out_tstep = w; c->tw_tstep = bpt * recs; }
        else { c->OGs = h * bpt; c->in_tstep = c->out_tstep = w; c->tw_tstep = bpt * (size_t)(p->R[s] - 1) * VFFT_IL_T2CREC; }
        return 1;
    }
    if (c->op == _ILFD_COL)
    {
        if (s == 1) { c->count = h; c->ngrp = 1; c->in_tstep = c->out_tstep = w; c->t2 = t2one; c->t2_step = 0; }
        else { const size_t gpt = bpt / c->G; c->ngrp = h * gpt; c->g_tstep = gpt; }
        return 1;
    }
    return 0; //! a last stage redirected block by block: natural order only
}

//! Writes the chain as text: "9.9.5".
static inline void vfft_zrf_chain_str(const int *R, int K, char *buf, size_t n)
{
    size_t off = 0;
    int s;
    if (n) buf[0] = 0;
    for (s = 0; s < K && off + 1 < n; s++)
    {
        const int r = snprintf(buf + off, n - off, "%s%d", s ? "." : "", R[s]);
        if (r < 0) break;
        off += (size_t)r;
    }
}

/*! Creates the plan from a chain (N is the product, every radix odd), the switch of the form
 *  msz and the budget of the tile width. Returns NULL when a level has no kernel for its
 *  first stage, when a complex stage has no transposed kernel, when the last stage is not
 *  the kernel that loops over its groups, or when N itself is a length of the one-kernel
 *  real transform: the first level has to be a level of the chain. */
static inline vfft_zrf_plan_t *vfft_zrf_create(int N, const int *R, int K, int nomsz, int tile)
{
    vfft_zrf_plan_t *p;
    long prod = 1;
    size_t Nj;
    int s, j;
    if (N < 9 || !(N & 1) || K < 2 || K > VFFT_ILFD_MAX_K) return 0;
    for (s = 0; s < K; s++) { if (R[s] < 3 || !(R[s] & 1)) return 0; prod *= R[s]; }
    if (prod != (long)N) return 0;
    p = (vfft_zrf_plan_t *)vfft_plain_calloc(1, sizeof *p);
    if (!p) return 0;
    p->N = N; p->K = K; p->nomsz = nomsz != 0; p->tile = tile > 0 ? tile : 0;
    for (s = 0; s < K; s++) p->R[s] = R[s];
    Nj = (size_t)N;
    for (j = 0; j < K; j++)
    {
        _zrf_level_t *lv = &p->lv[j];
        vfft_ilfd_plan_t *fd;
        const int Kj = K - j;
        if (j >= 1 && Nj <= (size_t)VFFT_ZRM_MAX_N && vfft_zrm_fn((int)Nj, 0) && vfft_zrm_fn((int)Nj, 1)) break;
        if (Kj < 2) { vfft_zrf_destroy(p); return 0; }
        lv->R = R[j]; lv->h = R[j] / 2; lv->Nj = Nj; lv->D = Nj / (size_t)R[j]; lv->ns = Kj - 1;
        lv->n2 = 2 * (size_t)N;
        lv->lf = vfft_zrf_leaf_fn(R[j], 0);
        lv->lb = vfft_zrf_leaf_fn(R[j], 1);
        if (!lv->lf || !lv->lb) { vfft_zrf_destroy(p); return 0; }
        fd = lv->fd = vfft_ilfd_create_chain((int)Nj, R + j, Kj);
        if (!fd || !fd->bwd_ok || !fd->scr_ok) { vfft_zrf_destroy(p); return 0; }
        fd->scr = 1;
        if (nomsz) for (s = 0; s < Kj; s++) fd->msz[s] = 0;
        vfft_ilfd_bind(fd);
        vfft_apart_free(fd->stg); //! the stages run on the plane of the level
        fd->stg = 0;
        //! The widest span of a stage within the budget; the spans shrink from stage to stage.
        if (p->tile > 0)
        {
            for (s = 1; s <= Kj - 2; s++)
                if (!fd->tail[s] && (long)fd->R[s] * (long)fd->D[s] <= (long)p->tile)
                {
                    vfft_ilfd_apply_tw(fd, (int)((long)fd->R[s] * (long)fd->D[s]));
                    break;
                }
        }
        /* The group bases of block 1 at stage 1: w^Q with Q = 1, modulus Nj / D_1. They are
         * broadcast records of VFFT_IL_TWREC doubles, [c x VW][-s, +s, ..], as the group bases
         * of the flat chain are (il/rank1/il_flatdit.h). */
        if (fd->tail[1] && !fd->msz[1])
        {
            const size_t L = Nj / fd->D[1];
            const int nb = fd->t2nb[1];
            int b[VFFT_IL_GEN2_MAX_BASES], t, lane;
            double c, sn;
            (void)vfft_il2p_gen2_bases(fd->R[1], b);
            lv->t2 = (double *)vfft_aligned_alloc((size_t)nb * 2 * VFFT_IL_TWREC * sizeof(double));
            if (!lv->t2) { vfft_zrf_destroy(p); return 0; }
            //! Base t: w^(b[t]); the forward records first, and the conjugates after them.
            for (t = 0; t < nb; t++)
            {
                double *rf = lv->t2 + t * VFFT_IL_TWREC, *rb = lv->t2 + (nb + t) * VFFT_IL_TWREC;
                vfft_cs2pi_exact((long long)((size_t)b[t] % L), (long long)L, &c, &sn);
                sn = -sn;
                for (lane = 0; lane < VFFT_IL_VW; lane++)
                {
                    rf[lane] = c; rf[VFFT_IL_VW + lane] = (lane & 1) ? sn : -sn;
                    rb[lane] = c; rb[VFFT_IL_VW + lane] = (lane & 1) ? -sn : sn;
                }
            }
        }
        lv->tw = fd->tw > 0 ? (size_t)fd->tw : 0;
        lv->nwide = lv->tw ? fd->tcut - 1 : lv->ns;
        for (s = 1; s < Kj; s++)
        {
            vfft_ilfd_call_t *cf = &lv->cf[s - 1], *ct = &lv->ct[Kj - 1 - s];
            *cf = fd->cf[s];
            *ct = fd->ct[Kj - 1 - s];
            //! From the cut on: the calls of the complex plan for one tile.
            if (lv->tw && s >= fd->tcut) { _zrf_rebase_rec(cf); _zrf_rebase_rec(ct); continue; }
            if (!_zrf_range_rec(fd, s, (size_t)lv->h, lv->t2, cf) ||
                !_zrf_range_rec(fd, s, (size_t)lv->h, lv->t2 ? lv->t2 + VFFT_IL_TWREC * fd->t2nb[1] : 0, ct))
            { vfft_zrf_destroy(p); return 0; }
        }
        /* The Hermitian last stage: the calls of the kernel that loops over its groups, with
         * their spectrum side made absolute: the table of bases scaled to the bins of the
         * caller, with the stride of the legs and the pitch of the columns there (bin f of a
         * level is bin M f of the transform, M = N/Nj). The mirror is passed at the call. */
        {
            const int sl = Kj - 1;
            const size_t Rl = (size_t)fd->R[sl], nb = fd->nblk[sl], M = (size_t)N / Nj, nst = Nj / Rl;
            vfft_ilfd_call_t *cf = &lv->cf[sl - 1], *ct = &lv->ct[0];
            size_t W = 1, b;
            int q;
            for (q = 0; q < sl - 1; q++) W *= (size_t)fd->R[q]; //! the weight of digit sl - 1
            if (!fd->gl[sl] || cf->op != _ILFD_ONE || !cf->a1 || ct->op != _ILFD_ONE || !ct->a1)
            { vfft_zrf_destroy(p); return 0; }
            cf->fn = vfft_zrf_last_fn((int)Rl, 0);
            ct->fn = vfft_zrf_last_fn((int)Rl, 1);
            if (!cf->fn || !ct->fn) { vfft_zrf_destroy(p); return 0; }
            lv->hb = (size_t *)vfft_plain_malloc(nb * sizeof(size_t));
            if (!lv->hb) { vfft_zrf_destroy(p); return 0; }
            for (b = 0; b < nb; b++) lv->hb[b] = M * fd->natbase[b];
            //! At stage 1 the range of columns starts at block 1.
            cf->a1 = (const double *)(sl == 1 ? lv->hb + 1 : lv->hb);
            cf->a3 = 0;
            cf->OLs = M * nst; cf->OGs = M * W;
            cf->out_sel = _ILFD_ZOUT; cf->out_tstep = 0;    //! the spectrum: absolute
            ct->a1 = cf->a1;
            ct->a3 = 0;
            ct->Ls = M * nst; ct->OLs = M * W;              //! the spectrum is on the load side
            ct->out_tstep = ct->in_tstep; ct->in_tstep = 0; //! the plane keeps the relative step
            ct->in_sel = _ILFD_ZIN; ct->out_sel = _ILFD_ZOUT;
        }
        if (lv->tw)
        {
            lv->t0 = lv->D / lv->tw; lv->t1 = ((size_t)lv->h + 1) * lv->D / lv->tw;
        }
        lv->plane = (double *)vfft_aligned_alloc((((size_t)lv->R + 1) * lv->D + 8) * sizeof(double));
        if (!lv->plane) { vfft_zrf_destroy(p); return 0; }
        memset(lv->plane, 0, (((size_t)lv->R + 1) * lv->D + 8) * sizeof(double));
        /* The order of the walk: a counting sort on min(Q, P - Q). The values are distinct: P - Q
         * is a tile of the mirrored blocks, and never one of the blocks 1 .. h. */
        if (lv->tw)
        {
            const size_t P = Nj / lv->tw, nt = lv->t1 - lv->t0;
            uint32_t *at = (uint32_t *)vfft_plain_malloc((P + 1) * sizeof(uint32_t));
            size_t k = 0, q2, t;
            lv->tord = (uint32_t *)vfft_plain_malloc(nt * sizeof(uint32_t));
            if (!at || !lv->tord) { free(at); vfft_zrf_destroy(p); return 0; }
            memset(at, 0xff, (P + 1) * sizeof(uint32_t));
            for (t = lv->t0; t < lv->t1; t++)
            {
                const size_t Q = _ilfd_block_Q(fd, fd->tcut, t);
                at[Q < P - Q ? Q : P - Q] = (uint32_t)t;
            }
            for (q2 = 0; q2 <= P; q2++) if (at[q2] != 0xffffffffu) lv->tord[k++] = at[q2];
            free(at);
            if (k != nt) { vfft_zrf_destroy(p); return 0; }
        }
        Nj = lv->D;
    }
    if (j >= K || Nj > (size_t)VFFT_ZRM_MAX_N) { vfft_zrf_destroy(p); return 0; }
    p->J = j; p->NJ = Nj; p->MJ = (size_t)N / Nj;
    p->mf = vfft_zrm_fn((int)Nj, 0);
    p->mb = vfft_zrm_fn((int)Nj, 1);
    if (!p->mf || !p->mb) { vfft_zrf_destroy(p); return 0; }
    return p;
}

/*! Returns 1 when any level of the plan has tiles. When no level can use the budget, the
 *  plan is built without tiles. */
static inline int vfft_zrf_tiled(const vfft_zrf_plan_t *p)
{
    int j;
    for (j = 0; j < p->J; j++) if (p->lv[j].tw) return 1;
    return 0;
}

/*! The radices of the real flat chain. They are odd: its Hermitian last stage, and the kinds
 *  rn1 and n1c, exist for odd radices. The create of an odd length (il/real/odd_build.h)
 *  races chains over these radices. */
static const int VFFT_ZRF_POOL[] = { 9, 7, 5, 3, 25, 27, 21, 23, 19, 17, 15, 13, 11, 29, 31, 37, 41, 43, 47 };
#define VFFT_ZRF_NPOOL ((int)(sizeof VFFT_ZRF_POOL / sizeof VFFT_ZRF_POOL[0]))
//! Returns 1 when L splits into `need` more stages or more, over the radices of the list.
static inline int _zrf_chain_rec(int L, int depth, int need)
{
    int i;
    if (L == 1) return depth >= need;
    if (depth >= VFFT_ILFD_MAX_K) return 0;
    for (i = 0; i < VFFT_ZRF_NPOOL; i++)
        if (L % VFFT_ZRF_POOL[i] == 0 && _zrf_chain_rec(L / VFFT_ZRF_POOL[i], depth + 1, need)) return 1;
    return 0;
}
/*! Returns 1 when N has a chain of two stages or more; the create still checks the chain. The
 *  engine exists where its two kinds of kernels do: without r1c or t2csgh in the build,
 *  there is no real flat chain. */
static inline int _zrf_has_chain(int N)
{
    return vfft_zrf_leaf_fn(3, 0) && vfft_zrf_last_fn(3, 0) && N >= 9 && (N & 1) && _zrf_chain_rec(N, 0, 2);
}

#if defined(__AVX2__) || defined(__SSE2__)
/*! The call of the Hermitian last stage: as the one-call form of _ilfd_call, with the spectrum
 *  side (zout forward, zin backward) in the buffer of the caller, and with the base of its
 *  mirror passed in the argument that the other kernels leave unused. */
static inline void _zrf_call_herm(const vfft_ilfd_call_t *c, size_t t, const double *zin, double *zout,
                                  double *mirror)
{
    const double *in = zin + t * c->in_tstep;
    double *out = zout + t * c->out_tstep;
    const double *tw = c->tw ? c->tw + t * c->tw_tstep : 0;
    const double *t2 = c->t2 ? c->t2 + t * c->t2_tstep : 0;
    const double *a1 = c->a1 + t * c->a1_tstep;
    c->fn(in, a1, out, mirror, tw, t2, c->Ls, c->Gs, c->OLs, c->OGs, c->count);
}

/*! Runs the tiles at the entries [k0, k1) of the walk, forward: the stages of each tile in
 *  turn, the last of them into the half spectrum. */
static inline void _zrf_tiles_fwd(const _zrf_level_t *lv, double *out, size_t k0, size_t k1)
{
    size_t k;
    int i;
    for (k = k0; k < k1; k++)
    {
        const size_t t = lv->tord[k];
        for (i = lv->nwide; i < lv->ns - 1; i++) _ilfd_call(lv->fd, &lv->cf[i], t, lv->plane, lv->plane);
        _zrf_call_herm(&lv->cf[lv->ns - 1], t, lv->plane, out, out + lv->n2);
    }
}
/*! The same backward: for each tile, its first stage from the half spectrum, and then the
 *  transposed stages of the tile. */
static inline void _zrf_tiles_bwd(const _zrf_level_t *lv, const double *in, size_t k0, size_t k1)
{
    const int ntl = lv->ns - lv->nwide;
    size_t k;
    int i;
    for (k = k0; k < k1; k++)
    {
        const size_t t = lv->tord[k];
        _zrf_call_herm(&lv->ct[0], t, in, lv->plane, (double *)in + lv->n2);
        for (i = 1; i < ntl; i++) _ilfd_call(lv->fd, &lv->ct[i], t, lv->plane, lv->plane);
    }
}

/*! The complex side of one level, forward: the wide stages over the blocks 1 .. h, and then
 *  the tiles; or, without tiles, the last stage over the whole range. */
static inline void _zrf_level_fwd(const _zrf_level_t *lv, double *out)
{
    const int nw = lv->nwide < lv->ns ? lv->nwide : lv->ns - 1;
    int i;
    for (i = 0; i < nw; i++) _ilfd_call(lv->fd, &lv->cf[i], 1, lv->plane, lv->plane);
    if (lv->tw)
        _zrf_tiles_fwd(lv, out, 0, lv->t1 - lv->t0);
    else
        _zrf_call_herm(&lv->cf[lv->ns - 1], 1, lv->plane, out, out + lv->n2);
}
/*! The same backward: the first stage from the half spectrum and the transposed stages, tile
 *  by tile or over the whole range, and then the wide stages. */
static inline void _zrf_level_bwd(const _zrf_level_t *lv, const double *in)
{
    const int ntl = lv->ns - lv->nwide;
    int i;
    if (lv->tw)
    {
        _zrf_tiles_bwd(lv, in, 0, lv->t1 - lv->t0);
        for (i = ntl; i < lv->ns; i++) _ilfd_call(lv->fd, &lv->ct[i], 1, lv->plane, lv->plane);
    }
    else
    {
        _zrf_call_herm(&lv->ct[0], 1, in, lv->plane, (double *)in + lv->n2);
        for (i = 1; i < lv->ns; i++) _ilfd_call(lv->fd, &lv->ct[i], 1, lv->plane, lv->plane);
    }
}

//! R2C: x[N] to the bins 0 .. N/2 (N + 1 doubles). x == out is allowed.
static inline void vfft_zrf_execute_fwd(const vfft_zrf_plan_t *p, const double *x, double *out)
{
    const double *src = x;
    int j;
    for (j = 0; j < p->J; j++)
    {
        const _zrf_level_t *lv = &p->lv[j];
        lv->lf(src, NULL, lv->plane, NULL, NULL, NULL, lv->D, 0, lv->D, 0, lv->D);
        _zrf_level_fwd(lv, out);
        src = lv->plane;
    }
    p->mf(src, NULL, out, NULL, NULL, NULL, 1, 0, p->MJ, 0, 1);
}

//! C2R: the bins 0 .. N/2 to N reals, without normalization. in == out is allowed.
static inline void vfft_zrf_execute_bwd(const vfft_zrf_plan_t *p, const double *in, double *out)
{
    int j;
    p->mb(in, NULL, p->lv[p->J - 1].plane, NULL, NULL, NULL, p->MJ, 0, 1, 0, 1);
    for (j = p->J - 1; j >= 0; j--)
    {
        const _zrf_level_t *lv = &p->lv[j];
        _zrf_level_bwd(lv, in);
        lv->lb(lv->plane, NULL, j ? p->lv[j - 1].plane : out, NULL, NULL, NULL, lv->D, 0, lv->D, 0, lv->D);
    }
}
#endif

#endif // VFFT_ZRF_H
