/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/*!
 * @file ztt_mt.h
 * @brief ZTURN-T on several threads: the stage-by-stage run, with each stage cut into ranges.
 *
 * Every stage of the stage-by-stage run (_ztt_staged_run in il/rank1/ztt.h) is a loop over
 * units: columns (the first stage, the last stage, and stage 0 of the plain schedule),
 * groups (a middle stage), tiles (the tiled stages of natural order) or blocks (the last
 * stages of the plain schedule). The iterations of such a loop write separate parts of the
 * plane, and share only tables that are read. A worker takes a range of units: the same
 * kernel call, with moved pointers and a smaller count. Nothing is computed again, and the
 * sequence inside a unit does not change, so the output equals that of the serial run bit
 * for bit. Each stage is one hand-out to the thread pool (thread_pool_run): the calling
 * thread takes the first range, and the workers the others.
 *
 * Two forms, the same two that the flat chain has (il/rank1/il_flatdit_mt.h):
 * @verbatim
 *   1  blocks   every stage is cut by its units, and the tile is ignored: tiling changes
 *               only the sequence of the groups
 *   2  tiles    the tiled stages are cut by tiles (natural order) or by blocks (the plain
 *               schedule), so that one worker runs all the tiled stages of a tile; the
 *               stages that sweep the plane are cut by their units
 * @endverbatim
 * The form is measured for each thread count and recorded (_ztt_mt_replay_or_race in
 * il/rank1/k1_commit.h). This file is the execute, and the race itself.
 *
 * On several threads a power of two runs this way, and not through its one generated
 * function: that function gains a few percent over the stage-by-stage run, and the threads
 * gain a multiple.
 *
 * The ranges of columns are cut at multiples of VFFT_ZTT_VW, the number of columns that a
 * kernel takes in one iteration: a kernel runs whole iterations, and does nothing with a
 * shorter rest. Every column count is a multiple of VFFT_ZTT_VW (the conditions of
 * _ztt_create), so the ranges cover it. An empty range does nothing. The workers write
 * separate parts of the one work plane of the plan, whose address the caller works out once.
 *
 * It runs on the calling thread of a plan with more than one thread, never from a worker:
 * the thread pool does not nest. Only vfft.c includes this file. It includes
 * common/support/threads.h, whose state belongs to one translation unit, so a second
 * includer would have a thread pool of its own.
 */
#ifndef VFFT_OOP_ZTT_MT_H
#define VFFT_OOP_ZTT_MT_H
#include "vfft_prec.h" // vfft_real: double, or float in the float library

#include "ztt.h"
#include "common/support/threads.h"
#include "common/support/race.h" // the race, and vfft_now_ns, for vfft_ztt_mt_race

extern long _vfft_ztt_mt_count; //!< defined in vfft.c: counts the threaded runs

//! The work of one worker in one hand-out.
typedef struct
{
    /*! The kind: 0 one kernel call; 1 a range of tiles of natural order; 2 and 3 a range of blocks
     *  of the plain schedule, forward and backward. */
    int kind;
    vfft_ztt_kfn fn;
    const vfft_real *zin, *tw, *tw_im;
    vfft_real *zout;
    size_t Ls, Gs, OLs, count;
    const vfft_ztt_plan_t *p; //!< kinds 1 to 3
    vfft_real *W;
    const vfft_real *tws;     //!< the twiddle streams of the direction
    const vfft_real *zin_b;   //!< plain schedule, backward: the input that the blocks read
    int bwd;
    size_t t_lo, t_hi;
} _ztt_mt_arg;

//! Runs the tiled stages on tile t of natural order, as _ztt_staged_run does.
static inline void _ztt_mt_tile_natural(const vfft_ztt_plan_t *p, const vfft_ztt_kfn *st,
                                        const vfft_real *tw, vfft_real *W, size_t t)
{
    const size_t tile = p->tile;
    vfft_real *B = W + t * tile * 2;
    int s;
    for (s = 1; s < p->nf - 1; s++)
    {
        const size_t RL = (size_t)p->L[s] * (size_t)p->chain[s];
        if (tile % RL == 0)
            st[s](B, 0, B, 0, tw + p->twoff[s], 0, (size_t)p->L[s], tile / RL, 0, 0, (size_t)p->L[s]);
    }
}
/*! Runs the tiled stages on block t of the plain schedule, as _ztt_staged_run does. Forward:
 *  the middle stages whose blocks fit the tile, then the last stage. Backward: the last
 *  stage first, from the input, then those middle stages in reverse. */
static inline void _ztt_mt_block_plain(const vfft_ztt_plan_t *p, const vfft_ztt_kfn *st,
                                       const vfft_real *tw, const vfft_real *zin, vfft_real *zout,
                                       size_t t, int bwd)
{
    const size_t tile = p->tile, Rl = (size_t)p->chain[p->nf - 1];
    vfft_real *B = zout + t * tile * 2;
    int s;
    if (!bwd)
    {
        for (s = 1; s < p->nf - 1; s++)
            if (tile % (size_t)p->len[s] == 0)
                st[s](B, 0, B, 0, tw + p->twoff[s], 0,
                      (size_t)p->len[s + 1], tile / (size_t)p->len[s], 0, 0, (size_t)p->len[s + 1]);
        st[p->nf - 1](B, 0, B, 0, tw, 0, 0, 1, 0, 0, tile / Rl);
    }
    else
    {
        const vfft_real *Bi = zin + t * tile * 2;
        st[p->nf - 1](Bi, 0, B, 0, tw, 0, 0, 1, 0, 0, tile / Rl);
        for (s = p->nf - 2; s >= 1; s--)
            if (tile % (size_t)p->len[s] == 0)
                st[s](B, 0, B, 0, tw + p->twoff[s], 0,
                      (size_t)p->len[s + 1], tile / (size_t)p->len[s], 0, 0, (size_t)p->len[s + 1]);
    }
}

//! Runs the work of one worker.
static void _ztt_mt_tramp(void *v)
{
    const _ztt_mt_arg *a = (const _ztt_mt_arg *)v;
    size_t t;
    switch (a->kind)
    {
    case 0:
        if (a->count) a->fn(a->zin, 0, a->zout, 0, a->tw, a->tw_im, a->Ls, a->Gs, a->OLs, 0, a->count);
        break;
    case 1:
        for (t = a->t_lo; t < a->t_hi; t++)
            _ztt_mt_tile_natural(a->p, a->bwd ? a->p->st_bwd : a->p->st_fwd, a->tws, a->W, t);
        break;
    default:
        for (t = a->t_lo; t < a->t_hi; t++)
            _ztt_mt_block_plain(a->p, a->bwd ? a->p->st_bwd : a->p->st_fwd, a->tws, a->zin_b, a->zout, t, a->bwd);
        break;
    }
}


/*!
 * @brief Hands out a stage whose units are columns.
 *
 * Each range is the same kernel call from moved pointers: the input moves on by one complex
 * element for each column, and so does the output where oshift is set. The twiddle stream
 * holds twrec values for each group of four columns, and a cut at a multiple of
 * VFFT_ZTT_VW starts on such a group.
 *
 * @param T       the number of ranges
 * @param fn      the kernel
 * @param zin     the input of the first column
 * @param zout    the output
 * @param oshift  1 when the output moves on with the column; 0 for the first stage of
 *                natural order, which stores at the positions rb[c] itself
 * @param tw      the twiddle stream, or NULL
 * @param tw_im   the second table argument of the kernel, where rb is NULL
 * @param twrec   the values of the stream for each group of four columns
 * @param Ls      the distance between the legs of the input
 * @param OLs     the distance between the legs of the output, where the kernel takes one
 * @param count   the number of columns
 * @param rb      the positions of the columns in the plane, for the first stage of natural
 *                order; NULL elsewhere
 */
static inline void _ztt_mt_columns(int T, vfft_ztt_kfn fn, const vfft_real *zin, vfft_real *zout, int oshift,
                                   const vfft_real *tw, const vfft_real *tw_im, int twrec,
                                   size_t Ls, size_t OLs, size_t count, const size_t *rb)
{
    _ztt_mt_arg a[THREAD_POOL_MAX_DISPATCH];
    const size_t ni = count / VFFT_ZTT_VW; //! the iterations of the kernel
    int w;
    for (w = 0; w < T; w++)
    {
        /* The last range also takes the columns past the last whole iteration. There are some
         * only in the first stage of natural order at 8 lanes (VFFT_ZTT_NAT_ANY_COLS). */
        const size_t lo = VFFT_ZTT_VW * (ni * (size_t)w / (size_t)T),
                     hi = w == T - 1 ? count : VFFT_ZTT_VW * (ni * (size_t)(w + 1) / (size_t)T);
        memset(&a[w], 0, sizeof a[w]);
        a[w].kind = 0; a[w].fn = fn;
        //! The first stage of natural order stores at rb[c] itself.
        a[w].zin = zin + 2 * lo; a[w].zout = oshift ? zout + 2 * lo : zout;
        a[w].tw = tw ? tw + (lo / 4) * (size_t)twrec : 0;
        a[w].tw_im = rb ? (const vfft_real *)(rb + lo) : tw_im;
        a[w].Ls = Ls; a[w].Gs = 1; a[w].OLs = OLs; a[w].count = hi - lo;
    }
    thread_pool_run(T, _ztt_mt_tramp, a, sizeof a[0]);
}

/*! Hands out a stage whose units are groups: Gs groups, `pitch` values apart, in place, with
 *  one twiddle stream that every group shares. */
static inline void _ztt_mt_groups(int T, vfft_ztt_kfn fn, vfft_real *base, size_t pitch,
                                  const vfft_real *tw, size_t Ls, size_t Gs, size_t count)
{
    _ztt_mt_arg a[THREAD_POOL_MAX_DISPATCH];
    int w;
    for (w = 0; w < T; w++)
    {
        const size_t lo = Gs * (size_t)w / (size_t)T, hi = Gs * (size_t)(w + 1) / (size_t)T;
        memset(&a[w], 0, sizeof a[w]);
        a[w].kind = 0; a[w].fn = fn;
        a[w].zin = base + lo * pitch; a[w].zout = base + lo * pitch;
        a[w].tw = tw; a[w].Ls = Ls; a[w].Gs = hi - lo; a[w].count = count;
        if (hi == lo) a[w].count = 0;
    }
    thread_pool_run(T, _ztt_mt_tramp, a, sizeof a[0]);
}

/*! Hands out the last stage of the plain schedule where it is not tiled: N / R groups of R,
 *  VFFT_ZTT_VW of them for each iteration of the kernel. */
static inline void _ztt_mt_tld(int T, vfft_ztt_kfn fn, const vfft_real *zin, vfft_real *zout,
                               const vfft_real *tw, size_t R, size_t ngroups)
{
    _ztt_mt_arg a[THREAD_POOL_MAX_DISPATCH];
    const size_t ni = ngroups / VFFT_ZTT_VW; //! the iterations of the kernel
    int w;
    for (w = 0; w < T; w++)
    {
        const size_t lo = VFFT_ZTT_VW * (ni * (size_t)w / (size_t)T), hi = VFFT_ZTT_VW * (ni * (size_t)(w + 1) / (size_t)T);
        memset(&a[w], 0, sizeof a[w]);
        a[w].kind = 0; a[w].fn = fn;
        a[w].zin = zin + 2 * R * lo; a[w].zout = zout + 2 * R * lo;
        a[w].tw = tw; a[w].Ls = 0; a[w].Gs = 1; a[w].count = hi - lo;
    }
    thread_pool_run(T, _ztt_mt_tramp, a, sizeof a[0]);
}

/*! Hands out ranges of tiles (natural order) or of blocks (the plain schedule). Each worker
 *  runs the tiled stages on its tiles, one tile after another. */
static inline void _ztt_mt_tiles(int T, const vfft_ztt_plan_t *p, int kind, const vfft_real *tws,
                                 vfft_real *W, const vfft_real *zin_b, vfft_real *zout, int bwd, size_t ntile)
{
    _ztt_mt_arg a[THREAD_POOL_MAX_DISPATCH];
    int w;
    for (w = 0; w < T; w++)
    {
        memset(&a[w], 0, sizeof a[w]);
        a[w].kind = kind; a[w].p = p; a[w].tws = tws; a[w].W = W; a[w].zin_b = zin_b;
        a[w].zout = zout; a[w].bwd = bwd;
        a[w].t_lo = ntile * (size_t)w / (size_t)T; a[w].t_hi = ntile * (size_t)(w + 1) / (size_t)T;
    }
    thread_pool_run(T, _ztt_mt_tramp, a, sizeof a[0]);
}

/*! Sets the threaded form of a plan for T threads. Returns 0, with no form set, when T is
 *  below 2 or the plan cannot run the form: tiles need a tile width and at least two tiles. */
static inline int vfft_ztt_mt_bind(vfft_ztt_plan_t *p, int T, int arm)
{
#ifdef VFFT_FLOAT
    if (!p->st_fwd[0]) { p->mt = 0; p->mt_t = 0; return 0; } //! no stage kernels: serial only
#endif
    if (T < 2 || arm < 1 || arm > 2) { p->mt = 0; p->mt_t = 0; return 0; }
    if (arm == 2 && (p->tile == 0 || (size_t)p->N / p->tile < 2)) { p->mt = 0; p->mt_t = 0; return 0; }
    p->mt = arm;
    p->mt_t = T;
    return 1;
}

/*!
 * @brief Runs the transform on several threads.
 *
 * It declines, and the caller runs the serial transform, when no form is set, or when the
 * thread pool gives another number of threads than the form was set for. The ranges are cut
 * for exactly that number, and the form was measured at it.
 *
 * @param p     the plan
 * @param zin   the input
 * @param zout  the output
 * @param bwd   1 for the backward transform
 * @return 1 when it ran, 0 when the caller must run the serial transform
 */
static inline int vfft_ztt_execute_mt(const vfft_ztt_plan_t *p, const vfft_real *zin, vfft_real *zout, int bwd)
{
    const int T = thread_pool_workers_for(p->mt_t);
    const int nf = p->nf;
    const vfft_ztt_kfn *st = bwd ? p->st_bwd : p->st_fwd;
    const vfft_real *tw = bwd ? p->twb : p->tw;
    const size_t N = (size_t)p->N, tile = p->tile;
    int s;
    if (p->mt <= 0 || T < 2 || T != p->mt_t || !st[0]) return 0;
    if (p->mt == 2 && (tile == 0 || N / tile < 2)) return 0;
    //! The plain schedule, which writes scrambled order.
    if (p->scr)
    {
        const size_t Rl = (size_t)p->chain[nf - 1], len1 = (size_t)p->len[1];
        const int R0 = p->chain[0];
        if (!bwd)
        {
            _ztt_mt_columns(T, st[0], zin, zout, 1, tw, 0, (R0 - 1) * 8, len1, 0, len1, 0);
            for (s = 1; s < nf - 1; s++)
                if (p->mt == 1 || tile % (size_t)p->len[s])
                    _ztt_mt_groups(T, st[s], zout, 2 * (size_t)p->len[s], tw + p->twoff[s],
                                   (size_t)p->len[s + 1], N / (size_t)p->len[s], (size_t)p->len[s + 1]);
            if (p->mt == 2)
                _ztt_mt_tiles(T, p, 2, tw, 0, zin, zout, 0, N / tile);
            else
                _ztt_mt_tld(T, st[nf - 1], zout, zout, tw, Rl, N / Rl);
        }
        else
        {
            if (p->mt == 2)
                _ztt_mt_tiles(T, p, 3, tw, 0, zin, zout, 1, N / tile);
            else
                _ztt_mt_tld(T, st[nf - 1], zin, zout, tw, Rl, N / Rl);
            for (s = nf - 2; s >= 1; s--)
                if (p->mt == 1 || tile % (size_t)p->len[s])
                    _ztt_mt_groups(T, st[s], zout, 2 * (size_t)p->len[s], tw + p->twoff[s],
                                   (size_t)p->len[s + 1], N / (size_t)p->len[s], (size_t)p->len[s + 1]);
            _ztt_mt_columns(T, st[0], zout, zout, 1, tw, 0, (R0 - 1) * 8, len1, len1, len1, 0);
        }
    }
    else
    {
        //! Natural order. In place, the stages run in the work plane, and the last one writes zout.
        const int ip = (zin == zout || p->inplace);
        vfft_real *W = ip ? _ztt_plane_for(p, zout) : zout;
        const vfft_ztt_kfn last = ip ? (bwd ? p->tl_bwd_plane : p->tl_fwd_plane) : st[nf - 1];
        const size_t L = (size_t)p->L[nf - 1];
        const int Rl = p->chain[nf - 1];
        _ztt_mt_columns(T, st[0], zin, W, 0, 0, 0, 0, (size_t)p->ncol, 0, (size_t)p->ncol, p->rb);
        if (p->mt == 2)
            _ztt_mt_tiles(T, p, 1, tw, W, 0, 0, bwd, N / tile);
        for (s = 1; s < nf - 1; s++)
        {
            const size_t RL = (size_t)p->L[s] * (size_t)p->chain[s];
            if (p->mt == 1 || tile % RL)
                _ztt_mt_groups(T, st[s], W, 2 * RL, tw + p->twoff[s], (size_t)p->L[s], (size_t)p->Gs[s], (size_t)p->L[s]);
        }
        _ztt_mt_columns(T, last, W, zout, 1, tw + p->twoff[nf - 1], 0, (Rl - 1) * 8, L, L, L, 0);
    }
    _vfft_ztt_mt_count++;
    return 1;
}

//! One candidate of the race: the plan with one form and one tile width.
typedef struct { vfft_ztt_plan_t *p; const vfft_real *zin; vfft_real *zout; int mt, ok; size_t tile; } _ztt_mt_ctx_t;
//! What restores the buffer of an in-place race before each sample.
typedef struct { vfft_real *dst; const vfft_real *src; size_t nb; } _ztt_mt_rst_t;
/*!
 * @brief Lists the tile widths that the race at T threads offers to the form with tiles.
 *
 * They are the spans of the stages that a tile may hold, with at least two tiles each: in
 * natural order the products of the first radices, in the plain schedule those of the last
 * ones. The width of a one-thread plan comes from a list of powers of two
 * (VFFT_ZTT_TILE_LADDER in il/planning/policy_il.h), and no power of two is a legal width
 * for a length with an odd factor. Such a plan has no tile, and without this list it would
 * have no form with tiles on several threads.
 *
 * @param p    the plan
 * @param out  receives the widths
 * @param cap  the room in out
 * @return how many widths were written
 */
static inline int vfft_ztt_mt_tile_cands(const vfft_ztt_plan_t *p, size_t *out, int cap)
{
    size_t span = 1;
    int k, n = 0;
    for (k = 0; k < p->nf - 1 && n < cap; k++)
    {
        span *= (size_t)p->chain[p->scr ? p->nf - 1 - k : k];
        if ((size_t)p->N / span < 2)
            break;
        if (vfft_ztt_tile_legal_ord(p->N, p->chain, p->nf, span, p->scr))
            out[n++] = span;
    }
    return n;
}
//! Runs one candidate: sets its tile width and its form, and runs it.
static void _ztt_mt_arm_run(void *v)
{
    _ztt_mt_ctx_t *c = (_ztt_mt_ctx_t *)v;
    c->p->tile = c->tile; //! the width of this candidate; any width gives the same bits
    if (c->mt == 0) { c->p->mt = 0; vfft_ztt_execute_fwd(c->p, c->zin, c->zout); return; }
    c->p->mt = c->mt;
    if (c->ok && !vfft_ztt_execute_mt(c->p, c->zin, c->zout, 0)) c->ok = 0;
}
//! Restores the buffer of an in-place race.
static void _ztt_mt_reseed(void *v) { _ztt_mt_rst_t *r = (_ztt_mt_rst_t *)v; memcpy(r->dst, r->src, r->nb); }
/*!
 * @brief Measures the threaded forms of a plan at T threads, and sets the fastest.
 *
 * The candidates are the serial run, blocks, and tiles: with ntw > 0, tiles at each of the
 * widths in tws that is legal; with ntw = 0, tiles at the width that the plan has. A sample
 * repeats the transform for about 20 ms of serial work; the least of three samples counts,
 * after two warm passes, with no pause between the candidates: threaded candidates are
 * measured with their workers awake. With zin equal to zout the race runs in place, and the
 * buffer is restored from a copy before every sample.
 *
 * @param p       the plan
 * @param T       the thread count
 * @param zin     the input
 * @param zout    the output; equal to zin for an in-place race
 * @param ns_out  receives three times in nanoseconds: serial, blocks, and the fastest of the
 *                tiles (-1 for one that did not run); may be NULL
 * @param tws     the tile widths to measure
 * @param ntw     how many
 * @param tw_out  receives the width of the winner where it is the form with tiles, else 0;
 *                may be NULL
 * @return the form that was set
 */
static inline int vfft_ztt_mt_race(vfft_ztt_plan_t *p, int T, const vfft_real *zin, vfft_real *zout, double *ns_out,
                                   const size_t *tws, int ntw, size_t *tw_out)
{
    static const char *names[3] = { "serial", "blocks", "tiles" };
    _ztt_mt_ctx_t cx[2 + VFFT_ZTT_MAX_NF];
    vfft_race_arm_t arms[2 + VFFT_ZTT_MAX_NF];
    double ns[2 + VFFT_ZTT_MAX_NF];
    char nm[2 + VFFT_ZTT_MAX_NF][24];
    _ztt_mt_rst_t rs;
    const int ip = (zin == zout);
    const size_t tile0 = p->tile;
    int na = 0, a, best = 0, reps;
    if (tw_out) *tw_out = 0;
    if (T < 2) { p->mt = 0; p->mt_t = 0; return 0; }
#ifdef VFFT_FLOAT
    if (!p->st_fwd[0]) { p->mt = 0; p->mt_t = 0; if (ns_out) ns_out[0] = ns_out[1] = ns_out[2] = -1.0; return 0; }
#endif
    p->mt_t = T;
    //! The number of repeats, from one timed serial run.
    {
        double t0;
        p->mt = 0;
        vfft_ztt_execute_fwd(p, zin, zout);
        t0 = vfft_now_ns(); vfft_ztt_execute_fwd(p, zin, zout); t0 = vfft_now_ns() - t0;
        reps = (int)(20e6 / (t0 > 1.0 ? t0 : 1.0));
        if (reps < 2) reps = 2;
        if (reps > (1 << 19)) reps = 1 << 19;
    }
#define ZTT_MT_ARM(MT, TILE) do { \
        cx[na].p = p; cx[na].zin = zin; cx[na].zout = zout; cx[na].mt = (MT); cx[na].ok = 1; cx[na].tile = (TILE); \
        if ((MT) == 2 && ntw > 0) snprintf(nm[na], sizeof nm[na], "tiles/tw%zu", (size_t)(TILE)); \
        else snprintf(nm[na], sizeof nm[na], "%s", names[(MT)]); \
        arms[na].name = nm[na]; arms[na].run = _ztt_mt_arm_run; arms[na].ctx = &cx[na]; na++; \
    } while (0)
    ZTT_MT_ARM(0, tile0);
    ZTT_MT_ARM(1, tile0);
    //! Tiles, at every width that was offered.
    if (ntw > 0)
    {
        for (a = 0; a < ntw && na < (int)(sizeof cx / sizeof cx[0]); a++)
            if (tws[a] > 0 && (size_t)p->N / tws[a] >= 2 &&
                vfft_ztt_tile_legal_ord(p->N, p->chain, p->nf, tws[a], p->scr))
                ZTT_MT_ARM(2, tws[a]);
    }
    else if (tile0 && (size_t)p->N / tile0 >= 2)
        ZTT_MT_ARM(2, tile0);
#undef ZTT_MT_ARM
    rs.dst = zout; rs.src = ip ? p->plane : zin; rs.nb = 0; //! set below, for an in-place race
    //! In place: the buffer is restored from a copy before every sample.
    if (ip)
    {
        vfft_real *seed = (vfft_real *)vfft_aligned_alloc((size_t)2 * p->N * sizeof(vfft_real));
        if (!seed) { p->mt = 0; p->tile = tile0; return 0; }
        memcpy(seed, zout, (size_t)2 * p->N * sizeof(vfft_real));
        rs.src = seed; rs.nb = (size_t)2 * p->N * sizeof(vfft_real);
        {
            //! Threaded candidates: no pause between them (VFFT_RACE_PACE_MS).
            const vfft_race_proto_t proto = { 3, reps, VFFT_RACE_MIN, 1, 2, _ztt_mt_reseed, &rs, 0 };
            vfft_race_run(&proto, arms, na, ns);
        }
        vfft_aligned_free(seed);
    }
    else
    {
        //! Threaded candidates: no pause between them (VFFT_RACE_PACE_MS).
        const vfft_race_proto_t proto = { 3, reps, VFFT_RACE_MIN, 1, 2, NULL, NULL, 0 };
        vfft_race_run(&proto, arms, na, ns);
    }
    for (a = 1; a < na; a++)
        if (cx[a].ok && ns[a] < ns[best]) best = a;
    if (getenv("VFFT_NAT_LOG") || getenv("VFFT_IL2D_LOG"))
    {
        fprintf(stderr, "[ztt-mt] N=%d T=%d %s%s reps=%d", p->N, T, p->scr ? "scr" : "nat", ip ? " ip" : "", reps);
        for (a = 0; a < na; a++) fprintf(stderr, " %s=%.0f%s", nm[a], ns[a], cx[a].ok ? "" : "(no engage)");
        fprintf(stderr, " -> %s\n", nm[best]);
    }
    //! Serial, blocks, and the fastest of the tiles; -1 where there is none.
    if (ns_out)
    {
        ns_out[0] = ns[0];
        ns_out[1] = na > 1 ? ns[1] : -1.0;
        ns_out[2] = -1.0;
        for (a = 2; a < na; a++)
            if (cx[a].ok && (ns_out[2] < 0 || ns[a] < ns_out[2])) ns_out[2] = ns[a];
    }
    p->mt = cx[best].mt;
    //! The width of the winner; otherwise the width of the one-thread plan.
    p->tile = p->mt == 2 ? cx[best].tile : tile0;
    if (tw_out && p->mt == 2) *tw_out = cx[best].tile;
    if (p->mt && !vfft_ztt_mt_bind(p, T, p->mt)) p->mt = 0;
    return p->mt;
}

#endif // VFFT_OOP_ZTT_MT_H
