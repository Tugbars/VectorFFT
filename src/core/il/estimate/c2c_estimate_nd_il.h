/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/*!
 * @file c2c_estimate_nd_il.h
 * @brief The estimate create at rank 2 to 7 (VFFT_FLAG_ESTIMATE): an interleaved complex plan
 *        built from the recipe of the formulas, through the ordinary creates, with nothing
 *        measured.
 *
 * The recipes are those of il/estimate/estimate_nd_il.h. At rank 4 to 7 (est_plan_rn,
 * est_build_rn) they are the formulas of rank 3, with the block behind one index of the
 * first axis in the place of the plane, and the recipe one rank down as the child of the
 * blocks.
 *
 * The steps are those of the 1D build (il/estimate/c2c_estimate_il.h), on its pieces.
 *
 * 1. The trial build. What the create would refuse, or would race for, is checked before
 * the create sees the row: each column chain with the resolver of the create, its kernel
 * forms, its permutation of natural order, its Rader stage, and the chain of the M of a
 * Bluestein column; the kernels of how the rows run (the row kernel at N2 for ro=2, the
 * four kernels of the row plan that loop over rows for ro=3, those of the turned walk and
 * of the skewed pass); whether the band width is allowed; the strip width of rank 3
 * against the widths of the create, on one thread and threaded; the threaded choices at T;
 * and every 1D child plan, by the 1D trial build (est__preflight). A child plan that the
 * create builds is a nested create, so it is checked without one.
 *
 * 2. The rows. The 2D row, or the row of rank 3 with the 2D row inside it under plane_, is
 * written through the writers of the store into a store that is held in memory
 * (est_put_rows_2d, est_put_rows_3d).
 *
 * 3. The create. The ordinary create of the library runs on that store (est__replay: as a
 * nested create, with wisdom_write = 0).
 *
 * 4. Nothing measured. The checks of est__replay, unchanged: the races, the measurement
 * scopes, the rows of the store, the store of the library and the directory stores; and a
 * row that was recorded again with another content.
 *
 * 5. The plan of the recipe. The plan has to hold what the row says. A create that cannot
 * set a form runs another one without a message: no bands for a band width that is not
 * allowed, a race where a kernel is missing, no copies where a set of them cannot be made.
 * So these are checked: the column chain, the Bluestein, the turned prime pass, the Rader
 * stage, the last stage of natural order, the band, the tile, how the rows run, the turned
 * walk, the skewed pass, and the engine of each child plan. At rank 3 also: the structure,
 * the threaded choices and their team, the form of natural order and its strip width, and
 * the plane plan as a 2D plan (s = 1), or axis 1 and the row plan (s = 2). A contiguous
 * batch is the queue of planes or of volumes over the plan of one transform: on one thread
 * with no copy, run once for each transform; on T threads in the way that the row of T
 * says (pq=, est_batch_whole), with copies that are built from the rows of the recipe of
 * one thread. The checks read the plan that the queue holds and, with whole transforms for
 * each thread, the first copy against the recipe of one thread (est__batch_one).
 *
 * An estimate create never returns a plan for which something was measured.
 *
 * il/estimate/c2c_estimate_il.h includes this file after the 1D build, whose trial build,
 * check of the plan and create it uses.
 */
#ifndef VFFT_IL_C2C_ESTIMATE_ND_IL_H
#define VFFT_IL_C2C_ESTIMATE_ND_IL_H

#include "il/estimate/estimate_nd_il.h"

//! The trial build.

//! Fills the request of a 1D child plan: natural order, one thread.
static inline void est__rq1(est_request_t *rq, int N, int placement)
{
    memset(rq, 0, sizeof *rq);
    rq->N = N;
    rq->transform = VFFT_C2C;
    rq->order = VFFT_ORDER_NATURAL;
    rq->placement = placement;
    rq->nthreads = 1;
}
//! The 1D trial build of a 1D child plan.
static inline int est__preflight_child(const est_recipe_t *rc, int N, int placement, const char *what, char *why,
                                       size_t whylen)
{
    est_request_t rq;
    char w2[400];
    est__rq1(&rq, N, placement);
    if (est__preflight(rc, &rq, w2, sizeof w2))
        return est_refuse(why, whylen, "%s at N = %d does not build: %s", what, N, w2);
    return 0;
}
/*! The trial build of a column pass, as _il2d_col_build builds it from a row
 *  (il/rank2/il2d_tier.h), without a create. Each test names what the create would do
 *  otherwise. The chain multiplies to N (for a Bluestein column, to the M that the create
 *  computes, il/rank2/il2d_cols.h; here in 64 bits): else the lookup drops the row, and the
 *  create races its chains. It resolves, and takes its kernel forms: else the forms are
 *  raced. The natural pass has the permutation of its last stage: else the create refuses.
 *  A Rader stage builds with the inner chain and the window that are written, and keeps
 *  them: else the create takes its default, and races. A band width is allowed: else the
 *  create runs without bands (il/rank2/fft2d_create_il.h, il/rank3/fftnd_il.h). Returns 0,
 *  or -1 with the reason. */
static inline int est__preflight_col(const est_col_t *c, char *why, size_t whylen)
{
    vfft_il2p_fn ff[8], fb[8];
    int L[8];
    const long long M = est__blu_m(c->N);
    if (c->nst < 1 || c->nst > 8)
        return est_refuse(why, whylen, "the column chain at N = %d has %d stages", c->N, c->nst);
    if (c->blu > 0 && c->blu != M)
        return est_refuse(why, whylen, "the column Bluestein at N = %d is M = %lld, not %d", c->N, M, c->blu);
    if (_il2d_chain_prod(c->R, c->nst) != (c->blu > 0 ? c->blu : c->N))
        return est_refuse(why, whylen, "the column chain does not multiply to %d", c->blu > 0 ? c->blu : c->N);
    if (!_il2d_resolve(c->R, c->nst, ff, fb))
        return est_refuse(why, whylen, "the column chain at %d does not resolve (il2d_cols.h:93-113)",
                          c->blu > 0 ? c->blu : c->N);
    //! A stage with several forms needs the token, and the token has to fit the chain.
    {
        char f[64];
        est__col_forms(c->R, c->nst, f, sizeof f);
        if (strcmp(f, c->forms) || (c->forms[0] && !_il2d_apply_forms(c->R, c->nst, c->forms, ff, fb)))
            return est_refuse(why, whylen, "the column forms \"%s\" do not fit the chain at %d", c->forms,
                              c->blu > 0 ? c->blu : c->N);
    }
    /* A Bluestein column: the turned prime pass is set (tpc = 1); or the Bluestein is kept, by
     * the rule of a real column (tpc = 0, est__real_tpc) or where no 1D plan of N can be served;
     * or nothing is written (tpc = -1: an axis for which the builder does not offer the pass,
     * _il2d_tpc_admits in il/rank2/il2d_tier.h). The builder offers the pass only where
     * vfft_policy_c2c_1d_served allows its 1D plan. */
    if (c->blu > 0)
    {
        if (c->tpc < -1 || c->tpc > 1 || c->rd_n || c->wl)
            return est_refuse(why, whylen, "the column Bluestein at N = %d with a Rader stage, a band or tpc = %d", c->N,
                              c->tpc);
        if (c->tpc == 1 && !vfft_policy_c2c_1d_served(c->N))
            return est_refuse(why, whylen, "a turned prime pass at N = %d, where no 1D plan of N can be served", c->N);
        return 0;
    }
    if (c->tpc >= 0)
        return est_refuse(why, whylen, "a turned prime pass at N = %d without the Bluestein marker", c->N);
    if (c->blu != (est_is_pow2(c->N) ? -1 : 0))
        return est_refuse(why, whylen, "the N-arm verdict blu=%d at N = %d", c->blu, c->N);
    if (c->nat && c->nst > 1)
    {
        int *perm = _il2d_nat_perm(c->R, c->nst, c->N);
        if (!perm)
            return est_refuse(why, whylen, "the natural leaf permutation of the column chain at N = %d does not build", c->N);
        free(perm);
    }
    if (VFFT_IL2D_RADER_RADIX(c->R[0]))
    {
        char d[64], b[64];
        int W = 0;
        est_sb_t s;
        void *rd;
        if (c->rd_n < 1)
            return est_refuse(why, whylen, "the Rader stage at %d carries no inner chain", c->R[0]);
        rd = _ilrd_col0_build(c->R[0], c->N, (size_t)c->w, 1, c->rd, c->rd_n, (size_t)c->rdw);
        if (!rd)
            return est_refuse(why, whylen, "the Rader stage at %d over %d x %lld does not build with the inner and "
                              "window written (_ilrd_col0_build)", c->R[0], c->N, c->w);
        (void)_ilrd_col0_desc(rd, d, sizeof d, &W);
        _ilrd_free((vfft_ilrd_t *)rd);
        est_sb_init(&s, b, sizeof b);
        est_sb_chain(&s, c->rd, c->rd_n);
        if (strcmp(d, b) || W != c->rdw)
            return est_refuse(why, whylen, "the Rader stage at %d built inner %s window %d, not %s window %d", c->R[0],
                              d, W, b, c->rdw);
    }
    else if (c->rd_n)
        return est_refuse(why, whylen, "a Rader stage's tokens on a chain at N = %d without one", c->N);
    est__spans(c->N, c->R, c->nst, L);
    if (c->wl > 0 && vfft_policy_il2d_wl_cut(c->N, c->nst, L, c->wl) < 0)
        return est_refuse(why, whylen, "the band width %d is illegal for the column chain at N = %d", c->wl, c->N);
    return 0;
}
/*! Tells whether the two passes of the rows can be set: the row plan is a pair whose four
 *  kernels have the forms that loop over rows. The pair is built as the create builds it
 *  (vfft_il2p_create and the kernel forms, il/rank1/k1_commit.h), and asked
 *  as il/rank2/fft2d_create_il.h asks it. */
static inline int est__rowb2_twins(const est_recipe_t *rp, int N2)
{
    vfft_il2p_plan_t *pp;
    int ok;
    if (rp->k1_il_route != VFFT_K1_IL_2P_PURE)
        return 0;
    if (!(pp = vfft_il2p_create(N2, rp->il_R1, rp->il_R2)))
        return 0;
    ok = vfft_il2p_apply_kv_forms(pp, rp->il_kv) == 0 && (!rp->il_bkv || vfft_il2p_apply_kv_forms_bwd(pp, rp->il_bkv) == 0) &&
         _il2d_rowloop_twin(pp->leaf_f) && _il2d_rowloop_twin(pp->mid_f) && _il2d_rowloop_twin(pp->t2t_b) &&
         _il2d_rowloop_twin(pp->n1_b_r2);
    vfft_il2p_destroy(pp);
    return ok;
}
/*! The trial build of a 2D row, as the 2D create builds from it
 *  (il/rank2/fft2d_create_il.h), on one thread: the column pass; the child plans that it
 *  builds, and their recipes; the kernels of how the rows run (a row with ro=2 without the
 *  row kernel at N2, or with ro=3 without the forms that loop over rows, would be raced
 *  again); and those of the turned walk and of the skewed pass. Returns 0, or
 *  -1 with the reason. */
static inline int est__preflight_2d(const est_plan2d_t *p, char *why, size_t whylen)
{
    //! mono: N1 as one kernel. n1ccs: the kernel of the turned walk. rowk: the row kernel (ro=2).
    const int mono = vfft_k1_mono_ilc_fn(p->N1, 0) && vfft_k1_mono_ilc_fn(p->N1, 1);
    const int n1ccs = vfft_il_rowt_fn(p->N2, 0) && vfft_il_rowt_fn(p->N2, 1);
    const int rowk = vfft_il_row_fn(p->N2, 0) && vfft_il_row_fn(p->N2, 1);
    char w2[400];
    if (p->N1 < 1 || p->N2 < 2 || vfft_policy_c2c_row_refused(p->N2, 0))
        return est_refuse(why, whylen, "%dx%d is not a 2D cell the door serves", p->N1, p->N2);
    if (est__preflight_col(&p->col, w2, sizeof w2))
        return est_refuse(why, whylen, "%dx%d: %s", p->N1, p->N2, w2);
    if (p->col.w != p->N2 || !p->col.nat || p->col.N != p->N1)
        return est_refuse(why, whylen, "%dx%d: the column pass is not the 2D plan's natural pass", p->N1, p->N2);
    if (p->has_turn != (p->col.blu <= 0 && n1ccs && vfft_policy_il2d_turn_races(p->N1, p->N2, p->T > 1 ? p->T : 1)) ||
        p->has_csk != (p->col.blu <= 0 && mono))
        return est_refuse(why, whylen, "%dx%d: the children the recipe carries are not the ones the door builds", p->N1,
                          p->N2);
    //! The walk with the rows first, as the create accepts it (_il2d_rfw_ok, il/rank2/il2d_tier.h).
    if (p->rfw < 0 || (p->rfw_row && (!p->rfw || p->has_csk)) ||
        (p->rfw > 0 && (p->T > 1 || !(p->col.nat && p->col.blu <= 0 && p->col.nst > 1) || p->col.tpc == 1 || p->turn ||
                        p->csk || p->rfw >= p->N2)))
        return est_refuse(why, whylen, "%dx%d: rfw=%d is no walk the door serves here (one thread, a natural chain of two "
                          "stages or more, no turn, no skew, a strip narrower than the row)", p->N1, p->N2, p->rfw);
    if (est__preflight_child(&p->rp, p->N2, VFFT_PLACEMENT_IN, "the row plan", why, whylen) ||
        (p->has_turn && est__preflight_child(&p->turnp, p->N1, VFFT_PLACEMENT_IN, "the turn plan", why, whylen)) ||
        ((p->has_csk || p->rfw_row) &&
         est__preflight_child(&p->cskp, p->N2, VFFT_PLACEMENT_OUT,
                              p->has_csk ? "the skewed pass's row plan" : "the rows-first walk's row plan", why, whylen)) ||
        (p->col.tpc == 1 && est__preflight_child(&p->tpcp, p->N1, VFFT_PLACEMENT_IN, "the turned prime pass", why, whylen)))
        return -1;
    if ((p->ro == 2 && !rowk) || (p->ro == 3 && !est__rowb2_twins(&p->rp, p->N2)) || (p->ro != 0 && p->ro != 2 && p->ro != 3))
        return est_refuse(why, whylen, "%dx%d: the row route ro=%d has no kernels for the row plan", p->N1, p->N2, p->ro);
    if ((p->turn && (!p->has_turn || p->csk || p->ro)) || (p->csk && !p->has_csk) || ((p->turn || p->csk) && p->col.wl))
        return est_refuse(why, whylen, "%dx%d: turn=%d csk=%d ro=%d wl=%d is no configuration the door serves", p->N1,
                          p->N2, p->turn, p->csk, p->ro, p->col.wl);
    if (p->sw || p->rbk < 1)
        return est_refuse(why, whylen, "%dx%d: sw=%d rbk=%d", p->N1, p->N2, p->sw, p->rbk);
    /* The threaded choices, as the create runs them (il/rank2/fft2d_create_il.h; _il2d_c2c_mt
     * in il/rank2/il2d_tier.h): the skewed pass and the turned walk have one threaded walk;
     * the chain walk runs as strips (no bands) at a width of the create, as blocks (no
     * width), or as the tile (no bands, no width, a natural chain of two stages or more);
     * the turned prime pass threads by lanes (mtarm 0, no width). nls is written only beside
     * a last stage of natural order. */
    if (p->T > 1)
    {
        const int want_nat = p->col.nat && p->col.blu <= 0 && p->col.nst > 1;
        int lad[6], n, i, in = (p->msw == 0);
        n = _il2d_sw_ladder(p->N1, p->N2, p->T, lad, 6);
        for (i = 0; i < n; i++)
            in |= lad[i] == p->msw;
        if ((p->cmt != 0 && p->cmt != 1) || (!p->cmt && (p->mtarm || p->msw)) ||
            (p->cmt && p->col.tpc == 1 && (p->mtarm || p->msw)) ||
            (p->cmt && (p->turn || p->csk) && (p->mtarm || p->msw)) ||
            (p->cmt && !p->turn && !p->csk &&
             (p->mtarm == 1   ? p->col.wl || !in
              : p->mtarm == 2 ? p->col.wl || p->msw || !want_nat
                              : p->mtarm != 0 || p->msw)) ||
            (p->nls >= 0) != want_nat ||
            p->nls > 1)
            return est_refuse(why, whylen, "%dx%d T=%d: cmt=%d mtarm=%d msw=%d nls=%d is no threaded verdict the door serves "
                              "here", p->N1, p->N2, p->T, p->cmt, p->mtarm, p->msw, p->nls);
    }
    else if (p->cmt || p->mtarm || p->msw)
        return est_refuse(why, whylen, "%dx%d: a threaded verdict on a one-thread plan", p->N1, p->N2);
    else if (p->nls > 1 ||
             (p->nls >= 0 && !(p->col.nat && p->col.blu <= 0 && p->col.nst > 1 && !p->turn && !p->csk)))
        return est_refuse(why, whylen, "%dx%d: nls=%d is no one-thread leaf the door serves here (a natural chain of "
                          "two stages or more, no turn, no skew)", p->N1, p->N2, p->nls);
    return 0;
}
/*! The trial build of a row of rank 3, as its create builds from it (il/rank3/fftnd_il.h).
 *  The first axis. The structure that is written, alone: the other one is not built. The
 *  form of natural order: the strips take the width that is written only where the create
 *  has strip widths (else it drops the form, and races the band), and run the first axis
 *  without bands. Then, with s = 1, the plane plan as a 2D plan; with s = 2, axis 1 as the
 *  natural pass at (N2, w = N3) without bands, and the row plan at N3. The child of the
 *  turned prime pass. At T > 1 the threaded choices: serial; or the partition by planes
 *  with the structure of one thread (the row holds the child plans of that structure only)
 *  and a form: the strips, with a width that the create has (else the create runs the walk
 *  by cycles), or the walk by cycles, with none. Returns 0, or -1 with the reason. */
static inline int est__preflight_3d(const est_plan3d_t *p, char *why, size_t whylen)
{
    char w2[400];
    int sp[8], n, i, in = 0, inmt = 0;
    if (p->N1 < 2 || p->N2 < 2 || p->N3 < 2 || vfft_policy_c2c_row_refused(p->N3, 0))
        return est_refuse(why, whylen, "%dx%dx%d is not a 3D cell the door serves", p->N1, p->N2, p->N3);
    if ((p->s != 1 && p->s != 2) || (p->nf != 1 && p->nf != 2) || (p->nf == 1 && p->nsw) || (p->nf == 2 && p->col.wl))
        return est_refuse(why, whylen, "%dx%dx%d: s=%d nf=%d nsw=%d wl=%d", p->N1, p->N2, p->N3, p->s, p->nf, p->nsw,
                          p->col.wl);
    n = est__sw_pool(&p->col, p->N2, p->N3, sp, 8);
    for (i = 0; i < n; i++)
    {
        in |= sp[i] == p->nsw;
        inmt |= sp[i] == p->mtnsw;
    }
    if (p->nf == 2 && !in) //! the width has to be a strip width of the create for this axis
        return est_refuse(why, whylen, "%dx%dx%d: the strip width %d is not in the door's strip pool", p->N1, p->N2,
                          p->N3, p->nsw);
    if (p->T > 1)
    {
        if ((p->cmt != 0 && p->cmt != 2) || p->cmts != p->s || (p->cmtf != 1 && p->cmtf != 2) ||
            (!p->cmt && (p->cmtf != p->nf || p->mtnsw)) || (p->cmt && (p->cmtf == 2 ? !inmt : p->mtnsw != 0)))
            return est_refuse(why, whylen, "%dx%dx%d T=%d: cmt=%d cmts=%d cmtf=%d nsw=%d is no threaded verdict the door "
                              "serves here", p->N1, p->N2, p->N3, p->T, p->cmt, p->cmts, p->cmtf, p->mtnsw);
    }
    else if (p->cmt || p->mtnsw)
        return est_refuse(why, whylen, "%dx%dx%d: a threaded verdict on a one-thread plan", p->N1, p->N2, p->N3);
    if (est__preflight_col(&p->col, w2, sizeof w2))
        return est_refuse(why, whylen, "%dx%dx%d axis 0: %s", p->N1, p->N2, p->N3, w2);
    if (p->col.nat || p->col.w != (long long)p->N2 * p->N3 || p->col.N != p->N1)
        return est_refuse(why, whylen, "%dx%dx%d: axis 0 is not the scrambled pass over the planes", p->N1, p->N2, p->N3);
    if (p->plane.N1 != p->N2 || p->plane.N2 != p->N3)
        return est_refuse(why, whylen, "%dx%dx%d: the plane plan is not %dx%d", p->N1, p->N2, p->N3, p->N2, p->N3);
    if (p->s == 2)
    {
        if (est__preflight_col(&p->col1, w2, sizeof w2))
            return est_refuse(why, whylen, "%dx%dx%d axis 1: %s", p->N1, p->N2, p->N3, w2);
        if (!p->col1.nat || p->col1.w != p->N3 || p->col1.N != p->N2 || p->col1.wl || p->col1.blu > 0 || p->col1.rd_n)
            return est_refuse(why, whylen, "%dx%dx%d: axis 1 is not the natural chain pass at %d over %d, unbanded", p->N1,
                              p->N2, p->N3, p->N2, p->N3);
        if (est__preflight_child(&p->plane.rp, p->N3, VFFT_PLACEMENT_IN, "the row plan", why, whylen))
            return -1;
    }
    else if (est__preflight_2d(&p->plane, w2, sizeof w2))
        return est_refuse(why, whylen, "%dx%dx%d, the plane plan: %s", p->N1, p->N2, p->N3, w2);
    if (p->col.tpc == 1 && est__preflight_child(&p->tpcp, p->N1, VFFT_PLACEMENT_IN, "the turned prime pass", why, whylen))
        return -1;
    return 0;
}

/*! The trial build of a row of rank 4 to 7, as its create builds from it
 *  (il/rank3/fftnd_il.h): the tests of est__preflight_3d, with the block in the place of
 *  the plane, and the child structure only. The first axis; the form of natural order (the
 *  strips at a width that the create has, with the first axis without bands); at T > 1 the
 *  threaded choices (serial, or the partition by planes with a form); the child of the
 *  blocks, one rank down, on one thread (the row of rank 3 at rank 4); and the child of
 *  the turned prime pass. Returns 0, or -1 with the reason. */
static inline int est__preflight_rn(const est_planrn_t *p, char *why, size_t whylen)
{
    char w2[400], sh[96];
    const long long block = est__rn_block(p);
    int sp[8], n, i, in = 0, inmt = 0;
    est_shape_text(p->n, p->rank, 0, sh, sizeof sh);
    if (p->rank < 4 || p->rank > 7 || vfft_policy_c2c_row_refused(p->n[p->rank - 1], 0))
        return est_refuse(why, whylen, "%s is not a cell the rank-N door serves", sh);
    for (i = 0; i < p->rank; i++)
        if (p->n[i] < 2)
            return est_refuse(why, whylen, "%s is not a cell the rank-N door serves", sh);
    if ((p->nf != 1 && p->nf != 2) || (p->nf == 1 && p->nsw) || (p->nf == 2 && p->col.wl))
        return est_refuse(why, whylen, "%s: nf=%d nsw=%d wl=%d", sh, p->nf, p->nsw, p->col.wl);
    n = est__sw_pool_p(&p->col, block, sp, 8);
    for (i = 0; i < n; i++)
    {
        in |= sp[i] == p->nsw;
        inmt |= sp[i] == p->mtnsw;
    }
    if (p->nf == 2 && !in) //! the width has to be a strip width of the create for this axis
        return est_refuse(why, whylen, "%s: the strip width %d is not in the door's strip pool", sh, p->nsw);
    if (p->T > 1)
    {
        if ((p->cmt != 0 && p->cmt != 2) || (p->cmtf != 1 && p->cmtf != 2) ||
            (!p->cmt && (p->cmtf != p->nf || p->mtnsw)) || (p->cmt && (p->cmtf == 2 ? !inmt : p->mtnsw != 0)))
            return est_refuse(why, whylen, "%s T=%d: cmt=%d cmtf=%d nsw=%d is no threaded verdict the door serves here", sh,
                              p->T, p->cmt, p->cmtf, p->mtnsw);
    }
    else if (p->cmt || p->mtnsw)
        return est_refuse(why, whylen, "%s: a threaded verdict on a one-thread plan", sh);
    if (est__preflight_col(&p->col, w2, sizeof w2))
        return est_refuse(why, whylen, "%s axis 0: %s", sh, w2);
    if (p->col.nat || p->col.w != block || p->col.N != p->n[0])
        return est_refuse(why, whylen, "%s: axis 0 is not the scrambled pass over the blocks", sh);
    if (p->rank == 4)
    {
        const est_plan3d_t *c = p->c3;
        if (!c || p->cn || c->N1 != p->n[1] || c->N2 != p->n[2] || c->N3 != p->n[3] || c->T > 1)
            return est_refuse(why, whylen, "%s: the block child is not the 3D plan at %dx%dx%d on one thread", sh, p->n[1],
                              p->n[2], p->n[3]);
        if (est__preflight_3d(c, w2, sizeof w2))
            return est_refuse(why, whylen, "%s, the block child: %s", sh, w2);
    }
    else
    {
        const est_planrn_t *c = p->cn;
        if (!c || p->c3 || c->rank != p->rank - 1 || memcmp(c->n, p->n + 1, sizeof(int) * (size_t)c->rank) || c->T > 1)
            return est_refuse(why, whylen, "%s: the block child is not the plan one rank down on one thread", sh);
        if (est__preflight_rn(c, w2, sizeof w2))
            return est_refuse(why, whylen, "%s, the block child: %s", sh, w2);
    }
    //! The block phase by the plane team: no batch plan.
    if (p->T > 1 && p->cmt > 0 && p->bpq)
    {
        if (p->bpq != 1 || p->c3t || p->cnt || p->cng)
            return est_refuse(why, whylen, "%s T=%d: the plane team's block phase with a block batch (way %d)", sh, p->T,
                              p->bpq);
    }
    else if (p->T > 1 && p->cmt > 0)
    {
        //! The batch plan of the block phase: the plan of one block at T.
        if (p->rank == 4)
        {
            const est_plan3d_t *c = p->c3t;
            if (!c || p->cnt || c->N1 != p->n[1] || c->N2 != p->n[2] || c->N3 != p->n[3] || (c->T > 1 ? c->T : 1) != p->T)
                return est_refuse(why, whylen, "%s T=%d: the block batch has no 3D plan of one block at T", sh, p->T);
            if (est__preflight_3d(c, w2, sizeof w2))
                return est_refuse(why, whylen, "%s, one block at T=%d: %s", sh, p->T, w2);
        }
        else
        {
            const est_planrn_t *c = p->cnt;
            if (!c || p->c3t || c->rank != p->rank - 1 || memcmp(c->n, p->n + 1, sizeof(int) * (size_t)c->rank) ||
                (c->T > 1 ? c->T : 1) != p->T)
                return est_refuse(why, whylen, "%s T=%d: the block batch has no plan of one block at T", sh, p->T);
            if (est__preflight_rn(c, w2, sizeof w2))
                return est_refuse(why, whylen, "%s, one block at T=%d: %s", sh, p->T, w2);
        }
        //! The queue builds copies of one block for groups: their row is at T / n[0] threads.
        if (est__rn_block_groups(p, p->T))
        {
            const est_planrn_t *g = p->cng;
            const int G = p->T / p->n[0];
            if (!g || g->rank != p->rank - 1 || memcmp(g->n, p->n + 1, sizeof(int) * (size_t)g->rank) ||
                (g->T > 1 ? g->T : 1) != G)
                return est_refuse(why, whylen, "%s T=%d: the block batch has no plan of one block at the groups' %d "
                                  "threads", sh, p->T, G);
            if (est__preflight_rn(g, w2, sizeof w2))
                return est_refuse(why, whylen, "%s, one block at the groups' T=%d: %s", sh, G, w2);
        }
        else if (p->cng)
            return est_refuse(why, whylen, "%s T=%d: a groups plan of one block where the queue builds no groups", sh,
                              p->T);
    }
    else if (p->c3t || p->cnt || p->cng)
        return est_refuse(why, whylen, "%s: a block batch on a plan that does not thread", sh);
    if (p->col.tpc == 1 && est__preflight_child(&p->tpcp, p->n[0], VFFT_PLACEMENT_IN, "the turned prime pass", why, whylen))
        return -1;
    return 0;
}

//! The plan that the create built.

//! The checks below return 0 when the plan is that of the recipe, and -1 with the reason.

/*! Checks a child plan that was built against its recipe: the 1D check of the plan
 *  (est__check_plan), on one thread. */
static inline int est__check_child(const struct vfft_plan_s *c, const est_recipe_t *rc, int N, int placement,
                                   const char *what, char *why, size_t whylen)
{
    est_request_t rq;
    char w2[256];
    int serial = 0;
    if (!c)
        return est_refuse(why, whylen, "the door built no %s", what);
    est__rq1(&rq, N, placement);
    if (!est__check_plan(c, rc, &rq, &serial, w2, sizeof w2))
        return est_refuse(why, whylen, "%s at N = %d: %s", what, N, w2);
    return 0;
}
/*! Checks the column pass that the create built against the recipe: the chain, the Bluestein,
 *  the turned prime pass, the last stage of natural order, the band, and the Rader stage
 *  with its inner chain and its window. */
static inline int est__check_col(const vfft_ilcol_t *d, const est_col_t *c, char *why, size_t whylen)
{
    const int want_nat = c->nat && c->blu <= 0 && c->nst > 1;
    if (d->nst != c->nst || memcmp(d->R, c->R, sizeof(int) * (size_t)c->nst))
        return est_refuse(why, whylen, "the door built another column chain at N = %d than the recipe's", c->N);
    if (d->blu != (c->blu > 0 ? c->blu : 0) || d->tpc != (c->tpc == 1) || (c->tpc == 1 && !d->tpcplan))
        return est_refuse(why, whylen, "the column pass at N = %d: blu=%d tpc=%d built, blu=%d tpc=%d written", c->N,
                          d->blu, d->tpc, c->blu, c->tpc);
    if (d->nat != want_nat || d->wl != c->wl || d->tfuse != (c->wl > 0))
        return est_refuse(why, whylen, "the column pass at N = %d: natural leaf %d band %d built, %d and %d written",
                          c->N, d->nat, d->wl, want_nat, c->wl);
    if (c->rd_n)
    {
        char dd[64], b[64];
        int W = 0;
        est_sb_t s;
        if (!d->rd0 || !_ilrd_col0_desc(d->rd0, dd, sizeof dd, &W))
            return est_refuse(why, whylen, "the Rader stage at %d has no engine on the plan", c->R[0]);
        est_sb_init(&s, b, sizeof b);
        est_sb_chain(&s, c->rd, c->rd_n);
        if (strcmp(dd, b) || W != c->rdw)
            return est_refuse(why, whylen, "the Rader stage at %d serves inner %s window %d, not %s window %d", c->R[0], dd,
                              W, b, c->rdw);
    }
    return 0;
}
/*! Checks the 2D plan against its recipe: the column pass, the strip width, how the rows run
 *  and their chunk, the turned walk, the skewed pass, at T > 1 the threaded choices, and
 *  the engine of every child plan. */
static inline int est__check_2d(const struct vfft_plan_s *h, const est_plan2d_t *p, char *why, size_t whylen)
{
    if (!h || h->N != p->N1 || h->N2 != p->N2 || h->ilnd)
        return est_refuse(why, whylen, "the door built no 2D plan at %dx%d", p->N1, p->N2);
    if (est__check_col(&h->il2d_col, &p->col, why, whylen))
        return -1;
    if (p->T > 1 && (h->nthreads != p->T || h->il2d_col.colmt != p->cmt || h->il2d_col.natarm != p->mtarm ||
                     h->il2d_col.msw != p->msw || h->il2d_col.natst != ((p->cmt && p->nls >= 0) ? p->nls : 1)))
        return est_refuse(why, whylen, "%dx%d: the door serves T=%d cmt=%d mtarm=%d msw=%d nls=%d, the recipe T=%d cmt=%d "
                          "mtarm=%d msw=%d nls=%d", p->N1, p->N2, h->nthreads, h->il2d_col.colmt, h->il2d_col.natarm,
                          h->il2d_col.msw, h->il2d_col.natst, p->T, p->cmt, p->mtarm, p->msw, p->nls);
    if (p->T <= 1 && h->il2d_col.natst != (p->nls >= 0 ? p->nls : 1)) //! the rule LEAF
        return est_refuse(why, whylen, "%dx%d: the door serves the one-thread leaf natst=%d, the recipe nls=%d", p->N1,
                          p->N2, h->il2d_col.natst, p->nls);
    if (h->il2d_col.wc != p->sw || h->il2d_rowb != (p->ro == 2) || h->il2d_rowb2 != (p->ro == 3) ||
        (p->ro == 3 && h->il2d_rowb2_ch != (int)_il2d_rb2_rows(p->rbk, (size_t)p->N2)) || h->il2d_turn != p->turn ||
        h->il2d_csk != p->csk)
        return est_refuse(why, whylen, "%dx%d: the door serves sw=%d rowb=%d rowb2=%d turn=%d csk=%d, the recipe sw=%d ro=%d "
                          "turn=%d csk=%d", p->N1, p->N2, h->il2d_col.wc, h->il2d_rowb, h->il2d_rowb2, h->il2d_turn,
                          h->il2d_csk, p->sw, p->ro, p->turn, p->csk);
    if (h->il2d_rfw != p->rfw) //! the walk with the rows first
        return est_refuse(why, whylen, "%dx%d: the door serves the rows-first walk at rfw=%d, the recipe rfw=%d", p->N1,
                          p->N2, h->il2d_rfw, p->rfw);
    if ((!p->has_turn && h->il2d_turn_plan) || (!p->has_csk && !p->rfw_row && h->il2d_csk_row))
        return est_refuse(why, whylen, "%dx%d: the door built a child the recipe does not carry", p->N1, p->N2);
    if (est__check_child(h->il2d_row, &p->rp, p->N2, VFFT_PLACEMENT_IN, "row plan", why, whylen) ||
        (p->has_turn && est__check_child(h->il2d_turn_plan, &p->turnp, p->N1, VFFT_PLACEMENT_IN, "turn plan", why, whylen)) ||
        ((p->has_csk || p->rfw_row) &&
         est__check_child(h->il2d_csk_row, &p->cskp, p->N2, VFFT_PLACEMENT_OUT,
                          p->has_csk ? "skewed pass's row plan" : "rows-first walk's row plan", why, whylen)) ||
        (p->col.tpc == 1 &&
         est__check_child(h->il2d_col.tpcplan, &p->tpcp, p->N1, VFFT_PLACEMENT_IN, "turned prime pass's plan", why, whylen)))
        return -1;
    return 0;
}
/*! Checks the plan of rank 3 against its recipe: the thread count, the structure, the
 *  threaded choices and their team (the full one), the form of natural order (the strips at
 *  the width of the recipe, or the walk by cycles), and the first axis. Then, with s = 1,
 *  the plane plan as a 2D plan; with s = 2, axis 1 and the row plan. And the plan of
 *  the turned prime pass. */
static inline int est__check_3d(const struct vfft_plan_s *h, const est_plan3d_t *p, char *why, size_t whylen)
{
    const vfft_ilnd_t *d = h ? h->ilnd : NULL;
    const int T = p->T > 1 ? p->T : 1, mt = T > 1 ? p->cmt : 0, s = mt ? p->cmts : p->s, nf = mt ? p->cmtf : p->nf,
              nsw = nf != 2 ? 0 : mt ? p->mtnsw : p->nsw;
    if (!d || d->N[0] != p->N1 || d->N[1] != p->N2 || d->N[2] != p->N3)
        return est_refuse(why, whylen, "the door built no 3D plan at %dx%dx%d", p->N1, p->N2, p->N3);
    if ((T > 1 && h->nthreads != T) || d->arm != s || d->mt != mt || d->ptw != 0 || !d->child != (s == 2) ||
        !d->row != (s == 1) || d->nf != nf || (nf == 2 && d->nsw != nsw))
        return est_refuse(why, whylen, "%dx%dx%d: the door serves T=%d structure %d, mt %d team %d, form %d width %d; the "
                          "recipe T=%d %d, mt %d, the full team, %d width %d", p->N1, p->N2, p->N3, h->nthreads, d->arm,
                          d->mt, d->ptw, d->nf, d->nsw, T, s, mt, nf, nsw);
    if (est__check_col(&d->ax0, &p->col, why, whylen))
        return -1;
    if (p->s == 2 ? est__check_col(&d->ax1, &p->col1, why, whylen) ||
                        est__check_child(d->row, &p->plane.rp, p->N3, VFFT_PLACEMENT_IN, "row plan", why, whylen)
                  : est__check_2d(d->child, &p->plane, why, whylen))
        return -1;
    if (p->col.tpc == 1 &&
        est__check_child(d->ax0.tpcplan, &p->tpcp, p->N1, VFFT_PLACEMENT_IN, "turned prime pass's plan", why, whylen))
        return -1;
    return 0;
}

/*! Checks the plan of rank 4 to 7 against its recipe, as est__check_3d with the child
 *  structure only: the thread count, the threaded choices and their team (the full one),
 *  the form of natural order, the first axis, the child of the blocks one rank down, and
 *  the plan of the turned prime pass. */
static inline int est__check_rn(const struct vfft_plan_s *h, const est_planrn_t *p, char *why, size_t whylen)
{
    const vfft_ilnd_t *d = h ? h->ilnd : NULL;
    const int T = p->T > 1 ? p->T : 1, mt = T > 1 ? p->cmt : 0, nf = mt ? p->cmtf : p->nf,
              nsw = nf != 2 ? 0 : mt ? p->mtnsw : p->nsw;
    char sh[96];
    est_shape_text(p->n, p->rank, 0, sh, sizeof sh);
    if (!d || d->rank != p->rank || memcmp(d->N, p->n, sizeof(int) * (size_t)p->rank))
        return est_refuse(why, whylen, "the door built no rank-%d plan at %s", p->rank, sh);
    if ((T > 1 && h->nthreads != T) || d->arm != 1 || d->mt != mt || d->ptw != 0 || !d->child || d->row || d->nf != nf ||
        (nf == 2 && d->nsw != nsw))
        return est_refuse(why, whylen, "%s: the door serves T=%d structure %d, mt %d team %d, form %d width %d; the recipe "
                          "T=%d the child, mt %d, the full team, %d width %d", sh, h->nthreads, d->arm, d->mt, d->ptw, d->nf,
                          d->nsw, T, mt, nf, nsw);
    if (est__check_col(&d->ax0, &p->col, why, whylen))
        return -1;
    if (p->rank == 4 ? est__check_3d(d->child, p->c3, why, whylen) : est__check_rn(d->child, p->cn, why, whylen))
        return -1;
    //! The batch plan of the block phase: all threads on each block, on the plan of one block at T.
    if (mt && !p->bpq)
    {
        const struct vfft_plan_s *b = d->bq;
        if (!b || !b->pq_inner || b->pq_n != (size_t)p->n[0] || (b->pq_gn && !p->cng) || b->pq_mt != 0)
            return est_refuse(why, whylen, "%s T=%d: the door did not serve the block phase as the batch of %d blocks "
                              "with all threads on each block in turn", sh, T, p->n[0]);
        if (p->rank == 4 ? est__check_3d(b->pq_inner, p->c3t, why, whylen) : est__check_rn(b->pq_inner, p->cnt, why, whylen))
            return -1;
    }
    else if (d->bq)
        return est_refuse(why, whylen, "%s: the door built a block batch where the recipe's block phase is the plane "
                          "team's", sh);
    if (p->col.tpc == 1 &&
        est__check_child(d->ax0.tpcplan, &p->tpcp, p->n[0], VFFT_PLACEMENT_IN, "turned prime pass's plan", why, whylen))
        return -1;
    return 0;
}

//! The build.

/*! Builds the plan of the recipe of a request of rank 2 (p2) or 3 (p3; the other is NULL),
 *  with nothing measured. Returns the plan, or NULL with the reason in why and the outcome
 *  in rep (which may be NULL). cfg is the request as vfft_create translated it: interleaved,
 *  complex, rank 2 or 3, natural order, at the thread count of the recipe (est_mt_2d,
 *  est_mt_3d); one transform, or a contiguous batch of them. Its store and its flag for
 *  saving are not used. A batch on T threads also takes the recipe of one thread from which
 *  the copies of its queue are built (q2 or q3: est_mt_2d or est_mt_3d at one thread), and
 *  the way of the recipe (pq). Both go on the rows as the queue reads them: the row of one
 *  thread of the copies, and pq= on the row of the batch itself (q = K, the placement of
 *  the request, nthreads = T; vw2_pq_bank in il/wisdom/wisdom2_2d_il_reader.h). The create
 *  lock is held from the trial build to the end. The caller owns the plan (vfft_destroy). */
static inline struct vfft_plan_s *est_build_nd(const est_plan2d_t *p2, const est_plan3d_t *p3, const est_plan2d_t *q2,
                                               const est_plan3d_t *q3, const vfft_cfg_t *cfg, est_build_report_t *rep,
                                               char *why, size_t whylen)
{
    est_build_report_t lrep;
    struct vfft_wisdom_s *S = NULL;
    struct vfft_plan_s *h = NULL;
    const struct vfft_plan_s *h1;
    est__meter_t m0;
    const int rank = p3 ? 3 : 2;
    int T, batch, whole;
    if (!rep)
        rep = &lrep;
    memset(rep, 0, sizeof *rep);
    rep->status = EST_REFUSED;
    if (why && whylen)
        why[0] = 0;
    if ((!p2 && !p3) || (p2 && p3) || !cfg)
    {
        est_refuse(why, whylen, "no recipe or configuration");
        return NULL;
    }
    T = cfg->nthreads > 1 ? cfg->nthreads : 1;
    batch = cfg->howmany > 1 && T > 1; //! the copies of the queue: the plan of one thread
    whole = batch ? (p2 ? p2->pq : p3->pq) : 0;
    if (cfg->transform != VFFT_C2C || cfg->layout != VFI_LAYOUT_IL || cfg->dims != rank || !est__batch_ok(cfg) ||
        cfg->order == VFI_ORDER_SCRAMBLED ||
        (p2 && (cfg->n[0] != p2->N1 || cfg->n[1] != p2->N2 || T != (p2->T > 1 ? p2->T : 1))) ||
        (p3 && (cfg->n[0] != p3->N1 || cfg->n[1] != p3->N2 || cfg->n[2] != p3->N3 || T != (p3->T > 1 ? p3->T : 1))) ||
        (batch && (p2 ? !q2 || q2->T > 1 || q2->N1 != p2->N1 || q2->N2 != p2->N2
                      : !q3 || q3->T > 1 || q3->N1 != p3->N1 || q3->N2 != p3->N2 || q3->N3 != p3->N3)))
    {
        est_refuse(why, whylen, "estimate builds one %dD interleaved c2c transform in natural order, at the recipe's "
                   "thread count, or a contiguous batch of them (on more than one thread with its copies' one-thread "
                   "recipe)", rank);
        return NULL;
    }
    vfft_env_init();      //! the floating-point mode of a create, for the trial build
    _vfft_create_lock();  //! recursive; the trial build uses the statics of a create
    _vfft_create_depth++; //! inside a create, a read of the clock enters a scope
    vfft_replay_begin();  //! to the unlock: no developer switch, and nothing measured
    est__meter_read(&m0);
    if (p2 ? est__preflight_2d(p2, why, whylen) : est__preflight_3d(p3, why, whylen))
        goto out;
    if (batch && (p2 ? est__preflight_2d(q2, why, whylen) : est__preflight_3d(q3, why, whylen)))
        goto out;
    if (!(S = vfft_child_store_new()))
    {
        est_refuse(why, whylen, "out of memory");
        goto out;
    }
    if (p2 ? est_put_rows_2d(&S->vw2, p2, why, whylen) : est_put_rows_3d(&S->vw2, p3, why, whylen))
        goto out;
    //! The row of one thread of the copies; and the way, on the row of the batch itself.
    if (batch)
    {
        vw2_key_t key;
        if (p2 ? est_put_rows_2d(&S->vw2, q2, why, whylen) : est_put_rows_3d(&S->vw2, q3, why, whylen))
            goto out;
        vw2__pq_key(&key, VW2_T_C2C, rank, cfg->n[0], cfg->n[1], rank == 3 ? cfg->n[2] : 0, cfg->howmany,
                    vfft_policy_ord_rankn(cfg), cfg->placement == VFFT_INPLACE ? VW2_PL_IP : VW2_PL_OOP,
                    _vw2_lay_of(cfg), T);
        if (vw2_pq_bank(&S->vw2, &key, whole, 0.0) != VW2_OK)
        {
            est_refuse(why, whylen, "the batch's row (pq) was refused at %d threads", T);
            goto out;
        }
    }
    h = est__replay(S, cfg, &m0, rep, why, whylen);
    //! With whole transforms for each thread, the first copy is checked against its recipe too.
    if (h && (est__batch_one(h, cfg, whole, &h1, why, whylen) ||
              (p2 ? est__check_2d(h1, p2, why, whylen) : est__check_3d(h1, p3, why, whylen)) ||
              (whole && (p2 ? est__check_2d(h->pq_w[0], q2, why, whylen) : est__check_3d(h->pq_w[0], q3, why, whylen)))))
    {
        rep->status = EST_NOPLAN;
        vfft_destroy((vfft_plan)h);
        h = NULL;
    }
    else if (h)
        rep->status = EST_BUILT;
out:
    vfft_child_store_free(S);
    vfft_replay_end(NULL, 0);
    if (--_vfft_create_depth == 0)
        _vfft_scope_create_done(); //! leaves a scope that a read of the clock entered
    _vfft_create_unlock();
    return h;
}

/*! Tells whether the recipe g, threaded at G, can run as one group of the queue, as the create
 *  decides it (_ilnd_group_ok in il/rank3/fftnd_il.h): the partition by planes at G, with
 *  the block phase by the plane team, on a plain chain of the first axis (no Bluestein, no
 *  turned prime pass, no Rader stage). */
static inline int est__rn_group_ok(const est_planrn_t *g, int G)
{
    return g && G >= 2 && (g->T > 1 ? g->T : 1) == G && g->cmt == 2 && g->bpq != 0 && g->col.blu <= 0 &&
           g->col.tpc != 1 && g->col.rd_n == 0;
}
/*! The way by groups: K transforms at once, each on G = T / K threads. It is taken where the
 *  queue allows it (K <= T / 2), the plan at G can run as a group (est__rn_group_ok), and
 *  one transform is at most this many times the L2. Why: every thread works all the time,
 *  and each transform is threaded over fewer cores than when the transforms run in turn.
 *  Up to that size, the groups are the fastest of the three ways almost everywhere. Above
 *  it the powers of two are slower in groups, and every shape is left to the other two
 *  ways. On few threads the gain is small. The rule rests on one machine. */
#define EST_RN_GROUPS_L2 4
//! Tells whether a batch of K transforms of `bytes` each on T threads takes the way by groups.
static inline int est__rn_groups(const est_machine_t *m, size_t bytes, size_t K, int T)
{
    return m->l2 > 0 && T >= 4 && K >= 2 && K <= (size_t)T / 2 && bytes <= (size_t)EST_RN_GROUPS_L2 * (size_t)m->l2;
}
/*! Builds the plan of the recipe p of a request of rank 4 to 7, with nothing measured, in the
 *  steps of est_build_nd: the trial build, the rows into a store that is held in memory,
 *  the create on those rows, and the check of the plan against the recipe. Returns the
 *  plan, or NULL with the reason in why and the outcome in rep (which may be NULL). cfg is
 *  the request as vfft_create translated it: interleaved, complex, the rank and the shape
 *  of the recipe, natural order, at the thread count of the recipe; one transform, or a
 *  contiguous batch of them. Its store and its flag for saving are not used.
 *
 *  A batch on T threads also takes the recipe of one thread from which the copies of its
 *  queue are built (q), and the way (pq: 0 all the threads on each transform in turn, 1
 *  whole transforms for each thread, 2 groups); both go on the rows as the queue reads
 *  them, as est_build_nd writes them. Where the policy allows groups
 *  (vfft_policy_pq_groups_ok: K <= T / 2), it also takes the recipe at G = T / K threads
 *  (g): the create builds the K copies of that way whatever the way is, each from the row
 *  of the plan at G, and with pq = 2 it runs them, K transforms at once, each on G threads.
 *  The create lock is held from the trial build to the end. The caller owns the plan. */
static inline struct vfft_plan_s *est_build_rn(const est_planrn_t *p, const est_planrn_t *q, const est_planrn_t *g, int pq,
                                               const vfft_cfg_t *cfg, est_build_report_t *rep, char *why, size_t whylen)
{
    est_build_report_t lrep;
    struct vfft_wisdom_s *S = NULL;
    struct vfft_plan_s *h = NULL;
    const struct vfft_plan_s *h1;
    int T, batch, whole, G;
    est__meter_t m0;
    if (!rep)
        rep = &lrep;
    memset(rep, 0, sizeof *rep);
    rep->status = EST_REFUSED;
    if (why && whylen)
        why[0] = 0;
    if (!p || !cfg)
    {
        est_refuse(why, whylen, "no recipe or configuration");
        return NULL;
    }
    T = cfg->nthreads > 1 ? cfg->nthreads : 1;
    batch = cfg->howmany > 1 && T > 1; //! the copies of the queue: the plan of one thread
    whole = batch ? pq : 0;
    G = (batch && g) ? T / (int)cfg->howmany : 0;
    if (cfg->transform != VFFT_C2C || cfg->layout != VFI_LAYOUT_IL || cfg->dims != p->rank || !est__batch_ok(cfg) ||
        cfg->order == VFI_ORDER_SCRAMBLED || memcmp(cfg->n, p->n, sizeof(int) * (size_t)p->rank) ||
        T != (p->T > 1 ? p->T : 1) || whole < 0 || whole > 2 ||
        (batch && (!q || q->T > 1 || q->rank != p->rank || memcmp(q->n, p->n, sizeof(int) * (size_t)p->rank))) ||
        (g && (!batch || !vfft_policy_pq_groups_ok(cfg, cfg->howmany, T) || g->rank != p->rank ||
               memcmp(g->n, p->n, sizeof(int) * (size_t)p->rank) || (g->T > 1 ? g->T : 1) != G)) ||
        (!g && batch && vfft_policy_pq_groups_ok(cfg, cfg->howmany, T)) || (whole == 2 && !est__rn_group_ok(g, G)))
    {
        est_refuse(why, whylen, "estimate builds one interleaved c2c transform of rank 4 to 7 in natural order, at the "
                   "recipe's shape and thread count, or a contiguous batch of them (on more than one thread with its "
                   "copies' one-thread recipe)");
        return NULL;
    }
    vfft_env_init();      //! the floating-point mode of a create, for the trial build
    _vfft_create_lock();  //! recursive; the trial build uses the statics of a create
    _vfft_create_depth++; //! inside a create, a read of the clock enters a scope
    vfft_replay_begin();  //! to the unlock: no developer switch, and nothing measured
    est__meter_read(&m0);
    if (est__preflight_rn(p, why, whylen) || (batch && est__preflight_rn(q, why, whylen)) ||
        (g && est__preflight_rn(g, why, whylen)))
        goto out;
    if (!(S = vfft_child_store_new()))
    {
        est_refuse(why, whylen, "out of memory");
        goto out;
    }
    if (est_put_rows_rn(&S->vw2, p, why, whylen))
        goto out;
    //! The row of one thread of the copies; and the way, on the row of the batch itself.
    if (batch)
    {
        vw2_key_t key;
        int i;
        if (est_put_rows_rn(&S->vw2, q, why, whylen))
            goto out;
        //! The copies for groups: the row of the plan at G threads.
        if (g && est_put_rows_rn(&S->vw2, g, why, whylen))
            goto out;
        vw2__pq_key(&key, VW2_T_C2C, p->rank, cfg->n[0], cfg->n[1], cfg->n[2], cfg->howmany, vfft_policy_ord_rankn(cfg),
                    cfg->placement == VFFT_INPLACE ? VW2_PL_IP : VW2_PL_OOP, _vw2_lay_of(cfg), T);
        for (i = 3; i < p->rank; i++) //! the extents after the third
            key.n[i] = cfg->n[i];
        if (vw2_pq_bank(&S->vw2, &key, whole, 0.0) != VW2_OK)
        {
            est_refuse(why, whylen, "the batch's row (pq) was refused at %d threads", T);
            goto out;
        }
    }
    h = est__replay(S, cfg, &m0, rep, why, whylen);
    //! Groups: the queue holds K copies of the recipe at G, and the plan of one transform at T.
    if (h && whole == 2)
    {
        if (!h->pq_inner || h->pq_n != cfg->howmany || h->pq_mt != 2 || h->pq_gn != (int)cfg->howmany || h->pq_G != G ||
            !h->pq_g || !h->pq_g[0])
        {
            est_refuse(why, whylen, "the door did not serve the batch of %zu on %d threads in groups of %d threads",
                       cfg->howmany, T, G);
            rep->status = EST_NOPLAN;
            vfft_destroy((vfft_plan)h);
            h = NULL;
        }
        else if (est__check_rn(h->pq_inner, p, why, whylen) || est__check_rn(h->pq_g[0], g, why, whylen))
        {
            rep->status = EST_NOPLAN;
            vfft_destroy((vfft_plan)h);
            h = NULL;
        }
        else
            rep->status = EST_BUILT;
    }
    else if (h && (est__batch_one(h, cfg, whole, &h1, why, whylen) || est__check_rn(h1, p, why, whylen) ||
                   (whole && est__check_rn(h->pq_w[0], q, why, whylen))))
    {
        //! With whole transforms for each thread, the first copy is checked against its recipe too.
        rep->status = EST_NOPLAN;
        vfft_destroy((vfft_plan)h);
        h = NULL;
    }
    else if (h)
        rep->status = EST_BUILT;
out:
    vfft_child_store_free(S);
    vfft_replay_end(NULL, 0);
    if (--_vfft_create_depth == 0)
        _vfft_scope_create_done(); //! leaves a scope that a read of the clock entered
    _vfft_create_unlock();
    return h;
}

/*! The estimate create of rank 2 to 7 (from _vfft_create_estimate): the recipe, and the
 *  build. Returns NULL with the reason in the error record (vfft_error). */
static vfft_plan _vfft_create_estimate_nd(const est_machine_t *m, const vfft_cfg_t *cfg)
{
    char why[640];
    struct vfft_plan_s *h = NULL;
    /* A batch on several threads: the copies of the queue need the recipe of one thread,
     * planned for the child plans that a create of one thread builds. */
    const int batch = cfg->howmany > 1 && cfg->nthreads > 1;
    if (cfg->dims == 2)
    {
        est_plan2d_t *p = (est_plan2d_t *)vfft_plain_malloc(sizeof *p), *q = batch ? (est_plan2d_t *)vfft_plain_malloc(sizeof *q) : NULL;
        if (!p || (batch && !q))
            snprintf(why, sizeof why, "out of memory");
        else if (!est_plan_2d_rt(m, cfg->n[0], cfg->n[1], cfg->nthreads > 1 ? 0u : EST_ND_2D_RULES,
                                 cfg->nthreads > 1 ? cfg->nthreads : 1, p, why, sizeof why) &&
                 (!q || !est_plan_2d_rt(m, cfg->n[0], cfg->n[1], cfg->nthreads > 1 ? 0u : EST_ND_2D_RULES, 1, q, why,
                                        sizeof why)))
        {
            if (q)
                est_mt_2d(m, 1, q);
            est_mt_2d(m, cfg->nthreads, p);
            //! Where one transform stays serial at T: the plan of the request of one thread.
            if (!batch && cfg->nthreads > 1 && !p->cmt)
            {
                vfft_cfg_t one = *cfg;
                one.nthreads = 1;
                free(p);
                return _vfft_create_estimate_nd(m, &one);
            }
            //! The same for each transform of a batch on T threads.
            est_mt_2d_serial_1t(m, cfg->nthreads, p);
            //! The walk with the rows first: for one transform on one thread.
            if (cfg->nthreads <= 1 && cfg->howmany <= 1)
                est_rfw_2d(m, cfg->placement == VFFT_OUTOFPLACE, p);
            if (q)
                p->pq = est_batch_whole(m, 16 * (size_t)cfg->n[0] * (size_t)cfg->n[1], cfg->howmany, cfg->nthreads);
            h = est_build_nd(p, NULL, q, NULL, cfg, NULL, why, sizeof why);
        }
        free(p);
        free(q);
    }
    else if (cfg->dims == 3)
    {
        //! The rule ODDCT is passed for one volume on one thread.
        est_plan3d_t *p = (est_plan3d_t *)vfft_plain_malloc(sizeof *p), *q = batch ? (est_plan3d_t *)vfft_plain_malloc(sizeof *q) : NULL;
        if (!p || (batch && !q))
            snprintf(why, sizeof why, "out of memory");
        else if (!est_plan_3d_r(m, cfg->n[0], cfg->n[1], cfg->n[2],
                                (cfg->nthreads <= 1 && cfg->howmany <= 1) ? EST_ND_R_ODDCT_ON : 0u,
                                p, why, sizeof why))
        {
            if (q)
            {
                *q = *p;
                est_mt_3d(m, 1, q);
            }
            est_mt_3d(m, cfg->nthreads, p);
            //! The walk with the rows first, on the plane plan: for one volume on one thread.
            if (cfg->nthreads <= 1 && cfg->howmany <= 1)
                est_rfw_3d(m, p);
            if (q)
                p->pq = est_batch_whole(m, 16 * (size_t)cfg->n[0] * (size_t)cfg->n[1] * (size_t)cfg->n[2], cfg->howmany,
                                        cfg->nthreads);
            h = est_build_nd(NULL, p, NULL, q, cfg, NULL, why, sizeof why);
        }
        free(p);
        free(q);
    }
    else if (cfg->dims >= 4 && cfg->dims <= 7)
    {
        //! Rank 4 to 7 (est_plan_rn): one transform, or a contiguous batch.
        const int Tn = cfg->nthreads > 1 ? cfg->nthreads : 1;
        //! groups: the create builds the copies of the way by groups.
        const int groups = batch && vfft_policy_pq_groups_ok(cfg, cfg->howmany, Tn);
        const int Gn = groups ? Tn / (int)cfg->howmany : 0;
        est_planrn_t *p = (est_planrn_t *)vfft_plain_malloc(sizeof *p), *q = batch ? (est_planrn_t *)vfft_plain_malloc(sizeof *q) : NULL;
        est_planrn_t *g = groups ? (est_planrn_t *)vfft_plain_malloc(sizeof *g) : NULL;
        if (!p || (batch && !q) || (groups && !g))
            snprintf(why, sizeof why, "out of memory");
        else if (!est_plan_rn(m, cfg->dims, cfg->n, p, why, sizeof why))
        {
            int okq = 1, pq = 0, i;
            size_t bytes = 16;
            for (i = 0; i < cfg->dims; i++)
                bytes *= (size_t)cfg->n[i];
            //! The recipe of the copies: the same plan on one thread, with child plans of its own.
            if (q)
            {
                okq = !est_plan_rn(m, cfg->dims, cfg->n, q, why, sizeof why);
                if (okq)
                    est_mt_rn(m, 1, q);
            }
            //! The recipe of the way by groups: the same plan at G threads.
            if (okq && g)
            {
                okq = !est_plan_rn(m, cfg->dims, cfg->n, g, why, sizeof why);
                if (okq)
                    est_mt_rn(m, Gn, g);
                else if (q)
                    est_free_rn(q);
            }
            if (okq)
            {
                est_mt_rn(m, cfg->nthreads, p);
                if (q)
                    pq = est_batch_whole(m, bytes, cfg->howmany, cfg->nthreads);
                if (g && est__rn_group_ok(g, Gn) && est__rn_groups(m, bytes, cfg->howmany, Tn))
                    pq = 2;
                h = est_build_rn(p, q, g, pq, cfg, NULL, why, sizeof why);
                if (q)
                    est_free_rn(q);
                if (g)
                    est_free_rn(g);
            }
            est_free_rn(p);
        }
        free(p);
        free(q);
        free(g);
    }
    else
        snprintf(why, sizeof why, "rank %d: estimate plans ranks 1 to 7", cfg->dims);
    if (!h)
        _vfft_warn(EST_WARN_PREFIX "%s", why);
    return (vfft_plan)h;
}

#endif // VFFT_IL_C2C_ESTIMATE_ND_IL_H
