/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/*!
 * @file lm_batch2d_il.h
 * @brief The lane-major batch of 2D complex transforms: K planes of N1 x N2 side by side.
 *
 * Element (r, c) of transform t is at z[2 ((r N2 + c) K + t)]. Every axis is a column pass.
 * The first axis is one column pass of N1 rows over N2 K lanes, the whole width of the
 * plane: the descriptor of the 1D batch (il2d_col, with rn = N2 K), with its walk, its race
 * and its dense scratch unchanged. The last axis is N1 blocks of the 1D lane-major batch of
 * (N2, K): block r is the N2 K contiguous complex values of row r of the first axis. So the
 * child plan is the plan of the 1D batch, built on a private store (its rows travel on the
 * row of this plan, as rp_ tokens), and run for each block, in place on the plane, after
 * the first axis.
 *
 * The two passes commute, since no twiddle lies between them: backward runs them in the same
 * order, with the backward kernels. The first axis has the order of the request, natural or
 * the scrambled order of the chain; the child is natural, as the row plan of a 2D plan is.
 * On several threads the first axis runs in its raced threaded forms, and the blocks are
 * split over the workers, each on a clone of the child, because the scratch of a plan
 * cannot be shared. Whether the whole execute is threaded is one choice (cmt=), raced with
 * the candidates of the column pass. Both placements: the column pass moves the data from
 * the source to the destination in its first stage, and the blocks run in place on the
 * destination.
 *
 * The batches of rank 3 and above (il/rank3/lm_batch3d_il.h) run through the same walk and
 * the same executor: their blocks hold every extent after the first, times K, and their
 * child is the batch one rank lower.
 *
 * vfft.c includes it after il/rank1/lm_batch_il.h, which holds the 1D batch and the race.
 */
#ifndef VFFT_IL_LM_BATCH2D_IL_H
#define VFFT_IL_LM_BATCH2D_IL_H

/*! The argument of one worker of the blocks. Worker t runs the blocks [lo, hi) of the plane,
 *  each in place, through a child plan of its own: the child itself for the caller, and
 *  clone t - 1 for another worker. */
typedef struct { struct vfft_plan_s *h; vfft_real *z; vfft_dir_t dir; size_t lo, hi; int tid; } _lm2d_rows_arg_t;
//! Runs the blocks of one worker.
static void _lm2d_rows_tramp(void *v)
{
    _lm2d_rows_arg_t *a = (_lm2d_rows_arg_t *)v;
    struct vfft_plan_s *h = a->h;
    struct vfft_plan_s *rp = a->tid > 0 ? h->lm_roww[a->tid - 1] : h->lm_row;
    //! A block: every extent after the first, times K, in reals.
    size_t blk = 2 * (size_t)h->N2 * (size_t)(h->N3 > 0 ? h->N3 : 1) * h->K;
    size_t r;
    if (h->N4 > 0)
        blk *= (size_t)h->N4 * (size_t)(h->N5 > 0 ? h->N5 : 1) * (size_t)(h->N6 > 0 ? h->N6 : 1) *
               (size_t)(h->N7 > 0 ? h->N7 : 1);
    for (r = a->lo; r < a->hi; r++)
        _vfft_exec6((vfft_plan)rp, a->dir, a->z + r * blk, NULL, a->z + r * blk, NULL);
}
//! Runs the child over the N1 blocks: on the workers, where the plan is threaded and has clones.
static void _lm2d_rows(struct vfft_plan_s *h, vfft_real *z, vfft_dir_t dir)
{
    _lm2d_rows_arg_t a[THREAD_POOL_MAX_DISPATCH];
    const size_t N1 = (size_t)h->N;
    int T = (h->nthreads > 1 && h->il2d_col.colmt && h->lm_roww_n > 0) ? thread_pool_workers_for(h->nthreads) : 1;
    int t;
    if (T > h->lm_roww_n + 1)
        T = h->lm_roww_n + 1;
    if ((size_t)T > N1)
        T = (int)N1;
    if (T < 2)
    {
        a[0].h = h; a[0].z = z; a[0].dir = dir; a[0].lo = 0; a[0].hi = N1; a[0].tid = 0;
        _lm2d_rows_tramp(&a[0]);
        return;
    }
    for (t = 0; t < T; t++)
    {
        a[t].h = h; a[t].z = z; a[t].dir = dir; a[t].tid = t;
        a[t].lo = N1 * (size_t)t / (size_t)T;
        a[t].hi = N1 * (size_t)(t + 1) / (size_t)T;
    }
    thread_pool_run(T, _lm2d_rows_tramp, a, sizeof a[0]);
}
/*! The executor of the batch: the first axis over the plane (or the volume), and then the
 *  blocks, in place on the result. il/il_execute.h binds it to the plan. It returns 0: it
 *  never turns a transform down. */
static int _lm2d_exec(struct vfft_plan_s *h, vfft_dir_t dir, const vfft_real *zin, vfft_real *zout)
{
    _lm_cols(h, zin, zout, dir == VFFT_BACKWARD);
    _lm2d_rows(h, zout, dir);
    return 0;
}

//! Frees the clones of the child.
static void _lm2d_clones_drop(struct vfft_plan_s *h)
{
    int t;
    for (t = 0; t < h->lm_roww_n; t++)
        if (h->lm_roww[t])
            vfft_destroy((vfft_plan)h->lm_roww[t]);
    free(h->lm_roww);
    h->lm_roww = NULL;
    h->lm_roww_n = 0;
}
/*! Builds the clones of the child plan (the 1D batch of a 2D batch, the 2D batch of a 3D
 *  batch): T - 1 of them, created from the store of the child, so that they repeat what the
 *  child recorded. Each is checked to be equivalent to the child (_tc_clone_equiv). Any
 *  failure frees the set, and the blocks then run on one thread. Returns 1 when built. */
static int _lm2d_clones_build(struct vfft_plan_s *h, const vfft_cfg_t *rc, int T)
{
    const int n = (T > THREAD_POOL_MAX_DISPATCH ? THREAD_POOL_MAX_DISPATCH : T) - 1;
    int t;
    if (n <= 0 || h->lm_roww || !h->lm_row)
        return 0;
    h->lm_roww = (struct vfft_plan_s **)vfft_plain_calloc((size_t)n, sizeof *h->lm_roww);
    if (!h->lm_roww)
        return 0;
    for (t = 0; t < n; t++)
    {
        struct vfft_plan_s *c = (struct vfft_plan_s *)_vfft_create_cfg(rc);
        h->lm_roww[t] = c;
        h->lm_roww_n = t + 1;
        if (!c || !_tc_clone_equiv(h->lm_row, c))
        {
            if (h->N4 > 0)
                _vfft_warn("lane-major %s batch of rank 4 to 7, %dx%dx%dx%d.. x %zu: child clone %d %s; the blocks stay "
                           "serial", _vfft_tname(h->transform), h->N, h->N2, h->N3, h->N4, h->K, t,
                           c ? "differs from the primary" : "failed to create");
            else if (h->N3 > 0)
                _vfft_warn("lane-major 3D %s batch %dx%dx%d x %zu: child clone %d %s; the blocks stay serial",
                           _vfft_tname(h->transform), h->N, h->N2, h->N3, h->K, t, c ? "differs from the primary" : "failed to create");
            else
                _vfft_warn("lane-major 2D %s batch %dx%d x %zu: row clone %d %s; the rows stay serial",
                           _vfft_tname(h->transform), h->N, h->N2, h->K, t, c ? "differs from the primary" : "failed to create");
            _lm2d_clones_drop(h);
            return 0;
        }
    }
    return 1;
}

/*! Creates the plan of a lane-major batch of 2D complex transforms. Returns NULL, with a
 *  warning, when the request is refused. */
static vfft_plan _vfft_create_lm2d_il(const vfft_cfg_t *cfg, struct vfft_wisdom_s *W, size_t K)
{
    const int T = _vfft_plan_threads(cfg), N1 = cfg->n[0], N2 = cfg->n[1];
    const int ord = vfft_policy_ord_rankn(cfg); //! the order of the request: the first axis has it
    const size_t lanes = (size_t)N2 * K;
    vw2_ilcol_key_t ck;
    vw2_key_t pk;
    vfft_ilcol_t col;
    vfft_cfg_t rc;
    char forms[64];
    int bwl = -1, btf = -1, bro = -1, bcmt = -1, bcmtt = -1, bblu = -1, oom = 0;
    struct vfft_plan_s *h;
    if (!vfft_policy_batch_lane_major(cfg))
    {
        _vfft_warn("vfft_create: the lane-major interleaved 2D batch serves C2C at howmany >= 2 with both extents "
                   ">= 2 (got %s %dx%d howmany=%zu) -- name batch=VFFT_BATCH_CONTIGUOUS for it",
                   _vfft_tname(cfg->transform), N1, N2, K);
        return NULL;
    }
    memset(&ck, 0, sizeof ck);
    ck.rank = 2; ck.n0 = N1; ck.n1 = (size_t)N2; ck.n2 = K; ck.ord = ord; ck.nthreads = T; ck.lm = 1;
    ck.ip = VFFT_POLICY_IL_ND_IP_ROWS && cfg->placement == VFFT_INPLACE; //! in float, a row for each placement
    //! The context for the chain of a Bluestein, as a 2D create sets it: the row is the lanes.
    _il2d_blu_ctx.W = W;
    _il2d_blu_ctx.cfg = cfg;
    _il2d_blu_ctx.N2 = lanes;
    _il2d_blu_chain_hook = _il2d_blu_m_chain;
    memset(&col, 0, sizeof col);
    forms[0] = 0;
    if (!_il2d_col_build(W, cfg, &ck, N1, lanes, vfft_policy_lm_axis_nat(ord), &col, forms, sizeof forms,
                         &bwl, &btf, &bro, &bcmt, &bcmtt, &bblu, &oom))
    {
        if (!oom) //! out of memory: the warning of the builder stands
            _vfft_warn("vfft_create: lane-major interleaved 2D batch %dx%d x %zu: no column pass serves the first axis "
                       "(the column builder refused); unsupported", N1, N2, K);
        return NULL;
    }
    h = (struct vfft_plan_s *)vfft_plain_calloc(1, sizeof *h);
    if (!h)
    {
        _vfft_warn("vfft_create: lane-major interleaved 2D batch %dx%d x %zu: out of memory (the plan)", N1, N2, K);
        _il2d_col_free(&col);
        return NULL;
    }
    h->transform = VFFT_C2C;
    h->placement = cfg->placement;
    h->layout = (int)VFI_LAYOUT_IL;
    h->N = N1;
    h->N2 = N2;
    h->K = K;
    h->nthreads = T;
    h->lm = 1;
    h->il2d_col = col;
    h->il2d_col.N = N1;
    h->il2d_col.rn = lanes;
    h->il2d_col.wl = 0; //! no bands: the last axis is the child's, and is never folded in
    h->il2d_col.cut = 0;
    h->il2d_col.tfuse = 0;
    h->il2d_col.wc = 0;
    /* The child plan: the 1D lane-major batch of (N2, K), on a private store that is filled
     * from the row of this plan (rp_). It never reads or writes a 1D row. */
    vw2__ilcol_key(&ck, &pk);
    h->lm_rowS = vfft_child_store_for(&W->vw2, &pk, "rp_");
    memset(&rc, 0, sizeof rc);
    rc.transform = VFFT_C2C;
    rc.placement = VFFT_INPLACE;
    rc.rigor = cfg->rigor;
    rc.dims = 1;
    rc.n[0] = N2;
    rc.howmany = K;
    rc.order = VFI_ORDER_NATURAL;
    rc.layout = VFI_LAYOUT_IL;
    rc.batch_geom = VFFT_BATCH_LANE_MAJOR;
    rc.nthreads = 1;
    rc.wisdom = (vfft_wisdom *)h->lm_rowS;
    rc.recalibrate = cfg->recalibrate;
    h->lm_row = h->lm_rowS ? (struct vfft_plan_s *)_vfft_create_cfg(&rc) : NULL;
    //! The warning gives the reason of the child first, and then says whose child it was.
    if (!h->lm_row)
    {
        char why[VFFT_ERR_CAP];
        snprintf(why, sizeof why, "%s", h->lm_rowS ? _vfft_err_buf : "vfft_create: out of memory (the row child's store)");
        _vfft_warn("%s [the row child of the lane-major interleaved 2D batch %dx%d x %zu]", why, N1, N2, K);
        vfft_child_store_free(h->lm_rowS);
        _il2d_col_free(&h->il2d_col);
        free(h);
        return NULL;
    }
    //! The clones come before the race: its threaded candidates run the blocks on them.
    if (T > 1)
    {
        rc.recalibrate = 0; //! a clone repeats what the child recorded
        (void)_lm2d_clones_build(h, &rc, T);
    }
    //! The scratch of the serial dense lane tiles of the first axis.
    if (T <= 1 && !h->il2d_col.blu && !h->il2d_col.tpc)
        (void)_lm_sscr_build(&h->il2d_col, N1, lanes, 1);
    //! Out of memory in the race, which has warned.
    if (_lm_race(h, W, cfg, &ck, bcmt))
    {
        vfft_destroy((vfft_plan)h);
        return NULL;
    }
    if (!h->il2d_col.colmt)
        _lm2d_clones_drop(h); //! serial: the blocks run on the child alone
    //! The rows of the child go on the row of this plan; so do those of a turned prime pass.
    if (W && !W->vw2_off_2d)
    {
        int changed = vfft_child_row_update(&W->vw2, &pk, "rp_", h->lm_rowS);
        if (h->il2d_col.tpcS)
            changed |= vfft_child_row_update(&W->vw2, &pk, "tpc_", h->il2d_col.tpcS);
        if (changed)
            _vw2_persist(W, cfg);
    }
    (void)bcmtt; (void)bwl; (void)btf; (void)bro; (void)bblu;
    return (vfft_plan)h; //! il/il_execute.h binds _lm2d_exec
}
#endif // VFFT_IL_LM_BATCH2D_IL_H
