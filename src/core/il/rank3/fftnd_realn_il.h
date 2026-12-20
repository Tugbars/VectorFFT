/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/*!
 * @file fftnd_realn_il.h
 * @brief R2C and C2R of rank 4 to 7: one real array of N1 x N2 x .. x Nr.
 *
 * The array is row-major, and the last axis is the real one. The spectrum is
 * N1 x .. x N(r-1) x H interleaved complex values, with H = Nr/2 + 1. In natural order, one
 * transform for a plan, out of place or in place. In place, the one buffer has the size of
 * the spectrum: every row of the last axis holds 2 H doubles, with its Nr reals first and
 * its bins over them, as the in-place real plans of rank 2 and 3 have it.
 *
 * It has the shape of the lane-major real batch (il/rank3/lm_batch3dr_il.h) at one
 * transform, with the axes in the order of a real transform:
 * @verbatim
 *   R2C   the later axes first: N1 blocks of the real plan one rank lower, of (N2, .., Nr).
 *         Block i is the N2 .. Nr contiguous reals behind index i of the first axis, and
 *         its spectrum the N2 .. N(r-1) H complex values behind the same index; in place,
 *         the padded block of that size, which the child transforms where it lies. Then
 *         the first axis: one complex column pass of N1 rows over the width of a spectrum
 *         block, in place on the spectrum, in natural order
 *   C2R   the mirror: the backward column pass over the spectrum, and then the blocks
 *         through the C2R of the child. Out of place, the spectrum of the caller
 *         survives: the column pass moves it into a scratch of the size of the spectrum
 *         (lm_W), and the blocks read from there. In place, both passes run on the one
 *         padded buffer, and there is no such scratch
 * @endverbatim
 * The child plan is a real plan of rank 3 at rank 4 (il/rank3/fftnd_real_il.h), and a plan
 * of this create above that. It is built on a private store (its rows travel on the row of
 * this plan, as rp_ tokens), for one thread, in the placement of the request. The complex
 * plan of rank 4 to 7 runs its blocks in place through its child in the same way
 * (il/rank3/fftnd_il.h). The first axis is the column pass of the lane-major batches: the
 * descriptor of the 1D batch (il2d_col, with rn = the width of a spectrum block), with its
 * walk, its race and its dense scratch unchanged. The blocks run through the walk of blocks
 * of the real batch (_lm2dr_rows: one block for each call of the child plan). On several
 * threads the column pass runs in its raced forms, and the blocks are split over the
 * workers on clones of the child. Whether the execute is threaded is one choice (cmt=),
 * raced on the whole execute.
 *
 * Why a batch plan for the blocks. The N1 blocks are also a contiguous batch of N1 real
 * transforms one rank lower: the reals of block i are at x + i N2 .. Nr, and its spectrum
 * at z + i 2 N2 .. N(r-1) H. With few blocks, each larger than the cache (a first extent of
 * 2 to 4 over large blocks), the clones leave most of the threads idle, and the batch can
 * put all the threads on each block in turn. So on several threads the batch is created
 * too (lm_rowq, on the store of the child, beside the child), and it runs the blocks where
 * its way is not the queue. Where its way is the queue, which gives whole blocks to each
 * worker, the clones of this plan do that work, and no batch plan is kept. The complex
 * plans of rank 4 to 7 have such a batch plan too (_ilnd_build_batch in
 * il/rank3/fftnd_il.h).
 *
 * The row of the plan is t=r2c n=N1x..xNr q=1 among the lane-major rows: the row of the
 * batch at one transform, since at K = 1 the two geometries of a batch address the data
 * alike. The two directions share it, and the tokens of the column pass of the first axis
 * are on it. The plan in place has a row of its own (place=ip), as one real transform of
 * rank 3 has: its child runs in place, so the two placements can choose differently.
 *
 * Not here: scrambled order, a row pitch of the plan's own choice (VFFT_FLAG_OWN_PITCH), and
 * a batch. A contiguous batch (howmany >= 2) is the wrapper of il/rank2/plane_queue.h over
 * this plan (_vfft_create_pq_il in il/rank2/fft2d_create_il.h).
 *
 * vfft.c includes it after il/rank3/lm_batch3dr_il.h and before il/il_create.h.
 */
#ifndef VFFT_IL_RANK3_FFTND_REALN_IL_H
#define VFFT_IL_RANK3_FFTND_REALN_IL_H

/*! Gives the sizes, in doubles, of the two blocks behind one index of the first axis: the reals
 *  (N2 .. Nr) in rb, and the spectrum (2 N2 .. N(r-1) H) in cb. */
static void _ilrn_blocks(const struct vfft_plan_s *h, size_t *rb, size_t *cb)
{
    const int e[6] = { h->N2, h->N3, h->N4, h->N5, h->N6, h->N7 };
    size_t lead = 1;
    int r = 3, i; //! the extents after the first: three at rank 4
    while (r < 6 && e[r] > 0)
        r++;
    for (i = 0; i < r - 1; i++)
        lead *= (size_t)e[i];
    *rb = lead * (size_t)e[r - 1];
    *cb = 2 * lead * ((size_t)e[r - 1] / 2 + 1);
}
/*! Builds the batch plan of the blocks on T threads: the contiguous batch of the N1 blocks,
 *  which is the real transform one rank lower at howmany = N1, in the placement of the
 *  child. It is the request rc of the child with the count, the geometry and the threads of
 *  the batch, created on the store of the child: the row of the batch, and its plan of one
 *  block at T, lie there beside the rows of the child. It is kept where its way is not the
 *  queue (the choice of il/rank2/plane_queue.h, raced or read from its row): all the threads
 *  on each block in turn, or groups. Where the row holds the queue, nothing is built: the
 *  clones of this plan do that work. Returns NULL when the plan is not built or not kept. */
static struct vfft_plan_s *_ilrn_build_batch(struct vfft_plan_s *h, const vfft_cfg_t *cfg, const vfft_cfg_t *rc, int T)
{
    vfft_cfg_t bc;
    struct vfft_plan_s *q;
    if (T < 2 || h->N < 2 || !h->lm_rowS)
        return NULL;
    bc = *rc;
    bc.howmany = (size_t)h->N;
    bc.batch_geom = VFFT_BATCH_CONTIGUOUS;
    bc.nthreads = T;
    bc.wisdom_write = 0;
    bc.recalibrate = cfg->recalibrate;
    /* Where the row of the batch holds the queue (_pq_row_key in il/rank2/plane_queue.h),
     * nothing is built here. */
    if (!cfg->recalibrate)
    {
        vw2_key_t k;
        int i;
        vw2__pq_key(&k, rc->transform == VFFT_C2R ? VW2_T_C2R : VW2_T_R2C, rc->dims, rc->n[0], rc->n[1], rc->n[2],
                    (size_t)h->N, vfft_policy_ord_rankn(&bc), rc->placement == VFFT_INPLACE ? VW2_PL_IP : VW2_PL_OOP,
                    VW2_LAY_IL, T);
        for (i = 3; i < rc->dims; i++)
            k.n[i] = rc->n[i];
        if (vw2_pq_lookup(&h->lm_rowS->vw2, &k) == 1)
            return NULL;
    }
    q = (struct vfft_plan_s *)_vfft_create_cfg(&bc);
    //! Not the wrapper of a batch, or its way is the queue: dropped.
    if (q && (!q->pq_inner || q->pq_mt == 1))
    {
        vfft_destroy((vfft_plan)q);
        q = NULL;
    }
    return q;
}
/*! The R2C executor. The blocks go through the batch plan where the plan holds one (its
 *  geometry is that of the blocks: one after another on both sides), and else through the
 *  walk of blocks. Then the first axis runs. In place, zout is xin, and a block of reals is
 *  the padded block of its spectrum. */
static int _ilrn_exec_r2c(struct vfft_plan_s *h, vfft_dir_t dir, const vfft_real *xin, vfft_real *zout)
{
    size_t rb, cb;
    (void)dir;
    if (h->lm_rowq)
        _vfft_exec6((vfft_plan)h->lm_rowq, VFFT_FORWARD, (vfft_real *)xin, NULL, zout, NULL);
    else
    {
        _ilrn_blocks(h, &rb, &cb);
        _lm2dr_rows(h, xin, zout, h->placement == VFFT_INPLACE ? cb : rb, cb, VFFT_FORWARD);
    }
    _lm_cols(h, zout, zout, 0); //! the first axis over the spectrum, in place
    return 0;
}
/*! The C2R executor: the backward first axis, and then the blocks. Out of place, the first
 *  axis goes into the scratch; in place, where xout is zin, it runs on the buffer, and the
 *  blocks follow where they lie. */
static int _ilrn_exec_c2r(struct vfft_plan_s *h, vfft_dir_t dir, const vfft_real *zin, vfft_real *xout)
{
    const int ip = h->placement == VFFT_INPLACE;
    //! Out of place, the spectrum of the caller survives: the backward column pass moves it into the scratch.
    vfft_real *const w = ip ? xout : h->lm_W;
    size_t rb, cb;
    (void)dir;
    _lm_cols(h, zin, w, 1);
    if (h->lm_rowq)
        _vfft_exec6((vfft_plan)h->lm_rowq, VFFT_BACKWARD, w, NULL, xout, NULL);
    else
    {
        _ilrn_blocks(h, &rb, &cb);
        _lm2dr_rows(h, w, xout, cb, ip ? cb : rb, VFFT_BACKWARD);
    }
    return 0;
}

/*! Creates the plan of an R2C or a C2R of rank 4 to 7, by the request. Returns NULL, with a
 *  warning, when the request is refused. */
static vfft_plan _vfft_create_realn_il(const vfft_cfg_t *cfg, struct vfft_wisdom_s *W, size_t K)
{
    const int T = _vfft_plan_threads(cfg), rank = cfg->dims, N1 = cfg->n[0];
    const int c2r = cfg->transform == VFFT_C2R, ip = cfg->placement == VFFT_INPLACE;
    size_t lanes = 1; //! the width of a spectrum block, in complex values: N2 .. N(r-1) H
    vw2_ilcol_key_t ck;
    vw2_key_t pk;
    vfft_ilcol_t col;
    vfft_cfg_t rc;
    char forms[64], shp[96];
    int bwl = -1, btf = -1, bro = -1, bcmt = -1, bcmtt = -1, bblu = -1, oom = 0, i, small = 0;
    struct vfft_plan_s *h;
    //! The shape for the messages, N1xN2x..xNr (_ilnd_shape in il/rank3/fftnd_il.h).
    _ilnd_shape(cfg->n, rank < 7 ? rank : 7, shp, sizeof shp);
    for (i = 0; i < rank && i < 7; i++) //! whether an extent is below 2
        small |= cfg->n[i] < 2;
    if (rank < 4 || rank > 7 || (cfg->transform != VFFT_R2C && cfg->transform != VFFT_C2R) || K != 1 ||
        cfg->layout != VFI_LAYOUT_IL || cfg->order == VFI_ORDER_SCRAMBLED || small)
    {
        _vfft_warn("vfft_create: %dD INTERLEAVED %s serves one transform per plan, natural order, every extent >= 2 "
                   "(got %s, howmany=%zu%s); a contiguous batch runs through the queue over this plan",
                   rank, _vfft_tname(cfg->transform), shp, K, cfg->order == VFI_ORDER_SCRAMBLED ? ", scrambled order" : "");
        return NULL;
    }
    for (i = 1; i < rank - 1; i++)
        lanes *= (size_t)cfg->n[i];
    lanes *= (size_t)cfg->n[rank - 1] / 2 + 1;
    memset(&ck, 0, sizeof ck);
    ck.rank = rank; ck.n0 = N1; ck.n1 = (size_t)cfg->n[1]; ck.n2 = (size_t)cfg->n[2]; ck.q = 1; ck.ord = VW2_ORD_NAT;
    ck.real = 1; ck.nthreads = T; ck.lm = 1;
    for (i = 3; i < rank; i++) //! the extents after the third
        ck.nx[i - 3] = cfg->n[i];
    ck.ip = ip;                //! in place: a row of its own (place=ip)
    _il2d_blu_ctx.W = W;
    _il2d_blu_ctx.cfg = cfg;
    _il2d_blu_ctx.N2 = lanes;
    _il2d_blu_chain_hook = _il2d_blu_m_chain;
    memset(&col, 0, sizeof col);
    forms[0] = 0;
    //! The first axis: a complex column pass over the width of a spectrum block, in natural order.
    if (!_il2d_col_build(W, cfg, &ck, N1, lanes, /*nat_req=*/1, &col, forms, sizeof forms,
                         &bwl, &btf, &bro, &bcmt, &bcmtt, &bblu, &oom))
    {
        if (!oom) //! out of memory: the warning of the builder stands
            _vfft_warn("vfft_create: %dD INTERLEAVED %s %s: no column pass serves the first axis (the column builder "
                       "refused); unsupported", rank, _vfft_tname(cfg->transform), shp);
        return NULL;
    }
    h = (struct vfft_plan_s *)calloc(1, sizeof *h);
    if (!h)
    {
        _il2d_col_free(&col);
        return NULL;
    }
    h->transform = c2r ? VFFT_C2R : VFFT_R2C;
    h->placement = cfg->placement;
    h->layout = (int)VFI_LAYOUT_IL;
    h->N = N1;
    h->N2 = cfg->n[1];
    h->N3 = cfg->n[2];
    h->N4 = cfg->n[3];
    h->N5 = rank > 4 ? cfg->n[4] : 0;
    h->N6 = rank > 5 ? cfg->n[5] : 0;
    h->N7 = rank > 6 ? cfg->n[6] : 0;
    h->K = 1;
    h->nthreads = T;
    h->lm = 1;          //! the fields of a lane-major plan: the column pass, the child, the scratch
    h->il2d_col = col;
    h->il2d_col.N = N1;
    h->il2d_col.rn = lanes;
    h->il2d_col.wl = 0; //! no bands: the later axes are the child's, never folded in
    h->il2d_col.cut = 0;
    h->il2d_col.tfuse = 0;
    h->il2d_col.wc = 0;
    /* The child plan: the real plan one rank lower, of (N2, .., Nr), in the direction and the
     * placement of the request, on a private store that is filled from the row of this plan
     * (rp_). It never reads or writes a row of its own rank. */
    vw2__ilcol_key(&ck, &pk);
    h->lm_rowS = vfft_child_store_for(&W->vw2, &pk, "rp_");
    memset(&rc, 0, sizeof rc);
    rc.transform = cfg->transform;
    rc.placement = cfg->placement;
    rc.rigor = cfg->rigor;
    rc.dims = rank - 1;
    for (i = 1; i < rank; i++)
        rc.n[i - 1] = cfg->n[i];
    rc.howmany = 1;
    rc.order = VFI_ORDER_DEFAULT;
    rc.layout = VFI_LAYOUT_IL;
    rc.batch_geom = VFFT_BATCH_DEFAULT;
    rc.nthreads = 1;
    rc.wisdom = (vfft_wisdom *)h->lm_rowS;
    rc.recalibrate = cfg->recalibrate;
    h->lm_row = h->lm_rowS ? (struct vfft_plan_s *)_vfft_create_cfg(&rc) : NULL;
    //! The warning gives the reason of the child first, and then says whose child it was.
    if (!h->lm_row)
    {
        char why[VFFT_ERR_CAP];
        snprintf(why, sizeof why, "%s", h->lm_rowS ? _vfft_err_buf : "vfft_create: out of memory (the child's store)");
        _vfft_warn("%s [the child of the %dD INTERLEAVED %s %s]", why, rank, _vfft_tname(cfg->transform), shp);
        vfft_child_store_free(h->lm_rowS);
        _il2d_col_free(&h->il2d_col);
        free(h);
        return NULL;
    }
    //! Out of place, the scratch that the backward column pass writes: the size of the spectrum.
    if (c2r && !ip)
    {
        h->lm_W = (double *)vfft_aligned_alloc((2 * (size_t)N1 * lanes + 8) * sizeof(double));
        //! Out of memory for that scratch: refused with that cause.
        if (!h->lm_W)
        {
            _vfft_warn("vfft_create: %dD INTERLEAVED %s %s: out of memory (its backward column scratch needs %.1f MB)",
                       rank, _vfft_tname(cfg->transform), shp,
                       (2.0 * (double)N1 * (double)lanes + 8.0) * sizeof(double) / 1048576.0);
            vfft_destroy((vfft_plan)h->lm_row);
            vfft_child_store_free(h->lm_rowS);
            _il2d_col_free(&h->il2d_col);
            free(h);
            return NULL;
        }
    }
    //! The batch plan of the blocks, where its way is not the queue.
    if (T > 1)
        h->lm_rowq = _ilrn_build_batch(h, cfg, &rc, T);
    //! Else the clones, before the race: its threaded candidates run the blocks on them.
    if (T > 1 && !h->lm_rowq)
    {
        rc.recalibrate = 0; //! a clone repeats what the child recorded
        (void)_lm2d_clones_build(h, &rc, T);
    }
    //! The scratch of the serial dense lane tiles of the first axis.
    if (T <= 1 && !h->il2d_col.blu && !h->il2d_col.tpc)
        (void)_lm_sscr_build(&h->il2d_col, N1, lanes, 1);
    /* Out of memory in the race, which has warned. The plan has not retained the thread pool
     * yet (vfft_create retains it for the plan that it returns), so the destroy must not
     * release it: nthreads = 1 skips the release. */
    if (_lm_race(h, W, cfg, &ck, bcmt))
    {
        h->nthreads = 1;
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
    h->k1_exec = c2r ? _ilrn_exec_c2r : _ilrn_exec_r2c; //! the executor of this direction
    h->k1_go[VFFT_FORWARD] = c2r ? NULL : _ilrn_exec_r2c;
    h->k1_go[VFFT_BACKWARD] = c2r ? _ilrn_exec_c2r : NULL;
    (void)bcmtt; (void)bwl; (void)btf; (void)bro; (void)bblu;
    return (vfft_plan)h;
}
#endif // VFFT_IL_RANK3_FFTND_REALN_IL_H
