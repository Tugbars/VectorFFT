/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/*!
 * @file lm_batch3d_il.h
 * @brief The lane-major batch of complex transforms of rank 3 to 7: K volumes side by side.
 *
 * At rank 3, element (i, j, k) of transform t is at z[2 ((i N2 N3 + j N3 + k) K + t)]: the
 * 2D batch (il/rank2/lm_batch2d_il.h) one rank higher. The first axis is one column pass of
 * N1 rows over N2 N3 K lanes, the whole width of the volume: the descriptor of the 1D batch
 * (il2d_col, with rn = N2 N3 K), with its walk, its race and its dense scratch unchanged.
 * The rest is N1 blocks of the lane-major 2D batch of (N2, N3, K): block i is the N2 N3 K
 * contiguous complex values of row i of the first axis. So the child plan is the plan of
 * the 2D batch, with its own column pass over N3 K lanes and its own 1D child. It is built
 * on a private store: its rows, with those of its own child inside them, travel on the row
 * of this plan as rp_ tokens. It runs for each block, in place, after the first axis,
 * through the walk of blocks and the executor of the 2D batch: _lm2d_rows takes the size of
 * a block from the extents of the plan, and il/il_execute.h binds _lm2d_exec.
 *
 * The passes commute, so backward runs them in the same order, with the backward kernels.
 * The first axis has the order of the request; the child is natural. On several threads
 * the first axis runs in its raced threaded forms, and the blocks are split over the
 * workers, each on a clone of the child, which is serial inside. Whether the whole execute
 * is threaded is one choice (cmt=), raced with the candidates of the column pass. Both
 * placements: the column pass moves the data from the source to the destination in its
 * first stage, and the blocks run in place on the destination. The row of the plan is the
 * row of its rank and shape at q = K, among the lane-major rows.
 *
 * Rank 4 to 7 is the same create one rank higher again. Element (i1, .., ir) of transform t
 * is at z[2 (((i1 N2 + i2) N3 + ..) K + t)]. The first axis is one column pass of N1 rows
 * over N2 .. Nr K lanes, and the rest is N1 blocks of the lane-major batch one rank lower:
 * a plan of this create, or the 2D batch below rank 4. Above rank 3 the order is natural,
 * as for one transform of that rank.
 *
 * vfft.c includes it after il/rank2/lm_batch2dr_il.h and before il/il_create.h.
 */
#ifndef VFFT_IL_LM_BATCH3D_IL_H
#define VFFT_IL_LM_BATCH3D_IL_H

/*! Creates the plan of a lane-major batch of complex transforms of rank 3 to 7. Returns NULL,
 *  with a warning, when the request is refused. */
static vfft_plan _vfft_create_lm3d_il(const vfft_cfg_t *cfg, struct vfft_wisdom_s *W, size_t K)
{
    const int T = _vfft_plan_threads(cfg), rank = cfg->dims, N1 = cfg->n[0], N2 = cfg->n[1], N3 = cfg->n[2];
    const int ord = vfft_policy_ord_rankn(cfg); //! the order of the request: the first axis has it
    size_t lanes = K;                           //! every extent after the first, times K
    vw2_ilcol_key_t ck;
    vw2_key_t pk;
    vfft_ilcol_t col;
    vfft_cfg_t rc;
    char forms[64], shp[96];
    int bwl = -1, btf = -1, bro = -1, bcmt = -1, bcmtt = -1, bblu = -1, oom = 0, i;
    struct vfft_plan_s *h;
    //! The shape for the messages: N1xN2x..xNr.
    {
        size_t off = 0;
        shp[0] = 0;
        for (i = 0; i < rank && i < 7 && off < sizeof shp; i++)
        {
            const int w = snprintf(shp + off, sizeof shp - off, "%s%d", i ? "x" : "", cfg->n[i]);
            if (w < 0)
                break;
            off += (size_t)w;
        }
    }
    if (rank < 3 || rank > 7 || !vfft_policy_batch_lane_major(cfg))
    {
        _vfft_warn("vfft_create: the lane-major interleaved %dD batch serves C2C at howmany >= 2 with every extent "
                   ">= 2 (got %s %s howmany=%zu); unsupported",
                   rank, _vfft_tname(cfg->transform), shp, K);
        return NULL;
    }
    //! Above rank 3, natural order only: no scrambled form exists for one transform there either.
    if (rank > 3 && ord != VW2_ORD_NAT)
    {
        _vfft_warn("vfft_create: the lane-major interleaved %dD batch %s x %zu serves natural order only "
                   "(VFFT_ORDER_NATURAL, the default); VFFT_ORDER_SCRAMBLED is served up to rank 3", rank, shp, K);
        return NULL;
    }
    for (i = 1; i < rank; i++)
        lanes *= (size_t)cfg->n[i];
    memset(&ck, 0, sizeof ck);
    ck.rank = rank; ck.n0 = N1; ck.n1 = (size_t)N2; ck.n2 = (size_t)N3; ck.q = K; ck.ord = ord; ck.nthreads = T; ck.lm = 1;
    for (i = 3; i < rank; i++) //! rank 4 to 7: the extents after the third
        ck.nx[i - 3] = cfg->n[i];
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
            _vfft_warn("vfft_create: lane-major interleaved %dD batch %s x %zu: no column pass serves the first axis "
                       "(the column builder refused); unsupported", rank, shp, K);
        return NULL;
    }
    h = (struct vfft_plan_s *)calloc(1, sizeof *h);
    if (!h)
    {
        _il2d_col_free(&col);
        return NULL;
    }
    h->transform = VFFT_C2C;
    h->placement = cfg->placement;
    h->layout = (int)VFI_LAYOUT_IL;
    h->N = N1;
    h->N2 = N2;
    h->N3 = N3;
    //! Rank 4 to 7: the extents after the third.
    if (rank > 3)
    {
        h->N4 = cfg->n[3];
        h->N5 = rank > 4 ? cfg->n[4] : 0;
        h->N6 = rank > 5 ? cfg->n[5] : 0;
        h->N7 = rank > 6 ? cfg->n[6] : 0;
    }
    h->K = K;
    h->nthreads = T;
    h->lm = 1;
    h->il2d_col = col;
    h->il2d_col.N = N1;
    h->il2d_col.rn = lanes;
    h->il2d_col.wl = 0; //! no bands: the later axes are the child's, never folded in
    h->il2d_col.cut = 0;
    h->il2d_col.tfuse = 0;
    h->il2d_col.wc = 0;
    /* The child plan: the lane-major batch one rank lower, of (N2, .., Nr, K): the 2D batch at
     * rank 3, and a plan of this create above that. It is built on a private store that is
     * filled from the row of this plan (rp_), and never reads or writes a row of its own rank. */
    vw2__ilcol_key(&ck, &pk);
    h->lm_rowS = vfft_child_store_for(&W->vw2, &pk, "rp_");
    memset(&rc, 0, sizeof rc);
    rc.transform = VFFT_C2C;
    rc.placement = VFFT_INPLACE;
    rc.rigor = cfg->rigor;
    rc.dims = rank - 1;
    for (i = 1; i < rank; i++)
        rc.n[i - 1] = cfg->n[i];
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
        snprintf(why, sizeof why, "%s", h->lm_rowS ? _vfft_err_buf : "vfft_create: out of memory (the child's store)");
        _vfft_warn("%s [the child of the lane-major interleaved %dD batch %s x %zu]", why, rank, shp, K);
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
    (void)bcmtt; (void)bwl; (void)btf; (void)bro; (void)bblu;
    return (vfft_plan)h; //! il/il_execute.h binds _lm2d_exec
}
#endif // VFFT_IL_LM_BATCH3D_IL_H
