/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/*!
 * @file lm_batch3dr_il.h
 * @brief The lane-major batch of real transforms of rank 3 to 7, R2C and C2R: K real volumes
 *        side by side.
 *
 * At rank 3 the reals are at x[((i N2 + j) N3 + k) K + t], and the spectrum at
 * z[2 (((i N2 + j) H + f) K + t)], for f < H = N3/2 + 1. It has the shape of the complex
 * batch (il/rank3/lm_batch3d_il.h), with the axes in the order of a real transform, as in
 * the 2D real batch (il/rank2/lm_batch2dr_il.h):
 * @verbatim
 *   R2C   the last axes first: N1 blocks of the lane-major 2D real batch of (N2, N3, K).
 *         Block i is the N2 N3 K contiguous reals of plane i; in place, its padded block
 *         of N2 (N3 + 2) K doubles. The child plan is built on a private store (rp_; the
 *         rows of its own 1D real child lie inside it, as rp_1_rp_). The blocks go into
 *         the plane blocks of the spectrum, of 2 N2 H K doubles. Then the first axis: one
 *         complex column pass of N1 rows over N2 H K lanes, in place on the spectrum, in
 *         natural order
 *   C2R   the mirror: the backward column pass over the spectrum, and then the blocks
 *         through the 2D C2R batch. Out of place, the spectrum of the caller has to
 *         survive, so the column pass moves it into a scratch of the size of the spectrum
 *         (lm_W), and the blocks read from there. In place, both passes run on the one
 *         padded buffer: N1 N2 rows of (N3 + 2) K doubles, with the reals first in each
 *         row and the bins over them
 * @endverbatim
 * The executors are those of the 2D real batch (_lm2dr_exec_r2c and _lm2dr_exec_c2r), which
 * take the size of a block from the extents of the plan. So the candidate of the race and
 * the destroy are those of the 2D real batch too. On several threads, as there: the first
 * axis runs in its raced forms, the blocks are split over the workers on clones of the
 * child, which is serial inside, and whether the execute is threaded is one choice (cmt=),
 * raced with the candidates of the column pass, which run the whole executor.
 *
 * The row of the plan is t=r2c n=N1xN2xN3 q=K among the lane-major rows, shared by the two
 * directions as the rows of the 1D and 2D real batches are. Unlike those, the plan in place
 * has a row of its own (place=ip), as one real transform of rank 3 has
 * (il/rank3/fftnd_real_il.h): in place, the 1D child runs one more pass over every plane,
 * so the two placements can choose differently.
 *
 * Rank 4 to 7 is the same create one rank higher again, out of place only. The element at
 * the row-major position e of transform t is at x[e K + t]. R2C runs the N1 blocks behind
 * the first axis through the lane-major real batch one rank lower, of (N2, .., Nr, K), which
 * is a plan of this create; and then the first axis over N2 .. N(r-1) H K lanes, with
 * H = Nr/2 + 1. C2R is the mirror.
 *
 * vfft.c includes it after il/rank3/lm_batch3d_il.h and before il/il_create.h.
 */
#ifndef VFFT_IL_LM_BATCH3DR_IL_H
#define VFFT_IL_LM_BATCH3DR_IL_H

/*! Creates the plan of a lane-major batch of real transforms of rank 3 to 7, R2C or C2R by the
 *  request. Returns NULL, with a warning, when the request is refused. */
static vfft_plan _vfft_create_lm3dr_il(const vfft_cfg_t *cfg, struct vfft_wisdom_s *W, size_t K)
{
    const int T = _vfft_plan_threads(cfg), rank = cfg->dims, N1 = cfg->n[0], N2 = cfg->n[1], N3 = cfg->n[2];
    const int c2r = cfg->transform == VFFT_C2R, ip = cfg->placement == VFFT_INPLACE;
    //! The bins of the last axis; the lanes of the first axis are H K times the extents between.
    const size_t H = (size_t)cfg->n[rank >= 3 && rank <= 7 ? rank - 1 : 2] / 2 + 1;
    size_t lanes = H * K;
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
        _vfft_warn("vfft_create: the lane-major interleaved %dD real batch serves R2C and C2R at howmany >= 2, every "
                   "extent >= 2 and an even last extent >= 4, above rank 3 out of place (got %s %s howmany=%zu) -- an "
                   "odd last extent has no real column engine; lay the %zu transforms out one after another "
                   "(VFFT_BATCH_DEFAULT or VFFT_BATCH_CONTIGUOUS) for it",
                   rank, _vfft_tname(cfg->transform), shp, K, K);
        return NULL;
    }
    for (i = 1; i < rank - 1; i++)
        lanes *= (size_t)cfg->n[i];
    memset(&ck, 0, sizeof ck);
    ck.rank = rank; ck.n0 = N1; ck.n1 = (size_t)N2; ck.n2 = (size_t)N3; ck.q = K; ck.ord = VW2_ORD_NAT; ck.real = 1; ck.nthreads = T; ck.lm = 1;
    for (i = 3; i < rank; i++) //! rank 4 to 7: the extents after the third
        ck.nx[i - 3] = cfg->n[i];
    ck.ip = ip;                //! in place: a row of its own (place=ip)
    _il2d_blu_ctx.W = W;
    _il2d_blu_ctx.cfg = cfg;
    _il2d_blu_ctx.N2 = lanes;
    _il2d_blu_chain_hook = _il2d_blu_m_chain;
    memset(&col, 0, sizeof col);
    forms[0] = 0;
    //! The first axis: a complex column pass over the width of the spectrum, in natural order.
    if (!_il2d_col_build(W, cfg, &ck, N1, lanes, /*nat_req=*/1, &col, forms, sizeof forms,
                         &bwl, &btf, &bro, &bcmt, &bcmtt, &bblu, &oom))
    {
        if (!oom) //! out of memory: the warning of the builder stands
            _vfft_warn("vfft_create: lane-major interleaved %dD %s batch %s x %zu: no column pass serves the first axis "
                       "(the column builder refused); unsupported", rank, _vfft_tname(cfg->transform), shp, K);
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
    /* The child plan: the lane-major real batch one rank lower, of (N2, .., Nr, K): the 2D real
     * batch at rank 3, and a plan of this create above that. It has the direction and the
     * placement of the request, and is built on a private store that is filled from the row
     * of this plan (rp_). It never reads or writes a row of its own rank. */
    vw2__ilcol_key(&ck, &pk);
    h->lm_rowS = vfft_child_store_for(&W->vw2, &pk, "rp_");
    memset(&rc, 0, sizeof rc);
    rc.transform = cfg->transform;
    rc.placement = cfg->placement;
    rc.rigor = cfg->rigor;
    rc.dims = rank - 1;
    for (i = 1; i < rank; i++)
        rc.n[i - 1] = cfg->n[i];
    rc.howmany = K;
    rc.order = VFI_ORDER_DEFAULT;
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
        _vfft_warn("%s [the child of the lane-major interleaved %dD %s batch %s x %zu]", why, rank,
                   _vfft_tname(cfg->transform), shp, K);
        vfft_child_store_free(h->lm_rowS);
        _il2d_col_free(&h->il2d_col);
        free(h);
        return NULL;
    }
    //! The scratch that the backward column pass writes: the size of the spectrum.
    if (c2r && !ip)
    {
        h->lm_W = (double *)vfft_aligned_alloc((2 * (size_t)N1 * lanes + 8) * sizeof(double));
        //! Out of memory for that scratch: refused with that cause.
        if (!h->lm_W)
        {
            _vfft_warn("vfft_create: lane-major interleaved %dD %s batch %s x %zu: out of memory (its backward "
                       "column scratch needs %.1f MB)", rank, _vfft_tname(cfg->transform), shp, K,
                       (2.0 * (double)N1 * (double)lanes + 8.0) * sizeof(double) / 1048576.0);
            vfft_destroy((vfft_plan)h->lm_row);
            vfft_child_store_free(h->lm_rowS);
            _il2d_col_free(&h->il2d_col);
            free(h);
            return NULL;
        }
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
    h->k1_exec = c2r ? _lm2dr_exec_c2r : _lm2dr_exec_r2c; //! the executor of this direction
    h->k1_go[VFFT_FORWARD] = c2r ? NULL : _lm2dr_exec_r2c;
    h->k1_go[VFFT_BACKWARD] = c2r ? _lm2dr_exec_c2r : NULL;
    (void)bcmtt; (void)bwl; (void)btf; (void)bro; (void)bblu;
    return (vfft_plan)h;
}
#endif // VFFT_IL_LM_BATCH3DR_IL_H
