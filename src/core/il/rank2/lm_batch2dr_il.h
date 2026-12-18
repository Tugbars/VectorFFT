/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/*!
 * @file lm_batch2dr_il.h
 * @brief The lane-major batch of 2D real transforms, R2C and C2R: K real planes of N1 x N2
 *        side by side.
 *
 * The reals are at x[(r N2 + c) K + t], and the spectrum at z[2 ((r H + f) K + t)], for
 * f < H = N2/2 + 1. It has the shape of the complex batch (il/rank2/lm_batch2d_il.h), with
 * the axes in the order of a real transform:
 * @verbatim
 *   R2C   the last axis first: N1 blocks of the 1D real lane-major batch of (N2, K). Block
 *         r is the N2 K contiguous reals of row r; in place, its plane of 2 (N2/2 + 1) K
 *         doubles. The child plan is built on a private store (rp_). The blocks go into
 *         the row blocks of the spectrum. Then the first axis: one complex column pass of
 *         N1 rows over H K lanes, in place on the spectrum, in natural order
 *   C2R   the mirror: the backward column pass over the spectrum, and then the blocks
 *         through the 1D C2R batch. Out of place, the spectrum of the caller has to
 *         survive, so the column pass moves it into a scratch of the size of the spectrum
 *         (lm_W), and the blocks read from there. In place, both passes run on the one
 *         padded plane: N1 blocks of 2 (N2/2 + 1) K doubles
 * @endverbatim
 * The blocks go in groups (_lm2dr_rows_grp): several blocks at a time through one dense
 * scratch, with the group kernels around the chain of the child, so that a batch of few
 * lanes still fills the registers, and the setup of a short row is paid once for a group
 * (vfft_policy_lm_row_group in il/planning/policy_il.h). On several threads, every worker
 * groups its own blocks on a scratch of its own. Where the rule gives a group of one, the
 * block still takes the same walk: through the plan of the child, every row would pay for
 * the call, the executor of the child and its choice of strips. Only where the child runs a
 * chain that the group kernels do not hold (a Rader stage, a Bluestein or a turned prime
 * pass), or at an odd N2 or N2 = 2 (il/rank1/lm_pair_il.h: a short kernel, or the lanes in
 * pairs), do the blocks go one at a time through the plan of the child.
 *
 * On several threads the column pass runs in its raced forms, and the blocks are split over
 * the workers, on clones of the child. Whether the execute is threaded is one choice
 * (cmt=), raced with the candidates of the column pass, which run the whole executor. The
 * row of the plan is t=r2c n=N1xN2 q=K among the lane-major rows, shared by the two
 * directions as the row of a 1D real batch is, with the tokens of the column pass of the
 * first axis on it. The real batches of rank 3 and above (il/rank3/lm_batch3dr_il.h) run
 * through the same walk of blocks and the same executors: their child is the real batch one
 * rank lower.
 *
 * vfft.c includes it after il/rank2/lm_batch2d_il.h.
 */
#ifndef VFFT_IL_LM_BATCH2DR_IL_H
#define VFFT_IL_LM_BATCH2DR_IL_H

/*!
 * @brief Runs the row blocks [lo, hi) in groups of G, through one dense scratch.
 *
 * The group kernels (il/rank1/lm_batch_il.h) go around the chain of the child, which runs
 * once over the lanes of the group. A group reads its blocks whole before it writes one, so
 * the plane in place, where the bins lie over the reals block by block, needs nothing more.
 * The chain, its map and its twiddles belong to the child and are only read, so every
 * worker runs them on a scratch of its own. The bins are those of the walk by single blocks
 * to within the last bit, and bit for bit at an even number of lanes.
 *
 * The body is compiled twice. For a group of one, G is the constant 1, and the group
 * kernels lose their loop over the blocks, which a group of one does not need: at two and
 * four lanes a step of a row is one or two vector steps, and that loop is a large part of
 * the row pass. For a group of two or more, G is that of the plan.
 *
 * @param h     the plan of the batch
 * @param in    the source blocks
 * @param out   the destination blocks
 * @param sblk  the size of a source block, in doubles
 * @param dblk  the size of a destination block, in doubles
 * @param c2r   1 for C2R
 * @param lo    the first block
 * @param hi    one past the last block
 * @param scr   the scratch of the worker
 * @param G     the blocks in a group
 */
static inline __attribute__((always_inline)) void _lm2dr_rows_grp_g(struct vfft_plan_s *h, const vfft_real *in, vfft_real *out,
                                                                    size_t sblk, size_t dblk, int c2r, size_t lo, size_t hi,
                                                                    vfft_real *scr, const size_t G)
{
    const struct vfft_plan_s *rp = h->lm_row;
    const vfft_ilcol_t *c = &rp->il2d_col;
    const size_t K = h->K, M = (size_t)rp->lm_M;
    size_t r;
    for (r = lo; r < hi; r += G)
    {
        const size_t gn = hi - r < G ? hi - r : G, w = gn * K;
        if (!c2r)
        {
            _lmr_pack_grp(in + r * sblk, sblk, gn, K, scr, M);
            _il2d_col_pass_range(scr, scr, (int)M, w, 0, w, c->nst, c->R, c->L, c->f, c->tf, 0);
            _lmr_fold_grp(scr, gn, K, out + r * dblk, dblk, M, rp->lm_perm, rp->lm_tw);
        }
        else
        {
            _lmc_unfold_grp(in + r * sblk, sblk, gn, K, scr, M, rp->lm_perm, rp->lm_tw);
            _il2d_col_pass_range(scr, scr, (int)M, w, 0, w, c->nst, c->R, c->L, c->b, c->tb, 1);
            _lmc_unpack_grp(scr, gn, K, out + r * dblk, dblk, M);
        }
    }
}
//! Runs the row blocks [lo, hi) in the groups of the plan: the body for a group of one, or for G.
static void _lm2dr_rows_grp(struct vfft_plan_s *h, const vfft_real *in, vfft_real *out, size_t sblk, size_t dblk, int c2r,
                            size_t lo, size_t hi, vfft_real *scr)
{
    if (h->lm_G == 1)
        _lm2dr_rows_grp_g(h, in, out, sblk, dblk, c2r, lo, hi, scr, 1);
    else
        _lm2dr_rows_grp_g(h, in, out, sblk, dblk, c2r, lo, hi, scr, (size_t)h->lm_G);
}
/*! The argument of one worker of the row blocks. Worker t runs the blocks [lo, hi): in groups
 *  on a scratch of its own where the plan has a group (lm_G >= 1), and else, for a chain
 *  that the group kernels do not hold, through a child plan of its own. Block r of the input
 *  is at in + r sblk, and of the output at out + r dblk; in place they are the same. */
typedef struct { struct vfft_plan_s *h; const vfft_real *in; vfft_real *out; size_t sblk, dblk, lo, hi; vfft_dir_t dir; int tid; } _lm2dr_rows_arg_t;
//! Runs the row blocks of one worker.
static void _lm2dr_rows_tramp(void *v)
{
    _lm2dr_rows_arg_t *a = (_lm2dr_rows_arg_t *)v;
    struct vfft_plan_s *rp = a->tid > 0 ? a->h->lm_roww[a->tid - 1] : a->h->lm_row;
    size_t r;
    if (a->h->lm_G > 0)
    {
        _lm2dr_rows_grp(a->h, a->in, a->out, a->sblk, a->dblk, a->dir == VFFT_BACKWARD, a->lo, a->hi,
                        a->h->lm_gscr + (size_t)a->tid * a->h->lm_gscr_sz);
        return;
    }
    for (r = a->lo; r < a->hi; r++)
        _vfft_exec6((vfft_plan)rp, a->dir, (vfft_real *)a->in + r * a->sblk, NULL, a->out + r * a->dblk, NULL);
}
//! Runs the row blocks: on the workers, where the plan is threaded and has clones.
static void _lm2dr_rows(struct vfft_plan_s *h, const vfft_real *in, vfft_real *out, size_t sblk, size_t dblk, vfft_dir_t dir)
{
    _lm2dr_rows_arg_t a[THREAD_POOL_MAX_DISPATCH];
    const size_t N1 = (size_t)h->N;
    int T = (h->nthreads > 1 && h->il2d_col.colmt && h->lm_roww_n > 0) ? thread_pool_workers_for(h->nthreads) : 1;
    int t;
    if (T > h->lm_roww_n + 1)
        T = h->lm_roww_n + 1;
    if (h->lm_G > 0 && T > h->lm_gscr_n)
        T = h->lm_gscr_n; //! one scratch for each worker
    if ((size_t)T > N1)
        T = (int)N1;
    for (t = 0; t < (T < 2 ? 1 : T); t++)
    {
        a[t].h = h; a[t].in = in; a[t].out = out; a[t].sblk = sblk; a[t].dblk = dblk; a[t].dir = dir; a[t].tid = t;
        a[t].lo = T < 2 ? 0 : N1 * (size_t)t / (size_t)T;
        a[t].hi = T < 2 ? N1 : N1 * (size_t)(t + 1) / (size_t)T;
    }
    if (T < 2)
        _lm2dr_rows_tramp(&a[0]);
    else
        thread_pool_run(T, _lm2dr_rows_tramp, a, sizeof a[0]);
}
/*! Gives the last extent of a block, L, and the rows of that extent that a block holds, M. At
 *  rank 2, whose child is the 1D batch, L = N2 and M = 1; at rank 3, L = N3 and M = N2; at
 *  rank 4 to 7, L is the last extent, and M is the product of the extents that lie between
 *  the first one and the last one. */
static void _lm2dr_LM(const struct vfft_plan_s *h, size_t *L, size_t *M)
{
    const int e[6] = { h->N2, h->N3, h->N4, h->N5, h->N6, h->N7 };
    int r = 1, i;
    while (r < 6 && e[r] > 0)
        r++;
    *M = 1;
    for (i = 0; i < r - 1; i++)
        *M *= (size_t)e[i];
    *L = (size_t)e[r - 1];
}
/* The executors, one for each direction: the create binds the one of the plan, and the other
 * direction is refused. The blocks are those of the child: at rank 2 the rows of the 1D real
 * batch (L = N2 reals in a lane, M = 1); at rank 3 (il/rank3/lm_batch3dr_il.h) the planes of
 * the 2D real batch (L = N3, with M = N2 rows each). A real block has M L K doubles, and its
 * spectrum block M 2 (L/2 + 1) K: L + 2 for an even L, L + 1 for an odd one. The padded block
 * in place has the same size. */

//! The R2C executor: the row blocks, and then the first axis over the spectrum.
static int _lm2dr_exec_r2c(struct vfft_plan_s *h, vfft_dir_t dir, const vfft_real *xin, vfft_real *zout)
{
    const size_t K = h->K;
    size_t L, M;
    const int ip = h->placement == VFFT_INPLACE;
    (void)dir;
    _lm2dr_LM(h, &L, &M);
    _lm2dr_rows(h, xin, zout, M * (ip ? 2 * (L / 2 + 1) : L) * K, M * 2 * (L / 2 + 1) * K, VFFT_FORWARD);
    _lm_cols(h, zout, zout, 0); //! the first axis over the spectrum, in place
    return 0;
}
//! The C2R executor: the backward first axis, and then the row blocks.
static int _lm2dr_exec_c2r(struct vfft_plan_s *h, vfft_dir_t dir, const vfft_real *zin, vfft_real *xout)
{
    const size_t K = h->K;
    size_t L, M;
    const int ip = h->placement == VFFT_INPLACE;
    (void)dir;
    _lm2dr_LM(h, &L, &M);
    if (ip)
    {
        _lm_cols(h, zin, xout, 1); //! zin is xout: in place on the padded plane
        _lm2dr_rows(h, xout, xout, M * 2 * (L / 2 + 1) * K, M * 2 * (L / 2 + 1) * K, VFFT_BACKWARD);
    }
    else
    {
        //! The spectrum of the caller survives: the backward column pass moves it into the scratch.
        _lm_cols(h, zin, h->lm_W, 1);
        _lm2dr_rows(h, h->lm_W, xout, M * 2 * (L / 2 + 1) * K, M * L * K, VFFT_BACKWARD);
    }
    return 0;
}

/*! Creates the plan of a lane-major batch of 2D real transforms, R2C or C2R by the request.
 *  Returns NULL, with a warning, when the request is refused. */
static vfft_plan _vfft_create_lm2dr_il(const vfft_cfg_t *cfg, struct vfft_wisdom_s *W, size_t K)
{
    const int T = _vfft_plan_threads(cfg), N1 = cfg->n[0], N2 = cfg->n[1], c2r = cfg->transform == VFFT_C2R;
    const size_t H = (size_t)N2 / 2 + 1, lanes = H * K;
    vw2_ilcol_key_t ck;
    vw2_key_t pk;
    vfft_ilcol_t col;
    vfft_cfg_t rc;
    char forms[64];
    int bwl = -1, btf = -1, bro = -1, bcmt = -1, bcmtt = -1, bblu = -1, oom = 0;
    struct vfft_plan_s *h;
    if (!vfft_policy_batch_lane_major(cfg))
    {
        _vfft_warn("vfft_create: the lane-major interleaved 2D real batch serves R2C and C2R at howmany >= 2, N1 >= 2 "
                   "and N2 >= 2 (got %s %dx%d howmany=%zu)",
                   _vfft_tname(cfg->transform), N1, N2, K);
        return NULL;
    }
    memset(&ck, 0, sizeof ck);
    ck.rank = 2; ck.n0 = N1; ck.n1 = (size_t)N2; ck.n2 = K; ck.ord = VW2_ORD_NAT; ck.real = 1; ck.nthreads = T; ck.lm = 1;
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
            _vfft_warn("vfft_create: lane-major interleaved 2D %s batch %dx%d x %zu: no column pass serves the first axis "
                       "(the column builder refused); unsupported", _vfft_tname(cfg->transform), N1, N2, K);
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
    h->K = K;
    h->nthreads = T;
    h->lm = 1;
    h->il2d_col = col;
    h->il2d_col.N = N1;
    h->il2d_col.rn = lanes;
    h->il2d_col.wl = 0;
    h->il2d_col.cut = 0;
    h->il2d_col.tfuse = 0;
    h->il2d_col.wc = 0;
    /* The child plan: the 1D real lane-major batch of (N2, K), in the direction and the
     * placement of the request, on a private store that is filled from the rp_ tokens on the
     * row of this plan. */
    vw2__ilcol_key(&ck, &pk);
    h->lm_rowS = vfft_child_store_for(&W->vw2, &pk, "rp_");
    memset(&rc, 0, sizeof rc);
    rc.transform = cfg->transform;
    rc.placement = cfg->placement;
    rc.rigor = cfg->rigor;
    rc.dims = 1;
    rc.n[0] = N2;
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
        snprintf(why, sizeof why, "%s", h->lm_rowS ? _vfft_err_buf : "vfft_create: out of memory (the row child's store)");
        _vfft_warn("%s [the row child of the lane-major interleaved 2D %s batch %dx%d x %zu]", why,
                   _vfft_tname(cfg->transform), N1, N2, K);
        vfft_child_store_free(h->lm_rowS);
        _il2d_col_free(&h->il2d_col);
        free(h);
        return NULL;
    }
    //! The scratch that the backward column pass writes: the size of the spectrum.
    if (c2r && cfg->placement != VFFT_INPLACE)
    {
        h->lm_W = (vfft_real *)vfft_aligned_alloc((2 * (size_t)N1 * lanes + 8) * sizeof(vfft_real));
        //! Out of memory for that scratch: refused with that cause.
        if (!h->lm_W)
        {
            _vfft_warn("vfft_create: lane-major interleaved 2D %s batch %dx%d x %zu: out of memory (its backward "
                       "column scratch needs %.1f MB)", _vfft_tname(cfg->transform), N1, N2, K,
                       (2.0 * (double)N1 * (double)lanes + 8.0) * sizeof(vfft_real) / 1048576.0);
            vfft_destroy((vfft_plan)h->lm_row);
            vfft_child_store_free(h->lm_rowS);
            _il2d_col_free(&h->il2d_col);
            free(h);
            return NULL;
        }
    }
    /* The row pass goes in groups wherever the child runs a plain chain, which the group
     * kernels hold: a fold at an even N2, no Rader stage, no Bluestein and no turned prime
     * pass. A child at an odd N2 or N2 = 2 (a short kernel, or its lanes in pairs) has no fold for them. The size of a group
     * is that of the rule; a group of one is one block. It is set before the race, whose
     * candidates run the executor of this plan. */
    {
        const vfft_ilcol_t *rcol = &h->lm_row->il2d_col;
        //! One scratch for each worker, each a whole number of cache lines.
        if (!h->lm_row->lm_pair && rcol->nst > 0 && !rcol->nat && !rcol->blu && !rcol->tpc && rcol->wl <= 0 &&
            (c2r ? rcol->b[0] : rcol->f[0]) != NULL)
        {
            const int G = vfft_policy_lm_row_group(N1, N2, K, vfft_cpu_l1d_bytes());
            const size_t sz = ((size_t)N2 * (size_t)G * K + 8 + 7) & ~(size_t)7;
            const int ns = T > 1 ? T : 1;
            h->lm_gscr = (vfft_real *)vfft_aligned_alloc((size_t)ns * sz * sizeof(vfft_real));
            /* Out of memory for the scratch of the row pass: refused with that cause. The plan
             * has not retained the thread pool yet, so the destroy must not release it:
             * nthreads = 1 skips the release, as after the race below. */
            if (!h->lm_gscr)
            {
                _vfft_warn("vfft_create: lane-major interleaved 2D %s batch %dx%d x %zu: out of memory (its row "
                           "scratch needs %.1f MB)", _vfft_tname(cfg->transform), N1, N2, K,
                           (double)ns * (double)sz * sizeof(vfft_real) / 1048576.0);
                h->nthreads = 1;
                vfft_destroy((vfft_plan)h);
                return NULL;
            }
            h->lm_G = G;
            h->lm_gscr_sz = sz;
            h->lm_gscr_n = ns;
        }
    }
    if (T > 1)
    {
        rc.recalibrate = 0;
        (void)_lm2d_clones_build(h, &rc, T);
    }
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
        _lm2d_clones_drop(h);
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
#endif // VFFT_IL_LM_BATCH2DR_IL_H
