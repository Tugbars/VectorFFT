/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/*!
 * @file fft2d_create_il.h
 * @brief The create of the interleaved 2D plans, complex and real, and of the contiguous
 *        batches of rank 2 to 7.
 *
 * _vfft_create_2d_il builds the plan of one 2D transform: it settles the column pass, the
 * row plan and every form that the plan can take, in an order in which each race runs on
 * what the earlier ones chose, and records the choices on the row of the plan. The passes,
 * their threaded forms and the races themselves are in il/rank2/il2d_tier.h; the row pass
 * and the column plan of a real plan are in il/rank2/il2d_real_plan.h. _vfft_create_pq_il
 * builds a contiguous batch (il/rank2/plane_queue.h) over the plan of one transform.
 * il/il_create.h chooses between them.
 *
 * A request that cannot be served is refused with a warning. The split library is never
 * used in place of the interleaved one.
 *
 * Its place in vfft.c matters: it calls static functions of vfft.c, so il/il_create.h
 * includes it after they are defined.
 */
#ifndef VFFT_IL_FFT2D_CREATE_IL_H
#define VFFT_IL_FFT2D_CREATE_IL_H

/*! Runs one plan of the check on the seed plane: out of place, from the seed into buf; in
 *  place, buf is laid from the seed and the plan runs with its input as its output, as the
 *  batch runs it. A real plan in place refuses a destination of its own. */
static void _pq_probe_run(struct vfft_plan_s *p, vfft_dir_t dir, int ip,
                          const vfft_real *seed, vfft_real *buf, size_t sn)
{
    if (ip)
    {
        memcpy(buf, seed, sn * sizeof(vfft_real));
        _vfft_exec6((vfft_plan)p, dir, buf, NULL, buf, NULL);
    }
    else
        _vfft_exec6((vfft_plan)p, dir, (vfft_real *)seed, NULL, buf, NULL);
}
/*! Compares two outputs of the check over its region: rows of cols reals, at the given
 *  pitch. The region is one row of the whole block; or, for C2R in place, the real columns:
 *  the pad after the reals of a row belongs to no output, and two plans leave it differently.
 *  It gives the largest magnitude, the largest difference, and whether the two regions are
 *  the same bit for bit. */
static void _pq_probe_cmp(const vfft_real *a, const vfft_real *b, size_t rows, size_t pitch,
                          size_t cols, double *mx, double *md, int *same)
{
    size_t r, i;
    *mx = 0.0; *md = 0.0; *same = 1;
    for (r = 0; r < rows; r++)
    {
        const vfft_real *pa = a + r * pitch, *pb = b + r * pitch;
        if (memcmp(pa, pb, cols * sizeof(vfft_real)) != 0) *same = 0;
        for (i = 0; i < cols; i++)
        {
            const double m = pa[i] < 0 ? -pa[i] : pa[i];
            const double d = pa[i] - pb[i];
            if (m > *mx) *mx = m;
            if ((d < 0 ? -d : d) > *md) *md = d < 0 ? -d : d;
        }
    }
}

//! Frees a set of clones: the plans and the array; the count is set to zero.
static void _pq_drop_clones(struct vfft_plan_s ***set, int *n)
{
    int t;
    if (*set)
        for (t = 0; t < *n; t++)
            if ((*set)[t])
                vfft_destroy((vfft_plan)(*set)[t]);
    free(*set);
    *set = NULL;
    *n = 0;
}

/*! Creates a plan of one transform for a batch of K: the first plan, or a clone. What it races, it
 *  races as one of K. root is the store of the batch where the plan has a private store
 *  (vfft_policy_pq_own_rows), and else NULL: the 1D shortlists are those of the batch's store. */
static struct vfft_plan_s *_pq_create_one(const vfft_cfg_t *ic, size_t K, struct vfft_wisdom_s *root, const vfft_cfg_t *cfg)
{
    struct vfft_wisdom_s *const prev = _il2d_sl_root;
    const vfft_cfg_t *const prevc = _il2d_sl_root_cfg;
    struct vfft_plan_s *p;
    if (root)
    {
        _il2d_sl_root = root;
        _il2d_sl_root_cfg = cfg;
    }
    _il2d_part_planes *= K; //! a plane of a batch
    p = (struct vfft_plan_s *)_vfft_create_cfg(ic);
    _il2d_part_planes /= K;
    _il2d_sl_root = prev;
    _il2d_sl_root_cfg = prevc;
    return p;
}

/*!
 * @brief Creates a contiguous batch of K transforms of rank 2 to 7 (il/rank2/plane_queue.h).
 *
 * The batch is a wrapper over one plan of a single transform, built for the thread count of
 * the caller and run K times, at the distance from one transform to the next. The caller of
 * this function has already refused every layout, geometry and transform that the wrapper
 * cannot hold. Rank 2 is a batch of planes, rank 3 of volumes, and rank 4 to 7 of blocks:
 * complex in either placement, and real out of place (il/rank3/fftnd_realn_il.h). On
 * several threads, the clones of the queue and of the groups are built and checked here,
 * and the way that the batch runs is read from its row or raced.
 *
 * @param cfg  the request
 * @param W    the wisdom bundle
 * @param K    the number of transforms
 * @return the plan; NULL when the plan of a single transform cannot be created
 */
static vfft_plan _vfft_create_pq_il(const vfft_cfg_t *cfg,
                                    struct vfft_wisdom_s *W,
                                    size_t K)
{
    const int rankq = cfg->dims;      //! the rank: 2 to 7
    const int rank3 = (rankq == 3);
    const int N1q = cfg->n[0], N2q = cfg->n[1], N3q = rankq >= 3 ? cfg->n[2] : 0;
    size_t leadq = 1;                 //! the product of the extents before the last
    const size_t lastq = (size_t)cfg->n[rankq - 1];
    const size_t hlq = lastq / 2 + 1; //! the bins of a half-spectrum row
    const int ipq = (cfg->placement == VFFT_INPLACE);
    char shape[96];
    vfft_cfg_t ic;
    struct vfft_plan_s *h;
    struct vfft_wisdom_s *oneS = NULL, *root = NULL; //!< the private store of the plan of one transform
    vw2_key_t bk;                                    //!< and the row of the batch, which keeps it
    {
        size_t off = 0;
        int i;
        shape[0] = 0;
        for (i = 0; i < rankq; i++)
        {
            const int w = off < sizeof shape ? snprintf(shape + off, sizeof shape - off, "%s%d", i ? "x" : "", cfg->n[i]) : 0;
            if (w > 0)
                off += (size_t)w;
            if (i < rankq - 1)
                leadq *= (size_t)cfg->n[i];
        }
    }
    ic = *cfg;
    ic.howmany = 1;
    /* The leave to overwrite the input belongs to the plan of a single transform
     * (il/planning/policy_il.h). The first plan and its serial clones have to be one and the
     * same plan, and with that leave a threaded first plan would not qualify where its
     * clones would. The check of the clones also reads one plane through every plan. */
    ic.destroy_input = 0;
    h = (struct vfft_plan_s *)vfft_plain_calloc(1, sizeof *h);
    if (!h)
    {
        _vfft_warn("vfft_create: interleaved %s batch %s x %zu: out of memory (the plan)", _vfft_tname(cfg->transform), shape, K);
        return NULL;
    }
    h->transform = cfg->transform;
    h->placement = cfg->placement;
    h->layout = (int)cfg->layout;
    h->N = N1q;
    h->N2 = N2q;
    h->N3 = N3q;
    //! Rank 4 to 7: the extents after the third.
    if (rankq > 3)
    {
        h->N4 = cfg->n[3];
        h->N5 = rankq > 4 ? cfg->n[4] : 0;
        h->N6 = rankq > 5 ? cfg->n[5] : 0;
        h->N7 = rankq > 6 ? cfg->n[6] : 0;
    }
    h->K = K;
    h->nthreads = _vfft_plan_threads(cfg);
    h->pq_n = K;
    //! Where the caches do not hold the batch, its plan of one transform is stored on its own row.
    if (_il2d_shortlist_on(W) && vfft_policy_pq_own_rows(N1q, (long long)(leadq / (size_t)N1q * lastq), K, ipq))
    {
        _pq_row_key(h, cfg, &bk);
        oneS = vfft_child_store_for(&W->vw2, &bk, "one_");
        if (oneS)
        {
            root = W;
            ic.wisdom = (vfft_wisdom *)oneS;
            ic.wisdom_write = 0;
        }
    }
    h->pq_inner = _pq_create_one(&ic, K, root, cfg); //! it warns by itself
    if (!h->pq_inner)
    {
        vfft_child_store_free(oneS);
        free(h);
        return NULL;
    }
    /* The distance from one transform to the next, in real values: a block of the size of one
     * transform, one after another, which is the contiguous geometry of a batch. */
    if (cfg->transform == VFFT_C2C)
    {
        h->pq_sdist = 2 * leadq * lastq;
        h->pq_ddist = h->pq_sdist;
    }
    else if (ipq)
    {
        /* In place: one padded plane or volume for each transform, every row of
         * 2 (N_last/2 + 1) doubles, with the reals first and the bins over them: the layout of
         * a single transform in place, K times. */
        h->pq_sdist = 2 * leadq * hlq;
        h->pq_ddist = h->pq_sdist;
    }
    else if (cfg->transform == VFFT_R2C)
    {
        h->pq_sdist = leadq * lastq;
        h->pq_ddist = 2 * leadq * hlq;
    }
    else
    {
        h->pq_sdist = 2 * leadq * hlq;
        h->pq_ddist = leadq * lastq;
    }
    /* The clones of the queue: serial plans, because a worker of the queue must not ask the
     * pool for workers. They are created from the rows that the first plan has just recorded,
     * and each is checked on one plane. Any mismatch frees the set, and the batch then runs
     * as the loop over its transforms. */
    if (h->nthreads > 1 && K >= 2)
    {
        /* h->nthreads is at most the live setting already (_vfft_plan_threads), so the pool
         * bounds it by its workers and by the size of the argument array. _pq_execute bounds
         * pq_wn in the same way. */
        int T = thread_pool_workers_for(h->nthreads);
        const vfft_dir_t pd = (cfg->transform == VFFT_C2R)
                                  ? VFFT_BACKWARD
                                  : VFFT_FORWARD;
        vfft_real *ps, *p0, *p1;
        int t, ok = 1;
        /* The region that the check compares: the whole block; or, for C2R in place, the real
         * columns: leadq rows of lastq reals, at the padded pitch. */
        const int c2r_ip = ipq && cfg->transform == VFFT_C2R;
        const size_t prow = c2r_ip ? leadq : 1;
        const size_t ppitch = c2r_ip ? 2 * hlq : h->pq_ddist;
        const size_t pcols = c2r_ip ? lastq : h->pq_ddist;
        if ((size_t)T > K)
            T = (int)K;
        ic.nthreads = 1;
        ic.wisdom_write = 0;
        /* The first plan kept the flag of the caller, and has raced and recorded already. A
         * clone with the flag would race the same plan T more times, where a clone is meant
         * to repeat what the first plan recorded. */
        ic.recalibrate = 0;
        ps = (vfft_real *)vfft_aligned_alloc(h->pq_sdist * sizeof(vfft_real));
        p0 = (vfft_real *)vfft_aligned_alloc(h->pq_ddist * sizeof(vfft_real));
        p1 = (vfft_real *)vfft_aligned_alloc(h->pq_ddist * sizeof(vfft_real));
        h->pq_w = (struct vfft_plan_s **)vfft_plain_calloc(
            (size_t)T, sizeof *h->pq_w);
        if (ps && p0 && p1 && h->pq_w && T >= 2)
        {
            size_t i2;
#ifdef VFFT_FLOAT
            /* Noise, which a float holds exactly. A nearly constant plane leaves every output but the
             * first few near zero, below the tolerance of a float, where any two plans would agree. */
            unsigned sd = 0x9e3779b9u ^ ((unsigned)h->pq_sdist << 1); //!< odd, so never zero
            for (i2 = 0; i2 < h->pq_sdist; i2++)
            {
                sd ^= sd << 13;
                sd ^= sd >> 17;
                sd ^= sd << 5;
                ps[i2] = (vfft_real)((double)(sd >> 8) / (double)(1u << 24) - 0.5);
            }
#else
            for (i2 = 0; i2 < h->pq_sdist; i2++)
                ps[i2] = 1.0 + 1e-6 * (double)(i2 & 511);
#endif
            /* The check. The clones are created from the row of one thread, and the first plan
             * from the row of its own thread count: two plans that may differ in their
             * rounding. A demand for the same bits as the first plan would fail whenever the
             * rows differ, and the queue would never run. What the queue needs is that every
             * worker computes the same transform. So the clones have to agree among
             * themselves bit for bit (they are one plan, repeated), and with the first plan to
             * a tolerance that catches a broken clone and not another rounding. A plan in
             * place runs every one of them on its own copy of the seed, with its input as its
             * output, as _pq_probe_run does. */
            _pq_probe_run(h->pq_inner, pd, ipq, ps, p0, h->pq_sdist);
            for (t = 0; t < T && ok; t++)
            {
                h->pq_w[t] = _pq_create_one(&ic, K, root, cfg);
                if (!h->pq_w[t])
                {
                    ok = 0;
                    break;
                }
                //! The first clone: the reference for the rest, within VFFT_SAME_TOL of the first plan.
                if (t == 0)
                {
                    double mx, md;
                    int same;
                    _pq_probe_run(h->pq_w[0], pd, ipq, ps, p1, h->pq_sdist);
                    _pq_probe_cmp(p0, p1, prow, ppitch, pcols, &mx, &md, &same);
                    if (!(md <= VFFT_SAME_TOL * (mx > 0 ? mx : 1.0)))
                        ok = 0;
                }
                else
                {
                    double mx, md;
                    int same;
                    _pq_probe_run(h->pq_w[t], pd, ipq, ps, p0, h->pq_sdist);
                    _pq_probe_cmp(p0, p1, prow, ppitch, pcols, &mx, &md, &same);
                    if (!same)
                        ok = 0;
                }
            }
            if (ok)
                h->pq_wn = T;
            else
            {
                _vfft_warn("%s queue %s: a clone did not build, "
                           "or the clones disagree (bitwise among "
                           "themselves, %.0e against the primary) — "
                           "queue declines, the serial loop serves",
                           rankq > 3 ? "block" : rank3 ? "volume" : "plane", shape, VFFT_SAME_TOL);
                for (t = 0; t < T; t++)
                    if (h->pq_w[t])
                        vfft_destroy(h->pq_w[t]);
                free(h->pq_w);
                h->pq_w = NULL;
                h->pq_wn = 0;
            }
            /* The clones of the groups, for a real batch of rank 3 and a complex batch of rank 4
             * to 7 (vfft_policy_pq_groups_ok in il/planning/policy_il.h): K plans for
             * G = T / K threads, each the plan of one volume at G threads. Such a plan reads
             * the row of the single volume at nthreads = G or, where the batch keeps rows of
             * its own (vfft_policy_pq_own_rows), the one_ row at nthreads = G on the row of the
             * batch: the first clone races where the row is missing, and the others repeat it;
             * the rows are saved with those of the first plan, and the clones themselves save
             * nothing. When the request
             * recalibrates, the first clone holds the flag and races its row again, and the
             * others repeat it. Every clone has to be able to run as a group
             * (_ilndr_group_ok in il/rank3/fftnd_real_il.h). The check is the same: the first
             * within VFFT_SAME_TOL of the first plan, the others bit for bit the first. A plan that
             * cannot run as a group, a clone that does not build, or a failed check leaves no
             * set: the groups are then no candidate of the race. */
            if (h->pq_wn > 0 && rankq >= 3 && vfft_policy_pq_groups_ok(cfg, K, h->nthreads))
            {
                const int G = h->nthreads / (int)K;
                int okg = 1, declined = 0, ng = 0;
                h->pq_g = (struct vfft_plan_s **)vfft_plain_calloc(K, sizeof *h->pq_g);
                h->pq_bar = (_vfft_grp_barrier_t *)vfft_aligned_alloc(K * sizeof *h->pq_bar);
                if (h->pq_g && h->pq_bar)
                {
                    ic.nthreads = G;
                    //! The output of the first plan, again.
                    _pq_probe_run(h->pq_inner, pd, ipq, ps, p0, h->pq_sdist);
                    for (t = 0; t < (int)K && okg; t++)
                    {
                        double mx, md;
                        int same;
                        ic.recalibrate = (t == 0) ? cfg->recalibrate : 0;
                        h->pq_g[t] = _pq_create_one(&ic, K, root, cfg);
                        ng = t + 1;
                        if (!h->pq_g[t])
                        {
                            okg = 0;
                            break;
                        }
                        if (!(cfg->transform == VFFT_C2C ? _ilnd_group_ok(h->pq_g[t]->ilnd, G)
                                                         : _ilndr_group_ok(h->pq_g[t]->ilndr, G)))
                        {
                            okg = 0;
                            declined = 1;
                            break;
                        }
                        _pq_probe_run(h->pq_g[t], pd, ipq, ps, t == 0 ? p1 : p0, h->pq_sdist);
                        _pq_probe_cmp(p0, p1, prow, ppitch, pcols, &mx, &md, &same);
                        if (t == 0 ? !(md <= VFFT_SAME_TOL * (mx > 0 ? mx : 1.0)) : !same)
                            okg = 0;
                    }
                }
                else
                    okg = 0;
                if (okg)
                {
                    h->pq_gn = (int)K;
                    h->pq_G = G;
                }
                else
                {
                    if (declined)
                    {
                        if (getenv("VFFT_IL2D_LOG"))
                            fprintf(stderr, "[pq] %s P=%zu T=%d: the plan at G=%d cannot run as a group "
                                            "(serial verdict, a Rader column stage, or the in-place c2r walk): "
                                            "groups arm absent\n", shape, K, h->nthreads, G);
                    }
                    else
                        _vfft_warn("volume queue %s: a G=%d clone did not build, or the clones "
                                   "disagree (bitwise among themselves, %.0e against the primary) "
                                   "— the groups arm is absent, loop and queue race",
                                   shape, G, VFFT_SAME_TOL);
                    _pq_drop_clones(&h->pq_g, &ng);
                    vfft_aligned_free(h->pq_bar);
                    h->pq_bar = NULL;
                    h->pq_gn = 0;
                }
            }
        }
        vfft_aligned_free(ps);
        vfft_aligned_free(p0);
        vfft_aligned_free(p1);
        if (h->pq_wn > 0)
            _pq_mt_replay_or_race(h, W, cfg); //! a row for each shape, K and thread count
        //! The clones of the ways that lost are freed: the plan keeps its way for its whole life.
        if (h->pq_mt != 1)
            _pq_drop_clones(&h->pq_w, &h->pq_wn);
        if (h->pq_mt != 2)
        {
            _pq_drop_clones(&h->pq_g, &h->pq_gn);
            vfft_aligned_free(h->pq_bar);
            h->pq_bar = NULL;
        }
    }
    //! The rows of the plan of one transform go on the row of the batch, which its race has written by now.
    if (oneS && vw2_pq_row_ensure(&W->vw2, &bk) && vfft_child_row_update(&W->vw2, &bk, "one_", oneS))
        _vw2_persist(W, cfg);
    vfft_child_store_free(oneS);
    return h;
}

/*!
 * @brief Creates the plan of one interleaved 2D transform, complex or real.
 *
 * @param cfg  the request
 * @param W    the wisdom bundle
 * @param K    the batch count, stored on the plan: 1 here
 * @return the plan; NULL, with a warning, when the request is refused
 */
static vfft_plan _vfft_create_2d_il(const vfft_cfg_t *cfg,
                                   struct vfft_wisdom_s *W,
                                   size_t K)
{
    int N1 = cfg->n[0], N2 = cfg->n[1];
    //! The plan, filled at the end: allocated here, where a create without memory holds nothing yet.
    struct vfft_plan_s *const h = (struct vfft_plan_s *)vfft_plain_calloc(1, sizeof *h);
    if (!h)
    {
        _vfft_warn("vfft_create: IL 2D %s %dx%d: out of memory (the plan)", _vfft_tname(cfg->transform), N1, N2);
        return NULL;
    }
    /* The 2D plan of the interleaved library. A plan without a row races its chain and its
     * forms, and records them; a request that cannot be served is refused with a warning. The
     * split library is never used in its place. */
    struct vfft_plan_s *il2d_row = NULL;
    struct vfft_wisdom_s *il2d_rowS = NULL, *il2d_turnS = NULL, *il2d_cskS = NULL, *il2d_tpcS = NULL;
    vw2_key_t il2d_pk;     //! the key of the row of this plan: the rows of its child plans go on it
    char il2d_fm[64] = ""; //! the forms of the stages; recorded again once the row exists
    int il2d_nst = 0;
    int il2d_wc = 0;
    int il2d_wl = 0, il2d_cut = 0, il2d_tfuse = 0;
    //! What the row holds: the band, the folded rows, the way of the rows.
    int il2d_bwl = -1, il2d_btf = -1, il2d_bro = -1;
    //! The thread count of the plan: it is in the key of its rows.
    const int il2d_T = _vfft_plan_threads(cfg) > 0 ? _vfft_plan_threads(cfg) : 1;
    /* A real plan in place has one padded plane, races of its own and rows of its own
     * (pl=ip). For the row of a complex plan see il2d_cip below. il2d_ipP is the
     * row pitch of that plane, in complex values: the hp1 of the caller, or the pitch of the
     * rule for a plan that chooses its own pitch (owned_buffers = 1). A plan off hp1 is the
     * plan at its own pitch (il2d_ip = 2): the choices that depend on the pitch are its own,
     * under the tokens with _p on the row. */
    const size_t il2d_hp = (size_t)N2 / 2 + 1;
    const size_t il2d_ipP = (cfg->transform != VFFT_C2C && cfg->placement == VFFT_INPLACE)
                                ? (cfg->owned_buffers ? vfft_policy_il2d_ip_pitch(il2d_hp) : il2d_hp) : 0;
    const int il2d_ip = il2d_ipP ? (il2d_ipP != il2d_hp ? 2 : 1) : 0;
    int il2d_staged = 0, il2d_pitch = 0;
    vfft_real *il2d_bandscr = NULL;
    vfft_real *il2d_rscr = NULL;
    int il2d_oddn2 = 0;                                  //! 1: a real plan with an odd N2
    vfft_real *il2d_orbuf = NULL;                        //! its buffer: two rows of 2 N2
    int il2d_blu = 0;                                    //! the M of a Bluestein of the column axis
    int il2d_bblu = -1;                                  //! blu= of the row; -1: not raced
    int il2d_rowb = 0;                                   //! the way 2 of the rows: the row kernel
    vfft_il2p_fn il2d_rowb_f = NULL, il2d_rowb_b = NULL; //! its kernels at N2
    vfft_il2p_fn il2d_rowt_f = NULL, il2d_rowt_b = NULL; //! the kernels of the turned form at N2
    int il2d_rowb2 = 0;                                  //! the way 3 of the rows: the two passes
    vfft_il2p_fn il2d_rowb2_leaf_f = NULL, il2d_rowb2_mid_f = NULL, il2d_rowb2_t2t_b = NULL, il2d_rowb2_n1_b = NULL;
    vfft_real *il2d_rowb2_scr = NULL;
    int il2d_rowb2_ch = 0;                               //! the rows in a chunk of the two passes
    int il2d_turn = 0;                                   //! the turned form
    int il2d_csk = 0;                                    //! the skewed form
    vfft_real *il2d_csk_scr = NULL;
    struct vfft_plan_s *il2d_csk_row = NULL;
    vfft_il2p_fn il2d_csk_f = NULL, il2d_csk_b = NULL;
    struct vfft_plan_s *il2d_turn_plan = NULL;
    vfft_real *il2d_turn_scr = NULL;
    int il2d_nat = 0; //! natural order: the last stage redirected
    int *il2d_natperm = NULL;
    vfft_real *il2d_natscr = NULL;
    /* The order in the key of the rows of this plan. A natural plan races its chain in the
     * natural pass, and records on its own row, ord=nat. It never shares the chain of the
     * row of the scrambled order. */
    const int il2d_ord = vfft_policy_ord_rankn(cfg);
    const int il2d_cip = _il2d_ip_row(cfg); //!< and the placement in the key of the row of a complex plan
    int il2d_tbl_done = 0;                 //! 1: the tables of N1 are built already
    vfft_real *il2d_bluchf = NULL, *il2d_bluchb = NULL;
    vfft_real *il2d_blukf = NULL, *il2d_blukb = NULL;
    vfft_real *il2d_bluscr = NULL;
    int il2d_tpc = 0;                      //! the turned prime pass
    struct vfft_plan_s *il2d_tpcplan = NULL;
    struct vfft_plan_s **il2d_tpcw = NULL; //! its clones, for the threaded form
    int il2d_tpcw_n = 0;
    void *il2d_rd0 = NULL;                 //! the engine of a Rader stage (rd0 of the descriptor)
    int il2d_axis_raced = 0;               //! 1: the race of the whole execute ran in this create
    //! 1: the child plan is new to this plan, and the final of the child runs (_il2d_child_final).
    int il2d_row_due = 0, il2d_turn_due = 0, il2d_csk_due = 0;
    vfft_real *il2d_tpcscr = NULL;
    //! The column pass of a real plan: held here (il2d_rcol_own) until the plan takes it.
    vfft_ilcol_t il2d_rcol;
    int il2d_rcol_own = 0;
    int il2d_bcmt = -1, il2d_bcmtt = -1; //! cmt= and cmtt= of the row: the threaded column pass
    int il2d_R[8] = { 0 }, il2d_L[8] = { 0 };
    vfft_il2p_fn il2d_f[8] = { 0 }, il2d_b[8] = { 0 };
    vfft_real *il2d_tf[8] = { 0 }, *il2d_tb[8] = { 0 };
    if (cfg->transform == VFFT_C2C &&
        cfg->layout == VFI_LAYOUT_IL)
    {
        vfft_ilcol_t col; //!< the column pass, which the plan takes over
        /* The column pass (_il2d_col_build in il/rank2/il2d_tier.h, the function that a plan of
         * rank 3 and above runs for each column axis): the chain, the forms, the Bluestein,
         * natural order, the race between the chain and the Bluestein, and the tables. The
         * locals of this function take its result, and they are copied to h->il2d_col where
         * the plan is filled, further down. */
        {
            const vw2_ilcol_key_t ck = { 2, N1, N2, 0, il2d_ord, 0, 0, il2d_T, il2d_cip };
            memset(&col, 0, sizeof col);
            if (!_il2d_col_build(W, cfg, &ck, N1, (size_t)N2,
                                 vfft_policy_rankn_axis_nat(2, 0, il2d_ord), &col,
                                 il2d_fm, sizeof il2d_fm, &il2d_bwl, &il2d_btf,
                                 &il2d_bro, &il2d_bcmt, &il2d_bcmtt, &il2d_bblu, NULL))
            {
                free(h);
                return NULL;
            }
            /* The thread count of the plan is in the key of the row: a threaded plan reads a row
             * of its own, complete in itself, through the same tokens as a plan on one thread. */
            il2d_nst = col.nst;
            memcpy(il2d_R, col.R, sizeof il2d_R);
            memcpy(il2d_L, col.L, sizeof il2d_L);
            memcpy(il2d_f, col.f, sizeof il2d_f);
            memcpy(il2d_b, col.b, sizeof il2d_b);
            memcpy(il2d_tf, col.tf, sizeof il2d_tf);
            memcpy(il2d_tb, col.tb, sizeof il2d_tb);
            il2d_blu = col.blu;
            il2d_bluchf = col.bluchf; il2d_bluchb = col.bluchb;
            il2d_blukf = col.blukf; il2d_blukb = col.blukb;
            il2d_bluscr = col.bluscr;
            il2d_tpc = col.tpc;
            il2d_tpcplan = col.tpcplan;
            il2d_tpcw = col.tpcw;
            il2d_tpcw_n = col.tpcw_n;
            il2d_tpcscr = col.tpcscr;
            il2d_tpcS = col.tpcS;
            il2d_rd0 = col.rd0;
            il2d_nat = col.nat;
            il2d_natperm = col.natperm;
            il2d_natscr = col.natscr;
            il2d_tbl_done = 1; //! the builder made the tables
        }
        {
            vfft_cfg_t rc;
            memset(&rc, 0, sizeof rc);
            rc.transform = VFFT_C2C;
            rc.placement = VFFT_INPLACE;
            rc.rigor = cfg->rigor;
            rc.dims = 1;
            rc.n[0] = N2;
            rc.howmany = 1;
            rc.order = VFI_ORDER_NATURAL;
            rc.layout = VFI_LAYOUT_IL;
            rc.nthreads = 1;
            /* The row plan, as a child: a private store, filled from the row of this plan (the
             * rp_ tokens). It never reads or writes a 1D row. */
            {
                const vw2_ilcol_key_t ck2 = { 2, N1, N2, 0, il2d_ord, 0, 0, il2d_T, il2d_cip };
                vw2__ilcol_key(&ck2, &il2d_pk);
                il2d_rowS = vfft_child_store_for(&W->vw2, &il2d_pk, "rp_");
                //! The child of a four-step (il/rank1/k1_fourstep.h) takes its rows from there.
                if (il2d_rowS && il2d_rowS->vw2.nrec == 0)
                {
                    struct vfft_wisdom_s *fsr = _k1fs_child_row_store(N1, N2);
                    if (fsr)
                    {
                        vfft_child_store_free(il2d_rowS);
                        il2d_rowS = fsr;
                    }
                }
            }
            rc.wisdom = (vfft_wisdom *)il2d_rowS;
            rc.wisdom_write = 0;
            rc.recalibrate = cfg->recalibrate;
            il2d_row = il2d_rowS ? _il2d_child_create(W, cfg, &rc, &il2d_rowS, &il2d_row_due) : NULL;
            if (il2d_row && !il2d_blu && !il2d_tbl_done &&
                _il2d_build_tables(N1, il2d_nst, il2d_R,
                                   il2d_L, il2d_tf, il2d_tb))
            {
                vfft_destroy(il2d_row);
                il2d_row = NULL;
            }
            if (!il2d_row)
            {
                _vfft_warn("vfft_create: IL 2D c2c %dx%d — native "
                           "row child / stage tables failed; "
                           "unsupported (no wrapper by owner law)",
                           N1, N2);
                vfft_child_store_free(il2d_rowS);
                _il2d_col_free(&col);
                free(h);
                return NULL;
            }
            /* The row kernel (ro=2): the kernel of N2 that takes a run of rows in one call, with
             * no call for each row. It is set wherever the length has one; the race of the
             * whole execute, the row, or VFFT_IL2D_ROWOOP=2 decides whether the plan runs it.
             * A row that holds ro=2 where this build has no such kernel is raced again, and
             * no other way runs in its place. */
            il2d_rowb_f = vfft_il_row_fn(N2, 0);  //! the row kernel of N2
            il2d_rowb_b = vfft_il_row_fn(N2, 1);
            if (!il2d_rowb_f || !il2d_rowb_b)
                il2d_rowb_f = il2d_rowb_b = NULL;
            il2d_rowt_f = vfft_il_rowt_fn(N2, 0); //! the row kernel of N2 that stores turned
            il2d_rowt_b = vfft_il_rowt_fn(N2, 1);
            if (!il2d_rowt_f || !il2d_rowt_b)
                il2d_rowt_f = il2d_rowt_b = NULL;
            if (il2d_row && il2d_bro == 2)
            {
                if (il2d_rowb_f && !vfft_dev_switch("VFFT_IL2D_ROWOOP"))
                    il2d_rowb = 1;
                else if (!il2d_rowb_f)
                    il2d_bro = -1;
            }
            if (il2d_row && il2d_rowb_f && vfft_dev_switch("VFFT_IL2D_ROWOOP") &&
                atoi(vfft_dev_switch("VFFT_IL2D_ROWOOP")) == 2)
                il2d_rowb = 1;
            /* The two passes of the row plan (ro=3): the two stages of the row plan, through the
             * forms of its four stage kernels that loop over rows: for each chunk of rows, one
             * call for each stage, through a contiguous scratch for each worker. They are set
             * when the row plan is a pair whose kernels all have such forms; the race of the
             * whole execute, the row (ro=3), or VFFT_IL2D_ROWOOP=3 decides. Where the row plan
             * is ZCP, the race builds the pairs that it times (_il2d_pairs_build), and the one
             * that wins becomes the row plan. */
            if (il2d_row && il2d_row->k1il2p)
            {
                const vfft_il2p_plan_t *pp = il2d_row->k1il2p;
                il2d_rowb2_leaf_f = _il2d_rowloop_twin(pp->leaf_f);
                il2d_rowb2_mid_f = _il2d_rowloop_twin(pp->mid_f);
                il2d_rowb2_t2t_b = _il2d_rowloop_twin(pp->t2t_b);
                il2d_rowb2_n1_b = _il2d_rowloop_twin(pp->n1_b_r2);
                if (il2d_rowb2_leaf_f && il2d_rowb2_mid_f && il2d_rowb2_t2t_b && il2d_rowb2_n1_b)
                {
                    const int Tn = _vfft_plan_threads(cfg) > 0 ? _vfft_plan_threads(cfg) : 1;
                    il2d_rowb2_scr = (vfft_real *)vfft_aligned_alloc((size_t)Tn * 2 * (size_t)VFFT_IL2D_RB2_CHUNK
                                                            * (size_t)N2 * sizeof(vfft_real));
                }
                if (!il2d_rowb2_scr)
                    il2d_rowb2_leaf_f = il2d_rowb2_mid_f = il2d_rowb2_t2t_b = il2d_rowb2_n1_b = NULL;
            }
            if (il2d_row && il2d_bro == 3)
            {
                if (il2d_rowb2_leaf_f && !vfft_dev_switch("VFFT_IL2D_ROWOOP"))
                    il2d_rowb2 = 1;
                else if (!il2d_rowb2_leaf_f)
                    il2d_bro = -1;
            }
            if (il2d_row && il2d_rowb2_leaf_f && vfft_dev_switch("VFFT_IL2D_ROWOOP") &&
                atoi(vfft_dev_switch("VFFT_IL2D_ROWOOP")) == 3)
                il2d_rowb2 = 1;
            /* The turned form: the whole plane through the 1D engine. The row kernel stores its
             * results turned into a scratch of N2 x N1; the N2 columns run there as rows,
             * through the in-place natural 1D plan of N1; and one pass turns the plane back.
             * It is for a natural plan whose N2 has such a row kernel, and whose N1 has an
             * in-place 1D plan, which is created here as a child. The race of the whole
             * execute decides, with one candidate; the choice is recorded as turn=1, and
             * VFFT_IL2D_ROWOOP=4 sets it by hand. Where the rule takes the turned form away
             * (vfft_policy_il2d_turn_races in il/planning/policy_il.h: an odd column, or a
             * composite one on one thread larger than the L1), neither the plan of N1 nor
             * the candidate is built, and a row that holds turn=1 is raced again. */
            if (il2d_row && !il2d_blu && il2d_rowt_f && vfft_policy_rankn_axis_nat(2, 0, il2d_ord) &&
                !vfft_policy_il2d_turn_races(N1, N2, il2d_T))
            {
                if (vw2_2d_il_tok_geti(&W->vw2, N1, N2, il2d_ord, il2d_T, "turn", 0, il2d_cip) == 1)
                    il2d_bro = -1;
            }
            else if (il2d_row && !il2d_blu && il2d_rowt_f && vfft_policy_rankn_axis_nat(2, 0, il2d_ord))
            {
                vfft_cfg_t tc;
                memset(&tc, 0, sizeof tc);
                tc.transform = VFFT_C2C;
                tc.placement = VFFT_INPLACE;
                tc.rigor = cfg->rigor;
                tc.dims = 1;
                tc.n[0] = N1;
                tc.howmany = 1;
                tc.order = VFI_ORDER_NATURAL;
                tc.layout = VFI_LAYOUT_IL;
                tc.nthreads = 1;
                //! The turn plan, as a child: its tokens on the row are turn_.
                il2d_turnS = vfft_child_store_for(&W->vw2, &il2d_pk, "turn_");
                tc.wisdom = (vfft_wisdom *)il2d_turnS;
                tc.wisdom_write = 0;
                tc.recalibrate = cfg->recalibrate;
                il2d_turn_plan = il2d_turnS ? _il2d_child_create(W, cfg, &tc, &il2d_turnS, &il2d_turn_due) : NULL;
                if (il2d_turn_plan)
                {
                    il2d_turn_scr = (vfft_real *)vfft_aligned_alloc(2 * VFFT_IL2D_TURN_PITCH(N1) * (size_t)N2 * sizeof(vfft_real));
                    if (!il2d_turn_scr)
                    {
                        vfft_destroy(il2d_turn_plan);
                        il2d_turn_plan = NULL;
                    }
                }
                if (il2d_turn_plan && !vfft_dev_switch("VFFT_IL2D_ROWOOP") &&
                    vw2_2d_il_tok_geti(&W->vw2, N1, N2, il2d_ord, il2d_T, "turn", 0, il2d_cip) == 1)
                    il2d_turn = 1;
                if (il2d_turn_plan && vfft_dev_switch("VFFT_IL2D_ROWOOP") && atoi(vfft_dev_switch("VFFT_IL2D_ROWOOP")) == 4)
                    il2d_turn = 1;
            }
            /* The skewed form (csk): a column chain of one stage writes a scratch at the pitch
             * N2 + 8, and the rows move it into the plane. The scratch, and the out-of-place
             * 1D plan of N2 (for a call for each row from the scratch; the row kernel and the
             * two passes need none), are built whenever N1 has a kernel that is the whole
             * column pass. The race of the whole execute decides, together with the ways of
             * the rows; the choice is recorded as csk=1, and VFFT_IL2D_CSK=1 sets it by hand.
             * The child of a four-step has no such form: the four-step multiplies by its
             * twiddles between the columns and the rows, in the row order of the column chain,
             * and this form has no place for them and leaves the rows in natural order. */
            //! 1: the row of the plan names the walk of il/rank2/il2d_srow.h: the skewed form is not built.
            const int il2d_srow_on = _il2d_srow_admits(N1, N2, il2d_ord, il2d_blu) &&
                                     _il2d_srow_named(W, cfg, N1, N2, il2d_ord, il2d_T);
            if (!_k1fs_child_is(N1, N2))
            {
#ifdef VFFT_FLOAT
                //! The last column stage of the chain [N1]: at 32 and 64 points its blocked form.
                il2d_csk_f = vfft_il2p_n1c_fn(N1, 0);
                il2d_csk_b = vfft_il2p_n1c_fn(N1, 1);
#else
                il2d_csk_f = vfft_k1_mono_ilc_fn(N1, 0);
                il2d_csk_b = vfft_k1_mono_ilc_fn(N1, 1);
#endif
            }
            if (!il2d_csk_f || !il2d_csk_b)
                il2d_csk_f = il2d_csk_b = NULL;
            /* It has a column stage of its own, the kernel of radix N1, which is natural by
             * construction: the form stands beside the chain of the row, whatever chain the
             * chain race has chosen. */
            if (il2d_row && !il2d_blu && il2d_csk_f && !il2d_srow_on)
            {
                il2d_csk_scr = (vfft_real *)vfft_aligned_alloc(2 * (size_t)N1 * ((size_t)N2 + 8) * sizeof(vfft_real));
                if (il2d_csk_scr)
                {
                    vfft_cfg_t oc;
                    memset(&oc, 0, sizeof oc);
                    oc.transform = VFFT_C2C;
                    oc.placement = VFFT_OUTOFPLACE;
                    oc.rigor = cfg->rigor;
                    oc.dims = 1;
                    oc.n[0] = N2;
                    oc.howmany = 1;
                    oc.order = VFI_ORDER_NATURAL;
                    oc.layout = VFI_LAYOUT_IL;
                    oc.nthreads = 1;
                    //! The row plan of the skewed form, as a child: its tokens are csk_.
                    il2d_cskS = vfft_child_store_for(&W->vw2, &il2d_pk, "csk_");
                    oc.wisdom = (vfft_wisdom *)il2d_cskS;
                    oc.wisdom_write = 0;
                    oc.recalibrate = cfg->recalibrate;
                    il2d_csk_row = il2d_cskS ? _il2d_child_create(W, cfg, &oc, &il2d_cskS, &il2d_csk_due) : NULL;
                }
                //! Only with its row plan, which a call for each row needs and which may be missing for want of memory.
                if (il2d_csk_row && !vfft_dev_switch("VFFT_IL2D_ROWOOP") && !vfft_dev_switch("VFFT_IL2D_CSK") &&
                    vw2_2d_il_tok_geti(&W->vw2, N1, N2, il2d_ord, il2d_T, "csk", 0, il2d_cip) == 1)
                    il2d_csk = 1;
                if (il2d_csk_row && vfft_dev_switch("VFFT_IL2D_CSK") && atoi(vfft_dev_switch("VFFT_IL2D_CSK")) == 1)
                    il2d_csk = 1;
            }
            /* The out-of-place row plan of the rows-first walk (il2d_rfw; _il2d_rfw_race_1t in
             * il/rank2/il2d_tier.h). A plan with a natural chain, on one thread and out of
             * place, moves its rows through the out-of-place 1D plan of N2: the one that the
             * skewed form builds above (csk_). Where the skewed form has none, it is built
             * here: when the row of the plan names the walk (rfw=), or when the plan has no
             * row yet and the walk is a candidate of its last race (the widths of the rule).
             * A plan whose row holds another walk builds none. */
            if (il2d_row && !il2d_blu && il2d_nat && il2d_nst >= 2 && !il2d_csk_row && !il2d_csk_scr &&
                cfg->placement == VFFT_OUTOFPLACE && il2d_T <= 1 && W && !W->vw2_off_2d)
            {
                int rw[3];
                const int named = !cfg->recalibrate && vw2_2d_il_tok_geti(&W->vw2, N1, N2, il2d_ord, il2d_T, "rfw", 0, il2d_cip) > 0;
                //! No row yet: the race of the whole execute runs below, also for a row with ro=1.
                const int cold = (il2d_bwl < 0 || il2d_bro < 0 || il2d_bro == 1) && !vfft_dev_switch("VFFT_IL2D_WL") &&
                                 !vfft_dev_switch("VFFT_IL2D_CSK") && !vfft_dev_switch("VFFT_IL2D_ROWOOP") && !vfft_dev_switch("VFFT_IL2D_TFUSE");
                const int pinned = vfft_dev_switch("VFFT_IL2D_RFW") && atoi(vfft_dev_switch("VFFT_IL2D_RFW")) > 0;
                if (pinned || (!vfft_dev_switch("VFFT_IL2D_RFW") &&
                               (named || (cold && vfft_policy_il2d_rowsfirst_widths(N1, N2, il2d_T, rw, 3) > 0))))
                {
                    vfft_cfg_t oc;
                    memset(&oc, 0, sizeof oc);
                    oc.transform = VFFT_C2C;
                    oc.placement = VFFT_OUTOFPLACE;
                    oc.rigor = cfg->rigor;
                    oc.dims = 1;
                    oc.n[0] = N2;
                    oc.howmany = 1;
                    oc.order = VFI_ORDER_NATURAL;
                    oc.layout = VFI_LAYOUT_IL;
                    oc.nthreads = 1;
                    //! The out-of-place row plan, as a child: its tokens are csk_.
                    il2d_cskS = vfft_child_store_for(&W->vw2, &il2d_pk, "csk_");
                    oc.wisdom = (vfft_wisdom *)il2d_cskS;
                    oc.wisdom_write = 0;
                    oc.recalibrate = cfg->recalibrate;
                    il2d_csk_row = il2d_cskS ? _il2d_child_create(W, cfg, &oc, &il2d_cskS, &il2d_csk_due) : NULL;
                }
            }
            /* The same plan for the walk that runs the rows first, each to its scrambled place
             * (il/rank2/il2d_srow.h), where N2 has no row kernel and no form above has built it. */
            if (il2d_row && !il2d_csk_row && !il2d_rowb_f && _il2d_srow_admits(N1, N2, il2d_ord, il2d_blu) &&
                (il2d_srow_on || _il2d_srow_open(W, cfg, N1, N2, il2d_ord, il2d_T)))
            {
                vfft_cfg_t oc;
                memset(&oc, 0, sizeof oc);
                oc.transform = VFFT_C2C;
                oc.placement = VFFT_OUTOFPLACE;
                oc.rigor = cfg->rigor;
                oc.dims = 1;
                oc.n[0] = N2;
                oc.howmany = 1;
                oc.order = VFI_ORDER_NATURAL;
                oc.layout = VFI_LAYOUT_IL;
                oc.nthreads = 1;
                vfft_child_store_free(il2d_cskS); //! from a form above that found no memory for its plan
                il2d_cskS = vfft_child_store_for(&W->vw2, &il2d_pk, "csk_");
                oc.wisdom = (vfft_wisdom *)il2d_cskS;
                oc.wisdom_write = 0;
                oc.recalibrate = cfg->recalibrate;
                il2d_csk_row = il2d_cskS ? _il2d_child_create(W, cfg, &oc, &il2d_cskS, &il2d_csk_due) : NULL;
            }
            /* The rows in a chunk of the two passes: from rbk= on the row, in KB of chunk (8 where
             * the row holds none); VFFT_IL2D_RB2_KB sets it by hand. */
            if (il2d_rowb2_leaf_f)
            {
                int kb = vw2_2d_il_tok_geti(&W->vw2, N1, N2, il2d_ord, il2d_T, "rbk", 8, il2d_cip);
                if (vfft_dev_switch("VFFT_IL2D_RB2_KB") && atoi(vfft_dev_switch("VFFT_IL2D_RB2_KB")) > 0)
                    kb = atoi(vfft_dev_switch("VFFT_IL2D_RB2_KB"));
                il2d_rowb2_ch = (int)_il2d_rb2_rows(kb, (size_t)N2);
            }
            /* The width of a column tile from the environment, which goes before the store; the
             * sw= of the row, further down, is for a serial walk without bands. A value that is
             * 0, absent or invalid means no tile. */
            {
                const char *wce = vfft_dev_switch("VFFT_IL2D_WC");
                il2d_wc = (wce && atoi(wce) > 0 && atoi(wce) < N2)
                              ? atoi(wce)
                              : 0;
            }
            /* The ways of the rows: 0 = one call of the row plan for each row; 2 = the row kernel;
             * 3 = the two passes. They are raced below, and recorded as ro=; VFFT_IL2D_ROWOOP=2
             * or 3 sets one by hand. There is no way 1: the in-place 1D plan serves every N2,
             * so a row that holds ro=1 is raced again. */
            if (il2d_row && il2d_bro == 1)
                il2d_bro = -1;
            /* The staged band: VFFT_IL2D_STAGED=1. It needs a band, and is checked after the band
             * width is read, below.
             *
             * The banded walk: VFFT_IL2D_WL is the band width in rows. The width is given, and
             * the cut follows from it. It is allowed when wl divides N1 and some stage has a
             * sub-length that divides wl; anything else warns, and the walk has no bands.
             * VFFT_IL2D_TFUSE=0 turns the folded rows off; with bands they are on, since to
             * fold the rows in is what the bands are for. */
            //! Natural plans too: the natural banded walk (il/il_execute.h) uses wl, cut and tfuse.
            if (il2d_row && !il2d_blu)
            {
                const char *we = vfft_dev_switch("VFFT_IL2D_WL");
                const char *tfe = vfft_dev_switch("VFFT_IL2D_TFUSE");
                int wl = we ? atoi(we) : (il2d_bwl > 0 ? il2d_bwl : 0);
                il2d_wl = 0;
                il2d_cut = 0;
                il2d_tfuse = 0;
                if (wl > 0)
                {
                    int cut = -1, s2;
                    if (wl <= N1 && N1 % wl == 0)
                        for (s2 = 0; s2 < il2d_nst; s2++)
                            if (wl % il2d_L[s2] == 0)
                            {
                                cut = s2;
                                break;
                            }
                    if (cut < 0)
                        _vfft_warn("VFFT_IL2D_WL=%d illegal at %dx%d "
                                   "(needs wl | N1 and a stage with "
                                   "L_s | wl) — unbanded",
                                   wl, N1, N2);
                    else
                    {
                        il2d_wl = wl;
                        il2d_cut = cut;
                        il2d_tfuse = !(tfe && atoi(tfe) == 0);
                    }
                }
                /* The width of a column tile that the row holds, for a serial walk without bands;
                 * the environment goes before it. */
                if (il2d_wl == 0 && il2d_bwl == 0 && !vfft_dev_switch("VFFT_IL2D_WC") && !vfft_dev_switch("VFFT_IL2D_WL") &&
                    !cfg->recalibrate && W)
                    il2d_wc = vw2_2d_il_tok_geti(&W->vw2, N1, N2, il2d_ord, il2d_T,
                                                 "sw", 0, il2d_cip);
                if (il2d_wl > 0 && !il2d_nat && vfft_dev_switch("VFFT_IL2D_STAGED") &&
                    atoi(vfft_dev_switch("VFFT_IL2D_STAGED")) == 1)
                {
                    /* The pad of the staged band: the smallest even pad for which the leg stride
                     * of every stage from the cut on, D pitch complex values, and the stride of the
                     * last stage, pitch complex values, are no multiple of 4096 bytes. */
                    int sk;
                    for (sk = 2; sk <= 32; sk += 2)
                    {
                        const int pit = N2 + sk;
                        int s3, ok2 = ((VFFT_CX_BYTES * (size_t)pit) % 4096) != 0;
                        for (s3 = il2d_cut;
                             ok2 && s3 < il2d_nst; s3++)
                        {
                            const int Dv =
                                il2d_L[s3] / il2d_R[s3];
                            if (Dv > 1 &&
                                ((VFFT_CX_BYTES * (size_t)Dv * pit) % 4096) == 0)
                                ok2 = 0;
                        }
                        if (ok2)
                        {
                            il2d_pitch = pit;
                            break;
                        }
                    }
                    if (il2d_pitch > 0)
                    {
                        il2d_bandscr = (vfft_real *)vfft_aligned_alloc(
                            2 * (size_t)il2d_wl * il2d_pitch
                            * sizeof(vfft_real));
                        if (il2d_bandscr)
                            il2d_staged = 1;
                        else
                            il2d_pitch = 0;
                    }
                    else
                        _vfft_warn("VFFT_IL2D_STAGED: no skew <=32 "
                                   "de-aliases every stage at %dx%d "
                                   "— staying direct", N1, N2);
                }
            }
        }
    }
    /* The 2D real plan of the interleaved library. Its rows are the row-plan form (the 1D
     * real plan of N2 for each row) or the raced row pass (il/rank2/il2d_real_plan.h), and
     * its columns the complex chain over hp1 = N2/2 + 1 columns, with the raced banded walk.
     * The two passes do not mix: the fold of a real row is linear over the reals only, and
     * does not commute with the column stages. Forward, every row is done before column
     * stage 0; backward, the rows follow the last column stage. So the rows are never folded
     * into the bands, and what a complex plan records for its band width and its folded
     * rows does not carry over. The plan runs out of place, and in place where the rule
     * allows the request (vfft_policy_il2d_ip_ok: R2C and C2R, at every thread count, on the
     * plane with padded rows). A request that cannot be served is refused with a warning:
     * the split library is never used in its place. */
    if ((cfg->transform == VFFT_R2C || cfg->transform == VFFT_C2R) &&
        cfg->layout == VFI_LAYOUT_IL &&
        (cfg->placement == VFFT_OUTOFPLACE || vfft_policy_il2d_ip_ok(cfg, il2d_T)))
    {
        int rok = 1;
        const int oddn2 = (N2 % 2) != 0;
        /* A plane without a row pass (vfft_policy_il2d_real_rows_run: one row at an even N2) is
         * refused before its column is planned, and so before anything is measured. */
        if (!vfft_policy_il2d_real_rows_run(N1, N2))
        {
            _vfft_warn("vfft_create: IL 2D real %dx%d — the rows of an even N2 run as a batch of "
                       "N1 1D real transforms, and a batch of one row has no wrapper; the cell refuses",
                       N1, N2);
            free(h);
            return NULL;
        }
        /* An odd N2. The 1D real engine needs an even length, so an odd row runs as a complex
         * transform of N2: forward, the real row is promoted to complex, transformed, and its
         * first hp1 bins are kept; backward, the half row is extended to the Hermitian row,
         * transformed back, and the real parts are taken. It holds for any odd N2: the
         * complex plan serves odd and prime lengths. hp1 = N2/2 + 1 comes out of the same
         * integer division, so the column pass and the size of the work plane below are those
         * of an even N2.
         *
         * Natural order: a chain of one stage is natural already, and so is a Bluestein; a
         * chain of several stages has its last stage redirected. That is settled after the
         * chain is built, below, and never refused beforehand. */
        if (rok)
        {
            /* The shared builder of a column pass (_il2d_col_build) serves a real plan too: the
             * chain from the environment, from the row or from the chain race, else the
             * Bluestein; the forms; natural order; the race between the chain and the
             * Bluestein. The row of a real plan is the key of a column pass with real = 1,
             * which is the key of vw2_2d_rl_lookup and vw2_2d_rl_bank. chain= and blu= on it
             * are shared by the two directions. The band width and the threading (wl=, cmt=,
             * cmtt=) are not: each direction has its own tokens (vw2__rl_tok), which the
             * builder does not know. So what the builder gives for them under the plain
             * names is ignored below, and they are read again further down, from the tokens
             * of this direction of the plan. */
            const vw2_ilcol_key_t ck = { 2, N1, N2, 0, il2d_ord, 0, /*real=*/1, il2d_T, il2d_ip };
            vfft_ilcol_t col;
            int bwl_ = -1, btf_ = -1, bro_ = -1, bcmt_ = -1, bcmtt_ = -1;
            memset(&col, 0, sizeof col);
            //! The column pass runs over the width of the plane: its pitch in place, else hp1.
            rok = _il2d_col_build(W, cfg, &ck, N1, il2d_ip ? il2d_ipP : il2d_hp,
                                  vfft_policy_rankn_axis_nat(2, 0, il2d_ord), &col,
                                  il2d_fm, sizeof il2d_fm, &bwl_, &btf_, &bro_,
                                  &bcmt_, &bcmtt_, &il2d_bblu, NULL);
            if (rok)
            {
                //! The result goes to the locals, as for a complex plan.
                il2d_nst = col.nst;
                memcpy(il2d_R, col.R, sizeof il2d_R);
                memcpy(il2d_L, col.L, sizeof il2d_L);
                memcpy(il2d_f, col.f, sizeof il2d_f);
                memcpy(il2d_b, col.b, sizeof il2d_b);
                memcpy(il2d_tf, col.tf, sizeof il2d_tf);
                memcpy(il2d_tb, col.tb, sizeof il2d_tb);
                il2d_blu = col.blu;
                il2d_bluchf = col.bluchf; il2d_bluchb = col.bluchb;
                il2d_blukf = col.blukf; il2d_blukb = col.blukb;
                il2d_bluscr = col.bluscr;
                il2d_nat = col.nat;
                il2d_natperm = col.natperm;
                il2d_natscr = col.natscr;
                il2d_rd0 = col.rd0;
                il2d_tpc = col.tpc; //! the turned prime pass, where it won over the Bluestein
                il2d_tpcplan = col.tpcplan;
                il2d_tpcw = col.tpcw;
                il2d_tpcw_n = col.tpcw_n;
                il2d_tpcscr = col.tpcscr;
                il2d_tpcS = col.tpcS;
                il2d_rcol = col; //! a refusal below frees it through il2d_rcol
                il2d_rcol_own = 1;
                /* The choices of this direction (wl, cmt, cmtt): from the row, under the tokens of
                 * the direction; not when the request recalibrates. -1 means not raced, and the
                 * race of the band width below sets it. */
                if (!cfg->recalibrate)
                {
                    int tR[8], tn = 0, tblu = -1;
                    (void)vw2_2d_rl_lookup(&W->vw2, N1, N2,
                                           cfg->transform == VFFT_C2R, tR, &tn,
                                           &il2d_bwl, &il2d_bcmt,
                                           &il2d_bcmtt, &tblu, il2d_ord, il2d_T, il2d_ip);
                }
            }
        }
        if (rok && oddn2)
        {
            /* The row plan of an odd N2: a 1D complex plan of N2, in natural order (the bins of
             * the half spectrum have to come out in order), out of place into the buffer of two
             * rows. It is serial: the loop over odd rows is not threaded. */
            vfft_cfg_t rc;
            memset(&rc, 0, sizeof rc);
            rc.transform = VFFT_C2C;
            rc.placement = VFFT_OUTOFPLACE;
            rc.rigor = cfg->rigor;
            rc.dims = 1;
            rc.n[0] = N2;
            rc.howmany = 1;
            rc.order = VFI_ORDER_NATURAL;
            rc.layout = VFI_LAYOUT_IL;
            rc.nthreads = 1;
            /* The row plan, as a child: a private store, filled from the row of this real plan
             * (rp_, or rp_c2r_ for C2R). It never reads or writes a 1D row. */
            {
                const vw2_ilcol_key_t ck2 = { 2, N1, N2, 0, il2d_ord, 0, 1, il2d_T, il2d_ip };
                vw2__ilcol_key(&ck2, &il2d_pk);
                il2d_rowS = vfft_child_store_for(&W->vw2, &il2d_pk, cfg->transform == VFFT_C2R ? "rp_c2r_" : "rp_");
            }
            rc.wisdom = (vfft_wisdom *)il2d_rowS;
            rc.wisdom_write = 0;
            rc.recalibrate = cfg->recalibrate;
            //! Through the shortlist: one race of the row for every plane with this row length.
            il2d_row = il2d_rowS ? _il2d_child_create(W, cfg, &rc, &il2d_rowS, NULL) : NULL;
            if (il2d_row)
            {
                il2d_orbuf = (vfft_real *)vfft_aligned_alloc(
                    4 * (size_t)N2 * sizeof(vfft_real));
                if (!il2d_orbuf)
                {
                    vfft_destroy(il2d_row);
                    il2d_row = NULL;
                }
            }
            if (!il2d_row)
            {
                _vfft_warn("vfft_create: IL 2D %s %dx%d — odd N2 "
                           "row child (c2c %d) failed; the cell "
                           "refuses (no split fallback by owner "
                           "law)",
                           _vfft_tname(cfg->transform), N1, N2, N2);
                vfft_child_store_free(il2d_rowS);
                if (il2d_rcol_own)
                    _il2d_col_free(&il2d_rcol);
                free(h);
                return NULL;
            }
            if (cfg->transform == VFFT_C2R)
            {
                /* The work plane, at the pitch of the plane. It has room for a raced pitch of up
                 * to 3 more complex values (il/rank2/il2d_real_pitch.h). */
                il2d_rscr = (vfft_real *)vfft_aligned_alloc(
                    (2 * (size_t)N1 * ((il2d_ip ? il2d_ipP : il2d_hp) + 3) + 8)
                    * sizeof(double));
                if (!il2d_rscr)
                {
                    _vfft_warn("vfft_create: IL 2D %s %dx%d: out of memory (the work plane)", _vfft_tname(cfg->transform), N1, N2);
                    vfft_destroy(il2d_row);
                    vfft_child_store_free(il2d_rowS);
                    vfft_aligned_free(il2d_orbuf);
                    if (il2d_rcol_own)
                        _il2d_col_free(&il2d_rcol);
                    free(h);
                    return NULL;
                }
            }
            il2d_oddn2 = 1;
        }
        else if (rok)
        {
            vfft_cfg_t rc;
            memset(&rc, 0, sizeof rc);
            rc.transform = cfg->transform;
            rc.placement = cfg->placement; //! in place: each row on its padded row
            rc.rigor = cfg->rigor;
            rc.dims = 1;
            rc.n[0] = N2;
            rc.howmany = (size_t)N1;
            rc.batch_geom = VFFT_BATCH_CONTIGUOUS;
            rc.layout = VFI_LAYOUT_IL;
            /* The row pass is a contiguous batch of N1 whole rows, which is the shape that the
             * clones of a 1D batch thread: the row engine never asks the pool for workers, and
             * each clone is checked to be equivalent (_tc_clone_equiv). So the thread count of
             * the caller goes straight to it. */
            rc.nthreads = cfg->nthreads;
            /* The row plan, as a child: the real batch of N2 x N1, with everything that it
             * records, on a private store filled from the row of this real plan. */
            {
                const vw2_ilcol_key_t ck2 = { 2, N1, N2, 0, il2d_ord, 0, 1, il2d_T, il2d_ip };
                vw2__ilcol_key(&ck2, &il2d_pk);
                il2d_rowS = vfft_child_store_for(&W->vw2, &il2d_pk, cfg->transform == VFFT_C2R ? "rp_c2r_" : "rp_");
            }
            rc.wisdom = (vfft_wisdom *)il2d_rowS;
            rc.wisdom_write = 0;
            rc.recalibrate = cfg->recalibrate;
            //! Through the shortlist: one race of the row for every plane with this row length.
            il2d_row = il2d_rowS ? _il2d_child_create(W, cfg, &rc, &il2d_rowS, NULL) : NULL;
            /* The engine of the row plan has to be one of the interleaved real engines (the
             * fields checked below). The 1D real create, out of place, can end in a plan that
             * works on split data inside when none of them builds, and such a plan must not
             * run inside an interleaved 2D plan: the two libraries are never mixed. */
            if (il2d_row &&
                !(il2d_row->tcb && (il2d_row->tcb->zr2c_kid || il2d_row->tcb->zrp ||
                                    il2d_row->tcb->zttr || il2d_row->tcb->zrm || il2d_row->tcb->zfsr)))
            {
                _vfft_warn("vfft_create: IL 2D real %dx%d — the row "
                           "door at N2=%d is not an interleaved real engine "
                           "(purity gate); the cell refuses",
                           N1, N2, N2);
                vfft_destroy(il2d_row);
                il2d_row = NULL;
            }
            if (il2d_row && cfg->transform == VFFT_C2R)
            {
                /* C2R out of place keeps its input: the first stage of the reversed column chain
                 * moves the caller's spectrum into this work plane, and the rows read it and
                 * write the caller's real destination. The plane has the pitch of the plane of
                 * the plan, with room for a raced pitch of up to 3 more, and 8 doubles of pad:
                 * the row pass reads whole blocks of 4 past the end of the last row, and does
                 * not use what it reads there. */
                il2d_rscr = (vfft_real *)vfft_aligned_alloc(
                    (2 * (size_t)N1 * ((il2d_ip ? il2d_ipP : il2d_hp) + 3) + 8)
                    * sizeof(double));
                if (!il2d_rscr)
                {
                    vfft_destroy(il2d_row);
                    il2d_row = NULL;
                }
            }
            /* The band width of the column walk: VFFT_IL2D_WL (the same name as for a complex
             * plan; 0 means no bands), else wl= on the row, else the race at create. A width is
             * allowed when wl divides N1 and some stage has a sub-length that divides wl, from
             * which the cut follows; another width warns, and the walk has no bands. The rows
             * stay outside the walk. */
            if (il2d_row)
            {
                const char *we = vfft_dev_switch("VFFT_IL2D_WL");
                const int wlv = we ? atoi(we)
                                   : (il2d_bwl > 0 ? il2d_bwl : 0);
                il2d_wl = 0;
                il2d_cut = 0;
                if (wlv > 0)
                {
                    int cut = -1, s2;
                    if (wlv <= N1 && N1 % wlv == 0)
                        for (s2 = 0; s2 < il2d_nst; s2++)
                            if (wlv % il2d_L[s2] == 0)
                            {
                                cut = s2;
                                break;
                            }
                    if (cut < 0)
                        _vfft_warn("il2d real wl=%d illegal at "
                                   "%dx%d (needs wl | N1 and a "
                                   "stage with L_s | wl) — unbanded",
                                   wlv, N1, N2);
                    else
                    {
                        il2d_wl = wlv;
                        il2d_cut = cut;
                    }
                }
            }
            if (!il2d_row)
                rok = 0;
        }
        /* A column pass that was built for a request that is then refused: il2d_rcol frees
         * every table and scratch, the engine of a Rader stage, and the turned prime pass
         * together with its clones. */
        if (!rok && il2d_rcol_own)
        {
            _il2d_col_free(&il2d_rcol);
            il2d_rcol_own = 0;
            il2d_rd0 = NULL;
            il2d_nst = 0;
        }
        if (!rok && il2d_nst)
        {
            //! Tables that were built for a request that is then refused.
            int s2;
            //! The engine of a Rader stage; its tags go with the tables below.
            if (il2d_rd0)
            {
                if (_il2d_rd0_free_hook) _il2d_rd0_free_hook(il2d_rd0);
                il2d_rd0 = NULL;
            }
            for (s2 = 0; s2 < il2d_nst; s2++)
            {
                vfft_aligned_free(il2d_tf[s2]);
                vfft_aligned_free(il2d_tb[s2]);
                il2d_tf[s2] = il2d_tb[s2] = NULL;
            }
            il2d_nst = 0;
        }
        if (!rok)
        {
            /* The request is refused: the split library is never used in place of the interleaved
             * one. The cause was warned of above: the row plan, its engine, the chain, or the
             * tables of the stages. */
            _vfft_warn("vfft_create: IL 2D %s %dx%d — native tier "
                       "construction failed; unsupported for now "
                       "(no split fallback by owner law)",
                       _vfft_tname(cfg->transform), N1, N2);
            vfft_child_store_free(il2d_rowS); //! not on the plan yet
            free(h);
            return NULL;
        }
        if (il2d_row && getenv("VFFT_IL2D_LOG"))
            fprintf(stderr, "[il2d-real] native %s %dx%d nst=%d "
                            "engaged\n",
                    cfg->transform == VFFT_C2R ? "c2r" : "r2c",
                    N1, N2, il2d_nst);
    }
    il2d_rcol_own = 0; //! from here the plan owns the column pass (h->il2d_col)
    h->transform = cfg->transform;
    h->placement = cfg->placement;
    h->layout = (int)cfg->layout;
    h->N = N1;
    h->N2 = N2;
    h->K = K;
    h->nthreads = _vfft_plan_threads(cfg);
    h->il2d_row = il2d_row;
    h->il2d_rowS = il2d_rowS;
    h->il2d_turnS = il2d_turnS;
    h->il2d_cskS = il2d_cskS;
    h->il2d_col.N = N1;
    h->il2d_col.rn = (cfg->transform == VFFT_C2C) ? (size_t)N2 : (il2d_ip ? il2d_ipP : il2d_hp);
    h->il2d_col.nst = il2d_nst;
    h->il2d_col.wc = il2d_wc;
    h->il2d_col.wl = il2d_wl;
    h->il2d_col.cut = il2d_cut;
    h->il2d_col.tfuse = il2d_tfuse;
    h->il2d_rowb = il2d_rowb;
    h->il2d_rowb_f = il2d_rowb_f;
    h->il2d_rowb_b = il2d_rowb_b;
    h->il2d_rowt_f = il2d_rowt_f;
    h->il2d_rowt_b = il2d_rowt_b;
    h->il2d_rowb2 = il2d_rowb2;
    h->il2d_rowb2_p = il2d_rowb2_leaf_f ? il2d_row->k1il2p : NULL;
    h->il2d_rowb2_leaf_f = il2d_rowb2_leaf_f;
    h->il2d_rowb2_mid_f = il2d_rowb2_mid_f;
    h->il2d_rowb2_t2t_b = il2d_rowb2_t2t_b;
    h->il2d_rowb2_n1_b = il2d_rowb2_n1_b;
    h->il2d_rowb2_scr = il2d_rowb2_scr;
    h->il2d_rowb2_ch = il2d_rowb2_ch;
    h->il2d_turn = il2d_turn;
    h->il2d_turn_plan = il2d_turn_plan;
    h->il2d_turn_scr = il2d_turn_scr;
    h->il2d_csk = il2d_csk;
    h->il2d_csk_scr = il2d_csk_scr;
    h->il2d_csk_row = il2d_csk_row;
    h->il2d_csk_f = il2d_csk_f;
    h->il2d_csk_b = il2d_csk_b;
    h->il2d_col.staged = il2d_staged;
    h->il2d_col.pitch = il2d_pitch;
    h->il2d_col.bandscr = il2d_bandscr;
    h->il2d_rscr = il2d_rscr;
    h->il2d_rscr_P = il2d_ip ? il2d_ipP : il2d_hp; //! the pitch of the plane, until its race
    h->il2d_ip = il2d_ip;
    h->il2d_ipP = il2d_ipP;
    h->il2d_oddn2 = il2d_oddn2;
    h->il2d_orbuf = il2d_orbuf;
    h->il2d_col.nat = il2d_nat;
    h->il2d_col.natperm = il2d_natperm;
    h->il2d_col.natscr = il2d_natscr;
    h->il2d_col.natstage = NULL;
    h->il2d_col.natst = 1;
    h->il2d_col.ahead = h->nthreads > 1;
    //! The staging of the last stage: one slot for each thread (natstage in il/rank2/il2d_col.h).
    if (il2d_nat && il2d_natscr && il2d_nst >= 1)
    {
        const int Rl = il2d_R[il2d_nst - 1];
        const int T = h->nthreads > 0 ? h->nthreads : 1;
        h->il2d_col.natstage = _il2d_stage_alloc(T, Rl, h->il2d_col.rn);
    }
    /* The finished rows of that stage are stored through the cache where the caches hold the plane,
     * or all the planes that this one is a part of (vfft_policy_il2d_part_rows_cached in
     * il/planning/policy_il.h). Set for every plan: the chain race on several threads can put a chain
     * of several stages on a plan that comes to it with one stage. */
    h->il2d_rows_cached = vfft_policy_il2d_part_rows_cached(N1, (long long)h->il2d_col.rn, _il2d_part_planes,
                                                             _il2d_part_again);
    h->il2d_col.blu = il2d_blu;
    h->il2d_col.bluchf = il2d_bluchf;
    h->il2d_col.bluchb = il2d_bluchb;
    h->il2d_col.blukf = il2d_blukf;
    h->il2d_col.blukb = il2d_blukb;
    h->il2d_col.bluscr = il2d_bluscr;
    h->il2d_col.tpc = il2d_tpc;
    h->il2d_col.tpcplan = il2d_tpcplan;
    h->il2d_col.tpcw = il2d_tpcw;
    h->il2d_col.tpcw_n = il2d_tpcw_n;
    h->il2d_col.tpcscr = il2d_tpcscr;
    h->il2d_col.tpcS = il2d_tpcS;
    h->il2d_col.rd0 = il2d_rd0;
    memcpy(h->il2d_col.R, il2d_R, sizeof il2d_R);
    memcpy(h->il2d_col.L, il2d_L, sizeof il2d_L);
    memcpy(h->il2d_col.f, il2d_f, sizeof il2d_f);
    memcpy(h->il2d_col.b, il2d_b, sizeof il2d_b);
    memcpy(h->il2d_col.tf, il2d_tf, sizeof il2d_tf);
    memcpy(h->il2d_col.tb, il2d_tb, sizeof il2d_tb);
    /* The race of the whole execute (_il2d_axis_race): the band width and the way of the rows
     * are timed on the whole execute, since both involve the rows; the winner is set on the
     * plan and recorded with the chain, as one choice. It runs only where they are not known:
     * nothing set in the environment, and nothing on the row. It has to come after the
     * stages are on the plan, above: it executes the plan. For a complex plan only: a real
     * plan has neither folded rows nor a way of the rows to race. */
    if (h->transform == VFFT_C2C && h->il2d_row && !il2d_blu &&
        !vfft_dev_switch("VFFT_IL2D_WL") && !vfft_dev_switch("VFFT_IL2D_CSK") &&
        !vfft_dev_switch("VFFT_IL2D_ROWOOP") && !vfft_dev_switch("VFFT_IL2D_TFUSE") &&
        (il2d_bwl < 0 || il2d_bro < 0))
    {
        _il2d_pairs_build(h, cfg); //! the pairs whose two passes race against a row plan of ZCP
        /* On several threads: the clones of every form first, so that every candidate can run
         * threaded; the sets that are not needed are freed afterwards. */
        if (h->nthreads > 1)
        {
            _il2d_c2c_build_clone_sets_all(h, cfg, h->nthreads);
            //! The dense scratch of the strips, before the race: its candidates run that form.
            _il2d_nat_sscr_build(&h->il2d_col, N1, N2, h->nthreads);
        }
        _il2d_axis_arm_t axw;
        double axns = 1e300;
        int axmt;
        memset(&axw, 0, sizeof axw);
        il2d_axis_raced = 1;
        axmt = _il2d_axis_race(h, W, cfg, N1, N2, 0, &axw, &axns);
        if (h->nthreads > 1 && axmt && !vfft_dev_switch("VFFT_IL2D_CHAIN") && !vfft_dev_switch("VFFT_IL2D_FORMS"))
            /* The chain race on several threads: every other chain of the pool, in its threaded
             * forms on the whole transform, against this choice. A new chain is put on the
             * plan and recorded, with its forms in il2d_fm. */
            _il2d_chain_race_t(h, W, cfg, N1, N2, &axw, axns, il2d_fm, sizeof il2d_fm);
        _il2d_pairs_settle(h);
        if (h->nthreads > 1)
        {
            _il2d_c2c_drop_unneeded_clones(h);
            /* What the row holds for the threading was raced for the old form: a new form at
             * this thread count races it again, since a stale choice can be slower than one
             * thread. Unless the race above chose the threading with the form (axmt): it is
             * then on the plan. */
            il2d_bcmt = axmt ? h->il2d_col.colmt : -1;
            il2d_bcmtt = axmt ? h->nthreads : -1;
        }
    }
    /* The threading of a complex plan. The clones of the row plan are built, one for each
     * worker (a row plan runs through state of its own); then the choice on the row is taken,
     * where the row has one, and else it is raced and recorded. It comes after the race of
     * the whole execute: only then is the way of the rows, which the clones have to match,
     * settled. A plan with a Bluestein axis races too, over its windows of columns; so do
     * the turned form and the skewed form, each with one threaded walk. */
    if (h->transform == VFFT_C2C && h->il2d_row && h->nthreads > 1)
    {
        const char *ce = vfft_dev_switch("VFFT_IL2D_NO_COLMT");
        const char *ae = vfft_dev_switch("VFFT_IL2D_MTARM"); //! by hand: 0 blocks, 1 strips, 2 the tile
        _il2d_c2c_build_clones(h, cfg, h->nthreads);
        _il2d_nat_sscr_build(&h->il2d_col, N1, N2, h->nthreads);
        if (ae)
        {
            h->il2d_col.colmt = 1;
            h->il2d_col.natarm = atoi(ae);
            h->il2d_col.msw = 0;
            h->il2d_col.natst = 1;
        }
        else if (ce)
            h->il2d_col.colmt = (atoi(ce) == 0);
        else if (il2d_axis_raced && il2d_bcmt >= 0)
        {
            //! The race of the whole execute chose the threading with the way, and left it on the plan.
        }
        else if (il2d_bcmt >= 0)      //! the row is at the thread count of the plan
        {
            const int ord = il2d_ord; //! the order of the request
            h->il2d_col.colmt = il2d_bcmt;
            h->il2d_col.natarm = il2d_bcmt ? vw2_2d_il_tok_geti(&W->vw2, N1, N2, ord, h->nthreads, "mtarm", 0, il2d_cip) : 0;
            h->il2d_col.msw = il2d_bcmt ? vw2_2d_il_tok_geti(&W->vw2, N1, N2, ord, h->nthreads, "msw", 0, il2d_cip) : 0;
            h->il2d_col.natst = il2d_bcmt ? vw2_2d_il_tok_geti(&W->vw2, N1, N2, ord, h->nthreads, "nls", 1, il2d_cip) : 1;
        }
        /* A replay takes the threading of its row; without one it refuses, and the plan, built
         * serial, is destroyed by the replay. */
        else if (!vfft_replay_refuse("the threading of the 2D row c2c n=%dx%d ord=%s T=%d: the row holds no threaded "
                                     "choice at this thread count (cmt=)", N1, N2,
                                     il2d_ord == VW2_ORD_SCR ? "scr" : "nat", h->nthreads))
            _il2d_c2c_mt_race(h, W, cfg, N1, N2);
    }
    else if (h->transform == VFFT_C2C && h->il2d_row && h->il2d_col.nat && h->il2d_col.natstage && W && !W->vw2_off_2d)
        /* One thread: the form of the last stage that the row names (nls=), else staged. The
         * race below writes that token; so does the estimate (il/estimate/estimate_nd_il.h),
         * by its rule for the last stage. */
        h->il2d_col.natst = vw2_2d_il_tok_geti(&W->vw2, N1, N2, il2d_ord, il2d_T, "nls", 1, il2d_cip) != 0;
    /* The last stage on one thread (_il2d_leaf_race_1t in il/rank2/il2d_tier.h): a plan whose
     * race of the whole execute ran in this create times its last stage staged and at its
     * natural stride, on the whole transform, and records nls=. */
    if (il2d_axis_raced && h->transform == VFFT_C2C && h->il2d_row && h->nthreads <= 1)
        _il2d_leaf_race_1t(h, W, cfg, N1, N2);
    /* The rows-first walk (_il2d_rfw_race_1t in il/rank2/il2d_tier.h): a plan whose race of the
     * whole execute ran in this create times the walk that it has against the rows-first
     * walk, on the whole transform, and records rfw=. A plan that reads its row takes the
     * width that the row names. */
    if (h->transform == VFFT_C2C && h->il2d_row && h->nthreads <= 1 && W && !W->vw2_off_2d)
    {
        /* VFFT_IL2D_RFW=w sets the strip width by hand (0: the walk that the plan has): it goes
         * before the store, and nothing is recorded. The other variables that set a walk (WL,
         * CSK, ROWOOP, TFUSE) keep the walk that they name. */
        const char *re = vfft_dev_switch("VFFT_IL2D_RFW");
        if (re)
            _il2d_rfw_set(h, atoi(re));
        else if (il2d_axis_raced)
            _il2d_rfw_race_1t(h, W, cfg, N1, N2);
        else if (!cfg->recalibrate && !vfft_dev_switch("VFFT_IL2D_WL") && !vfft_dev_switch("VFFT_IL2D_CSK") && !vfft_dev_switch("VFFT_IL2D_ROWOOP") &&
                 !vfft_dev_switch("VFFT_IL2D_TFUSE"))
            _il2d_rfw_set(h, vw2_2d_il_tok_geti(&W->vw2, N1, N2, il2d_ord, il2d_T, "rfw", 0, il2d_cip));
    }
    /* The walk that runs the rows first, each to its scrambled place (_il2d_srow_settle in
     * il/rank2/il2d_srow.h): the choice on the row, or the race of its chains and forms against the
     * walk that the plan has by now. */
    if (h->transform == VFFT_C2C && h->il2d_row && _il2d_srow_admits(N1, N2, il2d_ord, h->il2d_col.blu))
        _il2d_srow_settle(h, W, cfg, il2d_ord);
    /* The final of the child plan (_il2d_child_final in il/rank2/il2d_tier.h). The form of the
     * plan is settled: the candidates of the shortlist for the 1D plan that the form runs are
     * timed on the whole transform, and the winner stays. */
    if (h->transform == VFFT_C2C && h->il2d_row && W)
    {
        _il2d_child_final(h, W, cfg, N1, N2, il2d_row_due, il2d_turn_due, il2d_csk_due);
        il2d_row = h->il2d_row; il2d_rowS = h->il2d_rowS; //! the locals follow the plan
        il2d_turn_plan = h->il2d_turn_plan; il2d_turnS = h->il2d_turnS;
        il2d_csk_row = h->il2d_csk_row; il2d_cskS = h->il2d_cskS;
    }
    /* The forms of the stages go on the row of the chain here, as for a real plan below
     * (vw2_2d_forms_rebank): the build of the column pass raced them before the race of the
     * whole execute wrote the row. */
    if (h->transform == VFFT_C2C && W && !W->vw2_off_2d && !vfft_dev_switch("VFFT_IL2D_FORMS") &&
        vw2_2d_forms_rebank(&W->vw2, 0, N1, N2, il2d_fm, il2d_ord, il2d_T, il2d_cip))
        _vw2_persist(W, cfg);
    /* The race of the band width of a real plan. It runs only when the environment sets
     * nothing: a chain set by hand skips the row, and must never record, since what is set
     * by hand goes before the store and is never written to it. And only when the row holds
     * no wl=. It records the chain and the width. It comes after the stages are on the plan,
     * as the race of a complex plan does: it executes the plan. Not for an odd N2, whose rows
     * run as complex transforms: the banded walk is not raced there. The race of the
     * threaded column pass, further down, has no such condition, and that is intended: a
     * threaded column pass holds for an odd N2 too. */
    if ((h->transform == VFFT_R2C || h->transform == VFFT_C2R) &&
        h->il2d_row && !il2d_oddn2 && !il2d_blu && !il2d_nat &&
        !vfft_dev_switch("VFFT_IL2D_CHAIN") && !vfft_dev_switch("VFFT_IL2D_WL") &&
        il2d_bwl < 0)
    {
        //! It returns -1: the threading is left to the race of the threaded column pass below.
        const int m = _il2d_real_wlrace(h, W, cfg, N1, N2);
        if (m >= 0)
            il2d_bcmt = m;
    }
    /* The forms of the stages go on the row of the chain of a real plan here. For a plan
     * without a row, that row is first written by the race of the band width, above, after
     * the forms were raced. Without this, the next create (a clone for the threaded column
     * pass, or a later plan) would race the forms again, and could run other kernels than
     * this plan: a threaded run would then differ from the serial one. */
    if ((h->transform == VFFT_R2C || h->transform == VFFT_C2R) &&
        il2d_fm[0] && W && !W->vw2_off_2d && !vfft_dev_switch("VFFT_IL2D_FORMS"))
    {
        int ok = vw2_2d_forms_bank(&W->vw2, 1, N1, N2, il2d_fm, il2d_ord, il2d_T, il2d_ip);
        /* No row of the real plan yet: the race of the band width did not run (the width was
         * set in the environment) or was refused. The forms still get a row: one with the
         * chain of the plan and no band width. Nothing is lost: a later race of the width
         * adds its tokens to this row. */
        if (!ok)
        {
            vw2_2d_rl_bank(&W->vw2, N1, N2, h->transform == VFFT_C2R,
                           h->il2d_col.R, h->il2d_col.nst, -1, -1, 0,
                           (N1 & (N1 - 1)) ? h->il2d_col.blu : -1, 0.0, il2d_ord, il2d_T, il2d_ip);
            ok = vw2_2d_forms_bank(&W->vw2, 1, N1, N2, il2d_fm, il2d_ord, il2d_T, il2d_ip);
        }
        if (ok)
            _vw2_persist(W, cfg);
        else if (getenv("VFFT_IL2D_LOG"))
            fprintf(stderr, "[il2d] forms %dx%d: %s could not be banked on the real row\n",
                    N1, N2, il2d_fm);
    }
    /* The threaded column pass of a real plan. The choice on the row is taken only at the
     * thread count at which it was raced; otherwise it is raced and recorded. A plan on one
     * thread never threads its columns and never races. It is settled before the row pass
     * and the column plan: on several threads their races run their forms under this
     * choice, which is the pass that the plan runs. */
    int il2d_cmt_race = 0; //! 1: the race of the threaded column pass runs after the row pass
    if ((h->transform == VFFT_R2C || h->transform == VFFT_C2R) &&
        h->il2d_row && h->nthreads > 1)
    {
        /* A plan with a Bluestein axis races too. The threaded form goes with the choice: mtarm=
         * and msw= on the row, under the names of the direction and of the pitch. A row
         * without them races once more. */
        const char *ce = vfft_dev_switch("VFFT_IL2D_NO_COLMT");
        const int c2r = h->transform == VFFT_C2R;
        char tkb_a[16], tkb_w[16];
        const char *tk_mtarm = _il2d_tkp(h, c2r ? "mtarm_c2r" : "mtarm", tkb_a, sizeof tkb_a);
        const char *tk_msw = _il2d_tkp(h, c2r ? "msw_c2r" : "msw", tkb_w, sizeof tkb_w);
        const char *bm = (W && !W->vw2_off_2d && !cfg->recalibrate) ? vw2_2d_rl_tok_gets(&W->vw2, N1, N2, il2d_ord, il2d_T, tk_mtarm, il2d_ip) : NULL;
        if (ce)
            h->il2d_col.colmt = (atoi(ce) == 0);
        else if (il2d_bcmt >= 0 && bm) //! the row holds the choice and its form
        {
            const char *bw = vw2_2d_rl_tok_gets(&W->vw2, N1, N2, il2d_ord, il2d_T, tk_msw, il2d_ip);
            h->il2d_col.colmt = il2d_bcmt;
            h->il2d_col.natarm = il2d_bcmt ? atoi(bm) : 0;
            h->il2d_col.msw = (il2d_bcmt && bw) ? atoi(bw) : 0;
            if (h->il2d_col.colmt && h->il2d_col.natarm == 1 && h->il2d_col.nat)
                (void)_il2d_real_sscr_build(&h->il2d_col, N1, h->il2d_col.rn, thread_pool_workers_for(h->nthreads));
        }
        else
        {
            /* A choice for the time being, under which the row pass is raced: threaded, by bands
             * or by the stages and blocks of a natural chain; the pass runs serial where it
             * cannot run threaded. The race itself comes after the row pass, with the rows as
             * the plan runs them: a choice made under the rows of the row-plan form, which
             * can be serial, has misled plans with long rows. */
            h->il2d_col.colmt = 1;
            h->il2d_col.natarm = 0;
            h->il2d_col.msw = 0;
            il2d_cmt_race = 1;
        }
        if (getenv("VFFT_IL2D_LOG"))
            fprintf(stderr, "[il2d-real] column verdict %s%dx%d T=%d: %s (cmt=%d mtarm=%s)\n", c2r ? "c2r " : "", N1, N2,
                    h->nthreads, ce ? "pinned" : il2d_cmt_race ? "raced after the row plan" : "banked",
                    il2d_bcmt, bm ? bm : "-");
    }
    /* The row pass of R2C (il/rank2/il2d_real_plan.h): from the environment, from rx= on the
     * row, or by the race of the row pass, in the place of the rows. It comes after the forms
     * are on the row, above, so that the row that it records on is that of the plan. For
     * every N2: an odd N2 races the real engines of odd lengths against the row plan, which
     * stays where nothing beats it. At every thread count: on several threads the pass is
     * split into ranges of rows, a 1D real plan running through its clones, and the choice
     * is recorded on the row of that thread count. */
    if (h->transform == VFFT_R2C && h->il2d_row)
        _il2d_real_rowplan(h, W, cfg, N1, N2, il2d_ord, il2d_T);
    /* The column pass of C2R on the caller's plane (vfft_policy_il2d_c2r_cols_inplace_ok in
     * il/planning/policy_il.h). In place, at every thread count, and out of place on several
     * threads where the request lets the plan overwrite its input, the backward column pass
     * writes onto the caller's half-spectrum plane. Not on one thread where its one kernel
     * would alias itself there (vfft_policy_il2d_onek_aliases). It is set before the C2R
     * races below, because each of them times the whole transform as the plan runs it: see
     * _il2d_c2r_whole in il/rank2/il2d_tier.h for that walk. */
    if (h->transform == VFFT_C2R && h->il2d_row)
    {
        const vfft_ilcol_t *c = &h->il2d_col;
        //! 1: the column pass is one kernel; a Rader stage is no kernel.
        const int onek = c->nst == 1 && c->f[0] && !c->nat && !c->blu && !c->tpc;
        h->il2d_cip = vfft_policy_il2d_c2r_cols_inplace_ok(cfg, h->nthreads, onek && vfft_policy_il2d_onek_aliases(N1, c->rn));
    }
    /* The row pass of C2R: a choice of its own for the backward row pass, raced in the place
     * of the rows on a half-spectrum plane, and recorded as rx_c2r= and rxs_c2r= on the row.
     * For every N2, as for R2C: an odd N2 races the real engines of odd lengths, backward,
     * against the row plan, whose rows would run on one thread. */
    if (h->transform == VFFT_C2R && h->il2d_row)
        _il2d_real_rowplan_c2r(h, W, cfg, N1, N2, il2d_ord, il2d_T);
    /* The race of the threaded column pass: the whole transform as the plan runs it, with the
     * rows as they were just chosen, and the columns serial, by bands or blocks, or by strips
     * of every width. It runs here, after the row pass, and records cmt=, mtarm= and msw=. */
    if (il2d_cmt_race)
        _il2d_real_colmt_race(h, W, cfg, N1, N2);
    /* The column plan of R2C: the form of the column pass (the last stage of the chain staged
     * or at its natural stride, or the whole pass as one kernel call) and its stack
     * alignments, raced on the column pass of the plan as the plan runs it. For any N2; on
     * several threads it is threaded as the plan chose, with one alignment for the pass. */
    if (h->transform == VFFT_R2C && h->il2d_row)
        _il2d_real_colplan(h, W, cfg, N1, N2, il2d_ord, il2d_T);
    /* The real transform along N1 (il/rank2/il2d_real_axis.h), for an even N1 and an odd N2:
     * the form is raced against the standard walk that was just planned, or set by the
     * environment or by raxis= on the row. One thread. */
    if (h->transform == VFFT_R2C && h->il2d_row)
        _il2d_rax_plan(h, W, cfg, N1, N2, il2d_ord, il2d_T);
    /* The fused form (il/rank2/il2d_real_fuse.h): the rows fused into column stage 0, by its
     * digits, and the rest of the chain by tiles. It is raced against the standard walk
     * where the plan runs that walk, or set by the environment or by tf= on the row. */
    if (h->transform == VFFT_R2C && h->il2d_row)
        _il2d_tf_plan(h, W, cfg, N1, N2, il2d_ord, il2d_T);
    /* The skewed plane of R2C (il/rank2/il2d_real_pitch.h): a column pass of one kernel on a
     * plane of the plan, off the bad pitch, with the rows copied out. Raced; csk= on the row. */
    if (h->transform == VFFT_R2C && h->il2d_row)
        _il2d_rcsk_plan(h, W, cfg, N1, N2, il2d_ord, il2d_T);
    /* The column plan of C2R: the form of the backward column pass and its stack alignments,
     * raced on the backward pass of the plan (cx_c2r=, cxs_c2r=). */
    if (h->transform == VFFT_C2R && h->il2d_row)
        _il2d_real_colplan_c2r(h, W, cfg, N1, N2, il2d_ord, il2d_T);
    /* C2R in the caller's spectrum: a request that lets its input be overwritten
     * (destroy_input), or runs in place, races the column pass of one kernel in place on the
     * caller's plane against the form with the work plane, where the rule allows it
     * (il/planning/policy_il.h); recorded as cxd_c2r= and cxds_c2r=. It comes after the row
     * pass and the column plan of C2R: the race runs the whole transform through them. */
    if (h->transform == VFFT_C2R && h->il2d_row && (cfg->destroy_input || il2d_ip))
        _il2d_real_destroyplan_c2r(h, W, cfg, N1, N2, il2d_ord, il2d_T);
    /* The fused form of C2R (il/rank2/il2d_real_fuse.h). It is raced against the walk of the
     * columns and then the rows, where the plan runs that walk, and never beside the form
     * in the caller's spectrum; or set by the environment or by tf_c2r= on the row. */
    if (h->transform == VFFT_C2R && h->il2d_row)
        _il2d_tf_plan(h, W, cfg, N1, N2, il2d_ord, il2d_T);
    /* The pitch of the work plane of C2R (il/rank2/il2d_real_pitch.h): hp1 + d, off the bad
     * pitch for a column pass of one kernel. Raced; cxp_c2r= on the row. */
    if (h->transform == VFFT_C2R && h->il2d_row)
        _il2d_cxp_plan(h, W, cfg, N1, N2, il2d_ord, il2d_T);
    //! The rows of the child plans go on the row of this plan (il/wisdom/wisdom2_child.h).
    if (h->transform == VFFT_C2C)
        _il2d_children_put(W, cfg, h, N1, N2, il2d_ord, il2d_T);
    else
        _il2d_real_children_put(W, cfg, h, N1, N2, il2d_ord, il2d_T);
    return h;
}

#endif // VFFT_IL_FFT2D_CREATE_IL_H
