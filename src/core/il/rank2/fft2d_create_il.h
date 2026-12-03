/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* fft2d_create_il.h — the rank-2 CREATE, interleaved tier.
 *
 * The native IL 2D serving (lay=il): the c2c tier (any placement) and the
 * real tier (out of place), plus the PLANE QUEUE that serves howmany > 1 —
 * and, since 2026-10-18, the same queue one rank up: the VOLUME QUEUE, a
 * contiguous rank-3 batch over the single-volume rank-3 plan (il_create.h
 * sends it here; the batch laws are policy_il.h's).
 * Split is not a fallback of IL: every cell here serves natively or refuses
 * loudly. The IL create (il/il_create.h) chooses the
 * tier; the passes, MT and racers live in il/rank2/il2d_tier.h.
 *
 * POSITION IN vfft.c IS LOAD-BEARING: calls file-scope statics of vfft.c, so
 * it is included (via the dispatcher) after those are defined.
 */
#ifndef VFFT_IL_FFT2D_CREATE_IL_H
#define VFFT_IL_FFT2D_CREATE_IL_H

/* one instance over the probe seed: out of place seed -> buf; in place buf
 * re-laid from the seed and run in == out, as the queue runs it (an in-place
 * real plan refuses a distinct destination at the execute door, 2026-10-18) */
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
/* the probe's compare over its region -- rows of cols doubles at pitch (one row
 * of the whole block, or an in-place c2r's real columns: the pad after a row's
 * reals is nobody's contract, and two plans leave it differently): the largest
 * magnitude, the largest difference, and whether the region is bitwise */
static void _pq_probe_cmp(const vfft_real *a, const vfft_real *b, size_t rows, size_t pitch,
                          size_t cols, vfft_real *mx, vfft_real *md, int *same)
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

/* a clone set torn down: the plans destroyed, the array freed, the count zeroed */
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

/* howmany > 1: the PLANE QUEUE at rank 2 and, one rank up, the VOLUME QUEUE
 * at rank 3 (2026-10-18): one primary K = 1 plan at the caller's T, run K
 * times at the per-transform distances (the dispatcher refused every layout,
 * geometry and transform it cannot express). Rank 4 to 7 (2026-11-22): the
 * same queue over the rank-N c2c tier's plan, and out of place over the real
 * plan of that rank (rank3/fftnd_realn_il.h). */
static vfft_plan _vfft_create_pq_il(const vfft_cfg_t *cfg,
                                    struct vfft_wisdom_s *W,
                                    size_t K)
{
    const int rankq = cfg->dims;   /* 2, 3; 4 to 7: c2c (the rank-N tier's plan) */
    const int rank3 = (rankq == 3);
    const int N1q = cfg->n[0], N2q = cfg->n[1], N3q = rankq >= 3 ? cfg->n[2] : 0;
    size_t leadq = 1;                                                         /* the extents before the last axis */
    const size_t lastq = (size_t)cfg->n[rankq - 1];
    const size_t hlq = lastq / 2 + 1;                                         /* the CCE row's bins */
    const int ipq = (cfg->placement == VFFT_INPLACE);
    char shape[96];
    vfft_cfg_t ic;
    struct vfft_plan_s *h;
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
    ic.destroy_input = 0;   /* the permission is the K = 1 plan's own (policy_il.h): the queue's
                             * primary and its serial clones must be ONE plan -- a threaded
                             * queue's primary is not eligible while its clones would be -- and
                             * the clone probe reads one plane through every instance */
    h = (struct vfft_plan_s *)calloc(1, sizeof *h);
    if (!h)
        return NULL;
    _il2d_part_depth++;   /* a plane of a batch: its finished rows keep the streamed store (il2d_tier.h) */
    h->pq_inner =
        (struct vfft_plan_s *)_vfft_create_cfg(&ic); /* warns itself */
    _il2d_part_depth--;
    if (!h->pq_inner)
    {
        free(h);
        return NULL;
    }
    h->transform = cfg->transform;
    h->placement = cfg->placement;
    h->layout = (int)cfg->layout;
    h->N = N1q;
    h->N2 = N2q;
    h->N3 = N3q;
    if (rankq > 3)
    {   /* rank 4 to 7: the extents after the third */
        h->N4 = cfg->n[3];
        h->N5 = rankq > 4 ? cfg->n[4] : 0;
        h->N6 = rankq > 5 ? cfg->n[5] : 0;
        h->N7 = rankq > 6 ? cfg->n[6] : 0;
    }
    h->K = K;
    h->nthreads = _vfft_plan_threads(cfg);
    h->pq_n = K;
    /* the per-transform distances in doubles: a block of the transform's own
     * size, one after another (the geometry contract of include/vfft.h) */
    if (cfg->transform == VFFT_C2C)
    {
        h->pq_sdist = 2 * leadq * lastq;
        h->pq_ddist = h->pq_sdist;
    }
    else if (ipq)
    {   /* in place (2026-10-18): one padded plane or volume per transform,
         * every row 2 (N_last/2 + 1) doubles, the reals first and the bins
         * over them -- the K = 1 in-place contract, K times */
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
    /* queue clones: SERIAL instances (a queue worker must not
     * nest-dispatch), wisdom-served from the verdicts the
     * primary just banked, each BITWISE-verified on a probe
     * plane — any mismatch tears the set down and the loop
     * serves. */
    if (h->nthreads > 1 && K >= 2)
    {
        /* h->nthreads is already <= the live setting
         * (_vfft_plan_threads), so the pool's one clamp = the
         * plan snapshot bounded by the pool and the dispatch
         * array; _pq_execute takes the same clamp on pq_wn. */
        int T = thread_pool_workers_for(h->nthreads);
        const vfft_dir_t pd = (cfg->transform == VFFT_C2R)
                                  ? VFFT_BACKWARD
                                  : VFFT_FORWARD;
        vfft_real *ps, *p0, *p1;
        int t, ok = 1;
        /* the probe's compare region: the whole block, or an in-place c2r's real
         * columns (leadq rows of lastq reals at the padded pitch) */
        const int c2r_ip = ipq && cfg->transform == VFFT_C2R;
        const size_t prow = c2r_ip ? leadq : 1;
        const size_t ppitch = c2r_ip ? 2 * hlq : h->pq_ddist;
        const size_t pcols = c2r_ip ? lastq : h->pq_ddist;
        if ((size_t)T > K)
            T = (int)K;
        ic.nthreads = 1;
        ic.wisdom_write = 0;
        ic.recalibrate = 0;   /* the PRIMARY above kept the caller's flag
                               * and has already re-raced and banked; a
                               * clone that also carried it would re-race
                               * the same cell T more times, against the
                               * clones' law above ("wisdom-served from
                               * the verdicts the primary just banked") */
        ps = (vfft_real *)vfft_aligned_alloc(h->pq_sdist * sizeof(vfft_real));
        p0 = (vfft_real *)vfft_aligned_alloc(h->pq_ddist * sizeof(vfft_real));
        p1 = (vfft_real *)vfft_aligned_alloc(h->pq_ddist * sizeof(vfft_real));
        h->pq_w = (struct vfft_plan_s **)calloc(
            (size_t)T, sizeof *h->pq_w);
        if (ps && p0 && p1 && h->pq_w && T >= 2)
        {
            size_t i2;
            for (i2 = 0; i2 < h->pq_sdist; i2++)
                ps[i2] = 1.0 + 1e-6 * (double)(i2 & 511);
            /* THE PROBE (field trial V18, 2026-10-14): the clones replay
             * the T=1 row and the primary its own T row -- two plans that
             * may differ at the rounding level, so a bitwise match against
             * the primary failed whenever the rows differed and the queue
             * never engaged. What the queue needs is that every worker
             * computes the SAME transform: the clones must agree bitwise
             * among themselves (one plan, replayed), and with the primary
             * to a tolerance that catches a broken clone, not a different
             * rounding. An in-place inner runs every instance on its own
             * copy of the seed, in == out (_pq_probe_run). */
            _pq_probe_run(h->pq_inner, pd, ipq, ps, p0, h->pq_sdist);
            for (t = 0; t < T && ok; t++)
            {
                _il2d_part_depth++;   /* a plane of the batch, as the primary */
                h->pq_w[t] =
                    (struct vfft_plan_s *)_vfft_create_cfg(&ic);
                _il2d_part_depth--;
                if (!h->pq_w[t])
                {
                    ok = 0;
                    break;
                }
                if (t == 0)
                {   /* the first clone: the reference for the others, and
                     * within 1e-10 of the primary */
                    double mx, md;
                    int same;
                    _pq_probe_run(h->pq_w[0], pd, ipq, ps, p1, h->pq_sdist);
                    _pq_probe_cmp(p0, p1, prow, ppitch, pcols, &mx, &md, &same);
                    if (!(md <= 1e-10 * (mx > 0 ? mx : 1.0)))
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
                           "themselves, 1e-10 against the primary) — "
                           "queue declines, the serial loop serves",
                           rankq > 3 ? "block" : rank3 ? "volume" : "plane", shape);
                for (t = 0; t < T; t++)
                    if (h->pq_w[t])
                        vfft_destroy(h->pq_w[t]);
                free(h->pq_w);
                h->pq_w = NULL;
                h->pq_wn = 0;
            }
            /* THE GROUPS ARM's clones (2026-10-19; policy_il.h, vfft_policy_pq_groups_ok): K
             * instances at G = T / K threads, each the one-volume cell's plan at G -- it reads
             * the cell's nthreads=G row (the first races a miss and the rest replay it
             * in-process; the rows ride the primary's persist, wisdom_write = 0 as the serial
             * clones'; under RECALIBRATE the first carries the flag and re-races its G row, the
             * rest replay) -- and must run as a group (fftnd_real_il.h, _ilndr_group_ok). The
             * same probe: the first within 1e-10 of the primary, the rest bitwise the first. A
             * declined plan, a clone that did not build, or a failed probe = no set: the arm
             * is absent from the race. */
            if (h->pq_wn > 0 && rankq >= 3 && vfft_policy_pq_groups_ok(cfg, K, h->nthreads))   /* real at rank 3; complex at rank 4 to 7 */
            {
                const int G = h->nthreads / (int)K;
                int okg = 1, declined = 0, ng = 0;
                h->pq_g = (struct vfft_plan_s **)calloc(K, sizeof *h->pq_g);
                h->pq_bar = (_vfft_grp_barrier_t *)vfft_aligned_alloc(K * sizeof *h->pq_bar);
                if (h->pq_g && h->pq_bar)
                {
                    ic.nthreads = G;
                    _pq_probe_run(h->pq_inner, pd, ipq, ps, p0, h->pq_sdist);   /* the primary's output again */
                    for (t = 0; t < (int)K && okg; t++)
                    {
                        double mx, md;
                        int same;
                        ic.recalibrate = (t == 0) ? cfg->recalibrate : 0;
                        _il2d_part_depth++;   /* a plane of the batch, as the primary */
                        h->pq_g[t] = (struct vfft_plan_s *)_vfft_create_cfg(&ic);
                        _il2d_part_depth--;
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
                        if (t == 0 ? !(md <= 1e-10 * (mx > 0 ? mx : 1.0)) : !same)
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
                                   "disagree (bitwise among themselves, 1e-10 against the primary) "
                                   "— the groups arm is absent, loop and queue race",
                                   shape, G);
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
            _pq_mt_replay_or_race(h, W, cfg); /* banked per (P,T) */
        /* the losing arms' clone sets go: the verdict is the plan's for life (2026-10-19) */
        if (h->pq_mt != 1)
            _pq_drop_clones(&h->pq_w, &h->pq_wn);
        if (h->pq_mt != 2)
        {
            _pq_drop_clones(&h->pq_g, &h->pq_gn);
            vfft_aligned_free(h->pq_bar);
            h->pq_bar = NULL;
        }
    }
    return h;
}

/* howmany == 1: the native IL 2D plan. */
static vfft_plan _vfft_create_2d_il(const vfft_cfg_t *cfg,
                                   struct vfft_wisdom_s *W,
                                   size_t K)
{
    int N1 = cfg->n[0], N2 = cfg->n[1];
    /* ── native IL 2D c2c tier — THE serving for IL callers (no
     * convert wrapper: split is not a fallback of IL). Cold cells
     * race the chain + axes and bank the lay=il verdict;
     * inexpressible cells (no chain; child failure) REFUSE loudly.
     * The split tplan below is built ONLY for split-layout callers. */
    struct vfft_plan_s *il2d_row = NULL;
    struct vfft_wisdom_s *il2d_rowS = NULL, *il2d_turnS = NULL, *il2d_cskS = NULL, *il2d_tpcS = NULL;
    vw2_key_t il2d_pk;        /* this cell's row key: the children's recipes ride on that row (wisdom2_child.h) */
    char il2d_fm[64] = "";   /* the raced per-stage forms; re-banked once the chain row lands */
    int il2d_nst = 0;
    int il2d_wc = 0;
    int il2d_wl = 0, il2d_cut = 0, il2d_tfuse = 0;
    int il2d_bwl = -1, il2d_btf = -1, il2d_bro = -1; /* banked axes */
    const int il2d_T = _vfft_plan_threads(cfg) > 0 ? _vfft_plan_threads(cfg) : 1;   /* the plan's thread count: its rows' key (v1.3) */
    /* the IN-PLACE real plan (docs/roadmap/real_inplace_design.md, 2026-10-08): one padded
     * plane, its own race, its own rows (pl=ip). The c2c tier's row is placement-blind.
     * il2d_ipP = the plane's CCE pitch: the caller's hp1 (door 1), or the policy's pitch for
     * the plan's own plane (door 2, owned_buffers = 1); a plan off hp1 is the cell's PITCH
     * TWIN (il2d_ip = 2): its own pitch-sensitive verdicts, the _p token set on the row. */
    const size_t il2d_hp = (size_t)N2 / 2 + 1;
    const size_t il2d_ipP = (cfg->transform != VFFT_C2C && cfg->placement == VFFT_INPLACE)
                                ? (cfg->owned_buffers ? vfft_policy_il2d_ip_pitch(il2d_hp) : il2d_hp) : 0;
    const int il2d_ip = il2d_ipP ? (il2d_ipP != il2d_hp ? 2 : 1) : 0;
    int il2d_staged = 0, il2d_pitch = 0;
    vfft_real *il2d_bandscr = NULL;
    vfft_real *il2d_rscr = NULL;
    int il2d_oddn2 = 0;        /* odd-N2 real: c2c row child */
    vfft_real *il2d_orbuf = NULL; /* its 2 x 2*N2 row pair buffer  */
    int il2d_blu = 0;          /* odd/prime N1: column Bluestein M */
    int il2d_bblu = -1;        /* banked N1-arm verdict; -1 = unraced */
    int il2d_rowb = 0;         /* row route 2: the BATCHED rows */
    vfft_il2p_fn il2d_rowb_f = NULL, il2d_rowb_b = NULL; /* its row kernel pair at N2 (vfft_il_row_fn), when the radix has one */
    vfft_il2p_fn il2d_rowt_f = NULL, il2d_rowt_b = NULL; /* the turn route's n1ccs pair at N2 (turned stores) */
    int il2d_rowb2 = 0;        /* row route 3: the batched TWO-PASS rows */
    vfft_il2p_fn il2d_rowb2_leaf_f = NULL, il2d_rowb2_mid_f = NULL, il2d_rowb2_t2t_b = NULL, il2d_rowb2_n1_b = NULL;
    vfft_real *il2d_rowb2_scr = NULL;
    int il2d_rowb2_ch = 0;     /* its tile in rows, from the banked rbk= / the env pin */
    int il2d_turn = 0;         /* the TURN route: the whole plane through the 1D engine */
    int il2d_csk = 0;          /* the SKEWED column pass */
    vfft_real *il2d_csk_scr = NULL;
    struct vfft_plan_s *il2d_csk_row = NULL;
    vfft_il2p_fn il2d_csk_f = NULL, il2d_csk_b = NULL;
    struct vfft_plan_s *il2d_turn_plan = NULL;
    vfft_real *il2d_turn_scr = NULL;
    int il2d_nat = 0;          /* NATURAL n1 via the leaf redirection */
    int *il2d_natperm = NULL;
    vfft_real *il2d_natscr = NULL;
    /* the wisdom ORDER axis of this cell: natural cells race their
     * chain under the natural pass and bank on their own ord=nat row
     * — never sharing the scr row's chain. */
    const int il2d_ord = vfft_policy_ord_rankn(cfg);
    int il2d_tbl_done = 0;     /* N1 tables built early (the N1-arm race) */
    vfft_real *il2d_bluchf = NULL, *il2d_bluchb = NULL;
    vfft_real *il2d_blukf = NULL, *il2d_blukb = NULL;
    vfft_real *il2d_bluscr = NULL;
    int il2d_tpc = 0;                     /* the turned prime pass */
    struct vfft_plan_s *il2d_tpcplan = NULL;
    struct vfft_plan_s **il2d_tpcw = NULL; /* ... and its clones for the threaded form */
    int il2d_tpcw_n = 0;
    void *il2d_rd0 = NULL;                /* the Rader stage at stage 0 (il2d_col.h rd0) */
    int il2d_axis_raced = 0;   /* the cell's axes were raced in this create (a cold cell) */
    int il2d_row_due = 0, il2d_turn_due = 0, il2d_csk_due = 0;   /* a child whose recipe is new to this cell: the plane's final (il2d_tier.h, _il2d_child_final) */
    vfft_real *il2d_tpcscr = NULL;
    vfft_ilcol_t il2d_rcol;   /* the real tier's built column, its one owner until the plan takes it (il2d_rcol_own) */
    int il2d_rcol_own = 0;
    int il2d_bcmt = -1, il2d_bcmtt = -1; /* banked column-MT verdict
                                          * and the T it was raced at */
    int il2d_R[8] = { 0 }, il2d_L[8] = { 0 };
    vfft_il2p_fn il2d_f[8] = { 0 }, il2d_b[8] = { 0 };
    vfft_real *il2d_tf[8] = { 0 }, *il2d_tb[8] = { 0 };
    if (cfg->transform == VFFT_C2C &&
        cfg->layout == VFI_LAYOUT_IL)
    {
        {   /* THE COLUMN-AXIS PASS BUILD: chain (env > banked > raced),
             * forms, Bluestein, the natural leaf
             * redirection, the N1-arm race, tables — _il2d_col_build in
             * il2d_tier.h, the same function a rank-N IL plan runs per
             * column axis. The tier's locals below take its result; the
             * plan commit further down copies them into h->il2d_col. */
            const vw2_ilcol_key_t ck = { 2, N1, N2, 0, il2d_ord, 0, 0, il2d_T };
            vfft_ilcol_t col;
            memset(&col, 0, sizeof col);
            if (!_il2d_col_build(W, cfg, &ck, N1, (size_t)N2,
                                 vfft_policy_rankn_axis_nat(2, 0, il2d_ord), &col,
                                 il2d_fm, sizeof il2d_fm, &il2d_bwl, &il2d_btf,
                                 &il2d_bro, &il2d_bcmt, &il2d_bcmtt, &il2d_bblu, NULL))
                return NULL;
            /* the plan's thread count is in the row's key (v1.3): a threaded
             * plan reads its own row, complete on its own, through the same
             * tokens as a one-thread plan */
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
            il2d_tbl_done = 1;         /* the builder built the tables */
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
            {   /* THE ROW PLAN IN ROLE (owner, 2026-10-02): its own store, seeded
                 * from this cell's row (rp_*); it never reads or writes a 1D row */
                const vw2_ilcol_key_t ck2 = { 2, N1, N2, 0, il2d_ord, 0, 0, il2d_T };
                vw2__ilcol_key(&ck2, &il2d_pk);
                il2d_rowS = vfft_child_store_for(&W->vw2, &il2d_pk, "rp_");
                if (il2d_rowS && il2d_rowS->vw2.nrec == 0)
                {   /* a four-step's child (k1_fourstep.h): its row cells from the four-step's store */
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
            il2d_row = il2d_rowS ? _il2d_child_create(W, cfg, &rc, &il2d_rowS, &il2d_row_due) : NULL;   /* il2d_tier.h: the shortlist */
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
                return NULL;
            }
            /* the BATCHED row route (ro=2): the n1ccs pair
             * at radix N2 -- one kernel call per run of rows, lane k =
             * row k, two rows per vector, no per-row door. Bound
             * whenever the radix has the pair; the axis race (or the
             * banked verdict, or the env pin VFFT_IL2D_ROWOOP=2) decides
             * whether it serves. A banked ro=2 this build has no kernel
             * for is re-raced, never served by another route. */
            il2d_rowb_f = vfft_il_row_fn(N2, 0);   /* the plain row passes: the row family's winner at N2 */
            il2d_rowb_b = vfft_il_row_fn(N2, 1);
            if (!il2d_rowb_f || !il2d_rowb_b)
                il2d_rowb_f = il2d_rowb_b = NULL;
            il2d_rowt_f = vfft_il_rowt_fn(N2, 0);   /* the turn route: the turned-store twin at N2, else n1ccs */
            il2d_rowt_b = vfft_il_rowt_fn(N2, 1);
            if (!il2d_rowt_f || !il2d_rowt_b)
                il2d_rowt_f = il2d_rowt_b = NULL;
            if (il2d_row && il2d_bro == 2)
            {
                if (il2d_rowb_f && !getenv("VFFT_IL2D_ROWOOP"))
                    il2d_rowb = 1;
                else if (!il2d_rowb_f)
                    il2d_bro = -1;
            }
            if (il2d_row && il2d_rowb_f && getenv("VFFT_IL2D_ROWOOP") &&
                atoi(getenv("VFFT_IL2D_ROWOOP")) == 2)
                il2d_rowb = 1;
            /* the BATCHED TWO-PASS rows (ro=3): the row child's
             * own two-pass factorization through the row-loop twins of its
             * four stage kernels -- per chunk of rows one call per stage,
             * staged through a per-worker contiguous scratch. Bound when the
             * child is a two-pass plan whose kernels all have twins; the
             * axis race (or the banked ro=3, or VFFT_IL2D_ROWOOP=3) decides. */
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
                                                            * (size_t)N2 * sizeof(double));
                }
                if (!il2d_rowb2_scr)
                    il2d_rowb2_leaf_f = il2d_rowb2_mid_f = il2d_rowb2_t2t_b = il2d_rowb2_n1_b = NULL;
            }
            if (il2d_row && il2d_bro == 3)
            {
                if (il2d_rowb2_leaf_f && !getenv("VFFT_IL2D_ROWOOP"))
                    il2d_rowb2 = 1;
                else if (!il2d_rowb2_leaf_f)
                    il2d_bro = -1;
            }
            if (il2d_row && il2d_rowb2_leaf_f && getenv("VFFT_IL2D_ROWOOP") &&
                atoi(getenv("VFFT_IL2D_ROWOOP")) == 3)
                il2d_rowb2 = 1;
            /* the TURN route: the whole plane through the 1D
             * engine -- the batched mono row kernel with TURNED stores into
             * an N2 x N1 scratch, the N2 columns as its rows through the
             * in-place K=1 natural plan at N1, one back-turn. NATURAL cells
             * whose N2 has the n1ccs pair and whose N1 has an in-place K=1
             * plan (the door creates that cell here: replayed or raced and
             * banked like any 1D cell). The axis race decides (one arm);
             * banked turn=1; VFFT_IL2D_ROWOOP=4 pins it. Where the pruning law
             * takes the turn away (policy_il.h vfft_policy_il2d_turn_races: an odd
             * column; a composite one at one thread above the L1d) neither the
             * N1 plan nor the arm is built, and a row banked turn=1 re-races. */
            if (il2d_row && !il2d_blu && il2d_rowt_f && vfft_policy_rankn_axis_nat(2, 0, il2d_ord) &&
                !vfft_policy_il2d_turn_races(N1, N2, il2d_T))
            {
                if (vw2_2d_il_tok_geti(&W->vw2, N1, N2, il2d_ord, il2d_T, "turn", 0) == 1)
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
                il2d_turnS = vfft_child_store_for(&W->vw2, &il2d_pk, "turn_");   /* the turn plan in role (turn_*) */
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
                if (il2d_turn_plan && !getenv("VFFT_IL2D_ROWOOP") &&
                    vw2_2d_il_tok_geti(&W->vw2, N1, N2, il2d_ord, il2d_T, "turn", 0) == 1)
                    il2d_turn = 1;
                if (il2d_turn_plan && getenv("VFFT_IL2D_ROWOOP") && atoi(getenv("VFFT_IL2D_ROWOOP")) == 4)
                    il2d_turn = 1;
            }
            /* the SKEWED column pass (csk): a single-stage column
             * chain writes the scratch at pitch N2 + 8, the rows move it into
             * the plane. The scratch and the out-of-place K=1 plan at N2 (the
             * per-row route from the scratch; the batched routes need none)
             * are built whenever the chain is single-stage; the axis race
             * decides (crossed with the row routes); banked csk=1;
             * VFFT_IL2D_CSK=1 pins it. */
            il2d_csk_f = vfft_k1_mono_ilc_fn(N1, 0);
            il2d_csk_b = vfft_k1_mono_ilc_fn(N1, 1);
            if (!il2d_csk_f || !il2d_csk_b)
                il2d_csk_f = il2d_csk_b = NULL;
            if (il2d_row && !il2d_blu && il2d_csk_f)
            {   /* its own single column stage (the n1c pair at radix N1, natural
                 * by construction): the route stands beside the banked chain
                 * whatever the chain race picked */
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
                    il2d_cskS = vfft_child_store_for(&W->vw2, &il2d_pk, "csk_");   /* the skewed pass's row plan in role (csk_*) */
                    oc.wisdom = (vfft_wisdom *)il2d_cskS;
                    oc.wisdom_write = 0;
                    oc.recalibrate = cfg->recalibrate;
                    il2d_csk_row = il2d_cskS ? _il2d_child_create(W, cfg, &oc, &il2d_cskS, &il2d_csk_due) : NULL;
                }
                if (il2d_csk_scr && !getenv("VFFT_IL2D_ROWOOP") && !getenv("VFFT_IL2D_CSK") &&
                    vw2_2d_il_tok_geti(&W->vw2, N1, N2, il2d_ord, il2d_T, "csk", 0) == 1)
                    il2d_csk = 1;
                if (il2d_csk_scr && getenv("VFFT_IL2D_CSK") && atoi(getenv("VFFT_IL2D_CSK")) == 1)
                    il2d_csk = 1;
            }
            /* the ROWS-FIRST walk's out-of-place row plan (vfft_internal.h il2d_rfw; il2d_tier.h,
             * _il2d_rfw_race_1t): a natural chain plan at one thread, out of place, moves its rows through
             * the out-of-place K=1 plan at N2 -- the one the skewed pass builds above (csk_*). Where the
             * skewed pass has none it is built here, when the cell's row names the walk (rfw=) or the cell
             * is cold and the walk is an arm of its last race (the policy's widths); a cell that replays
             * another walk builds none. */
            if (il2d_row && !il2d_blu && il2d_nat && il2d_nst >= 2 && !il2d_csk_row && !il2d_csk_scr &&
                cfg->placement == VFFT_OUTOFPLACE && il2d_T <= 1 && W && !W->vw2_off_2d)
            {
                int rw[3];
                const int named = !cfg->recalibrate && vw2_2d_il_tok_geti(&W->vw2, N1, N2, il2d_ord, il2d_T, "rfw", 0) > 0;
                /* cold: the axis race runs below (its own condition; a row banked ro=1 re-races) */
                const int cold = (il2d_bwl < 0 || il2d_bro < 0 || il2d_bro == 1) && !getenv("VFFT_IL2D_WL") &&
                                 !getenv("VFFT_IL2D_CSK") && !getenv("VFFT_IL2D_ROWOOP") && !getenv("VFFT_IL2D_TFUSE");
                const int pinned = getenv("VFFT_IL2D_RFW") && atoi(getenv("VFFT_IL2D_RFW")) > 0;   /* the probe pin */
                if (pinned || (!getenv("VFFT_IL2D_RFW") &&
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
                    il2d_cskS = vfft_child_store_for(&W->vw2, &il2d_pk, "csk_");   /* the out-of-place row plan in role (csk_*) */
                    oc.wisdom = (vfft_wisdom *)il2d_cskS;
                    oc.wisdom_write = 0;
                    oc.recalibrate = cfg->recalibrate;
                    il2d_csk_row = il2d_cskS ? _il2d_child_create(W, cfg, &oc, &il2d_cskS, &il2d_csk_due) : NULL;
                }
            }
            /* the tile: the banked rbk= (KB of chunk scratch; 8 where a row
             * carries no token), VFFT_IL2D_RB2_KB pinning it for probes */
            if (il2d_rowb2_leaf_f)
            {
                int kb = vw2_2d_il_tok_geti(&W->vw2, N1, N2, il2d_ord, il2d_T, "rbk", 8);
                if (getenv("VFFT_IL2D_RB2_KB") && atoi(getenv("VFFT_IL2D_RB2_KB")) > 0)
                    kb = atoi(getenv("VFFT_IL2D_RB2_KB"));
                il2d_rowb2_ch = (int)_il2d_rb2_rows(kb, (size_t)N2);
            }
            /* column-tile width: env override (env BEATS wisdom; the
             * banked sw= below serves an unbanded serial verdict).
             * 0/absent/invalid = untiled. */
            {
                const char *wce = getenv("VFFT_IL2D_WC");
                il2d_wc = (wce && atoi(wce) > 0 && atoi(wce) < N2)
                              ? atoi(wce)
                              : 0;
            }
            /* the row routes: 0 = the in-place child, 2 = the batched
             * rows, 3 = the batched two-pass rows, raced below and banked
             * as ro=; VFFT_IL2D_ROWOOP=2|3 pins one for a probe. There is
             * no out-of-place child route (ro=1): the in-place K=1 tier
             * serves every N2 (its last candidate is the prime engine); a
             * row banked ro=1 re-races. */
            if (il2d_row && il2d_bro == 1)
                il2d_bro = -1;
            /* staged band route: VFFT_IL2D_STAGED=1 (needs a
             * band; checked after the wl parse below). */
            /* banded walk: VFFT_IL2D_WL = band width in ROWS (the
             * width is the INPUT, the cut is DERIVED).
             * Legal iff wl | N1 and some suffix stage has L_s | wl;
             * anything else warns and stays unbanded. VFFT_IL2D_TFUSE
             * =0 opts out of the per-band row pass (default ON when
             * banded — the fusion is the point). */
            if (il2d_row && !il2d_blu)
            {   /* natural cells too: the natural banded walk in
                 * vfft_execute.h honours wl / cut / tfuse */
                const char *we = getenv("VFFT_IL2D_WL");
                const char *tfe = getenv("VFFT_IL2D_TFUSE");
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
                /* the banked strip width of an unbanded serial verdict
                 * (il2d_large_plane_design.md); env beats it */
                if (il2d_wl == 0 && il2d_bwl == 0 && !getenv("VFFT_IL2D_WC") && !getenv("VFFT_IL2D_WL") &&
                    !cfg->recalibrate && W)
                    il2d_wc = vw2_2d_il_tok_geti(&W->vw2, N1, N2, il2d_ord, il2d_T,
                                                 "sw", 0);
                if (il2d_wl > 0 && !il2d_nat && getenv("VFFT_IL2D_STAGED") &&
                    atoi(getenv("VFFT_IL2D_STAGED")) == 1)
                {
                    /* skew selection: smallest even pad where every
                     * suffix stage's leg stride 16*D*pitch AND the
                     * leaf stride 16*pitch are non-0 mod 4096. */
                    int sk;
                    for (sk = 2; sk <= 32; sk += 2)
                    {
                        const int pit = N2 + sk;
                        int s3, ok2 = ((16 * (size_t)pit) % 4096) != 0;
                        for (s3 = il2d_cut;
                             ok2 && s3 < il2d_nst; s3++)
                        {
                            const int Dv =
                                il2d_L[s3] / il2d_R[s3];
                            if (Dv > 1 &&
                                ((16 * (size_t)Dv * pit) % 4096) == 0)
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
                            * sizeof(double));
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
    /* ── native IL 2D REAL tier (docs/roadmap/fft2d_real_il_design.md)
     * — THE serving for IL real 2D callers (split is not a fallback of
     * IL — native or LOUD refusal). Pure IL end-to-end:
     * rows = the per-row door (the K=1 1D real engine at N2) or the
     * raced IL row plan (il2d_real_plan.h),
     * columns = the n1c/t2c chain over hp1 = N2/2+1 columns with the
     * raced banded walk. Two-phase law (§2.5): the Hermitian fold is
     * R-linear and does not commute with the column stages — fwd
     * rows complete before column stage 0, bwd rows follow the last
     * column stage; no tfuse, and the c2c cells' banked wl/tf
     * verdicts do not port. Out of place, and IN PLACE where the law
     * admits the request (vfft_policy_il2d_ip_ok: r2c and c2r, every thread
     * count; the padded-row plane, docs/roadmap/real_inplace_design.md, 2026-10-08).
     * SPLIT-layout callers keep the split engine
     * untouched. Inexpressible cells (chain/row failures) REFUSE
     * loudly. */
    if ((cfg->transform == VFFT_R2C || cfg->transform == VFFT_C2R) &&
        cfg->layout == VFI_LAYOUT_IL &&
        (cfg->placement == VFFT_OUTOFPLACE || vfft_policy_il2d_ip_ok(cfg, il2d_T)))
    {
        int rok = 1;
        const int oddn2 = (N2 % 2) != 0;
        /* ODD N2: the zr2c reinterpret needs even N2, so odd rows
         * ride a K=1 c2c child instead — promote real -> complex ->
         * keep hp1 bins fwd; Hermitian-extend -> inverse -> Re bwd.
         * Any odd N2 (the child covers odd/prime/awkward via the
         * pair/chain/prime engines). hp1 = N2/2+1 = (N2+1)/2 falls
         * out of the same integer division, so the column pass and
         * the rscr sizing below are the even path untouched. */
        /* order=NATURAL: single-stage chains are natural-native;
         * blu is natural by construction; multi-stage chains take
         * the leaf redirection — resolved AFTER the chain builds
         * (below), never refused up front. */
        if (rok)
        {
            /* THE SHARED COLUMN BUILDER
             * (il2d_real_on_shared_builder_design.md): the c2c builder's
             * decision -- env pin > banked row > the chain race > the
             * column-axis Bluestein, the forms, the natural leaf, the
             * replay-rebuild, the N1-arm race -- serves the real tier
             * too. The real tier's row IS the ilcol key with real = 1
             * ({t=r2c rank 2 N1xN2 ord lay=il}, exactly vw2_2d_rl_*'s
             * key); chain= and blu= are direction-shared on it. What is
             * NOT shared -- rw= wl= cmt= cmtt=, spelled per direction by
             * vw2__rl_tok -- the builder does not know: its plain-name
             * out-params are ignored below and the four are re-read from
             * this direction's tokens. */
            const vw2_ilcol_key_t ck = { 2, N1, N2, 0, il2d_ord, 0, /*real=*/1, il2d_T, il2d_ip };
            vfft_ilcol_t col;
            int bwl_ = -1, btf_ = -1, bro_ = -1, bcmt_ = -1, bcmtt_ = -1;
            memset(&col, 0, sizeof col);
            rok = _il2d_col_build(W, cfg, &ck, N1, il2d_ip ? il2d_ipP : il2d_hp,   /* the column pass over the plane's width */
                                  vfft_policy_rankn_axis_nat(2, 0, il2d_ord), &col,
                                  il2d_fm, sizeof il2d_fm, &bwl_, &btf_, &bro_,
                                  &bcmt_, &bcmtt_, &il2d_bblu, NULL);
            if (rok)
            {
                /* the copy-out, as in the c2c branch */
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
                il2d_tpc = col.tpc;   /* the turned prime pass (a Bluestein column whose verdict turned it) */
                il2d_tpcplan = col.tpcplan;
                il2d_tpcw = col.tpcw;
                il2d_tpcw_n = col.tpcw_n;
                il2d_tpcscr = col.tpcscr;
                il2d_tpcS = col.tpcS;
                il2d_rcol = col;      /* a refusal below frees the column through its owner (_il2d_col_free) */
                il2d_rcol_own = 1;
                /* the per-direction verdicts (wl cmt cmtt): from the
                 * row, this direction's tokens, never under recalibrate;
                 * -1 = unraced, and the wl race below fills it in */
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
            /* the odd row child: K=1 c2c at N2, NATURAL (the CCE
             * bins must come out in order), OOP into the row pair
             * buffer. Serial — the row loop is plain (the odd rows
             * are not threaded). */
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
            {   /* THE ROW CHILD IN ROLE: its own store, seeded from this cell's real row
                 * (rp_*, or rp_c2r_* for a c2r plan); it never reads or writes a 1D row */
                const vw2_ilcol_key_t ck2 = { 2, N1, N2, 0, il2d_ord, 0, 1, il2d_T, il2d_ip };
                vw2__ilcol_key(&ck2, &il2d_pk);
                il2d_rowS = vfft_child_store_for(&W->vw2, &il2d_pk, cfg->transform == VFFT_C2R ? "rp_c2r_" : "rp_");
            }
            rc.wisdom = (vfft_wisdom *)il2d_rowS;
            rc.wisdom_write = 0;
            rc.recalibrate = cfg->recalibrate;
            il2d_row = il2d_rowS ? _il2d_child_create(W, cfg, &rc, &il2d_rowS, NULL) : NULL;   /* il2d_tier.h: the row race shared by every plane with this row length */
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
                return NULL;
            }
            if (cfg->transform == VFFT_C2R)
            {
                il2d_rscr = (vfft_real *)vfft_aligned_alloc(
                    (2 * (size_t)N1 * ((il2d_ip ? il2d_ipP : il2d_hp) + 3) + 8)   /* the plane's pitch (door 2 past hp1), room for the raced pitch + 3 (il2d_real_pitch.h) */
                    * sizeof(double));
                if (!il2d_rscr)
                {
                    vfft_destroy(il2d_row);
                    vfft_aligned_free(il2d_orbuf);
                    if (il2d_rcol_own)
                        _il2d_col_free(&il2d_rcol);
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
            rc.placement = cfg->placement;   /* in place: the K = 1 in-place real plan per row, each on its padded row */
            rc.rigor = cfg->rigor;
            rc.dims = 1;
            rc.n[0] = N2;
            rc.howmany = (size_t)N1;
            rc.batch_geom = VFFT_BATCH_CONTIGUOUS;
            rc.layout = VFI_LAYOUT_IL;
            /* the row pass IS a transform-contiguous batch of N1 whole
             * rows — exactly the shape the TC clone MT threads (clones
             * gated by _tc_inner_mt_safe: the zr2c route is pool-free,
             * and _tc_clone_equiv proves each clone bit-equivalent), so
             * the caller's thread budget passes straight through. */
            rc.nthreads = cfg->nthreads;
            {   /* THE ROW CHILD IN ROLE (the real batch at N2 x N1 and everything it
                 * banks: its rows, its inner's); seeded from this cell's real row */
                const vw2_ilcol_key_t ck2 = { 2, N1, N2, 0, il2d_ord, 0, 1, il2d_T, il2d_ip };
                vw2__ilcol_key(&ck2, &il2d_pk);
                il2d_rowS = vfft_child_store_for(&W->vw2, &il2d_pk, cfg->transform == VFFT_C2R ? "rp_c2r_" : "rp_");
            }
            rc.wisdom = (vfft_wisdom *)il2d_rowS;
            rc.wisdom_write = 0;
            rc.recalibrate = cfg->recalibrate;
            il2d_row = il2d_rowS ? _il2d_child_create(W, cfg, &rc, &il2d_rowS, NULL) : NULL;   /* il2d_tier.h: the row race shared by every plane with this row length */
            /* PURITY GATE: the TC inner must be one of the interleaved
             * real engines — zr2c (the composite), the real pair, ZTT-r
             * or the real mono (il/real/zrp_build.h: the door's four
             * engines, banked per 1D cell) — because the 1D OOP real
             * create quietly falls through to the split-interior CCE
             * path when none builds, and serving that here would rebuild
             * the veneer under a native flag (a hybrid IL/split route). */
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
                /* the §2.6 contract: input-preserving OOP c2r — the
                 * reversed column chain's first executed stage moves
                 * the caller's z into this plane; the rows read it
                 * and write the caller's real dst. */
                /* +8 dbl pad: the fused c2r unzip reads full 4-wide
                 * e-blocks past the last row's tail (benign lanes). */
                il2d_rscr = (vfft_real *)vfft_aligned_alloc(
                    (2 * (size_t)N1 * ((il2d_ip ? il2d_ipP : il2d_hp) + 3) + 8)   /* the plane's pitch (door 2 past hp1), room for the raced pitch + 3 (il2d_real_pitch.h) */
                    * sizeof(double));
                if (!il2d_rscr)
                {
                    vfft_destroy(il2d_row);
                    il2d_row = NULL;
                }
            }
            /* ── the banded column walk's width (env VFFT_IL2D_WL,
             * shared name with c2c; 0 pins unbanded) > banked wl= >
             * the create-time race. Legality: wl | N1 and a suffix
             * stage with L_s | wl (cut derived); illegal warns and
             * stays unbanded. Rows are OUTSIDE the walk (§2.5). */
            if (il2d_row)
            {
                const char *we = getenv("VFFT_IL2D_WL");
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
        if (!rok && il2d_rcol_own)
        {   /* the column built for a cell that then refused: its owner frees every table, scratch, the Rader engine
             * and the turned prime pass with its clones */
            _il2d_col_free(&il2d_rcol);
            il2d_rcol_own = 0;
            il2d_rd0 = NULL;
            il2d_nst = 0;
        }
        if (!rok && il2d_nst)
        {
            /* tables built for a cell that then refused */
            int s2;
            if (il2d_rd0)
            {   /* the Rader stage's engine (its tags go with the tables below) */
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
            /* split is NOT a fallback of IL — no veneer.
             * (row door / purity / chain / tables failed; the
             * specific cause warned above.) */
            _vfft_warn("vfft_create: IL 2D %s %dx%d — native tier "
                       "construction failed; unsupported for now "
                       "(no split fallback by owner law)",
                       _vfft_tname(cfg->transform), N1, N2);
            return NULL;
        }
        if (il2d_row && getenv("VFFT_IL2D_LOG"))
            fprintf(stderr, "[il2d-real] native %s %dx%d nst=%d "
                            "engaged\n",
                    cfg->transform == VFFT_C2R ? "c2r" : "r2c",
                    N1, N2, il2d_nst);
    }
    struct vfft_plan_s *h = (struct vfft_plan_s *)calloc(1, sizeof *h);
    if (!h)
    {
        if (il2d_row)
            vfft_destroy(il2d_row);
        vfft_aligned_free(il2d_rscr);
        if (il2d_rcol_own)
            _il2d_col_free(&il2d_rcol);
        return NULL;
    }
    il2d_rcol_own = 0;   /* the plan owns the column from here (h->il2d_col, freed at vfft_destroy) */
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
    h->il2d_rscr_P = il2d_ip ? il2d_ipP : il2d_hp;   /* the plane's CCE pitch until the pitch form races (il2d_real_pitch.h) */
    h->il2d_ip = il2d_ip;
    h->il2d_ipP = il2d_ipP;
    h->il2d_oddn2 = il2d_oddn2;
    h->il2d_orbuf = il2d_orbuf;
    h->il2d_col.nat = il2d_nat;
    h->il2d_col.natperm = il2d_natperm;
    h->il2d_col.natscr = il2d_natscr;
    h->il2d_col.natstage = NULL;
    h->il2d_col.natst = 1;
    if (il2d_nat && il2d_natscr && il2d_nst >= 1)
    {   /* the leaf's staging, one slot per worker (il2d_col.h; il2d_natural_leaf_design.md) */
        const int Rl = il2d_R[il2d_nst - 1];
        const int T = h->nthreads > 0 ? h->nthreads : 1;
        h->il2d_col.natstage = _il2d_stage_alloc(T, Rl, h->il2d_col.rn);
        /* its finished rows through the cache on a plane the caches hold (policy_il.h, vfft_policy_il2d_rows_cached) */
        h->il2d_rows_cached = !_il2d_part_depth && vfft_policy_il2d_rows_cached(N1, (long long)h->il2d_col.rn);
    }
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
    /* ── the AXIS RACE: wl and rowoop timed on the FULL
     * execute (they involve the rows), the winner set on the plan
     * and banked WITH the chain as one verdict. Runs only when the
     * axes are unknown: no env override and no banked verdict.
     * MUST sit AFTER the stage-array commits above — it executes h.
     * c2c ONLY: the real tier has no banded walk / row route to race
     * (fft2d_real_il_design.md §2.5 — banding+tfuse on a real plan is
     * the illegal fusion). */
    if (h->transform == VFFT_C2C && h->il2d_row && !il2d_blu &&
        !getenv("VFFT_IL2D_WL") && !getenv("VFFT_IL2D_CSK") &&
        !getenv("VFFT_IL2D_ROWOOP") && !getenv("VFFT_IL2D_TFUSE") &&
        (il2d_bwl < 0 || il2d_bro < 0))
    {   /* at T > 1 the T-aware race: every route's clone set
         * first, every arm threaded, the unneeded sets dropped after */
        if (h->nthreads > 1)
        {
            _il2d_c2c_build_clone_sets_all(h, cfg, h->nthreads);
            _il2d_nat_sscr_build(&h->il2d_col, N1, N2, h->nthreads);   /* the strips' dense scratch before the race: its arms run the form that serves */
        }
        _il2d_axis_arm_t axw;
        double axns = 1e300;
        int axmt;
        memset(&axw, 0, sizeof axw);
        il2d_axis_raced = 1;
        axmt = _il2d_axis_race(h, W, cfg, N1, N2, 0, &axw, &axns);
        if (h->nthreads > 1 && axmt && !getenv("VFFT_IL2D_CHAIN") && !getenv("VFFT_IL2D_FORMS"))
            /* THE CHAIN RACE AT T: every other chain of the pool in its threaded forms on the whole transform,
             * against this verdict; a new chain is installed and banked, its forms in il2d_fm */
            _il2d_chain_race_t(h, W, cfg, N1, N2, &axw, axns, il2d_fm, sizeof il2d_fm);
        if (h->nthreads > 1)
        {
            _il2d_c2c_drop_unneeded_clones(h);
            /* the threading verdict was raced for the OLD route: a new
             * route at this T re-races it (a stale strips verdict replayed
             * onto the tiled rows made 128x256 slower at T=8 than at 1) --
             * unless the axis race decided it WITH the route (axmt: its per-form
             * champions and their final), banked on the row: replayed below */
            il2d_bcmt = axmt ? h->il2d_col.colmt : -1;
            il2d_bcmtt = axmt ? h->nthreads : -1;
        }
    }
    /* c2c MT. Build the per-worker row clones (the serving
     * row path mutates shared plan state), then serve the banked
     * cmt verdict ONLY at the T it was raced at, else race and
     * bank. Runs AFTER the axis race — the row route (rowoop) the
     * clones must match is final only then. */
    if (h->transform == VFFT_C2C && h->il2d_row && h->nthreads > 1)
    {   /* (Bluestein cells race too: the window pipeline; the turn and
         * the skewed pass: their row-slab walks, one threaded arm each) */
        const char *ce = getenv("VFFT_IL2D_NO_COLMT");
        const char *ae = getenv("VFFT_IL2D_MTARM");   /* the probe pin for the threaded arm: 0 block, 1 strips, 2 tile */
        _il2d_c2c_build_clones(h, cfg, h->nthreads);
        _il2d_nat_sscr_build(&h->il2d_col, N1, N2, h->nthreads);   /* the strips' dense scratch */
        if (ae)
        {
            h->il2d_col.colmt = 1;
            h->il2d_col.natarm = atoi(ae);
            h->il2d_col.msw = 0;
            h->il2d_col.natst = 1;
        }
        else if (ce)
            h->il2d_col.colmt = (atoi(ce) == 0);
        else if (il2d_bcmt >= 0)   /* the row is the plan's own T (v1.3) */
        {   /* the verdict and its shape (mtarm/msw), at the T raced */
            const int ord = il2d_ord;   /* the cell's order class (policy.h, L4) */
            h->il2d_col.colmt = il2d_bcmt;
            h->il2d_col.natarm = il2d_bcmt ? vw2_2d_il_tok_geti(&W->vw2, N1, N2, ord, h->nthreads, "mtarm", 0) : 0;
            h->il2d_col.msw = il2d_bcmt ? vw2_2d_il_tok_geti(&W->vw2, N1, N2, ord, h->nthreads, "msw", 0) : 0;
            h->il2d_col.natst = il2d_bcmt ? vw2_2d_il_tok_geti(&W->vw2, N1, N2, ord, h->nthreads, "nls", 1) : 1;
        }
        else
            _il2d_c2c_mt_race(h, W, cfg, N1, N2);
    }
    else if (h->transform == VFFT_C2C && h->il2d_row && h->il2d_col.nat && h->il2d_col.natstage && W && !W->vw2_off_2d)
        /* one thread: the leaf the row names, else staged. The measuring planner races no leaf at one thread and
         * writes no nls there; the estimate's recipe carries its LEAF rule's (est__leaf_staged, estimate_nd_il.h) */
        h->il2d_col.natst = vw2_2d_il_tok_geti(&W->vw2, N1, N2, il2d_ord, il2d_T, "nls", 1) != 0;
    /* THE LEAF AT ONE THREAD (il2d_tier.h, _il2d_leaf_race_1t): a cell whose axes were raced in this create times
     * its natural leaf staged and strided on the whole transform and banks nls= */
    if (il2d_axis_raced && h->transform == VFFT_C2C && h->il2d_row && h->nthreads <= 1)
        _il2d_leaf_race_1t(h, W, cfg, N1, N2);
    /* THE ROWS-FIRST WALK (il2d_tier.h, _il2d_rfw_race_1t): a cell whose axes were raced in this create times the
     * walk it stands with against the rows-first walk on the whole transform and banks rfw=; a cell that replays
     * its row takes the width it names */
    if (h->transform == VFFT_C2C && h->il2d_row && h->nthreads <= 1 && W && !W->vw2_off_2d)
    {   /* VFFT_IL2D_RFW=w pins the strip width for a PROBE (0 = the walk the axes name): env beats wisdom and
         * never writes it; the other walk pins (WL, CSK, ROWOOP, TFUSE) keep the walk they name */
        const char *re = getenv("VFFT_IL2D_RFW");
        if (re)
            _il2d_rfw_set(h, atoi(re));
        else if (il2d_axis_raced)
            _il2d_rfw_race_1t(h, W, cfg, N1, N2);
        else if (!cfg->recalibrate && !getenv("VFFT_IL2D_WL") && !getenv("VFFT_IL2D_CSK") && !getenv("VFFT_IL2D_ROWOOP") &&
                 !getenv("VFFT_IL2D_TFUSE"))
            _il2d_rfw_set(h, vw2_2d_il_tok_geti(&W->vw2, N1, N2, il2d_ord, il2d_T, "rfw", 0));
    }
    /* THE CHILD'S FINAL (il2d_tier.h, _il2d_child_final): the plan's form is settled -- the candidates of the
     * shortlist behind the 1D plan its route runs, timed on the whole transform; the winner stays */
    if (h->transform == VFFT_C2C && h->il2d_row && W)
    {
        _il2d_child_final(h, W, cfg, N1, N2, il2d_row_due, il2d_turn_due, il2d_csk_due);
        il2d_row = h->il2d_row; il2d_rowS = h->il2d_rowS;   /* the create's own names for them */
        il2d_turn_plan = h->il2d_turn_plan; il2d_turnS = h->il2d_turnS;
        il2d_csk_row = h->il2d_csk_row; il2d_cskS = h->il2d_cskS;
    }
    /* the raced per-stage forms land on the c2c chain row HERE, the twin
     * of the real tier's re-bank below: the column build raced them
     * before the axis race wrote the row (vw2_2d_forms_rebank) */
    if (h->transform == VFFT_C2C && W && !W->vw2_off_2d && !getenv("VFFT_IL2D_FORMS") &&
        vw2_2d_forms_rebank(&W->vw2, 0, N1, N2, il2d_fm, il2d_ord, il2d_T, 0))
        _vw2_persist(W, cfg);
    /* ── the REAL tier's wl race (the banded column walk's width): runs
     * only when env is FULLY silent (an env-pinned chain skips the
     * banked-row read AND must never bank — env beats wisdom, never writes
     * it) and the rl cell carries no wl= verdict; banks chain+wl
     * direction-shared. Same after-the-commits law as the c2c axis race —
     * it executes h. */
    if ((h->transform == VFFT_R2C || h->transform == VFFT_C2R) &&
        h->il2d_row && !il2d_oddn2 && !il2d_blu && !il2d_nat &&
        !getenv("VFFT_IL2D_CHAIN") && !getenv("VFFT_IL2D_WL") &&
        il2d_bwl < 0)
    {   /* at T > 1 the race decides the column verdict too (every width under both modes): the
         * colmt block below serves it as a banked one */
        const int m = _il2d_real_wlrace(h, W, cfg, N1, N2);
        if (m >= 0)
            il2d_bcmt = m;
    }
    /* the raced per-stage forms land on the real chain row HERE: on a
     * cold real cell that row is first written by the wl race's rl bank
     * above, after the forms step ran — without this re-bank the next
     * create (a column-MT clone, the replay) would re-race the forms and
     * could serve different kernels than this handle (MT != ST). */
    if ((h->transform == VFFT_R2C || h->transform == VFFT_C2R) &&
        il2d_fm[0] && W && !W->vw2_off_2d && !getenv("VFFT_IL2D_FORMS"))
    {
        int ok = vw2_2d_forms_bank(&W->vw2, 1, N1, N2, il2d_fm, il2d_ord, il2d_T, il2d_ip);
        if (!ok)
        {   /* no real row yet: the wl race did not run (an env pin on the
             * axis, e.g. a gate's VFFT_IL2D_WL) or refused. The forms
             * verdict still has a home — the row with the served chain and
             * NO axis tokens (wl unraced, never erased: a later wl race
             * MERGES into this row). */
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
    /* the column-MT verdict. Serve a banked one ONLY when it was
     * raced at THIS thread count; otherwise race and bank. A
     * single-threaded plan never threads columns and never races. Before
     * the row and column plans (2026-10-06): at T > 1 their races run their
     * forms under this verdict, the pass each cell serves. */
    int il2d_cmt_race = 0;   /* a cold cell at T > 1: the column-verdict race runs AFTER the row plan is bound (2026-10-09) */
    if ((h->transform == VFFT_R2C || h->transform == VFFT_C2R) &&
        h->il2d_row && h->nthreads > 1)
    {   /* (Bluestein cells race too). The verdict's shape rides with it since the strips joined
         * (2026-10-08): mtarm= msw= on the row (the direction's twins, _p at door 2) -- a row
         * without them (banked before the strips, or by the width race alone) races once more */
        const char *ce = getenv("VFFT_IL2D_NO_COLMT");
        const int c2r = h->transform == VFFT_C2R;
        char tkb_a[16], tkb_w[16];
        const char *tk_mtarm = _il2d_tkp(h, c2r ? "mtarm_c2r" : "mtarm", tkb_a, sizeof tkb_a);
        const char *tk_msw = _il2d_tkp(h, c2r ? "msw_c2r" : "msw", tkb_w, sizeof tkb_w);
        const char *bm = (W && !W->vw2_off_2d && !cfg->recalibrate) ? vw2_2d_rl_tok_gets(&W->vw2, N1, N2, il2d_ord, il2d_T, tk_mtarm, il2d_ip) : NULL;
        if (ce)
            h->il2d_col.colmt = (atoi(ce) == 0);
        else if (il2d_bcmt >= 0 && bm)   /* the row is the plan's own T (v1.3), its shape banked */
        {
            const char *bw = vw2_2d_rl_tok_gets(&W->vw2, N1, N2, il2d_ord, il2d_T, tk_msw, il2d_ip);
            h->il2d_col.colmt = il2d_bcmt;
            h->il2d_col.natarm = il2d_bcmt ? atoi(bm) : 0;
            h->il2d_col.msw = (il2d_bcmt && bw) ? atoi(bw) : 0;
            if (h->il2d_col.colmt && h->il2d_col.natarm == 1 && h->il2d_col.nat)
                (void)_il2d_real_sscr_build(&h->il2d_col, N1, h->il2d_col.rn, thread_pool_workers_for(h->nthreads));
        }
        else
        {   /* the PROVISIONAL verdict the row plan races under: threaded, the matched partition (the
             * dispatcher runs serial where it cannot engage); the race itself comes after the row
             * plan, with the rows as the cell serves them -- a verdict taken under the door's rows
             * (serial where the door's inner is not pool-free) misled 16x1024 / 32x1024 c2r in place */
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
    /* the r2c ROW ENGINE (il2d_real_plan.h): the plan's own row plan -- env
     * pin, the banked rx=, or the row race in the row role. After the forms
     * re-bank above, so the row it banks on is the cell's. Every N2 since
     * 2026-10-07: an odd N2 races the odd door's engines (the real mono, the
     * real flat DIT, the real Bluestein) in the row role against its c2c child
     * route, which stays the route when nothing beats it. At every thread
     * count since 2026-10-06 -- under T > 1 the pass threads by row ranges (an
     * engine through its worker clones) and the verdict lands on the T row. */
    if (h->transform == VFFT_R2C && h->il2d_row)
        _il2d_real_rowplan(h, W, cfg, N1, N2, il2d_ord, il2d_T);
    /* C2R'S COLUMN PASS ON THE CALLER'S PLANE (policy_il.h, 2026-12-02): in place at every thread count, out of place
     * on T > 1 threads where the request lets the plan overwrite its input, the reverse column pass lands on the
     * caller's CCE plane -- at one thread not where its one kernel would alias itself there (policy_il.h
     * vfft_policy_il2d_onek_aliases). Set before the c2r races below: each times the whole transform as it serves
     * (il2d_tier.h _il2d_c2r_whole) */
    if (h->transform == VFFT_C2R && h->il2d_row)
    {
        const vfft_ilcol_t *c = &h->il2d_col;
        const int onek = c->nst == 1 && c->f[0] && !c->nat && !c->blu && !c->tpc;   /* one kernel (a Rader stage is none) */
        h->il2d_cip = vfft_policy_il2d_c2r_cols_inplace_ok(cfg, h->nthreads, onek && vfft_policy_il2d_onek_aliases(N1, c->rn));
    }
    /* its c2r twin (2026-10-05): the backward row pass's own plan, raced in
     * the row role on a CCE plane and banked as the row's rx_c2r= / rxs_c2r=.
     * Every N2 since 2026-11-25, as the r2c's: an odd N2 races the odd door's
     * engines backward against the c2c child route (512 x 2039 at 8 threads:
     * the route's rows ran on one thread, 0.17x MKL) */
    if (h->transform == VFFT_C2R && h->il2d_row)
        _il2d_real_rowplan_c2r(h, W, cfg, N1, N2, il2d_ord, il2d_T);
    /* THE COLUMN VERDICT (il2d_real_mt.md §6.4): the whole transform in serving order -- the rows as
     * just bound, the columns serial / the matched partition / the column blocks at every width --
     * raced here, after the row plan, banked cmt= mtarm= msw= (2026-10-09) */
    if (il2d_cmt_race)
        _il2d_real_colmt_race(h, W, cfg, N1, N2);
    /* the r2c COLUMN PLAN: the column pass's form (the chain's natural leaf
     * strided or staged, or the one-kernel leaf at N1 = 128) and its stack
     * states, raced on the cell's own column pass as it serves (any N2 parity;
     * threaded under the colmt verdict at T > 1, one state for the pass there) */
    if (h->transform == VFFT_R2C && h->il2d_row)
        _il2d_real_colplan(h, W, cfg, N1, N2, il2d_ord, il2d_T);
    /* THE REAL AXIS ON N1 (2026-10-07, il2d_real_axis.h): at an even N1 and an
     * odd N2 the whole-plan form -- row pairs packed, the c2c chain at N1/2 on
     * the columns, the fold, c2c(N2) on N1/2+1 rows -- raced against the
     * standard walk just bound above (env pin, the banked raxis=, or the
     * race); its children in role on the real row (rax_*, raxr_*). One thread. */
    if (h->transform == VFFT_R2C && h->il2d_row)
        _il2d_rax_plan(h, W, cfg, N1, N2, il2d_ord, il2d_T);
    /* THE FUSED WALK (2026-10-07, il2d_real_fuse.h): the rows fused into
     * column stage 0 by digit, the suffix tiled -- raced against the standard
     * walk where that walk serves (a natural chain of two stages or more, the
     * real axis on N1 not serving); env pin, the banked tf=, or the race. */
    if (h->transform == VFFT_R2C && h->il2d_row)
        _il2d_tf_plan(h, W, cfg, N1, N2, il2d_ord, il2d_T);
    /* the r2c SKEWED plane (il2d_real_pitch.h): a one-kernel column pass on a private
     * plane off the aliasing pitch, the rows copied out -- raced; csk= */
    if (h->transform == VFFT_R2C && h->il2d_row)
        _il2d_rcsk_plan(h, W, cfg, N1, N2, il2d_ord, il2d_T);
    /* its c2r twin: the reverse column pass's form (the chain's natural leaf
     * strided or staged, or the backward one-kernel leaf) and its stack
     * states, raced on the cell's own reverse pass (cx_c2r= / cxs_c2r=) */
    if (h->transform == VFFT_C2R && h->il2d_row)
        _il2d_real_colplan_c2r(h, W, cfg, N1, N2, il2d_ord, il2d_T);
    /* the DESTROYING c2r (2026-10-06): a request that permits its input to be
     * overwritten (vfft_config_t.destroy_input) races the one-kernel column
     * pass in place on the caller's plane against the scratch form, where the
     * law admits the cell (policy_il.h); banked cxd_c2r= / cxds_c2r=. After
     * the c2r row and column plans: the race runs the whole transform through
     * them. */
    if (h->transform == VFFT_C2R && h->il2d_row && (cfg->destroy_input || il2d_ip))   /* in place: destroyed by nature */
        _il2d_real_destroyplan_c2r(h, W, cfg, N1, N2, il2d_ord, il2d_T);
    /* the fused walk's c2r twin (il2d_real_fuse.h): the reverse leaf and the mids
     * per tile, stage 0 by digit into the staging, the backward rows from it --
     * raced against columns-then-rows where that walk serves (never beside the
     * destroying form); env pin, the banked tf_c2r=, or the race. */
    if (h->transform == VFFT_C2R && h->il2d_row)
        _il2d_tf_plan(h, W, cfg, N1, N2, il2d_ord, il2d_T);
    /* the c2r column-inverse plane's PITCH (il2d_real_pitch.h): hp1 + d off the
     * aliasing pitch for a one-kernel pass -- raced; cxp_c2r= */
    if (h->transform == VFFT_C2R && h->il2d_row)
        _il2d_cxp_plan(h, W, cfg, N1, N2, il2d_ord, il2d_T);
    /* the children's recipes onto this cell's row (wisdom2_child.h) */
    if (h->transform == VFFT_C2C)
        _il2d_children_put(W, cfg, h, N1, N2, il2d_ord, il2d_T);
    else
        _il2d_real_children_put(W, cfg, h, N1, N2, il2d_ord, il2d_T);
    return h;
}

#endif /* VFFT_IL_FFT2D_CREATE_IL_H */
