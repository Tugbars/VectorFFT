/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/*!
 * @file real_create_il.h
 * @brief The create of a 1D real transform, R2C or C2R, in the interleaved layout.
 *
 * One transform for a plan. The engines depend on the parity of N:
 * @verbatim
 *   even  il/real/zrp_build.h: zr2c (the half spectrum read as z[N/2], a complex child
 *         plan, and the fold of a real transform), zrp (the real pair), zttr (the real
 *         ZTURN-T), zfsr (the real four-step) and zrm (the one-kernel real transform)
 *   odd   il/real/odd_build.h: zrm (the one-kernel real transform), zrf (the real flat
 *         chain) and zrb (the real Bluestein), in both placements
 * @endverbatim
 * The engine of a length is on the real row of the store (il/wisdom/wisdom2_real_il.h); when
 * the row is missing, the engines are raced. _vfft_create_real_door, at the end of this
 * file, is what vfft.c calls: it decides what can be built, and warns when it refuses.
 *
 * A batch does not come here. A contiguous batch is a wrapper in vfft.c that runs K of these
 * plans, and a lane-major batch is created in il/rank1/lm_batch_il.h.
 *
 * It calls statics of vfft.c, which includes it after those are defined.
 */
#ifndef VFFT_IL_REAL_CREATE_IL_H
#define VFFT_IL_REAL_CREATE_IL_H

/*! Creates the plan by the parity of N. Returns the plan, or NULL when no engine could be
 *  built for N. *refused is set to 1 when a warning was given here (out of memory, an odd N,
 *  a request in place); with *refused = 0 the caller warns. */
static struct vfft_plan_s *_vfft_create_real_il(const vfft_cfg_t *cfg,
                                                struct vfft_wisdom_s *W,
                                                int N, int *refused)
{
    int oom = 0;
    struct vfft_plan_s *hz = (N & 1) ? _real_il_odd_build(cfg, N, W) : _real_il_build(cfg, N, W, &oom);
    *refused = 0;
    if (hz)
        return hz; //! the engine of the row, or the winner of the race, which recorded its row
    //! Out of memory: the race has warned, and that warning stands.
    if (oom)
    {
        *refused = 1;
        return NULL;
    }
    if (N & 1)
    {
        _vfft_warn("vfft_create: %s odd N=%d %s: no IL real engine built at this cell "
                   "(every arm failed to build or was gated out); unsupported",
                   _vfft_tname(cfg->transform), N,
                   cfg->placement == VFFT_INPLACE ? "in place" : "out of place");
        *refused = 1;
        return NULL;
    }
    /* An even N in place is refused here, with a warning of its own: the warning of the caller
     * says "out of place". The engines of this file are the only real engines that run in
     * place, so without one there is no in-place plan to give. Nothing else may run in its
     * place: an out-of-place engine writes N + 2 doubles from N reals, and was never checked
     * with its source as its destination. */
    if (cfg->placement == VFFT_INPLACE)
    {
        _vfft_warn("vfft_create: in-place %s N=%d could not build the zr2c route "
                   "(the only in-place real path); no out-of-place fallback exists "
                   "for an in-place plan -- use VFFT_PLACEMENT_OUT",
                   _vfft_tname(cfg->transform), N);
        *refused = 1;
    }
    return NULL;
}

//! Defined in il/il_execute.h: binds the executor of a 1D real plan.
static vfft_plan _vfft_real_bind_exec(vfft_plan hp);
//! The one exit of the creates of this file: the plan with its executor bound.
static vfft_plan _real_finish(struct vfft_plan_s *h)
{
    return _vfft_real_bind_exec((vfft_plan)h);
}

/* The real Bluestein over K lanes (il/real/zrb_lanes.h): a lane-major batch of real transforms
 * of an odd N that has no chain, K > 1, out of place. What the plan is given (the length M,
 * the column chain of M with the forms of its kernels, and the lane tile) is tried at create.
 * The lengths: from the bound up, the smallest power of two, the three smallest lengths of
 * the form 2^a q, and the two smallest lengths that have a chain. The chains: every chain
 * that the enumeration of the column pass gives for each length. The lane tiles: those of a
 * list, on the two fastest candidates. Every candidate is checked against K transforms of
 * one lane through the reference, and timed in bursts; the two fastest are then raced, and
 * the winner is recorded on the real row at q = K. */

/*! Builds the plan of the real Bluestein over K lanes for one M, one chain with its forms, and
 *  one lane tile. Returns NULL when it cannot be built. */
static struct vfft_plan_s *_zrbl_build_plan(const vfft_cfg_t *cfg, int N, int K, int M,
                                            const int *Rs, int nst, const char *forms, int wc)
{
    vfft_zrbl_plan_t *zp = vfft_zrbl_create(N, K, M, Rs, nst, forms, wc);
    struct vfft_plan_s *h;
    if (!zp)
        return NULL;
    h = (struct vfft_plan_s *)calloc(1, sizeof *h);
    if (!h)
    {
        vfft_zrbl_destroy(zp);
        return NULL;
    }
    h->transform = cfg->transform;
    h->placement = VFFT_OUTOFPLACE;
    h->layout = (int)VFI_LAYOUT_IL;
    h->N = N;
    h->K = K;
    h->nthreads = _vfft_plan_threads(cfg);
    h->zrbl = zp;
    return h;
}
/*! Lists the column chains of M into ch and lens, and returns their count. With warn, the
 *  enumeration reports a list that did not fit. */
static int _zrbl_nchains(int M, int (*ch)[8], int *lens, int warn)
{
    int cur[8], n = 0, dropped = 0;
    memset(cur, 0, sizeof cur);
    if (warn) _il2d_enum_rec(M, 0, cur, ch, lens, &n, &dropped);
    else _il2d_enum_rec_body(M, 0, cur, ch, lens, &n, &dropped);
    return n;
}
/*! Lists the candidate lengths M for N, and returns their count. From the bound of the real
 *  Bluestein up to the next power of two: the three smallest of the form 2^a q (q = 3, 5,
 *  7, 9, 15) that have a chain; the two smallest other lengths that have a chain; and that
 *  power of two itself. */
static int _zrbl_m_cands(int N, int *out)
{
    static const int q[5] = { 3, 5, 7, 9, 15 };
    static int ch[VFFT_IL2D_POOL_MAX][8], lens[VFFT_IL2D_POOL_MAX];
    const int mn = vfft_zrb_min_m(N);
    int sm[64], nsm = 0, n = 0, p2 = 16, i, a, k, M;
    while (p2 < mn) p2 <<= 1;
    for (i = 0; i < 5; i++)
        for (a = 2; (1 << a) * q[i] < p2 && nsm < 64; a++)
            if ((1 << a) * q[i] >= mn) sm[nsm++] = (1 << a) * q[i];
    for (i = 1; i < nsm; i++)
        for (k = i; k > 0 && sm[k] < sm[k - 1]; k--) { const int t = sm[k]; sm[k] = sm[k - 1]; sm[k - 1] = t; }
    for (i = 0, k = 0; i < nsm && k < 3; i++)
        if (_zrbl_nchains(sm[i], ch, lens, 0) > 0) { out[n++] = sm[i]; k++; }
    for (M = mn, k = 0; M < p2 && M <= 65536 && k < 2; M++)
    {
        int dup = 0;
        for (i = 0; i < n; i++) if (out[i] == M) dup = 1;
        if (dup) continue;
        if (_zrbl_nchains(M, ch, lens, 0) > 0) { out[n++] = M; k++; }
    }
    out[n++] = p2;
    return n;
}
/*! Tries one candidate: builds it, checks it against the reference (it is dropped, with a
 *  message, at a relative error of 1e-10 or more), times it in three bursts, and keeps it
 *  when it is among the two fastest so far (out and bns, the fastest first). Returns 1 when
 *  the candidate was built. */
static int _zrbl_try(const vfft_cfg_t *cfg, int N, int K, int M, const int *Rs, int nst, const char *forms, int wc,
                     const double *a, const double *ref, double *b, size_t nout,
                     struct vfft_plan_s *out[2], double bns[2])
{
    struct vfft_plan_s *h = _zrbl_build_plan(cfg, N, K, M, Rs, nst, forms, wc);
    double t0, est, best = 1e300;
    int reps;
    if (!h)
        return 0;
    memset(b, 0, nout * sizeof(double));
    _exec_zrbl(h, a, b);
    {
        const double e = _zrpr_relerr(b, ref, nout);
        if (e >= 1e-10)
        {
            char cs[128];
            vfft_zrbl_str(h->zrbl, cs, sizeof cs);
            fprintf(stderr, "[zrbl] N=%d K=%d %s FAILS the gate (rel %.2e vs the reference) -- dropped\n", N, K, cs, e);
            vfft_destroy((vfft_plan)h);
            return 1;
        }
    }
    _exec_zrbl(h, a, b);
    t0 = vfft_now_ns();
    _exec_zrbl(h, a, b);
    est = vfft_now_ns() - t0;
    reps = (int)(1.0e5 / (est > 1.0 ? est : 1.0));
    if (reps < 2) reps = 2;
    if (reps > 256) reps = 256;
    for (int r = 0; r < 3; r++)
    {
        double t = vfft_now_ns();
        for (int i = 0; i < reps; i++) _exec_zrbl(h, a, b);
        t = (vfft_now_ns() - t) / reps;
        if (t < best) best = t;
    }
    if (best < bns[0])
    {
        if (out[1]) vfft_destroy((vfft_plan)out[1]);
        out[1] = out[0]; bns[1] = bns[0];
        out[0] = h; bns[0] = best;
    }
    else if (best < bns[1])
    {
        if (out[1]) vfft_destroy((vfft_plan)out[1]);
        out[1] = h; bns[1] = best;
    }
    else
        vfft_destroy((vfft_plan)h);
    return 1;
}
/*! Tries every chain of every candidate length, with all the lanes in one pass; and then, for
 *  the two fastest, the lane tiles of the list that are below K. Returns the count of the
 *  plans kept in out, 0 to 2. */
static int _zrbl_sweep(const vfft_cfg_t *cfg, int N, int K, const double *a, const double *ref, double *b,
                       size_t nout, struct vfft_plan_s *out[2])
{
    static const int wins[6] = { 2, 4, 8, 16, 32, 64 };
    static int ch[VFFT_IL2D_POOL_MAX][8], lens[VFFT_IL2D_POOL_MAX];
    int Ms[VFFT_ZRB_MAX_M + 2];
    const int nm = _zrbl_m_cands(N, Ms);
    double bns[2] = { 1e300, 1e300 };
    int sR[2][8], sn[2] = { 0, 0 }, sM[2] = { 0, 0 };
    char sf[2][64];
    out[0] = out[1] = NULL;
    for (int m = 0; m < nm; m++)
    {
        const int nc = _zrbl_nchains(Ms[m], ch, lens, 1);
        int nb = 0;
        for (int c = 0; c < nc; c++)
            nb += _zrbl_try(cfg, N, K, Ms[m], ch[c], lens[c], "", 0, a, ref, b, nout, out, bns);
        if (getenv("VFFT_ZRACE_VERBOSE"))
            fprintf(stderr, "[zrbl] N=%d K=%d M=%d: %d of %d chain(s) built; best so far %.0f ns\n", N, K, Ms[m], nb, nc, bns[0]);
    }
    for (int i = 0; i < 2; i++)
        if (out[i])
        {
            sn[i] = out[i]->zrbl->nst; sM[i] = out[i]->zrbl->M;
            memcpy(sR[i], out[i]->zrbl->Rs, sizeof(int) * (size_t)sn[i]);
            snprintf(sf[i], sizeof sf[i], "%s", out[i]->zrbl->forms);
        }
    for (int i = 0; i < 2; i++)
        for (int w = 0; sn[i] && w < 6 && wins[w] < K; w++)
            _zrbl_try(cfg, N, K, sM[i], sR[i], sn[i], sf[i], wins[w], a, ref, b, nout, out, bns);
    return (out[0] != NULL) + (out[1] != NULL);
}
/*! Creates the plan of a lane-major batch of real transforms of an odd N that has no chain.
 *  With a row at q = K, the plan is built from it: eng=zrbl, the form on the column pass; or
 *  eng=zrb at q = K, the transform of one row run over the lanes, with its edge passes at
 *  the stride of the lanes. Without a row, the candidates are raced: the two fastest of the
 *  sweep on the column pass, and the transform of one row over the lanes, built from the
 *  choice for one transform of N (which is raced now when its row is missing). The winner is
 *  recorded on the row at q = K. VFFT_ZRBL=0 turns this create off. Returns NULL when
 *  nothing was built. No create calls it at present. */
static vfft_plan _vfft_create_real_lanes(const vfft_cfg_t *cfg, struct vfft_wisdom_s *W, int N, int K)
{
    const int c2r = cfg->transform == VFFT_C2R;
    const int Tk = _vfft_plan_threads(cfg);
    const size_t hp1 = (size_t)N / 2 + 1, nin = c2r ? 2 * hp1 * (size_t)K : (size_t)N * (size_t)K;
    const size_t nout = c2r ? (size_t)N * (size_t)K : 2 * hp1 * (size_t)K;
    const char *e = getenv("VFFT_ZRBL");
    struct vfft_plan_s *hz[2] = { NULL, NULL };
    double *a, *ref, *b, *ti, *to;
    int refbad = 0;
    vfft_cfg_t c1;
    if (e && e[0] == '0' && !e[1])
        return NULL;
    if (W && !W->vw2_off_oop && !cfg->recalibrate)
    {
        int M = 0, Rs[8], nst = 0, wc = 0, tw = 0;
        char forms[64], kind[8], shape[64];
        _ilprime_inner_desc_t d;
        if (vw2_real_il_lookup_zrbl(&W->vw2, N, K, c2r, 0, Tk, &M, Rs, 8, &nst, forms, sizeof forms, &wc))
        {
            struct vfft_plan_s *h = _zrbl_build_plan(cfg, N, K, M, Rs, nst, forms, wc);
            if (h)
                return _real_finish(h);
        }
        //! The transform of one row over the lanes, its edge passes at the stride of the lanes.
        if (vw2_real_il_lookup_zrb_q(&W->vw2, N, K, c2r, 0, Tk, &M, kind, sizeof kind, shape, sizeof shape, &tw, NULL) &&
            _ilprime_desc_parse(&d, kind, shape, tw))
        {
            struct vfft_plan_s *h = _zrb_build_plan(cfg, N, M, &d);
            if (h)
            {
                h->K = K;
                return _real_finish(h);
            }
        }
    }
    if (!W || W->vw2_off_oop)
        return NULL;
    /* The reference: K transforms of one lane, each through the reference of the 1D real
     * create (_real_il_ref in il/real/zrp_build.h). */
    c1 = *cfg;
    c1.howmany = 1;
    c1.batch_geom = VFFT_BATCH_DEFAULT;
    c1.placement = VFFT_OUTOFPLACE;
    a = (double *)vfft_aligned_alloc((nin + 8) * sizeof(double));
    ref = (double *)vfft_aligned_alloc((nout + 8) * sizeof(double));
    b = (double *)vfft_aligned_alloc((nout + 8) * sizeof(double));
    ti = (double *)vfft_aligned_alloc((2 * hp1 + 8) * sizeof(double));
    to = (double *)vfft_aligned_alloc((2 * hp1 + 8) * sizeof(double));
    if (!a || !ref || !b || !ti || !to)
    {
        vfft_aligned_free(a); vfft_aligned_free(ref); vfft_aligned_free(b); vfft_aligned_free(ti); vfft_aligned_free(to);
        return NULL;
    }
    {
        unsigned sd = 0x9e3779b9u ^ (unsigned)N ^ (unsigned)(K << 12) ^ (unsigned)(c2r << 8);
        for (size_t i = 0; i < nin; i++)
        {
            sd = sd * 1664525u + 1013904223u;
            a[i] = (double)(sd >> 8) / (double)(1u << 24) - 0.5;
        }
        if (c2r)
            for (int t = 0; t < K; t++) a[2 * t + 1] = 0.0; //! bin 0 is real in every lane
        memset(ref, 0, nout * sizeof(double));
        //! Lane t goes out, through the reference of one transform, and back into its lane.
        for (int t = 0; t < K && !refbad; t++)
        {
            if (c2r)
            {
                for (size_t f = 0; f < hp1; f++) { ti[2 * f] = a[2 * (f * (size_t)K + t)]; ti[2 * f + 1] = a[2 * (f * (size_t)K + t) + 1]; }
                if (_real_il_ref(1, N, ti, to) != 0) { refbad = 1; break; }
                for (size_t n = 0; n < (size_t)N; n++) ref[n * (size_t)K + t] = to[n];
            }
            else
            {
                for (size_t n = 0; n < (size_t)N; n++) ti[n] = a[n * (size_t)K + t];
                if (_real_il_ref(0, N, ti, to) != 0) { refbad = 1; break; }
                for (size_t f = 0; f < hp1; f++) { ref[2 * (f * (size_t)K + t)] = to[2 * f]; ref[2 * (f * (size_t)K + t) + 1] = to[2 * f + 1]; }
            }
        }
    }
    vfft_aligned_free(ti); vfft_aligned_free(to);
    if (refbad)
    {
        _vfft_warn("vfft_create: %s N=%d K=%d lane-major: the gate's reference failed its self-check; no engine is raced",
                   _vfft_tname(cfg->transform), N, K);
        vfft_aligned_free(a); vfft_aligned_free(ref); vfft_aligned_free(b);
        return NULL;
    }
    {
        /* The candidates: the two fastest of the form on the column pass, and the transform of
         * one row over the lanes, with its edge passes at the stride of the lanes. The latter
         * is built from the choice for one transform of N, which is raced now when its row at
         * q = 1 is missing. */
        struct vfft_plan_s *arm[3];
        double ns[3];
        int narm = 0, win = 0;
        if (_zrbl_sweep(cfg, N, K, a, ref, b, nout, hz) > 0)
        {
            arm[narm++] = hz[0];
            if (hz[1]) arm[narm++] = hz[1];
        }
        {
            //! The choice for one transform of N (il/real/odd_build.h).
            struct vfft_plan_s *h1 = _real_il_odd_build(&c1, N, W);
            if (h1 && h1->zrb)
            {
                _ilprime_inner_desc_t d;
                if (_ilprime_desc_parse(&d, h1->zrb->ikind, h1->zrb->ishape, h1->zrb->itw))
                {
                    struct vfft_plan_s *hk = _zrb_build_plan(cfg, N, h1->zrb->M, &d);
                    if (hk)
                    {
                        hk->K = K;
                        memset(b, 0, nout * sizeof(double));
                        _exec_zrb(hk, a, b);
                        if (_zrpr_relerr(b, ref, nout) < 1e-10)
                            arm[narm++] = hk;
                        else
                        {
                            fprintf(stderr, "[zrb] N=%d K=%d lanes FAIL the gate -- dropped\n", N, K);
                            vfft_destroy((vfft_plan)hk);
                        }
                    }
                }
            }
            if (h1) vfft_destroy((vfft_plan)h1);
        }
        if (narm == 0)
        {
            vfft_aligned_free(a); vfft_aligned_free(ref); vfft_aligned_free(b);
            _vfft_warn("vfft_create: %s N=%d K=%d lane-major: no IL batch engine built at this cell -- the request goes to the routes",
                       _vfft_tname(cfg->transform), N, K);
            return NULL;
        }
        _vfft_create_race_count++;
        if (narm > 1)
        {
            _odd_arm_t ca[3];
            vfft_race_arm_t arms[3];
            double t0, est;
            int reps;
            for (int i = 0; i < narm; i++)
            {
                ca[i].h = arm[i]; ca[i].in = a; ca[i].out = b;
                arms[i].name = arm[i]->zrbl ? (i ? "zrbl2" : "zrbl") : "zrbK";
                arms[i].run = _odd_arm_run; arms[i].ctx = &ca[i];
            }
            t0 = vfft_now_ns();
            _odd_arm_run(&ca[0]);
            est = vfft_now_ns() - t0;
            reps = (int)(3.0e5 / (est > 1.0 ? est : 1.0));
            if (reps < 2) reps = 2;
            if (reps > 1024) reps = 1024;
            {
                const vfft_race_proto_t proto = { 9, reps, VFFT_RACE_MEDIAN, 1, 1, NULL, NULL, 1 };
                vfft_race_run(&proto, arms, narm, ns);
            }
            for (int i = 1; i < narm; i++)
                if (ns[i] < ns[win]) win = i;
        }
        else
            ns[0] = 0.0;
        if (getenv("VFFT_ZRACE_VERBOSE"))
        {
            fprintf(stderr, "[lanes] N=%d K=%d %s race:", N, K, c2r ? "c2r" : "r2c");
            for (int i = 0; i < narm; i++)
            {
                char cs[128];
                if (arm[i]->zrbl) vfft_zrbl_str(arm[i]->zrbl, cs, sizeof cs);
                else vfft_zrb_str(arm[i]->zrb, cs, sizeof cs);
                fprintf(stderr, " %s:%s=%.0f%s", arm[i]->zrbl ? "zrbl" : "zrbK", cs, ns[i], i == win ? "*" : "");
            }
            fprintf(stderr, "\n");
        }
        vfft_aligned_free(a); vfft_aligned_free(ref); vfft_aligned_free(b);
        {
            struct vfft_plan_s *hw = arm[win];
            const int rc = hw->zrbl
                ? vw2_real_il_bank_zrbl(&W->vw2, N, K, c2r, 0, Tk, hw->zrbl->M, hw->zrbl->Rs, hw->zrbl->nst,
                                        hw->zrbl->forms, hw->zrbl->wc, ns[win])
                : vw2_real_il_bank_zrb_q(&W->vw2, N, K, c2r, 0, Tk, hw->zrb->M, hw->zrb->ikind, hw->zrb->ishape,
                                         hw->zrb->itw, 0, ns[win]);
            if (rc == VW2_OK)
                _vw2_persist(W, cfg);
            else
                fprintf(stderr, "vfft: lane verdict NOT banked at N=%d K=%d (rc=%d) -- the cell will re-race\n", N, K, rc);
            for (int i = 0; i < narm; i++)
                if (i != win) vfft_destroy((vfft_plan)arm[i]);
            return _real_finish(hw);
        }
    }
}

/*! Creates the plan of one 1D interleaved real transform: this is what vfft.c calls. An odd N
 *  goes to the engines of an odd length (the one-kernel transform, the real flat chain, the
 *  real Bluestein), and an even N to those of an even length (zr2c, the real pair, the real
 *  ZTURN-T, the real four-step, the one-kernel transform). Each builds the plan, or the
 *  request is refused with a warning that names it. A batch does not reach this function: a
 *  contiguous batch is a wrapper in vfft.c that runs K of these plans, and a lane-major
 *  batch is created in il/rank1/lm_batch_il.h; K > 1 here is refused. */
static vfft_plan _vfft_create_real_door(const vfft_cfg_t *cfg, struct vfft_wisdom_s *W, int N, size_t K)
{
    int refused = 0;
    struct vfft_plan_s *h;
    if (K > 1)
    {
        _vfft_warn("vfft_create: %s N=%d howmany=%zu: no native interleaved engine serves the real "
                   "lane-major geometry yet -- name batch=VFFT_BATCH_CONTIGUOUS",
                   _vfft_tname(cfg->transform), N, K);
        return NULL;
    }
    //! An odd N that has an engine: built, or refused with the warning of that create.
    if (_real_il_odd_admits(N, cfg->transform == VFFT_C2R))
    {
        h = _vfft_create_real_il(cfg, W, N, &refused);
        return h ? _real_finish(h) : NULL;
    }
    /* An odd N that no engine takes: no one-kernel transform (up to 64), no flat chain, and
     * the inner length of the real Bluestein, (3N-1)/2, is above VFFT_POLICY_INNER_MAX_N. */
    if (N & 1)
    {
        _vfft_warn("vfft_create: %s odd N=%d %s: no IL real engine serves this cell (no mono "
                   "kernel at N, no flat chain, and the real Bluestein's inner (3N-1)/2 = %ld "
                   "passes the %d inner ceiling); unsupported",
                   _vfft_tname(cfg->transform), N,
                   cfg->placement == VFFT_INPLACE ? "in place" : "out of place",
                   (3L * N - 1) / 2, VFFT_POLICY_INNER_MAX_N);
        return NULL;
    }
    //! An even N: built, or refused.
    h = _vfft_create_real_il(cfg, W, N, &refused);
    if (h)
        return _real_finish(h);
    if (!refused)
        _vfft_warn("vfft_create: %s N=%d out of place: no IL real engine built at this cell; unsupported",
                   _vfft_tname(cfg->transform), N);
    return NULL;
}

#endif // VFFT_IL_REAL_CREATE_IL_H
