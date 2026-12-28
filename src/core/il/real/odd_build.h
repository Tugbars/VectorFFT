/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/*!
 * @file odd_build.h
 * @brief The engine of a 1D real transform of an odd N: set by hand, read from the row, or
 *        raced.
 *
 * One transform, interleaved, in both placements. Three engines exist for an odd N:
 * @verbatim
 *   zrm  the one-kernel real transform (il/real/zrm.h): one rn1 kernel, for N <= 64 at the
 *        radices of that kind
 *   zrf  the real flat chain (il/real/zrf.h): every N whose factors are radices of its
 *        first stage. The plan is given a chain, the switch of the kernel form msz and a
 *        budget of the tile width. The chain search (il/planning/chain_search.h) names
 *        the finalists. Each is checked and timed in bursts without tiles, with msz and
 *        without it; then the two fastest at every budget (on several threads: each
 *        budget serial and in both threaded forms, il/real/zrf_mt.h). The two fastest
 *        plans of all go to the race
 *   zrb  the real Bluestein (il/real/zrb.h): every odd N above the one-kernel transform
 *        that has no chain. The plan is given M and the inner plan: a few lengths from
 *        the bound up, and at each the inner plans that the prime engine would try. Every
 *        candidate is checked and timed in bursts, and the two fastest plans of all go
 *        to the race
 * @endverbatim
 * The race has no favourite: the fastest candidate that passed the check runs, and is
 * recorded on the real row (il/wisdom/wisdom2_real_il.h). A row that names an engine which
 * this file does not build counts as missing: the race runs, and overwrites it.
 *
 * The reference of the check is the independent forward DFT that the complex planner checks
 * against (_real_il_ref in il/real/zrp_build.h, which the even lengths use too): it needs no
 * plan and no store. A reference that fails its own check builds nothing: this file returns
 * NULL, and vfft_create refuses.
 *
 * _real_il_odd_admits tells vfft_create what can be built: an odd request, in place too, is
 * accepted exactly where an engine exists.
 *
 * Set by hand: VFFT_ZRM=1 takes the one-kernel transform, and VFFT_ZRM=0 keeps it out.
 * VFFT_ZRF=chain (as 9.9.5, then "/t" for msz off and "/w256" for the budget) takes the flat
 * chain, and VFFT_ZRF=0 keeps it out. VFFT_ZRB=M/kind:shape[/tW] (as 1152/ztt:4.4.8.9) takes
 * the Bluestein, and VFFT_ZRB=0 keeps it out. VFFT_ZRACE_VERBOSE=1 prints the race.
 *
 * vfft.c includes it after il/real/zrp_build.h (the builders of the plans of the engines,
 * the race, _zrpr_relerr), after il/rank1/k1_commit.h (the inner plans of the prime engine)
 * and il/planning/dp_planner_il.h (the chain search), and before vfft_create.
 */
#ifndef VFFT_IL_REAL_ODD_BUILD_H
#define VFFT_IL_REAL_ODD_BUILD_H

//! Tells whether an odd N of one transform has an engine, in either placement.
static int _real_il_odd_admits(int N, int c2r)
{
    return (N & 1) && N >= 3 &&
           ((N <= VFFT_ZRM_MAX_N && vfft_zrm_fn(N, c2r) != 0) || _zrf_has_chain(N) || _zrb_ok(N));
}

//! One candidate of the race: a plan and its buffers.
typedef struct { struct vfft_plan_s *h; const double *in; double *out; } _odd_arm_t;
//! Runs the candidate. In a role (il/real/real_role.h): the whole pass of the plan around it.
static void _odd_arm_run(void *v)
{
    _odd_arm_t *c = (_odd_arm_t *)v;
    if (_real_il_role_run(c->h))
        return;
    if (c->h->zrm)
        _exec_zrm(c->h, c->in, c->out);
    else if (c->h->zrf)
        _exec_zrf(c->h, c->in, c->out);
    else if (c->h->zrb)
        _exec_zrb(c->h, c->in, c->out);
}

/*! Tries one candidate of the real flat chain: it is built, checked against ref, and timed in
 *  bursts (the best of five). It then takes a place among the two fastest (out, bns), or is
 *  destroyed. Returns 1 when it was built, whatever became of it. s0 is the input of the
 *  candidate, which is b itself in place. */
static int _zrf_try(const vfft_cfg_t *cfg, int N, const int *R, int K, int nomsz, int tile, int mt,
                    const double *a, const double *ref, double *b, const double *s0, size_t xs, size_t nchk,
                    struct vfft_plan_s *out[2], double bns[2], int *any_msz, int need_tiled)
{
    struct vfft_plan_s *h = _zrf_build_plan(cfg, N, R, K, nomsz, tile);
    double t0, est, best = 1e300;
    int reps;
    if (!h)
        return 0;
    //! No level can use this budget: the plan has no tiles, and that plan was timed already.
    if (need_tiled && !vfft_zrf_tiled(h->zrf))
    {
        vfft_destroy((vfft_plan)h);
        return 1;
    }
    //! The threaded form refuses this plan.
    if (mt && !vfft_zrf_mt_bind(h->zrf, h->nthreads, mt))
    {
        vfft_destroy((vfft_plan)h);
        return 1;
    }
    if (any_msz)
        for (int j = 0; j < h->zrf->J; j++)
            for (int st = 1; st <= h->zrf->lv[j].ns; st++)
                *any_msz |= h->zrf->lv[j].fd->msz[st];
    memcpy(b, a, xs * sizeof(double));
    _exec_zrf(h, s0, b);
    {
        const double e = _zrpr_relerr(b, ref, nchk);
        if (e >= 1e-10)
        {
            char cs[48];
            vfft_zrf_chain_str(R, K, cs, sizeof cs);
            fprintf(stderr, "[zrf] N=%d chain %s%s/w%d%s FAILS the gate (rel %.2e vs the reference) -- dropped\n",
                    N, cs, nomsz ? "/t" : "", tile, mt ? "/m" : "", e);
            vfft_destroy((vfft_plan)h);
            return 1;
        }
    }
    _exec_zrf(h, s0, b); //! an untimed run; in a threaded form, its workers too
    t0 = vfft_now_ns();
    //! In a role, the run is the whole pass of the plan around the transform (il/real/real_role.h).
    if (!_real_il_role_run(h)) _exec_zrf(h, s0, b);
    est = vfft_now_ns() - t0;
    reps = (int)(1.0e5 / (est > 1.0 ? est : 1.0));
    if (reps < 2) reps = 2;
    if (reps > 1024) reps = 1024;
    for (int r = 0; r < 5; r++)
    {
        double t = vfft_now_ns();
        for (int i = 0; i < reps; i++)
            if (!_real_il_role_run(h)) _exec_zrf(h, s0, b);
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

/* The chain search (il/planning/chain_search.h) with the heat of the real flat chain: every
 * chain is built serial and without tiles, checked against the reference, and raced in one
 * race on the buffers of the create. The plans of one heat stay below 512 MB together. */
#if VFFT_CHAIN_MAX_K != VFFT_ILFD_MAX_K
#error "chain_search.h's VFFT_CHAIN_MAX_K must be the flat DIT's VFFT_ILFD_MAX_K"
#endif
//! What a heat needs: the request, the buffers and the reference.
typedef struct
{
    const vfft_cfg_t *cfg;
    int N;
    const double *a, *ref, *s0;
    double *b;
    size_t xs, nchk;
} _zrf_hctx_t;
//! One candidate of a heat: a plan and its buffers.
typedef struct { struct vfft_plan_s *h; const double *s0; double *b; } _zrf_arm_t;
//! Runs the candidate. In a role: the whole pass of the plan around it.
static void _zrf_arm_run(void *v)
{
    _zrf_arm_t *a = (_zrf_arm_t *)v;
    if (_real_il_role_run(a->h))
        return;
    _exec_zrf(a->h, a->s0, a->b);
}
//! Restores the input before every sample: a candidate in place runs on its own output.
static void _zrf_arm_reset(void *v)
{
    const _zrf_hctx_t *c = (const _zrf_hctx_t *)v;
    memcpy(c->b, c->a, c->xs * sizeof(double));
}
/*! The heat: builds the chains idx[0 .. n) of the list f, checks each against the reference,
 *  races those that pass, and gives the time of each in ns (1e18 for a chain that was not
 *  raced). With fix, a chain that cannot be built, or fails the check, is replaced by the
 *  next ordering of its set, up to 16 times. */
static void _zrf_heat(void *hv, vfft_chain_t *f, const int *idx, int n, int fix, double *ns)
{
    _zrf_hctx_t *c = (_zrf_hctx_t *)hv;
    static _zrf_arm_t arm[VFFT_CHAIN_HEAT]; //! static, not on the stack: creates run one at a time
    vfft_race_arm_t ra[VFFT_CHAIN_HEAT];
    double rns[VFFT_CHAIN_HEAT], t0, est;
    int map[VFFT_CHAIN_HEAT], na = 0, k, reps;
    const int ip = (c->s0 == c->b);
    for (k = 0; k < n; k++)
    {
        vfft_chain_t *ch = &f[idx[k]];
        int tries = 0;
        struct vfft_plan_s *h = NULL;
        ns[k] = 1e18;
        for (;;)
        {
            h = _zrf_build_plan(c->cfg, c->N, ch->R, ch->n, 0, 0);
            if (h)
            {
                double e;
                memcpy(c->b, c->a, c->xs * sizeof(double));
                _exec_zrf(h, c->s0, c->b);
                e = _zrpr_relerr(c->b, c->ref, c->nchk);
                if (e < 1e-10) break;
                {
                    char cs[64];
                    vfft_chain_str(ch, cs, sizeof cs);
                    fprintf(stderr, "[zrf] N=%d chain %s FAILS the gate (rel %.2e vs the reference) -- dropped\n",
                            c->N, cs, e);
                }
                vfft_destroy((vfft_plan)h);
                h = NULL;
            }
            if (!fix || ++tries >= 16 || !vfft_chain_next(ch)) break;
        }
        if (!h) continue;
        arm[na].h = h; arm[na].s0 = c->s0; arm[na].b = c->b;
        map[na] = k;
        ra[na].name = "zrf"; ra[na].run = _zrf_arm_run; ra[na].ctx = &arm[na];
        na++;
    }
    if (na == 0) return;
    _zrf_arm_reset(c);
    _zrf_arm_run(&arm[0]);
    _zrf_arm_reset(c);
    t0 = vfft_now_ns();
    _zrf_arm_run(&arm[0]);
    est = vfft_now_ns() - t0;
    reps = (int)(2.0e5 / (est > 1.0 ? est : 1.0));
    if (reps < 1) reps = 1;
    if (reps > (ip ? 32 : 1024)) reps = ip ? 32 : 1024; //! in place the values grow at every pass
    {
        //! Candidates on one thread: a pause before the race, an untimed run before each sample.
        const vfft_race_proto_t proto = { 3, reps, VFFT_RACE_MIN, 1, 1, _zrf_arm_reset, c, 1, 1 };
        vfft_race_run(&proto, ra, na, rns);
    }
    for (k = 0; k < na; k++)
    {
        ns[map[k]] = rns[k];
        vfft_destroy((vfft_plan)arm[k].h);
    }
}
/*! Tries the finalists of the chain search, each with the form msz and without it, without
 *  tiles; then the two fastest at each budget of the tile width and, on several threads, in
 *  the two threaded forms. The two fastest plans of all are kept in out, and the function
 *  returns their count. */
static int _zrf_chain_sweep(const vfft_cfg_t *cfg, int N, const double *a, const double *ref, double *b,
                            const double *s0, size_t xs, size_t nchk, struct vfft_plan_s *out[2])
{
    static const int budgets[] = { 64, 128, 256, 512, 1024, 2048 };
    _zrf_hctx_t hc;
    vfft_chain_engine_t e;
    vfft_chain_t fin[VFFT_CHAIN_FIN_MAX];
    vfft_chain_stats_t st;
    double bns[2] = { 1e300, 1e300 };
    int seedR[2][VFFT_ILFD_MAX_K], seedK[2] = { 0, 0 }, seedm[2] = { 0, 0 }, nf;
    out[0] = out[1] = NULL;
    hc.cfg = cfg; hc.N = N; hc.a = a; hc.ref = ref; hc.s0 = s0; hc.b = b; hc.xs = xs; hc.nchk = nchk;
    //! Zeroed whole: a field left unset (leadp: no fixed first stage) would be read as set.
    memset(&e, 0, sizeof e);
    e.pool = VFFT_ZRF_POOL;
    e.npool = VFFT_ZRF_NPOOL;
    e.lead2 = 0;
    e.heat = _zrf_heat;
    e.hctx = &hc;
    e.budget = (size_t)512 << 20;
    e.per_stage_point = 2u * 2u * sizeof(double);
    e.tag = "[zrf]";
    nf = vfft_chain_search(&e, N, fin, &st);
    if (getenv("VFFT_ZRACE_VERBOSE"))
    {
        fprintf(stderr, "[zrf] N=%d chain pick: %d radix set(s) (%d orders), %ld chain(s), heats of %d, %d heat(s) ->",
                N, st.nsets, st.nord, st.chains, st.cap, st.heats);
        for (int i = 0; i < nf; i++)
        {
            char cs[64];
            vfft_chain_str(&fin[i], cs, sizeof cs);
            fprintf(stderr, " %s", cs);
        }
        fprintf(stderr, "\n");
    }
    for (int c = 0; c < nf; c++)
    {
        int any = 0;
        if (!_zrf_try(cfg, N, fin[c].R, fin[c].n, 0, 0, 0, a, ref, b, s0, xs, nchk, out, bns, &any, 0))
            continue;
        if (any) //! a stage takes the form msz: the plan without it is another candidate
            _zrf_try(cfg, N, fin[c].R, fin[c].n, 1, 0, 0, a, ref, b, s0, xs, nchk, out, bns, NULL, 0);
    }
    for (int i = 0; i < 2; i++)
        if (out[i])
        {
            seedK[i] = out[i]->zrf->K; seedm[i] = out[i]->zrf->nomsz;
            memcpy(seedR[i], out[i]->zrf->R, sizeof(int) * (size_t)seedK[i]);
        }
    for (int i = 0; i < 2; i++)
        for (int t = 0; seedK[i] && t < (int)(sizeof budgets / sizeof budgets[0]); t++)
        {
            _zrf_try(cfg, N, seedR[i], seedK[i], seedm[i], budgets[t], 0, a, ref, b, s0, xs, nchk, out, bns, NULL, 1);
            //! The two threaded forms (il/real/zrf_mt.h).
            if (_vfft_plan_threads(cfg) > 1)
            {
                _zrf_try(cfg, N, seedR[i], seedK[i], seedm[i], budgets[t], 1, a, ref, b, s0, xs, nchk, out, bns, NULL, 1);
                _zrf_try(cfg, N, seedR[i], seedK[i], seedm[i], budgets[t], 2, a, ref, b, s0, xs, nchk, out, bns, NULL, 1);
            }
        }
    return (out[0] != NULL) + (out[1] != NULL);
}

/*! Builds the plan of the real Bluestein for a length M and the description of an inner plan
 *  (that of the prime engine, il/rank1/k1_commit.h). A description that cannot be built
 *  gives NULL, and never the plan that the rule would build. */
static struct vfft_plan_s *_zrb_build_plan(const vfft_cfg_t *cfg, int N, int M, _ilprime_inner_desc_t *d)
{
    char kind[8], shape[64];
    vfft_zrb_plan_t *zp;
    struct vfft_plan_s *h;
    d->failed = 0;
    zp = vfft_zrb_create(N, M, _ilprime_inner_from_desc, d);
    if (zp && d->failed) { vfft_zrb_destroy(zp); zp = NULL; }
    if (!zp)
        return NULL;
    _ilprime_desc_str(d, kind, sizeof kind, shape, sizeof shape);
    vfft_zrb_name_inner(zp, kind, shape, d->tw);
    h = (struct vfft_plan_s *)vfft_plain_calloc(1, sizeof *h);
    if (!h)
    {
        vfft_zrb_destroy(zp);
        return NULL;
    }
    h->transform = cfg->transform;
    h->placement = cfg->placement;
    h->layout = (int)VFI_LAYOUT_IL;
    h->N = N;
    h->K = 1;
    h->nthreads = _vfft_plan_threads(cfg);
    h->zrb = zp;
    return h;
}

/* The child of a four-step inner plan. An inner plan of the four-step kind has a 2D child plan
 * of its own, which a race measures (il/rank1/k1_commit.h). It is carried by the real row of N
 * that records the engine, under its fs_ tokens (il/rank1/k1_fourstep.h). The 1D create keeps
 * that row in its own store. The row pass of a 2D real plan keeps it in the store of the row
 * pass, at the request of one row (il/rank2/il2d_real_plan.h). Both read the child and write
 * it through the functions below, so a build that finds the row measures nothing. */

/*! Returns the real row at (N, c2r, ip, T) in st that carries the child of the four-step inner
 *  plan of the real Bluestein at M with the inner plan kind:shape: the row of that same
 *  engine. Returns NULL for an inner plan of another kind, or when the row records another
 *  engine, or none; the child is then measured. */
static const vw2_rec_t *_zrb_child_row(const vw2_store_t *st, int N, int c2r, int ip, int T, int M,
                                       const char *kind, const char *shape)
{
    char k[8], s[64];
    int m = 0, tw = 0;
    vw2_key_t rk;
    if (!st || strcmp(kind, "fs") ||
        !vw2_real_il_lookup_zrb(st, N, c2r, ip, T, &m, k, sizeof k, s, sizeof s, &tw, NULL) || m != M ||
        strcmp(k, kind) || strcmp(s, shape))
        return NULL;
    vw2_real_il_key(&rk, N, c2r, ip, T);
    return vw2_lookup(st, &rk);
}
/*! Builds the real Bluestein of N at M with the inner plan d, named kind:shape, for the placement
 *  and the thread count of cfg. A four-step inner plan reads its child from the real row in
 *  st (_zrb_child_row). On several threads it is built for T, as the race builds it. A child
 *  that is not on the row is measured in the private store of the plan, and d->grew is set. */
static struct vfft_plan_s *_zrb_build_on_row(const vfft_cfg_t *cfg, const vw2_store_t *st, int N, int M,
                                             const char *kind, const char *shape, _ilprime_inner_desc_t *d)
{
    const int Tk = _vfft_plan_threads(cfg);
    d->row = _zrb_child_row(st, N, cfg->transform == VFFT_C2R, cfg->placement == VFFT_INPLACE, Tk, M, kind, shape);
    if (d->kind == 4 && Tk > 1)
        d->T = Tk;
    return _zrb_build_plan(cfg, N, M, d);
}
/*! Tells whether the child of the four-step inner plan of the real Bluestein h was measured by
 *  its build, rather than read from a row: its private store holds rows recorded here. */
static int _zrb_child_raced(const struct vfft_plan_s *h)
{
    return h && h->zrb && h->zrb->inner.fs && h->zrb->inner.fs->own && vfft_child_store_raced(h->zrb->inner.fs->own);
}
/*! Puts the child of the four-step inner plan of the real Bluestein h on its real row at
 *  (N, c2r, ip, T) in st, in place of the fs_ tokens there. Returns VW2_OK, also where h has
 *  no such child, and an error when the row is missing. The row is rewritten: pointers into
 *  st are stale afterwards. */
static int _zrb_row_put_child(vw2_store_t *st, int N, int c2r, int ip, int T, const struct vfft_plan_s *h)
{
    const _ilprime_inner_t *in = &h->zrb->inner;
    vw2_key_t rk;
    const vw2_rec_t *rr;
    if (!in->fs || !in->fs->own)
        return VW2_OK;
    vw2_real_il_key(&rk, N, c2r, ip, T);
    rr = vw2_lookup(st, &rk);
    return rr ? _k1fs_row_put_child(st, rr, in->fs->own, in->fs->N1, in->fs->N2, 0, in->fs_t > 1 ? in->fs_t : 1) : VW2_EKEY;
}
/*! Records the real Bluestein h on its real row at (N, c2r, ip, T) in st, in place of whatever
 *  engine held it, with the child of a four-step inner plan. Returns the result of the row;
 *  a child that cannot go on the row is reported, and is measured again by the next build. */
static int _zrb_bank(vw2_store_t *st, int N, int c2r, int ip, int T, const struct vfft_plan_s *h, double ns)
{
    const int rc = vw2_real_il_bank_zrb(st, N, c2r, ip, T, h->zrb->M, h->zrb->ikind, h->zrb->ishape, h->zrb->itw,
                                        h->zrb->mt, ns);
    if (rc == VW2_OK && _zrb_row_put_child(st, N, c2r, ip, T, h) != VW2_OK)
        fprintf(stderr, "vfft: the real Bluestein's four-step child at N=%d NOT banked -- its inner's child will race again\n", N);
    return rc;
}

/*! Reads VFFT_ZRB. Returns 1 when it names "M/kind:shape[/tW]" (as 1152/ztt:4.4.8.9 or
 *  2048/2p:32.64), 0 when it keeps the engine out of the race, and -1 when it is not set. */
static int _zrb_env(int *M, _ilprime_inner_desc_t *d)
{
    const char *e = vfft_dev_switch("VFFT_ZRB");
    char kind[8], shape[64], *end;
    const char *s;
    size_t n;
    int tw = 0;
    *M = 0;
    if (!e || !e[0])
        return -1;
    if (e[0] == '0' && !e[1])
        return 0;
    *M = (int)strtol(e, &end, 10);
    if (end == e || *end != '/' || *M < 4)
        return 0;
    s = end + 1;
    n = strcspn(s, ":");
    if (!s[n] || n == 0 || n >= sizeof kind)
        return 0;
    memcpy(kind, s, n); kind[n] = 0;
    s += n + 1;
    n = strcspn(s, "/");
    if (n == 0 || n >= sizeof shape)
        return 0;
    memcpy(shape, s, n); shape[n] = 0;
    s += n;
    if (s[0] == '/' && s[1] == 't') { tw = atoi(s + 2); s += 2; while (*s >= '0' && *s <= '9') s++; }
    if (*s || tw < 0)
        return 0;
    return _ilprime_desc_parse(d, kind, shape, tw) ? 1 : 0;
}

/* The sweep of the real Bluestein. The lengths: the smallest power of two at or above the
 * bound; the three smallest lengths of the form 2^a q (q = 3, 5, 7, 9, 15) below it; and, up
 * to 4096, the two smallest lengths for which any inner plan can be built. At each length:
 * the inner plans that the prime engine would try (_ilprime_inner_cands). Every candidate is
 * built, checked against ref and timed in bursts (the best of three), and the two fastest
 * plans of all are kept. */
#define VFFT_ZRB_MAX_M 6 //!< the most lengths that _zrb_m_cands lists
//! Lists the candidate lengths M for N, and returns their count.
static int _zrb_m_cands(int N, int *out)
{
    static const int q[5] = { 3, 5, 7, 9, 15 };
    static _ilprime_inner_desc_t pool[_ILPR_MAX_CANDS]; //! static, not on the stack
    const int mn = vfft_zrb_min_m(N);
    int sm[64], nsm = 0, n = 0, p2 = 16, i, a, k;
    while (p2 < mn) p2 <<= 1;
    for (i = 0; i < 5; i++)
        for (a = 2; (1 << a) * q[i] < p2 && nsm < 64; a++)
            if ((1 << a) * q[i] >= mn) sm[nsm++] = (1 << a) * q[i];
    for (i = 1; i < nsm; i++) //! ascending
        for (k = i; k > 0 && sm[k] < sm[k - 1]; k--) { const int t = sm[k]; sm[k] = sm[k - 1]; sm[k - 1] = t; }
    for (i = 0, k = 0; i < nsm && k < 3; i++)
        if (_ilprime_inner_cands(sm[i], pool, _ILPR_MAX_CANDS) > 0) { out[n++] = sm[i]; k++; }
    //! Up to 4096: the two smallest lengths that can be built and are not listed yet.
    if (mn <= 4096)
    {
        int M;
        for (M = mn, k = 0; M < p2 && M <= 4096 && k < 2; M++)
        {
            int dup = 0;
            for (i = 0; i < n; i++) if (out[i] == M) dup = 1;
            if (dup) continue;
            if (_ilprime_inner_cands(M, pool, _ILPR_MAX_CANDS) > 0) { out[n++] = M; k++; }
        }
    }
    out[n++] = p2;
    return n;
}
/*! Tries one candidate of the real Bluestein, in the threaded form mt (0: serial): it is built,
 *  checked against ref, timed in bursts (the best of three), and kept when it is among the
 *  two fastest. Returns 1 when it was built. */
static int _zrb_try(const vfft_cfg_t *cfg, int N, int M, _ilprime_inner_desc_t *d, int mt,
                    const double *a, const double *ref, double *b, const double *s0, size_t xs, size_t nchk,
                    struct vfft_plan_s *out[2], double bns[2])
{
    struct vfft_plan_s *h = _zrb_build_plan(cfg, N, M, d);
    double t0, est, best = 1e300;
    int reps;
    if (!h)
        return 0;
    //! The threaded form refuses this plan: no inner ZTURN-T, or no tiles.
    if (mt && !vfft_zrb_mt_bind(h->zrb, h->nthreads, mt))
    {
        vfft_destroy((vfft_plan)h);
        return 1;
    }
    memcpy(b, a, xs * sizeof(double));
    _exec_zrb(h, s0, b);
    {
        const double e = _zrpr_relerr(b, ref, nchk);
        if (e >= 1e-10)
        {
            char cs[96];
            vfft_zrb_str(h->zrb, cs, sizeof cs);
            fprintf(stderr, "[zrb] N=%d %s FAILS the gate (rel %.2e vs the reference) -- dropped\n", N, cs, e);
            vfft_destroy((vfft_plan)h);
            return 1;
        }
    }
    _exec_zrb(h, s0, b);
    t0 = vfft_now_ns();
    //! In a role, the run is the whole pass of the plan around the transform (il/real/real_role.h).
    if (!_real_il_role_run(h)) _exec_zrb(h, s0, b);
    est = vfft_now_ns() - t0;
    reps = (int)(5.0e4 / (est > 1.0 ? est : 1.0));
    if (reps < 2) reps = 2;
    if (reps > 512) reps = 512;
    for (int r = 0; r < 3; r++)
    {
        double t = vfft_now_ns();
        for (int i = 0; i < reps; i++)
            if (!_real_il_role_run(h)) _exec_zrb(h, s0, b);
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
/*! Tries every candidate length with every inner plan, and on several threads each in the
 *  threaded forms that it has. Returns the count of the plans kept in out, which are the
 *  two fastest of all. */
static int _zrb_sweep(const vfft_cfg_t *cfg, int N, const struct vfft_wisdom_s *W, const double *a,
                      const double *ref, double *b, const double *s0, size_t xs, size_t nchk, struct vfft_plan_s *out[2])
{
    static _ilprime_inner_desc_t pool[_ILPR_MAX_CANDS]; //! static, not on the stack
    int Ms[VFFT_ZRB_MAX_M + 2];
    const int nm = _zrb_m_cands(N, Ms);
    double bns[2] = { 1e300, 1e300 };
    int built = 0;
    //! The store in which the children of the four-step inner plans race (il/rank1/k1_commit.h).
    struct vfft_wisdom_s *pS = NULL;
    vfft_cfg_t pcfg;
    out[0] = out[1] = NULL;
    for (int m = 0; m < nm; m++)
    {
        const int nc = _ilprime_inner_cands(Ms[m], pool, _ILPR_MAX_CANDS);
        int nb = 0;
        /* The splits of the four-step at this M: their children race on one private store, into
         * which the rows of the row plans are copied first. */
        if (vfft_k1fs_band(Ms[m]))
        {
            if (!pS && (pS = _k1fs_store_new()) != NULL)
            {
                pcfg = *cfg; pcfg.wisdom = (vfft_wisdom *)pS; pcfg.wisdom_write = 0; pcfg.recalibrate = 0;
            }
            if (pS) _k1_il_fs_warm(pS, W, &pcfg, Ms[m]);
            for (int c = 0; c < nc; c++)
                if (pool[c].kind == 4) pool[c].S = pS;
        }
        for (int c = 0; c < nc; c++)
        {
            const int T = _vfft_plan_threads(cfg);
            //! On several threads a four-step inner plan is built for T, with the rows of T.
            if (T > 1 && pool[c].kind == 4)
                pool[c].T = T;
            nb += _zrb_try(cfg, N, Ms[m], &pool[c], 0, a, ref, b, s0, xs, nchk, out, bns);
            /* On several threads, every candidate runs in each threaded form that it has: blocks
             * and tiles for an inner ZTURN-T (il/real/zrb_mt.h), and the cut passes for a
             * four-step inner plan that was built for T. Threading only the fastest serial
             * plans would miss the plan that gains most from its threads. */
            if (T > 1)
            {
                if (pool[c].kind == 3)
                {
                    _zrb_try(cfg, N, Ms[m], &pool[c], 1, a, ref, b, s0, xs, nchk, out, bns);
                    _zrb_try(cfg, N, Ms[m], &pool[c], 2, a, ref, b, s0, xs, nchk, out, bns);
                }
                else if (pool[c].kind == 4)
                    _zrb_try(cfg, N, Ms[m], &pool[c], 1, a, ref, b, s0, xs, nchk, out, bns);
            }
        }
        built += nb;
        if (getenv("VFFT_ZRACE_VERBOSE"))
            fprintf(stderr, "[zrb] N=%d M=%d: %d of %d inner(s) built; best so far %.0f ns\n", N, Ms[m], nb, nc, bns[0]);
    }
    (void)built;
    /* The child of a winner goes to the real row from a copy of its own, because the store of
     * the race is freed here. */
    for (int i = 0; i < 2; i++)
        if (out[i] && out[i]->zrb->inner.fs && !out[i]->zrb->inner.fs->own && pS)
            out[i]->zrb->inner.fs->own = _k1fs_store_dup(pS);
    _vfft_wisdom_free((vfft_wisdom *)pS);
    return (out[0] != NULL) + (out[1] != NULL);
}

/*! The race of an odd length (see the file header). Returns the plan of the winner, without
 *  its executor (the caller binds it), or NULL when no candidate passed the check. The
 *  winner is recorded, unless the store is off. */
static struct vfft_plan_s *_real_il_odd_race(const vfft_cfg_t *cfg, int N, struct vfft_wisdom_s *W)
{
    const int c2r = cfg->transform == VFFT_C2R, ip = cfg->placement == VFFT_INPLACE;
    const int Tk = _vfft_plan_threads(cfg); //! the thread count of the row
    const int mono_ok = N <= VFFT_ZRM_MAX_N && _zrm_env() != 0 && vfft_zrm_fn(N, c2r) != 0;
    int fR[VFFT_ILFD_MAX_K], fK = 0, fnomsz = 0, ftile = 0, fmt = 0;
    const int fenv = _zrf_env(fR, &fK, &fnomsz, &ftile, &fmt);
    _ilprime_inner_desc_t bd;
    int bM = 0;
    const int benv = _zrb_env(&bM, &bd);
    const int blue_ok = _zrb_ok(N) && benv != 0;
    const size_t xs = (size_t)N + 3;
    const size_t nchk = c2r ? (size_t)N : (size_t)N + 1; //! an odd N: (N+1)/2 bins, or N reals
    //! A replay races no engine: the row of the length did not build (_real_il_odd_build reads it).
    if (vfft_replay_refuse("the 1D real row %s n=%d pl=%s T=%d: no engine of the row builds (the race of the real "
                           "engines of an odd length, _real_il_odd_race)", c2r ? "c2r" : "r2c", N, ip ? "ip" : "oop",
                           Tk))
        return NULL;
    double *a = (double *)vfft_aligned_alloc(xs * sizeof(double));
    double *b = (double *)vfft_aligned_alloc(xs * sizeof(double));
    double *ref = (double *)vfft_aligned_alloc(xs * sizeof(double));
    const double *s0 = ip ? b : a;
    struct vfft_plan_s *arm[6], *hz[2] = { NULL, NULL };
    double ns[6], t0, est;
    int narm = 0, reps, win = 0;
    if (!a || !b || !ref)
    {
        vfft_aligned_free(a); vfft_aligned_free(b); vfft_aligned_free(ref);
        return NULL;
    }
    {
        unsigned sd = 0x9e3779b9u ^ (unsigned)N ^ (unsigned)(c2r << 8);
        for (size_t i = 0; i < xs; i++)
        {
            sd = sd * 1664525u + 1013904223u;
            a[i] = (double)(sd >> 8) / (double)(1u << 24) - 0.5;
        }
    }
    if (c2r)
        a[1] = 0.0; //! a half spectrum: bin 0 is real; an odd N has no bin N/2
    memset(ref, 0, xs * sizeof(double));
    memset(b, 0, xs * sizeof(double));
    if (_real_il_ref(c2r, N, a, ref) != 0)
    {
        _vfft_warn("vfft_create: %s odd N=%d: the gate's reference failed its self-check; no engine is raced",
                   _vfft_tname(cfg->transform), N);
        vfft_aligned_free(a); vfft_aligned_free(b); vfft_aligned_free(ref);
        return NULL;
    }
    if (mono_ok)
    {
        struct vfft_plan_s *hm = _zrm_build_plan(cfg, N);
        if (hm)
        {
            memcpy(b, a, xs * sizeof(double));
            _exec_zrm(hm, s0, b);
            const double e = _zrpr_relerr(b, ref, nchk);
            if (e >= 1e-10)
            {
                fprintf(stderr, "[zrm] N=%d %s %s the real mono FAILS the gate (rel %.2e vs the reference) -- dropped\n",
                        N, c2r ? "c2r" : "r2c", ip ? "ip" : "oop", e);
                vfft_destroy((vfft_plan)hm);
            }
            else
                arm[narm++] = hm;
        }
    }
    if (fenv != 0 && _zrf_chain_sweep(cfg, N, a, ref, b, s0, xs, nchk, hz) > 0)
    {
        arm[narm++] = hz[0];
        if (hz[1]) arm[narm++] = hz[1];
    }
    if (blue_ok)
    {
        struct vfft_plan_s *hb[2] = { NULL, NULL };
        if (_zrb_sweep(cfg, N, W, a, ref, b, s0, xs, nchk, hb) > 0)
        {
            arm[narm++] = hb[0];
            if (hb[1]) arm[narm++] = hb[1];
        }
    }
    if (narm == 0)
    {
        vfft_aligned_free(a); vfft_aligned_free(b); vfft_aligned_free(ref);
        return NULL;
    }
    _vfft_create_race_count++;
    {
        _odd_arm_t ca[6];
        vfft_race_arm_t arms[6];
        static const char *nm[2] = { "zrf", "zrf2" }, *nb[2] = { "zrb", "zrb2" };
        int nz = 0, nbl = 0;
        for (int i = 0; i < narm; i++)
        {
            ca[i].h = arm[i]; ca[i].in = s0; ca[i].out = b;
            arms[i].name = arm[i]->zrm ? "zrm" : arm[i]->zrb ? nb[nbl++ & 1] : nm[nz++ & 1];
            arms[i].run = _odd_arm_run; arms[i].ctx = &ca[i];
        }
        memcpy(b, a, xs * sizeof(double));
        t0 = vfft_now_ns();
        _odd_arm_run(&ca[0]);
        est = vfft_now_ns() - t0;
        reps = (int)(3.0e5 / (est > 1.0 ? est : 1.0));
        if (reps < 2) reps = 2;
        if (reps > 4096) reps = 4096;
        {
            //! A threaded plan: two untimed runs, no pause. One thread: one untimed run, a pause.
            const vfft_race_proto_t proto = { 9, reps, VFFT_RACE_MEDIAN, 1, Tk > 1 ? 2 : 1, NULL, NULL, Tk > 1 ? 0 : 1 };
            vfft_race_run(&proto, arms, narm, ns);
        }
    }
    for (int i = 1; i < narm; i++)
        if (ns[i] < ns[win]) win = i;
    if (getenv("VFFT_ZRACE_VERBOSE"))
    {
        fprintf(stderr, "[odd] N=%d %s %s race: reps=%d |", N, c2r ? "c2r" : "r2c", ip ? "ip" : "oop", reps);
        for (int i = 0; i < narm; i++)
        {
            char cs[96] = "", ws[16] = "";
            if (arm[i]->zrf)
            {
                vfft_zrf_chain_str(arm[i]->zrf->R, arm[i]->zrf->K, cs, sizeof cs);
                snprintf(ws, sizeof ws, "/w%d%s", arm[i]->zrf->tile, arm[i]->zrf->mt == 2 ? "/m2" : arm[i]->zrf->mt ? "/m1" : "");
            }
            else if (arm[i]->zrb)
            {
                vfft_zrb_str(arm[i]->zrb, cs, sizeof cs);
                if (arm[i]->zrb->mt) snprintf(ws, sizeof ws, "/m%d", arm[i]->zrb->mt);
            }
            fprintf(stderr, " %s%s%s%s=%.0f%s", arm[i]->zrm ? "zrm" : arm[i]->zrb ? "zrb:" : "zrf:", cs,
                    (arm[i]->zrf && arm[i]->zrf->nomsz) ? "/t" : "", ws, ns[i], i == win ? "*" : "");
        }
        fprintf(stderr, "\n");
    }
    vfft_aligned_free(a); vfft_aligned_free(b); vfft_aligned_free(ref);
    {
        struct vfft_plan_s *hw = arm[win];
        //! At several threads not after a failed allocation: a threaded candidate may have been missing.
        if (W && !W->vw2_off_oop && (Tk <= 1 || !vfft_alloc_failed()))
        {
            //! The real Bluestein goes on the row with the child of a four-step inner plan (fs_ tokens).
            const int rc = hw->zrf ? vw2_real_il_bank_zrf(&W->vw2, N, c2r, ip, Tk, hw->zrf->R, hw->zrf->K, hw->zrf->nomsz,
                                                          hw->zrf->tile, hw->zrf->mt, ns[win])
                         : hw->zrb ? _zrb_bank(&W->vw2, N, c2r, ip, Tk, hw, ns[win])
                                   : vw2_real_il_bank_zrm(&W->vw2, N, c2r, ip, Tk, ns[win]);
            if (rc == VW2_OK)
                _vw2_persist(W, cfg);
            else
                fprintf(stderr, "vfft: real engine verdict NOT banked at odd N=%d (rc=%d) -- the cell will re-race\n", N, rc);
        }
        for (int i = 0; i < narm; i++)
            if (i != win) vfft_destroy((vfft_plan)arm[i]);
        return hw;
    }
}

/*! Chooses the engine of an odd N: set by hand, the engine of the row, or the race. Returns
 *  the plan without its executor; NULL when nothing could be built. */
static struct vfft_plan_s *_real_il_odd_build(const vfft_cfg_t *cfg, int N, struct vfft_wisdom_s *W)
{
    const int c2r = cfg->transform == VFFT_C2R, ip = cfg->placement == VFFT_INPLACE;
    const int Tk = _vfft_plan_threads(cfg); //! the thread count of the row
    const int menv = _zrm_env();
    const int mono_ok = N <= VFFT_ZRM_MAX_N && menv != 0 && vfft_zrm_fn(N, c2r) != 0;
    int fR[VFFT_ILFD_MAX_K], fK = 0, fnomsz = 0, ftile = 0, fmt = 0;
    const int fenv = _zrf_env(fR, &fK, &fnomsz, &ftile, &fmt);
    _ilprime_inner_desc_t bd;
    int bM = 0;
    const int benv = _zrb_env(&bM, &bd);
    if (menv == 1 && mono_ok)
    {
        struct vfft_plan_s *hm = _zrm_build_plan(cfg, N);
        if (hm)
            return hm;
    }
    if (fenv == 1)
    {
        struct vfft_plan_s *hf = _zrf_build_plan(cfg, N, fR, fK, fnomsz, ftile);
        if (hf)
        {
            if (fmt) vfft_zrf_mt_bind(hf->zrf, hf->nthreads, fmt);
            return hf;
        }
    }
    if (benv == 1)
    {
        struct vfft_plan_s *hb = _zrb_build_plan(cfg, N, bM, &bd);
        if (hb)
            return hb;
    }
    if (W && !W->vw2_off_oop && !cfg->recalibrate)
    {
        int R1, R2, form;
        const char *eng = vw2_real_il_lookup(&W->vw2, N, c2r, ip, Tk, &R1, &R2, &form);
        if (eng && !strcmp(eng, "zrm") && mono_ok)
        {
            struct vfft_plan_s *hm = _zrm_build_plan(cfg, N);
            if (hm)
                return hm;
        }
        else if (eng && !strcmp(eng, "zrf") && fenv != 0)
        {
            int ch[VFFT_ILFD_MAX_K], ck = 0, cn = 0, ct = 0, cm = 0;
            if (vw2_real_il_lookup_zrf(&W->vw2, N, c2r, ip, Tk, ch, VFFT_ILFD_MAX_K, &ck, &cn, &ct, &cm))
            {
                struct vfft_plan_s *hf = _zrf_build_plan(cfg, N, ch, ck, cn, ct);
                if (hf)
                {
                    //! The threaded form of the row, at its thread count.
                    if (cm) vfft_zrf_mt_bind(hf->zrf, hf->nthreads, cm);
                    return hf;
                }
            }
        }
        else if (eng && !strcmp(eng, "zrb") && benv != 0)
        {
            char kind[8], shape[64];
            int M = 0, tw = 0, bmt = 0;
            if (vw2_real_il_lookup_zrb(&W->vw2, N, c2r, ip, Tk, &M, kind, sizeof kind, shape, sizeof shape, &tw, &bmt) &&
                _ilprime_desc_parse(&bd, kind, shape, tw))
            {
                //! The child of a four-step inner plan is read from the fs_ tokens of this row.
                struct vfft_plan_s *hb = _zrb_build_on_row(cfg, &W->vw2, N, M, kind, shape, &bd);
                if (hb)
                {
                    /* The child was not read from the row: it raced on the private store of the
                     * plan, and the row takes it now. */
                    if (bd.kind == 4 && bd.grew && hb->zrb->inner.fs && hb->zrb->inner.fs->own)
                    {
                        fprintf(stderr, "vfft: the real Bluestein's four-step inner at N=%d (M=%d, %dx%d) did not replay -- "
                                        "its child raced in the plan's private store\n", N, M, bd.R1, bd.R2);
                        if (_zrb_row_put_child(&W->vw2, N, c2r, ip, Tk, hb) == VW2_OK)
                            _vw2_persist(W, cfg);
                    }
                    //! The threaded form of the row, at its thread count.
                    if (bmt) vfft_zrb_mt_bind(hb->zrb, hb->nthreads, bmt);
                    return hb;
                }
            }
        }
        /* Any other row (an engine that this file does not build, or rows that can no longer be
         * built) goes to the race, which overwrites it. */
    }
    return _real_il_odd_race(cfg, N, W);
}

#endif // VFFT_IL_REAL_ODD_BUILD_H
