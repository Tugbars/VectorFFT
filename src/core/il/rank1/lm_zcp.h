/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/*!
 * @file lm_zcp.h
 * @brief The create of a lane-major batch of 1D complex transforms, which chooses between its two
 *        engines: the column pass and ZCP.
 *
 * The column pass (il/rank1/lm_batch_il.h) has every length, every K and both orders. ZCP
 * (il/rank1/zcv.h) has the powers of two in natural order for K = 4, 8, 16, 32 and 64
 * (vfft_zcp_band_lanes).
 *
 * The row of the batch names the engine. With zcp= the batch runs on ZCP, cut as the row says; else
 * the column pass of the row runs. In double both placements share the row, as they do with the
 * column pass; in float each has its own (VFFT_POLICY_IL_ND_IP_ROWS).
 *
 * A batch without a row is measured. The column pass is planned as for every other batch. Then the
 * cuts of ZCP race in heats (il/planning/heats.h), and the fastest of them meet the column pass in one
 * last race, in the placement and at the thread count of the request. A row that is there keeps the
 * engine that it names: it was measured, and is not measured again.
 *
 * vfft.c includes it after il/rank1/lm_batch_il.h, whose create and column pass it calls, and before
 * il/il_create.h, which calls the create here.
 */
#ifndef VFFT_IL_LM_ZCP_H
#define VFFT_IL_LM_ZCP_H
#include "il/planning/heats.h"
#include "il/planning/zcp_shapes.h"

//! The memory that the plans of one heat may hold together.
#define VFFT_LMZ_HEAT_BYTES ((size_t)512 << 20)
#define VFFT_LMZ_FINAL 3 //!< the cuts that meet the column pass in the last race

//! The key of the row of a batch.
static void _lmz_key(vw2_ilcol_key_t *ck, int N, size_t K, int ord, int T, int ip)
{
    memset(ck, 0, sizeof *ck);
    ck->rank = 1;
    ck->n0 = N;
    ck->n1 = K;
    ck->ord = ord;
    ck->nthreads = T;
    ck->lm = 1;
    ck->ip = VFFT_POLICY_IL_ND_IP_ROWS && ip;
}
//! A cut as the fields of its row.
static void _lmz_to_row(vw2_ilcol_zcp_t *z, const vfft_zcv_cut_t *c)
{
    memset(z, 0, sizeof *z);
    z->nst = c->shape.nf;
    memcpy(z->R, c->shape.chain, sizeof z->R);
    z->tile = c->shape.tile;
    z->lanes = c->lanes;
    z->threads = c->threads;
    z->phases = c->phases;
}
//! And back.
static void _lmz_of_row(vfft_zcv_cut_t *c, const vw2_ilcol_zcp_t *z)
{
    memset(c, 0, sizeof *c);
    c->shape.nf = z->nst;
    memcpy(c->shape.chain, z->R, sizeof c->shape.chain);
    c->shape.tile = z->tile;
    c->lanes = z->lanes;
    c->threads = z->threads;
    c->phases = z->phases;
}

//! What the races of a batch share.
typedef struct
{
    struct vfft_plan_s *h;      //!< the batch, on its column pass
    const vfft_zcv_cut_t *cuts;
    vfft_real *z, *zo;          //!< the planes of the candidates; one plane in place
    _il2d_ip_reset_t reset;     //!< in place: lays the plane again before each sample
    int ip, heats;
} _lmz_race_t;
//! One candidate: a cut of ZCP, or with p NULL the column pass.
typedef struct
{
    const _lmz_race_t *r;
    vfft_zcv_plan_t *p;
} _lmz_arm_t;
//! Runs a candidate once, forward.
static void _lmz_arm_run(void *v)
{
    const _lmz_arm_t *a = (const _lmz_arm_t *)v;
    if (a->p)
        vfft_zcv_plan_execute(a->p, 0, a->r->z, a->r->zo);
    else
        _lm_cols(a->r->h, a->r->z, a->r->zo, 0);
}
/*! Times n candidates against each other: the rounds of the race of the column pass (_lm_race_nat),
 *  with one untimed run before each sample, because the plans of the others push the tables of a
 *  candidate out of the cache. Threaded candidates race without a pause, which would park the
 *  workers. */
static void _lmz_time(_lmz_race_t *r, _lmz_arm_t *a, int n, int rounds, double *ns)
{
    vfft_race_arm_t arms[VFFT_HEATS_MAX];
    vfft_race_proto_t proto;
    int i;
    for (i = 0; i < n; i++)
    {
        arms[i].name = a[i].p ? "zcp" : "column pass";
        arms[i].run = _lmz_arm_run;
        arms[i].ctx = &a[i];
    }
    memset(&proto, 0, sizeof proto);
    proto.rounds = rounds;
    proto.agg = VFFT_RACE_MIN;
    proto.alternate = 1;
    proto.warm = r->h->nthreads > 1 ? 2 : 1;
    proto.pace = r->h->nthreads <= 1;
    proto.warm_each = 1;
    if (r->ip)
    {
        proto.reset = _il2d_ip_reset;
        proto.reset_ctx = &r->reset;
        _il2d_ip_reset(&r->reset);
    }
    proto.reps = _il2d_race_reps(_lmz_arm_run, &a[0], r->ip ? (double)r->h->N : 0.0);
    vfft_race_run(&proto, arms, n, ns);
}
//! One heat of cuts (vfft_heat_fn). A cut whose plan does not build is out.
static void _lmz_heat(void *v, const int *idx, int n, double *ns)
{
    _lmz_race_t *r = (_lmz_race_t *)v;
    _lmz_arm_t a[VFFT_HEATS_MAX];
    double t[VFFT_HEATS_MAX];
    int map[VFFT_HEATS_MAX], na = 0, i;
    for (i = 0; i < n; i++)
    {
        ns[i] = 1e18;
        a[na].r = r;
        a[na].p = vfft_zcv_plan_create(r->h->N, r->h->K, &r->cuts[idx[i]]);
        if (a[na].p)
            map[na++] = i;
    }
    if (!na)
        return;
    _lmz_time(r, a, na, r->ip ? 9 : 7, t);
    r->heats++;
    for (i = 0; i < na; i++)
    {
        if (getenv("VFFT_IL2D_LOG"))
        {
            char text[96];
            fprintf(stderr, "[lmz]   heat %d: %-48s %.0f ns\n", r->heats, vfft_zcv_cut_text(&a[i].p->cut, text, sizeof text), t[i]);
        }
        ns[map[i]] = t[i];
        vfft_zcv_plan_destroy(a[i].p);
    }
}
/*!
 * @brief Measures ZCP against the column pass of a batch that was just planned, and gives the batch
 *        the faster engine.
 *
 * @param h    the batch, on its column pass
 * @param W    the wisdom bundle; the caller saves what is recorded in it
 * @param key  the key of its row, which the column pass made
 * @return 0; -1 when the planes of the race could not be allocated, with a warning
 */
static int _lmz_race(struct vfft_plan_s *h, struct vfft_wisdom_s *W, const vw2_ilcol_key_t *key)
{
    const int N = h->N, T = h->nthreads, ip = h->placement == VFFT_INPLACE;
    const size_t K = h->K, n = 2 * (size_t)N * K;
    vfft_zcv_cut_t *cuts = (vfft_zcv_cut_t *)vfft_plain_malloc(VFFT_ZCV_CUTS_MAX * sizeof *cuts);
    int idx[VFFT_ZCV_CUTS_MAX], top[VFFT_LMZ_FINAL], ncuts = 0, ntop, i, na = 1, best = 0, heats = 0, rc = -1;
    double ns[1 + VFFT_LMZ_FINAL];
    _lmz_arm_t a[1 + VFFT_LMZ_FINAL];
    vfft_real *seed = NULL;
    _lmz_race_t r;
    size_t each, q;
    memset(&r, 0, sizeof r);
    r.h = h;
    r.cuts = cuts;
    r.ip = ip;
    r.z = (vfft_real *)vfft_aligned_alloc(n * sizeof(vfft_real));
    r.zo = ip ? r.z : (vfft_real *)vfft_aligned_alloc(n * sizeof(vfft_real));
    if (ip)
        seed = (vfft_real *)vfft_aligned_alloc(n * sizeof(vfft_real));
    if (!cuts || !r.z || !r.zo || (ip && !seed))
    {
        _vfft_warn("vfft_create: lane-major interleaved batch %d x %zu: out of memory (measuring its engines needs "
                   "%.1f MB of planes)", N, K, 2.0 * (double)n * sizeof(vfft_real) / 1048576.0);
        goto out;
    }
    for (q = 0; q < n; q++)
        r.z[q] = 1.0 + 1e-6 * (double)(q & 1023);
    if (ip)
    {
        memcpy(seed, r.z, n * sizeof(vfft_real));
        r.reset.p = r.z;
        r.reset.seed = seed;
        r.reset.n = n;
    }
    else
        memset(r.zo, 0, n * sizeof(vfft_real)); //! its pages: the first candidate must not pay for them
    ncuts = vfft_zcv_cuts(N, K, T, vfft_cpu_l1d_bytes(), vfft_cpu_l2_bytes(), cuts, VFFT_ZCV_CUTS_MAX);
    if (ncuts > VFFT_ZCV_CUTS_MAX)
    {
        _vfft_warn("vfft_create: lane-major interleaved batch %d x %zu: %d cuts, room for %d; unsupported", N, K, ncuts,
                   VFFT_ZCV_CUTS_MAX);
        goto out;
    }
    for (i = 0; i < ncuts; i++)
        idx[i] = i;
    //! A plan: its twiddles, about 4 values for each point, and planes for at most all lanes.
    each = (size_t)N * VFFT_CX_BYTES * (4 + K);
    ntop = vfft_heats_run(_lmz_heat, &r, idx, ncuts, (int)(VFFT_LMZ_HEAT_BYTES / each > VFFT_HEATS_MAX ? VFFT_HEATS_MAX
                                                                                                    : VFFT_LMZ_HEAT_BYTES / each),
                          VFFT_LMZ_FINAL, 3, top, NULL, &heats);
    //! The last race: the column pass, and the best cuts.
    a[0].r = &r;
    a[0].p = NULL;
    for (i = 0; i < ntop; i++)
    {
        a[na].r = &r;
        a[na].p = vfft_zcv_plan_create(N, K, &cuts[top[i]]);
        na += a[na].p != NULL;
    }
    ns[0] = 0.0;
    if (na > 1)
        _lmz_time(&r, a, na, ip ? 15 : 13, ns);
    for (i = 1; i < na; i++)
        if (ns[i] < ns[best])
            best = i;
    if (getenv("VFFT_IL2D_LOG"))
    {
        char text[96];
        fprintf(stderr, "[lmz] %d x %zu T=%d %s: %d cuts, column pass %.0f ns", N, K, T, ip ? "ip" : "oop", ncuts, ns[0]);
        for (i = 1; i < na; i++)
            fprintf(stderr, "; %s %.0f ns", vfft_zcv_cut_text(&a[i].p->cut, text, sizeof text), ns[i]);
        fprintf(stderr, " -> %s\n", best ? "zcp" : "column pass");
    }
    for (i = 1; i < na; i++)
        if (i != best)
            vfft_zcv_plan_destroy(a[i].p);
    if (best)
    {
        vw2_ilcol_zcp_t row;
        _il2d_col_free(&h->il2d_col);
        h->lmz = a[best].p;
        _lmz_to_row(&row, &h->lmz->cut);
        if (W && !W->vw2_off_2d)
            (void)vw2_ilcol_zcp_bank(&W->vw2, key, &row, ns[best]);
    }
    else if (W && !W->vw2_off_2d)
        (void)vw2_ilcol_zcp_drop(&W->vw2, key);
    rc = 0;
out:
    vfft_aligned_free(r.z);
    if (!ip)
        vfft_aligned_free(r.zo);
    vfft_aligned_free(seed);
    free(cuts);
    return rc;
}

/*!
 * @brief Creates the plan of a lane-major batch of 1D complex transforms.
 *
 * @param cfg  the request
 * @param W    the wisdom bundle
 * @param N    the length
 * @param K    the transforms side by side
 * @return the plan; NULL with a warning when the request is refused
 */
static vfft_plan _vfft_create_lm1d_il(const vfft_cfg_t *cfg, struct vfft_wisdom_s *W, int N, size_t K)
{
    const int T = _vfft_plan_threads(cfg), ord = vfft_policy_ord_k1(cfg, N, cfg->placement == VFFT_INPLACE);
    struct vfft_plan_s *h;
    vfft_cfg_t part;
    vw2_ilcol_key_t ck;
    vw2_ilcol_zcp_t row;
    int again = 0; //! 1: the row named a cut that this plan cannot run
    if (cfg->transform != VFFT_C2C || ord != VW2_ORD_NAT || !vfft_zcp_band_lanes(N, K))
        return _vfft_create_lm_il(cfg, W, N, K);
    _lmz_key(&ck, N, K, ord, T, cfg->placement == VFFT_INPLACE);
    if (W && !W->vw2_off_2d && !cfg->recalibrate && vw2_ilcol_zcp_lookup(&W->vw2, &ck, &row))
    {
        vfft_zcv_cut_t cut;
        _lmz_of_row(&cut, &row);
        if (cut.threads <= T && vfft_zcv_cut_legal(N, K, &cut))
        {
            h = (struct vfft_plan_s *)vfft_plain_calloc(1, sizeof *h);
            if (h)
                h->lmz = vfft_zcv_plan_create(N, K, &cut);
            if (!h || !h->lmz)
            {
                free(h);
                _vfft_warn("vfft_create: lane-major interleaved C2C batch N=%d x K=%zu: out of memory", N, K);
                return NULL;
            }
            h->transform = VFFT_C2C;
            h->placement = cfg->placement;
            h->layout = (int)VFI_LAYOUT_IL;
            h->N = N;
            h->K = K;
            h->nthreads = T;
            h->lm = 1;
            return (vfft_plan)h;
        }
        //! A cut that this plan cannot run: ZCP is measured again, against the column pass of the row.
        if (vfft_replaying())
        {
            char kb[224], text[96];
            vw2_ilcol_key_text(&ck, kb, sizeof kb);
            vfft_replay_refuse("the lane-major batch of %s: the cut of the row (%s) is not one that ZCP runs", kb,
                               vfft_zcv_cut_text(&cut, text, sizeof text));
            return NULL;
        }
        again = vw2_ilcol_zcp_drop(&W->vw2, &ck);
        fprintf(stderr, "[wisdom2] lane-major batch %d x %zu T=%d: the cut of its row is not one that ZCP runs; "
                        "measured again\n", N, K, T);
    }
    /* The row is saved once, after both engines were measured. The row of the column pass alone reads
     * like a finished one, so a create that is stopped before the second race must not leave it in the
     * file: ZCP would never be measured for this batch. */
    part = *cfg;
    part.wisdom_write = 0;
    h = (struct vfft_plan_s *)_vfft_create_lm_il(&part, W, N, K);
    //! The chain race ran in this create: the batch had no row, so ZCP is measured too.
    if (h && (again || h->il2d_col.lmsw >= 0) && !vfft_replaying() && _lmz_race(h, W, &ck))
    {
        vfft_destroy((vfft_plan)h);
        h = NULL;
    }
    if (W && !W->vw2_off_2d)
    {
        if (!h)
            vw2_ilcol_chain_drop(&W->vw2, &ck); //! the next create measures both engines
        else if (vfft_child_store_raced(W))
            _vw2_persist(W, cfg);
    }
    return (vfft_plan)h;
}

#endif // VFFT_IL_LM_ZCP_H
