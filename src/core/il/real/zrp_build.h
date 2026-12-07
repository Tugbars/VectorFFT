/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/*!
 * @file zrp_build.h
 * @brief The engine of a 1D real transform of an even N: the plans of the engines, the
 *        reference of the check, and the race.
 *
 * One transform, interleaved, in both placements. The create of a 1D real transform
 * (il/real/real_create_il.h) comes here for an even N. Five engines exist:
 * @verbatim
 *   zr2c  x[N] read as z[N/2], a complex child plan of N/2, and the fold of a real
 *         transform (il/real/zr2c_build.h). The placement of its child, and the child in
 *         its role, are raced inside its build. Here it is a candidate as any other; on
 *         several threads its threaded forms are candidates too (zr2c+mt, zr2c+fs)
 *   zrp   the real pair (il/real/zrp.h): two passes, with no fold pass. The plan is given
 *         the pair R1 x R2 and its form. Every pair that can be built goes to the race,
 *         in both forms
 *   zttr  the real ZTURN-T (il/real/zttr.h): ZTURN-T at N/2 with the fold inside its
 *         stages; no fold pass, and no scratch out of place. The plan is given a chain, a
 *         tile width and the stack state of its kernels. The sweep checks every chain at
 *         every tile width, and times each in bursts; the four fastest, and the fastest
 *         at its other stack states, go to the race
 *   zfsr  the real four-step (il/real/zfsr.h): above the lengths of the real ZTURN-T, the
 *         complex four-step at N/2 with the fold inside the pass that orders its output.
 *         The plan is given the split. The sweep checks and times every split, and the
 *         fastest goes to the race
 *   zrm   the one-kernel real transform (il/real/zrm.h): the whole transform as one
 *         kernel, for N <= 64. The plan is given nothing
 * @endverbatim
 * The engine of a length is read from the real row (il/wisdom/wisdom2_real_il.h). When the
 * row is missing, every candidate that exists at N is built, checked against the
 * independent reference, and timed; the fastest runs, and is recorded. The race has no
 * favourite. A single candidate is still timed and recorded, and no candidate at all is a
 * refusal.
 *
 * The plans and the executes of the two engines of an odd N only (zrf, the real flat chain,
 * and zrb, the real Bluestein) are here as well. il/real/odd_build.h races them, with the
 * reference of this file.
 *
 * Set by hand: VFFT_ZRP=R1.R2[.f] takes a pair (f = 0 is form A, the default; 1 is form B).
 * VFFT_ZTTR=chain/tile[/stk[/mt]] (as 4.8.8.4/512/3) takes a real ZTURN-T, with mt for its
 * threaded form on a threaded plan. VFFT_ZRM=1 takes the one-kernel transform, and
 * VFFT_ZFSR=N1xN2 the real four-step. VFFT_ZRP=0, VFFT_ZRM=0 and VFFT_ZFSR=0 keep that
 * engine out of the race. What is set by hand comes before the row, and is never recorded;
 * a race with an engine kept out records nothing either. VFFT_ZRACE_VERBOSE=1 prints the
 * race.
 *
 * Include it after il/real/zr2c_build.h, and after _vw2_persist of vfft.c.
 */
#ifndef VFFT_TRANSFORMS_REAL_ZRP_BUILD_H
#define VFFT_TRANSFORMS_REAL_ZRP_BUILD_H

#include <stdlib.h>
#include <string.h>
#include <math.h>

#include "vfft_internal.h"
#include "zrp.h"
#include "zttr.h"
#include "zrm.h"
#include "zfsr.h"
#include "zrf.h"
#include "zrb.h"
#include "wisdom2_real_il.h"
#include "common/support/race.h"

/* The plans of the engines. A builder creates the engine and the plan that holds it; the
 * execute of the engine runs the plan from sre to dre. */

/*! Allocates the plan of one real transform of N, and fills what the plans of all the engines
 *  share: the transform and the placement of the request, the interleaved layout, one
 *  transform, and the thread count of the plan. The builder adds its engine. Returns NULL
 *  when memory runs out. */
static struct vfft_plan_s *_real_il_plan_new(const vfft_cfg_t *cfg, int N)
{
    struct vfft_plan_s *h = (struct vfft_plan_s *)calloc(1, sizeof *h);
    if (!h)
        return NULL;
    h->transform = cfg->transform;
    h->placement = cfg->placement;
    h->layout = (int)VFI_LAYOUT_IL;
    h->N = N;
    h->K = 1;
    h->nthreads = _vfft_plan_threads(cfg);
    return h;
}

//! Builds the plan of the real pair R1 x R2 in one form (0: form A, 1: form B).
static struct vfft_plan_s *_zrp_build_pair(const vfft_cfg_t *cfg, int N,
                                           int R1, int R2, int form)
{
    vfft_zrp_plan_t *zp = vfft_zrp_create(N, R1, R2, form, cfg->placement == VFFT_INPLACE);
    struct vfft_plan_s *h;
    if (!zp)
        return NULL;
    h = _real_il_plan_new(cfg, N);
    if (!h)
    {
        vfft_zrp_destroy(zp);
        return NULL;
    }
    h->zrp = zp;
    return h;
}

//! Runs the real pair.
static void _exec_zrp(struct vfft_plan_s *h, const double *sre, double *dre)
{
    if (h->transform == VFFT_R2C)
        vfft_zrp_execute_fwd(h->zrp, sre, dre);
    else
        vfft_zrp_execute_bwd(h->zrp, sre, dre);
}

/*! Builds the plan of the real ZTURN-T for a chain, a tile width (0: no tiles) and a stack
 *  state of its kernels (0 to 3; see _zttr_call_job in il/real/zttr.h). A plan in place
 *  also allocates the scratch plane. */
static struct vfft_plan_s *_zttr_build_plan(const vfft_cfg_t *cfg, int N,
                                            const int *chain, int nf, size_t tile, int stk)
{
    vfft_zttr_plan_t *zp = vfft_zttr_create(N, chain, nf, tile);
    struct vfft_plan_s *h;
    if (!zp)
        return NULL;
    zp->stk = stk & 3;
    if (cfg->placement == VFFT_INPLACE && !vfft_zttr_set_inplace(zp))
    {
        vfft_zttr_destroy(zp);
        return NULL;
    }
    h = _real_il_plan_new(cfg, N);
    if (!h)
    {
        vfft_zttr_destroy(zp);
        return NULL;
    }
    h->zttr = zp;
    return h;
}

/*! Runs the real ZTURN-T. The pointers decide, as in _exec_zr2c, and not the placement of the
 *  plan: a call on one array goes through the scratch (a plan in place has one), and a call
 *  on two arrays works in the destination. */
static void _exec_zttr(struct vfft_plan_s *h, const double *sre, double *dre)
{
    const int aliased = (sre == dre) && h->zttr->scratch;
    //! The threaded form of the race (il/real/zttr_mt.h); on 0 the serial run follows.
    if (h->zttr->mt > 0 && h->nthreads > 1)
    {
        _vfft_pool_arm(h->nthreads);
        if (vfft_zttr_execute_mt(h->zttr, sre, aliased ? h->zttr->scratch : dre, dre, h->transform != VFFT_R2C))
            return;
    }
    if (h->transform == VFFT_R2C)
    {
        if (aliased) vfft_zttr_execute_fwd_ip(h->zttr, dre);
        else vfft_zttr_execute_fwd(h->zttr, sre, dre);
    }
    else
    {
        if (aliased) vfft_zttr_execute_bwd_ip(h->zttr, dre);
        else vfft_zttr_execute_bwd(h->zttr, sre, dre);
    }
}

/*! Builds the plan of the one-kernel real transform: the plan holds the pointer to the
 *  kernel, and it owns nothing. */
static struct vfft_plan_s *_zrm_build_plan(const vfft_cfg_t *cfg, int N)
{
    vfft_oop11_fn fn = vfft_zrm_fn(N, cfg->transform == VFFT_C2R);
    struct vfft_plan_s *h;
    if (!fn)
        return NULL;
    h = _real_il_plan_new(cfg, N);
    if (!h)
        return NULL;
    h->zrm = fn;
    return h;
}

//! Runs the one-kernel real transform: one call, on one array or on two.
static void _exec_zrm(struct vfft_plan_s *h, const double *sre, double *dre)
{
    vfft_zrm_execute(h->zrm, sre, dre);
}

/*! Reads VFFT_ZRM. Returns 1 when it takes the one-kernel real transform, 0 when it keeps it
 *  out of the race, and -1 when it is not set. */
static int _zrm_env(void)
{
    const char *e = vfft_dev_switch("VFFT_ZRM");
    if (!e || !e[0])
        return -1;
    return e[0] == '0' ? 0 : 1;
}

/*! Builds the plan of the real flat chain for a chain R[0 .. K), the switch of the kernel form
 *  msz (nomsz = 1 turns it off) and a budget of the tile width. */
static struct vfft_plan_s *_zrf_build_plan(const vfft_cfg_t *cfg, int N, const int *R, int K, int nomsz, int tile)
{
    vfft_zrf_plan_t *zp = vfft_zrf_create(N, R, K, nomsz, tile);
    struct vfft_plan_s *h;
    if (!zp)
        return NULL;
    h = _real_il_plan_new(cfg, N);
    if (!h)
    {
        vfft_zrf_destroy(zp);
        return NULL;
    }
    h->zrf = zp;
    return h;
}

//! Runs the real flat chain. Both placements are one sequence: the planes belong to the plan.
static void _exec_zrf(struct vfft_plan_s *h, const double *sre, double *dre)
{
    //! The threaded form of the race (il/real/zrf_mt.h); on 0 the serial run follows.
    if (h->zrf->mt > 0 && h->nthreads > 1)
    {
        _vfft_pool_arm(h->nthreads);
        if (vfft_zrf_execute_mt(h->zrf, sre, dre, h->transform != VFFT_R2C))
            return;
    }
    if (h->transform == VFFT_R2C)
        vfft_zrf_execute_fwd(h->zrf, sre, dre);
    else
        vfft_zrf_execute_bwd(h->zrf, sre, dre);
}

/*! Runs the real Bluestein (il/real/zrb.h). Both placements are one sequence: the planes
 *  belong to the plan. The plan itself is built in il/real/odd_build.h, beside the
 *  descriptions of the inner plans. */
static void _exec_zrb(struct vfft_plan_s *h, const double *sre, double *dre)
{
    /* A lane-major batch of K: the transform of one row for each lane, with its edge passes at
     * the stride of the lanes. */
    if (h->K > 1)
    {
        if (h->transform == VFFT_R2C)
            vfft_zrb_execute_fwd_lanes(h->zrb, sre, dre, (int)h->K);
        else
            vfft_zrb_execute_bwd_lanes(h->zrb, sre, dre, (int)h->K);
        return;
    }
    //! The threaded form of the race (il/real/zrb_mt.h); on 0 the serial run follows.
    if (h->zrb->mt > 0 && h->nthreads > 1)
    {
        _vfft_pool_arm(h->nthreads);
        if (vfft_zrb_execute_mt(h->zrb, sre, dre, h->transform != VFFT_R2C))
            return;
    }
    if (h->transform == VFFT_R2C)
        vfft_zrb_execute_fwd(h->zrb, sre, dre);
    else
        vfft_zrb_execute_bwd(h->zrb, sre, dre);
}

//! Runs the real Bluestein over K lanes (il/real/zrb_lanes.h), on the plane of the plan.
static void _exec_zrbl(struct vfft_plan_s *h, const double *sre, double *dre)
{
    if (h->transform == VFFT_R2C)
        vfft_zrbl_execute_fwd(h->zrbl, sre, dre);
    else
        vfft_zrbl_execute_bwd(h->zrbl, sre, dre);
}

/*! Tells whether an odd N has a real Bluestein: N is above the lengths of the one-kernel
 *  transform, has no real flat chain, and its inner transform (M >= (3N - 1)/2, il/real/zrb.h)
 *  is within what the prime engine can build. Above that limit no inner plan exists, so the
 *  create refuses at once, and not after a search that cannot succeed. */
static int _zrb_ok(int N)
{
    //! The largest inner transform: the limit of the four-step.
    return (N & 1) && N > VFFT_ZRM_MAX_N && !_zrf_has_chain(N) &&
           (3L * N - 1) / 2 <= (long)VFFT_POLICY_INNER_MAX_N;
}

/*! Reads VFFT_ZRF. Returns 1 when it names a chain (as 9.9.5), which may be followed by "/t"
 *  (the form msz off), "/w256" (the budget of the tile width) and "/m1" or "/m2" (the
 *  threaded form at the thread count of the plan; "/m" is 1). Returns 0 when it keeps the
 *  engine out of the race, which a text that cannot be read does too. Returns -1 when
 *  the variable is not set. */
static int _zrf_env(int *R, int *K, int *nomsz, int *tile, int *mt)
{
    const char *e = vfft_dev_switch("VFFT_ZRF");
    int n = 0;
    *K = 0; *nomsz = 0; *tile = 0; *mt = 0;
    if (!e || !e[0])
        return -1;
    while (*e && n < VFFT_ILFD_MAX_K)
    {
        char *end;
        const long v = strtol(e, &end, 10);
        if (end == e || v < 3)
            return 0;
        R[n++] = (int)v;
        e = end;
        if (*e == '.') e++;
        else break;
    }
    if (n < 2)
        return 0;
    if (!strncmp(e, "/t", 2)) { *nomsz = 1; e += 2; }
    if (!strncmp(e, "/w", 2)) { *tile = atoi(e + 2); e += 2; while (*e >= '0' && *e <= '9') e++; }
    if (!strncmp(e, "/m", 2)) { e += 2; *mt = (*e == '2') ? 2 : 1; if (*e == '1' || *e == '2') e++; }
    if (*e || *tile < 0)
        return 0;
    *K = n;
    return 1;
}

/*! Builds the plan of the real four-step for a split n1 x n2. With c2d NULL, the child races
 *  into the private store of the plan. Else the child is built from the rows that are given:
 *  the 2D row from the fs_ tokens of the real row, which holds its row plan itself (rp_
 *  tokens), and, from an older row, the separate rows of the row plan (fs_row_ and
 *  fs_row_bwd_). When rows were given and the child raced all the same (its store gained a
 *  row), the plan is not that of the row, and NULL is returned. */
static struct vfft_plan_s *_zfsr_build_plan(const vfft_cfg_t *cfg, int N, int n1, int n2,
                                            const vw2_rec_t *c2d, const vw2_rec_t *crow,
                                            const vw2_rec_t *cbwd)
{
    struct vfft_wisdom_s *S = _k1fs_store_new();
    const int T = _vfft_plan_threads(cfg);
    vfft_zfsr_plan_t *zp;
    struct vfft_plan_s *h;
    int seeded = 0;
    if (!S)
        return NULL;
    //! The rows that were given are copied into the store, under the keys of the child.
    if (c2d)
    {
        vw2_key_t k2, kr, kb;
        if (!_k1fs_child_keys(n1, n2, 0, T, &k2, &kr, &kb) || _k1fs_seed(S, &k2, c2d) ||
            (crow && crow->ntok > 0 && _k1fs_seed(S, &kr, crow)) ||
            (cbwd && cbwd->ntok > 0 && _k1fs_seed(S, &kb, cbwd)))
        {
            _vfft_wisdom_free((vfft_wisdom *)S);
            return NULL;
        }
        vw2_disown(&S->vw2);                     //! copied, not raced here: not marked as new
        seeded = 1;
    }
    zp = vfft_zfsr_create(N, n1, n2, S, cfg, T); //! the plan takes S over, on a failure too
    if (!zp)
        return NULL;
    //! The child raced (its store gained a row): this is not the plan of the row.
    if (seeded && vfft_child_store_raced(zp->S))
    {
        vfft_zfsr_destroy(zp);
        return NULL;
    }
    h = _real_il_plan_new(cfg, N);
    if (!h)
    {
        vfft_zfsr_destroy(zp);
        return NULL;
    }
    h->zfsr = zp;
    return h;
}

//! Runs the real four-step. Both placements are one sequence: the plane belongs to the plan.
static void _exec_zfsr(struct vfft_plan_s *h, const double *sre, double *dre)
{
    /* The pool at the thread count of the plan: the threaded form of the child of the
     * four-step, and the sweeps of the fold, run on it. */
    if (h->nthreads > 1)
        _vfft_pool_arm(h->nthreads);
    if (h->transform == VFFT_R2C)
        vfft_zfsr_execute_fwd(h->zfsr, sre, dre);
    else
        vfft_zfsr_execute_bwd(h->zfsr, sre, dre);
}

/*! Reads VFFT_ZFSR. Returns 1 when it names a split, which is given in *n1 and *n2, 0 when
 *  it keeps the engine out of the race, and -1 when it is not set. */
static int _zfsr_env(int *n1, int *n2)
{
    const char *e = vfft_dev_switch("VFFT_ZFSR");
    int a = 0, b = 0;
    if (!e || !e[0])
        return -1;
    if (sscanf(e, "%dx%d", &a, &b) == 2 && a > 0 && b > 0)
    {
        *n1 = a; *n2 = b;
        return 1;
    }
    return 0;
}

#define VFFT_ZRP_MAX_ARMS 32 //!< the most pairs that _zrp_arms lists
/*! Lists the real pairs of N that can be built, as (R1, R2, form): R1 ascending, form A before
 *  form B. Returns their count. */
static int _zrp_arms(int N, int out[][3], int cap)
{
    int n = 0;
    for (int R1 = 4; R1 <= 64 && n < cap; R1 += 2)
    {
        if (N % R1)
            continue;
        int R2 = N / R1;
        if (R2 < 4 || R2 > 64 || (R2 & 1))
            continue;
        for (int form = 0; form < 2 && n < cap; form++)
        {
            if (!vfft_zrp_pair_ok(N, R1, R2, form))
                continue;
            out[n][0] = R1;
            out[n][1] = R2;
            out[n][2] = form;
            n++;
        }
    }
    return n;
}

//! One candidate of the race: a finished plan and its buffers.
typedef struct
{
    struct vfft_plan_s *h;
    const double *s0;
    double *b;
} _zrpr_arm_t;
/*! Runs the candidate through the execute of its engine. In a role (il/real/real_role.h):
 *  the whole pass of the plan around it. */
static void _zrpr_arm_run(void *v)
{
    _zrpr_arm_t *c = (_zrpr_arm_t *)v;
    if (_real_il_role_run(c->h))
        return;
    if (c->h->zfsr)
        _exec_zfsr(c->h, c->s0, c->b);
    else if (c->h->zrm)
        _exec_zrm(c->h, c->s0, c->b);
    else if (c->h->zttr)
        _exec_zttr(c->h, c->s0, c->b);
    else if (c->h->zrp)
        _exec_zrp(c->h, c->s0, c->b);
    else
        _exec_zr2c(c->h, c->s0, c->b);
}
/*! Runs a 1D real plan of any engine of this file. The plans that run a real transform inside
 *  (the row plan of a 2D real plan, the DCT and DST plans) call it. */
static void _real_il_exec_any(struct vfft_plan_s *h, const double *s0, double *b)
{
    if (h->zfsr) _exec_zfsr(h, s0, b);
    else if (h->zrm) _exec_zrm(h, s0, b);
    else if (h->zttr) _exec_zttr(h, s0, b);
    else if (h->zrp) _exec_zrp(h, s0, b);
    else if (h->zrf) _exec_zrf(h, s0, b); //! the engines of an odd length
    else if (h->zrb) _exec_zrb(h, s0, b);
    else _exec_zr2c(h, s0, b);
}

//! Defined below.
static double _zrpr_relerr(const double *a, const double *b, size_t n);

#define VFFT_ZTTR_MAX_ARMS 8 //!< the most plans that _zttr_sweep returns
/*!
 * @brief The sweep of the real ZTURN-T. The finished plans for the race are returned in hz,
 *        and the function returns their count.
 *
 * Every chain of N/2 (vfft_zttr_chains in il/real/zttr.h) is built at each tile width: none,
 * 512, 1024, 2048 and 3072. Each plan is checked against ref and timed in bursts (the best
 * of five); on a threaded plan also in its two threaded forms, of which the fastest is kept.
 * The four fastest go to the race. So does the fastest at its three other stack states: the
 * sweep runs at state 3, and the state decides where the spilled vectors of the kernels
 * fall on the cache lines, which is a part of the speed of a plan.
 */
static int _zttr_sweep(const vfft_cfg_t *cfg, int N, const double *a, const double *ref,
                       double *b, const double *s0, size_t xs, size_t nchk,
                       struct vfft_plan_s *hz[VFFT_ZTTR_MAX_ARMS])
{
    static const size_t tiles[5] = { 0, 512, 1024, 2048, 3072 };
    const int M = N / 2;
    int chains[VFFT_ZTTR_MAX_CHAINS][8], nfs[VFFT_ZTTR_MAX_CHAINS];
    const int nc = vfft_zttr_chains(M, chains, nfs, VFFT_ZTTR_MAX_CHAINS);
    typedef struct { int c, ti, mt; double ns; } cand_t;
    const int Tk = _vfft_plan_threads(cfg); //! a threaded plan tries the threaded forms too
    cand_t cand[VFFT_ZTTR_MAX_CHAINS * 5];
    int ncand = 0;
    for (int c = 0; c < nc; c++)
        for (int ti = 0; ti < 5; ti++)
        {
            const size_t tile = tiles[ti];
            const int R0 = chains[c][0], R1 = chains[c][1];
            if (tile && (tile >= (size_t)M || (size_t)M % tile || tile < (size_t)(R0 * R1))) continue;
            struct vfft_plan_s *h = _zttr_build_plan(cfg, N, chains[c], nfs[c], tile, 3);
            if (!h) continue;
            memcpy(b, a, xs * sizeof(double));
            _exec_zttr(h, s0, b);
            if (_zrpr_relerr(b, ref, nchk) >= 1e-10) { vfft_destroy((vfft_plan)h); continue; }
            //! One timed run sizes the bursts.
            double t0 = vfft_now_ns();
            memcpy(b, a, xs * sizeof(double));
            //! In a role: the whole pass of the plan around it (il/real/real_role.h).
            if (!_real_il_role_run(h)) _exec_zttr(h, s0, b);
            double est = vfft_now_ns() - t0;
            int reps = (int)(1.5e5 / (est > 1.0 ? est : 1.0));
            if (reps < 2) reps = 2;
            if (reps > 64) reps = 64;
            double best = 1e30;
            int bmt = 0;
            //! Serial; then, at the thread count of the plan, by blocks and by tiles.
            for (int arm = 0; arm <= (Tk > 1 ? 2 : 0); arm++)
            {
                if (arm)
                {
                    if (!vfft_zttr_mt_bind(h->zttr, Tk, arm)) continue;
                    memcpy(b, a, xs * sizeof(double));
                    _exec_zttr(h, s0, b); //! checked as the serial run was
                    if (_zrpr_relerr(b, ref, nchk) >= 1e-10) continue;
                    _exec_zttr(h, s0, b);
                }
                for (int r = 0; r < 5; r++)
                {
                    double t = vfft_now_ns();
                    for (int i = 0; i < reps; i++)
                        if (!_real_il_role_run(h)) _exec_zttr(h, s0, b);
                    t = (vfft_now_ns() - t) / reps;
                    if (t < best) { best = t; bmt = arm; }
                }
            }
            cand[ncand].c = c; cand[ncand].ti = ti; cand[ncand].ns = best; cand[ncand].mt = bmt;
            ncand++;
            vfft_destroy((vfft_plan)h);
        }
    if (ncand == 0)
        return 0;
    //! Sorted by time. The four fastest are built again, in the form that was the fastest.
    for (int i = 1; i < ncand; i++)
        for (int j = i; j > 0 && cand[j].ns < cand[j - 1].ns; j--) { cand_t t = cand[j]; cand[j] = cand[j - 1]; cand[j - 1] = t; }
    int n = 0;
    for (int i = 0; i < ncand && i < 4; i++)
    {
        struct vfft_plan_s *h = _zttr_build_plan(cfg, N, chains[cand[i].c], nfs[cand[i].c], tiles[cand[i].ti], 3);
        if (h && cand[i].mt) vfft_zttr_mt_bind(h->zttr, Tk, cand[i].mt);
        if (h) hz[n++] = h;
    }
    //! The fastest of all, at the stack states 0, 1 and 2.
    for (int st = 0; st < 3 && n < VFFT_ZTTR_MAX_ARMS; st++)
    {
        struct vfft_plan_s *h = _zttr_build_plan(cfg, N, chains[cand[0].c], nfs[cand[0].c], tiles[cand[0].ti], st);
        if (h && cand[0].mt) vfft_zttr_mt_bind(h->zttr, Tk, cand[0].mt);
        if (h) hz[n++] = h;
    }
    return n;
}

/*! The sweep of the real four-step: every split of N/2 is built, checked against ref and timed
 *  (the best of three runs). Returns the fastest, which is the one candidate of the race;
 *  the others are destroyed. */
static struct vfft_plan_s *_zfsr_sweep(const vfft_cfg_t *cfg, int N,
                                       const double *a, const double *ref, double *b,
                                       const double *s0, size_t xs, size_t nchk)
{
    int n1[8], n2[8];
    const int ns = vfft_k1fs_splits(N / 2, n1, n2, 8);
    struct vfft_plan_s *best = NULL;
    double bestns = 1e300;
    for (int i = 0; i < ns; i++)
    {
        struct vfft_plan_s *h = _zfsr_build_plan(cfg, N, n1[i], n2[i], NULL, NULL, NULL);
        double t = 1e300;
        if (!h) continue;
        memcpy(b, a, xs * sizeof(double));
        _exec_zfsr(h, s0, b);
        {
            const double e = _zrpr_relerr(b, ref, nchk);
            if (e >= 1e-10)
            {
                fprintf(stderr, "[zfsr] N=%d split %dx%d FAILS the gate (rel %.2e vs the reference) -- dropped\n",
                        N, n1[i], n2[i], e);
                vfft_destroy((vfft_plan)h);
                continue;
            }
        }
        for (int r = 0; r < 3; r++)
        {
            double t0 = vfft_now_ns();
            //! In a role: the whole pass of the plan around it (il/real/real_role.h).
            if (!_real_il_role_run(h)) _exec_zfsr(h, s0, b);
            t0 = vfft_now_ns() - t0;
            if (t0 < t) t = t0;
        }
        if (t < bestns)
        {
            if (best) vfft_destroy((vfft_plan)best);
            best = h;
            bestns = t;
        }
        else
            vfft_destroy((vfft_plan)h);
    }
    return best;
}

//! Returns max |a - b| / max |b| over n doubles: the error of a against the reference b.
static double _zrpr_relerr(const double *a, const double *b, size_t n)
{
    double e = 0.0, m = 0.0;
    for (size_t i = 0; i < n; i++)
    {
        double d = fabs(a[i] - b[i]);
        if (d > e) e = d;
        if (fabs(b[i]) > m) m = fabs(b[i]);
    }
    return m > 0.0 ? e / m : e;
}

/* The reference of the check. The creates of both parities use it (this file and
 * il/real/odd_build.h), and so does the create of a batch in il/real/real_create_il.h. It is
 * the independent forward DFT that the complex planner checks against
 * (il/planning/dp_planner_il.h):
 *
 *   a power of two                     the scalar radix-2 transform
 *   prime factors among the radices    the mixed-radix transform in long double
 *   a larger prime factor              a Bluestein convolution over the radix-2 transform,
 *                                      with its chirp in long double. The mixed-radix
 *                                      form costs the square of such a factor, which is
 *                                      far too long at a large prime
 *
 * It shares nothing with the candidates (no kernel, no plan, no table), and it reads no
 * store. It checks itself against VFFT_IL_DP_REF_PROBES bins that are summed directly. */

/*! The Bluestein form of the reference: in place, over N complex values. Returns 0 on success,
 *  and -1 when memory runs out. */
static int _real_il_ref_bluestein(double *z, long N)
{
    long M = 1, k;
    double *a, *b;
    while (M < 2 * N - 1) M <<= 1;
    a = (double *)vfft_aligned_alloc((size_t)M * 4u * sizeof(double));
    if (!a)
        return -1;
    b = a + 2 * M;
    memset(a, 0, (size_t)M * 4u * sizeof(double));
    //! w_k = exp(-i pi k^2 / N), with the angle reduced mod 2N exactly.
    for (k = 0; k < N; k++)
    {
        const long double ang = VFFT_PI_L * (long double)(((long long)k * k) % (2LL * N)) / (long double)N;
        const double wr = (double)cosl(ang), wi = -(double)sinl(ang);
        a[2 * k] = z[2 * k] * wr - z[2 * k + 1] * wi;
        a[2 * k + 1] = z[2 * k] * wi + z[2 * k + 1] * wr;
        b[2 * k] = wr; b[2 * k + 1] = -wi; //! conj(w_k)
        if (k)
        {
            b[2 * (M - k)] = wr; b[2 * (M - k) + 1] = -wi;
        }
    }
    _il_dp_ref_dft(a, M);
    _il_dp_ref_dft(b, M);
    //! The product, conjugated: the inverse transform is conj(forward(conj)).
    for (k = 0; k < M; k++)
    {
        const double xr = a[2 * k] * b[2 * k] - a[2 * k + 1] * b[2 * k + 1];
        const double xi = a[2 * k] * b[2 * k + 1] + a[2 * k + 1] * b[2 * k];
        a[2 * k] = xr; a[2 * k + 1] = -xi;
    }
    _il_dp_ref_dft(a, M);
    //! conv_k = conj(a_k) / M, and then X_k = w_k conv_k.
    for (k = 0; k < N; k++)
    {
        const long double ang = VFFT_PI_L * (long double)(((long long)k * k) % (2LL * N)) / (long double)N;
        const double wr = (double)cosl(ang), wi = -(double)sinl(ang);
        const double cr = a[2 * k] / (double)M, ci = -a[2 * k + 1] / (double)M;
        z[2 * k] = cr * wr - ci * wi;
        z[2 * k + 1] = cr * wi + ci * wr;
    }
    vfft_aligned_free(a);
    return 0;
}
/*! The reference DFT of N complex values, in place: the form for N, and then its own check.
 *  Returns 0 when it can be trusted; -1 refuses the length. */
static int _real_il_ref_dft(double *z, long N)
{
    double *z0 = (double *)vfft_aligned_alloc((size_t)N * 2u * sizeof(double));
    double scale = 0.0;
    if (!z0 || N < 2)
    {
        vfft_aligned_free(z0);
        return -1;
    }
    memcpy(z0, z, (size_t)N * 2u * sizeof(double));
    if ((N & (N - 1)) == 0)
        _il_dp_ref_dft(z, N);
    else if (vfft_policy_prime_cell((int)N))
    {
        if (_real_il_ref_bluestein(z, N) != 0)
        {
            vfft_aligned_free(z0);
            return -1;
        }
    }
    else
        _il_dp_ref_dft_mixed(z, N);
    for (long m = 0; m < N; m++)
    {
        const double g = fabs(z[2 * m]) + fabs(z[2 * m + 1]);
        if (g > scale) scale = g;
    }
    if (!(scale > 0.0))
    {
        vfft_aligned_free(z0);
        return -1; //! a NaN fails this test too
    }
    //! Its own check: a few bins, each summed directly from the input.
    for (int p = 0; p < VFFT_IL_DP_REF_PROBES; p++)
    {
        const long m = ((long)p * N) / VFFT_IL_DP_REF_PROBES + p;
        double sr = 0.0, si = 0.0, d;
        if (m >= N) break;
        for (long j = 0; j < N; j++)
        {
            const double ang = -2.0 * VFFT_PI * (double)(((long long)j * m) % N) / (double)N;
            const double cr = cos(ang), ci = sin(ang);
            sr += z0[2 * j] * cr - z0[2 * j + 1] * ci;
            si += z0[2 * j] * ci + z0[2 * j + 1] * cr;
        }
        d = fabs(z[2 * m] - sr) + fabs(z[2 * m + 1] - si);
        if (!(d / scale <= VFFT_IL_DP_REF_TOL))
        {
            vfft_aligned_free(z0);
            return -1; //! a NaN fails this test too
        }
    }
    vfft_aligned_free(z0);
    return 0;
}
/*! The reference of a real transform, from the independent DFT. R2C: the bins 0 .. N/2 of
 *  the N reals in a, as 2 (N/2 + 1) doubles. C2R: N times x, from the N/2 + 1 bins in a (at
 *  an even N the bin N/2 is real). The inverse without normalization is
 *  conj(forward(conj)) of the spectrum, extended by its Hermitian symmetry. Returns 0 when
 *  the reference can be trusted. */
static int _real_il_ref(int c2r, int N, const double *a, double *ref)
{
    const size_t n = (size_t)N, hp1 = n / 2 + 1;
    double *z = (double *)vfft_aligned_alloc(2 * n * sizeof(double));
    int rc;
    if (!z)
        return -1;
    if (!c2r)
    {
        _il2d_row_promote(a, z, n);
        rc = _real_il_ref_dft(z, (long)N);
        if (rc == 0)
            memcpy(ref, z, 2 * hp1 * sizeof(double));
    }
    else
    {
        _il2d_row_extend(a, z, n, hp1);
        for (size_t k = 0; k < n; k++) z[2 * k + 1] = -z[2 * k + 1];
        rc = _real_il_ref_dft(z, (long)N);
        if (rc == 0)
            for (size_t k = 0; k < n; k++) ref[k] = z[2 * k]; //! Re(conj(z)) = Re(z)
    }
    vfft_aligned_free(z);
    return rc;
}

/*! Tells whether the real pairs are raced at N. They follow the map of the complex engines
 *  at N/2 (il/planning/policy_il.h): at a power of two from 2048 up the pairs lose to the
 *  other engines everywhere, so a real pair whose N/2 is such a length is not raced. */
static int _real_il_pair_band(int N)
{
    const int M = N / 2;
    return !((M & (M - 1)) == 0 && M >= 2048);
}

/*!
 * @brief Races the engines of an even N, and returns the plan of the winner.
 *
 * The candidates, each where it exists (the map of the complex engines at N/2; every engine
 * tells itself whether it can be built at N):
 * @verbatim
 *   zr2c     every even N. The placement of its child, and the child in its role, are
 *            raced inside its build (il/real/zr2c_build.h)
 *   zr2c+mt  T > 1: the fold on the threads, and the child in the threaded form of its
 *            own engine
 *   zr2c+fs  T > 1, where N/2 splits with a prime side at T only: the child is the
 *            four-step that is built for T
 *   zrm      N <= 64 with a kernel
 *   zrp      every pair that can be built, in both forms, where the pairs are raced
 *   zttr     the plans of its sweep (N >= 64 with a chain of the real ZTURN-T)
 *   zfsr     the fastest split of the real four-step, where that engine exists
 * @endverbatim
 * Every candidate is checked against the independent reference before it is timed. Then all
 * race as equals: nine rounds in alternating order, and the median. The fastest runs. A
 * single candidate is still timed and recorded: it is the row of the length.
 *
 * @param cfg      the real request
 * @param N        the length, even
 * @param W        the store
 * @param bank     0 races without recording: the store is off, or an engine is kept out
 * @param out_zrp  1 keeps the pairs out (VFFT_ZRP=0)
 * @param out_zrm  1 keeps the one-kernel transform out (VFFT_ZRM=0). The switch of the
 *                 four-step (VFFT_ZFSR=0) is read here
 * @param oom      set to 1, with NULL returned, when the race of the child of zr2c ran out
 *                 of memory: the warning was given, no other engine is raced, and the
 *                 create refuses
 * @return the plan of the winner, without its executor (the caller binds it); NULL when no
 *         candidate could be built, and then the caller warns and refuses
 */
static struct vfft_plan_s *_real_il_race(const vfft_cfg_t *cfg, int N, struct vfft_wisdom_s *W,
                                         int bank, int out_zrp, int out_zrm, int *oom)
{
    const int c2r = cfg->transform == VFFT_C2R, ip = cfg->placement == VFFT_INPLACE;
    const int Tk = _vfft_plan_threads(cfg);   //! the thread count of the row
    //! zr2c, zr2c+mt, zr2c+fs, zrm, zfsr, and the lists of the pairs and of the real ZTURN-T.
    enum { NARMS = 5 + VFFT_ZRP_MAX_ARMS + VFFT_ZTTR_MAX_ARMS };
    const size_t xs = (size_t)N + 2;          //! the doubles of the half spectrum of an even N
    const size_t nchk = c2r ? (size_t)N : xs; //! what the check compares
    struct vfft_plan_s *hall[NARMS];
    char names[NARMS][40];
    int nall = 0;
    double *a = (double *)vfft_aligned_alloc(xs * sizeof(double));
    double *b = (double *)vfft_aligned_alloc(xs * sizeof(double));
    double *ref = (double *)vfft_aligned_alloc(xs * sizeof(double));
    const double *s0 = ip ? b : a; //! in place, a candidate runs on b
    *oom = 0;
    //! A replay races no engine: the row of the length did not build (_real_il_build reads it).
    if (vfft_replay_refuse("the 1D real row %s n=%d pl=%s T=%d: no engine of the row builds (the race of the real "
                           "engines, _real_il_race)", c2r ? "c2r" : "r2c", N, ip ? "ip" : "oop", Tk))
    {
        vfft_aligned_free(a); vfft_aligned_free(b); vfft_aligned_free(ref);
        return NULL;
    }
    if (!a || !b || !ref)
    {
        vfft_aligned_free(a); vfft_aligned_free(b); vfft_aligned_free(ref);
        return NULL;
    }
    //! The input: the same pseudo-random values at every create of this request.
    {
        unsigned sd = 0x9e3779b9u ^ (unsigned)N ^ (unsigned)(c2r << 8) ^ (unsigned)(ip << 9);
        for (size_t i = 0; i < xs; i++)
        {
            sd = sd * 1664525u + 1013904223u;
            a[i] = (double)(sd >> 8) / (double)(1u << 24) - 0.5;
        }
    }
    if (c2r)
        a[1] = a[2 * (N / 2) + 1] = 0.0; //! a half spectrum: the bins 0 and N/2 are real
    memset(ref, 0, xs * sizeof(double));
    if (_real_il_ref(c2r, N, a, ref) != 0)
    {
        _vfft_warn("vfft_create: %s N=%d: the gate's reference failed its self-check; no engine is raced",
                   _vfft_tname(cfg->transform), N);
        vfft_aligned_free(a); vfft_aligned_free(b); vfft_aligned_free(ref);
        return NULL;
    }
    //! The check: a candidate that fails is reported, destroyed, and set to NULL.
#define ZRPR_GATE(h, what)                                                                          \
    do {                                                                                            \
        memcpy(b, a, xs * sizeof(double));                                                          \
        _real_il_exec_any((h), s0, b);                                                              \
        const double e_ = _zrpr_relerr(b, ref, nchk);                                               \
        if (e_ >= 1e-10)                                                                            \
        {                                                                                           \
            fprintf(stderr, "[real] N=%d %s %s %s FAILS the gate (rel %.2e vs the reference) -- dropped\n", \
                    N, c2r ? "c2r" : "r2c", ip ? "ip" : "oop", (what), e_);                         \
            vfft_destroy((vfft_plan)(h));                                                           \
            (h) = NULL;                                                                             \
        }                                                                                           \
    } while (0)
    /* zr2c, and at T > 1 its threaded candidate zr2c+mt: the fold on the threads, and the
     * child in the threaded form of its own engine, raced at T. For a child by the prime
     * engine that is its convolution (il/rank1/il_prime_mt.h); for every other child, its
     * complex engine (_zr2c_kid_mt_race: ZTURN-T, the flat chain, the splits of the four-step
     * at T). The child stays serial where its race says so. This is one candidate, and not
     * one for the fold and one for the child: a threaded fold beside a serial child that
     * has a threaded form is slower, and so is a threaded child beside a serial fold. Where
     * the race keeps the child serial, the candidate is the threaded fold alone. */
    {
        struct vfft_plan_s *hz = _zr2c_build(cfg, N, W, oom);
        struct vfft_plan_s *hzm = NULL;
        int zroute;
        //! Out of memory: refused with the warning of the race; no other engine is raced.
        if (*oom)
        {
            vfft_aligned_free(a); vfft_aligned_free(b); vfft_aligned_free(ref);
            return NULL;
        }
        zroute = hz ? hz->zr2c_route : -1; //! of the winner on one thread; read before its check
        if (hz && Tk > 1 && N >= 64)
        {
            hzm = _zr2c_build_route(cfg, N, hz->zr2c_route, &hz->zr2c_kid->c, &hz->zr2c_kid->pr,
                                    _zr2c_fs_dup(hz->zr2c_kid));
            if (hzm)
            {
                hzm->zr2c_fold_mt = 1;
                /* A child by the prime engine (N = 2p: no chain of the real ZTURN-T holds
                 * N/2). Its threaded form is raced at T on its own convolution
                 * (il/rank1/il_prime_mt.h), and it stays serial when that form does not win. */
                if (hzm->zr2c_kid->ilp)
                {
                    _vfft_pool_arm(Tk);
                    vfft_ilprime_mt_race(hzm->zr2c_kid->ilp, Tk, NULL);
                }
                else
                    (void)_zr2c_kid_mt_race(hzm, cfg, Tk, W);
                ZRPR_GATE(hzm, "zr2c+mt");
            }
        }
        if (hz)
            ZRPR_GATE(hz, "zr2c");
        if (hz)
        {
            snprintf(names[nall], sizeof names[nall], "zr2c");
            hall[nall++] = hz;
        }
        if (hzm)
        {
            snprintf(names[nall], sizeof names[nall], "zr2c+mt");
            hall[nall++] = hzm;
        }
        /* The prime sides at T. Where N/2 splits with a prime side at T only
         * (vfft_k1fs_prime_t_only in il/rank1/k1_fourstep_band.h): the child that the
         * four-step builds for T, in the placement of the winner on one thread, with the fold
         * on the threads. The race of the child runs on one thread, where the four-step is not
         * offered, so zr2c and zr2c+mt hold a child of the whole length there, threaded in its
         * own form; this candidate races below, in its role, against zr2c+mt. The complex
         * create (_k1_il_t_race in il/rank1/k1_commit.h) does the same: it races the
         * four-step at T against the plan of the whole length. Above VFFT_K1FS_MIN_N the race
         * on one thread includes the four-step, and zr2c+mt races its splits at T. */
        if (zroute >= 0 && Tk > 1 && N >= 64 && vfft_k1fs_prime_t_only(N / 2, Tk))
        {
            struct vfft_plan_s *hzf = _zr2c_build_fs_t(cfg, N, zroute, Tk, W);
            if (hzf)
            {
                hzf->zr2c_fold_mt = 1;
                ZRPR_GATE(hzf, "zr2c+fs");
            }
            if (hzf)
            {
                snprintf(names[nall], sizeof names[nall], "zr2c+fs");
                hall[nall++] = hzf;
            }
        }
    }
    //! The one-kernel real transform.
    if (N <= VFFT_ZRM_MAX_N && !out_zrm)
    {
        struct vfft_plan_s *hm = _zrm_build_plan(cfg, N);
        if (hm)
            ZRPR_GATE(hm, "zrm");
        if (hm)
        {
            snprintf(names[nall], sizeof names[nall], "zrm");
            hall[nall++] = hm;
        }
    }
    //! The real pairs, where they are raced.
    if (!out_zrp && _real_il_pair_band(N))
    {
        int arms_in[VFFT_ZRP_MAX_ARMS][3];
        const int np = _zrp_arms(N, arms_in, VFFT_ZRP_MAX_ARMS);
        for (int i = 0; i < np && nall < NARMS; i++)
        {
            char what[24];
            struct vfft_plan_s *h = _zrp_build_pair(cfg, N, arms_in[i][0], arms_in[i][1], arms_in[i][2]);
            snprintf(what, sizeof what, "zrp%d.%d%c", arms_in[i][0], arms_in[i][1], arms_in[i][2] ? 'B' : 'A');
            if (h)
                ZRPR_GATE(h, what);
            if (h)
            {
                snprintf(names[nall], sizeof names[nall], "%s", what);
                hall[nall++] = h;
            }
        }
    }
    //! The real ZTURN-T: the plans of its sweep, which has checked them.
    if (N >= 64)
    {
        struct vfft_plan_s *ht[VFFT_ZTTR_MAX_ARMS];
        const int nt = _zttr_sweep(cfg, N, a, ref, b, s0, xs, nchk, ht);
        for (int i = 0; i < nt; i++)
        {
            char cs[32];
            if (nall >= NARMS) { vfft_destroy((vfft_plan)ht[i]); continue; }
            vfft_ztt_chain_str(ht[i]->zttr->zt, cs, sizeof cs);
            snprintf(names[nall], sizeof names[nall], "zttr%s/%zu/s%d/m%d", cs, ht[i]->zttr->zt->tile, ht[i]->zttr->stk, ht[i]->zttr->mt);
            hall[nall++] = ht[i];
        }
    }
    //! The real four-step, where it exists: its fastest split. VFFT_ZFSR=0 keeps it out.
    {
        int e1, e2;
        if (vfft_zfsr_band(N) && _zfsr_env(&e1, &e2) != 0 && nall < NARMS)
        {
            struct vfft_plan_s *hf = _zfsr_sweep(cfg, N, a, ref, b, s0, xs, nchk);
            if (hf)
            {
                snprintf(names[nall], sizeof names[nall], "zfsr%dx%d", hf->zfsr->N1, hf->zfsr->N2);
                hall[nall++] = hf;
            }
        }
    }
#undef ZRPR_GATE
    if (nall == 0)
    {
        vfft_aligned_free(a); vfft_aligned_free(b); vfft_aligned_free(ref);
        return NULL;
    }
    _vfft_create_race_count++; //! counted: this create measures
    double ns[NARMS];
    int best = 0;
    {
        _zrpr_arm_t ctx[NARMS];
        vfft_race_arm_t arms[NARMS];
        double t0, est;
        int reps;
        for (int i = 0; i < nall; i++)
        {
            ctx[i].h = hall[i]; ctx[i].s0 = s0; ctx[i].b = b;
            arms[i].name = names[i]; arms[i].run = _zrpr_arm_run; arms[i].ctx = &ctx[i];
        }
        memcpy(b, a, xs * sizeof(double));
        t0 = vfft_now_ns();
        _zrpr_arm_run(&ctx[0]);
        est = vfft_now_ns() - t0;
        //! One timed run sizes the repeats: a sample is about 0.3 ms at every length.
        reps = (int)(3.0e5 / (est > 1.0 ? est : 1.0));
        if (reps < 2) reps = 2;
        if (reps > 4096) reps = 4096;
        {
            /* Nine rounds in alternating order; the median. A candidate in place runs on b,
             * which the race never restores: the values drift, and the work stays the same.
             * On a threaded plan the candidates take two untimed runs, and then run without
             * a pause: a pause lets the workers of the pool sleep, and the next round would
             * pay for waking them. */
            const vfft_race_proto_t proto = { 9, reps, VFFT_RACE_MEDIAN, 1, Tk > 1 ? 2 : 1, NULL, NULL, Tk > 1 ? 0 : 1 };
            vfft_race_run(&proto, arms, nall, ns);
        }
    }
    for (int i = 1; i < nall; i++)
        if (ns[i] < ns[best]) best = i;
    if (getenv("VFFT_ZRACE_VERBOSE"))
    {
        fprintf(stderr, "[real] N=%d %s %s engine race%s: |", N, c2r ? "c2r" : "r2c", ip ? "ip" : "oop",
                bank ? "" : " (not banked)");
        for (int i = 0; i < nall; i++) fprintf(stderr, " %s=%.0f%s", names[i], ns[i], i == best ? "*" : "");
        fprintf(stderr, "\n");
    }
    vfft_aligned_free(a); vfft_aligned_free(b); vfft_aligned_free(ref);
    //! The winner goes on the real row, with what the plan of its engine was given.
    if (bank && W && !W->vw2_off_oop)
    {
        struct vfft_plan_s *hw = hall[best];
        int rc;
        if (hw->zr2c_kid)
            rc = _zr2c_bank(W, cfg, N, hw, ns[best]);
        else if (hw->zfsr)
        {
            //! The split, and the rows of the child from the private store of the plan.
            const vw2_rec_t *c2d, *crow, *cbwd;
            _k1fs_child_rows(hw->zfsr->S, hw->zfsr->N1, hw->zfsr->N2, 0, Tk, &c2d, &crow, &cbwd);
            rc = vw2_real_il_bank_zfsr(&W->vw2, N, c2r, ip, Tk, hw->zfsr->N1, hw->zfsr->N2, c2d, crow, cbwd,
                                       ns[best]);
        }
        else if (hw->zrm)
            rc = vw2_real_il_bank_zrm(&W->vw2, N, c2r, ip, Tk, ns[best]);
        else if (hw->zttr)
            rc = vw2_real_il_bank_zttr(&W->vw2, N, c2r, ip, Tk, hw->zttr->zt->chain, hw->zttr->zt->nf,
                                       hw->zttr->zt->tile, hw->zttr->stk, hw->zttr->mt, ns[best]);
        else
            rc = vw2_real_il_bank_zrp(&W->vw2, N, c2r, ip, Tk, hw->zrp->R1, hw->zrp->R2,
                                      hw->zrp->form, ns[best]);
        if (rc == VW2_OK)
            _vw2_persist(W, cfg);
        else
            fprintf(stderr, "vfft: real engine verdict NOT banked at N=%d (rc=%d) -- the cell will re-race\n", N, rc);
    }
    for (int i = 0; i < nall; i++)
        if (i != best) vfft_destroy((vfft_plan)hall[i]);
    return hall[best];
}

/*! Chooses the engine of an even N: set by hand, the engine of the row, or the race. An engine
 *  that is set by hand runs as given: it is never recorded, and the row is not read. A
 *  switch that keeps an engine out (VFFT_ZRP=0, VFFT_ZRM=0, VFFT_ZFSR=0) removes it from the
 *  race, and such a race records nothing: the winner among some of the engines is not the
 *  row of the length. A row that names an engine which can no longer be built, or one that
 *  is kept out, counts as missing: the race runs. Returns the plan without its executor;
 *  NULL when no engine can be built at N, or, with *oom = 1, when the race ran out of
 *  memory and has warned. */
static struct vfft_plan_s *_real_il_build(const vfft_cfg_t *cfg, int N,
                                          struct vfft_wisdom_s *W, int *oom)
{
    const int c2r = cfg->transform == VFFT_C2R, ip = cfg->placement == VFFT_INPLACE;
    const int Tk = _vfft_plan_threads(cfg); //! the thread count of the row
    int out_zrp = 0;
    const int out_zrm = _zrm_env() == 0;
    int out_zfsr;
    *oom = 0;
    {
        int e1 = 0, e2 = 0;
        out_zfsr = _zfsr_env(&e1, &e2) == 0;
    }
    //! Set by hand, a real pair: VFFT_ZRP=R1.R2[.f]. VFFT_ZRP=0 keeps the pairs out.
    {
        const char *e = vfft_dev_switch("VFFT_ZRP");
        if (e && e[0])
        {
            int R1 = 0, R2 = 0, form = 0;
            if (!strcmp(e, "0"))
                out_zrp = 1;
            else if (sscanf(e, "%d.%d.%d", &R1, &R2, &form) >= 2)
            {
                struct vfft_plan_s *h = _zrp_build_pair(cfg, N, R1, R2, form ? 1 : 0);
                if (h)
                    return h;
                _vfft_warn("vfft_create: VFFT_ZRP=%s does not build at N=%d (the door decides)", e, N);
            }
        }
    }
    //! Set by hand, a real ZTURN-T: VFFT_ZTTR=chain/tile[/stk[/mt]].
    {
        const char *e = vfft_dev_switch("VFFT_ZTTR");
        if (e && e[0])
        {
            int chain[8], nf = 0, stk = 3, pmt = 0;
            unsigned long tile = 0;
            const char *q = e;
            while (*q && nf < 8)
            {
                char *end;
                long v = strtol(q, &end, 10);
                if (end == q) break;
                chain[nf++] = (int)v;
                q = end;
                if (*q == '.') q++; else break;
            }
            if (*q == '/')
            {
                tile = strtoul(q + 1, (char **)&q, 10);
                if (*q == '/') { stk = (int)strtol(q + 1, (char **)&q, 10); if (*q == '/') pmt = atoi(q + 1); }
            }
            if (nf >= 2)
            {
                struct vfft_plan_s *h = _zttr_build_plan(cfg, N, chain, nf, (size_t)tile, stk);
                if (h && pmt > 0 && Tk > 1) vfft_zttr_mt_bind(h->zttr, Tk, pmt);
                if (h)
                    return h;
            }
            _vfft_warn("vfft_create: VFFT_ZTTR=%s does not build at N=%d (the door decides)", e, N);
        }
    }
    //! Set by hand, a real four-step: VFFT_ZFSR=N1xN2.
    {
        int e1 = 0, e2 = 0;
        if (_zfsr_env(&e1, &e2) == 1)
        {
            struct vfft_plan_s *h = _zfsr_build_plan(cfg, N, e1, e2, NULL, NULL, NULL);
            if (h)
                return h;
            _vfft_warn("vfft_create: VFFT_ZFSR=%dx%d does not build at N=%d (the door decides)", e1, e2, N);
        }
    }
    //! Set by hand, the one-kernel real transform: VFFT_ZRM=1.
    if (_zrm_env() == 1)
    {
        struct vfft_plan_s *h = _zrm_build_plan(cfg, N);
        if (h)
            return h;
        _vfft_warn("vfft_create: VFFT_ZRM=1 has no real mono kernel at N=%d (the door decides)", N);
    }
    //! The row, unless the request is a recalibrate.
    if (W && !W->vw2_off_oop && !cfg->recalibrate)
    {
        int R1, R2, form;
        const char *eng = vw2_real_il_lookup(&W->vw2, N, c2r, ip, Tk, &R1, &R2, &form);
        if (eng && !strcmp(eng, "zfsr") && !out_zfsr)
        {
            int s1, s2;
            vw2_rec_t c2d, crow, cbwd;
            if (vw2_real_il_lookup_zfsr(&W->vw2, N, c2r, ip, Tk, &s1, &s2, &c2d, &crow, &cbwd))
            {
                struct vfft_plan_s *h = _zfsr_build_plan(cfg, N, s1, s2, &c2d, &crow, &cbwd);
                vw2_rec_free(&c2d);
                vw2_rec_free(&crow);
                vw2_rec_free(&cbwd);
                if (h)
                    return h;
            }
        }
        else if (eng && !strcmp(eng, "zrm") && !out_zrm)
        {
            struct vfft_plan_s *h = _zrm_build_plan(cfg, N);
            if (h)
                return h;
        }
        else if (eng && !strcmp(eng, "zttr"))
        {
            int chain[8], nf, stk, bmt;
            size_t tile;
            if (vw2_real_il_lookup_zttr(&W->vw2, N, c2r, ip, Tk, chain, &nf, &tile, &stk, &bmt))
            {
                struct vfft_plan_s *h = _zttr_build_plan(cfg, N, chain, nf, tile, stk);
                if (h && bmt > 0 && Tk > 1) vfft_zttr_mt_bind(h->zttr, Tk, bmt);
                if (h)
                    return h;
            }
        }
        else if (eng && !strcmp(eng, "zrp") && R1 > 0 && !out_zrp)
        {
            struct vfft_plan_s *h = _zrp_build_pair(cfg, N, R1, R2, form);
            if (h)
                return h;
        }
        else if (eng && !strcmp(eng, "zr2c"))
        {
            struct vfft_plan_s *h = _zr2c_replay(cfg, N, W);
            if (h)
                return h;
            /* A zr2c row without the description of its child, or one that can no longer be
             * built, goes to the race. */
        }
        /* Any other row (an engine that is kept out, or rows that can no longer be built)
         * goes to the race. */
    }
    return _real_il_race(cfg, N, W, !out_zrp && !out_zrm && !out_zfsr, out_zrp, out_zrm, oom);
}

#endif // VFFT_TRANSFORMS_REAL_ZRP_BUILD_H
