/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/*!
 * @file plane_queue.h
 * @brief A contiguous batch of 2D planes, of 3D volumes or of blocks of a higher rank: K
 *        transforms of one plan, run as a loop, as a queue or as groups.
 *
 * The batch is a wrapper over the plan of one transform (pq_inner), run K times at the
 * distance from one transform to the next. "Plane" below stands for a volume at rank 3 and
 * for a block at rank 4 to 7.
 *
 * Why three ways. Threads can be spent inside a plane or across the planes, and which is
 * faster depends on the shape, on K and on the thread count. So the ways are raced at create
 * (_pq_mt_race), and the plan keeps the fastest (pq_mt):
 * @verbatim
 *   0  loop    the inner plan over the K planes, one after another. It is not a serial run:
 *              the inner plan is built for the T threads of the caller, and every plane
 *              threads inside as that plan does.
 *   1  queue   a shared counter of planes: every worker takes the next whole plane and runs
 *              it on a serial clone of its own. No worker waits for another. In the float
 *              library every worker has a range of planes of its own, and helps the others
 *              where that pays (_pq_tramp_own).
 *   2  groups  K groups of G = T / K threads, one group to a plane, all at once in one run
 *              of the pool. Slot s is member s % G of group s / G. Every member runs the
 *              plane of its group on the clone of the group, a plan for G threads, through
 *              the group execute of that plan (_ilndr_execute_group in
 *              il/rank3/fftnd_real_il.h, _ilnd_execute_group in il/rank3/fftnd_il.h): the
 *              passes of the threaded plan over the same ranges, where every join is a wait
 *              on the barrier of the group. No member asks the pool for anything.
 * @endverbatim
 * The groups exist only where the policy allows them (vfft_policy_pq_groups_ok in
 * il/planning/policy_il.h) and where the plan for G threads can run as a group.
 *
 * Why the clones of the queue are serial. A worker of the queue is a thread of the pool. A
 * clone that threads would ask the pool for workers from inside the pool, and a worker that
 * waits for itself never returns. With serial clones that cannot happen.
 *
 * Why the choice depends on K and on T. In the queue every worker has whole planes, so the
 * plan of a plane does not depend on the thread count. The time of the batch does: K planes
 * over T workers come out uneven unless T divides K (with 9 planes on 8 threads, one worker
 * runs a second plane while seven wait), and the groups exist only for K from 2 to T / 2.
 *
 * In place. A plan that runs in place is checked and raced with its input as its output, as
 * the queue runs it: a real plan in place refuses a destination of its own. A transform in
 * place overwrites its input, so the buffer of the race is laid again from a saved copy
 * before every timed sample.
 *
 * The stored row. The choice has a row of its own (vw2_pq_bank in
 * il/wisdom/wisdom2_2d_il_reader.h), keyed by the transform, the shape, K, the thread count,
 * the placement, the order and the layout. A stored 2 needs the clones of the groups of this
 * plan; without them the race decides again. The environment variable VFFT_PQ_NO_MT sets the
 * way, and then no row is read or recorded: 1 is the loop, 0 the queue, and 2 the groups, or
 * the loop when their clones do not exist. vfft_pq_mt_passes() counts the executes that ran
 * as the queue, and vfft_pq_grp_passes() those that ran as the groups.
 *
 * Include it after vfft_internal.h, after il/rank2/il2d_tier.h (the reset of a race in
 * place) and after the plans of rank 3 and above (their group executes), as vfft.c does.
 */
#ifndef VFFT_TRANSFORMS_FFT2D_PLANE_QUEUE_H
#define VFFT_TRANSFORMS_FFT2D_PLANE_QUEUE_H

#include <stdlib.h>

#include "vfft_internal.h"          // the plan
#include "common/support/threads.h" // the thread pool and its barrier

/*! Counts the executes that ran as the queue (vfft_pq_mt_passes). Both counters are defined in
 *  vfft.c, with external linkage: defined in a header, a counter would be one copy for each
 *  translation unit that includes it. */
extern long _vfft_pq_mt_count;
extern long _vfft_pq_grp_count; //!< the executes that ran as the groups (vfft_pq_grp_passes)

//! The argument of one slot of the groups: slot s is member s % G of group s / G.
typedef struct
{
    struct vfft_plan_s *plan; //!< the clone of the group, a plan for G threads
    const vfft_real *src;        //!< the plane of the group
    vfft_real *dst;
    int member, G;            //!< the number of this thread in its group, and the size of a group
    _vfft_grp_barrier_t *bar; //!< the barrier of the group
    vfft_dir_t dir;           //!< of a complex transform; a real plan has its own
} _pq_grp_arg;

//! Runs one member of a group: the group execute of the plan of its group.
static void _pq_grp_tramp(void *v)
{
    _pq_grp_arg *a = (_pq_grp_arg *)v;
    if (a->plan->ilnd) //! a complex transform of rank 4 to 7 (il/rank3/fftnd_il.h)
        _ilnd_execute_group(a->plan->ilnd, a->dir, a->src, a->dst, a->member, a->G, a->bar);
    else
        _ilndr_execute_group(a->plan->ilndr, a->src, a->dst, a->member, a->G, a->bar);
}

/* The shared counter of planes. It has 64 bits, as the number of planes has (pq_n, a size_t):
 * a batch may hold more than 2^31 planes. A 32-bit counter wraps there and turns negative,
 * which stops every worker, so that no plane from 2^31 on is run. */
#ifdef _WIN32
typedef LONG64 _pq_counter_t;
#else
typedef long long _pq_counter_t;
#endif

//! The argument of one worker of the queue.
typedef struct
{
    struct vfft_plan_s *plan;     //!< the serial clone of this worker
    struct vfft_plan_s *h;        //!< the plan of the batch: its distances and its count
    vfft_dir_t dir;
    const vfft_real *src;
    vfft_real *dst;
    volatile _pq_counter_t *next; //!< the shared counter of planes
} _pq_arg;

//! Runs one worker of the queue: it takes planes off the shared counter until none is left.
static void _pq_tramp(void *v)
{
    _pq_arg *a = (_pq_arg *)v;
    const size_t P = a->h->pq_n;
    for (;;)
    {
#ifdef _WIN32
        const size_t p = (size_t)(InterlockedIncrement64(a->next) - 1);
#else
        const size_t p = (size_t)__sync_fetch_and_add(a->next, 1);
#endif
        if (p >= P)
            return;
        _vfft_exec6((vfft_plan)a->plan, a->dir,
                     (vfft_real *)(a->src + p * a->h->pq_sdist), NULL,
                     a->dst + p * a->h->pq_ddist, NULL);
    }
}

/*! The planes that a worker of the queue starts with, where the policy gives every worker a range
 *  of its own (VFFT_POLICY_PQ_OWN): next, the first plane of the range that no worker has taken,
 *  and its end. A range takes two cache lines, so taking planes from one does not disturb the next. */
typedef struct
{
    volatile _pq_counter_t next;
    size_t end;
    char apart[128 - sizeof(_pq_counter_t) - sizeof(size_t)];
} _pq_range_t;
//! The argument of one worker of that queue.
typedef struct
{
    struct vfft_plan_s *plan; //!< the serial clone of this worker
    struct vfft_plan_s *h;    //!< the plan of the batch: its distances
    vfft_dir_t dir;
    const vfft_real *src;
    vfft_real *dst;
    _pq_range_t *rg;          //!< the ranges of all the workers
    int tid, T;               //!< this worker, and their count
    int stay;                 //!< 1: the planes stay with their workers (vfft_policy_pq_stay)
    size_t turn;              //!< the planes of one turn
} _pq_own_arg;
//! Takes planes from one range, a turn at a time, and runs them, until none of it is left.
static void _pq_range_run(const _pq_own_arg *a, _pq_range_t *r)
{
    const size_t sn = a->h->pq_sdist, dn = a->h->pq_ddist, end = r->end;
    while ((size_t)r->next < end)
    {
#ifdef _WIN32
        size_t p = (size_t)InterlockedExchangeAdd64(&r->next, (LONG64)a->turn);
#else
        size_t p = (size_t)__sync_fetch_and_add(&r->next, (_pq_counter_t)a->turn);
#endif
        const size_t hi = p + a->turn < end ? p + a->turn : end;
        for (; p < hi; p++)
            _vfft_exec6((vfft_plan)a->plan, a->dir, (vfft_real *)(a->src + p * sn), NULL, a->dst + p * dn, NULL);
    }
}
/*! The shortest time that the caller gives the workers after its own range, in cycles of the time
 *  stamp counter: one to two microseconds. The last worker starts that much later than the caller. */
#define VFFT_PQ_LATE_MIN 4000ull
/*!
 * @brief Runs one worker of the queue with ranges: the planes of its own range first, and then,
 *        where it helps, what is left in the ranges of the others.
 *
 * With one counter for all, every plane costs a visit of the counter's cache line, which moves
 * from core to core: more than a plane of 8 x 8 takes. And a plane lands on another core at every
 * execute, so its lines move as well. A range of its own keeps the planes in the caches of the
 * worker from one execute to the next, and its counter in its L1.
 *
 * A core can be busy with another program, or be a slower one. So the planes that a worker has not
 * taken yet can go to the others. Where the planes stay with their workers (vfft_policy_pq_stay),
 * the caller alone does that, and only with a worker that is not done when the caller has waited half
 * the time that its own range took. Elsewhere every worker that is done helps at once.
 */
static void _pq_tramp_own(void *v)
{
    const _pq_own_arg *a = (const _pq_own_arg *)v;
    const unsigned long long t0 = a->stay && a->tid == 0 ? __rdtsc() : 0;
    int k;
    _pq_range_run(a, &a->rg[a->tid]);
    if (a->stay)
    {
        unsigned long long now, late;
        if (a->tid > 0)
            return;
        now = __rdtsc();
        late = (now - t0) / 2 > VFFT_PQ_LATE_MIN ? (now - t0) / 2 : VFFT_PQ_LATE_MIN;
        for (k = 1; k < a->T; k++)
            if (!thread_pool_wait_share(k, now + late))
                _pq_range_run(a, &a->rg[k]);
        return;
    }
    //! The counters of the others, all fetched at once.
    for (k = 1; k < a->T; k++)
        _mm_prefetch((const char *)&a->rg[(a->tid + k) % a->T], _MM_HINT_T0);
    for (k = 1; k < a->T; k++)
        _pq_range_run(a, &a->rg[(a->tid + k) % a->T]);
}

/*!
 * @brief Runs the batch in the way that the plan holds (pq_mt): the groups, the queue or the
 *        loop.
 *
 * @param h    the plan of the batch
 * @param dir  the direction of a complex transform
 * @param sre  the source: K planes, pq_sdist real values from one to the next
 * @param dre  the destination, pq_ddist real values from one to the next; NULL means the source
 */
static void _pq_execute(struct vfft_plan_s *h, vfft_dir_t dir,
                        const vfft_real *sre, vfft_real *dre)
{
    if (!dre)
        dre = (vfft_real *)sre; //! NULL: in place
    /* The groups: one run of the pool over K G slots, with the barrier of every group set
     * again first. A group never runs short of a member: when the pool has fewer than K G
     * workers, this execute is the loop. */
    if (h->pq_mt == 2 && h->pq_gn > 0 && (size_t)h->pq_gn == h->pq_n && h->pq_G >= 2)
    {
        const int G = h->pq_G, K = h->pq_gn, Tg = K * G;
        if (thread_pool_workers_for(h->nthreads) >= Tg)
        {
            _pq_grp_arg a[THREAD_POOL_MAX_DISPATCH];
            int s;
            for (s = 0; s < K; s++)
                _thread_pool_barrier_init(&h->pq_bar[s].b, G);
            for (s = 0; s < Tg; s++)
            {
                const int g = s / G;
                a[s].plan = h->pq_g[g];
                a[s].src = sre + (size_t)g * h->pq_sdist;
                a[s].dst = dre + (size_t)g * h->pq_ddist;
                a[s].member = s % G;
                a[s].G = G;
                a[s].bar = &h->pq_bar[g];
                a[s].dir = dir;
            }
            thread_pool_run(Tg, _pq_grp_tramp, a, sizeof a[0]);
            _vfft_pq_grp_count++; //! counted for vfft_pq_grp_passes()
            return;
        }
    }
    else if (h->pq_mt == 1 && h->pq_wn > 0)
    {
        _pq_arg a[THREAD_POOL_MAX_DISPATCH];
        volatile _pq_counter_t next = 0;
        /* pq_wn is the number of clones built at create. The pool bounds it by the workers that
         * it has now, so a pool that shrank since create is not asked for more than it has. */
        int T = thread_pool_workers_for(h->pq_wn);
        int t;
        if ((size_t)T > h->pq_n)
            T = (int)h->pq_n;
        if (VFFT_POLICY_PQ_OWN)
        {
            _pq_own_arg o[THREAD_POOL_MAX_DISPATCH];
            _pq_range_t rg[THREAD_POOL_MAX_DISPATCH];
            const size_t bytes = (h->pq_sdist + h->pq_ddist) * sizeof(vfft_real);
            const size_t turn = vfft_policy_pq_turn(h->pq_n, T, bytes);
            const int stay = vfft_policy_pq_stay(h->pq_n, T, bytes);
            size_t lo = 0;
            for (t = 0; t < T; t++)
            {
                const size_t hi = h->pq_n * (size_t)(t + 1) / (size_t)T;
                rg[t].next = (_pq_counter_t)lo;
                rg[t].end = lo = hi;
                o[t] = (_pq_own_arg){h->pq_w[t], h, dir, sre, dre, rg, t, T, stay, turn};
            }
            thread_pool_run(T, _pq_tramp_own, o, sizeof o[0]);
            _vfft_pq_mt_count++; //! counted for vfft_pq_mt_passes()
            return;
        }
        for (t = 0; t < T; t++)
        {
            a[t].plan = h->pq_w[t];
            a[t].h = h;
            a[t].dir = dir;
            a[t].src = sre;
            a[t].dst = dre;
            a[t].next = &next;
        }
        thread_pool_run(T, _pq_tramp, a, sizeof a[0]);
        _vfft_pq_mt_count++; //! counted for vfft_pq_mt_passes()
        return;
    }
    //! The loop: the inner plan on every plane.
    {
        size_t p;
        for (p = 0; p < h->pq_n; p++)
            _vfft_exec6((vfft_plan)h->pq_inner, dir,
                         (vfft_real *)(sre + p * h->pq_sdist), NULL,
                         dre + p * h->pq_ddist, NULL);
    }
}

/* The race of the three ways, at create, on buffers of its own. The queue is a candidate only
 * when the pool has workers and every clone was built and gave the output that the check of
 * the create wants (il/rank2/fft2d_create_il.h); else pq_mt stays 0 and the loop runs, where
 * the inner plan threads as it was measured to. The groups are a candidate only when their
 * clones were built (pq_gn == K). */

//! The context of the candidates: the one plan, on which every candidate sets its way.
typedef struct { struct vfft_plan_s *h; vfft_dir_t dir; vfft_real *src, *dst; } _pq_mt_arm_t;
//! The candidate that runs the loop.
static void _pq_mt_arm_loop(void *v)
{
    _pq_mt_arm_t *c = (_pq_mt_arm_t *)v;
    c->h->pq_mt = 0;
    _pq_execute(c->h, c->dir, c->src, c->dst);
}
//! The candidate that runs the queue.
static void _pq_mt_arm_queue(void *v)
{
    _pq_mt_arm_t *c = (_pq_mt_arm_t *)v;
    c->h->pq_mt = 1;
    _pq_execute(c->h, c->dir, c->src, c->dst);
}
//! The candidate that runs the groups.
static void _pq_mt_arm_groups(void *v)
{
    _pq_mt_arm_t *c = (_pq_mt_arm_t *)v;
    c->h->pq_mt = 2;
    _pq_execute(c->h, c->dir, c->src, c->dst);
}
//! Copies the seven extents of the plan to n and returns the rank: the first zero ends them.
static int _pq_extents(const struct vfft_plan_s *h, int *n)
{
    const int e[7] = { h->N, h->N2, h->N3, h->N4, h->N5, h->N6, h->N7 };
    int r = 2;
    while (r < 7 && e[r] > 0)
        r++;
    memcpy(n, e, sizeof e);
    return r;
}
//! Writes the shape for the log lines into b, as 64x64 or 32x32x32, and returns b.
static const char *_pq_shape(const struct vfft_plan_s *h, char *b, size_t n)
{
    int e[7], i;
    const int r = _pq_extents(h, e);
    size_t off = 0;
    if (n)
        b[0] = 0;
    for (i = 0; i < r && off < n; i++)
    {
        const int w = snprintf(b + off, n - off, "%s%d", i ? "x" : "", e[i]);
        if (w < 0)
            break;
        off += (size_t)w;
    }
    return b;
}
/*! Builds the key of the row of the batch (vw2__pq_key): the transform of the request, its
 *  order, placement and layout, the shape of one plane, q = K, and nthreads = T. */
static void _pq_row_key(const struct vfft_plan_s *h, const vfft_cfg_t *cfg, vw2_key_t *k)
{
    const int t = h->transform == VFFT_C2C ? VW2_T_C2C : h->transform == VFFT_R2C ? VW2_T_R2C : VW2_T_C2R;
    int e[7], i;
    const int r = _pq_extents(h, e);
    vw2__pq_key(k, t, r, h->N, h->N2, h->N3, h->pq_n, vfft_policy_ord_rankn(cfg),
                h->placement == VFFT_INPLACE ? VW2_PL_IP : VW2_PL_OOP, _vw2_lay_of(cfg), h->nthreads);
    for (i = 3; i < r; i++) //! rank 4 to 7: the extents after the third
        k->n[i] = e[i];
}

static double _pq_mt_race(struct vfft_plan_s *h);

/*! Sets the way of the batch (pq_mt): from its stored row, or else by the race, whose result is
 *  then recorded. A request to recalibrate skips the stored row. With VFFT_PQ_NO_MT set,
 *  nothing is read or recorded. */
static void _pq_mt_replay_or_race(struct vfft_plan_s *h,
                                  struct vfft_wisdom_s *W,
                                  const vfft_cfg_t *cfg)
{
    vw2_key_t k;
    char sb[96];
    const int pin = vfft_dev_switch("VFFT_PQ_NO_MT") != NULL;
    double ns;
    _pq_row_key(h, cfg, &k);
    if (W && !pin && !cfg->recalibrate)
    {
        const int pv = vw2_pq_lookup(&W->vw2, &k);
        //! A stored 2 needs this plan's clones of the groups; without them the race decides.
        if (pv >= 0 && (pv != 2 || (h->pq_gn > 0 && (size_t)h->pq_gn == h->pq_n)))
        {
            h->pq_mt = pv == 2 ? 2 : pv ? 1 : 0;
            if (getenv("VFFT_IL2D_LOG"))
                fprintf(stderr, "[pq] %s P=%zu T=%d: replay %s src=wisdom\n",
                        _pq_shape(h, sb, sizeof sb), h->pq_n, h->pq_wn,
                        h->pq_mt == 2 ? "GROUPS" : h->pq_mt ? "QUEUE" : "loop");
            return;
        }
    }
    ns = _pq_mt_race(h);
    //! After a failed allocation the groups may be missing for want of memory: not stored.
    if (W && !pin && ns > 0.0 && !vfft_alloc_failed())
    {
        if (vw2_pq_bank(&W->vw2, &k, h->pq_mt, ns) == VW2_OK)
            _vw2_persist(W, cfg);
        else if (getenv("VFFT_IL2D_LOG"))
            fprintf(stderr, "[pq] %s P=%zu T=%d: the verdict's row was refused by the store\n",
                    _pq_shape(h, sb, sizeof sb), h->pq_n, h->pq_wn);
    }
}

/*! Races the ways and sets pq_mt to the fastest. Returns the time of one batch in that way, in
 *  nanoseconds; 0 when no race ran: VFFT_PQ_NO_MT set the way, a buffer could not be
 *  allocated, or the queue has no clones. */
static double _pq_mt_race(struct vfft_plan_s *h)
{
    const size_t sb = h->pq_n * h->pq_sdist, db = h->pq_n * h->pq_ddist;
    const int ip = (h->placement == VFFT_INPLACE); //! in place: the input is the output
    vfft_real *src = (vfft_real *)vfft_aligned_alloc(sb * sizeof(vfft_real));
    vfft_real *dst = ip ? src : (vfft_real *)vfft_aligned_alloc(db * sizeof(vfft_real));
    vfft_real *seed = ip ? (vfft_real *)vfft_aligned_alloc(sb * sizeof(vfft_real)) : NULL;
    double tl = 1e300, tq = 1e300, tg = 1e300;
    const vfft_dir_t dir =
        (h->transform == VFFT_C2R) ? VFFT_BACKWARD : VFFT_FORWARD;
    const int grp = (h->pq_gn > 0 && (size_t)h->pq_gn == h->pq_n); //! the groups are a candidate
    int r;
    size_t i;
    char shp[96];
    const char *ce = vfft_dev_switch("VFFT_PQ_NO_MT");
    //! VFFT_PQ_NO_MT sets the way: 1 the loop, 0 the queue, 2 the groups. No race runs.
    if (ce)
    {
        const int cv = atoi(ce);
        h->pq_mt = (cv == 0 && h->pq_wn > 0) ? 1 : (cv == 2 && grp) ? 2 : 0;
        vfft_aligned_free(src);
        if (!ip) vfft_aligned_free(dst);
        vfft_aligned_free(seed);
        return 0.0;
    }
    if (!src || !dst || (ip && !seed) || h->pq_wn <= 0)
    {
        vfft_aligned_free(src);
        if (!ip) vfft_aligned_free(dst);
        vfft_aligned_free(seed);
        return 0.0; //! no race: the loop
    }
    for (i = 0; i < sb; i++)
        src[i] = 1.0 + 1e-6 * (double)(i & 511);
    if (ip)
        memcpy(seed, src, sb * sizeof(vfft_real));
    h->pq_mt = 0;
    _pq_execute(h, dir, src, dst); //! an untimed pass of the loop
    h->pq_mt = 1;
    _pq_execute(h, dir, src, dst); //! an untimed pass of the queue
    if (grp)
    {
        if (ip) memcpy(src, seed, sb * sizeof(vfft_real));
        h->pq_mt = 2;
        _pq_execute(h, dir, src, dst); //! an untimed pass of the groups
    }
    {
        _pq_mt_arm_t c = { h, dir, src, dst };
        const vfft_race_arm_t arms[3] = { { "loop", _pq_mt_arm_loop, &c },
                                          { "queue", _pq_mt_arm_queue, &c },
                                          { "groups", _pq_mt_arm_groups, &c } };
        /* The protocol of the race of a 1D batch (_tc_mt_decide in vfft.c). Out of place, a
         * sample runs the batch until it has covered about 32768 points, twice that in float; in
         * place it is one pass, after the reset. In the float library, which has complex
         * transforms only, a sample in place is as long as one out of place: the values grow
         * from pass to pass, and overflow, but that takes no time. The minimum of 7 rounds
         * counts (9 in place), the order is reversed every other round, and one untimed pass
         * comes first. With one pass to a sample, a tiny batch is timed at the step of the
         * clock, and every sample of the loop pays for bringing the batch back from the cores of
         * the queue: the loop is then timed several times slower than it runs, and the queue
         * wins where it is the slower way. The candidates are threaded: no pause comes before
         * the race (VFFT_RACE_PACE_MS). */
        const size_t pts = h->pq_n * (h->pq_sdist / 2);
        const int runs = (int)((size_t)524288 / VFFT_CX_BYTES / (pts ? pts : 1)) + 1;
        vfft_race_proto_t proto = { ip ? 9 : 7, ip && VFFT_CX_BYTES == 16 ? 1 : runs, VFFT_RACE_MIN, 1, 1,
                                    NULL, NULL, 0, 0 };
        _il2d_ip_reset_t rs;
        double ns[3];
        (void)r;
        /* In place there is one buffer, laid again from its saved copy before every timed
         * sample: a candidate in place transforms its own output, and a repeated C2R grows by
         * the number of points with every pass. */
        if (ip)
        {
            rs.p = src; rs.seed = seed; rs.n = sb;
            proto.reset = _il2d_ip_reset;
            proto.reset_ctx = &rs;
        }
        vfft_race_run(&proto, arms, grp ? 3 : 2, ns);
        tl = ns[0];
        tq = ns[1];
        if (grp) tg = ns[2];
    }
    //! The fastest of the three. On a tie the loop stays, and then the queue.
    h->pq_mt = (tg < tl && tg < tq) ? 2 : (tq < tl) ? 1 : 0;
    if (getenv("VFFT_IL2D_LOG"))
    {
        fprintf(stderr, "[pq] race %s P=%zu T=%d: loop=%.0f queue=%.0f",
                _pq_shape(h, shp, sizeof shp), h->pq_n, h->pq_wn, tl, tq);
        if (grp) fprintf(stderr, " groups(G=%d)=%.0f", h->pq_G, tg);
        fprintf(stderr, " -> %s\n", h->pq_mt == 2 ? "GROUPS" : h->pq_mt ? "QUEUE" : "loop");
    }
    vfft_aligned_free(src);
    if (!ip) vfft_aligned_free(dst);
    vfft_aligned_free(seed);
    return h->pq_mt == 2 ? tg : h->pq_mt ? tq : tl;
}

#endif // VFFT_TRANSFORMS_FFT2D_PLANE_QUEUE_H
