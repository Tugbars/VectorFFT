/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/*!
 * @file il_prime_mt.h
 * @brief The prime engine on several threads.
 *
 * A convolution is two transforms of the inner length, and a few passes over the data
 * around them. On several threads the inner plan runs in its own threaded form, and each
 * pass is cut into ranges that the workers of the same thread pool take, one hand-out for
 * each pass.
 * @verbatim
 *   the inner plan   ZTURN-T in its threaded form (il/rank1/ztt_mt.h): 1 blocks, 2 tiles. Or
 *                    a four-step that was built for the thread count of the plan, whose 2D
 *                    child and transposes run on the threads by themselves: form 1.
 *   Bluestein        the chirp on the way in, with its zero fill (over M); the multiply by
 *                    the kernel (over M); the chirp on the way out (over N)
 *   Rader            the gather, the multiply by the kernel and the scatter, each over
 *                    N - 1. The sum for X[0] stays serial, on the calling thread, before
 *                    the gather: a sum in parts would round differently.
 * @endverbatim
 * Every pass handles each element by itself, and the ranges are cut at even indices, because
 * the multiply takes the complex elements in pairs from the start of its range. So every
 * element goes through the code that the serial run gives it, and the output equals that of
 * the serial plan bit for bit. A plan with any other inner plan has no threaded form.
 *
 * The form is measured for each thread count (vfft_ilprime_mt_race), and the planners record
 * it. This file holds the execute and that race. Only vfft.c includes it, after
 * il/rank1/ztt_mt.h: the state of the thread pool belongs to one translation unit. It runs
 * on the calling thread of a plan with more than one thread, never from a worker: the
 * thread pool does not nest.
 */
#ifndef VFFT_IL_PRIME_MT_H
#define VFFT_IL_PRIME_MT_H

#include "il_prime.h"
#include "il/rank1/ztt_mt.h"

extern long _vfft_ilpr_mt_count; //!< defined in vfft.c: counts the threaded runs

/*!
 * @brief Sets the threaded form of a plan for T threads.
 *
 * A ZTURN-T inner plan takes form 1 (blocks) or 2 (tiles). A four-step inner plan that was
 * built for T takes form 1. With T below 2, with form 0, with any other inner plan, or with
 * a form that the inner plan cannot run, nothing is set and the plan runs serially.
 *
 * @param p    the plan
 * @param T    the thread count
 * @param arm  the form: 0, 1 or 2
 * @return 1 when the form was set
 */
static inline int vfft_ilprime_mt_bind(vfft_ilprime_plan_t *p, int T, int arm)
{
    p->mt = 0;
    p->mt_t = 0;
    /* A four-step runs on the threads by itself, at the thread count that it was built for.
     * Its one form is the passes cut over that count. */
    if (p->inner.fs)
    {
        if (arm < 1 || T < 2 || p->inner.fs_t != T)
            return 0;
        p->mt = 1;
        p->mt_t = T;
        return 1;
    }
    if (!p->inner.pt)
        return 0;
    if (!vfft_ztt_mt_bind(p->inner.pt, T, arm))
        return 0;
    p->mt = arm;
    p->mt_t = T;
    return 1;
}

//! The range of one worker in one pass.
typedef struct
{
    int pass; //!< the pass: 0 chirp in, 1 kernel, 2 chirp out, 3 gather, 4 scatter
    const vfft_ilprime_plan_t *p;
    const double *zin, *c, *k;
    double *zout;
    const int *perm;
    double x0r, x0i;
    size_t lo, hi;
} _ilpr_mt_arg;
//! Runs the range of one worker.
static void _ilpr_mt_tramp(void *v)
{
    const _ilpr_mt_arg *a = (const _ilpr_mt_arg *)v;
    const vfft_ilprime_plan_t *p = a->p;
    if (a->lo >= a->hi)
        return;
    switch (a->pass)
    {
    case 0: _ilprime_bs_in(a->zin, a->c, p->za, (size_t)p->N, a->lo, a->hi); break;
    case 1: _ilprime_cmul_vec(p->zb + 2 * a->lo, a->k + 2 * a->lo, a->hi - a->lo); break;
    case 2: _ilprime_bs_out(p->za, a->c, a->zout, a->lo, a->hi); break;
    case 3: _ilprime_rd_in(a->zin, a->perm, p->za, a->lo, a->hi); break;
    default: _ilprime_rd_out(p->za, a->perm, a->zout, a->x0r, a->x0i, a->lo, a->hi); break;
    }
}
//! Runs one pass over the indices below n, cut into T ranges at even indices.
static void _ilpr_mt_pass(int T, const _ilpr_mt_arg *proto, size_t n)
{
    _ilpr_mt_arg a[THREAD_POOL_MAX_DISPATCH];
    int w;
    for (w = 0; w < T; w++)
    {
        a[w] = *proto;
        a[w].lo = (n * (size_t)w / (size_t)T) & ~(size_t)1;
        a[w].hi = (w == T - 1) ? n : (n * (size_t)(w + 1) / (size_t)T) & ~(size_t)1;
    }
    thread_pool_run(T, _ilpr_mt_tramp, a, sizeof a[0]);
}
/*! Runs the inner transform in its threaded form. ZTURN-T declines only when the thread pool
 *  gives fewer threads than the form was set for; the serial transform then runs, with the
 *  same bits. A four-step built for T runs on the threads by itself. */
static inline void _ilpr_mt_inner(const vfft_ilprime_plan_t *p, const double *zi, double *zo, int bwd)
{
    if (p->inner.pt && vfft_ztt_execute_mt(p->inner.pt, zi, zo, bwd))
        return;
    if (bwd) _ilprime_inner_bwd(&p->inner, zi, zo);
    else     _ilprime_inner_fwd(&p->inner, zi, zo);
}

/*!
 * @brief Runs the transform on several threads.
 *
 * It declines, and the caller runs the serial transform, when no form is set, when the
 * inner plan has no threaded form, or when the thread pool gives another number of threads
 * than the form was set for: the ranges of the inner plan are cut for exactly that number.
 * zin equal to zout is safe, as in the serial run: every read of zin is done before the
 * first write of zout.
 *
 * @param p     the plan
 * @param zin   the input
 * @param zout  the output
 * @param bwd   1 for the backward transform
 * @return 1 when it ran, 0 when the caller must run the serial transform
 */
static inline int vfft_ilprime_execute_mt(const vfft_ilprime_plan_t *p, const double *zin, double *zout, int bwd)
{
    const int T = thread_pool_workers_for(p->mt_t);
    _ilpr_mt_arg a;
    if (p->mt <= 0 || T < 2 || T != p->mt_t || (!p->inner.pt && !p->inner.fs))
        return 0;
    memset(&a, 0, sizeof a);
    a.p = p;
    a.zin = zin;
    a.zout = zout;
    if (!p->method)
    { //! Bluestein
        a.c = bwd ? p->chb : p->chf;
        a.k = bwd ? p->kb : p->kf;
        a.pass = 0; _ilpr_mt_pass(T, &a, (size_t)p->M);
        _ilpr_mt_inner(p, p->za, p->zb, 0);
        a.pass = 1; _ilpr_mt_pass(T, &a, (size_t)p->M);
        _ilpr_mt_inner(p, p->zb, p->za, 1);
        a.pass = 2; _ilpr_mt_pass(T, &a, (size_t)p->N);
    }
    else
    { //! Rader
        const int N = p->N, nm1 = p->M;
        const int *gat = bwd ? p->ginvpow : p->gpow, *sct = bwd ? p->gpow : p->ginvpow;
        double dcr = 0.0, dci = 0.0;
        int n;
        a.x0r = zin[0];
        a.x0i = zin[1];
        for (n = 0; n < N; n++)
        {
            dcr += zin[2 * n];
            dci += zin[2 * n + 1];
        }
        a.k = bwd ? p->omb : p->omf;
        a.perm = gat; a.pass = 3; _ilpr_mt_pass(T, &a, (size_t)nm1);
        _ilpr_mt_inner(p, p->za, p->zb, 0);
        a.pass = 1; _ilpr_mt_pass(T, &a, (size_t)nm1);
        _ilpr_mt_inner(p, p->zb, p->za, 1);
        a.perm = sct; a.pass = 4; _ilpr_mt_pass(T, &a, (size_t)nm1);
        zout[0] = dcr;
        zout[1] = dci;
    }
    _vfft_ilpr_mt_count++;
    return 1;
}

//! One candidate of the race: the plan with one form.
typedef struct { vfft_ilprime_plan_t *p; const double *zi; double *zo; int mt; } _ilpr_mt_ctx_t;
//! Runs one candidate: sets its form, and runs it threaded, or serially for form 0.
static void _ilpr_mt_arm_run(void *v)
{
    _ilpr_mt_ctx_t *c = (_ilpr_mt_ctx_t *)v;
    c->p->mt = c->mt;
    if (c->p->inner.pt)
        c->p->inner.pt->mt = c->mt;
    if (c->mt == 0 || !vfft_ilprime_execute_mt(c->p, c->zi, c->zo, 0))
        vfft_ilprime_execute_fwd(c->p, c->zi, c->zo);
}
/*!
 * @brief Measures the threaded forms of a plan at T threads, and sets the fastest.
 *
 * The candidates are the serial run, blocks, and, for a ZTURN-T inner plan with at least two
 * tiles, tiles. A sample repeats the transform for about 20 ms of serial work; the least of
 * three samples counts, after two warm passes, with no pause between the candidates:
 * threaded candidates are measured with their workers awake. The race runs out of place, on
 * buffers of its own. The convolution runs in place with the same code, so one result
 * serves both placements. The caller starts the thread pool.
 *
 * @param p       the plan
 * @param T       the thread count
 * @param ns_out  receives the time of the winner, in nanoseconds; may be NULL
 * @return the form that was set; 0 when the plan has no threaded form
 */
static inline int vfft_ilprime_mt_race(vfft_ilprime_plan_t *p, int T, double *ns_out)
{
    static const char *names[3] = { "serial", "blocks", "tiles" };
    _ilpr_mt_ctx_t cx[3];
    vfft_race_arm_t arms[3];
    double ns[3];
    const size_t nb = (size_t)2 * p->N * sizeof(double);
    double *zi, *zo, t0;
    int na = 0, a, best = 0, reps;
    size_t i;
    if (T < 2 || (!p->inner.pt && !p->inner.fs) || !vfft_ilprime_mt_bind(p, T, 1))
    {
        vfft_ilprime_mt_bind(p, T, 0);
        return 0;
    }
    zi = (double *)vfft_aligned_alloc(nb);
    zo = (double *)vfft_aligned_alloc(nb);
    if (!zi || !zo)
    {
        vfft_aligned_free(zi);
        vfft_aligned_free(zo);
        vfft_ilprime_mt_bind(p, T, 0);
        return 0;
    }
    for (i = 0; i < 2 * (size_t)p->N; i++)
        zi[i] = 1.0 + 1e-6 * (double)(i & 1023);
    p->mt = 0;
    if (p->inner.pt)
        p->inner.pt->mt = 0;
    vfft_ilprime_execute_fwd(p, zi, zo);
    t0 = vfft_now_ns();
    vfft_ilprime_execute_fwd(p, zi, zo);
    t0 = vfft_now_ns() - t0;
    reps = (int)(20e6 / (t0 > 1.0 ? t0 : 1.0));
    if (reps < 2) reps = 2;
    if (reps > (1 << 19)) reps = 1 << 19;
    for (a = 0; a < 3; a++)
    {
        if (a == 2 && (!p->inner.pt || p->inner.pt->tile == 0 || (size_t)p->inner.pt->N / p->inner.pt->tile < 2))
            break; //! tiles: only for a ZTURN-T inner plan with at least two tiles
        cx[na].p = p; cx[na].zi = zi; cx[na].zo = zo; cx[na].mt = a;
        arms[na].name = names[a]; arms[na].run = _ilpr_mt_arm_run; arms[na].ctx = &cx[na];
        na++;
    }
    {
        //! Threaded candidates: no pause between them (VFFT_RACE_PACE_MS).
        const vfft_race_proto_t proto = { 3, reps, VFFT_RACE_MIN, 1, 2, NULL, NULL, 0 };
        vfft_race_run(&proto, arms, na, ns);
    }
    for (a = 1; a < na; a++)
        if (ns[a] < ns[best]) best = a;
    vfft_aligned_free(zi);
    vfft_aligned_free(zo);
    vfft_ilprime_mt_bind(p, T, cx[best].mt);
    if (ns_out) *ns_out = ns[best];
    if (getenv("VFFT_NAT_LOG"))
    {
        fprintf(stderr, "[ilpr-mt] N=%d %s M=%d T=%d race:", p->N, p->method ? "RADER" : "BLUESTEIN", p->M, T);
        for (a = 0; a < na; a++) fprintf(stderr, " %s=%.0f", names[a], ns[a]);
        fprintf(stderr, " -> mt=%d\n", p->mt);
    }
    return p->mt;
}

#endif // VFFT_IL_PRIME_MT_H
