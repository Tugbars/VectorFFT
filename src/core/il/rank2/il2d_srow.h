/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/*! @file il2d_srow.h
 *  @brief The 2D complex plan that runs its rows first, each to its scrambled place.
 *
 * The other walks of a 2D plan (il/rank2/il2d_tier.h) run the column stages first, decimated in
 * frequency: they read the rows in natural order and leave them in the scrambled order of the
 * chain. Natural order then costs a last stage that stores its rows far apart, or strips that go
 * through a scratch. Here the columns are decimated in time. A row transform reads one plane and
 * writes another, so it can put its row at any place at no cost: every row goes straight to its
 * scrambled place. The column stages then run in reverse, in place, and leave natural order.
 * @verbatim
 *   place p of the work plane  <-  the transform of row natp[p] of the source
 *   stages nst-1, ..., 1, 0        in place on the work plane; stage 0 joins blocks of N1 / R0 rows
 * @endverbatim
 * The walk goes depth first: a block of a stage is finished, its rows and all its stages, before
 * the next block starts. So each block is transformed in the innermost cache that holds it, for
 * every cache of the CPU, with no width to choose. The chain alone is chosen, by a race.
 *
 * Out of place, the work plane is the destination. In place there are two forms, and the race
 * chooses: the rows move along the cycles of the map, with one spare row; or the work plane is a
 * scratch with a row pitch of its own (VFFT_IL2D_SROW_PITCH), and stage 0 goes from it to the plane.
 *
 * On several threads the chain is cut. A worker transforms whole blocks of stage `cut`, rows and
 * stages; after a wait for the others, the stages before the cut, which join the blocks, are
 * shared out by their digits (mt = 1, with a wait between two stages) or by ranges of columns
 * (mt = 2, all of them at once). A cut after the last stage leaves the rows alone before the wait.
 * All this is one run of the pool.
 *
 * Past the cache (past = 1). Where the caches do not hold the data, a row that goes straight to its
 * place waits for lines of the destination that nobody needs: they are read from memory to be
 * overwritten. Then a part of the plane is transformed in a scratch that the L2 holds, and the last
 * stage of the part stores its finished rows past the cache, through a small staging
 * (_il2d_digit_past). The part is the whole plane, for the plane of a volume or of a batch; or one
 * block of stage `cut`, for a plane larger than the L2, on one thread too. The stages that join the
 * blocks store past the cache as well; by columns only stage 0 does, the last to run, because a range
 * of columns stays in the cache from one stage to the next.
 *
 * The backward transform is the same walk with the backward kernels, and with the conjugate tables where
 * the digits of a stage are not signed. A stage with signed digits has one table for both directions.
 *
 * Signed digits. A stage takes the kernel of FCP where its radix has one (vfft_il2p_signed_col_fn). There a
 * digit of radix R lies in -((R - 1) / 2) .. R / 2, so that legs k and R - k have conjugate twiddles.
 * The scrambled order is then another one: only the map of the rows knows it (natp). A row with a
 * negative number is the one N1 further on, so in a block of the last stage the first row can lie
 * apart from the others, which stand N1 / R apart. Both kinds of stage go together in one chain.
 *
 * A complex volume of rank 3 to 7 takes this walk along its first axis (_ilnd_srow_settle in
 * il/rank3/fftnd_il.h). Seen from that axis it is a plane whose rows are the blocks of values behind
 * one index of axis 0: whole planes, at rank 3. The row transform is then the structure of the
 * volume (_ilnd_srow_rows). Where the text here says row, read plane.
 *
 * The choice stands on the row of the 2D plan as a text, srow=. "0": another walk is faster. Else
 * the chain, with "/c" (the cycles), "/s" (the scratch), "/d1" (by digits, cut after stage 0) or
 * "/l2" (by columns, cut after stage 1) after it; a "p" stands for past the cache: "/p", "/d1p",
 * "/l2p". The plan in place has a row of its own (VFFT_POLICY_IL_ND_IP_ROWS). The part of the library
 * that runs the walk is set by VFFT_POLICY_IL2D_SROW.
 */
#ifndef VFFT_TRANSFORMS_FFT2D_IL2D_SROW_H
#define VFFT_TRANSFORMS_FFT2D_IL2D_SROW_H

/*! A built walk: a chain with its kernels, its tables and its map, and the form that it runs in. */
typedef struct vfft_il2d_srow_s
{
    int nst;                  //!< the stages of the chain, 1 to 8
    int R[8], L[8];           //!< their radices, and the rows of a block of each
    vfft_il2p_fn f[8], b[8];  //!< the kernels: the twiddle comes before the butterfly in both directions
    vfft_real *tf[8], *tb[8]; //!< the tables of stages 0 .. nst-2, forward and backward
    size_t rec[8];            //!< the values of a record: of one digit of a stage
    int sgn[8];               //!< 1: the digits of the stage are signed (il/rank1/il_flatcp.h)
    int *natp;                //!< the natural row of each place
    int *cyc, ncyc;           //!< the first place of each cycle of that map
    vfft_real *spare;         //!< one row, for the cycles
    //! The row kernel of N2, forward and backward; NULL: the 1D plan of N2, or the planes of a volume.
    vfft_il2p_fn rk[2];
    //! The form.
    vfft_real *scr;           //!< in place: the scratch plane; NULL: along the cycles
    int mt;                   //!< 0 no cut; 1 the joining stages by digits; 2 by columns
    int cut;                  //!< with mt: the stages before it join the blocks of the workers
    int past;                 //!< 1: the parts in a scratch, their rows stored past the cache
    /*! With past: for each worker the scratch of a part and, part_s reals after it, the staging;
     *  part_n reals from one worker to the next. */
    vfft_real *part;
    size_t part_n, part_s;
    _vfft_grp_barrier_t *bar; //!< with mt: where the workers wait for each other
} vfft_il2d_srow_t;

//! The row pitch of a scratch, in complex values: whole lines of the cache, and an odd number of them, so
//! that of 64 rows in turn no two lie a multiple of 4 KB apart.
#define VFFT_IL2D_SROW_PITCH(rn) ((((size_t)(rn) + 7) / 8 | 1) * 8)

//! One execute, or one part of it: the walk, the planes, and the kernels and tables of the direction.
typedef struct
{
    struct vfft_plan_s *h;
    const vfft_il2d_srow_t *w;
    vfft_dir_t dir;
    const vfft_real *src; //!< the plane that the rows are read from; NULL when the rows are done
    vfft_real *work;      //!< where the stages work: rows of the pitch P, the first of them place p0
    size_t P, p0;
    vfft_real *out;       //!< where stage top stores, at the row pitch Q, when it leaves work; else NULL
    size_t Q;
    int top;
    vfft_real *stage;     //!< the staging, when the stages from fin to 0 store past the cache; else NULL
    int fin;
    size_t rn;            //!< N2: the length of a row, and the row pitch of the caller's planes
    vfft_il2p_fn const *fn;
    vfft_real *const *tab;
    int T;                //!< the workers
    _vfft_grp_barrier_t *bar; //!< where they wait for each other
} _il2d_srow_run_t;

/*! Defined in il/rank3/fftnd_il.h: transforms n planes of a volume, pin apart in `in`, to places pout
 *  apart in `out`, for worker tid. spent: nothing reads the planes of `in` after this. */
static void _ilnd_srow_rows(const struct vfft_ilnd_s *d, int tid, vfft_dir_t dir, const vfft_real *in, size_t pin,
                            vfft_real *out, size_t pout, size_t n, int spent);
/*! Transforms n rows, pin apart in `in`, to rows pout apart in `out`. With the row kernel it is one
 *  call. A 1D plan keeps scratch of its own, so worker tid > 0 runs its clone. In place (in ==
 *  out) is for one thread only: the row plan. The rows of a volume are its planes. */
static inline void _il2d_srow_rowcall(const _il2d_srow_run_t *r, int tid, const vfft_real *in, size_t pin,
                                      vfft_real *out, size_t pout, size_t n)
{
    struct vfft_plan_s *h = r->h, *rp;
    size_t i;
    if (r->w->rk[0])
    {
        r->w->rk[r->dir != VFFT_FORWARD](in, NULL, out, NULL, NULL, NULL, 1, pin, 1, pout, n);
        return;
    }
    if (h->ilnd)
    {
        _ilnd_srow_rows(h->ilnd, tid, r->dir, in, pin, out, pout, n, r->src == r->work || r->src == r->out);
        return;
    }
    rp = in == out ? h->il2d_row : h->il2d_csk_row;
    if (_il2d_rows_mono(rp, r->dir, in, pin, out, pout, n))
        return;
    if (tid > 0)
        rp = h->il2d_cskw[tid - 1];
    for (i = 0; i < n; i++)
        _vfft_exec6((vfft_plan)rp, r->dir, (vfft_real *)(in + 2 * i * pin), NULL, out + 2 * i * pout, NULL);
}
/*! Transforms the rows of the places [p, e). The rows of one block of the last stage are N1 / R rows
 *  apart in the source. On several threads, and from a source that is not in the cache (ahead), the
 *  rows go a few at a time, and the lines of the next ones are fetched while a kernel works; last is
 *  the end of the places of this worker. */
static void _il2d_srow_rows(const _il2d_srow_run_t *r, int tid, size_t p, size_t e, size_t last)
{
    const vfft_il2d_srow_t *w = r->w;
    const size_t rn = r->rn, Rl = (size_t)w->R[w->nst - 1], gap = (size_t)w->L[0] / Rl;
    const size_t row = 2 * rn * sizeof(vfft_real);
    const int ahead = (r->T > 1 || r->stage) && vfft_policy_il2d_fetch_row(row, 1);
    const size_t u = ahead ? vfft_policy_il2d_fetch_rows(row) : Rl;
    while (p < e)
    {
        size_t n = Rl - p % Rl, i;
        if (n > e - p)
            n = e - p;
        if (n > 1 && (size_t)w->natp[p + 1] != (size_t)w->natp[p] + gap)
            n = 1; //! the first row of the block lies behind the others
        if (n > u)
            n = u;
        if (ahead)
            for (i = p + n; i < p + n + u && i < last; i++)
            {
                _il2d_lines_fetch(r->src + 2 * (size_t)w->natp[i] * rn, 2 * rn, 0);
                if (!r->stage) //! the scratch of a part is in the cache already
                    _il2d_lines_fetch(r->work + 2 * (i - r->p0) * r->P, 2 * rn, 1);
            }
        _il2d_srow_rowcall(r, tid, r->src + 2 * (size_t)w->natp[p] * rn, gap * rn, r->work + 2 * (p - r->p0) * r->P, r->P, n);
        p += n;
    }
}
/*! Runs the digits [d0, d0 + nd) of stage s, over the columns [k0, k0 + cnt), on the block that
 *  starts at place p. The last stage of a chain has one digit and no table. ahead: the rows of the
 *  next digit are fetched while a kernel works on this one, where the policy admits it. */
static void _il2d_srow_stage(const _il2d_srow_run_t *r, int s, size_t p, size_t d0, size_t nd, size_t k0, size_t cnt,
                             int ahead)
{
    const vfft_il2d_srow_t *w = r->w;
    const size_t cx = 2 * sizeof(vfft_real);
    const size_t R = (size_t)w->R[s], D = (size_t)w->L[s] / R, P = r->P, at = p - r->p0 + d0;
    const int move = r->out && s == r->top; //! the stage that takes a scratch to the plane
    const int past = r->stage && s <= r->fin;
    const size_t Q = move ? r->Q : P;
    const vfft_real *in = r->work + 2 * (at * P + k0);
    vfft_real *out = move ? r->out + 2 * ((p + d0) * Q + k0) : r->work + 2 * (at * P + k0);
    const vfft_real *tab;
    const vfft_il2p_fn fn = r->fn[s];
    size_t d;
    if (D == 1)
    {
        if (past)
            _il2d_digit_past(fn, in, P, NULL, out, Q, (int)R, cnt, r->stage);
        else
            fn(in, NULL, out, NULL, NULL, NULL, P, 0, Q, 0, cnt);
        return;
    }
    tab = r->tab[s] + d0 * w->rec[s];
    if (past)
    {
        for (d = 0; d < nd; d++)
            _il2d_digit_past(fn, in + 2 * d * P, D * P, tab + d * w->rec[s], out + 2 * d * Q, D * Q, (int)R, cnt, r->stage);
        return;
    }
    ahead = ahead && vfft_policy_il2d_fetch_next((int)R, D * Q * cx, Q * cx, cnt * cx);
    if (P == Q && !ahead)
    {
        fn(in, NULL, out, NULL, tab, NULL, D * P, P, D * Q, nd, cnt);
        return;
    }
    /* One call for each digit: a kernel steps its input and its output by one pitch from a digit to
     * the next, and the two planes have different pitches. */
    for (d = 0; d < nd; d++)
    {
        if (ahead && d + 1 < nd)
        {
            _il2d_group_fetch(r->work, P, k0, cnt, at + d + 1, D, (int)R, !move);
            if (move)
                _il2d_group_fetch(r->out, Q, k0, cnt, p + d0 + d + 1, D, (int)R, 1);
        }
        fn(in + 2 * d * P, NULL, out + 2 * d * Q, NULL, tab + d * w->rec[s], NULL, D * P, P, D * Q, 1, cnt);
    }
}
/*! Runs one block of stage s, which starts at place p: the blocks of the next stage inside it, or
 *  its rows, and then the stage. last: the end of the places of this worker. */
static void _il2d_srow_block(const _il2d_srow_run_t *r, int tid, int s, size_t p, size_t last)
{
    const vfft_il2d_srow_t *w = r->w;
    const size_t D = (size_t)(w->L[s] / w->R[s]);
    int i;
    if (s + 1 < w->nst)
        for (i = 0; i < w->R[s]; i++)
            _il2d_srow_block(r, tid, s + 1, p + (size_t)i * D, last);
    else if (r->src)
        _il2d_srow_rows(r, tid, p, p + (size_t)w->R[s], last);
    _il2d_srow_stage(r, s, p, 0, D, 0, r->rn, 0);
}
/*! Runs one block of stage s, a part of the walk. Past the cache it works in the scratch of the
 *  worker, and stage s, its last one, takes the finished rows to the work plane. */
static void _il2d_srow_part(const _il2d_srow_run_t *r, int tid, int s, size_t p, size_t last)
{
    const vfft_il2d_srow_t *w = r->w;
    _il2d_srow_run_t q;
    if (!w->past)
    {
        _il2d_srow_block(r, tid, s, p, last);
        return;
    }
    q = *r;
    q.work = w->part + (size_t)tid * w->part_n;
    q.P = VFFT_IL2D_SROW_PITCH(r->rn);
    q.p0 = p;
    q.out = r->work;
    q.Q = r->P;
    q.top = q.fin = s;
    q.stage = q.work + w->part_s;
    _il2d_srow_block(&q, tid, s, p, last);
}
//! Runs the stages from s to the one before the cut over the columns [k0, k0 + cnt), depth first.
static void _il2d_srow_join(const _il2d_srow_run_t *r, int s, size_t p, size_t k0, size_t cnt)
{
    const vfft_il2d_srow_t *w = r->w;
    const size_t D = (size_t)(w->L[s] / w->R[s]);
    int i;
    if (s + 1 < w->cut)
        for (i = 0; i < w->R[s]; i++)
            _il2d_srow_join(r, s + 1, p + (size_t)i * D, k0, cnt);
    _il2d_srow_stage(r, s, p, 0, D, k0, cnt, 1);
}
/*! Moves the rows of a plane along the cycles of the map, transforming each on its way: the first
 *  row of a cycle waits in the spare row until its place is free. */
static void _il2d_srow_cycles(const _il2d_srow_run_t *r)
{
    const vfft_il2d_srow_t *w = r->w;
    const size_t rn = r->rn;
    vfft_real *z = r->work;
    int c;
    if (w->nst == 1)
    {
        _il2d_srow_rowcall(r, 0, z, rn, z, rn, (size_t)w->L[0]); //! one stage: every row stays
        return;
    }
    for (c = 0; c < w->ncyc; c++)
    {
        const int p0 = w->cyc[c];
        int p = p0, q = w->natp[p0];
        if (q == p0)
        {
            _il2d_srow_rowcall(r, 0, z + 2 * (size_t)p0 * rn, rn, z + 2 * (size_t)p0 * rn, rn, 1);
            continue;
        }
        _il2d_srow_rowcall(r, 0, z + 2 * (size_t)p0 * rn, rn, w->spare, rn, 1);
        for (; q != p0; p = q, q = w->natp[q])
            _il2d_srow_rowcall(r, 0, z + 2 * (size_t)q * rn, rn, z + 2 * (size_t)p * rn, rn, 1);
        memcpy(z + 2 * (size_t)p * rn, w->spare, 2 * rn * sizeof(vfft_real));
    }
}

//! One worker of a threaded execute.
typedef struct
{
    const _il2d_srow_run_t *r;
    int tid;
} _il2d_srow_arg_t;
//! Waits for the other workers.
static inline void _il2d_srow_sync(const _il2d_srow_run_t *r, int *sense)
{
    _thread_pool_barrier_wait(&r->bar->b, *sense);
    *sense = 1 - *sense;
    // The loads of the next part stay behind the wait; x86 orders the rest.
#if defined(_MSC_VER)
    _ReadWriteBarrier();
#else
    __asm__ __volatile__("" ::: "memory");
#endif
}
//! Runs the share of one worker: its blocks, the wait, and its part of the stages that join them.
static void _il2d_srow_tramp(void *v)
{
    const _il2d_srow_arg_t *a = (const _il2d_srow_arg_t *)v;
    const _il2d_srow_run_t *r = a->r;
    const vfft_il2d_srow_t *w = r->w;
    const size_t N1 = (size_t)w->L[0], T = (size_t)r->T, t = (size_t)a->tid;
    const size_t Lc = w->cut < w->nst ? (size_t)w->L[w->cut] : 1, nb = N1 / Lc; //! the blocks of the workers
    const size_t b0 = nb * t / T, b1 = nb * (t + 1) / T;
    _il2d_srow_run_t j = *r; //! the joining stages of this worker
    int sense = 0, s;
    size_t b;
    if (w->cut == w->nst)
        _il2d_srow_rows(r, a->tid, b0, b1, b1);
    else
        for (b = b0; b < b1; b++)
            _il2d_srow_part(r, a->tid, w->cut, b * Lc, b1 * Lc);
    if (w->past)
    {
        _mm_sfence();
        j.stage = w->part + t * w->part_n + w->part_s;
        j.fin = w->mt == 2 ? 0 : w->cut - 1; //! by columns, the stages before the last one stay in the cache
    }
    _il2d_srow_sync(r, &sense);
    if (w->mt == 2)
    {
        const int team = _il2d_lanes_team(r->rn, r->T);
        const size_t k0 = _il2d_lanes_cut(r->rn, team, a->tid), k1 = _il2d_lanes_cut(r->rn, team, a->tid + 1);
        if (k0 < k1)
            _il2d_srow_join(&j, 0, 0, k0, k1 - k0);
        if (w->past)
            _mm_sfence();
        return;
    }
    for (s = w->cut - 1; s >= 0; s--)
    {
        const size_t D = (size_t)(w->L[s] / w->R[s]), d0 = D * t / T, nd = D * (t + 1) / T - d0;
        if (nd)
            for (b = 0; b < N1 / (size_t)w->L[s]; b++)
                _il2d_srow_stage(&j, s, b * (size_t)w->L[s], d0, nd, 0, r->rn, 1);
        if (w->past)
            _mm_sfence();
        if (s > 0)
            _il2d_srow_sync(r, &sense);
    }
}

/*! Sets up one execute on one thread: the planes, and the kernels and tables of the direction. In
 *  place, a walk with a scratch plane works there, and stage 0 stores to the plane. */
static void _il2d_srow_begin(struct vfft_plan_s *h, vfft_dir_t dir, const vfft_real *src, vfft_real *dst, _il2d_srow_run_t *r)
{
    const vfft_il2d_srow_t *w = h->il2d_srow;
    const int bwd = dir != VFFT_FORWARD;
    r->h = h;
    r->w = w;
    r->dir = dir;
    r->src = src;
    r->work = dst;
    r->P = r->Q = r->rn = (size_t)h->N2;
    r->p0 = 0;
    r->out = r->stage = NULL;
    r->top = r->fin = 0;
    r->fn = bwd ? w->b : w->f;
    r->tab = bwd ? w->tb : w->tf;
    r->T = 1;
    r->bar = w->bar;
    if (src == dst && w->scr)
    {
        r->work = w->scr;
        r->P = VFFT_IL2D_SROW_PITCH(r->rn);
        r->out = dst;
    }
}
/*!
 * @brief Runs the plan. Equal planes are the in-place transform, whatever the placement of the plan.
 *
 * @param h    the plan, with its walk in il2d_srow
 * @param dir  the direction
 * @param src  the source plane
 * @param dst  the destination plane
 */
static void _il2d_srow_exec(struct vfft_plan_s *h, vfft_dir_t dir, const vfft_real *src, vfft_real *dst)
{
    const vfft_il2d_srow_t *w = h->il2d_srow;
    const int ip = src == dst;
    _il2d_srow_run_t r;
    //! A chain of one stage with a row kernel: two kernel calls.
    if (w->nst == 1 && w->rk[0] && !w->mt && !w->past && !(ip && w->scr))
    {
        const int bwd = dir != VFFT_FORWARD;
        const size_t rn = (size_t)h->N2;
        w->rk[bwd](src, NULL, dst, NULL, NULL, NULL, 1, rn, 1, rn, (size_t)w->L[0]);
        (bwd ? w->b : w->f)[0](dst, NULL, dst, NULL, NULL, NULL, rn, 0, rn, 0, rn);
        return;
    }
    _il2d_srow_begin(h, dir, src, dst, &r);
    if (w->mt && (!ip || w->scr))
    {
        int T = thread_pool_workers_for(h->nthreads);
        if (T > 1 && !w->rk[0] && h->il2d_cskw_n < T - 1)
            T = 1; //! without the clones of the row transform
        if (T > 1 || w->past)
        {
            _il2d_srow_arg_t a[THREAD_POOL_MAX_DISPATCH];
            int t;
            if (T < 1)
                T = 1;
            r.T = T;
            _thread_pool_barrier_init(&r.bar->b, T);
            for (t = 0; t < T; t++)
            {
                a[t].r = &r;
                a[t].tid = t;
            }
            if (T == 1)
            {
                _il2d_srow_tramp(&a[0]);
                return;
            }
            thread_pool_run(T, _il2d_srow_tramp, a, sizeof a[0]);
            _vfft_il2d_col_mt_count++; //! counted as a threaded pass
            return;
        }
    }
    if (w->past && !w->mt) //! one part: the whole plane
    {
        _il2d_srow_part(&r, 0, 0, 0, (size_t)w->L[0]);
        _mm_sfence();
        return;
    }
    if (ip && !w->scr)
    {
        _il2d_srow_cycles(&r);
        r.src = NULL;
    }
    _il2d_srow_block(&r, 0, 0, 0, (size_t)w->L[0]);
}
/*! Runs the share of one member of a group: G threads of a running hand-out that run the plan together,
 *  with the barrier of the group. For a plan with a cut, created for G threads (the groups of a batch,
 *  il/rank2/plane_queue.h). One buffer without a scratch plane cannot be shared out: one member
 *  runs the walk along the cycles. */
static void _il2d_srow_group(struct vfft_plan_s *h, vfft_dir_t dir, const vfft_real *src, vfft_real *dst, int member, int G,
                             _vfft_grp_barrier_t *bar)
{
    _il2d_srow_run_t r;
    _il2d_srow_arg_t a;
    if (src == dst && !h->il2d_srow->scr)
    {
        if (member == 0)
            _il2d_srow_exec(h, dir, src, dst);
        return;
    }
    _il2d_srow_begin(h, dir, src, dst, &r);
    r.T = G;
    r.bar = bar;
    a.r = &r;
    a.tid = member;
    _il2d_srow_tramp(&a);
}

//! Frees a walk, with its scratch.
static void _il2d_srow_free(vfft_il2d_srow_t *w)
{
    int s;
    if (!w)
        return;
    for (s = 0; s < 8; s++)
    {
        vfft_aligned_free(w->tf[s]);
        if (w->tb[s] != w->tf[s])
            vfft_aligned_free(w->tb[s]);
    }
    free(w->natp);
    free(w->cyc);
    vfft_aligned_free(w->spare);
    vfft_aligned_free(w->scr);
    vfft_aligned_free(w->part);
    vfft_aligned_free(w->bar);
    free(w);
}
/*! Sizes the scratch of a worker for the parts of a walk that stores past the cache: the rows of a
 *  part, and then the staging. Returns the reals of all T workers. */
static size_t _il2d_srow_part_size(vfft_il2d_srow_t *w, size_t rn, int T)
{
    w->part_s = 2 * (size_t)w->L[w->mt ? w->cut : 0] * VFFT_IL2D_SROW_PITCH(rn);
    w->part_n = (w->part_s + _il2d_past_cap() + 1023) & ~(size_t)1023; //! whole pages, so that two workers meet in one at most
    return (size_t)T * w->part_n;
}
/*! Builds the table of stage s: one for each direction, or one for both where the digits are signed.
 *  Returns 0 when memory runs out. */
static int _il2d_srow_table(vfft_il2d_srow_t *w, int s)
{
    const int R[2] = {w->R[s], w->L[s] / w->R[s]}; //! the stage, and all that comes after it as one more
    vfft_real *f[2], *b[2];
    int L[2];
    if (w->sgn[s])
    {
        w->tf[s] = w->tb[s] = vfft_fcp_column_table(w->L[s], w->R[s], &w->rec[s]);
        return w->tf[s] != NULL;
    }
    if (_il2d_build_tables(w->L[s], 2, R, L, f, b))
        return 0;
    w->tf[s] = f[0];
    w->tb[s] = b[0];
    w->rec[s] = (size_t)(w->R[s] - 1) * VFFT_IL_T2CREC;
    return 1;
}
/*! Fills the map of a chain whose stages may have signed digits (sgn): the natural row of each place. Digit d
 *  of stage s stands d D places into its block, D rows for each digit. In the natural row it counts N1 / L rows,
 *  the product of the radices before the stage. A signed digit above R / 2 is the one R below it. */
static void _il2d_signed_rows(int N1, int nst, const int *R, const int *L, const int *sgn, int *natp)
{
    int s, d, p;
    natp[0] = 0;
    for (s = nst - 1; s >= 0; s--)
    {
        const int D = L[s] / R[s], W = N1 / L[s];
        for (d = 1; d < R[s]; d++)
        {
            const int step = sgn[s] && 2 * d > R[s] ? N1 - (R[s] - d) * W : d * W;
            for (p = 0; p < D; p++)
                natp[d * D + p] = (natp[p] + step) % N1;
        }
    }
}
/*! Builds the walk of one chain for the plan; its form is one thread, along the cycles in place.
 *  Returns NULL when a stage has no kernel, or when memory runs out. */
static vfft_il2d_srow_t *_il2d_srow_build(const struct vfft_plan_s *h, const int *R, int nst)
{
    const int N1 = h->N;
    vfft_il2d_srow_t *w;
    int s, p, ok = 1;
    char *seen;
    if (nst < 1 || nst > 8)
        return NULL;
    w = (vfft_il2d_srow_t *)vfft_plain_calloc(1, sizeof *w);
    if (!w)
        return NULL;
    w->nst = nst;
    for (s = 0; s < nst; s++)
    {
        const int end = s == nst - 1;
        w->R[s] = R[s];
        w->L[s] = s ? w->L[s - 1] / R[s - 1] : N1;
        w->f[s] = end ? vfft_il2p_n1c_fn(R[s], 0) : vfft_il2p_signed_col_fn(R[s], 0);
        w->b[s] = end ? vfft_il2p_n1c_fn(R[s], 1) : vfft_il2p_signed_col_fn(R[s], 1);
        w->sgn[s] = !end && w->f[s];
        if (!end && !w->f[s])
        {
            w->f[s] = vfft_il2p_t2cp_col_fn(R[s]);
            w->b[s] = vfft_il2p_t2c_fn(R[s], 1);
        }
        ok = ok && w->f[s] && w->b[s];
    }
    if (h->il2d_rowb_f && h->il2d_rowb_b)
    {
        w->rk[0] = h->il2d_rowb_f;
        w->rk[1] = h->il2d_rowb_b;
    }
    ok = ok && (w->rk[0] || h->il2d_csk_row || h->ilnd);
    if (!ok)
    {
        _il2d_srow_free(w);
        return NULL;
    }
    for (s = 0; ok && s < nst - 1; s++)
        ok = _il2d_srow_table(w, s);
    w->natp = (int *)vfft_plain_malloc((size_t)N1 * sizeof(int));
    w->cyc = (int *)vfft_plain_malloc((size_t)N1 * sizeof(int));
    w->spare = (vfft_real *)vfft_aligned_alloc(2 * (size_t)h->N2 * sizeof(vfft_real));
    w->bar = (_vfft_grp_barrier_t *)vfft_aligned_alloc(sizeof *w->bar);
    seen = (char *)vfft_plain_calloc((size_t)N1, 1);
    if (!ok || !w->natp || !w->cyc || !w->spare || !w->bar || !seen)
    {
        free(seen);
        _il2d_srow_free(w);
        return NULL;
    }
    _il2d_signed_rows(N1, nst, w->R, w->L, w->sgn, w->natp);
    for (p = 0; p < N1; p++)
        if (!seen[p])
        {
            int q = p;
            w->cyc[w->ncyc++] = p;
            do
            {
                seen[q] = 1;
                q = w->natp[q];
            } while (q != p);
        }
    free(seen);
    return w;
}
//! Tells whether two plans run the same walk: the same chain in the same form.
static int _il2d_srow_same(const vfft_il2d_srow_t *a, const vfft_il2d_srow_t *b)
{
    if (!a || !b)
        return a == b;
    return a->nst == b->nst && !memcmp(a->R, b->R, (size_t)a->nst * sizeof(int)) && !a->scr == !b->scr && a->mt == b->mt &&
           a->cut == b->cut && a->past == b->past && a->rk[0] == b->rk[0];
}

/*! Tells whether a form runs on T threads. Every worker of the rows and blocks has some, or half of
 *  the workers at least; a cut after the last stage leaves one block for each row, and needs no
 *  more. Then either every joining stage has a digit for each worker, or the columns give two ranges
 *  at least. Past the cache: the L2 holds a part, and one thread may cut the chain too. */
static int _il2d_srow_form_ok(const vfft_il2d_srow_t *w, size_t rn, int T, int mt, int cut, int past)
{
    int s;
    if (past && ((mt && cut >= w->nst) || !vfft_policy_fits_l2_lanes((size_t)w->L[mt ? cut : 0], VFFT_IL2D_SROW_PITCH(rn))))
        return 0;
    if (!mt)
        return 1;
    if ((T < 2 && !(past && mt == 1)) || cut < 1 || cut > w->nst || (mt == 1 && cut == w->nst))
        return 0;
    if (cut < w->nst && 2 * (w->L[0] / w->L[cut]) < T)
        return 0;
    if (mt == 2)
        return _il2d_lanes_team(rn, T) >= 2;
    for (s = 0; s < cut; s++)
        if (w->L[s] / w->R[s] < T)
            return 0;
    return 1;
}
//! Writes the text of a walk in one of its forms: the token of the plan's row.
static void _il2d_srow_text(const vfft_il2d_srow_t *w, int ip, int scr, int mt, int cut, int past, char *b, size_t cap)
{
    size_t n = 0;
    int s;
    if (!w)
    {
        snprintf(b, cap, "0");
        return;
    }
    for (s = 0; s < w->nst && n < cap; s++)
        n += (size_t)snprintf(b + n, cap - n, "%s%d", s ? "." : "", w->R[s]);
    if (n < cap && mt)
        snprintf(b + n, cap - n, "/%c%d%s", mt == 2 ? 'l' : 'd', cut, past ? "p" : "");
    else if (n < cap && past)
        snprintf(b + n, cap - n, "/p");
    else if (n < cap && ip)
        snprintf(b + n, cap - n, "/%c", scr ? 's' : 'c');
}
/*! Builds the walk that a text names, for the plan as it stands. Returns NULL for a text that is no
 *  chain of N1, that _il2d_srow_text would write otherwise, or whose form does not run at the plan's
 *  placement and thread count; and when memory runs out. */
static vfft_il2d_srow_t *_il2d_srow_parse(struct vfft_plan_s *h, const char *text)
{
    const char *t = text;
    char own[64];
    const int T = h->nthreads > 1 ? h->nthreads : 1, ip = h->placement == VFFT_INPLACE;
    int R[8], n = 0, mt = 0, cut = 0, scr = 0, past = 0;
    long prod = 1;
    vfft_il2d_srow_t *w;
    while (*t >= '0' && *t <= '9' && n < 8)
    {
        char *e;
        const long v = strtol(t, &e, 10);
        if (v < 2 || v > 64 || prod > h->N)
            return NULL;
        R[n++] = (int)v;
        prod *= v;
        t = e;
        if (*t != '.')
            break;
        t++;
    }
    if (!n || prod != h->N)
        return NULL;
    if (*t == '/')
    {
        t++;
        if (*t == 'd' || *t == 'l')
        {
            char *e;
            mt = *t == 'l' ? 2 : 1;
            cut = (int)strtol(t + 1, &e, 10);
            past = *e == 'p';
        }
        else if (*t == 's')
            scr = 1;
        else if (*t == 'p')
            past = 1;
        else if (*t != 'c')
            return NULL;
    }
    w = _il2d_srow_build(h, R, n);
    if (!w)
        return NULL;
    _il2d_srow_text(w, ip, scr, mt, cut, past, own, sizeof own);
    if (strcmp(own, text) || !_il2d_srow_form_ok(w, (size_t)h->N2, T, mt, cut, past))
    {
        _il2d_srow_free(w);
        return NULL;
    }
    w->mt = mt;
    w->cut = cut;
    w->past = past;
    if (past)
    {
        const size_t n_all = _il2d_srow_part_size(w, (size_t)h->N2, mt ? T : 1);
        w->part = (vfft_real *)vfft_aligned_alloc(n_all * sizeof(vfft_real));
        if (!w->part)
        {
            _il2d_srow_free(w);
            return NULL;
        }
    }
    if (ip && (mt || scr))
    {
        w->scr = (vfft_real *)vfft_aligned_alloc(2 * (size_t)h->N * VFFT_IL2D_SROW_PITCH(h->N2) * sizeof(vfft_real));
        if (!w->scr)
        {
            _il2d_srow_free(w);
            return NULL;
        }
    }
    return w;
}

//! One candidate of the race: a walk in one form, or the walk that the plan has (w NULL).
typedef struct
{
    struct vfft_plan_s *h;
    vfft_il2d_srow_t *w;
    vfft_real *scr;  //!< in place: the scratch plane of the race, or NULL for the cycles
    vfft_real *part; //!< the scratches of the parts, for the forms that store past the cache
    int mt, cut, past;
    vfft_real *z[2]; //!< the source and the destination; in place both are the one
    size_t np, PN;   //!< the planes that each of them holds, and the values of a plane
    size_t *turn;    //!< the runs of all candidates so far
    char name[48];
} _il2d_srow_arm_t;
/*! The candidate: puts its walk on the plan, and runs one forward execute. A plan of its own: out
 *  of place the two planes change parts from run to run, so the input of a transform is a plane that
 *  was just written, not one that stays unchanged in the caches of the workers from the run before.
 *  The plane of a volume or of a batch that the caches do not hold: every run takes the next plane. */
static void _il2d_arm_srow(void *v)
{
    _il2d_srow_arm_t *a = (_il2d_srow_arm_t *)v;
    const size_t t = (*a->turn)++, off = a->np > 1 ? 2 * (t % a->np) * a->PN : 0;
    const int from = a->np > 1 ? 0 : (int)(t & 1);
    if (a->w)
    {
        a->w->scr = a->scr;
        a->w->mt = a->mt;
        a->w->cut = a->cut;
        a->w->past = a->past;
        a->w->part = a->past ? a->part : NULL;
        if (a->past)
            (void)_il2d_srow_part_size(a->w, (size_t)a->h->N2, 1);
    }
    a->h->il2d_srow = a->w;
    _vfft_exec6((vfft_plan)a->h, VFFT_FORWARD, a->z[from] + off, NULL, a->z[from ^ 1] + off, NULL);
}
#define VFFT_IL2D_SROW_FORMS 24 //!< the most forms of one chain that are timed
#define VFFT_IL2D_SROW_FINAL 8  //!< the most walks in the final
/*!
 * @brief Races the walk against the one that the plan has, on the whole forward transform.
 *
 * Every chain of the pool whose stages have kernels is timed first, in all its forms. The ones
 * within a third of the best, eight at most, then run against the walk of the plan: the minimum
 * of 7 alternated samples of about 1 ms, with an untimed run before each.
 *
 * Where the caches do not hold the data (vfft_policy_il2d_part_rows_cached), the forms that store
 * past the cache take part, and a plane of a volume or of a batch is raced as one of many
 * (vfft_policy_il2d_cold_planes).
 *
 * @param h     the plan, complete with the walk that it has
 * @param text  receives the choice, as the row of the plan records it
 * @param cap   the size of text
 * @return the walk that won, in its form; NULL when the walk of the plan stays. text is empty where
 *         memory ran out for a candidate: the plan runs what won among the others, and the next
 *         create races them all
 */
static vfft_il2d_srow_t *_il2d_srow_race(struct vfft_plan_s *h, char *text, size_t cap)
{
    //! Static, to keep the pool off the stack: a create runs on one thread.
    static int cand[VFFT_IL2D_POOL_MAX][8], lens[VFFT_IL2D_POOL_MAX];
    const int N1 = h->N, T = h->nthreads > 1 ? h->nthreads : 1, ip = h->placement == VFFT_INPLACE;
    const size_t rn = (size_t)h->N2, PN = (size_t)N1 * rn;
    const size_t SB = 2 * (size_t)N1 * VFFT_IL2D_SROW_PITCH(rn) * sizeof(vfft_real);
    const int big = VFFT_POLICY_IL_PAST && !vfft_policy_il2d_part_rows_cached(N1, (long long)rn, _il2d_part_planes, _il2d_part_again);
    const size_t np = big && _il2d_part_planes > 1 ? vfft_policy_il2d_cold_planes((ip ? 1 : 2) * PN * VFFT_CX_BYTES, _il2d_part_planes) : 1;
    //! The scratches of the parts: none is larger than the L2, nor than the plane.
    const size_t part1 = SB < (size_t)vfft_cpu_l2_bytes() ? SB : (size_t)vfft_cpu_l2_bytes();
    const size_t PB = (size_t)T * (part1 + (_il2d_past_cap() + 1024) * sizeof(vfft_real));
    struct { int c, mt, cut, scr, past; double ns; } top[VFFT_IL2D_SROW_FINAL];
    vfft_il2d_srow_t *fw[VFFT_IL2D_SROW_FINAL + 1], *won = NULL;
    _il2d_srow_arm_t a[VFFT_IL2D_SROW_FORMS + 1];
    vfft_race_arm_t arms[VFFT_IL2D_SROW_FORMS + 1];
    double ns[VFFT_IL2D_SROW_FORMS + 1];
    vfft_real *z = NULL, *zo = NULL, *zseed = NULL, *scr = NULL, *part = NULL;
    _il2d_ip_reset_t zrs;
    int cur[8], ncand = 0, dropped = 0, ntop = 0, built = 0, i, k, reps, once, win = 0;
    const int lay = ip && np == 1; //!< 1: the plane is laid again before every sample
    const double t0 = vfft_now_ns();
    double slow;
    size_t q, turn = 0;
    text[0] = '\0';
    memset(fw, 0, sizeof fw);
    memset(&zrs, 0, sizeof zrs);
    _il2d_enum_rec(N1, 0, cur, cand, lens, &ncand, &dropped);
    z = (vfft_real *)vfft_aligned_alloc(2 * np * PN * sizeof(vfft_real));
    zo = ip ? z : (vfft_real *)vfft_aligned_alloc(2 * np * PN * sizeof(vfft_real));
    if (lay)
        zseed = (vfft_real *)vfft_aligned_alloc(2 * PN * sizeof(vfft_real));
    if (ip)
        scr = (vfft_real *)vfft_aligned_alloc(SB);
    if (big)
        part = (vfft_real *)vfft_aligned_alloc(PB);
    if (!z || !zo || (lay && !zseed) || (ip && !scr) || (big && !part))
        goto done;
    for (q = 0; q < 2 * np * PN; q++)
        z[q] = 1.0 + 1e-6 * (double)(q & 1023);
    if (zo != z && np > 1)
        memset(zo, 0, 2 * np * PN * sizeof(vfft_real)); //! no candidate meets its pages first
    if (lay)
    {
        memcpy(zseed, z, 2 * PN * sizeof(vfft_real));
        zrs.p = z;
        zrs.seed = zseed;
        zrs.n = 2 * PN;
    }
    memset(a, 0, sizeof a);
    for (k = 0; k <= VFFT_IL2D_SROW_FORMS; k++)
    {
        a[k].h = h;
        a[k].z[0] = z;
        a[k].z[1] = zo;
        a[k].np = np;
        a[k].PN = PN;
        a[k].part = part;
        a[k].turn = &turn;
        arms[k].name = a[k].name;
        arms[k].run = _il2d_arm_srow;
        arms[k].ctx = &a[k];
    }
    //! The runs of a sample of the first round, from the walk that the plan has: some 0.2 ms.
    reps = _il2d_race_reps_ns(_il2d_arm_srow, &a[0], 0.0, 2.0e5);
    //! A run beyond 2 ms is a sample by itself, and passes over more than the caches hold: one is
    //! enough to order the chains, which are more than a hundred for a long column.
    slow = reps == 1 ? vfft_now_ns() : 0.0;
    if (reps == 1)
        _il2d_arm_srow(&a[0]);
    once = reps == 1 && vfft_now_ns() - slow > 2.0e6;
    for (i = 0; i < ncand; i++)
    {
        const vfft_race_proto_t proto = {once ? 1 : 2, reps, VFFT_RACE_MIN, !once, 0, lay ? _il2d_ip_reset : NULL, lay ? &zrs : NULL, 0, 1};
        vfft_il2d_srow_t *w = _il2d_srow_build(h, cand[i], lens[i]);
        int n = 0, mt, cut, past;
        if (!w)
            continue;
        built++;
        for (past = 0; past <= big; past++)
            for (mt = 0; mt <= (T > 1 ? 2 : past); mt++)
                //! Without a cut, in place: the cycles (cut 0 here), the scratch (cut 1 here).
                for (cut = mt ? 1 : 0; cut <= (mt ? w->nst : ip && !past); cut++)
                {
                    if (n >= VFFT_IL2D_SROW_FORMS || !_il2d_srow_form_ok(w, rn, T, mt, mt ? cut : 0, past))
                        continue;
                    a[n].w = w;
                    a[n].mt = mt;
                    a[n].cut = mt ? cut : 0;
                    a[n].past = past;
                    a[n].scr = ip && (mt || cut) ? scr : NULL;
                    _il2d_srow_text(w, ip, a[n].scr != NULL, mt, a[n].cut, past, a[n].name, sizeof a[n].name);
                    n++;
                }
        vfft_race_run(&proto, arms, n, ns);
        //! The best walks of all chains so far, in the order of their times.
        for (k = 0; k < n; k++)
        {
            int at = ntop < VFFT_IL2D_SROW_FINAL ? ntop++ : VFFT_IL2D_SROW_FINAL;
            for (; at > 0 && ns[k] < top[at - 1].ns; at--)
                if (at < VFFT_IL2D_SROW_FINAL)
                    top[at] = top[at - 1];
            if (at < VFFT_IL2D_SROW_FINAL)
            {
                top[at].c = i;
                top[at].mt = a[k].mt;
                top[at].cut = a[k].cut;
                top[at].past = a[k].past;
                top[at].scr = a[k].scr != NULL;
                top[at].ns = ns[k];
            }
        }
        h->il2d_srow = NULL;
        w->scr = w->part = NULL; //! the race's own
        _il2d_srow_free(w);
    }
    //! The final: arm 0 is the walk that the plan has.
    a[0].w = NULL;
    a[0].scr = NULL;
    a[0].mt = a[0].cut = a[0].past = 0;
    snprintf(a[0].name, sizeof a[0].name, "0");
    for (k = 0, i = 1; k < ntop && 3.0 * top[k].ns <= 4.0 * top[0].ns; k++)
    {
        fw[i] = _il2d_srow_build(h, cand[top[k].c], lens[top[k].c]);
        if (!fw[i])
            continue;
        a[i].w = fw[i];
        a[i].mt = top[k].mt;
        a[i].cut = top[k].cut;
        a[i].past = top[k].past;
        a[i].scr = top[k].scr ? scr : NULL;
        _il2d_srow_text(fw[i], ip, top[k].scr, top[k].mt, top[k].cut, top[k].past, a[i].name, sizeof a[i].name);
        i++;
    }
    if (i > 1)
    {
        const int n = i;
        vfft_race_proto_t proto = {7, 1, VFFT_RACE_MIN, 1, 2, lay ? _il2d_ip_reset : NULL, lay ? &zrs : NULL, T > 1 ? 0 : 1, 1};
        for (k = 0; k < n; k++)
        {
            const int r2 = _il2d_race_reps_ns(_il2d_arm_srow, &a[k], 0.0, VFFT_IL2D_MT_SAMPLE_NS);
            if (r2 > proto.reps)
                proto.reps = r2; //! about 1 ms of the fastest candidate
        }
        vfft_race_run(&proto, arms, n, ns);
        for (k = 1; k < n; k++)
            if (ns[k] < ns[win])
                win = k;
        if (getenv("VFFT_IL2D_LOG"))
        {
            fprintf(stderr, "[il2d] rows first, scrambled, %dx%d T=%d %s, %zu plane(s): %d chain(s), %.1f s:", N1, h->N2, T,
                    ip ? "in place" : "out of place", np, built, (vfft_now_ns() - t0) / 1e9);
            for (k = 0; k < n; k++)
                fprintf(stderr, " %s=%.0f%s", a[k].name, ns[k], k == win ? "*" : "");
            fprintf(stderr, "\n");
        }
    }
    snprintf(text, cap, "%s", a[win].name);
    if (win)
    {
        won = fw[win];
        fw[win] = NULL;
        won->mt = a[win].mt;
        won->cut = a[win].cut;
        won->past = a[win].past;
        won->scr = a[win].scr;
        if (a[win].scr)
            scr = NULL; //! the walk owns it now
        won->part = NULL;
        if (won->past) //! of the size that this walk needs, not of the largest
        {
            won->part = (vfft_real *)vfft_aligned_alloc(_il2d_srow_part_size(won, rn, won->mt ? T : 1) * sizeof(vfft_real));
            if (!won->part)
            {
                _il2d_srow_free(won);
                won = NULL;
            }
        }
    }
    if (vfft_alloc_failed())
        text[0] = '\0';
done:
    h->il2d_srow = NULL;
    for (k = 1; k <= VFFT_IL2D_SROW_FINAL; k++)
        if (fw[k])
        {
            fw[k]->scr = fw[k]->part = NULL;
            _il2d_srow_free(fw[k]);
        }
    if (zo != z)
        vfft_aligned_free(zo);
    vfft_aligned_free(z);
    vfft_aligned_free(zseed);
    vfft_aligned_free(scr);
    vfft_aligned_free(part);
    return won;
}

/*! Tells whether a request takes part: a complex plane in natural order whose columns have a chain
 *  of stages. The child plan of a four-step stays out: its twiddle goes between the columns and the
 *  rows, in the row order of its chain. */
static int _il2d_srow_admits(int N1, int N2, int ord, int blu)
{
    return VFFT_POLICY_IL2D_SROW && ord == VW2_ORD_NAT && !blu && !_k1fs_child_is(N1, N2);
}
//! Tells whether the environment names another walk of the plan, which then stays.
static int _il2d_srow_pinned_off(void)
{
    static const char *const other[] = { "VFFT_IL2D_CHAIN", "VFFT_IL2D_WL",  "VFFT_IL2D_CSK",   "VFFT_IL2D_ROWOOP",
                                         "VFFT_IL2D_TFUSE", "VFFT_IL2D_RFW", "VFFT_IL2D_MTARM", "VFFT_IL2D_NO_COLMT" };
    size_t i;
    for (i = 0; i < sizeof other / sizeof other[0]; i++)
        if (vfft_dev_switch(other[i]))
            return 1;
    return 0;
}
//! Reads the choice of this walk on the row of the plan; NULL when the row holds none.
static const char *_il2d_srow_banked(const struct vfft_wisdom_s *W, const vfft_cfg_t *cfg, int N1, int N2, int ord, int T)
{
    if (!W || W->vw2_off_2d || cfg->recalibrate)
        return NULL;
    return vw2_2d_il_tok_gets(&W->vw2, N1, N2, ord, T, "srow", _il2d_ip_row(cfg));
}
/*! Tells whether the walk is chosen already, by the environment or by the row of the plan: the create
 *  then builds what it runs, and nothing for the other walks alone. */
static int _il2d_srow_named(const struct vfft_wisdom_s *W, const vfft_cfg_t *cfg, int N1, int N2, int ord, int T)
{
    const char *e = vfft_dev_switch("VFFT_IL2D_SROW");
    const char *t = e ? e : _il2d_srow_pinned_off() ? NULL : _il2d_srow_banked(W, cfg, N1, N2, ord, T);
    return t && strcmp(t, "0");
}
//! Tells whether the walk takes part in a race that this create runs.
static int _il2d_srow_open(const struct vfft_wisdom_s *W, const vfft_cfg_t *cfg, int N1, int N2, int ord, int T)
{
    return !vfft_dev_switch("VFFT_IL2D_SROW") && !_il2d_srow_pinned_off() && W && !W->vw2_off_2d &&
           !_il2d_srow_banked(W, cfg, N1, N2, ord, T);
}
/*!
 * @brief Settles whether the plan runs this walk: by the environment, by its row, or by the race,
 *        which it records. The last choice of the create that concerns the walk.
 *
 * The plan that runs it frees what only the other walks use: their scratch planes and the clones of
 * the in-place row plan. The plan that does not frees the out-of-place 1D plan of N2, unless its
 * own walk runs it.
 *
 * After a failed allocation of the create nothing is raced: a walk, or a clone for it, may be missing
 * for want of memory only. The walk that the row names runs, and the row stays as it is.
 *
 * @param h    the plan, complete with the walk that it has
 * @param W    the wisdom bundle
 * @param cfg  the request
 * @param ord  the order of the request, as the store keys it
 */
static void _il2d_srow_settle(struct vfft_plan_s *h, struct vfft_wisdom_s *W, const vfft_cfg_t *cfg, int ord)
{
    const int N1 = h->N, N2 = h->N2, T = h->nthreads > 1 ? h->nthreads : 1;
    const char *e = vfft_dev_switch("VFFT_IL2D_SROW");
    const int rowp = !h->il2d_rowb_f && h->il2d_csk_row; //! the rows run through the 1D plan
    vfft_il2d_srow_t *w = NULL;
    char text[64];
    if (rowp && T > 1 && h->il2d_cskw_n < T - 1) //! a clone of it for each worker, before anything runs
        (void)_il2d_clone_set(h->il2d_csk_row, h->il2d_cskS, cfg, N2, VFFT_OUTOFPLACE, T, &h->il2d_cskw, &h->il2d_cskw_n, "csk row");
    if (e)
    {
        w = _il2d_srow_parse(h, e);
        if (!w && atoi(e) > 0)
            _vfft_warn("VFFT_IL2D_SROW=\"%s\" does not run at %dx%d, T=%d -- ignored", e, N1, N2, T);
    }
    else if (W && !W->vw2_off_2d && !_il2d_srow_pinned_off())
    {
        const char *t = _il2d_srow_banked(W, cfg, N1, N2, ord, T);
        const int other = t && !strcmp(t, "0"); //! another walk is faster
        if (t && !other)
            w = _il2d_srow_parse(h, t);
        if (!w && !other && !vfft_alloc_failed() &&
            !vfft_replay_refuse("the walk of the 2D row c2c n=%dx%d T=%d: the row holds no choice that runs (srow=)", N1, N2, T))
        {
            w = _il2d_srow_race(h, text, sizeof text);
            if (text[0] && vw2_2d_il_tok_sets(&W->vw2, N1, N2, ord, T, "srow", text, _il2d_ip_row(cfg)) == 0)
                _vw2_persist(W, cfg);
        }
    }
    h->il2d_srow = w;
    if (w)
    {
        vfft_aligned_free(h->il2d_col.natscr);
        h->il2d_col.natscr = NULL;
        _il2d_stage_free(h->il2d_col.natstage);
        h->il2d_col.natstage = NULL;
        _il2d_nat_sscr_free(&h->il2d_col);
        vfft_aligned_free(h->il2d_csk_scr);
        h->il2d_csk_scr = NULL;
        _il2d_clone_set_drop(&h->il2d_roww, &h->il2d_roww_n);
        _il2d_clone_set_drop(&h->il2d_turnw, &h->il2d_turnw_n);
    }
    //! The clones and the 1D plan that nothing runs.
    if (h->il2d_cskw && !(w ? w->mt && !w->rk[0] : h->il2d_csk && !h->il2d_rowb && !h->il2d_rowb2))
        _il2d_clone_set_drop(&h->il2d_cskw, &h->il2d_cskw_n);
    if (h->il2d_csk_row && !(w ? !w->rk[0] : h->il2d_csk_scr || h->il2d_rfw > 0))
    {
        vfft_destroy(h->il2d_csk_row);
        h->il2d_csk_row = NULL;
        vfft_child_store_free(h->il2d_cskS);
        h->il2d_cskS = NULL;
    }
}

#endif // VFFT_TRANSFORMS_FFT2D_IL2D_SROW_H
