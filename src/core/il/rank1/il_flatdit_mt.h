/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/*!
 * @file il_flatdit_mt.h
 * @brief The flat chain on several threads.
 *
 * Every stage of the lists of calls (il/rank1/il_flatdit.h) is a set of independent units:
 * the columns of stage 0, the blocks of a stage with long runs, the groups of a stage with
 * short runs. The tiled stages are, besides, independent from tile to tile. Two forms follow
 * from that. Both only restrict the loops of the lists of calls: the same kernels, the same
 * tables and the same sequence for each element, so the output equals that of the serial
 * run bit for bit.
 * @verbatim
 *   1  blocks   every stage is shared among the workers by units, one hand-out for each
 *               stage, in the sequence of the list. It needs no tile width.
 *   2  tiles    the stages before the tiled ones are shared by units; then one hand-out in
 *               which each worker takes a range of tiles, and runs all the tiled stages on
 *               each of its tiles; then the stages after them are shared by units. The
 *               backward transform of scrambled order tiles its first transposed records
 *               in the same way. It needs a tile width, and at least two tiles.
 * @endverbatim
 * The records of the workers are built with the plan (vfft_ilfd_mt_bind): one record for
 * each list, stage and worker, with the counts of the worker's range of units and the steps
 * of one unit. _ilfd_call runs such a record with the start of the range in the place of
 * the tile number, so an execute only hands out records. The workers share the work plane of
 * the plan, where they write separate units, and the tables, which are only read: nothing
 * is copied for a worker.
 *
 * Serial, blocks, or tiles at a width: the choice is measured at the thread count of the
 * plan (vfft_ilfd_mt_race). Every tile width that the chain offers is a candidate, because
 * the width that wins on one thread need not win on several. The choice is recorded on the
 * row of that thread count, as il_mt (the form) and il_mt_tw (the tile width of the form
 * with tiles), and it serves only at its own thread count. The environment variable
 * VFFT_ILFD_MT=0|1|2 sets the form for an experiment, and records nothing.
 *
 * vfft.c includes this file after il/rank1/il_flatdit.h, common/support/threads.h and
 * common/support/race.h. It knows no plan handle and no store: the replay and the race of a
 * create are in il/rank1/k1_commit.h.
 */
#ifndef VFFT_IL_FLATDIT_MT_H
#define VFFT_IL_FLATDIT_MT_H

extern long _vfft_ilfd_mt_count; //!< defined in vfft.c: counts the threaded runs

//! The record of one worker for one stage.
typedef struct {
    vfft_ilfd_call_t c; //!< the call record: the counts of the range, the steps of one unit
    size_t t;           //!< the start of the range, passed in the place of the tile number
    int on;             //!< 0 for an empty range: more workers than units
} _ilfd_mt_rec_t;

//! The records of all the workers, for one thread count.
typedef struct {
    int T, K;
    _ilfd_mt_rec_t *f, *b, *tr; //!< K x T records for each of the three lists
} _ilfd_mt_bind_t;

/*!
 * @brief Turns the call record of a whole stage into the record of one unit.
 *
 * The result is the record with the steps of one unit, the number of units of the stage, and
 * the count field that takes the length of a range. The kinds of record are told apart
 * exactly as _ilfd_tile_rec tells them:
 * @verbatim
 *   a Rader stage              its windows of W columns: a range is whole windows, so the
 *                              threaded run equals the serial one bit for bit
 *   stage 0                    columns: the input and the output move on by one element
 *   t2csgn                     groups; in the sequence of the natural positions, the table
 *                              of that sequence is what moves on
 *   msz                        blocks, in place on the work plane
 *   t2cp                       blocks
 *   t2csg, one call a column   groups, with absolute indices
 *   t2cp, one call a block     blocks, with a table of absolute positions: the natural last
 *                              stage
 * @endverbatim
 *
 * @param p       the plan
 * @param s       the stage
 * @param leaf    1 for the record of stage 0
 * @param src     the record of the whole stage
 * @param dst     receives the record of one unit
 * @param nunits  receives the number of units
 * @param cnt     receives the count field of a range: 0 count, 1 Gs, 2 OGs, 3 ngrp, 4 nb
 */
static inline void _ilfd_unit_rec(const vfft_ilfd_plan_t *p, int s, int leaf,
                                  const vfft_ilfd_call_t *src, vfft_ilfd_call_t *dst,
                                  size_t *nunits, int *cnt)
{
    const size_t L = src->L;
    const size_t recs = s > 0 ? (size_t)(p->R[s] - 1) * VFFT_IL_TWREC : 0;
    *dst = *src;
    dst->in_tstep = dst->out_tstep = dst->tw_tstep = dst->t2_tstep = dst->a1_tstep = dst->g_tstep = 0;
    if (src->op == _ILFD_RD) { //! a Rader stage: its windows
        const size_t W = _ilfd_rd_width_hook ? _ilfd_rd_width_hook(src->rd) : 1;
        *nunits = (src->count + W - 1) / W; *cnt = 0;
        return;
    }
    if (leaf) { //! stage 0: columns
        dst->in_tstep = dst->out_tstep = 2;
        *nunits = src->count; *cnt = 0;
        return;
    }
    if (src->op == _ILFD_ONE) {
        if (src->a1) {                                              //! t2csgn: groups
            *nunits = src->Gs; *cnt = 1;
            if (!src->a3) {                                         //! the sequence of the blocks
                dst->in_tstep = 2 * src->count * L;
                dst->a1_tstep = src->count;
                dst->t2_tstep = (size_t)p->t2nb[s] * VFFT_IL_TWREC; //! the T2 records of a group
            }
            return;
        }
        if (src->in_sel == _ILFD_NUL) {                             //! msz: blocks, in place
            dst->out_tstep = 2 * L; dst->tw_tstep = recs;
            *nunits = src->Gs; *cnt = 1;
            return;
        }
        dst->in_tstep = dst->out_tstep = 2 * L; //! t2cp: blocks
        dst->tw_tstep = (size_t)(p->R[s] - 1) * VFFT_IL_T2CREC;
        *nunits = src->OGs; *cnt = 2;
        return;
    }
    if (src->op == _ILFD_COL) { //! t2csg: groups, absolute indices
        dst->g_tstep = 1;
        *nunits = src->ngrp; *cnt = 3;
        return;
    }
    dst->in_tstep = 2 * L; dst->tw_tstep = src->tw_step; //! t2cp, a call for each block
    *nunits = src->nb; *cnt = 4;
}

/*! The number of workers that run a stage of nunits units at T threads. The ranges of
 *  _ilfd_mt_chunk_list split the units evenly: every worker has some while nunits >= T, and
 *  below that nunits workers have one unit each and the others none. */
static inline int _ilfd_mt_busy(size_t nunits, int T)
{
    return nunits < (size_t)T ? (int)nunits : T;
}
/*! The number of workers that run stage s of the plan at T threads. A Rader stage needs a
 *  work buffer for each of them, and no more (_ilrd_mt_hook_fn in il/rank1/il_rader_stage.h). */
static inline int vfft_ilfd_mt_stage_busy(const vfft_ilfd_plan_t *p, int s, int T)
{
    vfft_ilfd_call_t wide, unit;
    size_t nunits = 0;
    int cnt = 0;
    _ilfd_bind_stage_dir(p, s, 0, &wide);
    _ilfd_unit_rec(p, s, s == 0, &wide, &unit, &nunits, &cnt);
    return _ilfd_mt_busy(nunits, T);
}

/*! Builds the records of all the workers for one list: for each stage, the record of one unit
 *  with the range of each worker in its count field. `transposed` selects the list of the
 *  backward transform of scrambled order; the last record of that list is the backward
 *  kernel of stage 0. */
static inline void _ilfd_mt_chunk_list(const vfft_ilfd_plan_t *p, int T, int transposed,
                                       int bwd, _ilfd_mt_rec_t *out)
{
    int i, w;
    for (i = 0; i < p->K; i++) {
        vfft_ilfd_call_t wide, unit;
        size_t nunits = 0;
        int cnt = 0, s, leaf;
        if (transposed) {
            leaf = (i == p->K - 1);
            s = leaf ? 0 : p->K - 1 - i;
            if (leaf) {
                memset(&wide, 0, sizeof wide);
                wide.op = _ILFD_ONE; wide.fn = p->lb; wide.in_sel = _ILFD_STG; wide.out_sel = _ILFD_ZOUT;
                wide.Ls = wide.OLs = wide.count = p->D[0];
            } else
                _ilfd_bind_stage_T(p, s, &wide);
        } else {
            s = i; leaf = (i == 0);
            _ilfd_bind_stage_dir(p, s, bwd, &wide);
        }
        _ilfd_unit_rec(p, s, leaf, &wide, &unit, &nunits, &cnt);
        for (w = 0; w < T; w++) {
            _ilfd_mt_rec_t *r = &out[i * T + w];
            const size_t lo = nunits * (size_t)w / (size_t)T, hi = nunits * (size_t)(w + 1) / (size_t)T;
            r->c = unit;
            r->t = lo;
            r->on = (hi > lo);
            switch (cnt) {
            case 0: r->c.count = hi - lo; break;
            case 1: r->c.Gs = hi - lo; break;
            case 2: r->c.OGs = hi - lo; break;
            case 3: r->c.ngrp = hi - lo; break;
            default: r->c.nb = hi - lo; break;
            }
            if (unit.op == _ILFD_RD) {
                /* A Rader stage: the worker's columns, and its work buffer. The stage has a
                 * buffer for each worker that runs it, numbered from 0 to _ilfd_mt_busy - 1:
                 * with at least T windows every worker runs, and takes its own number; with
                 * fewer, each running worker has one window, and takes the number of that
                 * window, lo. */
                const size_t W = _ilfd_rd_width_hook ? _ilfd_rd_width_hook(unit.rd) : 1;
                const size_t c0 = lo * W, c1 = (hi * W < unit.count) ? hi * W : unit.count;
                r->c.rdslot = nunits < (size_t)T ? (int)lo : w;
                r->t = c0;
                r->c.count = c1 > c0 ? c1 - c0 : 0;
                r->on = (c1 > c0);
            }
            if (unit.op == _ILFD_ONE && unit.a1 && unit.a3) { //! the table of the sequence moves on
                r->c.a3 = (double *)((const size_t *)unit.a3 + lo);
                r->t = 0;
            }
            if (unit.op == _ILFD_BLK) {                       //! its table of positions moves on
                r->c.obase = unit.obase + lo;
            }
        }
    }
}

/*! Builds the records of the workers for T threads: the calling thread and T - 1 workers.
 *  They are one allocation, which vfft_ilfd_destroy frees through p->mtb. A second call for
 *  the same T does nothing. Returns 1, or 0 when memory runs out. */
static inline int vfft_ilfd_mt_bind(vfft_ilfd_plan_t *p, int T)
{
    _ilfd_mt_bind_t *b;
    const size_t nrec = (size_t)p->K * (size_t)T;
    if (T < 2) return 0;
    if (p->mtb && ((_ilfd_mt_bind_t *)p->mtb)->T == T) return 1;
    free(p->mtb); p->mtb = NULL;
    b = (_ilfd_mt_bind_t *)vfft_plain_malloc(sizeof *b + 3 * nrec * sizeof(_ilfd_mt_rec_t));
    if (!b) return 0;
    b->T = T; b->K = p->K;
    //! A Rader stage: the work buffers of the workers.
    if (p->has_rd && (!_ilfd_rd_mt_hook || !_ilfd_rd_mt_hook(p, T))) { free(b); return 0; }
    b->f = (_ilfd_mt_rec_t *)(b + 1);
    b->b = b->f + nrec;
    b->tr = b->b + nrec;
    _ilfd_mt_chunk_list(p, T, 0, 0, b->f);
    _ilfd_mt_chunk_list(p, T, 0, 1, b->b);
    if (p->scr_ok) _ilfd_mt_chunk_list(p, T, 1, 0, b->tr);
    else memset(b->tr, 0, nrec * sizeof *b->tr);
    p->mtb = b;
    return 1;
}

//! The work of one worker in one hand-out.
typedef struct {
    const vfft_ilfd_plan_t *p;
    const double *zin;
    double *zout;
    const _ilfd_mt_rec_t *rec;     //!< one stage: the record of this worker
    const vfft_ilfd_call_t *tiled; //!< tiles: the records of the tiled stages
    int ntiled;
    size_t t_lo, t_hi;
} _ilfd_mt_arg;

//! Runs the work of one worker: its record of a stage, or the tiled stages on each of its tiles.
static void _ilfd_mt_tramp(void *v)
{
    const _ilfd_mt_arg *a = (const _ilfd_mt_arg *)v;
    if (a->rec) {
        if (a->rec->on) _ilfd_call(a->p, &a->rec->c, a->rec->t, a->zin, a->zout);
        return;
    }
    {
        size_t t;
        int i;
        for (t = a->t_lo; t < a->t_hi; t++)
            for (i = 0; i < a->ntiled; i++)
                _ilfd_call(a->p, a->tiled + i, t, a->zin, a->zout);
    }
}

//! Hands out one stage: worker w runs the record (i, w).
static inline void _ilfd_mt_stage(const vfft_ilfd_plan_t *p, const _ilfd_mt_rec_t *recs, int i,
                                  const double *zin, double *zout, int T)
{
    _ilfd_mt_arg a[THREAD_POOL_MAX_DISPATCH];
    int w;
    for (w = 0; w < T; w++) {
        a[w].p = p; a[w].zin = zin; a[w].zout = zout;
        a[w].rec = &recs[i * T + w]; a[w].tiled = 0; a[w].ntiled = 0; a[w].t_lo = a[w].t_hi = 0;
    }
    thread_pool_run(T, _ilfd_mt_tramp, a, sizeof a[0]);
}

//! Hands out the tiles: worker w runs all the tiled stages on each tile of its range.
static inline void _ilfd_mt_tiles(const vfft_ilfd_plan_t *p, const vfft_ilfd_call_t *tiled, int n,
                                  size_t ntile, const double *zin, double *zout, int T)
{
    _ilfd_mt_arg a[THREAD_POOL_MAX_DISPATCH];
    int w;
    for (w = 0; w < T; w++) {
        a[w].p = p; a[w].zin = zin; a[w].zout = zout; a[w].rec = 0;
        a[w].tiled = tiled; a[w].ntiled = n;
        a[w].t_lo = ntile * (size_t)w / (size_t)T; a[w].t_hi = ntile * (size_t)(w + 1) / (size_t)T;
    }
    thread_pool_run(T, _ilfd_mt_tramp, a, sizeof a[0]);
}

/*!
 * @brief Runs the transform on several threads.
 *
 * It declines, and the caller runs the serial transform, when the plan has no records or no
 * form, or when the thread pool gives another number of threads than the records were built
 * for: their ranges would not cover the units.
 *
 * @param p     the plan
 * @param zin   the input
 * @param zout  the output
 * @param bwd   1 for the backward transform
 * @return 1 when it ran, 0 when the caller must run the serial transform
 */
static inline int vfft_ilfd_execute_mt(const vfft_ilfd_plan_t *p, const double *zin, double *zout,
                                       int bwd)
{
    const _ilfd_mt_bind_t *b = (const _ilfd_mt_bind_t *)p->mtb;
    const int T = thread_pool_workers_for(p->mt_t);
    const _ilfd_mt_rec_t *recs;
    const vfft_ilfd_call_t *list;
    int i;
    if (!b || T < 2 || T != b->T || p->mt <= 0) return 0;
    if (bwd && p->scr) { recs = b->tr; list = p->ct; if (!p->scr_ok) return 0; }
    else if (bwd)      { recs = b->b;  list = p->cb; }
    else               { recs = b->f;  list = p->cf; }
    if (p->mt == 1) {                      //! blocks: every stage by units
        for (i = 0; i < p->K; i++) _ilfd_mt_stage(p, recs, i, zin, zout, T);
    } else {                               //! tiles
        if (p->tw <= 0 || p->ntile < 2) return 0;
        if (bwd && p->scr) {
            const int nt = p->K - p->tcut; //! the tiled transposed records come first
            _ilfd_mt_tiles(p, list, nt, (size_t)p->ntile, zin, zout, T);
            for (i = nt; i < p->K; i++) _ilfd_mt_stage(p, recs, i, zin, zout, T);
        } else {
            for (i = 0; i < p->tlo; i++) _ilfd_mt_stage(p, recs, i, zin, zout, T);
            _ilfd_mt_tiles(p, list + p->tlo, p->thi - p->tlo, (size_t)p->ntile, zin, zout, T);
            for (i = p->thi; i < p->K; i++) _ilfd_mt_stage(p, recs, i, zin, zout, T);
        }
    }
    _vfft_ilfd_mt_count++;
    return 1;
}

//! One candidate of the race: the plan with one form and one tile width.
typedef struct { vfft_ilfd_plan_t *p; const double *zin; double *zout; int mt, tw, ok; char name[24]; } _ilfd_mt_ctx_t;
//! Runs one candidate: sets its tile width and its form, and runs it.
static void _ilfd_mt_arm_run(void *v)
{
    _ilfd_mt_ctx_t *c = (_ilfd_mt_ctx_t *)v;
    vfft_ilfd_plan_t *p = c->p;
    if (p->tw != c->tw) vfft_ilfd_apply_tw(p, c->tw); //! the width of this candidate
    p->mt = c->mt;
    if (c->mt == 0) { vfft_ilfd_execute_fwd(p, c->zin, c->zout); return; }
    if (c->ok && !vfft_ilfd_execute_mt(p, c->zin, c->zout, 0)) c->ok = 0;
}

/*!
 * @brief Measures the threaded forms of a plan at T threads, and sets the fastest.
 *
 * The candidates are the serial run, blocks, and tiles at every legal width with at least
 * two tiles. A sample repeats the transform for about 20 ms of serial work; the least of
 * three samples counts, after two warm passes, with no pause between the candidates:
 * threaded candidates are measured with their workers awake. The plan is left with the form
 * and the tile width of the winner, and with its records for T.
 *
 * @param p      the plan
 * @param T      the thread count
 * @param tw0    the tile width of the one-thread plan, which the serial run and blocks keep
 * @param zin    the input
 * @param zout   the output
 * @param mt_tw  receives the tile width of the winner where it is the form with tiles, else 0
 * @return the form that was set
 */
static inline int vfft_ilfd_mt_race(vfft_ilfd_plan_t *p, int T, int tw0,
                                    const double *zin, double *zout, int *mt_tw)
{
    _ilfd_mt_ctx_t cx[VFFT_ILFD_MAX_K + 4];
    vfft_race_arm_t arms[VFFT_ILFD_MAX_K + 4];
    double ns[VFFT_ILFD_MAX_K + 4];
    int cand[VFFT_ILFD_MAX_K + 1], ncand, na = 0, a, best = 0, reps, i;
    *mt_tw = 0;
    p->mt_t = T;
    if (!vfft_ilfd_mt_bind(p, T)) { p->mt = 0; return 0; }
    //! The number of repeats, from one timed serial run.
    {
        double t0;
        vfft_ilfd_apply_tw(p, tw0);
        vfft_ilfd_execute_fwd(p, zin, zout);
        t0 = vfft_now_ns(); vfft_ilfd_execute_fwd(p, zin, zout); t0 = vfft_now_ns() - t0;
        reps = (int)(20e6 / (t0 > 1.0 ? t0 : 1.0));
        if (reps < 2) reps = 2;
        //! A limit: a very short transform would repeat hundreds of thousands of times.
        if (reps > (1 << 19)) reps = 1 << 19;
    }
#define ILFD_ARM(MT, TW, NAME) do { \
        cx[na].p = p; cx[na].zin = zin; cx[na].zout = zout; cx[na].mt = (MT); cx[na].tw = (TW); cx[na].ok = 1; \
        snprintf(cx[na].name, sizeof cx[na].name, "%s", NAME); \
        arms[na].name = cx[na].name; arms[na].run = _ilfd_mt_arm_run; arms[na].ctx = &cx[na]; na++; \
    } while (0)
    ILFD_ARM(0, tw0, "serial");
    ILFD_ARM(1, tw0, "blocks");
    ncand = vfft_ilfd_tw_candidates(p, 0, cand, VFFT_ILFD_MAX_K + 1);
    for (i = 0; i < ncand && na < (int)(sizeof cx / sizeof cx[0]); i++) {
        if (cand[i] <= 0 || p->N / cand[i] < 2) continue;
        ILFD_ARM(2, cand[i], "tiles");
        snprintf(cx[na - 1].name, sizeof cx[na - 1].name, "tiles/tw%d", cand[i]);
    }
#undef ILFD_ARM
    {
        //! Threaded candidates: no pause between them (VFFT_RACE_PACE_MS).
        const vfft_race_proto_t proto = { 3, reps, VFFT_RACE_MIN, 1, 2, NULL, NULL, 0 };
        vfft_race_run(&proto, arms, na, ns);
    }
    for (a = 1; a < na; a++)
        if (cx[a].ok && ns[a] < ns[best]) best = a;
    if (getenv("VFFT_NAT_LOG") || getenv("VFFT_IL2D_LOG")) {
        fprintf(stderr, "[k1fd-mt] N=%d T=%d reps=%d", p->N, T, reps);
        for (a = 0; a < na; a++) fprintf(stderr, " %s=%.0f%s", cx[a].name, ns[a], cx[a].ok ? "" : "(no engage)");
        fprintf(stderr, " -> %s\n", cx[best].name);
    }
    p->mt = cx[best].mt;
    *mt_tw = (p->mt == 2) ? cx[best].tw : 0;
    vfft_ilfd_apply_tw(p, p->mt == 2 ? cx[best].tw : tw0);
    return p->mt;
}

#endif // VFFT_IL_FLATDIT_MT_H
