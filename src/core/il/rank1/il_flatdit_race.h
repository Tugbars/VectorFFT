/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/*!
 * @file il_flatdit_race.h
 * @brief The races of the flat chain at create: the forms of its stages, and the tile width.
 *
 * Two choices, which the planner records on the row of the length:
 * @verbatim
 *   the forms       il_forms: for each stage from 1, one letter, t, n, o or m
 *                   (vfft_ilfd_forms_str). They are decided stage by stage: stage s is
 *                   measured with every earlier stage already at its winner.
 *   the tile width  il_tw: 0 for no tiles. Measured after the forms.
 * @endverbatim
 * Every candidate is the whole forward transform, with the form of one stage, or the width,
 * changed. So the size of the tables, the sweep and the stores of the last stage are inside
 * every sample.
 *
 * A sample is a batch of executes that lasts at least VFFT_ILFD_RACE_SAMPLE_NS. Where the
 * clock has a tick of 100 ns, a sample of one execute of a short transform reads 0, 100 or
 * 200 ns: the candidates tie, and a tie keeps the default, even where another form is much
 * faster. vfft_ilfd_race_short_samples() counts the batches that came out shorter than
 * VFFT_ILFD_RACE_SHORT_NS, and reads 0 when no sample was too short.
 *
 * The winner is the least time, and the first candidate keeps a tie. The first candidate is
 * the default (the letter t, no msz, no tiles), so a tie never replaces it. Each candidate
 * gives VFFT_ILFD_RACE_ROUNDS samples, taken in alternating sequence after one warm pass
 * that is not timed, and its least sample counts.
 *
 * il/rank1/il_flatdit.h holds the plan, the lists of calls and the execute, and has no
 * clock; this file measures. vfft.c includes it after common/support/race.h and before
 * il/planning/dp_planner_il.h.
 */
#ifndef VFFT_IL_FLATDIT_RACE_H
#define VFFT_IL_FLATDIT_RACE_H

#include "il_flatdit.h"
#include "common/support/race.h"

#define VFFT_ILFD_RACE_SAMPLE_NS 1.0e6 //!< a timed batch lasts at least 1 ms
#define VFFT_ILFD_RACE_ROUNDS    5
#define VFFT_ILFD_RACE_MAX_REPS  (1 << 20)

extern long _vfft_ilfd_short_count; //!< defined in vfft.c; read by vfft_ilfd_race_short_samples()

/*! One candidate: the plan with the form of one stage, or with one tile width, running the
 *  whole forward transform. All the candidates share the plan, so a run first puts the plan
 *  in its own form, and builds the lists again only when a field differs. The race runs a
 *  candidate `reps` times in a row, so that happens once for each round and candidate, not
 *  once for each execute. */
typedef struct {
    vfft_ilfd_plan_t *p;
    const double *zin;
    double *zout;
    int s; //!< the stage that this candidate sets; -1 for a tile width
    int gl, gord, msz;
    int tw;
    char name[24];
} _ilfd_race_ctx_t;

//! Runs one candidate: puts the plan in its form, and runs the forward transform.
static void _ilfd_race_arm_run(void *ctx)
{
    _ilfd_race_ctx_t *c = (_ilfd_race_ctx_t *)ctx;
    vfft_ilfd_plan_t *p = c->p;
    if (c->s < 0) {
        if (p->tw != c->tw) vfft_ilfd_apply_tw(p, c->tw); //! builds the lists again
    } else if (p->gl[c->s] != c->gl || p->msz[c->s] != c->msz ||
               (c->s == p->K - 1 && p->gord != c->gord)) {
        p->gl[c->s] = c->gl;
        p->msz[c->s] = c->msz;
        if (c->s == p->K - 1) p->gord = c->gord;
        vfft_ilfd_bind(p);
    }
    vfft_ilfd_execute_fwd(p, c->zin, c->zout);
}

/*!
 * @brief Finds the number of executes that makes one batch last VFFT_ILFD_RACE_SAMPLE_NS.
 *
 * The time of one execute is measured on the plan as it is, on a warm core. The planner
 * pauses before a race, and a core that was idle runs slowly for its first milliseconds: a
 * measurement taken then gives too few executes, and every sample of the race comes out
 * shorter than intended. So the function first runs executes for 2 ms without timing them.
 * It then takes the time of an execute as the least of three batches of at least 200
 * microseconds each, so that it does not read the tick of the clock either.
 *
 * @param p     the plan
 * @param zin   the input
 * @param zout  the output
 * @return the number of executes of a batch
 */
static inline int _ilfd_race_reps(vfft_ilfd_plan_t *p, const double *zin, double *zout)
{
    int n = 1, k;
    double per = 1e300;
    //! Warm: at least 2 ms of executes, not timed.
    {
        const double t0 = vfft_now_ns();
        do { vfft_ilfd_execute_fwd(p, zin, zout); } while (vfft_now_ns() - t0 < 2.0e6);
    }
    //! The batch size that lasts at least 200 microseconds.
    for (;;) {
        const double t0 = vfft_now_ns();
        int i;
        for (i = 0; i < n; i++) vfft_ilfd_execute_fwd(p, zin, zout);
        if (vfft_now_ns() - t0 >= 2.0e5 || n >= VFFT_ILFD_RACE_MAX_REPS) break;
        n *= 4;
    }
    for (k = 0; k < 3; k++) {
        const double t0 = vfft_now_ns();
        double dt;
        int i;
        for (i = 0; i < n; i++) vfft_ilfd_execute_fwd(p, zin, zout);
        dt = (vfft_now_ns() - t0) / (double)n;
        if (dt < per) per = dt;
    }
    if (per < 1.0) per = 1.0;
    n = (int)(VFFT_ILFD_RACE_SAMPLE_NS / per) + 1;
    if (n < 4) n = 4;
    if (n > VFFT_ILFD_RACE_MAX_REPS) n = VFFT_ILFD_RACE_MAX_REPS;
    return n;
}

//! Tells whether the races write log lines: VFFT_NAT_LOG or VFFT_IL2D_LOG is set.
static inline int _ilfd_race_log(void)
{
    return getenv("VFFT_NAT_LOG") != NULL || getenv("VFFT_IL2D_LOG") != NULL;
}

/*! A batch shorter than this counts as too short: 200 microseconds, 2000 ticks of a clock
 *  with a tick of 100 ns. The number of executes is found on the default forms, on a warm
 *  core, so a candidate comes out this short only by running five times faster than that
 *  measurement. No form does that: it means that the measurement was taken on a disturbed
 *  core. The log names the candidate. */
#define VFFT_ILFD_RACE_SHORT_NS 2.0e5
//! Counts, and logs, the candidates whose batch was too short.
static inline void _ilfd_race_audit(const vfft_race_arm_t *arms, const double *ns, int na,
                                    int reps, int N)
{
    int a;
    for (a = 0; a < na; a++)
        if (ns[a] * (double)reps < VFFT_ILFD_RACE_SHORT_NS) {
            _vfft_ilfd_short_count++;
            if (_ilfd_race_log())
                fprintf(stderr, "[k1fd-race] SHORT N=%d %s: %.0f ns x %d reps = %.0f us\n",
                        N, arms[a].name, ns[a], reps, ns[a] * reps / 1e3);
        }
}

/*!
 * @brief Measures the forms of the stages, stage by stage, and leaves the plan with the
 *        winners.
 *
 * On each stage that has the kernel t2csgn: the letters t, n and o (o on the last stage of
 * natural order only). Then, on each stage that can take msz: m against the best of the
 * others. zout holds a transform afterwards.
 *
 * The pause before a race (VFFT_RACE_PACE_MS) is taken once, before the first race of the
 * chain. Every race decides among its own candidates, on a core that the race before it
 * left warm, and each still takes its warm pass. With a pause before every race, the create
 * of a length with many stages would consist mostly of pauses.
 *
 * @param p     the plan
 * @param zin   the input
 * @param zout  the output
 */
static inline void vfft_ilfd_race_forms(vfft_ilfd_plan_t *p, const double *zin, double *zout)
{
    _ilfd_race_ctx_t cx[3];
    vfft_race_arm_t arms[3];
    double ns[3];
    const int log = _ilfd_race_log();
    int s, reps, pace = 1;
    vfft_ilfd_bind(p);
    reps = _ilfd_race_reps(p, zin, zout);
    if (log) fprintf(stderr, "[k1fd-race] N=%d K=%d forms: reps=%d (sample >= %.0f us)\n",
                     p->N, p->K, reps, VFFT_ILFD_RACE_SAMPLE_NS / 1e3);
    for (s = 1; s < p->K; s++) {
        //! One-thread candidates; a pause before the first race of the chain only.
        vfft_race_proto_t proto = { VFFT_ILFD_RACE_ROUNDS, reps, VFFT_RACE_MIN, 1, 1, NULL, NULL, 1 };
        int na, a, best;
#define ILFD_FARM(GL, GORD, MSZ, NAME) do { \
            cx[na].p = p; cx[na].zin = zin; cx[na].zout = zout; cx[na].s = s; \
            cx[na].gl = (GL); cx[na].gord = (GORD); cx[na].msz = (MSZ); cx[na].tw = 0; \
            snprintf(cx[na].name, sizeof cx[na].name, "s%d:%s", s, NAME); \
            arms[na].name = cx[na].name; arms[na].run = _ilfd_race_arm_run; arms[na].ctx = &cx[na]; na++; \
        } while (0)
        if (p->fgl[s]) {
            /* The kernels for short runs, without msz for now: t (one call for each group), n
             * (t2csgn in the sequence of the blocks), o (t2csgn in the sequence of the natural
             * positions, last stage only). */
            const int last = (s == p->K - 1);
            na = 0;
            ILFD_FARM(0, 0, 0, "t");
            ILFD_FARM(1, 0, 0, "n");
            if (last && !p->scr) ILFD_FARM(1, 1, 0, "o");
            proto.pace = pace; pace = 0;
            best = vfft_race_run(&proto, arms, na, ns);
            if (best < 0) best = 0;
            _ilfd_race_audit(arms, ns, na, reps, p->N);
            if (log) {
                fprintf(stderr, "[k1fd-race]  N=%d", p->N);
                for (a = 0; a < na; a++) fprintf(stderr, " %s=%.1f", cx[a].name, ns[a]);
                fprintf(stderr, " -> %s\n", cx[best].name);
            }
            p->gl[s] = cx[best].gl;
            if (last) p->gord = cx[best].gord;
            p->msz[s] = 0;
            vfft_ilfd_bind(p);
        }
        if (p->tz[s]) {
            //! m against the best of the other forms of the stage.
            const int gl = p->gl[s], gord = p->gord;
            na = 0;
            ILFD_FARM(gl, gord, 0, p->fgl[s] ? (gl ? (gord && s == p->K - 1 ? "o" : "n") : "t") : "t");
            ILFD_FARM(gl, gord, 1, "m");
            proto.pace = pace; pace = 0;
            best = vfft_race_run(&proto, arms, na, ns);
            if (best < 0) best = 0;
            _ilfd_race_audit(arms, ns, na, reps, p->N);
            if (log) fprintf(stderr, "[k1fd-race]  N=%d %s=%.1f %s=%.1f -> %s\n", p->N,
                             cx[0].name, ns[0], cx[1].name, ns[1], cx[best].name);
            p->msz[s] = cx[best].msz;
            vfft_ilfd_bind(p);
        }
#undef ILFD_FARM
    }
    vfft_ilfd_bind(p);
}

/*!
 * @brief Measures the tile widths, after the forms, and sets the fastest.
 *
 * The candidates are no tiles, and every legal width whose tile fits in cache_bytes, each on
 * the whole forward transform. zout holds a transform afterwards.
 *
 * @param p            the plan
 * @param zin          the input
 * @param zout         the output
 * @param cache_bytes  the cache size that a tile must fit in; 0 or less for no limit
 * @param pace         0 when it follows the race of the forms on the same core, as in the
 *                     planner; 1 when it stands alone
 * @return the width that was set; 0 for no tiles
 */
static inline int vfft_ilfd_race_tw(vfft_ilfd_plan_t *p, const double *zin, double *zout,
                                    long cache_bytes, int pace)
{
    _ilfd_race_ctx_t cx[VFFT_ILFD_MAX_K + 1];
    vfft_race_arm_t arms[VFFT_ILFD_MAX_K + 1];
    double ns[VFFT_ILFD_MAX_K + 1];
    int cand[VFFT_ILFD_MAX_K + 1], n, i, best, reps;
    if (p->has_rd) { vfft_ilfd_apply_tw(p, 0); return 0; } //! no tiles with a Rader stage
    n = vfft_ilfd_tw_candidates(p, cache_bytes, cand, VFFT_ILFD_MAX_K + 1);
    if (n <= 1) { vfft_ilfd_apply_tw(p, 0); return 0; }
    vfft_ilfd_apply_tw(p, 0);
    reps = _ilfd_race_reps(p, zin, zout);
    for (i = 0; i < n; i++) {
        cx[i].p = p; cx[i].zin = zin; cx[i].zout = zout; cx[i].s = -1;
        cx[i].gl = cx[i].gord = cx[i].msz = 0; cx[i].tw = cand[i];
        snprintf(cx[i].name, sizeof cx[i].name, "tw%d", cand[i]);
        arms[i].name = cx[i].name; arms[i].run = _ilfd_race_arm_run; arms[i].ctx = &cx[i];
    }
    {
        //! One-thread candidates.
        const vfft_race_proto_t proto = { VFFT_ILFD_RACE_ROUNDS, reps, VFFT_RACE_MIN, 1, 1, NULL, NULL, pace };
        best = vfft_race_run(&proto, arms, n, ns);
        if (best < 0) best = 0;
        _ilfd_race_audit(arms, ns, n, reps, p->N);
    }
    if (_ilfd_race_log()) {
        fprintf(stderr, "[k1fd-race] N=%d tile: reps=%d", p->N, reps);
        for (i = 0; i < n; i++) fprintf(stderr, " %s=%.1f", cx[i].name, ns[i]);
        fprintf(stderr, " -> %s\n", cx[best].name);
    }
    vfft_ilfd_apply_tw(p, cand[best]);
    return cand[best];
}

#endif // VFFT_IL_FLATDIT_RACE_H
