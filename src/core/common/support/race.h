/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/*!
 * @file race.h
 * @brief The race: candidates timed against each other under one protocol.
 *
 * Why one function times every race. Many creates choose between a few ways of doing the
 * same work: two engines, a serial and a threaded form, several tile widths. If each choice
 * had a timing loop of its own, each would make its own mistakes: a cold first sample, an
 * order that always favours the first candidate, a pause that parks the worker threads. So
 * all of them time through vfft_race_run, which fixes the shape of a measurement:
 * @verbatim
 *   warm-up passes:   run every candidate once, untimed
 *   for each round:   (odd rounds in reverse order when the protocol alternates)
 *     for each candidate:   reset; time `reps` runs; one sample = the time / reps
 *   for each candidate:     one number from its samples: the median, the minimum or the mean
 *   result:                 the candidate with the smallest number; the first wins a tie
 * @endverbatim
 * The numbers of the protocol (the rounds, the runs in a sample, the warm-up, which number
 * stands for the samples) are parameters, because a transform of 20 ns and one of 20 ms need
 * different ones. The caller keeps the rest: it builds the candidates, decides what the
 * result means, and records it.
 *
 * In the code, a candidate is an "arm".
 *
 * It needs the clock (common/support/race_timing.h), the replay (common/support/replay.h) and
 * libc, and keeps no state of its own.
 */
#ifndef VFFT_SUPPORT_RACE_H
#define VFFT_SUPPORT_RACE_H
#include <stdio.h>
#include <stdlib.h>

#include <string.h>
#include "common/support/race_timing.h" // vfft_now_ns: the clock
#include "common/support/replay.h"      // a replay times nothing

#define VFFT_RACE_MAX_ARMS 160  //!< the most candidates in one race; the forms of a 2D plan come to 140
#define VFFT_RACE_MAX_ROUNDS 96 //!< the most samples of one candidate

/*! The pause before a race, in milliseconds. Heat changes the speed of a core by a few percent,
 *  which is enough to change the winner, so a race of single-thread candidates starts from a
 *  rested core: it pauses, then runs at least one untimed pass, because a core is slow for
 *  the first milliseconds after a sleep. A race of threaded candidates does not pause: the
 *  pause would park the worker threads, and the first timed runs would pay for waking them.
 *  The `pace` field of the protocol says which kind a race is. */
#define VFFT_RACE_PACE_MS 200
#if defined(_WIN32)
extern __declspec(dllimport) void __stdcall Sleep(unsigned long ms);
static inline void vfft_race_sleep_ms(int ms) { Sleep((unsigned long)ms); }
#else
#include <time.h>
static inline void vfft_race_sleep_ms(int ms)
{
    struct timespec ts = { ms / 1000, (long)(ms % 1000) * 1000000L };
    nanosleep(&ts, NULL);
}
#endif

//! One candidate of a race.
typedef struct
{
    const char *name;       //!< for the log; may be NULL
    void (*run)(void *ctx); //!< runs the candidate once
    void *ctx;
} vfft_race_arm_t;

//! The number that stands for the samples of a candidate.
typedef enum
{
    VFFT_RACE_MEDIAN = 0, //!< the median: one disturbed sample either way does not count; use an odd number of rounds
    VFFT_RACE_MIN = 1,    //!< the minimum: the least disturbed sample
    VFFT_RACE_MEAN = 2    //!< the mean
} vfft_race_agg_t;

//! The protocol of a race.
typedef struct
{
    int rounds;    //!< the samples of each candidate, 1 to VFFT_RACE_MAX_ROUNDS
    int reps;      //!< the runs in one sample, at least 1
    vfft_race_agg_t agg;
    int alternate; //!< 1: odd rounds run the candidates in reverse order, so that none always follows the same other
    int warm;      //!< the untimed passes of every candidate before the first round
    /*! Called before every timed sample, or NULL. An in-place candidate needs it: repeated
     *  transforms of one buffer grow without bound. */
    void (*reset)(void *ctx);
    void *reset_ctx;
    /*! 1: single-thread candidates, which pause before the race; 0: threaded candidates, which do
     *  not (VFFT_RACE_PACE_MS). */
    int pace;
    /*! The untimed runs of a candidate before each of its samples. A race of many candidates pushes
     *  the tables of one out of the cache between its samples, and a short sample would then time
     *  the reload. */
    int warm_each;
} vfft_race_proto_t;

//! The median of n values. It sorts v in place.
static inline double vfft_race_median(double *v, int n)
{
    for (int i = 1; i < n; i++)
        for (int j = i; j > 0 && v[j] < v[j - 1]; j--)
        {
            double t = v[j];
            v[j] = v[j - 1];
            v[j - 1] = t;
        }
    return v[n / 2];
}

//! The one number that stands for n samples, by the protocol's choice.
static inline double vfft_race_aggregate(vfft_race_agg_t agg, double *v, int n)
{
    if (agg == VFFT_RACE_MIN)
    {
        double m = v[0];
        for (int i = 1; i < n; i++)
            if (v[i] < m)
                m = v[i];
        return m;
    }
    if (agg == VFFT_RACE_MEAN)
    {
        double s = 0.0;
        for (int i = 0; i < n; i++)
            s += v[i];
        return s / (double)n;
    }
    return vfft_race_median(v, n);
}

/*! The count of the races that creates have run (vfft.c defines it). Every race through this
 *  file counts. */
extern long _vfft_create_race_count;

/*!
 * @brief Times n candidates under one protocol.
 *
 * Every candidate gets the same treatment: the same warm-up, the same number of samples, and
 * positions in the rounds that alternate. That is what makes their numbers comparable. The
 * numbers of two separate timing loops are not.
 *
 * In a replay (common/support/replay.h) no candidate runs and nothing is timed: the race is
 * a refusal of the replay that names the candidates and the place of the call. Every time in
 * ns is the same, so the first candidate, or the standing choice, stays; the plan that the
 * create goes on to build is refused when the replay ends.
 *
 * @param p     the protocol
 * @param arms  the candidates
 * @param n     how many there are, 1 to VFFT_RACE_MAX_ARMS
 * @param ns    out: for each candidate, the time of one run in nanoseconds
 * @param file  the file of the call (vfft_race_run passes it)
 * @param line  the line of the call
 * @return the candidate with the smallest time, the first on a tie; -1 when the protocol is
 *         malformed (nothing was timed, and ns is untouched). A caller with a standing
 *         choice applies vfft_race_beats to ns and ignores the return value.
 */
static int vfft_race_run_at(const vfft_race_proto_t *p, const vfft_race_arm_t *arms,
                            int n, double *ns, const char *file, int line)
{
    double s[VFFT_RACE_MAX_ARMS][VFFT_RACE_MAX_ROUNDS];
    int reps = p->reps < 1 ? 1 : p->reps;
    if (n < 1 || n > VFFT_RACE_MAX_ARMS || p->rounds < 1 ||
        p->rounds > VFFT_RACE_MAX_ROUNDS)
        return -1;
    if (vfft_replaying())
    {
        vfft_replay_refuse("the create reached a race (%d candidates, the first %s, at %s:%d)", n,
                           arms[0].name ? arms[0].name : "?", vfft_replay_place(file), line);
        for (int a = 0; a < n; a++)
            ns[a] = 1.0;
        return 0;
    }
    _vfft_create_race_count++;   //! a race runs: this create measures
    if (getenv("VFFT_RACE_LOG")) //! VFFT_RACE_LOG names every race that runs
    {
        fprintf(stderr, "[race]");
        for (int a = 0; a < n; a++)
            fprintf(stderr, " %s", arms[a].name ? arms[a].name : "?");
        fprintf(stderr, " (rounds=%d reps=%d%s)\n", p->rounds, reps,
                p->pace ? " paced" : "");
    }
    //! The pause before the race, and the untimed passes that take the cold start.
    {
        int warm = p->warm;
        if (p->pace)
        {
            vfft_race_sleep_ms(VFFT_RACE_PACE_MS);
            if (warm < 1) warm = 1;
        }
        for (int w = 0; w < warm; w++)
            for (int a = 0; a < n; a++)
                arms[a].run(arms[a].ctx);
    }
    for (int r = 0; r < p->rounds; r++)
        for (int k = 0; k < n; k++)
        {
            const int a = (p->alternate && (r & 1)) ? n - 1 - k : k;
            if (p->reset)
                p->reset(p->reset_ctx);
            for (int w = 0; w < p->warm_each; w++)
                arms[a].run(arms[a].ctx);
            const double t0 = vfft_now_ns();
            for (int i = 0; i < reps; i++)
                arms[a].run(arms[a].ctx);
            s[a][r] = (vfft_now_ns() - t0) / reps;
        }
    int best = 0;
    for (int a = 0; a < n; a++)
    {
        ns[a] = vfft_race_aggregate(p->agg, s[a], p->rounds);
        if (ns[a] < ns[best])
            best = a;
    }
    return best;
}

//! Times n candidates (vfft_race_run_at), with the place of the call.
#define vfft_race_run(p, arms, n, ns) vfft_race_run_at((p), (arms), (n), (ns), __FILE__, __LINE__)

/*! The margin of a race that has a standing choice: 3 percent. A challenger replaces what
 *  stands only when it is faster by more than the margin. Two forms within the noise of the
 *  measurement would otherwise swap places from one create to the next, and the same request
 *  would get different plans. A race without a standing choice takes the fastest. */
#define VFFT_RACE_HYST 0.97
/*! 1 when the challenger beats the standing choice by more than the margin (hyst = 0.97 for 3
 *  percent). */
static inline int vfft_race_beats(double challenger_ns, double incumbent_ns,
                                  double hyst)
{
    return challenger_ns < incumbent_ns * hyst;
}

#endif // VFFT_SUPPORT_RACE_H
