/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/*!
 * @file replay.h
 * @brief The replay: a create that builds its plan from rows written for it, and measures
 *        nothing.
 *
 * Why a create has a replay state. The estimate (il/estimate) plans by formulas. It writes
 * its plan as rows into a private store and has the ordinary create build the plan from
 * them, so that the plan is built by the same code as a plan read from wisdom. That create
 * is the measuring create, and three things in it are for measuring only:
 * @verbatim
 *   a row it does not take   where a create finds no row, or a rule of its own drops the
 *                            row it found, it races and records the winner
 *   a developer switch       a VFFT_* variable of the environment (VFFT_IL2D_WL, VFFT_ZRF,
 *                            ...) goes before the row and steers the plan
 *   a smaller plan           where an allocation fails, some places build a plan with less
 *                            memory (fewer copies, a smaller window, another route) or race
 *                            for one
 * @endverbatim
 * In a replay none of them may happen: the rows are the plan. A row that the create does not
 * take is a refusal of the plan, found before anything is timed; the switches are not read;
 * and an allocation that fails is a refusal that names it.
 *
 * The state belongs to the thread, as the depth of a create does (race_scope.h). A nested
 * create runs on the thread of its parent, so every create inside a replay is in it, also one
 * that fills a request of its own from zero.
 * @verbatim
 *   vfft_replay_refuse   a place where the create would drop a row and race calls it before
 *                        its first reading of the clock. Outside a replay it returns 0, and
 *                        the place races. In a replay it keeps the first refusal (the key of
 *                        the row and the rule that does not take it) and returns 1; the place
 *                        then fails its build, as for any refusal.
 *   vfft_replay_oom      the allocator (zalloc.h) calls it when an allocation fails. In a
 *                        replay it keeps the first refusal as one of memory, with the size
 *                        and the place of the allocation. Whatever the place then builds or
 *                        races is refused with it. Outside a replay it notes the failure for
 *                        the create that runs (vfft_alloc_failed).
 *   vfft_dev_switch      every developer switch is read through it: the environment in a
 *                        measuring create, nothing in a replay.
 *   the race and the     they stand behind those places. In a replay vfft_race_run
 *   clock                (race.h) times nothing, and a reading of the clock enters no
 *                        measurement scope (race_scope.h): no lock, pin, priority or guard.
 *                        Both keep a refusal that names the file and the line.
 * @endverbatim
 * Who replays: every build of the estimate (il/estimate), from the moment it takes the create
 * lock to the moment it gives it back. That is the trial build of the recipe and the create
 * on its rows (est__replay, il/estimate/c2c_estimate_il.h), which reads the refusal when the
 * create returns, whatever the create returned.
 */
#ifndef VFFT_SUPPORT_REPLAY_H
#define VFFT_SUPPORT_REPLAY_H

#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

//! The replay of this thread.
static _Thread_local struct
{
    int depth;     //!< > 0 while a replay runs on this thread
    int refused;   //!< 1 once a place refused
    int oom;       //!< 1 when that first refusal is an allocation that failed
    char why[512]; //!< the first refusal: the key of the row and the rule, or the allocation
} _vfft_replay;

//! Tells whether this thread is inside a replay.
static inline int vfft_replaying(void)
{
    return _vfft_replay.depth > 0;
}

/*! Keeps the first refusal of a replay, formatted as printf does, and returns 1. Outside a
 *  replay it keeps nothing and returns 0: the caller then measures as a measuring create does.
 *  The text names the key of the row and the rule; it ends up in the refusal of the create. */
static int vfft_replay_refuse(const char *fmt, ...)
{
    va_list ap;
    if (_vfft_replay.depth <= 0)
        return 0;
    if (!_vfft_replay.refused)
    {
        _vfft_replay.refused = 1;
        va_start(ap, fmt);
        vsnprintf(_vfft_replay.why, sizeof _vfft_replay.why, fmt, ap);
        va_end(ap);
    }
    return 1;
}

//! The name of a source file without its folders: a refusal names a place by it.
static inline const char *vfft_replay_place(const char *file)
{
    const char *p = file, *s;
    for (s = file; *s; s++)
        if (*s == '/' || *s == '\\')
            p = s + 1;
    return p;
}

/*! The last allocation that failed in this create, outside a replay: its size, 0 where none
 *  failed, and its place. */
static _Thread_local struct
{
    size_t bytes;
    const char *file;
    int line;
} _vfft_alloc_failure;

//! Forgets the failure of the create before. The outermost create starts with it.
static inline void vfft_alloc_failure_clear(void)
{
    _vfft_alloc_failure.bytes = 0;
}

/*! Tells whether an allocation has failed in this create. A measuring create goes on without that
 *  memory where it can: with fewer copies of a plan, or without a candidate of a race. Its choice
 *  of the threads then says "one thread" where the threaded form was never timed, and a stored
 *  choice is not measured again. So the places that record a choice of the threads ask here first,
 *  and record none after a failure: the plan runs with the choice, and the next create makes it
 *  again. The other choices are recorded as always: a computer that has too little memory for some
 *  candidate would otherwise measure the whole plan again in every process. In a replay a failed
 *  allocation is a refusal, and this stays 0. */
static inline int vfft_alloc_failed(void)
{
    return _vfft_alloc_failure.bytes != 0;
}

/*! An allocation of `bytes` at file:line failed. In a replay it keeps the first refusal as one
 *  of memory and returns 1. A replay does not build a smaller plan than its rows name, so the
 *  allocation that failed is the reason of the refusal, also where the place goes on to try
 *  something else. Outside a replay it notes the failure for the create (vfft_alloc_failed) and
 *  returns 0. */
static inline int vfft_replay_oom(size_t bytes, const char *file, int line)
{
    if (_vfft_replay.depth <= 0)
    {
        _vfft_alloc_failure.bytes = bytes ? bytes : 1;
        _vfft_alloc_failure.file = file;
        _vfft_alloc_failure.line = line;
        return 0;
    }
    if (!_vfft_replay.refused)
    {
        _vfft_replay.oom = 1;
        vfft_replay_refuse("out of memory: %zu bytes could not be allocated at %s:%d", bytes,
                           vfft_replay_place(file), line);
    }
    return 1;
}

/*! Tells whether this thread is inside a replay that has refused. The create is refused then,
 *  whatever else it builds; a nested create builds nothing more. */
static inline int vfft_replay_refused(void)
{
    return _vfft_replay.depth > 0 && _vfft_replay.refused;
}

//! Tells whether the first refusal of this replay is an allocation that failed.
static inline int vfft_replay_out_of_memory(void)
{
    return vfft_replay_refused() && _vfft_replay.oom;
}

//! The first refusal of this replay; "" when there is none.
static inline const char *vfft_replay_why(void)
{
    return vfft_replay_refused() ? _vfft_replay.why : "";
}

/*! Reads the developer switch `name`: the value of the environment variable in a measuring
 *  create, NULL in a replay. A switch steers a plan that is measured; a replayed plan is the
 *  one its rows name. */
static inline const char *vfft_dev_switch(const char *name)
{
    return _vfft_replay.depth > 0 ? NULL : getenv(name);
}

//! Starts a replay on this thread. The outermost start clears the refusal and the failure.
static inline void vfft_replay_begin(void)
{
    if (_vfft_replay.depth++ == 0)
    {
        vfft_alloc_failure_clear();
        _vfft_replay.refused = 0;
        _vfft_replay.oom = 0;
        _vfft_replay.why[0] = 0;
    }
}

/*! Ends a replay. Returns 1 when a place refused, with the refusal copied to why (which may be
 *  NULL); else 0. */
static inline int vfft_replay_end(char *why, size_t whylen)
{
    const int refused = _vfft_replay.refused;
    if (why && whylen)
        snprintf(why, whylen, "%s", refused ? _vfft_replay.why : "");
    if (_vfft_replay.depth > 0)
        _vfft_replay.depth--;
    return refused;
}

#endif // VFFT_SUPPORT_REPLAY_H
