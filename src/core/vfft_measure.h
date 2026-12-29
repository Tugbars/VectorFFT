/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/*!
 * @file vfft_measure.h
 * @brief The public measurement calls: vfft_measure_configure, vfft_measure_begin,
 *        vfft_measure_end, vfft_measure_confine, vfft_measure_describe and
 *        vfft_measure_scopes (include/vfft_diagnostics.h).
 *
 * The measurement scope itself, the lock for the whole machine, the pin to a performance
 * core, the sibling guard and the priority, is in common/support/race_scope.h, and
 * vfft_create enters it by itself around every race. These calls put the same scope around
 * code that a caller times. A program that compares the library with another one then
 * measures both under the conditions of the library's own races, through the library, with
 * no pin or guard code of its own.
 *
 * vfft.c includes this file after common/support/race_scope.h and the thread pool
 * (common/support/threads.h).
 */
#ifndef VFFT_MEASURE_H
#define VFFT_MEASURE_H
#ifndef VFFT_FLOAT // defined by the double library alone, and used by both

//! The float library measures under these settings, and records its scopes here (race_scope.h).
_vfs_cfg_t *_vfs_cfg_shared(void) { return &_vfs_cfg; }
_vfs_last_t *_vfs_last_shared(void) { return &_vfs_last; }

//! Sets how the measurement scope pins, guards and sets the priority; NULL restores the defaults.
void vfft_measure_configure(const vfft_measure_config_t *config)
{
    _vfs_cfg_t c;
    memset(&c, 0, sizeof c);
    if (config)
    {
        c.pin = (config->pin == VFFT_MEASURE_PIN_OFF) ? 1 : (config->pin == VFFT_MEASURE_PIN_CORE) ? 2
                                                                                                   : 0;
        c.pin_core = config->pin_core;
        c.guard = (config->guard == VFFT_MEASURE_GUARD_OFF) ? 1 : (config->guard == VFFT_MEASURE_GUARD_PAUSE) ? 2
                                                                                                              : 0;
        c.priority = (config->priority == VFFT_MEASURE_PRIORITY_LEAVE)     ? 1
                     : (config->priority == VFFT_MEASURE_PRIORITY_PROCESS) ? 2
                                                                           : 0;
        c.lock_wait_ms = config->lock_wait_ms > 0 ? config->lock_wait_ms : 0;
    }
    _vfs_cfg = c;
}

/*! Enters the measurement scope around code that the caller times. Returns the flags of the
 *  scope: 0 for a clean one. */
int vfft_measure_begin(void)
{
    const int f = _vfs_enter();
    //! The thread pool exists: its sibling guards hold for what the caller times.
    if (_vfs.depth == 1 && _thread_pool_nworkers > 0)
        _thread_pool_scope_hold(&_thread_pool_pin);
    return f;
}

//! Leaves the measurement scope.
void vfft_measure_end(void)
{
    if (_vfs.auto_on && _vfs.depth == 1)
        return; //! a scope that a create entered is left by that create
    _vfs_leave();
}

/*! Restricts the process to a set of logical CPUs: those of the mask, or, with 0, those of
 *  the performance cores. Returns the mask that was set, or 0 on failure. */
unsigned long long vfft_measure_confine(unsigned long long mask)
{
    /* Every logical CPU of the performance cores, and no efficiency core. The sibling CPUs
     * stay in the set, so that the sibling guards can hold them
     * (common/support/sibling_guard.h); the thread pool still takes one CPU of each core. */
    if (mask == 0)
    {
        const vfft_topology_t *t = vfft_topology();
        int c;
        for (c = 0; c < t->ncpu && c < 64; c++)
            if (t->core[c] >= 0 && t->pcore[c])
                mask |= 1ull << c;
    }
    if (mask == 0)
        return 0;
#if defined(_WIN32)
    return SetProcessAffinityMask(GetCurrentProcess(), (DWORD_PTR)mask) ? mask : 0;
#elif defined(__linux__)
    {
        /* sched_setaffinity(0) sets the mask of the calling thread; every thread created
         * after it inherits the mask. */
        cpu_set_t s;
        int c;
        CPU_ZERO(&s);
        for (c = 0; c < 64; c++)
            if (mask & (1ull << c))
                CPU_SET(c, &s);
        if (sched_setaffinity(0, sizeof s, &s) != 0)
            return 0;
        _vfs_proc_set = s; //! the CPUs that this process may run on from now on
        _vfs_proc_set_state = 1;
        return mask;
    }
#else
    return 0;
#endif
}

//! Describes, in text, the measurement scope that last ran on this thread.
const char *vfft_measure_describe(char *buf, size_t n)
{
    static const char *const gk[] = {"none", "TPAUSE (C0.2)", "MONITORX/MWAITX", "PAUSE spinner"};
    char pin[64], guard[120];
    if (!buf || !n)
        return "";
    if (!_vfs_last.valid)
    {
        snprintf(buf, n, "no measurement scope has run on this thread");
        return buf;
    }
    if (_vfs_last.core >= 0)
        snprintf(pin, sizeof pin, "logical CPU %d (%s)", _vfs_last.core, _vfs_last.pcore ? "a P-core" : "NOT a P-core");
    else
        snprintf(pin, sizeof pin, "none");
    if (_vfs_last.guard_kind)
        snprintf(guard, sizeof guard, "logical CPU %d held by %s", _vfs_last.guard_cpu, gk[_vfs_last.guard_kind & 3]);
    else
        snprintf(guard, sizeof guard, "%s", _vfft_guard_in_vm() ? "none (a virtual machine)" : "none");
    snprintf(buf, n, "pin: %s; sibling guard: %s; the pool's sibling guards: %d; priority: %s; measurement lock: %s%s",
             pin, guard, _vfft_guard_pool_count(),
             _vfs_last.prio == 2 ? "process raised" : _vfs_last.prio == 1 ? "thread raised"
                                                                          : "unchanged",
             _vfs_last.lock_state > 0 ? "held" : _vfs_last.lock_state == 0 ? "NOT obtained"
                                                                           : "none on this system",
             _vfs_last.flags ? "; winners are not saved" : "");
    return buf;
}

//! Returns how many measurement scopes this process entered.
long vfft_measure_scopes(void) { return _vfft_scope_count; }

#endif // VFFT_FLOAT
#endif // VFFT_MEASURE_H
