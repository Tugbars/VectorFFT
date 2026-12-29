/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/*!
 * @file race_scope.h
 * @brief The measurement scope: the conditions that every measurement of the library runs
 *        under.
 *
 * Why the library sets the conditions itself. A race decides which plan a request is served
 * with, and its winner is saved to the wisdom store. A race that ran beside another load, or
 * on a slow core, records a wrong winner for every later run. So the conditions are the
 * library's own business and not a test tool's: one scope surrounds every race.
 * @verbatim
 *   the measurement lock   One lock for the machine, so that two processes, or two threads,
 *                          never measure at once. The wait for it is bounded (60 s by
 *                          default); past it the race runs anyway, and the scope is marked
 *                          contended. On a system that cannot give the lock, races run
 *                          without one.
 *   the pin                The measuring thread stays on one performance core: the core
 *                          that the thread pool leaves to its caller once the pool exists
 *                          (common/support/threads.h), else the second performance core.
 *                          Only a core that the process may use, and that no worker of the
 *                          pool is on, is taken. A thread that ends on no performance core
 *                          is marked unpinned: an efficiency core runs a transform several
 *                          times slower, and other candidates win there.
 *   the sibling guards     A waiting thread sits on the other logical CPU of the pinned
 *                          core for the length of the scope, so that the system cannot put
 *                          another thread there: a kernel that shares its core runs at
 *                          about 60 percent of its speed. Once the scope uses the pool, the
 *                          sibling CPUs of every core of the pool are held too, to the end
 *                          of the scope. The guards (common/support/sibling_guard.h) wait
 *                          with an instruction that costs the timed threads nothing that
 *                          can be measured. No guard starts inside a virtual machine, or on
 *                          a CPU outside the set that the thread was confined to.
 *   the priority           The measuring thread is raised for the scope, where the system
 *                          allows it. Where it does not, the scope is still valid.
 * @endverbatim
 * A scope that is contended or unpinned is one that the library knows measured badly: its
 * winners serve the process and are not saved (_vfft_scope_nosave, read by the save in
 * vfft.c).
 *
 * Who enters it. Inside vfft_create, the first reading of the clock enters the scope:
 * vfft_now_ns is redefined at the end of this file to do so, and the split planner's readings
 * of the time-stamp counter call _vfft_scope_touch by name. The outermost create leaves the
 * scope when it returns (vfft.c). So no race can run outside the scope, and no way out of a
 * create can leave a pin, a priority, a guard or the lock behind. A create that finds its
 * row reads no clock and enters nothing. A caller that times code of its own enters the
 * scope through vfft_measure_begin and vfft_measure_end (vfft_measure.h), and a create
 * inside that scope enters nothing more.
 *
 * What is restored. The affinity and the priority of the thread return to what they were.
 * The pool does not pin its caller in a create, so a create leaves the thread as it found
 * it. An execute that uses the pool pins the calling thread for the length of the call and
 * puts it back (thread_pool_caller_arm, common/support/threads.h).
 *
 * What is not covered: other threads of the application on the measuring core, and the load
 * of other programs. Those are the user's to keep quiet.
 *
 * The state of a scope belongs to its thread; the settings belong to the process. vfft.c
 * includes this file, before every header that reads the clock.
 */
#ifndef VFFT_SUPPORT_RACE_SCOPE_H
#define VFFT_SUPPORT_RACE_SCOPE_H

#include <stdio.h>
#include <immintrin.h>
#include <x86intrin.h>
#include "common/support/threads.h" // the size of the pool; it brings windows.h or pthread.h
#if defined(_WIN32) && defined(_MSC_VER)
#  pragma comment(lib, "advapi32") // the lock's security descriptor is in advapi32, which is not linked by default here
#endif
#if defined(__linux__)
#  include <sched.h>
#  include <fcntl.h>
#  include <time.h>
#  include <errno.h>
#  include <sys/file.h>
#  include <sys/stat.h>
#  include <sys/resource.h>
#  include <sys/syscall.h>
#endif
#include "common/support/race_timing.h"   // vfft_now_ns, which the end of this file redefines
#include "common/support/cpu_cache.h"     // _vfft_cpuid
#include "common/support/cpu_topology.h"  // the performance cores and the sibling CPUs
#include "common/support/sibling_guard.h" // the guards, and the set of CPUs that this process may use
#include "common/support/replay.h"        // a replay measures nothing: its clock reading enters no scope

/*! What a scope reports. vfft_diagnostics.h repeats the two values as VFFT_MEASURE_CONTENDED
 *  and VFFT_MEASURE_UNPINNED. */
#define VFFT_SCOPE_CONTENDED 1 //!< the measurement lock was not obtained within the wait
#define VFFT_SCOPE_UNPINNED  2 //!< the thread is not pinned to a performance core

//! The settings of the process (vfft_measure_configure). All zero is the default.
typedef struct
{
    int pin;          //!< 0 the library's choice of core, 1 no pin, 2 pin_core
    int pin_core;
    int guard;        //!< 0 the wait instruction of the CPU, 1 no guard, 2 a guard that spins on PAUSE
    int priority;     //!< 0 raise the measuring thread, 1 leave it, 2 raise the whole process
    int lock_wait_ms; //!< 0 for VFFT_SCOPE_LOCK_WAIT_MS
} _vfs_cfg_t;
#ifdef VFFT_FLOAT
/*! The public measurement calls belong to the double library and serve both. So the float library
 *  measures under the settings of that library, and it records its scopes there (_vfs_last,
 *  _vfft_scope_count). vfft_measure.h defines the two accessors. */
_vfs_cfg_t *_vfs_cfg_shared(void);
#define _vfs_cfg (*_vfs_cfg_shared())
#else
static _vfs_cfg_t _vfs_cfg;
#endif
//! The default wait for the measurement lock, in milliseconds.
#define VFFT_SCOPE_LOCK_WAIT_MS 60000

/*! How deep this thread is inside vfft_create: 0 outside, 1 in the caller's create, more in a
 *  create that the library makes for a child plan or a clone. */
static _Thread_local int _vfft_create_depth;

//! The scope of this thread.
static _Thread_local struct
{
    int depth;       //!< how many times the scope was entered and not yet left
    int auto_on;     //!< 1 when a create entered it at its first reading of the clock; the outermost create leaves it
    int flags;       //!< VFFT_SCOPE_CONTENDED, VFFT_SCOPE_UNPINNED, or both
    int core;        //!< the logical CPU that the thread is pinned to; -1 for none
    int prio_raised; //!< what was raised: 1 the thread, 2 the process
    int lock_state;  //!< 1 held, 0 not obtained, -1 the system has none
    int guard_cpu;   //!< the sibling CPU that its own guard holds; -1 for none
    int guard_kind;  //!< how that guard waits: 1 TPAUSE, 2 MWAITX, 3 PAUSE
    int suppressed;  //!< 1 when the guard is turned off: the guards of the pool then stand down for the scope
#if defined(_WIN32)
    HANDLE lock;
    DWORD_PTR old_aff;
    int old_prio;
    DWORD old_class;
#elif defined(__linux__)
    int lock;
    cpu_set_t old_aff;
    int have_old_aff;
    int old_nice;
#endif
} _vfs;

//! The last scope of this thread, as vfft_measure_describe reports it.
typedef struct
{
    int valid, core, pcore, guard_kind, guard_cpu, prio, flags, lock_state;
} _vfs_last_t;
#ifdef VFFT_FLOAT
_vfs_last_t *_vfs_last_shared(void);
#define _vfs_last (*_vfs_last_shared())
extern long _vfft_scope_count;
#else
static _Thread_local _vfs_last_t _vfs_last;
long _vfft_scope_count = 0; //!< the scopes that this process has entered (vfft_measure_scopes)
#endif
/*! The scopes that this thread has entered. A create counts its own scopes with it: a scope
 *  that another thread enters meanwhile (vfft_measure_begin takes no create lock) is not the
 *  create's. */
static _Thread_local long _vfft_scope_count_thread;


/*! Holds the sibling CPU of the measuring core for the scope, and returns once a guard sits
 *  there. Nothing is held when the core has no sibling, inside a virtual machine, outside the
 *  set of CPUs that this thread was confined to, without a wait instruction, or with the guard
 *  turned off. */
static void _vfs_guard_start(int core)
{
    const int sib = vfft_topo_sibling(core);
    const int kind = (_vfs_cfg.guard == 2) ? 3 : _vfft_guard_kind();
    _vfs.guard_cpu = -1;
    _vfs.guard_kind = 0;
    if (_vfs_cfg.guard == 1 || sib < 0 || sib >= VFFT_GUARD_MAX_CPU || !kind || _vfft_guard_in_vm()) return;
    //! Outside the set that this thread was confined to: no thread of the library goes there.
    if (!_vfs_allowed(sib)) return;
    if (_vfft_guard_want(sib, kind))
    {
        _vfs.guard_cpu = sib;
        //! A guard that the pool keeps there serves, with its own way of waiting.
        _vfs.guard_kind = _vfft_guards[sib].kind;
    }
}
//! Lets the guard go.
static void _vfs_guard_stop(void)
{
    if (_vfs.guard_cpu >= 0)
        _vfft_guard_unwant(_vfs.guard_cpu);
    _vfs.guard_cpu = -1;
    _vfs.guard_kind = 0;
}


//! Says once that the process is waiting for another measurement.
static void _vfs_lock_wait_note(int wait_ms)
{
    static int said;
    if (said) return;
    said = 1;
    fprintf(stderr, "[measure] waiting for another VectorFFT measurement on this machine "
                    "(up to %d s)\n", wait_ms / 1000);
}

#if defined(__linux__)
/*! On Linux the lock nests by thread, as the Windows mutex does: the thread that holds it takes
 *  it again at once, and every other thread waits, those of this process too. A file lock
 *  belongs to an open file, so a second open by the holder would wait on itself; the holder
 *  keeps its one file descriptor and a depth instead. The two variables are thread-local and
 *  weak, so that every file that includes this header, the library and a tool with a scope of
 *  its own around a create, shares one pair. */
__attribute__((weak)) _Thread_local int _vfs_lock_fd_held = -1;
__attribute__((weak)) _Thread_local int _vfs_lock_depth = 0;
#endif

/*! Takes the measurement lock, waiting up to wait_ms. Returns 1 when it is held, 0 when it was
 *  not obtained in that time, and -1 when the system gives no lock. */
static int _vfs_lock_take(int wait_ms)
{
#if defined(_WIN32)
    /* Windows: a named mutex in the global namespace, one for the machine. The system releases
     * it when its holder dies, and the next taker then owns it. The empty access list lets
     * every account of the machine open it. */
    SECURITY_DESCRIPTOR sd;
    SECURITY_ATTRIBUTES sa;
    HANDLE h;
    ULONGLONG t0;
    InitializeSecurityDescriptor(&sd, SECURITY_DESCRIPTOR_REVISION);
    SetSecurityDescriptorDacl(&sd, TRUE, NULL, FALSE);
    sa.nLength = sizeof sa;
    sa.lpSecurityDescriptor = &sd;
    sa.bInheritHandle = FALSE;
    h = CreateMutexA(&sa, FALSE, "Global\\VectorFFT-measure");
    if (!h) h = OpenMutexA(SYNCHRONIZE, FALSE, "Global\\VectorFFT-measure");
    _vfs.lock = NULL;
    if (!h) return -1;
    t0 = GetTickCount64();
    for (;;)
    {
        const DWORD w = WaitForSingleObject(h, 100);
        int waited;
        if (w == WAIT_OBJECT_0 || w == WAIT_ABANDONED) { _vfs.lock = h; return 1; }
        if (w != WAIT_TIMEOUT) { CloseHandle(h); return -1; }
        waited = (int)(GetTickCount64() - t0);
        if (waited >= wait_ms) break;
        if (waited >= 2000) _vfs_lock_wait_note(wait_ms);
    }
    CloseHandle(h);
    return 0;
#elif defined(__linux__)
    /* Linux: a lock on one file that every account can open. It is released when its holder
     * dies. A file that exists is opened as it is: a /tmp with the sticky bit refuses to
     * create over the file of another account. */
    static const char *path = "/tmp/vectorfft-measure.lock";
    struct timespec a, n;
    int fd;
    if (_vfs_lock_depth > 0) //! this thread holds it already
    {
        _vfs_lock_depth++;
        _vfs.lock = _vfs_lock_fd_held;
        return 1;
    }
    fd = open(path, O_RDWR);
    if (fd < 0) fd = open(path, O_RDONLY);
    if (fd < 0)
    {
        fd = open(path, O_RDWR | O_CREAT, 0666);
        if (fd >= 0) (void)fchmod(fd, 0666);
    }
    _vfs.lock = -1;
    if (fd < 0) return -1;
    clock_gettime(CLOCK_MONOTONIC, &a);
    for (;;)
    {
        struct timespec ts = { 0, 20 * 1000000L };
        int waited;
        if (flock(fd, LOCK_EX | LOCK_NB) == 0)
        {
            _vfs_lock_fd_held = fd;
            _vfs_lock_depth = 1;
            _vfs.lock = fd;
            return 1;
        }
        if (errno != EWOULDBLOCK && errno != EINTR) { close(fd); return -1; }
        clock_gettime(CLOCK_MONOTONIC, &n);
        waited = (int)((n.tv_sec - a.tv_sec) * 1000L + (n.tv_nsec - a.tv_nsec) / 1000000L);
        if (waited >= wait_ms) break;
        if (waited >= 2000) _vfs_lock_wait_note(wait_ms);
        nanosleep(&ts, NULL);
    }
    close(fd);
    return 0;
#else
    (void)wait_ms;
    return -1;
#endif
}
//! Gives the lock back.
static void _vfs_lock_release(void)
{
#if defined(_WIN32)
    if (_vfs.lock) { ReleaseMutex(_vfs.lock); CloseHandle(_vfs.lock); _vfs.lock = NULL; }
#elif defined(__linux__)
    if (_vfs.lock >= 0)
    {
        if (--_vfs_lock_depth == 0) //! the outermost hold: the lock is given back
        {
            flock(_vfs_lock_fd_held, LOCK_UN);
            close(_vfs_lock_fd_held);
            _vfs_lock_fd_held = -1;
        }
        _vfs.lock = -1;
    }
#endif
}


//! Keeps the affinity of the calling thread as it is before the scope changes it.
static void _vfs_save_affinity(void)
{
#if defined(_WIN32)
    /* Windows has no call that reads the affinity of a thread. Setting it returns the old
     * mask, so it is set to the mask of the process and then put back. */
    DWORD_PTR pm = 0, sm = 0;
    _vfs.old_aff = 0;
    if (GetProcessAffinityMask(GetCurrentProcess(), &pm, &sm) && pm)
    {
        _vfs.old_aff = SetThreadAffinityMask(GetCurrentThread(), pm);
        if (_vfs.old_aff) SetThreadAffinityMask(GetCurrentThread(), _vfs.old_aff);
    }
#elif defined(__linux__)
    _vfs.have_old_aff = (pthread_getaffinity_np(pthread_self(), sizeof _vfs.old_aff, &_vfs.old_aff) == 0);
#endif
}
//! Puts the affinity back.
static void _vfs_restore_affinity(void)
{
#if defined(_WIN32)
    if (_vfs.old_aff) SetThreadAffinityMask(GetCurrentThread(), _vfs.old_aff);
#elif defined(__linux__)
    if (_vfs.have_old_aff) pthread_setaffinity_np(pthread_self(), sizeof _vfs.old_aff, &_vfs.old_aff);
#endif
}
//! Pins the calling thread to logical CPU c. Returns 1 when the system accepted it.
static int _vfs_pin_to(int c)
{
#if defined(_WIN32)
    return SetThreadAffinityMask(GetCurrentThread(), (DWORD_PTR)1 << c) != 0;
#elif defined(__linux__)
    cpu_set_t s;
    CPU_ZERO(&s);
    CPU_SET(c, &s);
    return pthread_setaffinity_np(pthread_self(), sizeof s, &s) == 0;
#else
    (void)c;
    return 0;
#endif
}
//! Tells whether logical CPU c is on a performance core.
static int _vfs_is_pcore(int c)
{
    const vfft_topology_t *t = vfft_topology();
    return c >= 0 && c < t->ncpu && t->pcore[c];
}

/*! Tells whether the measuring thread may take logical CPU c: the process may use it, and no
 *  worker of the pool is on its core. A worker spins between two hand-outs, and would take
 *  turns with the measuring thread. */
static int _vfs_core_free(int c)
{
    const int s = vfft_topo_sibling(c);
    return _vfs_allowed(c) && !thread_pool_worker_on(c) && (s < 0 || !thread_pool_worker_on(s));
}

//! Pins the calling thread. Returns the logical CPU, or -1 when the thread stays where it is.
static int _vfs_pin_pick(void)
{
    const int c0 = thread_pool_caller_cpu();
    int k, c, pass;
    if (_vfs_cfg.pin == 1) return -1; //! the pin is turned off
    if (_vfs_cfg.pin == 2)
        return (_vfs_allowed(_vfs_cfg.pin_core) && _vfs_pin_to(_vfs_cfg.pin_core)) ? _vfs_cfg.pin_core : -1;
    //! The core that the pool left to its caller (common/support/threads.h).
    if (c0 >= 0 && _vfs_is_pcore(c0) && _vfs_allowed(c0) && _vfs_pin_to(c0))
        return c0;
    /* Without a pool, or when the pool left its caller an efficiency core: the second
     * performance core, then the others in turn, the first one last. The first pass takes the
     * first logical CPU of each core; the second pass, for a mask that allows only sibling
     * CPUs, takes the other one. */
    for (pass = 0; pass < 2; pass++)
    {
        for (k = 1; (c = vfft_topo_pcore_cpu(k)) >= 0; k++)
        {
            if (pass) c = vfft_topo_sibling(c);
            if (c >= 0 && _vfs_core_free(c) && _vfs_pin_to(c)) return c;
        }
        c = vfft_topo_pcore_cpu(0);
        if (pass && c >= 0) c = vfft_topo_sibling(c);
        if (c >= 0 && _vfs_core_free(c) && _vfs_pin_to(c)) return c;
    }
    //! The workers are on every performance core: the core that the pool left to its caller.
    return c0 >= 0 && _vfs_allowed(c0) && _vfs_pin_to(c0) ? c0 : -1;
}


//! Raises the priority of the measuring thread, or of the process when the settings say so.
static void _vfs_priority_raise(void)
{
    _vfs.prio_raised = 0;
    if (_vfs_cfg.priority == 1) return;
#if defined(_WIN32)
    if (_vfs_cfg.priority == 2)
    {
        _vfs.old_class = GetPriorityClass(GetCurrentProcess());
        if (_vfs.old_class && _vfs.old_class != HIGH_PRIORITY_CLASS && _vfs.old_class != REALTIME_PRIORITY_CLASS &&
            SetPriorityClass(GetCurrentProcess(), HIGH_PRIORITY_CLASS))
            _vfs.prio_raised = 2;
        return;
    }
    _vfs.old_prio = GetThreadPriority(GetCurrentThread());
    if (_vfs.old_prio != THREAD_PRIORITY_ERROR_RETURN && _vfs.old_prio < THREAD_PRIORITY_HIGHEST &&
        SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_HIGHEST))
        _vfs.prio_raised = 1;
#elif defined(__linux__)
    {
        const id_t who = (_vfs_cfg.priority == 2) ? 0 : (id_t)syscall(SYS_gettid);
        errno = 0;
        _vfs.old_nice = getpriority(PRIO_PROCESS, who);
        if (errno == 0 && _vfs.old_nice > -10 && setpriority(PRIO_PROCESS, who, -10) == 0)
            _vfs.prio_raised = (_vfs_cfg.priority == 2) ? 2 : 1;
    }
#endif
}
//! Puts the priority back.
static void _vfs_priority_restore(void)
{
    if (!_vfs.prio_raised) return;
#if defined(_WIN32)
    if (_vfs.prio_raised == 2) SetPriorityClass(GetCurrentProcess(), _vfs.old_class);
    else SetThreadPriority(GetCurrentThread(), _vfs.old_prio);
#elif defined(__linux__)
    setpriority(PRIO_PROCESS, _vfs.prio_raised == 2 ? 0 : (id_t)syscall(SYS_gettid), _vfs.old_nice);
#endif
    _vfs.prio_raised = 0;
}


//! Records the scope for vfft_measure_describe.
static void _vfs_note(void)
{
    _vfs_last.valid = 1;
    _vfs_last.core = _vfs.core;
    _vfs_last.pcore = _vfs_is_pcore(_vfs.core);
    _vfs_last.guard_kind = _vfs.guard_kind;
    _vfs_last.guard_cpu = _vfs.guard_cpu;
    _vfs_last.prio = _vfs.prio_raised;
    _vfs_last.flags = _vfs.flags;
    _vfs_last.lock_state = _vfs.lock_state;
}

/*!
 * @brief Enters the measurement scope on this thread.
 *
 * The first entry takes the lock, pins the thread, raises its priority and starts the guard,
 * in that sequence. A nested entry only counts.
 *
 * @return the flags of the scope: 0, or VFFT_SCOPE_CONTENDED and VFFT_SCOPE_UNPINNED
 */
static int _vfs_enter(void)
{
    static int said_contended, said_unpinned;
    const int wait_ms = _vfs_cfg.lock_wait_ms > 0 ? _vfs_cfg.lock_wait_ms : VFFT_SCOPE_LOCK_WAIT_MS;
    if (_vfs.depth++ > 0)
        return _vfs.flags;
    _vfs.flags = 0;
    _vfft_scope_count++;
    _vfft_scope_count_thread++;
    _vfs_proc_set_read();
    _vfs.lock_state = _vfs_lock_take(wait_ms);
    if (_vfs.lock_state == 0)
    {
        _vfs.flags |= VFFT_SCOPE_CONTENDED;
        if (!said_contended)
        {
            said_contended = 1;
            fprintf(stderr, "[measure] another VectorFFT measurement still holds this machine after %d ms: "
                            "this race runs beside it, and its winner is kept for this process only\n", wait_ms);
        }
    }
    _vfs_save_affinity();
    _vfs.core = _vfs_pin_pick();
    if (!_vfs_is_pcore(_vfs.core))
    {
        _vfs.flags |= VFFT_SCOPE_UNPINNED;
        if (!said_unpinned)
        {
            said_unpinned = 1;
            fprintf(stderr, "[measure] this thread is not pinned to a P-core (%s): its races run there, "
                            "and their winners are kept for this process only\n",
                    _vfs_cfg.pin == 1 ? "the pin is turned off"
                    : _vfs.core >= 0 ? "the configured core is not one" : "none is allowed to this process");
        }
    }
    _vfs_priority_raise();
    _vfs.guard_cpu = -1;
    _vfs.guard_kind = 0;
    if (_vfs.core >= 0)
        _vfs_guard_start(_vfs.core);
    //! The guard is turned off: the guards of the pool stand down for the scope too.
    if (_vfs_cfg.guard == 1)
    {
        _vfft_guard_suppress_add(1);
        _vfs.suppressed = 1;
    }
    //! Once the scope uses the pool, every guard of the pool holds to the end of the scope.
    else
        _thread_pool_pin.scope = 1;
    _vfs_note();
    return _vfs.flags;
}

//! Leaves the scope. The outermost exit undoes what the entry did, in reverse.
static void _vfs_leave(void)
{
    if (_vfs.depth <= 0)
        return;
    if (--_vfs.depth > 0)
        return;
    _vfs_guard_stop();
    if (_thread_pool_pin.scope == 2)
        _vfft_guard_hold_drop(); //! the guards of the pool follow their workers again
    _thread_pool_pin.scope = 0;
    if (_vfs.suppressed)
    {
        _vfft_guard_suppress_add(-1);
        _vfs.suppressed = 0;
    }
    _vfs_priority_restore();
    _vfs_restore_affinity();
    _vfs_lock_release();
    _vfs.core = -1;
    _vfs.flags = 0;
}

/*! Called before every reading of the clock, with the file and the line of the reading.
 *  Inside a create that has not entered the scope yet, it enters it; the outermost vfft_create
 *  leaves it. That first reading is where a create starts to measure, and one line says so: a
 *  create that measures can take seconds, where one that finds its row returns at once.
 *  In a replay (replay.h) nothing is entered: no lock, pin, priority or guard. The reading is
 *  a refusal of the replay that names its place; the place should have refused before it. */
static inline void _vfft_scope_touch(const char *file, int line)
{
    if (vfft_replaying())
    {
        vfft_replay_refuse("the create reached a measurement (a reading of the clock at %s:%d)",
                           vfft_replay_place(file), line);
        return;
    }
    if (_vfft_create_depth > 0 && _vfs.depth == 0)
    {
        fprintf(stderr, "[measure] vfft_create is measuring this transform: seconds, up to minutes for the largest; "
                        "a create that finds the winner in wisdom reads it at once\n");
        _vfs_enter();
        _vfs.auto_on = 1;
    }
}
//! Called when the outermost create returns: leaves the scope that the create entered.
static inline void _vfft_scope_create_done(void)
{
    if (_vfs.auto_on)
    {
        _vfs.auto_on = 0;
        _vfs_leave();
    }
}
/*! Tells whether the scope of this thread measures under conditions that the library knows are
 *  bad. The winners of such a scope serve the process and are not saved. */
static inline int _vfft_scope_nosave(void)
{
    return _vfs.depth > 0 && _vfs.flags != 0;
}
/*! Tells, before anything is measured, whether the winners of this thread could be saved. Inside a
 *  scope it is the answer of that scope. Outside one it is whether the thread may be pinned to a
 *  performance core. Whether another process holds the measurement lock is known only once the
 *  scope is entered. */
static inline int _vfft_scope_may_save(void)
{
    int k, c;
    if (_vfs.depth > 0)
        return !_vfs.flags;
    if (_vfs_cfg.pin == 1)
        return 0; //! the pin is turned off
    if (_vfs_cfg.pin == 2)
        return _vfs_allowed(_vfs_cfg.pin_core) && _vfs_is_pcore(_vfs_cfg.pin_core);
    for (k = 0; (c = vfft_topo_pcore_cpu(k)) >= 0; k++)
        if (_vfs_allowed(c) || _vfs_allowed(vfft_topo_sibling(c)))
            return 1;
    return 0;
}

/* Every reading of the clock in the library passes the scope: vfft_now_ns is redefined to
 * touch it first. A test that watches those readings defines VFFT_CLOCK_PROBE as an
 * expression to evaluate at each one, after the scope was touched. */
#ifdef VFFT_CLOCK_PROBE
#  define vfft_now_ns() (_vfft_scope_touch(__FILE__, __LINE__), (void)(VFFT_CLOCK_PROBE), vfft_now_ns())
#else
#  define vfft_now_ns() (_vfft_scope_touch(__FILE__, __LINE__), vfft_now_ns())
#endif

#endif // VFFT_SUPPORT_RACE_SCOPE_H
