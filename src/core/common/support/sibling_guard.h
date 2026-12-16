/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/*!
 * @file sibling_guard.h
 * @brief The sibling guards: a waiting thread on the sibling CPU of each core that the
 *        library times or runs on, so that no other thread shares that core.
 *
 * Why. A thread on the other logical CPU of one of our cores shares the execution units of
 * the core, and our thread there runs at about half its speed. A threaded execute is a
 * sequence of fork-joins over an equal, fixed split, so every phase waits for that one
 * thread: a whole process can run more than two times slower. A guard holds the sibling
 * CPU. To the operating system the CPU is busy, so the scheduler puts other threads
 * elsewhere; to the core, the waiting guard takes almost nothing. It waits with the timed
 * wait of the host that costs the core nothing: TPAUSE into C0.2 (WAITPKG, on Intel), or
 * MONITORX and MWAITX (on AMD). Only where the settings of the measurement ask for one, it
 * is a PAUSE spinner, which costs the guarded thread about an eighth of its speed.
 *
 * One guard for each logical CPU, kept by whoever holds it:
 * @verbatim
 *   the measurement scope   The sibling CPU of the measuring thread's core, for the length
 *   (race_scope.h)          of the scope. Once the scope uses the thread pool, every guard
 *                           of the pool as well, to the end of the scope
 *                           (_vfft_guard_hold_take): no guard parks between two candidates,
 *                           and none is missing while another engine is timed. A scope
 *                           uses the pool when a race in it forks onto the pool or grows
 *                           it, or when a caller's own scope begins while the pool exists.
 *                           A race at one thread that does neither keeps the single guard.
 *                           A scope with the guard turned off parks the guards of the pool
 *                           for its length (_vfft_guard_suppress_add).
 *   the thread pool         The sibling CPU of each worker's core, and of the core that the
 *   (threads.h)             pool leaves to its caller, while that worker is awake: at work,
 *                           or spinning for the block time. Worker 0 stands for the core of
 *                           the caller. A worker that parks has its guard parked within one
 *                           wait, about 35 microseconds; the wake of the worker wakes the
 *                           guard.
 * @endverbatim
 * Where no guard starts:
 * @verbatim
 *   in a virtual machine    The sibling of a guest's CPU is not the sibling of a core, and a
 *                           waiting guard still occupies a CPU of the host: in WSL2 the
 *                           guards of the pool made it up to two times slower.
 *   no sibling              The core has one logical CPU.
 *   not allowed             The sibling CPU is outside the set that the process may run on.
 *   a worker's CPU          A worker of the pool runs on that CPU.
 *   no wait instruction     The CPU has neither TPAUSE nor MWAITX. A PAUSE spinner that a
 *                           scope asks for still starts.
 * @endverbatim
 * The effect of the guards is measured on Windows, on an Intel hybrid part. On Linux on
 * real hardware and on AMD they run, and their effect is not measured
 * (common/support/README.md).
 *
 * Also here, because the scope and the pool both read it: the set that this process may run
 * on (_vfs_allowed), and the number of cores in it (_vfs_cores). The file stands alone:
 * threads.h includes it, and so does every program that includes threads.h.
 */
#ifndef VFFT_SUPPORT_SIBLING_GUARD_H
#define VFFT_SUPPORT_SIBLING_GUARD_H

#include <immintrin.h>
#include <x86intrin.h>
#include "cpu_cache.h"    // _vfft_cpuid
#include "cpu_topology.h" // vfft_topo_sibling; it brings windows.h
#if defined(__linux__)
#  include <pthread.h>
#  include <sched.h>
#  include <time.h>
#endif

#define VFFT_GUARD_MAX_CPU 64 //!< the CPUs that a 64-bit mask names: processor group 0 on Windows

/*!
 * @name The wait instructions of the host
 * @{
 */

//! Returns 1 when the CPU has TPAUSE (WAITPKG): CPUID leaf 7, subleaf 0, ECX bit 5.
static inline int _vfs_has_waitpkg(void)
{
    unsigned r[4] = { 0, 0, 0, 0 };
#if VFFT_CPU_HAVE_CPUID
    _vfft_cpuid(7, 0, r);
#endif
    return (int)((r[2] >> 5) & 1u);
}
/*! Returns 1 when the CPU has MONITORX and MWAITX, the timed wait of user code on AMD: CPUID
 *  leaf 0x80000001, ECX bit 29. A Zen 4 part has it, and reports no WAITPKG. */
static inline int _vfs_has_monitorx(void)
{
    unsigned r[4] = { 0, 0, 0, 0 };
#if VFFT_CPU_HAVE_CPUID
    _vfft_cpuid(0x80000000u, 0, r);
    if (r[0] < 0x80000001u) return 0;
    _vfft_cpuid(0x80000001u, 0, r);
#endif
    return (int)((r[2] >> 29) & 1u);
}

/*! Waits in C0.2 for one slice: it asks for 200000 ticks of the time-stamp counter, and the
 *  system caps the slice at about 35 microseconds. The CPU is busy to the scheduler and
 *  costs its sibling nothing. The loop around this call is the guard. */
__attribute__((target("waitpkg")))
static inline void _vfs_tpause_slice(void)
{
    _tpause(0, __rdtsc() + 200000ull);
}
/*! The same slice with MONITORX and MWAITX, written as their bytes. MONITORX is 0f 01 fa,
 *  with the address in EAX. MWAITX is 0f 01 fb, with the C-state hint in EAX, the timeout in
 *  ticks of the time-stamp counter in EBX, and bit 1 of ECX to enable the timeout. The
 *  order of the operands of the intrinsics has differed between compilers; the contract of
 *  the registers has not, and the delay loop of Linux uses it. The word that is watched is
 *  a stack slot of the guard that is never written, so only the timer ends the wait: about
 *  200000 ticks, the slice of TPAUSE. */
static inline void _vfs_mwaitx_slice(volatile int *watch)
{
    __asm__ __volatile__(".byte 0x0f, 0x01, 0xfa" :: "a"((void *)watch), "c"(0), "d"(0));
    __asm__ __volatile__(".byte 0x0f, 0x01, 0xfb" :: "a"(0u), "b"(200000u), "c"(2u));
}

//! @}

/*!
 * @name A virtual machine
 * @{
 */

/*! Returns 1 when this process runs in a guest of a hypervisor. CPUID leaf 1, ECX bit 31,
 *  says that a hypervisor is present, and it is set on a Windows host as well, which runs
 *  as the root partition of Hyper-V. There the privilege flags of Hyper-V (leaf 0x40000003,
 *  EBX bit 0: the right to create partitions) are 1, and in a guest such as WSL2 they are
 *  0. So a guest is that bit with the vendor of another hypervisor (leaf 0x40000000), or
 *  Hyper-V without that flag. */
static inline int _vfft_guard_in_vm(void)
{
    static int vm = -1;
    if (vm < 0)
    {
        unsigned r[4] = { 0, 0, 0, 0 };
        int v = 0;
#if VFFT_CPU_HAVE_CPUID
        _vfft_cpuid(1, 0, r);
        if ((r[2] >> 31) & 1u)
        {
            v = 1;
            _vfft_cpuid(0x40000000u, 0, r);
            //! The vendor "Microsoft Hv": the root partition has the flag, a guest has not.
            if (r[1] == 0x7263694Du && r[2] == 0x666F736Fu && r[3] == 0x76482074u && r[0] >= 0x40000003u)
            {
                _vfft_cpuid(0x40000003u, 0, r);
                v = !(r[1] & 1u);
            }
        }
#endif
        vm = v;
    }
    return vm;
}

//! @}

/*!
 * @name The set that this process may run on
 * @{
 */

/* Windows keeps such a set: the affinity mask of the process. Linux does not: the mask of a
 * thread is all there is, a cgroup or taskset confines through it, and the library itself
 * narrows the mask of a thread (the scope pins the measuring thread, a worker pins itself).
 * So on Linux the set is read once, from the first thread that reaches the pinning code of
 * the library, before anything is pinned (race_scope.h, the pool sites of vfft.c, the
 * guards of the pool). vfft_measure_confine replaces it.
 *
 * On Linux a mask of one core has two meanings. Whoever started the process may have confined
 * it to that core, or the program has pinned this one thread there, which says nothing about
 * its other threads. The mask at the load of the library tells them apart: a program that is
 * linked with the library has run none of its own code by then. */
#if defined(_WIN32)
/*! Returns the set of the process. Windows gives an empty one for a process with threads in
 *  more than one processor group: every CPU counts then. */
static inline unsigned long long _vfs_process_mask(void)
{
    DWORD_PTR pm = 0, sm = 0;
    return GetProcessAffinityMask(GetCurrentProcess(), &pm, &sm) && pm ? (unsigned long long)pm : ~0ull;
}
#elif defined(__linux__)
static cpu_set_t _vfs_proc_set;
static int _vfs_proc_set_state; //!< 0 = not read, 1 = read, -1 = it cannot be read
static cpu_set_t _vfs_load_set; //!< the mask when the library was loaded
static int _vfs_load_set_ok;    //!< 1 = that mask was read
//! Reads the mask when the library is loaded.
__attribute__((constructor)) static void _vfs_load_set_read(void)
{
    _vfs_load_set_ok = (sched_getaffinity(0, sizeof _vfs_load_set, &_vfs_load_set) == 0);
}
//! Tells whether the CPUs of s are all on one physical core.
static inline int _vfs_one_core(const cpu_set_t *s)
{
    const vfft_topology_t *t = vfft_topology();
    int c, core = -1, cores = 0;
    for (c = 0; c < CPU_SETSIZE && cores < 2; c++)
        if (CPU_ISSET(c, s))
        {
            const int k = c < t->ncpu ? t->core[c] : VFFT_TOPO_MAX_CPU + c; //! a CPU past the table: a core of its own
            cores += !cores || k != core;
            core = k;
        }
    return cores == 1;
}
//! Reads into s the set as it is now, by the rule above. Returns 0 when it cannot be read.
static inline int _vfs_set_now(cpu_set_t *s)
{
    if (sched_getaffinity(0, sizeof *s, s) != 0)
        return 0;
    if (_vfs_load_set_ok && _vfs_one_core(s))
        *s = _vfs_load_set;
    return 1;
}
#endif
//! Reads the set, once. Only Linux has something to read.
static inline void _vfs_proc_set_read(void)
{
#if defined(__linux__)
    if (_vfs_proc_set_state == 0)
        _vfs_proc_set_state = _vfs_set_now(&_vfs_proc_set) ? 1 : -1;
#endif
}
//! Returns 1 when a thread of this process may run on logical CPU c.
static inline int _vfs_allowed(int c)
{
#if defined(_WIN32)
    return c >= 0 && c < 64 && ((_vfs_process_mask() >> c) & 1);
#elif defined(__linux__)
    if (c < 0 || c >= CPU_SETSIZE) return 0;
    _vfs_proc_set_read();
    return _vfs_proc_set_state == 1 ? (CPU_ISSET(c, &_vfs_proc_set) ? 1 : 0) : 1;
#else
    (void)c;
    return 0;
#endif
}
/*!
 * @brief Returns how many cores this process has for a plan: its performance cores.
 *
 * A core counts when the process may use one of its logical CPUs. The kinds are not added up,
 * because every thread of a plan has an equal share, and all wait for the slowest. A process
 * that may use no performance core gets the number of its efficiency cores.
 *
 * On Linux the question does not settle the set (_vfs_proc_set): a program may ask first, and
 * confine itself before its first plan.
 *
 * @return at least 1
 */
static inline int _vfs_cores(void)
{
    const vfft_topology_t *t = vfft_topology();
    unsigned char counted[VFFT_TOPO_MAX_CPU];
    int c, kind, n = 0;
#if defined(_WIN32)
    const unsigned long long set = _vfs_process_mask();
#elif defined(__linux__)
    cpu_set_t set = _vfs_proc_set;
    const int known = _vfs_proc_set_state == 1 || _vfs_set_now(&set);
#endif
    for (kind = 1; kind >= 0 && !n; kind--) //! 1 the performance cores, 0 the others
    {
        memset(counted, 0, sizeof counted);
        for (c = 0; c < t->ncpu; c++)
        {
            const int k = t->core[c];
            if (k < 0 || t->pcore[c] != kind || counted[k])
                continue;
#if defined(_WIN32)
            if (c >= 64 || !((set >> c) & 1))
                continue;
#elif defined(__linux__)
            if (known && !CPU_ISSET(c, &set))
                continue;
#endif
            counted[k] = 1;
            n++;
        }
    }
    return n ? n : 1;
}

//! @}

/*!
 * @name The guards
 * @{
 */

/*! One guard: the guard of logical CPU c is _vfft_guards[c]. A guard whose pin is refused
 *  ends at once and leaves placed = -1. The guard sets `parked` and a waker reads it. A
 *  guard of the pool follows the `parked` flag of one worker through `link`: it is awake
 *  while that flag is 0. */
typedef struct
{
    volatile int stop;                 //!< 1 = end
    volatile int placed;               //!< 1 = pinned to its CPU; -1 = the pin was refused
    volatile int parked;               //!< 1 = it waits on its event
    volatile int kind;                 //!< its wait: 1 TPAUSE, 2 MWAITX, 3 PAUSE
    volatile int want;                 //!< the measurement scopes that hold this CPU
    volatile int pool;                 //!< 1 = the pool holds it
    const volatile int *volatile link; //!< the `parked` flag of the worker that it follows
    int live;                          //!< 1 = a thread was started and is not joined
    int barred;                        //!< 1 = a worker runs on this CPU: no guard goes there
#if defined(_WIN32)
    HANDLE th, ev;                     //!< ev resets itself, so an early wake is kept
#elif defined(__linux__)
    pthread_t th;
    pthread_mutex_t mu;
    pthread_cond_t cv;
    int sync;                          //!< 1 = mu and cv are initialised
    volatile int wake;                 //!< a wake that comes before the wait is kept
#endif
} _vfft_guard_t;

static _vfft_guard_t _vfft_guards[VFFT_GUARD_MAX_CPU]; //!< one for each logical CPU
//! The scopes that use the pool: above 0, every guard of the pool is awake.
static volatile int _vfft_guard_hold;
//! The scopes that measure with the guard off: above 0, the pool's guards park.
static volatile int _vfft_guard_suppress;

/* The lock of the table, for starting, ending and assigning guards. The lock of the pool may
 * be held around it, and never the other way round. Waking a guard takes no lock. */
#if defined(_WIN32)
static CRITICAL_SECTION _vfft_guard_cs;
static volatile LONG _vfft_guard_cs_init = 0;
static inline void _vfft_guard_lock(void)
{
    if (_vfft_guard_cs_init != 2)
    {
        if (InterlockedCompareExchange(&_vfft_guard_cs_init, 1, 0) == 0)
        {
            InitializeCriticalSection(&_vfft_guard_cs);
            InterlockedExchange(&_vfft_guard_cs_init, 2);
        }
        else
            while (_vfft_guard_cs_init != 2) _mm_pause();
    }
    EnterCriticalSection(&_vfft_guard_cs);
}
static inline void _vfft_guard_unlock(void) { LeaveCriticalSection(&_vfft_guard_cs); }
/* These two are sequentially consistent: XCHG and LOCK XADD are full fences on x86. Every
 * park and every wake below needs its store ordered before the load that follows it. */
static inline void _vfft_guard_store(volatile int *p, int v) { InterlockedExchange((volatile LONG *)p, (LONG)v); }
static inline void _vfft_guard_add(volatile int *p, int d) { InterlockedExchangeAdd((volatile LONG *)p, (LONG)d); }
#elif defined(__linux__)
static pthread_mutex_t _vfft_guard_cs = PTHREAD_MUTEX_INITIALIZER;
static inline void _vfft_guard_lock(void) { pthread_mutex_lock(&_vfft_guard_cs); }
static inline void _vfft_guard_unlock(void) { pthread_mutex_unlock(&_vfft_guard_cs); }
static inline void _vfft_guard_store(volatile int *p, int v) { __atomic_store_n(p, v, __ATOMIC_SEQ_CST); }
static inline void _vfft_guard_add(volatile int *p, int d) { (void)__atomic_add_fetch(p, d, __ATOMIC_SEQ_CST); }
#else
static inline void _vfft_guard_lock(void) {}
static inline void _vfft_guard_unlock(void) {}
static inline void _vfft_guard_store(volatile int *p, int v) { *p = v; }
static inline void _vfft_guard_add(volatile int *p, int d) { *p += d; }
#endif

/*! Returns the wait that a guard uses on this host: 1 TPAUSE, 2 MWAITX; 0 = no guard,
 *  because the CPU has neither instruction or the process is in a virtual machine. */
static inline int _vfft_guard_kind(void)
{
    static int k = -1;
    if (k < 0)
        k = _vfft_guard_in_vm() ? 0 : _vfs_has_waitpkg() ? 1 : _vfs_has_monitorx() ? 2 : 0;
    return k;
}

/*! Returns 1 when guard g holds its CPU now. Either a scope wants it; or the pool holds it,
 *  no scope parks the guards of the pool, and one of two is true: a scope uses the pool, or
 *  the worker that the guard follows is awake. */
static inline int _vfft_guard_awake(const _vfft_guard_t *g)
{
    if (g->want > 0)
        return 1;
    return g->pool && _vfft_guard_suppress <= 0 && (_vfft_guard_hold > 0 || (g->link && !*g->link));
}

/*! Wakes guard g when it is parked. Call it after a fenced store that may have made the
 *  guard awake. The exchange is that of Dekker, as in the park of the pool: the guard stores
 *  parked = 1 and then reads again what keeps it awake; the waker stores that and then
 *  reads parked. So one of the two always sees the other. */
static inline void _vfft_guard_poke(_vfft_guard_t *g)
{
    if (!g->parked)
        return;
#if defined(_WIN32)
    SetEvent(g->ev);
#elif defined(__linux__)
    pthread_mutex_lock(&g->mu);
    g->wake = 1;
    pthread_cond_signal(&g->cv);
    pthread_mutex_unlock(&g->mu);
#endif
}

//! Parks guard g until a wake, a stop, or a reason to hold its CPU. Its own thread calls it.
static inline void _vfft_guard_park(_vfft_guard_t *g)
{
#if defined(_WIN32)
    _vfft_guard_store(&g->parked, 1);
    if (!g->stop && !_vfft_guard_awake(g))
        WaitForSingleObject(g->ev, INFINITE);
    _vfft_guard_store(&g->parked, 0);
#elif defined(__linux__)
    pthread_mutex_lock(&g->mu);
    _vfft_guard_store(&g->parked, 1);
    while (!g->stop && !g->wake && !_vfft_guard_awake(g))
        pthread_cond_wait(&g->cv, &g->mu);
    g->wake = 0;
    _vfft_guard_store(&g->parked, 0);
    pthread_mutex_unlock(&g->mu);
#else
    (void)g;
#endif
}

//! The loop of a guard: it waits while it holds its CPU, and parks while it does not.
static inline void _vfft_guard_body(_vfft_guard_t *g)
{
    volatile int watch = 0;
    int low = 0; //! 1 = the thread runs at the lowest priority, as a PAUSE spinner does
    while (!g->stop)
    {
        const int k = g->kind;
#if defined(_WIN32)
        if ((k == 3) != low)
        {
            low = (k == 3);
            SetThreadPriority(GetCurrentThread(), low ? THREAD_PRIORITY_LOWEST : THREAD_PRIORITY_NORMAL);
        }
#endif
        if (!_vfft_guard_awake(g))
            _vfft_guard_park(g);
        else if (k == 1)
            _vfs_tpause_slice();
        else if (k == 2)
            _vfs_mwaitx_slice(&watch);
        else
            _mm_pause();
    }
    (void)low;
}
// The thread of a guard: it pins itself to its CPU and runs the loop. A refused pin ends it.
#if defined(_WIN32)
static inline DWORD WINAPI _vfft_guard_thread(LPVOID arg)
{
    _vfft_guard_t *g = (_vfft_guard_t *)arg;
    if (!SetThreadAffinityMask(GetCurrentThread(), (DWORD_PTR)1 << (int)(g - _vfft_guards)))
    {
        g->placed = -1;
        return 0;
    }
    g->placed = 1;
    _vfft_guard_body(g);
    return 0;
}
#elif defined(__linux__)
static inline void *_vfft_guard_thread(void *arg)
{
    _vfft_guard_t *g = (_vfft_guard_t *)arg;
    cpu_set_t s;
    CPU_ZERO(&s);
    CPU_SET((int)(g - _vfft_guards), &s);
    if (pthread_setaffinity_np(pthread_self(), sizeof s, &s) != 0)
    {
        g->placed = -1;
        return NULL;
    }
    g->placed = 1;
    _vfft_guard_body(g);
    return NULL;
}
#endif

//! Starts the thread of g with the wait `kind`. The caller holds the lock of the table.
static inline void _vfft_guard_launch(_vfft_guard_t *g, int kind)
{
    g->stop = 0;
    g->placed = 0;
    g->parked = 0;
    g->kind = kind;
#if defined(_WIN32)
    if (!g->ev)
        g->ev = CreateEvent(NULL, FALSE, FALSE, NULL);
    else
        ResetEvent(g->ev);
    g->th = g->ev ? CreateThread(NULL, 0, _vfft_guard_thread, g, 0, NULL) : NULL;
    g->live = (g->th != NULL);
#elif defined(__linux__)
    if (!g->sync)
    {
        pthread_mutex_init(&g->mu, NULL);
        pthread_cond_init(&g->cv, NULL);
        g->sync = 1;
    }
    g->wake = 0;
    g->live = (pthread_create(&g->th, NULL, _vfft_guard_thread, g) == 0);
#else
    (void)kind;
    g->live = 0;
#endif
}
//! Ends the thread of g and joins it. The caller holds the lock of the table.
static inline void _vfft_guard_end(_vfft_guard_t *g)
{
    if (!g->live)
        return;
    _vfft_guard_store(&g->stop, 1);
#if defined(_WIN32)
    SetEvent(g->ev); //! it is parked or about to park: the event keeps the wake
    WaitForSingleObject(g->th, INFINITE);
    CloseHandle(g->th);
    g->th = NULL;
#elif defined(__linux__)
    pthread_mutex_lock(&g->mu);
    g->wake = 1;
    pthread_cond_signal(&g->cv);
    pthread_mutex_unlock(&g->mu);
    pthread_join(g->th, NULL);
#endif
    g->live = 0;
    g->placed = 0;
    g->parked = 0;
}

/*! Waits until guard g, which was told to hold its CPU, is up. A parked guard takes
 *  microseconds to wake, and up to several milliseconds when a thread of another program
 *  runs on its CPU. The wait is bounded: 10^8 ticks of the time-stamp counter from t0, some
 *  tens of milliseconds. Past that the caller goes on. */
static inline void _vfft_guard_wait_up(const _vfft_guard_t *g, unsigned long long t0)
{
    while (g->live && g->placed > 0 && g->parked && _vfft_guard_awake(g) && __rdtsc() - t0 < 100000000ull)
        _mm_pause();
}

//! @}

/*!
 * @name For the measurement scope (race_scope.h)
 * @{
 */

/*!
 * @brief A scope holds a CPU: the sibling CPU of its measuring core.
 *
 * A guard that the pool keeps there already serves, with its own wait. The call returns once
 * a guard sits there; a thread that takes more than a second to start is left to arrive.
 *
 * @param cpu   the logical CPU to hold
 * @param kind  the wait: 1 TPAUSE, 2 MWAITX, 3 a PAUSE spinner; 0 asks for no guard
 * @return 1 when the CPU is held, else 0
 */
static inline int _vfft_guard_want(int cpu, int kind)
{
    _vfft_guard_t *g;
    int fresh = 0;
    if (cpu < 0 || cpu >= VFFT_GUARD_MAX_CPU || !kind || _vfft_guard_in_vm())
        return 0;
    g = &_vfft_guards[cpu];
    _vfft_guard_lock();
    if (g->barred)
    {
        _vfft_guard_unlock();
        return 0;
    }
    _vfft_guard_add(&g->want, 1);
    if (g->live && g->placed < 0)
        _vfft_guard_end(g); //! an earlier pin there was refused, and that thread has ended
    if (!g->live)
    {
        _vfft_guard_launch(g, kind);
        fresh = 1;
    }
    else
        _vfft_guard_poke(g);
    _vfft_guard_unlock();
    if (!fresh)
        _vfft_guard_wait_up(g, __rdtsc()); //! the guard of the pool, parked with its worker
    else
    {
#if defined(_WIN32)
        const ULONGLONG t0 = GetTickCount64();
        while (g->live && !g->placed && GetTickCount64() - t0 < 1000) Sleep(0);
#elif defined(__linux__)
        struct timespec a, n;
        clock_gettime(CLOCK_MONOTONIC, &a);
        n = a;
        while (g->live && !g->placed && (n.tv_sec - a.tv_sec) * 1000L + (n.tv_nsec - a.tv_nsec) / 1000000L < 1000)
        {
            sched_yield();
            clock_gettime(CLOCK_MONOTONIC, &n);
        }
#endif
    }
    if (g->live && g->placed >= 0)
        return 1;
    _vfft_guard_lock(); //! refused: the thread ended, or never started
    _vfft_guard_add(&g->want, -1);
    if (!g->pool)
        _vfft_guard_end(g);
    _vfft_guard_unlock();
    return 0;
}
//! A scope lets a CPU go: its guard ends unless the pool or another scope holds it.
static inline void _vfft_guard_unwant(int cpu)
{
    _vfft_guard_t *g;
    if (cpu < 0 || cpu >= VFFT_GUARD_MAX_CPU)
        return;
    g = &_vfft_guards[cpu];
    _vfft_guard_lock();
    if (g->want > 0)
        _vfft_guard_add(&g->want, -1);
    if (g->want <= 0 && !g->pool)
        _vfft_guard_end(g);
    _vfft_guard_unlock();
}
/*! A scope uses the pool (_thread_pool_scope_hold, threads.h): every guard of the pool stays
 *  awake to the end of the scope, so none parks between two candidates. The call returns
 *  once they are up, so the first candidate runs guarded as well: a race that forks after
 *  its candidates at one thread finds its workers and their guards parked. */
static inline void _vfft_guard_hold_take(void)
{
    int c;
    unsigned long long t0;
    _vfft_guard_add(&_vfft_guard_hold, 1);
    for (c = 0; c < VFFT_GUARD_MAX_CPU; c++)
        if (_vfft_guards[c].pool && _vfft_guards[c].live)
            _vfft_guard_poke(&_vfft_guards[c]);
    t0 = __rdtsc(); //! one deadline for all of them
    for (c = 0; c < VFFT_GUARD_MAX_CPU; c++)
        if (_vfft_guards[c].pool)
            _vfft_guard_wait_up(&_vfft_guards[c], t0);
}
//! The scope that used the pool ends.
static inline void _vfft_guard_hold_drop(void)
{
    _vfft_guard_add(&_vfft_guard_hold, -1); //! the guards park again when their workers do
}
/*! A scope measures with the guard turned off: the guards of the pool park for the scope
 *  (d = +1), and follow their workers again after it (d = -1). */
static inline void _vfft_guard_suppress_add(int d)
{
    int c;
    _vfft_guard_add(&_vfft_guard_suppress, d);
    if (d < 0)
        for (c = 0; c < VFFT_GUARD_MAX_CPU; c++)
            if (_vfft_guards[c].pool && _vfft_guards[c].live)
                _vfft_guard_poke(&_vfft_guards[c]);
}

//! @}

/*!
 * @name For the thread pool (threads.h)
 *
 * The caller holds the lock of the pool.
 * @{
 */

//! A worker now runs on `cpu`: no guard stays there.
static inline void _vfft_guard_bar(int cpu)
{
    _vfft_guard_t *g;
    if (cpu < 0 || cpu >= VFFT_GUARD_MAX_CPU)
        return;
    g = &_vfft_guards[cpu];
    _vfft_guard_lock();
    g->barred = 1;
    g->pool = 0;
    g->link = NULL;
    _vfft_guard_end(g);
    _vfft_guard_unlock();
}
/*!
 * @brief The pool holds the sibling CPU of one of its cores while a worker is awake.
 *
 * @param cpu   a CPU of the core: that of a worker, or of the core left to the caller
 * @param link  the `parked` flag of the worker that the guard follows
 * @param busy  the CPUs that the threads of the pool use: bit c is logical CPU c
 * @return the CPU of the guard; -1 when there is none
 */
static inline int _vfft_guard_pool_add(int cpu, const volatile int *link, unsigned long long busy)
{
    const int s = vfft_topo_sibling(cpu), k = _vfft_guard_kind();
    _vfft_guard_t *g;
    if (!k || s < 0 || s >= VFFT_GUARD_MAX_CPU || ((busy >> s) & 1ull) || !_vfs_allowed(s))
        return -1;
    g = &_vfft_guards[s];
    _vfft_guard_lock();
    if (g->barred)
    {
        _vfft_guard_unlock();
        return -1;
    }
    g->link = link;
    _vfft_guard_store(&g->pool, 1);
    if (g->live && g->placed < 0)
        _vfft_guard_end(g);
    if (!g->live)
        _vfft_guard_launch(g, k);
    else
    {
        g->kind = k; //! a PAUSE spinner of a scope there takes the wait of the host
        _vfft_guard_poke(g);
    }
    _vfft_guard_unlock();
    return s;
}
//! The pool stopped its workers: its guards end, except those that a scope still holds.
static inline void _vfft_guard_pool_drop(void)
{
    int c;
    _vfft_guard_lock();
    for (c = 0; c < VFFT_GUARD_MAX_CPU; c++)
    {
        _vfft_guard_t *g = &_vfft_guards[c];
        g->barred = 0;
        if (!g->pool)
            continue;
        g->pool = 0;
        g->link = NULL;
        if (g->want <= 0)
            _vfft_guard_end(g);
    }
    _vfft_guard_unlock();
}
#if defined(__linux__)
/*! Forgets every guard, in the child of a fork: their threads stayed in the parent
 *  (_thread_pool_fork_child in threads.h). */
static inline void _vfft_guard_forget(void)
{
    memset(_vfft_guards, 0, sizeof _vfft_guards);
    _vfft_guard_hold = _vfft_guard_suppress = 0;
    pthread_mutex_init(&_vfft_guard_cs, NULL); //! the parent's thread had locked it
}
#endif
//! Returns the guards of the pool that hold a sibling CPU now, for vfft_measure_describe.
static inline int _vfft_guard_pool_count(void)
{
    int c, n = 0;
    for (c = 0; c < VFFT_GUARD_MAX_CPU; c++)
        if (_vfft_guards[c].pool && _vfft_guards[c].live && _vfft_guards[c].placed > 0)
            n++;
    return n;
}

//! @}

#endif // VFFT_SUPPORT_SIBLING_GUARD_H
