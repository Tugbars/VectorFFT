/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/*!
 * @file threads.h
 * @brief The thread pool: every piece of threaded work in the library runs through it.
 *
 * Why the library has a pool of its own. A transform of a few microseconds can be shared
 * among threads only if handing out the work costs far less than the work. A worker that
 * sleeps takes microseconds to wake; a worker that spins on a flag takes about ten
 * nanoseconds. So the workers are kept alive, each pinned to a core of its own, and they
 * spin for a while before they sleep. There is no OpenMP, no TBB, and no other dependency.
 *
 * How it works:
 * @verbatim
 *   the workers     Persistent threads in fixed slots; the struct of a worker never moves.
 *                   thread_pool_ensure(n) starts them, so that n - 1 are alive. They stay
 *                   alive while a plan that was created for that count lives, or a create on
 *                   that count runs (thread_pool_plan_retain, thread_pool_plan_release), and
 *                   sleep when nothing needs them.
 *   spin, then      Each worker spins on its `done` flag for the block time and then sleeps
 *   sleep           on an event of its own. Handing it work is clearing `done`, and waking
 *                   it if it sleeps; finishing is setting `done`.
 *   thread 0        The caller, which runs its own share of the work itself.
 *   one lock        thread_pool_run holds it from the first hand-out to the last wait, so
 *                   two threaded executes on two threads of the application take turns on
 *                   the workers. Growing the pool and changing the setting take the same
 *                   lock, so nothing changes under an execute. It is recursive: the
 *                   caller's share may hand out work again, and creates nest.
 *   the serial      A race that times its serial candidates enters it on its own thread;
 *   scope           inside it thread_pool_workers_for answers 1.
 *   the sibling     Each core that the pool uses, those of the workers and the one it
 *   guards          leaves to its caller, has its other logical CPU held by a waiting
 *                   thread while the worker of that core is awake, so that no thread of
 *                   another program shares a core with the library's
 *                   (common/support/sibling_guard.h). A worker that sleeps lets its guard
 *                   sleep, and wakes it when it wakes. A measurement scope that uses the
 *                   pool holds every guard to its end (_thread_pool_scope_hold;
 *                   common/support/race_scope.h).
 *   the end         The workers run in the library's code, so that code stays in memory as
 *                   long as they live: _thread_pool_keep_code on Windows, and on Linux
 *                   _thread_pool_unload, which ends them first.
 *   a fork          The child of a fork has none of the threads. It starts with an empty
 *                   pool (_thread_pool_fork_child).
 * @endverbatim
 * The engines share their work through thread_pool_workers_for and thread_pool_run.
 */
#ifndef VFFT_COMMON_THREADS_H
#define VFFT_COMMON_THREADS_H

#include <stdlib.h>
#include <immintrin.h> // _mm_pause
#include "cpu_cache.h" // vfft_cpu_smt: the logical CPUs of a core, as the CPU reports them

#ifdef _WIN32
#  define WIN32_LEAN_AND_MEAN
#  include <windows.h>
#elif defined(__linux__)
#  include <pthread.h>
#  include <unistd.h>
#  include <time.h>
#endif
#include "sibling_guard.h" // the guards on the sibling CPUs of the pool's cores, the CPUs of the process, the cores

#define THREAD_POOL_MAX_DISPATCH 64 //!< the most threads in one hand-out, and the number of worker slots

/*!
 * @name The setting: the thread count of future creates
 * @{
 */

static int _thread_pool_nthreads = 1;
static int _thread_pool_nworkers = 0; //!< the workers that are alive

//! Does nothing: it keeps a file that includes only this header from being empty.
static inline void thread_pool_size_init(void) {}

/*! The setting: the thread count that a create takes when its request names 0, and what
 *  vfft_get_num_threads reports. Changing it never touches the workers of a plan that lives
 *  (thread_pool_resize). */
static inline int thread_pool_setting(void) {
    return _thread_pool_nthreads;
}
/*! The live count: the setting, or the workers that are alive plus the caller, whichever is
 *  larger. An engine sizes its buffers for each thread by it at create, and tests it to see
 *  whether a threaded form can run. The pool only grows while plans live, so this is never
 *  below the count of any plan that lives. */
static inline int thread_pool_size(void) {
    const int live = _thread_pool_nworkers + 1;
    return live > _thread_pool_nthreads ? live : _thread_pool_nthreads;
}

//! @}

/*!
 * @name The lock, the clock, the block time and the serial scope
 * @{
 */

#ifdef _WIN32
//! The lock of the pool. On Windows it is set up on first use, once, whichever thread comes first.
static CRITICAL_SECTION _thread_pool_cs;
static volatile LONG _thread_pool_cs_init = 0;
static inline void _thread_pool_lock_init(void) {
    if (_thread_pool_cs_init == 2) return;
    if (InterlockedCompareExchange(&_thread_pool_cs_init, 1, 0) == 0) {
        InitializeCriticalSection(&_thread_pool_cs);
        InterlockedExchange(&_thread_pool_cs_init, 2);
    } else {
        while (_thread_pool_cs_init != 2) _mm_pause();
    }
}
static inline void _thread_pool_lock(void)   { _thread_pool_lock_init(); EnterCriticalSection(&_thread_pool_cs); }
static inline void _thread_pool_unlock(void) { LeaveCriticalSection(&_thread_pool_cs); }
static inline double _thread_pool_now_ms(void) {
    LARGE_INTEGER f, t;
    QueryPerformanceFrequency(&f); QueryPerformanceCounter(&t);
    return (double)t.QuadPart * 1000.0 / (double)f.QuadPart;
}
/*! A store that is ordered before every later load (XCHG is a full fence on x86). The
 *  handshake between a worker that goes to sleep and a thread that wakes it needs that. */
static inline void _thread_pool_store(volatile int *p, int v) { InterlockedExchange((volatile LONG *)p, (LONG)v); }
/*! A store that comes after every store before it, and nothing more. x86 keeps its stores in
 *  order, so it is enough that the compiler does. */
static inline void _thread_pool_publish(volatile int *p, int v) { _ReadWriteBarrier(); *p = v; }
#elif defined(__linux__)
static pthread_mutex_t _thread_pool_cs = PTHREAD_RECURSIVE_MUTEX_INITIALIZER_NP;
static inline void _thread_pool_lock(void)   { pthread_mutex_lock(&_thread_pool_cs); }
static inline void _thread_pool_unlock(void) { pthread_mutex_unlock(&_thread_pool_cs); }
static inline double _thread_pool_now_ms(void) {
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec / 1e6;
}
static inline void _thread_pool_store(volatile int *p, int v) { __atomic_store_n(p, v, __ATOMIC_SEQ_CST); }
static inline void _thread_pool_publish(volatile int *p, int v) { __atomic_store_n(p, v, __ATOMIC_RELEASE); }
#else
static inline void _thread_pool_lock(void) {}
static inline void _thread_pool_unlock(void) {}
static inline double _thread_pool_now_ms(void) { return 0.0; }
static inline void _thread_pool_store(volatile int *p, int v) { *p = v; }
static inline void _thread_pool_publish(volatile int *p, int v) { *p = v; }
#endif

/*! The block time: how long an idle worker spins before it sleeps, in milliseconds. It is a
 *  setting of the process; the environment variable VFFT_THREAD_BLOCK_MS, read once when it
 *  is first needed, gives its first value. A worker that nothing needs ignores it and sleeps
 *  at once. */
#define THREAD_POOL_BLOCK_MS_DEFAULT 200.0
static double _thread_pool_block_ms = -1.0; //!< below 0: not read yet
//! Reads the block time.
static inline double thread_pool_block_ms(void) {
    if (_thread_pool_block_ms < 0.0) {
        const char *e = getenv("VFFT_THREAD_BLOCK_MS");
        _thread_pool_block_ms = e ? atof(e) : THREAD_POOL_BLOCK_MS_DEFAULT;
        if (_thread_pool_block_ms < 0.0) _thread_pool_block_ms = 0.0;
    }
    return _thread_pool_block_ms;
}
//! Sets the block time.
static inline void thread_pool_set_block_ms(double ms) {
    _thread_pool_block_ms = ms < 0.0 ? 0.0 : ms;
}

/*! The serial scope, by thread. Inside it, the work that this thread hands out runs on the
 *  caller alone and touches no worker: a race uses it to time its serial candidates. The
 *  variables are thread-local by __thread on GCC and clang, on Windows too: GCC on Windows
 *  ignores __declspec(thread) with only a warning, and the variable is then one plain static
 *  that every thread shares. __declspec(thread) is for MSVC alone. */
#if defined(_MSC_VER)
static __declspec(thread) int _thread_pool_serial_depth = 0;
static __declspec(thread) int _thread_pool_self_slot = 0;
#else
static __thread int _thread_pool_serial_depth = 0;
static __thread int _thread_pool_self_slot = 0;
#endif
/*! The pin of the calling thread for one execute (thread_pool_caller_arm), and its measurement
 *  scope. It is one record, because MinGW's GCC reaches a thread-local through a function
 *  call: an execute that never hands out work then makes one such call, and not one for each
 *  field. */
typedef struct
{
    /*! 0 outside an execute of a threaded plan; 1 inside one, not yet placed; 2 placed by its
     *  first hand-out. */
    int state;
    /*! The measurement scope of this thread (common/support/race_scope.h): 0 none, 1 entered,
     *  2 it used the pool and holds every guard of the pool. */
    int scope;
    /*! The affinity mask to put back; 0 when the thread was not moved. On Linux, 1 when it was
     *  moved: the mask is then in oldm. */
    unsigned long long old;
#if defined(__linux__)
    long nbytes;            //!< the bytes of the mask, as sched_getaffinity returned them
    unsigned long oldm[16]; //!< the mask to put back
#endif
} thread_pool_pin_t;
#if defined(_MSC_VER)
static __declspec(thread) thread_pool_pin_t _thread_pool_pin = { 0 };
#else
static __thread thread_pool_pin_t _thread_pool_pin = { 0 };
#endif
/*! The slot of the calling thread in a hand-out: 0 for the caller and for any thread that is
 *  not a worker of the pool, i + 1 for worker i. An engine that keeps a buffer for each thread
 *  indexes by it, so no function has to carry a worker number. */
static inline int thread_pool_self_slot(void) { return _thread_pool_self_slot; }
/*! Inside a measurement scope that holds no guard of the pool yet: holds every one to the end
 *  of the scope (common/support/sibling_guard.h). It is called where the scope starts to use
 *  the pool: at its first hand-out, when the pool grows inside it, and when a caller begins a
 *  scope of its own while the pool is alive (vfft_measure_begin). */
static inline void _thread_pool_scope_hold(thread_pool_pin_t *pin)
{
    if (pin->scope == 1)
    {
        _vfft_guard_hold_take();
        pin->scope = 2;
    }
}
//! Enters, and leaves, the serial scope on this thread.
static inline void thread_pool_serial_enter(void) { _thread_pool_serial_depth++; }
static inline void thread_pool_serial_leave(void) { if (_thread_pool_serial_depth > 0) _thread_pool_serial_depth--; }

//! @}

/*!
 * @name The workers
 * @{
 */

/*! One worker. It is padded so that the `done` flags of two workers never share a cache line:
 *  a shared line would add a cache miss to every hand-out, and to every turn of the spin of
 *  an idle neighbour. */
typedef struct {
    void (*func)(void *);
    void *arg;
    volatile int done;     //!< 1: idle or finished; 0: work was handed out
    volatile int shutdown; //!< 1: the thread is to end
    volatile int parked;   //!< 1: asleep on its event; the worker sets it, and the thread that hands out reads it
    int core_id;           //!< the logical CPU that it is pinned to; -1 for no pin
    int index;             //!< its number: worker i runs share i + 1 of a hand-out
    /*! The CPUs of the guards that follow it (-1 for none): the sibling of its own core and, for
     *  worker 0, the sibling of the caller's core. */
    int guard[2];
#ifdef _WIN32
    HANDLE thread;
    HANDLE ev;             //!< resets itself: a wake that comes before the wait is kept
#elif defined(__linux__)
    pthread_t thread;
    pthread_mutex_t mu;
    pthread_cond_t cv;
    volatile int wake;     //!< a wake that comes before the wait is kept
#endif
    char _pad[64];         //!< padding only: never read
} _thread_pool_worker_t;

//! The slots never move: a worker thread keeps a pointer to its slot for its whole life.
static _thread_pool_worker_t _thread_pool_slots[THREAD_POOL_MAX_DISPATCH];
static _thread_pool_worker_t *_thread_pool_workers = _thread_pool_slots;
static volatile int _thread_pool_in_run = 0;                //!< 1 while thread_pool_run has work handed out
static int _thread_pool_live[THREAD_POOL_MAX_DISPATCH + 1]; //!< the live plans and the running create, by thread count
/*! needed: how many workers are needed; the rest sleep. Every idle worker reads it at each turn
 *  of its spin, so it has cache lines of its own. A write to anything else on the same line
 *  would have to take the line back from all of them, at every hand-out. */
static struct { char before[128]; volatile int needed; char after[124]; } _thread_pool_idle;


//! Pins the calling thread to one logical CPU; a negative number leaves it where it is.
static inline void _thread_pool_pin_to_core(int core_id) {
    if (core_id < 0) return;
#ifdef _WIN32
    SetThreadAffinityMask(GetCurrentThread(), (DWORD_PTR)1 << core_id);
#elif defined(__linux__)
    cpu_set_t cpuset;
    CPU_ZERO(&cpuset);
    CPU_SET(core_id, &cpuset);
    pthread_setaffinity_np(pthread_self(), sizeof(cpuset), &cpuset);
#endif
}

/*!
 * @brief Puts a worker to sleep until work is handed to it or it is told to end.
 *
 * The handshake with the thread that hands out work must not lose a wake. The worker stores
 * parked = 1 and then reads `done` again; the other thread stores done = 0 and then reads
 * `parked`. A full fence stands between the two on either side, so at least one of them sees
 * the store of the other, and the event keeps a wake that comes before the wait. The guards
 * of the worker sleep when they see it asleep; when it wakes, it wakes them, on its own
 * thread, so that a hand-out pays nothing for them (_vfft_guard_poke,
 * common/support/sibling_guard.h).
 *
 * @param w  the worker
 */
static inline void _thread_pool_park(_thread_pool_worker_t *w) {
#ifdef _WIN32
    _thread_pool_store(&w->parked, 1);
    if (w->done && !w->shutdown)
        WaitForSingleObject(w->ev, INFINITE);
    _thread_pool_store(&w->parked, 0);
#elif defined(__linux__)
    pthread_mutex_lock(&w->mu);
    _thread_pool_store(&w->parked, 1);
    while (w->done && !w->shutdown && !w->wake)
        pthread_cond_wait(&w->cv, &w->mu);
    w->wake = 0;
    _thread_pool_store(&w->parked, 0);
    pthread_mutex_unlock(&w->mu);
#else
    (void)w;
#endif
    if (w->guard[0] >= 0) _vfft_guard_poke(&_vfft_guards[w->guard[0]]);
    if (w->guard[1] >= 0) _vfft_guard_poke(&_vfft_guards[w->guard[1]]);
}
//! Wakes a worker that sleeps.
static inline void _thread_pool_wake(_thread_pool_worker_t *w) {
#ifdef _WIN32
    if (w->parked)
        SetEvent(w->ev);
#elif defined(__linux__)
    if (w->parked) {
        pthread_mutex_lock(&w->mu);
        w->wake = 1;
        pthread_cond_signal(&w->cv);
        pthread_mutex_unlock(&w->mu);
    }
#else
    (void)w;
#endif
}

/*! The loop of a worker: it spins for work for the block time, sleeps when the block time is
 *  over or when nothing needs it, runs the work, and marks it done. A worker that spins takes
 *  the work within about ten nanoseconds; one that sleeps needs microseconds to wake. */
static void _thread_pool_worker_body(_thread_pool_worker_t *w) {
    _thread_pool_pin_to_core(w->core_id);
    _thread_pool_self_slot = w->index + 1;
    /* The floating-point control word belongs to the thread: flush-to-zero and
     * denormals-are-zero are set here, as vfft_env_init sets them for the caller. It is
     * written out here so that this file does not need env.h. */
    _mm_setcsr(_mm_getcsr() | 0x8040);
    for (;;) {
        double t0 = -1.0;
        unsigned spins = 0;
        while (w->done && !w->shutdown) {
            if (w->index >= _thread_pool_idle.needed) { //! nothing needs this worker: it sleeps at once
                _thread_pool_park(w);
                t0 = -1.0; spins = 0;
                continue;
            }
            _mm_pause();
            if ((++spins & 1023u) == 0) { //! the clock is read once in 1024 pauses
                const double now = _thread_pool_now_ms();
                if (t0 < 0.0)
                    t0 = now;
                else if (now - t0 >= thread_pool_block_ms()) {
                    _thread_pool_park(w);
                    t0 = -1.0; spins = 0;
                }
            }
        }
        if (w->shutdown) break;
        w->func(w->arg);
        w->done = 1;
    }
}
// The entry of a worker thread, in the form that the system asks for.
#ifdef _WIN32
static DWORD WINAPI _thread_pool_worker_func(LPVOID param) {
    _thread_pool_worker_body((_thread_pool_worker_t *)param);
    return 0;
}
#elif defined(__linux__)
static void *_thread_pool_worker_func(void *param) {
    _thread_pool_worker_body((_thread_pool_worker_t *)param);
    return NULL;
}
#endif

//! @}

/*!
 * @name Starting, growing and ending the pool
 * @{
 */

//! The number of logical CPUs, so that no worker is pinned past the last one.
static int _thread_pool_ncpu(void) {
#ifdef _WIN32
    SYSTEM_INFO si; GetSystemInfo(&si); return (int)si.dwNumberOfProcessors;
#elif defined(__linux__)
    long n = sysconf(_SC_NPROCESSORS_ONLN); return n < 1 ? 1 : (int)n;
#else
    return 1;
#endif
}
/*! Where the threads are pinned. The places are logical CPUs that this process may use, one
 *  for each thread. The first ones are on different physical cores, because two threads on the
 *  two logical CPUs of one core run about half as fast; the places after them are the other
 *  logical CPUs of those cores. The first place is the caller's, and worker i takes the place
 *  i + 1. They are fixed when the pool first starts and never move.
 *
 *  The caller's place is the logical CPU that the calling thread is pinned to, when its
 *  affinity is one CPU (a program that pins its own thread keeps it there). A caller that
 *  shared its core with a worker would run threaded plans several times slower than serial
 *  ones.
 *
 *  A worker past the last place runs without a pin. Every CPU that the process may use then
 *  has a thread of the pool on it, so that worker waits for its turn on one of them, and each
 *  hand-out waits for that worker. */
static int _thread_pool_places[THREAD_POOL_MAX_DISPATCH]; //!< the logical CPU of each place
static int _thread_pool_nplaces = 0;                      //!< the places that there are
static int _thread_pool_reserved_cpu = -1;                //!< the caller's place; -1 while no worker runs

//! The logical CPU of the calling thread when its affinity is one CPU; else -1.
static int _thread_pool_caller_pinned_cpu(void) {
#ifdef _WIN32
    //! Windows cannot read an affinity: setting it returns the old mask, which is then put back.
    DWORD_PTR pm = 0, sm = 0, old;
    int c = 0;
    if (!GetProcessAffinityMask(GetCurrentProcess(), &pm, &sm) || !pm) return -1;
    old = SetThreadAffinityMask(GetCurrentThread(), pm);
    if (!old) return -1;
    SetThreadAffinityMask(GetCurrentThread(), old);
    if (old & (old - 1)) return -1; //! more than one CPU
    while (!((old >> c) & 1)) c++;
    return c;
#elif defined(__linux__)
    //! The system call by number, as in cpu_cache.h: no dependence on _GNU_SOURCE.
    {
        unsigned long m[16];
        const int bits = (int)(8 * sizeof(unsigned long));
        const long nb = syscall(SYS_sched_getaffinity, 0, sizeof m, m);
        int c, one = -1;
        if (nb <= 0) return -1;
        for (c = 0; c < (int)(8 * nb) && c < (int)(8 * sizeof m); c++)
            if ((m[c / bits] >> (c % bits)) & 1ul) {
                if (one >= 0) return -1; //! a second CPU: not pinned to one
                one = c;
            }
        return one;
    }
#else
    return -1;
#endif
}
//! The stride of the walk below: VFFT_PIN_STRIDE, else what the CPU reports, else 2.
static int _thread_pool_pin_stride(void) {
    const char *e = getenv("VFFT_PIN_STRIDE");
    int s;
    if (e) { s = atoi(e); return s < 1 ? 1 : s; }
    s = vfft_cpu_smt();
    return s >= 1 ? s : 2;
}
/*!
 * @brief Fills the places, when the pool first starts.
 *
 * The walk goes over the logical CPUs twice: first it takes one CPU of each physical core,
 * then the others. The cores are those that the system reports (common/support/
 * cpu_topology.h), because the two CPUs of a core are neighbours on Windows, and on Linux they
 * are often half the machine apart. Where the system reports none, or VFFT_PIN_STRIDE sets
 * the stride by hand, each `stride` neighbours count as one core.
 *
 * The walk goes in steps of the stride, the number of logical CPUs of a core. The step
 * matters for efficiency cores, which have one CPU each and share an L2 cache in groups of
 * neighbours: every second one comes first, and so a few threads spread over more of those
 * caches.
 */
static void _thread_pool_places_fill(void) {
    const vfft_topology_t *t = vfft_topology();
    const int stride = _thread_pool_pin_stride(), ncpu = _thread_pool_ncpu();
    const int own = _thread_pool_caller_pinned_cpu();
    const int known = t->ok && !getenv("VFFT_PIN_STRIDE") && ncpu <= t->ncpu && own < t->ncpu;
    int others, first, c, i, n = 0;
    if (own >= 0)
        _thread_pool_places[n++] = own;
    for (others = 0; others < 2; others++)
        for (first = 0; first < stride; first++)
            for (c = first; c < ncpu && n < THREAD_POOL_MAX_DISPATCH; c += stride) {
                for (i = 0; i < n; i++) { //! stops at a place on this CPU and, in the first walk, on its core
                    const int p = _thread_pool_places[i];
                    if (p == c || (!others && (known ? t->core[p] == t->core[c] : p / stride == c / stride)))
                        break;
                }
                if (i == n && _vfs_allowed(c))
                    _thread_pool_places[n++] = c;
            }
    _thread_pool_nplaces = n;
}
/*! The logical CPU that the pool left to its caller; -1 while no worker has started. The
 *  measurement scope pins the measuring thread there once the pool exists
 *  (common/support/race_scope.h), so that a race never shares a core with a worker. */
static inline int thread_pool_caller_cpu(void) { return _thread_pool_reserved_cpu; }
//! Tells whether a worker is pinned to logical CPU c.
static inline int thread_pool_worker_on(int c) {
    for (int i = 0; i < _thread_pool_nworkers; i++)
        if (_thread_pool_slots[i].core_id == c) return 1;
    return 0;
}

/*!
 * @brief Marks the calling thread at the start of an execute of a threaded plan, so that its
 *        first hand-out pins it.
 *
 * The pool pins its workers, one to a performance core, and leaves one such core to its
 * caller. But the calling thread is the application's, and runs wherever the system puts it,
 * while it runs a full share of every hand-out: each one ends at the pace of its slowest
 * thread, and a caller on an efficiency core, or on the sibling CPU of a worker, slows them
 * all. So the execute of a plan created for more than one thread marks its thread here, unless
 * create found that the plan never hands out work (_k1_exec_never_forks, il/il_execute.h); the
 * first hand-out of that execute pins the thread to the caller's core
 * (_thread_pool_caller_place, from thread_pool_run); and the execute puts the affinity back
 * when it returns (thread_pool_caller_release).
 *
 * The pin is taken at the first hand-out and not at the start of the execute, because a plan
 * whose measured form at its thread count is serial never hands out work, and must pay
 * nothing: a pin on every call would cost a short transform many times its own run time. A
 * thread whose own mask does not hold that core is left where it is. One that already runs
 * on that core is not touched, and no system call is made. No lock is taken here: the
 * hand-out takes the lock of the pool after it.
 *
 * @return the record that this call marked, which the caller must release; NULL when an
 *         outer execute on this thread holds it already
 */
static inline thread_pool_pin_t *thread_pool_caller_arm(void)
{
    thread_pool_pin_t *p = &_thread_pool_pin;
    if (p->state)
        return NULL;
    p->state = 1;
    return p;
}
//! Pins the marked thread to the caller's core, at the first hand-out of its execute.
static inline void _thread_pool_caller_place(thread_pool_pin_t *p)
{
    p->state = 2;
#ifdef _WIN32
    {
        const int cpu = _thread_pool_reserved_cpu;
        GROUP_AFFINITY ga;
        if (cpu < 0 || cpu >= (int)(8 * sizeof(DWORD_PTR)))
            return; //! no worker runs: no core is reserved
        /* On that core already: no system call, because even reading the mask costs a threaded
         * execute about a microsecond. */
        if ((int)GetCurrentProcessorNumber() == cpu)
            return;
        if (!GetThreadGroupAffinity(GetCurrentThread(), &ga))
            return;
        if (!((ga.Mask >> cpu) & 1) || ga.Mask == ((KAFFINITY)1 << cpu))
            return; //! this thread may not take the core, or is alone there already
        p->old = (unsigned long long)SetThreadAffinityMask(GetCurrentThread(), (DWORD_PTR)1 << cpu);
    }
#elif defined(__linux__)
    //! The system calls by number, as in cpu_cache.h.
    {
        const int cpu = _thread_pool_reserved_cpu, bits = (int)(8 * sizeof(unsigned long));
        unsigned long one[16];
        unsigned int now = 0;
        long c;
        int other = 0;
        if (cpu < 0 || cpu >= (int)(8 * sizeof one))
            return; //! no worker runs: no core is reserved
        if (syscall(SYS_getcpu, &now, NULL, NULL) == 0 && (int)now == cpu)
            return; //! on that core already
        p->nbytes = syscall(SYS_sched_getaffinity, 0, sizeof p->oldm, p->oldm);
        if (p->nbytes <= 0 || !((p->oldm[cpu / bits] >> (cpu % bits)) & 1ul))
            return; //! this thread may not take the core
        for (c = 0; c < 8 * p->nbytes && !other; c++)
            other = c != cpu && ((p->oldm[c / bits] >> (c % bits)) & 1ul);
        if (!other)
            return; //! the thread is alone there already
        memset(one, 0, sizeof one);
        one[cpu / bits] = 1ul << (cpu % bits);
        if (syscall(SYS_sched_setaffinity, 0, sizeof one, one) == 0)
            p->old = 1;
    }
#endif
}
//! Puts the affinity of the thread back at the end of its execute.
static inline void thread_pool_caller_release(thread_pool_pin_t *p)
{
    if (p->old)
    {
#ifdef _WIN32
        SetThreadAffinityMask(GetCurrentThread(), (DWORD_PTR)p->old);
#elif defined(__linux__)
        (void)syscall(SYS_sched_setaffinity, 0, (size_t)p->nbytes, p->oldm);
#endif
        p->old = 0;
    }
    p->state = 0;
}

//! Starts worker i. The caller holds the lock. Returns 1, or 0 when the system gives no thread.
static int _thread_pool_start(int i) {
    _thread_pool_worker_t *w = &_thread_pool_slots[i];
    w->done = 1; //! no work yet
    w->shutdown = 0;
    w->parked = 0;
    w->func = NULL;
    w->arg = NULL;
    w->index = i;
    w->core_id = i + 1 < _thread_pool_nplaces ? _thread_pool_places[i + 1] : -1; //! past the last place: no pin
    //! Its guards are set by thread_pool_ensure, once all the new workers have their places.
    w->guard[0] = w->guard[1] = -1;
#ifdef _WIN32
    if (!w->ev) w->ev = CreateEvent(NULL, FALSE, FALSE, NULL);
    w->thread = w->ev ? CreateThread(NULL, 0, _thread_pool_worker_func, w, 0, NULL) : NULL;
    if (!w->thread)
        return 0;
#elif defined(__linux__)
    pthread_mutex_init(&w->mu, NULL);
    pthread_cond_init(&w->cv, NULL);
    w->wake = 0;
    if (pthread_create(&w->thread, NULL, _thread_pool_worker_func, w) != 0) {
        pthread_mutex_destroy(&w->mu);
        pthread_cond_destroy(&w->cv);
        return 0;
    }
#else
    return 0;
#endif
    _vfft_guard_bar(w->core_id); //! no guard may share the CPU of a worker
    return 1;
}

//! Stops and joins every worker. The caller holds the lock, and nothing needs the workers.
static void _thread_pool_destroy(void) {
    for (int i = 0; i < _thread_pool_nworkers; i++) {
        _thread_pool_worker_t *w = &_thread_pool_slots[i];
        _thread_pool_store(&w->shutdown, 1); //! a worker that spins sees it; one that sleeps is woken
        _thread_pool_wake(w);
#ifdef _WIN32
        WaitForSingleObject(w->thread, INFINITE);
        CloseHandle(w->thread);
        w->thread = NULL;
#elif defined(__linux__)
        pthread_join(w->thread, NULL);
        pthread_mutex_destroy(&w->mu);
        pthread_cond_destroy(&w->cv);
#endif
        w->guard[0] = w->guard[1] = -1;
    }
    /* Their guards end with them; one that a measurement scope holds stays to the end of the
     * scope. */
    _vfft_guard_pool_drop();
    _thread_pool_nworkers = 0;
    _thread_pool_reserved_cpu = -1; //! a new pool reads the places again
}

#ifdef _WIN32
/*! Keeps the module that holds this code, a DLL or the program, in memory until the program
 *  ends. A FreeLibrary would otherwise take the code away from under the workers. They cannot be
 *  ended there: a thread that ends needs the lock that FreeLibrary holds. */
static void _thread_pool_keep_code(void) {
    HMODULE m;
    GetModuleHandleExA(GET_MODULE_HANDLE_EX_FLAG_PIN | GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS,
                       (LPCSTR)(void *)_thread_pool_slots, &m);
}
#elif defined(__linux__)
//! Ends the workers before their code leaves memory: at a dlclose, and at the end of the program.
__attribute__((destructor)) static void _thread_pool_unload(void) {
    _thread_pool_lock();
    if (_thread_pool_nworkers > 0)
        _thread_pool_destroy();
    _thread_pool_unlock();
}
/*! Before a fork: takes the locks of the pool, so that no hand-out runs while the memory is
 *  copied. The two functions after it run in the parent and in the child. */
static inline void _thread_pool_fork_before(void) { _thread_pool_lock(); _vfft_guard_lock(); }
static inline void _thread_pool_fork_parent(void) { _vfft_guard_unlock(); _thread_pool_unlock(); }
/*! In the child, which has only the thread that called fork: no worker and no guard is left,
 *  and the locks are made new, because the owner of a lock is a thread of the parent. The
 *  plans live on, and the next threaded execute or create starts workers for them. */
static inline void _thread_pool_fork_child(void) {
    static const pthread_mutex_t fresh = PTHREAD_RECURSIVE_MUTEX_INITIALIZER_NP;
    _vfft_guard_forget();
    _thread_pool_nworkers = 0;
    _thread_pool_reserved_cpu = -1;
    _thread_pool_cs = fresh;
}
#endif

//! Sets how many workers are needed: those of the largest count with a live plan or a running create.
static void _thread_pool_recount(void) {
    int need = 0;
    for (int T = THREAD_POOL_MAX_DISPATCH; T >= 2; T--)
        if (_thread_pool_live[T] > 0) { need = T - 1; break; }
    _thread_pool_store(&_thread_pool_idle.needed, need);
}

/*! Makes n - 1 workers alive and counted as needed, until the next release counts again. A
 *  create calls it for its races at T, and so does the execute path. It never pins the
 *  caller, and never ends or moves a worker: the pool only grows here. Where the system gives
 *  fewer threads, the pool has those: a create refuses then (_vfft_nthreads_refused in
 *  vfft.c), and an execute runs on them. */
static void thread_pool_ensure(int n) {
    if (n > THREAD_POOL_MAX_DISPATCH) n = THREAD_POOL_MAX_DISPATCH;
    if (n - 1 <= _thread_pool_nworkers && n - 1 <= _thread_pool_idle.needed)
        return; //! the common case: no lock
    _thread_pool_lock();
    if (n - 1 > _thread_pool_nworkers) {
        const int first = (_thread_pool_nworkers == 0);
        unsigned long long busy = 0; //! the CPUs that the threads of the pool use: no guard goes there
        int alive = _thread_pool_nworkers;
        if (first)
            _thread_pool_places_fill(); //! the first growth fixes the places for the life of the pool
        while (alive < n - 1 && _thread_pool_start(alive))
            alive++;
        if (first && alive) {
            _thread_pool_reserved_cpu = _thread_pool_nplaces ? _thread_pool_places[0] : -1;
#ifdef _WIN32
            _thread_pool_keep_code();
#endif
        }
        /* The guards (common/support/sibling_guard.h): the sibling CPU of the core of each new
         * worker, held while that worker is awake; and at the first growth the sibling CPU of
         * the caller's core, held while worker 0 is awake. */
        if (_thread_pool_reserved_cpu >= 0 && _thread_pool_reserved_cpu < 64)
            busy |= 1ull << _thread_pool_reserved_cpu;
        for (int i = 0; i < alive; i++)
            if (_thread_pool_slots[i].core_id >= 0 && _thread_pool_slots[i].core_id < 64)
                busy |= 1ull << _thread_pool_slots[i].core_id;
        for (int i = _thread_pool_nworkers; i < alive; i++)
            if (_thread_pool_slots[i].core_id >= 0)
                _thread_pool_slots[i].guard[0] = _vfft_guard_pool_add(_thread_pool_slots[i].core_id,
                                                                      &_thread_pool_slots[i].parked, busy);
        if (first && alive)
            _thread_pool_slots[0].guard[1] = _vfft_guard_pool_add(_thread_pool_reserved_cpu,
                                                                  &_thread_pool_slots[0].parked, busy);
        _thread_pool_nworkers = alive;
    }
    if (n - 1 > _thread_pool_idle.needed)
        _thread_pool_store(&_thread_pool_idle.needed, n - 1);
    _thread_pool_unlock();
    /* A measurement scope that starts the pool holds its guards; it waits for them outside the
     * lock. */
    _thread_pool_scope_hold(&_thread_pool_pin);
}

/*! Records that a plan created for T threads lives, or that a create on T threads runs
 *  (_vfft_create_hold in vfft.c): the workers stay alive and ready until
 *  thread_pool_plan_release(T), which the destroy of the plan or the end of the create calls.
 *  T of 1 or less holds nothing. */
static void thread_pool_plan_retain(int T) {
    if (T <= 1) return;
    if (T > THREAD_POOL_MAX_DISPATCH) T = THREAD_POOL_MAX_DISPATCH;
    _thread_pool_lock();
    _thread_pool_live[T]++;
    thread_pool_ensure(T);
    _thread_pool_recount();
    _thread_pool_unlock();
}
//! Records that such a plan or create has ended. The workers that nothing needs any more go to sleep.
static void thread_pool_plan_release(int T) {
    if (T <= 1) return;
    if (T > THREAD_POOL_MAX_DISPATCH) T = THREAD_POOL_MAX_DISPATCH;
    _thread_pool_lock();
    if (_thread_pool_live[T] > 0) _thread_pool_live[T]--;
    _thread_pool_recount(); //! the workers that are no longer needed go to sleep
    _thread_pool_unlock();
}

/*! Sets the thread count of future creates: 1 or less for serial, more for threaded at n. It
 *  never takes a worker from a plan that lives: the workers that live plans need stay, asleep
 *  when idle. The workers are ended only when no plan needs any and the setting drops to 1. */

static inline void thread_pool_resize(int n) {
    n = (n < 1) ? 1 : n;
    if (n > THREAD_POOL_MAX_DISPATCH) n = THREAD_POOL_MAX_DISPATCH;
    _thread_pool_lock();
    _thread_pool_nthreads = n;
    _thread_pool_recount();
    if (n <= 1 && _thread_pool_idle.needed == 0)
        _thread_pool_destroy();
    _thread_pool_unlock();
}

//! @}

/*!
 * @name Handing out work
 *
 * The pool owns how work is handed out: how many threads take part, how they are numbered,
 * how large the array of their shares may be, and that the thread count of the plan is
 * honoured. An engine owns how it cuts its work into shares, and the struct that describes
 * one share.
 * @verbatim
 *   THREAD_POOL_MAX_DISPATCH    The bound of an array of shares. Every such array is sized
 *                               by it, never by a literal number.
 *   thread_pool_workers_for(n)  The one place where a thread count is limited.
 *   thread_pool_run(T, fn, a, sz)
 *                               The one hand-out: threads 1 to T - 1 each run fn on their
 *                               share, the caller runs fn on share 0 itself, and then waits.
 * @endverbatim
 * Engines go through thread_pool_run.
 * @{
 */

/*!
 * @brief Gives the number of threads that a hand-out may use.
 *
 * @param plan_nthreads  the thread count that the plan recorded at create. 0 means that
 *                       there is no plan yet, and takes the live count: correct only while a
 *                       plan is created.
 * @return that count, limited to the workers that exist plus the caller and to
 *         THREAD_POOL_MAX_DISPATCH; never below 1; 1 inside the serial scope
 */
static inline int thread_pool_workers_for(int plan_nthreads) {
    int T = plan_nthreads >= 1 ? plan_nthreads : thread_pool_size();
    if (_thread_pool_serial_depth > 0)
        return 1;
    if (T > _thread_pool_nworkers + 1)
        T = _thread_pool_nworkers + 1;
    if (T > THREAD_POOL_MAX_DISPATCH)
        T = THREAD_POOL_MAX_DISPATCH;
    return T < 1 ? 1 : T;
}

//! Spins until the first n workers have finished: the shortest wait there is.
static inline void _thread_pool_wait_n(int n) {
    for (int i = 0; i < n; i++) {
        while (!_thread_pool_slots[i].done) {
#ifdef _WIN32
            _mm_pause();
#elif defined(__linux__)
            __builtin_ia32_pause();
#endif
        }
    }
}
/*!
 * @brief Waits for one share of the running hand-out, but not past a point in time.
 *
 * It is for the caller's own share. The caller waits for all the workers at the end of the
 * hand-out in any case; a share that can take over work from a worker that is late waits here
 * first, on the flag that the pool waits on.
 *
 * @param t      the share, 1 or more: that of worker t - 1
 * @param until  the reading of the time stamp counter at which the wait ends
 * @return 1 when the share is done, 0 when the time is over
 */
static inline int thread_pool_wait_share(int t, unsigned long long until) {
    while (!_thread_pool_slots[t - 1].done) {
        if (__rdtsc() >= until)
            return 0;
        _mm_pause();
    }
    return 1;
}
/*!
 * @brief Hands out work to T threads and waits for all of it.
 *
 * Share t goes to worker t - 1, for t from 1 to T - 1, and the caller runs share 0 itself.
 * By that convention, an engine that wants the caller to take what is left over puts it in
 * share 0. With T of 1 or less, the caller runs share 0 and nothing else happens. The lock
 * of the pool is held from the first hand-out to the end of the wait.
 *
 * @param T     the thread count, from thread_pool_workers_for: that is what guarantees that
 *              the workers exist and that the array is large enough
 * @param fn    the function that runs one share
 * @param args  an array of at least T shares
 * @param elem  the bytes of one share
 */
static inline void thread_pool_run(int T, void (*fn)(void *),
                                   void *args, size_t elem) {
    char *base = (char *)args;
    int nd;
    if (T <= 1) {
        fn(base);
        return;
    }
    {
        thread_pool_pin_t *pin = &_thread_pool_pin;
        if (pin->state == 1)
            _thread_pool_caller_place(pin); //! the first hand-out of a marked execute pins the caller
        /* In a measurement scope: every guard of the pool stays awake to the end of the scope, so
         * that none sleeps between two candidates. */
        _thread_pool_scope_hold(pin);
    }
    _thread_pool_lock();
    _thread_pool_in_run = 1;
    nd = T - 1 < _thread_pool_nworkers ? T - 1 : _thread_pool_nworkers;
    /* All the work goes out before the first look at who sleeps. The handshake of
     * _thread_pool_park needs one full fence between the two, and the last store is that fence
     * for all the workers: one fence for each worker would make the later workers start later. */
    for (int i = 0; i < nd; i++) {
        _thread_pool_worker_t *w = &_thread_pool_slots[i];
        w->func = fn;
        w->arg = base + (size_t)(i + 1) * elem;
        if (i + 1 < nd)
            _thread_pool_publish(&w->done, 0); //! a worker that spins starts here
        else
            _thread_pool_store(&w->done, 0);
    }
    for (int i = 0; i < nd; i++)
        _thread_pool_wake(&_thread_pool_slots[i]);
    fn(base);
    _thread_pool_wait_n(nd);
    _thread_pool_in_run = 0;
    _thread_pool_unlock();
}
/*! Tells whether the pool has work handed out: a share that asks runs beside the other shares
 *  of one threaded execute, on memory that their cores hold as well. The caller's own share
 *  sees it too. A plan that another thread of the program runs at that moment, by itself, sees
 *  it as well: the answer steers a prefetch, never a result. */
static inline int thread_pool_in_run(void) { return _thread_pool_in_run; }

//! @}

/*! A barrier on which threads spin: every thread waits at it until all have arrived. It turns
 *  its sense over at each use, so it can be used again at once. Spinning makes it far quicker
 *  than a barrier of the system, at the cost of busy cores while it waits. */

typedef struct {
    volatile int count; //!< the threads that have arrived
    volatile int sense; //!< turns over, 0 to 1 to 0, at each use
    int n_threads;      //!< all threads, the caller included
} _thread_pool_barrier_t;

//! Sets up a barrier for n threads.
static inline void _thread_pool_barrier_init(_thread_pool_barrier_t *b, int n) {
    b->count = 0;
    b->sense = 0;
    b->n_threads = n;
}

//! Waits at the barrier. my_sense is the sense before this use; it alternates from use to use.
static inline void _thread_pool_barrier_wait(_thread_pool_barrier_t *b, int my_sense) {
    // The count goes up atomically. The last thread to arrive turns the sense over.
#ifdef _WIN32
    int arrived = InterlockedIncrement((volatile LONG *)&b->count);
#elif defined(__linux__)
    int arrived = __sync_add_and_fetch(&b->count, 1);
#else
    int arrived = ++b->count;
#endif
    if (arrived == b->n_threads) {
        b->count = 0;
        b->sense = 1 - my_sense; //! every waiting thread goes on
    } else {
        while (b->sense == my_sense) {
#ifdef _WIN32
            _mm_pause();
#elif defined(__linux__)
            __builtin_ia32_pause();
#endif
        }
    }
}

/*!
 * @name A meeting of the threads of one hand-out
 * Every thread stores the number of the run in a flag of its own and then waits until all flags
 * hold it. A flag has two cache lines to itself, so a thread that arrives disturbs nobody but the
 * readers of its flag; a counter that all threads increment would travel through every core once
 * for each arrival.
 * @{
 */
typedef struct
{
    volatile int run;
    char pad[128 - sizeof(int)];
} thread_flag_t;

//! Waits until all T threads are here. `run` differs from the number of the run before.
static inline void thread_pool_meet(thread_flag_t *flag, int T, int w, unsigned run)
{
    int i;
    _thread_pool_publish(&flag[w].run, (int)run);
    for (i = 0; i < T; i++)
        while (flag[i].run != (int)run) _mm_pause();
    __asm__ __volatile__("" ::: "memory"); //! nothing that follows is read before the wait
}
//! @}

#endif // VFFT_COMMON_THREADS_H
