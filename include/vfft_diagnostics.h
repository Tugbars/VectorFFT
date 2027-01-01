/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* vfft_diagnostics.h - did the threading actually happen?
 *
 * vfft.h is the transform contract: eight functions. Nothing here is needed
 * to compute an FFT, so none of it belongs in that contract. It is still SHIPPED rather than hidden,
 * because the question it answers is not a test-only question -- anyone who
 * asks this library for 8 threads has the same reason to check they got them.
 *
 * WHY ASKING IS NECESSARY AT ALL
 * ------------------------------
 * Every count below can be legitimately ZERO on a plan that is entirely
 * correct: clones are built conditionally (pool size, whether the inner route
 * is pool-free, whether each clone came out output-equivalent), and dispatch
 * is decided separately again (a cell under the engage floor runs the serial
 * loop even when clones exist). A serial plan returns the right answer, so
 * NO correctness test can see the difference -- not even a bitwise
 * MT-equals-ST comparison, which passes just as happily when no thread ever
 * ran. A threading assertion that does not read these numbers cannot fail.
 *
 * BUILT and DISPATCHED are two separate gates. vfft_plan_tc_workers answers
 * the first; only a counter that MOVED across an execute answers the second.
 *
 * This is not idle caution: it is how a live bug was caught in which 2D real
 * create destroyed the process thread pool.
 */
#ifndef VFFT_DIAGNOSTICS_H
#define VFFT_DIAGNOSTICS_H

#include "vfft.h"   /* vfft_plan */

#ifdef __cplusplus
extern "C"
{
#endif

  /* DIAGNOSTIC — how many WORKER threads this plan's transform-contiguous
   * batch wrapper actually built, or -1 if the plan is not such a wrapper.
   * 0 means the wrapper exists but executes its batch serially.
   *
   * Exists because clone-building is conditional (pool size, whether the
   * inner route is pool-free, whether each clone came out output-equivalent)
   * and every one of those can quietly reduce the count to zero. A serial
   * wrapper still returns correct results, so a correctness test — including
   * an MT-equals-ST bitwise comparison — passes just as happily when no
   * thread ever ran. Tests that mean to assert THREADING must assert on this,
   * and benches should report it rather than assume the thread count they
   * asked for is the thread count they got. */
  VFFT_API int vfft_plan_tc_workers(vfft_plan p);

  /* Process-lifetime count of transform-contiguous MT DISPATCHES. Clones
   * built and work dispatched are INDEPENDENT gates: a plan can own clones
   * and still run its serial loop because the cell sits under the engage
   * floor. Assert this MOVED across an execute to prove threading actually
   * happened; vfft_plan_tc_workers alone does not. */
  VFFT_API long vfft_tc_mt_dispatches(void);

  /* Same question for the native IL 2D real COLUMN pass: how many
   * threaded column passes actually ran. Zero after an execute means the
   * column pass was serial (too few independent units, or no pool). */
  VFFT_API long vfft_il2d_col_mt_passes(void);
  /* the native IL 2D real ROW pass (the row plan's threaded walk, at K = 1
   * and in a batch alike): how many threaded row passes actually ran. A 2D
   * real plan can thread its rows while its column pass stays serial, so
   * read both counters before calling such a plan serial. */
  VFFT_API long vfft_il2d_row_mt_passes(void);
  /* the rank-N INTERLEAVED c2c tier (3D IL): threaded executes (band or
   * plane arm engaged); serial serves leave it unchanged. */
  VFFT_API long vfft_ilnd_mt_passes(void);
  /* the flat mixed-radix DIT (odd-N K=1 interleaved): threaded executes of
   * the blocks or tiles arm; serial serves leave it unchanged. */
  VFFT_API long vfft_ilfd_mt_passes(void);
  /* ZTURN-T's threaded arm (the staged walk sectioned): threaded executes
   * actually run; raced per T at create, VFFT_ZTT_MT=0|1|2 pins. */
  VFFT_API long vfft_ztt_mt_passes(void);
  /* ZCP (ZTURN-T with conjugate-pair twiddles, 1D powers of two): threaded
   * executes of one transform or of one lane-major batch; a contiguous
   * batch that runs one transform after another counts each. A serial run
   * leaves it unchanged. */
  VFFT_API long vfft_zcp_mt_passes(void);
  /* the real four-step's fused order sweeps (1D r2c/c2r from 2^20): sweeps
   * cut across the pool's workers; a serial sweep leaves it unchanged. */
  VFFT_API long vfft_zfsr_mt_passes(void);
  /* ZTT-r's threaded arms (the ZTT's walk with the real fold fused):
   * threaded executes actually run; a serial serve leaves it unchanged. */
  VFFT_API long vfft_zttr_mt_passes(void);
  VFFT_API long vfft_zrf_mt_passes(void);   /* the real flat DIT's threaded executes */
  VFFT_API long vfft_ilpr_mt_passes(void);  /* the prime cell's (Rader / Bluestein) threaded executes */
  VFFT_API long vfft_zrb_mt_passes(void);   /* the real Bluestein's threaded executes */
  /* zr2c's Hermitian fold cut across the pool's workers (a raced plan
   * input at T > 1); a serial fold leaves it unchanged. */
  VFFT_API long vfft_zr2c_fold_mt_passes(void);
  /* the flat DIT's create-time races (forms, tile): arms whose timed batch
   * was under half the sample target. A property, not an outcome: 0 means
   * every verdict was decided above the clock's tick. */
  VFFT_API long vfft_ilfd_race_short_samples(void);

  /* And for the plane and volume queues (a contiguous batch, howmany>1):
   * queued (plane-per-worker) executes actually run. Loop-vs-queue is
   * raced at create (VFFT_PQ_NO_MT=1 kills, =0 pins the queue, =2 pins the
   * groups); zero after an execute means the serial plane loop served
   * (which still intra-MTs per the inner plan's own banked verdicts). */
  VFFT_API long vfft_pq_mt_passes(void);
  /* The volume queue's GROUPS arm: executes that ran the K volumes as K
   * groups of T / K threads at once (a rank-3 real batch at 2 <= K <= T/2,
   * raced against the loop and the queue at create). */
  VFFT_API long vfft_pq_grp_passes(void);

  /* Measurement scopes entered by this process (vfft.h, "the measurement
   * scope"): one per vfft_create that raced, one per outermost
   * vfft_measure_begin. A create served from wisdom leaves it unchanged. */
  VFFT_API long vfft_measure_scopes(void);

  /* ── THE MEASUREMENT SCOPE'S SETTINGS (moved here from vfft.h with API v2, 2026-10-15) ──
   * A create by the measuring planner (VFFT_FLAG_PATIENT, VFFT_FLAG_RECALIBRATE, the SPLIT
   * layout, vfftf_create() without VFFT_FLAG_ESTIMATE) measures (races) a cell's candidates
   * whenever wisdom does not serve it and saves the winner; every other create plans by
   * formulas, races nothing and enters no scope (the verdicts this header calls raced at create
   * are then set by formulas). A measuring create runs every race inside one scope and undoes it
   * before it returns: a
   * machine-wide lock (bounded wait; past it the race runs anyway), the measuring thread pinned
   * to one P-core (the core the pool leaves to its caller once the pool exists, the second
   * P-core before that), a guard thread holding that core's hyperthread sibling with the
   * processor's idle instruction (TPAUSE on Intel, MWAITX on AMD; a part with neither runs
   * unguarded) and, once the scope uses the pool (a race forks onto the workers or grows the
   * pool; a scope of vfft_measure_begin() begun while the pool lives), the guards on the
   * siblings of every core the pool uses held to the scope's end (the pool keeps them itself
   * while its workers are awake; none inside a virtual machine), and the measuring thread's priority
   * raised where the system allows it. A winner measured without the lock, or on a thread not
   * pinned to a P-core, is served for the process and not saved. Zero is every field's
   * default, and a value outside a field's enum is the default too. */
  typedef struct
  {
    int pin;          /**< VFFT_MEASURE_PIN_DEFAULT, _OFF or _CORE */
    int pin_core;     /**< the logical CPU for VFFT_MEASURE_PIN_CORE */
    int guard;        /**< VFFT_MEASURE_GUARD_DEFAULT, _OFF or _PAUSE */
    int priority;     /**< VFFT_MEASURE_PRIORITY_THREAD, _LEAVE or _PROCESS */
    int lock_wait_ms; /**< the longest wait for another measurement, ms; 0 or negative = 60000 */
  } vfft_measure_config_t;
  enum
  {
    VFFT_MEASURE_PIN_DEFAULT = 0, /**< the library's own core (above) */
    VFFT_MEASURE_PIN_OFF = 1,     /**< the thread is not moved; winners are served, not saved */
    VFFT_MEASURE_PIN_CORE = 2     /**< logical CPU pin_core; winners are saved only on a P-core */
  };
  enum
  {
    VFFT_MEASURE_GUARD_DEFAULT = 0, /**< the processor's idle instruction, where it has one */
    VFFT_MEASURE_GUARD_OFF = 1,     /**< no guard; the pool's own guards also wait out the scope */
    VFFT_MEASURE_GUARD_PAUSE = 2    /**< a PAUSE spinner on the measuring core's sibling: every part
                                         with hyperthreads; slows the measured thread about 12%
                                         (every candidate alike) */
  };
  enum
  {
    VFFT_MEASURE_PRIORITY_THREAD = 0, /**< raise the measuring thread */
    VFFT_MEASURE_PRIORITY_LEAVE = 1,
    VFFT_MEASURE_PRIORITY_PROCESS = 2 /**< raise the whole process */
  };
  /** @brief Set how this process measures; NULL restores the defaults. Call during setup,
   *         outside any scope. */
  VFFT_API void vfft_measure_configure(const vfft_measure_config_t *config);

  /** @brief The route a plan committed to, as vfft_info() reports it: a convenience for logs. */
  static inline const char *vfft_plan_route(vfft_plan p)
  {
    vfft_info_t i;
    return vfft_info(p, &i) == 0 ? i.route : "-";
  }

  /* ── THE MEASUREMENT SCOPE AS A TOOL (moved here from vfft.h, 2026-10-07).
   * Timing your own code under the
   * scope vfft_create() races in is benchmarking, not computing a transform.
   * Its settings are vfft_measure_configure() above. ─────────────────────────────────────────────── */

  /** @brief What vfft_measure_begin() returns (0 = a clean scope). */
  enum
  {
    VFFT_MEASURE_CONTENDED = 1, /**< the lock was not obtained within the wait */
    VFFT_MEASURE_UNPINNED = 2   /**< the thread is not pinned to a P-core */
  };

  /**
   * @brief Enter the measurement scope on the calling thread, for code the
   *        caller times itself.
   *
   * The same scope vfft_create() uses for its races: the machine-wide lock,
   * the pin, the sibling guard, the priority (vfft_measure_configure() sets
   * them). A vfft_create() inside it adds nothing and leaves it
   * in place. Calls nest; the scope ends at the matching outermost
   * vfft_measure_end(), on the same thread.
   *
   * @return 0, or VFFT_MEASURE_CONTENDED and/or VFFT_MEASURE_UNPINNED:
   *         winners raced in such a scope are served, not saved.
   */
  VFFT_API int vfft_measure_begin(void);

  /**
   * @brief Leave the scope: the guard ends, the thread's priority and
   *        affinity return to what they were, the lock is released. Nothing
   *        of the scope's stays: the pool never pins its caller. (A
   *        vfft_execute() call that runs on the plan's workers pins the
   *        calling thread to the core the pool left to it, from its first
   *        fork-join to the end of the call, and puts its affinity back.)
   */
  VFFT_API void vfft_measure_end(void);

  /**
   * @brief Confine the process to a set of logical CPUs, for a threaded
   *        comparison: every thread created afterwards, by any library, runs
   *        inside it.
   * @param mask Bit c = logical CPU c; 0 = every logical CPU of the P-cores
   *        (no E-cores; the hyperthread siblings stay in the set so the
   *        library's guards can hold them, and the pool still takes one
   *        logical CPU per core).
   * @return The mask applied, 0 when the system refused it. Not undone by
   *         vfft_measure_end().
   */
  VFFT_API unsigned long long vfft_measure_confine(unsigned long long mask);

  /**
   * @brief One line describing the calling thread's most recent scope: the
   *        pinned CPU, the guard, the priority, the lock.
   * @return buf.
   */
  VFFT_API const char *vfft_measure_describe(char *buf, size_t n);

  /**
   * @brief The SIMD level this build was compiled for (a fact for logs; the
   *        same name is the isa= token on every wisdom row this build saves,
   *        and buffer alignment comes from vfft_info()).
   * @return "avx512", "avx2" or "scalar": a build-time fact, not runtime
   *         detection. Static storage.
   */
  VFFT_API const char *vfft_isa(void);

  /* ── THE WISDOM FACTS (moved here from vfft.h, 2026-10-07): where the
   * library's own store is, what stamps it, and its report. A plan needs
   * none of them; the gauntlet's tooling (recal_1d_probe --where / --report,
   * wisdom_folder.py) and a log do. A plan chooses a store by directory
   * (vfft_config_t.wisdom_dir). ──────────────────────────────────────────────────────────── */

  /**
   * @brief The directory of the library's own store: this CPU's folder.
   *
   * Wisdom is kept per CPU. The library's store is a root of folders, each
   * stamped with the identity of the CPU that raced its rows
   * (vfft_wisdom_identity()), and a process uses the folder stamped with its
   * own: rows are never taken from another CPU's folder. A CPU the root has
   * not seen is given the folder `new`, which its first saved winner stamps.
   * The environment variable VFFT_WISDOM_DIR names one directory as the store
   * instead, with no selection.
   *
   * @return The directory. Static storage.
   */
  VFFT_API const char *vfft_wisdom_folder(void);
  /**
   * @brief This CPU's identity, as a store is stamped with it: vendor and
   *        model, the P-core's L1d and L2 and the L3 in bytes, and the
   *        counts of P- and E-cores. It names the machine, not the build:
   *        both builds of one CPU use one folder, and each row there names
   *        the instruction set of the build that raced it (isa=).
   * @return "host=... l1d=... l2=... l3=... pcores=... ecores=...".
   *         Static storage.
   */
  VFFT_API const char *vfft_wisdom_identity(void);
  /**
   * @brief This build's id, "<version>-<commit>": the stamp (bld=) every row
   *        this build races is saved with. The commit is the last one that
   *        touched the library's sources, "-dirty" when the build was made
   *        from changed ones; a build that knows no commit returns the
   *        version alone. Static storage.
   */
  VFFT_API const char *vfft_wisdom_build(void);
  /**
   * @brief Report the library's own store: the folder in use, the identity,
   *        this build's id, and the rows counted by the build that raced
   *        them.
   *
   * Rows are served whatever build raced them. The report shows which ones an
   * older build left, so they can be listed and re-raced
   * (VFFT_FLAG_RECALIBRATE on the cell).
   *
   * @param list_build NULL for the summary alone; a build id to add one line
   *        per row that build raced; "" for the rows saved before rows
   *        carried a stamp.
   * @param buf,n Where the text goes, cut to n - 1 characters; buf may be
   *        NULL with n == 0 to size it.
   * @return The length of the whole report, as snprintf() counts it.
   */
  VFFT_API size_t vfft_wisdom_report(const char *list_build, char *buf, size_t n);

  /**
   * @brief Read a wisdom directory again at the next create that names it.
   *
   * A create opens the store of config.wisdom_dir once per process and keeps it.
   * A gate that proves a verdict reached the disk calls this first: the kept store
   * of `dir` is closed and the next create naming `dir` reads the files. Plans
   * already created keep working (each holds its own copies). Call it with no
   * create in flight on another thread.
   *
   * @return 0, or -1 for a NULL dir.
   */
  VFFT_API int vfft_wisdom_reread(const char *dir);

  /** @brief The thread pool's size now: its live workers plus the calling thread
   *  (1 before any plan asked for more). The pool only grows; a gate asserts that. */
  VFFT_API int vfft_pool_threads(void);

#ifdef __cplusplus
}
#endif
#endif /* VFFT_DIAGNOSTICS_H */
