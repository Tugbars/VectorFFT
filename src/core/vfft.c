/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/*!
 * @file vfft.c
 * @brief The core of the library: one translation unit that holds create, execute and
 *        destroy.
 *
 * The code of the library compiles as this one file. The other sources under src/core are
 * headers that this file includes, each at a point where what it needs is already defined.
 * vfftf.c compiles this file a second time, for float data; the generated kernels are
 * compiled on their own and linked in. Read this file for the shape of the library, and the
 * header named at each step for the detail.
 *
 * What a create does. vfft_create() (vfft_api.h) turns the caller's vfft_config_t into the
 * internal request, vfft_cfg_t (common/plan/vfft_cfg.h), and calls _vfft_create_cfg. A plan
 * that needs another plan (a 2D plan its row plan, a batch its inner plan) calls
 * _vfft_create_cfg too, so creates nest.
 * @verbatim
 *   _vfft_create_cfg     takes the create lock, counts the nesting and keeps the thread
 *                        pool's workers alive for the plan
 *   _vfft_create_outer   serves a plan that chooses its own row pitch (VFFT_FLAG_OWN_PITCH)
 *   _vfft_create_inner   checks the request, refuses what is not served, builds a contiguous
 *                        batch itself, and hands every other request to the create of its
 *                        kind:
 *                          a 1D real transform, a lane-major real    il/real/real_create_il.h
 *                            batch, a real-to-real transform         and the creates beside it
 *                          every other interleaved transform         il/il_create.h
 *                          a split transform                         split/split_create.h
 * @endverbatim
 * How a plan is chosen. One configuration can be computed in several ways: other
 * factorizations of the length, other kernels, other uses of the threads. A create settles
 * each such choice in the same order, at every level of the library:
 * @verbatim
 *   1. An environment variable that names the choice. It is for experiments, and its result
 *      is never stored.
 *   2. The wisdom store: the choice measured earlier for this configuration on this CPU.
 *      The plan is built from the stored row, and nothing is timed.
 *   3. Measuring: the candidates are built and timed against each other, and the winner is
 *      recorded in the store and saved to its files before the create returns.
 * @endverbatim
 * That is the measuring planner. The estimate (il/estimate/) makes the choices by formulas
 * instead, reads no store and measures nothing; vfft_api.h says which requests go to which
 * planner (_vfft_api_estimates).
 *
 * The code has three words for this. A race is a timed comparison of candidates. To bank is
 * to record a winner in the store. To replay is to build a plan from a stored row.
 *
 * What is in this file:
 * @verbatim
 *   the counters that tell whether threads ran         declared in vfft_diagnostics.h
 *   the thread pool, as a create uses it               _vfft_pool_arm, _vfft_plan_threads
 *   the library's wisdom store: where it is, how it    _vfft_store_root, _bundle_load,
 *     opens and how a winner is saved                  _default_wisdom, _vw2_persist
 *   the contiguous batch: its clones and its threads   _tc_inner_mt_safe, _tc_slab_role,
 *                                                      _tc_batch_forms, _tc_way,
 *                                                      _tc_mt_decide, _tc_clone_equiv
 *   create                                             _vfft_create_inner, _vfft_create_outer,
 *                                                      _vfft_create_cfg
 *   execute and destroy                                vfft_execute.h, included here
 *   the public functions                               vfft_api.h, included here
 *   what tests and tools read                          vfft_wisdom_report, _vfft_plan_route,
 *                                                      the plan fingerprint
 * @endverbatim
 * The two layouts. Interleaved and split transforms are served by two separate bodies of
 * code, il/ and split/, which share only common/. This file includes both. It chooses
 * between them once in create, at the end of _vfft_create_inner, and once in execute
 * (vfft_execute.h).
 *
 * The two precisions. vfftf.c defines VFFT_FLOAT and includes this file, which then compiles
 * for float data. What only the double library has stands under #ifndef VFFT_FLOAT.
 */
#include "vfft.h"
#include "common/plan/vfft_cfg.h" // the internal request, vfft_cfg_t
//! The library's own create, execute and wisdom calls, declared first: the headers below call them.
struct vfft_plan_s;
static vfft_plan _vfft_create_cfg(const vfft_cfg_t *cfg);
static void _vfft_exec6(vfft_plan h, vfft_dir_t dir, vfft_real *sre, vfft_real *sim, vfft_real *dre, vfft_real *dim);
static vfft_wisdom *_vfft_wisdom_load(const char *dir);
static int _vfft_wisdom_save(const vfft_wisdom *w, const char *dir);
static void _vfft_wisdom_free(vfft_wisdom *w);
static const char *_vfft_plan_route(vfft_plan p);
static void _vfft_create_lock(void); //!< one create at a time: defined beside _vfft_create_cfg
static void _vfft_create_unlock(void);
#include "vfft_diagnostics.h" // the counters and reports that this file defines

#include "env.h"     // vfft_env_init: the floating-point mode the kernels expect
#include "threads.h" // the thread pool
/* The conditions that a measurement runs under. It stands before every header that reads the
 * clock, because it redefines the clock. */
#include "common/support/race_scope.h"
#include "wisdom2_oop.h"                    // the wisdom rows of a 1D complex transform
#include "il/wisdom/wisdom2_2d_il_reader.h" // the wisdom rows of an interleaved transform of rank 2 and above
#include "common/support/diag.h"            // _vfft_warn: how a refusal records its reason
#include "common/support/race_timing.h"     // the clock that every measurement reads
#include "common/support/race.h"            // the race: candidates timed against each other
#include "cpu_cache.h"                      // the cache sizes of this CPU, read when planning
#include "common/support/cpu_identity.h"    // the identity of this CPU, which its wisdom rows are stamped with
#include "common/wisdom/wisdom2_folders.h"  // which folder of a wisdom store belongs to this CPU
#include "il2p.h"                           // engine: the pair (two passes, N = R1 x R2) and the three-stage chain
#include "zrp.h"                            // real engine: the real pair; vfft_internal.h needs its plan type
#include "il/rank2/il2d_col.h"              // the description of a pass over columns, which the plan struct holds
// Engine: ZTURN-T, for lengths 16 to 262144; before il_prime.h, which uses it when it is in scope.
#include "ztt.h"
// Real engine: ZTURN-T with the real fold in it; vfft_internal.h needs its plan type.
#include "zttr.h"
#include "zrm.h" // real engine: one kernel for a whole short real transform
// Engine: the flat chain, for lengths with odd factors; before il_prime.h, which may use one.
#include "il_flatdit.h"
#include "il_prime.h"             // engine: prime lengths, by Rader's or Bluestein's method
#include "zrf.h"                  // real engine: the flat chain at an odd real length
#include "il/real/zrb.h"          // real engine: Bluestein's method at an odd real length without a chain
#include "il_flatdit_mt.h"        // the flat chain on several threads
#include "il/rank1/ztt_mt.h"      // ZTURN-T on several threads
#include "il/rank1/zcp_plan.h"    // engine: ZCP, ZTURN-T with conjugate-pair twiddles, at a power of two
#include "il/rank1/il_flatcp_plan.h" // engine: FCP, the flat chain of the float library
#include "il/real/zttr_mt.h"      // the real ZTURN-T on several threads
#include "il/real/zrf_mt.h"       // the real flat chain on several threads
#include "il/rank1/il_prime_mt.h" // the prime engine on several threads
#include "il/real/zrb_mt.h"       // the real Bluestein on several threads
#include "il_flatdit_race.h"      // the flat chain's races: its kernel forms and its tile width
// Split engine: zturn-ts, the one engine of the split layout; vfft_internal.h needs its plan type.
#include "split/rank1/zts.h"
#include "split/wisdom/wisdom2_zts_split.h" // its wisdom rows
#include "split/rank1/zts_race.h"           // its race at create
// Bluestein's method on the split layout: its files are kept, and no build defines the macro.
#ifdef VFFT_SPLIT_BLUESTEIN
#include "split/rank1/zts_bluestein.h" // Bluestein's method over zturn-ts
#endif
#include "split/rank1/zts_mt.h" // zturn-ts on several threads
#ifdef VFFT_SPLIT_BLUESTEIN
#include "split/rank1/zts_blu_mt.h" // the split Bluestein on several threads
#endif

// Real engine: the two passes that fold a real transform onto a complex one of half its length.
#include "zr2c.h"
#include "fft2d_real_il.h" // the 2D real transform's own kernels

#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <stdarg.h>


/*!
 * @name The engagement counters
 *
 * Each counts how often one kind of threaded pass ran. A plan created for several threads
 * may still run on one: its clones may not have been built, or the form that won the
 * measurement may be the serial one. Such a plan returns correct results, so no test of the
 * output can tell whether threads ran. A test reads a counter before and after an execute.
 *
 * Each counter is defined here, once, with external linkage, above the headers that
 * increment it. Its public accessor stands beside it (vfft_diagnostics.h).
 * @{
 */

//! Contiguous batch: the worker threads dispatched (il/il_execute.h).
long _vfft_tc_mt_dispatch_count = 0;
long vfft_tc_mt_dispatches(void) { return _vfft_tc_mt_dispatch_count; }

//! 2D real transform: the threaded column passes (il/rank2/il2d_tier.h).
long _vfft_il2d_col_mt_count = 0;
long vfft_il2d_col_mt_passes(void) { return _vfft_il2d_col_mt_count; }
//! 2D real transform: the threaded row passes (il/rank2/il2d_real_plan.h).
long _vfft_il2d_row_mt_count = 0;
long vfft_il2d_row_mt_passes(void) { return _vfft_il2d_row_mt_count; }
//! Complex transform of rank 3 and above: the threaded passes (il/rank3/fftnd_il.h).
long _vfft_ilnd_mt_count = 0;
long vfft_ilnd_mt_passes(void) { return _vfft_ilnd_mt_count; }
//! Flat chain: the threaded executes (il/rank1/il_flatdit_mt.h).
long _vfft_ilfd_mt_count = 0;
long vfft_ilfd_mt_passes(void) { return _vfft_ilfd_mt_count; }
//! ZTURN-T: the threaded executes (il/rank1/ztt_mt.h).
long _vfft_ztt_mt_count = 0;
long vfft_ztt_mt_passes(void) { return _vfft_ztt_mt_count; }
//! ZCP: the threaded executes of one transform (il/rank1/zcp_plan.h) and of a lane-major batch (il/rank1/zcv.h).
long _vfft_zcp_mt_count = 0;
long vfft_zcp_mt_passes(void) { return _vfft_zcp_mt_count; }
long _vfft_zttr_mt_count = 0; //!< the real ZTURN-T: threaded executes (il/real/zttr_mt.h)
long vfft_zttr_mt_passes(void) { return _vfft_zttr_mt_count; }
long _vfft_zr2c_fold_mt_count = 0; //!< the real fold cut across threads (il/real/zr2c.h)
long vfft_zr2c_fold_mt_passes(void) { return _vfft_zr2c_fold_mt_count; }
//! Real four-step: the order sweeps cut across threads (il/real/zfsr.h).
long _vfft_zfsr_mt_count = 0;
long vfft_zfsr_mt_passes(void) { return _vfft_zfsr_mt_count; }
long _vfft_zrf_mt_count = 0; //!< the real flat chain: threaded executes (il/real/zrf_mt.h)
long vfft_zrf_mt_passes(void) { return _vfft_zrf_mt_count; }
long _vfft_ilpr_mt_count = 0; //!< the prime engine: threaded executes (il/rank1/il_prime_mt.h)
long vfft_ilpr_mt_passes(void) { return _vfft_ilpr_mt_count; }
long _vfft_zrb_mt_count = 0; //!< the real Bluestein: threaded executes (il/real/zrb_mt.h)
long vfft_zrb_mt_passes(void) { return _vfft_zrb_mt_count; }
//! @}

static void _vfft_pool_arm(int n); //!< defined below
#if defined(__linux__)
static void _vfft_fork_watch(void); //!< defined beside the create lock
#endif
/*!
 * @brief A test entry for ZTURN-T on several threads.
 *
 * It builds a ZTURN-T plan from the given chain, binds the threaded form `arm` for T threads,
 * runs it on the pool, and writes the result to y. It is defined here because it needs
 * _vfft_pool_arm.
 *
 * @return 1 when the threaded form ran; 0 when it declined, and y is then untouched; -1 when
 *         the plan could not be built
 */
int vfft__ztt_mt_probe(int N, const int *chain, int nf, int scr, int inplace, size_t tile,
                       int T, int arm, int bwd, const vfft_real *x, vfft_real *y)
{
    vfft_ztt_plan_t *p = vfft_ztt_create_chain_ord(N, chain, nf, scr);
    int rc;
    if (!p)
        return -1;
    if (tile && !vfft_ztt_set_tile(p, tile))
    {
        vfft_ztt_destroy(p);
        return -1;
    }
    vfft_ztt_bind(p, inplace);
    if (!vfft_ztt_mt_bind(p, T, arm))
    {
        vfft_ztt_destroy(p);
        return 0;
    }
    _vfft_pool_arm(T);
    if (inplace)
    {
        memcpy(y, x, (size_t)2 * N * sizeof(vfft_real));
        rc = vfft_ztt_execute_mt(p, y, y, bwd);
    }
    else
        rc = vfft_ztt_execute_mt(p, x, y, bwd);
    vfft_ztt_destroy(p);
    return rc;
}
/*! A second test entry: on such a plan, it times the serial form against the threaded forms
 *  at T threads. ns3 receives the time of each form, -1 where the plan has no such form.
 *  Returns the form that won. */
int vfft__ztt_mt_race_probe(int N, const int *chain, int nf, int scr, int inplace, size_t tile,
                            int T, const vfft_real *x, vfft_real *y, double *ns3)
{
    vfft_ztt_plan_t *p = vfft_ztt_create_chain_ord(N, chain, nf, scr);
    int mt;
    if (!p)
        return -1;
    if (tile && !vfft_ztt_set_tile(p, tile))
    {
        vfft_ztt_destroy(p);
        return -1;
    }
    vfft_ztt_bind(p, inplace);
    _vfft_pool_arm(T);
    if (inplace)
    {
        memcpy(y, x, (size_t)2 * N * sizeof(vfft_real));
        mt = vfft_ztt_mt_race(p, T, y, y, ns3, NULL, 0, NULL);
    }
    else
        mt = vfft_ztt_mt_race(p, T, x, y, ns3, NULL, 0, NULL);
    vfft_ztt_destroy(p);
    return mt;
}
/*! Flat chain: the timed batches that ran for less than half the time that a sample aims at.
 *  It stays 0 when every choice was decided well above the resolution of the clock. */
long _vfft_ilfd_short_count = 0;
long vfft_ilfd_race_short_samples(void) { return _vfft_ilfd_short_count; }

/*! The races that creates have run (common/support/race.h increments it). A create that
 *  finds its configuration in the wisdom store times nothing. Tests that replay a stored plan
 *  and compare the result depend on that, and read this counter to prove it: it does not
 *  move across such a create. */
long _vfft_create_race_count = 0;

/*! A batch of 2D planes: the race between its forms, which is defined with the execute of
 *  such a batch (il/rank2/plane_queue.h). */
static double _pq_mt_race(struct vfft_plan_s *h);
static void _pq_row_key(const struct vfft_plan_s *h, const vfft_cfg_t *cfg, vw2_key_t *k);
static void _pq_mt_replay_or_race(struct vfft_plan_s *h,
                                  struct vfft_wisdom_s *W,
                                  const vfft_cfg_t *cfg);

/*!
 * @brief Starts the workers of the thread pool that a create needs.
 *
 * A plan may grow the pool and never shrinks it. Plans build their child plans for one
 * thread, and a child that resized the pool to its own count would destroy the workers of
 * every other plan in the process. A plan needs no smaller pool to run on fewer threads: it
 * records its own count (_vfft_plan_threads) and uses at most that many workers.
 *
 * @param n  the thread count of the request
 */
static void _vfft_pool_arm(int n)
{
    /* Start the workers that the measurements of a create, or a plan, need. The pool never
     * pins the calling thread here: a create leaves the thread as it found it
     * (common/support/race_scope.h), and an execute that forks pins it for the length of the
     * call (thread_pool_caller_arm). The workers of a live plan are kept by _vfft_create_cfg
     * (thread_pool_plan_retain), and not here. */
    if (n > 1)
    {
#if defined(__linux__)
        static pthread_once_t watched = PTHREAD_ONCE_INIT;
        pthread_once(&watched, _vfft_fork_watch);
#endif
        _vfs_proc_set_read(); //! Linux: the CPUs of the process, read before the workers pin
        thread_pool_ensure(n);
    }
}

/*! Returns the thread count that a plan records. A count in the request wins. Without one
 *  the plan takes the setting of the pool. A child plan asked for one thread therefore stays
 *  on one thread, whatever the size of the pool that it is created under. */
static int _vfft_plan_threads(const vfft_cfg_t *cfg)
{
    if (cfg && cfg->nthreads > 0)
        return cfg->nthreads;     //! the count of the request, checked by _vfft_create_inner
    return thread_pool_setting(); //! no count in the request: the pool's setting
}

#include "vfft_internal.h"             // the plan struct and the wisdom bundle
#include "il/rank1/k1_fourstep_band.h" // the lengths the four-step serves, which policy_il.h reads
/* The planning policy: what is served, refused and measured for a request. It comes after
 * the length bands of the engines, before the planners and the creates that ask it, and
 * before k1_fourstep.h, which calls it. */
#include "il/planning/policy_il.h"
#include "il/rank1/k1_fourstep.h" // engine: the four-step, for lengths above ZTURN-T's


//! A real-to-real transform: a DCT, a DST or the DHT.
#define _VFFT_IS_TRIG(t) ((t) >= VFFT_DCT1 && (t) <= VFFT_DHT)
/* The real-to-real transforms that are served: DCT-I to DCT-IV and DST-I to DST-IV, each
 * built on a real or a complex FFT (il/real/dct1_dst1.h, dct.h, dst.h, dct4_dst4.h). The
 * DHT is not served. */
#define _VFFT_IS_R2R_SERVED(t) ((t) >= VFFT_DCT1 && (t) <= VFFT_DST4)



/* The build's id: the library's version, a dash, and the last commit that touched the
 * library's sources, with -dirty when they held uncommitted changes. Every wisdom row that
 * this build records carries it (bld=, vw2_set_build). The build supplies the commit as
 * VFFT_BUILD_COMMIT, by a definition or in a generated vfft_build_id.h. A build that knows
 * no commit uses the version alone. */
#if !defined(VFFT_BUILD_COMMIT) && defined(__has_include)
#if __has_include("vfft_build_id.h")
#include "vfft_build_id.h"
#endif
#endif
//! Returns the id of this build: see the note above.
static const char *_vfft_build_id(void)
{
#ifdef VFFT_BUILD_COMMIT
    return VFFT_VERSION_STRING "-" VFFT_BUILD_COMMIT;
#else
    return VFFT_VERSION_STRING;
#endif
}

/*! Gives a wisdom bundle its directory: dir, or "." when none is named, which _bundle_load
 *  reads as the library's own store. */
static void _bundle_paths(struct vfft_wisdom_s *W, const char *dir)
{
    const char *d = (dir && dir[0]) ? dir : ".";
    W->dir_too_long = 0;
    W->other_cpu = 0;
    /* A path too long for the bundle is never cut short: the store then opens in memory,
     * read-only, and reports it. */
    if (strlen(d) >= sizeof W->dir)
    {
        _vfft_warn("vfft_create: wisdom_dir is %zu characters, over the %zu the "
                   "store holds; it is not used: the library's own store serves READ-ONLY and the "
                   "winners are kept for this process",
                   strlen(d), sizeof W->dir - 1);
        W->dir_too_long = 1;
        d = ".";
    }
    snprintf(W->dir, sizeof W->dir, "%s", d);
}
/*!
 * @brief Finds the root of the library's own wisdom store, for a create that names no
 *        directory while VFFT_WISDOM_DIR is unset.
 *
 * A shared library looks first for a folder named wisdom beside its own file, so a library
 * that is unpacked or copied anywhere brings its wisdom along. Next comes the path that the
 * build compiled in (VFFT_WISDOM_DIR_DEFAULT). When neither folder exists, the library makes
 * the folder beside itself, so that what it measures is saved and found by the next run. A
 * static library has no file of its own, and uses the compiled path alone.
 *
 * @param buf  room for the path
 * @param cap  the size of buf
 * @return the path, in buf or the compiled constant; NULL when this build knows no store
 */
static const char *_vfft_store_root(char *buf, size_t cap)
{
#ifdef VFFT_SHARED_BUILD
    static const char anchor = 1; //! an address inside the library's file
    char *cut = NULL, *p;
    buf[0] = 0;
#if defined(_WIN32)
    {
        HMODULE hm = NULL;
        if (GetModuleHandleExA(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                               (LPCSTR)&anchor, &hm) && hm)
        {
            const DWORD l = GetModuleFileNameA(hm, buf, (DWORD)cap);
            if (!l || l >= cap)
                buf[0] = 0;
        }
        for (p = buf; *p; p++)
            if (*p == '\\' || *p == '/')
                cut = p;
    }
#else
    //! The line of /proc/self/maps whose address range holds the anchor ends in the library's path.
    {
        FILE *f = fopen("/proc/self/maps", "r");
        char line[4400];
        const unsigned long long at = (unsigned long long)(uintptr_t)&anchor;
        while (f && fgets(line, sizeof line, f))
        {
            unsigned long long lo, hi;
            if (sscanf(line, "%llx-%llx", &lo, &hi) != 2 || at < lo || at >= hi)
                continue;
            p = strchr(line, '/');
            if (p && strlen(p) < cap)
            {
                snprintf(buf, cap, "%s", p);
                buf[strcspn(buf, "\n")] = 0;
            }
            break;
        }
        if (f)
            fclose(f);
        cut = strrchr(buf, '/');
    }
#endif
    if (cut && (size_t)(cut - buf) + sizeof "/wisdom" <= cap)
    {
        memcpy(cut, "/wisdom", sizeof "/wisdom");
        if (vw2__is_dir(buf))
            return buf;
#ifdef VFFT_WISDOM_DIR_DEFAULT
        if (vw2__is_dir(VFFT_WISDOM_DIR_DEFAULT))
            return VFFT_WISDOM_DIR_DEFAULT;
#endif
#if defined(_WIN32)
        (void)CreateDirectoryA(buf, NULL);
#else
        (void)mkdir(buf, 0777);
#endif
        if (vw2__is_dir(buf))
            return buf;
    }
#else
    (void)buf;
    (void)cap;
#endif
#ifdef VFFT_WISDOM_DIR_DEFAULT
    return VFFT_WISDOM_DIR_DEFAULT;
#else
    return NULL;
#endif
}
/*!
 * @brief Opens the store of a wisdom bundle.
 *
 * The store is the directory that the bundle names, else the directory in VFFT_WISDOM_DIR,
 * else the library's own store. That one is a root with a folder for each CPU, and this
 * process uses the folder stamped with the identity of this CPU
 * (common/wisdom/wisdom2_folders.h). Files that are missing give an empty store.
 *
 * A winner is always recorded in memory. It is saved to the files when the store can be
 * written. A build that knows no store keeps its winners in memory for the life of the
 * process.
 *
 * @param W  the bundle, with its directory set by _bundle_paths
 */
static void _bundle_load(struct vfft_wisdom_s *W)
{
    {
        /* "." stands for no directory named. vw2_open then resolves the store itself, so the
         * working directory never becomes the store by accident. */
        int dir_known = (strcmp(W->dir, ".") != 0);
        /* VFFT_WISDOM2_OFF selected a file format that no longer exists. The name stays
         * reserved: it is reported and ignored. */
        if (getenv("VFFT_WISDOM2_OFF"))
            fprintf(stderr, "[wisdom2] VFFT_WISDOM2_OFF is RETIRED and ignored — "
                            "the legacy wisdom files it selected are deleted\n");
        /* The library's own store is a root of folders, one for each CPU. This process uses
         * the folder stamped with the identity of this CPU. A CPU that the root has not seen
         * takes the folder new/, which has no stamp, and the first save stamps it; when new/
         * belongs to another CPU by then, a folder is created. Nothing is read from the
         * folder of another CPU. A directory that the caller names is a store by itself,
         * and is never searched for folders. */
        {
            const char *id = vfft_cpu_identity();
            const char *env = getenv("VFFT_WISDOM_DIR");
            const char *open_dir = dir_known ? W->dir : NULL;
            char folder[512], id_name[160], rootbuf[512];
            const char *root = (!dir_known && !(env && env[0])) ? _vfft_store_root(rootbuf, sizeof rootbuf) : NULL;
            if (root)
            {
                vfft_cpu_identity_folder_name(id, id_name, sizeof id_name);
                vw2_folder_select(root, id, id_name, folder, sizeof folder);
                open_dir = folder;
            }
            //! In memory and read-only: the path that was named could not be held.
            if (W->dir_too_long)
                vw2_open(&W->vw2, NULL, 0);
            else
                vw2_open(&W->vw2, open_dir, 1);
            vw2_set_build(&W->vw2, _vfft_build_id()); //! the build id of every row recorded here
            /* The stamp. A store without one becomes this CPU's, in memory now and on disk at
             * the first save. An older stamp of this same CPU is replaced by the full
             * identity. A store that the caller named and that was measured on another CPU is
             * served as it is, with one notice: its rows are that machine's measurements. */
            if (!W->vw2.meta[0])
                vw2_set_meta(&W->vw2, id);
            else if (strcmp(W->vw2.meta, id) != 0)
            {
                //! A virtual machine on this CPU: the folder keeps the stamp of the machine itself.
                if (vfft_cpu_virtual() && vw2_meta_same_machine(W->vw2.meta, id))
                    ;
                else if (vw2_meta_same_cpu(W->vw2.meta, id))
                    vw2_set_meta(&W->vw2, id);
                else
                {
                    W->other_cpu = 1;
                    fprintf(stderr,
                            "[wisdom2] the store '%s' was raced on another CPU (%s); this one is "
                            "(%s). Its rows are served as that machine's measurements: recalibrate, "
                            "or name a store of this CPU's own.\n",
                            W->vw2.dir, W->vw2.meta, id);
                }
            }
        }
    }
}

//! The library's own wisdom bundle: opened on first use and kept for the life of the process.
static struct vfft_wisdom_s _def;
static int _def_loaded = 0;
/*! The wisdom stores that this thread has loaded: the library's own, and those of directories
 *  (_vfft_store_for_dir in vfft_api.h). A create counts its own loads with it: the first
 *  vfft_wisdom_folder or vfft_wisdom_report of another thread loads the library's store
 *  without the create lock, and that load is not the create's. */
static _Thread_local int _vfft_store_loads_thread;
static struct vfft_wisdom_s *_default_wisdom(void)
{
    if (!_def_loaded)
    {
        memset(&_def, 0, sizeof _def);
        _bundle_paths(&_def, getenv("VFFT_WISDOM_DIR"));
        _bundle_load(&_def);
        _def_loaded = 1;
        _vfft_store_loads_thread++;
    }
    return &_def;
}





static void _vw2_persist(struct vfft_wisdom_s *W, const vfft_cfg_t *cfg);

/*! Returns the layout as the wisdom store keys it (lay=). A row is keyed by the layout of
 *  the caller, so an interleaved plan and a split plan of one length never share a row. */
static inline uint8_t _vw2_lay_of(const vfft_cfg_t *cfg)
{
    return cfg->layout == VFI_LAYOUT_IL ? VW2_LAY_IL : VW2_LAY_SPLIT;
}


static void _vw2_persist(struct vfft_wisdom_s *W, const vfft_cfg_t *cfg);
static int _vw2_may_save(const struct vfft_wisdom_s *W, const vfft_cfg_t *cfg);

#include "il/rank2/il2d_cols.h" // the 2D column pass: its kernels, its chains and its tables

/* A prime radix inside a flat chain, by Rader's method. It comes after il2d_cols.h, whose
 * column code it uses. */
#include "il/rank1/il_rader_stage.h"
#include "il/rank2/il2d_tier.h" // the interleaved 2D transform, complex and real: its passes, its threading, its races
#include "il/rank2/il2d_srow.h" // 2D complex: the walk that runs the rows first, each to its scrambled place

static int _vfft_save_enabled(void);
/*!
 * @brief Saves the rows that this process recorded to the files of the store.
 *
 * A winner is always recorded in memory. This writes the recorded rows to disk under the lock
 * of the store, and every create that measured calls it before it returns. cfg->wisdom_write
 * is the permission of the create to save: _vfft_create_cfg sets it for the outermost create,
 * and a nested create carries what its parent passed. A clone, and a plan built on a private
 * store, carry 0 and never save.
 *
 * Nothing is saved, and the winners stay in memory for this process, when saving is turned
 * off (VFFT_WISDOM_WRITE=0), when the directory of the store cannot be written, or when the
 * measurement ran under conditions that the library knows are bad. Each case is reported
 * once.
 *
 * @param W    the bundle
 * @param cfg  the request of the create that measured
 */
static void _vw2_persist(struct vfft_wisdom_s *W, const vfft_cfg_t *cfg)
{
    static int said_off, said_unwritable;
    if (!(cfg && cfg->wisdom_write))
    {
        if (!_vfft_save_enabled() && !said_off)
        {
            said_off = 1;
            fprintf(stderr, "[wisdom2] saving is off (VFFT_WISDOM_WRITE=0): winners are kept "
                            "for this process only\n");
        }
        return;
    }
    /* The measurement did not get the machine's measurement lock, or its thread was not
     * pinned to a performance core (common/support/race_scope.h). The rows recorded so far
     * are served to this process and never saved. */
    if (_vfft_scope_nosave())
    {
        vw2_disown(&W->vw2);
        return;
    }
    if (!W->vw2.writable)
    {
        if (!said_unwritable)
        {
            said_unwritable = 1;
            fprintf(stderr, "[wisdom2] the store '%s' cannot be written: winners are kept for "
                            "this process only\n",
                    W->vw2.dir);
        }
        return;
    }
    {
        /* A save that fails is retried, then reported. The store's file is replaced in one
         * step, and on Windows that step fails while another process holds the file open: a
         * file watcher does so for a few milliseconds. Without the retry the winner would
         * stay in memory only and be lost when the process exits. */
        int rc = vw2_save_banked(&W->vw2), tries = 0;
        //! The directory is missing or cannot be written: trying again does not help.
        if (rc == VW2_EREADONLY)
        {
            W->vw2.writable = 0;
            if (!said_unwritable)
            {
                said_unwritable = 1;
                fprintf(stderr, "[wisdom2] the store directory '%s' is missing or cannot be "
                                "written: winners are kept for this process only\n",
                        W->vw2.dir);
            }
            return;
        }
        while (rc != VW2_OK && ++tries < 4)
        {
            vfft_race_sleep_ms(25 * tries);
            rc = vw2_save_banked(&W->vw2);
        }
        if (rc != VW2_OK)
        {
            W->vw2.cant_write = 1;
            _vfft_warn("wisdom2: verdict NOT saved (save rc=%d after %d tries) -- "
                       "the row is lost when this process exits; is the store file open elsewhere?",
                       rc, tries);
        }
    }
}
/*!
 * @brief Tells whether this create may save what it measures to the files of its store.
 *
 * It may when the store belongs to files that can be written, when the request carries the
 * permission to save (see _vw2_persist), when no replay runs, and when the thread can measure
 * under the conditions that a saved winner needs (common/support/race_scope.h). The private
 * store of a child plan belongs to no files: it names no build (vw2.isa is 0).
 *
 * @param W    the bundle
 * @param cfg  the request
 * @return 1 when a winner of this create would be saved
 */
static int _vw2_may_save(const struct vfft_wisdom_s *W, const vfft_cfg_t *cfg)
{
    return W->vw2.isa != 0 && W->vw2.writable && !W->vw2.cant_write && cfg->wisdom_write && !vfft_replaying() &&
           _vfft_scope_may_save();
}

#include "il/planning/dp_planner_il.h" // the planner: builds and times the candidate plans of a 1D complex transform
// The plan of a 1D complex transform: replayed from the store, or raced and recorded.
#include "il/rank1/k1_commit.h"
/* The creates of the real transforms. They come after _vw2_persist, which they call, and
 * after the planner, which measures the complex transform inside a real one. */
#include "il/real/zr2c_build.h" // real: a complex transform of half the length between two folds
// The real engines (the pair, ZTURN-T, the transform of one kernel) and the race between them.
#include "il/real/zrp_build.h"
#include "il/real/odd_build.h"       // real: the engine of an odd length
#include "il/rank2/il2d_real_plan.h" // 2D real: the row pass and the column pass, and how each is chosen
#include "il/rank2/il2d_real_axis.h" // 2D real: the form with the real transform along N1, at an even N1 and an odd N2
#include "il/rank2/il2d_real_fuse.h" // 2D real: the form with the rows fused into the first column stage
// 2D real: the forms that keep an internal plane off the row pitch at which it aliases.
#include "il/rank2/il2d_real_pitch.h"
#include "il/rank3/fftnd_il.h"      // complex transforms of rank 3 and above
#include "il/rank3/fftnd_real_il.h" // real transforms of rank 3

//! Declared for the split create: its race of a contiguous batch runs the split execute.
static void _vfft_split_execute(vfft_plan h, vfft_dir_t dir, double *sre, double *sim, double *dre, double *dim);
#include "split/split_create.h" // create, split layout
// The lane-major batch of 1D transforms; after the 2D transform, whose column pass it runs.
#include "il/rank1/lm_batch_il.h"
#include "il/rank1/lm_zcp.h"         // the create of a lane-major batch of 1D complex transforms: the column pass, or ZCP
#include "il/rank1/lm_pair_il.h"     // the lane-major real batch at an odd N or N = 2: a short kernel, or its lanes in pairs
#include "il/rank2/lm_batch2d_il.h"  // the lane-major batch of 2D transforms
#include "il/rank2/lm_batch2dr_il.h" // the lane-major batch of 2D real transforms
#include "il/rank3/lm_batch3d_il.h"  // the lane-major batch of 3D transforms
#include "il/rank3/lm_batch3dr_il.h" // the lane-major batch of 3D real transforms
#include "il/rank3/fftnd_realn_il.h" // real transforms of rank 4 to 7
#include "il/il_create.h"            // create, interleaved layout
#include "il/real/real_create_il.h"  // create of a 1D real transform
#include "il/real/dst.h"             // DST-II and DST-III
#include "il/real/dct1_dst1.h"       // DCT-I and DST-I
#include "il/real/dct.h"             // DCT-II and DCT-III
#include "il/real/dct4_dst4.h"       // DCT-IV and DST-IV

/*!
 * @name The contiguous batch: K transforms of one length, one after another in the buffer
 *
 * Its plan is a wrapper around the plan of one transform (tcb), which runs K times. On
 * several threads, each thread runs its share of the K transforms on its own clone of that
 * plan. The functions from here to _tc_clone_equiv decide whether clones can be built, and
 * how the batch uses them; _vfft_create_inner builds the wrapper.
 * @{
 */

/*!
 * @brief Tells whether a plan can run on a thread of the pool.
 *
 * A clone runs on a worker of the pool, so its execute must not use the pool itself: a
 * worker that handed work to the pool would wait on itself. A plan qualifies when its
 * execute is kernels on the plan's own scratch and nothing more. It does not qualify when it
 * runs a threaded form, or holds a child plan that does. The answer covers both directions,
 * because an execute may ask for either.
 *
 * @param g  the plan
 * @return 1 when the plan can run on a worker
 */
static int _tc_inner_mt_safe(const struct vfft_plan_s *g)
{
    //! The one-kernel real transform: no pool, no child plan, no scratch.
    if (g->zrm)
        return 1;
    //! The real four-step threads on the pool.
    if (g->zfsr)
        return 0;
    /* The real flat chain: a clone owns its work planes, and the serial execute never uses the
     * pool. The threaded form does. */
    if (g->zrf)
        return g->zrf->mt == 0;
    /* The real Bluestein: a clone owns its two planes, and the serial execute never uses the
     * pool. The threaded form does, and so does an inner four-step built for several threads. */
    if (g->zrb)
        return g->zrb->mt == 0 && !_ilprime_inner_threads(&g->zrb->inner);
    //! The real pair: two serial kernels, no pool, no child plan.
    if (g->zrp)
        return 1;
    //! The real ZTURN-T: serial kernels. Safe only with no scratch plane and no threaded form.
    if (g->zttr)
        return g->zttr->scratch == NULL && g->zttr->mt == 0;
    /* A real transform on a complex one of half its length: the fold is serial, and the
     * engines of the child are called directly, on one thread. Not safe when the fold or the
     * child runs a threaded form. */
    if (g->zr2c_kid)
        return !g->zr2c_fold_mt && !_zr2c_kid_threaded(g->zr2c_kid);
    /* An in-place complex plan: safe when the engine it holds runs without the pool. Those are
     * the pair, the three-stage chain and the one-kernel transform, and the serial forms of
     * the flat chain, ZTURN-T, ZCP, FCP and the prime engine. A threaded form uses the pool. So does a
     * four-step at more than one thread, through its 2D child plan, and a prime engine whose
     * inner four-step was built for several threads. */
    if (g->placement == VFFT_INPLACE)
        return (g->k1il2p || g->k1il3p || (g->k1ilfd && g->k1ilfd->mt == 0) ||
                (g->k1ztt && g->k1ztt->mt == 0) || (g->k1zcp && g->k1zcp->T <= 1) ||
                (g->k1fcp && g->k1fcp->T <= 1) || (g->k1fs && g->nthreads <= 1) ||
                (g->k1_mono_ilf && g->k1_mono_ilb) ||
                (g->k1ilpr && g->k1ilpr->mt == 0 &&
                 !_ilprime_inner_threads(&g->k1ilpr->inner)))
                   ? 1
                   : 0;
    if (!g->k1_on)
        return 0; //! an out-of-place plan without such an engine
    switch (g->k1_il_route)
    {
    case VFFT_K1_IL_MONO:
        return g->k1_mono_ilf && g->k1_mono_ilb;
    case VFFT_K1_IL_2P_PURE:
        /* The pair: the backward transform must find its kernels inside the pair, by the
         * test that vfft_il2p_execute_bwd makes. */
        return g->k1il2p &&
               ((g->k1il2p->t2t_b && g->k1il2p->n1_b_r2) || g->k1il2p->n1_b);
    case VFFT_K1_IL_CHAIN3:
        return g->k1il3p != NULL;
    case VFFT_K1_IL_FLAT:
        //! Its own work plane, both directions; the threaded form uses the pool.
        return g->k1ilfd != NULL && g->k1ilfd->mt == 0;
    case VFFT_K1_IL_ZTT:
        //! One fused driver on its own plane, both directions; the threaded form uses the pool.
        return g->k1ztt != NULL && g->k1ztt->mt == 0;
    case VFFT_K1_IL_ZCP:
        //! Its own plane, both directions; a plan for several threads uses the pool.
        return g->k1zcp != NULL && g->k1zcp->T <= 1;
    case VFFT_K1_IL_FCP:
        //! The same.
        return g->k1fcp != NULL && g->k1fcp->T <= 1;
    case VFFT_K1_IL_FS:
        /* The four-step: its 2D child plan owns its scratch. At more than one thread that
         * child threads on the pool and has no serial form, so such a plan is never a clone
         * and its batch runs the serial loop. */
        return g->k1fs != NULL && g->nthreads <= 1;
    case VFFT_K1_IL_PRIME:
        //! The prime engine: the same test as in place.
        return g->k1ilpr != NULL && g->k1ilpr->mt == 0 && !_ilprime_inner_threads(&g->k1ilpr->inner);
    default:
        return 0; //! no engine
    }
}

/*!
 * @brief Tells whether a plan runs a threaded form.
 *
 * A clone runs one transform on one thread. The plan of one transform may itself use
 * threads: the choice stored for it was measured for a single transform on T threads. In a
 * batch on T threads every thread already has transforms of its own, so a clone runs the
 * serial form of the same plan. The threaded forms are switches on the plan, which
 * _tc_slab_role sets on a clone, and the serial run gives the same bits. Three engines differ:
 * ZCP can give the two ways of a batch other stages (_tc_batch_forms). FCP and the prime engine
 * of the float library have other plans for several threads than for one, so their clones are
 * plans of one thread from the start.
 *
 * The first plan keeps its threaded form, for the batch that runs as a serial loop over the
 * K transforms. The two ways of running the batch are timed against each other
 * (_tc_mt_decide).
 *
 * @param g  the plan
 * @return 1 when the plan runs a threaded form
 */
static int _tc_threaded_form(const struct vfft_plan_s *g)
{
    return (g->zrf && g->zrf->mt) || (g->zttr && g->zttr->mt) || (g->zr2c_kid && g->zr2c_fold_mt) ||
           (g->k1ztt && g->k1ztt->mt) || (g->k1zcp && g->k1zcp->T > 1) || (g->k1fcp && g->k1fcp->T > 1) ||
           (g->k1ilfd && g->k1ilfd->mt) ||
           (g->zrb && g->zrb->mt) || (g->zr2c_kid && _zr2c_kid_arm(g->zr2c_kid)) ||
           (g->k1ilpr && g->k1ilpr->mt);
}
//! Switches a clone to its serial form; a real plan also gets the executor of that form.
static void _tc_slab_role(struct vfft_plan_s *c)
{
    if (!_tc_threaded_form(c))
        return;
    if (c->zrf && c->zrf->mt)
        vfft_zrf_mt_bind(c->zrf, c->nthreads, 0);   //! form 0: serial
    if (c->zttr && c->zttr->mt)
        vfft_zttr_mt_bind(c->zttr, c->nthreads, 0); //! form 0: serial
    if (c->zrb && c->zrb->mt)
        vfft_zrb_mt_bind(c->zrb, c->nthreads, 0);   //! form 0: serial
    if (c->zr2c_kid)
    {
        c->zr2c_fold_mt = 0;
        if (c->zr2c_kid->ilp)
            vfft_ilprime_mt_bind(c->zr2c_kid->ilp, c->nthreads, 0);
        if (c->zr2c_kid->b.ztt && c->zr2c_kid->b.ztt->mt)
            vfft_ztt_mt_bind(c->zr2c_kid->b.ztt, c->nthreads, 0); //! form 0: serial
        if (c->zr2c_kid->b.ifd && c->zr2c_kid->b.ifd->mt)
            c->zr2c_kid->b.ifd->mt = 0;                           //! the flat chain's serial run
    }
    /* The prime engine of the float library has its threads in the inner plan, or in the two passes of a split,
     * and no serial form. Its clone keeps the mark of a threaded plan, and _tc_inner_mt_safe turns it down. */
    if (VFFT_CX_BYTES == 16 && c->k1ilpr && c->k1ilpr->mt)
        vfft_ilprime_mt_bind(c->k1ilpr, c->nthreads, 0);
    if (c->k1ztt && c->k1ztt->mt)
        vfft_ztt_mt_bind(c->k1ztt, c->nthreads, 0); //! form 0: serial
    /* ZCP: its one-thread form is a plan of its own. When memory runs out the clone keeps the
     * threaded one, and _tc_inner_mt_safe turns it down. */
    if (c->k1zcp && c->k1zcp->T > 1)
    {
        vfft_zcp_plan_t *one = vfft_zcp_plan_create(c->N, &c->k1zcp->shape, 1, c->placement == VFFT_INPLACE);
        if (one)
        {
            vfft_zcp_plan_destroy(c->k1zcp);
            c->k1zcp = one;
        }
    }
    if (c->k1ilfd && c->k1ilfd->mt)
        c->k1ilfd->mt = 0;                          //! the flat chain's serial run
    if (c->transform == VFFT_R2C || c->transform == VFFT_C2R)
        _vfft_real_bind_exec((vfft_plan)c);         //! the executor of the serial form
}

/*! Sets a plan of FCP up for its batch: its results go past the caches where the rule says so. The plan runs
 *  one transform at a time on all threads, or it is one of the plans that run beside each other.
 *  Returns 0 when memory runs out. A plan of another engine is left as it is: at a length with a prime
 *  factor above 19 the plan at T threads and those for one thread may be of different engines. */
static int _tc_fcp_form(const struct vfft_plan_s *h, struct vfft_plan_s *c)
{
    vfft_fcp_plan_t *p = c->k1fcp;
    const int plans = p && p->T > 1 ? 1 : 1 + h->tcbw_n, threads = p && p->T > 1 ? p->T : plans;
    return !p || !vfft_policy_fcp_batch_past(h->N, h->K, plans, threads, h->placement == VFFT_INPLACE, vfft_fcp_plan_padded(p)) ||
           vfft_fcp_plan_set_past(p);
}

/*!
 * @brief Sets the plans of a contiguous batch up for the batch, where their engine has forms for it.
 *
 * ZCP has them (vfft_zcp_plan_batch): other stages for transforms that do not lie in the L2 cache,
 * and an output that goes past the caches. The serial twin and the clones all get the same, so the
 * slabs never mix two different plans. A first plan on several threads gets a form of its own: its
 * stages with the input asked for ahead, or two passes. So the serial loop and the slabs may differ
 * in the last bits; the create settles which of them runs (_tc_mt_decide).
 *
 * FCP has one such form, results past the caches (_tc_fcp_form), and it does not change the bits.
 *
 * @param h  the batch, with its clones
 * @return 1; 0 when memory runs out
 */
static int _tc_batch_forms(struct vfft_plan_s *h)
{
    const int ip = h->placement == VFFT_INPLACE, threads = 1 + h->tcbw_n;
    int reach, t;
    if (h->tcb->k1fcp || (h->tcb0 && h->tcb0->k1fcp))
    {
        if (!_tc_fcp_form(h, h->tcb) || (h->tcb0 && !_tc_fcp_form(h, h->tcb0)))
            return 0;
        for (t = 0; t < h->tcbw_n; t++)
            if (!_tc_fcp_form(h, h->tcbw[t]))
                return 0;
        return 1;
    }
    if (!h->tcb->k1zcp)
        return 1;
    reach = vfft_policy_batch_reach(h->N, h->K, threads, ip);
    if (!vfft_zcp_plan_batch(h->tcb->k1zcp, ip, reach, threads) ||
        (h->tcb0 && !vfft_zcp_plan_batch(h->tcb0->k1zcp, ip, reach, threads)))
        return 0;
    if (h->tcb0)
        vfft_zcp_plan_batch_area(h->tcb0->k1zcp, h->K, threads);
    for (t = 0; t < h->tcbw_n; t++)
    {
        if (!vfft_zcp_plan_batch(h->tcbw[t]->k1zcp, ip, reach, threads))
            return 0;
        vfft_zcp_plan_batch_area(h->tcbw[t]->k1zcp, h->K, threads);
    }
    return 1;
}

/*!
 * @brief Sets the way of a contiguous batch.
 *
 * The first plan runs in both ways. With ZCP its stages keep their values in another place when other
 * threads run transforms beside it, so its place goes with the way. The other plans run in the slabs
 * only, and have theirs from _tc_batch_forms.
 *
 * @param h   the batch, after _tc_batch_forms
 * @param mt  0 the serial loop, 1 the slabs
 */
static void _tc_way(struct vfft_plan_s *h, int mt)
{
    h->tc_mt = mt;
    if (h->tcb->k1zcp)
        vfft_zcp_plan_batch_area(h->tcb->k1zcp, h->K, mt ? 1 + h->tcbw_n : 1);
}

//! One candidate of the race of _tc_mt_decide: the batch, run in the way `mt`.
typedef struct
{
    struct vfft_plan_s *h;
    vfft_dir_t dir;
    vfft_real *s, *d;
    int mt;
} _tc_mt_race_arm_t;
//! Runs that candidate once.
static void _tc_mt_race_arm(void *v)
{
    _tc_mt_race_arm_t *a = (_tc_mt_race_arm_t *)v;
    _tc_way(a->h, a->mt);
    _vfft_exec6(a->h, a->dir, a->s, NULL, a->d, NULL);
}
//! What restores the input of the race before a sample: the buffer, its saved copy, its bytes.
typedef struct
{
    vfft_real *s, *s0;
    size_t nb;
} _tc_mt_reseed_t;
//! Restores the input.
static void _tc_mt_reseed(void *v)
{
    _tc_mt_reseed_t *r = (_tc_mt_reseed_t *)v;
    memcpy(r->s, r->s0, r->nb);
}
/*!
 * @brief Decides how a contiguous batch uses its threads.
 *
 * There are two ways. A serial loop runs the K transforms one after another, each using the
 * threads inside itself as its own plan does. Slabs give every thread its share of whole
 * transforms, on its clone.
 *
 * The choice is settled in the usual order: the environment variable VFFT_TCMT (0 or 1,
 * never stored), then the row of the batch in the wisdom store, then a race of the two on
 * buffers of the size of the batch, whose winner is recorded and saved. The row is keyed by
 * the thread count, because the size of a slab depends on it. A batch without clones runs
 * the serial loop. VFFT_NO_TCMT, read at create, builds no clones at all.
 *
 * @param h    the plan of the batch
 * @param cfg  the request
 * @param N    the length of one transform
 * @param K    the number of transforms
 */
static void _tc_mt_decide(struct vfft_plan_s *h, const vfft_cfg_t *cfg,
                          int N, size_t K)
{
    struct vfft_wisdom_s *W = cfg->wisdom ? cfg->wisdom : _default_wisdom();
    const int t = cfg->transform == VFFT_C2C   ? VW2_T_C2C
                  : cfg->transform == VFFT_R2C ? VW2_T_R2C
                                               : VW2_T_C2R;
    const int pl = cfg->placement == VFFT_INPLACE ? VW2_PL_IP : VW2_PL_OOP;
    /* The order as a 1D row is keyed. The default order of a 1D transform is natural, so a
     * request for the default and a request for natural order share one row. */
    const int ord = vfft_policy_ord_k1(cfg, N, cfg->placement == VFFT_INPLACE);
    const uint8_t lay = _vw2_lay_of(cfg);
    const int T = h->nthreads;
    const int ip = (cfg->placement == VFFT_INPLACE);
    const int lg = getenv("VFFT_TCMT_VERBOSE") || getenv("VFFT_TCMT_LOG");
    const char *pin = vfft_dev_switch("VFFT_TCMT");
    const char *tn = _vfft_tname(h->transform);
    _tc_way(h, 0);
    if (h->tcbw_n == 0)
        return; //! no clones: the serial loop
    if (pin)
    {
        _tc_way(h, atoi(pin) ? 1 : 0);
        if (lg)
            fprintf(stderr, "[tcmt] %s N=%d K=%zu T=%d: pinned tcmt=%d (env; not banked)\n",
                    tn, N, K, T, h->tc_mt);
        return;
    }
    if (W && !cfg->recalibrate)
    {
        int v = 0;
        if (vw2_tcmt_lookup(&W->vw2, t, N, K, ord, pl, lay, T, &v))
        {
            _tc_way(h, v);
            if (lg)
                fprintf(stderr, "[tcmt] %s N=%d K=%zu T=%d: replay tcmt=%d src=wisdom\n",
                        tn, N, K, T, v);
            return;
        }
    }
    //! The race: the serial loop against the slabs.
    {
        const vfft_dir_t dir = (cfg->transform == VFFT_C2R) ? VFFT_BACKWARD : VFFT_FORWARD;
        const size_t ns_ = K * h->tcb_sn, nd_ = K * h->tcb_dn;
        const size_t nb = ns_ * sizeof(vfft_real);
        vfft_real *src = (vfft_real *)vfft_aligned_alloc(nb);
        vfft_real *dst = ip ? src : (vfft_real *)vfft_aligned_alloc(nd_ * sizeof(vfft_real));
        vfft_real *s0 = ip ? (vfft_real *)vfft_aligned_alloc(nb) : NULL;
        double st = 0, mt = 0;
        size_t i;
        if (!src || !dst || (ip && !s0))
        {
            vfft_aligned_free(src);
            if (!ip)
                vfft_aligned_free(dst);
            vfft_aligned_free(s0);
            return; //! out of memory: the serial loop
        }
        for (i = 0; i < ns_; i++)
            src[i] = 1.0 + 1e-6 * (double)(i & 511);
        if (ip)
            memcpy(s0, src, nb);
        {
            _tc_mt_race_arm_t a = {h, dir, src, dst, 0};
            _tc_mt_race_arm_t b = {h, dir, src, dst, 1};
            _tc_mt_reseed_t rs = {src, s0, nb};
            const vfft_race_arm_t arms[2] = {{"serial", _tc_mt_race_arm, &a},
                                             {"slabs", _tc_mt_race_arm, &b}};
            vfft_race_proto_t proto;
            double ns[2];
            const size_t pts = (cfg->transform == VFFT_C2C ? (size_t)N : (size_t)N / 2u) * K;
            memset(&proto, 0, sizeof proto);
            proto.rounds = ip ? 9 : 7;
            //! Enough transforms for a sample of about 30 microseconds.
            proto.reps = ip ? 1 : (int)(32768u / (pts ? pts : 1)) + 1;
            proto.agg = VFFT_RACE_MIN;
            proto.alternate = 1;
            proto.warm = 1;
            proto.reset = ip ? _tc_mt_reseed : NULL;
            proto.reset_ctx = ip ? &rs : NULL;
            vfft_race_run(&proto, arms, 2, ns);
            st = ns[0];
            mt = ns[1];
        }
        _tc_way(h, mt < st);
        if (lg)
            fprintf(stderr, "[tcmt] %s N=%d K=%zu T=%d %s: race serial=%.0f slabs=%.0f -> %s\n",
                    tn, N, K, T, ip ? "ip" : "oop", st, mt,
                    h->tc_mt ? "SLABS" : "serial");
        vfft_aligned_free(src);
        if (!ip)
            vfft_aligned_free(dst);
        vfft_aligned_free(s0);
        //! After a failed allocation the slabs may have had too few clones: not stored.
        if (W && !vfft_alloc_failed() &&
            vw2_tcmt_bank(&W->vw2, t, N, K, ord, pl, lay, h->tc_mt, T, h->tc_mt ? mt : st) == VW2_OK)
            _vw2_persist(W, cfg);
    }
}

//! Returns 1 when two wisdom rows carry the same payload: the same name=value tokens.
static int _vw2_payload_eq(const vw2_rec_t *a, const vw2_rec_t *b)
{
    int i, na = 0, nb = 0;
    for (i = 0; i < a->ntok; i++)
        if (a->tok[i].sect == 1)
        {
            const char *v = vw2_rec_get(b, a->tok[i].name);
            if (!v || strcmp(v, a->tok[i].val))
                return 0;
            na++;
        }
    for (i = 0; i < b->ntok; i++)
        if (b->tok[i].sect == 1)
            nb++;
    return na == nb;
}

/*!
 * @brief Tells whether two plans will produce the same output bits.
 *
 * A clone is built by running create again, and create gives the same plan only when every
 * choice that it needs is in the wisdom store. Where a choice is missing, the second create
 * measures again and may pick another factorization, which rounds differently or leaves a
 * scrambled output in another order. One batch must never mix two such plans, and a batch on
 * several threads must equal the serial one bit for bit, except for the engines whose serial
 * loop may run other stages than a slab: ZCP (_tc_batch_forms), and FCP and the prime engine of
 * the float library, whose plan for several threads is another one. The clones of such a plan
 * are compared with its twin for one thread, tcb0. So a clone is accepted only when
 * everything that decides the output bits is the same in both plans: the engine, its chain,
 * its order, and the kernels by address. A choice that is known to leave the bits unchanged
 * is not compared.
 *
 * @param a  the plan of one transform
 * @param b  its clone
 * @return 1 when the plans are equivalent. With VFFT_IL2D_LOG set, a refusal prints the part
 *         that differs.
 */
static int _tc_clone_equiv(const struct vfft_plan_s *a,
                           const struct vfft_plan_s *b)
{
#define TC_NEQ(what)                                                                                                           \
    do                                                                                                                         \
    {                                                                                                                          \
        if (getenv("VFFT_IL2D_LOG"))                                                                                           \
            fprintf(stderr, "[clone] N=%d not equivalent: %s (route %d vs %d)\n", a->N, what, a->k1_il_route, b->k1_il_route); \
        return 0;                                                                                                              \
    } while (0)
    if (!a->lm != !b->lm)
        TC_NEQ("lane-major batch");
    /* A lane-major batch: the extents, the chain and order of its column pass, its measured
     * choices, and its kernels by address. */
    if (a->lm)
    {
        const vfft_ilcol_t *x = &a->il2d_col, *y = &b->il2d_col;
        if (!a->lmz != !b->lmz || (a->lmz && !vfft_zcv_cut_same(&a->lmz->cut, &b->lmz->cut)))
            TC_NEQ("lane-major batch on ZCP");
        if (a->N != b->N || a->N2 != b->N2 || a->N3 != b->N3 || a->N4 != b->N4 || a->N5 != b->N5 || a->N6 != b->N6 ||
            a->N7 != b->N7 || a->K != b->K || a->lm_pair != b->lm_pair || a->lm_short != b->lm_short ||
            a->lm_kf != b->lm_kf || x->nst != y->nst ||
            memcmp(x->R, y->R, sizeof(int) * (size_t)(x->nst > 0 ? x->nst : 0)) ||
            x->nat != y->nat || x->blu != y->blu || x->tpc != y->tpc || x->wc != y->wc ||
            x->colmt != y->colmt || x->natarm != y->natarm || x->msw != y->msw ||
            memcmp(x->f, y->f, sizeof x->f) || memcmp(x->b, y->b, sizeof x->b))
            TC_NEQ("lane-major batch chain or verdicts");
        if (x->tpc && (!x->tpcplan || !y->tpcplan || !_tc_clone_equiv(x->tpcplan, y->tpcplan)))
            TC_NEQ("lane-major batch's turned prime pass"); //! its 1D plan must be the same too
        return 1;
    }
    if (!_il2d_srow_same(a->il2d_srow, b->il2d_srow))
        TC_NEQ("the rows-first walk of a plane");
    if (!a->zfsr != !b->zfsr)
        TC_NEQ("real four-step");
    if (a->zfsr)
    {
        //! The real four-step: the same split, and the same stored rows for its 2D child plan.
        const vw2_rec_t *a2, *ar, *ab, *b2, *br, *bb;
        if (a->zfsr->N1 != b->zfsr->N1 || a->zfsr->N2 != b->zfsr->N2)
            TC_NEQ("real four-step split");
        _k1fs_child_rows(a->zfsr->S, a->zfsr->N1, a->zfsr->N2, 0, a->nthreads, &a2, &ar, &ab);
        _k1fs_child_rows(b->zfsr->S, b->zfsr->N1, b->zfsr->N2, 0, b->nthreads, &b2, &br, &bb);
        if (!a2 || !ar || !b2 || !br || !_vw2_payload_eq(a2, b2) || !_vw2_payload_eq(ar, br) ||
            !ab != !bb || (ab && !_vw2_payload_eq(ab, bb)))
            TC_NEQ("real four-step child");
        return 1;
    }
    if (!a->zrb != !b->zrb)
        TC_NEQ("real Bluestein");
    if (a->zrb)
    {
        //! The real Bluestein: the same length and the same inner transform.
        if (a->zrb->M != b->zrb->M || a->zrb->itw != b->zrb->itw ||
            strcmp(a->zrb->ikind, b->zrb->ikind) || strcmp(a->zrb->ishape, b->zrb->ishape))
            TC_NEQ("real Bluestein length/inner");
        return 1;
    }
    if (!a->zrf != !b->zrf)
        TC_NEQ("real flat DIT");
    if (a->zrf)
    {
        //! The real flat chain: the same chain, kernel forms and tile width.
        if (a->zrf->K != b->zrf->K || a->zrf->nomsz != b->zrf->nomsz || a->zrf->tile != b->zrf->tile ||
            memcmp(a->zrf->R, b->zrf->R, sizeof(int) * (size_t)a->zrf->K))
            TC_NEQ("real flat DIT chain");
        return 1;
    }
    if (!a->zrm != !b->zrm)
        TC_NEQ("real mono");
    if (a->zrm)
    {
        //! The one-kernel real transform: the same kernel.
        if (a->zrm != b->zrm)
            TC_NEQ("real mono kernel");
        return 1;
    }
    if (!a->zttr != !b->zttr)
        TC_NEQ("ZTT-r");
    if (a->zttr)
    {
        //! The real ZTURN-T: the same chain, tile width and stack setting.
        if (a->zttr->zt->nf != b->zttr->zt->nf || a->zttr->zt->tile != b->zttr->zt->tile ||
            a->zttr->stk != b->zttr->stk ||
            memcmp(a->zttr->zt->chain, b->zttr->zt->chain, sizeof(int) * (size_t)a->zttr->zt->nf))
            TC_NEQ("ZTT-r chain");
        return 1;
    }
    if (!a->zrp != !b->zrp)
        TC_NEQ("real pair");
    if (a->zrp)
    {
        //! The real pair: the same two radices, which fix both kernels.
        if (a->zrp->R1 != b->zrp->R1 || a->zrp->R2 != b->zrp->R2)
            TC_NEQ("real pair radices");
        return 1;
    }
    if (!a->zr2c_kid != !b->zr2c_kid)
        TC_NEQ("real composite");
    if (a->zr2c_kid)
    {
        /* A real transform on a complex one of half its length: everything that decides the
         * bits is in the child, so the child's recipes are compared. The route is compared
         * too: two routes give equal numbers but run the child in different placements, and
         * a batch must not mix them. */
        vw2_zr2c_child_t ca, cb;
        if (a->zr2c_route != b->zr2c_route)
            TC_NEQ("real composite route");
        _zr2c_child_of_kid(&ca, a->zr2c_kid);
        _zr2c_child_of_kid(&cb, b->zr2c_kid);
        if (memcmp(&ca, &cb, sizeof ca))
            TC_NEQ("real composite child recipe");
        return 1;
    }
    if (!a->k1il2p != !b->k1il2p || !a->k1il3p != !b->k1il3p ||
        !a->k1ilpr != !b->k1ilpr ||
        a->k1_on != b->k1_on || a->k1_il_route != b->k1_il_route)
        TC_NEQ("route or engine");
    if (a->k1il2p)
    {
        const vfft_il2p_plan_t *x = a->k1il2p, *y = b->k1il2p;
        if (x->R1 != y->R1 || x->R2 != y->R2 ||
            x->leaf_f != y->leaf_f || x->mid_f != y->mid_f ||
            x->leaf_b != y->leaf_b || x->mid_b != y->mid_b ||
            x->t2t_b != y->t2t_b || x->n1_b_r2 != y->n1_b_r2 ||
            x->n1_b != y->n1_b)
            TC_NEQ("pair plan");
    }
    if (a->k1il3p)
    {
        const vfft_il3p_plan_t *x = a->k1il3p, *y = b->k1il3p;
        if (x->R2 != y->R2 || x->A != y->A || x->B != y->B ||
            x->leaf_f != y->leaf_f || x->tA_f != y->tA_f ||
            x->tB_f != y->tB_f || x->tA_b != y->tA_b ||
            x->tBg_b != y->tBg_b || x->n1_b != y->n1_b)
            TC_NEQ("chain3 plan");
    }
    //! The flat chain: the same chain, and the same kernel form at every stage.
    if (a->k1ilfd)
    {
        const vfft_ilfd_plan_t *x = a->k1ilfd, *y = b->k1ilfd;
        int s;
        if (!y || x->K != y->K || x->gord != y->gord || x->scr != y->scr || x->tw != y->tw)
            TC_NEQ("flat DIT plan");
        for (s = 0; s < x->K; s++)
            if (x->R[s] != y->R[s] || x->msz[s] != y->msz[s] || x->gl[s] != y->gl[s])
                TC_NEQ("flat DIT stages");
    }
    //! The four-step: the same split and order. Its child plan is replayed from the same row.
    if (a->k1fs)
    {
        const vfft_k1fs_plan_t *x = a->k1fs, *y = b->k1fs;
        if (!y || x->N != y->N || x->N1 != y->N1 || x->N2 != y->N2 || x->scr != y->scr)
            TC_NEQ("four-step plan");
    }
    /* ZTURN-T: the same chain, order, tile width and placement. Each of them selects another
     * fused kernel, or another walk of the same kernel. */
    if (a->k1ztt)
    {
        const vfft_ztt_plan_t *x = a->k1ztt, *y = b->k1ztt;
        int s;
        if (!y || x->N != y->N || x->nf != y->nf || x->scr != y->scr ||
            x->tile != y->tile || x->inplace != y->inplace)
            TC_NEQ("ZTURN-T plan");
        for (s = 0; s < x->nf; s++)
            if (x->chain[s] != y->chain[s])
                TC_NEQ("ZTURN-T chain");
    }
    if (!a->k1zcp != !b->k1zcp || (a->k1zcp && !vfft_zcp_plan_same(a->k1zcp, b->k1zcp)))
        TC_NEQ("ZCP shape");
    if (!a->k1fcp != !b->k1fcp || (a->k1fcp && !vfft_fcp_plan_same(a->k1fcp, b->k1fcp)))
        TC_NEQ("FCP shape");
    if (a->k1ilpr &&
        (a->k1ilpr->method != b->k1ilpr->method ||
         a->k1ilpr->M != b->k1ilpr->M))
        TC_NEQ("prime method");
    if (a->k1_on && a->k1_il_route == VFFT_K1_IL_MONO &&
        (a->k1_mono_ilf != b->k1_mono_ilf || a->k1_mono_ilb != b->k1_mono_ilb))
        TC_NEQ("mono kernels");
    return 1;
#undef TC_NEQ
}

//! @}

static vfft_plan _vfft_k1_bind_exec(vfft_plan hp); //!< il/il_execute.h: stores the plan's executor
/*! Returns 1 when the thread count of a request is refused, with the reason recorded. The pool
 *  pins one worker to each logical CPU and hands work to at most THREAD_POOL_MAX_DISPATCH
 *  workers, so a larger count would have no core to run on and no measured form. Such a
 *  count is refused, and never lowered, whether the plan is measured or estimated. The pool
 *  grows to the count here, and a count for which the system gives no threads is refused too. */
static int _vfft_nthreads_refused(const vfft_cfg_t *cfg)
{
    if (cfg->nthreads < 0 || cfg->nthreads > _thread_pool_ncpu() || cfg->nthreads > THREAD_POOL_MAX_DISPATCH)
    {
        _vfft_warn("vfft_create: nthreads=%d is outside the pool's range: 0 or 1 (one "
                   "thread) up to %d (this machine's %d logical CPUs, at most %d "
                   "dispatched workers)",
                   cfg->nthreads,
                   _thread_pool_ncpu() < THREAD_POOL_MAX_DISPATCH ? _thread_pool_ncpu() : THREAD_POOL_MAX_DISPATCH,
                   _thread_pool_ncpu(), THREAD_POOL_MAX_DISPATCH);
        return 1;
    }
    _vfft_pool_arm(cfg->nthreads); //! grows the pool, never shrinks it
    if (cfg->nthreads > _thread_pool_nworkers + 1)
    {
        _vfft_warn("vfft_create: nthreads=%d: the system started only %d of the %d worker threads (a limit on "
                   "the threads or the memory of this process) -- ask for fewer threads",
                   cfg->nthreads, _thread_pool_nworkers, cfg->nthreads - 1);
        return 1;
    }
    return 0;
}
/*! The thread count that the outermost threaded create holds ready; 0 for none. A nested create may
 *  build a threaded plan and destroy it again: the count of the live plans is then zero, and the
 *  workers would sleep after every hand-out for the rest of the create. Its threaded races would
 *  time the wake of the workers with every candidate, some 15 us. The create lock guards it. */
static int _vfft_create_held;
//! Holds the workers of a request, unless a create around this one holds some.
static void _vfft_create_hold(int T)
{
    if (T > 1 && !_vfft_create_held)
    {
        thread_pool_plan_retain(T);
        _vfft_create_held = T;
    }
}
//! Lets the held workers go. Those that no live plan needs go to sleep.
static void _vfft_create_unhold(void)
{
    const int T = _vfft_create_held;
    _vfft_create_held = 0;
    thread_pool_plan_release(T);
}
/*!
 * @brief Checks a request and builds its plan.
 *
 * In order:
 * @verbatim
 *   1. Every field of the request is range-checked, and every combination that no code
 *      serves is refused with its reason. The thread pool grows to the count of the request.
 *   2. A contiguous batch of 1D interleaved transforms is built here: a wrapper around the
 *      plan of one transform, its clones, and its way of using the threads.
 *   3. The batch geometries and the in-place real requests that are not served are refused.
 *   4. The wisdom store is chosen: the one that the request names, or the library's own.
 *   5. The request goes to the create of its kind. A lane-major real batch, a real transform
 *      of rank 4 to 7, a 1D real transform and a real-to-real transform have creates of
 *      their own. Every other request goes by its layout: interleaved (il/il_create.h) or
 *      split (split/split_create.h).
 * @endverbatim
 *
 * @param cfg  the request
 * @return the plan; NULL with the reason recorded (_vfft_warn)
 */
static vfft_plan _vfft_create_inner(const vfft_cfg_t *cfg)
{
    if (!cfg)
    {
        _vfft_warn("vfft_create: NULL config");
        return NULL;
    }
    /* The floating-point mode that the kernels expect: flush-to-zero and denormals-are-zero,
     * set on the calling thread and left set. Execute never changes it. */
    vfft_env_init();
    int N = cfg->n[0];
    size_t K = cfg->howmany;
    /* The range checks. A value out of range is refused here, so that none is ever read as
     * a default further down. */
    if ((int)cfg->transform < (int)VFFT_C2C || (int)cfg->transform > (int)VFFT_DHT)
    {
        _vfft_warn("vfft_create: invalid transform enum %d (valid: VFFT_C2C..VFFT_DHT)",
                   (int)cfg->transform);
        return NULL;
    }
    if ((int)cfg->placement != (int)VFFT_INPLACE && (int)cfg->placement != (int)VFFT_OUTOFPLACE)
    {
        _vfft_warn("vfft_create: invalid placement enum %d (valid: VFFT_INPLACE, VFFT_OUTOFPLACE)",
                   (int)cfg->placement);
        return NULL;
    }
    if ((int)cfg->layout != (int)VFI_LAYOUT_SPLIT && (int)cfg->layout != (int)VFI_LAYOUT_IL)
    {
        _vfft_warn("vfft_create: invalid layout enum %d (valid: VFFT_LAYOUT_SPLIT, VFFT_LAYOUT_INTERLEAVED)",
                   (int)cfg->layout);
        return NULL;
    }
    if (cfg->order != VFI_ORDER_DEFAULT && cfg->order != VFI_ORDER_NATURAL &&
        cfg->order != VFI_ORDER_SCRAMBLED)
    {
        _vfft_warn("vfft_create: invalid order value %d (valid: VFI_ORDER_DEFAULT/NATURAL/SCRAMBLED)",
                   cfg->order);
        return NULL;
    }
    if ((int)cfg->rigor < (int)VFFT_MEASURE || (int)cfg->rigor > (int)VFFT_EXHAUSTIVE)
    {
        _vfft_warn("vfft_create: invalid rigor enum %d (valid: VFFT_MEASURE/PATIENT/EXHAUSTIVE)",
                   (int)cfg->rigor);
        return NULL;
    }
    if (cfg->dims < 0 || cfg->dims > 7) //! ranks 1 to 7; 0 means 1D
    {
        _vfft_warn("vfft_create: dims=%d out of range (1..7; 0 is accepted as 1D)", cfg->dims);
        return NULL;
    }
    {
        int nd = cfg->dims < 1 ? 1 : cfg->dims;
        for (int d = 0; d < nd; d++)
            if (cfg->n[d] < 1)
            {
                _vfft_warn("vfft_create: n[%d]=%d invalid (every transform length must be >= 1)",
                           d, cfg->n[d]);
                return NULL;
            }
    }
    if (K < 1)
    {
        _vfft_warn("vfft_create: howmany=0 invalid (batch count must be >= 1)");
        return NULL;
    }
    /* The batch must fit one buffer. The points times the batch count are multiplied with
     * every product checked, against a quarter of the largest buffer that can be addressed,
     * in doubles: a complex point takes two doubles, and the padded rows of a real batch stay
     * within twice its points. A larger count, such as -1 stored in the unsigned howmany, is
     * refused before any plan or buffer is sized from it. */
    {
        const size_t lim = (size_t)PTRDIFF_MAX / sizeof(double) / 4;
        const int nd = cfg->dims < 1 ? 1 : cfg->dims;
        size_t pts = 1;
        int d, fits = 1;
        for (d = 0; d < nd && fits; d++)
        {
            fits = pts <= lim / (size_t)cfg->n[d];
            if (fits)
                pts *= (size_t)cfg->n[d];
        }
        if (fits)
            fits = pts <= lim / K;
        if (!fits)
        {
            _vfft_warn("vfft_create: howmany=%zu: a batch of that many transforms is larger than one buffer can "
                       "address (an int -1 stored in howmany becomes SIZE_MAX)", K);
            return NULL;
        }
    }
    /* The order. Natural or scrambled order may be asked of a complex transform, and natural
     * order of an interleaved real transform of rank 2 or 3. Any other request that names an
     * order is refused: the bins of a real spectrum are always in natural order.
     *
     * Scrambled order is a contract, not one permutation: a plan may leave its forward output
     * in any order that its own backward transform accepts. The identity qualifies, so where
     * the fastest plan writes natural order, it also serves a request for scrambled order. A
     * caller must never assume which permutation scrambled output carries. */
    if ((cfg->order == VFI_ORDER_NATURAL || cfg->order == VFI_ORDER_SCRAMBLED) &&
        !(cfg->transform == VFFT_C2C && cfg->dims <= 7) &&
        /* An interleaved real transform of rank 2 or 3 has an order along its first axis, and
         * natural order may be named there. Its bins along the last axis are always natural. */
        !((cfg->transform == VFFT_R2C || cfg->transform == VFFT_C2R) &&
          (cfg->dims == 2 || cfg->dims == 3) && cfg->order == VFI_ORDER_NATURAL &&
          cfg->layout == VFI_LAYOUT_IL))
    {
        _vfft_warn("vfft_create: order=%s is only wired for C2C plans "
                   "(%s is %s) — a real spectrum is natural; ask VFFT_ORDER_NATURAL (the default)",
                   cfg->order == VFI_ORDER_NATURAL ? "NATURAL" : "SCRAMBLED",
                   _vfft_tname(cfg->transform),
                   cfg->transform == VFFT_C2C ? "?" : "not C2C");
        return NULL;
    }
    /* Scrambled order on the interleaved layout, where it is served (vfft_policy_scr_ok in
     * il/planning/policy_il.h: complex up to rank 3). The check above has refused it for
     * every other transform already, so here only the bound on the rank can fire. The
     * estimate reads the same rule (_vfft_create_estimate), so both ways of planning serve
     * the same requests. */
    if (cfg->order == VFI_ORDER_SCRAMBLED && cfg->layout == VFI_LAYOUT_IL && !vfft_policy_scr_ok(cfg))
    {
        _vfft_warn("vfft_create: %dD INTERLEAVED %s at VFFT_ORDER_SCRAMBLED: scrambled order is served for VFFT_C2C up "
                   "to rank 3, and no scrambled form is built above it; ask VFFT_ORDER_NATURAL (the default)",
                   cfg->dims, _vfft_tname(cfg->transform));
        return NULL;
    }
    //! The DHT is the one real-to-real transform that is not served; it has no interleaved form.
    if (cfg->layout == VFI_LAYOUT_IL && _VFFT_IS_TRIG(cfg->transform) &&
        !_VFFT_IS_R2R_SERVED(cfg->transform))
    {
        _vfft_warn("vfft_create: layout=INTERLEAVED is meaningless for the real->real %s "
                   "(real planes in, real planes out) — use VFFT_LAYOUT_SPLIT",
                   _vfft_tname(cfg->transform));
        return NULL;
    }
    if (_vfft_nthreads_refused(cfg)) //! the bound on the thread count; it grows the pool
        return NULL;
    _vfft_create_hold(cfg->nthreads); //! its workers are ready to the end of the create (_vfft_create_cfg)
    /* A lane-major batch of 1D real transforms is served where the policy admits it
     * (vfft_policy_batch_lane_major): at every N of at least 2. Below that it is refused, and
     * the message gives the bound. */
    if ((cfg->transform == VFFT_R2C || cfg->transform == VFFT_C2R) && cfg->dims < 2 &&
        cfg->layout == VFI_LAYOUT_IL && K > 1 &&
        cfg->batch_geom != VFFT_BATCH_CONTIGUOUS && !vfft_policy_batch_lane_major(cfg))
    {
        _vfft_warn("vfft_create: the lane-major interleaved %s batch (N=%d, howmany=%zu, batch=%s) is not "
                   "served: the lane-major real batch needs N of at least 2",
                   _vfft_tname(cfg->transform), N, K,
                   cfg->batch_geom == VFFT_BATCH_DEFAULT ? "DEFAULT" : "LANE_MAJOR");
        return NULL;
    }
    /* The contiguous batch: K transforms of one length, each in a block of its own in the
     * buffer. It is served for 1D interleaved transforms: complex by default or by name,
     * real by name only. Its plan is a wrapper that runs the plan of one transform K times. */
    {
        const int tc_c2c = (cfg->transform == VFFT_C2C) &&
                           (cfg->batch_geom == VFFT_BATCH_DEFAULT ||
                            cfg->batch_geom == VFFT_BATCH_CONTIGUOUS);
        const int tc_real = (cfg->transform == VFFT_R2C || cfg->transform == VFFT_C2R) &&
                            cfg->batch_geom == VFFT_BATCH_CONTIGUOUS;
        if ((tc_c2c || tc_real) && cfg->dims < 2 &&
            cfg->layout == VFI_LAYOUT_IL && K > 1)
        {
            vfft_cfg_t c1 = *cfg;
            c1.howmany = 1;
            //! The same addressing at one transform; it keeps the inner create out of this branch.
            c1.batch_geom = VFFT_BATCH_LANE_MAJOR;
            struct vfft_plan_s *inner = _vfft_create_cfg(&c1);
            if (!inner)
            {
                _vfft_warn("vfft_create: transform-contiguous batch needs a K=1 plan for "
                           "N=%d and none could be built — the batch geometry adds no "
                           "coverage of its own",
                           N);
                return NULL;
            }
            /* A clone replays what the first plan stored; with the flag, each clone would
             * measure and save again. */
            c1.recalibrate = 0;
            struct vfft_plan_s *h = (struct vfft_plan_s *)vfft_plain_calloc(1, sizeof *h);
            if (!h)
            {
                _vfft_warn("vfft_create: out of memory for the plan of %zu transforms of %d points", K, N);
                vfft_destroy(inner);
                return NULL;
            }
            h->transform = cfg->transform;
            h->placement = cfg->placement;
            h->layout = (int)cfg->layout;
            h->N = N;
            h->K = K;
            h->nthreads = _vfft_plan_threads(cfg);
            h->tcb = inner;
            /* The size of one transform's block in doubles, at the source and at the
             * destination. The two sides of a real transform differ: N reals, and the half
             * spectrum's 2 * (N/2 + 1) doubles. In place both sides take the larger. */
            {
                const size_t cce = 2u * ((size_t)N / 2u + 1u);
                const size_t re = (size_t)N;
                if (cfg->transform == VFFT_C2C)
                    h->tcb_sn = h->tcb_dn = 2u * (size_t)N;
                else if (cfg->placement == VFFT_INPLACE)
                    h->tcb_sn = h->tcb_dn = cce;
                else if (cfg->transform == VFFT_R2C)
                {
                    h->tcb_sn = re;
                    h->tcb_dn = cce;
                }
                else
                {
                    h->tcb_sn = cce;
                    h->tcb_dn = re;
                }
            }
            /* The clones, one for each worker thread. They are built only from a plan that may
             * run on a pool thread (_tc_inner_mt_safe); VFFT_NO_TCMT builds none. Each clone is
             * a create of the same request, which replays what the first create stored. It is
             * switched to its serial form (_tc_slab_role) and kept only when it equals the
             * first plan (_tc_clone_equiv). A clone that differs ends the building: the batch
             * then has fewer workers, never two different plans.
             *
             * When the first plan runs a threaded form, the calling thread's share of the
             * batch needs a serial plan as well: tcb0. A threaded plan of FCP has a chain that is
             * slow on one thread. The prime engine of the float library has such a plan inside, or
             * is a split for several threads. So the clones are then created for one thread, from the
             * row of one thread, and tcb0 is the plan that they must equal. */
            if (h->nthreads > 1 && !vfft_dev_switch("VFFT_NO_TCMT"))
            {
                const int thr = _tc_threaded_form(inner);
                const int own = (inner->k1fcp && inner->k1fcp->T > 1) ||
                                (VFFT_CX_BYTES == 8 && inner->k1ilpr && inner->k1ilpr->mt);
                int nw = h->nthreads - 1;
                if ((size_t)nw > K - 1)
                    nw = (int)(K - 1);
                if (nw > THREAD_POOL_MAX_DISPATCH - 1)
                    nw = THREAD_POOL_MAX_DISPATCH - 1; //! a clone for each worker of a hand-out
                if (own)
                {
                    c1.nthreads = 1;
                    //! With the flag, the first plan measured the prime engine for its own threads alone.
                    c1.recalibrate = cfg->recalibrate && inner->k1ilpr;
                }
                if (thr && nw > 0)
                {
                    struct vfft_plan_s *c0 = _vfft_create_cfg(&c1);
                    if (c0 && (own || _tc_clone_equiv(inner, c0)))
                    {
                        _tc_slab_role(c0);
                        if (_tc_inner_mt_safe(c0))
                            h->tcb0 = c0;
                        else
                            vfft_destroy(c0);
                    }
                    else if (c0)
                        vfft_destroy(c0);
                }
                c1.recalibrate = 0;
                if (nw > 0 && (thr ? h->tcb0 != NULL : _tc_inner_mt_safe(inner)))
                    h->tcbw = (struct vfft_plan_s **)vfft_plain_calloc((size_t)nw,
                                                            sizeof *h->tcbw);
                if (h->tcbw)
                    for (int t = 0; t < nw; t++)
                    {
                        struct vfft_plan_s *c = _vfft_create_cfg(&c1);
                        if (!c)
                            break;
                        if (!_tc_clone_equiv(own ? h->tcb0 : inner, c))
                        {
                            vfft_destroy(c);
                            break;
                        }
                        _tc_slab_role(c);
                        if (!_tc_inner_mt_safe(c))
                        {
                            vfft_destroy(c);
                            break;
                        }
                        h->tcbw[t] = c;
                        h->tcbw_n = t + 1;
                    }
                if (h->tcbw && h->tcbw_n == 0)
                {
                    free(h->tcbw);
                    h->tcbw = NULL;
                }
                //! Without clones the batch runs the serial loop, and tcb0 has no use.
                if (!h->tcbw && h->tcb0)
                {
                    vfft_destroy(h->tcb0);
                    h->tcb0 = NULL;
                }
            }
            /* VFFT_TCMT_VERBOSE prints the number of clones. The number can come out zero for
             * several reasons, and a batch without clones runs serially and still returns
             * correct results, so a test of the threaded batch reads this line. */
            if (getenv("VFFT_TCMT_VERBOSE"))
                fprintf(stderr, "[tcmt] %s N=%d K=%zu nthreads=%d workers=%d\n",
                        _vfft_tname(h->transform), h->N, h->K, h->nthreads,
                        h->tcbw_n);
            if (!_tc_batch_forms(h)) //! before the race, which times what the batch will run
            {
                _vfft_warn("vfft_create: out of memory for the contiguous batch of %zu transforms of %d points", K, N);
                vfft_destroy(h);
                return NULL;
            }
            _tc_mt_decide(h, cfg, N, K); //! the serial loop or the slabs: stored, or raced
            return _vfft_k1_bind_exec((vfft_plan)h);
        }
    }
    if (cfg->batch_geom != VFFT_BATCH_DEFAULT &&
        cfg->batch_geom != VFFT_BATCH_LANE_MAJOR &&
        cfg->batch_geom != VFFT_BATCH_CONTIGUOUS)
    {
        _vfft_warn("vfft_create: invalid batch %d (valid: VFFT_BATCH_DEFAULT, "
                   "VFFT_BATCH_CONTIGUOUS, VFFT_BATCH_LANE_MAJOR)",
                   cfg->batch_geom);
        return NULL;
    }
    /* A split batch is lane-major: element e of transform t at plane[e * K + t]. A contiguous
     * split batch exists for 1D complex transforms only (split/rank1/c2c_create_split.h).
     * Any other request for one is refused, never served as lane-major: no combination means
     * something other than what it says. */
    if (cfg->batch_geom == VFFT_BATCH_CONTIGUOUS &&
        cfg->layout != VFI_LAYOUT_IL && K > 1 &&
        !(cfg->transform == VFFT_C2C && cfg->dims <= 1))
    {
        _vfft_warn("vfft_create: batch=VFFT_BATCH_CONTIGUOUS is not "
                   "supported for layout=SPLIT outside 1D C2C (split batches are lane-major: "
                   "element e of transform t at plane[e*K + t]) — use VFFT_LAYOUT_INTERLEAVED "
                   "for a transform-contiguous batch, or VFFT_BATCH_DEFAULT/LANE_MAJOR here");
        return NULL;
    }
    /* A real transform in place. Its one buffer holds the real data and the half spectrum,
     * every row padded to 2 * (N_last/2 + 1) doubles. This is served for interleaved plans:
     * one 1D transform at an even N, or at an odd N that a real engine serves; rank 2 to 7
     * where the policy admits them; and the batches below. The condition lists every case
     * that is served, each batch by a rule of its own and never by widening the rule for
     * one transform. Everything else is refused. */
    if ((cfg->transform == VFFT_R2C || cfg->transform == VFFT_C2R) &&
        cfg->placement == VFFT_INPLACE &&
        //! One 1D transform at an even N. In this function a rank of 0 means 1D, as everywhere.
        !(cfg->dims <= 1 && cfg->layout == VFI_LAYOUT_IL &&
          cfg->howmany == 1 && (cfg->n[0] % 2) == 0) &&
        //! An odd length that a real engine serves (il/real/odd_build.h).
        !(cfg->dims <= 1 && cfg->layout == VFI_LAYOUT_IL && cfg->howmany == 1 &&
          _real_il_odd_admits(cfg->n[0], cfg->transform == VFFT_C2R)) &&
        //! 2D in place: one plane, every row padded. The policy says which plans are served.
        !(cfg->dims == 2 && vfft_policy_il2d_ip_ok(cfg, _vfft_plan_threads(cfg))) &&
        //! 3D in place: the same layout of each row.
        !(cfg->dims == 3 && vfft_policy_ilndr_ip_ok(cfg, cfg->howmany, _vfft_plan_threads(cfg))) &&
        //! A contiguous batch of planes or volumes in place: each is laid out as one transform.
        !(cfg->dims == 2 && vfft_policy_il2d_ip_batch_ok(cfg)) &&
        !(cfg->dims == 3 && vfft_policy_ilndr_batch_ok(cfg, cfg->howmany)) &&
        //! A lane-major batch of 1D real transforms in place (il/rank1/lm_batch_il.h).
        !(cfg->dims < 2 && cfg->howmany > 1 && cfg->layout == VFI_LAYOUT_IL &&
          cfg->batch_geom != VFFT_BATCH_CONTIGUOUS && vfft_policy_batch_lane_major(cfg)) &&
        //! A lane-major batch of 2D real transforms in place: N1 blocks of 2 (N2/2 + 1) K doubles.
        !(cfg->dims == 2 && cfg->howmany > 1 && cfg->layout == VFI_LAYOUT_IL &&
          cfg->batch_geom == VFFT_BATCH_LANE_MAJOR && vfft_policy_batch_lane_major(cfg)) &&
        //! A lane-major batch of 3D real transforms in place: N1 N2 rows of 2 (N3/2 + 1) K doubles.
        !(cfg->dims == 3 && cfg->howmany > 1 && cfg->layout == VFI_LAYOUT_IL &&
          cfg->batch_geom == VFFT_BATCH_LANE_MAJOR && vfft_policy_batch_lane_major(cfg)) &&
        //! Rank 4 to 7 in place: one transform, a contiguous batch of them, or a lane-major batch.
        !(cfg->dims >= 4 && vfft_policy_ilrn_ip_ok(cfg, cfg->howmany)) &&
        !(cfg->dims >= 4 && vfft_policy_ilrn_batch_ok(cfg, cfg->howmany)) &&
        !(cfg->dims >= 4 && cfg->howmany > 1 && cfg->layout == VFI_LAYOUT_IL &&
          cfg->batch_geom == VFFT_BATCH_LANE_MAJOR && vfft_policy_batch_lane_major(cfg)))
    {
        _vfft_warn("vfft_create: in-place %s is served INTERLEAVED only: 1D one transform "
                   "(a 2*(N/2+1)-double plane, N+1 at odd N), a 1D batch with "
                   "batch=VFFT_BATCH_CONTIGUOUS (that plane per transform) or lane-major "
                   "(one 2*(N/2+1)*howmany-double plane), rank 2 to 7 at any howmany as "
                   "contiguous transforms (every row padded to 2*(N_last/2+1) doubles, "
                   "one after another, natural order, every extent >= 2), a lane-major batch "
                   "of rank 2 to 7 (rows of 2*(N_last/2+1)*howmany doubles) — use "
                   "VFFT_PLACEMENT_OUT otherwise",
                   _vfft_tname(cfg->transform));
        return NULL;
    }
    struct vfft_wisdom_s *W = cfg->wisdom ? cfg->wisdom : _default_wisdom();

    //! The real-to-real transforms are 1D.
    if (cfg->dims >= 2 && _VFFT_IS_TRIG(cfg->transform))
    {
        _vfft_warn("vfft_create: %dD %s is not implemented — DCT/DST/DHT plans are 1D only",
                   cfg->dims, _vfft_tname(cfg->transform));
        return NULL;
    }
    /* The creates that are reached before the layout fork. Each stores executors of its own
     * in the plan, and returns here: the fork's _vfft_k1_bind_exec would replace them. */
// The float library serves interleaved complex transforms only.
#ifndef VFFT_FLOAT
    if (cfg->dims == 2 && (cfg->transform == VFFT_R2C || cfg->transform == VFFT_C2R) && K > 1 &&
        cfg->layout == VFI_LAYOUT_IL && cfg->batch_geom == VFFT_BATCH_LANE_MAJOR)
        return _vfft_create_lm2dr_il(cfg, W, K);     //! a lane-major batch of 2D real transforms
    if (cfg->dims >= 3 && (cfg->transform == VFFT_R2C || cfg->transform == VFFT_C2R) && K > 1 &&
        cfg->layout == VFI_LAYOUT_IL && cfg->batch_geom == VFFT_BATCH_LANE_MAJOR)
        return _vfft_create_lm3dr_il(cfg, W, K);     //! a lane-major real batch, rank 3 and up
    if (cfg->dims >= 4 && (cfg->transform == VFFT_R2C || cfg->transform == VFFT_C2R) && cfg->layout == VFI_LAYOUT_IL &&
        !vfft_policy_ilrn_batch_ok(cfg, K))          //! a contiguous batch goes on by its layout
        return _vfft_create_realn_il(cfg, W, K);     //! a real transform of rank 4 to 7
    if (cfg->dims < 2 && (cfg->transform == VFFT_R2C || cfg->transform == VFFT_C2R) && K > 1 &&
        cfg->layout == VFI_LAYOUT_IL && cfg->batch_geom != VFFT_BATCH_CONTIGUOUS)
        return _vfft_create_lmr_il(cfg, W, N, K);    //! a lane-major batch of 1D real transforms
    if (cfg->dims < 2 && (cfg->transform == VFFT_R2C || cfg->transform == VFFT_C2R) &&
        cfg->layout == VFI_LAYOUT_IL)
        return _vfft_create_real_door(cfg, W, N, K); //! one 1D real transform
    if (cfg->transform == VFFT_DST2 || cfg->transform == VFFT_DST3)
        return _vfft_create_dst_il(cfg, W, 0);       //! DST-II and DST-III
    if (cfg->transform == VFFT_DCT1 || cfg->transform == VFFT_DST1)
        return _vfft_create_type1_il(cfg, W, 0);     //! DCT-I and DST-I
    if (cfg->transform == VFFT_DCT2 || cfg->transform == VFFT_DCT3)
        return _vfft_create_dct_il(cfg, W, 0);       //! DCT-II and DCT-III
    if (cfg->transform == VFFT_DCT4 || cfg->transform == VFFT_DST4)
        return _vfft_create_type4_il(cfg, W, 0);     //! DCT-IV and DST-IV
#endif
    //! The layout fork. An interleaved plan gets its executor on the way out (il/il_execute.h).
    if (cfg->layout == VFI_LAYOUT_IL)
        return _vfft_k1_bind_exec(_vfft_il_create(cfg, W, N, K));
#ifndef VFFT_FLOAT
    return _vfft_split_create(cfg, W, N, K);
#else
    //! The float library has no split layout: vfft_api.h refused the request.
    return NULL;
#endif
}


/*! A batch of planes or volumes: the executes that gave each worker thread whole planes,
 *  which are defined with the batch (il/rank2/plane_queue.h). */
long _vfft_pq_mt_count = 0;
long vfft_pq_mt_passes(void) { return _vfft_pq_mt_count; }
//! The same batch run as groups of threads, one group to a volume.
long _vfft_pq_grp_count = 0;
long vfft_pq_grp_passes(void) { return _vfft_pq_grp_count; }


#include "plane_queue.h" // the batch of 2D planes or 3D volumes

/* Execute and destroy. The include stands here, after plane_queue.h: the execute code calls
 * _pq_execute, which that file defines because the create code calls it too. */
#define VFFT_EXECUTE_IMPL //!< this file is the one that defines what vfft_execute.h holds
#include "vfft_execute.h"
#include "vfft_api.h" // the public functions: vfft_create, vfft_execute, vfft_execute_split, vfft_info, vfft_error

/*! Returns 1 unless the process turned saving off with VFFT_WISDOM_WRITE=0, which is read
 *  once. With saving off, winners stay in memory for the process. */
static int _vfft_save_enabled(void)
{
    static int v = -1;
    if (v < 0)
    {
        const char *e = getenv("VFFT_WISDOM_WRITE");
        v = !(e && e[0] == '0' && !e[1]);
    }
    return v;
}

/*!
 * @brief Serves the request for a plan that chooses its own row pitch (VFFT_FLAG_OWN_PITCH;
 *        owned_buffers in the request).
 *
 * It is served for the in-place interleaved real plan of rank 2 or 3. Such a plan works in
 * one buffer whose rows are padded, and with the flag it pads them to the pitch that suits
 * it. The caller reads the pitch from vfft_info().stride and lays the buffer out at it.
 * Every other request with the flag is refused. A request without it goes straight to
 * _vfft_create_inner.
 *
 * @param cfg  the request
 * @return the plan; NULL with the reason recorded
 */
static vfft_plan _vfft_create_outer(const vfft_cfg_t *cfg)
{
    if (!cfg->owned_buffers)
        return _vfft_create_inner(cfg);
    /* The plan is built at the pitch that the policy names for it. A nested create (the plane
     * child of a rank 3 plan) ends there: only the caller's own plan reports a pitch. */
    if (vfft_policy_own_pitch_ok(cfg, _vfft_plan_threads(cfg)))
    {
        struct vfft_plan_s *h = (struct vfft_plan_s *)_vfft_create_inner(cfg);
        size_t rows, pitch;
        if (!h)
            return NULL;
        if (_vfft_create_depth > 1)
            return h;
        if (cfg->dims == 3)
        {
            rows = (size_t)h->N * (size_t)h->N2;
            pitch = 2 * (size_t)h->ilndr->hp3;
        }
        else
        {
            rows = (size_t)h->N;
            pitch = 2 * h->il2d_ipP;
        }
        h->own_pitch = pitch; //! the caller lays its buffer out at this pitch (vfft_info().stride)
        (void)rows;
        return h;
    }
    _vfft_warn("vfft_create: VFFT_FLAG_OWN_PITCH (owned buffers) is served for the in-place interleaved "
               "2D and 3D real plan only (the plan's own padded plane); the split padded batch was retired "
               "with the stride engine (2026-11-06) -- drop the flag (got %s, rank %d, layout=%s)",
               _vfft_tname(cfg->transform), cfg->dims, cfg->layout == VFI_LAYOUT_IL ? "INTERLEAVED" : "SPLIT");
    return NULL;
}

/* The create lock: one create at a time in the process.
 *
 * The planner keeps its work planes and its candidate lists in statics, and two measurements
 * at once would disturb each other's timings. So creates on two threads take turns. The
 * lock is recursive, because creates nest. Execute never takes it. The pool's lock
 * (common/support/threads.h) is taken inside this one, never the other way round. */
#ifdef _WIN32
static CRITICAL_SECTION _vfft_create_cs;
static volatile LONG _vfft_create_cs_init = 0;
static void _vfft_create_lock(void)
{
    if (_vfft_create_cs_init != 2)
    {
        if (InterlockedCompareExchange(&_vfft_create_cs_init, 1, 0) == 0)
        {
            InitializeCriticalSection(&_vfft_create_cs);
            InterlockedExchange(&_vfft_create_cs_init, 2);
        }
        else
            while (_vfft_create_cs_init != 2)
                _mm_pause();
    }
    EnterCriticalSection(&_vfft_create_cs);
}
static void _vfft_create_unlock(void) { LeaveCriticalSection(&_vfft_create_cs); }
#elif defined(__linux__)
static pthread_mutex_t _vfft_create_cs = PTHREAD_RECURSIVE_MUTEX_INITIALIZER_NP;
static void _vfft_create_lock(void) { pthread_mutex_lock(&_vfft_create_cs); }
static void _vfft_create_unlock(void) { pthread_mutex_unlock(&_vfft_create_cs); }
/* A fork copies the memory of the process and only the thread that calls it. The child would
 * wait for ever for a worker, or for a lock, that another thread held. So a fork waits for a
 * create and for a hand-out that run on other threads, and the child gets an empty pool and
 * new locks (_thread_pool_fork_child in common/support/threads.h). The locks are taken in the
 * order that a create takes them. */
static void _vfft_fork_before(void)
{
    _vfft_create_lock();
    _thread_pool_fork_before();
}
static void _vfft_fork_parent(void)
{
    _thread_pool_fork_parent();
    _vfft_create_unlock();
}
static void _vfft_fork_child(void)
{
    static const pthread_mutex_t fresh = PTHREAD_RECURSIVE_MUTEX_INITIALIZER_NP;
    _thread_pool_fork_child();
    _vfft_create_cs = fresh;
}
//! Asks the system for the three calls above; once in a process, before its first worker starts.
static void _vfft_fork_watch(void)
{
    pthread_atfork(_vfft_fork_before, _vfft_fork_parent, _vfft_fork_child);
}
#else
static void _vfft_create_lock(void) {}
static void _vfft_create_unlock(void) {}
#endif

/*!
 * @brief The library's own create.
 *
 * vfft_create() calls it for the caller's request, and every plan that needs another plan
 * calls it for that plan. It:
 * @verbatim
 *   - takes the create lock;
 *   - gives the outermost create its permission to save winners (wisdom_write); a nested
 *     create keeps the permission in the request that it was passed;
 *   - counts the nesting (_vfft_create_depth). When the outermost create returns, it leaves
 *     the measurement scope that the first clock read of a measuring create entered
 *     (common/support/race_scope.h);
 *   - on success, keeps the worker threads of the plan alive until vfft_destroy, and gives
 *     an out-of-place interleaved real plan its copy buffer;
 *   - names the memory as the reason of a refusal that came after an allocation had failed
 *     (the outermost create);
 *   - lets go of the workers that it held ready for its races (_vfft_create_hold).
 * @endverbatim
 *
 * @param cfg  the request
 * @return the plan; NULL with the reason recorded
 */
static vfft_plan _vfft_create_cfg(const vfft_cfg_t *cfg)
{
    vfft_cfg_t c;
    vfft_plan h;
    int held;
    if (!cfg)
    {
        _vfft_warn("vfft_create: NULL config");
        return NULL;
    }
    /* Inside a replay that has refused (common/support/replay.h), the outcome is settled: a
     * nested create builds nothing more. */
    if (vfft_replay_refused())
        return NULL;
    c = *cfg;
    _vfft_create_lock();
    //! The outermost create decides whether winners are saved.
    if (_vfft_create_depth == 0)
    {
        c.wisdom_write = _vfft_save_enabled();
        vfft_alloc_failure_clear();
    }
    _vfft_create_depth++;
    held = _vfft_create_held; //! the hold of a create around this one, which is that one's to end
    h = _vfft_create_outer(&c);
    if (--_vfft_create_depth == 0)
        _vfft_scope_create_done();
    if (h)
    {
        struct vfft_plan_s *hp = (struct vfft_plan_s *)h;
        if (!hp->pool_ref) //! else a create inside this one counted it
        {
            hp->pool_ref = hp->nthreads;
            thread_pool_plan_retain(hp->pool_ref); //! its workers stay alive until vfft_destroy
        }
        /* The copy buffer of an out-of-place interleaved real plan, for a call with one buffer
         * (vfft_execute.h). It has the size of the input: the real data for R2C, the half
         * spectrum for C2R, times the batch count. The size is taken over every extent of the
         * plan, up to rank 7: `last` is the last extent, and `lead` the product of the others. */
        if (hp->layout == (int)VFI_LAYOUT_IL && hp->placement != VFFT_INPLACE &&
            (hp->transform == VFFT_R2C || hp->transform == VFFT_C2R) && !hp->alias_scr)
        {
            const int ext[7] = { hp->N, hp->N2, hp->N3, hp->N4, hp->N5, hp->N6, hp->N7 };
            size_t lead = 1, last = (size_t)hp->N;
            for (int r = 1; r < 7 && ext[r] > 0; r++)
            {
                lead *= last;
                last = (size_t)ext[r];
            }
            const size_t per = hp->transform == VFFT_R2C ? lead * last : lead * 2 * (last / 2 + 1);
            const size_t K = hp->K > 0 ? hp->K : 1;
            hp->alias_doubles = per * K;
            hp->alias_scr = (vfft_real *)vfft_aligned_alloc(hp->alias_doubles * sizeof(vfft_real));
            if (!hp->alias_scr)
            {
                _vfft_warn("vfft_create: %s out of place: out of memory (the one-buffer copy, %zu doubles, could not "
                           "be allocated)", _vfft_tname(hp->transform), hp->alias_doubles);
                vfft_destroy(h);
                h = NULL;
            }
        }
    }
    /* Where an engine could not be built for want of memory, the create tries the next one, and the
     * refusal at the end may say that nothing serves the shape. The reason is the memory. */
    if (!h && _vfft_create_depth == 0 && vfft_alloc_failed() && !strstr(_vfft_err_buf, "out of memory"))
        _vfft_warn("vfft_create: out of memory: %zu bytes could not be allocated at %s:%d", _vfft_alloc_failure.bytes,
                   vfft_replay_place(_vfft_alloc_failure.file), _vfft_alloc_failure.line);
    if (!held && _vfft_create_held)
        _vfft_create_unhold(); //! after the plan has its own hold: its workers never sleep in between
    _vfft_create_unlock();
    return h;
}

#include "vfft_memory.h" // vfft_malloc, vfft_free, vfft_alignment and the plan's buffers
/* The measurement scope for a caller's own timing: vfft_measure_begin, vfft_measure_end and
 * the functions beside them. */
#include "vfft_measure.h"

//! Loads the wisdom bundle of a directory. Returns NULL when memory runs out.
static vfft_wisdom *_vfft_wisdom_load(const char *dir)
{
    struct vfft_wisdom_s *W = (struct vfft_wisdom_s *)vfft_plain_calloc(1, sizeof *W);
    if (!W)
        return NULL;
    _bundle_paths(W, dir);
    _bundle_load(W);
    return W;
}
//! Writes every file of a bundle, to dir where one is given. Returns 0, or -1.
static int _vfft_wisdom_save(const vfft_wisdom *w, const char *dir)
{
    if (!w)
        return -1;
    struct vfft_wisdom_s tmp = *w; //! a copy, pointed at dir when one is given
    if (dir && dir[0])
        _bundle_paths(&tmp, dir);
    int rc = 0;
    //! Write every file of the store. The copy shares the rows of w; only its flags change.
    {
        int i;
        if (dir && dir[0])
            vw2_repoint(&tmp.vw2, dir);
        for (i = 0; i < VW2_NSHARDS; i++)
            if (!tmp.vw2.poisoned[i])
                tmp.vw2.dirty[i] = 1;
        rc = vw2_save(&tmp.vw2) == VW2_OK ? 0 : -1;
    }
    return rc;
}
//! Closes a bundle and frees it.
static void _vfft_wisdom_free(vfft_wisdom *w)
{
    if (!w)
        return;
    vw2_close(&w->vw2);
    free(w);
}

//! Returns the folder of the library's own wisdom store.
const char *vfft_wisdom_folder(void) { return _default_wisdom()->vw2.dir; }
//! Returns the identity of this CPU, as the store stamps its files.
const char *vfft_wisdom_identity(void) { return vfft_cpu_identity(); }
//! Returns the id of this build.
const char *vfft_wisdom_build(void) { return _vfft_build_id(); }

//! The text of a report, which grows as pieces are added.
typedef struct
{
    char *t;
    size_t len, cap;
} _vfft_rep_t;
//! Adds formatted text to a report.
static void _vfft_rep(_vfft_rep_t *r, const char *fmt, ...)
{
    va_list ap;
    int need;
    va_start(ap, fmt);
    need = vsnprintf(NULL, 0, fmt, ap);
    va_end(ap);
    if (need <= 0)
        return;
    if (r->len + (size_t)need + 1 > r->cap)
    {
        size_t nc = r->cap ? r->cap * 2 : 1024;
        char *nt;
        while (nc < r->len + (size_t)need + 1)
            nc *= 2;
        nt = (char *)vfft_plain_realloc(r->t, nc);
        if (!nt)
            return;
        r->t = nt;
        r->cap = nc;
    }
    va_start(ap, fmt);
    vsnprintf(r->t + r->len, r->cap - r->len, fmt, ap);
    va_end(ap);
    r->len += (size_t)need;
}

/*!
 * @brief Describes the library's own store: its folder, its identity, the id of this build,
 *        and its rows counted by the build that measured them.
 *
 * @param list_build  when given, the rows of that build are listed too, one on a line; ""
 *                    lists the rows that carry no build id
 * @param buf         the text
 * @param n           the size of buf: as with snprintf, at most n - 1 characters are written
 * @return the full length of the text
 */
size_t vfft_wisdom_report(const char *list_build, char *buf, size_t n)
{
    const vw2_store_t *s = &_default_wisdom()->vw2;
    const char *me = _vfft_build_id();
    const char **id = NULL;
    int *cnt = NULL, nid = 0, cap = 0, i, j, none = 0, me_at = -1;
    _vfft_rep_t r = {NULL, 0, 0};
    size_t len;
    for (i = 0; i < s->nrec; i++)
    {
        const char *b = vw2_rec_get(&s->rec[i], "bld");
        if (!b)
        {
            none++;
            continue;
        }
        for (j = 0; j < nid; j++)
            if (!strcmp(id[j], b))
                break;
        if (j == nid)
        {
            if (nid == cap)
            {
                const int nc = cap ? cap * 2 : 16;
                const char **ni = (const char **)vfft_plain_realloc((void *)id, (size_t)nc * sizeof *ni);
                int *nn;
                if (!ni)
                    continue;
                id = ni;
                nn = (int *)vfft_plain_realloc(cnt, (size_t)nc * sizeof *nn);
                if (!nn)
                    continue;
                cnt = nn;
                cap = nc;
            }
            id[nid] = b;
            cnt[nid] = 0;
            nid++;
        }
        cnt[j]++;
        if (!strcmp(b, me))
            me_at = j;
    }
    _vfft_rep(&r, "wisdom folder: %s\n", s->dir);
    _vfft_rep(&r, "identity:      %s\n", s->meta[0] ? s->meta : vfft_cpu_identity());
    _vfft_rep(&r, "this build:    %s\n", me);
    _vfft_rep(&r, "rows by build: %d row(s)\n", s->nrec);
    if (me_at >= 0)
        _vfft_rep(&r, "  %-28s %7d   (this build)\n", me, cnt[me_at]);
    for (j = 0; j < nid; j++)
        if (j != me_at)
            _vfft_rep(&r, "  %-28s %7d\n", id[j], cnt[j]);
    if (none)
        _vfft_rep(&r, "  %-28s %7d   (saved before rows carried a build stamp)\n", "(no stamp)", none);
    if (list_build)
    {
        _vfft_rep(&r, "rows of %s:\n", list_build[0] ? list_build : "(no stamp)");
        for (i = 0; i < s->nrec; i++)
        {
            const char *b = vw2_rec_get(&s->rec[i], "bld");
            char kb[192];
            if (list_build[0] ? !(b && !strcmp(b, list_build)) : (b != NULL))
                continue;
            vw2__key_format(&s->rec[i].key, kb, sizeof kb);
            _vfft_rep(&r, "  %s\n", kb);
        }
    }
    len = r.len;
    if (buf && n)
    {
        const size_t k = len < n - 1 ? len : n - 1;
        if (r.t && k)
            memcpy(buf, r.t, k);
        buf[k] = '\0';
    }
    free(r.t);
    free((void *)id);
    free(cnt);
    return len;
}

//! Returns the size of the thread pool, for the diagnostics header.
int vfft_pool_threads(void) { return thread_pool_size(); }
//! Returns the number of clones of a contiguous batch; -1 for a plan that is no such batch.
int vfft_plan_tc_workers(vfft_plan p)
{
    const struct vfft_plan_s *h = (const struct vfft_plan_s *)p;
    if (!h)
        return -1;
    //! A 2D real plan: the count of its row plan, which is the batch that threads.
    if (h->il2d_row)
        return vfft_plan_tc_workers(h->il2d_row);
    if (!h->tcb)
        return -1; //! not a contiguous batch
    return h->tcbw_n;
}
//! Returns the name of the instruction set of the build.
const char *vfft_isa(void) { return VFFT_ISA_NAME; }
/*! Returns the name of the engine or form that serves a plan, as vfft_info() reports it. A 1D
 *  interleaved plan reports the name that its wisdom row uses, so that the column of a tool
 *  and the row of a store agree. "-" when there is nothing to name. */
static const char *_vfft_plan_route(vfft_plan p)
{
    const struct vfft_plan_s *h = (const struct vfft_plan_s *)p;
    if (h && (h->zts || h->zts_row
#ifdef VFFT_SPLIT_BLUESTEIN
              || h->zts_blu
#endif
              ))
        return "zts"; //! zturn-ts, the engine of the split layout
    if (!h || h->layout != (int)VFI_LAYOUT_IL)
        return "-";
    /* A real plan of rank 3: its structure and the form of its first axis. A plan that
     * threads reports the threaded form, with the prefix plane+. */
    if (h->ilndr)
    {
        const int mt = h->ilndr->mt == 2 && h->ilndr->mt_t > 1;
        const int a = mt ? h->ilndr->mts : h->ilndr->arm, f = mt ? h->ilndr->mtf : h->ilndr->nf;
        const char *s = a == 3 ? (f == 2 ? "band+strips" : "band") : a == 2 ? (f == 2 ? "payonce+strips" : "payonce")
                                                                            : (f == 2 ? "child+strips" : "child");
        if (!mt)
            return s;
        return a == 3 ? "plane+band" : a == 2 ? (f == 3 ? "plane+payonce+stages" : f == 2 ? "plane+payonce+strips"
                                                                                          : "plane+payonce")
                                              : (f == 2 ? "plane+child+strips" : "plane+child");
    }
    if (h->lm && h->N4 > 0 && h->transform != VFFT_C2C && h->K == 1)
        return "child"; //! a real plan of rank 4 to 7: a plan one rank lower, then the first axis
    //! A lane-major batch: on ZCP, or on its column pass.
    if (h->lm && h->lmz)
        return "lm+zcp";
    if (h->lm)
        return h->il2d_col.blu ? (h->il2d_col.tpc ? "lm+tpc" : "lm+blu") : "lm";
    /* A 2D interleaved plan: the form of its column pass. +rb and +rb2 mark batched rows,
     * turn the whole plane run through the 1D engine, csk the skewed column pass, tpc the
     * turned pass of a prime N1, srow the walk with the rows first (il/rank2/il2d_srow.h). */
    if (h->N2 > 0 && h->N3 == 0 && h->il2d_col.nst > 0)
    {
        if (h->il2d_srow)
            return h->il2d_srow->rk[0] ? "srow+rb" : "srow";
        if (h->il2d_turn)
            return "turn";
        if (h->il2d_col.blu)
            return h->il2d_col.tpc ? "tpc" : "blu";
        if (h->il2d_csk)
            return h->il2d_rowb2 ? "csk+rb2" : h->il2d_rowb ? "csk+rb"
                                                            : "csk";
        return h->il2d_rowb2 ? "chain+rb2" : h->il2d_rowb ? "chain+rb"
                                                          : "chain";
    }
    if (!h->k1_on)
    {
        /* An in-place plan carries no route field. The name comes from the engine that it
         * holds, of which there is one. */
        if (h->k1il2p)
            return "2p";
        if (h->k1il3p)
            return "chain3";
        if (h->k1ilfd)
            return "flat";
        if (h->k1ztt)
            return "ztt";
        if (h->k1zcp)
            return "zcp";
        if (h->k1fcp)
            return "fcp";
        if (h->k1fs)
            return "fs";
        if (h->k1_mono_ilf)
            return "mono";
        if (h->k1ilpr)
            return "prime";
        return "-";
    }
    if (h->k1_il_route < 0 || h->k1_il_route > VW2_OOP_IL_ROUTE_MAX)
        return "-";
    return vw2_oop_il_name[h->k1_il_route];
}

/* The plan fingerprint (vfft_fingerprint.h): a text that names every choice a plan was built
 * from, for tests that compare the plans of two builds. It is compiled only with
 * VFFT_FINGERPRINT defined; without it this section is empty. */
#ifdef VFFT_FINGERPRINT
#include "vfft_fingerprint.h"

//! Appends formatted text to out, and counts its length even when it does not fit.
#define FP__ADD(...)                                               \
    do                                                             \
    {                                                              \
        int _w = snprintf(out + used, used < cap ? cap - used : 0, \
                          __VA_ARGS__);                            \
        if (_w > 0)                                                \
            used += (size_t)_w;                                    \
    } while (0)

//! Whether a pointer is set, never its value: an address differs from run to run.
#define FP__P(f) ((h->f) ? 1 : 0)


//! Writes what a ZCP plan runs as text: its shape, or the stages or passes that a contiguous batch gave it.
static const char *vfft__fp_zcp(const vfft_zcp_plan_t *p, char *b, size_t cap)
{
#if VFFT_ZCP_ON
    size_t at;
    if (p->two)
        (void)snprintf(b, cap, "%d.%d%s%s", p->two->shape.n1, p->two->n2, p->two->shape.own_plane ? " own plane" : "",
                       p->two->shape.stream_out ? " past" : "");
    else
    {
        at = strlen(vfft_zcp_shape_text(p->stages ? &p->stages->shape : &p->shape, b, cap));
        if (at < cap)
            (void)snprintf(b + at, cap - at, "%s%s", p->split && p->split->ahead ? " ahead" : "", p->past ? " past" : "");
    }
    return b;
#else
    return vfft_zcp_shape_text(&p->shape, b, cap);
#endif
}

//! Writes the fingerprint of one plan and of the plans that it owns.
static size_t vfft__fp_node(const struct vfft_plan_s *h, int depth,
                            char *out, size_t cap, size_t used);

//! Writes the fingerprint of a child plan, under the tag that names its part.
static size_t vfft__fp_child(const struct vfft_plan_s *c, const char *tag,
                             int depth, char *out, size_t cap, size_t used)
{
    if (!c)
        return used;
    FP__ADD("@fp d=%d via=%s ", depth, tag);
    return vfft__fp_node(c, depth, out, cap, used);
}

static size_t vfft__fp_node(const struct vfft_plan_s *h, int depth,
                            char *out, size_t cap, size_t used)
{
    if (!h)
        return used;

    //! 1. What the request asked for.
    FP__ADD("t=%d place=%d lay=%d n=%d,%d,%d,%d q=%zu nthr=%d "
            "padded=%d exec_me=%d",
            (int)h->transform, (int)h->placement, h->layout,
            h->N, h->N2, h->N3, h->N4, h->K, h->nthreads,
            h->padded, h->exec_me);

    //! 2. The engine and form that were chosen.
    FP__ADD(" | k1=%d il=%d zr2c=%d",
            h->k1_on, h->k1_il_route,
            h->zr2c_route);
    FP__ADD(" tcbw=%d tcmt=%d tcbsn=%zu tcbdn=%zu pqw=%d pqmt=%d pqn=%zu",
            h->tcbw_n, h->tc_mt, h->tcb_sn, h->tcb_dn,
            h->pq_wn, h->pq_mt, h->pq_n);
    FP__ADD(" il2d=[nst=%d wc=%d wl=%d cut=%d tf=%d roop=%d cmt=%d"
            " oddn2=%d nat=%d blu=%d turn=%d csk=%d tpc=%d]",
            h->il2d_col.nst, h->il2d_col.wc, h->il2d_col.wl, h->il2d_col.cut, h->il2d_col.tfuse,
            _il2d_ro_of(h), h->il2d_col.colmt, h->il2d_oddn2, //! roop: the row route, 0, 2 or 3
            h->il2d_col.nat, h->il2d_col.blu, h->il2d_turn, h->il2d_csk,
            h->il2d_col.tpc);                                 //! tpc: the turned prime column pass

    //! 3. Which child plans and engines the plan holds, in a fixed order.
    FP__ADD(" | have=%d%d%d%d%d%d%d%d%d%d",
            FP__P(k1il2p), FP__P(k1il3p), FP__P(k1ilpr), FP__P(k1ilfd), FP__P(k1ztt),
            FP__P(k1fs),
            FP__P(tcb), FP__P(tcbw),
            FP__P(zr2c_kid), FP__P(k1zcp));
    FP__ADD(" il2dhave=%d%d%d%d",
            FP__P(il2d_row), FP__P(il2d_roww),
            ((h->il2d_col.natperm) ? 1 : 0), FP__P(pq_inner));
    //! The four-step: its split, order, form and band width, and its child plan's thread count.
    FP__ADD(" k1fs=[%dx%d scr=%d form=%d wl=%d B=%d thr=%d]",
            h->k1fs ? h->k1fs->N1 : 0, h->k1fs ? h->k1fs->N2 : 0,
            h->k1fs ? h->k1fs->scr : 0, h->k1fs ? h->k1fs->form : 0,
            h->k1fs ? h->k1fs->sbwl : 0, h->k1fs ? h->k1fs->B : 0,
            h->k1fs ? h->k1fs->nthreads : 0);
    /* The flat chain's threading. Then a complex plan of rank 3 and above: its structure and,
     * for each column axis, the chain's length and the Bluestein length (0 for a chain). */
    FP__ADD(" ilfd=[mt=%d/%d tw=%d/%d]",
            h->k1ilfd ? h->k1ilfd->mt : 0, h->k1ilfd ? h->k1ilfd->mt_t : 0,
            h->k1ilfd ? h->k1ilfd->tw : 0, h->k1ilfd ? h->k1ilfd->mt_tw : 0);
    FP__ADD(" ilnd=[nat=%d arm=%d ax0=%d/%d/wl%d ax1=%d/%d mt=%d/%d/%d]\n",
            h->ilnd ? h->ilnd->nat : 0,
            h->ilnd ? h->ilnd->arm : 0,
            h->ilnd ? h->ilnd->ax0.nst : 0, h->ilnd ? h->ilnd->ax0.blu : 0,
            h->ilnd ? h->ilnd->ax0.wl : 0,
            h->ilnd ? h->ilnd->ax1.nst : 0, h->ilnd ? h->ilnd->ax1.blu : 0,
            h->ilnd ? h->ilnd->mt : 0, h->ilnd ? h->ilnd->mt_t : 0,
            h->ilnd ? (h->ilnd->arm == 1 ? h->ilnd->wn1 : h->ilnd->wn2) : 0);

    //! The real engines: each prints its choices only when the plan holds it.
    if (h->zrp)
        FP__ADD(" zrp=[%dx%d]", h->zrp->R1, h->zrp->R2);
    if (h->zrm)
        FP__ADD(" zrm=rn1");
    if (h->zfsr)
        FP__ADD(" zfsr=[%dx%d]", h->zfsr->N1, h->zfsr->N2); //! its child plan follows below
    if (h->zrf)
    {
        char cs[48];
        vfft_zrf_chain_str(h->zrf->R, h->zrf->K, cs, sizeof cs);
        FP__ADD(" zrf=[%s%s/w%d/m%d]", cs, h->zrf->nomsz ? "/t" : "", h->zrf->tile, h->zrf->mt);
    }
    if (h->zrb)
    {
        char cs[96];
        vfft_zrb_str(h->zrb, cs, sizeof cs);
        if (h->K > 1)
            FP__ADD(" zrb=[K%zu/%s]", h->K, cs);
        else
            FP__ADD(" zrb=[%s/m%d]", cs, h->zrb->mt);
    }
    if (h->k1ilpr)
        FP__ADD(" ilpr=[%s/M%d/m%d]", vfft_ilprime_name[h->k1ilpr->method], h->k1ilpr->M, h->k1ilpr->mt);
    if (h->zttr)
    {
        char cs[40];
        vfft_ztt_chain_str(h->zttr->zt, cs, sizeof cs);
        FP__ADD(" zttr=[%s/%zu/s%d/m%d]", cs, h->zttr->zt->tile, h->zttr->stk, h->zttr->mt);
    }
    //! ZCP: one transform with its threads, and a lane-major batch.
    if (h->k1zcp)
    {
        char zs[96];
        FP__ADD(" zcp=[%s T%d]", vfft__fp_zcp(h->k1zcp, zs, sizeof zs), h->k1zcp->T);
    }
    if (h->lmz)
    {
        char zs[96];
        FP__ADD(" lmz=[%s]", vfft_zcv_cut_text(&h->lmz->cut, zs, sizeof zs));
    }
    //! FCP: one transform with its threads, and whether a batch writes past the caches.
    if (h->k1fcp)
    {
        char zs[96];
        FP__ADD(" fcp=[%s T%d%s]", vfft_fcp_shape_text(&h->k1fcp->shape, zs, sizeof zs), h->k1fcp->T,
                h->k1fcp->past ? " past" : "");
    }
    //! 4. The child plans, each on a line of its own: a child that changed its choices shows here.
    //! The complex transform inside a real one: its recipe, which the real plan's row stores.
    if (h->zr2c_kid)
    {
        const vfft_il_cand_t *kc = &h->zr2c_kid->c;
        FP__ADD(" zr2c_child=[r%d %d.%d c3=%d.%d fl=%d zt=%d tw=%d kv=%d bkv=%d %s]", kc->route, kc->R1, kc->R2,
                kc->c3_A, kc->c3_B, kc->il_fl_n, kc->il_zt_n, kc->il_tw, kc->il_kv, kc->il_bkv, kc->il_flf);
        if (kc->route == VFFT_K1_IL_PRIME)
        {
            vw2_zr2c_child_t kr;
            _zr2c_child_of_kid(&kr, h->zr2c_kid);
            FP__ADD(" zr2c_prime=[m%d %s %s tw=%d mt=%d]", kr.pm, kr.pin, kr.psh, kr.ptw, kr.mt);
        }
        else if (_zr2c_kid_threaded(h->zr2c_kid))
        {
            //! The child's own threaded form: its form and width, and a four-step's split.
            vw2_zr2c_child_t kr;
            _zr2c_child_of_kid(&kr, h->zr2c_kid);
            FP__ADD(" zr2c_mt=[%d tw=%d sb=%d]", kr.mt, kr.mt_tw, kr.mtsb_n);
        }
    }
    used = vfft__fp_child(h->tcb, "tcb", depth + 1, out, cap, used);
    used = vfft__fp_child(h->tcb0, "tcb0", depth + 1, out, cap, used);
    if (h->zr2c_kid && h->zr2c_kid->b.fs)
        used = vfft__fp_child(h->zr2c_kid->b.fs->c2d, "zr2cfsc2d", depth + 1, out, cap, used);
    if (h->zfsr && h->zfsr->fs)
        used = vfft__fp_child(h->zfsr->fs->c2d, "zfsrc2d", depth + 1, out, cap, used);
    used = vfft__fp_child(h->pq_inner, "pq", depth + 1, out, cap, used);
    used = vfft__fp_child(h->il2d_row, "il2drow", depth + 1, out, cap, used);
    used = vfft__fp_child(h->il2d_rows, "il2drows", depth + 1, out, cap, used);
    if (h->ilnd)
    {
        used = vfft__fp_child(h->ilnd->child, "ilndchild", depth + 1, out, cap, used);
        used = vfft__fp_child(h->ilnd->row, "ilndrow", depth + 1, out, cap, used);
    }
    return used;
}

//! Writes the fingerprint of a plan into out. Returns the full length of the text.
size_t vfft__fingerprint(void *hv, char *out, size_t cap)
{
    const struct vfft_plan_s *h = (const struct vfft_plan_s *)hv;
    size_t used = 0;
    if (!out || cap == 0)
        return 0;
    out[0] = '\0';
    FP__ADD("@fpv 1\n");
    if (!h)
    {
        FP__ADD("@fp NULL\n");
        return used;
    }
    FP__ADD("@fp d=0 via=root ");
    used = vfft__fp_node(h, 0, out, cap, used);
    return used;
}

//! Copies six of the engagement counters, for the fingerprint tests.
void vfft__fp_counters(long *out6)
{
    if (!out6)
        return;
    out6[0] = _vfft_tc_mt_dispatch_count;
    out6[1] = _vfft_il2d_col_mt_count;
    out6[2] = _vfft_il2d_row_mt_count; //! the 2D real row passes
    out6[3] = _vfft_pq_mt_count;
    out6[4] = 0;                       //! unused
    out6[5] = _vfft_create_race_count;
}

#undef FP__P
#undef FP__ADD
#endif // VFFT_FINGERPRINT
