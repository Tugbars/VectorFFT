/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/*!
 * @file vfft_api.h
 * @brief The public functions of include/vfft.h: vfft_create, vfft_execute,
 *        vfft_execute_split, vfft_info and vfft_error.
 *
 * vfft_destroy is in vfft_execute.h, and vfft_malloc and vfft_free are in vfft_memory.h.
 *
 * What is here, in reading order:
 * @verbatim
 *   _vfft_api_dir_refused  the check of a wisdom_dir name, for both planners
 *   _vfft_store_for_dir    the wisdom store of a directory, opened once for the process
 *   _vfft_api_estimates    which planner plans a request
 *   _vfft_api_translate    the caller's vfft_config_t into the internal request
 *   vfft_create            the CPU check, then _vfft_create_checked
 *   vfft_execute           the fast path, then _vfft_api_execute_slow
 *   vfft_execute_split     execute for a split plan
 *   vfft_info              the buffer sizes of a plan, its stride, thread count and engine
 *   vfft_error             the reason of the last refusal on this thread
 * @endverbatim
 * The translation. Nothing below this file reads a vfft_config_t. _vfft_api_translate turns
 * it into a vfft_cfg_t (common/plan/vfft_cfg.h), whose zero value means something else: a
 * zeroed public configuration is an interleaved, out-of-place transform in natural order on
 * one thread. The rules:
 * @verbatim
 *   - Natural order is the default at every rank and in both layouts. Where the own order
 *     of a layout is not natural (split complex transforms of rank 2 and above), the
 *     request names natural order.
 *   - A real-to-real transform takes no layout, order or batch geometry.
 *   - The default batch is contiguous for interleaved complex transforms, and lane-major
 *     for real transforms and for the split layout.
 *   - A thread count of 0 or 1 is one thread.
 *   - Two planners: the estimate (il/estimate/) plans by formulas, measures nothing and
 *     opens no wisdom store; the measuring planner (vfft.c) serves a stored choice or
 *     measures. Which one plans a request is decided once, on this configuration, by
 *     _vfft_api_estimates: the estimate plans every interleaved C2C, R2C and C2R request
 *     and DCT-I to DCT-IV and DST-I to DST-IV, and the measuring planner the split layout
 *     and the float library (and it refuses the DHT, which neither planner serves).
 *     VFFT_FLAG_PATIENT and VFFT_FLAG_RECALIBRATE select the measuring planner;
 *     VFFT_FLAG_ESTIMATE selects the estimate. VFFT_FLAG_ESTIMATE beside either of the other
 *     two is refused, and so is VFFT_FLAG_EXHAUSTIVE. A request that the estimate refuses is
 *     never planned by measuring in its place. The estimate's own refusals start with
 *     EST_WARN_PREFIX, whether the estimate was named or taken by default; a check that it
 *     shares with the measuring planner (the thread count, the wisdom_dir name, the creates of
 *     the DCT and the DST) keeps the text of that check. The environment variables that select
 *     a choice of a plan (VFFT_IL2D_WL, ...) steer the measuring planner only: an estimate
 *     create reads none of them (common/support/replay.h).
 *   - Scrambled order is served where vfft_policy_scr_ok says (il/planning/policy_il.h),
 *     whichever way the request is planned. The estimate plans a request of rank 2 or 3 that
 *     names it as its natural twin, which the contract of scrambled order allows
 *     (_vfft_create_estimate in il/estimate/c2c_estimate_il.h).
 *   - A C2R plan may overwrite its input unless VFFT_FLAG_PRESERVE_INPUT is set. Every
 *     other plan keeps its input unless VFFT_FLAG_DESTROY_INPUT is set. The two flags
 *     together are refused.
 *   - wisdom_dir names the store of the measuring planner: it is loaded once for the
 *     process and kept, and a create saves its winners into it before it returns. The
 *     estimate does not open it. The name is checked in the same way for both planners
 *     (_vfft_api_dir_refused).
 * @endverbatim
 * Refusals. A function that refuses records why with _vfft_warn (common/support/diag.h). The
 * text goes into a buffer of the calling thread, which vfft_error() returns. It is printed
 * only under VFFT_FLAG_VERBOSE (for one create) or the environment variable VFFT_VERBOSE. A
 * create starts with an empty buffer, and leaves it empty when it succeeds.
 *
 * Where it sits. vfft.c includes this file after create, execute and the reports of a plan,
 * all of which it calls.
 */
#ifndef VFFT_API_H
#define VFFT_API_H

/* The wisdom stores of the directories that creates have named. Each is loaded once and kept
 * for the life of the process. */
#define VFFT_API_MAX_STORES 64
static struct
{
    char path[512];
    vfft_wisdom *w;
} _vfft_api_stores[VFFT_API_MAX_STORES];
static int _vfft_api_nstores = 0;
/*! Returns the index of the open store of a directory; -1 when none is open. */
static int _vfft_api_store_index(const char *dir)
{
    int i;
    for (i = 0; i < _vfft_api_nstores; i++)
        if (!strcmp(_vfft_api_stores[i].path, dir))
            return i;
    return -1;
}
/*!
 * @brief Checks the name in wisdom_dir; the same check for both planners, so that a name is
 *        served or refused whichever planner the request goes to.
 *
 * A name is refused when it is empty, when it is longer than a store's path can hold, and
 * when it is not open yet while the table of stores is full. The estimate opens no store,
 * but a name that the measuring planner would refuse is refused for it too:
 * _vfft_api_translate calls this for a request of the estimate, and _vfft_store_for_dir
 * calls it before it adds a store to the table. The caller holds the create lock.
 *
 * @param dir  the name, not NULL
 * @return 0 when the name is served; 1 when it is refused, with the reason recorded
 */
static int _vfft_api_dir_refused(const char *dir)
{
    /* An empty path names no folder; most likely it is an unset variable read as "". It is
     * refused, and not taken for NULL: a winner must never land in a store that was not
     * named by the caller. */
    if (!dir[0])
    {
        _vfft_warn("vfft_create: wisdom_dir is an empty string: pass NULL for the library's own store, or a folder");
        return 1;
    }
    if (strlen(dir) >= sizeof _vfft_api_stores[0].path)
    {
        _vfft_warn("vfft_create: wisdom_dir is %zu characters; at most %zu are served",
                   strlen(dir), sizeof _vfft_api_stores[0].path - 1);
        return 1;
    }
    if (_vfft_api_store_index(dir) < 0 && _vfft_api_nstores == VFFT_API_MAX_STORES)
    {
        _vfft_warn("vfft_create: %d wisdom directories are already open in this process, the most it keeps "
                   "(name one of them, or pass NULL)",
                   VFFT_API_MAX_STORES);
        return 1;
    }
    return 0;
}
/*! Returns the store of a directory, loaded on first use; NULL, with the reason recorded,
 *  when the name is refused (_vfft_api_dir_refused) or the store cannot be loaded. The
 *  caller holds the create lock. */
static vfft_wisdom *_vfft_store_for_dir(const char *dir)
{
    const int i = _vfft_api_store_index(dir);
    vfft_wisdom *w;
    if (i >= 0)
        return _vfft_api_stores[i].w;
    if (_vfft_api_dir_refused(dir)) //! the check also bounds the table that is written below
        return NULL;
    w = _vfft_wisdom_load(dir);
    if (!w)
    {
        _vfft_warn("vfft_create: out of memory opening the wisdom store %s", dir);
        return NULL;
    }
    snprintf(_vfft_api_stores[_vfft_api_nstores].path, sizeof _vfft_api_stores[0].path, "%s", dir);
    _vfft_api_stores[_vfft_api_nstores].w = w;
    _vfft_api_nstores++;
    _vfft_store_loads_thread++;
    return w;
}

/*!
 * @brief Closes the kept store of a directory, so that the next create that names it loads
 *        its files again.
 *
 * A plan keeps nothing of a store once it is built, so this is safe while plans live.
 *
 * @param dir  the directory
 * @return 0; -1 when dir is NULL
 */
int vfft_wisdom_reread(const char *dir)
{
    int i;
    if (!dir)
        return -1;
    _vfft_create_lock();
    for (i = 0; i < _vfft_api_nstores; i++)
        if (!strcmp(_vfft_api_stores[i].path, dir))
        {
            _vfft_wisdom_free(_vfft_api_stores[i].w);
            _vfft_api_stores[i] = _vfft_api_stores[--_vfft_api_nstores];
            break;
        }
    _vfft_create_unlock();
    return 0;
}

// The estimate create. It stands after the table of stores, which it reads.
#include "il/estimate/c2c_estimate_il.h"

//! Defined below.
static void _vfft_api_sizes(const struct vfft_plan_s *h, size_t *in, size_t *out);

/*!
 * @brief Tells which planner plans a request: the estimate, or the measuring planner.
 *
 * The rule of the file header, read on the caller's configuration alone, before anything is
 * built; _vfft_api_translate and vfft_create both read it, so the checks, the store and the
 * planner of a create always agree. It never depends on whether a planner can serve the
 * request: a request that the estimate refuses is refused.
 *
 * @param p  the public configuration, accepted by the first checks of _vfft_api_translate
 * @return 1 when the estimate plans it; 0 when the measuring planner does
 */
static int _vfft_api_estimates(const vfft_config_t *p)
{
#ifdef VFFT_FLOAT
    (void)p; //! the float library plans by measuring only
    return 0;
#else
    if (p->flags & VFFT_FLAG_ESTIMATE)
        return 1;
    if (p->flags & (VFFT_FLAG_PATIENT | VFFT_FLAG_RECALIBRATE))
        return 0;
    if (_VFFT_IS_R2R_SERVED(p->transform)) //! it takes no layout, so the field is not read
        return 1;
    return (p->transform == VFFT_C2C || p->transform == VFFT_R2C || p->transform == VFFT_C2R) &&
           p->layout == VFFT_LAYOUT_INTERLEAVED;
#endif
}

/*!
 * @brief Translates the caller's configuration into the internal request, by the rules of
 *        the file header.
 *
 * @param p  the public configuration
 * @param c  the internal request to fill
 * @return 1; 0 when the configuration is refused, with the reason recorded
 */
/* The two structs of the interface keep their size from one release to the next. A program
 * compiled against an older vfft.h hands a newer library structs of the size it was compiled
 * with, so a new field takes one of the reserved words, and none is added behind them. */
_Static_assert(sizeof(void *) != 8 || (sizeof(vfft_config_t) == 128 && sizeof(vfft_info_t) == 128),
               "vfft_config_t and vfft_info_t are 128 bytes each: a new field takes a reserved word");
static int _vfft_api_translate(const vfft_config_t *p, vfft_cfg_t *c)
{
    const unsigned known = VFFT_FLAG_PATIENT | VFFT_FLAG_EXHAUSTIVE | VFFT_FLAG_RECALIBRATE |
                           VFFT_FLAG_DESTROY_INPUT | VFFT_FLAG_OWN_PITCH | VFFT_FLAG_VERBOSE |
                           VFFT_FLAG_ESTIMATE | VFFT_FLAG_PRESERVE_INPUT;
    int trig, rank, est;
    memset(c, 0, sizeof *c);
    if ((unsigned)p->transform > (unsigned)VFFT_DHT)
    {
        _vfft_warn("vfft_create: invalid transform %d (valid: VFFT_C2C .. VFFT_DHT)", (int)p->transform);
        return 0;
    }
    if (p->layout != VFFT_LAYOUT_INTERLEAVED && p->layout != VFFT_LAYOUT_SPLIT)
    {
        _vfft_warn("vfft_create: invalid layout %d (valid: VFFT_LAYOUT_INTERLEAVED, VFFT_LAYOUT_SPLIT)", (int)p->layout);
        return 0;
    }
    if (p->placement != VFFT_PLACEMENT_OUT && p->placement != VFFT_PLACEMENT_IN)
    {
        _vfft_warn("vfft_create: invalid placement %d (valid: VFFT_PLACEMENT_OUT, VFFT_PLACEMENT_IN)", (int)p->placement);
        return 0;
    }
    if (p->order != VFFT_ORDER_NATURAL && p->order != VFFT_ORDER_SCRAMBLED)
    {
        _vfft_warn("vfft_create: invalid order %d (valid: VFFT_ORDER_NATURAL, VFFT_ORDER_SCRAMBLED)", (int)p->order);
        return 0;
    }
    if (p->batch != VFFT_BATCH_DEFAULT && p->batch != VFFT_BATCH_CONTIGUOUS && p->batch != VFFT_BATCH_LANE_MAJOR)
    {
        _vfft_warn("vfft_create: invalid batch %d (valid: VFFT_BATCH_DEFAULT, VFFT_BATCH_CONTIGUOUS, "
                   "VFFT_BATCH_LANE_MAJOR)", (int)p->batch);
        return 0;
    }
    if (p->flags & ~known)
    {
        _vfft_warn("vfft_create: unknown flag bits 0x%x", p->flags & ~known);
        return 0;
    }
    /* The room for later versions. A word that is set is either a struct that was not zeroed,
     * or a field of a newer vfft.h, which this library does not have: refused, not ignored. */
    {
        size_t i, any = 0;
        for (i = 0; i < sizeof p->reserved / sizeof p->reserved[0]; i++)
            any |= p->reserved[i];
        if (any)
        {
            _vfft_warn("vfft_create: a reserved word of the configuration is not zero: zero the struct before setting "
                       "its fields; a field of a newer vfft.h is not served by this library");
            return 0;
        }
    }
    if (p->flags & VFFT_FLAG_EXHAUSTIVE)
    {
        _vfft_warn("vfft_create: VFFT_FLAG_EXHAUSTIVE is not served (drop the flag; VFFT_FLAG_PATIENT plans by measuring, "
                   "VFFT_FLAG_ESTIMATE by formulas)");
        return 0;
    }
    if ((p->flags & VFFT_FLAG_DESTROY_INPUT) && (p->flags & VFFT_FLAG_PRESERVE_INPUT))
    {
        _vfft_warn("vfft_create: VFFT_FLAG_DESTROY_INPUT and VFFT_FLAG_PRESERVE_INPUT together: the input is either kept or not (drop one)");
        return 0;
    }
    if (p->rank < 0 || p->rank > 7)
    {
        _vfft_warn("vfft_create: rank %d out of range (0 or 1 is 1D; 2 to 7)", p->rank);
        return 0;
    }
    if (p->nthreads < 0)
    {
        _vfft_warn("vfft_create: nthreads %d is negative (0 or 1 is one thread)", p->nthreads);
        return 0;
    }
#ifdef VFFT_FLOAT
    /* The float library (include/vfftf.h) serves interleaved complex transforms of rank 1 to 7 in
     * natural order, one or a batch, planned by measuring. An extent is a power of two up to 2^24;
     * a 1D length may have the odd prime factors up to 19 too (vfft_fcp_band). Everything else is
     * refused here. An extent of 1 is allowed beside others: it is dropped below, as in the double
     * library, so a shape with one other extent is a 1D transform. */
    {
        const char *why = NULL;
        int at = 0, a, axes = 0; //!< the extent that the message names; the extents other than 1
        for (a = 0; a < (p->rank < 1 ? 1 : p->rank); a++) axes += p->n[a] != 1;
        if (p->transform != VFFT_C2C)
            why = "VFFT_C2C only";
        else if (p->layout != VFFT_LAYOUT_INTERLEAVED)
            why = "VFFT_LAYOUT_INTERLEAVED only";
        else if (p->order != VFFT_ORDER_NATURAL)
            why = "VFFT_ORDER_NATURAL only";
        else if (p->flags & (VFFT_FLAG_ESTIMATE | VFFT_FLAG_OWN_PITCH))
            why = "planned by measuring only (VFFT_FLAG_ESTIMATE and VFFT_FLAG_OWN_PITCH are not served at FP32)";
        else
            for (a = 0; a < (p->rank < 1 ? 1 : p->rank) && !why; a++)
            {
                const int na = p->n[a];
                at = a;
                if (na < (p->rank <= 1 ? 2 : 1))
                    why = "extents of 1 or more (n[0] of 2 or more at rank 1)";
                else if (na > VFFT_K1FS_MAX_N)
                    why = "extents up to 16777216";
                else if ((na & (na - 1)) != 0 && axes > 1)
                    why = "extents that are powers of two only, at rank 2 to 7";
                else if ((na & (na - 1)) != 0 && !vfft_fcp_band(na))
                    why = "1D lengths without a prime factor above 19 only";
                else if ((na & (na - 1)) != 0 && p->howmany > 1 && p->batch == VFFT_BATCH_LANE_MAJOR)
                    why = "lane-major batches of powers of two only";
            }
        if (why)
        {
            _vfft_warn("vfftf_create: n[%d] = %d: the FP32 library serves %s", at, p->n[at], why);
            return 0;
        }
    }
#endif
    //! The flags that name both planners.
    if ((p->flags & VFFT_FLAG_ESTIMATE) && (p->flags & VFFT_FLAG_RECALIBRATE))
    {
        _vfft_warn("vfft_create: VFFT_FLAG_ESTIMATE with VFFT_FLAG_RECALIBRATE: estimate measures nothing and "
                   "recalibrate measures the cell (drop one of the two)");
        return 0;
    }
    if ((p->flags & VFFT_FLAG_ESTIMATE) && (p->flags & VFFT_FLAG_PATIENT))
    {
        _vfft_warn("vfft_create: VFFT_FLAG_ESTIMATE with VFFT_FLAG_PATIENT: two ways of planning (drop one of the two)");
        return 0;
    }
    /* What the estimate plans: C2C, R2C and C2R at ranks 1 to 7 and the eight real-to-real
     * transforms, interleaved. Any other request that goes to the estimate is refused here;
     * it is never planned by measuring in its place. The transform and layout tests below
     * fire only where the flag is named: a request without it goes to the estimate only when
     * it is one of those. The layout field of a real-to-real transform is not read, and its
     * create refuses a rank above 1. The order is checked where the estimate plans
     * (_vfft_create_estimate), by the rule that the measuring create reads too. */
    est = _vfft_api_estimates(p);
    if (est)
    {
        if (p->transform != VFFT_C2C && p->transform != VFFT_R2C && p->transform != VFFT_C2R &&
            !_VFFT_IS_R2R_SERVED(p->transform))
        {
            _vfft_warn(EST_WARN_PREFIX "it plans VFFT_C2C, VFFT_R2C, VFFT_C2R, VFFT_DCT1 to VFFT_DCT4 and VFFT_DST1 "
                       "to VFFT_DST4 only, not VFFT_%s", _vfft_tname(p->transform));
            return 0;
        }
        if (p->layout != VFFT_LAYOUT_INTERLEAVED && !_VFFT_IS_R2R_SERVED(p->transform))
        {
            _vfft_warn(EST_WARN_PREFIX "it plans the INTERLEAVED layout only, not SPLIT (without VFFT_FLAG_ESTIMATE "
                       "a SPLIT request goes to the measuring planner)");
            return 0;
        }
    }
    trig = _VFFT_IS_TRIG(p->transform);
    rank = p->rank < 1 ? 1 : p->rank;
    c->transform = p->transform;
    c->dims = rank;
    memcpy(c->n, p->n, sizeof c->n);
    c->howmany = p->howmany ? p->howmany : 1;
    //! The real-to-real transforms run on the interleaved real FFT.
    if (_VFFT_IS_R2R_SERVED(p->transform))
        c->layout = VFI_LAYOUT_IL;
    else
        c->layout = (trig || p->layout == VFFT_LAYOUT_SPLIT) ? VFI_LAYOUT_SPLIT : VFI_LAYOUT_IL;
    c->placement = p->placement == VFFT_PLACEMENT_IN ? VFFT_INPLACE : VFFT_OUTOFPLACE;
    if (trig)
        c->order = VFI_ORDER_DEFAULT; //! no order to choose: the bins are natural
    else if (p->order == VFFT_ORDER_SCRAMBLED)
        c->order = VFI_ORDER_SCRAMBLED;
    //! A split transform of rank 2 and above: its own order is scrambled, so natural is named.
    else if (c->layout == VFI_LAYOUT_SPLIT && rank >= 2 && p->transform == VFFT_C2C)
        c->order = VFI_ORDER_NATURAL;
    else
        c->order = VFI_ORDER_DEFAULT; //! natural is the layout's own order
    c->batch_geom = trig ? VFFT_BATCH_DEFAULT : (int)p->batch;
    c->nthreads = p->nthreads > 1 ? p->nthreads : 1;
    c->rigor = VFFT_PATIENT;          //! how the measuring planner races; the estimate's replay races nothing
    c->recalibrate = (p->flags & VFFT_FLAG_RECALIBRATE) != 0;
    /* Out of place, a C2R plan may overwrite its input unless the caller keeps it. Every
     * other plan keeps its input unless the caller lets it go. In place, the input and the
     * output are one buffer. */
    c->destroy_input = (p->flags & VFFT_FLAG_DESTROY_INPUT) != 0 ||
                       (p->transform == VFFT_C2R && !(p->flags & VFFT_FLAG_PRESERVE_INPUT));
    c->owned_buffers = (p->flags & VFFT_FLAG_OWN_PITCH) != 0;
    /* Extents of 1. An axis of one point transforms nothing, and the data of a shape with such
     * an axis lies exactly as the data of the shape without it: N1 x 1 x N3 is N1 x N3 in
     * memory, for one transform and for either geometry of a batch. So the plan is that of the
     * shape without those axes, at its lower rank. Only for interleaved data in natural order:
     * a scrambled order belongs to the shape that the caller named, and the split layout and a
     * pitch of the plan's own choice are not served this way.
     *
     * Two requests stay refused. A real transform whose last extent is 1: the half spectrum is
     * cut along the last axis, and with one point there the other axes carry a complex
     * transform of real data, which no real plan here runs. And a shape of one point in all,
     * where there is nothing to transform. */
    if (rank >= 2 && c->layout == VFI_LAYOUT_IL && c->order == VFI_ORDER_DEFAULT && !c->owned_buffers &&
        (p->transform == VFFT_C2C || p->transform == VFFT_R2C || p->transform == VFFT_C2R))
    {
        int m[7], k = 0, i;
        for (i = 0; i < rank; i++)
            if (c->n[i] != 1)
                m[k++] = c->n[i];
        if (k < rank)
        {
            if (k == 0)
            {
                _vfft_warn("vfft_create: every extent is 1: a transform of one point has nothing to compute (its output "
                           "is its input)");
                return 0;
            }
            if (p->transform != VFFT_C2C && c->n[rank - 1] == 1)
            {
                _vfft_warn("vfft_create: VFFT_%s with a last extent of 1 is not served: the last axis is the real one, "
                           "and with one point there the other axes are a complex transform of real data (ask for "
                           "VFFT_C2C on the other extents, with zero imaginary parts)", _vfft_tname(p->transform));
                return 0;
            }
            memset(c->n, 0, sizeof c->n);
            memcpy(c->n, m, sizeof(int) * (size_t)k);
            c->dims = k;
        }
    }
    /* The name in wisdom_dir is checked for both planners. The estimate reads no store, so
     * none is opened for it and only the name is checked; the opener of the measuring
     * planner's store checks the name itself. */
    if (p->wisdom_dir && est && _vfft_api_dir_refused(p->wisdom_dir))
        return 0;
    if (p->wisdom_dir && !est)
    {
        c->wisdom = _vfft_store_for_dir(p->wisdom_dir);
        if (!c->wisdom)
            return 0;
    }
    return 1;
}

/*!
 * @brief The executor entry of a plan that may hand out work to the pool.
 *
 * It arms a pin for the calling thread around the executor of the plan, which is kept in
 * k1_go_mt. The first hand-out of the call places the thread on the core that the pool left
 * for it, and the affinity of the thread is restored when the call returns
 * (common/support/threads.h). A call that never forks is not moved.
 *
 * @param h     the plan
 * @param dir   the direction
 * @param zin   the input
 * @param zout  the output
 * @return what the executor returns
 */
static int _vfft_k1_go_mt(struct vfft_plan_s *h, vfft_dir_t dir, const vfft_real *zin, vfft_real *zout)
{
    thread_pool_pin_t *pin = thread_pool_caller_arm();
    const int r = h->k1_go_mt[dir](h, dir, zin, zout);
    if (pin)
        thread_pool_caller_release(pin);
    return r;
}

//! The create itself; defined after vfft_create.
static vfft_plan _vfft_create_checked(const vfft_config_t *config);
/*!
 * @brief Creates a plan. The CPU check comes first.
 *
 * This function is compiled for the baseline x86-64 instruction set
 * (common/support/cpu_check.h), and it refuses on a CPU that lacks an instruction set that
 * the library was built for, before any such instruction runs. The create itself is
 * _vfft_create_checked.
 *
 * @param config  the caller's configuration
 * @return the plan; NULL when the request is refused, and vfft_error() then says why
 */
VFFT_BASELINE_FN vfft_plan vfft_create(const vfft_config_t *config)
{
    const char *why;
    if (vfft__cpu_lacks(&why))
    {
        vfft__errmsg(_vfft_err_buf, VFFT_ERR_CAP, "vfft_create: ", why);
        return NULL;
    }
    return _vfft_create_checked(config);
}
/*! The create itself. It translates the configuration, plans by measuring or by the estimate,
 *  puts _vfft_k1_go_mt before the executors of a plan that may hand out work, and notes the
 *  sizes of the buffers, which the overlap test of vfft_execute reads. A create starts with
 *  an empty reason buffer, and leaves it empty when it succeeds. */
__attribute__((noinline)) static vfft_plan _vfft_create_checked(const vfft_config_t *config)
{
    vfft_cfg_t c;
    vfft_plan h = NULL;
    const int v0 = _vfft_verbose_tls;
    _vfft_err_buf[0] = '\0';
    if (!config)
    {
        _vfft_warn("vfft_create: NULL config");
        return NULL;
    }
    _vfft_verbose_tls = (config->flags & VFFT_FLAG_VERBOSE) != 0;
    //! It also guards the table of stores; the create takes it again, which the lock allows.
    _vfft_create_lock();
    if (_vfft_api_translate(config, &c))
    {
        h = _vfft_api_estimates(config) ? _vfft_create_estimate(&c) : _vfft_create_cfg(&c);
        //! The executor of a plan that may hand out work is entered through _vfft_k1_go_mt.
        if (h && h->nthreads > 1 && !_k1_exec_never_forks(h))
            for (int d = VFFT_FORWARD; d <= VFFT_BACKWARD; d++)
                if (h->k1_go[d])
                {
                    h->k1_go_mt[d] = h->k1_go[d];
                    h->k1_go[d] = _vfft_k1_go_mt;
                }
    }
    _vfft_create_unlock();
    if (h)
    {
        size_t a, b;
        //! The rank that the caller named, where extents of 1 were dropped from it.
        if (c.dims < (config->rank < 1 ? 1 : config->rank))
            h->api_rank = config->rank;
        //! The sizes that the overlap check reads; 0 when unknown, which checks nothing.
        _vfft_api_sizes(h, &a, &b);
        h->span_in = a * sizeof(vfft_real);
        h->span_out = b * sizeof(vfft_real);
        _vfft_err_buf[0] = '\0';
    }
    _vfft_verbose_tls = v0;
    return h;
}
//! Returns 1 when the two buffers of an out-of-place call share no byte.
static inline int _vfft_api_disjoint(const struct vfft_plan_s *h, const vfft_real *in, const vfft_real *out)
{
    const uintptr_t a = (uintptr_t)in, b = (uintptr_t)out;
    return a < b ? b - a >= h->span_in : a - b >= h->span_out;
}

/*!
 * @brief The slow path of vfft_execute: every call that its fast path does not finish.
 *
 * vfft_execute serves interleaved and real-to-real plans, and vfft_execute_split serves split
 * plans. Both return 0 when the plan ran and -1 when the call was refused; vfft_error() says
 * why. A refusal further down is known by the reason that it recorded (_vfft_warned_since,
 * common/support/diag.h).
 *
 * @param h    the plan
 * @param dir  the direction
 * @param in   the input buffer
 * @param out  the output buffer
 * @return 0 when the plan ran; -1 when the call was refused
 */
static __attribute__((noinline)) int _vfft_api_execute_slow(vfft_plan h, vfft_dir_t dir, vfft_real *in, vfft_real *out)
{
    const unsigned long long said = _vfft_warn_now();
    thread_pool_pin_t *pin;
    if (h && h->layout == VFI_LAYOUT_SPLIT && !_VFFT_IS_TRIG(h->transform))
    {
        _vfft_warn("vfft_execute: a SPLIT plan runs through vfft_execute_split(); nothing executed");
        return -1;
    }
    /* Buffers that overlap in part. An out-of-place plan takes two buffers that share no
     * element, or one buffer: the kernels read the input while they write the output, so an
     * overlap would corrupt it. */
    if (h && h->placement != VFFT_INPLACE && in && out && out != in && !_vfft_api_disjoint(h, in, out))
    {
        //! The name of the element in the message.
        const char *u = sizeof(vfft_real) == sizeof(float) ? "floats" : "doubles";
        _vfft_warn("vfft_execute: the output buffer overlaps the input (it starts %td %s after it; this plan "
                   "reads %zu and writes %zu %s): an out-of-place plan takes two buffers that share no element, "
                   "or one buffer (out == in) -- nothing executed",
                   (ptrdiff_t)(out - in), u, h->span_in / sizeof(vfft_real), h->span_out / sizeof(vfft_real), u);
        return -1;
    }
    /* An out-of-place C2C plan called with one buffer, whose kernels are declared restrict:
     * the call runs on the plan's in-place kernels (k1_alias, il/il_execute.h). */
    if (h && h->k1_alias && in && out == in && (unsigned)dir <= (unsigned)VFFT_BACKWARD)
    {
        return h->k1_alias(h, dir, in, out) ? -1 : 0;
    }
    /* An in-place plan called with two buffers is refused: the placement is part of what
     * create committed the plan to. Only this public entry refuses it; a plan runs its own
     * in-place child plan with two buffers through _vfft_exec6. */
    if (h && h->placement == VFFT_INPLACE && (h->transform == VFFT_C2C || h->dst || h->type1 || h->type4) && in && out && out != in &&
        (unsigned)dir <= (unsigned)VFFT_BACKWARD)
    {
        _vfft_warn("vfft_execute: this %s plan is IN-PLACE and must be called with out == in; got "
                   "distinct pointers; for separate buffers create the plan with "
                   "placement=VFFT_PLACEMENT_OUT -- nothing executed", _vfft_tname(h->transform));
        return -1;
    }
    //! A threaded plan: arm a pin for the calling thread. The call's first fork-join applies it.
    pin = (h && h->nthreads > 1) ? thread_pool_caller_arm() : NULL;
    _vfft_exec6(h, dir, in, NULL, out, NULL);
    if (pin)
        thread_pool_caller_release(pin);
    return _vfft_warned_since(said) ? -1 : 0;
}
/*!
 * @brief Executes an interleaved or a real-to-real plan: the fast path.
 *
 * A plan with an executor that always completes the call (k1_go) is entered after four
 * compares, by a jump: this function keeps no stack frame, and the return value of the
 * executor is that of the call. Every other call goes to _vfft_api_execute_slow. A plan that
 * may hand out work to the pool is entered through _vfft_k1_go_mt.
 *
 * @param h    the plan
 * @param dir  VFFT_FORWARD or VFFT_BACKWARD
 * @param in   the input buffer
 * @param out  the output buffer; equal to `in` for an in-place plan
 * @return 0 when the plan ran; -1 when the call was refused, and vfft_error() says why
 */
int vfft_execute(vfft_plan h, vfft_dir_t dir, void *in, void *out)
{
    vfft_real *s = (vfft_real *)in, *d = (vfft_real *)out;
    //! Buffers that overlap in part: the slow path refuses them.
    if (h && (unsigned)dir <= (unsigned)VFFT_BACKWARD && s && d &&
        (h->placement == VFFT_INPLACE ? d == s
                                      : d != s ? _vfft_api_disjoint(h, s, d)
                                               : (h->transform == VFFT_C2C && !h->k1_alias)) &&
        h->k1_go[dir])
        return h->k1_go[dir](h, dir, s, d);
    return _vfft_api_execute_slow(h, dir, s, d);
}
#ifndef VFFT_FLOAT // the float library has no split layout
/*!
 * @brief Executes a split plan.
 *
 * @param h       the plan
 * @param dir     VFFT_FORWARD or VFFT_BACKWARD
 * @param in_re   the real plane of the input
 * @param in_im   the imaginary plane of the input
 * @param out_re  the real plane of the output
 * @param out_im  the imaginary plane of the output
 * @return 0 when the plan ran; -1 when the call was refused, and vfft_error() says why
 */
int vfft_execute_split(vfft_plan h, vfft_dir_t dir,
                       const double *in_re, const double *in_im,
                       double *out_re, double *out_im)
{
    const unsigned long long said = _vfft_warn_now();
    if (h && (h->layout != VFI_LAYOUT_SPLIT || _VFFT_IS_TRIG(h->transform)))
    {
        _vfft_warn("vfft_execute_split: %s plan runs through vfft_execute(); nothing executed",
                   _VFFT_IS_TRIG(h->transform) ? "a real-to-real" : "an INTERLEAVED");
        return -1;
    }
    {
        thread_pool_pin_t *pin = (h && h->nthreads > 1) ? thread_pool_caller_arm() : NULL;
        _vfft_exec6(h, dir, (double *)in_re, (double *)in_im, out_re, out_im);
        if (pin)
            thread_pool_caller_release(pin);
    }
    return _vfft_warned_since(said) ? -1 : 0;
}
#endif

//! Returns a * b; 0, with *ovf set, when the product does not fit size_t.
static size_t _vfft_api_mul(size_t a, size_t b, int *ovf)
{
    if (a && b > (size_t)-1 / a)
    {
        *ovf = 1;
        return 0;
    }
    return a * b;
}
/*! Gives the number of elements that an execute reads (*in) and writes (*out); for a split
 *  plan, in each of its arrays. Both are 0 when a product does not fit size_t; create has
 *  refused such a request already. */
static void _vfft_api_sizes(const struct vfft_plan_s *h, size_t *in, size_t *out)
{
    const int real = (h->transform == VFFT_R2C || h->transform == VFFT_C2R);
    const int trig = _VFFT_IS_TRIG(h->transform);
    const int il = (h->layout == VFI_LAYOUT_IL);
    const size_t K = h->K > 0 ? h->K : 1;
    const size_t Kp = K; //! the batch count of a split plan
    size_t lead = (size_t)h->N, last = (size_t)h->N, pts, half, a, b;
    int ovf = 0;
    /* The last extent, and the product of the extents before it. Above rank 3, the first
     * extent that is zero ends the list. */
    if (h->N4 > 0)
    {
        const int ext[7] = { h->N, h->N2, h->N3, h->N4, h->N5, h->N6, h->N7 };
        int r = 4, i;
        while (r < 7 && ext[r] > 0)
            r++;
        lead = 1;
        for (i = 0; i < r - 1; i++)
            lead = _vfft_api_mul(lead, (size_t)ext[i], &ovf);
        last = (size_t)ext[r - 1];
    }
    else if (h->N3 > 0) { lead = _vfft_api_mul((size_t)h->N, (size_t)h->N2, &ovf); last = (size_t)h->N3; }
    else if (h->N2 > 0) { lead = (size_t)h->N; last = (size_t)h->N2; }
    else                { lead = 1; last = (size_t)h->N; }
    pts = _vfft_api_mul(lead, last, &ovf);
    half = _vfft_api_mul(lead, last / 2 + 1, &ovf);
    *in = *out = 0;
    if (trig)
    {
        //! A real-to-real transform: N reals in and N reals out.
        a = b = _vfft_api_mul(pts, Kp, &ovf);
    }
    else if (!real)
    {
        //! A complex transform: two doubles a point interleaved, one in each array split.
        a = b = _vfft_api_mul(pts, il ? _vfft_api_mul(K, 2, &ovf) : Kp, &ovf);
    }
    else
    {
        /* A real transform: the real points on one side, the half spectrum on the other. In
         * place, the rows have the plan's pitch. */
        size_t hrow = last / 2 + 1;
        if (il && h->N2 > 0 && h->N3 == 0 && h->il2d_ipP)
            hrow = h->il2d_ipP;
        if (il && h->N3 > 0 && h->ilndr)
            hrow = (size_t)h->ilndr->hp3;
        half = _vfft_api_mul(lead, hrow, &ovf);
        a = _vfft_api_mul(pts, il ? K : Kp, &ovf);
        b = _vfft_api_mul(half, il ? _vfft_api_mul(K, 2, &ovf) : Kp, &ovf);
        if (h->transform == VFFT_C2R)
        {
            const size_t t = a;
            a = b;
            b = t;
        }
    }
    if (h->placement == VFFT_INPLACE && il && real)
        a = b = a > b ? a : b; //! one buffer holds both: the larger of the two
    if (ovf)
        return;                //! a size that does not fit: 0 and 0, never a wrapped number
    *in = a;
    *out = b;
}
/*! Returns the stride that vfft_info reports: the lane stride of a batch (in complex elements
 *  for interleaved data, in doubles for a split array), or the row pitch in doubles of an
 *  in-place real plan of rank 2 to 7. */
static size_t _vfft_api_stride(const struct vfft_plan_s *h)
{
    const int real = (h->transform == VFFT_R2C || h->transform == VFFT_C2R);
    if (h->own_pitch)
        return h->own_pitch;        //! the pitch that the plan chose (VFFT_FLAG_OWN_PITCH)
    /* A real plan in place of one axis whose caller named a rank of 2 or more (the other
     * extents were 1): the padded row of that axis, as a plan of the rank that was named
     * reports it. */
    if (real && h->layout == VFI_LAYOUT_IL && h->placement == VFFT_INPLACE && h->api_rank >= 2 && h->N2 == 0 && !h->lm)
        return 2 * ((size_t)h->N / 2 + 1);
    //! Rank 4 to 7 in place, one transform or contiguous transforms: the padded row of the last extent.
    if (real && h->layout == VFI_LAYOUT_IL && h->placement == VFFT_INPLACE && h->N4 > 0 && (!h->lm || h->K <= 1))
    {
        const int e[4] = { h->N4, h->N5, h->N6, h->N7 };
        int r = 1;
        while (r < 4 && e[r] > 0)
            r++;
        return 2 * ((size_t)e[r - 1] / 2 + 1);
    }
    if (h->lm)
        return h->K > 0 ? h->K : 1; //! a lane-major batch at any rank: the lane stride
    if (real && h->layout == VFI_LAYOUT_IL && h->placement == VFFT_INPLACE && h->N2 > 0)
    {
        if (h->N3 > 0)
            return 2 * (h->ilndr ? (size_t)h->ilndr->hp3 : (size_t)(h->N3 / 2 + 1));
        return 2 * (h->il2d_ipP ? (size_t)h->il2d_ipP : (size_t)(h->N2 / 2 + 1));
    }
    return h->K > 0 ? h->K : 1;
}
static int _vfft_info_checked(vfft_plan p, vfft_info_t *out);
/*!
 * @brief Reports the buffer sizes, the stride, the thread count and the engine of a plan.
 *
 * The CPU check comes first, as in vfft_create. With p NULL it reports what does not depend
 * on a plan: the version, the alignment and the number of cores that the process may use.
 *
 * @param p    the plan, or NULL
 * @param out  the report to fill
 * @return 0; -1 when out is NULL, or the CPU check refuses
 */
VFFT_BASELINE_FN int vfft_info(vfft_plan p, vfft_info_t *out)
{
    const char *why;
    if (vfft__cpu_lacks(&why))
    {
        vfft__errmsg(_vfft_err_buf, VFFT_ERR_CAP, "vfft_info: ", why);
        return -1;
    }
    return _vfft_info_checked(p, out);
}
//! The report itself, behind the CPU check of vfft_info.
__attribute__((noinline)) static int _vfft_info_checked(vfft_plan p, vfft_info_t *out)
{
    const struct vfft_plan_s *h = (const struct vfft_plan_s *)p;
    if (!out)
        return -1;
    memset(out, 0, sizeof *out);
    out->version = VFFT_VERSION_STRING;
    out->alignment = (size_t)VFFT_ALIGNMENT;
    out->cores = _vfs_cores(); //! the performance cores that the process may use
    out->route = "-";
    if (!h)
        return 0;
    out->route = _vfft_plan_route(p);
    out->nthreads = h->nthreads > 1 ? h->nthreads : 1;
    out->stride = _vfft_api_stride(h);
    _vfft_api_sizes(h, &out->in_doubles, &out->out_doubles);
    return 0;
}
#ifndef VFFT_FLOAT // one vfft_error serves both precisions: the double library defines it
/*! Returns the reason of the last refusal on this thread; "" when there is none. It is
 *  compiled for the baseline instruction set, so that it can report a refusal of the CPU
 *  check on any CPU. */
VFFT_BASELINE_FN const char *vfft_error(void)
{
    return _vfft_err_buf;
}
//! The float library records its refusals here too (common/support/diag.h).
char *_vfft_err_shared(void) { return _vfft_err_buf; }
#endif

#endif // VFFT_API_H
