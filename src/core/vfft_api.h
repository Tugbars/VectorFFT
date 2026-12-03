/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* vfft_api.h -- THE PUBLIC API, version 2 (include/vfft.h; docs/roadmap/api_v2_design.md, 2026-10-15).
 *
 * The eight functions over the library's own create, execute and plan facts. The public
 * configuration is translated here, once, into the request the engines read (vfft_cfg_t,
 * common/plan/vfft_cfg.h); nothing below this file sees a vfft_config_t. vfft_destroy,
 * vfft_malloc and vfft_free are defined where they always were (vfft_execute.h,
 * vfft_memory.h); this file adds the rest.
 *
 * THE TRANSLATION, the owner's rulings of 2026-10-15:
 *   - the zeroed public config is INTERLEAVED, OUT OF PLACE, NATURAL, one thread;
 *   - NATURAL is the default order at every rank and layout: the request is the library's
 *     DEFAULT wherever DEFAULT is natural, and an explicit NATURAL where the layout's own order
 *     is the scrambled comb (SPLIT C2C at rank 2 and above; at rank 3 and 4 SPLIT serves the
 *     scrambled comb only, so such a request is refused and says to ask SCRAMBLED);
 *   - real-to-real transforms take no layout, order or batch geometry: DST-II and DST-III are the
 *     interleaved library's (il/real/dst.h); the others SPLIT internally, DEFAULT, and refused there;
 *   - the batch values are the library's own (DEFAULT: contiguous for INTERLEAVED C2C, lane-major
 *     for real and for SPLIT);
 *   - nthreads 0 or 1 is one thread (no process-wide setting);
 *   - a create without VFFT_FLAG_ESTIMATE plans PATIENT (ruled 2026-10-17): VFFT_FLAG_PATIENT names that default and
 *     VFFT_FLAG_EXHAUSTIVE is refused;
 *   - VFFT_FLAG_ESTIMATE plans an INTERLEAVED C2C transform by formulas, measuring nothing
 *     (il/estimate/c2c_estimate_il.h): 1D in any order on any thread count, rank 2 and 3 in natural
 *     order on any thread count (il/estimate/c2c_estimate_nd_il.h), and a contiguous batch of them on
 *     any thread count (the one-transform plan per transform; on T threads either way, est_batch_whole);
 *     and one R2C or C2R transform at rank 1 to 3 on any thread count (il/estimate/real_estimate_il.h,
 *     real_estimate_nd_il.h), and a batch of them on any thread count, lane-major (real_estimate_lm_il.h:
 *     the real DEFAULT at rank 1, named at rank 2 and 3) or contiguous (the DEFAULT at rank 2 and 3);
 *     every other request under it is
 *     refused, as is the flag beside VFFT_FLAG_PATIENT or VFFT_FLAG_RECALIBRATE or while an
 *     environment variable that steers a plan is set (est_env_names), and wisdom_dir is not opened;
 *   - the other flags become recalibrate, destroy_input and owned_buffers; destroy_input is a C2R
 *     request's by default (owner 2026-12-02, as FFTW's c2r: VFFT_FLAG_PRESERVE_INPUT keeps the
 *     input) and any other request's under VFFT_FLAG_DESTROY_INPUT, the two flags together refused;
 *   - wisdom_dir becomes the store for that directory, loaded once per process and kept
 *     (a create saves its winners into it before returning).
 *
 * THE REFUSAL RECORD: _vfft_warn (common/support/diag.h) writes every message into a per-thread
 * buffer and prints it only under VFFT_FLAG_VERBOSE (this create) or VFFT_VERBOSE (the process);
 * vfft_error() returns the buffer. A create starts it empty and leaves it empty when it succeeds.
 *
 * Included at the end of vfft.c: after the front door, the execute door and the plan facts. */
#ifndef VFFT_API_H
#define VFFT_API_H

/* ── the wisdom store of a directory: loaded once per process, kept for its life ── */
#define VFFT_API_MAX_STORES 64
static struct
{
    char path[512];
    vfft_wisdom *w;
} _vfft_api_stores[VFFT_API_MAX_STORES];
static int _vfft_api_nstores = 0;
/* under the create lock */
static vfft_wisdom *_vfft_store_for_dir(const char *dir)
{
    int i;
    vfft_wisdom *w;
    for (i = 0; i < _vfft_api_nstores; i++)
        if (!strcmp(_vfft_api_stores[i].path, dir))
            return _vfft_api_stores[i].w;
    if (strlen(dir) >= sizeof _vfft_api_stores[0].path)
    {
        _vfft_warn("vfft_create: wisdom_dir is %zu characters; at most %zu are served",
                   strlen(dir), sizeof _vfft_api_stores[0].path - 1);
        return NULL;
    }
    if (_vfft_api_nstores == VFFT_API_MAX_STORES)
    {
        _vfft_warn("vfft_create: %d wisdom directories are already open in this process; "
                   "a plan uses one of them or the library's own store",
                   VFFT_API_MAX_STORES);
        return NULL;
    }
    w = _vfft_wisdom_load(dir);
    if (!w)
    {
        _vfft_warn("vfft_create: out of memory opening the wisdom store %s", dir);
        return NULL;
    }
    snprintf(_vfft_api_stores[_vfft_api_nstores].path, sizeof _vfft_api_stores[0].path, "%s", dir);
    _vfft_api_stores[_vfft_api_nstores].w = w;
    _vfft_api_nstores++;
    return w;
}

/* the diagnostics header's re-read: the kept store of `dir` closed, so the next create
 * naming `dir` loads the files (a plan never holds the caller's store: each keeps its own
 * copies, so closing it under live plans is safe) */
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

/* the ESTIMATE create (VFFT_FLAG_ESTIMATE): after the table above, which its detectors read */
#include "il/estimate/c2c_estimate_il.h"

static void _vfft_api_sizes(const struct vfft_plan_s *h, size_t *in, size_t *out);   /* the plan's facts, below */

/* ── the public configuration into the request ── */
static int _vfft_api_translate(const vfft_config_t *p, vfft_cfg_t *c)
{
    const unsigned known = VFFT_FLAG_PATIENT | VFFT_FLAG_EXHAUSTIVE | VFFT_FLAG_RECALIBRATE |
                           VFFT_FLAG_DESTROY_INPUT | VFFT_FLAG_OWN_PITCH | VFFT_FLAG_VERBOSE |
                           VFFT_FLAG_ESTIMATE | VFFT_FLAG_PRESERVE_INPUT;
    int trig, rank;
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
    if (p->flags & VFFT_FLAG_EXHAUSTIVE)
    {
        _vfft_warn("vfft_create: VFFT_FLAG_EXHAUSTIVE is not served (a create plans PATIENT, or by formulas with VFFT_FLAG_ESTIMATE; drop the flag)");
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
    {   /* THE FP32 SCOPE (include/vfftf.h): 1D C2C, INTERLEAVED, natural order, a power-of-two N up to
         * 2^24, one transform or a batch (contiguous or lane-major), any nthreads, planned by measuring.
         * Everything else is refused here, before any engine sees it. */
        const int n0 = p->n[0];
        const char *why = NULL;
        if (p->transform != VFFT_C2C)
            why = "VFFT_C2C only";
        else if (p->rank > 1)
            why = "rank 1 only";
        else if (p->layout != VFFT_LAYOUT_INTERLEAVED)
            why = "VFFT_LAYOUT_INTERLEAVED only";
        else if (p->order != VFFT_ORDER_NATURAL)
            why = "VFFT_ORDER_NATURAL only";
        else if (p->flags & (VFFT_FLAG_ESTIMATE | VFFT_FLAG_OWN_PITCH))
            why = "planned by measuring only (VFFT_FLAG_ESTIMATE and VFFT_FLAG_OWN_PITCH are not served at FP32)";
        else if (n0 < 2 || (n0 & (n0 - 1)) != 0)
            why = "a power-of-two n[0] of 2 or more only";
        else if (n0 > VFFT_K1FS_MAX_N)
            why = "n[0] up to 16777216";
        if (why)
        {
            _vfft_warn("vfftf_create: n[0] = %d: the FP32 library serves %s", n0, why);
            return 0;
        }
    }
#endif
    if (p->flags & VFFT_FLAG_ESTIMATE)
    {   /* an INTERLEAVED C2C transform: 1D in any order on any thread count, rank 2 and 3 in natural
         * order on any thread count (il/estimate/c2c_estimate_il.h, c2c_estimate_nd_il.h), and a contiguous
         * or a lane-major batch of them (c2c_estimate_lm_il.h); one R2C or C2R transform at rank 1 to 3 on
         * any thread count (il/estimate/real_estimate_il.h, real_estimate_nd_il.h), and a lane-major or a
         * contiguous batch of them (real_estimate_lm_il.h; real_estimate_il.h, real_estimate_nd_il.h); any other
         * request under the flag is refused here, never planned by measuring instead */
        if (p->flags & VFFT_FLAG_RECALIBRATE)
        {
            _vfft_warn("vfft_create: VFFT_FLAG_ESTIMATE with VFFT_FLAG_RECALIBRATE: estimate measures nothing and "
                       "recalibrate measures the cell (drop one of the two)");
            return 0;
        }
        if (p->flags & VFFT_FLAG_PATIENT)
        {
            _vfft_warn("vfft_create: VFFT_FLAG_ESTIMATE with VFFT_FLAG_PATIENT: two ways of planning (drop one of the two)");
            return 0;
        }
        if (p->transform != VFFT_C2C && p->transform != VFFT_R2C && p->transform != VFFT_C2R &&
            !_VFFT_IS_R2R_SERVED(p->transform))
        {
            _vfft_warn("vfft_create: VFFT_FLAG_ESTIMATE plans VFFT_C2C, VFFT_R2C, VFFT_C2R, VFFT_DCT1 to VFFT_DCT4 "
                       "and VFFT_DST1 to VFFT_DST4 only, not VFFT_%s", _vfft_tname(p->transform));
            return 0;
        }
        if (p->rank > 3 && p->transform != VFFT_C2C && p->transform != VFFT_R2C && p->transform != VFFT_C2R)
        {   /* rank 4 to 7: VFFT_C2C, one transform or a batch in either geometry (il/estimate/c2c_estimate_nd_il.h
             * est_plan_rn, c2c_estimate_lm_il.h est_plan_lm_n), and one VFFT_R2C or VFFT_C2R transform
             * (real_estimate_rn_il.h) */
            _vfft_warn("vfft_create: VFFT_FLAG_ESTIMATE plans ranks 1 to 3, and VFFT_C2C, VFFT_R2C and VFFT_C2R at "
                       "ranks 4 to 7, not rank %d VFFT_%s", p->rank, _vfft_tname(p->transform));
            return 0;
        }
        if (p->rank > 1 && p->order == VFFT_ORDER_SCRAMBLED)
        {
            _vfft_warn("vfft_create: VFFT_FLAG_ESTIMATE plans rank 2 and above in natural order only, not "
                       "VFFT_ORDER_SCRAMBLED (drop the flag to plan it by measuring)");
            return 0;
        }
        if (p->layout != VFFT_LAYOUT_INTERLEAVED)
        {
            _vfft_warn("vfft_create: VFFT_FLAG_ESTIMATE plans the INTERLEAVED layout only, not SPLIT (drop the flag to "
                       "plan it by measuring)");
            return 0;
        }
    }
    trig = _VFFT_IS_TRIG(p->transform);
    rank = p->rank < 1 ? 1 : p->rank;
    c->transform = p->transform;
    c->dims = rank;
    memcpy(c->n, p->n, sizeof c->n);
    c->howmany = p->howmany ? p->howmany : 1;
    if (_VFFT_IS_R2R_SERVED(p->transform))
        c->layout = VFI_LAYOUT_IL;             /* reals in and out on the interleaved real FFT (il/real/dst.h, dct.h, dct1_dst1.h, dct4_dst4.h) */
    else
        c->layout = (trig || p->layout == VFFT_LAYOUT_SPLIT) ? VFI_LAYOUT_SPLIT : VFI_LAYOUT_IL;
    c->placement = p->placement == VFFT_PLACEMENT_IN ? VFFT_INPLACE : VFFT_OUTOFPLACE;
    if (trig)
        c->order = VFI_ORDER_DEFAULT;          /* no order axis: natural bins */
    else if (p->order == VFFT_ORDER_SCRAMBLED)
        c->order = VFI_ORDER_SCRAMBLED;
    else if (c->layout == VFI_LAYOUT_SPLIT && rank >= 2 && p->transform == VFFT_C2C)
        c->order = VFI_ORDER_NATURAL;          /* the split tiers' own order is the scrambled comb */
    else
        c->order = VFI_ORDER_DEFAULT;          /* natural is the layout's own */
    c->batch_geom = trig ? VFFT_BATCH_DEFAULT : (int)p->batch;
    c->nthreads = p->nthreads > 1 ? p->nthreads : 1;
    c->rigor = VFFT_PATIENT;               /* every create without VFFT_FLAG_ESTIMATE, VFFT_FLAG_PATIENT or not */
    c->recalibrate = (p->flags & VFFT_FLAG_RECALIBRATE) != 0;
    /* the input out of place: a C2R may overwrite it unless the request keeps it (owner 2026-12-02, FFTW's c2r
     * default); every other transform keeps it unless the request lets it go. In place the input is the output. */
    c->destroy_input = (p->flags & VFFT_FLAG_DESTROY_INPUT) != 0 ||
                       (p->transform == VFFT_C2R && !(p->flags & VFFT_FLAG_PRESERVE_INPUT));
    c->owned_buffers = (p->flags & VFFT_FLAG_OWN_PITCH) != 0;
    if (p->wisdom_dir && !p->wisdom_dir[0])
    {   /* an empty path names no folder (an unset variable read as "", most likely): refused, not taken for
         * NULL, so a winner never lands in a store the caller did not name */
        _vfft_warn("vfft_create: wisdom_dir is an empty string: pass NULL for the library's own store, or a folder");
        return 0;
    }
    if (p->wisdom_dir && !(p->flags & VFFT_FLAG_ESTIMATE))   /* estimate reads no store: none is opened */
    {
        c->wisdom = _vfft_store_for_dir(p->wisdom_dir);
        if (!c->wisdom)
            return 0;
    }
    return 1;
}

/* THE LEAN ENTRY OF A PLAN CREATED WITH MORE THAN ONE THREAD: the caller's pin armed around the
 * bound executor (k1_go_mt), so the call's first fork-join places the calling thread and the
 * thread is put back when the call returns (threads.h, thread_pool_caller_arm). An executor whose
 * verdict is serial never forks: the call costs what the one-thread plan's does. */
static int _vfft_k1_go_mt(struct vfft_plan_s *h, vfft_dir_t dir, const vfft_real *zin, vfft_real *zout)
{
    thread_pool_pin_t *pin = thread_pool_caller_arm();
    const int r = h->k1_go_mt[dir](h, dir, zin, zout);
    if (pin)
        thread_pool_caller_release(pin);
    return r;
}

/* THE CPU CHECK FIRST (common/support/cpu_check.h): the entry is compiled for the baseline x86-64 instruction
 * set, and refuses on a CPU that lacks what this build was compiled for, before any such instruction runs. */
static vfft_plan _vfft_create_checked(const vfft_config_t *config);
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
    _vfft_create_lock();   /* the store table is the lock's too (recursive: the create takes it again) */
    if (_vfft_api_translate(config, &c))
    {
#ifdef VFFT_FLOAT
        h = _vfft_create_cfg(&c);   /* FP32 plans by measuring only (the estimate is FP64's) */
#else
        h = (config->flags & VFFT_FLAG_ESTIMATE) ? _vfft_create_estimate(&c) : _vfft_create_cfg(&c);
#endif
        if (h && h->nthreads > 1)   /* the lean entry arms the caller's pin around the executor */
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
        _vfft_api_sizes(h, &a, &b);   /* the spans the overlap refusal reads (0 = unknown: no refusal) */
        h->span_in = a * sizeof(vfft_real);
        h->span_out = b * sizeof(vfft_real);
        _vfft_err_buf[0] = '\0';
    }
    _vfft_verbose_tls = v0;
    return h;
}
/* an out-of-place call's two buffers share no byte: [in, in + span_in) and [out, out + span_out) apart */
static inline int _vfft_api_disjoint(const struct vfft_plan_s *h, const vfft_real *in, const vfft_real *out)
{
    const uintptr_t a = (uintptr_t)in, b = (uintptr_t)out;
    return a < b ? b - a >= h->span_in : a - b >= h->span_out;
}

/* ── execute: the lean door for INTERLEAVED and real-to-real plans; the split door ──
 * Both return 0 when the plan ran and -1 when the call was refused (vfft_error() says why). The full door's
 * refusals are told by the reasons it gave (diag.h, _vfft_warned_since): every reason an execute gives is one. */
static __attribute__((noinline)) int _vfft_api_execute_slow(vfft_plan h, vfft_dir_t dir, vfft_real *in, vfft_real *out)
{
    const unsigned long long said = _vfft_warn_now();
    thread_pool_pin_t *pin;
    if (h && h->layout == VFI_LAYOUT_SPLIT && !_VFFT_IS_TRIG(h->transform))
    {
        _vfft_warn("vfft_execute: a SPLIT plan runs through vfft_execute_split(); nothing executed");
        return -1;
    }
    if (h && h->placement != VFFT_INPLACE && in && out && out != in && !_vfft_api_disjoint(h, in, out))
    {   /* PARTIALLY OVERLAPPING BUFFERS (vfft.h: out of place, two blocks that do not overlap -- or one buffer):
         * the engines read the input while they write the output, so an overlap corrupts it */
        const char *u = sizeof(vfft_real) == sizeof(float) ? "floats" : "doubles";   /* the FP32 unit's elements */
        _vfft_warn("vfft_execute: the output buffer overlaps the input (it starts %td %s after it; this plan "
                   "reads %zu and writes %zu %s): an out-of-place plan takes two buffers that share no element, "
                   "or one buffer (out == in) -- nothing executed",
                   (ptrdiff_t)(out - in), u, h->span_in / sizeof(vfft_real), h->span_out / sizeof(vfft_real), u);
        return -1;
    }
    if (h && h->k1_alias && in && out == in && (unsigned)dir <= (unsigned)VFFT_BACKWARD)
    {   /* AN OUT-OF-PLACE C2C PLAN CALLED WITH ONE BUFFER whose bound kernels are restrict (the solo
         * kernels): its one-buffer executor, the alias-tolerant twins (il/il_execute.h). The lean
         * compare of vfft_execute left the call here. */
        return h->k1_alias(h, dir, in, out) ? -1 : 0;
    }
    if (h && h->placement == VFFT_INPLACE && (h->transform == VFFT_C2C || h->dst || h->type1 || h->type4) && in && out && out != in &&
        (unsigned)dir <= (unsigned)VFFT_BACKWARD)
    {   /* PLACEMENT IS A COMMITMENT (vfft.h: in place, out == in), as on the real plans and the split
         * ones (_vfft_sig_bad). Refused at this door only: a composite runs its own in-place child
         * with two buffers through _vfft_exec6 */
        _vfft_warn("vfft_execute: this %s plan is IN-PLACE and must be called with out == in; got "
                   "distinct pointers; for separate buffers create the plan with "
                   "placement=VFFT_PLACEMENT_OUT -- nothing executed", _vfft_tname(h->transform));
        return -1;
    }
    pin = (h && h->nthreads > 1) ? thread_pool_caller_arm() : NULL;   /* the caller's pin, at the first fork-join */
    _vfft_exec6(h, dir, in, NULL, out, NULL);
    if (pin)
        thread_pool_caller_release(pin);
    return _vfft_warned_since(said) ? -1 : 0;
}
/* THE BOUND FAST PATH (the lean door, 2026-10-11): a plan with a never-declining executor per
 * direction is entered by a jump after four compares; everything else takes the full door. A
 * plan created with more than one thread is entered through _vfft_k1_go_mt (vfft_create). The
 * executor's 0 is the call's: still a jump. */
int vfft_execute(vfft_plan h, vfft_dir_t dir, void *in, void *out)
{
    vfft_real *s = (vfft_real *)in, *d = (vfft_real *)out;
    if (h && (unsigned)dir <= (unsigned)VFFT_BACKWARD && s && d &&
        (h->placement == VFFT_INPLACE ? d == s
                                      : d != s ? _vfft_api_disjoint(h, s, d)   /* a partial overlap: the slow door refuses it */
                                               : (h->transform == VFFT_C2C && !h->k1_alias)) &&
        h->k1_go[dir])
        return h->k1_go[dir](h, dir, s, d);
    return _vfft_api_execute_slow(h, dir, s, d);
}
#ifndef VFFT_FLOAT   /* the split door is FP64's alone: the FP32 unit serves interleaved plans only */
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

/* ── the plan's facts ── */
/* a x b, or 0 with *ovf set when the product overflows size_t */
static size_t _vfft_api_mul(size_t a, size_t b, int *ovf)
{
    if (a && b > (size_t)-1 / a)
    {
        *ovf = 1;
        return 0;
    }
    return a * b;
}
/* the doubles execute reads and writes (per plane under SPLIT); 0 when the product overflows (every product
 * checked: the create refuses such a batch, so this is the second line) */
static void _vfft_api_sizes(const struct vfft_plan_s *h, size_t *in, size_t *out)
{
    const int real = (h->transform == VFFT_R2C || h->transform == VFFT_C2R);
    const int trig = _VFFT_IS_TRIG(h->transform);
    const int il = (h->layout == VFI_LAYOUT_IL);
    const size_t K = h->K > 0 ? h->K : 1;
    const size_t Kp = K; /* the split padded batch (its own stride) retired 2026-11-06 */
    size_t lead = (size_t)h->N, last = (size_t)h->N, pts, half, a, b;
    int ovf = 0;
    /* the extents: the last axis and the product of the ones before it */
    if (h->N4 > 0)
    {   /* rank 4 to 7: N .. N7, the first zero ends them */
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
    {   /* N reals in and out (SPLIT internally: one plane each) */
        a = b = _vfft_api_mul(pts, Kp, &ovf);
    }
    else if (!real)
    {   /* complex points: two doubles each interleaved, one per plane split */
        a = b = _vfft_api_mul(pts, il ? _vfft_api_mul(K, 2, &ovf) : Kp, &ovf);
    }
    else
    {   /* real points against the half spectrum; in place interleaved the plan's pitch (door 2) */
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
        a = b = a > b ? a : b;   /* one buffer serves both roles: the larger, the real in-place plane */
    if (ovf)
        return;   /* a size past size_t: 0 and 0, never a wrapped count */
    *in = a;
    *out = b;
}
/* the stride the plan walks: a batch's element stride (complex elements interleaved, doubles in a
 * split plane), or an in-place rank-2/3 real plan's row pitch in doubles */
static size_t _vfft_api_stride(const struct vfft_plan_s *h)
{
    const int real = (h->transform == VFFT_R2C || h->transform == VFFT_C2R);
    if (h->own_pitch)
        return h->own_pitch;   /* door 2: the pitch the plan chose (VFFT_FLAG_OWN_PITCH) */
    if (h->lm)
        return h->K > 0 ? h->K : 1;   /* a lane-major batch at any rank: the lane stride */
    if (real && h->layout == VFI_LAYOUT_IL && h->placement == VFFT_INPLACE && h->N2 > 0)
    {
        if (h->N3 > 0)
            return 2 * (h->ilndr ? (size_t)h->ilndr->hp3 : (size_t)(h->N3 / 2 + 1));
        return 2 * (h->il2d_ipP ? (size_t)h->il2d_ipP : (size_t)(h->N2 / 2 + 1));
    }
    return h->K > 0 ? h->K : 1;
}
static int _vfft_info_checked(vfft_plan p, vfft_info_t *out);
VFFT_BASELINE_FN int vfft_info(vfft_plan p, vfft_info_t *out)   /* the CPU check first, as vfft_create */
{
    const char *why;
    if (vfft__cpu_lacks(&why))
    {
        vfft__errmsg(_vfft_err_buf, VFFT_ERR_CAP, "vfft_info: ", why);
        return -1;
    }
    return _vfft_info_checked(p, out);
}
__attribute__((noinline)) static int _vfft_info_checked(vfft_plan p, vfft_info_t *out)
{
    const struct vfft_plan_s *h = (const struct vfft_plan_s *)p;
    if (!out)
        return -1;
    memset(out, 0, sizeof *out);
    out->version = VFFT_VERSION_STRING;
    out->alignment = (size_t)VFFT_ALIGNMENT;
    out->cores = vfft_topology()->n_p > 0 ? vfft_topology()->n_p : 1;   /* cpu_topology.h: the P-cores, every core when not hybrid */
    out->route = "-";
    if (!h)
        return 0;
    out->route = _vfft_plan_route(p);
    out->nthreads = h->nthreads > 1 ? h->nthreads : 1;
    out->stride = _vfft_api_stride(h);
    _vfft_api_sizes(h, &out->in_doubles, &out->out_doubles);
    return 0;
}
#ifndef VFFT_FLOAT   /* vfft_error serves both precisions: the FP64 unit's alone */
VFFT_BASELINE_FN const char *vfft_error(void)   /* baseline: it reports the CPU check's refusal */
{
    return _vfft_err_buf;
}
char *_vfft_err_shared(void) { return _vfft_err_buf; }   /* the FP32 unit's refusals land here (diag.h) */
#endif

#endif /* VFFT_API_H */
