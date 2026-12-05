/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/*!
 * @file vfft_execute.h
 * @brief The path of every execute call through the library, and vfft_destroy.
 *
 * What is here, in reading order:
 * @verbatim
 *   _vfft_sig_bad        checks that the buffers of a call fit the plan
 *   _vfft_execute_full   the general path: checks the call in full, then dispatches it
 *   _vfft_execute_try    runs an executor that may decline the call
 *   _vfft_execute_door   the fast path: a few compares, then the plan's executor
 *   _vfft_exec6          the library's internal execute: _vfft_execute_door, out of line
 *   vfft_destroy         frees a plan and everything it owns
 * @endverbatim
 * The path of a call. The public vfft_execute() and vfft_execute_split() are in vfft_api.h. A
 * plan that runs another plan (a 2D plan its row plan, a batch its inner plan) calls
 * _vfft_exec6 itself.
 * @verbatim
 *   vfft_execute(), vfft_execute_split()        a plan running a plan it owns
 *                 |                                           |
 *                 '------------------.   .--------------------'
 *                                    v   v
 *                    _vfft_exec6 = _vfft_execute_door
 *                                      |
 *      the call is well formed and     |
 *      the plan has k1_go[dir] --------+--> k1_go[dir]          always completes the call
 *      the plan has k1_exec only ------+--> _vfft_execute_try   runs k1_exec; when it declines,
 *                                      |                        goes on to _vfft_execute_full
 *      every other call ---------------'--> _vfft_execute_full
 *                                             1. refuses a call that does not fit the plan
 *                                             2. k1_exec, when the plan has one
 *                                             3. a 1D real plan:   _vfft_real_execute_il
 *                                             4. the plan's layout: _vfft_il_execute
 *                                                               or _vfft_split_execute
 * @endverbatim
 * vfft_execute() makes the compares of the fast path itself and enters k1_go[dir] directly;
 * only the calls that it does not finish that way come through this file.
 *
 * Executors. When a plan is created, its kernels are chosen, and nothing is left to decide
 * for each call. So create stores a function in the plan that runs the whole transform: an
 * executor. k1_go[dir] is an executor that always completes the call. k1_exec is one that
 * may decline a call by returning nonzero; the general path then serves it. A plan with
 * neither takes the general path on every call. Executors are set in il/il_execute.h
 * (_vfft_k1_bind_exec), and by the creates of the plans that bring their own.
 *
 * The two layouts. An interleaved plan and a split plan share no kernels, no planner and no
 * execute code. They meet here: _vfft_execute_full reads the layout of the plan and calls
 * il/il_execute.h or split/split_execute.h. Below that call, the code of one layout never
 * calls that of the other.
 *
 * Where it sits. vfft.c, the translation unit of the library, defines VFFT_EXECUTE_IMPL and
 * includes this file once. Without the macro the file defines nothing: vfft_destroy has
 * external linkage, and a second file that included it would define it a second time. vfft.c
 * includes the file near its end, because the execute code calls functions that are defined
 * earlier in vfft.c and in il/rank2/plane_queue.h.
 */
#ifndef VFFT_EXECUTE_H
#define VFFT_EXECUTE_H

#include "vfft_internal.h" // struct vfft_plan_s, the plan that every function here reads

#ifdef VFFT_EXECUTE_IMPL

/*!
 * @brief Checks that the buffers of a call fit the plan.
 *
 * Create commits a plan to one transform, one layout and one placement, and each takes its
 * buffers in one pattern:
 * @verbatim
 *   interleaved    in, out                         in_im and out_im are NULL
 *   split          in_re, in_im, out_re, out_im    two arrays for each complex array
 *   real-to-real   in, out: N reals each           in_im and out_im are NULL
 *   in place       out == in
 * @endverbatim
 * Nothing is guessed from a NULL pointer, and no call is read as a different one: a transform
 * that ran on the wrong pattern would read or write memory that the caller never meant it
 * to. A call that does not fit records why (_vfft_warn: the text that vfft_error() returns
 * and that VFFT_VERBOSE prints), and the caller returns without running anything.
 *
 * @param h    the plan
 * @param dir  the direction of the call
 * @param sre  the source: `in` of the call
 * @param sim  the source: `in_im` of the call
 * @param dre  the destination: `out` of the call
 * @param dim  the destination: `out_im` of the call
 * @return 0 when the call fits, else 1
 */
static int _vfft_sig_bad(struct vfft_plan_s *h, vfft_dir_t dir, vfft_real *sre,
                         vfft_real *sim, vfft_real *dre, vfft_real *dim)
{
    const int il = (h->layout == (int)VFI_LAYOUT_IL);
    const char *tn = _vfft_tname(h->transform);
    /* The real-to-real transforms: DST-II and DST-III (il/real/dst.h), DCT-II and DCT-III
     * (il/real/dct.h), DCT-I and DST-I (il/real/dct1_dst1.h), DCT-IV and DST-IV
     * (il/real/dct4_dst4.h). N reals in and N reals out, in either direction; out may equal in. */
    if (h->dst || h->type1 || h->type4)
    {
        if (sim || dim)
        {
            _vfft_warn("vfft_execute: a %s plan takes N reals in `in` and gives N reals in `out`; in_im and "
                       "out_im must be NULL -- nothing executed",
                       tn);
            return 1;
        }
        if (!sre || !dre)
        {
            _vfft_warn("vfft_execute: a %s plan needs in and out non-NULL (N reals each; out may equal in) "
                       "-- nothing executed",
                       tn);
            return 1;
        }
        return 0;
    }
    if (h->transform == VFFT_R2C)
    {
        if (dir != VFFT_FORWARD)
        {
            _vfft_warn("vfft_execute: R2C plans are forward-only (real -> spectrum); the "
                       "unnormalized inverse is a separate VFFT_C2R plan (executed with "
                       "VFFT_BACKWARD) — nothing executed");
            return 1;
        }
        if (sim)
        {
            _vfft_warn("vfft_execute: R2C takes its real input in `in` only; in_im must be NULL "
                       "— nothing executed");
            return 1;
        }
        if (!sre || !dre)
        {
            _vfft_warn("vfft_execute: R2C needs in=real_in and out=%s non-NULL — "
                       "nothing executed",
                       il ? "z_CCE_out" : "spectrum re");
            return 1;
        }
        /* An in-place real plan works in one padded buffer (2 * (N/2 + 1) doubles in 1D), so
         * it takes out == in. Two buffers are refused: not every in-place plan can write to a
         * second buffer, so the result would depend on which kernels the plan was built from.
         *
         * The opposite call is served: an out-of-place real plan called with one buffer runs
         * from a copy of its input (_vfft_execute_full). */
        if (h->placement == VFFT_INPLACE && dre != sre)
        {
            _vfft_warn("vfft_execute: this %s plan is IN-PLACE (one padded CCE plane of "
                       "2*(N/2+1) doubles) and must be called with out == in; got "
                       "distinct pointers -- nothing executed",
                       tn);
            return 1;
        }
        if (il && dim)
        {
            _vfft_warn("vfft_execute: this R2C plan is committed to layout=INTERLEAVED "
                       "(out = packed CCE spectrum, out_im=NULL) but got a non-NULL out_im; for "
                       "split spectrum output create the plan with layout=VFFT_LAYOUT_SPLIT "
                       "— nothing executed");
            return 1;
        }
        if (!il && !dim)
        {
            _vfft_warn("vfft_execute_split: this R2C plan is SPLIT (out_re, out_im = the "
                       "spectrum planes) but out_im is NULL; an interleaved spectrum is a "
                       "VFFT_LAYOUT_INTERLEAVED plan — nothing executed");
            return 1;
        }
        return 0;
    }
    if (h->transform == VFFT_C2R)
    {
        if (dir != VFFT_BACKWARD)
        {
            _vfft_warn("vfft_execute: C2R plans are backward-only (spectrum -> real, the "
                       "unnormalized inverse); the forward transform is a separate "
                       "VFFT_R2C plan (executed with VFFT_FORWARD) — nothing executed");
            return 1;
        }
        if (dim)
        {
            _vfft_warn("vfft_execute: C2R writes its real output to `out` only; out_im must be NULL "
                       "— nothing executed");
            return 1;
        }
        if (!sre || !dre)
        {
            _vfft_warn("vfft_execute: C2R needs in=%s and out=real_out non-NULL — "
                       "nothing executed",
                       il ? "z_CCE_in" : "spectrum re");
            return 1;
        }
        /* An in-place real plan works in one padded buffer (2 * (N/2 + 1) doubles in 1D), so
         * it takes out == in. Two buffers are refused: not every in-place plan can write to a
         * second buffer, so the result would depend on which kernels the plan was built from.
         *
         * The opposite call is served: an out-of-place real plan called with one buffer runs
         * from a copy of its input (_vfft_execute_full). */
        if (h->placement == VFFT_INPLACE && dre != sre)
        {
            _vfft_warn("vfft_execute: this %s plan is IN-PLACE (one padded CCE plane of "
                       "2*(N/2+1) doubles) and must be called with out == in; got "
                       "distinct pointers -- nothing executed",
                       tn);
            return 1;
        }
        if (il && sim)
        {
            _vfft_warn("vfft_execute: this C2R plan is committed to layout=INTERLEAVED "
                       "(in = packed CCE spectrum input, in_im=NULL) but got a non-NULL in_im; "
                       "for split spectrum input create the plan with layout=VFFT_LAYOUT_SPLIT "
                       "— nothing executed");
            return 1;
        }
        if (!il && !sim)
        {
            _vfft_warn("vfft_execute_split: this C2R plan is SPLIT (in_re, in_im = the "
                       "spectrum planes) but in_im is NULL; an interleaved spectrum is a "
                       "VFFT_LAYOUT_INTERLEAVED plan — nothing executed");
            return 1;
        }
        return 0;
    }
    //! C2C, at every rank.
    if (il)
    {
        if (sim || dim)
        {
            _vfft_warn("vfft_execute: this C2C plan is committed to layout=INTERLEAVED "
                       "(in=z_in, out=z_out, in_im=out_im=NULL) but got non-NULL in_im/out_im; for "
                       "split re/im planes create the plan with layout=VFFT_LAYOUT_SPLIT — "
                       "nothing executed");
            return 1;
        }
        if (!sre || !dre)
        {
            _vfft_warn("vfft_execute: INTERLEAVED C2C needs in=z_in and out=z_out non-NULL "
                       "(out may equal in) — nothing executed");
            return 1;
        }
        return 0;
    }
    if (!sre || !sim)
    {
        if (!sim && sre && !dim && dre)
            _vfft_warn("vfft_execute_split: this C2C plan is SPLIT (in_re/in_im and out_re/out_im "
                       "planes) but in_im and out_im are NULL; interleaved z buffers take a "
                       "VFFT_LAYOUT_INTERLEAVED plan — nothing executed");
        else
            _vfft_warn("vfft_execute_split: SPLIT C2C needs in_re and in_im non-NULL — nothing "
                       "executed");
        return 1;
    }
    /* An in-place split plan never reads the destination pointers. It takes them equal to the
     * sources or both NULL, and refuses anything else. A call written for an out-of-place
     * plan would leave its result in the source arrays, and return as if it had filled the
     * destination arrays as well. */
    if (h->placement == VFFT_INPLACE)
    {
        if (!(((dre == NULL) && (dim == NULL)) || (dre == sre && dim == sim)))
        {
            _vfft_warn("vfft_execute_split: an in-place SPLIT C2C plan takes out_re == in_re "
                       "and out_im == in_im (or both NULL); for out of place create the plan "
                       "with placement=VFFT_PLACEMENT_OUT — nothing executed");
            return 1;
        }
        return 0;
    }
    if (!dre || !dim)
    {
        _vfft_warn("vfft_execute_split: out-of-place SPLIT C2C needs out_re and out_im non-NULL — "
                   "nothing executed");
        return 1;
    }
    if (dre == sre || dim == sim || dre == sim || dim == sre)
    {
        _vfft_warn("vfft_execute_split: out-of-place SPLIT C2C requires destination planes "
                   "disjoint from the sources (got an aliased pointer) — the OOP kernels "
                   "stream the sources while writing the destination, so aliasing corrupts "
                   "the data; for in-place transforms create the plan with "
                   "placement=VFFT_PLACEMENT_IN — nothing executed");
        return 1;
    }
    return 0;
}

#include "il/il_execute.h"       // the interleaved side: _vfft_il_execute, _vfft_real_execute_il
#include "split/split_execute.h" // the split side: _vfft_split_execute

/*!
 * @brief The general path: every call that the fast path does not finish.
 *
 * Those are a plan without an executor, a call that failed one of the compares of the fast
 * path, and a call that an executor declined. In order, it:
 * @verbatim
 *   1. refuses a NULL plan, an invalid direction, and buffers that do not fit the plan
 *      (_vfft_sig_bad). Each refusal records its reason and runs nothing.
 *   2. copies the input aside when an out-of-place real plan is called with one buffer.
 *   3. runs the plan's executor k1_exec, when the plan has one and it does not decline.
 *   4. runs a 1D real plan through _vfft_real_execute_il.
 *   5. runs every other plan through the execute of its layout.
 * @endverbatim
 * It is not inlined. The fast path is inlined into its callers and must stay a few compares
 * and a jump; with this body inside it, it would need a stack frame on every call.
 *
 * @param h    the plan
 * @param dir  the direction
 * @param sre  the source, or its real plane
 * @param sim  the imaginary plane of a split source, else NULL
 * @param dre  the destination, or its real plane
 * @param dim  the imaginary plane of a split destination, else NULL
 */
static __attribute__((noinline)) void _vfft_execute_full(vfft_plan h, vfft_dir_t dir,
                                                         vfft_real *sre, vfft_real *sim, vfft_real *dre, vfft_real *dim)
{
    if (!h)
    {
        _vfft_warn("vfft_execute: NULL plan (vfft_create failed, or the plan was "
                   "destroyed) — nothing executed");
        return;
    }
    if (dir != VFFT_FORWARD && dir != VFFT_BACKWARD)
    {
        _vfft_warn("vfft_execute: invalid dir value %d (valid: VFFT_FORWARD, "
                   "VFFT_BACKWARD) — nothing executed",
                   (int)dir);
        return;
    }
    if (_vfft_sig_bad(h, dir, sre, sim, dre, dim))
        return;
    /* An out-of-place real plan called with one buffer. Its kernels read their input while
     * they write their output, so they cannot run with out == in. The input is copied into
     * alias_scr, a buffer of the input's size that create allocated (execute allocates
     * nothing), and the transform runs from the copy into the caller's buffer. That buffer
     * must hold the larger of the input and the output. */
    if (h->alias_scr && dre == sre)
    {
        memcpy(h->alias_scr, sre, h->alias_doubles * sizeof(vfft_real));
        sre = h->alias_scr;
    }
    /* The plan's executor: one indirect call. When the fast path was already declined by it,
     * it declines again here and the call goes on to the dispatch. */
    if (h->k1_exec && h->k1_exec(h, dir, sre, dre ? dre : sre) == 0)
        return;
    //! A 1D R2C or C2R plan that is no batch (pq_inner, tcb): the real code of il/il_execute.h.
    if (!h->pq_inner && !h->tcb && h->N2 == 0 &&
        (h->transform == VFFT_R2C || h->transform == VFFT_C2R))
    {
        _vfft_real_execute_il(h, dir, sre, sim, dre, dim);
        return;
    }
    //! The layout fork. Below this call, the code of one layout never calls the other's.
    if (h->layout == (int)VFI_LAYOUT_IL)
        _vfft_il_execute(h, dir, sre, sim, dre, dim);
    else
        _vfft_split_execute(h, dir, sre, sim, dre, dim);
}

/*!
 * @brief Runs an executor that may decline, and the general path when it does.
 *
 * k1_exec returns nonzero for a call that it cannot serve. A 2D real plan declines an
 * out-of-place call with one buffer, which the general path serves from a copy of the input.
 *
 * The executor of a real plan computes its one direction and never reads dir. A call in the
 * other direction is therefore not offered to it: the general path refuses that call and
 * says why. The parameters are those of _vfft_execute_full.
 */
static __attribute__((noinline)) void _vfft_execute_try(vfft_plan h, vfft_dir_t dir,
                                                        vfft_real *sre, vfft_real *sim, vfft_real *dre, vfft_real *dim)
{
    const int wrong_dir = (h->transform == VFFT_R2C && dir != VFFT_FORWARD) ||
                          (h->transform == VFFT_C2R && dir != VFFT_BACKWARD);
    if (!wrong_dir && h->k1_exec(h, dir, sre, dre) == 0)
        return;
    _vfft_execute_full(h, dir, sre, sim, dre, dim);
}

static inline void _vfft_execute_door(vfft_plan h, vfft_dir_t dir,
                                      vfft_real *sre, vfft_real *sim, vfft_real *dre, vfft_real *dim);

/*!
 * @brief The library's internal execute.
 *
 * It takes the six arguments that cover both layouts. The public entries (vfft_api.h) end
 * here, and so does every plan that runs a plan that it owns. It is _vfft_execute_door
 * compiled once, out of line, so that all those callers share one copy. vfft.c declares it
 * at its top, because code included before this file calls it. The parameters are those of
 * _vfft_execute_full.
 *
 * Two things that no execute does, here or below:
 * @verbatim
 *   the floating-point mode   The kernels expect flush-to-zero and denormals-are-zero in
 *                             MXCSR. vfft_create sets both on the calling thread and leaves
 *                             them set (vfft_env_init, common/support/env.h), and a thread
 *                             of the pool sets them when it starts
 *                             (common/support/threads.h).
 *   the pin                   An execute does not pin the calling thread. For a plan with
 *                             more than one thread, the public entry arms a pin
 *                             (thread_pool_caller_arm, common/support/threads.h). The first
 *                             hand-out of the execute applies it, and the entry restores
 *                             the affinity of the thread when the execute returns.
 * @endverbatim
 */
static void _vfft_exec6(vfft_plan h, vfft_dir_t dir,
                        vfft_real *sre, vfft_real *sim, vfft_real *dre, vfft_real *dim)
{
    _vfft_execute_door(h, dir, sre, sim, dre, dim);
}
/*!
 * @brief The fast path of an execute: a few compares, then the executor of the plan.
 *
 * A plan with an executor can be called wrongly here in four ways: with a split array (sim or
 * dim), with a NULL buffer, with two buffers when it is in place, or with an invalid
 * direction. Each is one compare. A call that passes them goes straight to the executor,
 * because everything else that the general path checks costs a few nanoseconds for each
 * call, which is more than the kernel of a short transform takes.
 *
 * k1_go[dir] always completes the call. The call is in tail position, so the compiler emits
 * a jump: this function keeps no stack frame, and the executor returns directly to the
 * caller. k1_exec may decline, so it runs through _vfft_execute_try. A call that fails a
 * compare takes the general path, which says what is wrong with it.
 *
 * Two calls need a note:
 * @verbatim
 *   one buffer on an out-of-place plan (dre == sre)
 *       A real plan fails the compare, and the general path serves the call from a copy of
 *       the input. A C2C plan passes: its executors accept one buffer, except on a plan
 *       whose kernels are declared restrict. Such a plan sets k1_alias, and the callers
 *       that can pass it one buffer test that first (vfft_api.h, il/il_execute.h).
 *   two buffers on an in-place interleaved C2C plan
 *       The call fails the compare, and the general path runs it from the source to the
 *       destination. A 2D plan runs its in-place row plan that way. The public
 *       vfft_execute() refuses the same call from a user (vfft_api.h).
 * @endverbatim
 * The parameters are those of _vfft_execute_full.
 */
static inline void _vfft_execute_door(vfft_plan h, vfft_dir_t dir,
                                      vfft_real *sre, vfft_real *sim, vfft_real *dre, vfft_real *dim)
{
    if (h && (unsigned)dir <= (unsigned)VFFT_BACKWARD && sre && dre && !sim && !dim &&
        (h->placement == VFFT_INPLACE ? dre == sre : (dre != sre || h->transform == VFFT_C2C)))
    {
        if (h->k1_go[dir])
        {
            h->k1_go[dir](h, dir, sre, dre);
            return;
        }
        if (h->k1_exec)
        {
            _vfft_execute_try(h, dir, sre, sim, dre, dim);
            return;
        }
    }
    _vfft_execute_full(h, dir, sre, sim, dre, dim);
}

/*!
 * @brief Frees a plan and everything that it owns. NULL is accepted.
 *
 * What a plan owns depends on what kind of plan it is, and the function takes the kinds in
 * turn:
 * @verbatim
 *   h->lm         a lane-major batch: its column pass and, above rank 1, its child plan
 *   h->pq_inner   a batch of 2D planes: the inner plan and the clones for the worker threads
 *   h->ilnd       an interleaved C2C plan of rank 3 and above: its axes, child and row plan
 *   h->ilndr      an interleaved real plan of rank 3: its axes, child plan, volume and scratch
 *   h->il2d_row   an interleaved 2D plan: its row plan, the row clones, its column pass
 *   the rest      a 1D plan, a contiguous batch of them (h->tcb), a split plan, a real-to-real
 *                 plan. The plan has one pointer for each kind of code that it could be built
 *                 from, and create set only the ones that it uses.
 * @endverbatim
 * The first four free the plan and return. A 2D plan goes on into the last part with the
 * rest. A child plan or a clone is itself a plan, and is freed by a recursive call. The
 * destroy functions of the last part accept NULL, so most are called without a test.
 *
 * Every create retains the thread pool once (vfft_create), and every destroy releases it once
 * (thread_pool_plan_release); a child plan or a clone releases its own reference.
 *
 * @param h  the plan, or NULL
 */
void vfft_destroy(vfft_plan h)
{
    if (h)
    {
        thread_pool_plan_release(h->nthreads); //! the reference that vfft_create took
        //! The copy buffer of an out-of-place real plan called with one buffer.
        vfft_aligned_free(h->alias_scr);
        h->alias_scr = NULL;
        //! A lane-major batch: its column pass and, for a real batch, its packed plane and tables.
        if (h->lm)
        {
            //! Above rank 1: the child plan, its clones and its store; at rank 4 to 7, lm_rowq.
            if (h->lm_row)
            {
                _lm2d_clones_drop(h);
                if (h->lm_rowq)
                    vfft_destroy((vfft_plan)h->lm_rowq);
                vfft_destroy((vfft_plan)h->lm_row);
                vfft_child_store_free(h->lm_rowS);
            }
            _il2d_col_free(&h->il2d_col);
            vfft_aligned_free(h->lm_W);
            vfft_aligned_free(h->lm_gscr);
            vfft_aligned_free(h->lm_tw);
            free(h->lm_perm);
            free(h);
            return;
        }
        //! A batch of 2D planes: the inner plan and its clones own everything else.
        if (h->pq_inner)
        {
            int t;
            vfft_destroy((vfft_plan)h->pq_inner);
            for (t = 0; t < h->pq_wn; t++)
                vfft_destroy((vfft_plan)h->pq_w[t]);
            free(h->pq_w);
            //! The clones and barriers of the form that runs the planes in groups of threads.
            for (t = 0; t < h->pq_gn; t++)
                vfft_destroy((vfft_plan)h->pq_g[t]);
            free(h->pq_g);
            vfft_aligned_free(h->pq_bar);
            free(h);
            return;
        }
        //! An interleaved C2C plan of rank 3 and above: its axes, child plan and row plan.
        if (h->ilnd)
        {
            vfft_ilnd_destroy(h->ilnd);
            free(h);
            return;
        }
        //! An interleaved real plan of rank 3: its axes, child plan, volume and scratch.
        if (h->ilndr)
        {
            vfft_ilndr_destroy(h->ilndr);
            free(h);
            return;
        }
        //! An interleaved 2D plan, complex or real.
        if (h->il2d_row)
        {
            int s2;
            vfft_destroy(h->il2d_row); //! its row plan
            //! The wisdom stores of its child plans (il/wisdom/wisdom2_child.h).
            vfft_child_store_free(h->il2d_rowS);
            vfft_child_store_free(h->il2d_turnS);
            vfft_child_store_free(h->il2d_cskS);
            for (s2 = 0; s2 < h->il2d_roww_n; s2++)
                vfft_destroy(h->il2d_roww[s2]);  //! the row clones, one per worker thread
            free(h->il2d_roww);
            for (s2 = 0; s2 < h->il2d_cskw_n; s2++)
                vfft_destroy(h->il2d_cskw[s2]);  //! the row clones of the skewed column pass
            free(h->il2d_cskw);
            for (s2 = 0; s2 < h->il2d_turnw_n; s2++)
                vfft_destroy(h->il2d_turnw[s2]); //! the clones of the N1 plan of the turned pass
            free(h->il2d_turnw);
            vfft_aligned_free(h->il2d_orbuf);    //! the row pair buffer of an odd N2
            //! The staging slots of the last stage, which _il2d_col_free does not free.
            _il2d_stage_free(h->il2d_col.natstage);
            //! The column pass: its tables, scratch, plans and their clones.
            _il2d_col_free(&h->il2d_col);
            vfft_aligned_free(h->il2d_rowb2_scr);        //! the chunk scratch of the two-pass rows
            if (h->il2d_turn_plan)
                vfft_destroy(h->il2d_turn_plan);         //! the N1 plan of the turned pass
            vfft_aligned_free(h->il2d_turn_scr);
            if (h->il2d_csk_row)
                vfft_destroy(h->il2d_csk_row);           //! the row plan of the skewed column pass
            vfft_aligned_free(h->il2d_csk_scr);
            vfft_aligned_free(h->il2d_rscr);             //! a real 2D plan: the C2R work plane
            if (h->il2d_rx_eng)
                vfft_destroy((vfft_plan)h->il2d_rx_eng); //! a real 2D plan: its row plan
            //! And that row plan's clones, one per worker thread.
            if (h->il2d_rxw)
            {
                for (s2 = 0; s2 < h->il2d_rxw_n; s2++)
                    if (h->il2d_rxw[s2])
                        vfft_destroy((vfft_plan)h->il2d_rxw[s2]);
                free(h->il2d_rxw);
            }
            vfft_child_store_free(h->il2d_rxS); //! the wisdom store of those row plans
            _il2d_rax_free(h);                  //! the real axis on N1: planes, chain, batch, stores
            _il2d_tf_free(h);                   //! the fused walk's staging
            _il2d_rcsk_free(h);                 //! the skewed plane
        }
    }
    if (!h)
        return;
    //! The buffer of a plan that owns its buffer (owned_buffers = 1).
    vfft_aligned_free(h->own_plane);
    if (h->tcb)
        vfft_destroy(h->tcb); //! a contiguous batch: the plan of one transform
    //! And its clones, one per worker thread. A clone has no tcb, which ends the recursion.
    if (h->tcbw)
    {
        for (int t = 0; t < h->tcbw_n; t++)
            vfft_destroy(h->tcbw[t]);
        free(h->tcbw);
    }
    //! The one-thread twin of tcb, which runs the calling thread's share of the batch.
    if (h->tcb0)
        vfft_destroy(h->tcb0);
    vfft_il2p_destroy(h->k1il2p);
    vfft_il3p_destroy(h->k1il3p);
    vfft_ilprime_destroy(h->k1ilpr);
    vfft_ilfd_destroy(h->k1ilfd);
    vfft_ztt_destroy(h->k1ztt);
    vfft_k1fs_destroy(h->k1fs);
    vfft_zts_destroy(h->zts);                //! ZTURN-T of the split library (split/rank1/zts.h)
#ifdef VFFT_SPLIT_BLUESTEIN
    vfft_zts_blu_destroy(h->zts_blu);        //! the Bluestein over it (split/rank1/zts_bluestein.h)
#endif
    if (h->zts_row)
        vfft_destroy((vfft_plan)h->zts_row); //! the axes of rank 2 and 3 (split/rankn)
    if (h->zts_mid)
        vfft_destroy((vfft_plan)h->zts_mid);
    if (h->zts_col)
        vfft_destroy((vfft_plan)h->zts_col);
    _zr2c_kid_destroy(h->zr2c_kid); //! the zr2c child: its engines (il/real/zr2c_build.h)
    vfft_zrp_destroy(h->zrp);       //! the real pair (il/real/zrp.h)
    vfft_zttr_destroy(h->zttr);     //! ZTURN-T for real data (il/real/zttr.h)
    vfft_zfsr_destroy(h->zfsr);     //! the real four-step (il/real/zfsr.h)
    vfft_zrf_destroy(h->zrf);       //! the real flat chain (il/real/zrf.h)
    vfft_zrb_destroy(h->zrb);       //! the real Bluestein (il/real/zrb.h)
    vfft_zrbl_destroy(h->zrbl);     //! the Bluestein over lanes (il/real/zrb_lanes.h)
#ifndef VFFT_FLOAT
    //! The real-to-real transforms: the real FFTs, tables and buffers of each.
    _vfft_dst_destroy(h->dst);      //! DST-II, DST-III, DCT-II, DCT-III (il/real/dst.h)
    _vfft_type1_destroy(h->type1);  //! DCT-I, DST-I (il/real/dct1_dst1.h)
    _vfft_type4_destroy(h->type4);  //! DCT-IV, DST-IV (il/real/dct4_dst4.h)
#endif
    vfft_aligned_free(h->zr2c_aff); //! an aligned allocation, so freed with vfft_aligned_free
    vfft_aligned_free(h->zr2c_scratch);
    free(h);
}

#endif // VFFT_EXECUTE_IMPL
#endif // VFFT_EXECUTE_H
