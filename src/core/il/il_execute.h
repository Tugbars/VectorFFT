/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/*!
 * @file il_execute.h
 * @brief Execute for the interleaved layout, and the executors of interleaved plans.
 *
 * Why there are two ways to run a plan. Every choice of a plan is made at create, so at
 * execute there is nothing left to decide. For a short transform, the checks and branches
 * that find the right code would cost more than the transform. So create stores in the plan
 * a function that runs the whole transform, an executor (k1_exec, k1_go), and vfft_execute
 * calls it directly; vfft_execute.h shows the path. _vfft_il_execute is the general path: it
 * finds the code from the plan's fields. It serves the plans without an executor, and the
 * calls that an executor declines. An executor makes exactly the calls that _vfft_il_execute
 * makes for the same plan, so both paths give the same bits.
 *
 * In reading order:
 * @verbatim
 *   _tc_one, _tc_mt_tramp     one transform, and one thread's share, of a contiguous batch
 *   _k1x_*                    the executors of 1D plans, one for each engine
 *   _vfft_real_execute_il     execute of a 1D real plan: the execute of its engine
 *   _vfft_real_bind_exec      stores the executor of a 1D real plan
 *   _k2x_*, _k3x_*            the executors of plans of rank 2 and above that never fork
 *   _vfft_k1_bind_exec        stores the executor of a complex plan and of a 2D real plan
 *   _vfft_il_execute          the general path: execute by the kind of plan
 * @endverbatim
 *
 * Where it sits: vfft_execute.h includes this file, in vfft.c only.
 */
#ifndef VFFT_IL_EXECUTE_H
#define VFFT_IL_EXECUTE_H
#include "vfft_prec.h" // vfft_real: double, or float in the float library

/*!
 * @brief Runs one transform of a contiguous batch.
 *
 * It calls the executor of the inner plan directly. The batch call was checked once, at the
 * public entry; sending every transform through those checks again would cost more than the
 * kernel of a short transform. An inner plan without an executor, or one whose executor
 * declines, takes _vfft_exec6.
 *
 * @param in   the plan of one transform: the batch's first plan, or a clone
 * @param dir  the direction
 * @param s    this transform's block of the source
 * @param d    this transform's block of the destination
 */
static inline void _tc_one(struct vfft_plan_s *in, vfft_dir_t dir, vfft_real *s, vfft_real *d)
{
    if (!in->k1_exec || in->k1_exec(in, dir, s, d) != 0)
        _vfft_exec6(in, dir, s, NULL, d, NULL);
}
//! One thread's share of a contiguous batch.
typedef struct
{
    struct vfft_plan_s *p;
    vfft_dir_t dir;
    vfft_real *s, *d;
    /* The size of one transform's block at the source (sn) and at the destination (dn); a real
     * transform's two differ. */
    size_t t0, tc, sn, dn;
} _tc_mt_arg;
/*!
 * @brief Runs one thread's share of a contiguous batch; the pool calls it on every thread.
 *
 * A thread runs whole transforms on a plan of its own, the first plan or a clone. The
 * threads therefore share no scratch and need no barrier between them. A clone never uses
 * the pool (_tc_inner_mt_safe, vfft.c), which is what allows it to run on a pool thread.
 *
 * @param v  the share, a _tc_mt_arg
 */
static void _tc_mt_tramp(void *v)
{
    _tc_mt_arg *a = (_tc_mt_arg *)v;
    //! ZCP takes the whole share in one call: its short functions run many transforms at a time.
    if (a->p->k1zcp)
    {
        vfft_zcp_plan_execute_batch(a->p->k1zcp, a->dir == VFFT_BACKWARD, a->s + a->t0 * a->sn, a->d + a->t0 * a->dn, a->tc);
        return;
    }
    //! So does FCP, which may gather the results of several transforms.
    if (a->p->k1fcp)
    {
        vfft_fcp_plan_execute_batch(a->p->k1fcp, a->dir == VFFT_BACKWARD, a->s + a->t0 * a->sn, a->d + a->t0 * a->dn, a->tc);
        return;
    }
    /* The batch was called with one buffer, and the inner plan's kernels are declared restrict:
     * every transform runs on the plan's in-place kernels (k1_alias). */
    if (a->s == a->d && a->p->k1_alias)
    {
        for (size_t t = 0; t < a->tc; t++)
            a->p->k1_alias(a->p, a->dir, a->s + (a->t0 + t) * a->sn, a->d + (a->t0 + t) * a->dn);
        return;
    }
    for (size_t t = 0; t < a->tc; t++)
        _tc_one(a->p, a->dir, a->s + (a->t0 + t) * a->sn, a->d + (a->t0 + t) * a->dn);
}

/*!
 * @brief Runs the flat chain: threaded when the plan has a threaded form, else serial.
 *
 * The threaded form is tried first and may decline. The serial form then serves the call,
 * so a plan never fails for want of threads. Both directions; zin may equal zout.
 */
static void _ilfd_serve(struct vfft_plan_s *h, vfft_dir_t dir,
                        const vfft_real *zin, vfft_real *zout)
{
    const vfft_ilfd_plan_t *p = h->k1ilfd;
    if (p->mt > 0 && h->nthreads > 1)
    {
        _vfft_pool_arm(h->nthreads); //! make sure the plan's workers are running
        if (vfft_ilfd_execute_mt(p, zin, zout, dir == VFFT_BACKWARD))
            return;
    }
    if (dir == VFFT_FORWARD)
        vfft_ilfd_execute_fwd(p, zin, zout);
    else
        vfft_ilfd_execute_bwd(p, zin, zout);
}

/*!
 * @name The executors of 1D complex plans
 *
 * One function for each engine, so that the engine is chosen once, at create, by storing a
 * pointer, and no call branches on it. Each makes the call that _vfft_il_execute makes for
 * its engine, in either placement. They take the plan, the direction and the two buffers,
 * and return 0: none of them declines. _vfft_k1_bind_exec stores one in the plan.
 * @{
 */

//! The one-kernel transform. One transform is one column of the kernel (count = 1) at stride 1.
static int _k1x_mono(struct vfft_plan_s *h, vfft_dir_t dir, const vfft_real *zin, vfft_real *zout)
{
    (dir == VFFT_FORWARD ? h->k1_mono_ilf : h->k1_mono_ilb)(zin, 0, zout, 0, 0, 0, 1, 0, 1, 0, 1);
    return 0;
}
/*! The same for one direction, with no branch on dir: the entries that vfft_execute jumps to
 *  (k1_go). */
static int _k1x_mono_f(struct vfft_plan_s *h, vfft_dir_t dir, const vfft_real *zin, vfft_real *zout)
{
    (void)dir;
    h->k1_mono_ilf(zin, 0, zout, 0, 0, 0, 1, 0, 1, 0, 1);
    return 0;
}
static int _k1x_mono_b(struct vfft_plan_s *h, vfft_dir_t dir, const vfft_real *zin, vfft_real *zout)
{
    (void)dir;
    h->k1_mono_ilb(zin, 0, zout, 0, 0, 0, 1, 0, 1, 0, 1);
    return 0;
}
/*!
 * @brief An out-of-place one-kernel plan called with one buffer.
 *
 * The plan's kernels are declared restrict, or use the output as their work area, so they
 * must not run with zin == zout. Create stores their in-place twins beside them
 * (k1_mono_aliasf, k1_mono_aliasb; il/isa/il_solo_registry.h), and this call runs those.
 */
static int _k1x_mono_alias(struct vfft_plan_s *h, vfft_dir_t dir, const vfft_real *zin, vfft_real *zout)
{
    (dir == VFFT_FORWARD ? h->k1_mono_aliasf : h->k1_mono_aliasb)(zin, 0, zout, 0, 0, 0, 1, 0, 1, 0, 1);
    return 0;
}
/*! The pair. It gets an executor only when its backward transform finds its kernels, so it never
 *  declines. */
static int _k1x_il2p(struct vfft_plan_s *h, vfft_dir_t dir, const vfft_real *zin, vfft_real *zout)
{
    if (dir == VFFT_FORWARD) vfft_il2p_execute_fwd(h->k1il2p, zin, zout);
    else (void)vfft_il2p_execute_bwd(h->k1il2p, zin, zout);
    return 0;
}
//! The three-stage chain.
static int _k1x_il3p(struct vfft_plan_s *h, vfft_dir_t dir, const vfft_real *zin, vfft_real *zout)
{
    if (dir == VFFT_FORWARD) vfft_il3p_execute_fwd(h->k1il3p, zin, zout);
    else vfft_il3p_execute_bwd(h->k1il3p, zin, zout);
    return 0;
}
//! The flat chain.
static int _k1x_ilfd(struct vfft_plan_s *h, vfft_dir_t dir, const vfft_real *zin, vfft_real *zout)
{
    _ilfd_serve(h, dir, zin, zout);
    return 0;
}
/*!
 * @brief Runs ZTURN-T: threaded when the plan has a threaded form, else serial.
 *
 * As for the flat chain, the threaded form may decline and the serial form then serves the
 * call. Both directions, both orders, both placements.
 */
static void _ztt_serve(struct vfft_plan_s *h, vfft_dir_t dir, const vfft_real *zin, vfft_real *zout)
{
    const vfft_ztt_plan_t *p = h->k1ztt;
    if (p->mt > 0 && h->nthreads > 1)
    {
        _vfft_pool_arm(h->nthreads); //! make sure the plan's workers are running
        if (vfft_ztt_execute_mt(p, zin, zout, dir == VFFT_BACKWARD))
            return;
    }
    if (dir == VFFT_FORWARD) vfft_ztt_execute_fwd(p, zin, zout);
    else vfft_ztt_execute_bwd(p, zin, zout);
}
//! ZTURN-T.
static int _k1x_ztt(struct vfft_plan_s *h, vfft_dir_t dir, const vfft_real *zin, vfft_real *zout)
{
    _ztt_serve(h, dir, zin, zout);
    return 0;
}
//! ZCP. A plan for several threads runs on the pool, whose workers are started first.
static int _k1x_zcp(struct vfft_plan_s *h, vfft_dir_t dir, const vfft_real *zin, vfft_real *zout)
{
    if (h->k1zcp->T > 1)
        _vfft_pool_arm(h->k1zcp->T);
    vfft_zcp_plan_execute(h->k1zcp, dir == VFFT_BACKWARD, zin, zout);
    return 0;
}
//! FCP. A plan for several threads runs on the pool, whose workers are started first.
static int _k1x_fcp(struct vfft_plan_s *h, vfft_dir_t dir, const vfft_real *zin, vfft_real *zout)
{
    if (h->k1fcp->T > 1)
        _vfft_pool_arm(h->k1fcp->T);
    vfft_fcp_plan_execute(h->k1fcp, dir == VFFT_BACKWARD, zin, zout);
    return 0;
}
/*! A contiguous batch over ZCP, one transform after another on the calling thread: one call for
 *  all of them. */
static int _k1x_zcp_batch(struct vfft_plan_s *h, vfft_dir_t dir, const vfft_real *zin, vfft_real *zout)
{
    vfft_zcp_plan_execute_batch(h->tcb->k1zcp, dir == VFFT_BACKWARD, zin, zout, h->K);
    return 0;
}
//! The same over FCP.
static int _k1x_fcp_batch(struct vfft_plan_s *h, vfft_dir_t dir, const vfft_real *zin, vfft_real *zout)
{
    vfft_fcp_plan_execute_batch(h->tcb->k1fcp, dir == VFFT_BACKWARD, zin, zout, h->K);
    return 0;
}
//! A lane-major batch over ZCP, as _k1x_zcp.
static int _k1x_zcv(struct vfft_plan_s *h, vfft_dir_t dir, const vfft_real *zin, vfft_real *zout)
{
    if (h->lmz->T > 1)
        _vfft_pool_arm(h->lmz->T);
    vfft_zcv_plan_execute(h->lmz, dir == VFFT_BACKWARD, zin, zout);
    return 0;
}
//! The four-step. Its 2D child plan runs on the plan's workers, so they are started first.
static int _k1x_fs(struct vfft_plan_s *h, vfft_dir_t dir, const vfft_real *zin, vfft_real *zout)
{
    if (h->nthreads > 1)
        _vfft_pool_arm(h->nthreads);
    vfft_k1fs_execute(h->k1fs, dir, zin, zout);
    return 0;
}
/*!
 * @brief Runs the prime engine: threaded when the plan has a threaded form, else serial.
 *
 * The threaded form may decline, and the serial form then serves the call. A plan of the float
 * library has no threaded form of this kind: the serial one uses the threads itself, in its inner
 * plan or in the two passes of a split (il/rank1/il_prime_f32.h). Both directions, both
 * placements: the transform may run with zin == zout.
 */
static void _ilpr_serve(struct vfft_plan_s *h, vfft_dir_t dir, const vfft_real *zin, vfft_real *zout)
{
    const vfft_ilprime_plan_t *p = h->k1ilpr;
    if (p->mt > 0 && h->nthreads > 1)
    {
        _vfft_pool_arm(h->nthreads); //! make sure the plan's workers are running
        if (vfft_ilprime_execute_mt(p, zin, zout, dir == VFFT_BACKWARD))
            return;
    }
    if (dir == VFFT_FORWARD) vfft_ilprime_execute_fwd(p, zin, zout);
    else vfft_ilprime_execute_bwd(p, zin, zout);
}
//! The prime engine.
static int _k1x_ilpr(struct vfft_plan_s *h, vfft_dir_t dir, const vfft_real *zin, vfft_real *zout)
{
    _ilpr_serve(h, dir, zin, zout);
    return 0;
}
//! @}

/*!
 * @brief Execute of a 1D real plan: the execute of the engine that the plan holds.
 *
 * A real plan holds one engine, and an engine computes one direction, so the engine is all
 * that is chosen here. Nothing here starts the pool, on purpose. A real plan on a complex one
 * of half its length also runs as a clone of a batch, on a pool thread, where it must not
 * use the pool. The engines that thread start their workers themselves.
 *
 * @param h    the plan
 * @param dir  not read: an R2C plan computes forward, a C2R plan backward
 * @param sre  the source
 * @param sim  not read
 * @param dre  the destination
 * @param dim  not read
 */
static void _vfft_real_execute_il(vfft_plan h, vfft_dir_t dir, vfft_real *sre, vfft_real *sim, vfft_real *dre, vfft_real *dim)
{
    (void)dir; (void)sim; (void)dim;
    if (h->zrm)      { _exec_zrm(h, sre, dre);  return; } //! the one-kernel real transform
    if (h->zfsr)     { _exec_zfsr(h, sre, dre); return; } //! the real four-step
    if (h->zrf)      { _exec_zrf(h, sre, dre);  return; } //! the real flat chain
    if (h->zrb)      { _exec_zrb(h, sre, dre);  return; } //! the real Bluestein
    if (h->zttr)     { _exec_zttr(h, sre, dre); return; } //! the real ZTURN-T
    if (h->zrp)      { _exec_zrp(h, sre, dre);  return; } //! the real pair
    if (h->zr2c_kid) { _exec_zr2c(h, sre, dre); return; } //! a complex transform of half the length between two folds
    _vfft_warn("vfft_execute: %s N=%d: no interleaved real engine is bound to this plan (internal)",
               _vfft_tname(h->transform), h->N);
}
/*!
 * @name The executors of 1D real plans
 *
 * An engine that runs serially gets its own execute as executor, so a call reaches the
 * kernels with no branch on the way. An engine that may thread goes through its _exec_
 * function, which starts the workers. All return 0.
 * @{
 */

//! Any real engine, through _vfft_real_execute_il.
static int _k1x_real(struct vfft_plan_s *h, vfft_dir_t dir, const vfft_real *zin, vfft_real *zout)
{
    _vfft_real_execute_il(h, dir, (vfft_real *)zin, NULL, zout, NULL);
    return 0;
}
//! The one-kernel real transform: the kernel call itself.
static int _k1x_zrm(struct vfft_plan_s *h, vfft_dir_t dir, const vfft_real *zin, vfft_real *zout)
{
    (void)dir; //! the kernel computes the plan's one direction
    vfft_zrm_execute(h->zrm, zin, zout);
    return 0;
}
//! The real flat chain, R2C.
static int _k1x_zrf_fwd(struct vfft_plan_s *h, vfft_dir_t dir, const vfft_real *zin, vfft_real *zout)
{
    (void)dir;
    vfft_zrf_execute_fwd(h->zrf, zin, zout);
    return 0;
}
//! The real flat chain, C2R.
static int _k1x_zrf_bwd(struct vfft_plan_s *h, vfft_dir_t dir, const vfft_real *zin, vfft_real *zout)
{
    (void)dir;
    vfft_zrf_execute_bwd(h->zrf, zin, zout);
    return 0;
}
//! The real Bluestein, R2C.
static int _k1x_zrb_fwd(struct vfft_plan_s *h, vfft_dir_t dir, const vfft_real *zin, vfft_real *zout)
{
    (void)dir;
    vfft_zrb_execute_fwd(h->zrb, zin, zout);
    return 0;
}
//! The real Bluestein, C2R.
static int _k1x_zrb_bwd(struct vfft_plan_s *h, vfft_dir_t dir, const vfft_real *zin, vfft_real *zout)
{
    (void)dir;
    vfft_zrb_execute_bwd(h->zrb, zin, zout);
    return 0;
}
/*! The real four-step. Its execute starts the workers itself when it threads, as do the three
 *  below. */
static int _k1x_zfsr(struct vfft_plan_s *h, vfft_dir_t dir, const vfft_real *zin, vfft_real *zout)
{
    (void)dir;
    _exec_zfsr(h, zin, zout);
    return 0;
}
//! The real ZTURN-T.
static int _k1x_zttr(struct vfft_plan_s *h, vfft_dir_t dir, const vfft_real *zin, vfft_real *zout)
{
    (void)dir;
    _exec_zttr(h, zin, zout);
    return 0;
}
//! The real pair.
static int _k1x_zrp(struct vfft_plan_s *h, vfft_dir_t dir, const vfft_real *zin, vfft_real *zout)
{
    (void)dir;
    _exec_zrp(h, zin, zout);
    return 0;
}
//! The real transform on a complex one of half its length.
static int _k1x_zr2c(struct vfft_plan_s *h, vfft_dir_t dir, const vfft_real *zin, vfft_real *zout)
{
    (void)dir;
    _exec_zr2c(h, zin, zout);
    return 0;
}
//! @}

/*!
 * @brief Gives vfft_execute its direct entries (k1_go) for a plan whose executor never declines.
 *
 * vfft_execute jumps to k1_go and does not test what comes back, so only an executor that
 * always completes the call may stand there. The one-kernel transform gets an entry for each
 * direction, which saves the branch on dir, and so do ZCP and FCP where a function runs the
 * whole transform. A real plan computes one direction: its other
 * entry stays NULL, so a call in the wrong direction leaves the fast path and is refused,
 * with the reason, by the general path.
 *
 * @param h  the plan, with k1_exec set
 * @return the plan
 */
static vfft_plan _k1_bind_go(struct vfft_plan_s *h)
{
    h->k1_go[VFFT_FORWARD] = h->transform == VFFT_C2R ? NULL
                           : h->k1_exec == _k1x_mono ? _k1x_mono_f : h->k1_exec;
    h->k1_go[VFFT_BACKWARD] = h->transform == VFFT_R2C ? NULL
                            : h->k1_exec == _k1x_mono ? _k1x_mono_b : h->k1_exec;
    if (h->k1zcp && vfft_zcp_plan_entry(h->k1zcp, 0))
    {
        h->k1_go[VFFT_FORWARD] = vfft_zcp_plan_entry(h->k1zcp, 0);
        h->k1_go[VFFT_BACKWARD] = vfft_zcp_plan_entry(h->k1zcp, 1);
    }
    if (h->k1fcp && h->k1fcp->whole[0])
    {
        h->k1_go[VFFT_FORWARD] = (vfft_zcp_entry_fn)h->k1fcp->whole[0];
        h->k1_go[VFFT_BACKWARD] = (vfft_zcp_entry_fn)h->k1fcp->whole[1];
    }
    return (vfft_plan)h;
}
/*!
 * @brief Stores the executor of a 1D interleaved real plan.
 *
 * Which executor fits depends on whether the engine threads, so this runs at create and
 * again when a clone of a batch is switched to its serial form (_tc_slab_role, vfft.c). A
 * serial engine gets its own execute. An engine that may thread goes through
 * _vfft_real_execute_il, whose engines start their workers. A batch wrapper and a plan of
 * rank 2 or more get no executor here.
 *
 * @param hp  the plan; NULL passes through
 * @return hp
 */
static vfft_plan _vfft_real_bind_exec(vfft_plan hp)
{
    struct vfft_plan_s *h = (struct vfft_plan_s *)hp;
    if (!h) return hp;
    h->k1_exec = NULL;
    h->k1_go[VFFT_FORWARD] = h->k1_go[VFFT_BACKWARD] = NULL;
    if (h->transform != VFFT_R2C && h->transform != VFFT_C2R) return hp;
    if (h->layout != (int)VFI_LAYOUT_IL) return hp;
    if (h->zrm)
    {
        h->k1_exec = _k1x_zrm;
        return _k1_bind_go(h);
    }
    /* One transform, serial: the engine's execute. A batch and a threaded form take the general
     * executor. */
    if (h->zrb && h->K == 1 && !h->zrb->mt)
    {
        h->k1_exec = h->transform == VFFT_R2C ? _k1x_zrb_fwd : _k1x_zrb_bwd;
        return _k1_bind_go(h);
    }
    //! Serial: the engine's execute. A threaded form takes the general executor.
    if (h->zrf && !h->zrf->mt)
    {
        h->k1_exec = h->transform == VFFT_R2C ? _k1x_zrf_fwd : _k1x_zrf_bwd;
        return _k1_bind_go(h);
    }
    //! One transform, not a batch: the engine's execute, in the order of _vfft_real_execute_il.
    if (!h->pq_inner && !h->tcb && h->N2 == 0 && h->K == 1)
    {
        if (h->zfsr) { h->k1_exec = _k1x_zfsr; return _k1_bind_go(h); }
        if (h->zttr) { h->k1_exec = _k1x_zttr; return _k1_bind_go(h); }
        if (h->zrp) { h->k1_exec = _k1x_zrp; return _k1_bind_go(h); }
        if (h->zr2c_kid) { h->k1_exec = _k1x_zr2c; return _k1_bind_go(h); }
    }
    if (!h->pq_inner && !h->tcb && h->N2 == 0)
    {
        h->k1_exec = _k1x_real;
        return _k1_bind_go(h);
    }
    return hp;
}

/*!
 * @name The executors of a 2D plan that never forks
 *
 * On a small plane, the checks and the dispatch of the general path cost as much as the two
 * passes. These run the row pass and the column pass directly, as _vfft_il_execute runs them
 * and in its order. The real ones return nonzero to decline a call whose buffers do not fit
 * the plan's placement; the general path then serves or refuses it.
 * @{
 */

//! R2C: the row pass, then the column pass.
static int _k2x_il2d_r2c(struct vfft_plan_s *h, vfft_dir_t dir, const vfft_real *zin, vfft_real *zout)
{
    (void)dir;    //! R2C computes the forward transform, whatever dir says
    if ((zin == (const vfft_real *)zout) != (h->il2d_ip != 0))
        return 1; //! one buffer on an out-of-place plan, or two on an in-place one: declined
    _il2d_real_rows_fwd(h, zin, zout);
    _il2d_real_cols(h, zout, zout, /*reverse=*/0);
    return 0;
}
/*!
 * @brief R2C as two kernel calls: the kernel of all the rows, then the kernel of the column pass.
 *
 * Each pass is one kernel here, so the layers that choose among the forms of a pass are
 * skipped. It serves a plan whose measurement found neither kernel sensitive to the
 * alignment of the stack. In place, the rows kernel works on the one plane at its padded
 * pitch.
 */
static int _k2x_il2d_r2c_2k(struct vfft_plan_s *h, vfft_dir_t dir, const vfft_real *zin, vfft_real *zout)
{
    //! The row pitch of the half spectrum: N2/2 + 1, or the plane's own pitch in place.
    const size_t rn = h->il2d_col.rn;
    (void)dir;
    if ((zin == (const vfft_real *)zout) != (h->il2d_ip != 0))
        return 1;
    h->il2d_rx_lm(zin, NULL, zout, NULL, NULL, NULL, _il2d_rp(h), 0, rn, 0, (size_t)h->N);
    h->il2d_cx_leaf(zout, NULL, zout, NULL, NULL, NULL, rn, 0, rn, 0, rn);
    return 0;
}
//! C2R: the column pass, then the rows.
static int _k2x_il2d_c2r(struct vfft_plan_s *h, vfft_dir_t dir, const vfft_real *zin, vfft_real *zout)
{
    (void)dir;                                  //! C2R computes the backward transform, without the 1/N
    if ((zin == (const vfft_real *)zout) != (h->il2d_ip != 0))
        return 1;                               //! the buffers do not fit the plan's placement: declined
    _il2d_c2r_whole(h, (vfft_real *)zin, zout); //! the column pass, then the rows (il/rank2/il2d_tier.h)
    return 0;
}
/*!
 * @brief C2R as two kernel calls.
 *
 * The backward column kernel writes into the plan's work plane, which keeps the caller's
 * spectrum intact, and the backward rows kernel reads from there.
 */
static int _k2x_il2d_c2r_2k(struct vfft_plan_s *h, vfft_dir_t dir, const vfft_real *zin, vfft_real *zout)
{
    const size_t rn2 = (size_t)h->N2, hp1 = rn2 / 2 + 1;
    (void)dir;
    if (zin == (const vfft_real *)zout)
        return 1;
    //! The work plane, at its own row pitch.
    h->il2d_cx_leaf(zin, NULL, h->il2d_rscr, NULL, NULL, NULL, hp1, 0, h->il2d_rscr_P, 0, hp1);
    h->il2d_rx_lm(h->il2d_rscr, NULL, zout, NULL, NULL, NULL, h->il2d_rscr_P, 0, rn2, 0, (size_t)h->N);
    return 0;
}
/*!
 * @brief The C2R that overwrites its input.
 *
 * Working inside the caller's spectrum saves the work plane and the memory traffic of
 * filling it, so a plan that may overwrite its input (destroy_input) runs the backward
 * column pass in place there, as one kernel, and the rows from it. Afterwards the caller's
 * spectrum holds the result of the column pass.
 */
static int _k2x_il2d_c2r_d(struct vfft_plan_s *h, vfft_dir_t dir, const vfft_real *zin, vfft_real *zout)
{
    (void)dir;
    if ((zin == (const vfft_real *)zout) != (h->il2d_ip != 0))
        return 1;
    _il2d_cxd_cols(h, (vfft_real *)zin);
    _il2d_real_rows_bwd(h, zin, zout); //! in place, each row is read before it is written
    return 0;
}
//! Its two-kernel form: the in-place column kernel, then the backward rows kernel.
static int _k2x_il2d_c2r_d2k(struct vfft_plan_s *h, vfft_dir_t dir, const vfft_real *zin, vfft_real *zout)
{
    const size_t rn2 = (size_t)h->N2, hp1 = rn2 / 2 + 1;
    (void)dir;
    if (zin == (const vfft_real *)zout)
        return 1;
    h->il2d_cxd_leaf(zin, NULL, (vfft_real *)zin, NULL, NULL, NULL, hp1, 0, hp1, 0, hp1);
    h->il2d_rx_lm(zin, NULL, zout, NULL, NULL, NULL, hp1, 0, rn2, 0, (size_t)h->N);
    return 0;
}
/*!
 * @brief R2C as two kernel calls, each at the stack alignment that was measured for it.
 *
 * A kernel that spills vectors to the stack runs faster or slower depending on where its
 * frame lands. Where the measurement at create found one alignment faster, the kernel is
 * entered through a wrapper that sets the stack as it was measured (_il2d_rowx_call). A
 * kernel that runs equally at any alignment is called directly. The calls and their results
 * are those of the general path.
 */
static int _k2x_il2d_r2c_2ks(struct vfft_plan_s *h, vfft_dir_t dir, const vfft_real *zin, vfft_real *zout)
{
    //! The row pitch of the half spectrum: N2/2 + 1, or the plane's own pitch in place.
    const size_t rn = h->il2d_col.rn;
    (void)dir;
    if ((zin == (const vfft_real *)zout) != (h->il2d_ip != 0))
        return 1;
    if (h->il2d_rx_stk < 0)
        h->il2d_rx_lm(zin, NULL, zout, NULL, NULL, NULL, _il2d_rp(h), 0, rn, 0, (size_t)h->N);
    else
        _il2d_rowx_call(_il2d_rowx_body, h, zin, zout, h->il2d_rx_stk);
    if (h->il2d_cx_stk < 0)
        h->il2d_cx_leaf(zout, NULL, zout, NULL, NULL, NULL, rn, 0, rn, 0, rn);
    else
        _il2d_rowx_call(_il2d_colx_body, h, zout, zout, h->il2d_cx_stk);
    return 0;
}
//! The same for C2R.
static int _k2x_il2d_c2r_2ks(struct vfft_plan_s *h, vfft_dir_t dir, const vfft_real *zin, vfft_real *zout)
{
    const size_t rn2 = (size_t)h->N2, hp1 = rn2 / 2 + 1;
    (void)dir;
    if (zin == (const vfft_real *)zout)
        return 1;
    if (h->il2d_cx_stk < 0)
        h->il2d_cx_leaf(zin, NULL, h->il2d_rscr, NULL, NULL, NULL, hp1, 0, h->il2d_rscr_P, 0, hp1);
    else
        _il2d_rowx_call(_il2d_colx_body_bwd, h, zin, h->il2d_rscr, h->il2d_cx_stk);
    if (h->il2d_rx_stk < 0)
        h->il2d_rx_lm(h->il2d_rscr, NULL, zout, NULL, NULL, NULL, h->il2d_rscr_P, 0, rn2, 0, (size_t)h->N);
    else
        _il2d_rowx_call(_il2d_rowx_body_bwd, h, h->il2d_rscr, zout, h->il2d_rx_stk);
    return 0;
}
//! The same for the C2R that overwrites its input.
static int _k2x_il2d_c2r_d2ks(struct vfft_plan_s *h, vfft_dir_t dir, const vfft_real *zin, vfft_real *zout)
{
    const size_t rn2 = (size_t)h->N2, hp1 = rn2 / 2 + 1;
    (void)dir;
    if (zin == (const vfft_real *)zout)
        return 1;
    if (h->il2d_cxd_stk < 0)
        h->il2d_cxd_leaf(zin, NULL, (vfft_real *)zin, NULL, NULL, NULL, hp1, 0, hp1, 0, hp1);
    else
        _il2d_rowx_call(_il2d_cxd_body, h, zin, (vfft_real *)zin, h->il2d_cxd_stk);
    if (h->il2d_rx_stk < 0)
        h->il2d_rx_lm(zin, NULL, zout, NULL, NULL, NULL, hp1, 0, rn2, 0, (size_t)h->N);
    else
        _il2d_rowx_call(_il2d_rowx_body_bwd, h, zin, zout, h->il2d_rx_stk);
    return 0;
}
//! Defined in il/rank1/lm_batch_il.h.
static int _lm_exec(struct vfft_plan_s *h, vfft_dir_t dir, const vfft_real *zin, vfft_real *zout);
//! Defined in il/rank2/lm_batch2d_il.h.
static int _lm2d_exec(struct vfft_plan_s *h, vfft_dir_t dir, const vfft_real *zin, vfft_real *zout);
/*!
 * @name The executors of complex plans of rank 2 and above that never fork
 *
 * _vfft_k1_bind_exec stores them where VFFT_POLICY_IL_ND_EXEC says so.
 * @{
 */
/*! The skewed form with a row kernel: two kernel calls, the calls of _il2d_csk_exec. The column
 *  kernel reads the whole plane into the scratch before a row is written, so out may equal in. */
static int _k2x_il2d_c2c_2kf(struct vfft_plan_s *h, vfft_dir_t dir, const vfft_real *zin, vfft_real *zout)
{
    const size_t rn = (size_t)h->N2, P = VFFT_IL2D_CSK_PITCH(rn);
    vfft_real *T = h->il2d_csk_scr;
    (void)dir;
    h->il2d_csk_f(zin, NULL, T, NULL, NULL, NULL, rn, 0, P, 0, rn);
    h->il2d_rowb_f(T, NULL, zout, NULL, NULL, NULL, 1, P, 1, rn, (size_t)h->N);
    return 0;
}
//! The same, backward.
static int _k2x_il2d_c2c_2kb(struct vfft_plan_s *h, vfft_dir_t dir, const vfft_real *zin, vfft_real *zout)
{
    const size_t rn = (size_t)h->N2, P = VFFT_IL2D_CSK_PITCH(rn);
    vfft_real *T = h->il2d_csk_scr;
    (void)dir;
    h->il2d_csk_b(zin, NULL, T, NULL, NULL, NULL, rn, 0, P, 0, rn);
    h->il2d_rowb_b(T, NULL, zout, NULL, NULL, NULL, 1, P, 1, rn, (size_t)h->N);
    return 0;
}
//! The same for either direction.
static int _k2x_il2d_c2c_2k(struct vfft_plan_s *h, vfft_dir_t dir, const vfft_real *zin, vfft_real *zout)
{
    return dir == VFFT_FORWARD ? _k2x_il2d_c2c_2kf(h, dir, zin, zout) : _k2x_il2d_c2c_2kb(h, dir, zin, zout);
}
//! The plan that runs its rows first, each to its scrambled place (il/rank2/il2d_srow.h).
static int _k2x_il2d_srow(struct vfft_plan_s *h, vfft_dir_t dir, const vfft_real *zin, vfft_real *zout)
{
    _il2d_srow_exec(h, dir, zin, zout);
    return 0;
}
//! Defined below.
static int _k2x_il2d_c2c(struct vfft_plan_s *h, vfft_dir_t dir, const vfft_real *zin, vfft_real *zout);
//! Rank 3 to 7: the serial walk of the plan.
static int _k3x_ilnd_c2c(struct vfft_plan_s *h, vfft_dir_t dir, const vfft_real *zin, vfft_real *zout)
{
    _ilnd_execute_st(h->ilnd, dir, zin, zout);
    return 0;
}
//! Rank 3 to 7: the walk of il/rank2/il2d_srow.h along the first axis.
static int _k3x_ilnd_srow(struct vfft_plan_s *h, vfft_dir_t dir, const vfft_real *zin, vfft_real *zout)
{
    _il2d_srow_exec(h->ilnd->as2d, dir, zin, zout);
    return 0;
}
//! @}
/*!
 * @brief Tells whether the stored executor of a plan runs on the calling thread alone.
 *
 * A plan created for several threads often runs on one: its engine has no threaded form, or the
 * planner found one thread faster. Its execute needs no pin for the calling thread
 * (_vfft_k1_go_mt, vfft_api.h), and setting and clearing the pin takes as long as a transform
 * of 8 points. An executor that is not named here may fork, and keeps the pin.
 *
 * @param h  the plan, with its executor stored
 * @return 1 when an execute of the plan never hands out work; 0 when it may
 */
static int _k1_exec_never_forks(const struct vfft_plan_s *h)
{
    if (h->lmz)
        return h->lmz->T <= 1;
    if (h->lm) //! a lane-major batch: the 1D passes hand out work only where the plan chose the threaded pass
        return h->N2 == 0 && !h->il2d_col.colmt;
    //! Bound only where the plan never forks.
    if (VFFT_POLICY_IL_ND_EXEC && (h->k1_exec == _k2x_il2d_c2c_2k || h->k1_exec == _k2x_il2d_c2c ||
                                   h->k1_exec == _k2x_il2d_srow || h->k1_exec == _k3x_ilnd_c2c ||
                                   h->k1_exec == _k3x_ilnd_srow))
        return 1;
    if (h->k1zcp)
        return h->k1zcp->T <= 1;
    if (h->k1fcp)
        return h->k1fcp->T <= 1;
    if (h->k1_exec == _k1x_zcp_batch || h->k1_exec == _k1x_fcp_batch) //! bound only where the batch runs serially
        return 1;
    //! The engines without a threaded form, and those that are bound here only in their serial form.
    if (h->k1_exec == _k1x_mono || h->k1_exec == _k1x_il2p || h->k1_exec == _k1x_il3p ||
        h->k1_exec == _k1x_zrm || h->k1_exec == _k1x_zrp ||
        h->k1_exec == _k1x_zrf_fwd || h->k1_exec == _k1x_zrf_bwd)
        return 1;
    if (h->k1_exec == _k1x_zrb_fwd || h->k1_exec == _k1x_zrb_bwd)
        return !_ilprime_inner_threads(&h->zrb->inner); //! a four-step inside may thread
    //! The engines that thread where their threaded form was chosen.
    if (h->k1_exec == _k1x_ztt)
        return h->k1ztt->mt <= 0;
    if (h->k1_exec == _k1x_ilfd)
        return h->k1ilfd->mt <= 0;
    if (h->k1_exec == _k1x_ilpr)
        return h->k1ilpr->mt <= 0 && !_ilprime_inner_threads(&h->k1ilpr->inner);
    if (h->k1_exec == _k1x_zttr)
        return h->zttr->mt <= 0;
    if (h->k1_exec == _k1x_zr2c)
        return !h->zr2c_fold_mt && !_zr2c_kid_threaded(h->zr2c_kid);
#ifndef VFFT_FLOAT // the float library has no real-to-real transforms
    //! A real-to-real transform is as serial as the transforms inside it: its own passes do not thread.
    if (h->dst)
        return (!h->dst->r2c || _k1_exec_never_forks(h->dst->r2c)) &&
               (!h->dst->c2r || _k1_exec_never_forks(h->dst->c2r));
    if (h->type1)
        return !h->type1->r2c || _k1_exec_never_forks(h->type1->r2c);
    if (h->type4)
        return !h->type4->fft || _k1_exec_never_forks(h->type4->fft);
#endif
    return 0;
}
//! Defined below.
static void _vfft_il_execute(vfft_plan h, vfft_dir_t dir, vfft_real *sre, vfft_real *sim, vfft_real *dre, vfft_real *dim);
/*!
 * @brief The 2D complex plan on one thread.
 *
 * Its walk in _vfft_il_execute never declines, so vfft_execute may enter it directly and
 * skip the checks of the general path, which cost as much as the kernels of a small plane.
 */
static int _k2x_il2d_c2c(struct vfft_plan_s *h, vfft_dir_t dir, const vfft_real *zin, vfft_real *zout)
{
    _vfft_il_execute((vfft_plan)h, dir, (vfft_real *)zin, NULL, zout, NULL);
    return 0;
}
//! @}

/*!
 * @brief Tells whether a 2D real plan created for several threads never forks.
 *
 * Such a plan runs its column pass serially and its row pass on one thread, because that was
 * measured faster than threading them. Its execute is then that of a one-thread plan, so it
 * may take the same executor and skip the general path.
 *
 * @param h  the plan
 * @return 1 when no pass of the plan forks
 */
static int _il2d_real_never_forks(const struct vfft_plan_s *h)
{
    if (h->il2d_col.colmt)
        return 0;
    if (h->il2d_rx_on && (h->il2d_rx_lm || h->il2d_rx_eng))
        return _il2d_rowx_T(h) <= 1;
    if (h->il2d_rx_w1 || h->il2d_oddn2)
        return 1;
    return !(h->il2d_row && h->il2d_row->tcb && h->il2d_row->tc_mt);
}
/*!
 * @brief Stores the executor of an interleaved plan, where it has one.
 *
 * Choosing the executor here, once, on the way out of the interleaved create (vfft.c), is
 * what lets an execute run with no branch on the kind of plan.
 * @verbatim
 *   a lane-major batch                 its column pass or its ZCP plan, both directions
 *   a 2D real plan that never forks    the two passes, in the form the plan was built for
 *   a 2D complex plan on one thread    its walk; the float library: two kernel calls, for the
 *                                      skewed form with a row kernel
 *   rank 3 to 7 on one thread          its serial walk, in the float library
 *   one 1D complex transform           its engine
 *   a contiguous batch of them         its loop, where the engine is ZCP or FCP and the loop is serial
 * @endverbatim
 * Every other plan keeps the general path: the other contiguous batches, a batch of planes, and
 * the plans of rank 2 and above that thread. k1_go, the entry that vfft_execute jumps to, is set
 * only where the executor never declines. The 2D real executors decline a call whose buffers
 * do not fit the plan's placement.
 *
 * @param hp  the plan; NULL passes through
 * @return hp
 */
static vfft_plan _vfft_k1_bind_exec(vfft_plan hp)
{
    struct vfft_plan_s *h = (struct vfft_plan_s *)hp;
    if (!h) return hp;
    h->k1_exec = NULL;
    h->k1_alias = NULL;
    h->k1_go[VFFT_FORWARD] = h->k1_go[VFFT_BACKWARD] = NULL;
    //! A lane-major batch: its column pass, both directions. It never declines.
    if (h->lm)
    {
        h->k1_exec = h->lmz ? _k1x_zcv : h->N2 > 0 ? _lm2d_exec : _lm_exec;
        h->k1_go[VFFT_FORWARD] = h->k1_go[VFFT_BACKWARD] = h->k1_exec;
        return hp;
    }
    //! The forms with a walk of their own take the general path.
    if ((h->transform == VFFT_R2C || h->transform == VFFT_C2R) &&
        h->layout == (int)VFI_LAYOUT_IL && h->N2 > 0 && h->il2d_row &&
        !h->pq_inner && !h->tcb && !h->ilnd && !h->ilndr &&
        (h->nthreads <= 1 || _il2d_real_never_forks(h)) &&         //! one thread, or a plan that never forks
        !h->il2d_col.colmt && !h->il2d_rax_on && !h->il2d_tf_on && !h->il2d_rcsk_on)
    {
        const int any2 = h->il2d_rx_stk < 0 && h->il2d_cx_stk < 0; //! both kernels run at any alignment of the stack
        h->k1_exec = h->transform == VFFT_R2C ? _k2x_il2d_r2c : _k2x_il2d_c2r;
        //! Several threads: the two passes only; the kernel forms below are for one thread.
        if (h->nthreads > 1)
            return hp;
        if (h->transform == VFFT_R2C && h->il2d_rx_on && h->il2d_rx_lm &&
            h->il2d_cx_on && h->il2d_cx_leaf && !h->il2d_cx_perk)
            h->k1_exec = any2 ? _k2x_il2d_r2c_2k : _k2x_il2d_r2c_2ks;
        /* In place keeps _k2x_il2d_c2r: the pitches of the two-kernel form are those of an out-of-
         * place plan. */
        if (h->transform == VFFT_C2R && h->il2d_rx_on && h->il2d_rx_lm && !h->il2d_ip &&
            h->il2d_cx_on && h->il2d_cx_leaf && !h->il2d_cx_perk)
            h->k1_exec = any2 ? _k2x_il2d_c2r_2k : _k2x_il2d_c2r_2ks;
        if (h->transform == VFFT_C2R && h->il2d_cxd_on && h->il2d_cxd_leaf)
            h->k1_exec = !(h->il2d_rx_on && h->il2d_rx_lm) ? _k2x_il2d_c2r_d
                       : (h->il2d_rx_stk < 0 && h->il2d_cxd_stk < 0) ? _k2x_il2d_c2r_d2k : _k2x_il2d_c2r_d2ks;
        return hp;
    }
    /* The walk that runs the rows first, each to its scrambled place. Where it hands out work, the
     * plan keeps the general path. The forms below are not its own: their scratch is freed. */
    if (h->il2d_srow && !h->pq_inner && !h->tcb && !h->ilnd && !h->ilndr)
    {
        if (h->nthreads <= 1 || !h->il2d_srow->mt)
        {
            h->k1_exec = _k2x_il2d_srow;
            h->k1_go[VFFT_FORWARD] = h->k1_go[VFFT_BACKWARD] = _k2x_il2d_srow;
        }
        return hp;
    }
    /* The skewed form with a row kernel, where no pass hands out work: its two kernel calls. The
     * child of a four-step twists its rows, and keeps the walk. */
    if (VFFT_POLICY_IL_ND_EXEC && h->transform == VFFT_C2C && h->layout == (int)VFI_LAYOUT_IL && h->N2 > 0 &&
        h->il2d_row && !h->pq_inner && !h->tcb && !h->ilnd && !h->ilndr && (h->nthreads <= 1 || !h->il2d_col.colmt) &&
        h->il2d_csk && !h->il2d_turn && h->il2d_rowb && !h->il2d_rowb2 && !h->il2d_fs_tw)
    {
        h->k1_exec = _k2x_il2d_c2c_2k;
        h->k1_go[VFFT_FORWARD] = _k2x_il2d_c2c_2kf;
        h->k1_go[VFFT_BACKWARD] = _k2x_il2d_c2c_2kb;
        return hp;
    }
    /* A 2D complex plan on one thread, and in float one for several threads that was measured to be
     * faster on one: its walk, both directions. A threaded plan keeps the general path. */
    if (h->transform == VFFT_C2C && h->layout == (int)VFI_LAYOUT_IL && h->N2 > 0 && h->il2d_row &&
        !h->pq_inner && !h->tcb && !h->ilnd && !h->ilndr &&
        (h->nthreads <= 1 || (VFFT_POLICY_IL_ND_EXEC && !h->il2d_col.colmt)))
    {
        h->k1_exec = _k2x_il2d_c2c;
        h->k1_go[VFFT_FORWARD] = h->k1_go[VFFT_BACKWARD] = _k2x_il2d_c2c;
        return hp;
    }
    if (h->transform != VFFT_C2C || h->layout != (int)VFI_LAYOUT_IL) return hp;
    /* Rank 3 to 7 on one thread, or where one thread was measured to be faster: the serial walk,
     * both directions. */
    if (VFFT_POLICY_IL_ND_EXEC && h->ilnd && !h->pq_inner && !h->tcb && (h->nthreads <= 1 || h->ilnd->mt <= 0))
    {
        h->k1_exec = _ilnd_walk(h->ilnd) ? _k3x_ilnd_srow : _k3x_ilnd_c2c;
        h->k1_go[VFFT_FORWARD] = h->k1_go[VFFT_BACKWARD] = h->k1_exec;
        return hp;
    }
    if (h->tcb && h->tcb->k1zcp && h->tcb->k1zcp->T <= 1 && !h->tc_mt)
    {
        h->k1_exec = _k1x_zcp_batch;
        h->k1_go[VFFT_FORWARD] = h->k1_go[VFFT_BACKWARD] = _k1x_zcp_batch;
        return hp;
    }
    if (h->tcb && h->tcb->k1fcp && h->tcb->k1fcp->T <= 1 && !h->tc_mt)
    {
        h->k1_exec = _k1x_fcp_batch;
        h->k1_go[VFFT_FORWARD] = h->k1_go[VFFT_BACKWARD] = _k1x_fcp_batch;
        return hp;
    }
    if (h->K != 1 || h->N2 > 0 || h->tcb || h->pq_inner || h->ilnd) return hp;
    if (h->placement == VFFT_OUTOFPLACE)
    {
        if (!h->k1_on) return hp;
        switch (h->k1_il_route)
        {
        case VFFT_K1_IL_MONO:
            if (h->k1_mono_ilf && h->k1_mono_ilb)
            {
                h->k1_exec = _k1x_mono;
                /* A call with one buffer runs the kernels' in-place twins. A kernel that loads
                 * everything before it stores is its own twin and takes the call as it is. */
                {
                    vfft_oop11_fn af = vfft_k1_mono_il_alias_fn(h->N, h->k1_mono_ilf, 0);
                    vfft_oop11_fn ab = vfft_k1_mono_il_alias_fn(h->N, h->k1_mono_ilf, 1);
                    if (af && ab && af != h->k1_mono_ilf)
                    {
                        h->k1_mono_aliasf = af;
                        h->k1_mono_aliasb = ab;
                        h->k1_alias = _k1x_mono_alias;
                    }
                }
            }
            break;
        case VFFT_K1_IL_2P_PURE: if (h->k1il2p && vfft_il2p_bwd_resolves(h->k1il2p)) h->k1_exec = _k1x_il2p; break;
        case VFFT_K1_IL_CHAIN3:  if (h->k1il3p) h->k1_exec = _k1x_il3p; break;
        case VFFT_K1_IL_FLAT:    if (h->k1ilfd) h->k1_exec = _k1x_ilfd; break;
        case VFFT_K1_IL_ZTT:     if (h->k1ztt)  h->k1_exec = _k1x_ztt;  break;
        case VFFT_K1_IL_ZCP:     if (h->k1zcp)  h->k1_exec = _k1x_zcp;  break;
        case VFFT_K1_IL_FCP:     if (h->k1fcp)  h->k1_exec = _k1x_fcp;  break;
        case VFFT_K1_IL_FS:      if (h->k1fs)   h->k1_exec = _k1x_fs;   break;
        case VFFT_K1_IL_PRIME:   if (h->k1ilpr) h->k1_exec = _k1x_ilpr; break;
        default: break;
        }
        return _k1_bind_go(h);
    }
    if (h->placement != VFFT_INPLACE) return hp;
    if (h->k1_mono_ilf && h->k1_mono_ilb) h->k1_exec = _k1x_mono;
    else if (h->k1il2p) { if (vfft_il2p_bwd_resolves(h->k1il2p)) h->k1_exec = _k1x_il2p; }
    else if (h->k1il3p) h->k1_exec = _k1x_il3p;
    else if (h->k1ilfd) h->k1_exec = _k1x_ilfd;
    else if (h->k1ztt) h->k1_exec = _k1x_ztt;
    else if (h->k1zcp) h->k1_exec = _k1x_zcp;
    else if (h->k1fcp) h->k1_exec = _k1x_fcp;
    else if (h->k1fs) h->k1_exec = _k1x_fs;
    else if (h->k1ilpr) h->k1_exec = _k1x_ilpr;
    return _k1_bind_go(h);
}

/*!
 * @brief The general path of the interleaved layout: execute by the kind of plan.
 *
 * A plan is one kind of thing: a batch wrapper, a plan of rank 2 or more, or one 1D engine.
 * They are tested in that order, because a wrapper also carries the transform and the
 * lengths of what it wraps, and a plan of rank 2 carries a transform that a 1D test would
 * accept. The call was checked against the plan before it came here (vfft_execute.h), so
 * nothing is checked again.
 *
 * @param h    the plan
 * @param dir  the direction
 * @param sre  the source
 * @param sim  not read: an interleaved plan has no second array
 * @param dre  the destination; NULL means in place
 * @param dim  not read
 */
static void _vfft_il_execute(vfft_plan h, vfft_dir_t dir,
                             vfft_real *sre, vfft_real *sim, vfft_real *dre, vfft_real *dim)
{
    (void)sim;
    (void)dim;
    //! A batch of planes or volumes (il/rank2/plane_queue.h).
    if (h->pq_inner)
    {
        _pq_execute(h, dir, sre, dre);
        return;
    }
    /* A contiguous batch: K transforms, each in a block of its own (tcb_sn real values at the
     * source, tcb_dn at the destination). The inner plan holds everything else. */
    if (h->tcb)
        {
        vfft_real *d = dre;
        const size_t sn = h->tcb_sn, dn = h->tcb_dn;
        int T = 1 + h->tcbw_n;
        //! The serial loop or the slabs, as create settled it (tc_mt).
        if (T > 1 && h->tc_mt)
        {
            _vfft_pool_arm(h->nthreads); //! make sure the plan's workers are running
            /* The thread count: the calling thread and the clones built at create, limited by
             * the pool to the workers that are running. */
            T = thread_pool_workers_for(T);
        }
        else
            T = 1;
        if (T > 1)
        {
            /* The slabs. The unit of work is one whole transform, so the K transforms divide
             * among the threads without rounding: every thread takes ceil(K / T) of them,
             * and the last takes what is left. Slot 0 is the calling thread, on the first
             * plan, or on its serial twin tcb0 when the first plan runs a threaded form.
             * Slot t is worker t - 1, on its own clone. */
            const size_t S = (h->K + (size_t)T - 1) / (size_t)T;
            _tc_mt_arg a[THREAD_POOL_MAX_DISPATCH];
            int n = 0;
            for (int t = 0; t < T; t++)
            {
                size_t t0 = (size_t)t * S;
                if (t0 >= h->K)
                    break;
                size_t te = t0 + S;
                if (te > h->K)
                    te = h->K;
                a[n++] = (_tc_mt_arg){t == 0 ? (h->tcb0 ? h->tcb0 : h->tcb) : h->tcbw[t - 1], dir, sre, d,
                                      t0, te - t0, sn, dn};
            }
            thread_pool_run(n, _tc_mt_tramp, a, sizeof a[0]);
            _vfft_tc_mt_dispatch_count += n - 1; //! one for each worker dispatched
            return;
        }
        if (h->tcb->k1zcp && h->tcb->k1zcp->T <= 1)
        {
            _k1x_zcp_batch(h, dir, sre, d);
            return;
        }
        if (h->tcb->k1fcp && h->tcb->k1fcp->T <= 1)
        {
            _k1x_fcp_batch(h, dir, sre, d);
            return;
        }
        /* The batch was called with one buffer over an out-of-place inner plan whose kernels
         * are declared restrict: every transform runs on the in-place kernels (k1_alias). */
        if (sre == d && h->tcb->k1_alias)
        {
            for (size_t t = 0; t < h->K; t++)
                h->tcb->k1_alias(h->tcb, dir, sre + t * sn, d + t * dn);
            return;
        }
        for (size_t t = 0; t < h->K; t++)
            _tc_one(h->tcb, dir, sre + t * sn, d + t * dn);
        return;
    }
    //! Rank 2 and above.
    if (h->N2 > 0)
    {
        _vfft_pool_arm(h->nthreads);
        //! A real plan of rank 3 (il/rank3/fftnd_real_il.h).
        if (h->ilndr)
        {
            vfft_ilndr_execute(h->ilndr, dir, sre, dre);
            return;
        }
        if (h->transform == VFFT_C2C)
        {
            //! A complex plan of rank 3 and above (il/rank3/fftnd_il.h).
            if (h->ilnd)
            {
                if (!dre)
                    dre = sre;
                vfft_ilnd_execute(h->ilnd, dir, sre, dre);
                return;
            }
            if (h->il2d_row)
            {
                /* The 2D complex plan: a pass over the columns, then a 1D transform of every
                 * row by the row plan. The two passes commute, so the backward transform runs
                 * them in the same order, with the backward kernels and the conjugate tables.
                 * Out of place, the first column stage moves the data from the source to the
                 * destination. A column pass of one stage leaves the first axis in natural
                 * order. One of several stages leaves it digit-reversed, which is the
                 * scrambled order. The branches below are the forms of the column pass; a plan
                 * has exactly one of them (il/rank2/il2d_tier.h). */
                const int fwd = (dir == VFFT_FORWARD);
                size_t i, rn = (size_t)h->N2;
                const size_t wc = (h->il2d_col.wc > 0)
                                      ? (size_t)h->il2d_col.wc
                                      : rn;
                if (!dre)
                    dre = sre; //! no destination: in place
                //! Rows first, each to its scrambled place, on one thread or on several.
                if (h->il2d_srow)
                {
                    _il2d_srow_exec(h, dir, sre, dre);
                    return;
                }
                /* The threaded walk of the plan's form, when the plan has one. It returns 0 when
                 * it cannot run, and the serial walk below serves the call. */
                if (h->il2d_col.colmt && h->nthreads > 1 &&
                    _il2d_c2c_mt(h, sre, dre, dir, h->nthreads))
                    return;
                /* The whole plane through the 1D engine: the rows are turned into a scratch
                 * plane, the columns run as its rows, and the result is turned back. */
                if (h->il2d_turn)
                {
                    _il2d_turn_exec(h, dir, sre, dre);
                    return;
                }
                /* The skewed column pass: its one stage writes into a scratch plane with a
                 * skewed row pitch, and the rows run from there into the plane. */
                if (h->il2d_csk)
                {
                    _il2d_csk_exec(h, dir, sre, dre);
                    return;
                }
                /* Rows first: the rows from the source to the destination, then the column pass
                 * in place on the destination, in strips. */
                if (h->il2d_rfw > 0 && !h->il2d_fs_tw)
                {
                    _il2d_rfw_exec(h, dir, sre, dre);
                    return;
                }
                //! A prime N1: the turned column pass, then the rows.
                if (h->il2d_col.blu && h->il2d_col.tpc)
                {
                    _il2d_tpc_cols_range(&h->il2d_col, sre, dre, rn, 0, rn, !fwd);
                    _il2d_rows_exec(h, 0, dir, dre, rn, rn, 0, 1, (size_t)h->N);
                    return;
                }
                /* An N1 without a chain: the column pass by Bluestein's method, then the rows.
                 * The first axis stays in natural order. */
                if (h->il2d_col.blu)
                {
                    _il2d_blu_cols(sre, dre, h->N, rn, h->il2d_col.blu,
                                   h->il2d_col.nst, h->il2d_col.R, h->il2d_col.L,
                                   h->il2d_col.f, h->il2d_col.b, h->il2d_col.tf,
                                   h->il2d_col.tb,
                                   fwd ? h->il2d_col.bluchf
                                       : h->il2d_col.bluchb,
                                   fwd ? h->il2d_col.blukf
                                       : h->il2d_col.blukb,
                                   h->il2d_col.bluscr);
                    _il2d_rows_exec(h, 0, dir, dre, rn, rn, 0, 1, (size_t)h->N);
                    return;
                }
                /* The remaining forms walk a chain of column stages. Two widths are tuned for
                 * each plan: the strip of columns on which all stages run before the next
                 * strip starts (wc), and the band of rows on which the later stages run while
                 * the band is in the cache (wl). Both walks are legal because the columns, and
                 * the blocks of a stage, are independent of each other. */
                if (h->il2d_col.nat && h->il2d_col.wl > 0)
                {
                    /* Natural order with bands. Forward: the first `cut` stages run over the
                     * whole plane, from the source into the scratch plane. Then, band by band
                     * of wl rows: the later stages in place on the band, the last stage's
                     * blocks written to their natural rows of the destination, and, when the
                     * rows are fused (tfuse), the row transforms of those rows while they are
                     * in the cache.
                     *
                     * Backward takes the same walk with the forward kernels where the plan
                     * allows it (_il2d_nat_bwd_fused): the inverse DFT along the columns is
                     * the forward DFT with its output index negated, so the last stage's
                     * blocks go to the rows (N1 - i) mod N1. Otherwise backward mirrors the
                     * walk: band by band the last stage gathers its blocks from the natural
                     * rows and the later stages run reversed, then the first stages run
                     * reversed over the whole plane, and the rows come last.
                     *
                     * The scratch plane has a row pitch of its own (VFFT_IL2D_NAT_PITCH), so
                     * the stage that moves between the caller's plane and the scratch crosses
                     * two pitches. */
                    const int cut = h->il2d_col.cut, nst = h->il2d_col.nst;
                    const int shape_fwd = fwd || _il2d_nat_bwd_fused(h);
                    const int Rl = h->il2d_col.R[nst - 1];
                    const size_t wl = (size_t)h->il2d_col.wl;
                    const size_t np = VFFT_IL2D_NAT_PITCH(rn);
                    vfft_real *scr = h->il2d_col.natscr;
                    vfft_il2p_fn const *fns = shape_fwd ? h->il2d_col.f
                                                        : h->il2d_col.b;
                    vfft_real *const *tabs = shape_fwd ? h->il2d_col.tf
                                                    : h->il2d_col.tb;
                    size_t b0;
                    if (shape_fwd)
                    {
                        _il2d_col_stages_x(sre, rn, scr, np, h->N, rn, 0, cut,
                                           h->il2d_col.R, h->il2d_col.L, fns, tabs, 0);
                        for (b0 = 0; b0 < (size_t)h->N; b0 += wl)
                        {
                            const size_t blo = b0 / (size_t)Rl;
                            const size_t bhi = (b0 + wl) / (size_t)Rl;
                            if (cut > 0)
                                _il2d_col_stages2(scr + 2 * b0 * np, scr + 2 * b0 * np, (int)wl, np, rn,
                                                  cut, nst - 1, h->il2d_col.R, h->il2d_col.L, fns, tabs, 0);
                            else
                                _il2d_col_stages_x(sre + 2 * b0 * rn, rn, scr + 2 * b0 * np, np, (int)wl, rn,
                                                   cut, nst - 1, h->il2d_col.R, h->il2d_col.L, fns, tabs, 0);
                            (void)_il2d_nat_leaf_blocks(h, 0, dir, scr, dre, blo, bhi,
                                                        fwd ? h->il2d_col.tfuse : 1, np);
                        }
                        if (fwd && !h->il2d_col.tfuse)
                            _il2d_rows_exec(h, 0, dir, dre, rn, rn, 0, 1, (size_t)h->N);
                        return;
                    }
                    for (b0 = 0; b0 < (size_t)h->N; b0 += wl)
                    {
                        const size_t blo = b0 / (size_t)Rl;
                        const size_t bhi = (b0 + wl) / (size_t)Rl;
                        (void)_il2d_nat_leaf_blocks(h, 0, dir, sre, scr, blo, bhi, 0, np);
                        if (cut > 0) //! the later stages, reversed, in place on the scratch
                            _il2d_col_stages2(scr + 2 * b0 * np, scr + 2 * b0 * np, (int)wl, np, rn,
                                              cut, nst - 1, h->il2d_col.R, h->il2d_col.L, fns, tabs, 1);
                        /* No stage runs over the whole plane: this run moves the band into the
                         * destination. */
                        else
                            _il2d_col_stages_x(scr + 2 * b0 * np, np, dre + 2 * b0 * rn, rn, (int)wl, rn,
                                               cut, nst - 1, h->il2d_col.R, h->il2d_col.L, fns, tabs, 1);
                    }
                    _il2d_col_stages_x(scr, np, dre, rn, h->N, rn, 0, cut,
                                       h->il2d_col.R, h->il2d_col.L, fns, tabs, 1);
                    _il2d_rows_exec(h, 0, dir, dre, rn, rn, 0, 1, (size_t)h->N);
                    return;
                }
                if (h->il2d_col.wl > 0)
                {
                    /* Scrambled order with bands. Forward: the first `cut` stages over the
                     * whole plane, then band by band of wl rows the later stages and, when
                     * the rows are fused, the row transforms of that band. Backward: band by
                     * band the later stages reversed and the rows, then the first stages
                     * reversed over the whole plane. The rows commute with every column
                     * stage, so both directions run them last in the band, and an
                     * out-of-place backward needs no copy: the first stage of the band moves
                     * the data. */
                    const int cut = h->il2d_col.cut, nst = h->il2d_col.nst;
                    const size_t wl = (size_t)h->il2d_col.wl;
                    vfft_il2p_fn const *fns = fwd ? h->il2d_col.f
                                                  : h->il2d_col.b;
                    vfft_real *const *tabs = fwd ? h->il2d_col.tf
                                              : h->il2d_col.tb;
                    size_t b0;
                    /* The child plan of a four-step, backward: its rows carry the conjugate
                     * twiddle between the two passes and must run before every column stage.
                     * Rows that are not fused run here, from the source to the destination.
                     * Fused rows run first in their band, below. */
                    const int hookb = (h->il2d_fs_tw != NULL) && !fwd;
                    if (hookb && !h->il2d_col.tfuse)
                    {
                        _il2d_fs_rows_bwd(h, 0, sre, dre, rn, 0, (size_t)h->N);
                        sre = dre;
                    }
                    if (fwd && cut > 0)
                        _il2d_col_stages(sre, dre, h->N, rn, 0, cut,
                                         h->il2d_col.R, h->il2d_col.L, fns,
                                         tabs, 0);
                    for (b0 = 0; b0 < (size_t)h->N; b0 += wl)
                    {
                        const vfft_real *bs =
                            (fwd && cut > 0) ? dre + 2 * b0 * rn
                                             : sre + 2 * b0 * rn;
                        vfft_real *bd = dre + 2 * b0 * rn;
                        if (h->il2d_col.staged)
                        {
                            /* The band is copied into a scratch plane with a skewed row pitch,
                             * the stages and the rows run there, and the band is copied back.
                             * At the plane's own pitch, rows that lie a multiple of 4 KB apart
                             * fall into the same cache sets. */
                            const size_t pit =
                                (size_t)h->il2d_col.pitch;
                            vfft_real *sc = h->il2d_col.bandscr;
                            for (i = 0; i < wl; i++)
                                memcpy(sc + 2 * i * pit,
                                       bs + 2 * i * rn,
                                       2 * rn * sizeof(vfft_real));
                            if (hookb && h->il2d_col.tfuse)
                                _il2d_rows_exec(h, 0, dir, sc, rn, pit, b0, 1, wl);
                            _il2d_col_stages2(sc, sc, (int)wl,
                                              pit, rn, cut, nst,
                                              h->il2d_col.R, h->il2d_col.L,
                                              fns, tabs, !fwd);
                            if (h->il2d_col.tfuse && !hookb)
                                _il2d_rows_exec(h, 0, dir, sc, rn, pit, b0, 1, wl);
                            for (i = 0; i < wl; i++)
                                memcpy(bd + 2 * i * rn,
                                       sc + 2 * i * pit,
                                       2 * rn * sizeof(vfft_real));
                            continue;
                        }
                        if (hookb && h->il2d_col.tfuse)
                        {
                            if (bd != bs)
                                memcpy(bd, bs, 2 * wl * rn * sizeof(vfft_real));
                            _il2d_rows_exec(h, 0, dir, bd, rn, rn, b0, 1, wl);
                            bs = bd;
                        }
                        _il2d_col_stages(bs, bd, (int)wl, rn, cut,
                                         nst, h->il2d_col.R, h->il2d_col.L,
                                         fns, tabs, !fwd);
                        if (h->il2d_col.tfuse && !hookb)
                            _il2d_rows_exec(h, 0, dir, bd, rn, rn, b0, 1, wl);
                    }
                    if (!fwd && cut > 0)
                        _il2d_col_stages(dre, dre, h->N, rn, 0, cut,
                                         h->il2d_col.R, h->il2d_col.L, fns,
                                         tabs, 1);
                    if (!h->il2d_col.tfuse && !hookb)
                        _il2d_rows_exec(h, 0, dir, dre, rn, rn, 0, 1, (size_t)h->N);
                    return;
                }
                /* The child plan of a four-step, backward, without bands: the twiddled rows
                 * first, from the source to the destination, then the column pass reversed in
                 * place there. */
                if (h->il2d_fs_tw && !fwd)
                {
                    _il2d_fs_rows_bwd(h, 0, sre, dre, rn, 0, (size_t)h->N);
                    _il2d_col_pass(dre, dre, h->N, rn, wc, h->il2d_col.nst,
                                   h->il2d_col.R, h->il2d_col.L, h->il2d_col.b,
                                   h->il2d_col.tb, 1);
                    return;
                }
                /* Natural order, backward, without bands, on the forward's walk: the stages
                 * before the last with the forward kernels from the source into the scratch,
                 * then the forward last stage with the backward rows fused, its blocks
                 * written to the rows (N1 - i) mod N1. No separate pass over the rows. */
                if (h->il2d_col.nat && !fwd && _il2d_nat_bwd_fused(h))
                {
                    const int nst = h->il2d_col.nst, Rl = h->il2d_col.R[nst - 1];
                    const size_t np = VFFT_IL2D_NAT_PITCH(rn); //! the row pitch of the scratch plane
                    vfft_real *scr = h->il2d_col.natscr;
                    _il2d_col_stages_x(sre, rn, scr, np, h->N, rn, 0, nst - 1,
                                       h->il2d_col.R, h->il2d_col.L, h->il2d_col.f,
                                       h->il2d_col.tf, 0);
                    (void)_il2d_nat_leaf_blocks(h, 0, dir, scr, dre, 0, (size_t)h->N / (size_t)Rl, 1, np);
                    return;
                }
                //! Without bands: the column pass in natural or in scrambled order, then the rows.
                if (h->il2d_col.nat)
                    _il2d_col_pass_nat(sre, dre, h->N, rn, VFFT_IL2D_NAT_PITCH(rn),
                                       h->il2d_col.nst, h->il2d_col.R,
                                       h->il2d_col.L,
                                       fwd ? h->il2d_col.f : h->il2d_col.b,
                                       fwd ? h->il2d_col.tf
                                           : h->il2d_col.tb,
                                       /*reverse=*/!fwd,
                                       h->il2d_col.natperm,
                                       h->il2d_col.natscr, _il2d_nat_stage_of(h, 0));
                else
                    _il2d_col_pass(sre, dre, h->N, rn, wc,
                                   h->il2d_col.nst, h->il2d_col.R,
                                   h->il2d_col.L,
                                   fwd ? h->il2d_col.f : h->il2d_col.b,
                                   fwd ? h->il2d_col.tf : h->il2d_col.tb,
                                   /*reverse=*/!fwd);
                _il2d_rows_exec(h, 0, dir, dre, rn, rn, 0, 1, (size_t)h->N);
                return;
            }
            //! Not reached: create builds a 2D complex plan with its row plan, or refuses.
            _vfft_warn("vfft_execute: IL 2D c2c plan without the "
                       "native tier — create/execute wiring bug");
            return;
        }
        else if (h->transform == VFFT_R2C && h->il2d_row)
        {
            //! 2D R2C. An in-place plan arrives with one buffer: vfft_execute.h refused two.
            //! The form with the real transform along N1 (il/rank2/il2d_real_axis.h).
            if (h->il2d_rax_on)
            {
                _il2d_rax_exec_fwd(h, sre, dre);
                return;
            }
            /* The form with the rows fused into the first column stage
             * (il/rank2/il2d_real_fuse.h). */
            if (h->il2d_tf_on)
            {
                _il2d_tf_exec_fwd(h, sre, dre);
                return;
            }
            //! The form on a skewed plane (il/rank2/il2d_real_pitch.h).
            if (h->il2d_rcsk_on)
            {
                _il2d_rcsk_exec_fwd(h, sre, dre);
                return;
            }
            /* The standard form. The row pass transforms every real row into a row of the
             * half spectrum (N2/2 + 1 bins), from the source to the destination. Then the
             * column pass runs in place over those columns. All rows run before the first
             * column stage: the fold of a real row is not complex-linear, so it does not
             * commute with the column stages. A column pass of several stages leaves the
             * first axis digit-reversed; the bins along the last axis stay natural. dir is
             * not read. */
            _il2d_real_rows_fwd(h, sre, dre);
            /* The column pass in the plan's form: threaded where the plan threads it, serial
             * otherwise. */
            _il2d_real_cols(h, dre, dre, /*reverse=*/0);
        }
        else if (h->transform == VFFT_C2R && h->il2d_row)
        {
            /* 2D C2R: the column pass reversed, then the row pass, which turns every row of
             * the half spectrum into a real row. The column pass writes into the plan's work
             * plane, so the caller's spectrum is kept. It works on the caller's spectrum
             * instead for an in-place plan, and for an out-of-place plan that may overwrite
             * its input where the policy chose so; the rows then read it there. dir is not
             * read, and the result is not divided by N1 N2. */
            /* The form with the rows fused into the first column stage; it never writes the
             * work plane. */
            if (h->il2d_tf_on)
            {
                _il2d_tf_exec_bwd(h, sre, dre);
                return;
            }
            /* The form that overwrites its input, on one thread: the column kernel in place on
             * the caller's spectrum, then the rows from it. Not for one buffer on an
             * out-of-place plan: the rows would read what they write. */
            if (h->il2d_cxd_on && h->il2d_cxd_leaf && ((const void *)sre != (const void *)dre || h->il2d_ip))
            {
                _il2d_cxd_cols(h, (vfft_real *)sre);
                _il2d_real_rows_bwd(h, sre, dre);
                return;
            }
            /* One buffer on an out-of-place plan: the column pass goes into the work plane, so
             * that the rows never read what they write. */
            if ((const void *)sre == (const void *)dre && !h->il2d_ip)
            {
                _il2d_real_cols(h, sre, h->il2d_rscr, /*reverse=*/1);
                _il2d_real_rows_bwd(h, h->il2d_rscr, dre);
                return;
            }
            /* The column pass into the work plane or onto the caller's spectrum, and the rows
             * from where it landed. */
            _il2d_c2r_whole(h, (vfft_real *)sre, dre);
        }
        return;
    }
    if (h->transform == VFFT_C2C && h->placement == VFFT_INPLACE)
    {
        //! One complex transform in place: the plan holds one engine.
        //! The one-kernel transform: kernels that may run with zin == zout.
        if (h->k1_mono_ilf)
        {
            vfft_real *zo = dre ? dre : (vfft_real *)sre;
            (dir == VFFT_FORWARD ? h->k1_mono_ilf : h->k1_mono_ilb)
                (sre, 0, zo, 0, 0, 0, 1, 0, 1, 0, 1);
            return;
        }
        /* The other engines. Each may run with zin == zout: it works in its own scratch and
         * writes the output in its last stage. */
        if (h->k1il2p || h->k1il3p || h->k1ilpr || h->k1ilfd || h->k1ztt || h->k1zcp || h->k1fcp || h->k1fs)
        {
            vfft_real *zo = dre ? dre : (vfft_real *)sre;
            if (h->k1il2p)
            {
                if (dir == VFFT_FORWARD)
                    vfft_il2p_execute_fwd(h->k1il2p, sre, zo);
                else
                    (void)vfft_il2p_execute_bwd(h->k1il2p, sre, zo);
            }
            else if (h->k1il3p)
            {
                if (dir == VFFT_FORWARD)
                    vfft_il3p_execute_fwd(h->k1il3p, sre, zo);
                else
                    vfft_il3p_execute_bwd(h->k1il3p, sre, zo);
            }
            else if (h->k1ilfd)
            {
                _ilfd_serve(h, dir, sre, zo);
            }
            else if (h->k1ztt)
            {
                _ztt_serve(h, dir, sre, zo);
            }
            else if (h->k1zcp)
            {
                _k1x_zcp(h, dir, sre, zo);
            }
            else if (h->k1fcp)
            {
                _k1x_fcp(h, dir, sre, zo);
            }
            else if (h->k1fs)
            {
                _k1x_fs(h, dir, sre, zo);
            }
            else
                _ilpr_serve(h, dir, sre, zo);
            return;
        }
        //! Not reached: create never returns an in-place plan without an engine.
        _vfft_warn("vfft_execute: in-place IL c2c plan (N=%d) without an IL "
                   "engine — create/execute wiring bug; output NOT computed",
                   h->N);
        return;
    }
    if (h->transform == VFFT_C2C && h->placement == VFFT_OUTOFPLACE)
    {
        //! One complex transform out of place: by the engine that create recorded (k1_il_route).
        if (h->k1_on)
        {
            int fwd = (dir == VFFT_FORWARD);
            switch (h->k1_il_route)
            {
            case VFFT_K1_IL_MONO:
                //! One transform is one column of the kernel, at stride 1.
                (fwd ? h->k1_mono_ilf : h->k1_mono_ilb)(sre, 0, dre, 0,
                                                        0, 0, 1, 0, 1, 0, 1);
                return;
            case VFFT_K1_IL_2P_PURE:
                /* Create sets the plan of the engine for its route, here and in the cases below.
                 * The tests are guards: a call that finds no plan reaches the report at the
                 * end. */
                if (h->k1il2p)
                {
                    if (fwd)
                    {
                        vfft_il2p_execute_fwd(h->k1il2p, sre, dre);
                        return;
                    }
                    if (vfft_il2p_execute_bwd(h->k1il2p, sre, dre) == 0)
                        return;
                }
                break; //! to the report at the end
            case VFFT_K1_IL_CHAIN3:
                if (h->k1il3p)
                {
                    if (fwd)
                        vfft_il3p_execute_fwd(h->k1il3p, sre, dre);
                    else
                        vfft_il3p_execute_bwd(h->k1il3p, sre, dre);
                    return;
                }
                break; //! to the report at the end
            case VFFT_K1_IL_FLAT:
                if (h->k1ilfd)
                {
                    _ilfd_serve(h, dir, sre, dre);
                    return;
                }
                break; //! to the report at the end
            case VFFT_K1_IL_ZTT:
                if (h->k1ztt)
                {
                    _ztt_serve(h, dir, sre, dre);
                    return;
                }
                break; //! to the report at the end
            case VFFT_K1_IL_ZCP:
                if (h->k1zcp)
                {
                    _k1x_zcp(h, dir, sre, dre);
                    return;
                }
                break; //! to the report at the end
            case VFFT_K1_IL_FCP:
                if (h->k1fcp)
                {
                    _k1x_fcp(h, dir, sre, dre);
                    return;
                }
                break; //! to the report at the end
            case VFFT_K1_IL_FS:
                if (h->k1fs)
                {
                    _k1x_fs(h, dir, sre, dre);
                    return;
                }
                break;
            case VFFT_K1_IL_PRIME:
                if (h->k1ilpr)
                {
                    _ilpr_serve(h, fwd ? VFFT_FORWARD : VFFT_BACKWARD, sre, dre);
                    return;
                }
                break; //! to the report at the end
            default:
                break; //! no engine: the report below
            }
        }
        /* Not reached: create refuses a request that no engine serves. A call that gets here
         * is reported, never ignored. */
        _vfft_warn("vfft_execute: OOP IL c2c plan (N=%d K=%zu) without an IL "
                   "engine — create/execute wiring bug; output NOT computed",
                   h->N, h->K);
        return;
    }
}

#endif // VFFT_IL_EXECUTE_H
