/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* il_execute.h — the INTERLEAVED execute: the IL side of vfft_execute's one fork.
 *
 * vfft_execute validates the call (_vfft_sig_bad), tries the bound K=1 IL
 * dispatch (k1_exec), routes 1D real to bridge/real_bridge_exec.h (the D1
 * crossing), and then forks ONCE on the committed layout. INTERLEAVED handles
 * run here: the 2D plane queue, the transform-contiguous batch, the native
 * IL 2D / rank-N tiers, and the IL c2c engines in and out of place. Also the
 * bound K=1 fast path's arms (_k1x_*) and its binder (_vfft_k1_bind_exec,
 * called at the c2c create exits).
 *
 * Included by vfft_execute.h under VFFT_EXECUTE_IMPL.
 */
#ifndef VFFT_IL_EXECUTE_H
#define VFFT_IL_EXECUTE_H
#include "vfft_prec.h" /* vfft_real: the element type of this unit (FP32: vfftf.c) */

/* TRANSFORM-CONTIGUOUS batch MT: worker t runs transforms [t0, t0+tc) of
 * the batch on its OWN clone handle (tcbw comment on the struct) — full
 * independence, no barriers, disjoint blocks. The clone's route is pool-free
 * by _tc_inner_mt_safe, so this re-entry from a pool thread can never touch
 * the pool. */
/* One transform of a transform-contiguous batch: the inner handle's bound
 * executor itself. The batch call paid the door's checks once; paying them
 * again per transform through the public execute cost 1 ns a transform at
 * N = 16 (10% of the transform) and with the bridge's engine walk 2-3 ns at
 * 32..1024 (measured 2026-10-01). An unbound or declining inner takes the
 * public execute. */
static inline void _tc_one(struct vfft_plan_s *in, vfft_dir_t dir, vfft_real *s, vfft_real *d)
{
    if (!in->k1_exec || in->k1_exec(in, dir, s, d) != 0)
        _vfft_exec6(in, dir, s, NULL, d, NULL);
}
typedef struct
{
    struct vfft_plan_s *p;
    vfft_dir_t dir;
    vfft_real *s, *d;
    size_t t0, tc, sn, dn; /* sn/dn: source and destination block strides --
                            * EQUAL for C2C, DIFFERENT for r2c/c2r (see
                            * h->tcb_sn/tcb_dn at create) */
} _tc_mt_arg;
static void _tc_mt_tramp(void *v)
{
    _tc_mt_arg *a = (_tc_mt_arg *)v;
    if (a->s == a->d && a->p->k1_alias)
    {   /* the batch called with ONE buffer over an inner solo plan: its one-buffer executor (k1_alias),
         * asked once per slab, never per transform */
        for (size_t t = 0; t < a->tc; t++)
            a->p->k1_alias(a->p, a->dir, a->s + (a->t0 + t) * a->sn, a->d + (a->t0 + t) * a->dn);
        return;
    }
    for (size_t t = 0; t < a->tc; t++)
        _tc_one(a->p, a->dir, a->s + (a->t0 + t) * a->sn, a->d + (a->t0 + t) * a->dn);
}

/* the flat DIT's serving: the threaded verdict at the plan's T when it
 * engages (il_flatdit_mt.h), the bound serial lists otherwise. Both
 * directions, both order classes, z -> z legal in both. */
static void _ilfd_serve(struct vfft_plan_s *h, vfft_dir_t dir,
                        const vfft_real *zin, vfft_real *zout)
{
    const vfft_ilfd_plan_t *p = h->k1ilfd;
    if (p->mt > 0 && h->nthreads > 1)
    {
        _vfft_pool_arm(h->nthreads); /* re-assert the snapshot pool */
        if (vfft_ilfd_execute_mt(p, zin, zout, dir == VFFT_BACKWARD))
            return;
    }
    if (dir == VFFT_FORWARD)
        vfft_ilfd_execute_fwd(p, zin, zout);
    else
        vfft_ilfd_execute_bwd(p, zin, zout);
}

/* ── THE BOUND K=1 IL DISPATCH (2026-09-07) ──────────────────────────────
 * One entry per engine, the exact call the general dispatch below makes
 * for that engine (both placements: zout = dre ? dre : sre, validated by
 * _vfft_sig_bad). Bound once at create by _vfft_k1_bind_exec; the general
 * dispatch stays as the path for everything else and for a trampoline that
 * returns nonzero. */
static int _k1x_mono(struct vfft_plan_s *h, vfft_dir_t dir, const vfft_real *zin, vfft_real *zout)
{   /* ONE LEG: Ls = OLs = 1, count = 1 (the solo kernels index zin[2*(r*Ls + k)]) */
    (dir == VFFT_FORWARD ? h->k1_mono_ilf : h->k1_mono_ilb)(zin, 0, zout, 0, 0, 0, 1, 0, 1, 0, 1);
    return 0;
}
/* mono per direction, the lean door's entries (k1_go): the kernel call alone */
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
/* an OUT-OF-PLACE solo plan called with one buffer (k1_alias: vfft_execute's slow path, vfft_api.h,
 * and the contiguous batch over this plan): the bound kernels are restrict, or use the output as their
 * work plane, so the call runs their in-place twins, bound beside them (k1_mono_aliasf / b: the
 * alias-tolerant n1c of the plan's length, or the fused form's in-place kernel; il_solo_registry.h) */
static int _k1x_mono_alias(struct vfft_plan_s *h, vfft_dir_t dir, const vfft_real *zin, vfft_real *zout)
{
    (dir == VFFT_FORWARD ? h->k1_mono_aliasf : h->k1_mono_aliasb)(zin, 0, zout, 0, 0, 0, 1, 0, 1, 0, 1);
    return 0;
}
/* bound only when the backward resolves (vfft_il2p_bwd_resolves, at the binder): never declines */
static int _k1x_il2p(struct vfft_plan_s *h, vfft_dir_t dir, const vfft_real *zin, vfft_real *zout)
{
    if (dir == VFFT_FORWARD) vfft_il2p_execute_fwd(h->k1il2p, zin, zout);
    else (void)vfft_il2p_execute_bwd(h->k1il2p, zin, zout);
    return 0;
}
static int _k1x_il3p(struct vfft_plan_s *h, vfft_dir_t dir, const vfft_real *zin, vfft_real *zout)
{
    if (dir == VFFT_FORWARD) vfft_il3p_execute_fwd(h->k1il3p, zin, zout);
    else vfft_il3p_execute_bwd(h->k1il3p, zin, zout);
    return 0;
}
static int _k1x_ilfd(struct vfft_plan_s *h, vfft_dir_t dir, const vfft_real *zin, vfft_real *zout)
{
    _ilfd_serve(h, dir, zin, zout);
    return 0;
}
/* ZTURN-T's serving: the threaded arm at the plan's T when it engages
 * (ztt_mt.h: the staged walk sectioned), else the serial form — the fused
 * codelet at a pow2 cell, the staged walk at an odd cell. Both directions,
 * both order classes, both placements. */
static void _ztt_serve(struct vfft_plan_s *h, vfft_dir_t dir, const vfft_real *zin, vfft_real *zout)
{
    const vfft_ztt_plan_t *p = h->k1ztt;
    if (p->mt > 0 && h->nthreads > 1)
    {
        _vfft_pool_arm(h->nthreads); /* re-assert the snapshot pool */
        if (vfft_ztt_execute_mt(p, zin, zout, dir == VFFT_BACKWARD))
            return;
    }
    if (dir == VFFT_FORWARD) vfft_ztt_execute_fwd(p, zin, zout);
    else vfft_ztt_execute_bwd(p, zin, zout);
}
static int _k1x_ztt(struct vfft_plan_s *h, vfft_dir_t dir, const vfft_real *zin, vfft_real *zout)
{
    _ztt_serve(h, dir, zin, zout);
    return 0;
}
static int _k1x_fs(struct vfft_plan_s *h, vfft_dir_t dir, const vfft_real *zin, vfft_real *zout)
{
    if (h->nthreads > 1)
        _vfft_pool_arm(h->nthreads); /* the 2D child's threaded verdict runs on the snapshot pool */
    vfft_k1fs_execute(h->k1fs, dir, zin, zout);
    return 0;
}
/* the prime cell: its threaded form when the race bound one at this T
 * (il_prime_mt.h: the inner's walk + the passes cut), else the serial run.
 * Both directions, both placements (the convolution is alias-safe). */
static void _ilpr_serve(struct vfft_plan_s *h, vfft_dir_t dir, const vfft_real *zin, vfft_real *zout)
{
    const vfft_ilprime_plan_t *p = h->k1ilpr;
    if (p->mt > 0 && h->nthreads > 1)
    {
        _vfft_pool_arm(h->nthreads); /* re-assert the snapshot pool */
        if (vfft_ilprime_execute_mt(p, zin, zout, dir == VFFT_BACKWARD))
            return;
    }
    if (dir == VFFT_FORWARD) vfft_ilprime_execute_fwd(p, zin, zout);
    else vfft_ilprime_execute_bwd(p, zin, zout);
}
static int _k1x_ilpr(struct vfft_plan_s *h, vfft_dir_t dir, const vfft_real *zin, vfft_real *zout)
{
    _ilpr_serve(h, dir, zin, zout);
    return 0;
}
/* Bind at the c2c create exits. The conditions are exactly those under
 * which the general dispatch reaches the K=1 IL engines: 1D, K == 1,
 * INTERLEAVED, no wrapper (tcb / plane queue / odd-real bridge / rank-N),
 * not the cascade (its dispatcher carries the MT arm). Out of place the
 * route is the committed k1_il_route (route truthfulness at create); in
 * place the engine pointer, in the dispatch's own order. The pair binds only
 * when its backward resolves (a build without those kernels leaves the plan to
 * the general path, both directions), so no c2c executor declines and every
 * one takes the lean door (_k1_bind_go). NULL plans pass. */
/* THE BOUND 1D REAL DISPATCH (2026-09-30): a 1D, K == 1, INTERLEAVED real
 * plan without a wrapper (tcb / plane queue / rank-N) -- the odd-real bridge
 * included -- executes through the real bridge in one indirect call, the
 * same fast path the c2c plans take; the general signature walk it skips
 * cost 4-6 ns per call, half of a 3-point r2c (measured 2026-09-30). */
/* THE 1D REAL ENGINE WALK (was bridge/real_bridge_exec.h until 2026-11-06, the
 * split real engines retired with the stride engine): the plan's engine in
 * the dispatch's order, R2C and C2R alike (each engine carries its direction).
 * 🔴 The zr2c composite is pool-free and must stay so: its child re-asserts
 * the thread count itself, so a zr2c plan serves as a transform-contiguous
 * worker clone; nothing here arms the pool. */
static void _vfft_real_execute_il(vfft_plan h, vfft_dir_t dir, vfft_real *sre, vfft_real *sim, vfft_real *dre, vfft_real *dim)
{
    (void)dir; (void)sim; (void)dim;
    if (h->zrm)      { _exec_zrm(h, sre, dre);  return; } /* the real mono: one kernel */
    if (h->zfsr)     { _exec_zfsr(h, sre, dre); return; } /* the real four-step */
    if (h->zrf)      { _exec_zrf(h, sre, dre);  return; } /* the real flat DIT */
    if (h->zrb)      { _exec_zrb(h, sre, dre);  return; } /* the real Bluestein */
    if (h->zrbl)     { _exec_zrbl(h, sre, dre); return; } /* the lane Bluestein: K lanes on the column pass */
    if (h->zttr)     { _exec_zttr(h, sre, dre); return; } /* ZTT-r: the fold fused into the walk */
    if (h->zrp)      { _exec_zrp(h, sre, dre);  return; } /* the real pair */
    if (h->zr2c_kid) { _exec_zr2c(h, sre, dre); return; } /* the zr2c composite (incl. in place) */
    _vfft_warn("vfft_execute: %s N=%d: no interleaved real engine is bound to this plan (internal)",
               _vfft_tname(h->transform), h->N);
}
static int _k1x_real(struct vfft_plan_s *h, vfft_dir_t dir, const vfft_real *zin, vfft_real *zout)
{
    _vfft_real_execute_il(h, dir, (vfft_real *)zin, NULL, zout, NULL);
    return 0;
}
/* the real mono (il/real/zrm.h): the kernel call itself, nothing between the
 * public execute and the transform */
static int _k1x_zrm(struct vfft_plan_s *h, vfft_dir_t dir, const vfft_real *zin, vfft_real *zout)
{
    (void)dir; /* the kernel is the plan's direction */
    vfft_zrm_execute(h->zrm, zin, zout);
    return 0;
}
/* the real flat DIT (il/real/zrf.h): the engine's execute, bound by the
 * plan's direction */
static int _k1x_zrf_fwd(struct vfft_plan_s *h, vfft_dir_t dir, const vfft_real *zin, vfft_real *zout)
{
    (void)dir;
    vfft_zrf_execute_fwd(h->zrf, zin, zout);
    return 0;
}
static int _k1x_zrf_bwd(struct vfft_plan_s *h, vfft_dir_t dir, const vfft_real *zin, vfft_real *zout)
{
    (void)dir;
    vfft_zrf_execute_bwd(h->zrf, zin, zout);
    return 0;
}
/* the real Bluestein (il/real/zrb.h): the engine's execute, bound by the
 * plan's direction */
static int _k1x_zrb_fwd(struct vfft_plan_s *h, vfft_dir_t dir, const vfft_real *zin, vfft_real *zout)
{
    (void)dir;
    vfft_zrb_execute_fwd(h->zrb, zin, zout);
    return 0;
}
static int _k1x_zrb_bwd(struct vfft_plan_s *h, vfft_dir_t dir, const vfft_real *zin, vfft_real *zout)
{
    (void)dir;
    vfft_zrb_execute_bwd(h->zrb, zin, zout);
    return 0;
}
/* the real four-step, ZTT-r, the real pair and the zr2c composite
 * (il/real/zrp_build.h, zr2c_build.h): the engine's execute itself, the call
 * the bridge's engine walk ends in. Each arms the pool itself when its
 * threaded form is bound and takes either placement. */
static int _k1x_zfsr(struct vfft_plan_s *h, vfft_dir_t dir, const vfft_real *zin, vfft_real *zout)
{
    (void)dir;
    _exec_zfsr(h, zin, zout);
    return 0;
}
static int _k1x_zttr(struct vfft_plan_s *h, vfft_dir_t dir, const vfft_real *zin, vfft_real *zout)
{
    (void)dir;
    _exec_zttr(h, zin, zout);
    return 0;
}
static int _k1x_zrp(struct vfft_plan_s *h, vfft_dir_t dir, const vfft_real *zin, vfft_real *zout)
{
    (void)dir;
    _exec_zrp(h, zin, zout);
    return 0;
}
static int _k1x_zr2c(struct vfft_plan_s *h, vfft_dir_t dir, const vfft_real *zin, vfft_real *zout)
{
    (void)dir;
    _exec_zr2c(h, zin, zout);
    return 0;
}
/* THE LEAN DOOR'S ENTRIES (2026-10-11): the bound executor never declines, so
 * vfft_execute may jump into it (k1_go, per direction). Every 1D c2c and 1D
 * real executor qualifies, and the one-thread 2D c2c plan (2026-10-29,
 * _k2x_il2d_c2c); mono gets its per-direction forms. The 2D real
 * forms decline an aliased call and are never passed here. A real plan has
 * ONE direction (R2C forward, C2R backward): its other entry stays NULL, so a
 * call in the wrong direction leaves the lean door and is refused, with the
 * reason, by the full door's signature walk. */
static vfft_plan _k1_bind_go(struct vfft_plan_s *h)
{
    h->k1_go[VFFT_FORWARD] = h->transform == VFFT_C2R ? NULL
                           : h->k1_exec == _k1x_mono ? _k1x_mono_f : h->k1_exec;
    h->k1_go[VFFT_BACKWARD] = h->transform == VFFT_R2C ? NULL
                            : h->k1_exec == _k1x_mono ? _k1x_mono_b : h->k1_exec;
    return (vfft_plan)h;
}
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
    if (h->zrb && h->K == 1 && !h->zrb->mt)
    {   /* one row, serial: the engine's execute itself (a lane-major batch, and a
         * threaded form, go through the bridge, which arms the pool) */
        h->k1_exec = h->transform == VFFT_R2C ? _k1x_zrb_fwd : _k1x_zrb_bwd;
        return _k1_bind_go(h);
    }
    if (h->zrf && !h->zrf->mt)
    {   /* serial: the engine's execute itself (a threaded form goes through the bridge, which arms the pool) */
        h->k1_exec = h->transform == VFFT_R2C ? _k1x_zrf_fwd : _k1x_zrf_bwd;
        return _k1_bind_go(h);
    }
    if (!h->pq_inner && !h->tcb && h->N2 == 0 && h->K == 1)
    {   /* the bridge's own order */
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

/* THE BOUND 2D REAL DISPATCH (2026-10-02): a serial interleaved 2D r2c / c2r
 * plan -- one plane, one thread, the column pass not threaded -- executes its
 * two passes straight from the door's fast path: no signature walk, no
 * transform fork, no pool re-assert (nothing under a serial plan dispatches).
 * The passes are the ones the general path runs, in its order. Fixed cost was
 * the whole story on tiny planes (2x4: 16 ns against the comparator's 9,
 * measured 2026-10-01). An aliased call (the plan is out of place) declines
 * to the general path, which says why. */
static int _k2x_il2d_r2c(struct vfft_plan_s *h, vfft_dir_t dir, const vfft_real *zin, vfft_real *zout)
{
    (void)dir; /* r2c is the forward math, as in 1D */
    if ((zin == (const vfft_real *)zout) != (h->il2d_ip != 0))
        return 1;   /* an aliased call on an out-of-place plan: the general path (the door refused the converse) */
    _il2d_real_rows_fwd(h, zin, zout);
    _il2d_real_cols(h, zout, zout, /*reverse=*/0);
    return 0;
}
/* TWO KERNELS: the rows kernel, then the column plan's leaf (a one-stage
 * chain's kernel, or the N1-point blocked column leaf) over the hp1 columns,
 * both stack-insensitive by their races (rxs = cxs = any). The calls are the
 * ones _il2d_rowx_body and _il2d_colx_body make for such a plan, argument for
 * argument, without the layers between: in place (2026-12-03) the rows kernel
 * on the one plane at its padded pitch. */
static int _k2x_il2d_r2c_2k(struct vfft_plan_s *h, vfft_dir_t dir, const vfft_real *zin, vfft_real *zout)
{
    const size_t rn = h->il2d_col.rn;   /* the CCE plane's pitch: hp1, or in place the plane's */
    (void)dir;
    if ((zin == (const vfft_real *)zout) != (h->il2d_ip != 0))
        return 1;
    h->il2d_rx_lm(zin, NULL, zout, NULL, NULL, NULL, _il2d_rp(h), 0, rn, 0, (size_t)h->N);
    h->il2d_cx_leaf(zout, NULL, zout, NULL, NULL, NULL, rn, 0, rn, 0, rn);
    return 0;
}
static int _k2x_il2d_c2r(struct vfft_plan_s *h, vfft_dir_t dir, const vfft_real *zin, vfft_real *zout)
{
    (void)dir; /* c2r is the inverse math, unnormalized */
    if ((zin == (const vfft_real *)zout) != (h->il2d_ip != 0))
        return 1;   /* the plan's placement, or the general path (which says why) */
    _il2d_c2r_whole(h, (vfft_real *)zin, zout);   /* the private landing, or the caller's plane on T > 1 threads (il2d_tier.h) */
    return 0;
}
/* the c2r twin of the two-kernel form: the column plan's backward leaf out of
 * place into the column-inverse plane, then the backward rows kernel; both
 * stack-insensitive by their races (rxs_c2r = cxs_c2r = any). The calls are
 * the ones _il2d_colx_body_bwd and _il2d_rowx_body_bwd make. */
static int _k2x_il2d_c2r_2k(struct vfft_plan_s *h, vfft_dir_t dir, const vfft_real *zin, vfft_real *zout)
{
    const size_t rn2 = (size_t)h->N2, hp1 = rn2 / 2 + 1;
    (void)dir;
    if (zin == (const vfft_real *)zout)
        return 1;
    h->il2d_cx_leaf(zin, NULL, h->il2d_rscr, NULL, NULL, NULL, hp1, 0, h->il2d_rscr_P, 0, hp1);   /* the plane at its raced pitch */
    h->il2d_rx_lm(h->il2d_rscr, NULL, zout, NULL, NULL, NULL, h->il2d_rscr_P, 0, rn2, 0, (size_t)h->N);
    return 0;
}
/* THE DESTROYING C2R (the request's destroy_input permission, where the
 * destroying column plan won its race): the reverse column pass as one
 * kernel IN PLACE on the caller's plane, the row pass from it; the
 * column-inverse plane is not touched. The caller's z holds the
 * column-inverse plane afterwards. */
static int _k2x_il2d_c2r_d(struct vfft_plan_s *h, vfft_dir_t dir, const vfft_real *zin, vfft_real *zout)
{
    (void)dir;
    if ((zin == (const vfft_real *)zout) != (h->il2d_ip != 0))
        return 1;
    _il2d_cxd_cols(h, (vfft_real *)zin);
    _il2d_real_rows_bwd(h, zin, zout);   /* in place: the rows read the plane they write, row by row */
    return 0;
}
/* its two-kernel form: the in-place column kernel, then the backward rows
 * kernel, both stack-insensitive by their races */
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
/* THE TWO KERNELS AT THEIR RACED STACK STATES (2026-10-11): the same two kernels where a
 * pass's race bound a fixed state (rxs / cxs / cxds 0..3, not any). That pass is entered
 * through the aligned entry into the body its race timed (_il2d_rowx_body, _il2d_colx_body
 * and their c2r twins, _il2d_cxd_body), so the kernel's frame lands where the race measured
 * it; a pass at `any` calls its kernel directly, as the forms above do. The calls are the
 * ones the general path makes: bitwise. The forms above stay two direct calls with no state
 * test. Measured 2026-10-11: 4x4 r2c 16.4 ns through the general path's layers, 10.4 here,
 * 8.9 for its two kernels alone; 2x4 c2r 15.4, 8.2, 6.2. */
static int _k2x_il2d_r2c_2ks(struct vfft_plan_s *h, vfft_dir_t dir, const vfft_real *zin, vfft_real *zout)
{
    const size_t rn = h->il2d_col.rn;   /* the CCE plane's pitch: hp1, or in place the plane's */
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
static int _lm_exec(struct vfft_plan_s *h, vfft_dir_t dir, const vfft_real *zin, vfft_real *zout);   /* il/rank1/lm_batch_il.h */
static int _lm2d_exec(struct vfft_plan_s *h, vfft_dir_t dir, const vfft_real *zin, vfft_real *zout); /* il/rank2/lm_batch2d_il.h */
static void _vfft_il_execute(vfft_plan h, vfft_dir_t dir, vfft_real *sre, vfft_real *sim, vfft_real *dre, vfft_real *dim);   /* below */
/* THE ONE-THREAD 2D C2C PLAN (2026-10-29): the native tier's walk never declines, so the lean door
 * enters it past the full door's signature walk (6-8 ns of a 2x2..4x8 call, against 4-16 ns of
 * kernels). The walk is _vfft_il_execute's own, called as the full door calls it. */
static int _k2x_il2d_c2c(struct vfft_plan_s *h, vfft_dir_t dir, const vfft_real *zin, vfft_real *zout)
{
    _vfft_il_execute((vfft_plan)h, dir, (vfft_real *)zin, NULL, zout, NULL);
    return 0;
}
/* A 2D REAL PLAN ON T > 1 THREADS THAT NEVER FORKS (2026-12-02): its column pass serial (the colmt verdict) and its
 * row pass on one thread -- the rows kernel or an engine whose split is one thread (rxw=1 among them), the odd-N2
 * route, or the route whose row batch does not thread. Its execute is the one-thread plan's, so it takes the same
 * bound executor. */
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
static vfft_plan _vfft_k1_bind_exec(vfft_plan hp)
{
    struct vfft_plan_s *h = (struct vfft_plan_s *)hp;
    if (!h) return hp;
    h->k1_exec = NULL;
    h->k1_alias = NULL;
    h->k1_go[VFFT_FORWARD] = h->k1_go[VFFT_BACKWARD] = NULL;   /* the 2D real forms below decline: the full door */
    if (h->lm)
    {   /* the lane-major batch: the column pass (the 2D and 3D batches: their axes), both directions, never declining */
        h->k1_exec = h->N2 > 0 ? _lm2d_exec : _lm_exec;
        h->k1_go[VFFT_FORWARD] = h->k1_go[VFFT_BACKWARD] = h->k1_exec;
        return hp;
    }
    if ((h->transform == VFFT_R2C || h->transform == VFFT_C2R) &&
        h->layout == (int)VFI_LAYOUT_IL && h->N2 > 0 && h->il2d_row &&
        !h->pq_inner && !h->tcb && !h->ilnd && !h->ilndr &&
        (h->nthreads <= 1 || _il2d_real_never_forks(h)) &&   /* on T > 1 threads, a plan that never forks */
        !h->il2d_col.colmt && !h->il2d_rax_on && !h->il2d_tf_on && !h->il2d_rcsk_on)   /* the real axis on N1, the fused walk and the skewed plane take the general path */
    {
        const int any2 = h->il2d_rx_stk < 0 && h->il2d_cx_stk < 0;   /* both passes stack-insensitive */
        h->k1_exec = h->transform == VFFT_R2C ? _k2x_il2d_r2c : _k2x_il2d_c2r;
        if (h->nthreads > 1)
            return hp;   /* the two passes as the general path runs them: the two-kernel and destroying forms are one thread's */
        if (h->transform == VFFT_R2C && h->il2d_rx_on && h->il2d_rx_lm &&
            h->il2d_cx_on && h->il2d_cx_leaf && !h->il2d_cx_perk)
            h->k1_exec = any2 ? _k2x_il2d_r2c_2k : _k2x_il2d_r2c_2ks;
        if (h->transform == VFFT_C2R && h->il2d_rx_on && h->il2d_rx_lm && !h->il2d_ip &&
            h->il2d_cx_on && h->il2d_cx_leaf && !h->il2d_cx_perk)   /* in place: _k2x_il2d_c2r (the two-kernel forms' pitches are out of place) */
            h->k1_exec = any2 ? _k2x_il2d_c2r_2k : _k2x_il2d_c2r_2ks;
        if (h->transform == VFFT_C2R && h->il2d_cxd_on && h->il2d_cxd_leaf)
            h->k1_exec = !(h->il2d_rx_on && h->il2d_rx_lm) ? _k2x_il2d_c2r_d
                       : (h->il2d_rx_stk < 0 && h->il2d_cxd_stk < 0) ? _k2x_il2d_c2r_d2k : _k2x_il2d_c2r_d2ks;
        return hp;
    }
    if (h->transform == VFFT_C2C && h->layout == (int)VFI_LAYOUT_IL && h->N2 > 0 && h->il2d_row &&
        !h->pq_inner && !h->tcb && !h->ilnd && !h->ilndr && h->nthreads <= 1)
    {   /* the one-thread 2D c2c plan: both directions, the lean door's jump (a threaded plan keeps the
         * full door, which arms the caller's pin) */
        h->k1_exec = _k2x_il2d_c2c;
        h->k1_go[VFFT_FORWARD] = h->k1_go[VFFT_BACKWARD] = _k2x_il2d_c2c;
        return hp;
    }
    if (h->transform != VFFT_C2C || h->layout != (int)VFI_LAYOUT_IL) return hp;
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
                {   /* called with one buffer: the bound kernels' in-place twins; a kernel that is its
                     * own twin (it loads everything before it stores) takes the call as it is */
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
    else if (h->k1fs) h->k1_exec = _k1x_fs;
    else if (h->k1ilpr) h->k1_exec = _k1x_ilpr;
    return _k1_bind_go(h);
}

static void _vfft_il_execute(vfft_plan h, vfft_dir_t dir,
                             vfft_real *sre, vfft_real *sim, vfft_real *dre, vfft_real *dim)
{
    (void)sim;
    (void)dim;
    if (h->pq_inner)
    { /* 2D PLANE QUEUE (howmany > 1): loop or atomic-counter queue per
       * the raced verdict — see _pq_execute. */
        _pq_execute(h, dir, sre, dre);
        return;
    }
    if (h->tcb)
        { /* TRANSFORM-CONTIGUOUS batch: K independent K=1 transforms. Block strides are h->tcb_sn/tcb_dn
     * (equal for C2C, different for r2c/c2r); the inner handle carries route, placement and order.
     * See docs/design/vfft_front_door.md. */
        vfft_real *d = dre;
        const size_t sn = h->tcb_sn, dn = h->tcb_dn;
        int T = 1 + h->tcbw_n;
        /* The THREADING verdict (h->tc_mt): raced serial-vs-slabs at create
         * on this cell, or replayed from its eng=tcb row at the plan's
         * thread count. No verdict => the serial loop. */
        if (T > 1 && h->tc_mt)
        {
            _vfft_pool_arm(h->nthreads); /* re-assert snapshot pool */
            /* T = 1 + clones built at create (the plan's own snapshot); the
             * pool's one clamp also bounds it by the live pool and the
             * arg-array size, and never above the clone count. */
            T = thread_pool_workers_for(T);
        }
        else
            T = 1;
        if (T > 1)
        {
            /* 🔴 NO TAIL, BY CONSTRUCTION — and note the contrast with the
             * lane-major arm right below (_il_mt_arg), whose slab size is
             * `(ceil(K/T) + 7) & ~7`: there a slab is a set of SIMD LANES,
             * so it must stay a whole multiple of the vector width and the
             * leftover lanes need padded/SSE2 tail machinery. Here the unit
             * of work is ONE WHOLE K=1 TRANSFORM, so ceil(K/T) needs no
             * rounding at all: a ragged K just gives the last worker fewer
             * complete transforms, each running the identical kernel. This
             * is the "loop the K=1 solution for any K" contract — no `me`,
             * no partial-lane count, no padding, nothing to get wrong.
             * Gated at K=43 over 8 threads (slabs 6,6,6,6,6,6,6,1).
             *
             * Slot 0 is the caller on the PRIMARY plan h->tcb (on its serial
             * twin h->tcb0 when the primary runs a threaded form); slot t>=1
             * is worker t-1 on its own clone h->tcbw[t-1] (a clone per worker
             * is what makes the pool-free inner route safe to run
             * concurrently). The pool's fork-join dispatches exactly that. */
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
            _vfft_tc_mt_dispatch_count += n - 1; /* one per worker dispatched, see vfft.h */
            return;
        }
        if (sre == d && h->tcb->k1_alias)
        {   /* an OUT-OF-PLACE batch called with ONE buffer over an inner solo plan: the inner's bound
             * kernels are restrict, so every transform runs its one-buffer executor (k1_alias), asked
             * once per call, never per transform (_tc_mt_tramp asks the same of its slab) */
            for (size_t t = 0; t < h->K; t++)
                h->tcb->k1_alias(h->tcb, dir, sre + t * sn, d + t * dn);
            return;
        }
        for (size_t t = 0; t < h->K; t++)
            _tc_one(h->tcb, dir, sre + t * sn, d + t * dn);
        return;
    }
    if (h->N2 > 0)
    { /* ── 2D (dispatch before the same-named 1D transforms) ── */
        _vfft_pool_arm(h->nthreads);
        if (h->ilndr)
        {   /* the rank-3 INTERLEAVED REAL tier (fftnd_real_il.h): the planes, then axis 0 */
            vfft_ilndr_execute(h->ilndr, dir, sre, dre);
            return;
        }
        if (h->transform == VFFT_C2C)
        {
            /* tiled-row + native-col, in-place. OOP = copy src->dst then in-place. */
            if (h->ilnd)
            {   /* the rank-N INTERLEAVED c2c tier (fftnd_il.h): axis 0
                 * src -> dst, then the raced per-plane arm on dst */
                if (!dre)
                    dre = sre;
                vfft_ilnd_execute(h->ilnd, dir, sre, dre);
                return;
            }
            if (h->il2d_row)
            {
                /* ── native IL 2D tier (M1/M2): the column chain —
                 * t2c stages then the n1c leaf, block-looped, same
                 * slots (simulator-proven maps, il2d_proto.h) — then
                 * per-row K=1 IL children. The column and row passes
                 * COMMUTE (no inter-pass twiddle) so BWD runs the same
                 * stage order with the bwd pair + conjugated tables.
                 * OOP: stage 0 performs the src->dst move (the kinds
                 * are alias-tolerant both ways). nst == 1 leaves i in
                 * natural order; nst > 1 leaves i digit-reversed by
                 * the chain (the scrambled contract). */
                const int fwd = (dir == VFFT_FORWARD);
                size_t i, rn = (size_t)h->N2;
                const size_t wc = (h->il2d_col.wc > 0)
                                      ? (size_t)h->il2d_col.wc
                                      : rn;
                if (!dre)
                    dre = sre; /* in-place convenience */
                /* INC-C: the raced MT walk of the banked route -- the
                 * chain's bands/strips/block (self-contained units because
                 * rows commute: the same fact that legalizes tfuse), the
                 * turn's and the skewed pass's row slabs (2026-09-24).
                 * Declines back to the serial walk below when it cannot
                 * engage. */
                if (h->il2d_col.colmt && h->nthreads > 1 &&
                    _il2d_c2c_mt(h, sre, dre, dir, h->nthreads))
                    return;
                if (h->il2d_turn)
                {   /* the TURN route (2026-09-23): the whole plane through
                     * the 1D engine -- rows turned into the N2 x N1
                     * scratch, the columns as its rows, one back-turn */
                    _il2d_turn_exec(h, dir, sre, dre);
                    return;
                }
                if (h->il2d_csk)
                {   /* the SKEWED column pass (2026-09-23): the single column
                     * stage into the skewed scratch, the rows from it into
                     * the plane */
                    _il2d_csk_exec(h, dir, sre, dre);
                    return;
                }
                if (h->il2d_rfw > 0 && !h->il2d_fs_tw)
                {   /* ROWS FIRST (2026-11-24): the rows source -> destination, then the
                     * column chain in place on the destination in strips */
                    _il2d_rfw_exec(h, dir, sre, dre);
                    return;
                }
                if (h->il2d_col.blu && h->il2d_col.tpc)
                {   /* PRIME N1: the TURNED pass (2026-09-24), then the rows */
                    _il2d_tpc_cols_range(&h->il2d_col, sre, dre, rn, 0, rn, !fwd);
                    _il2d_rows_exec(h, 0, dir, dre, rn, rn, 0, 1, (size_t)h->N);
                    return;
                }
                if (h->il2d_col.blu)
                { /* ODD/PRIME N1: the column-axis Bluestein — the
                   * shared pipeline (_il2d_blu_cols), then the rows
                   * (commute). n1 NATURAL on this route. */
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
                /* strip loop-interchange: all stages depth-first per
                 * column strip — the strip stays cache-resident
                 * across stages (one DRAM sweep, not nst). Legal
                 * because columns are independent within the column
                 * pass; Gs stays the FULL row pitch. wc = rn is the
                 * untiled M2 walk, path-identical. */
                if (h->il2d_col.nat && h->il2d_col.wl > 0)
                {
                    /* ── NATURAL BANDED walk (2026-09-05): the natural
                     * pass with the scrambled walk's cache banding.
                     * fwd = wide prefix stages 0..cut-1 sre -> natscr
                     * (stage 0 is the OOP move, the rest in place),
                     * then per band of wl rows: the suffix stages
                     * cut..nst-2 in place on the band, the band's leaf
                     * blocks SCATTERED to their natural rows of dre
                     * (perm is block-affine: block b's R rows land at
                     * perm[bR] + r*(N1/R)), and (tfuse) the row pass
                     * of exactly those rows while hot. Same kernel
                     * calls, same tables, same count as the unbanded
                     * natural pass — only the traversal order across
                     * independent blocks differs (bitwise-identical;
                     * the row pass sees the same leaf output either
                     * way, so the MT partitions stay bitwise too).
                     * bwd, staged (2026-10-06, _il2d_nat_bwd_fused): THE
                     * FORWARD'S WALK with the forward kernels and the
                     * backward row child fused after the leaf, the leaf
                     * blocks scattered to the rows (N1 - i) mod N1 (the
                     * inverse DFT along the columns is the forward DFT
                     * with its output index negated): the same memory
                     * pattern as the forward; the MT block and tile arms
                     * run the same shape, so bwd stays bitwise with them.
                     * bwd otherwise (the strided leaf, a strips verdict,
                     * the four-step child) = the mirrored walk: per band
                     * the leaf GATHERS its blocks from sre's natural rows
                     * into the scratch comb, the suffix runs REVERSED on
                     * the band (into dre when nothing is left wide), then
                     * the reversed prefix wide scratch -> dre, the rows
                     * LAST on dre (unfused, bitwise with the strips arm).
                     * The width verdict is a forward measurement anyway. */
                    /* THE PRE-LEAF PLANE AND THE STAGING AT THE NATURAL PASS'S OWN PITCH np
                     * (il2d_col.h VFFT_IL2D_NAT_PITCH): the stage that moves between the
                     * caller's plane and the scratch crosses the two pitches. */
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
                        if (cut > 0)   /* the reversed suffix in place on the scratch */
                            _il2d_col_stages2(scr + 2 * b0 * np, scr + 2 * b0 * np, (int)wl, np, rn,
                                              cut, nst - 1, h->il2d_col.R, h->il2d_col.L, fns, tabs, 1);
                        else           /* nothing left wide: its first stage run moves the band into dre */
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
                    /* ── BANDED walk (the cascade's tcut, 2D form):
                     * fwd = wide prefix stages 0..cut-1, then per
                     * band of wl rows the stage SUFFIX depth-first
                     * (+ tfuse: that band's row pass, while hot).
                     * bwd mirrors the Hermitian chain: per band
                     * rows-bwd then the REVERSED suffix, then the
                     * reversed wide prefix. Same kernel calls, same
                     * tables, same count — only loop order and base
                     * pointers differ (F0: memcmp-identical). */
                    /* Rows commute with every column stage (disjoint
                     * axes), so BOTH directions keep rows LAST in the
                     * band: the band's first op is the OOP-capable
                     * suffix kernel — no copy for OOP bwd. Execution:
                     * fwd = prefix wide, then per band [suffix fwd,
                     * rows]; bwd = per band [suffix REVERSED (the
                     * Hermitian chain), rows-bwd], then prefix
                     * reversed wide (in place on dre by then). */
                    const int cut = h->il2d_col.cut, nst = h->il2d_col.nst;
                    const size_t wl = (size_t)h->il2d_col.wl;
                    vfft_il2p_fn const *fns = fwd ? h->il2d_col.f
                                                  : h->il2d_col.b;
                    vfft_real *const *tabs = fwd ? h->il2d_col.tf
                                              : h->il2d_col.tb;
                    size_t b0;
                    /* the four-step's backward (il2d_fs_tw): its rows carry
                     * the conjugate inter-pass twiddle and must precede
                     * every column stage — unfused rows run here on dst
                     * first, fused rows run first in their band below */
                    const int hookb = (h->il2d_fs_tw != NULL) && !fwd;
                    if (hookb && !h->il2d_col.tfuse)
                    {
                        if (dre != sre)
                            memcpy(dre, sre, 2 * (size_t)h->N * rn * sizeof(vfft_real));
                        _il2d_rows_exec(h, 0, dir, dre, rn, rn, 0, 1, (size_t)h->N);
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
                            /* §10b staged: band -> skewed scratch
                             * (kills the 4KB set-group aliasing,
                             * priced 2.4-3x on wide stages), suffix
                             * + rows there, copy back. count stays
                             * rn: identical arithmetic (F0). */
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
                if (h->il2d_fs_tw && !fwd)
                {   /* the four-step's backward: the twiddled rows first,
                     * then the column pass reversed in place on dst */
                    if (dre != sre)
                        memcpy(dre, sre, 2 * (size_t)h->N * rn * sizeof(vfft_real));
                    _il2d_rows_exec(h, 0, dir, dre, rn, rn, 0, 1, (size_t)h->N);
                    _il2d_col_pass(dre, dre, h->N, rn, wc, h->il2d_col.nst,
                                   h->il2d_col.R, h->il2d_col.L, h->il2d_col.b,
                                   h->il2d_col.tb, 1);
                    return;
                }
                if (h->il2d_col.nat && !fwd && _il2d_nat_bwd_fused(h))
                {   /* the unbanded natural backward through the forward's walk
                     * (2026-10-06): the mids with the forward kernels sre ->
                     * scratch (stage 0 the move), the forward leaf through the
                     * staging with the backward rows fused, scattered to the
                     * rows (N1 - i) mod N1 -- no row sweep */
                    const int nst = h->il2d_col.nst, Rl = h->il2d_col.R[nst - 1];
                    const size_t np = VFFT_IL2D_NAT_PITCH(rn);   /* the scratch and the staging at the natural pass's own pitch */
                    vfft_real *scr = h->il2d_col.natscr;
                    _il2d_col_stages_x(sre, rn, scr, np, h->N, rn, 0, nst - 1,
                                       h->il2d_col.R, h->il2d_col.L, h->il2d_col.f,
                                       h->il2d_col.tf, 0);
                    (void)_il2d_nat_leaf_blocks(h, 0, dir, scr, dre, 0, (size_t)h->N / (size_t)Rl, 1, np);
                    return;
                }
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
            /* OWNER LAW (2026-08-25): the convert wrapper is
             * GONE — an IL 2D c2c plan is native or was refused at
             * create; reaching here without il2d_row is a bug. */
            _vfft_warn("vfft_execute: IL 2D c2c plan without the "
                       "native tier — create/execute wiring bug");
            return;
        }
        else if (h->transform == VFFT_R2C && h->il2d_row)
        {   /* an in-place plan is called with one plane: the door refused two (vfft_execute.h) */
            if (h->il2d_rax_on)
            {   /* the real axis on N1 (il2d_real_axis.h): the form's own walk */
                _il2d_rax_exec_fwd(h, sre, dre);
                return;
            }
            if (h->il2d_tf_on)
            {   /* the fused walk (il2d_real_fuse.h): the rows fused into stage 0 by digit */
                _il2d_tf_exec_fwd(h, sre, dre);
                return;
            }
            if (h->il2d_rcsk_on)
            {   /* the skewed plane (il2d_real_pitch.h): the one-kernel pass off the aliasing pitch */
                _il2d_rcsk_exec_fwd(h, sre, dre);
                return;
            }
            /* ── native IL 2D REAL fwd (fft2d_real_il_design.md): the
             * batched TC K=N1 zr2c row door does the OOP move (real rows
             * at pitch N2 -> CCE half-spectrum plane at pitch hp1), then
             * the column chain runs IN PLACE over the hp1 columns.
             * Two-phase law (§2.5): the Hermitian fold is R-linear and
             * does not commute with the column stages — ALL rows fold
             * before column stage 0. nst>1 leaves the N1 axis
             * digit-reversed (the scrambled contract); rows (CCE bins)
             * stay natural. dir is ignored (r2c = forward math, the 1D
             * contract). */
            _il2d_real_rows_fwd(h, sre, dre);
            /* INC-3: the column pass as it serves -- the plan's form, threaded
             * under the colmt verdict (band or strip arm, both pure loop
             * restrictions => bitwise identical), serial when the threaded
             * walk cannot engage or the verdict is serial (the dispatcher). */
            _il2d_real_cols(h, dre, dre, /*reverse=*/0);
        }
        else if (h->transform == VFFT_C2R && h->il2d_row)
        {
            /* ── native IL 2D REAL bwd: the reversed column chain (the
             * Hermitian-transpose pair — conjugated tables pre-butterfly,
             * consuming the r2c pair's scrambled-N1 comb) moves the
             * caller's z into the il2d_rscr plane on its FIRST executed
             * stage (§2.6 input-preserving contract), then the batched TC
             * K=N1 c2r row door folds rows scratch -> the caller's real
             * plane. In place (every thread count, 2026-12-03), and out of
             * place under the destroy_input permission on T > 1 threads
             * (policy_il.h, 2026-12-02), the chain lands on the caller's z
             * instead and the rows read it there. dir is ignored (c2r =
             * inverse math, unnormalized: caller divides by N1*N2). */
            if (h->il2d_tf_on)
            {   /* the fused walk's c2r twin (il2d_real_fuse.h): the column-inverse plane never written */
                _il2d_tf_exec_bwd(h, sre, dre);
                return;
            }
            if (h->il2d_cxd_on && h->il2d_cxd_leaf && ((const void *)sre != (const void *)dre || h->il2d_ip))
            {   /* the destroying form (the request's permission; one thread): the
                 * column kernel in place on the caller's plane, the rows from it
                 * (never on an aliased call of an out-of-place plan: the rows would read
                 * what they write; an in-place plan's rows read and write row by row) */
                _il2d_cxd_cols(h, (vfft_real *)sre);
                _il2d_real_rows_bwd(h, sre, dre);
                return;
            }
            if ((const void *)sre == (const void *)dre && !h->il2d_ip)
            {   /* an aliased call of an out-of-place plan: the column-inverse plane (the rows must not read what
                 * they write) */
                _il2d_real_cols(h, sre, h->il2d_rscr, /*reverse=*/1);
                _il2d_real_rows_bwd(h, h->il2d_rscr, dre);
                return;
            }
            /* the columns (threaded under the colmt verdict, the dispatcher) onto the column-inverse plane or the
             * caller's z (il2d_cip), the rows from where they landed */
            _il2d_c2r_whole(h, (vfft_real *)sre, dre);
        }
        return;
    }
    if (h->transform == VFFT_C2C && h->placement == VFFT_INPLACE)
    {
    /* interleaved z contract: the IL engines only (the convert executor
       * was deleted 2026-09-03). Padded plans can't get here:
       * batch+INTERLEAVED is rejected at create. */
        if (h->k1_mono_ilf)
        { /* MONO tier in place (2026-09-04): the alias-tolerant n1c solo,
           * one leg, z -> z legal by construction (no __restrict__). */
            vfft_real *zo = dre ? dre : (vfft_real *)sre;
            (dir == VFFT_FORWARD ? h->k1_mono_ilf : h->k1_mono_ilb)
                (sre, 0, zo, 0, 0, 0, 1, 0, 1, 0, 1);
            return;
        }
        if (h->k1il2p || h->k1il3p || h->k1ilpr || h->k1ilfd || h->k1ztt || h->k1fs)
        { /* Phase B (il_coverage_plan.md): sub-2048 native IL tier,
           * ALIASED — two-stage engines through internal scratch, zout
           * written only by the last stage (alias-gated, A3 record);
           * ilprime documents zin==zout safe in both methods.
           * Attach implies verdict (the ord=scr mode cell, mode=ILP);
           * all order spellings land here (identity under SCRAMBLED —
           * Phase A; primes/single-stage are natural = FREE). */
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
            {   /* the flat DIT, z -> z legal (the leaf consumes zin first) */
                _ilfd_serve(h, dir, sre, zo);
            }
            else if (h->k1ztt)
            {   /* ZTURN-T, z -> z legal (the ingest consumes zin first) */
                _ztt_serve(h, dir, sre, zo);
            }
            else if (h->k1fs)
            {   /* the four-step in place: the 2D child in place, the natural
                 * class through its scratch plane */
                _k1x_fs(h, dir, sre, zo);
            }
            else
                _ilpr_serve(h, dir, sre, zo);
            return;
        }
        /* OWNER LAW (2026-09-03): no split-behind-convert engine for an
         * interleaved caller. An in-place interleaved handle with none of
         * the IL engines attached is a create bug, never a slow path. */
        _vfft_warn("vfft_execute: in-place IL c2c plan (N=%d) without an IL "
                   "engine — create/execute wiring bug; output NOT computed",
                   h->N);
        return;
    }
    if (h->transform == VFFT_C2C && h->placement == VFFT_OUTOFPLACE)
    {
    /* z -> z, by the committed axis (signature already validated). */
        if (h->k1_on)
        { /* K=1 engine (§13), IL routes; natural order both directions. */
            int fwd = (dir == VFFT_FORWARD);
            switch (h->k1_il_route)
            {
            case VFFT_K1_IL_MONO:
                /* ONE LEG: Ls = OLs = 1, count = 1 (the solo kernels
                 * index zin[2*(r*Ls + k)]); mono64 voids every size_t. */
                (fwd ? h->k1_mono_ilf : h->k1_mono_ilb)(sre, 0, dre, 0,
                                                        0, 0, 1, 0, 1, 0, 1);
                return;
            case VFFT_K1_IL_2P_PURE:
                /* Route truthfulness at create makes k1il2p non-NULL for this route; the guard
                 * is defensive — an unresolvable bwd arm breaks to convert, never to silence. */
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
                break; /* -> convert fallback (NEVER a silent no-op) */
            case VFFT_K1_IL_CHAIN3:
                /* 3-STAGE PURE-IL CHAIN (odd·2^k N): both directions
                 * gated (fwd 12/12, bwd 13/13 — il_odd_chain.md). Route
                 * truthfulness guarantees k1il3p != NULL here; the guard
                 * is defensive, falling to convert, never to silence. */
                if (h->k1il3p)
                {
                    if (fwd)
                        vfft_il3p_execute_fwd(h->k1il3p, sre, dre);
                    else
                        vfft_il3p_execute_bwd(h->k1il3p, sre, dre);
                    return;
                }
                break; /* -> convert fallback (NEVER a silent no-op) */
            case VFFT_K1_IL_FLAT:
                /* the FLAT mixed-radix DIT (odd N): both directions,
                 * natural order; route truthfulness at create makes
                 * k1ilfd non-NULL here, the guard is defensive. */
                if (h->k1ilfd)
                {
                    _ilfd_serve(h, dir, sre, dre);
                    return;
                }
                break; /* -> convert fallback (NEVER a silent no-op) */
            case VFFT_K1_IL_ZTT:
                /* ZTURN-T: both directions, natural order; route
                 * truthfulness at create makes k1ztt non-NULL here. */
                if (h->k1ztt)
                {
                    _ztt_serve(h, dir, sre, dre);
                    return;
                }
                break; /* -> convert fallback (NEVER a silent no-op) */
            case VFFT_K1_IL_FS:
                /* the four-step: both directions, both classes */
                if (h->k1fs)
                {
                    _k1x_fs(h, dir, sre, dre);
                    return;
                }
                break;
            case VFFT_K1_IL_PRIME:
                /* PRIME N via Rader/Bluestein on IL inner plans
                 * (il_prime.h); both directions, natural order,
                 * unnormalized inverse like every IL bwd. */
                if (h->k1ilpr)
                {
                    _ilpr_serve(h, fwd ? VFFT_FORWARD : VFFT_BACKWARD, sre, dre);
                    return;
                }
                break; /* -> convert fallback (NEVER a silent no-op) */
            default:
                break; /* no IL route emitted for this N -> wiring bug below
                        * fallback below (NEVER a silent no-op) */
            }
        }
        /* No native z route on this cell (K>1, cascade-uncovered N, or
         * no K=1 IL route): convert around the split engines. */
        /* OWNER LAW (2026-09-03): the OOP create refuses an interleaved
         * request with no IL route; reaching here is a wiring bug. */
        _vfft_warn("vfft_execute: OOP IL c2c plan (N=%d K=%zu) without an IL "
                   "engine — create/execute wiring bug; output NOT computed",
                   h->N, h->K);
        return;
    }
}

#endif /* VFFT_IL_EXECUTE_H */
