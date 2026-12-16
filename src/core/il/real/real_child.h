/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/*!
 * @file real_child.h
 * @brief The 1D real transform inside a real-to-real plan, created as a child plan.
 *
 * A DST-II or DST-III plan (il/real/dst.h), a DCT-II or DCT-III plan (il/real/dct.h), a DCT-I
 * or DST-I plan (il/real/dct1_dst1.h), and a DCT-IV or DST-IV plan of an odd length
 * (il/real/dct4_dst4.h) each run one 1D real transform between two passes of their own. That
 * transform is a part of the real-to-real plan, and has no row of its own in the store
 * (il/wisdom/wisdom2_child.h). It is created on a private store that is filled from the row
 * of the real-to-real plan; it reads its rows there, or races; and what it recorded goes
 * back on the row of the real-to-real plan, under the prefix of that plan. Its races run in
 * the role of the plan (il/real/real_role.h): every candidate is timed as one whole
 * real-to-real transform, the two passes with the candidate between them, and the fastest
 * whole transform wins. A real-to-real create never reads or writes an R2C or a C2R row.
 *
 * That is the measuring planner. Under the estimate (vfft_api.h) the transform is planned by
 * formulas: nothing is measured, and no store is read or written.
 */
#ifndef VFFT_IL_REAL_CHILD_H
#define VFFT_IL_REAL_CHILD_H
#ifndef VFFT_FLOAT // double precision only: the float library has 1D complex transforms only

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "il/real/real_role.h"         // the role in which the real transform is raced
#include "il/wisdom/wisdom2_real_il.h" // the row of a real-to-real plan
#include "il/wisdom/wisdom2_child.h"   // the private store; the rows of the child on that row

//! What a real-to-real plan asks of _real_child_create.
typedef struct
{
    int t;           //!< the transform of the plan, in the words of the store (VW2_T_DST2, ...)
    int N;           //!< the length of the plan
    const char *pre; //!< the prefix of the child on the row of the plan: "dst_", "dct_"
    const char *eng; //!< the value of eng= on the row
    int n;           //!< the length of the child
    int is_c2r;      //!< a C2R; else an R2C
    //! The role: one whole transform, with the candidate h inside.
    void (*run)(void *ctx, struct vfft_plan_s *h);
    void *ctx;
} _real_child_t;

//! Defined in il/estimate/c2c_estimate_il.h.
static vfft_plan _vfft_create_estimate(const vfft_cfg_t *cfg);

/*!
 * @brief Creates the real transform that rc names, out of place, for the real-to-real request
 *        cfg.
 *
 * With est, it is planned by formulas. Else it is a child plan in the role of the plan. Its
 * private store *Sp is filled from the row of the plan in W; it is empty when the row holds
 * no rows of the child, or when there is no store. The create runs on that store and saves
 * nothing, and every candidate of a race is timed by rc->run. Where the child raced, or the
 * row did not hold its rows yet, the row of the plan is recorded anew, with the time of one
 * whole transform from the winner of the child, and with the rows of the child under
 * rc->pre.
 *
 * @param cfg      the real-to-real request
 * @param W        the wisdom bundle
 * @param rc       what to create, and the role
 * @param est      1: planned by formulas
 * @param Sp       receives the private store of the child
 * @param changed  set to 1 when the row of the plan was recorded: the caller saves
 * @return the plan; NULL when the create refused, and its warning stands
 */
static struct vfft_plan_s *_real_child_create(const vfft_cfg_t *cfg, struct vfft_wisdom_s *W, const _real_child_t *rc,
                                              int est, struct vfft_wisdom_s **Sp, int *changed)
{
    vfft_cfg_t c = *cfg;
    c.transform = rc->is_c2r ? VFFT_C2R : VFFT_R2C;
    c.dims = 1;
    c.n[0] = rc->n;
    c.howmany = 1;
    c.layout = VFI_LAYOUT_IL;
    c.placement = VFFT_OUTOFPLACE;
    c.order = VFI_ORDER_DEFAULT;
    c.batch_geom = VFFT_BATCH_DEFAULT;
    c.owned_buffers = 0;
    c.destroy_input = 0;
    if (est)
        return (struct vfft_plan_s *)_vfft_create_estimate(&c);
    {
        const int T = _vfft_plan_threads(cfg), usable = W && !W->vw2_off_oop;
        struct vfft_plan_s *ch;
        vw2_key_t pk;
        vw2_r2r_key(&pk, rc->t, rc->N, T);
        *Sp = vfft_child_store_for(usable ? &W->vw2 : NULL, &pk, rc->pre);
        if (!*Sp)
        {
            _vfft_warn("vfft_create: %s N=%d: out of memory (the real FFT's store)", _vfft_tname(cfg->transform), rc->N);
            return NULL;
        }
        c.wisdom = (vfft_wisdom *)*Sp;
        c.wisdom_write = 0; //! a plan on a private store never saves
        _real_il_role.run = rc->run;
        _real_il_role.ctx = rc->ctx;
        _real_il_role.transform = (int)c.transform;
        _real_il_role.N = rc->n;
        ch = (struct vfft_plan_s *)_vfft_create_cfg(&c);
        memset(&_real_il_role, 0, sizeof _real_il_role);
        if (ch && usable && (*Sp)->vw2.nrec > 0 &&
            (vfft_child_store_raced(*Sp) || !vfft_child_row_has(vfft_child_parent_row(&W->vw2, &pk), rc->pre)))
        {
            vw2_key_t ck;
            const vw2_rec_t *cr;
            const char *nsv;
            vw2_real_il_key(&ck, rc->n, rc->is_c2r, 0, T);
            cr = vw2_lookup(&(*Sp)->vw2, &ck);
            nsv = cr ? vw2_rec_get(cr, "ns") : NULL;
            if (vw2_r2r_bank(&W->vw2, &pk, rc->eng, nsv ? atof(nsv) : 0.0) == VW2_OK &&
                vfft_child_row_update(&W->vw2, &pk, rc->pre, *Sp))
                *changed = 1;
            else
                fprintf(stderr, "vfft: %s verdict NOT banked at N=%d -- the cell will re-race\n", vw2_t_name[rc->t], rc->N);
        }
        return ch;
    }
}

#endif // VFFT_FLOAT
#endif // VFFT_IL_REAL_CHILD_H
