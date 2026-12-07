/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/*!
 * @file il2d_real_fuse.h
 * @brief A form of a 2D real plan with the rows fused into the first column stage, and the
 *        rest of the chain run by tiles.
 *
 * Why. The standard R2C walk runs the row pass over the whole plane, and then the natural
 * column pass: stage 0 from the plane into the plane before the last stage (natscr), the
 * middle stages in place there, and the last stage back to the plane. On a plane larger
 * than the L2, the rows write the whole plane, and stage 0 reads it all again. This form
 * goes by the digits of stage 0 instead:
 * @verbatim
 *   for each digit d of stage 0, d < D0 = N1 / R0:
 *     rows     the row pass over the rows d + j D0, j < R0, which are the legs of the
 *              butterfly of digit d, into a dense staging of R0 rows at the pitch P. The
 *              row pass of the plan runs on that set of rows: the rows kernel at the
 *              stride of the set, a 1D real plan for each row, or the row plan for each row
 *     stage 0  digit d of stage 0: from the staging, with legs one staging row apart, into
 *              natscr, with legs D0 rows apart, at the rows d + j D0: what the standard
 *              pass writes
 *   for each sub-transform t that stage 0 leaves, t < R0, the rows [t D0, (t+1) D0) of
 *   natscr:
 *     middle   the stages 1 .. nst-2, in place on the tile
 *     last     the last stage over the blocks of the tile, staged or not as the plan has
 *              it, to the natural rows of the plane
 * @endverbatim
 * Every row is finished before a column stage reads it. That is what a real plan needs: the
 * fold of a real row does not commute with the column stages. What the form gives up is
 * only the order "every row before stage 0". The values are those of the standard walk, bit
 * for bit, up to the staged form of the last stage: the same kernels and the same calls, in
 * another order. C2R runs the mirror: for each tile the gather of the last stage and the
 * middle stages in reverse, and then, for each digit, stage 0 into the staging and the
 * backward rows of that digit from it; the work plane is not written.
 *
 * The form is a candidate, and never a default (vfft_policy_il2d_tfuse_ok in
 * il/planning/policy_il.h). It is raced at create against the standard walk on the whole
 * transform, after a check that the two give the same output to 1e-10, and it has to win by
 * the margin of the races. The choice is recorded on the row of the real plan, at its thread
 * count: tf=1 or 0 for R2C, tf_c2r= for C2R. VFFT_IL2D_TF and VFFT_IL2D_TF_C2R set it by
 * hand, and nothing is then recorded. The form needs a natural chain of two stages or more
 * whose first stage is a kernel, without bands, with the plane before the last stage. It is
 * not for a column pass that is one kernel call, for a prime column, or for the form with
 * the real transform along N1, which has a walk of its own. One thread.
 *
 * vfft.c includes it after il/rank2/il2d_real_axis.h and before vfft_execute.h.
 */
#ifndef VFFT_IL2D_REAL_FUSE_H
#define VFFT_IL2D_REAL_FUSE_H

//! Tells whether the plan is a candidate for the fused form.
static int _il2d_tf_admits(const struct vfft_plan_s *h, const vfft_cfg_t *cfg)
{
    const vfft_ilcol_t *c = &h->il2d_col;
    if (h->transform == VFFT_C2R && (h->il2d_cxd_on || !h->il2d_rscr))
        return 0; //! that C2R form has a walk of its own; the standard one needs the work plane
    //! Stage 0 has to be a kernel, and not the engine of a Rader stage.
    return h->il2d_row && !h->il2d_rax_on && !h->il2d_cx_leaf && c->nat && c->nst >= 2 && c->f[0] && !c->blu && !c->tpc &&
           c->wl == 0 && c->natscr && c->natperm && vfft_policy_il2d_tfuse_ok(cfg, h->nthreads);
}

//! Frees the staging, and turns the form off.
static void _il2d_tf_free(struct vfft_plan_s *h)
{
    vfft_aligned_free(h->il2d_tf_stg);
    h->il2d_tf_stg = NULL;
    h->il2d_tf_P = 0;
    h->il2d_tf_on = 0;
}

//! The fused R2C walk: from x, N1 x N2 reals, to z, the half-spectrum plane in natural order.
static void _il2d_tf_body(const void *v, const double *x, double *z)
{
    struct vfft_plan_s *h = (struct vfft_plan_s *)v;
    const vfft_ilcol_t *c = &h->il2d_col;
    const size_t N1 = (size_t)h->N, hp1 = c->rn, P = h->il2d_tf_P;
    const int nst = c->nst, R0 = c->R[0], Rl = c->R[nst - 1];
    const size_t D0 = N1 / (size_t)R0;
    double *scr = c->natscr, *stg = h->il2d_tf_stg;
    double *stage = h->il2d_cx_st ? c->natstage : NULL;
    size_t d, t;
    for (d = 0; d < D0; d++)
    {
        _il2d_rows_fwd_set(h, x, d, D0, (size_t)R0, stg, P);
        /* Digit d of stage 0: from the R0 rows of the staging, with legs P apart, into the rows
         * d + j D0 of natscr, with legs D0 rows apart, with the twiddle records of the digit. */
        c->f[0](stg, NULL, scr + 2 * d * hp1, NULL, c->tf[0] + d * (size_t)(R0 - 1) * VFFT_IL_T2CREC, NULL,
                P, P, D0 * hp1, 1, hp1);
    }
    //! Each tile: the middle stages in place, and the last stage to the natural rows of z.
    for (t = 0; t < (size_t)R0; t++)
    {
        double *tile = scr + 2 * t * D0 * hp1;
        if (nst > 2)
            _il2d_col_stages(tile, tile, (int)D0, hp1, 1, nst - 1, c->R, c->L, c->f, c->tf, 0);
        _il2d_nat_leaf_range(scr, z, (int)N1, hp1, hp1, Rl, c->f[nst - 1], c->natperm,
                             t * D0 / (size_t)Rl, (t + 1) * D0 / (size_t)Rl, 0, stage);
    }
}
/*! Runs the fused R2C walk, entered at the stack alignment of the row pass where it has one:
 *  the kernels of the row pass are the ones that spill. */
static void _il2d_tf_exec_fwd(struct vfft_plan_s *h, const double *x, double *z)
{
    if (h->il2d_rx_on && h->il2d_rx_stk >= 0)
        _il2d_rowx_call(_il2d_tf_body, h, x, z, h->il2d_rx_stk);
    else
        _il2d_tf_body(h, x, z);
}

/*! The fused C2R walk: from z, the half-spectrum plane in natural order, to y, N1 x N2 reals.
 *  For each tile, the gather of the last stage, and the middle stages in reverse; then, for
 *  each digit, digit d of stage 0 into the staging, and the backward rows of that digit
 *  from it. The work plane (il2d_rscr) is never written. */
static void _il2d_tf_body_bwd(const void *v, const double *z, double *y)
{
    struct vfft_plan_s *h = (struct vfft_plan_s *)v;
    const vfft_ilcol_t *c = &h->il2d_col;
    const size_t N1 = (size_t)h->N, hp1 = c->rn, P = h->il2d_tf_P;
    const int nst = c->nst, R0 = c->R[0], Rl = c->R[nst - 1];
    const size_t D0 = N1 / (size_t)R0;
    double *scr = c->natscr, *stg = h->il2d_tf_stg;
    size_t d, t;
    for (t = 0; t < (size_t)R0; t++)
    {
        double *tile = scr + 2 * t * D0 * hp1;
        _il2d_nat_leaf_range(z, scr, (int)N1, hp1, hp1, Rl, c->b[nst - 1], c->natperm,
                             t * D0 / (size_t)Rl, (t + 1) * D0 / (size_t)Rl, 1, NULL);
        if (nst > 2)
            _il2d_col_stages(tile, tile, (int)D0, hp1, 1, nst - 1, c->R, c->L, c->b, c->tb, 1);
    }
    for (d = 0; d < D0; d++)
    {
        c->b[0](scr + 2 * d * hp1, NULL, stg, NULL, c->tb[0] + d * (size_t)(R0 - 1) * VFFT_IL_T2CREC, NULL,
                D0 * hp1, D0 * hp1, P, 1, hp1);
        _il2d_rows_bwd_set(h, stg, P, d, D0, (size_t)R0, y, 0);
    }
}
//! Runs the fused C2R walk, entered at the stack alignment of the row pass where it has one.
static void _il2d_tf_exec_bwd(struct vfft_plan_s *h, const double *z, double *y)
{
    if (h->il2d_rx_on && h->il2d_rx_stk >= 0)
        _il2d_rowx_call(_il2d_tf_body_bwd, h, z, y, h->il2d_rx_stk);
    else
        _il2d_tf_body_bwd(h, z, y);
}

//! Allocates the staging: R0 rows at the pitch of the plane. Returns 0 when out of memory.
static int _il2d_tf_build(struct vfft_plan_s *h)
{
    const size_t hp1 = h->il2d_col.rn, R0 = (size_t)h->il2d_col.R[0];
    h->il2d_tf_P = hp1;
    h->il2d_tf_stg = (double *)vfft_aligned_alloc((2 * R0 * hp1 + 8) * sizeof(double));
    /* Zeroed: for a plan at its own pitch, stage 0 reads the pad columns after the bins, and
     * the rows never write them. */
    if (h->il2d_tf_stg)
        memset(h->il2d_tf_stg, 0, (2 * R0 * hp1 + 8) * sizeof(double));
    return h->il2d_tf_stg != NULL;
}

/*! Records a token on the row of the 2D real plan, and saves the store. Where the row does
 *  not exist yet, it is made first, with the chain of the plan. */
static void _il2d_tf_bank(struct vfft_wisdom_s *W, const vfft_cfg_t *cfg, struct vfft_plan_s *h,
                          int N1, int N2, int ord, int T, const char *tk, const char *val)
{
    if (!W || W->vw2_off_2d)
        return;
    if (vw2_2d_rl_tok_sets(&W->vw2, N1, N2, ord, T, tk, val, h->il2d_ip) != 0)
    {
        vw2_2d_rl_bank(&W->vw2, N1, N2, h->transform == VFFT_C2R, h->il2d_col.R, h->il2d_col.nst, -1, -1, 0,
                       (N1 & (N1 - 1)) ? h->il2d_col.blu : -1, 0.0, ord, T, h->il2d_ip);
        if (vw2_2d_rl_tok_sets(&W->vw2, N1, N2, ord, T, tk, val, h->il2d_ip) != 0)
        {
            fprintf(stderr, "vfft: the 2D real %s verdict NOT banked at %dx%d -- the cell will re-race\n", tk, N1, N2);
            return;
        }
    }
    _vw2_persist(W, cfg);
}

/* The race: the standard walk against the fused walk, on the whole transform, in the
 * direction of the plan. R2C goes from x to z; C2R from z to y, through the work plane, as
 * the plan runs it. */

//! The context of the two candidates.
typedef struct
{
    struct vfft_plan_s *h;
    const double *in;
    double *out;
} _il2d_tf_arm_t;
//! Candidate: the standard walk.
static void _il2d_tf_arm_std(void *v)
{
    _il2d_tf_arm_t *a = (_il2d_tf_arm_t *)v;
    //! The whole C2R as the plan runs it without this form (_il2d_c2r_whole).
    if (a->h->transform == VFFT_C2R)
    {
        _il2d_c2r_whole(a->h, (double *)a->in, a->out);
        return;
    }
    _il2d_real_rows_fwd(a->h, a->in, a->out);
    _il2d_real_cols(a->h, a->out, a->out, /*reverse=*/0);
}
//! Candidate: the fused walk.
static void _il2d_tf_arm_tf(void *v)
{
    _il2d_tf_arm_t *a = (_il2d_tf_arm_t *)v;
    if (a->h->transform == VFFT_C2R)
        _il2d_tf_exec_bwd(a->h, a->in, a->out);
    else
        _il2d_tf_exec_fwd(a->h, a->in, a->out);
}

/*! Sets the form on the plan: by the environment, by the token on the row (tf=, or tf_c2r= for
 *  C2R), or by the race. It runs after the row pass and the column pass are planned (the
 *  standard walk of the race runs them); for R2C, also after the form with the real
 *  transform along N1 is settled. */
static void _il2d_tf_plan(struct vfft_plan_s *h, struct vfft_wisdom_s *W, const vfft_cfg_t *cfg,
                          int N1, int N2, int ord, int T)
{
    const int c2r = h->transform == VFFT_C2R;
    const char *log = getenv("VFFT_IL2D_LOG"), *e = vfft_dev_switch(c2r ? "VFFT_IL2D_TF_C2R" : "VFFT_IL2D_TF");
    char tkb[16];
    const char *tk = _il2d_tkp(h, c2r ? "tf_c2r" : "tf", tkb, sizeof tkb), *dn = c2r ? "c2r " : "";
    h->il2d_tf_on = 0;
    if (!_il2d_tf_admits(h, cfg))
        return;
    //! Set by hand: it goes before the store, and nothing is recorded.
    if (e && e[0])
    {
        if (e[0] == '0')
            return;
        if (_il2d_tf_build(h))
            h->il2d_tf_on = 1;
        else
            _il2d_tf_free(h);
        return;
    }
    if (!W || W->vw2_off_2d)
        return;
    if (!cfg->recalibrate)
    {
        const char *tok = vw2_2d_rl_tok_gets(&W->vw2, N1, N2, ord, T, tk, h->il2d_ip);
        if (tok)
        {
            if (tok[0] != '1')
                return; //! 0: the standard walk
            if (_il2d_tf_build(h))
            {
                h->il2d_tf_on = 1;
                return;
            }
            _il2d_tf_free(h);
        }
    }
    if (!_il2d_tf_build(h))
    {
        _il2d_tf_free(h);
        return;
    }
    {
        const int ip = h->il2d_ip;
        const size_t hp1 = (size_t)N2 / 2 + 1, cp = h->il2d_col.rn, RN = (size_t)N1 * (size_t)N2, CN = 2 * (size_t)N1 * cp;
        //! The planes, in the direction of the plan; in place, the one padded plane.
        const size_t nin = ip ? CN : (c2r ? CN : RN), nout = ip ? CN : (c2r ? RN : CN);
        double *in = (double *)vfft_aligned_alloc((nin + 8) * sizeof(double));
        double *out = (double *)vfft_aligned_alloc((nout + 8) * sizeof(double));
        double *ref = (double *)vfft_aligned_alloc((nout + 8) * sizeof(double));
        _il2d_tf_arm_t as, af;
        vfft_race_arm_t arms[2];
        double ns[2], t0, est, err;
        int reps, win;
        if (!in || !out || !ref)
        {
            vfft_aligned_free(in); vfft_aligned_free(out); vfft_aligned_free(ref);
            _il2d_tf_free(h);
            return;
        }
        {
            unsigned sd = 0x9e3779b9u ^ (unsigned)N1 ^ ((unsigned)N2 << 12);
            size_t j;
            for (j = 0; j < nin + 8; j++)
            {
                sd = sd * 1664525u + 1013904223u;
                in[j] = (double)(sd >> 8) / (double)(1u << 24) - 0.5;
            }
            //! A half-spectrum plane: its DC and Nyquist bins are real, as every transform expects.
            if (c2r)
                for (j = 0; j < (size_t)N1; j++)
                    in[j * 2 * cp + 1] = in[j * 2 * cp + 2 * (hp1 - 1) + 1] = 0.0;
        }
        as.h = h; as.in = in; as.out = ref;
        af.h = h; af.in = in; af.out = out;
        memset(ref, 0, (nout + 8) * sizeof(double));
        memset(out, 0, (nout + 8) * sizeof(double));
        //! In place, each candidate runs on its own copy of the input plane.
        if (ip)
        {
            memcpy(ref, in, (nin + 8) * sizeof(double));
            memcpy(out, in, (nin + 8) * sizeof(double));
            as.in = ref;
            af.in = out;
        }
        _il2d_tf_arm_std(&as);
        _il2d_tf_arm_tf(&af);
        /* In place, the output of a C2R row is its N2 reals, at the pitch 2 cp of the plane. The
         * pad after them is no output: the columns of the standard walk land on the plane
         * itself (_il2d_c2r_whole), and the fused walk never writes there. So the check
         * compares the real outputs only. */
        if (ip && c2r)
        {
            double e = 0.0, mx = 0.0;
            size_t r, j;
            for (r = 0; r < (size_t)N1; r++)
                for (j = 0; j < (size_t)N2; j++)
                {
                    const double d = fabs(out[r * 2 * cp + j] - ref[r * 2 * cp + j]);
                    if (!(d <= e))
                        e = d;
                    if (fabs(ref[r * 2 * cp + j]) > mx)
                        mx = fabs(ref[r * 2 * cp + j]);
                }
            err = mx > 0.0 ? e / mx : e;
        }
        else
            err = _zrpr_relerr(out, ref, nout);
        if (!(err < 1e-10))
        {
            fprintf(stderr, "[il2d-real] %stf %dx%d: the fused walk FAILS the gate (rel %.2e) -- dropped\n", dn, N1, N2, err);
            vfft_aligned_free(in); vfft_aligned_free(out); vfft_aligned_free(ref);
            _il2d_tf_free(h);
            return;
        }
        arms[0].name = c2r ? "columns-then-rows" : "rows-then-columns"; arms[0].run = _il2d_tf_arm_std; arms[0].ctx = &as;
        arms[1].name = "fused"; arms[1].run = _il2d_tf_arm_tf; arms[1].ctx = &af;
        _vfft_create_race_count++;
        t0 = vfft_now_ns();
        _il2d_tf_arm_std(&as);
        est = vfft_now_ns() - t0;
        reps = (int)(3.0e5 / (est > 1.0 ? est : 1.0));
        if (reps < 1) reps = 1;
        if (reps > 4096) reps = 4096;
        //! In place the plane grows by N1 N2 with every pass: few runs keep a sample finite.
        if (ip && reps > 32) reps = 32;
        {
            _il2d_ip_reset_t rs = { out, in, nin + 8 };
            //! The median of 9 samples, the order alternated, one untimed pass first.
            vfft_race_proto_t proto = { 9, reps, VFFT_RACE_MEDIAN, 1, 1, NULL, NULL, 1, 0 };
            //! In place: both on the one plane, which is laid again before every sample.
            if (ip)
            {
                as.in = as.out = out;
                af.in = af.out = out;
                proto.reset = _il2d_ip_reset;
                proto.reset_ctx = &rs;
            }
            vfft_race_run(&proto, arms, 2, ns);
        }
        win = vfft_race_beats(ns[1], ns[0], VFFT_RACE_HYST);
        if (log)
            fprintf(stderr, "[il2d-real] %stf %dx%d race: reps=%d | %s=%.0f fused (stage 0 by digit, %d tiles of %d rows)=%.0f -> %s\n",
                    dn, N1, N2, reps, arms[0].name, ns[0], h->il2d_col.R[0], N1 / h->il2d_col.R[0], ns[1], win ? "fused" : arms[0].name);
        vfft_aligned_free(in); vfft_aligned_free(out); vfft_aligned_free(ref);
        if (win)
            h->il2d_tf_on = 1;
        else
            _il2d_tf_free(h);
        _il2d_tf_bank(W, cfg, h, N1, N2, ord, T, tk, win ? "1" : "0");
    }
}

#endif // VFFT_IL2D_REAL_FUSE_H
