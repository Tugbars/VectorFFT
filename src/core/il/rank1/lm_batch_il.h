/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/*!
 * @file lm_batch_il.h
 * @brief The lane-major batches of 1D transforms, complex and real, on the column pass.
 *
 * K >= 2 transforms of length N in the lane-major geometry (VFFT_BATCH_LANE_MAJOR): element
 * e of transform t is at z[2 (e K + t)]. The plane is N rows of K complex values at the
 * pitch K: the column plane of a 2D plan with N1 = N and N2 = K, and no row pass. So the
 * plan owns one descriptor of a column pass (il/rank2/il2d_col.h), built by the builder of a
 * column pass at (N, K) for this plan, and recorded on the row of this plan: the 1D row at
 * q = K among the lane-major rows; the row at q = K of a contiguous batch is another row.
 * The column pass runs the plan: the serial pass with its lane tile (sw=), and the threaded
 * forms, as raced at the thread count of the plan (cmt=, mtarm=, msw=).
 *
 * The batch has everything that the column axes of the 2D and 3D plans have: the chain race,
 * here over the serial forms of the batch (each chain at its lane tiles, in the placement of
 * the plan, with the tile of the winner kept); the Rader stage, with the race of its inner
 * chain and its width; the race of the forms; natural order, by the transposed pass below;
 * the Bluestein and the turned prime pass at a prime N. Both placements: the pass runs in
 * place on the plane. Both orders: natural, or the scrambled order of the chain in each
 * lane.
 *
 * The real batches, R2C and C2R at an even N, are in the second half of the file: a pack, the
 * complex chain of N / 2 and a fold. The group kernels beside them are the pack and the fold
 * of the row pass of a 2D real batch (il/rank2/lm_batch2dr_il.h). An odd N, or N = 2, is in
 * il/rank1/lm_pair_il.h: a short one runs one real kernel over the lanes, a longer odd one
 * reads the lanes in pairs as complex lanes and runs this file's pass at N itself.
 *
 * The geometries are never raced against each other here: a lane-major request runs
 * lane-major, or is refused with the reason.
 *
 * vfft.c includes it after il/rank2/il2d_tier.h (the builder of a column pass, the passes,
 * their threaded forms and the frame of the races) and before il/il_create.h.
 */
#ifndef VFFT_IL_LM_BATCH_IL_H
#define VFFT_IL_LM_BATCH_IL_H

/*!
 * @name The transposed pass: natural order for a lane-major column
 *
 * How it works. The last stage of the chain, which has no twiddles, gathers the natural
 * source into the plane of the pass: the R rows of block b are read from the natural rows
 * natperm[b R] + r N / R, and written as R rows one after another. Every other stage then
 * runs in place there in the reverse order, from stage nst - 2 down to stage 0, each with
 * its twiddle before its butterfly. Forward, a stage runs through p[] of the descriptor
 * (vfft_il2p_t2cp_col_fn) over the forward tables tf; backward, through b[] over tb, whose
 * kernels have the twiddle before already. A Rader stage at stage 0 runs through its engine,
 * with the forward twiddle on the way in.
 *
 * In the float library the stages take the kernels of FCP where their radices have them, with
 * signed digits (_lmtx_signed), and the forms on one thread, the tile and the dense lanes go
 * depth first (_lmtx_block): a block of a stage is finished before the next one starts.
 *
 * Why. The matrix of the DFT is symmetric, so this pass is the transpose of the walk that
 * it replaced. That walk ran stage 0 out of place into a scratch plane, and scattered its
 * last stage to the natural rows: two passes out of place and one that scatters, against
 * one that gathers here. One shape serves both directions, on the same chain, permutation
 * and tables. It is faster than the walk by about an eighth, over lengths from the L1 to
 * past the L3, in both directions.
 *
 * The forms. The race tries every one with every chain, at the thread count of the plan
 * (_il2d_race_heat, il/rank2/il2d_tier.h):
 * @verbatim
 *   one thread, wc = 0   Out of place, the plane form: the gather goes into the destination,
 *                        and the stages run in place there. In place, through the scratch
 *                        plane natscr: the gather into it, the stages there, and stage 0
 *                        back into the plane.
 *   one thread, wc = W   Dense strips of W lanes through the strip scratch natsscr[0], at
 *                        the pitch _il2d_scr_pitch: the gather of a strip into it, the
 *                        stages there, stage 0 back into the plane. Either placement.
 *   threaded, natarm 0   By stage: the gather by blocks of the last stage over the workers,
 *                        then each stage by its units of (group, digit); one hand-out for
 *                        each phase.
 *   threaded, natarm 2   The tile: each worker runs the gather and the stages nst - 2 .. 1
 *                        of its own sub-transforms, the blocks of N / R0 rows of stage 1; then
 *                        stage 0 runs by digits over the workers.
 *   threaded, natarm 1   Dense lanes: each worker runs the pass in dense strips over its own
 *                        lanes, in strips of msw lanes, cut at whole cache lines where K
 *                        allows it, else at whole vectors.
 * @endverbatim
 * The forms by stage and the tile go through the scratch plane natscr in either placement,
 * and stage 0 writes the plane. Every form computes every element with the same kernels,
 * tables and operations in the same order, because the cuts between lanes fall on whole
 * vectors: the threaded pass and the pass on one thread agree bit for bit.
 * @{
 */

//! Returns the values of a record in the table of stage s: of one digit.
static inline size_t _lmtx_rec(const vfft_ilcol_t *c, int s)
{
#ifdef VFFT_FLOAT
    if (c->rec[s])
        return c->rec[s];
#endif
    return (size_t)(c->R[s] - 1) * VFFT_IL_T2CREC;
}
/*! Runs stage s over its units [u0, u1) and the lanes [ki, ki + w) of `in`, with row pitch
 *  pin, into the lanes [ko, ko + w) of `out`, with row pitch pout; in place where the two
 *  are the same. A unit is u = g D + d: digit d of group g, where a group is L_s rows. */
static void _lmtx_stage(const vfft_ilcol_t *c, int bwd, const vfft_real *in, size_t pin, size_t ki, vfft_real *out,
                        size_t pout, size_t ko, int s, size_t u0, size_t u1, size_t w)
{
    const int R = c->R[s];
    const size_t L = (size_t)c->L[s], D = L / (size_t)R;
    if (u1 <= u0 || !w)
        return;
    //! A Rader stage: one group whose digits are the units, with the twiddle on the way in.
    if (s == 0 && !c->b[0])
    {
        _il2d_rd0_hook(bwd ? (const void *)c->tb[0] : (const void *)c->tf[0], in, pin, out, pout, ki, ko, w, u0,
                       u1 - u0);
        return;
    }
    {
        const vfft_il2p_fn fn = bwd ? c->b[s] : c->p[s];
        const vfft_real *tab = bwd ? c->tb[s] : c->tf[s];
        const size_t rec = _lmtx_rec(c, s);
        size_t u = u0;
        while (u < u1)
        {
            const size_t g = u / D, d0 = u % D, d1 = (u1 - g * D < D) ? u1 - g * D : D;
            /* With one pitch, one call covers the digits. With two pitches it is one call for
             * each digit: a kernel steps its input and its output by one pitch for each digit. */
            if (pin == pout)
                fn(in + 2 * ((g * L + d0) * pin + ki), NULL, out + 2 * ((g * L + d0) * pout + ko), NULL,
                   tab + d0 * rec, NULL, D * pin, pin, D * pout, d1 - d0, w);
            else
            {
                size_t d;
                for (d = d0; d < d1; d++)
                    fn(in + 2 * ((g * L + d) * pin + ki), NULL, out + 2 * ((g * L + d) * pout + ko), NULL,
                       tab + d * rec, NULL, D * pin, pin, D * pout, 1, w);
            }
            u = g * D + d1;
        }
    }
}
/*! The gather of the last stage, for its blocks [b0, b1): the lanes [ki, ki + w) of the natural
 *  plane `in`, with row pitch rn, go into the lanes [ko, ko + w) of `to`, with row pitch tp,
 *  as R rows one after another for each block. With signed digits the first row of a block can
 *  lie behind the others, and then the kernel gets its address too. */
static void _lmtx_gather(const vfft_ilcol_t *c, int bwd, const vfft_real *in, vfft_real *to, size_t tp, size_t ko,
                         size_t b0, size_t b1, size_t ki, size_t w)
{
    const int Rl = c->R[c->nst - 1];
    const size_t nstride = (size_t)(c->N / Rl) * c->rn;
    const vfft_il2p_fn fn = bwd ? c->b[c->nst - 1] : c->f[c->nst - 1];
    size_t b;
#ifdef VFFT_FLOAT
    for (b = b0; b < b1; b++)
    {
        const int *row = c->natperm + b * (size_t)Rl;
        const vfft_real *first = in + 2 * ((size_t)row[0] * c->rn + ki);
        const vfft_real *from = row[1] > row[0] ? first : in + 2 * ((size_t)row[1] * c->rn + ki) - 2 * nstride;
        fn(from, from == first ? NULL : first, to + 2 * (b * (size_t)Rl * tp + ko), NULL, NULL, NULL, nstride, 0, tp, 0, w);
    }
#else
    for (b = b0; b < b1; b++)
        fn(in + 2 * ((size_t)c->natperm[b * (size_t)Rl] * c->rn + ki), NULL, to + 2 * (b * (size_t)Rl * tp + ko), NULL,
           NULL, NULL, nstride, 0, tp, 0, w);
#endif
}
#ifdef VFFT_FLOAT
/*!
 * @brief Moves the chain of the pass to the kernels of FCP, the flat chain of the float library.
 *
 * Every stage before the last whose radix has a column kernel with signed digits takes it
 * (vfft_il2p_signed_col_fn), with a table of its own, and natperm becomes the map that follows from the
 * signs (_il2d_signed_rows). The last stage has to be a kernel of FCP too, because that one takes the first
 * row of a block from wherever it lies. A chain that has no such last stage stays as it is.
 *
 * @param c    the descriptor, with its chain, its tables and its map
 * @param own  1: c owns the tables and the map, and those that are replaced are freed
 * @return 1; 0 when memory runs out, and c is as it was
 */
static int _lmtx_signed(vfft_ilcol_t *c, int own)
{
    const int last = c->nst - 1;
    vfft_real *tab[8] = {NULL};
    size_t rec[8] = {0};
    int sgn[8] = {0}, s, any = 0, ok, *rows;
    if (!vfft_il2p_first_col_fn(c->R[last], 0))
        return 1;
    for (s = 0; s < last; s++)
        any |= sgn[s] = vfft_il2p_signed_col_fn(c->R[s], 0) != NULL;
    if (!any)
        return 1;
    rows = (int *)vfft_plain_malloc((size_t)c->N * sizeof(int));
    ok = rows != NULL;
    for (s = 0; ok && s < last; s++)
        if (sgn[s])
            ok = (tab[s] = vfft_fcp_column_table(c->L[s], c->R[s], &rec[s])) != NULL;
    if (!ok)
    {
        for (s = 0; s < last; s++)
            vfft_aligned_free(tab[s]);
        free(rows);
        return 0;
    }
    for (s = 0; s < last; s++)
        if (sgn[s])
        {
            if (own)
            {
                vfft_aligned_free(c->tf[s]);
                vfft_aligned_free(c->tb[s]);
            }
            c->tf[s] = c->tb[s] = tab[s];
            c->rec[s] = rec[s];
            c->p[s] = vfft_il2p_signed_col_fn(c->R[s], 0);
            c->b[s] = vfft_il2p_signed_col_fn(c->R[s], 1);
        }
    _il2d_signed_rows(c->N, c->nst, c->R, c->L, sgn, rows);
    if (own)
        free(c->natperm);
    c->natperm = rows;
    return 1;
}
#endif
//! Returns the units of stage s: N / R_s.
static size_t _lmtx_units(const vfft_ilcol_t *c, int s) { return (size_t)c->N / (size_t)c->R[s]; }
//! Returns the blocks of the last stage.
static size_t _lmtx_blocks(const vfft_ilcol_t *c) { return (size_t)c->N / (size_t)c->R[c->nst - 1]; }
#ifdef VFFT_FLOAT
/*! Runs the block of stage s that starts at row p, depth first: the blocks of the next stage inside it, or the
 *  gather of its rows, and then the digits of the stage. The lanes [ki, ki + w) of `in` go into the lanes
 *  [ko, ko + w) of `to`, with row pitch tp. */
static void _lmtx_block(const vfft_ilcol_t *c, int bwd, const vfft_real *in, vfft_real *to, size_t tp, size_t ko,
                        size_t ki, size_t w, int s, size_t p)
{
    const size_t L = (size_t)c->L[s], R = (size_t)c->R[s], D = L / R, Rl = (size_t)c->R[c->nst - 1];
    size_t i;
    if (s == c->nst - 2)
        _lmtx_gather(c, bwd, in, to, tp, ko, p / Rl, (p + L) / Rl, ki, w);
    else
        for (i = 0; i < R; i++)
            _lmtx_block(c, bwd, in, to, tp, ko, ki, w, s + 1, p + i * D);
    _lmtx_stage(c, bwd, to, tp, ko, to, tp, ko, s, p / L * D, (p / L + 1) * D, w);
}
//! Runs everything before stage 0 on the sub-transforms [t0, t1) of stage 0, which are N / R0 rows each.
static void _lmtx_inner(const vfft_ilcol_t *c, int bwd, const vfft_real *in, vfft_real *to, size_t tp, size_t ko,
                        size_t ki, size_t w, size_t t0, size_t t1)
{
    const size_t D0 = (size_t)c->N / (size_t)c->R[0], Rl = (size_t)c->R[c->nst - 1];
    if (c->nst == 2)
        _lmtx_gather(c, bwd, in, to, tp, ko, t0 * D0 / Rl, t1 * D0 / Rl, ki, w);
    else
        for (; t0 < t1; t0++)
            _lmtx_block(c, bwd, in, to, tp, ko, ki, w, 1, t0 * D0);
}
#endif
/*! The plane form over the lanes [k, k + w), out of place: the gather into out, and every
 *  stage in place there. */
static void _lmtx_plane(const vfft_ilcol_t *c, int bwd, const vfft_real *in, vfft_real *out, size_t k, size_t w)
{
    int s;
#ifdef VFFT_FLOAT
    _lmtx_inner(c, bwd, in, out, c->rn, k, k, w, 0, (size_t)c->R[0]);
    s = 0;
#else
    _lmtx_gather(c, bwd, in, out, c->rn, k, 0, _lmtx_blocks(c), k, w);
    s = c->nst - 2;
#endif
    for (; s >= 0; s--)
        _lmtx_stage(c, bwd, out, c->rn, k, out, c->rn, k, s, 0, _lmtx_units(c, s), w);
}
/*! The lanes [k, k + w) through a scratch S with row pitch sp, where they are the lanes from
 *  0: the gather into S, every stage but stage 0 there, and stage 0 back into the plane. It
 *  works in place, because the gather reads every row of the lanes first. */
static void _lmtx_scr(const vfft_ilcol_t *c, int bwd, const vfft_real *in, vfft_real *out, size_t k, size_t w,
                      vfft_real *S, size_t sp)
{
#ifdef VFFT_FLOAT
    _lmtx_inner(c, bwd, in, S, sp, 0, k, w, 0, (size_t)c->R[0]);
#else
    int s;
    _lmtx_gather(c, bwd, in, S, sp, 0, 0, _lmtx_blocks(c), k, w);
    for (s = c->nst - 2; s >= 1; s--)
        _lmtx_stage(c, bwd, S, sp, 0, S, sp, 0, s, 0, _lmtx_units(c, s), w);
#endif
    _lmtx_stage(c, bwd, S, sp, 0, out, c->rn, k, 0, 0, _lmtx_units(c, 0), w);
}
/*! The pass on one thread: dense strips of wc lanes where the strip scratch holds them; else
 *  the plane form out of place, or the pass through the scratch plane in place. */
static void _lmtx_st(const vfft_ilcol_t *c, const vfft_real *src, vfft_real *dst, int bwd, size_t wc)
{
    const size_t K = c->rn;
    if (wc > 0 && c->natsscr && c->nnatsscr >= 1 && wc <= (size_t)c->natswcap)
    {
        size_t k;
        for (k = 0; k < K; k += wc)
        {
            const size_t w = (k + wc < K) ? wc : K - k;
            _lmtx_scr(c, bwd, src, dst, k, w, c->natsscr[0], _il2d_scr_pitch(w));
        }
        return;
    }
    if ((const vfft_real *)dst == src)
        _lmtx_scr(c, bwd, src, dst, 0, K, c->natscr, K);
    else
        _lmtx_plane(c, bwd, src, dst, 0, K);
}
/*! The cut of the lanes for the dense-lanes form: at whole cache lines, or at whole vectors
 *  where the rows are not whole lines apart, on one worker for each grain at most (the
 *  reasons are at _il2d_lanes_grain in il/rank2/il2d_tier.h). It gives the workers (*Tp), the
 *  grain of the cut (*grainp) and the number of grains (*ngp), and returns the widest range
 *  that a worker gets. */
static size_t _lmtx_lane_cut(size_t K, int T, int *Tp, size_t *grainp, size_t *ngp)
{
    const size_t grain = _il2d_lanes_grain(K);
    const size_t ng = (K + grain - 1) / grain;
    if ((size_t)T > ng)
        T = (int)ng;
    *Tp = T;
    *grainp = grain;
    *ngp = ng;
    return grain * ((ng + (size_t)T - 1) / (size_t)T);
}
//! The work of one worker in one phase of the threaded pass: the range [lo, hi) of phase ph.
typedef struct
{
    const vfft_ilcol_t *c;
    const vfft_real *in;
    vfft_real *out;
    size_t lo, hi;
    int bwd, ph, s, tid;
} _lmtx_arg_t;
//! Runs the range of one worker: the gather, one stage, its dense lanes, or its tiles, by ph.
static void _lmtx_tramp(void *v)
{
    const _lmtx_arg_t *a = (const _lmtx_arg_t *)v;
    const vfft_ilcol_t *c = a->c;
    const size_t K = c->rn;
    if (a->lo >= a->hi)
        return;
    if (a->ph == 0)      //! the gather: blocks [lo, hi) of the last stage
        _lmtx_gather(c, a->bwd, a->in, a->out, K, 0, a->lo, a->hi, 0, K);
    else if (a->ph == 1) //! stage s: units [lo, hi)
        _lmtx_stage(c, a->bwd, a->in, K, 0, a->out, K, 0, a->s, a->lo, a->hi, K);
    else if (a->ph == 2)
    {
        //! The dense lanes [lo, hi), in strips of msw lanes; 0: the whole range.
        const size_t sw = c->msw > 0 ? (size_t)c->msw : a->hi - a->lo;
        size_t k;
        for (k = a->lo; k < a->hi; k += sw)
        {
            const size_t w = (k + sw < a->hi) ? sw : a->hi - k;
            _lmtx_scr(c, a->bwd, a->in, a->out, k, w, c->natsscr[a->tid], _il2d_scr_pitch(w));
        }
    }
    else
    {
        /* The tiles [lo, hi): each is a sub-transform of the first stage, a block of N / R0 rows
         * of stage 1. For each tile: the gather of its blocks of the last stage, and then the
         * stages nst - 2 .. 1 inside it. There, stage s has groups of L_s rows, and each of its
         * groups has D_s digits. */
#ifdef VFFT_FLOAT
        _lmtx_inner(c, a->bwd, a->in, a->out, K, 0, 0, K, a->lo, a->hi);
#else
        const size_t D0 = (size_t)c->N / (size_t)c->R[0], Rl = (size_t)c->R[c->nst - 1];
        size_t t;
        int s;
        for (t = a->lo; t < a->hi; t++)
        {
            _lmtx_gather(c, a->bwd, a->in, a->out, K, 0, t * D0 / Rl, (t + 1) * D0 / Rl, 0, K);
            for (s = c->nst - 2; s >= 1; s--)
            {
                const size_t Ds = (size_t)c->L[s] / (size_t)c->R[s], gpt = D0 / (size_t)c->L[s];
                _lmtx_stage(c, a->bwd, a->out, K, 0, a->out, K, 0, s, t * gpt * Ds, (t + 1) * gpt * Ds, K);
            }
        }
#endif
    }
}
//! Runs one phase over `units`, cut evenly over at most T workers; the caller is worker 0.
static void _lmtx_phase(const vfft_ilcol_t *c, int bwd, int ph, int s, size_t units, const vfft_real *in,
                        vfft_real *out, int T)
{
    _lmtx_arg_t a[THREAD_POOL_MAX_DISPATCH];
    int t;
    if ((size_t)T > units)
        T = (int)units;
    if (T < 1)
        T = 1;
    for (t = 0; t < T; t++)
    {
        a[t].c = c; a[t].in = in; a[t].out = out; a[t].bwd = bwd; a[t].ph = ph; a[t].s = s; a[t].tid = t;
        a[t].lo = units * (size_t)t / (size_t)T;
        a[t].hi = units * (size_t)(t + 1) / (size_t)T;
    }
    if (T == 1)
        _lmtx_tramp(&a[0]);
    else
        thread_pool_run(T, _lmtx_tramp, a, sizeof a[0]);
}
/*! Tells whether the threaded form natarm can run on c with T workers, with the dense lanes
 *  in strips of msw (0: the whole range of a worker). The dense lanes need a scratch block
 *  for each worker, and the widest strip must fit in its rows. */
static int _lmtx_mt_engages_w(const vfft_ilcol_t *c, int natarm, int T, int msw)
{
    if (T < 2)
        return 0;
    if (natarm == 1)
    {
        int Tl;
        size_t grain, ng;
        const size_t per = _lmtx_lane_cut(c->rn, T, &Tl, &grain, &ng);
        const size_t widest = (msw > 0 && (size_t)msw < per) ? (size_t)msw : per;
        return Tl >= 2 && c->natsscr && c->nnatsscr >= Tl && widest <= (size_t)c->natswcap;
    }
    return natarm == 0 || natarm == 2;
}
//! The same, with the strip width of the descriptor.
static int _lmtx_mt_engages(const vfft_ilcol_t *c, int natarm, int T)
{
    return _lmtx_mt_engages_w(c, natarm, T, c->msw);
}
/*! Lists the threaded forms of a natural chain that can run on c with T workers, into arms
 *  (the forms, as mtarm) and msws (the strip widths of the dense lanes): by stage; the tile;
 *  the dense lanes over the whole range of each worker; and the dense lanes in strips of
 *  each width of the threaded list that is narrower than that range, for a wide lane count,
 *  as when the first axis runs over the lanes of the other extents. It returns how many
 *  it listed, which is at most 9. */
static int _lmtx_mt_forms(const vfft_ilcol_t *c, int T, int *arms, int *msws)
{
    int lad[6], nl, i, n = 0, Tl;
    size_t grain, ng, per;
    if (T < 2)
        return 0;
    if (_lmtx_mt_engages_w(c, 0, T, 0)) { arms[n] = 0; msws[n++] = 0; }
    if (_lmtx_mt_engages_w(c, 2, T, 0)) { arms[n] = 2; msws[n++] = 0; }
    if (_lmtx_mt_engages_w(c, 1, T, 0)) { arms[n] = 1; msws[n++] = 0; }
    per = _lmtx_lane_cut(c->rn, T, &Tl, &grain, &ng);
    nl = _il2d_sw_ladder(c->N, c->rn, T, lad, 6);
    for (i = 0; i < nl; i++)
        if ((size_t)lad[i] < per && _lmtx_mt_engages_w(c, 1, T, lad[i])) { arms[n] = 1; msws[n++] = lad[i]; }
    return n;
}
/*! Runs the threaded pass in the form that c->natarm names, with T workers. Returns 1 when it
 *  ran; 0 when the form cannot run here, and the caller then runs the pass on one thread. */
static int _lmtx_mt(const vfft_ilcol_t *c, const vfft_real *src, vfft_real *dst, int bwd, int T)
{
    const int ip = (const vfft_real *)dst == src;
    int s;
    T = thread_pool_workers_for(T);
    if (!_lmtx_mt_engages(c, c->natarm, T))
        return 0;
    //! The dense lanes.
    if (c->natarm == 1)
    {
        _lmtx_arg_t a[THREAD_POOL_MAX_DISPATCH];
        int Tl, t;
        size_t grain, ng;
        (void)_lmtx_lane_cut(c->rn, T, &Tl, &grain, &ng);
        for (t = 0; t < Tl; t++)
        {
            a[t].c = c; a[t].in = src; a[t].out = dst; a[t].bwd = bwd; a[t].ph = 2; a[t].s = 0; a[t].tid = t;
            a[t].lo = grain * (ng * (size_t)t / (size_t)Tl);
            a[t].hi = (t == Tl - 1) ? c->rn : grain * (ng * (size_t)(t + 1) / (size_t)Tl);
        }
        thread_pool_run(Tl, _lmtx_tramp, a, sizeof a[0]);
        return 1;
    }
    /* By stage, or the tile: through the scratch plane in either placement. The phases before
     * stage 0 write natscr, and stage 0 writes dst. With the destination itself as the plane,
     * out of place, every execute moved its cache lines twice between the cores: the phases
     * wrote lines that stage 0 of the last execute had left in the cache of another worker,
     * and stage 0 then took them back by digits. Through the scratch, each worker writes the
     * same lines of each plane in every execute. That is clearly faster where a plane fits
     * the caches, and level past them. */
    {
        vfft_real *pl = c->natscr;
        (void)ip;
        if (c->natarm == 2)
            _lmtx_phase(c, bwd, 3, 0, (size_t)c->R[0], src, pl, T);
        else
        {
            _lmtx_phase(c, bwd, 0, 0, _lmtx_blocks(c), src, pl, T);
            for (s = c->nst - 2; s >= 1; s--)
                _lmtx_phase(c, bwd, 1, s, _lmtx_units(c, s), pl, pl, T);
        }
        _lmtx_phase(c, bwd, 1, 0, _lmtx_units(c, 0), pl, dst, T);
    }
    return 1;
}
/*! Builds the strip scratch of the transposed pass: one block for each worker, one at one
 *  thread, of N rows, each row sized for the widest strip that the forms of the plan take
 *  and the L2 holds: the widest of the list for one thread (the serial dense strips,
 *  _lmtx_widths), the whole plane as one strip, and on T threads the widest of the list at
 *  T (the dense lanes in strips, _lmtx_mt_forms; the estimate picks its strip width from the
 *  same list, est__msw_2d) and the range of a worker. Every width of the two lists is at
 *  least 8 lanes and keeps a strip of N rows within the L2, so a block sized for one of
 *  them, with the cache line that each of its rows carries more (_il2d_scr_cap), is at most
 *  half again the L2. Returns 1 when it is built or was there; 0 when no width fits, or
 *  memory ran out. */
static int _lmtx_scr_build(vfft_ilcol_t *c, int N, size_t K, int T)
{
    int lad[6], nl, k, swcap = 0, t;
    const int Tb = T > 1 ? T : 1;
    if (c->natsscr)
        return 1;
    nl = _il2d_sw_ladder(N, K, 1, lad, 6);
    for (k = 0; k < nl; k++)
        if (lad[k] > swcap) swcap = lad[k];
    if (K >= 2 && vfft_policy_fits_l2_lanes((size_t)N, K) && K > (size_t)swcap)
        swcap = (int)K; //! the whole plane as one dense strip
    if (Tb > 1)
    {
        int Tl;
        size_t grain, ng;
        const size_t per = _lmtx_lane_cut(K, Tb, &Tl, &grain, &ng);
        //! The dense lanes in strips: every width of the list at T.
        nl = _il2d_sw_ladder(N, K, Tb, lad, 6);
        for (k = 0; k < nl; k++)
            if (lad[k] > swcap) swcap = lad[k];
        //! The range of a worker of the dense lanes.
        if (Tl >= 2 && vfft_policy_fits_l2_lanes((size_t)N, per) && per > (size_t)swcap)
            swcap = (int)per;
    }
    if (swcap < 2)
        return 0;
    c->natsscr = (vfft_real **)vfft_plain_calloc((size_t)Tb, sizeof *c->natsscr);
    if (!c->natsscr)
        return 0;
    for (t = 0; t < Tb; t++)
    {
        c->natsscr[t] = (vfft_real *)vfft_aligned_alloc((2 * (size_t)N * _il2d_scr_cap((size_t)swcap) + 8) *
                                                     sizeof(vfft_real));
        if (!c->natsscr[t])
        {
            c->nnatsscr = t;
            _il2d_nat_sscr_free(c);
            return 0;
        }
    }
    c->nnatsscr = Tb;
    c->natswcap = swcap;
    c->natdense = 1;
    return 1;
}

//! @}

/*! The column pass of the plan, in one direction. A natural chain runs the transposed pass,
 *  threaded in the form of the plan where the plan is threaded and the form can run. Every
 *  other chain runs its threaded form where the plan is threaded and the pool has workers,
 *  and else its serial pass: a Bluestein or a turned prime axis through the serial column
 *  pass by the descriptor; a plain chain with its lane tile, or, in scrambled order,
 *  through the dense scratch. */
static void _lm_cols(struct vfft_plan_s *h, const vfft_real *src, vfft_real *dst, int reverse)
{
    vfft_ilcol_t *c = &h->il2d_col; //! c->N: the chain; N / 2 for a real batch
    if (c->nat && !c->blu && !c->tpc)
    {
        if (h->nthreads > 1 && c->colmt && _lmtx_mt(c, src, dst, reverse, h->nthreads))
        {
            _vfft_il2d_col_mt_count++; //! counted here, as the 2D plans count theirs
            return;
        }
        _lmtx_st(c, src, dst, reverse, c->wc > 0 ? (size_t)c->wc : 0);
        return;
    }
    if (h->nthreads > 1 && c->colmt && _il2d_cols_mt_desc(c, c->N, src, dst, reverse, h->nthreads, NULL, -1))
    {
        _vfft_il2d_col_mt_count++;
        return;
    }
    /* The serial dense tiles: each tile of wc lanes goes through the dense scratch, in
     * scrambled order. On the plane at its own pitch, the walk meets itself in the cache at a
     * K that is a power of two. The race chooses the width (sw=). */
    if (c->wc > 0 && c->natsscr && c->nnatsscr >= 1 && (size_t)c->wc <= (size_t)c->natswcap &&
        !c->blu && !c->tpc && c->wl <= 0)
    {
        const size_t K = c->rn, wc = (size_t)c->wc;
        vfft_il2p_fn const *fns = reverse ? c->b : c->f;
        vfft_real *const *tabs = reverse ? c->tb : c->tf;
        size_t k;
        for (k = 0; k < K; k += wc)
        {
            const size_t w = (k + wc < K) ? wc : K - k;
            _il2d_col_pass_scr_strip(src, dst, c->N, K, k, w, c->nst, c->R, c->L, fns, tabs, reverse, c->natsscr[0]);
        }
        return;
    }
    if (c->blu || c->wl > 0)
    {
        _il2d_col_exec_st(c, src, dst, reverse, NULL);
        return;
    }
    _il2d_col_pass(src, dst, c->N, c->rn, c->wc > 0 ? (size_t)c->wc : 0, c->nst, c->R, c->L,
                   reverse ? c->b : c->f, reverse ? c->tb : c->tf, reverse);
}
//! The executor of the batch, bound to the plan. It returns 0: it never turns a transform down.
static int _lm_exec(struct vfft_plan_s *h, vfft_dir_t dir, const vfft_real *zin, vfft_real *zout)
{
    _lm_cols(h, zin, zout, dir == VFFT_BACKWARD);
    return 0;
}

/* The choices of the plan beyond the chain: the serial lane tile and the threaded form, raced
 * on a plane in the placement of the plan, and recorded: sw= on the row; cmt= and cmtt= with
 * the chain; mtarm= and msw= beside them. The serial tile comes with the chain when the
 * chain race ran in this build: that race timed every chain in the serial forms that the
 * plan runs (_il2d_race_chains in il/rank2/il2d_tier.h; lmsw of the descriptor). It comes
 * from the row (sw=) when the chain was read from the row. It is raced here only for a chain
 * from a row without sw=, or a chain set by hand. On several threads the threaded form is
 * raced here: the serial form at that tile against the threaded walk, the strips over the
 * whole range of each worker (complex) and the strips at each width; or it is read from the
 * row. Every candidate runs the pass of the plan itself (_lm_cols, or the executor of a real
 * batch), with its settings on the descriptor. A threaded candidate whose pass does not run
 * threaded on this plan is out; the counter of threaded passes tells. */

/*! The workers of the fused strips of a 1D real batch on T threads (_lmr_fused): each takes
 *  eight lanes or more, which are whole cache lines of the reals, so a batch of fewer than
 *  8 T lanes runs on K / 8 of them. */
static inline int _lmr_fused_team(size_t K, int T)
{
    return K / 8 < (size_t)T ? (int)(K / 8) : T;
}
/*! Builds the dense strip scratch of a lane-major batch (the natsscr fields of the descriptor,
 *  freed with it): T blocks, one on one thread, of M rows of _il2d_scr_cap(swcap) complex
 *  values. swcap is the widest width of the list at this thread count; or the whole range of
 *  a worker, where that fits the L2; or the whole plane, on one thread. team is the count of
 *  the workers that share the lanes: the range of a worker is K / team lanes, cut at 8 lanes.
 *  The fused strips of a real batch (the serial tiles and the threaded strips), the serial
 *  dense tiles of a complex batch in both orders, and its scrambled strips run in it. A
 *  natural chain has a builder of its own (_lmtx_scr_build). K, the lanes, is a size_t; a
 *  width that the L2 holds is far below INT_MAX, so swcap stays an int. It returns 1 when
 *  the descriptor has the scratch at the end. */
static int _lm_sscr_build_team(vfft_ilcol_t *c, int M, size_t K, int T, int team)
{
    int lad[6], nl, k, swcap = 0, t;
    const int Tb = T > 1 ? T : 1;
    if (c->natsscr || c->blu || c->tpc)
        return c->natsscr != NULL;
    if (c->nat)
        return _lmtx_scr_build(c, M, K, T); //! a natural chain: its own sizes
    nl = _il2d_sw_ladder(M, K, T, lad, 6);
    for (k = 0; k < nl; k++)
        if (lad[k] > swcap) swcap = lad[k];
    //! The serial tile of a plan on several threads runs in this scratch too, at a width of one thread.
    if (VFFT_POLICY_LM_WALK && T > 1)
    {
        nl = _il2d_sw_ladder(M, K, 1, lad, 6);
        for (k = 0; k < nl; k++)
            if (lad[k] > swcap) swcap = lad[k];
    }
    if (team > 1 && K / (size_t)team >= 8 && vfft_policy_fits_l2_lanes((size_t)M, K / (size_t)team + 8) &&
        K / (size_t)team + 8 > (size_t)swcap)
        swcap = (int)(K / (size_t)team + 8); //! the range of a worker, cut at 8 lanes
    if (T <= 1 && K >= 2 && vfft_policy_fits_l2_lanes((size_t)M, K) && K > (size_t)swcap)
        swcap = (int)K;                   //! the whole plane as one tile
    if (swcap < 2)
        return 0;
    c->natsscr = (vfft_real **)vfft_plain_calloc((size_t)Tb, sizeof *c->natsscr);
    if (!c->natsscr)
        return 0;
    for (t = 0; t < Tb; t++)
    {
        c->natsscr[t] = (vfft_real *)vfft_aligned_alloc((2 * (size_t)M * _il2d_scr_cap((size_t)swcap) + 8) * sizeof(vfft_real));
        if (!c->natsscr[t])
        {
            c->nnatsscr = t;
            _il2d_nat_sscr_free(c);
            return 0;
        }
    }
    c->nnatsscr = Tb;
    c->natswcap = swcap;
    c->natdense = 1;
    return 1;
}
//! The same, with the lanes shared by all T workers.
static int _lm_sscr_build(vfft_ilcol_t *c, int M, size_t K, int T)
{
    return _lm_sscr_build_team(c, M, K, T, T);
}
/*! Builds the scratch of a 1D real batch: the range of a worker is that of its fused strips,
 *  which run on fewer workers than threads where the batch has fewer than eight lanes for
 *  each (_lmr_fused_team). A scratch sized for the range of T workers is too narrow for the
 *  strips there, and the pass would run in the three-phase form on all the workers. */
static int _lmr_sscr_build(vfft_ilcol_t *c, int M, size_t K, int T)
{
    return _lm_sscr_build_team(c, M, K, T, T > 1 ? _lmr_fused_team(K, thread_pool_workers_for(T)) : 1);
}
/*! Keeps the scratch when the choice of the plan runs in it: the fused strips of a real batch
 *  (any threaded form, or a serial tile), the strips or the serial tiles of a complex batch,
 *  the dense strips or the dense lanes of a natural chain. Else it is freed. */
static void _lm_sscr_settle(struct vfft_plan_s *h)
{
    vfft_ilcol_t *c = &h->il2d_col;
    //! A real batch in pairs runs the pass of the complex batch.
    const int real = h->transform != VFFT_C2C && !h->lm_pair && !c->nat;
    const int keep = c->colmt ? (real || c->natarm == 1) : (real || c->wc > 0);
    if (!keep)
        _il2d_nat_sscr_free(c);
}
/* Defined later: the executors of the real batches, below; those of the 2D batches, in
 * il/rank2/lm_batch2d_il.h and il/rank2/lm_batch2dr_il.h; and those of a real plan of rank 4
 * to 7, in il/rank3/fftnd_realn_il.h. */
static int _lmr_exec(struct vfft_plan_s *h, vfft_dir_t dir, const vfft_real *xin, vfft_real *zout);
static int _lmc_exec(struct vfft_plan_s *h, vfft_dir_t dir, const vfft_real *zin, vfft_real *xout);
static int _lmp_exec_r2c(struct vfft_plan_s *h, vfft_dir_t dir, const vfft_real *xin, vfft_real *zout);
static int _lmp_exec_c2r(struct vfft_plan_s *h, vfft_dir_t dir, const vfft_real *zin, vfft_real *xout);
static vfft_plan _vfft_create_lmp_il(const vfft_cfg_t *cfg, struct vfft_wisdom_s *W, int N, size_t K);
static int _lm2d_exec(struct vfft_plan_s *h, vfft_dir_t dir, const vfft_real *zin, vfft_real *zout);
static int _lm2dr_exec_r2c(struct vfft_plan_s *h, vfft_dir_t dir, const vfft_real *xin, vfft_real *zout);
static int _lm2dr_exec_c2r(struct vfft_plan_s *h, vfft_dir_t dir, const vfft_real *zin, vfft_real *xout);
static int _ilrn_exec_r2c(struct vfft_plan_s *h, vfft_dir_t dir, const vfft_real *xin, vfft_real *zout);
static int _ilrn_exec_c2r(struct vfft_plan_s *h, vfft_dir_t dir, const vfft_real *zin, vfft_real *xout);
//! One candidate of the race of the forms: the plan, its planes, and the settings of the candidate.
typedef struct { struct vfft_plan_s *h; vfft_real *z, *zo; int colmt, natarm, msw, wc, ok; char name[24]; } _lm_arm_t;
#ifdef VFFT_FLOAT
/*! After a run out of place on several threads, a candidate exchanges its two buffers. With a
 *  fixed pair the input is written once, before the race, and every core keeps its share of it
 *  in its own cache; in a program the input is written anew before each transform, by the
 *  cores of the transform before. The forms differ in how much a worker reads of what
 *  another one wrote, so a fixed pair names another winner. The values grow without end:
 *  their size, or an overflow, does not change the time of a run. */
static inline void _lm_arm_turn(vfft_real **z, vfft_real **zo, int T)
{
    if (T > 1 && *z != *zo)
    {
        vfft_real *const t = *z;
        *z = *zo;
        *zo = t;
    }
}
#endif
/*! The candidate: sets its settings on the descriptor, and runs the plan. A complex 1D batch
 *  runs the pass. A real batch runs its executor (the fused strips with the settings of the
 *  candidate, or the three-phase form), because the pack and the fold are part of what
 *  the settings of a candidate decide. */
static void _lm_arm_run(void *v)
{
    _lm_arm_t *a = (_lm_arm_t *)v;
    vfft_ilcol_t *c = &a->h->il2d_col;
    c->colmt = a->colmt;
    c->natarm = a->natarm;
    c->msw = a->msw;
    c->wc = a->wc;
    /* One real transform of rank 4 to 7 (il/rank3/fftnd_realn_il.h): the blocks over the clones,
     * and the first axis. A lane-major real batch of that rank (K >= 2) goes below. */
    if (a->h->N4 > 0 && a->h->transform != VFFT_C2C && a->h->K == 1)
    {
        if (a->h->transform == VFFT_R2C)
            _ilrn_exec_r2c(a->h, VFFT_FORWARD, a->z, a->zo);
        else
            _ilrn_exec_c2r(a->h, VFFT_BACKWARD, a->z, a->zo);
    }
    else if (a->h->N2 > 0 && a->h->transform != VFFT_C2C)
    {
        //! A 2D real batch: both axes, with the blocks over the clones.
        if (a->h->transform == VFFT_R2C)
            _lm2dr_exec_r2c(a->h, VFFT_FORWARD, a->z, a->zo);
        else
            _lm2dr_exec_c2r(a->h, VFFT_BACKWARD, a->z, a->zo);
    }
    else if (a->h->transform == VFFT_R2C)
        _lmr_exec(a->h, VFFT_FORWARD, a->z, a->zo);
    else if (a->h->transform == VFFT_C2R)
        _lmc_exec(a->h, VFFT_BACKWARD, a->z, a->zo);
    else if (a->h->N2 > 0)
        _lm2d_exec(a->h, VFFT_FORWARD, a->z, a->zo); //! a 2D batch: both axes
    else
        _lm_cols(a->h, a->z, a->zo, 0);
#ifdef VFFT_FLOAT
    _lm_arm_turn(&a->z, &a->zo, a->h->nthreads);
#endif
}
/*! Lists the widths of the dense strips of a natural chain on one thread: those of the list for
 *  one thread that the strip scratch holds, and the whole plane as one strip (K lanes) where
 *  the scratch holds that. Returns the count, into out; at most 7. */
static int _lmtx_widths(const vfft_ilcol_t *c, int N, size_t K, int *out)
{
    int lad[6], nl, i, n = 0, haveK = 0;
    nl = _il2d_sw_ladder(N, K, 1, lad, 6);
    for (i = 0; i < nl; i++)
        if (c->natsscr && (size_t)lad[i] <= (size_t)c->natswcap)
        {
            out[n++] = lad[i];
            haveK |= (size_t)lad[i] == K;
        }
    if (!haveK && c->natsscr && K >= 2 && K <= (size_t)c->natswcap)
        out[n++] = (int)K;
    return n;
}
/*!
 * @brief Settles the forms of a natural chain of a lane-major batch: the serial form and the
 *        threaded form of the transposed pass.
 *
 * The chain race of this build timed every chain in every form, at the thread count of the
 * plan (_il2d_race_heat in il/rank2/il2d_tier.h), and chose the chain with its form (lmsw,
 * lmmt, lmmsw). Where the pass is the whole transform, as for a 1D complex batch, that is
 * the choice, and it is recorded here. Where the plan runs more than this axis (the other
 * axes of a 2D or 3D batch, the pack and the fold of a real batch), the serial form of the
 * chain race stays, and the threaded form is raced again here, on the whole transform and
 * on the chosen chain: the form with which one axis runs best alone is not the one with
 * which the transform runs best, because the next axis reads what this one leaves in the
 * cache of each core.
 *
 * A chain that was read from its row takes its forms from the row (sw=; cmt=, mtarm= and
 * msw= at its thread count). A row without them, or a chain set by hand, races them on that
 * chain: on one thread, the plane form or the pass through the scratch plane, and the dense
 * strips at each width that the strip scratch holds; on several threads, the form by stage,
 * the tile, and the dense lanes over the range of each worker and in strips.
 *
 * @param h     the plan
 * @param W     the wisdom bundle
 * @param cfg   the request
 * @param key   the key of the row of the column pass
 * @param bcmt  the threaded column pass on the row; -1 where the row holds none
 * @return 0; -1 when the planes of the race could not be allocated, with a warning
 */
static int _lm_race_nat(struct vfft_plan_s *h, struct vfft_wisdom_s *W, const vfft_cfg_t *cfg,
                        const vw2_ilcol_key_t *key, int bcmt)
{
    vfft_ilcol_t *c = &h->il2d_col;
    const int N = c->N, T = h->nthreads;
    const size_t K = c->rn;
    const int ip = h->placement == VFFT_INPLACE && (h->transform == VFFT_C2C || h->N2 > 0);
    const int workers = T > 1 ? thread_pool_workers_for(T) : 1;
    const int usable = W && !W->vw2_off_2d && !cfg->recalibrate;
    //! 1: the executor of the plan is this pass alone.
    const int axis_only = h->transform == VFFT_C2C && h->N2 <= 0;
    /* A real batch in pairs (il/rank1/lm_pair_il.h) runs its executor over K real lanes: its
     * spectrum side has 2 (N / 2 + 1) K doubles, which N K reals never pass. */
    const size_t PN = h->lm_pair ? 2 * ((size_t)h->N / 2 + 1) * h->K
                                 : 2 * (size_t)N * K + (h->transform != VFFT_C2C ? 2 * K : 0);
    _lm_arm_t ac[20];
    vfft_race_arm_t arms[20];
    double ns[20] = { 0 };
    vfft_real *z, *zo, *seed = NULL;
    _il2d_ip_reset_t rs;
    int wid[7], nw, na = 0, i, best = 0, bsw, need_sw, need_mt, mta[9], mtw[9], nmt;
    int drop_arm = -1, drop_msw = 0; //! a threaded form of the row that does not run here: for the refusal of a replay
    size_t q;
    c->wc = 0; c->colmt = 0; c->natarm = 0; c->msw = 0;
    (void)_lmtx_scr_build(c, N, K, workers);
    //! The chain race chose the form with the chain, and the pass is the whole transform.
    if (c->lmsw >= 0 && (axis_only || workers < 2))
    {
        int changed = 0;
        c->wc = c->lmsw;
        c->colmt = workers >= 2 && c->lmmt >= 0 && _lmtx_mt_engages_w(c, c->lmmt, workers, c->lmmsw);
        c->natarm = c->colmt ? c->lmmt : 0;
        c->msw = (c->colmt && c->natarm == 1) ? c->lmmsw : 0;
        _lm_sscr_settle(h);
        if (getenv("VFFT_IL2D_LOG"))
            fprintf(stderr, "[lm] %d x %zu T=%d %s: the chain race's form sw=%d cmt=%d mtarm=%d msw=%d, no race here\n",
                    N, K, T, ip ? "ip" : "oop", c->wc, c->colmt, c->natarm, c->msw);
        if (W && !W->vw2_off_2d)
        {
            changed |= vw2_ilcol_tok_seti(&W->vw2, key, "sw", c->wc) == VW2_OK;
            //! Without memory for its scratch a threaded form does not engage: not stored then.
            if (workers >= 2 && !vfft_alloc_failed())
            {
                changed |= vw2_ilcol_chain_bank(&W->vw2, key, c->R, c->nst, -1, -1, -1, c->colmt, T, c->blu, 0.0) >= 0;
                changed |= vw2_ilcol_tok_seti(&W->vw2, key, "mtarm", c->natarm) == VW2_OK;
                changed |= vw2_ilcol_tok_seti(&W->vw2, key, "msw", c->msw) == VW2_OK;
            }
            if (changed) _vw2_persist(W, cfg);
        }
        return 0;
    }
    bsw = c->lmsw >= 0 ? c->lmsw : usable ? vw2_ilcol_tok_geti(&W->vw2, key, "sw", -1) : -1;
    need_sw = bsw < 0;
    need_mt = workers >= 2 && (c->lmsw >= 0 || !(usable && bcmt >= 0));
    if (bsw >= 0)
        c->wc = bsw;
    //! The threaded form of the row at this thread count; one that cannot run here does not count.
    if (workers >= 2 && !need_mt)
    {
        c->colmt = bcmt > 0;
        c->natarm = c->colmt ? vw2_ilcol_tok_geti(&W->vw2, key, "mtarm", 0) : 0;
        c->msw = (c->colmt && c->natarm == 1) ? vw2_ilcol_tok_geti(&W->vw2, key, "msw", 0) : 0;
        if (c->colmt && !_lmtx_mt_engages(c, c->natarm, workers))
        {
            drop_arm = c->natarm;
            drop_msw = c->msw;
            c->colmt = 0;
            c->natarm = 0;
            c->msw = 0;
            need_mt = 1;
        }
    }
    if (!need_sw && !need_mt)
    {
        _lm_sscr_settle(h);
        return 0;
    }
    /* A replay takes the forms of its row, or refuses here, before the race. */
    if (vfft_replaying())
    {
        char kb[224];
        vw2_ilcol_key_text(key, kb, sizeof kb);
        if (drop_arm >= 0)
            vfft_replay_refuse("the transposed pass of %s: the threaded form of the row (mtarm=%d msw=%d) does not run "
                               "on %d workers with the scratch that this plan builds (_lmtx_mt_engages)", kb, drop_arm,
                               drop_msw, workers);
        else
            vfft_replay_refuse("the transposed pass of %s: the row holds no %s", kb,
                               need_sw ? "serial form (sw=)" : "threaded choice at this thread count (cmt=, mtarm=, msw=)");
        return -1;
    }
    z = (vfft_real *)vfft_aligned_alloc((PN + 8) * sizeof(vfft_real));
    zo = ip ? z : (vfft_real *)vfft_aligned_alloc((PN + 8) * sizeof(vfft_real));
    if (ip) seed = (vfft_real *)vfft_aligned_alloc((PN + 8) * sizeof(vfft_real));
    //! Out of memory for the planes of the race: refused with that cause; no plan runs unmeasured.
    if (!z || !zo || (ip && !seed))
    {
        vfft_aligned_free(z); if (!ip) vfft_aligned_free(zo); vfft_aligned_free(seed);
        _vfft_warn("vfft_create: lane-major interleaved batch %d x %zu: out of memory (measuring its forms needs "
                   "%.1f MB of planes)", N, K, 2.0 * (double)(PN + 8) * sizeof(vfft_real) / 1048576.0);
        return -1;
    }
    for (q = 0; q < PN + 8; q++)
        z[q] = 1.0 + 1e-6 * (double)(q & 1023);
    if (ip) { memcpy(seed, z, (PN + 8) * sizeof(vfft_real)); rs.p = z; rs.seed = seed; rs.n = PN + 8; }
#define _LMN_ARM(NAME_, MT_, SHAPE_, MSW_, WC_) do { \
        ac[na].h = h; ac[na].z = z; ac[na].zo = zo; ac[na].colmt = (MT_); ac[na].natarm = (SHAPE_); \
        ac[na].msw = (MSW_); ac[na].wc = (WC_); ac[na].ok = 1; \
        snprintf(ac[na].name, sizeof ac[na].name, "%s", NAME_); \
        arms[na].name = ac[na].name; arms[na].run = _lm_arm_run; arms[na].ctx = &ac[na]; na++; } while (0)
    //! One thread: the plane form (or the pass through the scratch plane), and the dense strips.
    if (need_sw)
    {
        _LMN_ARM("plane", 0, 0, 0, 0);
        nw = _lmtx_widths(c, N, K, wid);
        for (i = 0; i < nw && na < 8; i++)
        {
            char nm[24];
            snprintf(nm, sizeof nm, "sw%d", wid[i]);
            _LMN_ARM(nm, 0, 0, 0, wid[i]);
        }
    }
    else
        _LMN_ARM("serial", 0, 0, 0, bsw);
    //! The threaded forms that can run at this thread count.
    if (need_mt)
    {
        static const char *mtn[3] = { "by-stage", "dense-lanes", "tile" };
        nmt = _lmtx_mt_forms(c, workers, mta, mtw);
        for (i = 0; i < nmt && na < 20; i++)
        {
            char nm[24];
            if (mtw[i]) snprintf(nm, sizeof nm, "%s/%d", mtn[mta[i]], mtw[i]);
            else snprintf(nm, sizeof nm, "%s", mtn[mta[i]]);
            _LMN_ARM(nm, 1, mta[i], mtw[i], 0);
        }
    }
#undef _LMN_ARM
    //! The rounds of _lm_race: 7, or 9 in place, with the order reversed every other round.
    if (na > 1)
    {
        const int rounds = ip ? 9 : 7;
        /* Threaded candidates: two untimed passes first, and no pause. Candidates on one thread
         * pause before the race. */
        vfft_race_proto_t proto = need_mt
            ? (vfft_race_proto_t){ rounds, 1, VFFT_RACE_MIN, 1, 2, NULL, NULL, 0 }
            : (vfft_race_proto_t){ rounds, 1, VFFT_RACE_MIN, 1, 0, NULL, NULL, 1 };
        if (ip) { proto.reset = _il2d_ip_reset; proto.reset_ctx = &rs; }
        if (ip) memcpy(z, seed, (PN + 8) * sizeof(vfft_real));
        proto.reps = _il2d_race_reps(_lm_arm_run, &ac[0], ip ? (double)N : 0.0);
        _vfft_create_race_count++;
        vfft_race_run(&proto, arms, na, ns);
    }
    for (i = 1; i < na; i++)
        if (ns[i] < ns[best])
            best = i;
    //! The serial form is the best serial candidate: a threaded pass that cannot thread runs it.
    {
        int bs = 0;
        for (i = 1; i < na; i++)
            if (!ac[i].colmt && ns[i] < ns[bs]) bs = i;
        c->wc = ac[bs].wc;
    }
    c->colmt = ac[best].colmt;
    c->natarm = ac[best].natarm;
    c->msw = ac[best].msw;
    _lm_sscr_settle(h);
    if (getenv("VFFT_IL2D_LOG"))
    {
        fprintf(stderr, "[lm] %d x %zu T=%d %s (natural%s):", N, K, T, ip ? "ip" : "oop",
                c->lmsw >= 0 ? ", the crowned chain on the whole transform" : "");
        for (i = 0; i < na; i++) fprintf(stderr, " %s=%.0f", ac[i].name, ns[i]);
        fprintf(stderr, " -> %s (sw=%d cmt=%d mtarm=%d msw=%d)\n", ac[best].name, c->wc, c->colmt, c->natarm, c->msw);
    }
    if (W && !W->vw2_off_2d)
    {
        int changed = 0;
        if (need_sw || c->lmsw >= 0) changed |= vw2_ilcol_tok_seti(&W->vw2, key, "sw", c->wc) == VW2_OK;
        //! The threads: not stored after a failed allocation, which may have cost a form its scratch.
        if (need_mt && !vfft_alloc_failed())
        {
            changed |= vw2_ilcol_chain_bank(&W->vw2, key, c->R, c->nst, -1, -1, -1, c->colmt, T, c->blu, 0.0) >= 0;
            changed |= vw2_ilcol_tok_seti(&W->vw2, key, "mtarm", c->natarm) == VW2_OK;
            changed |= vw2_ilcol_tok_seti(&W->vw2, key, "msw", c->msw) == VW2_OK;
        }
        if (changed) _vw2_persist(W, cfg);
    }
    vfft_aligned_free(z); if (!ip) vfft_aligned_free(zo); vfft_aligned_free(seed);
    return 0;
}
/*!
 * @brief Settles the serial lane tile and the threaded form of a lane-major batch: from the
 *        chain race, from the row, or by a race here.
 *
 * @param h     the plan
 * @param W     the wisdom bundle
 * @param cfg   the request
 * @param key   the key of the row of the column pass
 * @param bcmt  the threaded column pass on the row; -1 where the row holds none
 * @return 0; -1 when the planes of the race could not be allocated: the caller then refuses
 *         the plan, and the warning gives the cause
 */
static int _lm_race(struct vfft_plan_s *h, struct vfft_wisdom_s *W, const vfft_cfg_t *cfg,
                    const vw2_ilcol_key_t *key, int bcmt)
{
    vfft_ilcol_t *c = &h->il2d_col;
    if (c->nat && !c->blu && !c->tpc)
        return _lm_race_nat(h, W, cfg, key, bcmt); //! a natural chain: the transposed pass
    /* The rows and the lanes of the pass are those of the descriptor: the first axis of a 2D
     * batch runs over N2 K lanes. In place, the candidates run on one buffer, laid again from
     * a saved copy: the pass of a complex batch, and a real batch of rank 2 or 3, whose blocks
     * go through the plan of its child, which takes one buffer in place. The executor of a
     * 1D real batch is called directly and takes any pair of buffers, so it is timed on two. */
    const int N = c->N, T = h->nthreads;
    const size_t K = c->rn; //! the lanes of the pass: the planes and widths follow them
    const int ip = h->placement == VFFT_INPLACE && (h->transform == VFFT_C2C || h->N2 > 0);
    const int workers = T > 1 ? thread_pool_workers_for(T) : 1;
    const int usable = W && !W->vw2_off_2d && !cfg->recalibrate;
    //! 1: the forms of the complex batch, whose pass a real batch in pairs runs too.
    const int c2c = h->transform == VFFT_C2C || h->lm_pair;
    /* The race of the serial width, here for scrambled order (a natural chain is raced in
     * _lm_race_nat): the fused tiles of a real batch, for every chain; the dense tiles of a
     * complex batch where the rule of the serial forms allows them (il/planning/policy_il.h:
     * a chain with a Rader stage walks the plane, and has no race). */
    const int plain = !c->blu && !c->tpc && c->wl <= 0 && (!c2c || vfft_policy_lm_serial_tiles(c->rd0 != NULL));
    const int strips_ok = !c->blu && !c->tpc;
    //! The chain race of this build chose the serial tile with the chain: kept, not raced again.
    const int crowned = plain && c->lmsw >= 0;
    /* The planes of the candidates: M x K of the chain for a complex batch. The candidate of a
     * real batch runs the executor, whose spectrum side has M + 1 rows of K bins: 2 K doubles
     * more than the N K reals. */
    /* A real batch in pairs (il/rank1/lm_pair_il.h) runs its executor over K real lanes: its
     * spectrum side has 2 (N / 2 + 1) K doubles, which N K reals never pass. */
    const size_t PN = h->lm_pair ? 2 * ((size_t)h->N / 2 + 1) * h->K
                                 : 2 * (size_t)N * K + (h->transform != VFFT_C2C ? 2 * K : 0);
    _lm_arm_t ac[14];
    vfft_race_arm_t arms[14];
    double ns[14];
    vfft_real *z, *zo, *seed = NULL;
    _il2d_ip_reset_t rs;
    int lad[6], nl, na = 0, i, best = 0, bsw = -1, need_sw, need_mt;
    size_t q;
    c->wc = 0; c->colmt = 0; c->natarm = 0; c->msw = 0;
    bsw = crowned ? c->lmsw : (plain && usable) ? vw2_ilcol_tok_geti(&W->vw2, key, "sw", -1) : -1;
    need_sw = plain && bsw < 0;
    if (bsw >= 0)
        c->wc = bsw;
    /* A column that runs the turned prime pass threads in a form of its own (_il2d_tpc_cols_mt
     * in il/rank2/il2d_tier.h: the turns by rows, the 1D plan by lanes through the clone of
     * each worker; in il/rank2/il2d_turned_f32.h by ranges of lanes), and the threaded column
     * pass runs that form before any other. Its threaded candidate is the one named "threaded":
     * it has no tile and no strips. */
    need_mt = workers >= 2 && !(usable && bcmt >= 0);
    const int tile_dropped = workers >= 2 && !need_mt && bcmt > 0 && vw2_ilcol_tok_geti(&W->vw2, key, "mtarm", 0) == 2;
    if (tile_dropped)
        need_mt = 1; //! the tile on the row is a form of a natural chain: raced again
    //! The threaded form of the row, at this thread count.
    if (workers >= 2 && !need_mt)
    {
        c->colmt = bcmt > 0;
        c->natarm = c->colmt ? vw2_ilcol_tok_geti(&W->vw2, key, "mtarm", 0) : 0;
        c->msw = c->colmt ? vw2_ilcol_tok_geti(&W->vw2, key, "msw", 0) : 0;
        /* The scratch that the race built: the strips run in it, and so does the serial tile, which
         * without it would walk the plane itself, a form that the race did not time. */
        if (c->colmt ? c->natarm == 1 : c->wc > 0)
            (void)_lm_sscr_build(c, N, K, workers);
    }
    if (!need_sw && !need_mt)
    {
        _lm_sscr_settle(h);
        //! The tile of the chain race goes on the row, which the record of the chain made.
        if (crowned && W && !W->vw2_off_2d)
        {
            if (vw2_ilcol_tok_seti(&W->vw2, key, "sw", c->wc) == VW2_OK)
                _vw2_persist(W, cfg);
        }
        if (crowned && getenv("VFFT_IL2D_LOG"))
            fprintf(stderr, "[lm] %d x %zu T=%d %s: the chain race's serial form sw=%d, no race here\n", N, K, T,
                    h->placement == VFFT_INPLACE ? "ip" : "oop", c->wc);
        return 0;
    }
    /* A replay takes the forms of its row, or refuses here, before the race. */
    if (vfft_replaying())
    {
        char kb[224];
        vw2_ilcol_key_text(key, kb, sizeof kb);
        vfft_replay_refuse("the lane pass of %s: %s", kb,
                           tile_dropped ? "the row names the tile (mtarm=2), a form of a natural chain, which this "
                                          "chain does not run"
                           : need_sw   ? "the row holds no serial tile (sw=)"
                                       : "the row holds no threaded choice at this thread count (cmt=)");
        return -1;
    }
    z = (vfft_real *)vfft_aligned_alloc((PN + 8) * sizeof(vfft_real));
    zo = ip ? z : (vfft_real *)vfft_aligned_alloc((PN + 8) * sizeof(vfft_real));
    if (ip) seed = (vfft_real *)vfft_aligned_alloc((PN + 8) * sizeof(vfft_real));
    //! Out of memory for the planes of the race: refused with that cause; no plan runs unmeasured.
    if (!z || !zo || (ip && !seed))
    {
        vfft_aligned_free(z); if (!ip) vfft_aligned_free(zo); vfft_aligned_free(seed);
        _vfft_warn("vfft_create: lane-major interleaved batch %d x %zu: out of memory (measuring its lane tile and "
                   "threads needs %.1f MB of planes)", N, K, 2.0 * (double)(PN + 8) * sizeof(vfft_real) / 1048576.0);
        return -1;
    }
    for (q = 0; q < PN + 8; q++)
        z[q] = 1.0 + 1e-6 * (double)(q & 1023);
    if (ip) { memcpy(seed, z, (PN + 8) * sizeof(vfft_real)); rs.p = z; rs.seed = seed; rs.n = PN + 8; }
#define _LM_ARM(NAME_, MT_, SHAPE_, SW_, WC_) do { \
        ac[na].h = h; ac[na].z = z; ac[na].zo = zo; ac[na].colmt = (MT_); ac[na].natarm = (SHAPE_); \
        ac[na].msw = (SW_); ac[na].wc = (WC_); ac[na].ok = 1; \
        snprintf(ac[na].name, sizeof ac[na].name, "%s", NAME_); \
        arms[na].name = ac[na].name; arms[na].run = _lm_arm_run; arms[na].ctx = &ac[na]; na++; } while (0)
    /* The serial lane tiles: the widths of the list that divide K and keep a tile in the L2. A
     * complex batch that races its tile widths has no candidate for the walk on the plane, by
     * the rule; in float a chain of one stage has one (vfft_policy_lm_walk_races). But where no
     * width exists (fewer than eight lanes), the walk is the serial candidate: without it the
     * race would hold threaded candidates alone, and would record one where the serial pass is
     * several times faster. */
    {
        int wid[6], nw = 0;
        if (need_sw)
        {
            nl = _il2d_sw_ladder(N, K, 1, lad, 6);
            for (i = 0; i < nl; i++)
                if (!c2c || vfft_policy_lm_tile_ok(lad[i], K, 0))
                    wid[nw++] = lad[i];
        }
        if (!(c2c && need_sw && nw > 0) || vfft_policy_lm_walk_races(c->nst == 1))
            _LM_ARM("serial", 0, 0, 0, bsw >= 0 ? bsw : 0);
        for (i = 0; i < nw && na < 14; i++)
        {
            char nm[24];
            snprintf(nm, sizeof nm, "sw%d", wid[i]);
            _LM_ARM(nm, 0, 0, 0, wid[i]);
        }
    }
    if (need_mt)
    {
        _LM_ARM("threaded", 1, 0, 0, 0);
        if (strips_ok)
        {
            (void)_lm_sscr_build(c, N, K, workers);
            if (c2c) //! for a real batch, "threaded" is these strips
                _LM_ARM("strips", 1, 1, 0, 0);
            nl = _il2d_sw_ladder(N, K, T, lad, 6);
            for (i = 0; i < nl && na < 14; i++)
            {
                char nm[24];
                snprintf(nm, sizeof nm, "strips/sw%d", lad[i]);
                _LM_ARM(nm, 1, 1, lad[i], 0);
            }
        }
        //! A threaded candidate whose pass does not run threaded on this plan is out.
        for (i = 1; i < na; i++)
            if (ac[i].colmt)
            {
                const long e0 = _vfft_il2d_col_mt_count;
                if (ip) memcpy(z, seed, (PN + 8) * sizeof(vfft_real));
                _lm_arm_run(&ac[i]);
                ac[i].ok = _vfft_il2d_col_mt_count != e0;
            }
    }
    if (na == 0) //! no width for this K, nothing threaded: the walk, recorded as sw = 0
        _LM_ARM("walk", 0, 0, 0, 0);
#undef _LM_ARM
    /* The rounds of the race of a 1D batch (_tc_mt_decide in vfft.c): the minimum of 7 rounds,
     * 9 in place, with the order reversed every other round. A sample is sized to about
     * 0.3 ms of the work of the first candidate (_il2d_race_reps). */
    if (na > 1)
    {
        const int rounds = ip ? 9 : 7;
        /* Threaded candidates: two untimed passes first, and no pause. Candidates on one thread
         * pause before the race. */
        vfft_race_proto_t proto = need_mt
            ? (vfft_race_proto_t){ rounds, 1, VFFT_RACE_MIN, 1, 2, NULL, NULL, 0 }
            : (vfft_race_proto_t){ rounds, 1, VFFT_RACE_MIN, 1, 0, NULL, NULL, 1 };
        if (ip) { proto.reset = _il2d_ip_reset; proto.reset_ctx = &rs; }
        if (ip) memcpy(z, seed, (PN + 8) * sizeof(vfft_real));
        proto.reps = _il2d_race_reps(_lm_arm_run, &ac[0], ip ? (double)N : 0.0);
        _vfft_create_race_count++;
        vfft_race_run(&proto, arms, na, ns);
    }
    for (i = 1; i < na; i++)
        if (ac[i].ok && ns[i] < ns[best])
            best = i;
    c->wc = ac[best].colmt ? (bsw >= 0 ? bsw : 0) : ac[best].wc;
    //! The serial tile is that of the best serial candidate: the threaded pass may fall to it.
    if (ac[best].colmt && need_sw)
    {
        int bs = 0;
        for (i = 1; i < na; i++)
            if (!ac[i].colmt && ns[i] < ns[bs]) bs = i;
        c->wc = ac[bs].wc;
    }
    c->colmt = ac[best].colmt;
    c->natarm = ac[best].natarm;
    c->msw = ac[best].msw;
    _lm_sscr_settle(h); //! the dense scratch stays only where the choice uses it
    if (getenv("VFFT_IL2D_LOG"))
    {
        fprintf(stderr, "[lm] %d x %zu T=%d %s:", N, K, T, ip ? "ip" : "oop");
        for (i = 0; i < na; i++) fprintf(stderr, " %s=%.0f%s", ac[i].name, ns[i], ac[i].ok ? "" : "(x)");
        fprintf(stderr, " -> %s (sw=%d cmt=%d mtarm=%d msw=%d)\n", ac[best].name, c->wc, c->colmt, c->natarm, c->msw);
    }
    //! The choices go on the row, which the record of the chain made.
    if (W && !W->vw2_off_2d)
    {
        int changed = 0;
        if (need_sw || crowned) changed |= vw2_ilcol_tok_seti(&W->vw2, key, "sw", c->wc) == VW2_OK;
        /* The threads: not stored after a failed allocation, which may have cost a form its scratch,
         * or a batch of planes the copies of its row plan. */
        if (need_mt && !vfft_alloc_failed())
        {
            changed |= vw2_ilcol_chain_bank(&W->vw2, key, c->R, c->nst, -1, -1, -1, c->colmt, T, c->blu, 0.0) >= 0;
            changed |= vw2_ilcol_tok_seti(&W->vw2, key, "mtarm", c->natarm) == VW2_OK;
            changed |= vw2_ilcol_tok_seti(&W->vw2, key, "msw", c->msw) == VW2_OK;
        }
        if (changed) _vw2_persist(W, cfg);
    }
    vfft_aligned_free(z); if (!ip) vfft_aligned_free(zo); vfft_aligned_free(seed);
    return 0;
}

/*! Creates the plan of a lane-major batch of 1D complex transforms. Returns NULL, with a
 *  warning, when the request is refused. */
static vfft_plan _vfft_create_lm_il(const vfft_cfg_t *cfg, struct vfft_wisdom_s *W, int N, size_t K)
{
    const int T = _vfft_plan_threads(cfg);
    const int ip = cfg->placement == VFFT_INPLACE;
    const int ord = vfft_policy_ord_k1(cfg, N, ip);
    const int nat = ord == VW2_ORD_NAT;
    vw2_ilcol_key_t ck;
    vfft_ilcol_t col;
    char forms[64];
    int bwl = -1, btf = -1, bro = -1, bcmt = -1, bcmtt = -1, bblu = -1, oom = 0;
    struct vfft_plan_s *h;
    if (!vfft_policy_batch_lane_major(cfg))
    {
        _vfft_warn("vfft_create: the lane-major interleaved batch serves 1D C2C at howmany >= 2 and N >= 2 "
                   "(got %s N=%d howmany=%zu) -- name batch=VFFT_BATCH_CONTIGUOUS for it",
                   _vfft_tname(cfg->transform), N, K);
        return NULL;
    }
    memset(&ck, 0, sizeof ck);
    ck.rank = 1; ck.n0 = N; ck.n1 = K; ck.ord = ord; ck.nthreads = T; ck.lm = 1;
    ck.ip = VFFT_POLICY_IL_ND_IP_ROWS && ip; //! in float, a row for each placement
    //! The context for the chain of a Bluestein, as a 2D create sets it.
    _il2d_blu_ctx.W = W;
    _il2d_blu_ctx.cfg = cfg;
    _il2d_blu_ctx.N2 = K;
    _il2d_blu_chain_hook = _il2d_blu_m_chain;
    memset(&col, 0, sizeof col);
    forms[0] = 0;
    if (!_il2d_col_build(W, cfg, &ck, N, K, nat, &col, forms, sizeof forms,
                         &bwl, &btf, &bro, &bcmt, &bcmtt, &bblu, &oom))
    {
        if (!oom) //! out of memory: the warning of the builder stands
            _vfft_warn("vfft_create: lane-major interleaved C2C batch N=%d x K=%zu: no column pass serves N "
                       "(the column builder refused); unsupported", N, K);
        return NULL;
    }
    h = (struct vfft_plan_s *)vfft_plain_calloc(1, sizeof *h);
    if (!h)
    {
        _vfft_warn("vfft_create: lane-major interleaved C2C batch N=%d x K=%zu: out of memory (the plan)", N, K);
        _il2d_col_free(&col);
        return NULL;
    }
    h->transform = VFFT_C2C;
    h->placement = cfg->placement;
    h->layout = (int)VFI_LAYOUT_IL;
    h->N = N;
    h->N2 = 0;
    h->K = K;
    h->nthreads = T;
    h->lm = 1;
    h->il2d_col = col;
    h->il2d_col.N = N;
    h->il2d_col.rn = K;
    h->il2d_col.wl = 0; //! no bands: bands are for the folded rows of a 2D plan
    h->il2d_col.cut = 0;
    h->il2d_col.tfuse = 0;
    h->il2d_col.wc = 0;
    //! The scratch of the serial dense tiles, which are raced below.
    if (T <= 1 && !h->il2d_col.blu && !h->il2d_col.tpc)
        (void)_lm_sscr_build(&h->il2d_col, N, K, 1);
    //! Out of memory in the race, which has warned.
    if (_lm_race(h, W, cfg, &ck, bcmt))
    {
        vfft_destroy((vfft_plan)h);
        return NULL;
    }
    /* The rows of the 1D plan of a turned prime pass go on the row of this plan. Without them, a
     * later create would race that 1D plan again, and could choose another. */
    if (W && !W->vw2_off_2d && h->il2d_col.tpcS)
    {
        vw2_key_t pk;
        vw2__ilcol_key(&ck, &pk);
        if (vfft_child_row_update(&W->vw2, &pk, "tpc_", h->il2d_col.tpcS))
            _vw2_persist(W, cfg);
    }
    (void)bcmtt; (void)bwl; (void)btf; (void)bro; (void)bblu;
    return (vfft_plan)h;
}

/* The lane-major real batch, R2C at an even N. The reals x[e K + t], N rows of K, go to
 * z[2 (f K + t)], for f < N/2 + 1, in three passes: those of the form with the real
 * transform along N1 (il/rank2/il2d_real_axis.h), without its rows:
 *
 *   pack     W[m][k] = x[2 m][k] + i x[2 m + 1][k], m < M = N / 2. It is a copy: the two
 *            reals of a packed value lie K apart in lane-major data.
 *   columns  the complex column chain of M down every lane of W, in place and in scrambled
 *            order: the column pass that the builder gives at (M, K), built for this plan
 *            and recorded on its own row. A prime M takes the Bluestein.
 *   fold     for each lane, the spectrum of the column, read through the map of the chain:
 *              A[0] = Re Z[0] + Im Z[0],   A[M] = Re Z[0] - Im Z[0]
 *              for k = 1 .. M/2:  E = (Z[k] + conj Z[M-k]) / 2
 *                                 O = -i (Z[k] - conj Z[M-k]) / 2
 *                                 A[k] = E + w^k O,   A[M-k] = conj(E - w^k O)
 *            with w = e^(-2 pi i / N): the M + 1 rows of K bins, in natural order, straight
 *            into the caller's spectrum.
 *
 * The chain threads through the threaded forms of the column pass, as the plan chose; the
 * pack and the fold are split by ranges of lanes over the workers whenever that form runs.
 * Both placements: in place the buffer has (N + 2) K doubles, with the N K reals first and
 * the bins over them, and nothing else changes: the pack copies the whole input into W
 * before the fold writes a bin, and the unfold of C2R reads every bin before the unpack
 * writes a real; each phase is a whole run of the pool. The three phases over the plane are
 * the form for a prime M (the Bluestein and the turned prime pass) and for a width beyond
 * the scratch. A plain chain runs the fused strips below: the dense strips, with the pack
 * and the fold around them. */
#if defined(__AVX2__)
/*! The pack of a batch of two lanes. The two rows of a block are four reals in a line, so the
 *  pack and the unpack are one permute for each row: a0 a1 b0 b1 to a0 b0 a1 b1, and back. */
static void _lmr_pack2(const vfft_real *x, vfft_real *W, size_t Wp, size_t wk, size_t M)
{
    size_t m;
    for (m = 0; m < M; m++)
        _mm256_storeu_pd(W + 2 * (m * Wp + wk), _mm256_permute4x64_pd(_mm256_loadu_pd(x + 4 * m), 0xD8));
}
//! The unpack of a batch of two lanes: the same permute.
static void _lmc_unpack2(const vfft_real *W, size_t Wp, size_t wk, vfft_real *x, size_t M)
{
    size_t m;
    for (m = 0; m < M; m++)
        _mm256_storeu_pd(x + 4 * m, _mm256_permute4x64_pd(_mm256_loadu_pd(W + 2 * (m * Wp + wk)), 0xD8));
}
#endif
/* The steps of the block kernels at 512 bits. Each kernel takes whole 512-bit steps first
 * (eight lanes in a step for the pack and the unpack, four complex values for the fold and
 * the unfold), then its 256-bit steps, and then its plain loop for the rest. A 512-bit step
 * is the 256-bit step of the same kernel, twice as wide: the same operations in the same
 * order on every lane. So which lanes reach the plain loop makes no difference, and every
 * number is bit for bit what the 256-bit build writes. One exception: where two NaNs meet
 * in the fold or the unfold, the NaN that comes out may have another sign or payload,
 * because the compiler orders the operands of a fused multiply-add differently in the
 * 256-bit loop. The AVX2 build does not hold these steps. */

/*! The pack over the lanes [k0, k1): W[m][wk + n] = x[2m][k0 + n] + i x[2m + 1][k0 + n], for
 *  the M rows of W, whose row pitch is Wp. */
static void _lmr_pack(const vfft_real *x, size_t K, vfft_real *W, size_t Wp, size_t wk, size_t M, size_t k0, size_t k1)
{
    size_t m, n;
#if defined(__AVX512F__)
    const __m512i i0 = _mm512_setr_epi64(0, 8, 1, 9, 2, 10, 3, 11), i1 = _mm512_setr_epi64(4, 12, 5, 13, 6, 14, 7, 15);
#endif
    for (m = 0; m < M; m++)
    {
        const vfft_real *a = x + 2 * m * K + k0, *b = a + K;
        vfft_real *w = W + 2 * (m * Wp + wk);
        const size_t w1 = k1 - k0;
        n = 0;
#if defined(__AVX512F__)
        //! a0 .. a7 and b0 .. b7 become a0 b0 a1 b1 a2 b2 a3 b3, and a4 b4 .. a7 b7.
        for (; n + 8 <= w1; n += 8)
        {
            const __m512d va = _mm512_loadu_pd(a + n), vb = _mm512_loadu_pd(b + n);
            _mm512_storeu_pd(w + 2 * n, _mm512_permutex2var_pd(va, i0, vb));
            _mm512_storeu_pd(w + 2 * n + 8, _mm512_permutex2var_pd(va, i1, vb));
        }
#endif
#if defined(__AVX2__)
        for (; n + 4 <= w1; n += 4)
        {
            const __m256d va = _mm256_loadu_pd(a + n), vb = _mm256_loadu_pd(b + n);
            const __m256d lo = _mm256_unpacklo_pd(va, vb), hi = _mm256_unpackhi_pd(va, vb);
            _mm256_storeu_pd(w + 2 * n, _mm256_permute2f128_pd(lo, hi, 0x20));
            _mm256_storeu_pd(w + 2 * n + 4, _mm256_permute2f128_pd(lo, hi, 0x31));
        }
#endif
        for (; n < w1; n++)
        {
            w[2 * n] = a[n];
            w[2 * n + 1] = b[n];
        }
    }
}
/*! The fold over the lanes [k0, k1): from the column spectra in W, read through perm, to the
 *  rows 0 .. M of A, in natural order. tw holds the twiddles w^k. */
static void _lmr_fold(const vfft_real *W, size_t Wp, size_t wk, vfft_real *A, size_t M, size_t K, const int *perm,
                      const vfft_real *tw, size_t k0, size_t k1)
{
    const vfft_real *Z0 = W + 2 * ((perm ? (size_t)perm[0] : 0) * Wp + wk);
    vfft_real *A0 = A, *AM = A + 2 * M * K;
    size_t k, n;
    for (n = k0; n < k1; n++)
    {
        const double r = Z0[2 * (n - k0)], i = Z0[2 * (n - k0) + 1];
        A0[2 * n] = r + i;
        A0[2 * n + 1] = 0.0;
        AM[2 * n] = r - i;
        AM[2 * n + 1] = 0.0;
    }
    for (k = 1; 2 * k <= M; k++)
    {
        const size_t rk = perm ? (size_t)perm[k] : k, rm = perm ? (size_t)perm[M - k] : M - k;
        const vfft_real *Pk = W + 2 * (rk * Wp + wk), *Pm = W + 2 * (rm * Wp + wk);
        vfft_real *Ak = A + 2 * k * K, *Am = A + 2 * (M - k) * K;
        const double wr = tw[2 * k], wi = tw[2 * k + 1];
        const int mirror = (2 * k < M);
        n = k0;
#if defined(__AVX512F__)
        //! The 256-bit step below, four complex values in a step.
        {
            const __m512d cj8 = _mm512_setr_pd(0.0, -0.0, 0.0, -0.0, 0.0, -0.0, 0.0, -0.0), half8 = _mm512_set1_pd(0.5);
            const __m512d vwr8 = _mm512_set1_pd(wr), vwi8 = _mm512_setr_pd(-wi, wi, -wi, wi, -wi, wi, -wi, wi);
            for (; n + 4 <= k1; n += 4)
            {
                const __m512d P = _mm512_loadu_pd(Pk + 2 * (n - k0)), Q = _mm512_xor_pd(_mm512_loadu_pd(Pm + 2 * (n - k0)), cj8);
                const __m512d E = _mm512_mul_pd(half8, _mm512_add_pd(P, Q)), D = _mm512_mul_pd(half8, _mm512_sub_pd(P, Q));
                //! O = -i D, and T = w^k O.
                const __m512d O = _mm512_xor_pd(_mm512_permute_pd(D, 0x55), cj8);
                const __m512d T = _mm512_fmadd_pd(O, vwr8, _mm512_mul_pd(_mm512_permute_pd(O, 0x55), vwi8));
                _mm512_storeu_pd(Ak + 2 * n, _mm512_add_pd(E, T));
                if (mirror)
                    _mm512_storeu_pd(Am + 2 * n, _mm512_xor_pd(_mm512_sub_pd(E, T), cj8));
            }
        }
#endif
#if defined(__AVX2__)
        {
            const __m256d cj = _mm256_setr_pd(0.0, -0.0, 0.0, -0.0), half = _mm256_set1_pd(0.5);
            const __m256d vwr = _mm256_set1_pd(wr), vwi = _mm256_setr_pd(-wi, wi, -wi, wi);
            for (; n + 2 <= k1; n += 2)
            {
                const __m256d P = _mm256_loadu_pd(Pk + 2 * (n - k0)), Q = _mm256_xor_pd(_mm256_loadu_pd(Pm + 2 * (n - k0)), cj);
                const __m256d E = _mm256_mul_pd(half, _mm256_add_pd(P, Q)), D = _mm256_mul_pd(half, _mm256_sub_pd(P, Q));
                //! O = -i D, and T = w^k O.
                const __m256d O = _mm256_xor_pd(_mm256_permute_pd(D, 0x5), cj);
                const __m256d T = _mm256_fmadd_pd(O, vwr, _mm256_mul_pd(_mm256_permute_pd(O, 0x5), vwi));
                _mm256_storeu_pd(Ak + 2 * n, _mm256_add_pd(E, T));
                if (mirror)
                    _mm256_storeu_pd(Am + 2 * n, _mm256_xor_pd(_mm256_sub_pd(E, T), cj));
            }
        }
#endif
        for (; n < k1; n++)
        {
            const double pr = Pk[2 * (n - k0)], pi = Pk[2 * (n - k0) + 1], qr = Pm[2 * (n - k0)], qi = -Pm[2 * (n - k0) + 1];
            const double er = 0.5 * (pr + qr), ei = 0.5 * (pi + qi), dr = 0.5 * (pr - qr), di = 0.5 * (pi - qi);
            const double orr = di, oi = -dr; //! -i D
            const double tr = orr * wr - oi * wi, ti = orr * wi + oi * wr;
            Ak[2 * n] = er + tr;
            Ak[2 * n + 1] = ei + ti;
            if (mirror)
            {
                Am[2 * n] = er - tr;
                Am[2 * n + 1] = -(ei - ti);
            }
        }
    }
}
/* The lane-major real batch, C2R: from z[2 (f K + t)], the N/2 + 1 bins, to x[e K + t]. It is
 * not scaled (the result is N x, as every backward transform of the library), and it
 * inverts the fold and the pack:
 *
 *   unfold   for each lane, without the halves of the fold (that factor of 2 and the
 *            unscaled backward of M points make the N):
 *              Z[0] = (A[0] + A[M]) + i (A[0] - A[M])
 *              for k = 1 .. M/2:  E = A[k] + conj A[M-k],   O = conj(w^k) (A[k] - conj A[M-k])
 *                                 Z[k] = E + i O,   Z[M-k] = conj(E - i O)
 *            each written at the row of the pass from which the backward chain reads row k,
 *            in the scrambled order of the chain.
 *   columns  the backward column chain of M down every lane of W, in place.
 *   unpack   x[2 m][k] = Re W[m][k],   x[2 m + 1][k] = Im W[m][k]. */
/*! The unfold over the lanes [k0, k1): from the rows 0 .. M of A, the bins, to the column
 *  spectra in W, each at the row that perm names. tw holds the twiddles w^k; their
 *  conjugates are used here. */
static void _lmc_unfold(const vfft_real *A, size_t K, vfft_real *W, size_t Wp, size_t wk, size_t M, const int *perm,
                        const vfft_real *tw, size_t k0, size_t k1)
{
    vfft_real *Z0 = W + 2 * ((perm ? (size_t)perm[0] : 0) * Wp + wk);
    const vfft_real *A0 = A, *AM = A + 2 * M * K;
    size_t k, n;
    for (n = k0; n < k1; n++)
    {
        const double a0 = A0[2 * n], am = AM[2 * n];
        Z0[2 * (n - k0)] = a0 + am;
        Z0[2 * (n - k0) + 1] = a0 - am;
    }
    for (k = 1; 2 * k <= M; k++)
    {
        const size_t rk = perm ? (size_t)perm[k] : k, rm = perm ? (size_t)perm[M - k] : M - k;
        const vfft_real *Ak = A + 2 * k * K, *Am = A + 2 * (M - k) * K;
        vfft_real *Zk = W + 2 * (rk * Wp + wk), *Zm = W + 2 * (rm * Wp + wk);
        const double wr = tw[2 * k], wi = -tw[2 * k + 1]; //! conj(w^k)
        const int mirror = (2 * k < M);
        n = k0;
#if defined(__AVX512F__)
        //! The 256-bit step below, four complex values in a step.
        {
            const __m512d cj8 = _mm512_setr_pd(0.0, -0.0, 0.0, -0.0, 0.0, -0.0, 0.0, -0.0);
            const __m512d ci8 = _mm512_setr_pd(-0.0, 0.0, -0.0, 0.0, -0.0, 0.0, -0.0, 0.0);
            const __m512d vwr8 = _mm512_set1_pd(wr), vwi8 = _mm512_setr_pd(-wi, wi, -wi, wi, -wi, wi, -wi, wi);
            for (; n + 4 <= k1; n += 4)
            {
                const __m512d P = _mm512_loadu_pd(Ak + 2 * n), Q = _mm512_xor_pd(_mm512_loadu_pd(Am + 2 * n), cj8);
                const __m512d E = _mm512_add_pd(P, Q), D = _mm512_sub_pd(P, Q);
                //! O = conj(w^k) D, and then i O.
                const __m512d O = _mm512_fmadd_pd(D, vwr8, _mm512_mul_pd(_mm512_permute_pd(D, 0x55), vwi8));
                const __m512d iO = _mm512_xor_pd(_mm512_permute_pd(O, 0x55), ci8);
                _mm512_storeu_pd(Zk + 2 * (n - k0), _mm512_add_pd(E, iO));
                if (mirror)
                    _mm512_storeu_pd(Zm + 2 * (n - k0), _mm512_xor_pd(_mm512_sub_pd(E, iO), cj8));
            }
        }
#endif
#if defined(__AVX2__)
        {
            const __m256d cj = _mm256_setr_pd(0.0, -0.0, 0.0, -0.0);
            const __m256d vwr = _mm256_set1_pd(wr), vwi = _mm256_setr_pd(-wi, wi, -wi, wi);
            for (; n + 2 <= k1; n += 2)
            {
                const __m256d P = _mm256_loadu_pd(Ak + 2 * n), Q = _mm256_xor_pd(_mm256_loadu_pd(Am + 2 * n), cj);
                const __m256d E = _mm256_add_pd(P, Q), D = _mm256_sub_pd(P, Q);
                //! O = conj(w^k) D, and then i O.
                const __m256d O = _mm256_fmadd_pd(D, vwr, _mm256_mul_pd(_mm256_permute_pd(D, 0x5), vwi));
                const __m256d iO = _mm256_xor_pd(_mm256_permute_pd(O, 0x5), _mm256_setr_pd(-0.0, 0.0, -0.0, 0.0));
                _mm256_storeu_pd(Zk + 2 * (n - k0), _mm256_add_pd(E, iO));
                if (mirror)
                    _mm256_storeu_pd(Zm + 2 * (n - k0), _mm256_xor_pd(_mm256_sub_pd(E, iO), cj));
            }
        }
#endif
        for (; n < k1; n++)
        {
            const double pr = Ak[2 * n], pi = Ak[2 * n + 1], qr = Am[2 * n], qi = -Am[2 * n + 1];
            const double er = pr + qr, ei = pi + qi, dr = pr - qr, di = pi - qi;
            const double orr = dr * wr - di * wi, oi = dr * wi + di * wr; //! conj(w^k) D
            const double ior = -oi, ioi = orr;                            //! i O
            Zk[2 * (n - k0)] = er + ior;
            Zk[2 * (n - k0) + 1] = ei + ioi;
            if (mirror)
            {
                Zm[2 * (n - k0)] = er - ior;
                Zm[2 * (n - k0) + 1] = -(ei - ioi);
            }
        }
    }
}
/*! The unpack over the lanes [k0, k1): x[2m][k0 + n] = Re W[m][wk + n], and x[2m + 1][k0 + n]
 *  is the imaginary part of the same value. */
static void _lmc_unpack(const vfft_real *W, size_t Wp, size_t wk, vfft_real *x, size_t K, size_t M, size_t k0, size_t k1)
{
    size_t m, n;
#if defined(__AVX512F__)
    const __m512i ir = _mm512_setr_epi64(0, 2, 4, 6, 8, 10, 12, 14), ii = _mm512_setr_epi64(1, 3, 5, 7, 9, 11, 13, 15);
#endif
    for (m = 0; m < M; m++)
    {
        const vfft_real *w = W + 2 * (m * Wp + wk);
        vfft_real *a = x + 2 * m * K + k0, *b = a + K;
        const size_t w1 = k1 - k0;
        n = 0;
#if defined(__AVX512F__)
        //! re0 im0 .. re7 im7 become re0 .. re7 and im0 .. im7.
        for (; n + 8 <= w1; n += 8)
        {
            const __m512d w0 = _mm512_loadu_pd(w + 2 * n), w1v = _mm512_loadu_pd(w + 2 * n + 8);
            _mm512_storeu_pd(a + n, _mm512_permutex2var_pd(w0, ir, w1v));
            _mm512_storeu_pd(b + n, _mm512_permutex2var_pd(w0, ii, w1v));
        }
#endif
#if defined(__AVX2__)
        for (; n + 4 <= w1; n += 4)
        {
            const __m256d w0 = _mm256_loadu_pd(w + 2 * n), w1v = _mm256_loadu_pd(w + 2 * n + 4);
            const __m256d lo = _mm256_permute2f128_pd(w0, w1v, 0x20), hi = _mm256_permute2f128_pd(w0, w1v, 0x31);
            _mm256_storeu_pd(a + n, _mm256_unpacklo_pd(lo, hi));
            _mm256_storeu_pd(b + n, _mm256_unpackhi_pd(lo, hi));
        }
#endif
        for (; n < w1; n++)
        {
            a[n] = w[2 * n];
            b[n] = w[2 * n + 1];
        }
    }
}
/* The group kernels, for the row pass of a 2D real batch (il/rank2/lm_batch2dr_il.h): the pack,
 * the fold, the unfold and the unpack over a group of G row blocks at once. A block is K
 * lanes wide; the blocks lie xs doubles apart (the reals) or zs doubles apart (the bins);
 * and the packed plane of the group is one dense scratch of M rows of G K complex values,
 * with the lanes of block g at [g K, g K + K). The loop over rows is outside and the loop
 * over blocks inside: the twiddle and the map of a row are set once for a group, and the
 * chain between the kernels runs once over G K lanes. The lanes of a block go in steps of
 * whole registers (eight reals or four complex values at 512 bits, four or two at 256
 * bits), then half a register, then one lane: there is no scalar loop where the vectors
 * exist. The arithmetic is that of the block kernels above, lane for lane. The fold has its
 * halves in the twiddle and in the fused multiply-adds: a product by 0.5 is exact, so the
 * bins of a lane are those of the vector step of the block kernel, bit for bit. An odd lane
 * of a block kernel goes through its plain loop, and may differ in the last bit. */

//! The pack of a group: G blocks of reals, xs doubles apart, into the dense scratch.
static void _lmr_pack_grp(const vfft_real *x, size_t xs, size_t G, size_t K, vfft_real *scr, size_t M)
{
    const size_t W = G * K;
    size_t m, g, n;
#if defined(__AVX512F__)
    const __m512i i0 = _mm512_setr_epi64(0, 8, 1, 9, 2, 10, 3, 11), i1 = _mm512_setr_epi64(4, 12, 5, 13, 6, 14, 7, 15);
#endif
#if defined(__AVX2__)
    //! Two lanes: the two rows of a block are four reals in a line, and the pack is one permute.
    if (K == 2)
    {
        for (m = 0; m < M; m++)
        {
            const vfft_real *a = x + 4 * m;
            vfft_real *w = scr + 2 * m * W;
            for (g = 0; g < G; g++, a += xs, w += 4)
                _mm256_storeu_pd(w, _mm256_permute4x64_pd(_mm256_loadu_pd(a), 0xD8));
        }
        return;
    }
#endif
    for (m = 0; m < M; m++)
    {
        const vfft_real *a = x + 2 * m * K;
        vfft_real *w = scr + 2 * m * W;
        for (g = 0; g < G; g++, a += xs, w += 2 * K)
        {
            const vfft_real *b = a + K;
            n = 0;
#if defined(__AVX512F__)
            for (; n + 8 <= K; n += 8)
            {
                const __m512d va = _mm512_loadu_pd(a + n), vb = _mm512_loadu_pd(b + n);
                _mm512_storeu_pd(w + 2 * n, _mm512_permutex2var_pd(va, i0, vb));
                _mm512_storeu_pd(w + 2 * n + 8, _mm512_permutex2var_pd(va, i1, vb));
            }
#endif
#if defined(__AVX2__)
            for (; n + 4 <= K; n += 4)
            {
                const __m256d va = _mm256_loadu_pd(a + n), vb = _mm256_loadu_pd(b + n);
                const __m256d lo = _mm256_unpacklo_pd(va, vb), hi = _mm256_unpackhi_pd(va, vb);
                _mm256_storeu_pd(w + 2 * n, _mm256_permute2f128_pd(lo, hi, 0x20));
                _mm256_storeu_pd(w + 2 * n + 4, _mm256_permute2f128_pd(lo, hi, 0x31));
            }
            if (n + 2 <= K)
            {
                const __m128d va = _mm_loadu_pd(a + n), vb = _mm_loadu_pd(b + n);
                _mm_storeu_pd(w + 2 * n, _mm_unpacklo_pd(va, vb));
                _mm_storeu_pd(w + 2 * n + 2, _mm_unpackhi_pd(va, vb));
                n += 2;
            }
            if (n < K)
                _mm_storeu_pd(w + 2 * n, _mm_unpacklo_pd(_mm_load_sd(a + n), _mm_load_sd(b + n)));
#else
            for (; n < K; n++)
            {
                w[2 * n] = a[n];
                w[2 * n + 1] = b[n];
            }
#endif
        }
    }
}
//! The fold of a group: from the dense scratch to G blocks of bins, zs doubles apart.
static void _lmr_fold_grp(const vfft_real *scr, size_t G, size_t K, vfft_real *z, size_t zs, size_t M, const int *perm,
                          const vfft_real *tw)
{
    const size_t W = G * K;
    size_t k, g, n;
#if defined(__AVX512F__)
    const __m512d cj8 = _mm512_setr_pd(0.0, -0.0, 0.0, -0.0, 0.0, -0.0, 0.0, -0.0), half8 = _mm512_set1_pd(0.5);
#endif
#if defined(__AVX2__)
    const __m256d cj = _mm256_setr_pd(0.0, -0.0, 0.0, -0.0), half = _mm256_set1_pd(0.5);
    const __m256d re = _mm256_castsi256_pd(_mm256_setr_epi64x(-1, 0, -1, 0));
    const __m128d cj1 = _mm_setr_pd(0.0, -0.0), half1 = _mm_set1_pd(0.5), re1 = _mm_castsi128_pd(_mm_set_epi64x(0, -1));
#endif
    //! The bins 0 and N / 2: Re Z[0] + Im Z[0] and Re Z[0] - Im Z[0], both real.
    {
        const vfft_real *Z0 = scr + 2 * (perm ? (size_t)perm[0] : 0) * W;
        vfft_real *A0 = z, *AM = z + 2 * M * K;
        for (g = 0; g < G; g++, Z0 += 2 * K, A0 += zs, AM += zs)
        {
            n = 0;
#if defined(__AVX512F__)
            for (; n + 4 <= K; n += 4)
            {
                const __m512d Z = _mm512_loadu_pd(Z0 + 2 * n), P = _mm512_permute_pd(Z, 0x55);
                _mm512_storeu_pd(A0 + 2 * n, _mm512_maskz_add_pd(0x55, Z, P));
                _mm512_storeu_pd(AM + 2 * n, _mm512_maskz_sub_pd(0x55, Z, P));
            }
#endif
#if defined(__AVX2__)
            for (; n + 2 <= K; n += 2)
            {
                const __m256d Z = _mm256_loadu_pd(Z0 + 2 * n), P = _mm256_permute_pd(Z, 0x5);
                _mm256_storeu_pd(A0 + 2 * n, _mm256_and_pd(_mm256_add_pd(Z, P), re));
                _mm256_storeu_pd(AM + 2 * n, _mm256_and_pd(_mm256_sub_pd(Z, P), re));
            }
            if (n < K)
            {
                const __m128d Z = _mm_loadu_pd(Z0 + 2 * n), P = _mm_permute_pd(Z, 1);
                _mm_storeu_pd(A0 + 2 * n, _mm_and_pd(_mm_add_pd(Z, P), re1));
                _mm_storeu_pd(AM + 2 * n, _mm_and_pd(_mm_sub_pd(Z, P), re1));
            }
#else
            for (; n < K; n++)
            {
                const double r = Z0[2 * n], i = Z0[2 * n + 1];
                A0[2 * n] = r + i;
                A0[2 * n + 1] = 0.0;
                AM[2 * n] = r - i;
                AM[2 * n + 1] = 0.0;
            }
#endif
        }
    }
    for (k = 1; 2 * k <= M; k++)
    {
        const size_t rk = perm ? (size_t)perm[k] : k, rm = perm ? (size_t)perm[M - k] : M - k;
        const vfft_real *Pk = scr + 2 * rk * W, *Pm = scr + 2 * rm * W;
        const int mirror = (2 * k < M);
        vfft_real *Ak = z + 2 * k * K, *Am = z + 2 * (M - k) * K;
#if defined(__AVX2__)
        const double hwr = 0.5 * tw[2 * k], hwi = 0.5 * tw[2 * k + 1]; //! w^k / 2
        const __m256d vwr = _mm256_setr_pd(hwr, -hwr, hwr, -hwr), vwi = _mm256_set1_pd(hwi);
        const __m128d vwr1 = _mm256_castpd256_pd128(vwr), vwi1 = _mm256_castpd256_pd128(vwi);
#if defined(__AVX512F__)
        const __m512d vwr8 = _mm512_setr_pd(hwr, -hwr, hwr, -hwr, hwr, -hwr, hwr, -hwr), vwi8 = _mm512_set1_pd(hwi);
#endif
#else
        const double wr = tw[2 * k], wi = tw[2 * k + 1];
#endif
        for (g = 0; g < G; g++, Pk += 2 * K, Pm += 2 * K, Ak += zs, Am += zs)
        {
            n = 0;
#if defined(__AVX512F__)
            for (; n + 4 <= K; n += 4)
            {
                const __m512d P = _mm512_loadu_pd(Pk + 2 * n), Q = _mm512_xor_pd(_mm512_loadu_pd(Pm + 2 * n), cj8);
                const __m512d S = _mm512_add_pd(P, Q), D = _mm512_sub_pd(P, Q);
                const __m512d T = _mm512_fmadd_pd(_mm512_permute_pd(D, 0x55), vwr8, _mm512_mul_pd(D, vwi8));
                _mm512_storeu_pd(Ak + 2 * n, _mm512_fmadd_pd(S, half8, T));
                if (mirror)
                    _mm512_storeu_pd(Am + 2 * n, _mm512_xor_pd(_mm512_fmsub_pd(S, half8, T), cj8));
            }
#endif
#if defined(__AVX2__)
            /* S = P + Q, D = P - Q, T = w^k (-i D) / 2. Then A[k] = S / 2 + T, and
             * A[M-k] = conj(S / 2 - T). */
            for (; n + 2 <= K; n += 2)
            {
                const __m256d P = _mm256_loadu_pd(Pk + 2 * n), Q = _mm256_xor_pd(_mm256_loadu_pd(Pm + 2 * n), cj);
                const __m256d S = _mm256_add_pd(P, Q), D = _mm256_sub_pd(P, Q);
                const __m256d T = _mm256_fmadd_pd(_mm256_permute_pd(D, 0x5), vwr, _mm256_mul_pd(D, vwi));
                _mm256_storeu_pd(Ak + 2 * n, _mm256_fmadd_pd(S, half, T));
                if (mirror)
                    _mm256_storeu_pd(Am + 2 * n, _mm256_xor_pd(_mm256_fmsub_pd(S, half, T), cj));
            }
            if (n < K)
            {
                const __m128d P = _mm_loadu_pd(Pk + 2 * n), Q = _mm_xor_pd(_mm_loadu_pd(Pm + 2 * n), cj1);
                const __m128d S = _mm_add_pd(P, Q), D = _mm_sub_pd(P, Q);
                const __m128d T = _mm_fmadd_pd(_mm_permute_pd(D, 1), vwr1, _mm_mul_pd(D, vwi1));
                _mm_storeu_pd(Ak + 2 * n, _mm_fmadd_pd(S, half1, T));
                if (mirror)
                    _mm_storeu_pd(Am + 2 * n, _mm_xor_pd(_mm_fmsub_pd(S, half1, T), cj1));
            }
#else
            for (; n < K; n++)
            {
                const double pr = Pk[2 * n], pi = Pk[2 * n + 1], qr = Pm[2 * n], qi = -Pm[2 * n + 1];
                const double er = 0.5 * (pr + qr), ei = 0.5 * (pi + qi), dr = 0.5 * (pr - qr), di = 0.5 * (pi - qi);
                const double orr = di, oi = -dr; //! -i D
                const double tr = orr * wr - oi * wi, ti = orr * wi + oi * wr;
                Ak[2 * n] = er + tr;
                Ak[2 * n + 1] = ei + ti;
                if (mirror)
                {
                    Am[2 * n] = er - tr;
                    Am[2 * n + 1] = -(ei - ti);
                }
            }
#endif
        }
    }
}
/*! The unfold of a group: from G blocks of bins, zs doubles apart, to the dense scratch, each
 *  row at the place from which the backward chain reads it. */
static void _lmc_unfold_grp(const vfft_real *z, size_t zs, size_t G, size_t K, vfft_real *scr, size_t M, const int *perm,
                            const vfft_real *tw)
{
    const size_t W = G * K;
    size_t k, g, n;
#if defined(__AVX512F__)
    const __m512d cj8 = _mm512_setr_pd(0.0, -0.0, 0.0, -0.0, 0.0, -0.0, 0.0, -0.0);
    const __m512d ci8 = _mm512_setr_pd(-0.0, 0.0, -0.0, 0.0, -0.0, 0.0, -0.0, 0.0);
#endif
#if defined(__AVX2__)
    const __m256d cj = _mm256_setr_pd(0.0, -0.0, 0.0, -0.0), ci = _mm256_setr_pd(-0.0, 0.0, -0.0, 0.0);
    const __m128d cj1 = _mm_setr_pd(0.0, -0.0), ci1 = _mm_setr_pd(-0.0, 0.0);
#endif
    //! Z[0] = (A[0] + A[M]) + i (A[0] - A[M]), from the real parts of the two bins.
    {
        vfft_real *Z0 = scr + 2 * (perm ? (size_t)perm[0] : 0) * W;
        const vfft_real *A0 = z, *AM = z + 2 * M * K;
        for (g = 0; g < G; g++, Z0 += 2 * K, A0 += zs, AM += zs)
        {
            n = 0;
#if defined(__AVX512F__)
            for (; n + 4 <= K; n += 4)
                _mm512_storeu_pd(Z0 + 2 * n, _mm512_add_pd(_mm512_movedup_pd(_mm512_loadu_pd(A0 + 2 * n)),
                                                           _mm512_xor_pd(_mm512_movedup_pd(_mm512_loadu_pd(AM + 2 * n)), cj8)));
#endif
#if defined(__AVX2__)
            for (; n + 2 <= K; n += 2)
                _mm256_storeu_pd(Z0 + 2 * n, _mm256_add_pd(_mm256_movedup_pd(_mm256_loadu_pd(A0 + 2 * n)),
                                                           _mm256_xor_pd(_mm256_movedup_pd(_mm256_loadu_pd(AM + 2 * n)), cj)));
            if (n < K)
                _mm_storeu_pd(Z0 + 2 * n, _mm_add_pd(_mm_movedup_pd(_mm_loadu_pd(A0 + 2 * n)),
                                                     _mm_xor_pd(_mm_movedup_pd(_mm_loadu_pd(AM + 2 * n)), cj1)));
#else
            for (; n < K; n++)
            {
                const double a0 = A0[2 * n], am = AM[2 * n];
                Z0[2 * n] = a0 + am;
                Z0[2 * n + 1] = a0 - am;
            }
#endif
        }
    }
    for (k = 1; 2 * k <= M; k++)
    {
        const size_t rk = perm ? (size_t)perm[k] : k, rm = perm ? (size_t)perm[M - k] : M - k;
        const vfft_real *Ak = z + 2 * k * K, *Am = z + 2 * (M - k) * K;
        vfft_real *Zk = scr + 2 * rk * W, *Zm = scr + 2 * rm * W;
        const double wr = tw[2 * k], wi = -tw[2 * k + 1]; //! conj(w^k)
        const int mirror = (2 * k < M);
#if defined(__AVX2__)
        const __m256d vwr = _mm256_set1_pd(wr), vwi = _mm256_setr_pd(-wi, wi, -wi, wi);
        const __m128d vwr1 = _mm256_castpd256_pd128(vwr), vwi1 = _mm256_castpd256_pd128(vwi);
#if defined(__AVX512F__)
        const __m512d vwr8 = _mm512_set1_pd(wr), vwi8 = _mm512_setr_pd(-wi, wi, -wi, wi, -wi, wi, -wi, wi);
#endif
#endif
        for (g = 0; g < G; g++, Ak += zs, Am += zs, Zk += 2 * K, Zm += 2 * K)
        {
            n = 0;
#if defined(__AVX512F__)
            for (; n + 4 <= K; n += 4)
            {
                const __m512d P = _mm512_loadu_pd(Ak + 2 * n), Q = _mm512_xor_pd(_mm512_loadu_pd(Am + 2 * n), cj8);
                const __m512d E = _mm512_add_pd(P, Q), D = _mm512_sub_pd(P, Q);
                const __m512d O = _mm512_fmadd_pd(D, vwr8, _mm512_mul_pd(_mm512_permute_pd(D, 0x55), vwi8));
                const __m512d iO = _mm512_xor_pd(_mm512_permute_pd(O, 0x55), ci8);
                _mm512_storeu_pd(Zk + 2 * n, _mm512_add_pd(E, iO));
                if (mirror)
                    _mm512_storeu_pd(Zm + 2 * n, _mm512_xor_pd(_mm512_sub_pd(E, iO), cj8));
            }
#endif
#if defined(__AVX2__)
            /* E = A[k] + conj A[M-k], O = conj(w^k) (A[k] - conj A[M-k]); Z[k] = E + i O, and
             * Z[M-k] = conj(E - i O). */
            for (; n + 2 <= K; n += 2)
            {
                const __m256d P = _mm256_loadu_pd(Ak + 2 * n), Q = _mm256_xor_pd(_mm256_loadu_pd(Am + 2 * n), cj);
                const __m256d E = _mm256_add_pd(P, Q), D = _mm256_sub_pd(P, Q);
                const __m256d O = _mm256_fmadd_pd(D, vwr, _mm256_mul_pd(_mm256_permute_pd(D, 0x5), vwi));
                const __m256d iO = _mm256_xor_pd(_mm256_permute_pd(O, 0x5), ci);
                _mm256_storeu_pd(Zk + 2 * n, _mm256_add_pd(E, iO));
                if (mirror)
                    _mm256_storeu_pd(Zm + 2 * n, _mm256_xor_pd(_mm256_sub_pd(E, iO), cj));
            }
            if (n < K)
            {
                const __m128d P = _mm_loadu_pd(Ak + 2 * n), Q = _mm_xor_pd(_mm_loadu_pd(Am + 2 * n), cj1);
                const __m128d E = _mm_add_pd(P, Q), D = _mm_sub_pd(P, Q);
                const __m128d O = _mm_fmadd_pd(D, vwr1, _mm_mul_pd(_mm_permute_pd(D, 1), vwi1));
                const __m128d iO = _mm_xor_pd(_mm_permute_pd(O, 1), ci1);
                _mm_storeu_pd(Zk + 2 * n, _mm_add_pd(E, iO));
                if (mirror)
                    _mm_storeu_pd(Zm + 2 * n, _mm_xor_pd(_mm_sub_pd(E, iO), cj1));
            }
#else
            for (; n < K; n++)
            {
                const double pr = Ak[2 * n], pi = Ak[2 * n + 1], qr = Am[2 * n], qi = -Am[2 * n + 1];
                const double er = pr + qr, ei = pi + qi, dr = pr - qr, di = pi - qi;
                const double orr = dr * wr - di * wi, oi = dr * wi + di * wr; //! conj(w^k) D
                const double ior = -oi, ioi = orr;                            //! i O
                Zk[2 * n] = er + ior;
                Zk[2 * n + 1] = ei + ioi;
                if (mirror)
                {
                    Zm[2 * n] = er - ior;
                    Zm[2 * n + 1] = -(ei - ioi);
                }
            }
#endif
        }
    }
}
//! The unpack of a group: from the dense scratch to G blocks of reals, xs doubles apart.
static void _lmc_unpack_grp(const vfft_real *scr, size_t G, size_t K, vfft_real *x, size_t xs, size_t M)
{
    const size_t W = G * K;
    size_t m, g, n;
#if defined(__AVX512F__)
    const __m512i ir = _mm512_setr_epi64(0, 2, 4, 6, 8, 10, 12, 14), ii = _mm512_setr_epi64(1, 3, 5, 7, 9, 11, 13, 15);
#endif
#if defined(__AVX2__)
    //! Two lanes: re0 im0 re1 im1 becomes re0 re1 im0 im1, the two rows of a block, by one permute.
    if (K == 2)
    {
        for (m = 0; m < M; m++)
        {
            const vfft_real *w = scr + 2 * m * W;
            vfft_real *a = x + 4 * m;
            for (g = 0; g < G; g++, a += xs, w += 4)
                _mm256_storeu_pd(a, _mm256_permute4x64_pd(_mm256_loadu_pd(w), 0xD8));
        }
        return;
    }
#endif
    for (m = 0; m < M; m++)
    {
        const vfft_real *w = scr + 2 * m * W;
        vfft_real *a = x + 2 * m * K;
        for (g = 0; g < G; g++, a += xs, w += 2 * K)
        {
            vfft_real *b = a + K;
            n = 0;
#if defined(__AVX512F__)
            for (; n + 8 <= K; n += 8)
            {
                const __m512d w0 = _mm512_loadu_pd(w + 2 * n), w1 = _mm512_loadu_pd(w + 2 * n + 8);
                _mm512_storeu_pd(a + n, _mm512_permutex2var_pd(w0, ir, w1));
                _mm512_storeu_pd(b + n, _mm512_permutex2var_pd(w0, ii, w1));
            }
#endif
#if defined(__AVX2__)
            for (; n + 4 <= K; n += 4)
            {
                const __m256d w0 = _mm256_loadu_pd(w + 2 * n), w1 = _mm256_loadu_pd(w + 2 * n + 4);
                const __m256d lo = _mm256_permute2f128_pd(w0, w1, 0x20), hi = _mm256_permute2f128_pd(w0, w1, 0x31);
                _mm256_storeu_pd(a + n, _mm256_unpacklo_pd(lo, hi));
                _mm256_storeu_pd(b + n, _mm256_unpackhi_pd(lo, hi));
            }
            if (n + 2 <= K)
            {
                const __m128d w0 = _mm_loadu_pd(w + 2 * n), w1 = _mm_loadu_pd(w + 2 * n + 2);
                _mm_storeu_pd(a + n, _mm_unpacklo_pd(w0, w1));
                _mm_storeu_pd(b + n, _mm_unpackhi_pd(w0, w1));
                n += 2;
            }
            if (n < K)
            {
                const __m128d v = _mm_loadu_pd(w + 2 * n);
                _mm_store_sd(a + n, v);
                _mm_storeh_pd(b + n, v);
            }
#else
            for (; n < K; n++)
            {
                a[n] = w[2 * n];
                b[n] = w[2 * n + 1];
            }
#endif
        }
    }
}
/*! The argument of one worker of the passes that work value by value, split by ranges of lanes:
 *  phase 0 is the pack and 1 the fold (R2C); 2 is the unfold and 3 the unpack (C2R). */
typedef struct { struct vfft_plan_s *h; const vfft_real *x; vfft_real *z; size_t k0, k1; int phase; } _lmr_arg_t;
//! Runs the lanes [k0, k1) of one worker in one phase.
static void _lmr_tramp(void *v)
{
    _lmr_arg_t *a = (_lmr_arg_t *)v;
    struct vfft_plan_s *h = a->h;
    switch (a->phase)
    {
    case 0: _lmr_pack(a->x, h->K, h->lm_W, h->K, a->k0, (size_t)h->lm_M, a->k0, a->k1); break;
    case 1: _lmr_fold(h->lm_W, h->K, a->k0, a->z, (size_t)h->lm_M, h->K, h->lm_perm, h->lm_tw, a->k0, a->k1); break;
    case 2: _lmc_unfold(a->x, h->K, h->lm_W, h->K, a->k0, (size_t)h->lm_M, h->lm_perm, h->lm_tw, a->k0, a->k1); break;
    default: _lmc_unpack(h->lm_W, h->K, a->k0, a->z, h->K, (size_t)h->lm_M, a->k0, a->k1); break;
    }
}
//! Runs one phase over all the lanes: on the workers, where the plan threads its columns.
static void _lmr_ranges(struct vfft_plan_s *h, const vfft_real *x, vfft_real *z, int phase)
{
    const int T = (h->nthreads > 1 && h->il2d_col.colmt) ? thread_pool_workers_for(h->nthreads) : 1;
    const size_t K = h->K;
    /* The lanes at whole cache lines, or at whole vectors where the rows are not whole lines
     * apart, one grain for each worker at least (the reasons are at _il2d_lanes_grain in
     * il/rank2/il2d_tier.h). The unpack writes the real plane, where a line holds twice the
     * lanes of a complex one. */
    const size_t full = phase == 3 ? 2 * _IL2D_LINE_LANES : _IL2D_LINE_LANES;
    const size_t line = K % full ? (size_t)VFFT_IL_VW / 2 : full, nl = (K + line - 1) / line;
    _lmr_arg_t a[THREAD_POOL_MAX_DISPATCH];
    int t, Ts = nl < (size_t)T ? (int)nl : T;
    if (Ts <= 1)
    {
        a[0].h = h; a[0].x = x; a[0].z = z; a[0].k0 = 0; a[0].k1 = K; a[0].phase = phase;
        _lmr_tramp(&a[0]);
        return;
    }
    for (t = 0; t < Ts; t++)
    {
        a[t].h = h; a[t].x = x; a[t].z = z; a[t].phase = phase;
        a[t].k0 = line * (nl * (size_t)t / (size_t)Ts);
        a[t].k1 = t + 1 == Ts ? K : line * (nl * (size_t)(t + 1) / (size_t)Ts);
    }
    thread_pool_run(Ts, _lmr_tramp, a, sizeof a[0]);
}
/*!
 * @brief Runs one fused strip of a real batch: the lanes [k, k + w) through a dense scratch,
 *        with the pack and the fold around the chain.
 *
 * The scratch holds M x w complex values at the pitch w, and stays in the L2. R2C: the pack
 * from the caller's plane into the scratch; the chain in place there (the plain walk at the
 * pitch w, with the same kernels, tables and values: the same bits as the form over the
 * plane); and the fold from the scratch into the caller's spectrum. C2R is the mirror.
 *
 * Why. The plane W is never walked at its own pitch: at a K that is a power of two, the rows
 * lie a power of two apart, the rows of a strip meet in one group of cache sets, and every
 * stage streams through memory. Here the plane is read once and written once, and one run of
 * the pool serves the execute. Threaded, each worker takes its range of lanes in strips of
 * msw (0: the whole range), with the ranges cut at 8 lanes so that no cache line is written
 * by two workers; serial, in tiles of wc. It is for a plain chain with a scratch that is
 * wide enough (natswcap). A Bluestein or a turned prime axis works over the plane: the
 * three-phase form below serves those, and any width beyond the scratch.
 *
 * In place, the bins of lane k lie where the reals of the lanes 2 k and 2 k + 1 lie (a bin
 * is two doubles, a real one), so the fold of a strip would overwrite reals of strips that
 * are not packed yet. So the input is read whole first: the pack (or the unfold) goes over
 * the plane W, as in the three-phase form, and each strip then reads its lanes from W. That
 * is one more pass over the plane than out of place.
 *
 * @param h       the plan
 * @param x       the source: the reals (R2C) or the bins (C2R)
 * @param z       the destination
 * @param k       the first lane of the strip
 * @param w       the lanes of the strip
 * @param scr     the dense scratch of the worker
 * @param c2r     1 for C2R
 * @param from_W  1: the strip reads its lanes from the plane W, in place
 */
static void _lmr_strip(struct vfft_plan_s *h, const vfft_real *x, vfft_real *z, size_t k, size_t w, vfft_real *scr, int c2r,
                       int from_W)
{
    const vfft_ilcol_t *c = &h->il2d_col;
    const size_t M = (size_t)h->lm_M, K = h->K;
    size_t m;
    //! In place: W holds the packed (or unfolded) input, read whole before any output row.
    if (from_W)
    {
        for (m = 0; m < M; m++)
            memcpy(scr + 2 * m * w, h->lm_W + 2 * (m * K + k), 2 * w * sizeof(vfft_real));
    }
    else if (!c2r)
    {
#if defined(__AVX2__)
        if (K == 2 && w == 2)
            _lmr_pack2(x, scr, w, 0, M); //! a batch of two lanes: one permute for each row
        else
#endif
            _lmr_pack(x, K, scr, w, 0, M, k, k + w);
    }
    else
        _lmc_unfold(x, K, scr, w, 0, M, h->lm_perm, h->lm_tw, k, k + w);
    if (!c2r)
    {
        _il2d_col_pass_range(scr, scr, (int)M, w, 0, w, c->nst, c->R, c->L, c->f, c->tf, 0);
        _lmr_fold(scr, w, 0, z, M, K, h->lm_perm, h->lm_tw, k, k + w);
    }
    else
    {
        _il2d_col_pass_range(scr, scr, (int)M, w, 0, w, c->nst, c->R, c->L, c->b, c->tb, 1);
#if defined(__AVX2__)
        if (K == 2 && w == 2)
            _lmc_unpack2(scr, w, 0, z, M);
        else
#endif
            _lmc_unpack(scr, w, 0, z, K, M, k, k + w);
    }
}
//! The argument of one worker of the fused strips: the lanes [lo, hi), in strips of sw.
typedef struct { struct vfft_plan_s *h; const vfft_real *x; vfft_real *z; size_t lo, hi, sw; int tid, c2r, from_W; } _lmf_arg_t;
//! Runs the fused strips of one worker.
static void _lmf_tramp(void *v)
{
    _lmf_arg_t *a = (_lmf_arg_t *)v;
    vfft_real *scr = a->h->il2d_col.natsscr[a->tid];
    size_t k;
    for (k = a->lo; k < a->hi; k += a->sw)
        _lmr_strip(a->h, a->x, a->z, k, (k + a->sw < a->hi) ? a->sw : a->hi - k, scr, a->c2r, a->from_W);
}
/*! Runs the fused strips of a real batch. Returns 1 when they ran (a threaded run is counted
 *  as a threaded pass), and 0 when the three-phase form has to run. */
static int _lmr_fused(struct vfft_plan_s *h, const vfft_real *x, vfft_real *z, int c2r)
{
    vfft_ilcol_t *c = &h->il2d_col;
    const size_t K = h->K, cap = (size_t)c->natswcap;
    const int ip = h->placement == VFFT_INPLACE; //! in place: the input goes into W first
    _lmf_arg_t a[THREAD_POOL_MAX_DISPATCH];
    int t, T;
    if (!c->natsscr || c->nnatsscr < 1 || c->nat || c->blu || c->tpc || c->wl > 0)
        return 0;
    if (h->nthreads > 1 && c->colmt)
    {
        const size_t msw = c->msw > 0 ? (size_t)c->msw : 0;
        int ok = msw <= cap;
        T = thread_pool_workers_for(h->nthreads);
        if (T > c->nnatsscr) T = c->nnatsscr;
        T = _lmr_fused_team(K, T); //! eight lanes or more for a worker
        if (T < 2)
            return 0;
        for (t = 0; t < T; t++)
        {
            a[t].h = h; a[t].x = x; a[t].z = z; a[t].tid = t; a[t].c2r = c2r; a[t].from_W = ip;
            a[t].lo = (K * (size_t)t / (size_t)T) & ~(size_t)7;
            a[t].hi = t + 1 == T ? K : (K * (size_t)(t + 1) / (size_t)T) & ~(size_t)7;
            a[t].sw = msw ? msw : a[t].hi - a[t].lo;
            if (a[t].sw > cap || a[t].hi <= a[t].lo) ok = 0;
        }
        if (!ok)
            return 0;
        if (ip)
            _lmr_ranges(h, x, z, c2r ? 2 : 0); //! the whole input into W
        thread_pool_run(T, _lmf_tramp, a, sizeof a[0]);
        _vfft_il2d_col_mt_count++;             //! counted as a threaded pass
        return 1;
    }
    /* Serial: tiles of wc lanes. wc = 0 is the whole plane as one tile, where the scratch holds
     * it: the work of the three-phase form without the plane W. Its one strip packs everything
     * before a bin is written, so in place it needs no first pass. A width beyond the scratch
     * goes to the three-phase form. */
    {
        const size_t wc = c->wc > 0 ? (size_t)c->wc : (K <= cap ? K : 0);
        if (wc == 0 || wc > cap)
            return 0;
        if (ip && wc < K)
            _lmr_ranges(h, x, z, c2r ? 2 : 0);
        a[0].h = h; a[0].x = x; a[0].z = z; a[0].lo = 0; a[0].hi = K; a[0].sw = wc; a[0].tid = 0; a[0].c2r = c2r;
        a[0].from_W = ip && wc < K;
        _lmf_tramp(&a[0]);
        return 1;
    }
}
//! The R2C executor of a 1D real batch: the fused strips, or else the three phases over the plane.
static int _lmr_exec(struct vfft_plan_s *h, vfft_dir_t dir, const vfft_real *xin, vfft_real *zout)
{
    (void)dir; //! an R2C plan runs forward only; the other direction is refused earlier
    if (h->lm_pair) //! an odd N, or N = 2: a short kernel or the lanes in pairs (il/rank1/lm_pair_il.h)
        return _lmp_exec_r2c(h, dir, xin, zout);
    if (_lmr_fused(h, xin, zout, 0))
        return 0;
    _lmr_ranges(h, xin, zout, 0);
    _lm_cols(h, h->lm_W, h->lm_W, 0);
    _lmr_ranges(h, xin, zout, 1);
    return 0;
}
//! The C2R executor of a 1D real batch, in the same way.
static int _lmc_exec(struct vfft_plan_s *h, vfft_dir_t dir, const vfft_real *zin, vfft_real *xout)
{
    (void)dir; //! a C2R plan runs backward only
    if (h->lm_pair)
        return _lmp_exec_c2r(h, dir, zin, xout);
    if (_lmr_fused(h, zin, xout, 1))
        return 0;
    _lmr_ranges(h, zin, xout, 2);
    _lm_cols(h, h->lm_W, h->lm_W, 1);
    _lmr_ranges(h, zin, xout, 3);
    return 0;
}
/*! Returns the order of the fold of a real batch for a chain of M: the inverse of the order of
 *  the rows after the scrambled pass, so that the fold reads row k at the row of the pass
 *  that holds it. NULL with *ok = 1 for a chain of one stage, which is natural; *ok = 0
 *  where the order cannot be derived. */
static int *_lmr_perm_of(const int *R, int nst, int M, int *ok)
{
    int *np, *p, k;
    *ok = 1;
    if (nst < 2)
        return NULL;
    np = _il2d_nat_perm(R, nst, M);
    p = np ? (int *)vfft_plain_malloc((size_t)M * sizeof(int)) : NULL;
    if (!p)
    {
        free(np);
        *ok = 0;
        return NULL;
    }
    for (k = 0; k < M; k++)
        p[np[k]] = k;
    free(np);
    return p;
}
/*! Fills the twiddles of the fold, each rounded once (common/math/tw_exact.h):
 *  w^k = e^(-2 pi i k / N), for k = 0 .. M. */
static void _lmr_tw_fill(vfft_real *tw, int M, int N)
{
    int k;
    for (k = 0; k <= M; k++)
    {
        double c, s;
        vfft_cs2pi_exact((long long)k, (long long)N, &c, &s);
        tw[2 * k] = c;
        tw[2 * k + 1] = -s;
    }
}

/* The candidates of a lane-major batch in the chain race (_il2d_race_chains and _il2d_race_heat
 * in il/rank2/il2d_tier.h, with an _il2d_lmform_t). A chain is timed in each serial form in
 * which its create runs it, through the pass of that create, on a plan that holds the chain:
 * its kernels, its tables and its natural order; for a 1D real batch also the order of its
 * fold, the plane and the twiddles. The candidate sets the lane tile as the serial
 * candidates of _lm_race set it. The complex pass, and the first axis of a real 2D or 3D
 * batch, go through _lm_cols; a 1D real batch through its executor. The dense scratch is
 * built by the builder that the create uses at the thread count of the plan, so the limit
 * that decides between a tile and the form beyond it is that of the create. */

//! Keeps the first block of the scratch only: the candidates run serial, and use that one.
static void _lm_sscr_keep_one(vfft_ilcol_t *c)
{
    int t;
    for (t = 1; t < c->nnatsscr; t++)
    {
        vfft_aligned_free(c->natsscr[t]);
        c->natsscr[t] = NULL;
    }
    if (c->nnatsscr > 1)
        c->nnatsscr = 1;
}
/*! Opens the shared parts of a chain race for a lane-major batch: the dense scratch for each
 *  kind of chain and, for a 1D real batch, the plane of the three-phase form and the
 *  twiddles of the fold. Returns 0 when out of memory. */
static int _lm_chain_open(_il2d_lmform_t *f, int N1, size_t rn, int nat_req)
{
    const size_t K = rn;
    memset(&f->sscr, 0, sizeof f->sscr);
    memset(&f->snat, 0, sizeof f->snat);
    f->W = f->tw = NULL;
    f->wc = 0;
    f->mt = -1;
    f->msw = 0;
    /* A natural chain: the strip scratch of the transposed pass, at the thread count of the plan,
     * with every block kept: its dense lanes use a block for each worker. The chains of one
     * stage in the pool run the plain pass (one stage is natural by itself): their scratch
     * for the dense tiles is below, as the create builds it. */
    if (nat_req && f->kind != 1)
    {
        const int workers = f->T > 1 ? thread_pool_workers_for(f->T) : 1;
        f->snat.nat = 1;
        (void)_lmtx_scr_build(&f->snat, N1, K, workers);
    }
    //! A 1D real batch: its scratch at T, the three-phase plane, and the twiddles of the fold.
    if (f->kind == 1)
    {
        (void)_lmr_sscr_build(&f->sscr, N1, K, f->T > 1 ? f->T : 1);
        f->W = (vfft_real *)vfft_aligned_alloc((2 * (size_t)N1 * rn + 8) * sizeof(vfft_real));
        f->tw = (vfft_real *)vfft_aligned_alloc(2 * ((size_t)N1 + 1) * sizeof(vfft_real));
        if (!f->W || !f->tw)
        {
            _lm_chain_close(f);
            return 0;
        }
        _lmr_tw_fill(f->tw, N1, 2 * N1);
    }
    else if (f->T <= 1)
        (void)_lm_sscr_build(&f->sscr, N1, K, 1); //! one thread: the scratch of every create
    else
    {
        //! Several threads: the scratch that _lm_race builds for its threaded candidates.
        const int workers = thread_pool_workers_for(f->T);
        if (workers >= 2)
            (void)_lm_sscr_build(&f->sscr, N1, K, workers);
    }
    _lm_sscr_keep_one(&f->sscr);
    return 1;
}
//! Frees the shared parts of the race.
static void _lm_chain_close(_il2d_lmform_t *f)
{
    _il2d_nat_sscr_free(&f->sscr);
    _il2d_nat_sscr_free(&f->snat);
    vfft_aligned_free(f->W);
    vfft_aligned_free(f->tw);
    f->W = f->tw = NULL;
}
/*! Lists the forms on one thread in which the create runs a chain: the widths that the race of
 *  the batch offers. For the transposed pass of a natural chain: the plane form (0), and the
 *  dense strips at each width that its scratch holds (_lmtx_widths). For the scrambled
 *  complex pass, by the rule of the serial forms (il/planning/policy_il.h): a chain with a
 *  Rader stage walks the plane; another chain runs the tiles of the serial list that the
 *  rule allows, or the walk where there is none; a chain of one stage both, in float. A 1D
 *  real batch, which is not under that rule: the whole plane or the walk (0), and every width
 *  of the serial list. Returns the count, which is at most 8. */
static int _lm_chain_forms(const _il2d_lmform_t *f, int N1, size_t rn, const int *R, int nat, int *wcs)
{
    int lad[6], nl, i, n = 0;
    if (nat && f->kind != 1)
    {
        wcs[n++] = 0;
        return n + _lmtx_widths(&f->snat, N1, rn, wcs + n);
    }
    nl = _il2d_sw_ladder(N1, rn, 1, lad, 6);
    if (f->kind != 0)
    {
        wcs[n++] = 0;
        for (i = 0; i < nl; i++)
            wcs[n++] = lad[i];
        return n;
    }
    if (vfft_policy_lm_walk_races(R[0] == N1))
        wcs[n++] = 0;
    if (vfft_policy_lm_serial_tiles(VFFT_IL2D_RADER_RADIX(R[0])))
        for (i = 0; i < nl; i++)
            if (vfft_policy_lm_tile_ok(lad[i], rn, 0))
                wcs[n++] = lad[i];
    if (n == 0)
        wcs[n++] = 0;
    return n;
}
/*! Lists the threaded forms of a natural chain that can run on T threads, on the plan that
 *  holds the chain: the forms 0 .. 2 of the transposed pass, with the strip widths of the
 *  dense lanes beside them (_lmtx_mt_forms). Returns the count. Every other chain has none:
 *  its threaded form is raced on the winning chain, in _lm_race. */
static int _lm_chain_mt_forms(const struct vfft_plan_s *h, int T, int *arms, int *msws)
{
    const vfft_ilcol_t *c = &h->il2d_col;
    const int workers = thread_pool_workers_for(T);
    if (!c->nat || c->blu || c->tpc || workers < 2)
        return 0;
    return _lmtx_mt_forms(c, workers, arms, msws);
}
/*! Makes the plan that a candidate runs: the chain of the candidate in the descriptor, without
 *  bands and serial, with the scratch of the batch for its kind of chain, and the fields of
 *  a 1D real batch beside it. Returns NULL when the order of the fold of a 1D real batch
 *  cannot be derived for the chain (its create would refuse it), or when memory runs out. */
static struct vfft_plan_s *_lm_chain_plan(const _il2d_lmform_t *f, int N1, size_t rn, int nst, const int *R,
                                          const int *L, vfft_il2p_fn const *ff, vfft_il2p_fn const *fb,
                                          vfft_real *const *tf, vfft_real *const *tb, int nat, const int *perm,
                                          vfft_real *nscr)
{
    struct vfft_plan_s *h = (struct vfft_plan_s *)vfft_plain_calloc(1, sizeof *h);
    //! The scratch: that of the transposed pass (snat) for a natural chain, and sscr otherwise.
    const vfft_ilcol_t *sd = (nat && f->kind != 1) ? &f->snat : &f->sscr;
    vfft_ilcol_t *c;
    int s;
    if (!h)
        return NULL;
    h->transform = f->kind == 0 ? VFFT_C2C : f->rev ? VFFT_C2R : VFFT_R2C;
    h->placement = f->ip ? VFFT_INPLACE : VFFT_OUTOFPLACE;
    h->layout = (int)VFI_LAYOUT_IL;
    h->N = f->kind == 1 ? 2 * N1 : N1;
    h->K = rn;
    h->nthreads = 1;
    h->lm = 1;
    c = &h->il2d_col;
    c->N = N1;
    c->rn = rn;
    c->nst = nst;
    memcpy(c->R, R, (size_t)nst * sizeof c->R[0]);
    memcpy(c->L, L, (size_t)nst * sizeof c->L[0]);
    memcpy(c->f, ff, (size_t)nst * sizeof c->f[0]);
    memcpy(c->b, fb, (size_t)nst * sizeof c->b[0]);
    memcpy(c->tf, tf, (size_t)nst * sizeof c->tf[0]);
    memcpy(c->tb, tb, (size_t)nst * sizeof c->tb[0]);
    c->nat = nat;
    c->natperm = (int *)perm;
    c->natscr = nscr;
    c->natsscr = sd->natsscr;
    c->nnatsscr = sd->nnatsscr;
    c->natswcap = sd->natswcap;
    c->natdense = sd->natdense;
    c->lmsw = -1;
    c->lmmt = -1;
    /* The forward stages of the transposed pass take the kernel with the twiddle before. A radix
     * that has none cannot be in such a chain. */
    if (nat)
        for (s = 0; s < nst - 1; s++)
            if (!(s == 0 && !fb[0]) && !(c->p[s] = vfft_il2p_t2cp_col_fn(R[s])))
            {
                free(h);
                return NULL;
            }
#ifdef VFFT_FLOAT
    if (nat && !_lmtx_signed(c, 0))
    {
        free(h);
        return NULL;
    }
#endif
    if (f->kind == 1)
    {
        int ok;
        h->lm_M = N1;
        h->lm_W = f->W;
        h->lm_tw = f->tw;
        h->lm_perm = _lmr_perm_of(R, nst, N1, &ok);
        if (!ok)
        {
            free(h);
            return NULL;
        }
    }
    return h;
}
/*! Frees such a plan. It owns the order of its fold only: the tables, the scratch and the
 *  planes belong to the race. */
static void _lm_chain_plan_free(struct vfft_plan_s *h)
{
    if (!h)
        return;
#ifdef VFFT_FLOAT
    //! And what _lmtx_signed gave the chain.
    {
        vfft_ilcol_t *c = &h->il2d_col;
        int s, any = 0;
        for (s = 0; s < c->nst; s++)
            if (c->rec[s])
            {
                vfft_aligned_free(c->tf[s]);
                any = 1;
            }
        if (any)
            free(c->natperm);
    }
#endif
    free(h->lm_perm);
    free(h);
}
/*! One candidate: the serial form of the create at the lane tile of the candidate, or a
 *  threaded form of a natural chain. In the context, h is the plan, wc the tile, and lmarm
 *  the threaded form plus 1; in place, zo is z. */
static void _lm_chain_arm(void *v)
{
    _il2d_race_ctx_t *a = (_il2d_race_ctx_t *)v;
    struct vfft_plan_s *h = a->h;
    h->il2d_col.wc = a->wc;
    /* A threaded form, on the threads of the plan (the chain race on several threads,
     * _il2d_race_heat): the pass that the batch runs with that choice. The plan is put back
     * to one thread afterwards, because its serial forms share it. */
    if (a->lmarm)
    {
        vfft_ilcol_t *c = &h->il2d_col;
        const int t0 = h->nthreads;
        h->nthreads = a->T;
        c->colmt = 1;
        c->natarm = a->lmarm - 1;
        c->msw = a->lmmsw;
        _lm_cols(h, a->z, a->zo, h->transform == VFFT_C2R);
        c->colmt = 0;
        c->natarm = 0;
        c->msw = 0;
        h->nthreads = t0;
#ifdef VFFT_FLOAT
        _lm_arm_turn(&a->z, &a->zo, a->T);
#endif
        return;
    }
    //! A 1D real batch: its executor, which runs the fused strips or the three-phase form.
    if (h->lm_M > 0)
    {
        if (h->transform == VFFT_C2R)
            _lmc_exec(h, VFFT_BACKWARD, a->z, a->zo);
        else
            _lmr_exec(h, VFFT_FORWARD, a->z, a->zo);
    }
    else
        //! The complex pass, or the first axis of a real batch of rank 2 or 3; backward for C2R.
        _lm_cols(h, a->z, a->zo, h->transform == VFFT_C2R);
#ifdef VFFT_FLOAT
    _lm_arm_turn(&a->z, &a->zo, a->T);
#endif
}
/*! Creates the plan of a lane-major batch of 1D real transforms, R2C or C2R by the request: the
 *  same chain of M on the row that the two directions share, and the executor of the
 *  direction. Returns NULL, with a warning, when the request is refused. */
static vfft_plan _vfft_create_lmr_il(const vfft_cfg_t *cfg, struct vfft_wisdom_s *W, int N, size_t K)
{
    const int T = _vfft_plan_threads(cfg), M = N / 2, c2r = cfg->transform == VFFT_C2R;
    vw2_ilcol_key_t ck;
    vfft_ilcol_t col;
    char forms[64];
    int bwl = -1, btf = -1, bro = -1, bcmt = -1, bcmtt = -1, bblu = -1, oom = 0;
    struct vfft_plan_s *h;
    if (!vfft_policy_batch_lane_major(cfg))
    {
        _vfft_warn("vfft_create: the lane-major interleaved real batch serves R2C and C2R at N >= 2 and "
                   "howmany >= 2, in either placement (got %s N=%d howmany=%zu)",
                   _vfft_tname(cfg->transform), N, K);
        return NULL;
    }
    //! An odd N has no half, and N = 2 leaves a chain of one point: il/rank1/lm_pair_il.h serves them.
    if ((N & 1) || N == 2)
        return _vfft_create_lmp_il(cfg, W, N, K);
    memset(&ck, 0, sizeof ck);
    ck.rank = 1; ck.n0 = N; ck.n1 = K; ck.ord = VW2_ORD_NAT; ck.real = 1; ck.nthreads = T; ck.lm = 1;
    _il2d_blu_ctx.W = W;
    _il2d_blu_ctx.cfg = cfg;
    _il2d_blu_ctx.N2 = K;
    _il2d_blu_chain_hook = _il2d_blu_m_chain;
    memset(&col, 0, sizeof col);
    forms[0] = 0;
    if (!_il2d_col_build(W, cfg, &ck, M, K, /*nat_req=*/0, &col, forms, sizeof forms,
                         &bwl, &btf, &bro, &bcmt, &bcmtt, &bblu, &oom))
    {
        if (!oom) //! out of memory: the warning of the builder stands
            _vfft_warn("vfft_create: lane-major interleaved R2C batch N=%d x K=%zu: no column pass serves the packed "
                       "length M=%d (the column builder refused); unsupported", N, K, M);
        return NULL;
    }
    h = (struct vfft_plan_s *)vfft_plain_calloc(1, sizeof *h);
    if (!h)
    {
        _vfft_warn("vfft_create: lane-major interleaved %s batch N=%d x K=%zu: out of memory (the plan)",
                   _vfft_tname(cfg->transform), N, K);
        _il2d_col_free(&col);
        return NULL;
    }
    h->transform = c2r ? VFFT_C2R : VFFT_R2C;
    h->placement = cfg->placement;
    h->layout = (int)VFI_LAYOUT_IL;
    h->N = N;
    h->N2 = 0;
    h->K = K;
    h->nthreads = T;
    h->lm = 1;
    h->lm_M = M;
    h->il2d_col = col;
    h->il2d_col.N = M;
    h->il2d_col.rn = K;
    h->il2d_col.wl = 0;
    h->il2d_col.cut = 0;
    h->il2d_col.tfuse = 0;
    h->il2d_col.wc = 0;
    //! The order of the rows after the scrambled pass: the fold reads row k where the pass left it.
    if (!h->il2d_col.blu)
    {
        int ok;
        h->lm_perm = _lmr_perm_of(h->il2d_col.R, h->il2d_col.nst, M, &ok);
        if (!ok)
        {
            _vfft_warn("vfft_create: lane-major interleaved R2C batch N=%d x K=%zu: the chain's permutation at M=%d "
                       "does not derive; unsupported", N, K, M);
            _il2d_col_free(&h->il2d_col);
            free(h);
            return NULL;
        }
    }
    h->lm_W = (vfft_real *)vfft_aligned_alloc((2 * (size_t)M * K + 8) * sizeof(vfft_real));
    h->lm_tw = (vfft_real *)vfft_aligned_alloc(2 * ((size_t)M + 1) * sizeof(vfft_real));
    //! Out of memory for the packed plane (M x K complex values) or the twiddles: refused.
    if (!h->lm_W || !h->lm_tw)
    {
        _vfft_warn("vfft_create: lane-major interleaved %s batch N=%d x K=%zu: out of memory (its packed plane needs "
                   "%.1f MB)", _vfft_tname(cfg->transform), N, K, (2.0 * (double)M * (double)K + 8.0) * sizeof(vfft_real) / 1048576.0);
        vfft_aligned_free(h->lm_W); vfft_aligned_free(h->lm_tw); free(h->lm_perm);
        _il2d_col_free(&h->il2d_col);
        free(h);
        return NULL;
    }
    _lmr_tw_fill(h->lm_tw, M, N);
    //! The scratch of the fused strips, which are raced below.
    if (!h->il2d_col.blu && !h->il2d_col.tpc)
        (void)_lmr_sscr_build(&h->il2d_col, M, K, T);
    //! Out of memory in the race, which has warned.
    if (_lm_race(h, W, cfg, &ck, bcmt))
    {
        vfft_destroy((vfft_plan)h);
        return NULL;
    }
    //! The executor of the direction of the plan; the other direction is refused.
    h->k1_exec = c2r ? _lmc_exec : _lmr_exec;
    h->k1_go[VFFT_FORWARD] = c2r ? NULL : _lmr_exec;
    h->k1_go[VFFT_BACKWARD] = c2r ? _lmc_exec : NULL;
    /* The rows of the 1D plan of a turned prime pass go on the row of this plan, as for the
     * complex batch above. Without them, a later create would race that 1D plan of M again,
     * and the clones for the workers could differ from it. */
    if (W && !W->vw2_off_2d && h->il2d_col.tpcS)
    {
        vw2_key_t pk;
        vw2__ilcol_key(&ck, &pk);
        if (vfft_child_row_update(&W->vw2, &pk, "tpc_", h->il2d_col.tpcS))
            _vw2_persist(W, cfg);
    }
    (void)bcmtt; (void)bwl; (void)btf; (void)bro; (void)bblu;
    return (vfft_plan)h;
}
#endif // VFFT_IL_LM_BATCH_IL_H
