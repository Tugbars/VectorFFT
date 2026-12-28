/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/*!
 * @file fftnd_real_il.h
 * @brief Interleaved real transforms of rank 3: R2C and C2R of one volume.
 *
 * A row-major real volume of N1 x N2 x N3, with N3 contiguous, has the half spectrum of
 * N1 x N2 x hp3 interleaved complex values, with hp3 = N3/2 + 1. The real pass has to come
 * first in R2C and last in C2R, so the order of the passes is fixed. R2C: the planes first,
 * and then axis 0, which sees the spectrum as a plane of N1 rows of N2 hp3 complex values.
 * C2R: axis 0 first, and then the planes. The plan is made of parts of two others: the 2D
 * real plan (il/rank2), for a plane; and the column pass (il/rank2/il2d_col.h), for axis 0
 * and for axis 1 of the pay-once structure.
 *
 * The structure (s=) and the form of axis 0 (nf=) are raced.
 * @verbatim
 *   s=1  child      the 2D real plan of (N2, N3) for each plane, with every choice of a 2D
 *                   real plan, raced on a private store (plane_)
 *   s=2  pay-once   the reordering is paid once, in the write of the last pass. R2C: the
 *                   row pass of the child for each plane, into a private volume; the plain
 *                   chain of axis 1 in place there, in scrambled order; and then axis 0
 *                   from the private volume, whose one permuting write puts the planes and
 *                   the row blocks at their natural places. C2R: the plain forward chain
 *                   on axis 1 in place (the rows come out scrambled), and the backward
 *                   rows written to their natural rows, one group of the last stage at a
 *                   time
 *   s=3  band       C2R only. The stages of axis 0 before the cut, out of place into the
 *                   private volume; then, for each band of L[cut] planes, the later stages
 *                   in place and the C2R of the planes of the band (the child), while they
 *                   are in the cache. Every cut is a candidate; wl_c2r= is the band width
 *
 *   nf=1  in place  axis 0 in place, at the pitch of the volume. R2C: the kernel of a chain
 *                   of one stage, which is natural, or the natural pass through a scratch
 *                   of the size of the volume; a Bluestein axis runs only here. For
 *                   pay-once: the stages before the last in place, and the last stage out
 *                   of place, one row block at a time. C2R: the first stage of the forward
 *                   chain out of place, and the rest in place on the private volume
 *   nf=2  strips    axis 0 by dense strips of columns: N1 x nsw complex values are gathered
 *                   into a strip scratch, the plain chain runs there, and the rows are
 *                   scattered back (R2C: to the natural planes, and for pay-once to the
 *                   natural row blocks too; C2R: in the order of the chain)
 *   nf=3  stages    threaded only (cmtf=3), R2C, pay-once: axis 0 by stage and by group of
 *                   legs. One run of the pool for each stage, each worker on whole planes
 *                   of the groups of the stage (_ilndr_axis0_stage_range). The serial walk
 *                   has no such form
 * @endverbatim
 * The candidates run the whole transform on scratch at create. The winner is recorded as s=,
 * nf= and nsw= (R2C), or as s_c2r=, nf_c2r=, nsw_c2r= and wl_c2r= (C2R), on the real row of
 * rank 3, beside the tokens of the chain of axis 0 (chain=, blu=, forms=) and of the chain
 * of axis 1 of pay-once (chain1=), which the two directions share. What the loser needed is
 * freed. VFFT_ILNDR_ARM=1|2|3, VFFT_ILNDR_NF=1|2|3, VFFT_ILNDR_SW=w and VFFT_ILNDR_WL=w set
 * them by hand; a choice set by hand is never recorded.
 *
 * C2R and its input. The spectrum of the caller is kept: axis 0 runs out of place, into a
 * private volume of the size of the input. When the caller allows the input to be
 * destroyed, axis 0 runs in place in the caller's spectrum, and nothing is allocated. C2R
 * pays nothing for the order. Its pass of axis 0 is the forward chain
 * (bwd[n] = fwd[(N - n) mod N]), so position q holds the real plane (N1 - nat[q]) mod N1,
 * and the write of each plane, which is out of place anyway, puts it there. The same
 * identity holds on axis 1 in the pay-once structure.
 *
 * In place. One volume, with every row padded to 2 hp3 doubles. In C2R, a plane is written
 * where its spectrum lies. The strips scatter row q to plane neg0[q]; a chain of one stage
 * runs its backward kernel; a Bluestein or a turned prime axis is natural by itself; and
 * those planes run in place, in even ranges. Only the form in place of a chain of two stages
 * or more leaves the planes permuted, and its planes then go along the cycles of the
 * permutation (the walk, at _ilndr_c2r_plane_out_w). A plan in place has a row of its own,
 * and a plan at its own pitch has tokens of its own on it (_p).
 *
 * Threading. As for the complex plans (il/rank3/fftnd_il.h), the partition is by planes:
 * ranges of planes on clones of the child, and ranges of columns, of row blocks or of bands
 * for axis 0. The structure, the form and the plane team of the threaded plan are raced at
 * the thread count of the plan, and can differ from those of one thread (cmt=, cmts=, cmtf=,
 * cmtw= and cmtp=; with _c2r for C2R). VFFT_ILNDR_MT and VFFT_ILNDR_PT set them by hand.
 * VFFT_ILNDR_PROF prints the time of the planes and of axis 0 at every execute.
 *
 * The store. The create may read a 2D row: when the row of rank 3 holds no plane_ tokens, the
 * store of the child is filled from the 2D real row of (N2, N3), so that a plane which a 2D
 * create has raced is not raced again here. It never writes one: the whole plan, with the
 * rows of the child, goes on the row of rank 3.
 *
 * What runs here: R2C and C2R, rank 3, one transform for a plan, out of place or in place,
 * in the default or the natural order, with every extent 2 or more. An odd N3 goes through
 * the row plan of an odd length. With a prime N1, axis 0 is a Bluestein, which has no plain
 * chain: the child structure runs it, in the form in place. A contiguous batch
 * (howmany >= 2) is the wrapper of il/rank2/plane_queue.h over this plan: K walks of this
 * plan, one for each volume.
 *
 * vfft.c includes it after il/rank3/fftnd_il.h, whose _vfft_create_rank34_il calls the
 * create through a forward declaration, and after the files of the 2D real plan; and
 * before il/il_create.h.
 */
#ifndef VFFT_IL_RANK3_FFTND_REAL_IL_H
#define VFFT_IL_RANK3_FFTND_REAL_IL_H

//! The state of a real plan of rank 3; the plan struct holds it as ilndr.
typedef struct vfft_ilndr_s {
    //! hp3 is the pitch of a spectrum row, in complex values: N3/2 + 1, or the plan's own pitch.
    int N[3], hp3;
    int hpn;                      //!< the bins of a row: N3/2 + 1
    size_t plane;                 //!< complex values of a plane, N2 * hp3: one row of axis 0
    int c2r;                      //!< the direction of the plan
    int destroy;                  //!< C2R: axis 0 runs in place in the caller's spectrum
    /*! In place: one volume, every row padded to 2 hp3 doubles, and the input is the output; C2R
     *  then destroys its input by nature. 1: the caller's volume, at the pitch of the bins.
     *  2: the buffers of the plan, with the rows at the pitch that the policy names; such a
     *  plan has choices of its own, in the tokens with _p. */
    int ip;
    int arm;                      //!< s=: 1 child, 2 pay-once, 3 band (C2R only)
    int nf;                       //!< nf=: the form of axis 0: 1 in place, 2 strips
    int nsw;                      //!< nsw=: the strip width, in columns
    int cut, wl;                  //!< band: stages [0, cut) first; bands of wl = L[cut] planes
    vfft_ilcol_t ax0;             //!< axis 0: the plain chain (chain=, blu=, forms=)
    vfft_ilcol_t ax0n;            //!< R2C: axis 0 as a natural pass in place, at 2 stages or more
    int ax0n_on;
    /*! C2R: axis 0 runs the backward pass of the column pass itself. A Bluestein or a turned
     *  prime axis has no stages to run forward, and its backward pass leaves the planes in
     *  natural order (neg0 and pos0 are the identity). The child structure only. */
    int ax0bwd;
    vfft_ilcol_t ax1;             //!< pay-once: axis 1, a plain chain for each plane (chain1=)
    int ax1_on;
    int *nat0, *nat1;             //!< row after the chain -> natural row; one stage: the identity
    //! C2R: position -> the real index of the bin of the forward chain there: (N - nat) mod N.
    int *neg0, *neg1;
    int *pos0;                    //!< C2R in place: the inverse of neg0: where real plane r lies
    struct vfft_plan_s *cf;       //!< R2C: the 2D R2C child of (N2, N3), on one thread
    struct vfft_plan_s *cb;       //!< C2R: the 2D C2R child
    /*! 1 when the child of a plane is an in-place plan: for a volume in place, in R2C and in the
     *  child structure of C2R. Else it is out of place: for a volume out of place; and, in
     *  place, for the pay-once structure alone, which calls the row pass of the child out of
     *  place, from its axis-1 plane into the volume. */
    int cbip;
    struct vfft_wisdom_s *childS; //!< their private store; its rows are plane_ on the row
    double *V;                    //!< the private volume: pay-once R2C; C2R unless `destroy`
    double *sscr;                 //!< the strip scratch: N1 x nsw complex values
    /*! C2R in place: the first plane of a cycle (the walk); or the axis-1 plane of the pay-once
     *  structure, for a plane that lies at its own position: its rows permute inside it. */
    double *pbuf;
    char *vis;                    //!< the visited flags of the walk: N1
    int *cycs, *cycl, ncyc;       //!< C2R in place: the cycles of neg0, the longest first
    /*! The sequence S of the walk (every cycle from its start, S[i+1] = pos0[S[i]]), and the
     *  first index of each cycle in it. */
    int *seq, *cyc0;
    /*! The pieces of S for the threaded walk: the start, the length, the next piece of the cycle
     *  (the last plane reads its copy), and the worker. They are dealt at every execute. */
    int *pc_a, *pc_n, *pc_next, *pc_w, npc, npc_max;
    //! The axis-1 planes of the workers, for the pay-once structure: worker t > 0 has pbw[t-1].
    double **pbw;
    int npbw;
    double **pcb;                 //!< the copies of the first planes of the pieces (npc_max)
    int mt_t;                     //!< the thread count of the plan, as the create took it
    /*! VFFT_ILNDR_PROF, read at create: every execute prints the time of the planes and of axis
     *  0 to stderr; a threaded execute prints the wall time of each phase, with its workers. */
    int prof;
    /* The threaded forms. mt is the choice at the thread count of the plan (0 serial, 2 by
     * planes). mts, mtf, mtwl and mtcut are the structure, the form and the band that the
     * threaded plan runs; they can differ from s= and nf=. ptw is the width of the plane team
     * (0: the full team). cw holds the clones of the 2D child (worker t > 0 uses cw[t-1]), and
     * sscrw the strip scratches of the workers. */
    int mt, mts, mtf, mtwl, mtcut, ptw;
    struct vfft_plan_s **cw;
    int ncw;
    double **sscrw;
    int nsscrw;
} vfft_ilndr_t;

/* The profile: the walks add up the times of their phases, and every execute prints a line,
 * as VFFT_ILND_PROF does for the complex plans. The later stages of the serial band structure
 * count as axis 0. The threaded walk prints the same line for the structure and the form that
 * it runs (mts, mtf), with the thread count of the pool and the workers of the planes and of
 * axis 0; phase 5 of its bands (the later stages and the planes of a band, on one worker)
 * counts as planes. st holds the time of each stage of the form by stages. */
typedef struct { double planes, axis0, st[8]; } _ilndr_prof_t;
static _ilndr_prof_t _ilndr_prof;
//! Prints the line of the profile.
static void _ilndr_prof_line(const vfft_ilndr_t *d, int arm, int nf, const char *team)
{
    fprintf(stderr, "[ilndr prof] %dx%dx%d %s %s/%s%s: planes %.0f ns, axis 0 %.0f ns (%.1f%% / %.1f%%)\n",
            d->N[0], d->N[1], d->N[2], d->c2r ? "c2r" : "r2c",
            arm == 3 ? "band" : arm == 2 ? "payonce" : "child", nf == 3 ? "stages" : nf == 2 ? "strips" : "inplace", team,
            _ilndr_prof.planes, _ilndr_prof.axis0,
            100.0 * _ilndr_prof.planes / (_ilndr_prof.planes + _ilndr_prof.axis0 + 1e-9),
            100.0 * _ilndr_prof.axis0 / (_ilndr_prof.planes + _ilndr_prof.axis0 + 1e-9));
}
//! Prints the line of a serial execute.
static void _ilndr_prof_print(const vfft_ilndr_t *d)
{
    _ilndr_prof_line(d, d->arm, d->nf, "");
}
//! Prints the line of a threaded execute, with the workers of the planes and of axis 0.
static void _ilndr_prof_print_mt(const vfft_ilndr_t *d, int T, int tpl, int tax)
{
    char team[96];
    int n = snprintf(team, sizeof team, " mt T=%d teams planes/axis0 %d/%d", T, tpl, tax);
    //! The form by stages: the time of each stage of axis 0, one run of the pool each.
    if (d->mtf == 3)
    {
        int s;
        n += snprintf(team + n, sizeof team - (size_t)n, " stages");
        for (s = 0; s < d->ax0.nst && n < (int)sizeof team - 16; s++)
            n += snprintf(team + n, sizeof team - (size_t)n, "%c%.0f", s ? '+' : ' ', _ilndr_prof.st[s]);
    }
    _ilndr_prof_line(d, d->mts, d->mtf, team);
}

//! Returns the natural permutation of a chain; a chain of one stage is natural: the identity.
static int *_ilndr_nat_perm(const int *R, int nst, int N)
{
    int *p, j;
    if (nst >= 2)
        return _il2d_nat_perm(R, nst, N);
    p = (int *)vfft_plain_malloc((size_t)N * sizeof(int));
    if (p)
        for (j = 0; j < N; j++) p[j] = j;
    return p;
}
//! Returns the inverse of a permutation.
static int *_ilndr_inv_of(const int *p, int N)
{
    int *q = (int *)vfft_plain_malloc((size_t)N * sizeof(int));
    int j;
    if (q)
        for (j = 0; j < N; j++) q[p[j]] = j;
    return q;
}
//! Returns the permutation of C2R: position j holds the real index (N - nat[j]) mod N.
static int *_ilndr_neg_of(const int *nat, int N)
{
    int *p = (int *)vfft_plain_malloc((size_t)N * sizeof(int));
    int j;
    if (p)
        for (j = 0; j < N; j++) p[j] = (N - nat[j]) % N;
    return p;
}

/* When the pay-once structure (s=2) is open. It is one rule, in two halves, asked by the
 * create of the column plans it built and by the estimate (il/estimate/real_estimate_nd_il.h)
 * of the column plans of its recipe: so the estimate never writes a structure that the create
 * drops, and writes the row of axis 1 wherever the create reads it. blu > 0 marks a Bluestein
 * column and tpc > 0 a turned prime pass, in both: the estimate's -1 (not written) is "no". */

/*! Whether axis 0 can carry the pay-once structure: a plain chain, neither a Bluestein column
 *  nor a turned prime pass, that does not end in a stage without a kernel. The R2C forms in
 *  place and by stages call the kernel of the last stage themselves, for the one permuting
 *  write of the structure (_ilndr_axis0_leafoop_range, _ilndr_axis0_stage_range); a chain of
 *  one Rader stage has no such kernel, its engine takes the place of it (_il2d_resolve in
 *  il/rank2/il2d_cols.h). The create asks the rule for every form and both directions. Where
 *  it holds, the create builds the chain of axis 1 from its row, or races it, whatever
 *  structure the row holds. */
static inline int _ilndr_payonce_ax0(int blu, int tpc, const int *R, int nst)
{
    return blu <= 0 && tpc <= 0 && nst >= 1 && !(nst == 1 && VFFT_IL2D_RADER_RADIX(R[0]));
}
/*! Whether axis 1 can run in the pay-once structure. The passes run it as plain stages on each
 *  plane (_il2d_col_stages), and C2R writes the backward rows by the natural permutation of
 *  that chain (_ilndr_rows_bwd_payonce). A Bluestein column and a turned prime pass have
 *  neither, so the structure is not open over them; the child structure runs such an axis
 *  inside the 2D plan of each plane. */
static inline int _ilndr_payonce_ax1(int blu, int tpc)
{
    return blu <= 0 && tpc <= 0;
}

//! The R2C passes.

/*! Fetches the cache lines of a spectrum plane for writing, before the row pass of a worker
 *  writes the plane. On several threads a plane out of place lies in lines that other cores
 *  hold: the workers of the pass across the planes (axis 0; under a plan of a higher rank, its
 *  first axis) wrote or read them last. A core asks for the line of a store only when the
 *  store is about to leave its store buffer, a few lines at a time, and a rows kernel writes
 *  its bins behind a run of stack stores, so its lines arrive few at a time. Asked for
 *  before the row pass, the lines arrive together (_il2d_row_own in il/rank2/il2d_tier.h). A
 *  build whose target has no PREFETCHW asks with a read prefetch, and gains the same here.
 *
 *  Only where the policy says so (vfft_policy_ilndr_owns): on a plane larger than the L1
 *  cache the fetch costs more than the wait. The rows kernels of 36 and 40 points, which
 *  spill most and waited longest, ask for the rows of each iteration themselves. */
static inline void _ilndr_plane_own(const vfft_ilndr_t *d, double *pl)
{
    if (vfft_policy_ilndr_owns(2 * d->plane * sizeof(double)))
        _il2d_row_own(pl, 2 * d->plane);
}
/*! The planes [q_lo, q_hi) of the child structure: the 2D real plan, from each real plane to
 *  its spectrum plane in dst. own: the spectrum plane is fetched for writing first
 *  (_ilndr_plane_own). */
static void _ilndr_planes_child_range(const vfft_ilndr_t *d, struct vfft_plan_s *cf, const double *x, double *dst,
                                      int q_lo, int q_hi, int own)
{
    //! In place, the padded plane lies where its spectrum plane goes.
    const size_t rp = d->ip ? 2 * d->plane : (size_t)d->N[1] * (size_t)d->N[2];
    int q;
    for (q = q_lo; q < q_hi; q++)
    {
        if (own)
            _ilndr_plane_own(d, dst + 2 * (size_t)q * d->plane);
        _vfft_exec6((vfft_plan)cf, VFFT_FORWARD, (double *)(x + (size_t)q * rp), NULL,
                     dst + 2 * (size_t)q * d->plane, NULL);
    }
}
/*! The same over all the planes, on the child of the plan: the plane pass of one thread. Its
 *  planes are the caller's own, and nothing is fetched, unless the plan runs as one share of a
 *  threaded execute: a block of a plan of a higher rank, whose first axis leaves the planes
 *  with its workers as axis 0 does here. */
static void _ilndr_planes_child(const vfft_ilndr_t *d, const double *x, double *dst)
{
    _ilndr_planes_child_range(d, d->cf, x, dst, 0, d->N[0], !d->ip && thread_pool_in_run());
}
/*! The planes [q_lo, q_hi) of the pay-once structure: the row pass of the child, and then the
 *  plain chain of axis 1, in place. own: out of place, the plane of the private volume is
 *  fetched for writing first (_ilndr_plane_own). */
static void _ilndr_planes_payonce_range(const vfft_ilndr_t *d, struct vfft_plan_s *cf, const double *x, double *V,
                                        int q_lo, int q_hi, int own)
{
    const size_t rp = (size_t)d->N[1] * (size_t)d->N[2];
    const vfft_ilcol_t *a = &d->ax1;
    int q;
    for (q = q_lo; q < q_hi; q++)
    {
        double *pl = V + 2 * (size_t)q * d->plane;
        //! In place: the padded plane goes into the private volume, and the rows run there.
        if (d->ip)
        {
            memcpy(pl, x + 2 * (size_t)q * d->plane, 2 * d->plane * sizeof(double));
            _il2d_real_rows_fwd(cf, pl, pl);
        }
        else
        {
            if (own)
                _ilndr_plane_own(d, pl);
            _il2d_real_rows_fwd(cf, x + (size_t)q * rp, pl);
        }
        _il2d_col_stages(pl, pl, d->N[1], (size_t)d->hp3, 0, a->nst, a->R, a->L, a->f, a->tf, 0);
    }
}
//! The same over all the planes.
static void _ilndr_planes_payonce(const vfft_ilndr_t *d, const double *x, double *V)
{
    _ilndr_planes_payonce_range(d, d->cf, x, V, 0, d->N[0], 0);
}
/*! One strip of axis 0: the columns [c0, c0 + w) of every plane go to the strip scratch, the
 *  plain chain runs there, and row q goes to plane perm[q] (NULL: q), at the output columns
 *  [o0, o0 + w). */
static void _ilndr_strip(const vfft_ilndr_t *d, double *sscr, const double *src, double *dst, size_t c0, size_t o0,
                         size_t w, const int *perm)
{
    const vfft_ilcol_t *a = &d->ax0;
    const size_t P = d->plane;
    int q;
    for (q = 0; q < d->N[0]; q++)
        memcpy(sscr + 2 * (size_t)q * w, src + 2 * ((size_t)q * P + c0), 2 * w * sizeof(double));
    _il2d_col_stages(sscr, sscr, d->N[0], w, 0, a->nst, a->R, a->L, a->f, a->tf, 0);
    for (q = 0; q < d->N[0]; q++)
        memcpy(dst + 2 * ((size_t)(perm ? perm[q] : q) * P + o0), sscr + 2 * (size_t)q * w, 2 * w * sizeof(double));
}
//! The strips over the columns [k_lo, k_hi) of a row of axis 0: the range of a worker.
static void _ilndr_axis0_strips_range(const vfft_ilndr_t *d, double *sscr, const double *src, double *dst,
                                      const int *perm, size_t k_lo, size_t k_hi)
{
    const size_t W = (size_t)d->nsw;
    size_t c0;
    for (c0 = k_lo; c0 < k_hi; c0 += W)
    {
        const size_t w = (c0 + W <= k_hi) ? W : k_hi - c0;
        _ilndr_strip(d, sscr, src, dst, c0, c0, w, perm);
    }
}
//! The strips over the whole width.
static void _ilndr_axis0_strips(const vfft_ilndr_t *d, const double *src, double *dst, const int *perm)
{
    _ilndr_axis0_strips_range(d, d->sscr, src, dst, perm, 0, d->plane);
}
/*! The strips of the pay-once structure, over the row blocks [b_lo, b_hi). A strip stays inside
 *  a row block of hp3 columns. Block b is a row in the scrambled order of axis 1, and it
 *  goes to row nat1[b]. */
static void _ilndr_axis0_strips_blocks_range(const vfft_ilndr_t *d, double *sscr, const double *src, double *dst,
                                             int b_lo, int b_hi)
{
    const size_t W = (size_t)d->nsw, hp3 = (size_t)d->hp3;
    int b;
    for (b = b_lo; b < b_hi; b++)
    {
        const size_t ib = (size_t)b * hp3, ob = (size_t)d->nat1[b] * hp3;
        size_t c0;
        for (c0 = 0; c0 < hp3; c0 += W)
        {
            const size_t w = (c0 + W <= hp3) ? W : hp3 - c0;
            _ilndr_strip(d, sscr, src, dst, ib + c0, ob + c0, w, d->nat0);
        }
    }
}
//! The same over all the row blocks.
static void _ilndr_axis0_strips_blocks(const vfft_ilndr_t *d, const double *src, double *dst)
{
    _ilndr_axis0_strips_blocks_range(d, d->sscr, src, dst, 0, d->N[1]);
}
/*! Axis 0 of the pay-once structure in the form in place (R2C), over the row blocks
 *  [b_lo, b_hi): the stages before the last in place on V, and the last stage from V to z,
 *  one row block at a time, with both permutations in its write. The legs of the last stage
 *  are consecutive rows: group g is the rows g Rl .. g Rl + Rl - 1, which go to the natural
 *  rows nat0[g Rl] + r N1/Rl. */
static void _ilndr_axis0_leafoop_range(const vfft_ilndr_t *d, double *V, double *z, int b_lo, int b_hi)
{
    const vfft_ilcol_t *a = &d->ax0;
    const size_t P = d->plane, hp3 = (size_t)d->hp3;
    const int nst = a->nst, Rl = a->R[nst - 1], G = d->N[0] / Rl;
    vfft_il2p_fn fn = a->f[nst - 1];
    int b, g;
    if (nst > 1) //! the stages before the last, on the columns of the range, in place
        _il2d_col_stages2(V + 2 * (size_t)b_lo * hp3, V + 2 * (size_t)b_lo * hp3, d->N[0], P,
                          (size_t)(b_hi - b_lo) * hp3, 0, nst - 1, a->R, a->L, a->f, a->tf, 0);
    for (b = b_lo; b < b_hi; b++)
    {
        const double *in = V + 2 * (size_t)b * hp3;
        double *out = z + 2 * (size_t)d->nat1[b] * hp3;
        for (g = 0; g < G; g++)
            fn(in + 2 * (size_t)g * Rl * P, NULL, out + 2 * (size_t)d->nat0[g * Rl] * P, NULL, NULL, NULL,
               P, 0, (size_t)G * P, 0, hp3);
    }
}
//! The same over all the row blocks.
static void _ilndr_axis0_leafoop(const vfft_ilndr_t *d, double *V, double *z)
{
    _ilndr_axis0_leafoop_range(d, V, z, 0, d->N[1]);
}
/*!
 * @brief Runs the range [lo, hi) of one stage of axis 0 in the form by stages (nf = 3: R2C,
 *        the pay-once structure, threaded).
 *
 * It is axis 0 of the pay-once structure as _ilndr_axis0_leafoop_range runs it, split by
 * stage and by group of legs, and not by row block. Stage s works on the R[s] planes
 * {b L[s] + d + j D}, j < R[s], of block b and digit d: a group, numbered g = b D + d. The
 * N1/R groups of a stage, times the P lanes of a plane, are one flat range, cut evenly over
 * the workers. So a worker runs whole planes (the R planes of a group), and only a group at
 * the boundary of a range is cut by lanes.
 *
 * Why. Split by row blocks (nf = 1), the row of axis 0 is cut into N2 blocks of hp3 columns,
 * and a stage before the last reads runs of hp3 columns of every plane, at the stride of a
 * plane. Those planes were just written by the plane phase, and lie modified in the L2 of
 * the other workers; the prefetchers do not cover that pattern. Here a worker reads long
 * runs, from the cache of the worker that wrote each plane.
 *
 * The stages before the last run in place on V, one digit for each kernel call: the walk of
 * the kernel over the digits is entered at digit d, with the base at plane b L + d and the
 * table at the R - 1 records of digit d, as _il2d_dmt_tramp of il/rank2/il2d_tier.h does.
 * The last stage goes from V to z with both permutations, as the form in place writes them:
 * the planes g R + r to nat0[g R] + r N1/R, and row block b to nat1[b]. The same values go
 * through the same kernels in the same order of lanes, so the output has the bits of the
 * form in place and of the serial walk. One run of the pool for each stage. Not for a Rader
 * stage: its scratch belongs to a slot of the pool, not to a group.
 *
 * @param d   the plan
 * @param V   the private volume
 * @param z   the spectrum
 * @param s   the stage
 * @param lo  the first unit of the range; a unit is group * P + lane
 * @param hi  the end of the range
 */
static void _ilndr_axis0_stage_range(const vfft_ilndr_t *d, double *V, double *z, int s, size_t lo, size_t hi)
{
    const vfft_ilcol_t *a = &d->ax0;
    const size_t P = d->plane, hp3 = (size_t)d->hp3;
    const int R = a->R[s], L = a->L[s], D = L / R, leaf = (s == a->nst - 1), G = d->N[0] / R;
    const vfft_il2p_fn fn = a->f[s];
    const double *tab = a->tf[s];
    size_t u = lo;
    while (u < hi)
    {
        //! Group g, with its lanes [l0, l1): digit dg of block g / D; row0 is its first plane.
        const size_t g = u / P, l0 = u - g * P, l1 = (hi - g * P < P) ? hi - g * P : P;
        const size_t dg = g % (size_t)D, row0 = (g / (size_t)D) * (size_t)L + dg;
        //! In place on V: one digit of the walk of the kernel of the stage.
        if (!leaf)
        {
            double *p = V + 2 * (row0 * P + l0);
            if (D == 1)
                fn(p, NULL, p, NULL, NULL, NULL, P, 0, P, 0, l1 - l0);
            else
                fn(p, NULL, p, NULL, tab + dg * (size_t)(R - 1) * VFFT_IL_T2CREC, NULL,
                   (size_t)D * P, P, (size_t)D * P, 1, l1 - l0);
        }
        else
        {
            //! The last stage, from V to z, one row block of the range of lanes at a time.
            const double *in = V + 2 * row0 * P;
            double *out = z + 2 * (size_t)d->nat0[(int)g * R] * P;
            size_t l = l0;
            while (l < l1)
            {
                const size_t b = l / hp3, le = ((b + 1) * hp3 < l1) ? (b + 1) * hp3 : l1;
                fn(in + 2 * l, NULL, out + 2 * ((size_t)d->nat1[b] * hp3 + (l - b * hp3)), NULL, NULL, NULL,
                   P, 0, (size_t)G * P, 0, le - l);
                l = le;
            }
        }
        u = g * P + l1;
    }
}
/*! Axis 0 of the child structure in place (R2C): by the natural descriptor where one was built;
 *  else by the plain pass of axis 0, which is natural by itself: a chain of one stage, a
 *  Bluestein or a turned prime axis. */
static void _ilndr_axis0_inplace(const vfft_ilndr_t *d, double *z)
{
    if (d->ax0n_on)
        _il2d_col_exec(&d->ax0n, z, z, 0);
    else
        _il2d_col_exec(&d->ax0, z, z, 0);
}
//! The serial R2C: the real volume x to the spectrum z, by the structure and the form.
static void _ilndr_execute_r2c(const vfft_ilndr_t *d, const double *x, double *z)
{
    double t0 = d->prof ? vfft_now_ns() : 0.0, t1;
    if (d->arm == 2)
        _ilndr_planes_payonce(d, x, d->V);
    else
        _ilndr_planes_child(d, x, z);
    if (d->prof) { t1 = vfft_now_ns(); _ilndr_prof.planes = t1 - t0; t0 = t1; }
    if (d->arm == 2)
    {
        if (d->nf == 2)
            _ilndr_axis0_strips_blocks(d, d->V, z);
        else
            _ilndr_axis0_leafoop(d, d->V, z);
    }
    else if (d->nf == 2)
        _ilndr_axis0_strips(d, z, z, d->nat0);
    else
        _ilndr_axis0_inplace(d, z);
    if (d->prof) { _ilndr_prof.axis0 = vfft_now_ns() - t0; _ilndr_prof_print(d); }
}

//! The C2R passes.

/*! The backward rows of one plane of the pay-once structure. Position p of the plane, in the
 *  scrambled order of axis 1, holds the forward bin nat1[p], which is the real row
 *  (N2 - nat1[p]) mod N2. The last stage of the chain makes nat1 affine within a block: the
 *  positions g Rl + r hold the bins b0 + r S, with b0 = nat1[g Rl] and S = N2/Rl. So the rows
 *  of each group of the last stage are the arithmetic progression (N2 - b0) - r S, and the
 *  rows kernel (two rows or more, a stride on each side) writes a whole group in one call,
 *  with a descending stride of the output. The group that wraps at row 0 takes two calls. A
 *  child without the rows kernel goes row by row. */
static void _ilndr_rows_bwd_payonce(const vfft_ilndr_t *d, struct vfft_plan_s *h, const double *pl, double *yp)
{
    const size_t hp3 = (size_t)d->hp3;
    const size_t rp3 = d->ip ? 2 * hp3 : (size_t)d->N[2]; //! the pitch of the real rows
    const int N2 = d->N[1], nst = d->ax1.nst, Rl = nst ? d->ax1.R[nst - 1] : N2, S = N2 / Rl;
    const size_t negS = (size_t)0 - (size_t)S * rp3;      //! the descending stride, as a size_t
    int g, r;
    if (!(h->il2d_rx_on && h->il2d_rx_lm))
    {
        for (r = 0; r < N2; r++)
            _il2d_rows_bwd_set(h, pl + 2 * (size_t)r * hp3, hp3, (size_t)d->neg1[r], 1, 1, yp, rp3);
        return;
    }
    for (g = 0; g < N2 / Rl; g++)
    {
        const int b0 = d->nat1[g * Rl];
        const double *in = pl + 2 * (size_t)g * Rl * hp3;
        /* The rows 0, N2 - S, N2 - 2 S, ...: the positions 0 and 1 go to the rows 0 and N2 - S,
         * and then the positions from 1 on go on, descending. */
        if (b0 == 0)
        {
            h->il2d_rx_lm(in, NULL, yp, NULL, NULL, NULL, hp3, 0, (size_t)(N2 - S) * rp3, 0, 2);
            if (Rl >= 3)
                h->il2d_rx_lm(in + 2 * hp3, NULL, yp + (size_t)(N2 - S) * rp3, NULL, NULL, NULL, hp3, 0, negS, 0, (size_t)(Rl - 1));
        }
        else
            h->il2d_rx_lm(in, NULL, yp + (size_t)(N2 - b0) * rp3, NULL, NULL, NULL, hp3, 0, negS, 0, (size_t)Rl);
    }
}
static void _ilndr_c2r_plane_out_w(const vfft_ilndr_t *d, struct vfft_plan_s *cb, double *pb, int arm,
                                   double *src, double *dstplane); //!< defined below
/*! The C2R of the planes [q_lo, q_hi), from the output V of axis 0 into y. Out of place,
 *  position q holds the real plane neg0[q], and the write of the plane puts it there. In
 *  place (V is y, and every plane lies at its own position), each plane runs where it lies;
 *  the pay-once structure goes through its axis-1 plane pb. */
static void _ilndr_c2r_planes_on(const vfft_ilndr_t *d, struct vfft_plan_s *cb, double *pb, int arm, double *V,
                                 double *y, int q_lo, int q_hi)
{
    const size_t rp = (size_t)d->N[1] * (size_t)d->N[2];
    int q;
    for (q = q_lo; q < q_hi; q++)
    {
        double *pl = V + 2 * (size_t)q * d->plane, *yp;
        if (d->ip)
        {
            _ilndr_c2r_plane_out_w(d, cb, pb, arm, pl, pl);
            continue;
        }
        yp = y + (size_t)d->neg0[q] * rp;
        if (arm == 2)
        {
            const vfft_ilcol_t *a = &d->ax1;
            _il2d_col_stages(pl, pl, d->N[1], (size_t)d->hp3, 0, a->nst, a->R, a->L, a->f, a->tf, 0);
            _ilndr_rows_bwd_payonce(d, cb, pl, yp);
        }
        else
            _vfft_exec6((vfft_plan)cb, VFFT_BACKWARD, pl, NULL, yp, NULL);
    }
}
//! The same on the child and the buffer of the plan.
static void _ilndr_c2r_planes(const vfft_ilndr_t *d, double *V, double *y, int q_lo, int q_hi)
{
    _ilndr_c2r_planes_on(d, d->cb, d->pbuf, d->arm, V, y, q_lo, q_hi);
}
/*! Tells whether the form nf leaves the planes permuted in place, so that they need the walk:
 *  the forward chain of two stages or more, in the form in place. Not the others: the strips
 *  put every row on its own plane, a chain of one stage runs its backward kernel, and a
 *  backward axis 0 is natural. */
static int _ilndr_c2r_walks(const vfft_ilndr_t *d, int nf)
{
    return d->ip && nf != 2 && !d->ax0bwd && d->ax0.nst >= 2;
}
static void _vfft_il_execute(vfft_plan h, vfft_dir_t dir, vfft_real *sre, vfft_real *sim, vfft_real *dre,
                             vfft_real *dim); //!< defined in il/il_execute.h
/*!
 * @brief Makes one real plane in place: from its spectrum plane at src into its real rows at
 *        dstplane (row pitch 2 hp3). The volume is the caller's.
 *
 * The child structure runs the in-place 2D C2R child, built at the pitch of the volume: on
 * the plane itself; or, in the walk, from the position that holds the plane into its own
 * position. That is the in-place plan run from one plane into another, with the source used
 * up, through the internal execute: vfft_execute takes one buffer for an in-place plan. The
 * pay-once structure runs its axis-1 stages in place on the source, and its rows go
 * straight to their places. When the plane lies at its own position (src == dstplane), the
 * axis-1 stages go out of the volume into the buffer pb, because the rows permute inside
 * the plane, and the rows are written from there.
 *
 * The walk. Where axis 0 left the planes permuted (the form in place of a chain of two
 * stages or more: position q holds the spectrum plane of the real plane neg0[q]), the
 * planes go along the cycles of that permutation, backward, through one buffer. The first
 * plane of the cycle is copied out, and then every plane is made from the position that
 * holds it (pos0, the inverse) straight into its own place: one copy of a plane for each
 * cycle, and nothing else is moved. Every other form in place leaves each plane at its own
 * position, and the planes run in place in even ranges, as out of place
 * (_ilndr_c2r_planes_on). The band structure writes its planes across bands, so it does not
 * run in place.
 */
static void _ilndr_c2r_plane_out_w(const vfft_ilndr_t *d, struct vfft_plan_s *cb, double *pb, int arm,
                                   double *src, double *dstplane)
{
    /* Pay-once: the plain chain of axis 1 on the source (out of it, into pb, when the plane lies
     * at its own position), and the backward rows to their natural rows. */
    if (arm == 2)
    {
        const vfft_ilcol_t *a = &d->ax1;
        double *pl = (src == dstplane) ? pb : src;
        _il2d_col_stages(src, pl, d->N[1], (size_t)d->hp3, 0, a->nst, a->R, a->L, a->f, a->tf, 0);
        _ilndr_rows_bwd_payonce(d, cb, pl, dstplane);
        return;
    }
    if (src == dstplane)
        _vfft_exec6((vfft_plan)cb, VFFT_BACKWARD, src, NULL, src, NULL);
    else
        //! The walk: the source position is used up; the columns of the child may write on it.
        _vfft_il_execute((vfft_plan)cb, VFFT_BACKWARD, src, NULL, dstplane, NULL);
}
/*! Walks one cycle of the permutation of positions backward from its first position q0,
 *  through the buffer pb: every plane of the cycle is made from the position that holds it,
 *  into its own place. */
static void _ilndr_c2r_cycle_w(const vfft_ilndr_t *d, struct vfft_plan_s *cb, double *pb, int arm,
                               double *V, int q0)
{
    const size_t pn = 2 * d->plane;
    double *tmp = pb;
    int cur = q0; //! the plane being made
    //! The first position of the cycle is copied out: it is read last.
    memcpy(tmp, V + (size_t)q0 * pn, pn * sizeof(double));
    for (;;)
    {
        const int pred = d->pos0[cur]; //! the position that holds the real plane cur
        if (pred == q0)
        {
            _ilndr_c2r_plane_out_w(d, cb, pb, arm, tmp, V + (size_t)cur * pn);
            break;
        }
        _ilndr_c2r_plane_out_w(d, cb, pb, arm, V + (size_t)pred * pn, V + (size_t)cur * pn);
        cur = pred;
    }
}
//! The serial walk: every cycle, on the child and the buffers of the plan.
static void _ilndr_c2r_planes_ip(const vfft_ilndr_t *d, double *V)
{
    int i;
    for (i = 0; i < d->ncyc; i++)
        _ilndr_c2r_cycle_w(d, d->cb, d->pbuf, d->arm, V, d->cycs[i]);
}
/* The threaded walk cuts the cycles. Dealing whole cycles would leave most workers idle: the
 * cycles are few and long. The sequence S of the walk (every cycle from its start,
 * S[i+1] = pos0[S[i]]: plane S[i] is made from position S[i+1] into position S[i], and the
 * last plane of a cycle from its first position) is cut into pieces of at most ceil(N1/T)
 * planes, which are dealt to the workers. First, the first plane of every piece is copied
 * into the buffer of the piece: its position, S[a], is overwritten first thing by the piece
 * itself, while the last plane of the piece before it still needs it. After a join, every
 * piece is walked in order, with its last plane made from the copy of the next piece of the
 * cycle. Each plane is made as in the serial walk, so the output has the same bits. One copy
 * for each piece: at most T plus the count of the cycles. */

//! Before the walk, for one worker: copies the first plane of each of its pieces.
static void _ilndr_c2r_copies_w(const vfft_ilndr_t *d, int tid, double *V)
{
    const size_t pn = 2 * d->plane;
    int p;
    for (p = 0; p < d->npc; p++)
        if (d->pc_w[p] == tid)
            memcpy(d->pcb[p], V + (size_t)d->seq[d->pc_a[p]] * pn, pn * sizeof(double));
}
//! The walk, for one worker: walks its pieces.
static void _ilndr_c2r_pieces_w(const vfft_ilndr_t *d, struct vfft_plan_s *cb, int tid, int arm, double *V)
{
    //! The axis-1 plane of the worker; the sources of the walk are other positions.
    double *pb = tid > 0 ? (d->pbw ? d->pbw[tid - 1] : NULL) : d->pbuf;
    const size_t pn = 2 * d->plane;
    int p, i;
    for (p = 0; p < d->npc; p++)
    {
        if (d->pc_w[p] != tid)
            continue;
        for (i = d->pc_a[p]; i < d->pc_a[p] + d->pc_n[p]; i++)
        {
            const int cur = d->seq[i];
            double *src = (i == d->pc_a[p] + d->pc_n[p] - 1) ? d->pcb[d->pc_next[p]] : V + (size_t)d->seq[i + 1] * pn;
            _ilndr_c2r_plane_out_w(d, cb, pb, arm, src, V + (size_t)cur * pn);
        }
    }
}
/*! Deals the pieces to T workers: pieces of at most ceil(N1/T) planes, every cycle cut into
 *  equal pieces, each to the worker with the least load. Returns 0 when there are more
 *  pieces than buffers: the walk then cannot run threaded. */
static int _ilndr_pieces_deal(const vfft_ilndr_t *d, int T)
{
    long load[THREAD_POOL_MAX_DISPATCH];
    const int N1 = d->N[0];
    const int cap = (N1 + T - 1) / T > 0 ? (N1 + T - 1) / T : 1;
    int i, j, t, npc = 0;
    for (t = 0; t < T; t++)
        load[t] = 0;
    for (i = 0; i < d->ncyc; i++)
    {
        const int L = d->cycl[i], k = (L + cap - 1) / cap, first = npc;
        if (npc + k > d->npc_max)
            return 0;
        for (j = 0; j < k; j++)
        {
            const int a = d->cyc0[i] + (int)((long)L * j / k), b = d->cyc0[i] + (int)((long)L * (j + 1) / k);
            int best = 0;
            d->pc_a[npc] = a;
            d->pc_n[npc] = b - a;
            d->pc_next[npc] = (j + 1 < k) ? npc + 1 : first;
            for (t = 1; t < T; t++)
                if (load[t] < load[best])
                    best = t;
            d->pc_w[npc] = best;
            load[best] += b - a;
            npc++;
        }
    }
    *(int *)&d->npc = npc; //! dealt at each execute; the struct is const there
    return npc > 0;
}
/*! Finds the cycles of neg0 at create: their starts and lengths, the longest first, and the
 *  sequence S of the walk. Returns 0 when memory ran out. */
static int _ilndr_cycles(vfft_ilndr_t *d)
{
    const int N1 = d->N[0];
    int q0, n = 0, i, j, k = 0;
    d->cycs = (int *)vfft_plain_malloc((size_t)N1 * sizeof(int));
    d->cycl = (int *)vfft_plain_malloc((size_t)N1 * sizeof(int));
    d->seq = (int *)vfft_plain_malloc((size_t)N1 * sizeof(int));
    d->cyc0 = (int *)vfft_plain_malloc((size_t)N1 * sizeof(int));
    if (!d->cycs || !d->cycl || !d->seq || !d->cyc0 || !d->vis)
        return 0;
    memset(d->vis, 0, (size_t)N1);
    for (q0 = 0; q0 < N1; q0++)
    {
        int cur = q0, len = 0;
        if (d->vis[q0])
            continue;
        while (!d->vis[cur])
        {
            d->vis[cur] = 1;
            len++;
            cur = d->pos0[cur];
        }
        d->cycs[n] = q0;
        d->cycl[n] = len;
        n++;
    }
    for (i = 1; i < n; i++) //! the longest first, so that the deal balances the workers
    {
        const int s = d->cycs[i], l = d->cycl[i];
        for (j = i; j > 0 && d->cycl[j - 1] < l; j--)
        {
            d->cycs[j] = d->cycs[j - 1];
            d->cycl[j] = d->cycl[j - 1];
        }
        d->cycs[j] = s;
        d->cycl[j] = l;
    }
    d->ncyc = n;
    //! S: cycle i from its start, position after position.
    for (i = 0; i < n; i++)
    {
        int cur = d->cycs[i];
        d->cyc0[i] = k;
        for (j = 0; j < d->cycl[i]; j++)
        {
            d->seq[k++] = cur;
            cur = d->pos0[cur];
        }
    }
    return k == N1;
}
/*! The serial C2R: the spectrum z to the real volume y. Axis 0 is the forward chain on the
 *  natural input (its first stage out of place into V; in place when the input may be
 *  destroyed), and then the planes. In place, the strips put every row on its own plane
 *  (neg0), and a chain of one stage runs its backward kernel (_ilndr_c2r_walks). */
static void _ilndr_execute_c2r(const vfft_ilndr_t *d, const double *z, double *y)
{
    const vfft_ilcol_t *a = &d->ax0;
    double *V = d->destroy ? (double *)z : d->V;
    double t0 = d->prof ? vfft_now_ns() : 0.0, t1;
    /* The band structure: the stages before the cut, from z to V; then, for each band, the
     * later stages and the planes of the band. */
    if (d->arm == 3)
    {
        int q0;
        if (d->prof) { _ilndr_prof.planes = 0.0; _ilndr_prof.axis0 = 0.0; }
        if (d->cut > 0)
            _il2d_col_stages(z, V, d->N[0], d->plane, 0, d->cut, a->R, a->L, a->f, a->tf, 0);
        if (d->prof) { t1 = vfft_now_ns(); _ilndr_prof.axis0 += t1 - t0; t0 = t1; }
        for (q0 = 0; q0 < d->N[0]; q0 += d->wl)
        {
            double *band = V + 2 * (size_t)q0 * d->plane;
            const double *from = d->cut > 0 ? band : z + 2 * (size_t)q0 * d->plane;
            if (d->cut < a->nst)
                _il2d_col_stages(from, band, d->wl, d->plane, d->cut, a->nst, a->R, a->L, a->f, a->tf, 0);
            if (d->prof) { t1 = vfft_now_ns(); _ilndr_prof.axis0 += t1 - t0; t0 = t1; }
            _ilndr_c2r_planes(d, V, y, q0, q0 + d->wl);
            if (d->prof) { t1 = vfft_now_ns(); _ilndr_prof.planes += t1 - t0; t0 = t1; }
        }
        if (d->prof) _ilndr_prof_print(d);
        return;
    }
    /* Axis 0. A Bluestein or a turned prime axis runs its own backward pass, which is natural.
     * The strips: in place, each row goes to its own plane. A chain of one stage in place runs
     * its backward kernel. Else the forward chain, from z to V. */
    if (d->ax0bwd)
        _il2d_col_exec(a, z, V, 1);
    else if (d->nf == 2)
        _ilndr_axis0_strips(d, z, V, d->ip ? d->neg0 : NULL);
    else if (d->ip && a->nst == 1)
        _il2d_col_stages(V, V, d->N[0], d->plane, 0, 1, a->R, a->L, a->b, a->tb, 1);
    else
        _il2d_col_stages(z, V, d->N[0], d->plane, 0, a->nst, a->R, a->L, a->f, a->tf, 0);
    if (d->prof) { t1 = vfft_now_ns(); _ilndr_prof.axis0 = t1 - t0; t0 = t1; }
    if (_ilndr_c2r_walks(d, d->nf))
        _ilndr_c2r_planes_ip(d, V); //! the planes are permuted: the walk
    else
        _ilndr_c2r_planes(d, V, y, 0, d->N[0]);
    if (d->prof) { _ilndr_prof.planes = vfft_now_ns() - t0; _ilndr_prof_print(d); }
}
/* The threaded walks. Each only limits the loops of a serial walk to ranges, so the output has
 * the same bits as on one thread. R2C: the workers take separate ranges of planes (the
 * structure, on the clone of each worker), and then separate ranges of row blocks of the row
 * of axis 0. A block is hp3 columns, so the permuted writes of the last stage of the pay-once
 * structure stay in rows that no other worker writes. In the form by stages (nf = 3), axis 0
 * is one run of the pool for each stage, over separate ranges of lanes of the groups of the
 * stage. C2R: separate ranges of columns for the forward chain of axis 0, and then ranges of
 * planes; in place, the pieces of the walk, where axis 0 left the planes permuted. The band
 * structure of C2R: the stages before the cut by ranges of columns, and then separate bands
 * (the later stages and the planes of the band, on the clone of the worker). Worker t > 0
 * runs the clone cw[t-1] of the child, and has a strip scratch of its own. */

//! The argument of one worker in one phase.
typedef struct { const vfft_ilndr_t *d; const double *in; double *out; double *y; int mode, tid, nt, arm, nf, st; size_t lo, hi; } _ilndr_mt_arg;
//! Runs the share of one worker in one phase.
static void _ilndr_mt_tramp(void *v)
{
    _ilndr_mt_arg *a = (_ilndr_mt_arg *)v;
    const vfft_ilndr_t *d = a->d;
    const vfft_ilcol_t *c = &d->ax0;
    struct vfft_plan_s *cf = a->tid > 0 ? d->cw[a->tid - 1] : (d->c2r ? d->cb : d->cf);
    //! The strip scratch of the worker; none without strips (a Bluestein or a turned prime axis 0).
    double *sscr = a->tid > 0 ? (d->sscrw ? d->sscrw[a->tid - 1] : NULL) : d->sscr;
    const size_t hp3 = (size_t)d->hp3;
    switch (a->mode)
    {
    case 0:
        /* R2C: the planes [lo, hi), on the clone of this worker. Out of place, each plane is
         * fetched for writing before its row pass (_ilndr_plane_own). */
        if (a->arm == 2)
            _ilndr_planes_payonce_range(d, cf, a->in, a->out, (int)a->lo, (int)a->hi, !d->ip);
        else
            _ilndr_planes_child_range(d, cf, a->in, a->out, (int)a->lo, (int)a->hi, !d->ip);
        break;
    case 1:
        //! R2C: axis 0 over the row blocks [lo, hi), from the volume of the planes (z or V) to z.
        if (a->arm == 2)
        {
            if (a->nf == 2)
                _ilndr_axis0_strips_blocks_range(d, sscr, a->in, a->out, (int)a->lo, (int)a->hi);
            else
                _ilndr_axis0_leafoop_range(d, (double *)a->in, a->out, (int)a->lo, (int)a->hi);
        }
        else if (a->nf == 2)
            _ilndr_axis0_strips_range(d, sscr, a->in, a->out, d->nat0, a->lo * hp3, a->hi * hp3);
        else
            //! A chain of one stage, in place, by ranges of columns; no natural pass threads.
            _il2d_col_pass_range(a->out, a->out, d->N[0], d->plane, a->lo * hp3, a->hi * hp3,
                                 c->nst, c->R, c->L, c->f, c->tf, 0);
        break;
    case 8:
        //! R2C by stages (nf = 3): stage st of axis 0 over the lanes [lo, hi) of its groups.
        _ilndr_axis0_stage_range(d, (double *)a->in, a->out, a->st, a->lo, a->hi);
        break;
    case 2:
        /* C2R: the forward chain of axis 0 over the columns [lo, hi), from z to V, or in place.
         * In place, the strips put each row on its own plane, and a chain of one stage
         * runs its backward kernel. */
        if (a->nf == 2)
            _ilndr_axis0_strips_range(d, sscr, a->in, a->out, d->ip ? d->neg0 : NULL, a->lo, a->hi);
        else if (d->ip && c->nst == 1)
            _il2d_col_pass_range(a->in, a->out, d->N[0], d->plane, a->lo, a->hi,
                                 1, c->R, c->L, c->b, c->tb, 1);
        else
            _il2d_col_pass_range(a->in, a->out, d->N[0], d->plane, a->lo, a->hi,
                                 c->nst, c->R, c->L, c->f, c->tf, 0);
        break;
    case 3:
    {
        //! C2R: the planes [lo, hi) from V, on the clone of this worker; pb is its axis-1 plane.
        double *pb = a->tid > 0 ? (d->pbw ? d->pbw[a->tid - 1] : NULL) : d->pbuf;
        _ilndr_c2r_planes_on(d, cf, pb, a->arm, (double *)a->in, a->out, (int)a->lo, (int)a->hi);
        break;
    }
    case 6:
        //! C2R in place: the pieces of this worker, on its clone and its buffers.
        _ilndr_c2r_pieces_w(d, cf, a->tid, a->arm, a->out);
        break;
    case 7:
        //! C2R in place, before the pieces: the first plane of each piece of the worker is saved.
        _ilndr_c2r_copies_w(d, a->tid, a->out);
        break;
    case 4:
        //! The band structure of C2R: the stages before the cut over the columns [lo, hi), z to V.
        _il2d_col_stages2(a->in + 2 * a->lo, a->out + 2 * a->lo, d->N[0], d->plane, a->hi - a->lo,
                          0, d->mtcut, c->R, c->L, c->f, c->tf, 0);
        break;
    case 5:
    {
        /* The bands [lo, hi) of C2R: the later stages in place on V, and then the planes of the
         * band on the clone. out is V, in is z, and y is the real volume. */
        const int wl = d->mtwl, cut = d->mtcut;
        size_t b;
        for (b = a->lo; b < a->hi; b++)
        {
            const int q0 = (int)b * wl;
            double *band = a->out + 2 * (size_t)q0 * d->plane;
            const double *from = cut > 0 ? band : a->in + 2 * (size_t)q0 * d->plane;
            if (cut < c->nst)
                _il2d_col_stages(from, band, wl, d->plane, cut, c->nst, c->R, c->L, c->f, c->tf, 0);
            _ilndr_c2r_planes_on(d, cf, NULL, 1, a->out, a->y, q0, q0 + wl);
        }
        break;
    }
    default:
        break;
    }
}
/*! The range of worker t of T in a phase. The modes by lanes (2 and 4: axis 0 of C2R over the
 *  lanes of the spectrum plane) are cut by _il2d_lanes_cut, at whole cache lines or vectors,
 *  and their T is _il2d_lanes_team's (the reasons are there, in il/rank2/il2d_tier.h); every
 *  other mode is cut evenly. */
static inline size_t _ilndr_phase_cut(int mode, size_t units, int T, int t)
{
    return (mode == 2 || mode == 4) ? _il2d_lanes_cut(units, T, t) : units * (size_t)t / (size_t)T;
}
/*! Runs one phase on T workers; the caller is worker 0. y is the real output that the phase of
 *  the bands writes, and NULL elsewhere. */
static void _ilndr_mt_phase(const vfft_ilndr_t *d, const double *in, double *out, double *y, int mode, int arm, int nf,
                            size_t units, int T)
{
    _ilndr_mt_arg a[THREAD_POOL_MAX_DISPATCH];
    int t;
    for (t = 0; t < T; t++)
    {
        a[t].d = d; a[t].in = in; a[t].out = out; a[t].y = y; a[t].mode = mode; a[t].tid = t; a[t].nt = T;
        a[t].arm = arm; a[t].nf = nf; a[t].st = 0;
        a[t].lo = _ilndr_phase_cut(mode, units, T, t);
        a[t].hi = _ilndr_phase_cut(mode, units, T, t + 1);
    }
    thread_pool_run(T, _ilndr_mt_tramp, a, sizeof a[0]);
}
/*! Runs one stage of axis 0 by stages (nf = 3) on T workers: the N1/R groups of the stage,
 *  times the P lanes, as one flat range, cut evenly. No more workers than units. */
static void _ilndr_mt_stage(const vfft_ilndr_t *d, double *V, double *z, int s, int T)
{
    _ilndr_mt_arg a[THREAD_POOL_MAX_DISPATCH];
    const size_t units = (size_t)(d->N[0] / d->ax0.R[s]) * d->plane;
    int t;
    if ((size_t)T > units)
        T = (int)units;
    for (t = 0; t < T; t++)
    {
        a[t].d = d; a[t].in = V; a[t].out = z; a[t].y = NULL; a[t].mode = 8; a[t].tid = t; a[t].nt = T;
        a[t].arm = 2; a[t].nf = 3; a[t].st = s;
        a[t].lo = units * (size_t)t / (size_t)T;
        a[t].hi = units * (size_t)(t + 1) / (size_t)T;
    }
    thread_pool_run(T, _ilndr_mt_tramp, a, sizeof a[0]);
}
/*! The whole transform on the threads of the pool, with the structure, the form and the band
 *  of the threaded plan (mts, mtf, mtwl). Returns 0 when it cannot run threaded. The plane
 *  team is that of the complex plans (_ilnd_plane_team in il/rank3/fftnd_il.h). */
static int _ilndr_execute_mt(const vfft_ilndr_t *d, const double *in, double *out)
{
    const int T = thread_pool_workers_for(d->mt_t);
    const int arm = d->mts, nf = d->mtf;
    const size_t N2 = (size_t)d->N[1], P = d->plane;
    double t0 = 0.0, t1; //! the profile (d->prof): the wall time of each phase
    if (T < 2 || d->mt != 2 || d->ncw < T - 1)
        return 0;
    if (nf == 2 && d->nsscrw < T - 1)
        return 0;
    if (!d->c2r)
    {
        const int Tp = _ilnd_plane_team(d->N[0], d->ptw, T), Tb = N2 < (size_t)T ? (int)N2 : T;
        double *mid = arm == 2 ? d->V : out;
        //! The natural pass of axis 0 does not thread.
        if (arm == 1 && nf == 1 && d->ax0n_on)
            return 0;
        if (arm == 2 && !d->V)
            return 0;
        //! By stages: the pay-once structure only, on a chain of kernels of two stages or more.
        if (nf == 3 && (arm != 2 || d->ax0.nst < 2 || d->ax0.rd0))
            return 0;
        if (d->prof) t0 = vfft_now_ns();
        _ilndr_mt_phase(d, in, mid, NULL, 0, arm, nf, (size_t)d->N[0], Tp);
        if (d->prof) { t1 = vfft_now_ns(); _ilndr_prof.planes = t1 - t0; t0 = t1; }
        /* A Bluestein or a turned prime axis 0 (the child structure, in place on the spectrum):
         * the threaded pass of the descriptor, by lanes (the turned pass through the clone of
         * each worker); else it runs serial. */
        if (d->ax0.blu || d->ax0.tpc)
        {
            if (!_il2d_cols_mt_desc(&d->ax0, d->N[0], out, out, 0, T, NULL, -1))
                _il2d_col_exec(&d->ax0, out, out, 0);
        }
        else if (nf == 3)
        {
            //! One run of the pool for each stage, every stage on all the workers.
            double ts = t0;
            int s;
            for (s = 0; s < d->ax0.nst; s++)
            {
                _ilndr_mt_stage(d, mid, out, s, T);
                if (d->prof) { t1 = vfft_now_ns(); _ilndr_prof.st[s] = t1 - ts; ts = t1; }
            }
        }
        else
            _ilndr_mt_phase(d, mid, out, NULL, 1, arm, nf, N2, Tb);
        if (d->prof) { _ilndr_prof.axis0 = vfft_now_ns() - t0; _ilndr_prof_print_mt(d, T, Tp, nf == 3 ? T : Tb); }
    }
    else
    {
        double *V = d->destroy ? (double *)in : d->V;
        const int Ts = _il2d_lanes_team(P, T), Tp = _ilnd_plane_team(d->N[0], d->ptw, T);
        const int walks = _ilndr_c2r_walks(d, nf);
        /* In place, these cannot run threaded: the band structure; the child structure without
         * an in-place child (an out-of-place child is for the pay-once structure alone); a
         * pay-once worker without its axis-1 plane, when the planes lie at their own places;
         * and a walk without cycles. */
        if (d->ip && (arm == 3 || (arm != 2 && !d->cbip) || (arm == 2 && !walks && d->npbw < Tp - 1) ||
                      (walks && d->ncyc < 1)))
            return 0;
        if (arm == 3)
        {
            const int nb = d->mtwl > 0 ? d->N[0] / d->mtwl : 0;
            const int Tb = nb < T ? nb : T;
            if (nb < 2)
                return 0;
            if (d->prof) { t0 = vfft_now_ns(); _ilndr_prof.axis0 = 0.0; }
            if (d->mtcut > 0)
                _ilndr_mt_phase(d, in, V, NULL, 4, arm, nf, P, Ts);
            if (d->prof) { t1 = vfft_now_ns(); _ilndr_prof.axis0 = t1 - t0; t0 = t1; }
            _ilndr_mt_phase(d, in, V, out, 5, arm, nf, (size_t)nb, Tb);
            if (d->prof) { _ilndr_prof.planes = vfft_now_ns() - t0; _ilndr_prof_print_mt(d, T, Tb, Ts); }
        }
        else
        {
            //! More pieces than buffers: serial. It is decided before any phase writes the volume.
            if (walks && !_ilndr_pieces_deal(d, Tp))
                return 0;
            if (d->prof) t0 = vfft_now_ns();
            /* A Bluestein or a turned prime axis: its backward pass, threaded by lanes by the
             * descriptor; else it runs serial. */
            if (d->ax0bwd)
            {
                if (!_il2d_cols_mt_desc(&d->ax0, d->N[0], in, V, 1, T, NULL, -1))
                    _il2d_col_exec(&d->ax0, in, V, 1);
            }
            else
                _ilndr_mt_phase(d, in, V, NULL, 2, arm, nf, P, Ts);
            if (d->prof) { t1 = vfft_now_ns(); _ilndr_prof.axis0 = t1 - t0; t0 = t1; }
            //! The planes by pieces of the walk: the copies, the join, and the walk.
            if (walks)
            {
                _ilndr_mt_phase(d, V, V, NULL, 7, arm, nf, (size_t)d->npc, Tp);
                _ilndr_mt_phase(d, V, V, NULL, 6, arm, nf, (size_t)d->npc, Tp);
            }
            else
                //! Every plane lies at its own position: even ranges of planes, as out of place.
                _ilndr_mt_phase(d, V, out, NULL, 3, arm, nf, (size_t)d->N[0], Tp);
            if (d->prof) { _ilndr_prof.planes = vfft_now_ns() - t0; _ilndr_prof_print_mt(d, T, Tp, d->ax0bwd ? 1 : Ts); }
        }
    }
    _vfft_ilnd_mt_count++; //! counted for vfft_ilnd_mt_passes(), with the complex plans
    return 1;
}
/* The group execute, for the groups of a contiguous batch (il/rank2/plane_queue.h). It is the
 * threaded walk above, run by G members that are threads of the pool already: one group of
 * the K that the batch runs in one run of the pool. So no member may ask the pool for
 * anything. The phases are those of _ilndr_execute_mt at T = G, over the same ranges (the
 * bodies of _ilndr_mt_tramp), so the output has the bits of the threaded walk and of the
 * serial one. Every join is a wait of each member on the barrier of the group; a member
 * beyond the team of a phase does nothing, and waits. Whether the plan can run this way is
 * decided once, at create (_ilndr_group_ok): inside the run, no member can turn back alone.
 * The profile and the counter of threaded executes belong to the threaded walk (one static
 * each). The groups are counted by the batch, in vfft_pq_grp_passes(). The wait on the barrier
 * is _ilnd_group_sync of il/rank3/fftnd_il.h. */

//! Runs the share of this member in one phase, split as _ilndr_mt_phase splits it over the team Tt.
static void _ilndr_group_phase(const vfft_ilndr_t *d, const double *in, double *out, double *y, int mode, int arm, int nf,
                               size_t units, int Tt, int member)
{
    _ilndr_mt_arg a;
    if (member >= Tt)
        return;
    a.d = d; a.in = in; a.out = out; a.y = y; a.mode = mode; a.tid = member; a.nt = Tt; a.arm = arm; a.nf = nf; a.st = 0;
    a.lo = _ilndr_phase_cut(mode, units, Tt, member);
    a.hi = _ilndr_phase_cut(mode, units, Tt, member + 1);
    _ilndr_mt_tramp(&a);
}
//! Runs the share of this member in one stage of the form by stages, cut as in _ilndr_mt_stage.
static void _ilndr_group_stage(const vfft_ilndr_t *d, double *V, double *z, int s, int G, int member)
{
    _ilndr_mt_arg a;
    const size_t units = (size_t)(d->N[0] / d->ax0.R[s]) * d->plane;
    const int Tt = (size_t)G > units ? (int)units : G;
    if (member >= Tt)
        return;
    a.d = d; a.in = V; a.out = z; a.y = NULL; a.mode = 8; a.tid = member; a.nt = Tt; a.arm = 2; a.nf = 3; a.st = s;
    a.lo = units * (size_t)member / (size_t)Tt;
    a.hi = units * (size_t)(member + 1) / (size_t)Tt;
    _ilndr_mt_tramp(&a);
}
/*! Runs the share of this member in a Bluestein or a turned prime axis 0. The members are
 *  threads of the pool, so nothing is asked of the pool. The turned pass is cut at multiples
 *  of four lanes, and runs through the clone of the member (_il2d_tpc_cols_range_w). The
 *  windows of the Bluestein go by ranges of lanes, as the threaded pass of the descriptor
 *  cuts them over G (_il2d_cols_mt_desc). */
static void _ilndr_group_axis0(const vfft_ilndr_t *d, const double *in, double *out, int rev, int G, int member)
{
    const vfft_ilcol_t *c = &d->ax0;
    const size_t rn = c->rn;
    size_t lo, hi;
    if (c->tpc)
    {
        const int Tt = (size_t)G > rn / 4 ? (int)(rn / 4) : G;
        if (member >= Tt)
            return;
        lo = (rn * (size_t)member / (size_t)Tt) & ~(size_t)3;
        hi = (member == Tt - 1) ? rn : (rn * (size_t)(member + 1) / (size_t)Tt) & ~(size_t)3;
        if (lo < hi)
            _il2d_tpc_cols_range_w(c, member, in, out, rn, lo, hi, rev);
        return;
    }
    {
        const int Tt = rn < (size_t)G ? (int)rn : G;
        if (member >= Tt)
            return;
        lo = rn * (size_t)member / (size_t)Tt;
        hi = rn * (size_t)(member + 1) / (size_t)Tt;
        _il2d_blu_cols_range(in, out, d->N[0], rn, lo, hi, c->blu, c->nst, c->R, c->L, c->f, c->b, c->tf, c->tb,
                             rev ? c->bluchb : c->bluchf, rev ? c->blukb : c->blukf, c->bluscr);
    }
}
/*! Tells whether the plan, created at G threads, can run as one group of G members: the checks
 *  of _ilndr_execute_mt at T = G, and two cases that a group cannot run. The C2R walk in
 *  place: its pieces are dealt at every execute, by writing the state of the plan. And a
 *  column pass with a Rader stage: il/rank1/il_rader_stage.h takes its scratch by the slot
 *  in the pool, so two members of one group would share it. A plan that runs serial at G
 *  (mt != 2) belongs to the queue, not to a group. */
static int _ilndr_group_ok(const vfft_ilndr_t *d, int G)
{
    if (!d || G < 2 || d->mt != 2 || d->mt_t != G || d->ncw < G - 1)
        return 0;
    if (d->mtf == 2 && d->nsscrw < G - 1)
        return 0;
    if (d->ax0.rd0 || (d->mts == 2 && d->ax1_on && d->ax1.rd0))
        return 0;
    //! On a turned prime axis, every member needs a plan of its own (_ilndr_group_axis0).
    if (d->ax0.tpc && (d->ax0.tpcw_n < G - 1 || !d->ax0.tpcplan))
        return 0;
    if (!d->c2r)
    {
        if (d->mts == 1 && d->mtf == 1 && d->ax0n_on)
            return 0;
        //! By stages: the pay-once structure only, at two stages or more.
        if (d->mtf == 3 && (d->mts != 2 || d->ax0.nst < 2))
            return 0;
        return d->mts != 2 || d->V != NULL;
    }
    if (d->ip)
        return 0;
    if (d->mts == 3)
        return d->mtwl > 0 && d->N[0] / d->mtwl >= 2;
    return 1;
}
//! Runs the share of one member of a group in the whole execute.
static void _ilndr_execute_group(const vfft_ilndr_t *d, const double *in, double *out, int member, int G,
                                 _vfft_grp_barrier_t *bar)
{
    const int arm = d->mts, nf = d->mtf;
    const size_t N2 = (size_t)d->N[1], P = d->plane;
    int sense = 0;
    if (!d->c2r)
    {
        const int Tp = _ilnd_plane_team(d->N[0], d->ptw, G), Tb = N2 < (size_t)G ? (int)N2 : G;
        double *mid = arm == 2 ? d->V : out;
        _ilndr_group_phase(d, in, mid, NULL, 0, arm, nf, (size_t)d->N[0], Tp, member);
        _ilnd_group_sync(bar, &sense);
        //! A Bluestein or a turned prime axis 0 goes by lanes.
        if (d->ax0.blu || d->ax0.tpc)
            _ilndr_group_axis0(d, out, out, 0, G, member);
        else if (nf == 3)
        {
            //! By stages: a wait on the barrier between the stages, where the threaded walk joins.
            int s;
            for (s = 0; s < d->ax0.nst; s++)
            {
                if (s)
                    _ilnd_group_sync(bar, &sense);
                _ilndr_group_stage(d, mid, out, s, G, member);
            }
        }
        else
            _ilndr_group_phase(d, mid, out, NULL, 1, arm, nf, N2, Tb, member);
    }
    else
    {
        double *V = d->destroy ? (double *)in : d->V;
        const int Ts = _il2d_lanes_team(P, G), Tp = _ilnd_plane_team(d->N[0], d->ptw, G);
        if (arm == 3)
        {
            const int nb = d->N[0] / d->mtwl, Tb = nb < G ? nb : G;
            if (d->mtcut > 0)
            {
                _ilndr_group_phase(d, in, V, NULL, 4, arm, nf, P, Ts, member);
                _ilnd_group_sync(bar, &sense);
            }
            _ilndr_group_phase(d, in, V, out, 5, arm, nf, (size_t)nb, Tb, member);
        }
        else
        {
            //! A Bluestein or a turned prime axis: its backward pass, by lanes.
            if (d->ax0bwd)
                _ilndr_group_axis0(d, in, V, 1, G, member);
            else
                _ilndr_group_phase(d, in, V, NULL, 2, arm, nf, P, Ts, member);
            _ilnd_group_sync(bar, &sense);
            _ilndr_group_phase(d, V, out, NULL, 3, arm, nf, (size_t)d->N[0], Tp, member);
        }
    }
}
//! The execute: threaded where the plan threads and the threaded walk can run, else serial.
static void vfft_ilndr_execute(const vfft_ilndr_t *d, vfft_dir_t dir, const double *sre, double *dre)
{
    (void)dir; //! the direction is that of the transform of the plan
    if (d->mt == 2 && d->mt_t > 1 && _ilndr_execute_mt(d, sre, dre))
        return;
    if (d->c2r)
        _ilndr_execute_c2r(d, sre, dre);
    else
        _ilndr_execute_r2c(d, sre, dre);
}

//! Frees the state of a real plan of rank 3.
static void vfft_ilndr_destroy(vfft_ilndr_t *d)
{
    if (!d)
        return;
    if (d->cf)
        vfft_destroy((vfft_plan)d->cf);
    if (d->cb)
        vfft_destroy((vfft_plan)d->cb);
    vfft_child_store_free(d->childS);
    _il2d_col_free(&d->ax0);
    if (d->ax0n_on)
        _il2d_col_free(&d->ax0n);
    if (d->ax1_on)
        _il2d_col_free(&d->ax1);
    free(d->nat0);
    free(d->nat1);
    free(d->neg0);
    free(d->neg1);
    free(d->pos0);
    vfft_aligned_free(d->V);
    vfft_aligned_free(d->sscr);
    vfft_aligned_free(d->pbuf);
    free(d->vis);
    free(d->cycs);
    free(d->cycl);
    free(d->seq);
    free(d->cyc0);
    free(d->pc_a);
    free(d->pc_n);
    free(d->pc_next);
    free(d->pc_w);
    if (d->pbw)
    {
        int t;
        for (t = 0; t < d->npbw; t++)
            vfft_aligned_free(d->pbw[t]);
        free(d->pbw);
    }
    if (d->pcb)
    {
        int p;
        for (p = 0; p < d->npc_max; p++)
            vfft_aligned_free(d->pcb[p]);
        free(d->pcb);
    }
    if (d->cw)
    {
        int t;
        for (t = 0; t < d->ncw; t++)
            if (d->cw[t]) vfft_destroy((vfft_plan)d->cw[t]);
        free(d->cw);
    }
    if (d->sscrw)
    {
        int t;
        for (t = 0; t < d->nsscrw; t++)
            vfft_aligned_free(d->sscrw[t]);
        free(d->sscrw);
    }
    free(d);
}

/*! Tells whether a clone of the 2D real child is equivalent to the child: every choice that
 *  decides the bits of the output is the same. Those are the row kernel (by its name: a
 *  kernel, or the rows of an engine), the column plan (the chain, its kernels, natural
 *  order, the last stage), the forms of the whole plan (the fused form, the real transform
 *  along N1, the skewed form, C2R in the caller's spectrum), the pitch of the work plane, an
 *  odd N2, the placement, and the row plan of the plain row pass (_tc_clone_equiv). Whether
 *  a call is made on an aligned stack decides no bits. */
static int _ilndr_child_equiv(const struct vfft_plan_s *a, const struct vfft_plan_s *b)
{
    const vfft_ilcol_t *x = &a->il2d_col, *y = &b->il2d_col;
    const char *why = NULL;
    char na[64], nb[64];
    int s;
    if (a->N != b->N || a->N2 != b->N2 || a->transform != b->transform) why = "shape";
    else if (a->il2d_rx_on != b->il2d_rx_on || a->il2d_rx_lm != b->il2d_rx_lm || (a->il2d_rx_eng != NULL) != (b->il2d_rx_eng != NULL)) why = "row engine";
    else if (a->il2d_oddn2 != b->il2d_oddn2) why = "odd door";
    else if (a->il2d_cx_leaf != b->il2d_cx_leaf) why = "column leaf";
    else if (x->nst != y->nst || x->nat != y->nat || x->blu != y->blu || x->tpc != y->tpc || x->colmt != y->colmt) why = "column plan";
    else if (a->il2d_cx_st != b->il2d_cx_st) why = "staged leaf";
    else if (a->il2d_tf_on != b->il2d_tf_on || a->il2d_rax_on != b->il2d_rax_on || a->il2d_rcsk_on != b->il2d_rcsk_on || a->il2d_cxd_on != b->il2d_cxd_on) why = "whole-plan form";
    else if (a->il2d_rscr_P != b->il2d_rscr_P) why = "plane pitch";
    else if (a->il2d_ip != b->il2d_ip || a->il2d_ipP != b->il2d_ipP) why = "placement";
    else
    {
        for (s = 0; s < x->nst && !why; s++)
            if (x->R[s] != y->R[s] || x->L[s] != y->L[s] || x->f[s] != y->f[s] || x->b[s] != y->b[s]) why = "chain";
        if (!why && a->il2d_rx_on)
        {
            na[0] = nb[0] = 0;
            _il2d_rowx_name(a->il2d_rx_lm, a->il2d_rx_eng, na, sizeof na);
            _il2d_rowx_name(b->il2d_rx_lm, b->il2d_rx_eng, nb, sizeof nb);
            if (strcmp(na, nb) != 0) why = "row engine recipe";
        }
        if (!why && a->il2d_row && b->il2d_row && !_tc_clone_equiv(a->il2d_row, b->il2d_row)) why = "row plan";
        //! The 1D plan of N1 of a turned prime pass: other rows give other bits.
        if (!why && x->tpc && (!x->tpcplan || !y->tpcplan || !_tc_clone_equiv(x->tpcplan, y->tpcplan)))
            why = "turned prime pass";
        if (!why && (a->il2d_row != NULL) != (b->il2d_row != NULL)) why = "row plan";
    }
    if (why && getenv("VFFT_IL2D_LOG"))
        fprintf(stderr, "[ilndr] child clone %dx%d not equivalent: %s\n", a->N, a->N2, why);
    return why == NULL;
}
//! Frees the clones of the child.
static void _ilndr_free_clones(vfft_ilndr_t *d)
{
    int t;
    if (d->cw)
    {
        for (t = 0; t < d->ncw; t++)
            if (d->cw[t]) vfft_destroy((vfft_plan)d->cw[t]);
        free(d->cw);
    }
    d->cw = NULL;
    d->ncw = 0;
}
/*! Builds the T - 1 clones of the child of a plane, on its store (they repeat its rows, and
 *  record nothing), and the buffers of the workers: the axis-1 planes, the copies of the
 *  pieces and the strip scratches. When the structure cannot thread, every clone is freed
 *  and the function returns 0. */
static int _ilndr_build_clones(vfft_ilndr_t *d, const vfft_cfg_t *cfg, int T)
{
    const int n = (T > THREAD_POOL_MAX_DISPATCH ? THREAD_POOL_MAX_DISPATCH : T) - 1;
    struct vfft_plan_s *prim = d->c2r ? d->cb : d->cf;
    vfft_cfg_t cc;
    int t;
    if (n <= 0 || !prim || !d->childS)
        return 0;
    if (d->ncw >= n)
        return d->ncw;
    memset(&cc, 0, sizeof cc);
    cc.transform = cfg->transform;
    /* The placement of the child itself. For a plan at its own pitch (ip = 2), the child takes
     * the pitch and allocates no plane, as every nested create does. */
    cc.placement = d->cbip ? VFFT_INPLACE : VFFT_OUTOFPLACE;
    cc.owned_buffers = d->cbip && d->ip == 2;
    cc.rigor = cfg->rigor;
    cc.dims = 2;
    cc.n[0] = d->N[1];
    cc.n[1] = d->N[2];
    cc.howmany = 1;
    cc.order = VFI_ORDER_NATURAL;
    cc.layout = VFI_LAYOUT_IL;
    cc.nthreads = 1;
    cc.wisdom = (vfft_wisdom *)d->childS;
    cc.wisdom_write = 0;
    d->cw = (struct vfft_plan_s **)vfft_plain_calloc((size_t)n, sizeof *d->cw);
    if (!d->cw)
        return 0;
    for (t = 0; t < n; t++)
    {
        struct vfft_plan_s *c = (struct vfft_plan_s *)_vfft_create_cfg(&cc);
        d->cw[t] = c;
        if (!c || c->nthreads > 1 || !_ilndr_child_equiv(prim, c))
        {
            _vfft_warn("ilndr MT: 2D real child clone %d %s at %dx%d -- the structure cannot thread for this plan",
                       t, c ? "route-mismatched" : "failed to create", d->N[1], d->N[2]);
            d->ncw = t + 1;
            _ilndr_free_clones(d);
            return 0;
        }
    }
    d->ncw = n;
    //! The axis-1 planes of the workers, for the pay-once structure in place.
    if (d->c2r && d->ip && d->ax1_on && d->npbw < n)
    {
        d->pbw = (double **)vfft_plain_calloc((size_t)n, sizeof *d->pbw);
        if (d->pbw)
            for (t = 0; t < n; t++)
            {
                d->pbw[t] = (double *)vfft_aligned_alloc((2 * d->plane + 8) * sizeof(double));
                if (!d->pbw[t]) break;
                d->npbw = t + 1;
            }
    }
    /* The copies of the first planes of the pieces, and the tables of the pieces: at most T
     * plus the count of the cycles, since every cycle is cut into pieces of ceil(N1/T) planes.
     * Only for a forward chain of two stages or more, which is the one axis 0 that can leave
     * the planes permuted (_ilndr_c2r_walks). */
    if (d->c2r && d->ip && !d->pcb && !d->ax0bwd && d->ax0.nst >= 2)
    {
        const int m = d->ncyc + n + 1;
        int p;
        d->pcb = (double **)vfft_plain_calloc((size_t)m, sizeof *d->pcb);
        d->pc_a = (int *)vfft_plain_malloc((size_t)m * sizeof(int));
        d->pc_n = (int *)vfft_plain_malloc((size_t)m * sizeof(int));
        d->pc_next = (int *)vfft_plain_malloc((size_t)m * sizeof(int));
        d->pc_w = (int *)vfft_plain_malloc((size_t)m * sizeof(int));
        if (d->pcb && d->pc_a && d->pc_n && d->pc_next && d->pc_w)
            for (p = 0; p < m; p++)
            {
                d->pcb[p] = (double *)vfft_aligned_alloc((2 * d->plane + 8) * sizeof(double));
                if (!d->pcb[p]) break;
                d->npc_max = p + 1;
            }
    }
    //! The strip scratches of the workers.
    if (d->sscr && d->nsscrw < n)
    {
        d->sscrw = (double **)vfft_plain_calloc((size_t)n, sizeof *d->sscrw);
        if (d->sscrw)
            for (t = 0; t < n; t++)
            {
                d->sscrw[t] = (double *)vfft_aligned_alloc((2 * (size_t)d->N[0] * (size_t)d->nsw + 8) * sizeof(double));
                if (!d->sscrw[t]) break;
                d->nsscrw = t + 1;
            }
    }
    return n;
}

/*! Fills the store of the child from a 2D row. The store of the child is filled from the
 *  plane_ tokens on the row of the plan. When the row has none, it is filled from the 2D
 *  real row of (N2, N3) at the thread count of the plan: the tokens of that row are copied
 *  whole (the rows of its own children are on it) and recorded in the private store as
 *  given, not as raced. Why: a plane that a 2D create has raced already is not raced again
 *  here. A 2D row is never written from here: the whole plan, with the rows of its child,
 *  goes on the row of rank 3. */
static void _ilndr_borrow_2d(struct vfft_wisdom_s *W, struct vfft_wisdom_s *S, int N2, int N3, int T, int ip)
{
    vw2_ilcol_key_t ck;
    vw2_key_t k;
    const vw2_rec_t *row;
    vw2_rec_t r;
    int i, ok = 1;
    if (!W || !S)
        return;
    memset(&ck, 0, sizeof ck);
    ck.rank = 2; ck.n0 = N2; ck.n1 = N3; ck.n2 = 0; ck.ord = VW2_ORD_NAT; ck.axis = 0; ck.real = 1; ck.nthreads = T;
    ck.ip = ip; //! the 2D row of the same placement
    vw2__ilcol_key(&ck, &k);
    row = vw2_lookup(&W->vw2, &k);
    if (!row)
    {
        if (getenv("VFFT_IL2D_LOG"))
        {
            char kb[256];
            vw2__key_format(&k, kb, sizeof kb);
            fprintf(stderr, "[ilndr] no 2D row to borrow for the plane cell %dx%d (looked for %s)\n", N2, N3, kb);
        }
        return;
    }
    memset(&r, 0, sizeof r);
    r.key = row->key;
    for (i = 0; i < row->ntok && ok; i++)
        if (row->tok[i].sect == 1 && vw2_rec_set(&r, 1, row->tok[i].name, row->tok[i].val) != VW2_OK)
            ok = 0;
    if (!ok || vw2_bank(&S->vw2, &r) != VW2_OK)
    {
        vw2_rec_free(&r);
        return;
    }
    vw2_disown(&S->vw2); //! copied, not raced here: not marked as new
    if (getenv("VFFT_IL2D_LOG"))
        fprintf(stderr, "[ilndr] the plane cell %dx%d seeded from the 2D shard\n", N2, N3);
}

//! The race on one thread.

//! One candidate: a structure, a form, and the cut and the width of the bands.
typedef struct { vfft_ilndr_t *d; const double *in; double *out; int arm, nf, cut, wl; char name[24]; } _ilndr_arm_ctx_t;
//! Runs the candidate: sets its choices on the plan, and runs the serial walk.
static void _ilndr_arm_run(void *v)
{
    _ilndr_arm_ctx_t *c = (_ilndr_arm_ctx_t *)v;
    c->d->arm = c->arm;
    c->d->nf = c->nf;
    c->d->cut = c->cut;
    c->d->wl = c->wl;
    if (c->d->c2r)
        _ilndr_execute_c2r(c->d, c->in, c->out);
    else
        _ilndr_execute_r2c(c->d, c->in, c->out);
}

/* The threaded race: serial, on a small volume; and by planes, over the structures, the forms
 * that thread, and the full and the half plane team. Every candidate runs the whole
 * transform at the thread count of the plan. */

//! One candidate of the threaded race; ok falls to 0 when it could not run threaded.
typedef struct { vfft_ilndr_t *d; const double *in; double *out; int mt, arm, nf, cut, wl, ptw, ok; char name[32]; } _ilndr_mt_ctx_t;
//! Runs the candidate.
static void _ilndr_mt_arm_run(void *v)
{
    _ilndr_mt_ctx_t *c = (_ilndr_mt_ctx_t *)v;
    vfft_ilndr_t *d = c->d;
    if (c->mt == 0)
    {
        d->arm = c->arm; d->nf = c->nf; d->cut = c->cut; d->wl = c->wl;
        if (d->c2r) _ilndr_execute_c2r(d, c->in, c->out); else _ilndr_execute_r2c(d, c->in, c->out);
        return;
    }
    d->mt = 2; d->mts = c->arm; d->mtf = c->nf; d->mtcut = c->cut; d->mtwl = c->wl; d->ptw = c->ptw;
    if (c->ok && !_ilndr_execute_mt(d, c->in, c->out))
        c->ok = 0; //! this candidate cannot run threaded here
}

//! The create. Every NULL comes with a warning that gives the reason, as vfft_create promises.

//! Warns that memory ran out for `what`, frees the state, and returns NULL.
static vfft_plan _ilndr_oom(vfft_ilndr_t *d, const vfft_cfg_t *cfg, const char *what)
{
    _vfft_warn("vfft_create: 3D INTERLEAVED %s %dx%dx%d: out of memory (%s)",
               _vfft_tname(cfg->transform), cfg->n[0], cfg->n[1], cfg->n[2], what);
    if (d) vfft_ilndr_destroy(d);
    return NULL;
}
/*! Creates the plan of an R2C or a C2R of rank 3. The choices are settled in this order: the
 *  chain of axis 0, and what each structure and form needs; the structure and the form on
 *  one thread, set by hand, else read from the row, else raced; then the threading, at the
 *  thread count of the plan. Returns NULL, with a warning, when the request is refused, or
 *  when memory runs out. */
static vfft_plan _vfft_create_fftnd_real_il(const vfft_cfg_t *cfg, struct vfft_wisdom_s *W, size_t K)
{
    const int N1 = cfg->n[0], N2 = cfg->n[1], N3 = cfg->n[2];
    const int c2r = (cfg->transform == VFFT_C2R);
    const int nthr = _vfft_plan_threads(cfg);
    const int ip = (cfg->placement == VFFT_INPLACE); //! in place: its own row and race
    const int usable_w = (W && !W->vw2_off_2d);
    const char *log = getenv("VFFT_IL2D_LOG");
    const char *apin = vfft_dev_switch("VFFT_ILNDR_ARM"), *fpin = vfft_dev_switch("VFFT_ILNDR_NF"), *wpin = vfft_dev_switch("VFFT_ILNDR_SW"), *bpin = vfft_dev_switch("VFFT_ILNDR_WL");
    //! The names of the tokens: a plan at its own pitch (ip = 2) has a set of its own, with _p.
    char tkb_s[16], tkb_nf[16], tkb_nsw[16], tkb_wl[16];
    const char *tk_s = tkb_s, *tk_nf = tkb_nf, *tk_nsw = tkb_nsw, *tk_wl = tkb_wl;
    vfft_ilndr_t *d;
    struct vfft_plan_s *h;
    vw2_ilcol_key_t key0, key1;
    vw2_key_t pk;
    char forms0[64], forms1[64];
    int bwl, btf, bro, bcmt, bcmtt, bblu;
    int payonce_ok, strips_ok, arm = 0, nf = 0, nsw = 0, wl = 0, cut = 0, raced = 0, pinned, ip2 = 0, nf3 = 0;
    if (!vfft_policy_ilndr_ok(cfg, K) && !vfft_policy_ilndr_ip_ok(cfg, K, nthr))
    {
        _vfft_warn("vfft_create: 3D INTERLEAVED real serves R2C and C2R one volume per plan (a batch of "
                   "howmany >= 2 as contiguous volumes, VFFT_BATCH_DEFAULT or VFFT_BATCH_CONTIGUOUS, runs "
                   "through the volume queue over this plan), out of place, or in place (every row padded "
                   "to 2*(N3/2+1) doubles), DEFAULT/NATURAL order, every dim >= 2 (got %s, howmany=%zu, "
                   "%dx%dx%d, %s)",
                   _vfft_tname(cfg->transform), K, N1, N2, N3, ip ? "in place" : "out of place");
        return NULL;
    }
    d = (vfft_ilndr_t *)vfft_plain_calloc(1, sizeof *d);
    if (!d)
        return _ilndr_oom(NULL, cfg, "the tier descriptor");
    d->N[0] = N1; d->N[1] = N2; d->N[2] = N3;
    d->hpn = N3 / 2 + 1;
    /* A plan at its own pitch (owned_buffers = 1, in place): the rows are at the pitch that the
     * policy names. hp3 is that pitch; the plane and the row of axis 0 follow from it, and the
     * columns of padding hold zeros. */
    d->hp3 = (ip && cfg->owned_buffers) ? (int)vfft_policy_il2d_ip_pitch((size_t)d->hpn) : d->hpn;
    ip2 = ip && d->hp3 != d->hpn;
    d->plane = (size_t)N2 * (size_t)d->hp3;
    d->c2r = c2r;
    d->ip = ip ? (ip2 ? 2 : 1) : 0;
    d->destroy = c2r && (cfg->destroy_input || ip); //! in place: the input is the output
    snprintf(tkb_s, sizeof tkb_s, "%s%s", c2r ? "s_c2r" : "s", ip2 ? "_p" : "");
    snprintf(tkb_nf, sizeof tkb_nf, "%s%s", c2r ? "nf_c2r" : "nf", ip2 ? "_p" : "");
    snprintf(tkb_nsw, sizeof tkb_nsw, "%s%s", c2r ? "nsw_c2r" : "nsw", ip2 ? "_p" : "");
    snprintf(tkb_wl, sizeof tkb_wl, "wl_c2r%s", ip2 ? "_p" : "");
    d->mt_t = nthr;
    _il2d_blu_ctx.W = W;
    _il2d_blu_ctx.cfg = cfg;
    _il2d_blu_chain_hook = _il2d_blu_m_chain;
    memset(&key0, 0, sizeof key0);
    key0.rank = 3; key0.n0 = N1; key0.n1 = N2; key0.n2 = N3;
    key0.ord = VW2_ORD_NAT; key0.axis = 0; key0.real = 1; key0.nthreads = nthr;
    key0.ip = ip2 ? 2 : ip; //! in place: a row of its own
    key1 = key0; key1.axis = 1;
    vw2__ilcol_key(&key0, &pk);
    /* Axis 0: the plain chain, raced when the row has none. This makes the row, and the two
     * directions share that row. */
    forms0[0] = 0;
    if (!_il2d_col_build(W, cfg, &key0, N1, d->plane, 0, &d->ax0, forms0, sizeof forms0,
                         &bwl, &btf, &bro, &bcmt, &bcmtt, &bblu, NULL))
    {
        vfft_ilndr_destroy(d);
        return NULL;
    }
    /* The natural permutation exists for a plain chain only: a Bluestein or a turned prime axis
     * 0 has no radices to derive it from. strips_ok, below, excludes those axes. */
    d->nat0 = (d->ax0.blu || d->ax0.tpc) ? NULL : _ilndr_nat_perm(d->ax0.R, d->ax0.nst, N1);
    strips_ok = !d->ax0.blu && !d->ax0.tpc && d->nat0 != NULL;
    /* A Bluestein or a turned prime axis 0 has no stages to run forward. So C2R runs the
     * backward pass of the column pass itself, which is natural, and the planes lie at their
     * real positions: both permutations are the identity. */
    if (c2r && (d->ax0.blu || d->ax0.tpc))
    {
        int j;
        d->ax0bwd = 1;
        d->nat0 = (int *)vfft_plain_malloc((size_t)N1 * sizeof(int));
        d->neg0 = (int *)vfft_plain_malloc((size_t)N1 * sizeof(int));
        if (!d->nat0 || !d->neg0)
            return _ilndr_oom(d, cfg, "the axis-0 permutations");
        for (j = 0; j < N1; j++) { d->nat0[j] = j; d->neg0[j] = j; }
    }
    else if (c2r && !strips_ok)
    {
        //! A plain chain whose permutation could not be derived: refused, and never guessed.
        _vfft_warn("vfft_create: 3D INTERLEAVED c2r %dx%dx%d: axis 0's natural permutation could not be derived; unsupported", N1, N2, N3);
        vfft_ilndr_destroy(d);
        return NULL;
    }
    if (c2r && !d->ax0bwd && !(d->neg0 = _ilndr_neg_of(d->nat0, N1)))
        return _ilndr_oom(d, cfg, "the axis-0 permutation");
    if (c2r && ip && d->neg0 && !(d->pos0 = _ilndr_inv_of(d->neg0, N1)))
        return _ilndr_oom(d, cfg, "the axis-0 position permutation");
    if (c2r && ip && (!(d->vis = (char *)vfft_plain_malloc((size_t)N1)) || !_ilndr_cycles(d)))
        //! The cycles of the positions of the planes: for the serial walk and the deal to workers.
        return _ilndr_oom(d, cfg, "the in-place cycle tables");
    /* R2C in the form in place: with two stages or more, axis 0 has a natural descriptor of its
     * own (the natural pass, with a scratch of the size of the volume for the plane before the
     * last stage). A chain of one stage is natural as it is, and so is a Bluestein or a turned
     * prime axis (_il2d_col_build in il/rank2/il2d_tier.h): ax0 runs those in place, serial
     * or threaded by lanes (_ilndr_execute_mt). */
    if (!c2r && !d->ax0.blu && !d->ax0.tpc && d->ax0.nst >= 2)
    {
        char fb[64];
        fb[0] = 0;
        if (_il2d_col_build(W, cfg, &key0, N1, d->plane, 1, &d->ax0n, fb, sizeof fb,
                            &bwl, &btf, &bro, &bcmt, &bcmtt, &bblu, NULL))
            d->ax0n_on = 1;
        else if (!strips_ok)
        {
            _vfft_warn("vfft_create: 3D INTERLEAVED r2c %dx%dx%d: axis 0 has neither a plain chain "
                       "for the strips nor a natural twin (a Bluestein or turned axis whose natural "
                       "column plan could not be built); unsupported", N1, N2, N3);
            vfft_ilndr_destroy(d);
            return NULL;
        }
    }
    /* The pay-once structure: the plain chain of axis 1 for each plane (chain1=, shared by the
     * two directions), over an axis 0 that can carry it (_ilndr_payonce_ax0). Axis 1 is built
     * there, and the structure is open when axis 1 can run in it too (_ilndr_payonce_ax1). */
    payonce_ok = strips_ok && _ilndr_payonce_ax0(d->ax0.blu, d->ax0.tpc, d->ax0.R, d->ax0.nst);
    if (payonce_ok)
    {
        forms1[0] = 0;
        if (_il2d_col_build(W, cfg, &key1, N2, (size_t)d->hp3, 0, &d->ax1, forms1, sizeof forms1,
                            &bwl, &btf, &bro, &bcmt, &bcmtt, &bblu, NULL) && _ilndr_payonce_ax1(d->ax1.blu, d->ax1.tpc))
        {
            d->ax1_on = 1;
            d->nat1 = _ilndr_nat_perm(d->ax1.R, d->ax1.nst, N2);
            if (c2r && d->nat1)
                d->neg1 = _ilndr_neg_of(d->nat1, N2);
            if (!d->nat1 || (c2r && !d->neg1))
                payonce_ok = 0;
        }
        else
        {
            if (d->ax1.nst || d->ax1.blu)
                _il2d_col_free(&d->ax1);
            memset(&d->ax1, 0, sizeof d->ax1);
            payonce_ok = 0;
        }
    }
    //! The private volume: for the pay-once R2C, and for every C2R that must keep its input.
    if ((!c2r && payonce_ok) || (c2r && !d->destroy))
    {
        d->V = (double *)vfft_aligned_alloc((2 * (size_t)N1 * d->plane + 8) * sizeof(double));
        if (!d->V)
        {
            if (c2r) return _ilndr_oom(d, cfg, "the private volume");
            payonce_ok = 0;
        }
        else
            //! Its pages are touched at create, so that the first execute does not pay for them.
            memset(d->V, 0, (2 * (size_t)N1 * d->plane + 8) * sizeof(double));
    }
    //! The strip scratch, at the width set by hand, else that of the row, else that of the policy.
    nsw = wpin ? atoi(wpin) : 0;
    if (nsw <= 0 && usable_w)
        nsw = vw2_ilnd_int_lookup(&W->vw2, &key0, tk_nsw);
    if (nsw <= 0)
        nsw = vfft_policy_ilndr_strip_w(N1, d->plane);
    if (strips_ok)
    {
        d->nsw = nsw;
        d->sscr = (double *)vfft_aligned_alloc((2 * (size_t)N1 * (size_t)nsw + 8) * sizeof(double));
        if (!d->sscr)
            strips_ok = 0;
    }
    //! C2R in place: the plane buffer (the first plane of a cycle, or the axis-1 plane).
    if (c2r && ip && !(d->pbuf = (double *)vfft_aligned_alloc((2 * d->plane + 8) * sizeof(double))))
        return _ilndr_oom(d, cfg, "the plane buffer");
    //! The structure and the form: set by hand, else the row, else the race of both.
    pinned = (apin && apin[0]) || (fpin && fpin[0]) || (bpin && bpin[0]);
    if (apin && apin[0]) arm = atoi(apin);
    if (fpin && fpin[0]) nf = atoi(fpin);
    if (bpin && bpin[0]) wl = atoi(bpin);
    /* VFFT_ILNDR_NF=3 names the threaded form by stages. The serial walk has none, and runs
     * the form in place. */
    if (nf == 3)
    {
        nf3 = 1;
        nf = 1;
    }
    if (!pinned && usable_w && !cfg->recalibrate)
    {
        arm = (c2r || ip2) ? vw2_ilnd_int_lookup(&W->vw2, &key0, tk_s) : vw2_ilnd_arm_lookup(&W->vw2, &key0);
        nf = vw2_ilnd_int_lookup(&W->vw2, &key0, tk_nf);
        if (c2r && arm == 3) wl = vw2_ilnd_int_lookup(&W->vw2, &key0, tk_wl);
    }
    if (arm == 2 && !payonce_ok) arm = 0;
    /* The band structure writes its planes out of place, so it does not run in place; and a
     * backward axis 0 has no stages to make bands of. */
    if (arm == 3 && (!c2r || ip || d->ax0bwd)) arm = 0;
    if (nf == 2 && !strips_ok) nf = 0;
    /* The cut of the bands, from their width: the stage whose span is wl. A band structure
     * without a width (set by hand, or on the row) leaves the cut to the race over the cuts. */
    if (arm == 3)
    {
        int s;
        cut = 0;
        if (wl > 0)
        {
            for (s = 1; s < d->ax0.nst; s++)
                if (d->ax0.L[s] == wl) { cut = s; break; }
            if (!cut) arm = 0;
        }
        if (arm == 3) nf = 1;
    }
    /* The child of a plane: its store is filled from the plane_ tokens of the row, else from a
     * 2D row. In place, its placement follows how it is called. The child structure runs the
     * whole 2D plan on each plane, where the plane lies: the in-place plan, at the pitch of
     * the volume. The pay-once structure calls only the row pass of the child, from its
     * axis-1 plane into the rows of the volume: an out-of-place call, which the row pass of an
     * out-of-place plan runs faster, because the row pass of an in-place plan was chosen for
     * its use in place. That is why the child is built after the choice on one thread. A C2R
     * in place that runs the pay-once structure on every path (serial, and threaded at T > 1,
     * from the row or set by hand) gets the out-of-place child. A race, which has no choice
     * yet, times the child structure too, and keeps the in-place child. */
    {
        int payonce_only = 0;
        if (c2r && ip && arm == 2 && nf)
        {
            payonce_only = 1;
            //! The threading on the row of this thread count, which is read again below.
            if (nthr > 1)
            {
                const char *mpin = vfft_dev_switch("VFFT_ILNDR_MT");
                char tb[24];
                int bm = -1, bs = -1, has = 0;
                if (mpin && mpin[0])
                    has = 1, bm = atoi(mpin) == 2 ? 2 : 0, bs = arm;
                else if (usable_w && !cfg->recalibrate)
                {
                    snprintf(tb, sizeof tb, "cmtt_c2r%s", ip2 ? "_p" : "");
                    has = vw2_ilnd_int_lookup(&W->vw2, &key0, tb) > 0;
                    snprintf(tb, sizeof tb, "cmt_c2r%s", ip2 ? "_p" : "");
                    bm = vw2_ilnd_int_lookup(&W->vw2, &key0, tb);
                    snprintf(tb, sizeof tb, "cmts_c2r%s", ip2 ? "_p" : "");
                    bs = vw2_ilnd_int_lookup(&W->vw2, &key0, tb);
                }
                payonce_only = has && (bm == 0 || (bm == 2 && bs == 2));
            }
        }
        d->cbip = ip && !payonce_only;
    }
    d->childS = vfft_child_store_for(usable_w ? &W->vw2 : NULL, &pk, "plane_");
    if (!d->childS)
        return _ilndr_oom(d, cfg, "the plane child's store");
    if (usable_w && d->childS->vw2.nrec == 0)
        _ilndr_borrow_2d(W, d->childS, N2, N3, nthr, d->cbip ? (ip2 ? 2 : 1) : 0);
    {
        vfft_cfg_t cc;
        struct vfft_plan_s *c;
        memset(&cc, 0, sizeof cc);
        cc.transform = cfg->transform;
        //! In place: the 2D in-place plan; at the plan's own pitch, the child takes that pitch.
        cc.placement = d->cbip ? VFFT_INPLACE : VFFT_OUTOFPLACE;
        cc.owned_buffers = d->cbip && ip2;
        cc.rigor = cfg->rigor;
        cc.dims = 2;
        cc.n[0] = N2;
        cc.n[1] = N3;
        cc.howmany = 1;
        cc.order = VFI_ORDER_NATURAL;
        cc.layout = VFI_LAYOUT_IL;
        cc.nthreads = 1;
        cc.wisdom = (vfft_wisdom *)d->childS;
        cc.wisdom_write = 0;
        cc.recalibrate = cfg->recalibrate;
        /* The child plans on its own store. The races of its row plan are shared through the
         * shortlists of the store that this create works for, which _il2d_shortlist_store of
         * il/rank2/il2d_tier.h finds for it. */
        {
            struct vfft_wisdom_s *const prev = _il2d_sl_root;
            const vfft_cfg_t *const prevc = _il2d_sl_root_cfg;
            if (!prev && usable_w && _il2d_shortlist_on(W))
            {
                _il2d_sl_root = W;
                _il2d_sl_root_cfg = cfg;
            }
            c = (struct vfft_plan_s *)_vfft_create_cfg(&cc);
            _il2d_sl_root = prev;
            _il2d_sl_root_cfg = prevc;
        }
        /* A nested create sets the context of the Bluestein chain to its own store
         * (il/rank2/il2d_real_axis.h). It is set back for the row of this plan: the builds of
         * the threaded choice, below, need it. */
        _il2d_blu_ctx.W = W;
        _il2d_blu_ctx.cfg = cfg;
        if (!c)
        {
            _vfft_warn("vfft_create: 3D INTERLEAVED %s %dx%dx%d: no 2D real plane plan at %dx%d",
                       c2r ? "c2r" : "r2c", N1, N2, N3, N2, N3);
            vfft_ilndr_destroy(d);
            return NULL;
        }
        if (c2r) d->cb = c; else d->cf = c;
    }
    if (!arm || !nf || (arm == 3 && !cut))
    {
        //! The sizes of the buffers of the race; in place, one volume.
        const size_t RN = (size_t)N1 * (size_t)N2 * (size_t)N3, CN = 2 * (size_t)N1 * d->plane;
        const size_t nin = ip ? CN : (c2r ? CN : RN), nout = ip ? CN : (c2r ? RN : CN);
        double *in = (double *)vfft_aligned_alloc((nin + 8) * sizeof(double));
        double *out = ip ? in : (double *)vfft_aligned_alloc((nout + 8) * sizeof(double));
        //! In place: the saved input, from which the volume is laid again before every sample.
        double *seed = ip ? (double *)vfft_aligned_alloc((nin + 8) * sizeof(double)) : NULL;
        _il2d_ip_reset_t rs;
        _ilndr_arm_ctx_t ac[12];
        vfft_race_arm_t arms[12];
        double ns[12];
        int na = 0, a, best = 0, reps;
        if (!in || !out || (ip && !seed))
        {
            vfft_aligned_free(in); if (!ip) vfft_aligned_free(out); vfft_aligned_free(seed);
            return _ilndr_oom(d, cfg, "the race's scratch volumes");
        }
        {
            unsigned sd = 0x9e3779b9u ^ (unsigned)N1 ^ ((unsigned)N2 << 10) ^ ((unsigned)N3 << 20);
            size_t j;
            for (j = 0; j < nin; j++)
            {
                sd = sd * 1664525u + 1013904223u;
                in[j] = (double)(sd >> 8) / (double)(1u << 24) - 0.5;
            }
        }
        if (ip)
        {
            memcpy(seed, in, (nin + 8) * sizeof(double));
            rs.p = in; rs.seed = seed; rs.n = nin + 8;
        }
        else
            memset(out, 0, (nout + 8) * sizeof(double));
#define _ILNDR_ARM(A_, F_, C_, W_, NAME_)                                           \
        do {                                                                        \
            if (na < 12 && (!arm || arm == (A_)) && (!nf || nf == (F_)) && (!wl || (A_) != 3 || wl == (W_))) \
            {                                                                       \
                ac[na].d = d; ac[na].in = in; ac[na].out = out;                     \
                ac[na].arm = (A_); ac[na].nf = (F_); ac[na].cut = (C_); ac[na].wl = (W_); \
                snprintf(ac[na].name, sizeof ac[na].name, "%s", NAME_);             \
                arms[na].name = ac[na].name; arms[na].run = _ilndr_arm_run; arms[na].ctx = &ac[na]; \
                na++;                                                               \
            }                                                                       \
        } while (0)
        _ILNDR_ARM(1, 1, 0, 0, "child/inplace");
        if (strips_ok) _ILNDR_ARM(1, 2, 0, 0, "child/strips");
        if (payonce_ok) _ILNDR_ARM(2, 1, 0, 0, c2r ? "payonce/inplace" : "payonce/leafoop");
        if (payonce_ok && strips_ok) _ILNDR_ARM(2, 2, 0, 0, "payonce/strips");
        //! The band structure, at every cut: the stages from the cut on work within L[cut] planes.
        if (c2r && !ip && !d->ax0bwd)
        {
            int s;
            for (s = 1; s < d->ax0.nst; s++)
                if (d->ax0.L[s] >= 2 && d->ax0.L[s] < N1)
                {
                    char nm[24];
                    snprintf(nm, sizeof nm, "band/wl%d", d->ax0.L[s]);
                    _ILNDR_ARM(3, 1, s, d->ax0.L[s], nm);
                }
        }
#undef _ILNDR_ARM
        if (na == 0)
        {
            vfft_aligned_free(in); if (!ip) vfft_aligned_free(out); vfft_aligned_free(seed);
            _vfft_warn("vfft_create: 3D INTERLEAVED %s %dx%dx%d: no structure arm could be built "
                       "(child, pay-once, band); unsupported", _vfft_tname(cfg->transform), N1, N2, N3);
            vfft_ilndr_destroy(d);
            return NULL;
        }
        /* The length of the race, as for the complex plans: the repeats from about 1 ms of work,
         * 4 at least; and rounds for 48 timed executes or more of each candidate, 3 to 15. A
         * race of 3 rounds of one execute cannot tell apart candidates a few percent apart. */
        reps = (int)(1e6 / (double)(N1 * d->plane + 1));
        if (reps < 4) reps = 4;
        if (reps > 64) reps = 64;
        //! In place the values grow by N1 N2 N3 at every pass: fewer repeats keep a sample finite.
        if (ip && reps > 32) reps = 32;
        if (na > 1)
        {
            int rounds = (48 + reps - 1) / reps;
            //! Candidates on one thread pause before the race.
            vfft_race_proto_t proto = { 3, reps, VFFT_RACE_MIN, 1, 0, NULL, NULL, 1 };
            //! In place: the one volume is laid again before every sample.
            if (ip)
            {
                proto.reset = _il2d_ip_reset;
                proto.reset_ctx = &rs;
            }
            if (rounds < 3) rounds = 3;
            if (rounds > 15) rounds = 15;
            proto.rounds = rounds;
            _vfft_create_race_count++;
            vfft_race_run(&proto, arms, na, ns);
            for (a = 1; a < na; a++)
                if (ns[a] < ns[best])
                    best = a;
            raced = 1;
            if (log)
            {
                fprintf(stderr, "[ilndr] %dx%dx%d %s race:", N1, N2, N3, c2r ? "c2r" : "r2c");
                for (a = 0; a < na; a++)
                    fprintf(stderr, " %s=%.0f", ac[a].name, ns[a]);
                fprintf(stderr, " -> %s\n", ac[best].name);
            }
        }
        arm = ac[best].arm;
        nf = ac[best].nf;
        cut = ac[best].cut;
        wl = ac[best].wl;
        vfft_aligned_free(in);
        if (!ip) vfft_aligned_free(out);
        vfft_aligned_free(seed);
    }
    d->arm = arm;
    d->nf = nf;
    d->cut = cut;
    d->wl = wl;
    //! What the loser needed is freed; on several threads the threaded race still needs it all.
    if (nthr <= 1)
    {
        if (arm != 2)
        {
            if (!c2r) { vfft_aligned_free(d->V); d->V = NULL; }
            if (d->ax1_on) { _il2d_col_free(&d->ax1); d->ax1_on = 0; }
            free(d->nat1); d->nat1 = NULL;
            free(d->neg1); d->neg1 = NULL;
        }
        if (nf == 1)
        {
            vfft_aligned_free(d->sscr); d->sscr = NULL;
        }
        if ((nf == 2 || arm == 2) && d->ax0n_on)
        {
            _il2d_col_free(&d->ax0n); d->ax0n_on = 0;
        }
    }
    //! What was raced is recorded; a choice set by hand never is.
    if (usable_w && raced && !pinned)
    {
        int banked = 0;
        if (vw2_ilcol_row_ensure(&W->vw2, &key0, d->ax0.R, d->ax0.nst)) banked = 1;
        if ((c2r || ip2) ? vw2_ilnd_int_bank(&W->vw2, &key0, tk_s, arm) : vw2_ilnd_arm_bank(&W->vw2, &key0, arm)) banked = 1;
        if (vw2_ilnd_int_bank(&W->vw2, &key0, tk_nf, nf)) banked = 1;
        if (nf == 2 && !wpin && vw2_ilnd_int_bank(&W->vw2, &key0, tk_nsw, d->nsw)) banked = 1;
        if (arm == 3 && vw2_ilnd_int_bank(&W->vw2, &key0, tk_wl, wl)) banked = 1;
        if (vw2_ilcol_forms_rebank(&W->vw2, &key0, forms0)) banked = 1;
        if (banked)
            _vw2_persist(W, cfg);
    }
    /* The threading, at the thread count of the plan: set by hand, else the tokens of the row of
     * this thread count (cmt, cmts, cmtf, cmtw, cmtp), else the race: serial (small volumes),
     * and by planes over the structures, the forms and the teams. The strips need the clones
     * and the scratches of the workers. A structure whose clones fail is out. When no
     * candidate runs threaded the plan is serial, and that is recorded too. */
    d->mt = 0; d->mts = arm; d->mtf = nf; d->mtcut = cut; d->mtwl = wl; d->ptw = 0;
    if (nthr > 1)
    {
        const char *mpin = vfft_dev_switch("VFFT_ILNDR_MT"), *ppin = vfft_dev_switch("VFFT_ILNDR_PT");
        //! The names of the tokens; a plan at its own pitch has the set with _p.
        char tkb_cmt[20], tkb_cmts[20], tkb_cmtf[20], tkb_cmtw[20], tkb_cmtp[20], tkb_cmtt[20];
        const char *tk_cmt = tkb_cmt, *tk_cmts = tkb_cmts, *tk_cmtf = tkb_cmtf, *tk_cmtw = tkb_cmtw, *tk_cmtp = tkb_cmtp;
        const char *tk_cmtt = tkb_cmtt; //! this direction's mark: the row is shared
        snprintf(tkb_cmt, sizeof tkb_cmt, "%s%s", c2r ? "cmt_c2r" : "cmt", ip2 ? "_p" : "");
        snprintf(tkb_cmts, sizeof tkb_cmts, "%s%s", c2r ? "cmts_c2r" : "cmts", ip2 ? "_p" : "");
        snprintf(tkb_cmtf, sizeof tkb_cmtf, "%s%s", c2r ? "cmtf_c2r" : "cmtf", ip2 ? "_p" : "");
        snprintf(tkb_cmtw, sizeof tkb_cmtw, "cmtw_c2r%s", ip2 ? "_p" : "");
        snprintf(tkb_cmtp, sizeof tkb_cmtp, "%s%s", c2r ? "cmtp_c2r" : "cmtp", ip2 ? "_p" : "");
        snprintf(tkb_cmtt, sizeof tkb_cmtt, "%s%s", c2r ? "cmtt_c2r" : "cmtt", ip2 ? "_p" : "");
        const int mpinned = (mpin && mpin[0]) || (ppin && ppin[0]);
        int mt_v = -1, mts_v = arm, mtf_v = nf3 ? 3 : nf, mtcut_v = cut, mtwl_v = wl, ptw_v = 0, mraced = 0;
        /* The strips thread wherever the serial strips can run. The forms in place thread, but
         * for the natural pass. The pay-once structure needs its axis 1, and a band needs a cut.
         * The form by stages (nf = 3, R2C) is for the pay-once structure, on a plain chain of
         * kernels of two stages or more and without a Rader stage; with one stage it would
         * be the form in place. */
        const int strips_mt = strips_ok && d->sscr != NULL;
        const int stages_mt = !c2r && payonce_ok && d->ax0.nst >= 2 && !d->ax0.rd0;
        if (mpin && mpin[0])
        {
            mt_v = atoi(mpin) == 2 ? 2 : 0;
            if (ppin && ppin[0]) ptw_v = atoi(ppin);
        }
        else if (usable_w && !cfg->recalibrate)
        {
            const int bm = vw2_ilnd_int_lookup(&W->vw2, &key0, tk_cmt);
            if (bm == 0 || bm == 2)
            {
                const int bs = vw2_ilnd_int_lookup(&W->vw2, &key0, tk_cmts), bf = vw2_ilnd_int_lookup(&W->vw2, &key0, tk_cmtf);
                const int row_has = vw2_ilnd_int_lookup(&W->vw2, &key0, tk_cmtt) > 0;
                if (row_has)
                {
                    mt_v = bm;
                    //! No band structure on a backward axis 0; the form 3 is R2C by stages.
                    if (bs == 1 || bs == 2 || (c2r && bs == 3 && !d->ax0bwd)) mts_v = bs;
                    if (bf == 1 || bf == 2 || (bf == 3 && !c2r)) mtf_v = bf;
                    if (mts_v == 3)
                    {
                        int s2;
                        mtwl_v = vw2_ilnd_int_lookup(&W->vw2, &key0, tk_cmtw);
                        mtcut_v = 0;
                        for (s2 = 1; s2 < d->ax0.nst; s2++)
                            if (d->ax0.L[s2] == mtwl_v) { mtcut_v = s2; break; }
                        if (!mtcut_v) mt_v = 0;
                    }
                    ptw_v = vw2_ilnd_int_lookup(&W->vw2, &key0, tk_cmtp);
                }
            }
        }
        //! The threading of the row, or set by hand: with its clones, or else serial.
        if (mt_v == 2)
        {
            const int can = (mts_v == 2 && !payonce_ok) || (mtf_v == 2 && !strips_mt) ||
                            (mtf_v == 3 && !(stages_mt && mts_v == 2)) ||
                            (mts_v == 1 && mtf_v == 1 && !c2r && d->ax0n_on) ? 0 : 1;
            if (!can || !_ilndr_build_clones(d, cfg, nthr))
            {
                if (!mpinned)
                    _vfft_warn("ilndr: the banked threaded structure cannot be served at %dx%dx%d -- serial", N1, N2, N3);
                mt_v = 0;
            }
        }
        else if (mt_v < 0)
        {
            //! The race. In place, its buffers are one volume.
            const size_t RN = (size_t)N1 * (size_t)N2 * (size_t)N3, CN = 2 * (size_t)N1 * d->plane;
            const size_t nin = ip ? CN : (c2r ? CN : RN), nout = ip ? CN : (c2r ? RN : CN);
            double *in = (double *)vfft_aligned_alloc((nin + 8) * sizeof(double));
            double *out = ip ? in : (double *)vfft_aligned_alloc((nout + 8) * sizeof(double));
            //! In place: the saved input, from which the volume is laid again before every sample.
            double *mseed = ip ? (double *)vfft_aligned_alloc((nin + 8) * sizeof(double)) : NULL;
            _il2d_ip_reset_t mrs;
            _ilndr_mt_ctx_t cx[24];
            vfft_race_arm_t arms[24];
            double ns[24];
            int na = 0, a, best = -1, reps, rounds;
            const int hw = _ilnd_half_team(d->N[0], nthr);
            const size_t cb = (c2r ? CN : RN) * sizeof(double);
            const int serial_ok = vfft_policy_ilnd_mt_serial_arm(cb > (size_t)0x7fffffff ? 0x7fffffffL : (long)cb);
            const int have_clones = _ilndr_build_clones(d, cfg, nthr) > 0;
            if (in && out && have_clones && (!ip || mseed))
            {
                size_t j;
                double t0;
                unsigned sd = 0x9e3779b9u ^ (unsigned)N1 ^ ((unsigned)N2 << 10) ^ ((unsigned)N3 << 20);
                for (j = 0; j < nin; j++) { sd = sd * 1664525u + 1013904223u; in[j] = (double)(sd >> 8) / (double)(1u << 24) - 0.5; }
                if (ip)
                {
                    memcpy(mseed, in, (nin + 8) * sizeof(double));
                    mrs.p = in; mrs.seed = mseed; mrs.n = nin + 8;
                }
                else
                    memset(out, 0, (nout + 8) * sizeof(double));
                /* The repeats, from one serial timing: about 20 ms of serial work in a sample. The
                 * share of the cache of a worker settles over the first executes, and a sample of
                 * one execute would time that transient. Then 48 timed executes or more of each
                 * candidate, over 3 to 15 rounds, as for the complex plans. */
                d->arm = arm; d->nf = nf; d->cut = cut; d->wl = wl;
                if (c2r) _ilndr_execute_c2r(d, in, out); else _ilndr_execute_r2c(d, in, out);
                t0 = vfft_now_ns();
                if (c2r) _ilndr_execute_c2r(d, in, out); else _ilndr_execute_r2c(d, in, out);
                t0 = vfft_now_ns() - t0;
                //! The timing runs changed the volume: it is laid again.
                if (ip)
                    memcpy(in, mseed, (nin + 8) * sizeof(double));
                reps = (int)(20e6 / (t0 > 1.0 ? t0 : 1.0));
                if (reps < 4) reps = 4;
                if (reps > 256) reps = 256;
                //! In place the values grow at every pass: fewer repeats keep a sample finite.
                if (ip && reps > 32) reps = 32;
                rounds = (48 + reps - 1) / reps;
                if (rounds < 3) rounds = 3;
                if (rounds > 15) rounds = 15;
#define _ILNDR_MTARM(MT_, A_, F_, C_, W_, P_, NAME_)                                    \
                do { if (na < 24) {                                                     \
                    cx[na].d = d; cx[na].in = in; cx[na].out = out; cx[na].mt = (MT_); cx[na].arm = (A_); \
                    cx[na].nf = (F_); cx[na].cut = (C_); cx[na].wl = (W_); cx[na].ptw = (P_); cx[na].ok = 1; \
                    snprintf(cx[na].name, sizeof cx[na].name, "%s%s", NAME_, (P_) ? "/half" : "");     \
                    arms[na].name = cx[na].name; arms[na].run = _ilndr_mt_arm_run; arms[na].ctx = &cx[na]; na++; \
                } } while (0)
                if (serial_ok)
                    _ILNDR_MTARM(0, arm, nf, cut, wl, 0, "serial");
                {
                    int st, tm;
                    for (tm = 0; tm < 2; tm++)
                    {
                        const int pt = tm ? hw : 0;
                        if (tm && !hw) break;
                        for (st = 1; st <= 2; st++)
                        {
                            if (st == 2 && !payonce_ok) continue;
                            if (strips_mt) _ILNDR_MTARM(2, st, 2, 0, 0, pt, st == 1 ? "plane/child/strips" : "plane/payonce/strips");
                            if (!(st == 1 && !c2r && d->ax0n_on))
                                _ILNDR_MTARM(2, st, 1, 0, 0, pt, st == 1 ? "plane/child" : "plane/payonce");
                            if (st == 2 && stages_mt) _ILNDR_MTARM(2, 2, 3, 0, 0, pt, "plane/payonce/stages");
                        }
                        //! A Bluestein or a turned prime axis 0 has no stages to make bands of.
                        if (c2r && !ip && !d->ax0bwd)
                        {
                            int s2;
                            for (s2 = 1; s2 < d->ax0.nst; s2++)
                                if (d->ax0.L[s2] >= 2 && d->ax0.L[s2] < N1 && N1 / d->ax0.L[s2] >= 2)
                                {
                                    char nm[32];
                                    snprintf(nm, sizeof nm, "plane/band%d", d->ax0.L[s2]);
                                    _ILNDR_MTARM(2, 3, 1, s2, d->ax0.L[s2], pt, nm);
                                }
                        }
                    }
                }
#undef _ILNDR_MTARM
                if (na > 0)
                {
                    //! Threaded candidates: two untimed passes first, and no pause.
                    vfft_race_proto_t proto = { rounds, reps, VFFT_RACE_MIN, 1, 2, NULL, NULL, 0 };
                    //! In place: the one volume is laid again before every sample.
                    if (ip)
                    {
                        proto.reset = _il2d_ip_reset;
                        proto.reset_ctx = &mrs;
                    }
                    _vfft_create_race_count++;
                    vfft_race_run(&proto, arms, na, ns);
                    for (a = 0; a < na; a++)
                        if (cx[a].ok && (best < 0 || ns[a] < ns[best]))
                            best = a;
                    mraced = 1;
                    if (log)
                    {
                        fprintf(stderr, "[ilndr] %dx%dx%d %s MT race T=%d reps=%d rounds=%d:", N1, N2, N3, c2r ? "c2r" : "r2c", nthr, reps, rounds);
                        for (a = 0; a < na; a++)
                            fprintf(stderr, " %s=%.0f%s", cx[a].name, ns[a], cx[a].ok ? "" : "(no engage)");
                        fprintf(stderr, " -> %s\n", best >= 0 ? cx[best].name : "serial");
                    }
                }
                if (best >= 0)
                {
                    mt_v = cx[best].mt; mts_v = cx[best].arm; mtf_v = cx[best].nf; mtcut_v = cx[best].cut; mtwl_v = cx[best].wl;
                    ptw_v = cx[best].mt == 2 ? cx[best].ptw : 0;
                }
                else
                    mt_v = 0;
            }
            else
                mt_v = 0;
            vfft_aligned_free(in);
            if (!ip) vfft_aligned_free(out);
            vfft_aligned_free(mseed);
            //! The choice of one thread is set again.
            d->arm = arm; d->nf = nf; d->cut = cut; d->wl = wl;
            //! After a failed allocation a structure or its clones may be missing: not stored.
            if (usable_w && mraced && !vfft_alloc_failed())
            {
                int banked = 0;
                if (vw2_ilcol_row_ensure(&W->vw2, &key0, d->ax0.R, d->ax0.nst)) banked = 1;
                if (vw2_ilnd_int_bank(&W->vw2, &key0, tk_cmt, mt_v)) banked = 1;
                if (vw2_ilnd_int_bank(&W->vw2, &key0, tk_cmtt, nthr)) banked = 1;
                if (vw2_ilnd_int_bank(&W->vw2, &key0, tk_cmts, mts_v)) banked = 1;
                if (vw2_ilnd_int_bank(&W->vw2, &key0, tk_cmtf, mtf_v)) banked = 1;
                if (mts_v == 3 && vw2_ilnd_int_bank(&W->vw2, &key0, tk_cmtw, mtwl_v)) banked = 1;
                if (hw > 0 && vw2_ilnd_int_bank(&W->vw2, &key0, tk_cmtp, ptw_v > 0 ? ptw_v : (N1 < nthr ? N1 : nthr))) banked = 1;
                if (banked)
                    _vw2_persist(W, cfg);
            }
        }
        d->mt = mt_v == 2 ? 2 : 0;
        d->mts = mts_v; d->mtf = mtf_v; d->mtcut = mtcut_v; d->mtwl = mtwl_v;
        d->ptw = (d->mt == 2 && ptw_v >= 2 && ptw_v < (N1 < nthr ? N1 : nthr)) ? ptw_v : 0;
        if (d->mt != 2)
            _ilndr_free_clones(d);
        else if (d->mts != 2 && arm != 2)
        {
            //! Neither the threaded plan nor the serial one uses the pay-once structure: freed.
            if (!c2r) { vfft_aligned_free(d->V); d->V = NULL; }
            if (d->ax1_on) { _il2d_col_free(&d->ax1); d->ax1_on = 0; }
            free(d->nat1); d->nat1 = NULL;
            free(d->neg1); d->neg1 = NULL;
        }
        if (log)
            fprintf(stderr, "[ilndr] %dx%dx%d %s T=%d: %s%s%s\n", N1, N2, N3, c2r ? "c2r" : "r2c", nthr,
                    d->mt == 2 ? "plane arm" : "serial",
                    d->mt == 2 ? (d->mts == 3 ? "/band" : d->mts == 2 ? "/payonce" : "/child") : "",
                    d->mt == 2 ? (d->mtf == 3 ? "/stages" : d->mtf == 2 ? "/strips" : "") : "");
    }
    /* The profile is read after both races. It prints a line at every execute, from inside the
     * walks: a race on a plan with the profile on would time the print in every sample, and
     * rank the candidates by its noise. It is read once here, and never on the execute path. */
    d->prof = getenv("VFFT_ILNDR_PROF") != NULL;
    //! The plan struct.
    h = (struct vfft_plan_s *)vfft_plain_calloc(1, sizeof *h);
    if (!h)
        return _ilndr_oom(d, cfg, "the plan handle");
    h->transform = cfg->transform;
    h->placement = cfg->placement;
    h->layout = (int)cfg->layout;
    h->N = N1;
    h->N2 = N2;
    h->N3 = N3;
    h->K = 1;
    h->nthreads = nthr;
    h->ilndr = d;
    /* The rows of the child go on the row of this plan (raced here, or not on the row yet), and
     * so do those of the 1D plan of a turned prime pass on axis 0: the clones repeat them, and
     * without them each clone would plan for itself. */
    if (usable_w)
    {
        int ch = vfft_child_row_update(&W->vw2, &pk, "plane_", d->childS);
        ch |= vfft_child_row_update(&W->vw2, &pk, "tpc_", d->ax0.tpcS);
        if (ch)
            _vw2_persist(W, cfg);
    }
    if (log)
        fprintf(stderr, "[ilndr] %dx%dx%d %s: %s %s%s (axis 0 chain %d.. %s, plane rows %s)\n", N1, N2, N3, c2r ? "c2r" : "r2c",
                arm == 3 ? "band" : arm == 2 ? "pay-once" : "child", nf == 2 ? "strips" : "in place",
                d->destroy ? ", the input destroyed" : "",
                d->ax0.nst ? d->ax0.R[0] : 0, d->ax0.blu ? "Bluestein" : "",
                (c2r ? d->cb : d->cf)->il2d_rx_on ? "engine" : "route");
    return (vfft_plan)h;
}

#endif // VFFT_IL_RANK3_FFTND_REAL_IL_H
