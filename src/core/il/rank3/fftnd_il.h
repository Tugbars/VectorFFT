/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/*!
 * @file fftnd_il.h
 * @brief Interleaved complex transforms of rank 3 to 7.
 *
 * The interleaved layout has no axis of lanes, so the plan is made of the two parts of the
 * 2D plan: the column pass (the descriptor of il/rank2/il2d_col.h, built and run by
 * il/rank2/il2d_tier.h; its stage kernels take a stride between legs and a count of
 * contiguous values), and the 1D row pass. Row-major, with the last axis contiguous, a
 * volume of rank 3 is:
 * @verbatim
 *   axis 0   a column pass that sees the volume as a plane of N1 rows of N2 N3 complex
 *            values: the 2D column pass at the pitch N2 N3, with its kernels, chains and
 *            tables unchanged
 *   axis 1   a column pass over each of the N1 planes, of N2 rows of N3
 *   axis 2   the row pass over the N1 N2 rows
 * @endverbatim
 * Every pass commutes with every other. In the default and the scrambled order, each column
 * axis is in the scrambled order of its chain and the rows are natural; in natural order,
 * every axis is.
 *
 * The structure: how the planes run. It is raced, never fixed.
 * @verbatim
 *   1  child   axis 0, and then a 2D complex plan for each plane: axis 1 and the rows, with
 *              every choice of a 2D plan (chain, forms, bands, rows), raced as a 2D
 *              transform of its own, on a private store
 *   2  flat    axis 0, and then for each plane a column pass of axis 1 that belongs to
 *              this plan (its chain raced for this plan, by the same builder), and the
 *              row pass over the rows of the plane
 * @endverbatim
 *
 * Bands on axis 0 (wl, as in the 2D plan). A row of the plane that axis 0 sees is a plane of
 * the volume, so a band of wl rows is a band of wl planes. Forward: the stages before the
 * cut over the whole volume; then, band by band, the later stages, followed at once by the
 * structure on the planes of the band, while they are in the L2. Backward: for each band the
 * later stages and its planes, and at the end the stages before the cut. The kernels, the
 * tables and their count are those of the pass without bands. Only the order of the loops
 * and the base pointers differ, so the output has the same bits.
 *
 * The race on one thread. Both structures, at every band width that can be used, are
 * candidates of one race at create, on scratch volumes. The winner is recorded as s=, wl=
 * and tf= on the row of the plan, beside the tokens of the chain of axis 0 (chain=, blu=,
 * forms=) and those of axis 1 of the flat structure (chain1= and so on). The rows of a
 * child travel on the same row, as plane_ and rp_ tokens. VFFT_ILND_ARM=1|2 and
 * VFFT_ILND_WL=w set the structure and the width by hand; a choice set by hand is never
 * recorded.
 *
 * Natural order has a row of its own (ord=nat), and two forms, which are raced (nf=).
 * @verbatim
 *   1  cycles  axis 0 stays the scrambled pass. After it, position q holds the plane whose
 *              natural index is natp[q]: the digit reversal of the chain. The structure
 *              reads and writes every plane anyway, so it runs out of place and writes
 *              each finished plane at its natural position, along the cycles of the
 *              permutation, with one plane of buffer: the first plane of a cycle is saved,
 *              each freed position is filled with the plane that belongs there, and the
 *              saved plane closes the cycle. Fixed points run in place. Inside a plane,
 *              axes 1 and 2 are natural: by the natural 2D child, or by the natural pass
 *              of axis 1 and the natural row plan. Backward: the planes first, with the
 *              inverse permutation (out of place, each plane straight to its place; in
 *              place, the inverse walk), and then the scrambled axis 0. There is no
 *              scratch volume and no extra pass; the cost is writes to cold destinations
 *              and one copy of a plane for each cycle
 *   2  strips  axis 0 in strips of nsw columns, each through a dense scratch that stays in
 *              the cache: the output of axis 0 is natural, in place, and no plane is
 *              moved. The planes then run in place. It needs a chain that permutes
 * @endverbatim
 *
 * Planes first (VFFT_POLICY_ILND_PLANES_FIRST in il/planning/policy_il.h: the float library, in
 * natural order). The forward transform then takes the order of the backward one: every plane
 * goes from the source to its scrambled position, and axis 0 runs its stages in reverse, in
 * place, with the forward kernels that take the twiddle before the butterfly (ax0u). Out of
 * place, axis 0 then touches one volume and not two. In the strip form the planes run first too,
 * and stay at their positions. Out of place, a band is wl planes at their scrambled positions
 * and the later stages of axis 0 on them; the first stages follow over the whole volume.
 * An axis 0 with a kernel for the whole of N1 races that chain of one stage against the chain of
 * several (alt); the winner alone stays on the plan. Where the caches do not hold the volume, the
 * strips may store their finished rows past the cache (nsp).
 *
 * The walk of planes (VFFT_POLICY_IL2D_SROW: the float library, in natural order). Seen from axis 0
 * the volume is a plane whose rows are whole planes, and il/rank2/il2d_srow.h can run it as one
 * (as2d). Every plane goes to its scrambled place, and a block of a stage of axis 0 is finished, its
 * planes and all its stages, before the next block starts. On several threads each worker finishes
 * blocks of its own, and the few stages that join the blocks follow after one wait: the workers
 * exchange their data once, in long runs. By planes (below), the whole of axis 0 runs over data that
 * lies in the caches of the other cores. The walk is raced last, at the thread count of the plan,
 * with the structure of the plan, against the form that the other races chose; the row holds the
 * result (srow=). VFFT_ILND_SROW sets it by hand, and any other variable that sets a form of this
 * file leaves it out.
 *
 * Threading. Two partitions. Both only limit the loops of the serial walk to ranges, so the
 * threaded output has the bits of the serial one; but not where the blocks of rank 4 to 7 run as
 * a contiguous batch, whose plan is planned for itself.
 * @verbatim
 *   1  bands   (wl > 0) the stages before the cut over the whole volume, split by digits
 *              (whole planes for each digit, one run of the pool for each stage); then
 *              the workers take separate bands: the later stages, with the structure
 *              folded in. Nothing is exchanged: the planes that a worker finishes are
 *              those that it just made
 *   2  planes  the workers take separate strips of columns of the plane that axis 0 sees,
 *              and run the whole chain of axis 0 (a column pass never mixes columns, so
 *              no barrier is needed); then separate ranges of planes for the structure.
 *              It is the only partition for an axis 0 without bands, or by Bluestein
 * @endverbatim
 * In the cycle form the structure is not folded into the bands, because it runs in the order
 * of the cycles: both partitions end with a phase in which each worker has cycles of its own
 * (bound the longest first) and a plane of buffer of its own. Where the planes run first
 * (backward, and in float forward too) that phase is the first one, and out of place it has no
 * cycles: each plane goes from src straight to its place.
 *
 * The threaded race, at the thread count of the plan, races the structure with the
 * partition: by planes over each structure that can be built, and serial, with the structure
 * of one thread, on a small volume only (vfft_policy_ilnd_mt_serial_arm in
 * il/planning/policy_il.h). The partition by bands is not raced, because by planes nearly
 * always wins; it runs when the row holds cmt=1, or when VFFT_ILND_MT=1 sets it. Natural
 * order threads in the strip form wherever axis 0 permutes, and in the cycle form only where
 * it does not; in float, where the planes run first, the race has both forms wherever axis 0
 * permutes. The structure that wins on one thread is often not the one that wins
 * threaded, so both are always raced. The result is on the row of the plan at its thread
 * count (nthreads=): cmt= (0 serial, 1 bands, 2 planes), cmts= (the structure of the
 * threaded plan) and cmtf= (its form of natural order). The row of one thread keeps its own
 * s=; the row of a threaded plan is complete by itself.
 *
 * The plane team (cmtp=). The plane phase of the partition by planes runs on the full team,
 * min(N1, T) workers; or on half of them, where a worker of the full team would hold one
 * plane only, so that each worker takes two planes or more. Why: the structure of every
 * worker has a scratch of the size of a plane (that of the child, or that of the natural
 * pass of axis 1). With one plane for a worker in each execute, that scratch is cold every
 * time; with two, it is warm from the second plane on. Both teams are candidates of the
 * threaded race, and the choice is recorded beside cmt=2.
 *
 * Every sample of the threaded race runs several executes, after untimed passes. The share
 * of the cache of a worker settles over the first milliseconds of executes, and samples of
 * one execute that alternate between candidates would time that transient, and never the
 * steady state.
 *
 * The clones. The structure changes state of the plan during an execute: the scratch of a 2D
 * child, that of the row plan, the scratch of a Bluestein or of a natural pass on axis 1. So
 * worker t > 0 runs a clone: a clone of the child that is equivalent to it
 * (_ilnd_child_equiv), or a clone of the row plan (_tc_clone_equiv) with a scratch of axis 1
 * of its own. Any failure frees the whole set of that structure, and without clones the
 * plan does not thread: a set is never half built. The thread count of the plan is taken at
 * create, and thread_pool_workers_for (common/support/threads.h) bounds it at every execute.
 *
 * Set by hand, and then never recorded: VFFT_ILND_MT=0|1|2, the partition; with 2,
 * VFFT_ILND_PT=w, the plane team; VFFT_ILND_NF and VFFT_ILND_SW, the form of natural order
 * and its strip width. vfft_ilnd_mt_passes() (vfft.c) counts the executes that ran threaded:
 * a timing of a threaded plan means nothing without it. VFFT_ILND_PROF=1 prints the time of
 * each phase.
 *
 * Rank 4 to 7 is the same plan one rank higher, as often as needed. Read "plane" as the block
 * of N2 x ... x Nd complex values behind one index of axis 0 (d->plane counts them). Axis 0
 * is the same column pass, with that block as its lanes, and the structure is the child
 * alone: a plan of this file one rank lower, on one thread, on its private store (plane_),
 * down to the plan of rank 3 with its two structures. The bands, natural order (the cycles
 * with one block of buffer, or the strips), the partitions, the plane team and every race
 * are the code of rank 3, which never reads the rank. Above rank 3 the order is natural
 * only. On several threads the blocks can also run as a contiguous batch
 * (_ilnd_build_batch).
 *
 * What runs here: C2C, rank 3 to 7, one transform for a plan, in either placement (every pass
 * accepts src == dst); every order at rank 3, and natural order above it. In double one row
 * serves both placements, in float each has its own (VFFT_POLICY_IL_ND_IP_ROWS).
 *
 * vfft.c includes it after il/rank2/il2d_tier.h (the builder and the passes of a column, and
 * _tc_clone_equiv), after il/rank1/k1_commit.h and the readers of the wisdom rows, and
 * before il/rank3/fftnd_real_il.h and il/il_create.h.
 */
#ifndef VFFT_TRANSFORMS_FFTND_FFTND_IL_H
#define VFFT_TRANSFORMS_FFTND_FFTND_IL_H

extern long _vfft_ilnd_mt_count; //!< counts the executes that ran threaded; defined in vfft.c

/*! Tells whether a clone of a 2D complex child is equivalent to the child: every choice that
 *  decides the bits of the output is the same. Those are the column chain and its kernels,
 *  the bands, the race between the chain of N and the Bluestein, natural order and its form,
 *  and the row plan (_tc_clone_equiv in il/rank2/il2d_tier.h, which holds for any 1D complex
 *  plan). It is the check that a 2D plan makes on the clones of its row plan. The
 *  fingerprint of a plan exists only in builds with VFFT_FINGERPRINT, so it is not used.
 *  With VFFT_IL2D_LOG set, the first difference is printed. */
static int _ilnd_child_equiv(const struct vfft_plan_s *a, const struct vfft_plan_s *b)
{
    const vfft_ilcol_t *x = &a->il2d_col, *y = &b->il2d_col;
    int s;
    const char *why = NULL;
    if (!a->il2d_row || !b->il2d_row)
        why = "no row plan";
    else if (a->N != b->N || a->N2 != b->N2)
        why = "shape";
    else if (x->nst != y->nst) why = "chain length";
    else if (x->wl != y->wl || x->cut != y->cut || x->tfuse != y->tfuse) why = "banded walk";
    else if (x->staged != y->staged) why = "staged leaf";
    else if (x->nat != y->nat) why = "natural class";
    else if (x->natarm != y->natarm) why = "natural arm";
    else if (x->blu != y->blu) why = "N-arm";
    else if (x->colmt != y->colmt) why = "column MT";
    else if (!_il2d_srow_same(a->il2d_srow, b->il2d_srow)) why = "rows-first walk";
    else
    {
        for (s = 0; s < x->nst && !why; s++)
            if (x->R[s] != y->R[s] || x->L[s] != y->L[s]) why = "chain";
            else if (x->f[s] != y->f[s] || x->b[s] != y->b[s]) why = "kernel forms";
        if (!why && !_tc_clone_equiv(a->il2d_row, b->il2d_row))
            why = "row plan";
    }
    if (why && getenv("VFFT_IL2D_LOG"))
        fprintf(stderr, "[ilnd] child clone %dx%d not equivalent: %s (primary chain %d.. wl=%d staged=%d natarm=%d; clone chain %d.. wl=%d staged=%d natarm=%d)\n",
                a->N, a->N2, why, x->nst ? x->R[0] : 0, x->wl, x->staged, x->natarm, y->nst ? y->R[0] : 0, y->wl, y->staged, y->natarm);
    return why == NULL;
}

//! The state of a complex plan of rank 3 to 7; the plan struct holds it as ilnd.
typedef struct vfft_ilnd_s {
    int rank;                    //!< 3 to 7
    int N[7];
    size_t plane;                //!< complex values behind one index of axis 0: N[1] .. N[rank-1]
    int arm;                     //!< the structure that runs: 1 a child plan for each plane, 2 flat
    vfft_ilcol_t ax0;            //!< axis 0: N[0] rows over `plane` values; wl and cut: its bands
    /*! Axis 0 forward over planes that stand in scrambled order, for a volume that runs its planes
     *  first (VFFT_POLICY_ILND_PLANES_FIRST): the reversed walk of the backward pass, with the
     *  forward kernels that take the twiddle before the butterfly in b, and the forward tables in
     *  tb. ax0 owns the tables. upf: 1 when the pass exists. */
    vfft_ilcol_t ax0u;
    int upf;
    /*! The other axis 0 while the create races two of them: a chain of several stages, and the
     *  chain of one stage. alt_on: the one that the plan holds, 0 the first; alt holds the other.
     *  NULL when the plan is built. */
    struct _ilnd_ax0_s *alt;
    int alt_on;
    struct vfft_plan_s *child;   //!< structure 1: the plan one rank lower; natural: out of place
    vfft_ilcol_t ax1;            //!< structure 2: N[1] rows over N[2] values, for each plane
    struct vfft_plan_s *row;     //!< structure 2: the 1D row plan, in place, in natural order
    /*! Structure 2: the row kernel of N[2], forward and backward, which runs the rows of a plane in
     *  one call; NULL where the row plan runs them. */
    vfft_oop11_fn rowk[2];
    /*! The private stores of the children. Their rows travel on the row of this plan, as
     *  plane_ and rp_ tokens (il/wisdom/wisdom2_child.h). */
    struct vfft_wisdom_s *childS, *rowS;
    char forms0[64], forms1[64];
    /* Threading: the choice of the plan, and the clones of the workers. Worker t > 0 uses
     * clone t - 1 of each set. */
    int mt;                      //!< 0 serial, 1 by bands, 2 by planes
    int mt_t;                    //!< the thread count of the plan, as the create took it
    int wn1, wn2;                //!< clones of each structure: T - 1, or 0 when it cannot thread
    struct vfft_plan_s **childw; //!< the clones of structure 1
    /*! Rank 4 to 7, threaded: the block phase as one plan. It is the contiguous batch of the
     *  N[0] blocks (the wrapper of il/rank2/plane_queue.h over the child plan), at the thread
     *  count of the plan, on the store of the child. It is kept where its way is the loop:
     *  all the threads on each block in turn. NULL means the plane team: below rank 4, on
     *  one thread, where the plan runs serial, or where the way of the batch is the queue. */
    struct vfft_plan_s *bq;
    struct vfft_plan_s **roww;   //!< the row clones of structure 2
    vfft_ilcol_t *ax1w;          //!< axis 1 for structure 2: shared tables, a scratch of its own
    /*! 1 when the plan runs in place. The races run in the placement of the plan, never in
     *  the other placement: the two can choose differently. */
    int ip;
    //! Natural order (nat = 1): the permutation of axis 0, and the walks over its cycles.
    int nat;
    //! After the scrambled axis 0, position q holds plane natp[q]; natinv is the inverse.
    int *natp, *natinv;
    int ncyc;                    //!< the cycles of the permutation; a fixed point is a cycle of 1
    int *walk_f, *walk_b;        //!< cycle c: the positions walk[coff[c] .. coff[c+1]), as filled
    int *coff;                   //!< ncyc + 1 offsets, the same for both walks
    int *cycw;                   //!< threaded: the worker of each cycle (mt_t workers); or NULL
    /*! Threaded by planes: the width of the plane team; 0 is the full team, min(N[0], T). It is
     *  raced at T, and recorded as cmtp=. */
    int ptw;
    int *cycwp;                  //!< the cycles bound over the plane team (ptw > 0); NULL: none
    vfft_real *buf;                 //!< one plane: the buffer of the serial walk
    vfft_real **bufw;               //!< mt_t - 1 planes: the buffers of the workers
    int nbufw;
    /* The strip form (nf = 2): axis 0 in strips of columns that stay in the cache, with natural
     * order at its output, and no pass that moves planes. */
    int nf;                      //!< the form of natural order: 1 cycles (walks above), 2 strips
    int nsw;                     //!< the strip width, in columns: raced
    int nsp;                     //!< 1: the strips store their finished rows past the cache: raced
    vfft_real **sscr;               //!< nsscr strip scratches of N[0] * nsw values, one for a worker
    int nsscr;
    size_t sscr_n;               //!< the reals of such a scratch; the staging for nsp lies after them
    /*! The volume as a plane of N[0] rows, for the walk of il/rank2/il2d_srow.h, which this plan struct
     *  holds (il2d_srow). NULL: the plan runs one of the forms above. */
    struct vfft_plan_s *as2d;
} vfft_ilnd_t;
//! Returns the walk of planes that the plan runs, or NULL.
static inline const vfft_il2d_srow_t *_ilnd_walk(const vfft_ilnd_t *d)
{
    return VFFT_POLICY_IL2D_SROW && d->as2d ? d->as2d->il2d_srow : NULL;
}

/*! An axis 0 as the races of the create exchange it: a chain, its forms, and the tables of natural
 *  order that follow from the chain. */
typedef struct _ilnd_ax0_s {
    vfft_ilcol_t ax0, ax0u;
    int upf, ncyc;
    int *natp, *natinv, *walk_f, *walk_b, *coff, *cycw, *cycwp;
    char forms0[64];
} _ilnd_ax0_t;
//! Puts the axis 0 of that number (alt_on) into the plan, and the other one aside.
static void _ilnd_ax0_use(vfft_ilnd_t *d, int which)
{
    _ilnd_ax0_t *const a = d->alt;
    _ilnd_ax0_t t;
    if (!a || d->alt_on == which)
        return;
    t = *a;
    a->ax0 = d->ax0; a->ax0u = d->ax0u; a->upf = d->upf; a->ncyc = d->ncyc;
    a->natp = d->natp; a->natinv = d->natinv; a->walk_f = d->walk_f; a->walk_b = d->walk_b;
    a->coff = d->coff; a->cycw = d->cycw; a->cycwp = d->cycwp;
    memcpy(a->forms0, d->forms0, sizeof a->forms0);
    d->ax0 = t.ax0; d->ax0u = t.ax0u; d->upf = t.upf; d->ncyc = t.ncyc;
    d->natp = t.natp; d->natinv = t.natinv; d->walk_f = t.walk_f; d->walk_b = t.walk_b;
    d->coff = t.coff; d->cycw = t.cycw; d->cycwp = t.cycwp;
    memcpy(d->forms0, t.forms0, sizeof d->forms0);
    d->alt_on = which;
}

//! Writes a shape for the messages, as N1xN2x...xNr.
static const char *_ilnd_shape(const int *N, int rank, char *b, size_t n)
{
    size_t off = 0;
    int i;
    if (n)
        b[0] = 0;
    for (i = 0; i < rank && off < n; i++)
    {
        const int r = snprintf(b + off, n - off, "%s%d", i ? "x" : "", N[i]);
        if (r < 0)
            break;
        off += (size_t)r;
    }
    return b;
}
/*! Sets the shape of the child in its request: every extent after the first. At rank 3 that is
 *  the 2D plan of N2 x N3; above, a plan of this file one rank lower. */
static void _ilnd_child_shape(const vfft_ilnd_t *d, vfft_cfg_t *cc)
{
    int i;
    cc->dims = d->rank - 1;
    for (i = 1; i < d->rank; i++)
        cc->n[i - 1] = d->N[i];
}
/*! Tells whether two column passes give the same bits: the chain and its kernels, the bands,
 *  the last stage, and the race between the chain of N and the Bluestein. It is the check of
 *  _ilnd_child_equiv, on a pass of this file. */
static int _ilnd_col_equiv(const vfft_ilcol_t *x, const vfft_ilcol_t *y)
{
    int s;
    if (x->nst != y->nst || x->wl != y->wl || x->cut != y->cut || x->tfuse != y->tfuse || x->staged != y->staged ||
        x->nat != y->nat || x->natarm != y->natarm || x->blu != y->blu)
        return 0;
    for (s = 0; s < x->nst; s++)
        if (x->R[s] != y->R[s] || x->L[s] != y->L[s] || x->f[s] != y->f[s] || x->b[s] != y->b[s])
            return 0;
    return 1;
}
/*! Tells whether a clone of a child of rank 3 or more (a plan of this file) is equivalent to
 *  the child, level by level: the shape, the structure, the form of natural order and its
 *  strip width, the walk of planes, axis 0, and the plans of the structure. Those are the 2D child
 *  (_ilnd_child_equiv) or the child one rank lower (this check again), or axis 1 and the row
 *  plan of the flat structure. */
static int _ilnd_plan_equiv(const struct vfft_plan_s *a, const struct vfft_plan_s *b)
{
    const vfft_ilnd_t *x = a ? a->ilnd : NULL, *y = b ? b->ilnd : NULL;
    int i;
    if (!x || !y || x->rank != y->rank || x->arm != y->arm || x->nat != y->nat || x->nf != y->nf ||
        (x->nf == 2 && (x->nsw != y->nsw || x->nsp != y->nsp)))
        return 0;
    for (i = 0; i < x->rank; i++)
        if (x->N[i] != y->N[i])
            return 0;
    if (!_il2d_srow_same(_ilnd_walk(x), _ilnd_walk(y)) || !_ilnd_col_equiv(&x->ax0, &y->ax0))
        return 0;
    if (x->arm == 1)
    {
        if (!x->child || !y->child)
            return 0;
        return x->rank == 3 ? _ilnd_child_equiv(x->child, y->child) : _ilnd_plan_equiv(x->child, y->child);
    }
    return _ilnd_col_equiv(&x->ax1, &y->ax1) && x->row && y->row && _tc_clone_equiv(x->row, y->row);
}

/*! Runs the structure on one plane, from src to dst; src == dst is in place. Worker 0 runs on
 *  the plans of this plan, and worker t > 0 on its clones. The child and the row plan accept
 *  src == dst; the natural pass of axis 1 goes through its scratch. spent tells that the
 *  transform does not read src again, so a forward pass may write to it; it is 0 for a plane of
 *  the source of the caller. */
static void _ilnd_plane_t(const vfft_ilnd_t *d, int tid, vfft_dir_t dir,
                          const vfft_real *src, vfft_real *dst, int spent)
{
    const int rev = (dir == VFFT_BACKWARD);
    if (d->arm == 1)
    {
        struct vfft_plan_s *c = tid > 0 ? d->childw[tid - 1] : d->child;
        _vfft_exec6((vfft_plan)c, dir, (vfft_real *)src, NULL, dst, NULL);
    }
    else
    {
        const vfft_ilcol_t *ax1 = tid > 0 ? &d->ax1w[tid - 1] : &d->ax1;
        struct vfft_plan_s *row = tid > 0 ? d->roww[tid - 1] : d->row;
        const size_t rn = (size_t)d->N[2];
        size_t r;
        if (ax1->nat && ax1->natperm && src != dst && (rev || spent))
            /* Out of place, one plane is free: forward, the source (a position of a cycle that
             * was read already); backward, the destination (not written yet). So the natural
             * pass of axis 1 runs its stages before the last one in that plane, and not in
             * its own scratch: one pass over the plane fewer, with the same arithmetic. */
            _il2d_col_pass_nat(src, dst, ax1->N, rn, rn, ax1->nst, ax1->R, ax1->L,
                               rev ? ax1->b : ax1->f, rev ? ax1->tb : ax1->tf, rev,
                               ax1->natperm, rev ? dst : (vfft_real *)src, NULL);
        else
            _il2d_col_exec(ax1, src, dst, rev);
        if (d->rowk[rev])
        {
            d->rowk[rev](dst, NULL, dst, NULL, NULL, NULL, 1, rn, 1, rn, (size_t)d->N[1]);
            return;
        }
        if (_il2d_rows_mono(row, dir, dst, rn, dst, rn, (size_t)d->N[1]))
            return;
        for (r = 0; r < (size_t)d->N[1]; r++)
            _vfft_exec6((vfft_plan)row, dir, dst + 2 * r * rn, NULL,
                         dst + 2 * r * rn, NULL);
    }
}
//! The planes of the volume as the rows of the walk of il/rank2/il2d_srow.h, which declares it.
static void _ilnd_srow_rows(const vfft_ilnd_t *d, int tid, vfft_dir_t dir, const vfft_real *in, size_t pin,
                            vfft_real *out, size_t pout, size_t n, int spent)
{
    size_t i;
    for (i = 0; i < n; i++)
        _ilnd_plane_t(d, tid, dir, in + 2 * i * pin, out + 2 * i * pout, spent);
}
//! The same on one plane in place, on the plans of this plan.
static void _ilnd_plane(const vfft_ilnd_t *d, vfft_dir_t dir, vfft_real *pl)
{
    _ilnd_plane_t(d, 0, dir, pl, pl, 1);
}
/*! Tells whether this direction runs the planes first, and then axis 0 in place on the
 *  destination, in natural order: backward always, and forward by
 *  VFFT_POLICY_ILND_PLANES_FIRST. In the strip form every plane stays at its position. In the cycle
 *  form it goes to its scrambled place on the way, and axis 0 needs no scratch (ax0u). */
static int _ilnd_planes_first(const vfft_ilnd_t *d, int rev)
{
    return rev || d->upf || (VFFT_POLICY_ILND_PLANES_FIRST && d->nf == 2);
}
/*! Returns the pass of axis 0 of this direction, and sets *up to 1 when its stages run in reverse,
 *  over rows in scrambled order. */
static const vfft_ilcol_t *_ilnd_axis0(const vfft_ilnd_t *d, int rev, int *up)
{
    *up = rev || d->upf;
    return !rev && d->upf ? &d->ax0u : &d->ax0;
}

/*! The walk of natural order over the cycles [c_lo, c_hi) of one direction, in place on the
 *  volume, with one plane of buffer. It saves the first plane of the cycle, fills each
 *  freed position with the plane that belongs there (run out of place through the
 *  structure), and the saved plane closes the cycle. A fixed point runs in place. */
static void _ilnd_nat_cycles(const vfft_ilnd_t *d, int tid, vfft_dir_t dir, vfft_real *cube,
                             vfft_real *buf, const int *walk, int c_lo, int c_hi)
{
    const size_t P = 2 * d->plane;
    int c, i;
    for (c = c_lo; c < c_hi; c++)
    {
        const int lo = d->coff[c], hi = d->coff[c + 1], len = hi - lo;
        if (len == 1)
        {
            vfft_real *pl = cube + (size_t)walk[lo] * P;
            _ilnd_plane_t(d, tid, dir, pl, pl, 1);
            continue;
        }
        memcpy(buf, cube + (size_t)walk[lo] * P, P * sizeof(vfft_real));
        for (i = lo + 1; i < hi; i++)
            _ilnd_plane_t(d, tid, dir, cube + (size_t)walk[i] * P, cube + (size_t)walk[i - 1] * P, 1);
        _ilnd_plane_t(d, tid, dir, buf, cube + (size_t)walk[hi - 1] * P, 1);
    }
}

/*! The strip form of natural order: axis 0 over the columns [k_lo, k_hi), in strips of nsw
 *  columns, each through the strip scratch of its worker (_il2d_col_pass_nat_strip in
 *  il/rank2/il2d_cols.h). The output is in natural order, in place, and no plane is moved. */
static void _ilnd_nats_strips(const vfft_ilnd_t *d, int tid, vfft_dir_t dir,
                              const vfft_real *src, vfft_real *dst, size_t k_lo, size_t k_hi)
{
    const vfft_ilcol_t *c = &d->ax0;
    const int rev = (dir == VFFT_BACKWARD);
    const size_t rn = d->plane, sw = (size_t)d->nsw;
    vfft_real *scr = d->sscr[tid], *const stage = VFFT_POLICY_IL_PAST && d->nsp ? scr + d->sscr_n : NULL;
    size_t k;
    for (k = k_lo; k < k_hi; k += sw)
    {
        const size_t w = (k_hi - k < sw) ? k_hi - k : sw;
        _il2d_col_pass_nat_strip(src, dst, c->N, rn, k, w, c->nst, c->R, c->L,
                                 rev ? c->b : c->f, rev ? c->tb : c->tf, rev, d->natp, scr, /*ahead=*/0, stage);
    }
    if (VFFT_POLICY_IL_PAST && stage)
        _mm_sfence();
}
//! The serial execute of the strip form.
static void _ilnd_nats_execute_st(const vfft_ilnd_t *d, vfft_dir_t dir,
                                  const vfft_real *src, vfft_real *dst)
{
    const int rev = (dir == VFFT_BACKWARD);
    const size_t N0 = (size_t)d->N[0], rn = d->plane;
    size_t p;
    //! Axis 0 first: the strips write dst in natural order, and the planes finish in place.
    if (!_ilnd_planes_first(d, rev))
    {
        _ilnd_nats_strips(d, 0, dir, src, dst, 0, rn);
        for (p = 0; p < N0; p++)
            _ilnd_plane(d, dir, dst + 2 * p * rn);
        return;
    }
    /* The planes first (out of place, each plane goes from src to dst at the same position), and
     * then the strips, in place on dst. */
    for (p = 0; p < N0; p++)
        _ilnd_plane_t(d, 0, dir, src + 2 * p * rn, dst + 2 * p * rn, 0);
    _ilnd_nats_strips(d, 0, dir, dst, dst, 0, rn);
}

//! The serial execute.
static void _ilnd_execute_st(const vfft_ilnd_t *d, vfft_dir_t dir,
                             const vfft_real *src, vfft_real *dst)
{
    const int rev = (dir == VFFT_BACKWARD);
    const vfft_ilcol_t *c = &d->ax0;
    const size_t N0 = (size_t)d->N[0], rn = d->plane;
    size_t p;
    //! Natural order: the scrambled axis 0, and the structure moves the planes to their places.
    if (d->nat)
    {
        if (d->nf == 2)
        {
            _ilnd_nats_execute_st(d, dir, src, dst);
            return;
        }
        if (!_ilnd_planes_first(d, rev))
        {
            _il2d_col_exec(c, src, dst, 0);
            _ilnd_nat_cycles(d, 0, dir, dst, d->buf, d->walk_f, 0, d->ncyc);
            return;
        }
        {
            int up;
            c = _ilnd_axis0(d, rev, &up);
        }
        /* The planes first, with bands of wl planes, out of place: the planes of a band, then the
         * later stages of axis 0 on them while the caches still hold them. The first stages follow
         * over the whole volume. */
        if (VFFT_POLICY_ILND_PLANES_FIRST && src != dst && c->wl > 0 && !c->blu)
        {
            const size_t wl = (size_t)c->wl;
            size_t b0;
            for (b0 = 0; b0 < N0; b0 += wl)
            {
                vfft_real *const bd = dst + 2 * b0 * rn;
                for (p = 0; p < wl; p++)
                    _ilnd_plane_t(d, 0, dir, src + 2 * (size_t)d->natp[b0 + p] * rn, bd + 2 * p * rn, 0);
                _il2d_col_stages(bd, bd, c->wl, rn, c->cut, c->nst, c->R, c->L, c->b, c->tb, 1);
            }
            if (c->cut > 0)
                _il2d_col_stages(dst, dst, c->N, rn, 0, c->cut, c->R, c->L, c->b, c->tb, 1);
            return;
        }
        if (src != dst)
            for (p = 0; p < N0; p++) //! out of place: each plane straight to its place
                _ilnd_plane_t(d, 0, dir, src + 2 * p * rn, dst + 2 * (size_t)d->natinv[p] * rn, 0);
        else
            _ilnd_nat_cycles(d, 0, dir, dst, d->buf, d->walk_b, 0, d->ncyc);
        _il2d_col_exec(c, dst, dst, 1);
        return;
    }
    //! Bands of wl planes, with the structure folded in.
    if (c->wl > 0 && !c->blu && !c->nat)
    {
        const int cut = c->cut, nst = c->nst;
        const size_t wl = (size_t)c->wl;
        vfft_il2p_fn const *fns = rev ? c->b : c->f;
        vfft_real *const *tabs = rev ? c->tb : c->tf;
        size_t b0;
        //! With VFFT_ILND_PROF set, the time of each phase is printed.
        static int prof = -1;
        double t0 = 0, tp = 0, tsuf = 0, tpl = 0;
        if (prof < 0)
            prof = getenv("VFFT_ILND_PROF") != NULL;
        if (prof)
            t0 = vfft_now_ns();
        if (!rev && cut > 0)
            _il2d_col_stages(src, dst, c->N, rn, 0, cut, c->R, c->L, fns, tabs, 0);
        if (prof)
            tp = vfft_now_ns() - t0;
        for (b0 = 0; b0 < N0; b0 += wl)
        {
            const vfft_real *bs = (!rev && cut > 0) ? dst + 2 * b0 * rn : src + 2 * b0 * rn;
            vfft_real *bd = dst + 2 * b0 * rn;
            double ta = prof ? vfft_now_ns() : 0, tb;
            _il2d_col_stages(bs, bd, (int)wl, rn, cut, nst, c->R, c->L, fns, tabs, rev);
            tb = prof ? vfft_now_ns() : 0;
            for (p = 0; p < wl; p++)
                _ilnd_plane(d, dir, bd + 2 * p * rn);
            if (prof)
            {
                tsuf += tb - ta;
                tpl += vfft_now_ns() - tb;
            }
        }
        if (rev && cut > 0)
            _il2d_col_stages(dst, dst, c->N, rn, 0, cut, c->R, c->L, fns, tabs, 1);
        if (prof)
            fprintf(stderr, "[ilnd-prof] serial-banded s=%d wl=%d cut=%d prefix=%.0f suffix=%.0f planes=%.0f total=%.0f\n",
                    d->arm, c->wl, cut, tp, tsuf, tpl, vfft_now_ns() - t0);
        return;
    }
    //! No bands: the whole axis 0, and then the planes.
    {
        static int prof = -1;
        double t0 = 0, t1 = 0;
        if (prof < 0)
            prof = getenv("VFFT_ILND_PROF") != NULL;
        if (prof)
            t0 = vfft_now_ns();
        _il2d_col_exec(c, src, dst, rev);
        if (prof)
            t1 = vfft_now_ns();
        for (p = 0; p < N0; p++)
            _ilnd_plane(d, dir, dst + 2 * p * rn);
        if (prof)
            fprintf(stderr, "[ilnd-prof] serial-unbanded s=%d axis0=%.0f planes=%.0f total=%.0f\n",
                    d->arm, t1 - t0, vfft_now_ns() - t1, vfft_now_ns() - t0);
    }
}

/* The threaded execute. Every phase limits the loops of the serial walk to the range of a
 * worker: no arithmetic changes, and the output has the same bits as on one thread. The one
 * exception is the batch plan of the blocks at rank 4 to 7 (_ilnd_build_batch), a plan of its own. */

//! The argument of one worker in one phase.
typedef struct
{
    const vfft_ilnd_t *d;
    const vfft_real *src;
    vfft_real *dst;
    vfft_dir_t dir;
    /*! The phase: 0 bands, 1 strips of columns, 2 planes, 3 cycles (natural), 4 planes moved to
     *  their scrambled places (natural, out of place, the planes first), 5 natural strips (the
     *  strip form), 6 planes from src to dst at the same position (out of place, where the planes
     *  run first and do not move: the strip form, and an axis 0 of one stage). */
    int mode, tid;
    int nt; //!< the workers of the phase
    size_t lo, hi;
} _ilnd_mt_arg;

//! Runs the share of one worker in one phase.
static void _ilnd_mt_tramp(void *v)
{
    _ilnd_mt_arg *a = (_ilnd_mt_arg *)v;
    const vfft_ilnd_t *d = a->d;
    int up;
    const vfft_ilcol_t *c = _ilnd_axis0(d, a->dir == VFFT_BACKWARD, &up);
    const size_t rn = d->plane;
    vfft_il2p_fn const *fns = up ? c->b : c->f;
    vfft_real *const *tabs = up ? c->tb : c->tf;
    size_t i, b;
    switch (a->mode)
    {
    case 0:
        //! Bands of wl planes: the later stages, and then the planes (in scrambled order only).
        for (b = a->lo; b < a->hi; b++)
        {
            const size_t b0 = b * (size_t)c->wl;
            const vfft_real *bs = (!up && c->cut > 0) ? a->dst + 2 * b0 * rn
                                                   : a->src + 2 * b0 * rn;
            vfft_real *bd = a->dst + 2 * b0 * rn;
            _il2d_col_stages(bs, bd, c->wl, rn, c->cut, c->nst, c->R, c->L,
                             fns, tabs, up);
            if (!d->nat)
                for (i = 0; i < (size_t)c->wl; i++)
                    _ilnd_plane_t(d, a->tid, a->dir, bd + 2 * i * rn, bd + 2 * i * rn, 1);
        }
        break;
    case 1:
        //! A strip of columns: the whole chain of axis 0; a Bluestein goes by windows of columns.
        if (c->blu && c->tpc)
            _il2d_tpc_cols_range(c, a->src, a->dst, rn, a->lo, a->hi, up);
        else if (c->blu)
            _il2d_blu_cols_range(a->src, a->dst, c->N, rn, a->lo, a->hi, c->blu,
                                 c->nst, c->R, c->L, c->f, c->b, c->tf, c->tb,
                                 up ? c->bluchb : c->bluchf,
                                 up ? c->blukb : c->blukf, c->bluscr);
        else
            _il2d_col_pass_range(a->src, a->dst, c->N, rn, a->lo, a->hi, c->nst,
                                 c->R, c->L, fns, tabs, up);
        break;
    case 3:
    {
        /* Natural order: the cycles of this worker, with its own plane of buffer. The cycles
         * are bound for the plane team. When the pool gives fewer workers, the cycles of
         * worker b run on worker b mod nt, so no cycle is skipped. */
        vfft_real *buf = a->tid > 0 ? d->bufw[a->tid - 1] : d->buf;
        const int *walk = up ? d->walk_b : d->walk_f;
        const int *cw = d->ptw > 0 ? d->cycwp : d->cycw;
        int cyc;
        for (cyc = 0; cyc < d->ncyc; cyc++)
            if (cw[cyc] % a->nt == a->tid)
                _ilnd_nat_cycles(d, a->tid, a->dir, a->dst, buf, walk, cyc, cyc + 1);
        break;
    }
    case 4:
        //! Natural, the planes first, out of place: the planes [lo, hi) of src to their scrambled places.
        for (i = a->lo; i < a->hi; i++)
            _ilnd_plane_t(d, a->tid, a->dir, a->src + 2 * i * rn,
                          a->dst + 2 * (size_t)d->natinv[i] * rn, 0);
        break;
    case 5:
        //! The strip form: the columns [lo, hi) of this worker, through its own strip scratch.
        _ilnd_nats_strips(d, a->tid, a->dir, a->src, a->dst, a->lo, a->hi);
        break;
    case 6:
        //! The planes first, out of place: the planes [lo, hi) from src to dst.
        for (i = a->lo; i < a->hi; i++)
            _ilnd_plane_t(d, a->tid, a->dir, a->src + 2 * i * rn, a->dst + 2 * i * rn, 0);
        break;
    default: //! the planes [lo, hi) of dst, in place
        for (i = a->lo; i < a->hi; i++)
            _ilnd_plane_t(d, a->tid, a->dir, a->dst + 2 * i * rn, a->dst + 2 * i * rn, 1);
    }
}

/*! The range of worker t of T in a phase. The modes by lanes (1 and 5: the strips of axis 0 over
 *  the lanes of the plane) are cut by _il2d_lanes_cut, at whole cache lines or vectors, and
 *  their T is _il2d_lanes_team's (the reasons are there, in il/rank2/il2d_tier.h); every
 *  other mode is cut evenly. */
static inline size_t _ilnd_phase_cut(int mode, size_t units, int T, int t)
{
    return (mode == 1 || mode == 5) ? _il2d_lanes_cut(units, T, t) : units * (size_t)t / (size_t)T;
}
//! Runs one phase on T workers; the caller is worker 0.
static void _ilnd_mt_phase(const vfft_ilnd_t *d, const vfft_real *src, vfft_real *dst,
                           vfft_dir_t dir, int mode, size_t units, int T)
{
    _ilnd_mt_arg a[THREAD_POOL_MAX_DISPATCH];
    int t;
    for (t = 0; t < T; t++)
    {
        a[t].d = d;
        a[t].src = src;
        a[t].dst = dst;
        a[t].dir = dir;
        a[t].mode = mode;
        a[t].tid = t;
        a[t].nt = T;
        a[t].lo = _ilnd_phase_cut(mode, units, T, t);
        a[t].hi = _ilnd_phase_cut(mode, units, T, t + 1);
    }
    thread_pool_run(T, _ilnd_mt_tramp, a, sizeof a[0]);
}

//! Returns the count of clones of the structure that runs.
static int _ilnd_clones_of(const vfft_ilnd_t *d) { return d->arm == 1 ? d->wn1 : d->wn2; }

/*! Returns the workers of the plane phase at T threads, for a first extent of N1 and the raced
 *  plane team ptw (cmtp=; 0 is the full team): never more than min(N1, T). The real plans of
 *  rank 3 (il/rank3/fftnd_real_il.h) use it too. */
static int _ilnd_plane_team(int N1, int ptw, int T)
{
    const int Tp = N1 < T ? N1 : T;
    return (ptw > 0 && ptw < Tp) ? ptw : Tp;
}
/*! Returns the plane team that the threaded race adds beside the full one: half the workers,
 *  where a worker of the full team would hold one plane only (N1 < 2 min(N1, T)) and the
 *  half still threads (2 workers or more). 0: no such candidate for this N1 and T. */
static int _ilnd_half_team(int N1, int T)
{
    const int Tp = N1 < T ? N1 : T;
    return (Tp >= 4 && N1 < 2 * Tp) ? Tp / 2 : 0;
}

//! Defined in il/rank2/plane_queue.h.
static void _pq_execute(struct vfft_plan_s *h, vfft_dir_t dir, const vfft_real *sre, vfft_real *dre);
/*!
 * @brief Builds the batch plan of the block phase, at rank 4 to 7 on several threads. Returns
 *        1 when the plan holds one.
 *
 * Why. The plane team gives every worker whole blocks, each on one thread. With a first axis
 * shorter than the team, workers stay idle: two blocks keep two workers busy, whatever T is.
 * The N[0] blocks behind axis 0 are also N[0] contiguous transforms of the shape of the
 * child: a contiguous batch, which the wrapper of il/rank2/plane_queue.h runs over the child
 * plan. Its loop puts all the threads on each block in turn. So the batch is created here,
 * on the store of the child, at the thread count of the plan, and kept only where its way
 * (pq=, on the row of the batch in that store) is the loop. Where its way is the queue,
 * whole blocks for each worker, the plane team does that work with less overhead, and no
 * batch plan stays.
 *
 * The estimate writes that way (est_mt_rn in il/estimate/estimate_nd_il.h). A measuring
 * create takes it from the race of the wrapper, which times the whole blocks of the queue,
 * and not those of the plane team. Rank 3 keeps the plane team: its planes are those of the
 * 2D child, which has no threads of its own.
 */
static int _ilnd_build_batch(vfft_ilnd_t *d, const vfft_cfg_t *cfg, int T)
{
    vfft_cfg_t bc;
    if (d->bq)
        return 1;
    if (d->rank <= 3 || T < 2 || !d->child || !d->childS || d->N[0] < 2)
        return 0;
    memset(&bc, 0, sizeof bc);
    bc.transform = VFFT_C2C;
    bc.placement = d->nat ? VFFT_OUTOFPLACE : VFFT_INPLACE; //! that of the child
    bc.rigor = cfg->rigor;
    _ilnd_child_shape(d, &bc);
    bc.howmany = (size_t)d->N[0];
    bc.batch_geom = VFFT_BATCH_CONTIGUOUS;
    bc.order = cfg->order;
    bc.layout = VFI_LAYOUT_IL;
    bc.nthreads = T;
    //! The store of the child: the row of the batch and its plan at T go beside its rows.
    bc.wisdom = (vfft_wisdom *)d->childS;
    bc.wisdom_write = 0;
    bc.recalibrate = cfg->recalibrate;
    /* Where the row of the batch holds the queue (_pq_row_key in il/rank2/plane_queue.h), the
     * plane team runs the blocks, and nothing is built. */
    if (!cfg->recalibrate)
    {
        vw2_key_t k;
        int i;
        vw2__pq_key(&k, VW2_T_C2C, d->rank - 1, d->N[1], d->N[2], d->N[3], (size_t)d->N[0], vfft_policy_ord_rankn(&bc),
                    bc.placement == VFFT_INPLACE ? VW2_PL_IP : VW2_PL_OOP, VW2_LAY_IL, T);
        for (i = 3; i < d->rank - 1; i++)
            k.n[i] = d->N[i + 1];
        if (vw2_pq_lookup(&d->childS->vw2, &k) == 1)
            return 0;
    }
    d->bq = (struct vfft_plan_s *)_vfft_create_cfg(&bc);
    //! Not the wrapper of a batch, or its way is not the loop: the plane team runs the blocks.
    if (d->bq && (!d->bq->pq_inner || d->bq->pq_mt != 0))
    {
        vfft_destroy((vfft_plan)d->bq);
        d->bq = NULL;
    }
    return d->bq != NULL;
}
/*! Runs the N[0] blocks through the structure, block i of src to block i of dst (src == dst:
 *  in place). The batch plan runs them where the plan holds one; else they go as ranges of
 *  blocks over the plane team. */
static void _ilnd_blocks_mt(const vfft_ilnd_t *d, vfft_dir_t dir, const vfft_real *src, vfft_real *dst, int Tp)
{
    if (d->bq)
        _pq_execute(d->bq, dir, src, dst);
    else
        _ilnd_mt_phase(d, src, dst, dir, src != dst ? 6 : 2, (size_t)d->N[0], Tp);
}

/*! Runs axis 0 threaded in one direction, from src to dst: by bands (the stages before the
 *  cut split by digits, and then the bands), or by strips of columns. Returns 0 when axis 0
 *  cannot run threaded that way. */
static int _ilnd_mt_axis0(const vfft_ilnd_t *d, vfft_dir_t dir, const vfft_real *src, vfft_real *dst,
                          int T, int *prof_split, int *prof_serial)
{
    int up;
    const vfft_ilcol_t *c = _ilnd_axis0(d, dir == VFFT_BACKWARD, &up);
    const size_t N0 = (size_t)d->N[0], rn = d->plane;
    //! By bands: the stages before the cut over the whole volume, split by digits; then the bands.
    if (d->mt == 1)
    {
        const size_t nb = c->wl > 0 ? N0 / (size_t)c->wl : 0;
        const int Tb = nb < (size_t)T ? (int)nb : T;
        int s;
        if (c->wl <= 0 || c->blu || nb < 2)
            return 0;
        if (!up && c->cut > 0)
            for (s = 0; s < c->cut; s++)
            {
                const vfft_real *ssrc = (s == 0) ? src : dst;
                if (!_il2d_stage_digits_mt(ssrc, dst, c->N, rn, rn, c->R[s], c->L[s],
                                           c->f[s], c->tf[s], T))
                {
                    _il2d_col_stages(ssrc, dst, c->N, rn, s, s + 1, c->R, c->L,
                                     c->f, c->tf, 0);
                    (*prof_serial)++;
                }
                else
                    (*prof_split)++;
            }
        _ilnd_mt_phase(d, (!up && c->cut > 0) ? dst : src, dst, dir, 0, nb, Tb);
        if (up && c->cut > 0)
            for (s = c->cut - 1; s >= 0; s--)
                if (!_il2d_stage_digits_mt(dst, dst, c->N, rn, rn, c->R[s], c->L[s],
                                           c->b[s], c->tb[s], T))
                    _il2d_col_stages(dst, dst, c->N, rn, s, s + 1, c->R, c->L,
                                     c->b, c->tb, 0);
        return 1;
    }
    //! By planes: strips of columns, each through the whole chain of axis 0.
    {
        const int Ts = _il2d_lanes_team(rn, T);
        /* A turned prime pass on axis 0 threads in a form of its own (_il2d_tpc_cols_mt): its
         * 1D plan runs on the clone of each worker. */
        if (Ts >= 2 && !c->tpc)
            _ilnd_mt_phase(d, src, dst, dir, 1, rn, Ts);
        else if (!c->tpc || !_il2d_tpc_cols_mt(c, src, dst, rn, up, T))
            _il2d_col_exec(c, src, dst, up);
        return 1;
    }
}

/*! The threaded execute. Returns 1 when it ran threaded, and 0 when the caller has to run
 *  serial. With VFFT_ILND_PROF set, it prints the time of each phase of every threaded
 *  execute; the variable is read once. */
static int _ilnd_execute_mt(const vfft_ilnd_t *d, vfft_dir_t dir,
                            const vfft_real *src, vfft_real *dst)
{
    const vfft_ilcol_t *c = &d->ax0;
    const int rev = (dir == VFFT_BACKWARD);
    const size_t N0 = (size_t)d->N[0], rn = d->plane;
    const int T = thread_pool_workers_for(d->mt_t);
    static int prof = -1;
    double t0 = 0, t1 = 0;
    int nsplit = 0, nserial = 0;
    if (prof < 0)
        prof = getenv("VFFT_ILND_PROF") != NULL;
    //! Every threaded form runs the structure on the workers, so the clones are required.
    if (T < 2 || _ilnd_clones_of(d) < T - 1 || c->nat || d->mt <= 0 || d->mt > 2)
        return 0;
    if (d->nat && d->nf != 2 && (!d->cycw || (d->ptw > 0 && !d->cycwp) || d->nbufw < T - 1))
        return 0;
    if (d->nat && d->nf == 2 && d->nsscr < T)
        return 0;
    if (prof)
        t0 = vfft_now_ns();
    /* The strip form threads by planes: ranges of columns through the strip scratch of each
     * worker, and then ranges of planes; or the planes first (_ilnd_planes_first). */
    if (d->nat && d->nf == 2)
    {
        const int Ts = _il2d_lanes_team(rn, T);
        const int Tp = _ilnd_plane_team(d->N[0], d->ptw, T);
        const int pf = _ilnd_planes_first(d, rev);
        if (Ts < 2 && Tp < 2)
            return 0;
        if (!pf)
        {
            _ilnd_mt_phase(d, src, dst, dir, 5, rn, Ts);
            if (prof)
                t1 = vfft_now_ns();
            _ilnd_blocks_mt(d, dir, dst, dst, Tp);
        }
        else
        {
            _ilnd_blocks_mt(d, dir, src, dst, Tp);
            if (prof)
                t1 = vfft_now_ns();
            _ilnd_mt_phase(d, dst, dst, dir, 5, rn, Ts);
        }
        if (prof)
            fprintf(stderr, "[ilnd-prof] natural-strip s=%d T=%d sw=%d strips=%.0f planes=%.0f total=%.0f\n",
                    d->arm, T, d->nsw, pf ? vfft_now_ns() - t1 : t1 - t0,
                    pf ? t1 - t0 : vfft_now_ns() - t1, vfft_now_ns() - t0);
        _vfft_ilnd_mt_count++;
        return 1;
    }
    if (d->nat)
    {
        const int Tp = _ilnd_plane_team(d->N[0], d->ptw, T);
        const int pf = _ilnd_planes_first(d, rev);
        if (!pf)
        {
            if (!_ilnd_mt_axis0(d, dir, src, dst, T, &nsplit, &nserial))
                return 0;
            if (prof)
                t1 = vfft_now_ns();
            //! Axis 0 moved no plane: every block runs in place, through the batch plan.
            if (d->bq && d->ncyc == d->N[0])
                _pq_execute(d->bq, dir, dst, dst);
            else
                _ilnd_mt_phase(d, dst, dst, dir, 3, N0, Tp);
        }
        else
        {
            //! No plane to move: block i of src to block i of dst.
            if (d->ncyc == d->N[0] && (d->bq || !rev))
                _ilnd_blocks_mt(d, dir, src, dst, Tp);
            else if (src != dst)
                _ilnd_mt_phase(d, src, dst, dir, 4, N0, Tp);
            else
                _ilnd_mt_phase(d, dst, dst, dir, 3, N0, Tp);
            if (prof)
                t1 = vfft_now_ns();
            if (!_ilnd_mt_axis0(d, dir, dst, dst, T, &nsplit, &nserial))
                return 0; //! not reached: the create settled that it can run
        }
        if (prof)
            fprintf(stderr, "[ilnd-prof] natural %s s=%d T=%d axis0=%.0f planes=%.0f total=%.0f\n",
                    d->mt == 1 ? "band" : "plane", d->arm, T,
                    pf ? vfft_now_ns() - t1 : t1 - t0, pf ? t1 - t0 : vfft_now_ns() - t1,
                    vfft_now_ns() - t0);
        _vfft_ilnd_mt_count++;
        return 1;
    }
    if (d->mt == 1)
    {
        const size_t nb = c->wl > 0 ? N0 / (size_t)c->wl : 0;
        const int Tb = nb < (size_t)T ? (int)nb : T;
        if (c->wl <= 0 || c->blu || nb < 2)
            return 0;
        if (!_ilnd_mt_axis0(d, dir, src, dst, T, &nsplit, &nserial))
            return 0;
        if (prof)
            fprintf(stderr, "[ilnd-prof] band s=%d T=%d Tb=%d nb=%zu prefix(split %d, serial %d, D0=%d) total=%.0f\n",
                    d->arm, T, Tb, nb, nsplit, nserial, c->L[0] / c->R[0], vfft_now_ns() - t0);
    }
    else
    {
        const int Ts = _il2d_lanes_team(rn, T);
        const int Tp = _ilnd_plane_team(d->N[0], d->ptw, T);
        if (Ts < 2 && Tp < 2)
            return 0;
        _ilnd_mt_axis0(d, dir, src, dst, T, &nsplit, &nserial);
        if (prof)
            t1 = vfft_now_ns();
        _ilnd_mt_phase(d, src, dst, dir, 2, N0, Tp);
        if (prof)
            fprintf(stderr, "[ilnd-prof] plane s=%d T=%d Ts=%d Tp=%d strips=%.0f planes=%.0f total=%.0f\n",
                    d->arm, T, Ts, Tp, t1 - t0, vfft_now_ns() - t1, vfft_now_ns() - t0);
    }
    _vfft_ilnd_mt_count++; //! counted for vfft_ilnd_mt_passes()
    return 1;
}

/* The group execute, for the groups of a contiguous batch (il/rank2/plane_queue.h), at rank 4
 * to 7. It is the threaded natural walk above, run by G members that are threads of the
 * pool already: one group of the K that the batch runs in one run of the pool. So no member
 * may ask the pool for anything. The phases are those of _ilnd_execute_mt at T = G, over the
 * same ranges (the bodies of _ilnd_mt_tramp), so the output has the bits of the serial walk.
 * Every join is a wait of each member on the barrier of the group; a member beyond the team of
 * a phase does nothing, and waits. The block phase is that of the plane team, on the clone of
 * the child of each member: the batch plan of the blocks asks the pool for workers, and is not
 * used here. Whether the plan can run this way
 * is decided once, at the create of the batch (_ilnd_group_ok): inside the run, no member
 * can turn back alone. The group execute of the real plans, _ilndr_execute_group in
 * il/rank3/fftnd_real_il.h, is built the same way. */

//! Waits on the barrier of the group, at the end of a phase.
static void _ilnd_group_sync(_vfft_grp_barrier_t *bar, int *sense)
{
    _thread_pool_barrier_wait(&bar->b, *sense);
    *sense = 1 - *sense;
    // The loads of the next phase stay behind the wait; x86 orders the rest.
#if defined(_MSC_VER)
    _ReadWriteBarrier();
#else
    __asm__ __volatile__("" ::: "memory");
#endif
}
//! Runs the share of this member in one phase, split as _ilnd_mt_phase splits it over the team Tt.
static void _ilnd_group_phase(const vfft_ilnd_t *d, const vfft_real *src, vfft_real *dst, vfft_dir_t dir, int mode,
                              size_t units, int Tt, int member)
{
    _ilnd_mt_arg a;
    if (member >= Tt)
        return;
    a.d = d; a.src = src; a.dst = dst; a.dir = dir; a.mode = mode; a.tid = member; a.nt = Tt;
    a.lo = _ilnd_phase_cut(mode, units, Tt, member);
    a.hi = _ilnd_phase_cut(mode, units, Tt, member + 1);
    _ilnd_mt_tramp(&a);
}
/*! Tells whether the plan, created at G threads, can run as one group of G members: the
 *  natural walk of rank 4 to 7, threaded by planes at G, with its clones and the scratches
 *  of its form for G members, on a plain chain of axis 0. Not as a group: a Bluestein or a
 *  turned prime pass on axis 0 (their windows, and the clones of their 1D plan, go by the
 *  slot in the pool); a Rader stage (il/rank1/il_rader_stage.h takes its scratch by the slot
 *  in the pool, so two members of one group would share it); a half plane team in the cycle
 *  form (its cycles are bound for that team alone); and a plan whose block phase is the
 *  batch plan (it asks the pool for workers). A plan that runs serial at G belongs to the
 *  queue, not to a group. The walk of planes, where it threads, always runs as a group. */
static int _ilnd_group_ok(const vfft_ilnd_t *d, int G)
{
    if (!d || G < 2 || d->rank < 4 || !d->nat || d->arm != 1 || d->mt != 2 || d->mt_t != G || d->wn1 < G - 1 ||
        d->plane < 2)
        return 0;
    if (_ilnd_walk(d))
        return 1;
    if (d->ax0.blu || d->ax0.tpc || d->ax0.rd0 || d->bq)
        return 0;
    if (d->nf == 2)
        return d->nsscr >= G;
    return d->cycw != NULL && d->nbufw >= G - 1 && d->ptw == 0;
}
//! Runs the share of one member of a group in the whole execute.
static void _ilnd_execute_group(const vfft_ilnd_t *d, vfft_dir_t dir, const vfft_real *src, vfft_real *dst, int member,
                                int G, _vfft_grp_barrier_t *bar)
{
    const int rev = (dir == VFFT_BACKWARD);
    const size_t N0 = (size_t)d->N[0], rn = d->plane;
    const int Ts = _il2d_lanes_team(rn, G), Tp = _ilnd_plane_team(d->N[0], d->ptw, G);
    const int pf = _ilnd_planes_first(d, rev);
    int sense = 0;
    if (_ilnd_walk(d))
    {
        _il2d_srow_group(d->as2d, dir, src, dst, member, G, bar);
        return;
    }
    //! The strip form: the strips, and then the blocks in place; or the blocks first.
    if (d->nf == 2)
    {
        if (!pf)
        {
            _ilnd_group_phase(d, src, dst, dir, 5, rn, Ts, member);
            _ilnd_group_sync(bar, &sense);
            _ilnd_group_phase(d, dst, dst, dir, 2, N0, Tp, member);
        }
        else
        {
            _ilnd_group_phase(d, src, dst, dir, src != dst ? 6 : 2, N0, Tp, member);
            _ilnd_group_sync(bar, &sense);
            _ilnd_group_phase(d, dst, dst, dir, 5, rn, Ts, member);
        }
        return;
    }
    /* The cycle form: the ranges of columns over axis 0, and then the cycles of every member.
     * The planes first: the blocks to their scrambled places, or the cycles in place; then axis
     * 0. */
    if (!pf)
    {
        _ilnd_group_phase(d, src, dst, dir, 1, rn, Ts, member);
        _ilnd_group_sync(bar, &sense);
        _ilnd_group_phase(d, dst, dst, dir, 3, N0, Tp, member);
    }
    else
    {
        _ilnd_group_phase(d, src, dst, dir, src != dst ? 4 : 3, N0, Tp, member);
        _ilnd_group_sync(bar, &sense);
        _ilnd_group_phase(d, dst, dst, dir, 1, rn, Ts, member);
    }
}

//! The execute: threaded where the plan threads and the threaded form can run, else serial.
static void vfft_ilnd_execute(const vfft_ilnd_t *d, vfft_dir_t dir,
                              const vfft_real *src, vfft_real *dst)
{
    if (_ilnd_walk(d))
    {
        _il2d_srow_exec(d->as2d, dir, src, dst);
        if (d->mt > 0)
            _vfft_ilnd_mt_count++;
        return;
    }
    if (d->mt > 0 && d->mt_t > 1 && _ilnd_execute_mt(d, dir, src, dst))
        return;
    _ilnd_execute_st(d, dir, src, dst);
}

/* The clones: the structure changes state of the plan during an execute, so worker t > 0
 * needs a copy of its own. */

//! Frees the clones of one structure.
static void _ilnd_free_clones(vfft_ilnd_t *d, int arm)
{
    int t;
    //! The batch plan of the block phase goes with the clones of the child.
    if (arm == 1 && d->bq)
    {
        vfft_destroy((vfft_plan)d->bq);
        d->bq = NULL;
    }
    if (arm == 1 && d->childw)
    {
        for (t = 0; t < d->wn1; t++)
            if (d->childw[t])
                vfft_destroy((vfft_plan)d->childw[t]);
        free(d->childw);
        d->childw = NULL;
        d->wn1 = 0;
    }
    if (arm == 2)
    {
        if (d->roww)
        {
            for (t = 0; t < d->wn2; t++)
                if (d->roww[t])
                    vfft_destroy((vfft_plan)d->roww[t]);
            free(d->roww);
            d->roww = NULL;
        }
        if (d->ax1w)
        {
            for (t = 0; t < d->wn2; t++)
            {
                vfft_aligned_free(d->ax1w[t].bluscr); //! what each clone allocated for itself
                vfft_aligned_free(d->ax1w[t].natscr);
            }
            free(d->ax1w);
            d->ax1w = NULL;
        }
        d->wn2 = 0;
    }
}

//! Frees one structure, with its clones.
static void _ilnd_free_arm(vfft_ilnd_t *d, int arm)
{
    _ilnd_free_clones(d, arm);
    if (arm == 1 && d->child)
    {
        vfft_destroy((vfft_plan)d->child);
        d->child = NULL;
    }
    if (arm == 2)
    {
        _il2d_col_free(&d->ax1);
        if (d->row)
            vfft_destroy((vfft_plan)d->row);
        d->row = NULL;
    }
}

//! Frees the axis 0 that the races of the create did not choose.
static void _ilnd_alt_free(vfft_ilnd_t *d)
{
    _ilnd_ax0_t *const a = d->alt;
    if (!a)
        return;
    _il2d_col_free(&a->ax0);
    free(a->natp); free(a->natinv); free(a->walk_f); free(a->walk_b); free(a->coff); free(a->cycw); free(a->cycwp);
    free(a);
    d->alt = NULL;
    d->alt_on = 0;
}
//! Frees the tables and the buffers of natural order.
static void _ilnd_free_nat(vfft_ilnd_t *d)
{
    int t;
    free(d->natp); free(d->natinv); free(d->walk_f); free(d->walk_b); free(d->coff); free(d->cycw);
    d->natp = d->natinv = d->walk_f = d->walk_b = d->coff = d->cycw = NULL;
    free(d->cycwp); d->cycwp = NULL;
    vfft_aligned_free(d->buf); d->buf = NULL;
    if (d->bufw)
    {
        for (t = 0; t < d->nbufw; t++)
            vfft_aligned_free(d->bufw[t]);
        free(d->bufw);
        d->bufw = NULL;
    }
    d->nbufw = 0;
}

//! Frees the strip scratches.
static void _ilnd_free_strips(vfft_ilnd_t *d)
{
    int t;
    if (d->sscr)
    {
        for (t = 0; t < d->nsscr; t++)
            vfft_aligned_free(d->sscr[t]);
        free(d->sscr);
        d->sscr = NULL;
    }
    d->nsscr = 0;
}
/*! Makes sure that the strip form has T scratches: one dense block of N[0] rows for each
 *  worker (by its slot), sized for the widest width that the race may try, at its pitch
 *  (_il2d_scr_cap). Returns 1 when they exist. Without memory it returns 0, and the plan keeps the
 *  scratches that it had: the strip form of one thread, which has them, stays a candidate. */
static int _ilnd_strips_ensure(vfft_ilnd_t *d, int T, int maxw)
{
    const size_t one = 2 * (size_t)d->N[0] * _il2d_scr_cap((size_t)maxw), staging = VFFT_POLICY_IL_PAST ? _il2d_past_cap() : 0;
    vfft_real **scr;
    int t;
    if (d->nsscr >= T && d->sscr_n >= one)
        return 1;
    scr = (vfft_real **)vfft_plain_calloc((size_t)T, sizeof *scr);
    if (!scr)
        return 0;
    for (t = 0; t < T; t++)
        if (!(scr[t] = (vfft_real *)vfft_aligned_alloc((one + staging) * sizeof(vfft_real))))
        {
            while (t-- > 0)
                vfft_aligned_free(scr[t]);
            free(scr);
            return 0;
        }
    _ilnd_free_strips(d);
    d->sscr = scr;
    d->sscr_n = one;
    d->nsscr = T;
    return 1;
}
//! Frees the buffers of the cycle walk when the strip form runs; the permutation stays.
static void _ilnd_free_cycles(vfft_ilnd_t *d)
{
    int t;
    free(d->cycw); d->cycw = NULL;
    free(d->cycwp); d->cycwp = NULL;
    vfft_aligned_free(d->buf); d->buf = NULL;
    if (d->bufw)
    {
        for (t = 0; t < d->nbufw; t++)
            vfft_aligned_free(d->bufw[t]);
        free(d->bufw);
        d->bufw = NULL;
    }
    d->nbufw = 0;
}
/*! Lists the strip widths for this shape, and returns their count: 8 to 1024 columns, with the
 *  strip scratch within the L2 (N[0] * w values). In the float library the list is 16 to 2048,
 *  the same bytes, where a strip of 2048 can run. The form needs a chain that permutes
 *  (two stages or more, no Bluestein): otherwise axis 0 is natural already, and the cycle
 *  form does all the work. */
static int _ilnd_sw_pool(const vfft_ilnd_t *d, int *out, int max)
{
    static const int SW[] = { 8, 16, 32, 64, 128, 256, 512, 1024, 2048 };
    const int up = VFFT_CX_BYTES == 8 && d->plane >= 2048 && vfft_policy_fits_l2_lanes((size_t)d->N[0], 2048);
    int n = 0, i;
    if (d->ax0.blu || d->ax0.nst < 2)
        return 0;
    for (i = up; i < 8 + up && n < max; i++)
        if (vfft_policy_fits_l2_lanes((size_t)d->N[0], (size_t)SW[i]) && (size_t)SW[i] <= d->plane)
            out[n++] = SW[i];
    return n;
}

//! Frees the plane that the volume is seen as, with its walk.
static void _ilnd_as2d_free(vfft_ilnd_t *d)
{
    if (d->as2d)
        _il2d_srow_free(d->as2d->il2d_srow);
    free(d->as2d);
    d->as2d = NULL;
}
//! Frees the state of a plan of rank 3 to 7.
static void vfft_ilnd_destroy(vfft_ilnd_t *d)
{
    if (!d)
        return;
    _ilnd_as2d_free(d);
    _ilnd_free_arm(d, 1);
    _ilnd_free_arm(d, 2);
    _ilnd_alt_free(d);
    _ilnd_free_nat(d);
    _ilnd_free_strips(d);
    _il2d_col_free(&d->ax0);
    vfft_child_store_free(d->childS);
    vfft_child_store_free(d->rowS);
    free(d);
}

/*! Builds the T - 1 clones of one structure. A clone reads the store of its child and records
 *  nothing. Returns the count built; 0, with a warning, when that structure cannot thread. */
static int _ilnd_build_clones(vfft_ilnd_t *d, const vfft_cfg_t *cfg, int T, int arm)
{
    const int n = (T > THREAD_POOL_MAX_DISPATCH ? THREAD_POOL_MAX_DISPATCH : T) - 1;
    int t;
    if (n <= 0)
        return 0;
    if (arm == 1)
    {
        vfft_cfg_t cc;
        if (d->wn1 || !d->child)
            return d->wn1;
        memset(&cc, 0, sizeof cc);
        cc.transform = VFFT_C2C;
        cc.placement = d->nat ? VFFT_OUTOFPLACE : VFFT_INPLACE;
        cc.rigor = cfg->rigor;
        _ilnd_child_shape(d, &cc);
        cc.howmany = 1;
        cc.order = cfg->order;
        cc.layout = VFI_LAYOUT_IL;
        cc.nthreads = 1;
        cc.wisdom = (vfft_wisdom *)d->childS; //! the store of the child: a clone repeats its rows
        cc.wisdom_write = 0;
        if (!d->childS)
            return 0;
        d->childw = (struct vfft_plan_s **)vfft_plain_calloc((size_t)n, sizeof *d->childw);
        if (!d->childw)
            return 0;
        for (t = 0; t < n; t++)
        {
            struct vfft_plan_s *c;
            const size_t again = _il2d_part_again;
            _il2d_part_planes *= (size_t)d->N[0]; //! a plane of a volume, as for the child itself
            _il2d_part_again = VFFT_POLICY_ILND_PLANES_FIRST ? (size_t)d->N[0] : 0;
            c = (struct vfft_plan_s *)_vfft_create_cfg(&cc);
            _il2d_part_planes /= (size_t)d->N[0];
            _il2d_part_again = again;
            d->childw[t] = c;
            if (!c || !(d->rank == 3 ? _ilnd_child_equiv(d->child, c) : _ilnd_plan_equiv(d->child, c)) || c->nthreads > 1)
            {
                char sh[96];
                _vfft_warn("ilnd MT: child clone %d %s at %s — the child structure "
                           "cannot thread for this plan",
                           t, c ? "route-mismatched" : "failed to create",
                           _ilnd_shape(d->N + 1, d->rank - 1, sh, sizeof sh));
                d->wn1 = t + 1;
                _ilnd_free_clones(d, 1);
                return 0;
            }
        }
        d->wn1 = n;
        return n;
    }
    else
    {
        vfft_cfg_t rc;
        if (d->wn2 || !d->row)
            return d->wn2;
        memset(&rc, 0, sizeof rc);
        rc.transform = VFFT_C2C;
        rc.placement = VFFT_INPLACE;
        rc.rigor = cfg->rigor;
        rc.dims = 1;
        rc.n[0] = d->N[2];
        rc.howmany = 1;
        rc.order = VFI_ORDER_NATURAL;
        rc.layout = VFI_LAYOUT_IL;
        rc.nthreads = 1;
        rc.wisdom = (vfft_wisdom *)d->rowS; //! the store of the row plan: a clone repeats its rows
        rc.wisdom_write = 0;
        if (!d->rowS)
            return 0;
        d->roww = (struct vfft_plan_s **)vfft_plain_calloc((size_t)n, sizeof *d->roww);
        d->ax1w = (vfft_ilcol_t *)vfft_plain_calloc((size_t)n, sizeof *d->ax1w);
        if (!d->roww || !d->ax1w)
        {
            free(d->roww); free(d->ax1w); d->roww = NULL; d->ax1w = NULL;
            return 0;
        }
        for (t = 0; t < n; t++)
        {
            struct vfft_plan_s *c = (struct vfft_plan_s *)_vfft_create_cfg(&rc);
            const size_t pl = (size_t)d->N[1] * (size_t)d->N[2];
            d->roww[t] = c;
            d->ax1w[t] = d->ax1; //! the tables are shared, and only read
            d->ax1w[t].bluscr = NULL;
            d->ax1w[t].natscr = NULL;
            if (d->ax1.blu)
                d->ax1w[t].bluscr = (vfft_real *)vfft_aligned_alloc(
                    2 * (size_t)d->ax1.blu * (size_t)d->N[2] * sizeof(vfft_real));
            if (d->ax1.nat)
                d->ax1w[t].natscr = (vfft_real *)vfft_aligned_alloc(2 * pl * sizeof(vfft_real));
            if (!c || !_tc_clone_equiv(d->row, c) || c->tcb || c->tcbw ||
                (d->ax1.blu && !d->ax1w[t].bluscr) || (d->ax1.nat && !d->ax1w[t].natscr))
            {
                _vfft_warn("ilnd MT: row clone %d %s at N3=%d — the flat structure cannot "
                           "thread for this plan",
                           t, c ? "route-mismatched" : "failed to create", d->N[2]);
                d->wn2 = t + 1;
                _ilnd_free_clones(d, 2);
                return 0;
            }
        }
        d->wn2 = n;
        return n;
    }
}

/*! Builds the tables of natural order: the permutation of axis 0, its cycles, the two walks,
 *  and the buffer of the serial walk. Returns 0 when memory runs out, or, with a warning,
 *  when the permutation cannot be built. */
static int _ilnd_nat_build(vfft_ilnd_t *d)
{
    const int N0 = d->N[0];
    int q, c, n = 0;
    int *visited;
    d->natp = (int *)vfft_plain_malloc((size_t)N0 * sizeof(int));
    d->natinv = (int *)vfft_plain_malloc((size_t)N0 * sizeof(int));
    d->walk_f = (int *)vfft_plain_malloc((size_t)N0 * sizeof(int));
    d->walk_b = (int *)vfft_plain_malloc((size_t)N0 * sizeof(int));
    d->coff = (int *)vfft_plain_malloc(((size_t)N0 + 1) * sizeof(int));
    visited = (int *)vfft_plain_calloc((size_t)N0, sizeof(int));
    if (!d->buf) //! the second axis 0 of a race shares it
        d->buf = (vfft_real *)vfft_aligned_alloc(2 * d->plane * sizeof(vfft_real));
    if (!d->natp || !d->natinv || !d->walk_f || !d->walk_b || !d->coff || !visited || !d->buf)
    {
        free(visited);
        return 0;
    }
    //! A Bluestein, or a chain of one stage, leaves axis 0 in natural order.
    if (d->ax0.blu || d->ax0.nst < 2)
    {
        for (q = 0; q < N0; q++)
            d->natp[q] = q;
    }
    else
    {
        int *perm = _il2d_nat_perm(d->ax0.R, d->ax0.nst, N0);
        if (!perm)
        {
            free(visited);
            _vfft_warn("vfft_create: 3D INTERLEAVED c2c NATURAL — the axis-0 permutation "
                       "could not be built for this chain; unsupported");
            return 0;
        }
        memcpy(d->natp, perm, (size_t)N0 * sizeof(int));
        free(perm);
    }
    for (q = 0; q < N0; q++)
        d->natinv[d->natp[q]] = q;
    /* The walks. Forward, position p is filled with the plane at natinv[p]; backward, with the
     * plane at natp[p]. Both have the same offsets, because a permutation and its inverse
     * have the same cycles. */
    d->coff[0] = 0;
    for (q = 0; q < N0; q++)
    {
        const int base = d->coff[n];
        int p, len = 0;
        if (visited[q])
            continue;
        p = q;
        do
        {
            visited[p] = 1;
            d->walk_f[base + len] = p;
            len++;
            p = d->natinv[p];
        } while (p != q);
        //! The backward walk over the same cycle: from q, by natp.
        p = q;
        len = 0;
        do
        {
            d->walk_b[base + len] = p;
            len++;
            p = d->natp[p];
        } while (p != q);
        d->coff[n + 1] = base + len;
        n++;
    }
    (void)c;
    d->ncyc = n;
    free(visited);
    return 1;
}

/*! Binds the cycles to W workers: the longest first, each to the worker with the least load (a
 *  fixed point counts 1). cw[c] is the worker of cycle c. Returns 0 when memory runs out. */
static int _ilnd_cyc_bind(const vfft_ilnd_t *d, int W, int *cw)
{
    int *order, *load, i, j, t;
    order = (int *)vfft_plain_malloc((size_t)d->ncyc * sizeof(int));
    load = (int *)vfft_plain_calloc((size_t)W, sizeof(int));
    if (!order || !load)
    {
        free(order); free(load);
        return 0;
    }
    for (i = 0; i < d->ncyc; i++)
        order[i] = i;
    for (i = 1; i < d->ncyc; i++) //! an insertion sort by length, the longest first
    {
        const int k = order[i], lk = d->coff[k + 1] - d->coff[k];
        for (j = i - 1; j >= 0 && d->coff[order[j] + 1] - d->coff[order[j]] < lk; j--)
            order[j + 1] = order[j];
        order[j + 1] = k;
    }
    for (i = 0; i < d->ncyc; i++)
    {
        const int k = order[i];
        int best = 0;
        for (t = 1; t < W; t++)
            if (load[t] < load[best])
                best = t;
        cw[k] = best;
        load[best] += d->coff[k + 1] - d->coff[k];
    }
    free(order); free(load);
    return 1;
}
/*! Binds the cycles over a plane team of W workers (cycwp). The buffers are those of the full
 *  team (_ilnd_nat_bind), which are enough for any team up to T. */
static int _ilnd_nat_bind_team(vfft_ilnd_t *d, int W)
{
    if (W < 2 || !d->coff)
        return 0;
    if (!d->cycwp)
        d->cycwp = (int *)vfft_plain_malloc((size_t)d->ncyc * sizeof(int));
    if (!d->cycwp || !_ilnd_cyc_bind(d, W, d->cycwp))
    {
        free(d->cycwp);
        d->cycwp = NULL;
        return 0;
    }
    return 1;
}
//! Binds the cycles over T workers, with one plane of buffer for each worker after the first.
static int _ilnd_nat_bind(vfft_ilnd_t *d, int T)
{
    int t;
    if (T < 2 || !d->coff)
        return 0;
    if (d->cycw && d->nbufw >= T - 1)
        return 1;
    free(d->cycw);
    d->cycw = (int *)vfft_plain_malloc((size_t)d->ncyc * sizeof(int));
    if (!d->cycw || !_ilnd_cyc_bind(d, T, d->cycw))
    {
        free(d->cycw); d->cycw = NULL;
        return 0;
    }
    if (d->nbufw < T - 1)
    {
        vfft_real **nb = (vfft_real **)vfft_plain_realloc(d->bufw, (size_t)(T - 1) * sizeof *nb);
        if (!nb)
            return 0;
        d->bufw = nb;
        for (t = d->nbufw; t < T - 1; t++)
        {
            d->bufw[t] = (vfft_real *)vfft_aligned_alloc(2 * d->plane * sizeof(vfft_real));
            if (!d->bufw[t])
            {
                d->nbufw = t;
                return 0;
            }
        }
        d->nbufw = T - 1;
    }
    return 1;
}

/*! Returns the cut of bands of the width wl, by the rule vfft_policy_il2d_wl_cut of
 *  il/planning/policy_il.h; -1 when the width cannot be used, and the plan then runs without
 *  bands. A width can be used when it divides N and the span of a later stage divides it:
 *  the width is given, and the cut follows from it. */
static int _ilnd_wl_cut(const vfft_ilcol_t *c, int wl)
{
    return vfft_policy_il2d_wl_cut(c->N, c->nst, c->L, wl);
}
//! Sets bands of the width wl on the pass; none for a Bluestein, natural order or a bad width.
static void _ilnd_apply_wl(vfft_ilcol_t *c, int wl)
{
    const int cut = (c->blu || c->nat) ? -1 : _ilnd_wl_cut(c, wl);
    c->wl = cut >= 0 ? wl : 0;
    c->cut = cut >= 0 ? cut : 0;
    c->tfuse = (cut >= 0 && wl > 0);
}
//! Sets the bands of axis 0 of the plan, in both of its passes.
static void _ilnd_set_wl(vfft_ilnd_t *d, int wl)
{
    _ilnd_apply_wl(&d->ax0, wl);
    d->ax0u.wl = d->ax0.wl;
    d->ax0u.cut = d->ax0.cut;
    d->ax0u.tfuse = d->ax0.tfuse;
}
/*! Builds the forward pass of axis 0 over planes in scrambled order (ax0u) from the chain of axis
 *  0: natural order, planes first, a chain of kernels. The pass is the transpose of the forward
 *  walk, which the natural lane-major batches run too (il/rank1/lm_batch_il.h). */
static void _ilnd_up_build(vfft_ilnd_t *d)
{
    const vfft_ilcol_t *c = &d->ax0;
    int s;
    d->upf = 0;
    if (!VFFT_POLICY_ILND_PLANES_FIRST || !d->nat || c->blu || c->tpc || c->rd0 || c->nst < 1)
        return;
    d->ax0u = *c;
    for (s = 0; s < c->nst - 1; s++)
        if (!(d->ax0u.b[s] = vfft_il2p_t2cp_col_fn(c->R[s])))
            return;
    d->ax0u.b[c->nst - 1] = c->f[c->nst - 1];
    memcpy(d->ax0u.tb, c->tf, sizeof c->tf);
    d->upf = 1;
}
/*! Builds the chain of one stage as a second axis 0 for the races, where the plan holds a chain of
 *  several stages and N[0] has a kernel. One stage leaves axis 0 in natural order, with one pass
 *  over the volume and no scratch. It loses where the N[0] rows of a column share the sets of the
 *  L1 and are more than its ways, so it is raced: on the whole volume, at the thread count of the
 *  plan. Without memory, or without the kernel, there is no second axis 0. */
static void _ilnd_alt_build(vfft_ilnd_t *d)
{
    _ilnd_ax0_t *a;
    vfft_ilcol_t *c;
    const char *nm[VFFT_IL2P_COL_MAXFORMS];
    if (!VFFT_POLICY_ILND_PLANES_FIRST || !d->nat || d->alt || d->ax0.blu || d->ax0.nst < 2)
        return;
    a = (_ilnd_ax0_t *)vfft_plain_calloc(1, sizeof *a);
    if (!a)
        return;
    c = &a->ax0;
    c->N = d->N[0];
    c->rn = d->plane;
    c->R[0] = d->N[0];
    c->nst = 1;
    if (!_il2d_resolve(c->R, 1, c->f, c->b) || _il2d_build_tables(c->N, 1, c->R, c->L, c->tf, c->tb))
    {
        free(a);
        return;
    }
    if (vfft_il2p_col_forms(c->R[0], 0, nm) > 1)
        (void)_il2d_race_forms(c->N, c->rn, c->R, 1, c->f, c->b, a->forms0, sizeof a->forms0, 0, 1, 0, 0);
    d->alt = a;
    d->alt_on = 0;
    _ilnd_ax0_use(d, 1);
    if (!_ilnd_nat_build(d))
    {
        _ilnd_ax0_use(d, 0);
        _ilnd_alt_free(d);
        return;
    }
    _ilnd_up_build(d);
    _ilnd_ax0_use(d, 0);
}
/*! Lists the candidate widths of the bands, as the 2D race of the band width does: 0 (no
 *  bands), the widths of the list that can be used, and the spans of the stages of the
 *  chain with which a band, w planes, stays in the L2. Returns the count. */
static int _ilnd_wl_pool(const vfft_ilcol_t *c, int *out, int max)
{
    int n = 0, p, s;
    out[n++] = 0;
    if (c->blu || c->nat)
        return n;
    for (p = 0; p < VFFT_IL2D_WL_LADDER_N && n < max; p++)
        if (_ilnd_wl_cut(c, VFFT_IL2D_WL_LADDER[p]) >= 0)
            out[n++] = VFFT_IL2D_WL_LADDER[p];
    for (s = 1; s < c->nst && n < max; s++)
    {
        const int w = c->L[s];
        int dup = 0, q;
        if (!vfft_policy_il2d_band_ok(c->N, c->nst, c->L, w))
            continue;
        if (!vfft_policy_fits_l2_lanes((size_t)w, c->rn))
            continue;
        for (q = 0; q < n; q++)
            if (out[q] == w)
                dup = 1;
        if (!dup)
            out[n++] = w;
    }
    return n;
}

/* The race of the chains of axis 0, for a volume that runs its planes first. The pool holds every
 * chain of N[0]. A chain is timed in place on the volume, in the passes in which the volume may
 * run it: the reversed walk over planes in scrambled order (ax0u), over whole stages and in
 * bands; and the strips through the scratch. The chain of one stage is not in this race: the
 * create races it on the whole volume (_ilnd_alt_build). First every chain runs in two passes,
 * the whole stages and strips of a middle width; then the chains near the best of them run in
 * all their passes.
 *
 * The threads. Where a threaded plan never runs on one thread (vfft_policy_ilnd_mt_serial_arm), every
 * candidate runs on the workers of the plan: the threads share the last cache and the memory, and
 * the chain and the strips that are fastest on one of them alone need not be fastest there. Where
 * the caches do not hold the volume, the strips are raced both ways: through the cache and past it. */

//! What the create tells that race beside its arguments, and what the race finds beside the chain.
static struct
{
    int T;      //!< the threads of every candidate
    int past;   //!< 1: the strips that store past the cache are candidates
    int sw, sp; //!< the fastest strips of the chain that won: their width, and 1 for past the cache; sw 0: none
} _ilnd_cr;     //!< the lock of the create guards it

//! One chain of that race, with its tables: c forward, u the reversed walk.
typedef struct { vfft_ilcol_t c, u; int *perm; } _ilnd_chain_t;
/*! One candidate: a chain in one pass. sw: the width of its strips, sp 1 when they store past the
 *  cache; sw 0: the reversed walk, with bands of wl. scr: a strip scratch and its staging for each
 *  worker, scr_n reals apart. ns: its time. */
typedef struct { const _ilnd_chain_t *h; vfft_real *z, *scr; size_t scr_n; int sw, sp, wl; double ns; char name[40]; } _ilnd_chain_arm_t;
//! The share of one worker of a candidate: the columns [lo, hi).
static void _ilnd_chain_range(const _ilnd_chain_arm_t *a, int tid, size_t lo, size_t hi)
{
    const vfft_ilcol_t *c = &a->h->c, *u = &a->h->u;
    if (a->sw)
    {
        const size_t sw = (size_t)a->sw;
        vfft_real *const scr = a->scr + (size_t)tid * a->scr_n, *const stage = a->sp ? scr + a->scr_n - _il2d_past_cap() : NULL;
        size_t k;
        for (k = lo; k < hi; k += sw)
            _il2d_col_pass_nat_strip(a->z, a->z, c->N, c->rn, k, hi - k < sw ? hi - k : sw, c->nst, c->R, c->L,
                                     c->f, c->tf, 0, a->h->perm, scr, /*ahead=*/0, stage);
        if (stage)
            _mm_sfence();
    }
    else
        _il2d_col_pass_range(a->z, a->z, u->N, u->rn, lo, hi, u->nst, u->R, u->L, u->b, u->tb, 1);
}
typedef struct { const _ilnd_chain_arm_t *a; int tid, team; } _ilnd_chain_arg_t;
static void _ilnd_chain_tramp(void *v)
{
    const _ilnd_chain_arg_t *g = (const _ilnd_chain_arg_t *)v;
    const size_t rn = g->a->h->c.rn;
    _ilnd_chain_range(g->a, g->tid, _il2d_lanes_cut(rn, g->team, g->tid), _il2d_lanes_cut(rn, g->team, g->tid + 1));
}
//! Runs the candidate, in place on the volume.
static void _ilnd_chain_arm_run(void *v)
{
    const _ilnd_chain_arm_t *a = (const _ilnd_chain_arm_t *)v;
    if (_ilnd_cr.T > 1)
    {
        _ilnd_chain_arg_t g[THREAD_POOL_MAX_DISPATCH];
        const int team = _il2d_lanes_team(a->h->c.rn, thread_pool_workers_for(_ilnd_cr.T));
        int t;
        if (team > 1)
        {
            for (t = 0; t < team; t++)
            {
                g[t].a = a;
                g[t].tid = t;
                g[t].team = team;
            }
            thread_pool_run(team, _ilnd_chain_tramp, g, sizeof g[0]);
            return;
        }
    }
    if (a->sw)
    {
        _ilnd_chain_range(a, 0, 0, a->h->c.rn);
        return;
    }
    {
        vfft_ilcol_t u = a->h->u;
        _ilnd_apply_wl(&u, a->wl);
        _il2d_col_exec(&u, a->z, a->z, 1);
    }
}
//! Frees the tables of the chains of that race.
static void _ilnd_chains_free(_ilnd_chain_t *h, int n)
{
    int i, s;
    for (i = 0; i < n; i++)
    {
        for (s = 0; s < h[i].c.nst; s++)
        {
            vfft_aligned_free(h[i].c.tf[s]);
            vfft_aligned_free(h[i].c.tb[s]);
        }
        free(h[i].perm);
    }
    free(h);
}
/*! Races the candidates of one round and writes the best time of every chain into best (1e300 for a
 *  chain without a candidate here). Heats of VFFT_RACE_MAX_ARMS at most. */
static void _ilnd_chain_round(_ilnd_chain_arm_t *a, int na, const _ilnd_chain_t *h, int rounds, double *best, const char *what)
{
    vfft_race_arm_t arms[VFFT_RACE_MAX_ARMS];
    double ns[VFFT_RACE_MAX_ARMS];
    int lo, i, reps;
    const int mt = _ilnd_cr.T > 1;
    if (na < 1)
        return;
    //! A sample runs a tenth of a millisecond or more; on several threads about one.
    reps = _il2d_race_reps_ns(_ilnd_chain_arm_run, &a[0], 0.0, mt ? VFFT_IL2D_MT_SAMPLE_NS : 1e5);
    for (lo = 0; lo < na; lo += VFFT_RACE_MAX_ARMS)
    {
        const int n = na - lo < VFFT_RACE_MAX_ARMS ? na - lo : VFFT_RACE_MAX_ARMS;
        const vfft_race_proto_t proto = { rounds, reps, VFFT_RACE_MIN, 1, mt ? 1 : 0, NULL, NULL, mt ? 0 : 1, mt ? 1 : 0 };
        for (i = 0; i < n; i++)
        {
            arms[i].name = a[lo + i].name;
            arms[i].run = _ilnd_chain_arm_run;
            arms[i].ctx = &a[lo + i];
        }
        vfft_race_run(&proto, arms, n, ns);
        for (i = 0; i < n; i++)
        {
            const int k = (int)(a[lo + i].h - h);
            a[lo + i].ns = ns[i];
            if (ns[i] < best[k])
                best[k] = ns[i];
        }
        if (getenv("VFFT_IL2D_LOG"))
        {
            fprintf(stderr, "[ilnd] chain race of axis 0 (%s, T=%d, %d reps):", what, _ilnd_cr.T, reps);
            for (i = 0; i < n; i++)
                fprintf(stderr, " %s=%.0f", a[lo + i].name, ns[i]);
            fprintf(stderr, "\n");
        }
    }
}
//! Adds one candidate to a round.
static void _ilnd_chain_arm(_ilnd_chain_arm_t *a, const _ilnd_chain_t *h, vfft_real *z, vfft_real *scr, size_t scr_n, int sw, int sp,
                            int wl)
{
    int s, off = 0;
    a->h = h; a->z = z; a->scr = scr; a->scr_n = scr_n; a->sw = sw; a->sp = sp; a->wl = wl;
    for (s = 0; s < h->c.nst && off < (int)sizeof a->name - 13; s++)
        off += snprintf(a->name + off, sizeof a->name - (size_t)off, "%s%d", s ? "." : "", h->c.R[s]);
    snprintf(a->name + off, sizeof a->name - (size_t)off, "/%s%d%s", sw ? "sw" : "wl", sw ? sw : wl, sp ? "p" : "");
}
/*! The race. Returns the index of the winner in the pool. Where no chain of several stages builds, that
 *  is the chain of one stage, which is not timed; -1 when the pool holds none either: the caller then
 *  has no chain. VFFT_IL2D_RACE_OOM, with a warning, without memory. */
static int _ilnd_chain_race(int N, size_t rn, int ncand, int (*cand)[8], const int *lens, double *best_ns)
{
    static const int SW[] = { 16, 32, 64, 128, 256, 512, 1024, 2048 };
    enum { KEEP = 8 };
    const int T = _ilnd_cr.T > 1 ? _ilnd_cr.T : 1;
    _ilnd_chain_t *h = (_ilnd_chain_t *)vfft_plain_calloc((size_t)(ncand > 0 ? ncand : 1), sizeof *h);
    int *ix = (int *)vfft_plain_malloc((size_t)(ncand > 0 ? ncand : 1) * sizeof *ix);
    double *best = (double *)vfft_plain_malloc((size_t)(ncand > 0 ? ncand : 1) * sizeof *best);
    _ilnd_chain_arm_t *a = (_ilnd_chain_arm_t *)vfft_plain_malloc((size_t)(3 * (ncand > 0 ? ncand : 1) + KEEP * 32) * sizeof *a);
    vfft_real *z = NULL, *scr = NULL;
    int sws[8], nsw = 0, n = 0, na = 0, i, k, win = -1, one = -1, sp;
    size_t q, scr_n = 0;
    _ilnd_cr.sw = _ilnd_cr.sp = 0;
    if (!h || !ix || !best || !a)
        goto oom;
    for (i = 0; i < 8; i++)
        if ((size_t)SW[i] <= rn && vfft_policy_fits_l2_lanes((size_t)N, (size_t)SW[i]))
            sws[nsw++] = SW[i];
    z = (vfft_real *)vfft_aligned_alloc(2 * (size_t)N * rn * sizeof(vfft_real));
    if (nsw) //! whole pages, so that two workers meet in one at most
        scr_n = (2 * (size_t)N * _il2d_scr_cap((size_t)sws[nsw - 1]) + _il2d_past_cap() + 1023) & ~(size_t)1023;
    scr = nsw ? (vfft_real *)vfft_aligned_alloc((size_t)T * scr_n * sizeof(vfft_real)) : NULL;
    if (!z || (nsw && !scr))
        goto oom;
    for (q = 0; q < 2 * (size_t)N * rn; q++)
        z[q] = 1.0 + 1e-6 * (double)(q & 1023);
    for (i = 0; i < ncand; i++)
    {
        _ilnd_chain_t *const e = &h[n];
        int s, ok = 1;
        if (lens[i] < 2)
        {
            one = i;
            continue;
        }
        memset(e, 0, sizeof *e);
        e->c.N = N;
        e->c.rn = rn;
        memcpy(e->c.R, cand[i], sizeof e->c.R);
        if (!_il2d_resolve(e->c.R, lens[i], e->c.f, e->c.b))
            continue;
        if (_il2d_build_tables(N, lens[i], e->c.R, e->c.L, e->c.tf, e->c.tb))
            goto oom;
        e->c.nst = lens[i];
        ix[n++] = i; //! from here on its tables are freed with the others
        e->perm = _il2d_nat_perm(e->c.R, e->c.nst, N);
        e->u = e->c;
        for (s = 0; s < e->c.nst - 1; s++)
            if (!(e->u.b[s] = vfft_il2p_t2cp_col_fn(e->c.R[s])))
                ok = 0;
        e->u.b[e->c.nst - 1] = e->c.f[e->c.nst - 1];
        memcpy(e->u.tb, e->c.tf, sizeof e->c.tf);
        if (ok)
            _ilnd_chain_arm(&a[na++], e, z, scr, scr_n, 0, 0, 0);
        for (sp = 0; e->perm && nsw && sp <= _ilnd_cr.past; sp++)
            _ilnd_chain_arm(&a[na++], e, z, scr, scr_n, sws[nsw / 2], sp, 0);
    }
    for (i = 0; i < n; i++)
        best[i] = 1e300;
    _ilnd_chain_round(a, na, h, 2, best, "first round");
    /* The second round: the chains within a third of the best time, eight at most, in all their
     * passes. It settles the strips too where only this race times them: on several threads, and
     * past the cache. */
    if (n > 1 || (n > 0 && (T > 1 || _ilnd_cr.past)))
    {
        int keep[KEEP], nk = 0;
        double lim = 1e300;
        for (i = 0; i < n; i++)
            if (best[i] < lim)
                lim = best[i];
        lim *= 4.0 / 3.0;
        for (k = 0; k < KEEP; k++)
        {
            int b = -1, j, seen;
            for (i = 0; i < n; i++)
            {
                for (seen = 0, j = 0; j < nk; j++)
                    seen |= keep[j] == i;
                if (!seen && best[i] <= lim && (b < 0 || best[i] < best[b]))
                    b = i;
            }
            if (b < 0)
                break;
            keep[nk++] = b;
        }
        if (nk > 1 || T > 1 || _ilnd_cr.past)
        {
            na = 0;
            for (k = 0; k < nk; k++)
            {
                const _ilnd_chain_t *const e = &h[keep[k]];
                int wls[14], nwl = T > 1 ? (wls[0] = 0, 1) : _ilnd_wl_pool(&e->u, wls, 14), up = 1, s;
                for (s = 0; s < e->c.nst; s++)
                    up &= e->u.b[s] != NULL;
                for (i = 0; up && i < nwl; i++)
                    _ilnd_chain_arm(&a[na++], e, z, scr, scr_n, 0, 0, wls[i]);
                for (i = 0; e->perm && i < nsw; i++)
                    for (sp = 0; sp <= _ilnd_cr.past; sp++)
                        _ilnd_chain_arm(&a[na++], e, z, scr, scr_n, sws[i], sp, 0);
            }
            for (i = 0; i < n; i++)
                best[i] = 1e300;
            _ilnd_chain_round(a, na, h, 5, best, "second round");
        }
    }
    for (i = 0; i < n; i++)
        if (best[i] < 1e300 && (win < 0 || best[i] < best[win]))
            win = i;
    if (win >= 0)
    {
        double b_ns = 1e300;
        for (i = 0; i < na; i++) //! the fastest strips of that chain
            if (a[i].h == &h[win] && a[i].sw && a[i].ns < b_ns)
            {
                b_ns = a[i].ns;
                _ilnd_cr.sw = a[i].sw;
                _ilnd_cr.sp = a[i].sp;
            }
        *best_ns = best[win];
        win = ix[win];
    }
    else if (one >= 0)
    {
        //! The pool holds the chain of one stage alone. Its time is not measured here.
        *best_ns = 1.0;
        win = one;
    }
    _ilnd_chains_free(h, n);
    free(ix); free(best); free(a);
    vfft_aligned_free(z);
    vfft_aligned_free(scr);
    return win;
oom:
    if (h)
        _ilnd_chains_free(h, n);
    free(ix); free(best); free(a);
    vfft_aligned_free(z);
    vfft_aligned_free(scr);
    _vfft_warn("vfft_create: axis 0 of %dx%zu: out of memory (measuring its chains needs %.1f MB)", N, rn,
               2.0 * (double)N * (double)rn * sizeof(vfft_real) / 1048576.0);
    return VFFT_IL2D_RACE_OOM;
}

//! The builders of the two structures.

//! Builds structure 1: the child plan of a plane, on a private store. Returns 1 when it exists.
static int _ilnd_build_child(vfft_ilnd_t *d, struct vfft_wisdom_s *W, const vfft_cfg_t *cfg,
                             const vw2_ilcol_key_t *key0)
{
    vfft_cfg_t cc;
    if (d->child)
        return 1;
    //! The private store of the child, filled from the plane_ tokens on the row of this plan.
    if (!d->childS)
    {
        vw2_key_t pk;
        vw2__ilcol_key(key0, &pk);
        d->childS = vfft_child_store_for(W ? &W->vw2 : NULL, &pk, "plane_");
        if (!d->childS)
            return 0;
    }
    memset(&cc, 0, sizeof cc);
    cc.transform = VFFT_C2C;
    cc.placement = d->nat ? VFFT_OUTOFPLACE : VFFT_INPLACE; //! natural: the planes are moved
    cc.rigor = cfg->rigor;
    _ilnd_child_shape(d, &cc);
    cc.howmany = 1;
    cc.order = cfg->order;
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
        const size_t again = _il2d_part_again;
        if (!prev && _il2d_shortlist_on(W))
        {
            _il2d_sl_root = W;
            _il2d_sl_root_cfg = cfg;
        }
        //! A plane of a volume: how its last stage stores its finished rows depends on all of them.
        _il2d_part_planes *= (size_t)d->N[0];
        _il2d_part_again = VFFT_POLICY_ILND_PLANES_FIRST ? (size_t)d->N[0] : 0;
        d->child = (struct vfft_plan_s *)_vfft_create_cfg(&cc);
        _il2d_part_planes /= (size_t)d->N[0];
        _il2d_part_again = again;
        _il2d_sl_root = prev;
        _il2d_sl_root_cfg = prevc;
    }
    return d->child != NULL;
}

/*! Builds structure 2: the column pass of axis 1, with its chain raced for this plan, and the
 *  1D row plan on a private store. Returns 1 when it exists. */
static int _ilnd_build_flat(vfft_ilnd_t *d, struct vfft_wisdom_s *W,
                            const vfft_cfg_t *cfg, const vw2_ilcol_key_t *key0)
{
    vw2_ilcol_key_t key1 = *key0;
    vfft_cfg_t rc;
    int bwl, btf, bro, bcmt, bcmtt, bblu;
    if (d->row)
        return 1;
#ifdef VFFT_FLOAT
    if (vfft_policy_il2d_turned(d->N[1]))
        return 0; //! no chain, and the turned pass is for the first axis of a plan: the child plan has it
#endif
    key1.axis = 1;
    if (!_il2d_col_build(W, cfg, &key1, d->N[1], (size_t)d->N[2],
                         vfft_policy_rankn_axis_nat(3, 1, key1.ord), &d->ax1,
                         d->forms1, sizeof d->forms1, &bwl, &btf, &bro, &bcmt, &bcmtt, &bblu, NULL))
        return 0;
    //! The private store of the row plan, filled from the rp_ tokens on the row of this plan.
    if (!d->rowS)
    {
        vw2_key_t pk;
        vw2__ilcol_key(key0, &pk);
        d->rowS = vfft_child_store_for(W ? &W->vw2 : NULL, &pk, "rp_");
        if (!d->rowS)
        {
            _il2d_col_free(&d->ax1);
            return 0;
        }
    }
    memset(&rc, 0, sizeof rc);
    rc.transform = VFFT_C2C;
    rc.placement = VFFT_INPLACE;
    rc.rigor = cfg->rigor;
    rc.dims = 1;
    rc.n[0] = d->N[2];
    rc.howmany = 1;
    rc.order = VFI_ORDER_NATURAL;
    rc.layout = VFI_LAYOUT_IL;
    rc.nthreads = 1;
    rc.wisdom = (vfft_wisdom *)d->rowS;
    rc.wisdom_write = 0;
    /* As for the child: without it, a create that recalibrates would race this plan again,
     * and still read the row plan from its stored rows. */
    rc.recalibrate = cfg->recalibrate;
    //! The race of the row plan is shared by every plan with this row length.
    d->row = _il2d_child_create(W, cfg, &rc, &d->rowS, NULL);
    if (!d->row)
    {
        _il2d_col_free(&d->ax1);
        return 0;
    }
    /* The row kernel, where a row fits its registers and no race is needed, as in 2D
     * (vfft_policy_il2d_row_fixed). */
    if (VFFT_POLICY_IL_ND_EXEC && d->N[2] <= VFFT_POLICY_IL2D_ROW_WHOLE_MAX && vfft_il_row_fn(d->N[2], 0) &&
        vfft_il_row_fn(d->N[2], 1))
    {
        d->rowk[0] = vfft_il_row_fn(d->N[2], 0);
        d->rowk[1] = vfft_il_row_fn(d->N[2], 1);
    }
    return 1;
}

/* The race of the structure and the width on one thread: the whole forward transform, in the
 * placement of the plan, on aligned buffers (in place, zo is z). Every pair is a candidate of
 * one race. Why the placement of the plan: a race in the other placement records the winner
 * of the other placement, and the two can differ. */

//! One candidate of that race: a structure, a band width, a form and a strip width.
typedef struct { vfft_ilnd_t *d; vfft_real *z; vfft_real *zo; int arm; int wl; int nf; int sw; int one; char name[24]; } _ilnd_arm_ctx_t;
//! Runs the candidate: sets its choices on the plan, and runs the serial execute.
static void _ilnd_arm_run(void *v)
{
    _ilnd_arm_ctx_t *c = (_ilnd_arm_ctx_t *)v;
    _ilnd_ax0_use(c->d, c->one);
    c->d->arm = c->arm;
    c->d->nf = c->nf;
    c->d->nsw = c->sw;
    _ilnd_set_wl(c->d, c->wl);
    _ilnd_execute_st(c->d, VFFT_FORWARD, c->z, c->zo);
}

/* The threaded race, at the thread count of the plan: serial (with the structure of one
 * thread) against every pair of a partition and a structure that can run threaded. Each
 * candidate runs the whole forward transform through the code that the execute runs. */

//! One candidate of the threaded race; ok falls to 0 when it could not run threaded.
typedef struct { vfft_ilnd_t *d; vfft_real *z; vfft_real *zo; int mt; int arm; int nf; int ptw; int ok; int one; char name[36]; } _ilnd_mt_ctx_t;
//! Runs the candidate.
static void _ilnd_mt_arm_run(void *v)
{
    _ilnd_mt_ctx_t *c = (_ilnd_mt_ctx_t *)v;
    _ilnd_ax0_use(c->d, c->one);
    c->d->arm = c->arm;
    c->d->nf = c->nf;
    c->d->ptw = c->ptw;
    if (c->mt == 0)
    {
        _ilnd_execute_st(c->d, VFFT_FORWARD, c->z, c->zo);
        return;
    }
    c->d->mt = c->mt;
    if (c->ok && !_ilnd_execute_mt(c->d, VFFT_FORWARD, c->z, c->zo))
        c->ok = 0; //! this candidate cannot run threaded here
}
/*!
 * @brief Races the threading of the plan. Without a winner, or without memory for the
 *        buffers, the outputs say serial, with s0 and nf0.
 *
 * @param d         the plan
 * @param s0        the structure that won on one thread
 * @param nf0       the form of natural order that won on one thread
 * @param strip_ok  1 when the strip form can run threaded
 * @param hw        the half plane team; 0 when there is none
 * @param mt_out    receives the partition: 0 serial, 2 by planes
 * @param arm_out   receives the structure
 * @param nf_out    receives the form of natural order
 * @param ptw_out   receives the plane team; 0 is the full team
 * @param one_io    the axis 0 that won on one thread (alt_on); receives that of the winner
 */
static void _ilnd_mt_race(vfft_ilnd_t *d, const int s0, const int nf0, const int strip_ok,
                          const int hw, int *mt_out, int *arm_out, int *nf_out, int *ptw_out, int *one_io)
{
    const size_t T = (size_t)d->N[0] * d->plane;
    //! The buffers, in the placement of the plan: in place, zo is z.
    vfft_real *z = (vfft_real *)vfft_aligned_alloc(2 * T * sizeof(vfft_real));
    vfft_real *zo = d->ip ? z : (vfft_real *)vfft_aligned_alloc(2 * T * sizeof(vfft_real));
    /* Serial (small volumes only); for each structure the full team and the half team; and that for
     * each form that threads: the strips, the cycles of the chain (where the planes run first), and
     * the axis 0 of one stage: 13 at most. */
    _ilnd_mt_ctx_t cx[13];
    vfft_race_arm_t arms[13];
    double ns[13];
    const int one0 = *one_io;
    int na = 0, a, best = -1, st, v, reps, rounds, hcyc[2] = { 0, 0 };
    const size_t cb = T * VFFT_CX_BYTES;
    const int serial_ok = vfft_policy_ilnd_mt_serial_arm(cb > (size_t)0x7fffffff ? 0x7fffffffL : (long)cb);
    size_t i;
    for (a = 0; a < 13; a++)
        ns[a] = 1e300;
    //! The candidates of the half team in the cycle form need its cycles bound; its strips do not.
    for (v = d->alt ? 1 : 0; v >= 0; v--)
    {
        _ilnd_ax0_use(d, v);
        hcyc[v] = hw > 0 && (!d->nat || _ilnd_nat_bind_team(d, hw));
    }
    _ilnd_ax0_use(d, one0);
    *mt_out = 0;
    *arm_out = s0;
    *nf_out = nf0;
    *ptw_out = 0;
    if (!z || !zo)
    {
        if (zo && zo != z) vfft_aligned_free(zo);
        if (z) vfft_aligned_free(z);
        return;
    }
    d->nf = nf0;
    for (i = 0; i < 2 * T; i++)
        z[i] = 1.0 + 1e-6 * (double)(i & 1023);
    /* The repeats, from one serial timing: every sample runs about 20 ms of serial work or
     * more, so that the steady state of a threaded candidate is what is timed. */
    {
        double t0;
        d->arm = s0;
        _ilnd_execute_st(d, VFFT_FORWARD, z, zo);
        t0 = vfft_now_ns();
        _ilnd_execute_st(d, VFFT_FORWARD, z, zo);
        t0 = vfft_now_ns() - t0;
        reps = (int)(20e6 / (t0 > 1.0 ? t0 : 1.0));
        if (reps < 4) reps = 4;
        if (reps > 256) reps = 256;
        /* The rounds: 48 timed executes or more for each candidate, over 3 to 15 rounds. The
         * sample of a small volume holds many executes, and 3 rounds are enough. The sample of
         * a large one holds 4, and a few rounds of so few executes cannot tell apart two
         * candidates that differ by 5 to 10 %: the race would often record the slower one. */
        rounds = (48 + reps - 1) / reps;
        if (rounds < 3) rounds = 3;
        if (rounds > 15) rounds = 15;
    }
#define ILND_ARM(MT, ARM, NF, PTW, ONE, NAME) do { \
        cx[na].d = d; cx[na].z = z; cx[na].zo = zo; cx[na].mt = (MT); cx[na].arm = (ARM); cx[na].nf = (NF); \
        cx[na].ptw = (PTW); cx[na].ok = 1; cx[na].one = (ONE); \
        snprintf(cx[na].name, sizeof cx[na].name, "%s/%s%s", NAME, (ARM) == 1 ? "child" : "flat", \
                 (NF) == 2 ? "/strip" : (ONE) ? "/one" : ""); \
        if (PTW) snprintf(cx[na].name + strlen(cx[na].name), sizeof cx[na].name - strlen(cx[na].name), "/pt%d", (PTW)); \
        arms[na].name = cx[na].name; arms[na].run = _ilnd_mt_arm_run; arms[na].ctx = &cx[na]; na++; \
    } while (0)
    /* The candidates. The partition is by planes: by bands is not raced, because it rarely
     * wins. Serial is raced on a small volume only (vfft_policy_ilnd_mt_serial_arm in
     * il/planning/policy_il.h). Natural order threads in the strip form wherever axis 0
     * permutes (strip_ok), and in the cycle form only where it does not, or where the planes run
     * first: axis 0 then takes the planes in their scrambled places, and no plane moves after it.
     * Both structures are always raced: which of them wins threaded does not follow from one
     * thread; nor does the axis 0 of one stage. The half plane team runs beside the full one
     * wherever it exists (_ilnd_half_team). */
    if (serial_ok)
        ILND_ARM(0, s0, nf0, 0, one0, "serial");
    for (st = 1; st <= 2; st++)
    {
        const int have = (st == 1) ? (d->child != NULL && d->wn1 > 0) : (d->row != NULL && d->wn2 > 0);
        if (!have)
            continue;
        if (strip_ok)
        {
            ILND_ARM(2, st, 2, 0, 0, "plane");
            if (hw > 0)
                ILND_ARM(2, st, 2, hw, 0, "plane");
        }
        if (!strip_ok || (VFFT_POLICY_ILND_PLANES_FIRST && d->nat))
        {
            ILND_ARM(2, st, 1, 0, 0, "plane");
            if (hcyc[0])
                ILND_ARM(2, st, 1, hw, 0, "plane");
        }
        if (d->alt)
        {
            ILND_ARM(2, st, 1, 0, 1, "plane");
            if (hcyc[1])
                ILND_ARM(2, st, 1, hw, 1, "plane");
        }
    }
#undef ILND_ARM
    {
        //! Threaded candidates: two untimed passes first, and no pause.
        const vfft_race_proto_t proto = { rounds, reps, VFFT_RACE_MIN, 1, 2, NULL, NULL, 0 };
        vfft_race_run(&proto, arms, na, ns);
    }
    for (a = 0; a < na; a++)
        if (cx[a].ok && (best < 0 || ns[a] < ns[best]))
            best = a;
    /* best < 0: no candidate ran threaded, and serial was not raced. The plan then stays
     * serial: the outputs keep their first values. */
    if (best >= 0)
    {
        *mt_out = cx[best].mt;
        *arm_out = cx[best].arm;
        *nf_out = cx[best].nf;
        *ptw_out = cx[best].mt == 2 ? cx[best].ptw : 0;
        *one_io = cx[best].one;
    }
    _ilnd_ax0_use(d, *one_io);
    if (zo != z) vfft_aligned_free(zo);
    vfft_aligned_free(z);
    if (getenv("VFFT_IL2D_LOG"))
    {
        char shq[96];
        fprintf(stderr, "[ilnd] %s%s: MT race T=%d reps=%d rounds=%d", _ilnd_shape(d->N, d->rank, shq, sizeof shq),
                d->nat ? " nat" : "", d->mt_t, reps, rounds);
        for (a = 0; a < na; a++)
            fprintf(stderr, " %s=%.0f%s", cx[a].name, ns[a], cx[a].ok ? "" : "(no engage)");
        fprintf(stderr, " -> %s/%s%s", *mt_out == 0 ? "serial" : *mt_out == 1 ? "band" : "plane",
                *arm_out == 1 ? "child" : "flat", *nf_out == 2 ? "/strip" : *one_io ? "/one" : "");
        if (*ptw_out) fprintf(stderr, "/pt%d", *ptw_out);
        fprintf(stderr, "\n");
    }
}

//! Tells whether the environment names another form of the plan, which then stays.
static int _ilnd_srow_pinned_off(void)
{
    static const char *const other[] = { "VFFT_ILND_ARM", "VFFT_ILND_WL", "VFFT_ILND_NF", "VFFT_ILND_SW",
                                         "VFFT_ILND_MT",  "VFFT_ILND_PT", "VFFT_IL2D_CHAIN" };
    size_t i;
    for (i = 0; i < sizeof other / sizeof other[0]; i++)
        if (vfft_dev_switch(other[i]))
            return 1;
    return 0;
}
/*!
 * @brief Settles whether the plan runs the walk of planes along its first axis: by the environment,
 *        by its row, or by the race of il/rank2/il2d_srow.h, which it records (srow=). The last
 *        choice of the create.
 *
 * The walk takes the structure that the plan has, and its clones where it threads. The plan that
 * runs it frees what only the other forms use: the buffers of the cycles, the scratches of the
 * strips and the batch plan of the block phase.
 *
 * After a failed allocation of the create nothing is raced: a form, or a clone for it, may be missing
 * for want of memory only. The walk that the row names runs, and the row stays as it is.
 *
 * @param d     the plan, complete with the form that it has
 * @param W     the wisdom bundle
 * @param cfg   the request
 * @param key0  the key of the row of the plan
 */
static void _ilnd_srow_settle(vfft_ilnd_t *d, struct vfft_wisdom_s *W, const vfft_cfg_t *cfg, const vw2_ilcol_key_t *key0)
{
    const char *const e = vfft_dev_switch("VFFT_ILND_SROW"), *t = e;
    const int store = W && !W->vw2_off_2d;
    struct vfft_plan_s *h;
    vfft_il2d_srow_t *w = NULL;
    char shp[96], tok[64];
    if (!VFFT_POLICY_IL2D_SROW || !d->nat || d->ax0.blu || (!e && (!store || _ilnd_srow_pinned_off())))
        return;
    if (d->plane > (size_t)INT_MAX)
        return; //! the walk counts the row of its plane in an int
    if (!e)
        t = cfg->recalibrate ? NULL : vw2_ilnd_tok_gets(&W->vw2, key0, "srow");
    if (t && !strcmp(t, "0"))
        return; //! another form is faster
    if (t) //! a copy: the create of the clones below may move the rows of the store
    {
        snprintf(tok, sizeof tok, "%s", t);
        t = tok;
    }
    h = (struct vfft_plan_s *)vfft_plain_calloc(1, sizeof *h);
    if (!h)
        return;
    _ilnd_shape(d->N, d->rank, shp, sizeof shp);
    h->transform = VFFT_C2C;
    h->placement = cfg->placement;
    h->layout = (int)cfg->layout;
    h->N = d->N[0];
    h->N2 = (int)d->plane;
    h->K = 1;
    h->nthreads = 1;
    h->ilnd = d;
    d->as2d = h;
    if (d->mt_t > 1) //! a clone of the structure for each worker
    {
        const int n = _ilnd_build_clones(d, cfg, d->mt_t, d->arm);
        if (n > 0)
        {
            h->il2d_cskw_n = n;
            h->nthreads = d->mt_t;
        }
    }
    if (t)
        w = _il2d_srow_parse(h, t);
    if (e && !w)
        _vfft_warn("VFFT_ILND_SROW=\"%s\" does not run at %s, T=%d -- ignored", e, shp, h->nthreads);
    if (!e && !w && !vfft_alloc_failed() && !vfft_replay_refuse("the walk of the row c2c n=%s T=%d: the row holds no choice that runs (srow=)", shp, d->mt_t))
    {
        char text[64];
        w = _il2d_srow_race(h, text, sizeof text);
        if (text[0])
        {
            (void)vw2_ilcol_row_ensure(&W->vw2, key0, d->ax0.R, d->ax0.nst);
            if (vw2_ilnd_tok_sets(&W->vw2, key0, "srow", text))
                _vw2_persist(W, cfg);
        }
    }
    h->il2d_srow = w;
    if (w)
    {
        d->mt = w->mt && h->nthreads > 1 ? 2 : 0;
        d->ptw = 0;
        if (d->bq)
        {
            vfft_destroy((vfft_plan)d->bq);
            d->bq = NULL;
        }
        _ilnd_free_cycles(d);
        _ilnd_free_strips(d);
    }
    else
        _ilnd_as2d_free(d);
    if (d->mt == 0)
        _ilnd_free_clones(d, d->arm);
}

/* The create: complex, rank 3 to 7, either placement; every order at rank 3, and natural order
 * above it. Every NULL comes with a warning that gives the reason, as vfft_create promises. */

//! Warns that memory ran out for `what`, frees the state, and returns NULL.
static vfft_plan _ilnd_oom(vfft_ilnd_t *d, const vfft_cfg_t *cfg, const char *what)
{
    char sh[96];
    _vfft_warn("vfft_create: %dD INTERLEAVED C2C %s: out of memory (%s)",
               cfg->dims, _ilnd_shape(cfg->n, cfg->dims, sh, sizeof sh), what);
    if (d) vfft_ilnd_destroy(d);
    return NULL;
}
/*! Creates the plan of a complex transform of rank 3 to 7. The choices are settled in this
 *  order: the chain of axis 0; then the structure, the band width and the form of natural
 *  order, in one race on one thread; then the threading, at the thread count of the plan; then
 *  whether the walk of planes takes the place of all that (_ilnd_srow_settle).
 *  Each choice is set by hand (an environment variable), else read from the row, else
 *  raced. Returns NULL, with a warning, when the request is refused or memory runs out. */
static vfft_plan _vfft_create_fftnd_il(const vfft_cfg_t *cfg,
                                       struct vfft_wisdom_s *W,
                                       size_t K)
{
    const int rank = cfg->dims;
    const int N1 = cfg->n[0], N2 = cfg->n[1], N3 = cfg->n[2];
    const int nat = (vfft_policy_ord_rankn(cfg) == VW2_ORD_NAT);
    char shp[96]; //! the shape for the messages: N1xN2x...xNr
    vfft_ilnd_t *d;
    struct vfft_plan_s *h;
    vw2_ilcol_key_t key0;
    int bwl, btf, bro, bcmt, bcmtt, bblu;
    int sarm[2], nsarm = 0, wls[16], nwl = 0;
    //! Each _src tells where a choice came from: 1 by hand, 2 the row, 3 a race, 4 the only one.
    int arm = 0, wl = 0, s_src = 0, wl_src = 0, mt_src = 0;
    int mts = 0; //! the structure of the threaded plan
    //! The form of natural order (1 cycles, 2 strips), and then the strip widths.
    int nfc[2], nnf = 0, nf = 1, mtf = 1, nf_src = 0, nf_raced = 0, nf_only = 0;
    int sws[8], nsw = 0, sw = 0, maxsw = 0, sw_best = 0, tot = 0;
    int a0;      //! 1: axis 0 was built
    int one = 0; //! the axis 0 that won on one thread: 1 the chain of one stage (_ilnd_alt_build)
    int cr_sw = 0; //! the width of the strips that the race of the chains found on several threads; 0: none
    const int usable_w = (W && !W->vw2_off_2d);
    const int nthr = _vfft_plan_threads(cfg);
    //! Set by hand, and then never recorded: the structure, the band width, the threading.
    const char *pin = vfft_dev_switch("VFFT_ILND_ARM");
    const char *wpin = vfft_dev_switch("VFFT_ILND_WL");
    const char *mpin = vfft_dev_switch("VFFT_ILND_MT");
    const char *ptpin = vfft_dev_switch("VFFT_ILND_PT"); //! with VFFT_ILND_MT=2: the plane team
    /* In place, the same walks run: every pass accepts src == dst. Axis 0 goes from src to dst;
     * the bands and the structure run in place; the strips work column by column; and the walk
     * of natural order is in place by its nature. In double one row serves both placements, so
     * the output has the bits of the plan out of place; in float each placement has a row and
     * races of its own (VFFT_POLICY_IL_ND_IP_ROWS). */
    if (rank < 3 || rank > 7)
    {
        _vfft_warn("vfft_create: the rank-N INTERLEAVED c2c tier serves ranks 3 to 7 (got rank %d)", rank);
        return NULL;
    }
    _ilnd_shape(cfg->n, rank, shp, sizeof shp);
    if (cfg->transform != VFFT_C2C || K != 1)
    {
        _vfft_warn("vfft_create: %dD INTERLEAVED serves C2C one transform per plan, either placement, "
                   "every order at rank 3 and natural order above it (a batch of howmany >= 2 as contiguous "
                   "transforms, VFFT_BATCH_DEFAULT or VFFT_BATCH_CONTIGUOUS, runs through the queue over this "
                   "plan; lane-major when named through its own door), every dim >= 2 "
                   "(got %s, howmany=%zu, %s); real has its own tier at rank 3",
                   rank, _vfft_tname(cfg->transform), K, shp);
        return NULL;
    }
    {
        int i;
        for (i = 0; i < rank; i++)
            if (cfg->n[i] < 2)
            {
                _vfft_warn("vfft_create: %dD INTERLEAVED c2c needs every dim >= 2 (got %s)", rank, shp);
                return NULL;
            }
    }
    //! Above rank 3, natural order only: the scrambled form is not built there (vfft_policy_scr_ok).
    if (!nat && !vfft_policy_scr_ok(cfg))
    {
        _vfft_warn("vfft_create: %dD INTERLEAVED c2c %s serves natural order only (VFFT_ORDER_NATURAL, the "
                   "default); VFFT_ORDER_SCRAMBLED is served up to rank 3", rank, shp);
        return NULL;
    }
    d = (vfft_ilnd_t *)vfft_plain_calloc(1, sizeof *d);
    if (!d)
        return _ilnd_oom(NULL, cfg, "the tier descriptor");
    d->rank = rank;
    //! The extents, and the block behind one index of axis 0 (vfft_create checked the product).
    {
        int i;
        d->plane = 1;
        for (i = 0; i < rank; i++)
        {
            d->N[i] = cfg->n[i];
            if (i > 0)
                d->plane *= (size_t)cfg->n[i];
        }
    }
    d->mt_t = nthr;
    d->nat = nat;
    d->ip = (cfg->placement == VFFT_INPLACE);
    /* The context for the chain of a Bluestein, which the builder of a column pass reads during
     * this create. The hook is set too: without it, the chain of M of a prime axis would
     * depend on whether a 2D create ran earlier in the process. */
    _il2d_blu_ctx.W = W;
    _il2d_blu_ctx.cfg = cfg;
    _il2d_blu_chain_hook = _il2d_blu_m_chain;
    /* Axis 0, with the tokens of the row of this plan. The order of the row is that of the plan:
     * SCRAMBLED is the scrambled row; NATURAL and, for the interleaved layout, DEFAULT are the
     * natural row (il/planning/policy_il.h). The descriptor of axis 0 is built scrambled in
     * both: natural order is made by the walk of the planes or by the strips of this file,
     * never by the column pass of the descriptor. */
    //! Zeroed whole: a key with a field left unset (ip, lm, q) names another row.
    memset(&key0, 0, sizeof key0);
    key0.rank = rank; key0.n0 = N1; key0.n1 = N2; key0.n2 = N3;
    //! Rank 4 to 7: the extents after the third.
    {
        int i;
        for (i = 3; i < rank; i++)
            key0.nx[i - 3] = cfg->n[i];
    }
    key0.ord = nat ? VW2_ORD_NAT : VW2_ORD_SCR; key0.axis = 0; key0.real = 0;
    key0.nthreads = nthr; //! the row of this thread count
    key0.ip = VFFT_POLICY_IL_ND_IP_ROWS && cfg->placement == VFFT_INPLACE; //! and, in float, of this placement
    _il2d_vol_chain_hook = VFFT_POLICY_ILND_PLANES_FIRST && nat ? _ilnd_chain_race : NULL;
    _ilnd_cr.T = 1;
    _ilnd_cr.past = _ilnd_cr.sw = _ilnd_cr.sp = 0;
    if (_il2d_vol_chain_hook)
    {
        const size_t vb = (size_t)N1 * d->plane * VFFT_CX_BYTES;
        if (nthr > 1 && !vfft_policy_ilnd_mt_serial_arm(vb > (size_t)0x7fffffff ? 0x7fffffffL : (long)vb))
            _ilnd_cr.T = nthr;
        _ilnd_cr.past = VFFT_POLICY_IL_PAST && !vfft_policy_il2d_part_rows_cached(N2, (long long)(d->plane / (size_t)N2),
                                                                                  _il2d_part_planes * (size_t)N1, (size_t)N1);
    }
    a0 = _il2d_col_build(W, cfg, &key0, N1, d->plane,
                         vfft_policy_rankn_axis_nat(rank, 0, key0.ord), &d->ax0,
                         d->forms0, sizeof d->forms0, &bwl, &btf, &bro, &bcmt, &bcmtt, &bblu, NULL);
    _il2d_vol_chain_hook = NULL;
    if (!a0)
    {
        free(d);
        return NULL;
    }
    //! The strips that the race of the chains found; a child plan of this file races its own later.
    cr_sw = _ilnd_cr.T > 1 ? _ilnd_cr.sw : 0;
    d->nsp = _ilnd_cr.sp;
    if (nat && !_ilnd_nat_build(d))
        return _ilnd_oom(d, cfg, "the natural-order permutation tables");
    _ilnd_up_build(d);
    /* The candidate structures: set by hand (never recorded), else the row (s=), else both.
     * Above rank 3 the structure is the child alone, a plan of this file one rank lower. */
    if (rank > 3)
    {
        sarm[nsarm++] = 1;
        s_src = 4;
    }
    else if (pin && (atoi(pin) == 1 || atoi(pin) == 2))
    {
        sarm[nsarm++] = atoi(pin);
        s_src = 1;
    }
    else if (usable_w && !cfg->recalibrate && (arm = vw2_ilnd_arm_lookup(&W->vw2, &key0)) > 0)
    {
        sarm[nsarm++] = arm;
        s_src = 2;
    }
    else
    {
        sarm[nsarm++] = 1;
        sarm[nsarm++] = 2;
    }
    //! The candidate band widths: set by hand, else the row (wl=), else the list of _ilnd_wl_pool.
    if (wpin)
    {
        const int w = atoi(wpin);
        if (w > 0 && _ilnd_wl_cut(&d->ax0, w) < 0)
            _vfft_warn("VFFT_ILND_WL=%d illegal at %s (needs wl | N1 and a stage "
                       "with L_s | wl) — unbanded", w, shp);
        wls[nwl++] = (w > 0 && _ilnd_wl_cut(&d->ax0, w) >= 0) ? w : 0;
        wl_src = 1;
    }
    else if (usable_w && !cfg->recalibrate && bwl >= 0)
    {
        if (bwl > 0 && _ilnd_wl_cut(&d->ax0, bwl) < 0)
            _vfft_warn("banked wl=%d does not fit the axis-0 chain at %s — unbanded",
                       bwl, shp);
        wls[nwl++] = (bwl > 0 && _ilnd_wl_cut(&d->ax0, bwl) >= 0) ? bwl : 0;
        wl_src = 2;
    }
    else
        //! An axis 0 of one stage behind the planes has no bands.
        nwl = d->upf && d->ax0.nst < 2 ? (wls[0] = 0, 1) : _ilnd_wl_pool(&d->ax0, wls, 14);
    //! Every structure that a candidate needs is built.
    {
        int i, ok1 = 0, ok2 = 0, want1 = 0, want2 = 0;
        for (i = 0; i < nsarm; i++)
        {
            if (sarm[i] == 1) want1 = 1;
            if (sarm[i] == 2) want2 = 1;
        }
        /* The flat structure first. Both structures hold a row plan of the same 1D row (length
         * N3, in place, natural). Under recalibrate, the row plan of the flat structure races
         * that row again and records it, while the row plan of the 2D child reads it. In the
         * other order, the child would keep the old chain, its clones would read the new one
         * and fail the check, and the threading would be raced without the child. */
        if (want2) ok2 = _ilnd_build_flat(d, W, cfg, &key0);
        if (want1) ok1 = _ilnd_build_child(d, W, cfg, &key0);
        if (!ok1 && !ok2)
        {
            _vfft_warn("vfft_create: %dD INTERLEAVED c2c %s%s — no structure arm could "
                       "be built (%s)", rank, shp, nat ? " NATURAL" : "",
                       s_src == 1 ? "env pin" : s_src == 2 ? "banked verdict"
                       : rank > 3 ? "the plan one rank down did not build"
                                  : "no 2D IL plan at the plane and no axis-1 chain");
            vfft_ilnd_destroy(d);
            return NULL;
        }
        nsarm = 0;
        if (ok1) sarm[nsarm++] = 1;
        if (ok2) sarm[nsarm++] = 2;
        if (want1 + want2 == 2 && nsarm == 1)
            s_src = 4;
    }
    /* The candidate forms of natural order: set by hand, else the row (nf=), else both. The
     * strip form needs a chain that permutes and the strip scratches, and has a width of its
     * own: set by hand, else the row (nsw=), else the list of _ilnd_sw_pool. */
    if (nat)
    {
        const char *fpin = vfft_dev_switch("VFFT_ILND_NF");
        const char *spin = vfft_dev_switch("VFFT_ILND_SW");
        int bnf = 0, i, sp[8], nsp;
        nsp = _ilnd_sw_pool(d, sp, 8);
        nf_only = nsp == 0; //! no strip has a width here: the cycles alone, whatever the memory
        if (spin && atoi(spin) > 0 && nsp > 0)
        {
            sws[nsw++] = atoi(spin);
            d->nsp = VFFT_POLICY_IL_PAST && spin[strlen(spin) - 1] == 'p'; //! VFFT_ILND_SW=256p: past the cache
            cr_sw = 0;
        }
        else if (usable_w && !cfg->recalibrate && nsp > 0 &&
                 vw2_ilnd_int_lookup(&W->vw2, &key0, "nsw") > 0)
        {
            sws[nsw++] = vw2_ilnd_int_lookup(&W->vw2, &key0, "nsw");
            d->nsp = VFFT_POLICY_IL_PAST && vw2_ilnd_int_lookup(&W->vw2, &key0, "nsp") > 0;
            cr_sw = 0;
        }
        else
            for (i = 0; i < nsp; i++)
                sws[nsw++] = sp[i];
        for (i = 0; i < nsw; i++)
            if (sws[i] > maxsw)
                maxsw = sws[i];
        if (fpin && (atoi(fpin) == 1 || atoi(fpin) == 2))
        {
            nfc[nnf++] = atoi(fpin);
            nf_src = 1;
        }
        else if (usable_w && !cfg->recalibrate &&
                 ((bnf = vw2_ilnd_int_lookup(&W->vw2, &key0, "nf")) == 1 || bnf == 2))
        {
            nfc[nnf++] = bnf;
            nf_src = 2;
        }
        else
        {
            nfc[nnf++] = 1;
            nfc[nnf++] = 2;
            //! Nothing is settled yet: the axis 0 of one stage is a candidate too.
            if (!wpin && !spin && !vfft_dev_switch("VFFT_IL2D_CHAIN"))
                _ilnd_alt_build(d);
        }
        //! The strip form is a candidate only with a width and its scratch.
        if ((nfc[0] == 2 || (nnf > 1 && nfc[1] == 2)) &&
            (nsw == 0 || !_ilnd_strips_ensure(d, 1, maxsw)))
        {
            nnf = 0;
            nfc[nnf++] = 1;
            nsw = 0;
            nf_src = 4;
        }
    }
    else
        nfc[nnf++] = 1;
    {
        const int has_cycle = (nfc[0] == 1 || (nnf > 1 && nfc[1] == 1));
        const int has_strip = (nfc[0] == 2 || (nnf > 1 && nfc[1] == 2));
        tot = (has_cycle ? nsarm * nwl : 0) + (has_strip ? nsarm * nsw : 0) + (d->alt ? nsarm : 0);
        nf_raced = (has_cycle && has_strip);
        //! One candidate: nothing to race.
        if (tot == 1)
        {
            arm = sarm[0];
            nf = has_strip ? 2 : 1;
            wl = has_cycle ? wls[0] : 0;
            sw = has_strip ? sws[0] : 0;
        }
    }
    if (tot == 1)
        ; //! settled above
    else
    {
        const size_t T = (size_t)N1 * d->plane;
        //! The buffers, in the placement of the plan: in place, zo is z.
        vfft_real *z = (vfft_real *)vfft_aligned_alloc(2 * T * sizeof(vfft_real));
        vfft_real *zo = d->ip ? z : (vfft_real *)vfft_aligned_alloc(2 * T * sizeof(vfft_real));
        _ilnd_arm_ctx_t ac[VFFT_RACE_MAX_ARMS];
        vfft_race_arm_t arms[VFFT_RACE_MAX_ARMS];
        double ns[VFFT_RACE_MAX_ARMS];
        int na = 0, a, si, wi, best = 0;
        int reps = (int)(1e6 / (double)(T + 1));
        if (reps < 1) reps = 1;
        if (reps > 64) reps = 64;
        if (!z || !zo)
        {
            if (zo && zo != z) vfft_aligned_free(zo);
            if (z) vfft_aligned_free(z);
            return _ilnd_oom(d, cfg, "the race's scratch volumes");
        }
        {
            size_t i;
            for (i = 0; i < 2 * T; i++)
                z[i] = 1.0 + 1e-6 * (double)(i & 1023);
        }
        for (si = 0; si < nsarm; si++)
        {
            const int has_cycle = (nfc[0] == 1 || (nnf > 1 && nfc[1] == 1));
            const int has_strip = (nfc[0] == 2 || (nnf > 1 && nfc[1] == 2));
            if (has_cycle)
                for (wi = 0; wi < nwl && na < VFFT_RACE_MAX_ARMS; wi++)
                {
                    ac[na].d = d;
                    ac[na].z = z;
                    ac[na].zo = zo;
                    ac[na].arm = sarm[si];
                    ac[na].wl = wls[wi];
                    ac[na].nf = 1;
                    ac[na].sw = 0;
                    ac[na].one = 0;
                    snprintf(ac[na].name, sizeof ac[na].name, "%s/wl%d",
                             sarm[si] == 1 ? "child" : "flat", wls[wi]);
                    arms[na].name = ac[na].name;
                    arms[na].run = _ilnd_arm_run;
                    arms[na].ctx = &ac[na];
                    na++;
                }
            if (has_strip)
                for (wi = 0; wi < nsw && na < VFFT_RACE_MAX_ARMS; wi++)
                {
                    ac[na].d = d;
                    ac[na].z = z;
                    ac[na].zo = zo;
                    ac[na].arm = sarm[si];
                    ac[na].wl = 0;
                    ac[na].nf = 2;
                    ac[na].sw = sws[wi];
                    ac[na].one = 0;
                    snprintf(ac[na].name, sizeof ac[na].name, "%s/strip%d",
                             sarm[si] == 1 ? "child" : "flat", sws[wi]);
                    arms[na].name = ac[na].name;
                    arms[na].run = _ilnd_arm_run;
                    arms[na].ctx = &ac[na];
                    na++;
                }
            if (d->alt && na < VFFT_RACE_MAX_ARMS)
            {
                ac[na].d = d; ac[na].z = z; ac[na].zo = zo;
                ac[na].arm = sarm[si]; ac[na].wl = 0; ac[na].nf = 1; ac[na].sw = 0; ac[na].one = 1;
                snprintf(ac[na].name, sizeof ac[na].name, "%s/one", sarm[si] == 1 ? "child" : "flat");
                arms[na].name = ac[na].name; arms[na].run = _ilnd_arm_run; arms[na].ctx = &ac[na];
                na++;
            }
        }
        {
            //! Candidates on one thread pause before the race; the minimum of three rounds.
            const vfft_race_proto_t proto = { 3, reps, VFFT_RACE_MIN, 1, 0, NULL, NULL, 1 };
            vfft_race_run(&proto, arms, na, ns);
        }
        for (a = 1; a < na; a++)
            if (ns[a] < ns[best])
                best = a;
        arm = ac[best].arm;
        wl = ac[best].wl;
        nf = ac[best].nf;
        sw = ac[best].sw;
        one = ac[best].one;
        _ilnd_ax0_use(d, one); //! the row below names its chain
        /* The best strip width is kept even when the cycle form won: the threaded race may
         * still run the strip form, at that width. */
        {
            double bs_ns = 1e300;
            for (a = 0; a < na; a++)
                if (ac[a].nf == 2 && ns[a] < bs_ns)
                {
                    bs_ns = ns[a];
                    sw_best = ac[a].sw;
                }
        }
        if (zo != z) vfft_aligned_free(zo);
        vfft_aligned_free(z);
        if (getenv("VFFT_IL2D_LOG"))
        {
            fprintf(stderr, "[ilnd] %s%s: race", shp, nat ? " nat" : "");
            for (a = 0; a < na; a++)
                fprintf(stderr, " %s=%.0f", ac[a].name, ns[a]);
            fprintf(stderr, " -> %s %s\n", arm == 1 ? "child" : "flat",
                    nf == 2 ? "strip" : "wl");
            if (nf == 2) fprintf(stderr, "[ilnd]   strip width %d\n", sw);
            else fprintf(stderr, "[ilnd]   wl=%d%s\n", wl, nat ? " cycles" : "");
        }
        if (nsarm > 1) s_src = 3;
        if (nwl > 1) wl_src = 3;
        if (nf_raced) nf_src = 3;
        //! What was raced is recorded; a choice set by hand never is.
        if (usable_w)
        {
            int banked = 0;
            //! The row first: everything below updates a field of it.
            if (vw2_ilcol_row_ensure(&W->vw2, &key0, d->ax0.R, d->ax0.nst))
                banked = 1;
            if (nsarm > 1 && vw2_ilnd_arm_bank(&W->vw2, &key0, arm))
                banked = 1;
            if ((nwl > 1 || one) && nf == 1 && vw2_ilcol_chain_bank(&W->vw2, &key0, d->ax0.R, d->ax0.nst,
                                                           wl, wl > 0, -1, -1, -1, -1, 0.0) == VW2_OK)
                banked = 1;
            /* The form is recorded where both were raced, and also where the cycles are the only
             * form and the axis 0 of one stage was a candidate: a row without nf= says that
             * nothing is settled, and every create would race that candidate again. */
            if ((nf_raced || (d->alt && nf_only)) && vw2_ilnd_int_bank(&W->vw2, &key0, "nf", nf))
                banked = 1;
            if (nf == 2 && nsw > 1 && !vfft_dev_switch("VFFT_ILND_SW") && vw2_ilnd_int_bank(&W->vw2, &key0, "nsw", sw))
                banked = 1;
            if (VFFT_POLICY_IL_PAST && nf == 2 && nsw > 1 && !vfft_dev_switch("VFFT_ILND_SW") &&
                vw2_ilnd_int_bank(&W->vw2, &key0, "nsp", d->nsp))
                banked = 1;
            //! The forms of the kernels of axis 0, which were raced before the row existed.
            if (vw2_ilcol_forms_rebank(&W->vw2, &key0, d->forms0))
                banked = 1;
            if (banked)
                _vw2_persist(W, cfg);
        }
    }
    d->arm = arm;
    mts = arm;
    mtf = nf;
    d->nf = nf;
    d->nsw = (nf == 2) ? sw : sw_best; //! the strips of the threaded race run at sw_best
    _ilnd_set_wl(d, wl);
    /* The threading, at the thread count of the plan: set by hand, else the row of this thread
     * count (cmt=, cmts=), else the race of the partitions and the structures. The structure
     * that wins on one thread need not win threaded, so both structures are kept, with their
     * clones, until the threading is settled. A structure without clones cannot thread; with
     * no clones at all the plan is serial, and that is recorded as cmt=0. */
    d->mt = 0;
    if (nthr > 1)
    {
        int c1 = 0, c2 = 0;
        const int natok = !nat || _ilnd_nat_bind(d, nthr);
        if (!natok)
        {
            d->mt = 0;
            mt_src = 4;
        }
        else if (mpin)
        {
            d->mt = atoi(mpin);
            if (d->mt < 0 || d->mt > 2) d->mt = 0;
            if (d->mt > 0 && !_ilnd_build_clones(d, cfg, nthr, arm))
                d->mt = 0;
            //! Rank 4 to 7: the batch plan of the block phase.
            if (d->mt > 0 && arm == 1)
                (void)_ilnd_build_batch(d, cfg, nthr);
            if (d->mt == 2 && ptpin) //! the plane team set by hand: never recorded
                d->ptw = atoi(ptpin);
            mt_src = 1;
        }
        else if (usable_w && !cfg->recalibrate && bcmt >= 0)
        {
            //! The row is that of this thread count.
            const int bs = vw2_ilnd_mts_lookup(&W->vw2, &key0);
            const int bf = nat ? vw2_ilnd_int_lookup(&W->vw2, &key0, "cmtf") : 0;
            d->mt = (bcmt >= 0 && bcmt <= 2) ? bcmt : 0;
            mts = rank > 3 ? 1 : (bs == 1 || bs == 2) ? bs : arm; //! above rank 3: the child alone
            mtf = (bf == 1 || bf == 2) ? bf : nf;
            if (mtf == 2 && d->nsw <= 0)
            {
                d->nsw = vw2_ilnd_int_lookup(&W->vw2, &key0, "nsw");
                d->nsp = VFFT_POLICY_IL_PAST && vw2_ilnd_int_lookup(&W->vw2, &key0, "nsp") > 0;
            }
            //! A strip form on the row needs a width, the plane partition and a permuting chain.
            if (mtf == 2 && (d->nsw <= 0 || d->mt != 2 || _ilnd_sw_pool(d, sws, 8) == 0))
                mtf = 1;
            //! The structure of the threaded plan may differ from that of one thread.
            if (d->mt > 0)
            {
                const int okb = (mts == 1) ? _ilnd_build_child(d, W, cfg, &key0) : _ilnd_build_flat(d, W, cfg, &key0);
                if (!okb || !_ilnd_build_clones(d, cfg, nthr, mts))
                {
                    _vfft_warn("ilnd: the banked threaded structure (cmts=%d) cannot be served at "
                               "%s T=%d — serial", mts, shp, nthr);
                    d->mt = 0;
                    mts = arm;
                }
                else if (mts == 1)
                    (void)_ilnd_build_batch(d, cfg, nthr); //! rank 4 to 7: the batch plan
            }
            if (d->mt == 2)                                //! 0, or no token: the full team
                d->ptw = vw2_ilnd_ptw_lookup(&W->vw2, &key0);
            mt_src = 2;
        }
        else
        {
            //! Both structures, each with its clones, are raced against serial.
            int mt_v = 0, arm_v = arm, nf_v = nf, ptw_v = 0, one_v = one, moved;
            const int hw = _ilnd_half_team(d->N[0], nthr);
            //! The width that the race of the chains found on the threads of the plan.
            if (cr_sw > 0)
                d->nsw = cr_sw;
            //! The strip form threads when its width is set and every worker has a scratch.
            const int strip_ok = nat && (nf == 2 || (nnf > 1)) && d->nsw > 0 &&
                                 _ilnd_strips_ensure(d, nthr, maxsw > d->nsw ? maxsw : d->nsw);
            //! The other axis 0 threads with its own cycles.
            if (d->alt)
            {
                _ilnd_ax0_use(d, !one);
                (void)_ilnd_nat_bind(d, nthr); //! without memory, its candidates do not run
                _ilnd_ax0_use(d, one);
            }
            if (_ilnd_build_child(d, W, cfg, &key0))
                c1 = _ilnd_build_clones(d, cfg, nthr, 1);
            //! Rank 4 to 7: the threaded candidates time the block phase through the batch plan.
            if (c1)
                (void)_ilnd_build_batch(d, cfg, nthr);
            //! The flat structure exists at rank 3 only.
            if (rank == 3 && _ilnd_build_flat(d, W, cfg, &key0))
                c2 = _ilnd_build_clones(d, cfg, nthr, 2);
            if (c1 || c2)
                _ilnd_mt_race(d, arm, nf, strip_ok, hw, &mt_v, &arm_v, &nf_v, &ptw_v, &one_v);
            /* The row holds one chain, that of the plan that runs. Where the threaded winner has the
             * other axis 0, the choices of one thread, which were made for the first, go with it. */
            moved = mt_v > 0 && one_v != one;
            if (moved)
                _ilnd_set_wl(d, 0);
            d->mt = mt_v;
            d->ptw = ptw_v;
            mts = (mt_v > 0) ? arm_v : arm;
            mtf = (mt_v > 0) ? nf_v : nf;
            mt_src = (c1 || c2) ? 3 : 4;
            /* After a failed allocation a structure or its clones may be missing for want of memory
             * only: the choice serves this plan and is not stored. */
            if (usable_w && !pin && !wpin && !vfft_alloc_failed())
            {
                int banked = 0;
                if (vw2_ilcol_chain_bank(&W->vw2, &key0, d->ax0.R, d->ax0.nst, moved ? 0 : -1, moved ? 0 : -1, -1,
                                         d->mt, nthr, -1, 0.0) == VW2_OK)
                    banked = 1;
                if (moved && vw2_ilnd_int_bank(&W->vw2, &key0, "nf", mtf))
                    banked = 1;
                if (vw2_ilnd_mts_bank(&W->vw2, &key0, mts))
                    banked = 1;
                if (strip_ok && vw2_ilnd_int_bank(&W->vw2, &key0, "cmtf", mtf))
                    banked = 1;
                //! The width of the strip form beside cmtf=2: reading the row needs both.
                if (strip_ok && mtf == 2 && d->nsw > 0 && vw2_ilnd_int_bank(&W->vw2, &key0, "nsw", d->nsw))
                    banked = 1;
                if (VFFT_POLICY_IL_PAST && strip_ok && mtf == 2 && d->nsw > 0 && vw2_ilnd_int_bank(&W->vw2, &key0, "nsp", d->nsp))
                    banked = 1;
                /* The plane team beside cmt=2 whenever it was raced, the width of the full team
                 * included: reading the row needs both. */
                if (hw > 0 && d->mt == 2 &&
                    vw2_ilnd_ptw_bank(&W->vw2, &key0, d->ptw > 0 ? d->ptw : (N1 < nthr ? N1 : nthr)))
                    banked = 1;
                //! The forms of the kernels of axis 0, which were raced before the row existed.
                if (vw2_ilcol_forms_rebank(&W->vw2, &key0, d->forms0))
                    banked = 1;
                if (banked)
                    _vw2_persist(W, cfg);
            }
        }
        if (d->mt == 1 && (d->ax0.wl <= 0 || d->ax0.wl >= N1 || d->ax0.blu))
        {
            _vfft_warn("ilnd: the band MT arm needs a banded axis 0 at %s — serial", shp);
            d->mt = 0;
            mts = arm;
        }
        /* The plane team exists only with the partition by planes. The full team, or any width
         * from it upward, is ptw = 0. The cycle form binds its cycles over the team that runs. */
        if (d->mt != 2 || d->ptw < 2 || d->ptw >= (N1 < nthr ? N1 : nthr))
            d->ptw = 0;
        if (d->ptw > 0 && nat && mtf == 1 && !_ilnd_nat_bind_team(d, d->ptw))
        {
            _vfft_warn("ilnd: the plane team's cycle binding (%d workers) could not be built at "
                       "%s T=%d — serial", d->ptw, shp, nthr);
            d->mt = 0;
            d->ptw = 0;
            mts = arm;
        }
    }
    _ilnd_alt_free(d); //! the plan holds the axis 0 that runs
    /* The structure that runs: the threaded one when the plan threads (it is right on one
     * thread too, and the pool may give the plan one thread), and else that of one thread.
     * The other structure and its clones are freed. */
    d->arm = (d->mt > 0) ? mts : arm;
    _ilnd_free_arm(d, d->arm == 1 ? 2 : 1);
    if (d->mt == 0)
        _ilnd_free_clones(d, d->arm);
    /* The form of natural order that runs: the threaded one when the plan threads, and else
     * that of one thread. The strip scratches stay only for the strip form (one for each
     * worker that the plan may run), and the buffers of the cycles only for the cycle form. */
    d->nf = nat ? ((d->mt > 0) ? mtf : nf) : 1;
    if (d->nf == 2)
    {
        if (d->nsw <= 0)
            d->nsw = sw > 0 ? sw : sws[0];
        if (!_ilnd_strips_ensure(d, d->mt > 0 ? nthr : 1, d->nsw))
        {
            _vfft_warn("ilnd: the strip form's scratches could not be allocated at %s — cycle form", shp);
            d->nf = 1;
        }
    }
    if (d->nf == 2)
        _ilnd_free_cycles(d);
    else
        _ilnd_free_strips(d);
    //! The cycles bound for the half team of the race are not used.
    if (d->ptw == 0)
    {
        free(d->cycwp);
        d->cycwp = NULL;
    }
    _ilnd_srow_settle(d, W, cfg, &key0);
    if (getenv("VFFT_IL2D_LOG"))
    {
        static const char *SRC[] = { "?", "env", "wisdom", "race", "only-buildable" };
        fprintf(stderr, "[ilnd] %s%s: structure %s src=%s | axis-0 wl=%d cut=%d src=%s"
                        " | T=%d mt=%s/%s pt=%d src=%s clones=%d%s\n",
                shp, nat ? " nat" : "", arm == 1 ? "child" : "flat", SRC[s_src],
                d->ax0.wl, d->ax0.cut, SRC[wl_src], nthr,
                d->mt == 0 ? "serial" : d->mt == 1 ? "band" : "plane",
                d->arm == 1 ? "child" : "flat", d->ptw,
                nthr > 1 ? SRC[mt_src] : "-", _ilnd_clones_of(d),
                nat ? (d->nf == 2 ? " (natural: STRIP form, width " : " (natural: cycle form, cycles ") : "");
        if (nat)
            fprintf(stderr, "%d, src=%s)\n", d->nf == 2 ? d->nsw : d->ncyc, SRC[nf_src]);
        if (_ilnd_walk(d))
        {
            char text[64];
            const vfft_il2d_srow_t *w = _ilnd_walk(d);
            _il2d_srow_text(w, d->ip, w->scr != NULL, w->mt, w->cut, w->past, text, sizeof text);
            fprintf(stderr, "[ilnd] %s: runs the walk of planes in its place: %s\n", shp, text);
        }
    }
    h = (struct vfft_plan_s *)vfft_plain_calloc(1, sizeof *h);
    if (!h)
        return _ilnd_oom(d, cfg, "the plan handle");
    h->transform = VFFT_C2C;
    h->placement = cfg->placement;
    h->layout = (int)cfg->layout;
    h->N = N1;
    h->N2 = N2;
    h->N3 = N3;
    //! Rank 4 to 7: the extents after the third; the size rules of vfft_api.h read them.
    if (rank > 3)
    {
        h->N4 = cfg->n[3];
        h->N5 = rank > 4 ? cfg->n[4] : 0;
        h->N6 = rank > 5 ? cfg->n[5] : 0;
        h->N7 = rank > 6 ? cfg->n[6] : 0;
    }
    h->K = 1;
    h->nthreads = nthr;
    h->ilnd = d;
    /* The rows of the children go on the row of this plan (il/wisdom/wisdom2_child.h): those
     * that were raced here, and any that the row did not hold yet. */
    if (usable_w)
    {
        vw2_key_t pk;
        int changed = 0;
        vw2__ilcol_key(&key0, &pk);
        changed |= vfft_child_row_update(&W->vw2, &pk, "plane_", d->childS);
        changed |= vfft_child_row_update(&W->vw2, &pk, "rp_", d->rowS);
        changed |= vfft_child_row_update(&W->vw2, &pk, "tpc_", d->ax0.tpcS);
        if (changed)
            _vw2_persist(W, cfg);
    }
    return h;
}


//! Defined in il/rank3/fftnd_real_il.h, which vfft.c includes after this file.
static vfft_plan _vfft_create_fftnd_real_il(const vfft_cfg_t *cfg, struct vfft_wisdom_s *W, size_t K);
/*! Creates an interleaved plan of rank 3 to 7 for one transform; il/il_create.h sends such
 *  requests here. A complex transform goes to the create above, and an R2C or a C2R of rank
 *  3 to il/rank3/fftnd_real_il.h. A real transform of rank 4 to 7 does not come here:
 *  vfft.c sends it to il/rank3/fftnd_realn_il.h first. Nothing else is run through another
 *  plan: it is refused, with the reason. */
static vfft_plan _vfft_create_rank34_il(const vfft_cfg_t *cfg,
                                        struct vfft_wisdom_s *W,
                                        size_t K)
{
    if (cfg->transform == VFFT_C2C && cfg->dims >= 3 && cfg->dims <= 7)
        return _vfft_create_fftnd_il(cfg, W, K);
    if ((cfg->transform == VFFT_R2C || cfg->transform == VFFT_C2R) && cfg->dims == 3)
        return _vfft_create_fftnd_real_il(cfg, W, K);
    _vfft_warn("vfft_create: %dD %s is not served: VFFT_R2C and VFFT_C2R are served at ranks 1 to 3 "
               "(VFFT_C2C at ranks 1 to 7)",
               cfg->dims, _vfft_tname(cfg->transform));
    return NULL;
}

#endif // VFFT_TRANSFORMS_FFTND_FFTND_IL_H
