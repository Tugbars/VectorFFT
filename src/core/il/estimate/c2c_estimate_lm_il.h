/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/*!
 * @file c2c_estimate_lm_il.h
 * @brief The estimate create of a lane-major complex batch (VFFT_FLAG_ESTIMATE with
 *        VFFT_BATCH_LANE_MAJOR, howmany = K >= 2), at rank 1 to 7: the rows of the batch are
 *        written from formulas, and the lane-major creates build from them with nothing
 *        measured.
 *
 * The creates (il/rank1/lm_batch_il.h, il/rank2/lm_batch2d_il.h, il/rank3/lm_batch3d_il.h).
 * Element i of transform t is at z[2 (i K + t)], so every axis is a column pass over lanes.
 * @verbatim
 *   rank 1       one column pass of N rows over K lanes
 *   rank 2       one column pass of N1 rows over N2 K lanes, and then N1 blocks, each the 1D
 *                lane-major batch of (N2, K), on one thread, in place: the child of the
 *                blocks, with its rows under rp_
 *   rank 3       one column pass of N1 rows over N2 N3 K lanes, and then N1 blocks of the 2D
 *                lane-major batch of (N2, N3, K)
 *   rank 4 to 7  the same one rank up: one column pass of N1 rows over the lanes of every
 *                later extent times K, and then N1 blocks of the batch one rank down. The
 *                recipe is that of the batch of rank 3, formula for formula
 * @endverbatim
 * Each create plans on the row of the batch itself, t=c2c n=<shape> q=K ord place=oop lay=lm
 * nthreads=T, which both placements share. The row holds the choices of the builder of the
 * column pass (_il2d_col_build: the chain, its kernel forms, a Rader stage, the Bluestein,
 * the turned prime pass and its plan under tpc_); the tile of lanes of the serial pass,
 * sw=; at T > 1 the threaded choices cmt=, mtarm= and msw= (_lm_race); and the child of the
 * blocks under rp_.
 *
 * The recipe (est_plan_lm_n) is the formulas of the 2D plane, with the three rules below.
 * @verbatim
 *   the column pass  est_col_plan_r at w = the lanes (K, N2 K, N2 N3 K): natural for a
 *                    request of natural order (vfft_policy_lm_axis_nat), and without bands
 *                    (the creates run none). The check of the sets of a natural pass
 *                    counts in the lane-major way, at the L1 and at the L2 (EST_ND_R_LMSET;
 *                    est__lm_crowd in il/estimate/estimate_nd_il.h): the chains that crowd
 *                    the sets the least. On one thread one stage is allowed
 *                    (EST_ND_R_LMONE). At rank 1, above the L1 cache: the chain of a walk
 *                    without bands, except for a natural power of two that the check of
 *                    the sets reads. A column with a Rader stage: the Bluestein with the
 *                    turned prime pass, where est__prime_turned takes that pass
 *   the serial tile  sw = 0, the walk over all the lanes: no rule for a width is better
 *   T > 1            threaded once the plane, 16 N1 lanes bytes, exceeds the serial
 *                    bound (est__lm_serial_bytes): L1d / EST_ND_MT_SERIAL_L1_DIV for each
 *                    threaded pass of the plan on a chain, and for one pass on a column
 *                    with a Rader stage or the Bluestein. Except a column of 2, and a
 *                    column through the turned prime pass on fewer than
 *                    EST_ND_TPC_MT_LANES lanes. Then: strips at the width of est__msw_2d
 *                    where every worker gets a vector of lanes; else the tile, where the
 *                    tile of the create can run the pass (est__lm_tile); else the threaded
 *                    walk, which is the one threaded form of a turned column
 *   the child        the lane-major recipe of the lower rank, on one thread, in natural
 *                    order, in place
 *   ZCP              a batch of rank 1 in natural order that ZCP has (vfft_zcp_band_lanes: a
 *                    power of two, K = 4, 8, 16, 32 or 64) runs on it, cut as
 *                    vfft_zcv_cut_of says (il/planning/zcp_shapes.h). It then has none of
 *                    the choices above. The first axis of a batch of rank 2 or more, and
 *                    the passes of a real batch, stay on the column pass
 * @endverbatim
 * The build (est_build_lm) takes the steps of il/estimate/c2c_estimate_nd_il.h: the trial
 * build, the rows into a store that is held in memory, the create on those rows
 * (est__replay), and the check of the plan that was built against the recipe
 * (est__check_lm). An estimate create never returns a plan for which something was
 * measured.
 *
 * il/estimate/c2c_estimate_il.h includes this file after
 * il/estimate/c2c_estimate_nd_il.h, whose pieces it uses.
 */
#ifndef VFFT_IL_C2C_ESTIMATE_LM_IL_H
#define VFFT_IL_C2C_ESTIMATE_LM_IL_H

/* The three rules of the lane-major batch.
 *
 * A column with a Rader stage. A column that the chain plan would give a Rader stage runs as
 * the Bluestein with the turned prime pass where est__prime_turned
 * (il/estimate/estimate_nd_il.h) takes that pass. It is the rule of every plan with such a
 * column, asked here at the threads that the pass runs on (est__lm_pass_threads).
 *
 * The strips at T > 1. They are taken only when every worker gets a vector of lanes (lanes
 * >= the complex values of a vector x T: 2 T with AVX2), on a chain without a Rader stage,
 * or with a Rader stage among two stages or more (est__lm_threaded), whose strip of
 * EST_LM_STRIP_MIN lanes fits the L2. Otherwise the threaded walk. A Rader stage alone is
 * faster in the threaded walk, and with too few lanes for each worker the strips are
 * several times slower.
 *
 * The 1D chain above the L1 cache. Where the batch exceeds the L1 cache, the chain is that
 * of a walk without bands (est__col_unbanded). Below it the chain of est_col_plan stays:
 * the other one is slower there. A natural power of two on rows within one way of the L1
 * cache keeps the chain of the check of the sets too. It is the same pass as the first
 * axis of a 2D or 3D batch over those rows and lanes, and that chain, counted in the
 * lane-major way (est__col_crowds), is the faster one.
 *
 * The other natural lengths on such rows take the chain of the walk without bands among the
 * chains that crowd the sets the least (est__col_unbanded_r). A length with a large power of
 * two in it (3 x 2^17, 13 x 2^8) has legs that are a power of two apart in most stages, as a
 * power of two has. The chain of est__pick alone starts it with its odd radix, or ends it
 * on a gather of 22 or 26 legs, and puts more of them into one set than the cache has
 * ways. */
#define EST_LM_STRIP_MIN 8 //!< the strip that has to fit the L2, in lanes

//! The row of a lane-major batch, with the token in [brackets].
typedef struct est_planlm_s
{
    int rank;          //!< 1 to 7
    int N1, N2, N3;    //!< the shape; N2 = 0 at rank 1, N3 = 0 below rank 3
    size_t K;          //!< the batch: K transforms side by side
    int T;             //!< the threads: 1; or T > 1: nthreads=T and the threaded choices
    int nat;           //!< 1: natural order; 0: scrambled (rank 1 only)
    int zcp;           //!< 1: rank 1, on ZCP. The fields of the column pass, col to tpcp, are then unused
    vfft_zcv_cut_t zc; //!< [zcp ztile zlanes zthr zph] how ZCP runs the batch
    est_col_t col;     //!< the first axis: the column pass at w = the lanes, no bands
    int sw;            //!< [sw] the tile of lanes of the serial pass; 0: the walk
    int cmt;           //!< [cmt] T > 1: the column pass threaded (1) or serial (0)
    int mtarm;         //!< [mtarm] T > 1: 1 strips, 2 the tile, 0 the threaded walk
    int msw;           //!< [msw] the strip width in lanes; 0: the range of a worker
    est_recipe_t tpcp; //!< [tpc_] N1, in place, natural order: with col.tpc == 1
    /*! [rp_] Rank 2: the 1D batch of (N2, K). Rank 3: the 2D batch of (N2, N3, K). Rank 4 to 7:
     *  the batch one rank down. On one thread, in natural order, in place. */
    struct est_planlm_s *child;
    int Nx[4];         //!< rank 4 to 7: the extents after N3; 0 below rank 4
} est_planlm_t;

//! The count of lanes that the column pass of the first axis runs over.
static inline long long est__lm_lanes(const est_planlm_t *p)
{
    long long l = p->rank == 1 ? (long long)p->K
                  : p->rank == 2 ? (long long)p->N2 * (long long)p->K
                                 : (long long)p->N2 * (long long)p->N3 * (long long)p->K;
    int i;
    for (i = 3; i < p->rank && i < 7; i++) //! rank 4 to 7: the extents after the third
        l *= (long long)p->Nx[i - 3];
    return l;
}
//! The extents of the batch, seven of them: zero after its rank.
static inline void est__lm_extents(const est_planlm_t *p, int *e)
{
    e[0] = p->N1;
    e[1] = p->N2;
    e[2] = p->N3;
    memcpy(e + 3, p->Nx, sizeof p->Nx);
}
//! Tells whether c has the shape of the child of p: the extents of p without the first.
static inline int est__lm_child_shape(const est_planlm_t *p, const est_planlm_t *c)
{
    int e[7], f[7], i;
    est__lm_extents(p, e);
    est__lm_extents(c, f);
    for (i = 0; i < 6; i++)
        if (f[i] != e[i + 1])
            return 0;
    return f[6] == 0;
}
//! Writes the shape of the batch as text, for a message.
static inline const char *est__lm_shape(const est_planlm_t *p, char *b, size_t n)
{
    int e[7];
    est__lm_extents(p, e);
    return est_shape_text(e, p->rank, p->K, b, n);
}
/*! The data, in bytes, up to which a lane-major batch runs serial at T > 1:
 *  L1d / EST_ND_MT_SERIAL_L1_DIV for each threaded pass of its plan. Why: every threaded
 *  pass pays a hand-out and a join of its own, and its workers take their shares from the
 *  caches of the cores that held them in the pass before. So the data that is worth
 *  threading grows with the count of those passes. A batch of rank 1 threads one pass. A
 *  batch of rank 2 or more threads two: its rows in blocks, and then the first axis by
 *  lanes. A real batch whose lanes are read in pairs threads two as well: the pass over the
 *  pairs, and their separation.
 *
 *  A first axis c with a Rader stage or the Bluestein (the turned prime pass is a Bluestein
 *  column) keeps the bound of one pass, whatever the count. Why: such a column runs two
 *  inner transforms for every column of the plane (of p - 1 in a Rader stage, of M in the
 *  Bluestein), several times the work of a chain on the same data. So its threads pay for
 *  the passes at a smaller plane. */
static inline long long est__lm_serial_bytes(const est_machine_t *m, const est_col_t *c, int passes)
{
    if (c->rd_n > 0 || c->blu > 0)
        passes = 1;
    return (long long)m->l1d / EST_ND_MT_SERIAL_L1_DIV * passes;
}
/*! The threads that the first axis of a batch runs on: T past the serial bound
 *  (est__lm_serial_bytes at the count of threaded passes of the plan), and 1 within it, or
 *  on a column of 2 rows. A choice that depends on the workers of the pass is made at this
 *  count (est__prime_turned). */
static inline int est__lm_pass_threads(const est_machine_t *m, const est_col_t *c, int N1, long long lanes, int T,
                                       int passes)
{
    return T > 1 && N1 != 2 && 16LL * N1 * lanes > est__lm_serial_bytes(m, c, passes) ? T : 1;
}
//! Frees the children of the blocks of the recipe.
static inline void est_free_lm(est_planlm_t *p)
{
    if (!p || !p->child)
        return;
    est_free_lm(p->child);
    free(p->child);
    p->child = NULL;
}

/*! Tells whether the tile of the create can run the pass (_il2d_col_tile_serves in
 *  il/rank2/il2d_tier.h): a natural chain of two stages or more, with no Rader stage (which
 *  is the first stage of a column), no Bluestein and no turned prime pass. */
static inline int est__lm_tile(const est_planlm_t *p)
{
    return p->col.nat && p->col.nst >= 2 && p->col.blu <= 0 && p->col.tpc != 1 && p->col.rd_n == 0;
}
/*! Sets the threaded form of a pass that threads (the rule of the strips, above): strips, at
 *  the width of est__msw_2d, where every worker gets a vector of lanes and the cut of the
 *  strips gives two workers a range (_il2d_lanes_team in il/rank2/il2d_tier.h: the lanes of
 *  one cache line are not cut), on a chain without a Rader stage or with one among two stages
 *  or more, whose strip of EST_LM_STRIP_MIN lanes fits the L2. Else the tile, where the tile
 *  of the create can run the pass (est__lm_tile;
 *  the create races the tile there, and not the walk). Else the threaded walk: a chain that
 *  is one Rader stage, the Bluestein, the scrambled pass of a real batch.
 *
 *  Why strips on a chain with a Rader stage: the walk takes the whole range of each worker
 *  through every stage, while strips keep a strip in the cache from the Rader stage to the
 *  next stage, and the walk is several times slower there. A Rader stage alone keeps the
 *  walk, which is the faster for it. */
static inline void est__lm_threaded(const est_machine_t *m, est_planlm_t *p, long long lanes)
{
    //! m->lanes counts doubles: half of it is the complex values of a vector.
    const int chain = p->col.rd_n ? p->col.nst > 1 : p->col.blu <= 0;
    const int strips = chain && lanes >= (long long)(m->lanes / 2) * p->T && _il2d_lanes_team((size_t)lanes, p->T) >= 2 &&
                       16LL * p->N1 * EST_LM_STRIP_MIN <= m->l2;
    p->cmt = 1;
    //! The tile takes the place of the walk where it can run the pass.
    p->mtarm = strips ? 1 : est__lm_tile(p) ? 2 : 0;
    p->msw = strips ? est__msw_2d(m, p->N1, lanes, p->T) : 0;
    est__rd_window(m, &p->col, p->T);
}
/*! Takes the threaded verdict of est__lm_threaded back where its form gives one worker. A
 *  column that is no natural chain (a Bluestein, a turned prime pass, a chain of one stage, a
 *  pass of scrambled order) threads through _il2d_cols_mt_desc, and _il2d_cols_mt_kind
 *  (il/rank2/il2d_tier.h) tells how it runs there: a walk by ranges of lanes over fewer
 *  lanes than threads, or over the lanes of one cache line, runs on one thread. A verdict
 *  left standing there has the plan hand its other passes to the workers around a column
 *  that runs serial, which is slower than the plan of one thread. The window of a Rader
 *  stage is then that of one thread again. For the first axis of a batch that runs
 *  _lm_cols (il/rank1/lm_batch_il.h); the pass of an even real 1D batch has threaded forms
 *  of its own. */
static inline void est__lm_team(const est_machine_t *m, est_planlm_t *p, long long lanes)
{
    _il2d_cmt_form_t f;
    int team;
    if (!p->cmt)
        return;
    memset(&f, 0, sizeof f);
    f.natarm = p->mtarm;
    f.blu = p->col.blu > 0;
    f.tpc = p->col.tpc == 1;
    f.nst = p->col.nst;
    f.nat = _il2d_col_nat_chain(p->col.nat, f.blu, p->col.nst);
    f.R0 = p->col.nst > 0 ? p->col.R[0] : 1;
    f.Rl = p->col.nst > 0 ? p->col.R[p->col.nst - 1] : 1;
    f.tile = est__lm_tile(p);
    if (f.nat && !f.tpc) //! the transposed pass of a natural chain (_lmtx_mt): not asked here
        return;
    if (_il2d_cols_mt_kind(&f, p->N1, (size_t)lanes, p->T, &team) == _IL2D_CMT_SERIAL)
    {
        p->cmt = p->mtarm = p->msw = 0;
        est__rd_window(m, &p->col, 1);
    }
}
/* The options of est__plan_lm and est__plan_lm_n, the bodies of the recipe:
 *
 *   EST_LM_TPC  the test that gives a column with a Rader stage the turned prime pass
 *               (est__prime_turned), at the threads of this recipe. A caller that plans the
 *               pass at one thread and threads it itself leaves the option out and asks
 *               the test at its own threads (est__lmr_first_axis in
 *               il/estimate/real_estimate_lm_il.h)
 *   EST_LM_UNB  the chain of a walk without bands, for a batch of rank 1 above the L1 cache
 *               (a pass of rank 1 of its own; the first axis of a 2D or 3D batch never
 *               takes it)
 *   EST_LM_MT   a pass that is planned here at T = 1 and that its caller threads (the first
 *               axis of a real batch): it does not take the form of one thread
 *               (EST_ND_R_LMONE)
 *   EST_LM_ONE  a pass over one lane: the real batch of two transforms whose lanes are read in
 *               pairs, one complex lane (il/rank1/lm_pair_il.h)
 *   EST_LM_PAIR the pass of a real batch whose lanes are read in pairs: its plan threads the
 *               separation of the pairs as a pass of its own, so the serial bound counts
 *               two threaded passes (est__lm_serial_bytes)
 *   EST_LM_ZCP  ZCP, for a complex batch of rank 1 that it has. The passes of a real batch run
 *               through the column pass and leave the option out
 *   EST_LM_OUT  the batch runs out of place. Then a few wide batches stay on the column pass
 *               (est__lm_col_ahead)
 */
#define EST_LM_TPC 1
#define EST_LM_UNB 2
#define EST_LM_MT 4
#define EST_LM_ONE 8
#define EST_LM_PAIR 16
#define EST_LM_ZCP 32
#define EST_LM_OUT 64
/*! Tells whether the column pass is ahead of ZCP for a batch out of place: with AVX-512, 64 lanes on one
 *  thread, up to 8 MB of data. ZCP carries 16 lanes at a time through a plane of its own and
 *  goes over the batch once for each 16; the column pass takes all lanes of a row in one run. In place ZCP
 *  is ahead. */
static inline int est__lm_col_ahead(int N, size_t K, int T)
{
    return VFFT_IL_ZMM && T <= 1 && K >= 64 && 16LL * N * (long long)K <= 8LL << 20;
}
//! The recipe with options, for rank 1 to 7 and the shape as n[0 .. rank - 1]. Defined below.
static inline int est__plan_lm_n(const est_machine_t *m, int rank, const int *n, size_t K, int T, int nat,
                                 int opts, est_planlm_t *out, char *why, size_t whylen);
//! The recipe with options (see above), for rank 1 to 3 and the extents as three arguments.
static inline int est__plan_lm(const est_machine_t *m, int rank, int N1, int N2, int N3, size_t K, int T, int nat,
                               int opts, est_planlm_t *out, char *why, size_t whylen)
{
    const int n[3] = { N1, N2, N3 };
    //! Three extents here: a higher rank passes its shape to est_plan_lm_n.
    if (rank > 3)
    {
        memset(out, 0, sizeof *out);
        return est_refuse(why, whylen, "a lane-major batch at rank %d: its shape goes to est_plan_lm_n", rank);
    }
    return est__plan_lm_n(m, rank, n, K, T, nat, opts, out, why, whylen);
}
/*! The recipe of a lane-major batch of rank 1 to 7, with the shape as n[0 .. rank - 1] (see
 *  the file header). Returns 0 with *out filled (the child of its blocks is allocated:
 *  est_free_lm), or -1 with the reason. Pure. */
static inline int est_plan_lm_n(const est_machine_t *m, int rank, const int *n, size_t K, int T, int nat,
                                est_planlm_t *out, char *why, size_t whylen)
{
    return est__plan_lm_n(m, rank, n, K, T, nat, EST_LM_TPC | EST_LM_UNB | EST_LM_ZCP, out, why, whylen);
}
//! The body of the recipe: see the file header, and the options above.
static inline int est__plan_lm_n(const est_machine_t *m, int rank, const int *n, size_t K, int T, int nat,
                                 int opts, est_planlm_t *out, char *why, size_t whylen)
{
    const int N1 = rank >= 1 ? n[0] : 0;
    long long lanes;
    unsigned rules = 0u;
    int i, passes;
    memset(out, 0, sizeof *out);
    if (est__machine_ok(m, why, whylen))
        return -1;
    if (rank < 1 || rank > 7 || K < ((opts & EST_LM_ONE) ? 1u : 2u))
        return est_refuse(why, whylen, "a lane-major batch at rank %d of K = %zu: every extent and K at least 2", rank, K);
    for (i = 0; i < rank; i++)
        if (n[i] < 2)
            return est_refuse(why, whylen, "a lane-major batch at rank %d of K = %zu: every extent and K at least 2", rank, K);
    if (rank >= 2 && !nat)
        return est_refuse(why, whylen, "a lane-major batch at rank %d: estimate plans natural order there", rank);
    out->rank = rank;
    out->N1 = N1;
    out->N2 = rank >= 2 ? n[1] : 0;
    out->N3 = rank >= 3 ? n[2] : 0;
    for (i = 3; i < rank; i++)
        out->Nx[i - 3] = n[i];
    out->K = K;
    out->T = T > 1 ? T : 1;
    out->nat = nat;
    if ((opts & EST_LM_ZCP) && rank == 1 && nat && vfft_zcp_band_lanes(N1, K) &&
        !((opts & EST_LM_OUT) && est__lm_col_ahead(N1, K, out->T)))
    {
        out->zcp = 1;
        vfft_zcv_cut_of(N1, K, out->T, m->l1d, m->l2, &out->zc);
        return 0;
    }
    lanes = est__lm_lanes(out); //! in 64 bits: the count may exceed the range of an int
    //! A natural pass: the sets counted in the lane-major way; on one thread, one stage is allowed.
    if (nat)
        rules = EST_ND_R_LMSET | ((out->T > 1 || (opts & EST_LM_MT)) ? 0u : EST_ND_R_LMONE);
    if (est_col_plan_r(m, N1, lanes, nat, rules, &out->col, why, whylen))
        return -1;
    /* A batch of rank 1 above the L1 cache: the chain of a walk without bands. A natural power
     * of two that the check of the sets reads keeps its chain: it is counted in the lane-major
     * way, as the first axis of a 2D or 3D batch over the same rows and lanes. */
    if (rank == 1 && (opts & EST_LM_UNB) && 16LL * N1 * lanes > m->l1d &&
        !(nat && est_is_pow2(N1) && est__col_set_reach(m, N1, lanes)))
        (void)est__col_unbanded_r(m, &out->col, nat && est__col_set_reach(m, N1, lanes));
    //! A batch of rank 2 or more, and a real batch read in pairs, thread two passes.
    passes = (rank >= 2 || (opts & EST_LM_PAIR)) ? 2 : 1;
    if ((opts & EST_LM_TPC) && out->col.rd_n > 0 &&
        est__prime_turned(m, N1, out->col.R[0], lanes, est__lm_pass_threads(m, &out->col, N1, lanes, out->T, passes)) &&
        est__col_blu(m, &out->col, why, whylen))
        return -1;
    if (out->col.tpc == 1 && est__child_1d(m, N1, VFFT_PLACEMENT_IN, &out->tpcp, "the turned prime pass", why, whylen))
        return -1;
    /* Threaded, past the serial bound. A turned column takes the threaded walk by lanes
     * (mtarm 0, in est__lm_threaded). A verdict whose form gives one worker is taken back
     * (est__lm_team). */
    if (est__lm_pass_threads(m, &out->col, N1, lanes, out->T, passes) > 1 &&
        (out->col.tpc != 1 || lanes >= EST_ND_TPC_MT_LANES))
    {
        est__lm_threaded(m, out, lanes);
        est__lm_team(m, out, lanes);
    }
    if (rank >= 2)
    {
        if (!(out->child = (est_planlm_t *)vfft_plain_calloc(1, sizeof *out->child)))
            return est_refuse(why, whylen, "out of memory");
        if (est_plan_lm_n(m, rank - 1, n + 1, K, 1, 1, out->child, why, whylen))
        {
            free(out->child);
            out->child = NULL;
            return -1;
        }
    }
    return 0;
}

//! The trial build.

/*! The trial build of a lane-major batch, as its create builds from the row: the column pass
 *  (est__preflight_col) over the lanes of the batch, without bands; the serial tile, which
 *  is the walk or a width of the create that the policy allows (vfft_policy_lm_tile_ok); at
 *  T > 1, threaded choices that the race of the create could have recorded (_lm_race: the
 *  threaded walk; strips over the lanes of each worker, or at a width of the create; none
 *  through the Bluestein, and the tile only where it can run the pass); the plan of the
 *  turned prime pass; and the child of the blocks. Returns 0, or -1 with the reason. */
static inline int est__preflight_lm(const est_planlm_t *p, char *why, size_t whylen)
{
    char w2[400], sh[64];
    const long long lanes = est__lm_lanes(p);
    int lad[6], n, i, in;
    est__lm_shape(p, sh, sizeof sh);
    if (p->zcp)
    {
        if (p->rank != 1 || !p->nat || p->child || p->zc.threads > p->T || !vfft_zcv_cut_legal(p->N1, p->K, &p->zc))
            return est_refuse(why, whylen, "the lane-major batch %s T=%d: ZCP does not run the cut %s", sh, p->T,
                              vfft_zcv_cut_text(&p->zc, w2, sizeof w2));
        return 0;
    }
    if (est__preflight_col(&p->col, w2, sizeof w2))
        return est_refuse(why, whylen, "the lane-major batch %s: %s", sh, w2);
    if (p->col.N != p->N1 || p->col.w != lanes || p->col.nat != p->nat || p->col.wl)
        return est_refuse(why, whylen, "the lane-major batch %s: the column pass is not its pass over %lld lanes", sh, lanes);
    if (p->sw)
    {
        n = _il2d_sw_ladder(p->N1, (size_t)lanes, 1, lad, 6);
        for (i = 0, in = 0; i < n; i++)
            in |= lad[i] == p->sw;
        if (!in || !vfft_policy_lm_tile_ok(p->sw, (size_t)lanes, p->col.nat && p->col.nst > 1))
            return est_refuse(why, whylen, "the lane-major batch %s: the serial tile %d is not one its door races", sh, p->sw);
    }
    if (p->T > 1)
    {
        n = _il2d_sw_ladder(p->N1, (size_t)lanes, p->T, lad, 6);
        for (i = 0, in = (p->msw == 0); i < n; i++)
            in |= lad[i] == p->msw;
        /* A turned prime pass threads by lanes, through its copies (_il2d_cols_mt_desc in
         * il/rank2/il2d_tier.h): the threaded walk, mtarm 0. The first axis of a real batch
         * names it; the complex recipe keeps such a column serial. The walk is allowed only
         * where the tile cannot run the pass. */
        if ((p->cmt != 0 && p->cmt != 1) || (!p->cmt && (p->mtarm || p->msw)) ||
            (p->cmt && (p->mtarm == 1 ? p->col.blu > 0 || !in
                        : p->mtarm == 2 ? !est__lm_tile(p) || p->msw
                        : p->mtarm != 0 || p->msw || est__lm_tile(p))))
            return est_refuse(why, whylen, "the lane-major batch %s T=%d: cmt=%d mtarm=%d msw=%d is no threaded verdict its "
                              "door serves", sh, p->T, p->cmt, p->mtarm, p->msw);
    }
    else if (p->cmt || p->mtarm || p->msw)
        return est_refuse(why, whylen, "the lane-major batch %s: a threaded verdict on one thread", sh);
    if (p->col.tpc == 1 && est__preflight_child(&p->tpcp, p->N1, VFFT_PLACEMENT_IN, "the turned prime pass", why, whylen))
        return -1;
    if (p->rank >= 2)
    {
        const est_planlm_t *c = p->child;
        if (!c || c->rank != p->rank - 1 || !est__lm_child_shape(p, c) || c->K != p->K || c->T != 1 || !c->nat)
            return est_refuse(why, whylen, "the lane-major batch %s: the block child is not the batch one rank down, one "
                              "thread, natural", sh);
        if (est__preflight_lm(c, w2, sizeof w2))
            return est_refuse(why, whylen, "the lane-major batch %s, its block child: %s", sh, w2);
    }
    else if (p->child)
        return est_refuse(why, whylen, "the lane-major batch %s: a block child at rank 1", sh);
    return 0;
}

//! The rows.

/*! The key of the row of the batch, as its create makes
 *  it (il/rank1/lm_batch_il.h, il/rank2/lm_batch2d_il.h, il/rank3/lm_batch3d_il.h). */
static inline void est__lm_key(vw2_ilcol_key_t *ck, const est_planlm_t *p)
{
    memset(ck, 0, sizeof *ck);
    ck->rank = p->rank;
    ck->n0 = p->N1;
    if (p->rank == 1)
        ck->n1 = p->K;
    else if (p->rank == 2)
    {
        ck->n1 = (size_t)p->N2;
        ck->n2 = p->K;
    }
    else
    {
        ck->n1 = (size_t)p->N2;
        ck->n2 = (size_t)p->N3;
        ck->q = p->K;
        memcpy(ck->nx, p->Nx, sizeof ck->nx); //! rank 4 to 7: the extents after the third
    }
    ck->ord = p->nat ? VW2_ORD_NAT : VW2_ORD_SCR;
    ck->nthreads = p->T;
    ck->lm = 1;
}
/*! Writes the choices of the column pass on the row ck: the tokens of the column (no bands,
 *  and nothing on how rows run), sw, at T > 1 the threaded choices cmt, mtarm and msw, and
 *  the plan of the turned prime pass under tpc_. The row of a real batch is written here
 *  too (il/estimate/real_estimate_lm_il.h). sh names the batch in a message. Returns 0, or
 *  -1 with the reason. */
static inline int est__put_lm_row(vw2_store_t *st, const vw2_ilcol_key_t *ck, const est_planlm_t *p, const char *sh,
                                  char *why, size_t whylen)
{
    vw2_key_t key;
    if (est__put_col(st, ck, &p->col, -1, 0, why, whylen))
        return -1;
    if (vw2_ilcol_tok_seti(st, ck, "sw", p->sw) != VW2_OK)
        return est_refuse(why, whylen, "the lane-major batch %s: its row was refused by the store's writers", sh);
    /* The row of a real batch: its create reads the choice of the turned prime pass under the
     * name of the direction (tpc and tpc_c2r; _il2d_tpc_tok in il/rank2/il2d_tier.h). The real
     * recipe is for both directions, so both names are written. */
    if (ck->real && p->col.tpc >= 0 && vw2_ilcol_tok_seti(st, ck, "tpc_c2r", p->col.tpc) != VW2_OK)
        return est_refuse(why, whylen, "the lane-major batch %s: its row was refused by the store's writers", sh);
    if (p->T > 1 &&
        (vw2_ilcol_tok_seti(st, ck, "cmt", p->cmt) != VW2_OK || vw2_ilcol_tok_seti(st, ck, "mtarm", p->mtarm) != VW2_OK ||
         vw2_ilcol_tok_seti(st, ck, "msw", p->msw) != VW2_OK))
        return est_refuse(why, whylen, "the lane-major batch %s: its threaded verdict was refused by the store's writers", sh);
    vw2__ilcol_key(ck, &key);
    if (p->col.tpc == 1 && est__put_child(st, &key, "tpc_", &p->tpcp, p->N1, VFFT_PLACEMENT_IN, why, whylen))
        return -1;
    return 0;
}
/*! Writes the rows of the batch into st: the choices of the column pass (est__put_lm_row),
 *  and the rows of the child of the blocks under rp_. Those are written into a store of
 *  their own and moved with vfft_child_row_update of the create, as est__put_child moves a
 *  1D child plan. Returns 0, or -1 with the reason. */
static inline int est_put_rows_lm(vw2_store_t *st, const est_planlm_t *p, char *why, size_t whylen)
{
    vw2_ilcol_key_t ck;
    vw2_key_t key;
    char sh[64];
    est__lm_key(&ck, p);
    est__lm_shape(p, sh, sizeof sh);
    if (p->zcp)
    {
        vw2_ilcol_zcp_t row;
        _lmz_to_row(&row, &p->zc);
        if (vw2_ilcol_zcp_bank(st, &ck, &row, 0.0) != VW2_OK)
            return est_refuse(why, whylen, "the lane-major batch %s: its row was refused by the store's writers", sh);
        return 0;
    }
    if (est__put_lm_row(st, &ck, p, sh, why, whylen))
        return -1;
    vw2__ilcol_key(&ck, &key);
    if (p->child)
    {
        struct vfft_wisdom_s *C = vfft_child_store_new();
        int ok;
        if (!C)
            return est_refuse(why, whylen, "out of memory");
        if (est_put_rows_lm(&C->vw2, p->child, why, whylen))
        {
            vfft_child_store_free(C);
            return -1;
        }
        ok = vfft_child_row_update(st, &key, "rp_", C);
        vfft_child_store_free(C);
        if (!ok)
            return est_refuse(why, whylen, "the lane-major batch %s: its block child could not be put on its row", sh);
    }
    return 0;
}

//! The plan that the create built.

/*! Checks the column pass that the create built against that of the recipe: the column, the
 *  serial tile, at T > 1 the threaded choices, and the plan of the turned prime pass. The
 *  pass of a real batch is checked here too (il/estimate/real_estimate_lm_il.h). sh names
 *  the batch in a message. */
static inline int est__check_lm_pass(const struct vfft_plan_s *h, const est_planlm_t *p, const char *sh, char *why,
                                     size_t whylen)
{
    if (est__check_col(&h->il2d_col, &p->col, why, whylen))
        return -1;
    if (h->il2d_col.wc != p->sw)
        return est_refuse(why, whylen, "the lane-major batch %s: the door serves the serial tile %d, the recipe %d", sh,
                          h->il2d_col.wc, p->sw);
    if (p->T > 1 && (h->nthreads != p->T || h->il2d_col.colmt != p->cmt || h->il2d_col.natarm != p->mtarm ||
                     h->il2d_col.msw != p->msw))
        return est_refuse(why, whylen, "the lane-major batch %s: the door serves T=%d cmt=%d mtarm=%d msw=%d, the recipe T=%d "
                          "cmt=%d mtarm=%d msw=%d", sh, h->nthreads, h->il2d_col.colmt, h->il2d_col.natarm, h->il2d_col.msw,
                          p->T, p->cmt, p->mtarm, p->msw);
    if (p->col.tpc == 1 &&
        est__check_child(h->il2d_col.tpcplan, &p->tpcp, p->N1, VFFT_PLACEMENT_IN, "turned prime pass's plan", why, whylen))
        return -1;
    return 0;
}
/*! Checks the lane-major batch against its recipe: the shape, the column pass
 *  (est__check_lm_pass), and the child of the blocks. */
static inline int est__check_lm(const struct vfft_plan_s *h, const est_planlm_t *p, char *why, size_t whylen)
{
    char sh[64];
    est__lm_shape(p, sh, sizeof sh);
    if (!h || !h->lm || h->N != p->N1 || h->N2 != p->N2 || h->N3 != p->N3 || h->N4 != p->Nx[0] || h->N5 != p->Nx[1] ||
        h->N6 != p->Nx[2] || h->N7 != p->Nx[3] || h->K != p->K)
        return est_refuse(why, whylen, "the door built no lane-major batch %s", sh);
    if (p->zcp || h->lmz)
    {
        char got[96], want[96];
        if (p->zcp && h->lmz && h->nthreads == p->T && vfft_zcv_cut_same(&h->lmz->cut, &p->zc))
            return 0;
        return est_refuse(why, whylen, "the lane-major batch %s T=%d: the door serves %s, the recipe %s", sh, p->T,
                          h->lmz ? vfft_zcv_cut_text(&h->lmz->cut, got, sizeof got) : "the column pass",
                          p->zcp ? vfft_zcv_cut_text(&p->zc, want, sizeof want) : "the column pass");
    }
    if (est__check_lm_pass(h, p, sh, why, whylen))
        return -1;
    if (p->child)
    {
        char w2[400];
        if (est__check_lm(h->lm_row, p->child, w2, sizeof w2))
            return est_refuse(why, whylen, "the lane-major batch %s, its block child: %s", sh, w2);
    }
    return 0;
}

//! The build.

/*! Builds the plan of the recipe p of the lane-major request cfg, with nothing measured.
 *  Returns the plan, or NULL with the reason in why and the outcome in rep (which may be
 *  NULL). cfg is the request as vfft_create translated it: interleaved, complex, lane-major
 *  with K = p->K, with the rank, the shape, the order and the thread count of the recipe.
 *  Its store and its flag for saving are not used. The create lock is held from the trial
 *  build to the end. The caller owns the plan (vfft_destroy). */
static inline struct vfft_plan_s *est_build_lm(const est_planlm_t *p, const vfft_cfg_t *cfg, est_build_report_t *rep,
                                               char *why, size_t whylen)
{
    est_build_report_t lrep;
    struct vfft_wisdom_s *S = NULL;
    struct vfft_plan_s *h = NULL;
    est__meter_t m0;
    if (!rep)
        rep = &lrep;
    memset(rep, 0, sizeof *rep);
    rep->status = EST_REFUSED;
    if (why && whylen)
        why[0] = 0;
    if (!p || !cfg || cfg->transform != VFFT_C2C || cfg->layout != VFI_LAYOUT_IL ||
        cfg->batch_geom != VFFT_BATCH_LANE_MAJOR || !vfft_policy_batch_lane_major(cfg) || cfg->howmany != p->K ||
        cfg->dims != p->rank || cfg->n[0] != p->N1 || (p->rank >= 2 && cfg->n[1] != p->N2) ||
        (p->rank >= 3 && cfg->n[2] != p->N3) ||
        (p->rank > 3 && memcmp(cfg->n + 3, p->Nx, sizeof(int) * (size_t)(p->rank - 3))) ||
        (cfg->nthreads > 1 ? cfg->nthreads : 1) != p->T ||
        (cfg->order == VFI_ORDER_SCRAMBLED) == (p->nat != 0))
    {
        est_refuse(why, whylen, "estimate builds a lane-major interleaved c2c batch at the recipe's shape, K, order and "
                   "thread count");
        return NULL;
    }
    vfft_env_init();      //! the floating-point mode of a create, for the trial build
    _vfft_create_lock();  //! recursive; the trial build uses the statics of a create
    _vfft_create_depth++; //! inside a create, a read of the clock enters a scope
    vfft_replay_begin();  //! to the unlock: no developer switch, and nothing measured
    est__meter_read(&m0);
    if (est__preflight_lm(p, why, whylen))
        goto out;
    if (!(S = vfft_child_store_new()))
    {
        est_refuse(why, whylen, "out of memory");
        goto out;
    }
    if (est_put_rows_lm(&S->vw2, p, why, whylen))
        goto out;
    h = est__replay(S, cfg, &m0, rep, why, whylen);
    if (h && est__check_lm(h, p, why, whylen))
    {
        rep->status = EST_NOPLAN;
        vfft_destroy((vfft_plan)h);
        h = NULL;
    }
    else if (h)
        rep->status = EST_BUILT;
out:
    vfft_child_store_free(S);
    vfft_replay_end(NULL, 0);
    if (--_vfft_create_depth == 0)
        _vfft_scope_create_done(); //! leaves a scope that a read of the clock entered
    _vfft_create_unlock();
    return h;
}

/*! The estimate create of a lane-major batch (from _vfft_create_estimate): the recipe, and
 *  the build. Returns NULL with the reason in the error record (vfft_error). */
static vfft_plan _vfft_create_estimate_lm(const est_machine_t *m, const vfft_cfg_t *cfg)
{
    char why[640];
    struct vfft_plan_s *h = NULL;
    est_planlm_t p;
    if (!vfft_policy_batch_lane_major(cfg) || cfg->transform != VFFT_C2C)
        snprintf(why, sizeof why, "the lane-major door does not serve this request (it serves C2C at howmany >= 2 "
                 "with every extent at least 2)");
    else if (!est__plan_lm_n(m, cfg->dims, cfg->n, cfg->howmany, cfg->nthreads, cfg->order != VFI_ORDER_SCRAMBLED,
                             EST_LM_TPC | EST_LM_UNB | EST_LM_ZCP | (cfg->placement == VFFT_INPLACE ? 0 : EST_LM_OUT), &p,
                             why, sizeof why))
    {
        h = est_build_lm(&p, cfg, NULL, why, sizeof why);
        est_free_lm(&p);
    }
    if (!h)
        _vfft_warn(EST_WARN_PREFIX "%s", why);
    return (vfft_plan)h;
}

#endif // VFFT_IL_C2C_ESTIMATE_LM_IL_H
