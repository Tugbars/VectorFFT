/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/*!
 * @file il_flatdit.h
 * @brief The flat chain: the engine of the 1D interleaved complex transform for lengths with
 *        odd factors.
 *
 * How it works. N = R[0] x ... x R[K-1], with any radices that have kernels, odd ones
 * included. Every stage works in place on one work plane, and no stage moves an element to
 * another position: the stride between the legs shrinks from stage to stage.
 * @verbatim
 *   stage 0      the kernel without twiddles (n1c): R[0] legs, D0 = N / R[0] apart, on D0
 *                columns. The result of leg p stays in the place of leg p.
 *   stage s      legs D_s = N / (R[0] x ... x R[s]) apart; one block spans R[s] x D_s
 *                elements and holds D_s columns. The runs are long in the early stages and
 *                short in the late ones. The twiddle of a block depends only on the digits
 *                that the earlier stages produced, so it is the same along the whole run of
 *                a block: one twiddle record for each block and leg.
 *   last stage   D = 1. Its stores go to the output in natural order: each block writes
 *                from the work plane to its natural position in zout. So the output is in
 *                natural order with no pass that reorders.
 * @endverbatim
 * The kernel of a stage has several forms. A stage with long runs takes t2cp (one broadcast
 * twiddle for each block) or msz (separate real and imaginary values in the registers). A
 * stage whose run is at most VFFT_ILFD_TAIL_D columns cannot fill a vector from one block,
 * so it takes a kernel whose lanes come from several blocks: t2cs; or t2csg, which generates
 * its twiddles; or t2csgn, which also loops over the groups itself.
 *
 * Both directions; natural and scrambled order; in place and out of place. This file is the
 * serial engine; il/rank1/il_flatdit_mt.h runs it on several threads.
 *
 * How an execute runs. A create turns the forms of the stages into lists of calls
 * (vfft_ilfd_bind): for each stage the kernel, its buffers, its tables, its strides and its
 * counts. An execute walks a list and calls. It divides nothing, looks nothing up, and
 * branches on no form.
 */
#ifndef VFFT_IL_FLATDIT_H
#define VFFT_IL_FLATDIT_H

#include "tw_exact.h" // cos and sin of 2 pi p / n, rounded once, for the twiddle tables
#include "il2p.h"

//! The most stages of a flat chain.
#define VFFT_ILFD_MAX_K 10
/*! A stage whose run is at most this many columns takes a kernel for columns that stand a
 *  stride apart: a column is then one block, and the lanes of a vector fill from blocks. */
#ifndef VFFT_ILFD_TAIL_D
#define VFFT_ILFD_TAIL_D 4
#endif

/*!
 * @brief How a call record is run.
 * @verbatim
 *   _ILFD_ONE   one kernel call: stage 0, msz, t2csgn, and t2cp with its loop over blocks
 *               inside (OGs is the number of blocks, Gs the pitch of a block)
 *   _ILFD_COL   t2csg: one call for each group and column
 *   _ILFD_BLK   t2cp, one call for each block, with redirected stores: a natural last stage
 *               whose radix has no kernel for short runs
 *   _ILFD_RD    a Rader stage (il/rank1/il_rader_stage.h): a prime radix above the kernels,
 *               over the columns t to t + count
 * @endverbatim
 */
enum { _ILFD_ONE = 0,
       _ILFD_COL = 1,
       _ILFD_BLK = 2,
       _ILFD_RD = 3 };
//! Which buffer a record reads and writes: the work plane, the input, the output, none.
enum { _ILFD_STG = 0, _ILFD_ZIN = 1, _ILFD_ZOUT = 2, _ILFD_NUL = 3 };
/*! One call of a stage, ready to make: the kernel, the buffers, the tables, the strides and
 *  the counts, all worked out from the forms of the plan when the lists are built
 *  (vfft_ilfd_bind). An execute walks a list of these and calls: for each call it divides
 *  nothing, looks nothing up, and branches on no form and no direction. */
typedef struct {
    vfft_il2p_fn fn;
    int op, in_sel, out_sel;
    const vfft_real *a1;                        //!< the second argument of the kernel: the table of positions of t2csgn
    //! The fourth argument: the sequence of the groups (t2csgn, the natural last stage).
    vfft_real *a3;
    const vfft_real *tw, *t2;
    size_t Ls, Gs, OLs, OGs, count;
    size_t D, L, G, ngrp, nb, tw_step, t2_step; //!< the loop bounds of a record that makes many calls
    //! The natural position of the first block of each group, or of each block; NULL for in place.
    const size_t *obase;
    /*! Tiles. A record inside the tiled stages holds the counts of one tile above, and moves
     *  its buffers and tables on by these steps from tile to tile. All zero: the record runs
     *  once, over the whole plane. */
    size_t in_tstep, out_tstep, tw_tstep, t2_tstep, a1_tstep, g_tstep;
    void *rd;                                   //!< a Rader stage: its engine
    //! A Rader stage: 0 forward, 1 backward; and the work buffer of the thread.
    int rdir, rdslot;
} vfft_ilfd_call_t;

//! The plan of a flat chain.
typedef struct {
    int N, K;
    int R[VFFT_ILFD_MAX_K];
    size_t D[VFFT_ILFD_MAX_K];         //!< the stride between the legs at stage s, which is also its run length
    size_t nblk[VFFT_ILFD_MAX_K];      //!< the number of blocks at stage s
    vfft_il2p_fn lf;                   //!< the forward kernel of stage 0 (n1c)
    vfft_il2p_fn f[VFFT_ILFD_MAX_K];   //!< t2cp forward: one twiddle for each block
    vfft_il2p_fn fcs[VFFT_ILFD_MAX_K]; //!< t2cs or t2csg forward, for a stage of short runs
    int tail[VFFT_ILFD_MAX_K];         //!< which of the two: 1 t2cs, 2 t2csg
    vfft_real *t2g[VFFT_ILFD_MAX_K];   //!< t2csg: the table T2, t2nb[s] records for each group
    vfft_il2p_fn fgl[VFFT_ILFD_MAX_K]; //!< t2csgn forward, where it exists
    //! 1: the stage runs on t2csgn. The default where it exists; VFFT_ILFD_NO_GL turns it off.
    int gl[VFFT_ILFD_MAX_K];
    //! t2csg: the number of base twiddles of the radix (vfft_il2p_gen2_bases, il/rank1/il2p.h).
    int t2nb[VFFT_ILFD_MAX_K];
    size_t *ipb[VFFT_ILFD_MAX_K];      //!< t2csgn in place: where each group starts, in complex elements
    /*! Last stage: the groups in the sequence of their natural positions, so that consecutive
     *  groups fill adjacent lines of the output; NULL for the sequence of the blocks. */
    size_t *gorder;
    int gord;                          //!< 1: t2csgn gets gorder. The default; VFFT_ILFD_NO_GORD turns it off
    /*! 1 for scrambled order: the last forward stage writes its blocks in their own sequence, which
     *  is the digit-reversed order, with no table; the backward transform undoes that with the
     *  stages in reverse, each transposed. It needs scr_ok. */
    int scr;
    /*! The transposed kernels, for the backward transform of scrambled order. They read the
     *  conjugated tables of the backward transform of natural order. scr_ok: every stage has
     *  its transposed kernel. */
    vfft_il2p_fn fbt[VFFT_ILFD_MAX_K], fcsbt[VFFT_ILFD_MAX_K], fglbt[VFFT_ILFD_MAX_K], fzbt[VFFT_ILFD_MAX_K];
    int scr_ok;
    vfft_il2p_fn fz[VFFT_ILFD_MAX_K];  //!< msz forward
    /*! Msz: the twiddles, R - 1 records for each block; not NULL where the stage can run on msz
     *  (every stage before the last). */
    vfft_real *tz[VFFT_ILFD_MAX_K];
    //! 1: the stage runs on msz. The default where it can; VFFT_ILFD_NO_MSZ turns it off.
    int msz[VFFT_ILFD_MAX_K];
    /*! The forward twiddles: for t2cp, R - 1 records for each block; for t2cs, R - 1 records for
     *  each pair of blocks of each group. */
    vfft_real *tf[VFFT_ILFD_MAX_K];
    /*! The backward transform of natural order: the same stages in the same sequence and the
     *  same forms, with the backward kernels and conjugated tables. bwd_ok is 0 when a stage
     *  has no backward kernel (a stage on t2cs): such a plan serves forward only, and a create
     *  refuses it. */
    vfft_il2p_fn lb;
    vfft_il2p_fn fb[VFFT_ILFD_MAX_K], fcsb[VFFT_ILFD_MAX_K], fglb[VFFT_ILFD_MAX_K], fzb[VFFT_ILFD_MAX_K];
    vfft_real *tfb[VFFT_ILFD_MAX_K], *t2gb[VFFT_ILFD_MAX_K], *tzb[VFFT_ILFD_MAX_K];
    int bwd_ok;
    size_t *natbase;                   //!< last stage: the natural position of each block
    vfft_real *stg;                    //!< the work plane: N complex elements
    /*! The lists of calls that an execute walks: cf forward, cb backward in natural order, ct
     *  backward in scrambled order; one record for each stage, in the sequence in which they
     *  run. The forms above are their source: vfft_ilfd_bind builds the lists from them, and
     *  everything that changes a form must call it again. */
    vfft_ilfd_call_t cf[VFFT_ILFD_MAX_K], cb[VFFT_ILFD_MAX_K], ct[VFFT_ILFD_MAX_K];
    /*! Tiles. tw is the tile width in complex elements, which is one block of stage tcut; 0
     *  for none. The width is the input, and the stage follows from it. The stages from tcut
     *  on run one tile after another: in natural order up to the stage before the last, whose
     *  stores fill the output line by line only across the whole plane; in scrambled order
     *  up to the last. The width is measured (il/rank1/il_flatdit_race.h), stored on the row,
     *  and checked by vfft_ilfd_apply_tw. tlo and thi are the tiled records of cf and cb;
     *  ntile = N / tw. */
    int tw, tcut, ntile, tlo, thi;
    /*! The threaded form (il/rank1/il_flatdit_mt.h): mt is 0 serial, 1 blocks, 2 tiles,
     *  measured at the thread count mt_t; mt_tw is its tile width. mtb holds the units of
     *  work for mt_t threads; NULL until they are built. */
    int mt, mt_t, mt_tw;
    void *mtb;
    /*! Rader stages (il/rank1/il_rader_stage.h): rd[s] is not NULL where stage s is a prime
     *  radix above the kernels. has_rd: the chain has one. Such a chain has no scrambled
     *  order and no tiles. */
    void *rd[VFFT_ILFD_MAX_K];
    int has_rd;
} vfft_ilfd_plan_t;

/* The Rader stage plugs in through these pointers. il/rank1/il_rader_stage.h sets them when
 * it is included after this file; without it no Rader stage is built, and a create fails
 * where a kernel is missing. */
static int (*_ilfd_rd_build_hook)(vfft_ilfd_plan_t *, int);
static void (*_ilfd_rd_last_hook)(vfft_ilfd_plan_t *, int);
static void (*_ilfd_rd_free_hook)(void *);
static void (*_ilfd_rd_run_hook)(const vfft_ilfd_plan_t *, const vfft_ilfd_call_t *, size_t, size_t,
                                 const vfft_real *, vfft_real *);
static int (*_ilfd_rd_mt_hook)(vfft_ilfd_plan_t *, int);
static size_t (*_ilfd_rd_width_hook)(const void *); //!< the width of the window of the stage: the unit of threaded work

static inline void vfft_ilfd_bind(vfft_ilfd_plan_t *p);

//! Destroys the plan of a flat chain.
static inline void vfft_ilfd_destroy(vfft_ilfd_plan_t *p)
{
    int s;
    if (!p) return;
    for (s = 0; s < VFFT_ILFD_MAX_K; s++) {
        vfft_aligned_free(p->tf[s]); vfft_aligned_free(p->t2g[s]); vfft_aligned_free(p->tz[s]);
        vfft_aligned_free(p->tfb[s]); vfft_aligned_free(p->t2gb[s]); vfft_aligned_free(p->tzb[s]);
    }
    free(p->gorder);
    for (s = 0; s < VFFT_ILFD_MAX_K; s++) free(p->ipb[s]);
    free(p->natbase);
    vfft_apart_free(p->stg);
    free(p->mtb);
    for (s = 0; s < VFFT_ILFD_MAX_K; s++) if (p->rd[s] && _ilfd_rd_free_hook) _ilfd_rd_free_hook(p->rd[s]);
    free(p);
}

/*! Gives the natural index of block b at stage s. A block stands for one value of the digits
 *  that the earlier stages produced, the digit of stage 0 the most significant in b. */
static inline size_t _ilfd_block_Q(const vfft_ilfd_plan_t *p, int s, size_t b)
{
    size_t dig[VFFT_ILFD_MAX_K], Q = 0, W = 1, rem = b;
    int j;
    for (j = s - 1; j >= 0; j--) { dig[j] = rem % (size_t)p->R[j]; rem /= (size_t)p->R[j]; }
    for (j = 0; j < s; j++) { Q += dig[j] * W; W *= (size_t)p->R[j]; }
    return Q;
}
//! What a table builder needs to ask for the natural index of block b x G at stage s.
typedef struct { const vfft_ilfd_plan_t *p; int s; size_t G; } _ilfd_q_t;
//! The callback of the table builders: the natural index of block b x G.
static inline size_t _ilfd_q(const void *ctx, size_t b)
{
    const _ilfd_q_t *c = (const _ilfd_q_t *)ctx;
    return _ilfd_block_Q(c->p, c->s, b * c->G);
}

/*!
 * @brief Creates the plan of a flat chain.
 *
 * It looks up, for every stage, each kernel form that exists, and builds the tables of all
 * of them. Which form a stage runs is a field of the plan with a default; a measurement may
 * change it afterwards (il/rank1/il_flatdit_race.h) without building a table again. A stage
 * whose radix has no kernel becomes a Rader stage when the radix is prime. The create
 * returns NULL when the chain cannot be built.
 *
 * @param N  the length
 * @param R  the radices, the first stage first
 * @param K  the number of stages
 * @return the plan, or NULL
 */
static inline vfft_ilfd_plan_t *vfft_ilfd_create_chain(int N, const int *R, int K)
{
    vfft_ilfd_plan_t *p;
    long prod = 1;
    int s;
    size_t D;
    if (N < 4 || K < 2 || K > VFFT_ILFD_MAX_K) return 0;
    for (s = 0; s < K; s++) { if (R[s] < 2) return 0; prod *= R[s]; }
    if (prod != (long)N) return 0;
    p = (vfft_ilfd_plan_t *)vfft_plain_calloc(1, sizeof(*p));
    if (!p) return 0;
    p->N = N; p->K = K;
    for (s = 0; s < K; s++) p->R[s] = R[s];
    p->bwd_ok = 1;
    p->scr_ok = 1;
    D = (size_t)N;
    for (s = 0; s < K; s++) {
        D /= (size_t)R[s];
        p->D[s] = D;
        p->nblk[s] = (size_t)N / ((size_t)R[s] * D);
        /* Stage 0: the kernel without twiddles, in both directions; or a Rader stage, for a
         * prime radix above the kernels. */
        if (s == 0) {
            p->lf = vfft_il2p_n1c_fn(R[0], 0);
            p->lb = vfft_il2p_n1c_fn(R[0], 1);
            if (!p->lf || !p->lb) {
                p->lf = p->lb = 0;
                if (!_ilfd_rd_build_hook || !_ilfd_rd_build_hook(p, 0)) { vfft_ilfd_destroy(p); return 0; }
            }
        }
        if (s >= 1) {
            const size_t nb = p->nblk[s];
            /* The modulus of the twiddles is the product of the radices up to and with this
             * stage, N / D_s, and not the span of a block. */
            const size_t L = (size_t)N / D;
            const size_t recs_blk = (size_t)(R[s] - 1);
            vfft_real *tf;
            size_t bi;
            int l, lane;
            /* msz: every stage before the last can run on it, whatever its run. Its tables are
             * built beside those of the other forms, so that the form of a stage can be
             * switched on one plan. */
            p->msz[s] = 0;
            if (s < K - 1 && vfft_il2p_msz_fn(R[s]) && vfft_il2p_msz_bwd_fn(R[s]) &&
                vfft_il2p_mszt_bwd_fn(R[s])) {
#if VFFT_IL_VW == 8
                const _ilfd_q_t q512 = { p, s, 1 };
                vfft_real *tz = (vfft_real *)vfft_aligned_alloc(vfft_vtw512_blocks_doubles(nb, R[s]) * sizeof(vfft_real));
                vfft_real *tzb = (vfft_real *)vfft_aligned_alloc(vfft_vtw512_blocks_doubles(nb, R[s]) * sizeof(vfft_real));
                if (!tz || !tzb) { vfft_aligned_free(tz); vfft_aligned_free(tzb); vfft_ilfd_destroy(p); return 0; }
                vfft_vtw512_blocks_splat(tz, nb, R[s], L, _ilfd_q, &q512, 0);
                vfft_vtw512_blocks_splat(tzb, nb, R[s], L, _ilfd_q, &q512, 1); //! backward: conjugated
#else
                vfft_real *tz = (vfft_real *)vfft_aligned_alloc(nb * recs_blk * 8 * sizeof(vfft_real));
                vfft_real *tzb = (vfft_real *)vfft_aligned_alloc(nb * recs_blk * 8 * sizeof(vfft_real));
                if (!tz || !tzb) { vfft_aligned_free(tz); vfft_aligned_free(tzb); vfft_ilfd_destroy(p); return 0; }
                for (bi = 0; bi < nb; bi++) {
                    const size_t Q = _ilfd_block_Q(p, s, bi);
                    for (l = 1; l < R[s]; l++) {
                        double c, sn; //! the angle is -2 pi p / L, so its sine is -sn
                        vfft_cs2pi_exact((long long)((size_t)l * Q % L), (long long)L, &c, &sn);
                        sn = -sn;
                        vfft_real *rf = tz + (bi * recs_blk + (size_t)(l - 1)) * 8;
                        vfft_real *rb = tzb + (bi * recs_blk + (size_t)(l - 1)) * 8;
                        for (lane = 0; lane < 4; lane++) {
                            rf[lane] = c; rf[4 + lane] = sn;
                            rb[lane] = c; rb[4 + lane] = -sn; //! backward: conjugated
                        }
                    }
                }
#endif
                p->tz[s] = tz; p->tzb[s] = tzb;
                p->fz[s] = vfft_il2p_msz_fn(R[s]);
                p->fzb[s] = vfft_il2p_msz_bwd_fn(R[s]);
                p->fzbt[s] = vfft_il2p_mszt_bwd_fn(R[s]);
                p->msz[s] = !vfft_dev_switch("VFFT_ILFD_NO_MSZ");
            }
            p->tail[s] = 0;
            if (D <= (size_t)VFFT_ILFD_TAIL_D) {
                if (vfft_il2p_t2csg_fn(R[s]) && !vfft_dev_switch("VFFT_ILFD_NO_GEN2")) p->tail[s] = 2;
                else if (vfft_il2p_t2cs_fn(R[s])) p->tail[s] = 1;
            }
            if (p->tail[s] == 2) {
                /* t2csg generates its twiddles from two tables. T1 (tw_re, for the stage): for
                 * each pair of blocks of a group, one record for each base, with the step of
                 * the twiddle from block to block inside a group, raised to the base. T2
                 * (tw_im, for each group): the twiddle of the first block of the group, raised
                 * to each base. The kernel forms each base twiddle as the product of the two,
                 * and the twiddles of the other legs from the bases (vfft_il2p_gen2_bases). */
                const size_t G = (size_t)R[s - 1], ngrp = nb / G, npair = (G + 1) / 2;
                size_t g, pp, W = 1;
                int j, t, b[VFFT_IL_GEN2_MAX_BASES];
                const int nbase = vfft_il2p_gen2_bases(R[s], b);
                for (j = 0; j < s - 1; j++) W *= (size_t)R[j];
                p->t2nb[s] = nbase;
                p->fcs[s] = vfft_il2p_t2csg_fn(R[s]);
                p->fgl[s] = vfft_il2p_t2csgn_fn(R[s]);
                p->gl[s] = (p->fgl[s] != 0) && !vfft_dev_switch("VFFT_ILFD_NO_GL");
                p->fcsb[s] = vfft_il2p_t2csg_bwd_fn(R[s]);
                p->fglb[s] = p->fgl[s] ? vfft_il2p_t2csgn_bwd_fn(R[s]) : 0;
                if (!p->fcsb[s] || (p->fgl[s] && !p->fglb[s])) p->bwd_ok = 0;
                p->fcsbt[s] = vfft_il2p_t2csgt_bwd_fn(R[s]);
                p->fglbt[s] = p->fgl[s] ? vfft_il2p_t2csgnt_bwd_fn(R[s]) : 0;
                if (!p->fcsbt[s] || (p->fgl[s] && !p->fglbt[s])) p->scr_ok = 0;
                if (p->fgl[s]) {
                    /* Where each group starts, in complex elements: for t2csgn in place, and
                     * for the last stage of scrambled order, which writes its blocks in their
                     * own sequence. */
                    size_t gg;
                    p->ipb[s] = (size_t *)vfft_plain_malloc(nb * sizeof(size_t));
                    if (!p->ipb[s]) { vfft_ilfd_destroy(p); return 0; }
                    //! The span of a block is R x D; L above is the modulus of the twiddles.
                    for (gg = 0; gg < ngrp; gg++) p->ipb[s][gg * G] = gg * G * (size_t)R[s] * D;
                }
#if VFFT_IL_VW == 8
                {
                    const _ilfd_q_t q512 = { p, s, G };
                    (void)npair; (void)pp;
                    tf = (vfft_real *)vfft_aligned_alloc(vfft_vtw512_step_bases_doubles(G, nbase) * sizeof(vfft_real));
                    p->tfb[s] = (vfft_real *)vfft_aligned_alloc(vfft_vtw512_step_bases_doubles(G, nbase) * sizeof(vfft_real));
                    p->t2g[s] = (vfft_real *)vfft_aligned_alloc(vfft_vtw512_group_bases_doubles(ngrp, nbase) * sizeof(vfft_real));
                    p->t2gb[s] = (vfft_real *)vfft_aligned_alloc(vfft_vtw512_group_bases_doubles(ngrp, nbase) * sizeof(vfft_real));
                    if (!tf || !p->tfb[s] || !p->t2g[s] || !p->t2gb[s]) { vfft_aligned_free(tf); vfft_ilfd_destroy(p); return 0; }
                    vfft_vtw512_step_fill_bases(tf, G, W, L, b, nbase, 0);
                    vfft_vtw512_step_fill_bases(p->tfb[s], G, W, L, b, nbase, 1); //! backward: conjugated
                    vfft_vtw512_group_bases_bcast(p->t2g[s], ngrp, L, _ilfd_q, &q512, b, nbase, 0);
                    vfft_vtw512_group_bases_bcast(p->t2gb[s], ngrp, L, _ilfd_q, &q512, b, nbase, 1);
                }
#else
                tf = (vfft_real *)vfft_aligned_alloc(npair * (size_t)nbase * 8 * sizeof(vfft_real));
                p->tfb[s] = (vfft_real *)vfft_aligned_alloc(npair * (size_t)nbase * 8 * sizeof(vfft_real));
                p->t2g[s] = (vfft_real *)vfft_aligned_alloc(ngrp * (size_t)nbase * 8 * sizeof(vfft_real));
                p->t2gb[s] = (vfft_real *)vfft_aligned_alloc(ngrp * (size_t)nbase * 8 * sizeof(vfft_real));
                if (!tf || !p->tfb[s] || !p->t2g[s] || !p->t2gb[s]) { vfft_aligned_free(tf); vfft_ilfd_destroy(p); return 0; }
                for (pp = 0; pp < npair; pp++)
                    for (t = 0; t < nbase; t++) {
                        vfft_real *rf = tf + (pp * (size_t)nbase + (size_t)t) * 8;
                        vfft_real *rb = p->tfb[s] + (pp * (size_t)nbase + (size_t)t) * 8;
                        for (j = 0; j < 2; j++) {
                            const size_t jj = 2 * pp + (size_t)j;
                            const unsigned long long idx = ((unsigned long long)b[t] * (unsigned long long)((W * jj) % L)) % L;
                            double c, sn; //! the angle is -2 pi p / L, so its sine is -sn
                            vfft_cs2pi_exact((long long)idx, (long long)L, &c, &sn);
                            sn = -sn;
                            rf[2 * j] = c; rf[2 * j + 1] = c;
                            rf[4 + 2 * j] = -sn; rf[4 + 2 * j + 1] = sn;
                            rb[2 * j] = c; rb[2 * j + 1] = c;
                            rb[4 + 2 * j] = sn; rb[4 + 2 * j + 1] = -sn; //! backward: conjugated
                        }
                    }
                for (g = 0; g < ngrp; g++) {
                    const size_t Q = _ilfd_block_Q(p, s, g * G);
                    for (t = 0; t < nbase; t++) {
                        const unsigned long long idx = ((unsigned long long)b[t] * (unsigned long long)(Q % L)) % L;
                        double c, sn; //! the angle is -2 pi p / L, so its sine is -sn
                        vfft_real *rg = p->t2g[s] + (g * (size_t)nbase + (size_t)t) * 8;
                        vfft_real *rgb = p->t2gb[s] + (g * (size_t)nbase + (size_t)t) * 8;
                        vfft_cs2pi_exact((long long)idx, (long long)L, &c, &sn);
                        sn = -sn;
                        for (lane = 0; lane < 4; lane++) {
                            rg[lane] = c; rg[4 + lane] = (lane & 1) ? sn : -sn;
                            rgb[lane] = c; rgb[4 + lane] = (lane & 1) ? -sn : sn; //! backward: conjugated
                        }
                    }
                }
#endif
                p->tf[s] = tf;
            } else if (!p->tail[s]) {
                //! t2cp: one digit for each call, so R - 1 twiddle records for each block.
                p->f[s] = vfft_il2p_t2cp_fn(R[s]);
                //! The backward kernel t2c: the conjugated twiddle, then the inverse butterflies.
                p->fb[s] = vfft_il2p_t2c_fn(R[s], 1);
                //! The transpose of t2cp: the inverse butterflies, then the conjugated twiddle.
                p->fbt[s] = vfft_il2p_t2cp_bwd_fn(R[s]);
                if (!p->f[s] || !p->fb[s]) {
                    //! No kernel for this radix: a prime above the kernels becomes a Rader stage.
                    p->f[s] = p->fb[s] = p->fbt[s] = 0;
                    if (!_ilfd_rd_build_hook || !_ilfd_rd_build_hook(p, s)) { vfft_ilfd_destroy(p); return 0; }
                    continue;
                }
                if (!p->fbt[s]) p->scr_ok = 0;
                {
                    const _ilfd_q_t qb = { p, s, 1 };
                    tf = (vfft_real *)vfft_aligned_alloc(vfft_il_t2c_doubles(nb, R[s]) * sizeof(vfft_real));
                    p->tfb[s] = (vfft_real *)vfft_aligned_alloc(vfft_il_t2c_doubles(nb, R[s]) * sizeof(vfft_real));
                    if (!tf || !p->tfb[s]) { vfft_aligned_free(tf); vfft_ilfd_destroy(p); return 0; }
                    vfft_il_t2c_fill(tf, nb, R[s], L, _ilfd_q, &qb, 0);
                    vfft_il_t2c_fill(p->tfb[s], nb, R[s], L, _ilfd_q, &qb, 1); //! backward: conjugated
                }
                p->tf[s] = tf;
            } else {
                //! t2cs has no backward kernel: the plan serves forward only.
                p->bwd_ok = 0;
                p->scr_ok = 0;
                /* t2cs: a column is one block. A group is the R[s-1] consecutive blocks that
                 * differ in the digit of stage s - 1 only, so that their natural indices step
                 * by a constant. For each group: R - 1 twiddle records for each pair of
                 * blocks, the pairs rounded up. */
                const size_t G = (size_t)R[s - 1], ngrp = nb / G, npair = (G + 1) / 2;
                const size_t recs_grp = npair * recs_blk;
                size_t g, pp;
                int j;
                p->fcs[s] = vfft_il2p_t2cs_fn(R[s]);
#if VFFT_IL_VW == 8
                {
                    const _ilfd_q_t q512 = { p, s, 1 };
                    (void)recs_grp; (void)pp; (void)j; (void)g;
                    tf = (vfft_real *)vfft_aligned_alloc(vfft_vtw512_groups_doubles(ngrp, G, R[s]) * sizeof(vfft_real));
                    if (!tf) { vfft_ilfd_destroy(p); return 0; }
                    vfft_vtw512_groups_fill(tf, ngrp, G, nb, R[s], L, _ilfd_q, &q512);
                }
#else
                tf = (vfft_real *)vfft_aligned_alloc(ngrp * recs_grp * 8 * sizeof(vfft_real));
                if (!tf) { vfft_ilfd_destroy(p); return 0; }
                for (g = 0; g < ngrp; g++)
                    for (pp = 0; pp < npair; pp++)
                        for (l = 1; l < R[s]; l++) {
                            vfft_real *rf = tf + (g * recs_grp + pp * recs_blk + (size_t)(l - 1)) * 8;
                            for (j = 0; j < 2; j++) {
                                const size_t b2 = g * G + 2 * pp + (size_t)j;
                                const size_t Q = (b2 < nb) ? _ilfd_block_Q(p, s, b2) : 0;
                                double c, sn; //! the angle is -2 pi p / L, so its sine is -sn
                                vfft_cs2pi_exact((long long)((size_t)l * Q % L), (long long)L, &c, &sn);
                                sn = -sn;
                                rf[2 * j] = c; rf[2 * j + 1] = c;
                                rf[4 + 2 * j] = -sn; rf[4 + 2 * j + 1] = sn;
                            }
                        }
#endif
                p->tf[s] = tf;
            }
        }
    }
    //! The last stage: where each block goes in natural order.
    {
        const int s = K - 1;
        size_t bi;
        p->natbase = (size_t *)vfft_plain_malloc(p->nblk[s] * sizeof(size_t));
        if (!p->natbase) { vfft_ilfd_destroy(p); return 0; }
        for (bi = 0; bi < p->nblk[s]; bi++) p->natbase[bi] = _ilfd_block_Q(p, s, bi);
        /* The groups of t2csgn in the sequence of their natural positions: a counting sort,
         * since the positions are distinct and below N. */
        if (s == K - 1 && s >= 1 && p->fgl[s]) {
            const size_t G = (size_t)p->R[s - 1], ngrp = p->nblk[s] / G;
            size_t *pos = (size_t *)vfft_plain_calloc((size_t)N + 1, sizeof(size_t));
            size_t g, n;
            p->gorder = (size_t *)vfft_plain_malloc(ngrp * sizeof(size_t));
            if (!pos || !p->gorder) { free(pos); vfft_ilfd_destroy(p); return 0; }
            for (g = 0; g < ngrp; g++) pos[p->natbase[g * G] + 1] = 1;
            for (n = 1; n <= (size_t)N; n++) pos[n] += pos[n - 1];
            for (g = 0; g < ngrp; g++) p->gorder[pos[p->natbase[g * G]]] = g;
            free(pos);
            p->gord = !vfft_dev_switch("VFFT_ILFD_NO_GORD");
        }
    }
    /* The work plane: every execute walks it stage after stage, and the copies of a row plan
     * each walk their own on another thread. So it is allocated apart from the buffers of the
     * next plan (vfft_apart_alloc, common/support/zalloc.h). */
    p->stg = (vfft_real *)vfft_apart_alloc(2u * (size_t)N * sizeof(vfft_real));
    if (!p->stg) { vfft_ilfd_destroy(p); return 0; }
    if (p->has_rd && _ilfd_rd_last_hook)
        for (s = 0; s < K; s++) if (p->rd[s]) _ilfd_rd_last_hook(p, s);
    vfft_ilfd_bind(p);
    return p;
}

/*! Gives a default chain for N: the small radices first, 9 before the others. It is a default
 *  by rule, for a length that was not measured; the measured choice is the planner's. Returns
 *  0 when N has no chain over these radices. */
static inline int vfft_ilfd_default_chain(int N, int *R, int *K)
{
    static const int POOL[] = { 9, 7, 5, 3, 25, 27, 21, 23, 19, 17, 15, 13, 11, 8, 4, 16, 29, 31, 37, 41, 43, 47 };
    int rem = N, k = 0, i;
    while (rem > 1 && k < VFFT_ILFD_MAX_K) {
        int hit = 0;
        for (i = 0; i < (int)(sizeof POOL / sizeof POOL[0]); i++)
            if (rem % POOL[i] == 0 && vfft_il2p_t2cp_fn(POOL[i])) { R[k++] = POOL[i]; rem /= POOL[i]; hit = 1; break; }
        if (!hit) return 0;
    }
    if (rem != 1 || k < 2) return 0;
    *K = k;
    return 1;
}
//! Creates the plan of a flat chain on the default chain.
static inline vfft_ilfd_plan_t *vfft_ilfd_create(int N)
{
    int R[VFFT_ILFD_MAX_K], K = 0;
    if (!vfft_ilfd_default_chain(N, R, &K)) return 0;
    return vfft_ilfd_create_chain(N, R, K);
}

/*!
 * @brief Builds the call record of stage s for the forward transform, or for the backward
 *        transform of natural order.
 *
 * The backward record has the shape of the forward one, with the backward kernels and the
 * conjugated tables.
 *
 * @param p    the plan
 * @param s    the stage
 * @param bwd  1 for the backward record
 * @param c    receives the record
 */
static inline void _ilfd_bind_stage_dir(const vfft_ilfd_plan_t *p, int s, int bwd,
                                        vfft_ilfd_call_t *c)
{
    const size_t N = (size_t)p->N;
    const vfft_il2p_fn lf = bwd ? p->lb : p->lf;
    const vfft_il2p_fn f = bwd ? p->fb[s] : p->f[s];
    const vfft_il2p_fn fcs = bwd ? p->fcsb[s] : p->fcs[s];
    const vfft_il2p_fn fgl = bwd ? p->fglb[s] : p->fgl[s];
    const vfft_il2p_fn fz = bwd ? p->fzb[s] : p->fz[s];
    const vfft_real *tf = bwd ? p->tfb[s] : p->tf[s];
    const vfft_real *t2g = bwd ? p->t2gb[s] : p->t2g[s];
    const vfft_real *tz = bwd ? p->tzb[s] : p->tz[s];
    const int last = (s == p->K - 1);
    memset(c, 0, sizeof *c);
    if (p->rd[s]) { //! a Rader stage: its engine, over all of its columns
        c->op = _ILFD_RD; c->rd = p->rd[s]; c->rdir = bwd;
        c->in_sel = s ? _ILFD_STG : _ILFD_ZIN; c->out_sel = last ? _ILFD_ZOUT : _ILFD_STG;
        c->count = (size_t)p->N / (size_t)p->R[s]; c->D = p->D[s]; c->L = (size_t)p->R[s] * p->D[s]; c->nb = p->nblk[s];
        return;
    }
    if (s == 0) { //! stage 0: one call, from the input to the work plane
        c->op = _ILFD_ONE; c->fn = lf; c->in_sel = _ILFD_ZIN; c->out_sel = _ILFD_STG;
        c->Ls = c->OLs = c->count = p->D[0];
        return;
    }
    {
        const size_t D = p->D[s], L = (size_t)p->R[s] * D, nb = p->nblk[s]; //! L is the span of a block
        const size_t recs_blk = (size_t)(p->R[s] - 1);
        const size_t nstride = N / (size_t)p->R[s];
        c->in_sel = _ILFD_STG; c->out_sel = last ? _ILFD_ZOUT : _ILFD_STG;
        c->D = D; c->L = L; c->nb = nb;
        if (p->msz[s]) {
            /* msz: one call for the stage, with the loop over blocks inside the kernel (Gs is
             * the number of blocks), Ls = count = D, in place on the work plane. Never the last
             * stage. */
            c->op = _ILFD_ONE; c->fn = fz; c->tw = tz; c->in_sel = _ILFD_NUL; c->out_sel = _ILFD_STG;
            c->Ls = D; c->Gs = nb; c->count = D;
            return;
        }
        if (p->tail[s]) {
            /* The kernels for short runs: for each group of G = R[s-1] blocks, the columns are
             * the G blocks. They stand L apart in the input, and L apart in the output in
             * place, or the weight of the digit of stage s - 1 apart on the natural last
             * stage. The legs are D apart, and the count is G. */
            const size_t G = (size_t)p->R[s - 1], ngrp = nb / G;
            const size_t recs_grp = ((G + VFFT_IL_TWPER - 1) / VFFT_IL_TWPER) * recs_blk;
            const int gen2 = (p->tail[s] == 2);
            size_t W = 1;
            int j;
            for (j = 0; j < s - 1; j++) W *= (size_t)p->R[j];
            c->Ls = D; c->count = G; c->G = G; c->ngrp = ngrp;
            if (gen2 && p->gl[s]) {
                /* t2csgn: the whole stage in one call, with the loop over groups inside the
                 * kernel, driven by the table of positions; Gs is the number of groups. On the
                 * natural last stage it writes to the natural positions in zout, in the
                 * sequence of those positions when gord is set. On the last stage of scrambled
                 * order it writes zout in the sequence of the blocks. On an earlier stage it
                 * works in place. */
                c->op = _ILFD_ONE; c->fn = fgl; c->tw = tf; c->t2 = t2g; c->Gs = ngrp;
                if (last && !p->scr) {
                    c->a1 = (const vfft_real *)p->natbase;
                    c->a3 = (vfft_real *)(p->gord ? p->gorder : 0);
                    c->OLs = nstride; c->OGs = W;
                } else {
                    c->a1 = (const vfft_real *)p->ipb[s];
                    c->OLs = D; c->OGs = L;
                }
                return;
            }
            /* t2cs or t2csg, one call for each group and column. The table of t2cs moves on by
             * a group; so does the T2 record of t2csg. */
            c->op = _ILFD_COL; c->fn = fcs; c->Gs = L;
            c->tw = tf; c->tw_step = gen2 ? 0 : recs_grp * VFFT_IL_TWREC;
            c->t2 = gen2 ? t2g : 0; c->t2_step = gen2 ? (size_t)p->t2nb[s] * VFFT_IL_TWREC : 0;
            if (last && !p->scr) { c->obase = p->natbase; c->OLs = nstride; c->OGs = W; }
            else { c->OLs = D; c->OGs = L; } //! in place, or the last stage of scrambled order
            return;
        }
        /* t2cp: the legs are D apart, and the count is D. In place, and on the last stage of
         * scrambled order, it is one call, with the loop over blocks inside the kernel (OGs
         * is the number of blocks, Gs the pitch of a block). On the natural last stage it is
         * one call for each block, with stores to the natural position of the block. */
        c->fn = f; c->tw = tf; c->Ls = D; c->count = D;
        if (!last || p->scr) { c->op = _ILFD_ONE; c->Gs = L; c->OLs = D; c->OGs = nb; return; }
        c->op = _ILFD_BLK; c->tw_step = recs_blk * VFFT_IL_T2CREC; c->obase = p->natbase;
        c->OLs = nstride; c->OGs = 1;
    }
}

/*! Builds the call record of stage s, transposed, for the backward transform of scrambled
 *  order: the inverse butterflies, then the conjugated twiddle on the outputs, with the same
 *  strides. The transposed last stage reads the input, in the sequence of the blocks, into
 *  the work plane; every other stage works in place on the plane. */
static inline void _ilfd_bind_stage_T(const vfft_ilfd_plan_t *p, int s, vfft_ilfd_call_t *c)
{
    const size_t D = p->D[s], L = (size_t)p->R[s] * D, nb = p->nblk[s];
    const int last = (s == p->K - 1);
    memset(c, 0, sizeof *c);
    if (p->rd[s]) { //! a chain with a Rader stage has no scrambled order: a record that is never run
        c->op = _ILFD_RD; c->rd = p->rd[s]; c->rdir = 1; c->in_sel = _ILFD_STG; c->out_sel = _ILFD_STG;
        c->count = 0;
        return;
    }
    c->in_sel = last ? _ILFD_ZIN : _ILFD_STG; c->out_sel = _ILFD_STG;
    c->D = D; c->L = L; c->nb = nb;
    if (p->msz[s]) { //! never the last stage; in place
        c->op = _ILFD_ONE; c->fn = p->fzbt[s]; c->tw = p->tzb[s]; c->in_sel = _ILFD_NUL;
        c->Ls = D; c->Gs = nb; c->count = D;
        return;
    }
    if (p->tail[s]) {
        const size_t G = (size_t)p->R[s - 1], ngrp = nb / G;
        c->Ls = D; c->count = G; c->G = G; c->ngrp = ngrp; c->tw = p->tfb[s]; c->t2 = p->t2gb[s];
        c->OLs = D; c->OGs = L;
        if (p->gl[s]) {
            c->op = _ILFD_ONE; c->fn = p->fglbt[s]; c->a1 = (const vfft_real *)p->ipb[s]; c->Gs = ngrp;
            return;
        }
        c->op = _ILFD_COL; c->fn = p->fcsbt[s]; c->Gs = L; c->t2_step = (size_t)p->t2nb[s] * VFFT_IL_TWREC;
        return;
    }
    c->op = _ILFD_ONE; c->fn = p->fbt[s]; c->tw = p->tfb[s];
    c->Ls = D; c->Gs = L; c->OLs = D; c->OGs = nb; c->count = D;
}

/*! Runs one call record on tile t. With t = 0 and steps of zero it runs over the whole plane.
 *  The buffers are picked by the numbers in the record; everything else is the record. */
static inline void _ilfd_call(const vfft_ilfd_plan_t *p, const vfft_ilfd_call_t *c, size_t t,
                              const vfft_real *zin, vfft_real *zout)
{
    const vfft_real *base[4];
    const vfft_real *in, *tw, *t2, *a1;
    vfft_real *out;
    base[_ILFD_STG] = p->stg; base[_ILFD_ZIN] = zin; base[_ILFD_ZOUT] = zout; base[_ILFD_NUL] = 0;
    in = (c->in_sel == _ILFD_NUL) ? 0 : base[c->in_sel] + t * c->in_tstep;
    out = (vfft_real *)base[c->out_sel] + t * c->out_tstep;
    tw = c->tw ? c->tw + t * c->tw_tstep : 0;
    t2 = c->t2 ? c->t2 + t * c->t2_tstep : 0;
    a1 = c->a1 ? c->a1 + t * c->a1_tstep : 0;
    if (c->op == _ILFD_RD) { //! a Rader stage: the columns t to t + count
        if (c->count) _ilfd_rd_run_hook(p, c, t, t + c->count, zin, zout);
        return;
    }
    if (c->op == _ILFD_ONE) {
        c->fn(in, a1, out, c->a3, tw, t2, c->Ls, c->Gs, c->OLs, c->OGs, c->count);
    } else if (c->op == _ILFD_COL) {
        const size_t GL = c->G * c->L, g0 = t * c->g_tstep;
        size_t g, k;
        for (g = g0; g < g0 + c->ngrp; g++) {
            const vfft_real *twg = c->tw + g * c->tw_step;
            const vfft_real *t2g = c->t2 ? c->t2 + g * c->t2_step : 0;
            const size_t ib = g * GL, ob = c->obase ? c->obase[g * c->G] : ib;
            for (k = 0; k < c->D; k++)
                c->fn(in + 2 * (ib + k), 0, out + 2 * (ob + k), 0, twg, t2g,
                      c->Ls, c->Gs, c->OLs, c->OGs, c->count);
        }
    } else { //! one call for each block; never inside a tile
        size_t b;
        for (b = 0; b < c->nb; b++)
            c->fn(in + 2 * b * c->L, 0, out + 2 * c->obase[b], 0, c->tw + b * c->tw_step, 0,
                  c->Ls, 0, c->OLs, c->OGs, c->count);
    }
}
//! Runs n records over the whole plane, one after another.
static inline void _ilfd_run(const vfft_ilfd_plan_t *p, const vfft_ilfd_call_t *c, int n,
                             const vfft_real *zin, vfft_real *zout)
{
    int i;
    for (i = 0; i < n; i++) _ilfd_call(p, c + i, 0, zin, zout);
}
//! Runs n records tile by tile: all of them on tile 0, then all of them on tile 1, and so on.
static inline void _ilfd_run_tiled(const vfft_ilfd_plan_t *p, const vfft_ilfd_call_t *c, int n,
                                   size_t ntile, const vfft_real *zin, vfft_real *zout)
{
    size_t t;
    int i;
    for (t = 0; t < ntile; t++)
        for (i = 0; i < n; i++) _ilfd_call(p, c + i, t, zin, zout);
}

/*! Turns the record of stage s into the record of one tile: the counts of a tile, and the
 *  steps from tile to tile. A tile holds tw / L_s blocks of the stage, exactly. */
static inline void _ilfd_tile_rec(const vfft_ilfd_plan_t *p, int s, vfft_ilfd_call_t *c)
{
    const size_t Ls = (size_t)p->R[s] * p->D[s];
    const size_t bpt = (size_t)p->tw / Ls;
    const size_t recs = (size_t)(p->R[s] - 1) * VFFT_IL_TWREC;
    c->in_tstep = c->out_tstep = c->tw_tstep = c->t2_tstep = c->a1_tstep = c->g_tstep = 0;
    if (c->op == _ILFD_ONE) {
        /* t2csgn reads its input by the number of the group within the call, and writes by
         * the table of positions. So from tile to tile the input moves on, and the pointer
         * into the table and the T2 records move on too. */
        if (c->a1) {
            const size_t gpt = bpt / c->count; //! count is the G blocks of a group
            c->Gs = gpt; c->in_tstep = 2 * (size_t)p->tw;
            c->a1_tstep = gpt * c->count; c->t2_tstep = gpt * (size_t)p->t2nb[s] * VFFT_IL_TWREC;
        } else if (c->in_sel == _ILFD_NUL) {   //! msz: Gs is the number of blocks; in place
            c->Gs = bpt; c->out_tstep = 2 * (size_t)p->tw; c->tw_tstep = bpt * recs;
        } else {                               //! t2cp: OGs is the number of blocks, Gs the pitch
            c->OGs = bpt; c->in_tstep = c->out_tstep = 2 * (size_t)p->tw;
            c->tw_tstep = bpt * (size_t)(p->R[s] - 1) * VFFT_IL_T2CREC;
        }
    } else if (c->op == _ILFD_COL) {
        const size_t gpt = bpt / c->G;
        c->ngrp = gpt; c->g_tstep = gpt;
    }
    //! A record of one call for each block (a natural last stage) is never inside a tile.
}

/*! Works out the tiled stages from the tile width, and turns their records in all three lists
 *  into records of one tile. A width that is not the span of a block of a stage from 1 to
 *  K - 2 with long runs means no tiles. */
static inline void _ilfd_bind_tiles(vfft_ilfd_plan_t *p)
{
    int s, cut = -1;
    p->tcut = 0; p->ntile = 1; p->tlo = 0; p->thi = 0;
    if (p->tw <= 0 || p->has_rd) { p->tw = 0; return; }
    for (s = 1; s <= p->K - 2; s++)
        if (!p->tail[s] && (long)p->R[s] * (long)p->D[s] == (long)p->tw) { cut = s; break; }
    if (cut < 0) { p->tw = 0; return; }
    p->tcut = cut;
    p->ntile = p->N / p->tw;
    p->tlo = cut;
    p->thi = p->scr ? p->K : p->K - 1;
    for (s = p->tlo; s < p->thi; s++) {
        _ilfd_tile_rec(p, s, &p->cf[s]);
        _ilfd_tile_rec(p, s, &p->cb[s]);
        _ilfd_tile_rec(p, s, &p->ct[p->K - 1 - s]);
    }
}

//! Builds all three lists of calls from the forms of the plan.
static inline void vfft_ilfd_bind(vfft_ilfd_plan_t *p)
{
    int s;
    for (s = 0; s < p->K; s++) {
        _ilfd_bind_stage_dir(p, s, 0, &p->cf[s]);
        _ilfd_bind_stage_dir(p, s, 1, &p->cb[s]);
    }
    for (s = p->K - 1; s >= 1; s--) _ilfd_bind_stage_T(p, s, &p->ct[p->K - 1 - s]);
    //! Last in the transposed list: the backward kernel of stage 0, from the work plane to zout.
    {
        vfft_ilfd_call_t *c = &p->ct[p->K - 1];
        memset(c, 0, sizeof *c);
        c->op = _ILFD_ONE; c->fn = p->lb; c->in_sel = _ILFD_STG; c->out_sel = _ILFD_ZOUT;
        c->Ls = c->OLs = c->count = p->D[0];
    }
    _ilfd_bind_tiles(p);
}

/*! Runs one stage through the record that an execute would use, built on the spot from the
 *  forms as they are now. A race of forms can so change a form and time the stage without
 *  building the lists again; whoever changes a form builds them again when done. Stage 0
 *  reads the input, and the last stage writes the output. */
static inline void _ilfd_stage_dir(const vfft_ilfd_plan_t *p, int s,
                                   const vfft_real *zin, vfft_real *zout, int bwd)
{
    vfft_ilfd_call_t c;
    _ilfd_bind_stage_dir(p, s, bwd, &c);
    _ilfd_run(p, &c, 1, zin, zout);
}

//! Runs one forward stage.
static inline void vfft_ilfd_stage(const vfft_ilfd_plan_t *p, int s,
                                   const vfft_real *zin, vfft_real *zout)
{
    _ilfd_stage_dir(p, s, zin, zout, 0);
}
//! Runs one backward stage.
static inline void vfft_ilfd_stage_bwd(const vfft_ilfd_plan_t *p, int s,
                                       const vfft_real *zin, vfft_real *zout)
{
    _ilfd_stage_dir(p, s, zin, zout, 1);
}

/*! Runs the flat chain forward: the list of calls. With tiles: the stages before the tiled
 *  ones over the whole plane, the tiled stages tile by tile, and then, in natural order, the
 *  last stage over the whole plane. */
static inline void vfft_ilfd_execute_fwd(const vfft_ilfd_plan_t *p,
                                         const vfft_real *zin, vfft_real *zout)
{
    if (p->tw > 0) {
        _ilfd_run(p, p->cf, p->tlo, zin, zout);
        _ilfd_run_tiled(p, p->cf + p->tlo, p->thi - p->tlo, (size_t)p->ntile, zin, zout);
        _ilfd_run(p, p->cf + p->thi, p->K - p->thi, zin, zout);
        return;
    }
    _ilfd_run(p, p->cf, p->K, zin, zout);
}

/*! Runs the flat chain backward; not normalized. In natural order: the same stages in the same
 *  sequence, with backward kernels and conjugated tables. In scrambled order: the stages in
 *  reverse, each transposed, so that the transposed last stage reads the scrambled input
 *  first and the backward kernel of stage 0 writes natural order last. In place is legal in
 *  both: the input is read whole before the output is written. */
static inline void vfft_ilfd_execute_bwd(const vfft_ilfd_plan_t *p,
                                         const vfft_real *zin, vfft_real *zout)
{
    if (p->tw > 0) {
        if (p->scr) { //! scrambled order: the tiled stages first, tile by tile, then the rest
            const int nt = p->K - p->tcut;
            _ilfd_run_tiled(p, p->ct, nt, (size_t)p->ntile, zin, zout);
            _ilfd_run(p, p->ct + nt, p->K - nt, zin, zout);
            return;
        }
        _ilfd_run(p, p->cb, p->tlo, zin, zout);
        _ilfd_run_tiled(p, p->cb + p->tlo, p->thi - p->tlo, (size_t)p->ntile, zin, zout);
        _ilfd_run(p, p->cb + p->thi, p->K - p->thi, zin, zout);
        return;
    }
    _ilfd_run(p, p->scr ? p->ct : p->cb, p->K, zin, zout);
}

/*! Writes the forms of the stages as text, for the row: one letter for each stage from 1,
 *  joined by dots. t is the default kernel (t2cp, or t2csg on a stage of short runs), m is
 *  msz, n is t2csgn in the sequence of the blocks, o is t2csgn in the sequence of the natural
 *  positions (last stage only). Returns 0 when the buffer is too small. */
static inline int vfft_ilfd_forms_str(const vfft_ilfd_plan_t *p, char *buf, size_t n)
{
    size_t off = 0;
    int s;
    if (n == 0) return 0;
    buf[0] = 0;
    for (s = 1; s < p->K; s++) {
        const char c = p->msz[s] ? 'm' : p->gl[s] ? ((s == p->K - 1 && p->gord && !p->scr) ? 'o' : 'n') : 't';
        const int r = snprintf(buf + off, n - off, "%s%c", s > 1 ? "." : "", c);
        if (r < 0 || (size_t)r >= n - off) return 0;
        off += (size_t)r;
    }
    return 1;
}

static inline int vfft_ilfd_apply_forms(vfft_ilfd_plan_t *p, const char *forms);
static inline int vfft_ilfd_apply_tw(vfft_ilfd_plan_t *p, int w);
/*! Creates the plan of a flat chain in scrambled order from a stored chain and its forms. The
 *  letter o on the last stage, which asks for the natural positions, becomes n. Returns NULL
 *  when the chain has no backward transform of scrambled order, or the forms are refused. */
static inline vfft_ilfd_plan_t *vfft_ilfd_create_scr_of(int N, const int *R, int K,
                                                        const char *forms, int tw)
{
    vfft_ilfd_plan_t *p = vfft_ilfd_create_chain(N, R, K);
    char flf[32];
    size_t i;
    if (!p) return 0;
    p->scr = 1;
    if (!p->bwd_ok || !p->scr_ok) { vfft_ilfd_destroy(p); return 0; }
    if (forms && *forms) {
        strncpy(flf, forms, sizeof flf - 1);
        flf[sizeof flf - 1] = 0;
        for (i = 0; flf[i]; i++) if (flf[i] == 'o') flf[i] = 'n';
        if (!vfft_ilfd_apply_forms(p, flf)) { vfft_ilfd_destroy(p); return 0; }
    }
    if (tw > 0 && !vfft_ilfd_apply_tw(p, tw)) { vfft_ilfd_destroy(p); return 0; }
    vfft_ilfd_bind(p);
    return p;
}

/*! Puts stored forms on a plan. A letter that a stage cannot serve, a wrong number of letters
 *  or an unknown letter refuses the whole text: the function returns 0 and leaves the plan
 *  as it was. */
static inline int vfft_ilfd_apply_forms(vfft_ilfd_plan_t *p, const char *forms)
{
    int msz[VFFT_ILFD_MAX_K], gl[VFFT_ILFD_MAX_K], gord = 0, s;
    const char *q = forms;
    if (!forms || !*forms) return 1;
    for (s = 1; s < p->K; s++) {
        const char c = *q++;
        msz[s] = 0; gl[s] = 0;
        switch (c) {
        case 't': break;
        case 'm': if (!p->tz[s]) return 0; msz[s] = 1; break;
        case 'n': if (!p->fgl[s]) return 0; gl[s] = 1; break;
        case 'o': if (!p->fgl[s] || s != p->K - 1 || !p->gorder || p->scr) return 0; gl[s] = 1; gord = 1; break;
        default: return 0;
        }
        if (s < p->K - 1) { if (*q != '.') return 0; q++; }
    }
    if (*q) return 0;
    for (s = 1; s < p->K; s++) { p->msz[s] = msz[s]; p->gl[s] = gl[s]; }
    p->gord = gord;
    vfft_ilfd_bind(p);
    return 1;
}

/*! Sets the tile width of a plan. 0 means no tiles. Any other width must be the span of a
 *  block of a stage from 1 to K - 2 with long runs; anything else returns 0 and leaves the
 *  plan as it was. */
static inline int vfft_ilfd_apply_tw(vfft_ilfd_plan_t *p, int w)
{
    int s;
    if (w <= 0) { p->tw = 0; vfft_ilfd_bind(p); return 1; }
    if (p->has_rd) return 0; //! a chain with a Rader stage has no tiles
    for (s = 1; s <= p->K - 2; s++)
        if (!p->tail[s] && (long)p->R[s] * (long)p->D[s] == (long)w) {
            p->tw = w;
            vfft_ilfd_bind(p);
            return 1;
        }
    return 0;
}

/*! Lists the tile widths to measure: 0, and the span of every legal stage whose tile, at 16
 *  bytes for each complex element, fits the given cache size (0 or less: no limit). Returns
 *  how many. They are candidates; the race decides. */
static inline int vfft_ilfd_tw_candidates(const vfft_ilfd_plan_t *p, long cache_bytes,
                                          int *out, int max)
{
    int n = 0, s;
    if (max < 1) return 0;
    out[n++] = 0;
    for (s = 1; s <= p->K - 2 && n < max; s++) {
        const long w = (long)p->R[s] * (long)p->D[s];
        if (p->tail[s]) continue;
        if (cache_bytes > 0 && 16L * w > cache_bytes) continue;
        out[n++] = (int)w;
    }
    return n;
}

/* The races of the forms and of the tile width are in il/rank1/il_flatdit_race.h. This file
 * holds the engine only: the plan, the lists of calls, the execute, and the checks of stored
 * forms. */

#endif // VFFT_IL_FLATDIT_H
