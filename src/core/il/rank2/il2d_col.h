/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/*!
 * @file il2d_col.h
 * @brief The descriptor of a column pass: everything that the pass along one axis of an
 *        interleaved plane needs.
 *
 * A column pass transforms the columns of a plane of N rows of rn complex values. The
 * descriptor holds its chain, the kernels and the tables of the chain, the banded walk, the
 * redirection of the last stage for natural order, the Bluestein of the column axis, the
 * turned prime pass, and the choices that the races made for the plan. A 2D plan owns one
 * (il2d_col: the axis N1 over rows of N2, or of N2/2 + 1 for a real plan). A plan of rank 3
 * and above owns one for each column axis (il/rank3/fftnd_il.h: axis 0 over N1 rows of N2
 * N3, axis 1 over N2 rows of N3 in each plane). A lane-major batch owns one, with the lanes
 * as the row (il/rank1/lm_batch_il.h).
 *
 * The row pass is not here: the rows belong to the plan that owns them. The functions of the
 * column pass (il/rank2/il2d_cols.h, il/rank2/il2d_tier.h) take a pointer to a descriptor,
 * and nothing in it depends on the plan structure.
 */
#ifndef VFFT_TRANSFORMS_FFT2D_IL2D_COL_H
#define VFFT_TRANSFORMS_FFT2D_IL2D_COL_H

#include <stddef.h>
#include "il2p.h" // vfft_il2p_fn

struct vfft_plan_s; //!< the 1D plan of the turned prime pass

//! The descriptor of one column pass.
typedef struct {
    int N;                      //!< the rows: the length of the axis
    size_t rn;                  //!< a row in complex values: N2, or N2/2 + 1 for a real plan
    /*! The chain. Stage s has the radix R[s] over the sub-length L[s], with D = L / R digits.
     *  The stages 0 .. nst-2 are kernels with twiddles, over record tables that the builder
     *  makes with one record for each digit and leg: tf forward, tb conjugated for backward.
     *  The last stage has no twiddles. f holds the forward kernels, b the backward ones. */
    int nst;
    int R[8], L[8];
    vfft_il2p_fn f[8], b[8];
    vfft_real *tf[8], *tb[8];
    /*! The forward stages of a lane-major plan in natural order. Its pass runs the stages in
     *  reverse, each with its twiddle before its butterfly (the transposed pass,
     *  il/rank1/lm_batch_il.h), so its forward stages 0 .. nst-2 take the column kernel with
     *  the twiddle before (vfft_il2p_t2cp_col_fn) over the forward tables tf. The last stage
     *  is f[nst-1], and the backward stages are b[]. NULL at a Rader stage 0, whose engine
     *  takes the forward twiddle on the way in. */
    vfft_il2p_fn p[8];
    /*! A Rader stage at stage 0 (il/rank1/il_rader_stage.h): R[0] is a prime above the
     *  kernels, f[0] and b[0] are NULL, and tf[0] and tb[0] hold the two direction tags of
     *  the engine. So every walk finds the engine in the table slot of stage 0, and runs it
     *  through _il2d_rd0_hook. rd0 owns the engine. */
    void *rd0;
    int wc;                     //!< the width of a column tile in complex values; 0 = the whole row
    /*! The banded walk. wl is the width of a band in rows; 0 = no bands. cut follows from wl:
     *  the first stage whose L_s divides wl; the wide stages before it run first. tfuse folds
     *  the row pass into each band (complex only: the plan that owns the rows runs them). */
    int wl, cut, tfuse;
    /*! The staged band: each band is copied into a scratch area with the row pitch `pitch`,
     *  which is skewed so that the rows do not meet in the same cache sets 4 KB apart; the
     *  rest of the stages and the rows run there, and the band is copied back. It needs
     *  wl > 0. Complex only. */
    int staged, pitch;
    vfft_real *bandscr;         //!< 2 wl pitch doubles
    int colmt;                  //!< 1 = threaded, as raced at the thread count of the plan
    /*! Natural order: the call of the last stage for block b writes its R rows at the output
     *  base natperm[b R], with the output stride (N / R) rn. Natural order is a redirection
     *  by the caller of the kernel, for any chain; backward, the stage gathers from the
     *  natural positions. natperm maps a whole block by one offset, by construction; the
     *  create checks that it does. With signed digits (rec, below) it does not: there the
     *  first row of a block can stand behind the others. */
    int nat;
    /*! The threaded form, raced at create. 0 = bands, or the blocks of a natural chain; 1 =
     *  strips, for every order. For the transposed pass of a lane-major natural plan: 0 = by
     *  stage, 1 = dense lanes, 2 = the tile. */
    int natarm;
    /*! The width of a strip of the threaded strips, in columns; 0 = the whole range of a
     *  worker. Recorded as msw= beside cmt on the row of the plan. */
    int msw;
    /*! 1 = the threaded passes fetch the lines of the plane ahead of their kernels
     *  (vfft_policy_il2d_fetch_next in il/planning/policy_il.h). For the 2D plans on several
     *  threads. Not for the lane-major batches, where one worker owns the same lanes in every
     *  pass, nor for the axes of a volume, whose strips are wide. */
    int ahead;
    int *natperm;               //!< N entries: from a row in scrambled order to its natural row
#ifdef VFFT_FLOAT
    /*! A lane-major plan in natural order whose stages run on the kernels of FCP (_lmtx_signed,
     *  il/rank1/lm_batch_il.h): the values of a record in the table of such a stage, which serves both
     *  directions; 0 = a stage on the kernels above. The digits of such a stage are signed, and
     *  natperm is the map that follows from them. */
    size_t rec[8];
#endif
    vfft_real *natscr;          //!< the plane before the last stage: N rows of the natural pitch
    /*! 1 = the last stage is staged; 0 = it stores at its natural stride. The serial walk is
     *  staged, which wins there, unless its row names nls= (the rule of the estimate,
     *  il/estimate/estimate_nd_il.h). The threaded forms race both, and record nls= beside
     *  cmt on the row of the plan. */
    int natst;
    /*! The staging area of the last stage: T slots of R_last rows of VFFT_IL2D_NAT_CAP(rn)
     *  complex values, one for each worker (_il2d_stage_alloc, _il2d_stage_slot). NULL = the
     *  last stage stores at its natural stride. */
    vfft_real *natstage;
    /*! The dense scratch of the threaded strips, one block for each worker: nnatsscr blocks of
     *  N rows of _il2d_scr_cap(natswcap) complex values. The pitch of a natural strip is
     *  _il2d_scr_pitch(the width of the strip); that of the others is the width. The
     *  lane-major batches build it for a scrambled chain as well (_lm_sscr_build). */
    vfft_real **natsscr;
    int nnatsscr, natswcap;     //!< its blocks, and the widest strip that a row holds
    /*! 1 = the dense strip form is on. It is set when the descriptor is built
     *  (VFFT_IL2D_DENSE=0 keeps the shared scratch), so an execute reads no environment. */
    int natdense;
    /*! The Bluestein of the column axis: a chirp convolution of length M, the power of two at
     *  or above 2N - 1, over a scratch plane of M x rn. blu = M; 0 = off. R, L, f, b, tf and
     *  tb then hold the chain of M. */
    int blu;
    vfft_real *bluchf, *bluchb; //!< the chirps, forward and backward: 2 N each
    vfft_real *blukf, *blukb;   //!< the kernels, in the order of the chain: 2 M each
    vfft_real *bluscr;          //!< the scratch plane of M x rn: 2 M rn
    /*! The turned prime column pass. At a prime N the axis can run through the 1D prime
     *  engine and not through the column Bluestein: the lanes are transposed into tpcscr,
     *  with a row pitch of N + 8; the in-place natural 1D plan of N runs on every row there;
     *  and the lanes are transposed back. blu stays M as the mark of a prime column (natural
     *  output, no chain); the tables of the Bluestein are not kept when this pass serves. It
     *  is raced at create, and recorded as tpc= on the row of the column pass. Threaded:
     *  every worker turns by rows, and runs the plan over its lanes through its own copy of
     *  the plan (_il2d_tpc_cols_mt); the copies are built at the thread count of the plan.
     *  The float library has the pass at every N with a prime factor above 19, without a race: a
     *  block of columns at a time, in a scratch of its own for each worker, and only the workers
     *  that get columns have a copy (il/rank2/il2d_turned_f32.h). blu is N there. */
    int tpc;
    struct vfft_plan_s *tpcplan;
    vfft_real *tpcscr;          //!< rn x VFFT_IL2D_TPC_PITCH(N) complex values, or those blocks
    struct vfft_wisdom_s *tpcS; //!< its private store; its rows travel as tpc_*
    struct vfft_plan_s **tpcw;  //!< the copies of tpcplan for the workers 1 .. tpcw_n
    int tpcw_n;
    /*! What the chain race of a lane-major plan chose with the chain (_il2d_race_chains,
     *  il/rank2/il2d_tier.h: it times every candidate in the forms that the plan serves).
     *  lmsw: the serial lane tile; 0 = no tile (the plane form, or the whole plane of a real
     *  batch); -1 = no chain race ran in this build, because the chain was replayed or
     *  forced, and the lane-major race then reads sw= or races it. lmmt: the threaded form of
     *  a natural plan at its thread count (the mtarm of the transposed pass, 0 .. 2); -1 = a
     *  serial form won. lmmsw: the strip width of its dense lanes; 0 = the whole range of a
     *  worker. The lane-major race reads these once (il/rank1/lm_batch_il.h). */
    int lmsw, lmmt, lmmsw;
} vfft_ilcol_t;

/* The row pitch of the natural pass's own buffers, in complex values: the plane before the
 * last stage (natscr) and the staging area of the last stage. It is rn, and one cache line
 * more where a row of rn complex values is a multiple of 512 bytes.
 *
 * Why. The legs of a stage are whole rows apart. Where a row is a multiple of 4 KB (rn = 256
 * in double: one way of the L1 data cache on the processors measured), every leg of a stage
 * meets in one set of the L1, and a set holds 8 or 12 lines: a stage of 15, 21, 25 or 27
 * legs throws out lines that it is still reading. At the pitch of the caller's plane, the
 * two buffers would have the same fault. With one line more, legs D rows apart are D lines
 * apart in the index of the set: no two in one set for D below 64. Legs 64 rows apart, and
 * its multiples, meet again whatever the line, so the early stages of a long power-of-two
 * column gain nothing. The planes of the caller keep their pitch: the loads of the first
 * stage, and the stores of a last stage at its natural stride, are theirs.
 *
 * Who uses this pitch: the walks of a 2D complex plan. On one thread both directions, with
 * and without bands (il/il_execute.h); threaded, the forms by blocks and by tiles
 * (_il2d_c2c_mt, il/rank2/il2d_tier.h). The form by strips has its own dense scratch at
 * _il2d_scr_pitch, and where its strips are too wide for that scratch it works on the shared
 * plane at rn. The serial natural candidates of the races of such a plan use the pitch as
 * well, because a candidate is the walk that serves. The planes of a 3D plan are such 2D
 * plans. Every other walk of a natural chain, those of the real plans and of the lane-major
 * batches, lays the buffers at rn: the pitch is not measured there.
 *
 * What it gains: on rows that are a multiple of 512 bytes the column pass is faster for most
 * chains, by up to a factor of two for a chain with a large odd radix on rows of 256, and
 * the whole transform by a few percent. The results are the same bits.
 *
 * A build may define VFFT_IL2D_NAT_PITCH, as (rn) for a comparison at the pitch of the
 * plane. VFFT_IL2D_NAT_CAP is what the rows of the buffers are sized for. */
#define VFFT_IL_SCR_PAD ((size_t)(64 / (2 * sizeof(vfft_real)))) //!< 64 bytes, in complex values
#ifndef VFFT_IL2D_NAT_PITCH
#define VFFT_IL2D_NAT_PITCH(rn) \
    ((((size_t)(rn)) * 2 * sizeof(vfft_real)) % 512 == 0 ? (size_t)(rn) + VFFT_IL_SCR_PAD : (size_t)(rn))
#endif
#define VFFT_IL2D_NAT_CAP(rn) ((size_t)(rn) + VFFT_IL_SCR_PAD) //!< a row at either pitch

/*! Returns the bytes of one slot of the staging area of the last stage. The last stage writes
 *  the R_last rows of a block, of rn complex values each, into the slot of its worker, and
 *  the rows run there: every worker goes over its slot again and again, beside the slots of
 *  its neighbours. The slots come from the allocator that keeps them apart
 *  (vfft_apart_slots_alloc, common/support/zalloc.h): each on cache lines of its own, and
 *  8 KB after the end of the one before. The address of a slot follows from the last radix
 *  of the chain and the lane count alone, so every walk of a chain finds the same slot, and
 *  an area built for the largest last radix serves a chain with a smaller one. Its rows are
 *  sized for the natural pass's own pitch, and a walk lays them at that pitch or at rn. */
static inline size_t _il2d_stage_slot_bytes(int Rl, size_t rn)
{
    return 2 * (size_t)Rl * VFFT_IL2D_NAT_CAP(rn) * sizeof(vfft_real);
}
//! Allocates T slots, one when T < 1. Returns NULL when memory runs out.
static inline vfft_real *_il2d_stage_alloc(int T, int Rl, size_t rn)
{
    return (vfft_real *)vfft_apart_slots_alloc((size_t)(T > 0 ? T : 1), _il2d_stage_slot_bytes(Rl, rn));
}
//! Returns the slot of worker tid; the caller is worker 0.
static inline vfft_real *_il2d_stage_slot(vfft_real *stage, int tid, int Rl, size_t rn)
{
    return (vfft_real *)vfft_apart_slot(stage, (size_t)(tid > 0 ? tid : 0), _il2d_stage_slot_bytes(Rl, rn));
}
//! Frees the staging area.
static inline void _il2d_stage_free(vfft_real *stage)
{
    vfft_apart_free(stage);
}

#endif // VFFT_TRANSFORMS_FFT2D_IL2D_COL_H
