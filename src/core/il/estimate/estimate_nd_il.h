/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/*!
 * @file estimate_nd_il.h
 * @brief The estimate at rank 2 and 3: the plan of a 2D or 3D interleaved complex transform
 *        chosen by formulas, with nothing measured (VFFT_FLAG_ESTIMATE, include/vfft.h).
 *
 * The 2D create (il/rank2/fft2d_create_il.h) and the create of rank 3 (il/rank3/fftnd_il.h)
 * build a plan from a complete row with nothing timed: each of their races runs only when a
 * token is missing. est_plan_2d_rt and est_plan_3d_r compute that row: the choices of the column
 * pass (the chain and its kernel forms; for N1 the chain, a chain with a Rader stage, or the
 * Bluestein column with the turned prime pass), the band width, how the rows run, and at
 * rank 3 the structure and the form of natural order. They also compute the recipe of every
 * 1D child plan that the create builds, with est_plan_1d of the 1D estimate as it is.
 * est_put_rows_2d and est_put_rows_3d write all of it through the writers of the store. The
 * build is in il/estimate/c2c_estimate_nd_il.h.
 *
 * What this file plans: one transform, in natural order, in either placement (the rows of
 * rank 2 and 3 do not depend on the placement, so one recipe serves both), with every
 * extent at least 2, at any thread count (est_mt_2d and est_mt_3d add the threading to the
 * plan of one thread). A contiguous batch runs the plan of one transform: on one thread
 * once for each transform; on T threads the queue of planes or of volumes runs it in the
 * way that est_batch_whole chooses, with copies of the plan of one thread (est_build_nd in
 * il/estimate/c2c_estimate_nd_il.h). At rank 3 the structure is a 2D child plan for each
 * plane and then the first axis (s = 1), or the flat structure (s = 2, est__flat_plane) on
 * the even planes near the size of the L2 and on the planes with an odd side.
 *
 * The formulas are pure, as at rank 1: they read the machine and the request only, with no
 * clock, no store and no allocation. The facts are those of the library: the column chains
 * that the create races (_il2d_enum_rec in il/rank2/il2d_cols.h); what a Rader stage
 * accepts, the inner chain that the engine chooses, and its candidates
 * (vfft_policy_il2d_rader_prime, _ilrd_pick_chain, _ilrd_enum_inners); the lookups of the
 * kernels (vfft_il2p_col_forms, vfft_k1_mono_ilc_fn, vfft_il_n1ccs_fn); the rules of the
 * bands of il/planning/policy_il.h; and the strip widths of the create of rank 3
 * (_ilnd_sw_pool, whose L2 bound is that of the machine of the create). The trial build
 * runs the constructors of the creates on the recipe, so a recipe that a change of the
 * kernel lists has broken is refused there, and never raced.
 *
 * vfft.c reaches this file after il/estimate/estimate_il.h, which it extends, and after the
 * files of the plans of rank 2 and 3, whose statics it reads.
 * il/estimate/c2c_estimate_nd_il.h includes it.
 */
#ifndef VFFT_IL_ESTIMATE_ND_IL_H
#define VFFT_IL_ESTIMATE_ND_IL_H

#include "il/estimate/estimate_il.h"

//! The recipe.

/*! The choices of one column pass: the tokens of an axis on the row (il/rank2/il2d_tier.h),
 *  with the token in [brackets]. The column pass of a 2D plan is the natural pass at
 *  (N1, w = N2). The first axis of a plan of rank 3 is the scrambled pass at
 *  (N1, w = N2 N3), in both orders (vfft_policy_rankn_axis_nat in il/planning/policy_il.h). */
typedef struct est_col_s
{
    int N;           //!< the extent of the axis
    long long w;     //!< the row width in complex values: N2; N2 N3 at rank 3
    int nat;         //!< 1: the natural pass; 0: the scrambled pass
    int R[8], nst;   //!< [chain] the chain that runs: of N, or of the M of the Bluestein
    char forms[64];  //!< [forms], or [bluforms] when blu > 0; empty: not written
    int blu;         //!< [blu] -1 not written (a power of two); 0 the chain; M the Bluestein
    int tpc;         //!< [tpc] 1 the turned prime pass; -1 not written (no Bluestein)
    int rd[8], rd_n; //!< [rd] the inner chain of the Rader stage, of p - 1; rd_n = 0: none
    int rdw;         //!< [rdw] its window in columns
    int wl;          //!< [wl] the band width in rows; 0 no bands; [tf] = (wl > 0)
} est_col_t;

/*! The row of a 2D plan: the column pass, how the rows run, and the child plans
 *  that the create builds. */
typedef struct est_plan2d_s
{
    int N1, N2;
    est_col_t col;
    int ro;             //!< [ro] 0 the row plan for each row; 2 the row kernel; 3 the two passes
    int sw;             //!< [sw] the strip width of the walk without bands; 0: no strips
    int rbk;            //!< [rbk] the chunk of the two passes of the rows, in KB
    int turn;           //!< [turn] the turned walk: the whole plane through the 1D plan of N1
    int csk;            //!< [csk] the skewed column pass
    /*! [rfw] The strip width, in columns, of the walk with the rows first; 0: the walk that
     *  the fields above name. It is set for one transform on one thread only (est_rfw_2d). */
    int rfw;
    /*! The create builds the plan of the turned walk: natural order, no Bluestein, and N2 has
     *  a kernel of the kind n1ccs (il/rank2/fft2d_create_il.h). */
    int has_turn;
    /*! The create builds the row plan of the skewed pass: no Bluestein, and N1 has
     *  a one-kernel transform (il/rank2/fft2d_create_il.h). */
    int has_csk;
    /*! The create builds the out-of-place row plan of the walk with the rows first, under
     *  csk_: rfw > 0 on a request out of place whose column has no one-kernel transform
     *  (il/rank2/fft2d_create_il.h). With such a kernel, the row plan of the skewed pass
     *  moves the rows (has_csk). */
    int rfw_row;
    /*! The threads (est_mt_2d). 0 or 1: one thread. T > 1: nthreads=T in the key of the row,
     *  and the threaded choices below (il/rank2/fft2d_create_il.h). */
    int T;
    int cmt;            //!< [cmt] T > 1: the column pass threaded (1) or serial (0)
    //! [mtarm] T > 1, threaded: 0 the one threaded walk (skewed, turned); 1 the strips.
    int mtarm;
    int msw;            //!< [msw] the strip width in columns; 0: the range of a worker
    /*! [nls] The last stage of natural order: staged (1), or stored at its stride (0). -1: not
     *  written, when the plan has no such stage (the create records it only beside one,
     *  il/rank2/il2d_tier.h). At T > 1 it belongs to the threaded choices. At T = 1 it is the
     *  rule LEAF (est__leaf_staged), where -1 leaves the default of the create: staged. */
    int nls;
    est_recipe_t rp;    //!< [rp_] N2, in place, natural order, T = 1: always
    est_recipe_t turnp; //!< [turn_] N1, in place, natural order: with has_turn
    est_recipe_t cskp;  //!< [csk_] N2, out of place, natural: with has_csk or rfw_row
    est_recipe_t tpcp;  //!< [tpc_] N1, in place, natural order: with col.tpc == 1
    /*! [pq] A batch on T threads: 1 for whole transforms for each thread (the copies of the
     *  queue of planes), 0 for all the threads on each transform (est_batch_whole). */
    int pq;
} est_plan2d_t;

/*! The row of a plan of rank 3: the first axis, the structure, the form of natural order,
 *  and the child of the planes. */
typedef struct est_plan3d_s
{
    int N1, N2, N3;
    est_col_t col;     //!< axis 0; with strips it has no band: [wl] [tf] are not written
    int s;             //!< [s] 1 a 2D child plan for each plane; 2 the flat structure
    int nf;            //!< [nf] 1 the walk by cycles; 2 the strips
    int nsw;           //!< [nsw] the strip width in columns (nf = 2); 0: not written
    /*! [plane_] The 2D plan of N2 x N3, in natural order, with its own child plans. For one
     *  volume on one thread it may take the walk with the rows first (est_rfw_3d). With
     *  s = 2 only its row plan is written, under rp_. */
    est_plan2d_t plane;
    /*! [chain1 forms1 blu1] s = 2: axis 1, the column pass of the plane plan, without bands
     *  (the create gives bands to axis 0 only, il/rank3/fftnd_il.h). */
    est_col_t col1;
    est_recipe_t tpcp; //!< [tpc_] N1, in place, natural order: with col.tpc == 1
    /*! The threads (est_mt_3d). 0 or 1: one thread. T > 1: nthreads=T in the key of the row,
     *  and the threaded choices below (il/rank3/fftnd_il.h). */
    int T;
    int cmt;           //!< [cmt] T > 1: 0 serial (the plan of one thread); 2 by planes
    int cmts;          //!< [cmts] T > 1: the structure of the threaded form
    int cmtf;          //!< [cmtf] T > 1: the form of natural order: 1 cycles, 2 strips
    /*! [nsw] cmt = 2 with strips: their width at T, written in place of the nsw of one thread
     *  (the row holds one nsw; il/rank3/fftnd_il.h). 0 otherwise. */
    int mtnsw;
    /*! [pq] A batch on T threads: 1 for whole transforms for each thread (the copies of the
     *  queue of volumes), 0 for all the threads on each transform (est_batch_whole). */
    int pq;
} est_plan3d_t;

//! The constants of the estimate.

/*! The radix that separates the narrow rows from the wide ones. A row is narrow while a
 *  butterfly of radix 16 across it fits the L1 data cache: 16 x 16 w bytes <= L1d. */
#define EST_ND_R16 16
/*! The bound of a scrambled pass of one stage: above N = 16, at every radix (not only at the
 *  blocked kernels of radix 32 and 64), the plane has to fit this fraction of
 *  the L1 data cache. */
#define EST_ND_BLOCKED_L1_DIV 4
/*! The band of a 2D plan: none while the plane fits L2 / EST_ND_2D_PLANE_DIV; for the plane
 *  child of a plan of rank 3, L2 / EST_ND_3D_PLANE_DIV. Otherwise
 *  one wide stage (est__wl_one_sweep). */
#define EST_ND_2D_PLANE_DIV 4
#define EST_ND_3D_PLANE_DIV 2 //!< the same for the plane child of a plan of rank 3
/* How the rows of a 2D plan run:
 *
 *   the skewed pass   up to N1 = EST_ND_CSK_MAX; and at an odd N1 up to EST_ND_CSK_ODD_MAX on
 *                     rows of at least EST_ND_CSK_ODD_N2, except at the kernels that spill
 *                     (est__spills_single). The races of the planner choose it at the
 *                     columns 17, 19, 21, 23, 29 and 31 on long rows, where a plan without
 *                     it is much slower, and not on short rows. An even N1 from 17 to 31
 *                     keeps the bound of 16
 *   the turned walk   from N1 = EST_ND_TURN_N1, at N2 <= EST_ND_TURN_N2
 *   the row kernel    wherever the planner itself takes the one-pass row kernel as the row
 *                     engine without a race (vfft_policy_il2d_row_fixed: every N2 with a
 *                     kernel up to half the count of the vector registers, 16 with AVX2
 *                     and 64 with AVX-512, except 25 and 27; and every split form)
 *   the two passes    elsewhere, up to N2 = EST_ND_ROWB2_MAX, in chunks of EST_ND_RBK KB. They
 *                     are those of a pair; a power of two takes its pair for them
 *                     (est__rows_2d)
 *   the row plan      every other N2: the plan of N2 as a transform of its own, on each
 *                     row
 */
#define EST_ND_CSK_MAX 16     //!< the skewed pass: the largest N1
#define EST_ND_CSK_ODD_MAX 31 //!< the skewed pass: the largest odd N1, on long rows
#define EST_ND_CSK_ODD_N2 128 //!< the shortest such row
#define EST_ND_TURN_N1 128    //!< the turned walk: the smallest N1
#define EST_ND_TURN_N2 8      //!< the turned walk: the largest N2
#define EST_ND_ROWB2_MAX 64   //!< the two passes of the rows: the largest N2
#define EST_ND_RBK 8          //!< the chunk of the two passes, in KB
/* The 2D rules for one thread. Each reads the cache sizes and the ways of the machine, or a
 * fact of the build, and never a list of planes. Each can be switched off at build time
 * (-DEST_ND_2D_RULE_x=0). The plane child of a plan of rank 3, and the threaded requests,
 * keep the rules that came before these (rules = 0 in est_plan_2d_r).
 *
 *   ORDER  the order of the column radices where N1 is not a power of two (est__pick_r)
 *   CSK    the skewed pass at every column with a one-kernel transform, except where its
 *          working set is too large (est__csk_2d)
 *   ROWS   the two passes of the rows beside the skewed pass, once the three planes of
 *          that walk exceed the L1 data cache
 *   TURN   the turned walk wherever the column has no one-kernel transform, on rows of at
 *          most EST_ND_TURN_N2_R points
 *   BAND   bands only above three planes in the L2, on even rows, with blocks of
 *          EST_ND_BAND_BLK in the last stage
 *   CSK32  the skewed pass at 32 rows, where the chain of one stage fills one set of the
 *          L1 cache and the loads of the skewed pass fit the sets of the L2
 *   CSK21  the skewed pass at 21, 25 and 27 on planes of at most EST_ND_CSK_TINY bytes; at
 *          21 also above two planes in the L1 cache
 *   LEAF   the last stage of natural order: staged, or stored at its stride
 *          (est__leaf_staged)
 */
#ifndef EST_ND_2D_RULE_ORDER
#define EST_ND_2D_RULE_ORDER 1
#endif
#ifndef EST_ND_2D_RULE_CSK
#define EST_ND_2D_RULE_CSK 1
#endif
#ifndef EST_ND_2D_RULE_ROWS
#define EST_ND_2D_RULE_ROWS 1
#endif
#ifndef EST_ND_2D_RULE_TURN
#define EST_ND_2D_RULE_TURN 1
#endif
#ifndef EST_ND_2D_RULE_BAND
#define EST_ND_2D_RULE_BAND 1
#endif
#ifndef EST_ND_2D_RULE_CSK32
#define EST_ND_2D_RULE_CSK32 1
#endif
#ifndef EST_ND_2D_RULE_CSK21
#define EST_ND_2D_RULE_CSK21 1
#endif
#ifndef EST_ND_2D_RULE_LEAF
#define EST_ND_2D_RULE_LEAF 1
#endif
/* The walk with the rows first: est_rfw_2d, below. It is not one of the EST_ND_2D_R_ bits:
 * it is decided after the plan, for one transform on one thread, with the placement of the
 * request (out of place, the walk has a row plan of its own). */
#ifndef EST_ND_2D_RULE_RFW
#define EST_ND_2D_RULE_RFW 1
#endif
/* The wide stage: est__wide_fit, below. Unlike the rules above, it also applies to the plane
 * child of a plan of rank 3, and to the chain of its first axis. */
#ifndef EST_ND_2D_RULE_WIDE
#define EST_ND_2D_RULE_WIDE 1
#endif
//! The bits of the rules, as est_plan_2d_r takes them.
#define EST_ND_2D_R_ORDER 0x01u
#define EST_ND_2D_R_CSK 0x02u
#define EST_ND_2D_R_ROWS 0x04u
#define EST_ND_2D_R_TURN 0x08u
#define EST_ND_2D_R_BAND 0x10u
#define EST_ND_2D_R_CSK32 0x20u
#define EST_ND_2D_R_CSK21 0x40u
#define EST_ND_2D_R_LEAF 0x80u
#define EST_ND_R_WIDE 0x100u
#define EST_ND_R_WIDE_ON (EST_ND_2D_RULE_WIDE ? EST_ND_R_WIDE : 0u)
/*! LMSET: the column pass is that of a lane-major batch (est__plan_lm sets it on a natural
 *  pass), so the check of the sets counts in the lane-major way of est__col_crowds. LMONE,
 *  with it, on a pass that runs on one thread: one stage is taken wherever it
 *  fills no set (est__col_chain_r). */
#define EST_ND_R_LMSET 0x200u
#define EST_ND_R_LMONE 0x400u //!< see EST_ND_R_LMSET
/* ODDCT: a column whose prime factors are 3, 5 and 7 only, on wide rows, takes the fewest
 * stages on the factored kernels (est__pick_smooth_wide, in est__col_chain_r). It applies to
 * the 2D complex plan on one thread (EST_ND_2D_RULES), and to the plan of rank 3 of one
 * volume on one thread (est_plan_3d_r: its first axis and its plane child). It is off at
 * build time with -DEST_ND_RULE_ODDCT=0. */
#ifndef EST_ND_RULE_ODDCT
#define EST_ND_RULE_ODDCT 1
#endif
#define EST_ND_R_ODDCT 0x800u
#define EST_ND_R_ODDCT_ON (EST_ND_RULE_ODDCT ? EST_ND_R_ODDCT : 0u)
/* KEY1: the column chain is written under the key of a 2D complex plan of one thread, where
 * the door builds a chain as written only within est_chain_cap (il/estimate/estimate_il.h).
 * est_plan_2d_rt sets it for a plan of one thread (a 2D request on one thread, the copies of
 * a batch, the plane child of a plan of rank 3 and above); est_plan_rax_real for the column
 * of the real axis. It is not a rule of speed: every choice of est__col_chain_r is made
 * among the chains within that bound. */
#define EST_ND_R_KEY1 0x1000u
//! The rules that are on in this build.
#define EST_ND_2D_RULES ((EST_ND_2D_RULE_ORDER ? EST_ND_2D_R_ORDER : 0u) | (EST_ND_2D_RULE_CSK ? EST_ND_2D_R_CSK : 0u) | \
                         (EST_ND_2D_RULE_ROWS ? EST_ND_2D_R_ROWS : 0u) | (EST_ND_2D_RULE_TURN ? EST_ND_2D_R_TURN : 0u) | \
                         (EST_ND_2D_RULE_BAND ? EST_ND_2D_R_BAND : 0u) | (EST_ND_2D_RULE_CSK32 ? EST_ND_2D_R_CSK32 : 0u) | \
                         (EST_ND_2D_RULE_CSK21 ? EST_ND_2D_R_CSK21 : 0u) | (EST_ND_2D_RULE_LEAF ? EST_ND_2D_R_LEAF : 0u) | \
                         EST_ND_R_WIDE_ON | EST_ND_R_ODDCT_ON)
/*! TURN: the longest row, in points, of the turned walk. The races of the planner turn rows of
 *  4 and of 9 at every column without a one-kernel transform; at rows of 10 the turned walk
 *  and the chain are about equal. */
#define EST_ND_TURN_N2_R 10
/*! BAND: the smallest block, in points, that the last column stage writes for each step of a
 *  band. A store fence and a call of the row plan for each block are fixed costs, and a
 *  block of a few hundred points keeps them small on any core. */
#define EST_ND_BAND_BLK 256
/*! CSK21: on a plane this small, in bytes, the one call of the skewed pass is faster than the
 *  two passes of a split chain and their calls, whatever the kernel spills. */
#define EST_ND_CSK_TINY 2048
/*! The Rader stage of a column chain (est__rader). The inner chain is the one that the engine
 *  chooses, unless a radix exceeds EST_ND_RD_MAX_RADIX, an odd radix exceeds EST_ND_RD_ODD_MAX,
 *  or the first radix is EST_ND_RD_MAX_RADIX or more. Why: the inner chains that fail one of
 *  the tests are slower. They hold an odd kernel that spills (4.15, 4.25, 21.6), a radix of 64
 *  (4.64), or a first radix of 32 (32.3).
 *
 *  The window of the stage, in columns (est__rd_window): EST_ND_RD_W; on several threads
 *  halved while its work buffer, 16 p W bytes at the prime p, exceeds half of the L2 cache,
 *  down to EST_ND_RD_W_MIN. Why: the widest window spreads the reads of the inner tables over
 *  the most columns, and is the fastest, or close to it, at almost every prime and row width
 *  on one thread. The inner chain crosses the work buffer at every stage. Where the buffer
 *  leaves the L2, those passes go to the L3 and to the memory, which the threads share: one
 *  thread has their bandwidth for itself, and several wait for each other. */
#define EST_ND_RD_W 32
#define EST_ND_RD_W_MIN 8      //!< the narrowest window of that rule, in columns
#define EST_ND_RD_MAX_RADIX 32 //!< the largest radix of the inner chain
#define EST_ND_RD_ODD_MAX 13   //!< the largest odd radix of the inner chain
/*! The form of natural order at rank 3: the strips, when the volume is larger than the L3 and
 *  the column of the first axis is short, 16 N1 bytes within L1d / EST_ND_NF_L1_DIV. The
 *  strip width is the widest of the create whose strip scratch, 16 N1 w bytes,
 *  fits L2 / EST_ND_NSW_L2_DIV. */
#define EST_ND_NF_L1_DIV 4
#define EST_ND_NSW_L2_DIV 2 //!< see EST_ND_NF_L1_DIV
/* The structure at rank 3 (est__flat_plane).
 *
 * The even planes. The flat structure is taken on the even planes of EST_ND_FLAT_LO_PCT to
 * EST_ND_FLAT_HI_PCT percent of the L2: there it is as fast as the child structure, or
 * faster, and outside that range it is not. The planes that are powers of two are not
 * included. A volume larger than the L3 keeps the planes only up to EST_ND_FLAT_HI_L3_PCT
 * percent: above that, the two structures are equal there.
 *
 * The planes with an odd side take the flat structure at any size up to the same upper
 * limit, when their chains hold no 21, 25 or 27 (est__pool); with those radices the same
 * planes are slower in it. Two kinds of plane keep the child structure. Where the plane
 * plan runs a skewed column pass (a column of one stage, has_csk), the flat structure is
 * slower, because it has no skewed pass. And where the rows are one odd one-kernel
 * transform that does not spill (an odd N3 in the list of those lengths), it is slower
 * too. The races of the planner make the same choices. */
#define EST_ND_FLAT_LO_PCT 40    //!< percent of the L2: the smallest plane
#define EST_ND_FLAT_HI_PCT 125   //!< percent of the L2: the largest plane
#define EST_ND_FLAT_HI_L3_PCT 75 //!< the largest when the volume exceeds the L3
/* The 2D plan at T > 1 (est_mt_2d): the plan of one thread, and then how it threads. The
 * rules read the size of the data against the caches, and the count of the columns, and
 * nothing else. How the speed scales with the thread count belongs to the machine, so no
 * rule is fitted to it.
 *
 *   serial     while the plane fits the serial bound (est__serial_2d_div), or has two rows
 *   the turn   where the create builds the turned walk: on at most EST_ND_MT_TURN_PER_T x T
 *              columns, which are too few to share
 *   one walk   the skewed pass and the turned walk have one threaded walk each
 *   strips     the chain walk runs as strips (est__msw_2d). The create runs strips without
 *              bands, so the plan takes the chain of a walk without bands
 *              (est__col_unbanded): est__pick with radix 8 at most, as est_blu_chain
 *              takes it. A stage of radix 32 in a pass without bands, on data larger than
 *              the L2, reads 64 streams that are 16 KB apart
 *
 * The strip width. While the input and the output of the transform fit the L2: the widest
 * strip within L1d / EST_ND_MT_SW_L1_DIV, so that the column passes stay in the L1 cache,
 * and at least EST_ND_MT_SW_MIN columns, the narrowest strip of the create. Otherwise: the
 * widest strip whose input and output fit the L2. On data larger than the L2, a strip of 8
 * columns reads 128 bytes of each row, and then jumps to another page of 4 KB.
 *
 * The skewed pass that the create runs serial. The create threads the skewed pass on whole
 * groups of EST_ND_MT_CSK_COLS columns only (_il2d_csk_exec_mt in il/rank2/il2d_tier.h).
 * Where N2 is not a multiple of that, the skewed pass is dropped, and the plain chain walk
 * threads in blocks (mtarm 0), with N1 as one stage where the chains have that. The serial
 * skewed pass is much slower there. Blocks do not help the turned walk that the create
 * runs serial (an N1 that is not a multiple of EST_ND_MT_TURN_N1_DIV): the tile does.
 *
 * The tile on a tall plane. Where N1 >= EST_ND_MT_TILE_N1_PER_N2 x N2, the chain walk takes
 * the tile of the create (mtarm 2: the first stage across the plane, and then one
 * sub-problem for each worker, with the rows of the last stage inside it), without a band,
 * on the chain of a walk without bands. The taller the plane, the more the tile gains over
 * the strips; on a plane that is wider than tall the strips are faster. The turned walk
 * that the create runs serial takes the tile too. A chain with a Rader stage keeps the
 * strips: the tile is much slower on it.
 *
 * The chain of the tile (est__tile_chain_2d). R0 sub-problems on T workers take
 * ceil(R0 / T) rounds, so a first radix that is not a multiple of T leaves workers idle: 9
 * at T = 8 is two rounds, with about half of the workers busy. Where the chain starts with
 * less than T, its first radix becomes the smallest first radix of the chains that is at
 * least T. Where that is not a multiple of T, it becomes the first radix of at most
 * EST_ND_MT_TILE_R0_MAX that shares best, the larger on a tie. The rest of the chain is as
 * on one thread: fewer and larger stages (1440 x 160: 32.5.9, and not 9.8.5.4). */
/*! The serial bound of the lane-major batches, as a fraction of the L1 data cache for each
 *  threaded pass of the plan (est__lm_serial_bytes in il/estimate/c2c_estimate_lm_il.h;
 *  il/estimate/real_estimate_lm_il.h). */
#define EST_ND_MT_SERIAL_L1_DIV 2
/* The serial bound of a 2D plan at T > 1 (est__serial_2d_div). A plane runs serial while it
 * fits:
 *
 *   L1d / EST_ND_MT_SERIAL_2D_L1_DIV         in general
 *   L1d / EST_ND_MT_SERIAL_2D_PRIME_L1_DIV   when its rows are a length of the prime
 *                                            engine (vfft_policy_prime_cell): every row
 *                                            runs a Rader or a Bluestein convolution
 *   the whole L1d                            when both sides are powers of two; below
 *                                            EST_ND_MT_SERIAL_2D_CHEAP_T threads, also
 *                                            when both sides have the prime factors 2, 3,
 *                                            5 and 7 only; and below
 *                                            EST_ND_MT_SERIAL_2D_FEW_T threads, every
 *                                            other plane
 *
 * Why. Split over threads, each worker takes its share from the caches of another core, and
 * the pass pays for the hand-out and the join. That is worth it once the serial work of the
 * plane is a few microseconds. A plane of chains reaches that at about L1d / 2. The
 * convolution of a row of the prime engine is several times the work for each byte, and
 * reaches it at half the bytes. The work for each byte orders the kinds: powers of two the
 * least, then the sides with factors up to 7, then the factors 11 to 47. Fewer threads gain
 * less against the same hand-out and join, so the work that is worth threading rises as
 * the thread count falls. A column of the prime engine keeps the general bound: its
 * threaded pass shares the Rader stage over the few columns of the plane.
 *
 * Two workers (two threads, or a plane that only two can share). A plane whose sides have
 * the prime factors 2, 3, 5 and 7 only runs serial too while the half that the second
 * worker takes off the calling thread fits the L1 cache: up to twice the L1d, the bound of
 * a plan of rank 3 at two workers (est__threads_rankn). Two workers save half of the serial
 * time at most, and the lines of that half go to another core and come back for the next
 * pass: on these planes, which have the least work for each byte, that costs more than it
 * saves until the half exceeds the L1 cache. A plane with a larger factor has more work
 * for the same bytes, and some of them are faster threaded from the L1d on: they keep the
 * bounds above. So do three workers or more: three quarters of the work leave the calling
 * thread for the same hand-out, and the planes just above the L1 cache are faster threaded.
 *
 * A plan that stays serial at T > 1 is the plan of the request of one thread
 * (est_mt_2d_serial_1t): the plan that the threaded rules would leave is slower. */
#define EST_ND_MT_SERIAL_2D_L1_DIV 2       //!< the general serial bound: L1d / 2
#define EST_ND_MT_SERIAL_2D_PRIME_L1_DIV 4 //!< rows of the prime engine: L1d / 4
#define EST_ND_MT_SERIAL_2D_CHEAP_T 8      //!< below this T: the whole L1d at factors up to 7
#define EST_ND_MT_SERIAL_2D_FEW_T 4        //!< below this T: the whole L1d, but for prime rows
#define EST_ND_MT_TURN_PER_T 2             //!< the turned walk: columns for each thread, at most
#define EST_ND_MT_SW_MIN 8                 //!< the narrowest strip of the create, in columns
#define EST_ND_MT_SW_L1_DIV 2              //!< the strips: this fraction of the L1d
#define EST_ND_MT_CSK_COLS 16              //!< threaded skewed pass: groups of this many columns
#define EST_ND_MT_TURN_N1_DIV 4            //!< the threaded turned walk: N1 a multiple of this
#define EST_ND_MT_TILE_N1_PER_N2 4         //!< the tile: N1 at least this many times N2
#define EST_ND_MT_TILE_R0_MAX 32           //!< the tile: the largest first radix
/* The plan of rank 3 at T > 1 (est_mt_3d): the plan of one thread, with its structure and
 * its plane plan unchanged, threaded with the partition of the create.
 *
 *   serial      while the volume, 16 N1 N2 N3 bytes, times the workers that can take part,
 *               w = min(N1, N2 N3, T), fits EST_ND_MT3_SERIAL_KB x T (the bound grows where
 *               fewer than T workers take part); and while the part of the volume that the
 *               team takes off the calling thread, (w - 1) / w of it, fits the L1 cache
 *               (est__threads_rankn)
 *   by planes   otherwise: the first axis in column strips on min(N2 N3, T) workers, and
 *               then the planes on min(N1, T) workers (the create never races the
 *               partition by bands, il/rank3/fftnd_il.h), with the full team and the
 *               structure of one thread. A half team is slower where a plane exceeds the
 *               L2
 *   the form    that of the create: the strips wherever it has a strip width, and the walk
 *               by cycles where it has none. The strip width is the widest of the create
 *               whose scratch, 16 N1 w bytes, fits L2 / EST_ND_MT3_NSW_L2_DIV, or else
 *               the narrowest
 *
 * The chain of the strips. Where every side is a power of two, and the first axis runs
 * threaded strips with more columns than workers (N2 N3 > T), its chain is that of est__pick
 * with radix 8 at most: the chain that the 2D estimate gives its threaded strips
 * (est__col_unbanded). More and smaller stages are faster there. It does not apply
 * with one column for each worker (the column pass is then a 1D transform for each
 * worker), nor to the walk by cycles, nor to sides that are not powers of two.
 *
 * The chain of the walk by cycles. Where every side is a power of two, and the threaded plan
 * runs the walk by cycles on a chain of two stages or more (no strip width fits: N1 above
 * 16384), the first axis takes the chain that ends in EST_ND_MT3_CYCLE_LAST, the largest
 * column radix of the create, with the stages before it as balanced as they can be,
 * ascending (32768: 8.8.8.64; 65536: 8.8.16.64). The other chains are slower there. Shapes
 * that are not powers of two keep the chain of one thread. */
#define EST_ND_MT3_SERIAL_KB 32  //!< the serial bound of a volume, in KB for each thread
#define EST_ND_MT3_NSW_L2_DIV 4  //!< the strips at T: this fraction of the L2
#define EST_ND_MT3_CYCLE_LAST 64 //!< the last radix of the walk by cycles at T

//! The column chain.

/*! The column chains of the create at N (_il2d_enum_rec in il/rank2/il2d_cols.h): every
 *  ordered product of the column radices within VFFT_IL2D_CHAIN_REACH stages (for an N with
 *  none there: at the fewest stages that give it, up to VFFT_IL2D_CHAIN_MAX), with a radix
 *  of the last stage only in last place, and a Rader prime in first place. */
typedef struct
{
    int c[VFFT_IL2D_POOL_MAX][8];
    int len[VFFT_IL2D_POOL_MAX];
    int n;
} est_pool_t;
//! Lists them, all of them, as the create lists them for its races.
static inline void est__pool_create(int N, est_pool_t *P)
{
    int cur[8], dropped = 0;
    P->n = 0;
    memset(cur, 0, sizeof cur);
    if (N >= 2)
        _il2d_enum_rec(N, 0, cur, P->c, P->len, &P->n, &dropped);
}
/*! Lists those of at most maxst stages: the chains that the door builds as written under the
 *  key of the row (est_chain_cap). A chain with a radix whose direct kernel spills is left out
 *  while another of them exists. That is a preference among the chains that the door builds,
 *  and never leaves none: the column kernels of 21, 25 and 27 are the factored ones (n1c_ct
 *  and t2c_ct in il/rank1/il2p.h), not the direct kernel. */
static inline void est__pool_cap(int N, int maxst, est_pool_t *P)
{
    int i, j, k = 0, bad;
    est__pool_create(N, P);
    //! The bound of the key.
    for (i = 0; i < P->n; i++)
    {
        if (P->len[i] > maxst) continue;
        if (k != i)
        {
            memcpy(P->c[k], P->c[i], sizeof P->c[k]);
            P->len[k] = P->len[i];
        }
        k++;
    }
    P->n = k;
    k = 0;
    //! No chain with a radix that spills (21, 25, 27, ..) while another chain exists.
    for (i = 0; i < P->n; i++)
    {
        for (bad = 0, j = 0; j < P->len[i]; j++)
            bad |= est_radix_spills(P->c[i][j]);
        if (bad) continue;
        if (k != i)
        {
            memcpy(P->c[k], P->c[i], sizeof P->c[k]);
            P->len[k] = P->len[i];
        }
        k++;
    }
    if (k)
        P->n = k;
}
//! The same with no bound: a column whose key is not under the rule of the door.
static inline void est__pool(int N, est_pool_t *P) { est__pool_cap(N, VFFT_IL2D_CHAIN_MAX, P); }
//! Tells whether a chain is in the list.
static inline int est__in_pool(const est_pool_t *P, const int *R, int nst)
{
    int i;
    for (i = 0; i < P->n; i++)
        if (P->len[i] == nst && !memcmp(P->c[i], R, sizeof(int) * (size_t)nst))
            return 1;
    return 0;
}
/*! The ways of the L1 data cache; 8 where the CPU reports none. That assumes a small L1
 *  cache: with it, a column whose legs are 4 KiB apart starts with radix 4. */
static inline long long est__l1_ways(const est_machine_t *m)
{
    return m->l1d_ways > 0 ? m->l1d_ways : 8;
}
/*! The bytes that one way of the L1 data cache holds: the stride at which addresses fall into
 *  one set. It is 4 KiB at 48 KiB of 12 ways, and at 32 KiB of 8 ways. */
static inline long long est__l1_way(const est_machine_t *m)
{
    return (long long)m->l1d / est__l1_ways(m);
}
/*! The ways of the L2 cache; 8 where the CPU reports none. That is a small count, so a chain
 *  is taken to crowd the L2 sooner there, and never later. */
static inline long long est__l2_ways(const est_machine_t *m)
{
    return m->l2_ways > 0 ? m->l2_ways : 8;
}
/*! The bytes that one way of the L2 cache holds. It is 128 KiB at 2 MiB of 16 ways, and at
 *  1 MiB of 8 ways. */
static inline long long est__l2_way(const est_machine_t *m)
{
    return (long long)m->l2 / est__l2_ways(m);
}
/*! Tells whether a stage of the column chain R of N, on rows of w complex values, puts more
 *  lines into one set of the L1 data cache than the cache has ways. Stage s reads R[s] legs
 *  that are N / (R[0] .. R[s]) rows apart (il/rank2/il2d_cols.h). They fall into
 *  way / gcd(stride, way) sets, which is R[s] min(lowbit(stride), way) / way legs for a set.
 *  Stage 0 counts twice: it moves the plane out of place, from the source to the scratch
 *  (in the scrambled pass, from the source to the destination). The stores of the last
 *  stage, which go to scattered rows, are staged, and do not count.
 *
 *  lm = 1 is the natural pass of a lane-major batch (est__col_chain_r with
 *  EST_ND_R_LMSET). Its plan has no staging (_lm_cols in il/rank1/lm_batch_il.h), so a last
 *  stage of a chain of two or more writes its R rows, N / R rows apart, straight into the
 *  destination: those stores count as the legs of a stage do. And stage 0 counts once.
 *  Why: a chain whose largest count exceeds the ways is much slower exactly at the lane
 *  counts where that happens, while the place of the source against the scratch of the
 *  plan makes no difference. */
static inline int est__col_crowds(const est_machine_t *m, int N, const int *R, int nst, long long w, int lm)
{
    const long long way = est__l1_way(m), ways = est__l1_ways(m);
    long long L = N;
    int s;
    for (s = 0; s < nst; s++)
    {
        L /= R[s];
        {
            const long long st = 16 * L * w, low = st & -st;
            if ((long long)R[s] * (low < way ? low : way) * (s == 0 && !lm ? 2 : 1) > ways * way)
                return 1;
        }
    }
    //! The stores of the last stage, N / R rows apart.
    if (lm && nst > 1)
    {
        const long long st = 16 * (long long)(N / R[nst - 1]) * w, low = st & -st;
        if ((long long)R[nst - 1] * (low < way ? low : way) > ways * way)
            return 1;
    }
    return 0;
}
/*! What the natural pass of a lane-major batch does to the sets of the L1 and of the L2, on
 *  the chain R of N over rows of w complex values. The pass (the transposed pass,
 *  il/rank1/lm_batch_il.h) has one phase for each stage. The last stage gathers: it reads R
 *  legs that are N / R rows apart in the source, in the order of the permutation, and writes
 *  R rows one after another. Every stage s before it then runs in place, on R[s] legs that
 *  are N / (R[0] .. R[s]) rows apart. These are the legs that est__col_crowds counts in the
 *  lane-major way (lm = 1), and its rule for a set holds at the L2 as at the L1: legs that
 *  are a power of two apart fall into one set once their distance reaches the bytes of one
 *  way, R min(lowbit(distance), way) / way of them.
 *
 *  A phase that puts more legs into a set than the cache has ways loses a line between the
 *  vector loads and the stores that touch it, and fetches it again:
 *
 *    gather2  1 where the legs of the gather exceed the ways of the L2. Its lines come back
 *             from the L3 or from the memory, and no prefetch follows the order of the
 *             permutation. The gather is the longest phase of the pass, and takes about
 *             twice as long then
 *    stages2  the stages in place that exceed the ways of the L2. Each takes about twice as
 *             long
 *    stages1  the stages in place that exceed the ways of the L1, and the rows that the
 *             gather writes where they do. A line that such a phase loses was written, so it
 *             goes to the L2 and comes back for the next store: the stage takes more than
 *             twice as long while the plane is within the L3, and little longer where the
 *             plane streams from the memory
 *    gather1  1 where the legs of the gather exceed the ways of the L1. The gather only reads
 *             them, so a lost line costs one more read of the L2: a tenth of the gather or so
 *
 *  The counts order the chains, in that order (est__lm_crowd_lt). No time is computed from
 *  them. How much a lost line costs belongs to the machine; that a line of the L2 costs more
 *  than one of the L1, a line that was written more than one that was read, and the gather
 *  more than a stage, holds on any.
 *
 *  gather1 is counted only where the caller asks for it (est__lm_least_crowded). It is the
 *  smallest of the four costs, and less than what another order of the radices can cost:
 *  7168 as 8.8.8.14, whose gather exceeds the ways of the L1 by two legs, is faster than
 *  8.16.8.7, which fills no set. */
typedef struct { int gather2, stages2, stages1, gather1; } est__lm_crowd_t;
//! Fills the counts of a chain.
static inline void est__lm_crowd(const est_machine_t *m, int N, const int *R, int nst, long long w, est__lm_crowd_t *k)
{
    const long long way1 = est__l1_way(m), ways1 = est__l1_ways(m);
    const long long way2 = est__l2_way(m), ways2 = est__l2_ways(m);
    long long L = N;
    int s;
    k->gather2 = k->stages2 = k->stages1 = k->gather1 = 0;
    //! The legs of each stage; for the last stage, the rows that the gather writes, one row apart.
    for (s = 0; s < nst; s++)
    {
        L /= R[s];
        {
            const long long st = 16 * L * w, low = st & -st;
            k->stages1 += (long long)R[s] * (low < way1 ? low : way1) > ways1 * way1;
            k->stages2 += (long long)R[s] * (low < way2 ? low : way2) > ways2 * way2;
        }
    }
    //! The legs of the gather, N / R rows apart.
    if (nst > 1)
    {
        const long long st = 16 * (long long)(N / R[nst - 1]) * w, low = st & -st;
        k->gather1 = (long long)R[nst - 1] * (low < way1 ? low : way1) > ways1 * way1;
        k->gather2 = (long long)R[nst - 1] * (low < way2 ? low : way2) > ways2 * way2;
    }
}
//! Tells whether the counts a crowd the sets less than the counts b.
static inline int est__lm_crowd_lt(const est__lm_crowd_t *a, const est__lm_crowd_t *b)
{
    if (a->gather2 != b->gather2) return a->gather2 < b->gather2;
    if (a->stages2 != b->stages2) return a->stages2 < b->stages2;
    if (a->stages1 != b->stages1) return a->stages1 < b->stages1;
    return a->gather1 < b->gather1;
}
/*! Leaves in Q the chains of P whose natural pass of a lane-major batch crowds the sets the
 *  least (est__lm_crowd). A long power of two has no chain that fills no set within the
 *  stages of the list; there Q keeps the gather within the ways of the L2 first. Q is empty
 *  only where P is.
 *
 *  gather1 = 1 counts the legs of the gather at the L1 too: where a chain of P fills no set,
 *  Q is then the chains that fill none, as est__col_crowds tells them. That is the rule of
 *  est__col_chain_r. gather1 = 0 leaves them out, for a caller whose own order of the chains
 *  decides among the rest (est__col_unbanded_r). */
static inline void est__lm_least_crowded(const est_machine_t *m, int N, long long w, int gather1, const est_pool_t *P,
                                         est_pool_t *Q)
{
    est__lm_crowd_t best, k;
    int i;
    Q->n = 0;
    for (i = 0; i < P->n; i++)
    {
        est__lm_crowd(m, N, P->c[i], P->len[i], w, &k);
        if (!gather1)
            k.gather1 = 0;
        if (i == 0 || est__lm_crowd_lt(&k, &best))
            best = k;
    }
    for (i = 0; i < P->n; i++)
    {
        est__lm_crowd(m, N, P->c[i], P->len[i], w, &k);
        if (!gather1)
            k.gather1 = 0;
        if (est__lm_crowd_lt(&k, &best) || est__lm_crowd_lt(&best, &k))
            continue;
        memcpy(Q->c[Q->n], P->c[i], sizeof Q->c[0]);
        Q->len[Q->n++] = P->len[i];
    }
}
/*! Tells whether one vector load fills a whole cache line. The check of the sets
 *  (est__col_chain_r) avoids a stage whose loads put more lines into one set of the L1
 *  cache than it has ways. That matters where a cache line holds two vector loads (AVX2:
 *  64 bytes are two vectors of 2 complex values): a line that is evicted between its two
 *  loads is fetched again. Where one load fills the line (AVX-512: one vector of 4 complex
 *  values), no line is fetched twice, and a chain that starts with radix 4 only adds work.
 *  So the check applies only where a vector load is less than a line.
 *
 *  The natural pass of a lane-major batch is not under this rule (est__col_chain_r with
 *  EST_ND_R_LMSET): there the check applies with both instruction sets. On a CPU that runs
 *  a 512-bit operation as two halves, a chain is slower exactly at the lane counts where
 *  its largest count exceeds the ways. */
#define EST_ND_VEC_FILLS_LINE (VFFT_IL_VW * 8 >= 64)
/*! Tells whether the check of the sets reads this plane: a row within one way of the L1
 *  cache, on a plane larger than the L1 cache. est__col_chain_r adds, for every pass but the
 *  natural pass of a lane-major batch, that a vector load is less than a line. */
static inline int est__col_set_reach(const est_machine_t *m, int N, long long w)
{
    return 16 * w < est__l1_way(m) && 16LL * N * w > (long long)m->l1d;
}
/*! Counts the stages of R that put more lines into one set of the L1 cache than it has ways.
 *  The first and the last stage count twice while two planes fit the L2: the first reads one
 *  buffer and writes another at the same pitch, and the last reads the scratch and writes
 *  the staging block. Above that size, the refills are hidden behind the stream from the
 *  L3. The order of the radices (est__odd_key) and two rules of the skewed pass
 *  (est__csk_2d) read this count. */
static inline int est__col_sets(const est_machine_t *m, int N, const int *R, int nst, long long w)
{
    const long long way = est__l1_way(m), ways = est__l1_ways(m);
    const int dbl = 2LL * 16 * N * w < (long long)m->l2;
    long long L = N;
    int s, k = 0;
    for (s = 0; s < nst; s++)
    {
        L /= R[s];
        {
            const long long st = 16 * L * w, low = st & -st;
            if ((long long)R[s] * (low < way ? low : way) * (dbl && (s == 0 || s == nst - 1) ? 2 : 1) > ways * way)
                k++;
        }
    }
    return k;
}
/*! Tells whether R, as a last radix, runs a kernel that spills: its plain kernel in one piece
 *  holds more live vectors than there are vector registers, while its kernel with twiddles
 *  fits them. AVX2 (16 registers): 21 to 31. AVX-512 (32 registers): none; there the plain
 *  and the twiddled kernels of 23 to 31 both exceed the registers, and both kernels
 *  of 21 fit them. */
static inline int est__leaf_spills(int R)
{
#if VFFT_IL_VW == 8
    (void)R;
    return 0;
#else
    return R == 21 || R == 23 || R == 25 || R == 27 || R == 29 || R == 31;
#endif
}
/*! The key of the order of the radices where N is not a power of two, among the chains of one
 *  stage count and one balance. In this order: no stage that fills a set of the L1 cache
 *  (est__col_sets); then the legs of the first stage spread over the sets (its stride is
 *  not a multiple of one way); then no last stage that spills (est__leaf_spills); then the
 *  smaller last radix, where three blocks of the last stage, 3 x 16 R N2 bytes, exceed the
 *  L1 cache; then the largest last radix on rows of 16 points or fewer (fewer and longer
 *  calls of the last stage); then the earlier order (est__inversions). */
typedef struct { int k1, k2, k3, k4, k5; } est__odd_key_t;
//! Fills the key of a chain.
static inline void est__odd_key(const est_machine_t *m, int N, const int *R, int n, long long w, est__odd_key_t *k)
{
    const int leaf = R[n - 1];
    const long long st0 = 16 * w * (long long)(N / R[0]);
    k->k1 = est__col_sets(m, N, R, n, w) > 0;
    k->k2 = (st0 & -st0) >= est__l1_way(m);
    k->k3 = est__leaf_spills(leaf);
    k->k4 = 3LL * 16 * leaf * w > (long long)m->l1d ? leaf : 0;
    k->k5 = w <= 16 ? -leaf : 0;
}
//! Tells whether a row is narrow: a butterfly of radix 16 across the row fits the L1 data cache.
static inline int est__narrow(const est_machine_t *m, long long w)
{
    return (long long)EST_ND_R16 * 16 * w <= (long long)m->l1d;
}
/*! Tells whether N, as one kernel over a whole axis, is an odd composite that spills: 25 and
 *  27. As one stage of a column or of a plane, each is slower than its split (5.5; 3.9 or
 *  9.3), and the races of the planner never choose one as a single stage. Nor do they
 *  choose the skewed pass, which runs the column as one such kernel, at N1 = 25 or 27. A
 *  single 21 is not among them. */
static inline int est__spills_single(int N) { return N == 25 || N == 27; }
/*! Tells whether one stage may run at N: below 16 always; else when the plane is within the
 *  L1 data cache; in the scrambled pass, every N above 16 within
 *  L1d / EST_ND_BLOCKED_L1_DIV. The caller checks that the chain exists. */
static inline int est__single_ok(const est_machine_t *m, int N, long long w, int nat)
{
    const long long plane = 16LL * N * w;
    if (N < 16)
        return 1;
    return plane <= ((nat || N <= 16) ? (long long)m->l1d : (long long)m->l1d / EST_ND_BLOCKED_L1_DIV);
}
/*! The rule WIDE: a wide stage inside the L2. It is for AVX-512 builds in double only. With 32
 *  vector registers, a column stage of radix 16 to 64 holds its legs without the spills
 *  that it has with 16 registers, so one stage fewer saves a whole pass over the plane. The
 *  wide stage is faster wherever the plane fits the L2, and much slower above it. The count
 *  of the sets of the L1 cache does not separate the two cases (every such stage fills a
 *  set, the fast ones too); the L2 does. Above the L2, the legs of such a stage are also 64
 *  to 128 KiB apart, which is a few sets of the L2; within the reach of this rule the plane
 *  exceeds the L2 only at such strides, so the test of the size stands for both. The rule
 *  rests on one AVX-512 machine. Returns 1 when it applies at N over rows of w complex
 *  values: a power of two whose plane fits the L2. Then a power of two up to 64 runs as
 *  one stage, and the stage count of est__pick is that of radix 16. */
static inline int est__wide_fit(const est_machine_t *m, int N, long long w, unsigned rules)
{
#if VFFT_IL_VW == 8 && !defined(VFFT_FLOAT)
    return (rules & EST_ND_R_WIDE) && est_is_pow2(N) && m->l2 > 0 && 16LL * N * w <= (long long)m->l2;
#else
    (void)m;
    (void)N;
    (void)w;
    (void)rules;
    return 0;
#endif
}
//! ceil(log2(n)).
static inline int est__ceil_lg(long long n) { return est_lg(n) + !est_is_pow2(n); }
//! The balance of a chain: the sum of (log2 R)^2 over its stages; smaller is more balanced.
static inline double est__sumsq(const int *R, int n)
{
    double s = 0.0;
    int i;
    for (i = 0; i < n; i++)
    {
        const double l = log((double)R[i]) / log(2.0);
        s += l * l;
    }
    return s;
}
/*! Counts the pairs of stages that are out of order (asc: the largest last). A last radix
 *  that exists for the last stage only is left aside. */
static inline int est__inversions(const int *R, int n, int asc)
{
    int i, j, k = 0;
    if (n > 0 && _il2d_pool_closing_only(R[n - 1]))
        n--;
    for (i = 0; i < n; i++)
        for (j = i + 1; j < n; j++)
            if (asc ? R[i] > R[j] : R[i] < R[j])
                k++;
    return k;
}
/*! The rank of one candidate in the choice below, the smaller first: the distance of its stage
 *  count from the target, its stage count, its balance, the key of the order of its
 *  radices, its pairs out of order, and its place in the list. */
typedef struct { int d, k; double s; est__odd_key_t o; int inv, i; } est__rank_t;
//! Tells whether candidate a ranks before b.
static inline int est__rank_lt(const est__rank_t *a, const est__rank_t *b)
{
    if (a->d != b->d) return a->d < b->d;
    if (a->k != b->k) return a->k < b->k;
    if (a->s < b->s - 1e-9 || a->s > b->s + 1e-9) return a->s < b->s;
    //! The keys of the order of the radices; all 0 where that rule does not apply.
    if (a->o.k1 != b->o.k1) return a->o.k1 < b->o.k1;
    if (a->o.k2 != b->o.k2) return a->o.k2 < b->o.k2;
    if (a->o.k3 != b->o.k3) return a->o.k3 < b->o.k3;
    if (a->o.k4 != b->o.k4) return a->o.k4 < b->o.k4;
    if (a->o.k5 != b->o.k5) return a->o.k5 < b->o.k5;
    if (a->inv != b->inv) return a->inv < b->inv;
    return a->i < b->i;
}
//! Tells whether a chain holds a 15.
static inline int est__has15(const int *R, int n)
{
    int i;
    for (i = 0; i < n; i++)
        if (R[i] == 15)
            return 1;
    return 0;
}
/*! Chooses, among the chains of the list that begin with pre[0 .. np), how the rest (of
 *  product Nrest) runs. One stage, when the list has it and it may run (single, and
 *  est__single_ok). Else the chain of two stages or more that is first by: the stage count
 *  nearest to the target, the fewer on a tie; then the least sum of (log2 R)^2; then the
 *  order (ascending, except in the natural pass on wide rows: descending); then the order
 *  of the list. The target is ceil(log2 Nrest / 4) on narrow rows, and / 3 on wide rows or
 *  when wide is set. A rest with no such chain takes its one stage, when the list has it.
 *  Returns the stage count, with the chain in R; 0 when there is none.
 *
 *  An odd rest. log2 / 3 counts the stages of an odd length as if their radix were 8, which
 *  gives wide rows one stage too many (81 as 3.3.9, where 9.9 is faster). So for an odd
 *  rest the target is the fewest stages that a chain without a 15 reaches, when that is
 *  fewer; and then no chain with a 15 is taken. In these chains 3 x 5 as two stages is
 *  faster than the fewest stages through a 15. */
static inline int est__pick_r(const est_pool_t *P, const int *pre, int np, int Nrest, const est_machine_t *m,
                              long long w, int nat, int wide, int single, unsigned rules, int *R)
{
    //! The stage count for radix 16: on a narrow row, or (WIDE) where the plane fits the L2.
    const long long Nall = (long long)Nrest * (np > 0 ? est_prod(pre, np) : 1);
    const int narrow = !wide && (est__narrow(m, w) || est__wide_fit(m, (int)Nall, w, rules));
    const int bits = est__ceil_lg(Nrest), asc = !(nat && !narrow);
    int kt = narrow ? (bits + 3) / 4 : (bits + 2) / 3, no15 = 0;
    int i, best = -1, one = -1, N = Nrest, odd;
    est__rank_t b, r;
    memset(&b, 0, sizeof b);
    memset(&r, 0, sizeof r);
    for (i = 0; i < np; i++)
        N *= pre[i];
    odd = (rules & EST_ND_2D_R_ORDER) && !est_is_pow2(N);
    if (Nrest & 1) //! an odd rest: the fewest stages that a chain without a 15 reaches
        for (i = 0; i < P->n; i++)
        {
            const int k = P->len[i] - np;
            if (k < 2 || k >= kt || (np && memcmp(P->c[i], pre, sizeof(int) * (size_t)np)) || est__has15(P->c[i] + np, k))
                continue;
            kt = k;
            no15 = 1;
        }
    for (i = 0; i < P->n; i++)
    {
        const int k = P->len[i] - np;
        if (k < 1 || (np && memcmp(P->c[i], pre, sizeof(int) * (size_t)np)))
            continue;
        if (k == 1)
        {
            if (P->c[i][np] == Nrest)
                one = i;
            continue;
        }
        if (no15 && est__has15(P->c[i] + np, k))
            continue;
        r.d = k > kt ? k - kt : kt - k;
        r.k = k;
        r.s = est__sumsq(P->c[i] + np, k);
        if (odd)
            est__odd_key(m, N, P->c[i], P->len[i], w, &r.o);
        r.inv = est__inversions(P->c[i] + np, k, asc);
        r.i = i;
        if (best < 0 || est__rank_lt(&r, &b))
        {
            best = i;
            b = r;
        }
    }
    if (one >= 0 && (best < 0 || (single && est__single_ok(m, Nrest, w, nat) && !est__spills_single(Nrest))))
        best = one;
    if (best < 0)
        return 0;
    memcpy(R, P->c[best], sizeof(int) * (size_t)P->len[best]);
    return P->len[best];
}
//! The same with no rule on.
static inline int est__pick(const est_pool_t *P, const int *pre, int np, int Nrest, const est_machine_t *m,
                            long long w, int nat, int wide, int single, int *R)
{
    return est__pick_r(P, pre, np, Nrest, m, w, nat, wide, single, 0u, R);
}
/*! The first radix of the column chain of a power of two, on rows of one way of the L1 cache
 *  or more: the largest power of two within the count of the ways. It is 8 at 8 and at 12
 *  ways, and 4 where the CPU reports no ways, which assumes a small L1 cache.
 *
 *  The column chain and the sets of the L1 cache. On a row shorter than one way
 *  (16 w < L1d / ways), only the chains of which no stage fills a set are taken
 *  (est__col_crowds), where one exists: a first stage of 32 or 16 holds 64 or 32 lines in
 *  one set, and is much slower there, most of all at 8 ways. On a row of one way or more,
 *  the legs of every stage fall into one set; there a power of two from 2^s1 starts with
 *  this radix, as it does in the races of the planner. */
static inline int est_col_lead(const est_machine_t *m)
{
    int r = 4;
    while (m->l1d_ways > 0 && 2 * r <= m->l1d_ways)
        r *= 2;
    return r;
}
/* The column with the factors 3, 5 and 7 on wide rows (the rule ODDCT; the 2D complex plan
 * and the plan of rank 3, on one thread). It applies where N is not a power of two, has no
 * prime factor above 7, and has at most 8 as its power of two, on rows that are not narrow
 * (est__narrow). Among the chains of the whole list of the create (with the radices 21, 25
 * and 27, which est__pool leaves out) that have the fewest stages: those of which no stage
 * fills a set of the L1 cache (est__col_sets), and which, with two stages or more, hold no
 * 27. Of those: the most balanced (est__sumsq), then the largest radix first, then the
 * order of the list. One stage counts too: 21, 25 or 27 as one column kernel. Where no
 * such chain exists, the choice is that of est__pick_r.
 *
 * Why. The column kernels of 15, 21, 25 and 27 are the factored kernels (n1c_ct and t2c_ct;
 * vfft_il2p_n1c_fn in il/rank1/il2p.h). A stage of one of them costs less than the pass
 * that it saves, so on wide rows the fewest stages win. On rows of one way of the L1 cache,
 * where every leg of a stage falls into one set, the same chains lose; the count of the
 * sets keeps them out. A 27 in a chain of two stages or more wins nowhere. Narrow rows
 * keep the choice of est__pick_r, which is the fastest there, or close to it. The rule is
 * not applied at T > 1, to the real plans, or to a lane-major batch. */
static inline int est__smooth7(long long n); //!< defined below
/*! The choice of the rule ODDCT, described above. Returns the stage count, with the chain in
 *  R, or 0 when no chain qualifies. */
static inline int est__pick_smooth_wide(const est_machine_t *m, int N, long long w, int *R)
{
    //! Static, and not on the stack: creates run one at a time.
    static int pool[VFFT_IL2D_POOL_MAX][8], plen[VFFT_IL2D_POOL_MAX];
    int cur[8], n = 0, dropped = 0, kmin = 99, best = -1, binv = 0, i, j;
    double bs = 0.0;
    memset(cur, 0, sizeof cur);
    _il2d_enum_rec(N, 0, cur, pool, plen, &n, &dropped);
    for (i = 0; i < n; i++)
        if (plen[i] < kmin)
            kmin = plen[i];
    for (i = 0; i < n; i++)
    {
        const int k = plen[i];
        double s;
        int inv, has27 = 0;
        if (k != kmin || est__col_sets(m, N, pool[i], k, w) > 0)
            continue;
        for (j = 0; j < k; j++)
            has27 |= pool[i][j] == 27;
        if (has27 && k > 1)
            continue;
        s = est__sumsq(pool[i], k);
        inv = est__inversions(pool[i], k, /*asc=*/0);
        if (best < 0 || s < bs - 1e-9 || (s < bs + 1e-9 && inv < binv))
        {
            best = i;
            bs = s;
            binv = inv;
        }
    }
    if (best < 0)
        return 0;
    memcpy(R, pool[best], sizeof(int) * (size_t)plen[best]);
    return plen[best];
}
/*! The column chain of N over rows of w complex values, in the natural pass (nat = 1) or the
 *  scrambled pass. In this order: one stage, when it may run; a Rader prime first, and then
 *  the rest; on a plane larger than the L1 cache whose rows are within one way of it, the
 *  chains that fill no set (sets = 1; a plane within the L1 cache is a cheap pass whatever
 *  its sets are); a power of two from 2^s1 on wider rows, starting with est_col_lead; else
 *  the choice of est__pick_r. sets = 0: the chain of est__pick_r for the row width alone
 *  (the rule of the first axis of a real plan of rank 3 asks for the narrow and for the
 *  wide chain by their row widths). Returns 0 when the list has no chain at N: the create
 *  then takes a Bluestein column.
 *
 *  The natural pass of a lane-major batch (EST_ND_R_LMSET): the check of the sets counts in
 *  the lane-major way of est__col_crowds, with both instruction sets (see
 *  EST_ND_VEC_FILLS_LINE), and at the L2 as at the L1: the chains are those that crowd the
 *  sets the least (est__lm_least_crowded). They are the chains that fill no set where one
 *  exists. A long power of two has none within the stages of the list, and the choice of
 *  est__pick_r alone gives it a gather of radix 32 or 64 over legs that are megabytes apart:
 *  more lines in one set of the L2 than it has ways, and a pass that is much slower. On a
 *  pass that runs on one thread (EST_ND_R_LMONE), where the
 *  check reads the plane, one stage is taken while it fills no set, whatever the size of
 *  the plane: it is one pass over the plane, where a chain is two or more. On several
 *  threads two stages are faster, so one stage is the form of one thread only.
 *
 *  A chain written under the key of a 2D complex plan of one thread (EST_ND_R_KEY1): every
 *  choice above is made among the chains that the door builds as written there
 *  (est_chain_cap). */
static inline int est__col_chain_r(const est_machine_t *m, int N, long long w, int nat, int sets, unsigned rules, int *R)
{
    const int lm = nat && (rules & EST_ND_R_LMSET) != 0;
    const int filt = sets && est__col_set_reach(m, N, w) && (lm || !EST_ND_VEC_FILLS_LINE);
    const int lm1 = lm && filt && (rules & EST_ND_R_LMONE) != 0;
    est_pool_t P, Q;
    int k, i, pre[1] = { 0 }, one = 0;
    est__pool_cap(N, (rules & EST_ND_R_KEY1) ? est_chain_cap(N, 1) : VFFT_IL2D_CHAIN_MAX, &P);
    if (P.n == 0)
        return 0;
    //! A Rader prime: every candidate is p, and then a chain of N / p (il/rank2/il2d_cols.h).
    if (VFFT_IL2D_RADER_RADIX(P.c[0][0]))
    {
        pre[0] = P.c[0][0];
        if (N == pre[0])
        {
            R[0] = N;
            return 1;
        }
        return est__pick_r(&P, pre, 1, N / pre[0], m, w, nat, 0, 1, rules, R);
    }
    for (i = 0; i < P.n; i++)
        if (P.len[i] == 1)
            one = 1;
    /* One stage: within the L1 cache; or (rule WIDE) a power of two up to 64 whose plane fits
     * the L2; or the natural pass of a lane-major batch on one thread, when it fills no set.
     * 25 and 27 run as one stage only with the rule ODDCT, on the factored kernel. */
    if (one && (est__single_ok(m, N, w, nat) || (N <= 64 && est__wide_fit(m, N, w, rules)) ||
                (lm1 && !est__col_crowds(m, N, &N, 1, w, 1))) &&
        !(est__spills_single(N) && !(rules & EST_ND_R_ODDCT)))
    {
        R[0] = N;
        return 1;
    }
    //! ODDCT: the fewest stages that fill no set, the most balanced, the largest radix first.
    if ((rules & EST_ND_R_ODDCT) && !lm && !est_is_pow2(N) && (N & -N) <= 8 && est__smooth7(N) && !est__narrow(m, w) &&
        (k = est__pick_smooth_wide(m, N, w, R)) > 0)
        return k;
    /* A row within one way: the chains that fill no set, where one exists. A power of two from
     * 2^s1 starts with the largest first radix among them, and the rest is chosen as the
     * column chain of N / R0 itself. Otherwise the few stages for radix 16 would end on a
     * radix of 32 or 64 (2048 x 120 as 4.8.64), which is slower than four stages. */
    if (filt)
    {
        Q.n = 0;
        if (lm)
            est__lm_least_crowded(m, N, w, /*gather1=*/1, &P, &Q);
        else
            for (i = 0; i < P.n; i++)
                if (!est__col_crowds(m, N, P.c[i], P.len[i], w, 0))
                {
                    memcpy(Q.c[Q.n], P.c[i], sizeof Q.c[0]);
                    Q.len[Q.n++] = P.len[i];
                }
        if (Q.n && est_is_pow2(N) && N >= (1 << est_s1(m)))
        {
            for (i = 0; i < Q.n; i++)
                if (Q.len[i] > 1 && Q.c[i][0] > pre[0])
                    pre[0] = Q.c[i][0];
            if (pre[0] && (k = est__pick_r(&Q, pre, 1, N / pre[0], m, w, nat, 0, 1, rules, R)) > 0)
                return k;
            pre[0] = 0;
        }
        if (Q.n && (k = est__pick_r(&Q, pre, 0, N, m, w, nat, 0, 1, rules, R)) > 0)
            return k;
    }
    else if (est_is_pow2(N) && N >= (1 << est_s1(m)))
    {
        pre[0] = est_col_lead(m);
        if ((k = est__pick_r(&P, pre, 1, N / pre[0], m, w, nat, 0, 1, rules, R)) > 0)
            return k;
    }
    return est__pick_r(&P, pre, 0, N, m, w, nat, 0, 1, rules, R);
}
//! The same with no rule on.
static inline int est__col_chain_x(const est_machine_t *m, int N, long long w, int nat, int sets, int *R)
{
    return est__col_chain_r(m, N, w, nat, sets, 0u, R);
}
/*! The inner chain of a Bluestein column at M. The create races it without bands in the
 *  scrambled pass (il/rank2/il2d_tier.h), so it is the chain of est__pick with radix 8 at
 *  most, of two stages or more, whatever the row width is. */
static inline int est_blu_chain(const est_machine_t *m, int M, long long w, int *R)
{
    est_pool_t P;
    est__pool(M, &P);
    return est__pick(&P, NULL, 0, M, m, w, 0, 1, 0, R);
}
/*! Writes the token of the kernel forms as a race writes it (il/rank2/il2d_tier.h). It is
 *  written only when a stage has several column forms (vfft_il2p_col_forms in
 *  il/rank1/il2p.h; for a complex column, radix 32): one name for each stage, which is the
 *  default of the create, names[0]. */
static inline void est__col_forms(const int *R, int nst, char *f, size_t cap)
{
    const char *nm[VFFT_IL2P_COL_MAXFORMS];
    est_sb_t s;
    int i, any = 0;
    est_sb_init(&s, f, cap);
    for (i = 0; i < nst; i++)
        if (vfft_il2p_col_forms(R[i], 0, nm) > 1)
            any = 1;
    if (!any)
        return;
    for (i = 0; i < nst; i++)
    {
        (void)vfft_il2p_col_forms(R[i], 0, nm);
        est_sb_add(&s, "%s%s", i ? "." : "", nm[0]);
    }
    if (s.len >= cap)
        f[0] = 0;
}
//! The spans of a column pass: L[s] = N / (R[0] .. R[s-1]) (il/rank2/il2d_cols.h).
static inline void est__spans(int N, const int *R, int nst, int *L)
{
    int s, l = N;
    for (s = 0; s < nst; s++)
    {
        L[s] = l;
        l /= R[s];
    }
}
/*! Lists the band widths that the create accepts below N (rank 2: il/rank2/il2d_tier.h; rank
 *  3: il/rank3/fftnd_il.h): the fixed widths that the rule of the cut allows, and the spans
 *  of the stages of 8 rows or more. The race offers a span only while its band fits the L2,
 *  but a create accepts any width that the rules allow; the check of
 *  il/estimate/c2c_estimate_nd_il.h relies on that. Returns the count. */
static inline int est__wl_pool(const est_col_t *c, int *out)
{
    int L[8], n = 0, p, s, q, dup;
    est__spans(c->N, c->R, c->nst, L);
    for (p = 0; p < VFFT_IL2D_WL_LADDER_N; p++)
        if (VFFT_IL2D_WL_LADDER[p] < c->N && vfft_policy_il2d_wl_cut(c->N, c->nst, L, VFFT_IL2D_WL_LADDER[p]) >= 0)
            out[n++] = VFFT_IL2D_WL_LADDER[p];
    for (s = 1; s < c->nst; s++)
    {
        const int w = L[s];
        if (w >= c->N || !vfft_policy_il2d_band_ok(c->N, c->nst, L, w))
            continue;
        for (q = 0, dup = 0; q < n; q++)
            if (out[q] == w) dup = 1;
        if (!dup)
            out[n++] = w;
    }
    return n;
}

//! The choice for N1, and the choices of the column pass.

/*! Tells whether an inner chain is one that a Rader stage runs badly: a radix above
 *  EST_ND_RD_MAX_RADIX, an odd radix above EST_ND_RD_ODD_MAX, or a first radix
 *  of EST_ND_RD_MAX_RADIX or more. */
static inline int est__rd_inner_bad(const int *Rs, int nst)
{
    int i;
    if (Rs[0] >= EST_ND_RD_MAX_RADIX)
        return 1;
    for (i = 0; i < nst; i++)
        if (Rs[i] > EST_ND_RD_MAX_RADIX || ((Rs[i] & 1) && Rs[i] > EST_ND_RD_ODD_MAX))
            return 1;
    return 0;
}
/*! Sets the window of the Rader stage of a column chain, where it has one, for a column that
 *  runs on T threads: the rule stands at EST_ND_RD_W. With fewer columns in the stage,
 *  (N / p) w, the window is the one that holds them, as the engine takes a width that is
 *  asked for (_ilrd_one_window and _ilrd_create in il/rank1/il_rader_stage.h). */
static inline void est__rd_window(const est_machine_t *m, est_col_t *c, int T)
{
    size_t W = EST_ND_RD_W, ncol;
    if (c->rd_n < 1)
        return;
    ncol = (size_t)(c->N / c->R[0]) * (size_t)c->w;
    while (T > 1 && W > EST_ND_RD_W_MIN && 16LL * c->R[0] * (long long)W > m->l2 / 2)
        W /= 2;
    if (W > ncol)
        W = _ilrd_one_window(ncol);
    if (W < VFFT_ILRD_W_MIN)
        W = VFFT_ILRD_W_MIN;
    c->rdw = (int)W;
}
/*! Sets the Rader stage of a column chain, which is its first stage. The inner chain of p - 1
 *  is the one that the engine chooses (_ilrd_pick_chain in il/rank1/il_rader_stage.h; it
 *  never starts with radix 64, so a request for it builds it again), unless
 *  est__rd_inner_bad rejects it. Then, among the candidates of the engine
 *  (_ilrd_enum_inners, the list that the planner races): the fewest stages that pass, with
 *  the smallest radices first. When none passes (every chain holds a prime factor of p - 1
 *  that the test rejects, as 19 at p = 2053), and the choice of the engine holds a radix
 *  whose direct kernel spills, the order of the 1D estimate is taken (est_rader_window):
 *  the fewest stages without such a radix, the smallest radices first. The window is that of
 *  est__rd_window on T threads. c holds N, w and the prime p as its first radix. Returns -1
 *  when p - 1 has no inner chain. */
static inline int est__rader(const est_machine_t *m, est_col_t *c, int T)
{
    const int p = c->R[0];
    _ilrd_inner_t cand[VFFT_ILRD_MAX_INNERS];
    int nestp = 0, n, i, pass, best = -1;
    if (!_ilrd_pick_chain(p - 1, c->rd, &c->rd_n, &nestp))
        return -1;
    if (est__rd_inner_bad(c->rd, c->rd_n))
    {
        n = _ilrd_enum_inners(p - 1, cand, VFFT_ILRD_MAX_INNERS);
        for (pass = 0; best < 0 && pass < 1 + est_rader_inner_spills(c->rd, c->rd_n); pass++)
            for (i = 0; i < n; i++)
                if (!(pass ? est_rader_inner_spills(cand[i].Rs, cand[i].nst) : est__rd_inner_bad(cand[i].Rs, cand[i].nst)) &&
                    (best < 0 || cand[i].nst < cand[best].nst ||
                     (cand[i].nst == cand[best].nst &&
                      memcmp(cand[i].Rs, cand[best].Rs, sizeof(int) * (size_t)cand[i].nst) < 0)))
                    best = i;
        if (best >= 0)
        {
            memcpy(c->rd, cand[best].Rs, sizeof(int) * (size_t)cand[best].nst);
            c->rd_n = cand[best].nst;
        }
    }
    est__rd_window(m, c, T);
    return 0;
}

/* The four-step with a prime side. est__fs_child_prime writes the 2D child of a 1D four-step
 * at a split N1 x N2 of a composite with a prime factor above the chain radices, as the
 * tokens of the 2D row that a race records (_k1fs_row_put_child in il/rank1/k1_fourstep.h):
 *
 *   - the column chain, which starts with the Rader stage where N1 holds the prime
 *     (fs_chain=p.<the rest>, with its inner chain fs_rd and its window fs_rdw by the rule
 *     of est__rader), and fs_blu=0;
 *   - the walk without bands wherever a Rader stage starts the chain, which is what the
 *     races choose; else the bands of est_fs_wl, which share out evenly over the threads;
 *   - the switches as est__fs_child writes them;
 *   - the row plan at N2: the plan of this estimate for N2 in natural order, in place, on
 *     one thread, as the rows that est_put_rows writes for it (the row of the method of the
 *     prime engine among them), as rp_ tokens under fs_rp_ (vfft_child_row_update in
 *     il/wisdom/wisdom2_child.h).
 */

/*! Writes the row plan of that 2D child: N, in natural order, in place, on one thread. Its
 *  rows are made by est_put_rows in a store of their own, and written as the 2D row holds
 *  them: fs_rp_k<i>=<key>, and fs_rp_<i>_<token>=<value>. */
static inline int est__fs_role_rows(const est_machine_t *m, int N, est_sb_t *s, char *why, size_t whylen)
{
    est_recipe_t row;
    est_request_t rq;
    struct vfft_wisdom_s *S;
    int i;
    if (est_c2c(m, N, 0, 1, 1, 1, &row, why, whylen) != 0)
        return -1;
    memset(&rq, 0, sizeof rq);
    rq.N = N;
    rq.transform = VFFT_C2C;
    rq.order = VFFT_ORDER_NATURAL;
    rq.placement = VFFT_PLACEMENT_IN;
    rq.nthreads = 1;
    if (!(S = vfft_child_store_new()))
        return est_refuse(why, whylen, "out of memory");
    if (est_put_rows(&S->vw2, &row, &rq, 1, why, whylen))
    {
        vfft_child_store_free(S);
        return -1;
    }
    for (i = 0; i < S->vw2.nrec; i++)
    {
        const vw2_rec_t *r = &S->vw2.rec[i];
        char kb[320];
        size_t j;
        int t;
        vw2__key_format(&r->key, kb, sizeof kb);
        for (j = 0; kb[j]; j++)
            if (kb[j] == ' ') kb[j] = ',';
        est_sb_add(s, " fs_rp_k%d=%s", i + 1, kb);
        for (t = 0; t < r->ntok; t++)
            if (r->tok[t].sect == 1)
                est_sb_add(s, " fs_rp_%d_%s=%s", i + 1, r->tok[t].name, r->tok[t].val);
    }
    vfft_child_store_free(S);
    return 0;
}
/*! The column chain of the 2D child of a four-step with a prime side at N1 columns, under the
 *  key of the child at T threads, into c (room for 8 stages). A column with a Rader prime p
 *  (vfft_policy_il2d_rader_prime) starts with the stage p, and then a chain of N1 / p. Such a
 *  column is a length for the prime engine, which the door's rule on long chains does not
 *  reach (vfft_policy_il2d_colclass): its bound, est_fs_cap at N1, is the reach of the lists,
 *  VFFT_IL2D_CHAIN_REACH, for the chain of N1 / p. Any other column takes est_fs_col_chain,
 *  within the door's bound under the key of the child. Returns the count of stages; 0 when
 *  there is no chain. */
static inline int est__fs_prime_col_chain(int N1, int T, int *c)
{
    const int p = vfft_policy_il2d_rader_prime(N1);
    int k;
    if (!p)
        return est_fs_col_chain(N1, c, T);
    c[0] = p;
    if (N1 / p == 1)
        return 1;
    k = est_fs_col_chain25(N1 / p, c + 1, 0, est_fs_cap(N1, T));
    return k ? 1 + k : 0;
}
/*! The split of a four-step with a prime side at N, for its child at T threads, into a[*j] x
 *  b[*j]. The door takes from a row any split of its list (vfft_k1fs_splits: the most
 *  balanced first; on a tie the smaller column side), and builds the child of that row as
 *  written only where its column chain is within the door's bound under the key of the child
 *  (_il2d_chain_cap in il/rank2/il2d_tier.h). On several threads the split is the one with
 *  the prime on a side of its own (vfft_k1fs_prime_split, always in the list). On one
 *  thread, and where that column side has no such chain, it is the first of the list whose
 *  column side has one (est__fs_prime_col_chain). With none, it is the first of the list, whose
 *  child then names the reason. Returns the count of splits in the list; 0 when it is empty. */
static inline int est__fs_prime_split(long long N, int T, int *a, int *b, int *j)
{
    int c[8], n1, n2;
    const int ns = vfft_k1fs_splits((int)N, a, b, VFFT_K1FS_MAX_SPLITS);
    if (T > 1 && vfft_k1fs_prime_split((int)N, &n1, &n2) && est__fs_prime_col_chain(n1, T, c))
        for (*j = 0; *j < ns; ++*j)
            if (a[*j] == n1)
                return ns;
    for (*j = 0; *j < ns; ++*j)
        if (est__fs_prime_col_chain(a[*j], T, c))
            return ns;
    *j = 0;
    return ns;
}
/*! Writes the 2D child of a four-step with a prime side at N1 x N2 into fs, as the note above
 *  describes. T is the thread count of the plan. Returns 0, or -1 with the reason. */
static inline int est__fs_child_prime(const est_machine_t *m, int N1, int N2, int T, char *fs, size_t cap,
                                      char *why, size_t whylen)
{
    est_col_t col;
    est_sb_t s;
    int c[8], nst, wl, i, odd = 0, multi = 0;
    const int p = vfft_policy_il2d_rader_prime(N1);
    memset(&col, 0, sizeof col);
    if (!(nst = est__fs_prime_col_chain(N1, T, c)))
        return p ? est_refuse(why, whylen, "the four-step %dx%d: no column chain at %d after the Rader stage %d", N1,
                              N2, N1 / p, p)
                 : est_refuse(why, whylen, "the four-step %dx%d has no column chain at %d", N1, N2, N1);
    if (p)
    {
        col.N = N1;
        col.w = N2;
        col.R[0] = p;
        if (est__rader(m, &col, T) != 0 || col.rd_n < 1)
            return est_refuse(why, whylen, "the four-step %dx%d: no Rader inner at %d", N1, N2, p - 1);
    }
    wl = p ? 0 : est_fs_wl(m, c, nst, N1, N2, T);
    est_sb_init(&s, fs, cap);
    est_sb_add(&s, "fs_chain=");
    est_sb_chain(&s, c, nst);
    if (p)
    {
        est_sb_add(&s, " fs_rd=");
        est_sb_chain(&s, col.rd, col.rd_n);
        est_sb_add(&s, " fs_rdw=%d", col.rdw);
    }
    for (i = 0; i < nst; i++)
    {
        if (c[i] & 1) odd = 1;
        if (c[i] == 32) multi = 1;
    }
    if (odd) est_sb_add(&s, " fs_blu=0");
    if (multi)
    {
        est_sb_add(&s, " fs_forms=");
        for (i = 0; i < nst; i++)
            est_sb_add(&s, "%s%s", i ? "." : "", c[i] == 32 ? "b48" : c[i] == 64 ? "b88" : "-");
    }
    est_sb_add(&s, " fs_wl=%d fs_tf=%d fs_ro=0 fs_sw=0 fs_rbk=8 fs_turn=0 fs_csk=0", wl, wl > 0);
    if (T > 1)
        est_sb_add(&s, " fs_cmt=1 fs_mtarm=%d fs_msw=%d", wl == 0, wl == 0 ? 128 : 0);
    if (est__fs_role_rows(m, N2, &s, why, whylen) != 0) //! the row plan at N2
        return -1;
    if (s.len >= cap)
        return est_refuse(why, whylen, "the four-step %dx%d: its child's tokens pass %u bytes", N1, N2, (unsigned)cap);
    return 0;
}
/*! The recipe of the four-step with a prime side (the third test of est_c2c): the split of
 *  est__fs_prime_split at the T of the plan (il_mt at T > 1), with its child at that T. o is
 *  written only when the child can be written. */
static inline int est_fs_route_prime(const est_machine_t *m, long long N, int T, est_recipe_t *o, char *why,
                                     size_t whylen)
{
    int a[VFFT_K1FS_MAX_SPLITS], b[VFFT_K1FS_MAX_SPLITS], j;
    const int Tc = T > 1 ? T : 1;
    est_recipe_t r;
    if (!est__fs_prime_split(N, Tc, a, b, &j))
        return est_refuse(why, whylen, "N = %lld has no four-step split with a prime side", N);
    memset(&r, 0, sizeof r);
    r.k1_il_route = VFFT_K1_IL_FS;
    r.il_R1 = a[j];
    r.il_R2 = b[j];
    r.il_kv = 0;
    if (T > 1)
        r.il_mt = a[j];
    if (est__fs_child_prime(m, a[j], b[j], Tc, r.fs, sizeof r.fs, why, whylen))
        return -1;
    *o = r;
    return 0;
}
/*! The column over rows of the prime engine. When the rows are a length of the 1D prime
 *  engine, a column of a power of two that the list has as one kernel stays one stage,
 *  whatever the size of the plane. Each row is then a 1D plan of its own, and no row walk
 *  is folded into the column pass. So the column pass is a pass over the plane of its own,
 *  and one pass is faster than two. The races of the planner keep the single stage over
 *  such rows, and split it over rows of a power of two. */
static inline void est__col_single_under_prime_rows(est_col_t *c)
{
    est_pool_t P;
    int i;
    if (c->nst < 2 || !est_is_pow2(c->N))
        return;
    est__pool(c->N, &P);
    for (i = 0; i < P.n; i++)
        if (P.len[i] == 1 && P.c[i][0] == c->N)
        {
            c->R[0] = c->N;
            c->nst = 1;
            est__col_forms(c->R, 1, c->forms, sizeof c->forms);
            return;
        }
}
/*! The length of the Bluestein of a column of N: the power of two, at least 16, that is at
 *  least 2N - 1 (il/rank2/il2d_cols.h). It is computed in 64 bits: at an N near the top of
 *  the range of an int, a loop on an int would not end. */
static inline long long est__blu_m(long long N)
{
    long long M = 16;
    while (M < 2 * N - 1)
        M <<= 1;
    return M;
}
/*! Makes c the Bluestein column: its N, w and order are kept, and everything else is
 *  replaced. M is the length of est__blu_m; the chain is that of M (est_blu_chain); and the
 *  turned prime pass is set (tpc = 1) where its 1D plan of N can be served
 *  (vfft_policy_c2c_1d_served, the rule by which the create offers the pass); elsewhere the
 *  column stays the plain Bluestein (tpc = 0), as the create keeps it. An M that cannot have
 *  a chain (above 2^24: four stages of at most 64) is refused, and an M above the range of an
 *  int at once. It is the column where no chain exists (a column of one row among them), and
 *  the prime column that takes the turned prime pass in the place of its Rader stage
 *  (est__col_turned; est_plan_lm_n for a lane-major batch). Returns 0, or -1 with the reason. */
static inline int est__col_blu(const est_machine_t *m, est_col_t *c, char *why, size_t whylen)
{
    const int N = c->N, nat = c->nat;
    const long long w = c->w, M = est__blu_m(N);
    memset(c, 0, sizeof *c);
    c->N = N;
    c->w = w;
    c->nat = nat;
    c->blu = -1;
    c->tpc = -1;
    if (M > INT_MAX || (c->nst = est_blu_chain(m, (int)M, w, c->R)) < 1)
        return est_refuse(why, whylen, "N = %d has no column chain and its Bluestein length %lld none either", N, M);
    c->blu = (int)M;
    c->tpc = vfft_policy_c2c_1d_served(N);
    est__col_forms(c->R, c->nst, c->forms, sizeof c->forms);
    return 0;
}
/*! Plans the column pass of N over rows of w. The chain, when the list has one: with blu=0
 *  where N is not a power of two (the chain is faster than the Bluestein; the race records
 *  blu only then, il/rank2/il2d_tier.h), and with the inner chain and the window of a Rader
 *  stage where one starts the chain, for one thread (a caller that threads the column asks
 *  est__rd_window again). Else the Bluestein column (est__col_blu); a column of
 *  one row has no chain, and the create builds it as that Bluestein too. The band width is
 *  left to the caller. Returns 0, or -1 with the reason. */
static inline int est_col_plan_r(const est_machine_t *m, int N, long long w, int nat, unsigned rules, est_col_t *c,
                                 char *why, size_t whylen)
{
    memset(c, 0, sizeof *c);
    c->N = N;
    c->w = w;
    c->nat = nat;
    c->blu = -1;
    c->tpc = -1;
    if (N < 1 || w < 1)
        return est_refuse(why, whylen, "a column of %d rows over %lld lanes", N, w);
    c->nst = est__col_chain_r(m, N, w, nat, 1, rules, c->R);
    if (c->nst < 1)
        return est__col_blu(m, c, why, whylen);
    c->blu = est_is_pow2(N) ? -1 : 0;
    if (VFFT_IL2D_RADER_RADIX(c->R[0]) && est__rader(m, c, 1))
        return est_refuse(why, whylen, "N = %d: the Rader stage at %d has no inner chain of %d", N, c->R[0], c->R[0] - 1);
    est__col_forms(c->R, c->nst, c->forms, sizeof c->forms);
    return 0;
}
/*! The lanes of one worker of the turned prime pass over `lanes` lanes on T threads:
 *  ceil(lanes / workers), with one worker for each lane at most (_il2d_cols_lane_team in
 *  il/rank2/il2d_tier.h). T = 1: the pass runs on one thread, and its share is all the lanes. */
static inline long long est__lanes_share(long long lanes, int T)
{
    const long long w = T > 1 ? (lanes < (long long)T ? lanes : (long long)T) : 1;
    return w > 0 ? (lanes + w - 1) / w : lanes;
}
/*! Tells whether a column with a Rader stage at the prime p, where p - 1 has a prime factor
 *  above the chain radices, takes the turned prime pass at `share` lanes for a worker, two or
 *  more. The stage nests a second Rader stage in its convolution, of q points: what is left
 *  of p - 1 without the chain radices (vfft_policy_rough47). The 1D plan of the turned pass
 *  needs no such nesting.
 *
 *   - Once the q points of the narrowest window of the stage (EST_ND_RD_W_MIN lanes) exceed
 *     the L1 cache, the turned pass is the faster one at any count of lanes.
 *   - Under that the stage is the faster one over many lanes. While a worker has few lanes,
 *     EST_ND_TPC_LANES or less, the cost of the nested stage is spread over too few of them,
 *     and the turned pass is the faster one. */
#define EST_ND_TPC_LANES 3
static inline int est__nested_turned(const est_machine_t *m, int p, long long share)
{
    return share <= (long long)EST_ND_TPC_LANES ||
           16LL * EST_ND_RD_W_MIN * vfft_policy_rough47(p - 1) > (long long)m->l1d;
}
/*! Tells whether a column whose first stage is a Rader stage at the prime p takes the turned
 *  prime pass instead: a first axis of N rows over `lanes` lanes, on T threads (1: the pass
 *  runs on one thread). Every plan with such a column asks here: the planes and the plans of
 *  rank 3 and above (est__col_turned), the lane-major batches, complex and real. (The pass
 *  at N / 2 of an even real 1D batch has a rule of its own, in
 *  il/estimate/real_estimate_lm_il.h.)
 *
 *  The Rader stage transforms its lanes side by side: a window runs one convolution of p - 1
 *  points over all its lanes. The turned pass has the 1D plan of N on one lane at a time, on
 *  a row of its own, and writes the plane back by rows. Both thread by lanes. The answer:
 *
 *   - One lane for a worker (est__lanes_share): the turned pass. Its worker runs one 1D
 *     plan, and the stage has nothing to run side by side there.
 *   - Where p - 1 has a prime factor above the chain radices (vfft_policy_prime_cell), the
 *     stage nests a second Rader stage: est__nested_turned answers, on one thread and on
 *     several.
 *   - Any other prime, on one thread, from two lanes: the stage. The 1D plan of such an N
 *     runs the same convolution of p - 1 points for each lane apart.
 *   - On threads, from two lanes for a worker: the stage, but for a range under one cache
 *     line on a plane that is not cut at whole lines. A worker of the stage writes its
 *     range of lanes in every row of the plane. On a plane whose rows are a whole number of
 *     lines apart, the ranges are whole lines (_il2d_lanes_grain in il/rank2/il2d_tier.h).
 *     On any other plane a range starts inside a line in most rows, and a range under one
 *     line shares every line that it writes with a neighbour: the turned pass, which shares
 *     no line while it transforms, is the faster one there. From one line for a worker the
 *     stage is the faster one on such a plane too.
 *
 *  Where no 1D plan of N can be served (vfft_policy_c2c_1d_served) there is no turned pass. */
static inline int est__prime_turned(const est_machine_t *m, int N, int p, long long lanes, int T)
{
    long long share;
    if (lanes < 1 || !vfft_policy_c2c_1d_served(N))
        return 0;
    share = est__lanes_share(lanes, T);
    if (share <= 1)
        return 1;
    if (vfft_policy_prime_cell(p - 1))
        return est__nested_turned(m, p, share);
    return T > 1 && lanes % (long long)_IL2D_LINE_LANES != 0 && share < (long long)_IL2D_LINE_LANES;
}
/*! Gives the column c, a prime column that is one Rader stage, the turned prime pass where
 *  est__prime_turned takes it. The column then says what the race of the create records when
 *  that pass wins against the stage: a Bluestein column, whose place the pass takes
 *  (est__col_blu; _il2d_tpc_meets_rader in il/rank2/il2d_tier.h). Returns 1 when c was changed;
 *  the 1D plan of N is then the caller's to make. */
static inline int est__col_turned(const est_machine_t *m, est_col_t *c, long long lanes, int T)
{
    est_col_t t = *c;
    char why[200];
    if (c->nst != 1 || c->rd_n < 1 || lanes < 2 || !est__prime_turned(m, c->N, c->R[0], lanes, T) ||
        est__col_blu(m, &t, why, sizeof why))
        return 0;
    *c = t;
    return 1;
}
//! est_col_plan_r with no rule on.
static inline int est_col_plan(const est_machine_t *m, int N, long long w, int nat, est_col_t *c, char *why,
                               size_t whylen)
{
    return est_col_plan_r(m, N, w, nat, 0u, c, why, whylen);
}
/*! Gives the column c the chain of a walk without bands (as est_blu_chain chooses: est__pick
 *  for wide rows, without a single stage). A chain with a Rader stage, a Bluestein column,
 *  and an N without such a chain keep theirs. lmsets = 1, for the natural pass of a
 *  lane-major batch whose plane the check of the sets reads: the choice is made among the
 *  chains that crowd the sets the least (est__lm_least_crowded, without the legs of the
 *  gather at the L1). That changes nothing where no stage of the chain of est__pick fills a
 *  set, which is most lengths. A length with a large power of two in it has legs that are a
 *  power of two apart, as a power of two has, and takes a chain that keeps them within the
 *  ways. Returns 1 when the chain was replaced, and 0 when it was kept. */
static inline int est__col_unbanded_r(const est_machine_t *m, est_col_t *c, int lmsets)
{
    est_pool_t P, Q;
    int R[8], k;
    if (c->blu > 0 || c->rd_n)
        return 0;
    est__pool(c->N, &P);
    if (lmsets)
        est__lm_least_crowded(m, c->N, c->w, /*gather1=*/0, &P, &Q);
    if ((k = est__pick(lmsets ? &Q : &P, NULL, 0, c->N, m, c->w, c->nat, /*wide=*/1, /*single=*/0, R)) < 1)
        return 0;
    memcpy(c->R, R, sizeof(int) * (size_t)k);
    c->nst = k;
    est__col_forms(c->R, c->nst, c->forms, sizeof c->forms);
    return 1;
}
//! The same, with the choice among all the chains.
static inline int est__col_unbanded(const est_machine_t *m, est_col_t *c)
{
    return est__col_unbanded_r(m, c, 0);
}
/*! The band width of one wide stage. The banded walk sweeps the whole plane once for each
 *  stage before the stage of the band, and runs the rest band by band, with the row pass
 *  folded in behind them (il/il_execute.h). A band that holds the span of stage 1,
 *  L[1] = N / R[0], leaves one sweep. So the width is the narrowest that the create accepts
 *  and that holds that span, or else the widest: the fewest sweeps that there are. No bound
 *  comes from a cache: the races of the planner choose bands from far below the L2 to far
 *  above it, and a band held within a fraction of the L2 would give no band on large
 *  planes, where the band is faster. */
static inline int est__wl_one_sweep(const est_col_t *c)
{
    int pool[16], L[8], n, i, best = 0, widest = 0;
    est__spans(c->N, c->R, c->nst, L);
    n = est__wl_pool(c, pool);
    for (i = 0; i < n; i++)
    {
        if (pool[i] >= L[1] && (!best || pool[i] < best))
            best = pool[i];
        if (pool[i] > widest)
            widest = pool[i];
    }
    return best ? best : widest;
}
/*! The band width of a 2D plan: none beside the skewed pass or the turned walk, on a chain of
 *  one stage or a Bluestein column, or while the plane fits L2 / plane_div
 *  (EST_ND_2D_PLANE_DIV, or EST_ND_3D_PLANE_DIV for the plane child of a plan of rank 3).
 *  Else that of one wide stage. */
static inline int est_wl_2d(const est_machine_t *m, const est_col_t *c, int N2, int csk, int turn, int plane_div)
{
    if (csk || turn || c->blu > 0 || c->nst < 2 || 16LL * c->N * N2 <= (long long)m->l2 / plane_div)
        return 0;
    return est__wl_one_sweep(c);
}
/*! The band width with the rule BAND (the 2D plan on one thread). No band while the three
 *  planes of the walk without bands (input, scratch, output) fit the L2: there the band
 *  gives up hits in the L2 for a plane that is streamed past every cache. No band on rows
 *  of an odd length: such rows are not whole vectors of 32 bytes, and leave through the
 *  cache on lines that they share with streamed rows (il/rank2/il2d_cols.h). No band where
 *  a block that the last column stage writes, R_last N2 points, is below EST_ND_BAND_BLK.
 *  Else that of one wide stage. Without the rule: est_wl_2d. */
static inline int est_wl_2d_r(const est_machine_t *m, const est_col_t *c, int N2, int csk, int turn, int plane_div,
                              unsigned rules)
{
    if (!(rules & EST_ND_2D_R_BAND))
        return est_wl_2d(m, c, N2, csk, turn, plane_div);
    if (csk || turn || c->blu > 0 || c->nst < 2 || 3LL * 16 * c->N * N2 <= (long long)m->l2 || (N2 & 1) ||
        (long long)c->R[c->nst - 1] * N2 < EST_ND_BAND_BLK)
        return 0;
    return est__wl_one_sweep(c);
}
/*! The band width of the first axis at rank 3: none on a chain of one stage or a Bluestein
 *  column; else that of one wide stage. */
static inline int est_wl_3d(const est_col_t *c)
{
    if (c->blu > 0 || c->nst < 2)
        return 0;
    return est__wl_one_sweep(c);
}
/*! Lists the strip widths of the create for this first axis, from its own list
 *  (_ilnd_sw_pool in il/rank3/fftnd_il.h): the powers of two from 8 to 1024 whose strip
 *  scratch, 16 N1 w bytes, fits the L2 of the machine, and that are no wider than the plane.
 *  There is none on a first axis of one stage or a Bluestein column, which has nothing to
 *  reorder. plane: the complex values behind one index of the first axis (N2 N3 at rank 3;
 *  above it, the block). */
static inline int est__sw_pool_p(const est_col_t *c, long long plane, int *out, int max)
{
    vfft_ilnd_t d;
    memset(&d, 0, sizeof d);
    d.N[0] = c->N;
    d.plane = (size_t)plane;
    d.ax0.blu = c->blu > 0 ? c->blu : 0;
    d.ax0.nst = c->nst;
    return _ilnd_sw_pool(&d, out, max);
}
//! The same at rank 3, for planes of N2 x N3.
static inline int est__sw_pool(const est_col_t *c, int N2, int N3, int *out, int max)
{
    return est__sw_pool_p(c, (long long)N2 * N3, out, max);
}
//! Defined below.
static inline int est_nf_p(const est_machine_t *m, const est_col_t *c, long long plane, int *nsw);
//! The form of natural order at rank 3, for planes of N2 x N3: see est_nf_p.
static inline int est_nf_3d(const est_machine_t *m, const est_col_t *c, int N2, int N3, int *nsw)
{
    return est_nf_p(m, c, (long long)N2 * N3, nsw);
}
/*! The form of natural order at rank 3, for the complex values behind one index of the first
 *  axis (the plane at rank 3; above it, the block). The strips (2) are taken when the volume
 *  is larger than the L3 (16 N1 N2 N3 bytes; an L3 that is not reported counts as exceeded,
 *  as in the 1D estimate) and the column of the first axis is short,
 *  16 N1 <= L1d / EST_ND_NF_L1_DIV. The width is the widest of the create whose strip
 *  scratch fits L2 / EST_ND_NSW_L2_DIV. Else the walk by cycles (1), also where no width of
 *  the create fits. Returns the form, with the width in *nsw (0 for the walk by cycles). */
static inline int est_nf_p(const est_machine_t *m, const est_col_t *c, long long plane, int *nsw)
{
    int sp[8], n, i;
    *nsw = 0;
    //! 16 N1 N2 N3 <= L3, written without the product.
    if (m->l3 > 0 && plane <= (long long)m->l3 / (16LL * c->N))
        return 1;
    if (16LL * c->N > (long long)m->l1d / EST_ND_NF_L1_DIV)
        return 1;
    n = est__sw_pool_p(c, plane, sp, 8);
    for (i = 0; i < n; i++)
        if (16LL * c->N * sp[i] <= (long long)m->l2 / EST_ND_NSW_L2_DIV && sp[i] > *nsw)
            *nsw = sp[i];
    return *nsw > 0 ? 2 : 1;
}

//! How the rows of a 2D plan run.

/*! Tells whether the kernels of the two passes of the rows have the forms that loop over
 *  rows: the row plan has to be a pair of the radices 4, 8 and 16, with plain or tangent
 *  kernels (the table in il/rank2/il2d_tier.h; the trial build asks the table itself). */
static inline int est__rowb2_form(const est_recipe_t *rp)
{
    int s;
    if (rp->k1_il_route != VFFT_K1_IL_2P_PURE)
        return 0;
    if ((rp->il_R1 != 4 && rp->il_R1 != 8 && rp->il_R1 != 16) || (rp->il_R2 != 4 && rp->il_R2 != 8 && rp->il_R2 != 16))
        return 0;
    for (s = 0; s < 2; s++)
    {
        const int f = (rp->il_kv >> (4 * s)) & 15, b = (rp->il_bkv >> (4 * s)) & 15;
        if ((f != 0 && f != 3) || (b != 0 && b != 3))
            return 0;
    }
    return 1;
}
/*! The recipe of a 1D child plan: est_plan_1d at N, in natural order, on one thread,
 *  in the placement given. */
static inline int est__child_1d(const est_machine_t *m, int N, int placement, est_recipe_t *rc, const char *what,
                                char *why, size_t whylen)
{
    est_request_t rq;
    char w2[400];
    memset(&rq, 0, sizeof rq);
    rq.N = N;
    rq.transform = VFFT_C2C;
    rq.order = VFFT_ORDER_NATURAL;
    rq.placement = placement;
    rq.nthreads = 1;
    if (est_plan_1d(m, &rq, rc, w2, sizeof w2))
        return est_refuse(why, whylen, "%s at N = %d: %s", what, N, w2);
    /* The Rader stage of a child keeps the inner chain and the window of the engine: the rule
     * of the window (est_rader_window) is for 1D requests. */
    rc->il_rd_n = 0;
    rc->il_rdw = 0;
    return 0;
}
//! Checks the machine: the lane count of this build, and cache sizes that were read.
static inline int est__machine_ok(const est_machine_t *m, char *why, size_t whylen)
{
    if (!m)
        return est_refuse(why, whylen, "no machine");
    if (m->lanes != VFFT_IL_VW)
        return est_refuse(why, whylen, "a machine of %d lanes: the formulas follow this build's %d", m->lanes, VFFT_IL_VW);
    if (m->l1d < 1024 || m->l2 < 1024)
        return est_refuse(why, whylen, "an L1d of %ld bytes and an L2 of %ld", m->l1d, m->l2);
    return 0;
}

/*! How the rows of a plane run when the walk is not turned; N2, the column and the row plan
 *  of p are set. Returns 0 (the row plan for each row), 2 (the row kernel) or 3 (the two
 *  passes). With the rule ODDCT, the rows of 25 and 27 take the row kernel, as the rows of
 *  21 do: their kernels are the factored ones, and the row plan for each
 *  row is slower there. */
static inline int est__ro_2d_r(const est_plan2d_t *p, unsigned rules)
{
    //! rowk: N2 has the row kernel in both directions.
    const int N2 = p->N2, rowk = vfft_il_row_fn(N2, 0) && vfft_il_row_fn(N2, 1);
    if (p->col.blu > 0)
        return 0;
    //! As in the planner (il/planning/policy_il.h): the row kernel is the row engine, with no race.
    if (vfft_policy_il2d_row_fixed(N2, rowk, vfft_il_row_split(N2)))
        return 2;
    /* A row of 25 or 27, or a row above 32 (up to 64) that is not a power of two: the row plan
     * for each row. The row kernel runs each row as one kernel of N2, and those kernels spill
     * (est__spills_single). The races of the planner choose the row plan at such rows, and
     * the row kernel at rows of 21 and of 31. */
    if (N2 <= EST_ND_ROWB2_MAX && !est_is_pow2(N2) && (N2 > 32 || (est__spills_single(N2) && !(rules & EST_ND_R_ODDCT))))
        return 0;
    if (N2 <= EST_ND_ROWB2_MAX)
        return est__rowb2_form(&p->rp) ? 3 : rowk ? 2 : 0;
    return 0;
}
/*! Sets how the rows of the plan p run (ro), with the row plan that this needs (rp); all other
 *  fields that est__ro_2d_r reads are set, and rp is the plan of N2 as a transform of its own.
 *
 *  The two passes are those of a pair, and a power of two is a pair only in this role: as a
 *  transform of its own it is ZCP. So where the two passes are chosen, the row plan becomes the
 *  pair of N2.
 *
 *  The rule ROWS. Above the L1 cache, the row plan for each row writes its first pass into cold
 *  lines; the two passes write it into a chunk that stays in the L1 cache, two independent rows in
 *  a call. */
static inline void est__rows_2d(const est_machine_t *m, est_plan2d_t *p, unsigned rules)
{
    const int N2 = p->N2;
    est_recipe_t pair;
    int other = 0; //!< 1: the pair is another plan than rp
    if (p->rp.k1_il_route == VFFT_K1_IL_ZCP && N2 >= 16 && N2 <= 512 && est__pair_pow2(N2, &pair, NULL, 0) == 0)
        other = est__rowb2_form(&pair);
    if (other)
    {
        const est_recipe_t alone = p->rp;
        p->rp = pair;
        pair = alone;
    }
    p->ro = p->turn ? 0 : est__ro_2d_r(p, rules);
    if ((rules & EST_ND_2D_R_ROWS) && p->csk && N2 > EST_ND_ROWB2_MAX && est__rowb2_form(&p->rp) &&
        16LL * p->N1 * (3LL * N2 + 8) > (long long)m->l1d)
        p->ro = 3;
    if (other && p->ro != 3)
        p->rp = pair; //! not the two passes: the plan of N2 as it was
}

/*! Tells whether the plane of p takes the skewed pass; its column and has_csk are set. Without
 *  the rules: up to 16 rows, and at the odd columns up to 31 on rows of 128 or more
 *  (EST_ND_CSK_*). The rules, with P = 16 N1 N2 bytes for the plane and
 *  T = 16 N1 (N2 + 8) for the scratch:
 *  @verbatim
 *    CSK32  at 32 rows, where the legs of the chain of one stage, at the pitch of the rows,
 *           fill a set of the L1 cache (est__col_sets), while the loads of the skewed pass
 *           itself, 32 legs at max(64, lowbit(16 N2)) bytes, fit the L2. Where the chain
 *           fills no set, the chain stays
 *    CSK21  at 21, 25 and 27 on planes of at most EST_ND_CSK_TINY bytes; and at 21 where
 *           two planes exceed the L1 cache. The kernel of 21 in one piece spills little;
 *           those of 25 and 27 spill much, and are split otherwise. With the rule ODDCT,
 *           25 and 27 are treated as 21: their one kernel is the factored one
 *    CSK    at every other column with a one-kernel transform (22, 26 and 37 to 47 too;
 *           not 32 and 64): one walk fewer than a split chain, with its stores at the
 *           pitch N2 + 8, away from the sets of its loads. Except where the two planes of
 *           the chain fit a cache that the three of the skewed pass overflow: the L1
 *           cache (2P <= L1d < 2P + T); and, below 16 rows, the L2 (2P <= L2 < 2P + T)
 *           for a chain of one stage that fills no set. And the primes 17 to 31 on rows
 *           below 128 keep the choice
 *  without the rules @endverbatim */
static inline int est__csk_2d(const est_machine_t *m, const est_plan2d_t *p, unsigned rules)
{
    const int N1 = p->N1, N2 = p->N2;
    const long long P = 16LL * N1 * N2, T = 16LL * N1 * (N2 + 8), L1 = m->l1d, L2 = m->l2;
    if (!p->has_csk)
        return 0;
    if (N1 == 32 && (rules & EST_ND_2D_R_CSK32))
    {
        const int one[1] = { 32 };
        const long long S = 16LL * N2, low = S & -S;
        return est__col_sets(m, 32, one, 1, N2) > 0 && 32LL * (low > 64 ? low : 64) <= L2;
    }
    if ((N1 == 21 || N1 == 25 || N1 == 27) && (rules & EST_ND_2D_R_CSK21))
        return P <= EST_ND_CSK_TINY || ((N1 == 21 || (rules & EST_ND_R_ODDCT)) && 2 * P > L1);
    if ((rules & EST_ND_2D_R_CSK) && N1 != 21 && N1 != 25 && N1 != 27 && N1 != 32 && N1 != 64)
    {
        if (2 * P <= L1 && L1 < 2 * P + T)
            return 0;
        if (N1 < 16 && 2 * P <= L2 && L2 < 2 * P + T && p->col.nst == 1 && !est__col_sets(m, N1, p->col.R, 1, N2))
            return 0;
        if ((N1 == 17 || N1 == 19 || N1 == 23 || N1 == 29 || N1 == 31) && N2 < EST_ND_CSK_ODD_N2)
            return 0;
        return 1;
    }
    return N1 <= EST_ND_CSK_MAX ||
           ((N1 & 1) && N1 <= EST_ND_CSK_ODD_MAX && N2 >= EST_ND_CSK_ODD_N2 && !est__spills_single(N1));
}

/*! The rule LEAF: columns of this many rows or more stage the last stage of natural order.
 *
 *  On one thread, that stage is staged (1) or stored at its stride (0). Its kernel writes
 *  R_last rows at once, which are (N1 / R_last) rows of N2 apart (_il2d_nat_leaf_blocks in
 *  il/rank2/il2d_tier.h). Staged, it writes them into a block of R_last x N2, and copies
 *  each row out as one stream: one more pass, of copies. At its stride, the rows go
 *  straight to their places; they fall into one set of the L1 cache as the legs of a
 *  column chain do (est__col_crowds: R_last min(lowbit(gap), way) / way rows for a set).
 *  Where a vector store is half a line (AVX2), the line waits in the L1 cache for the half
 *  of the next column, so more rows in a set than the cache has ways fetch lines twice,
 *  and the stage is staged. Where one store fills the line (AVX-512,
 *  EST_ND_VEC_FILLS_LINE), no line waits. Long columns are staged with both instruction
 *  sets: that is faster, for a cause that is not known. */
#define EST_ND_LEAF_STAGE_N1 1024
//! Tells whether the last stage of natural order of the plan is staged (the rule LEAF).
static inline int est__leaf_staged(const est_machine_t *m, const est_plan2d_t *p)
{
    const int Rl = p->col.R[p->col.nst - 1];
    const long long way = est__l1_way(m), gap = 16LL * (p->N1 / Rl) * p->N2, low = gap & -gap;
    if (p->N1 >= EST_ND_LEAF_STAGE_N1)
        return 1;
    if (EST_ND_VEC_FILLS_LINE)
        return 0;
    return (long long)Rl * (low < way ? low : way) > est__l1_ways(m) * way;
}
/*! The natural column pass of N1 over rows of N2 of a 2D complex plan (est_col_plan_r), with
 *  one stage over rows of the 1D prime engine where the list has it. rules as
 *  est__col_chain_r takes them. Returns 0, or -1 with the reason. */
static inline int est__col_2d(const est_machine_t *m, int N1, int N2, unsigned rules, est_col_t *c, char *why,
                              size_t whylen)
{
    if (est_col_plan_r(m, N1, N2, 1, rules, c, why, whylen))
        return -1;
    if (vfft_policy_prime_cell(N2)) //! rows of the 1D prime engine
        est__col_single_under_prime_rows(c);
    return 0;
}
//! Tells whether a 2D plan runs threaded at T. Defined below, with the serial bound.
static inline int est__threads_2d(const est_machine_t *m, int N1, int N2, int T);
/*! The 2D complex plan of N1 x N2, in natural order, for one thread, with the rules given
 *  (EST_ND_2D_R_*; 0: none of them), for a create at T threads: the child plans are those
 *  that the create builds at T (the plan of N1 of the turned walk only where the policy
 *  offers that walk at T, vfft_policy_il2d_turn_races). The row of the plan has the key of a
 *  2D complex plan at T, so on one thread its chain is within the door's bound
 *  (EST_ND_R_KEY1). Returns 0 with *out filled, or -1 with the reason. Pure. */
static inline int est_plan_2d_rt(const est_machine_t *m, int N1, int N2, unsigned rules, int T, est_plan2d_t *out,
                                 char *why, size_t whylen)
{
    const char *rowno;
    int mono, n1ccs;
    char dummy[1];
    if (!why || !whylen) { why = dummy; whylen = sizeof dummy; }
    why[0] = 0;
    if (!out)
        return est_refuse(why, whylen, "no plan");
    memset(out, 0, sizeof *out);
    out->nls = -1;
    if (est__machine_ok(m, why, whylen))
        return -1;
    if (N1 < 1 || N2 < 2)
        return est_refuse(why, whylen, "%dx%d: estimate plans a first axis of at least 1 point and rows of at least 2",
                          N1, N2);
    if ((rowno = vfft_policy_c2c_row_refused(N2, 0)) != NULL)
        return est_refuse(why, whylen, "%dx%d: its rows at the last axis N = %d have no 1D engine: %s", N1, N2, N2, rowno);
    out->N1 = N1;
    out->N2 = N2;
    if (est__col_2d(m, N1, N2, rules | (T <= 1 ? EST_ND_R_KEY1 : 0u), &out->col, why, whylen))
        return -1;
    /* A prime column that is one Rader stage: the turned prime pass by est__prime_turned. A plane
     * that runs on one thread keeps the turned walk over the few columns that it takes: it has
     * the same 1D plans of N1, and turns the plane once for the columns and the rows. */
    {
        const int threads = est__threads_2d(m, N1, N2, T);
        if (threads || N2 > EST_ND_TURN_N2)
            (void)est__col_turned(m, &out->col, N2, threads ? T : 1);
    }
    mono = vfft_k1_mono_ilc_fn(N1, 0) && vfft_k1_mono_ilc_fn(N1, 1);
    n1ccs = vfft_il_rowt_fn(N2, 0) && vfft_il_rowt_fn(N2, 1); //! the kernel of the turned walk
    out->has_turn = out->col.blu <= 0 && n1ccs && vfft_policy_il2d_turn_races(N1, N2, T);
    out->has_csk = out->col.blu <= 0 && mono;
    if (est__child_1d(m, N2, VFFT_PLACEMENT_IN, &out->rp, "the row plan", why, whylen))
        return -1;
    if (out->has_turn && est__child_1d(m, N1, VFFT_PLACEMENT_IN, &out->turnp, "the turn plan", why, whylen))
        return -1;
    if (out->has_csk && est__child_1d(m, N2, VFFT_PLACEMENT_OUT, &out->cskp, "the skewed pass's row plan", why, whylen))
        return -1;
    if (out->col.tpc == 1 && est__child_1d(m, N1, VFFT_PLACEMENT_IN, &out->tpcp, "the turned prime pass", why, whylen))
        return -1;
    /* How the rows run. A plan with a Bluestein column has no race of the rows, and takes the
     * row plan for each row. */
    out->csk = est__csk_2d(m, out, rules);
    if (rules & EST_ND_2D_R_TURN)
        /* TURN. Where the column has a one-kernel transform, the skewed pass walks the plane
         * twice, and the turned walk three times. Where it has none, the chain walks it three
         * times or more as well, so the contiguous 1D plans of N1 of the turned walk are
         * faster on short rows at any N1. */
        out->turn = out->has_turn && !out->csk && !out->has_csk && N2 <= EST_ND_TURN_N2_R;
    else
        out->turn = out->has_turn && !out->csk && N1 >= EST_ND_TURN_N1 && N2 <= EST_ND_TURN_N2;
    est__rows_2d(m, out, rules);
    out->rbk = EST_ND_RBK;
    out->sw = 0;
    out->col.wl = est_wl_2d_r(m, &out->col, N2, out->csk, out->turn, EST_ND_2D_PLANE_DIV, rules);
    if ((rules & EST_ND_2D_R_LEAF) && out->col.nat && out->col.blu <= 0 && out->col.nst > 1 && !out->csk && !out->turn)
        out->nls = est__leaf_staged(m, out); //! LEAF: only the walks that run that last stage
    return 0;
}
//! The same for a create on one thread.
static inline int est_plan_2d_r(const est_machine_t *m, int N1, int N2, unsigned rules, est_plan2d_t *out, char *why,
                                size_t whylen)
{
    return est_plan_2d_rt(m, N1, N2, rules, 1, out, why, whylen);
}
/*! The strip width at T (EST_ND_MT_*): one of the widths of the create (_il2d_sw_ladder: w at
 *  most the column block of a worker, N2 / T; the last strip narrower where w does not
 *  divide it; and the strip, 16 N1 w bytes, within the L2). While a strip of 8 columns fits
 *  L1d / EST_ND_MT_SW_L1_DIV, and the input and the output of the transform fit the L2: the
 *  widest within that fraction of the L1 cache. Else the widest whose input and output,
 *  32 N1 w bytes, fit the L2; the narrowest when none does. Returns 0 (the whole range of
 *  each worker) when the create has no width. N2 is the count of the lanes of the pass:
 *  the rows of a 2D plan, or the lanes of a lane-major batch, which may exceed the
 *  range of an int. */
static inline int est__msw_2d(const est_machine_t *m, int N1, long long N2, int T)
{
    int lad[6], n, i, w = 0;
    const int l1 = 16LL * N1 * EST_ND_MT_SW_MIN <= m->l1d / EST_ND_MT_SW_L1_DIV && 32LL * N1 * N2 <= m->l2;
    if ((n = _il2d_sw_ladder(N1, (size_t)N2, T, lad, 6)) < 1)
        return 0;
    for (i = 0; i < n; i++)
        if (l1 ? 16LL * N1 * lad[i] <= m->l1d / EST_ND_MT_SW_L1_DIV : 32LL * N1 * lad[i] <= m->l2)
            w = lad[i];
    return w ? w : lad[0];
}
/*! The chain of the tile at T. Returns 1 when the create has a tile for the chain of p (a
 *  natural chain of two stages or more, with no Bluestein; il/rank2/il2d_tier.h) and the
 *  chain has no Rader stage (the strips run that faster); 0 leaves p as it was. The first
 *  radix: where the chain starts with less than T, the smallest first radix of the list
 *  that is at least T. Where that radix is not a multiple of T: the first radix of at most
 *  EST_ND_MT_TILE_R0_MAX that shares best among the workers, by R0 / (T ceil(R0 / T)), the
 *  larger on a tie (the tile runs min(R0, T) workers on R0 sub-problems). The rest of the
 *  chain is that of est__pick for one thread. */
static inline int est__tile_chain_2d(const est_machine_t *m, int T, est_plan2d_t *p)
{
    est_pool_t P;
    int R[8], k, r0 = 0, i;
    double bb = -1;
    if (!p->col.nat || p->col.blu > 0 || p->col.nst < 2 || p->col.rd_n)
        return 0;
    est__pool(p->N1, &P);
    if (p->col.R[0] < T)
        for (i = 0; i < P.n; i++)
            if (P.c[i][0] >= T && P.len[i] >= 2 && (!r0 || P.c[i][0] < r0))
                r0 = P.c[i][0];
    if (!r0)
        r0 = p->col.R[0];
    if (r0 % T)
        for (i = 0; i < P.n; i++)
        {
            const int c = P.c[i][0];
            const double b = (double)c / (T * ((c + T - 1) / T));
            if (P.len[i] >= 2 && c <= EST_ND_MT_TILE_R0_MAX && (b > bb + 1e-9 || (b > bb - 1e-9 && c > r0)))
            {
                bb = b;
                r0 = c;
            }
        }
    if ((k = est__pick(&P, &r0, 1, p->N1 / r0, m, p->N2, 1, /*wide=*/0, /*single=*/0, R)) > 0)
    {
        memcpy(p->col.R, R, sizeof(int) * (size_t)k);
        p->col.nst = k;
        est__col_forms(p->col.R, p->col.nst, p->col.forms, sizeof p->col.forms);
    }
    return 1;
}
//! Tells whether n has the prime factors 2, 3, 5 and 7 only.
static inline int est__smooth7(long long n)
{
    static const int p[] = {2, 3, 5, 7};
    if (n < 1) return 0;
    for (int i = 0; i < 4; i++)
        while (n % p[i] == 0) n /= p[i];
    return n == 1;
}
/*! The divisor of the L1 data cache up to which a plane of N1 x N2 runs serial at T > 1: see
 *  the serial bound of a 2D plan, above. */
static inline int est__serial_2d_div(int N1, int N2, int T)
{
    if (vfft_policy_prime_cell(N2))
        return EST_ND_MT_SERIAL_2D_PRIME_L1_DIV;
    if (T < EST_ND_MT_SERIAL_2D_FEW_T || (est_is_pow2(N1) && est_is_pow2(N2))
        || (T < EST_ND_MT_SERIAL_2D_CHEAP_T && est__smooth7(N1) && est__smooth7(N2)))
        return 1;
    return EST_ND_MT_SERIAL_2D_L1_DIV;
}
//! Tells whether a 2D plan runs threaded at T: past the serial bound, described above.
static inline int est__threads_2d(const est_machine_t *m, int N1, int N2, int T)
{
    const long long bytes = 16LL * N1 * N2;
    long long w = T;
    if (N1 < w)
        w = N1;
    if (N2 < w)
        w = N2;
    if (T < 2 || bytes <= m->l1d / est__serial_2d_div(N1, N2, T))
        return 0;
    //! Two workers, sides of factors up to 7: the half that leaves the caller has to exceed the L1d.
    return w > 2 || !(est__smooth7(N1) && est__smooth7(N2)) || bytes > 2LL * m->l1d;
}
/*! The count of lanes from which a column through the turned prime pass threads at T > 1. The
 *  threaded form of the create runs the 1D plans on min(T, lanes) workers, and its turns by
 *  rows on all of them (_il2d_tpc_cols_mt in il/rank2/il2d_tier.h), so two lanes, the
 *  fewest that it takes, are enough: from two lanes on, the threaded pass is much faster
 *  than the serial one. The serial bound of the plane (EST_ND_MT_SERIAL_L1_DIV, in the
 *  callers) still keeps the small planes on one thread. */
#define EST_ND_TPC_MT_LANES 2
/*! Threads the plan p of one thread (est_plan_2d_rt) at T (EST_ND_MT_*): serial or threaded and,
 *  where it threads: the turned walk on few columns; the plain column, on N1 as one stage where
 *  the create has it, where the create would run the skewed pass serial; the tile on a tall
 *  plane; or strips, with the chain of a walk
 *  without bands. A column through the turned prime pass threads in its own form (its
 *  turns by rows, and its plans by lanes through its copies), and then the rows by slabs
 *  (_il2d_c2c_mt in il/rank2/il2d_tier.h), from EST_ND_TPC_MT_LANES columns. T < 2 leaves
 *  p as the plan of one thread. */
static inline void est_mt_2d(const est_machine_t *m, int T, est_plan2d_t *p)
{
    //! nat: the plan has a last stage of natural order, once its chain has two stages.
    const int nat = p->col.nat && p->col.blu <= 0;
    p->T = T > 1 ? T : 1;
    p->cmt = p->mtarm = p->msw = 0;
    if (T < 2)
        return; //! one thread: nls stays that of the rule LEAF
    p->nls = -1;
    //! The turned prime pass has one threaded form: no turned walk, skewed pass, tile or strips.
    if (p->col.tpc == 1)
    {
        if (est__threads_2d(m, p->N1, p->N2, T) && p->N2 >= EST_ND_TPC_MT_LANES)
            p->cmt = 1;
        return;
    }
    if (est__threads_2d(m, p->N1, p->N2, T) && p->N1 != 2)
    {
        const int tall = p->N1 >= (long long)EST_ND_MT_TILE_N1_PER_N2 * p->N2;
        int tile = 0;
        p->cmt = 1;
        if (p->N2 <= EST_ND_MT_TURN_PER_T * T && p->has_turn && !p->turn)
        {
            p->turn = 1;
            p->csk = 0;
            p->ro = 0;
            p->col.wl = est_wl_2d(m, &p->col, p->N2, p->csk, p->turn, EST_ND_2D_PLANE_DIV);
        }
        //! The create runs this turned walk serial: the tile, or strips with a Rader stage.
        if (p->turn && p->N1 % EST_ND_MT_TURN_N1_DIV && tall)
        {
            const est_col_t keep = p->col;
            (void)est__col_unbanded(m, &p->col);
            if ((tile = est__tile_chain_2d(m, T, p)) != 0 || p->col.rd_n)
            {
                p->turn = 0;
                est__rows_2d(m, p, 0u);
            }
            else
                p->col = keep;
        }
        /* The create runs this skewed pass serial, so the threaded column runs plain (mtarm 0),
         * with N1 as one stage where the create's chains have it: one stage, which is not
         * natural, threads by bands or by ranges of lanes; a natural chain of two stages or
         * more, by its stages and the blocks of its last one. The list is the create's own
         * (est__pool_create), which its threaded chain race walks: it holds the radices whose
         * direct kernel spills, such as 21, which est__pool leaves out. */
        if (p->csk && p->N2 % EST_ND_MT_CSK_COLS)
        {
            est_pool_t P;
            int R1[1] = { p->N1 };
            p->csk = 0;
            est__pool_create(p->N1, &P);
            if (p->col.blu <= 0 && !p->col.rd_n && est__in_pool(&P, R1, 1))
            {
                p->col.R[0] = p->N1;
                p->col.nst = 1;
                est__col_forms(p->col.R, p->col.nst, p->col.forms, sizeof p->col.forms);
            }
            p->col.wl = est_wl_2d(m, &p->col, p->N2, p->csk, p->turn, EST_ND_2D_PLANE_DIV);
        }
        else if (!p->csk && !p->turn)
        {
            if (!tile)
            {
                (void)est__col_unbanded(m, &p->col);
                tile = tall && est__tile_chain_2d(m, T, p);
            }
            p->col.wl = 0;
            p->mtarm = tile ? 2 : 1;
            p->msw = tile ? 0 : est__msw_2d(m, p->N1, p->N2, T);
        }
    }
    if (p->cmt)
        est__rd_window(m, &p->col, T);
    //! With strips the last stage is stored at its stride; else staged, the default of the create.
    if (nat && p->col.nst > 1)
        p->nls = (p->cmt && p->mtarm == 1) ? 0 : 1;
}
/*! For a plan p that est_mt_2d has threaded at T. Where it stays serial at T > 1, the plan of
 *  the request of one thread is taken in its place (with the rules of this build), and
 *  threaded at T by est_mt_2d, which leaves it serial too. p is kept where that plan is
 *  refused, or would thread. */
static inline void est_mt_2d_serial_1t(const est_machine_t *m, int T, est_plan2d_t *p)
{
    est_plan2d_t r;
    if (T < 2 || p->cmt || est_plan_2d_rt(m, p->N1, p->N2, EST_ND_2D_RULES, T, &r, NULL, 0))
        return;
    est_mt_2d(m, T, &r);
    if (!r.cmt)
        *p = r;
}
/* The walk with the rows first (il2d_rfw in vfft_internal.h; _il2d_rfw_exec in
 * il/rank2/il2d_tier.h), on the plan of one transform on one thread. The rows run from the
 * source into the destination; then the natural column chain runs in place on the
 * destination, a strip of w columns at a time, through a dense scratch.
 *
 * Why. The walk that it replaces moves the plane through three planes out of place (the
 * source, the scratch and the destination), and through two in place. Once those exceed the
 * L1 cache, strips that fit it keep the column chain inside it. A strip is its columns in
 * the plane and in the scratch: 2 N1 w 16 bytes. The walk runs at the widest of 32, 16 and
 * 8 columns whose strip takes at most 1/2, 3/4 and 2/3 of the L1 cache, and is narrower
 * than the row. Where none does, the plan keeps its walk. The three fractions are where
 * the fastest width changes.
 *
 * In place, the widths and the fractions are the same; the test against the L1 cache
 * counts the two planes that the walk in place moves, and not three.
 *
 * The rows of a strip in one set of the L1 cache. A strip takes its columns out of the
 * plane, and puts them back, row by row, 16 N2 bytes apart. Those rows fall
 * N1 min(lowbit(16 N2), way) / way to a set, once in the plane and once in the lines that
 * the row pass left. Above the count of the ways the walk evicts its own lines, and is
 * slower than the walk of the plan, so the plan keeps its walk there. That is the case on
 * rows with a large power of two in their length.
 *
 * It applies to composite and odd columns only (the planner races this walk nowhere else),
 * with a natural chain of two stages or more, and not beside the turned walk or the skewed
 * pass. It does not apply to a batch, or to a threaded plan. For the plane plan of a
 * volume: est_rfw_3d. Out of place, the walk moves the rows through the out-of-place plan
 * of N2: that of the skewed pass where the create builds one (has_csk), or else its own,
 * under the same csk_ (rfw_row). A row plan that the 1D estimate refuses leaves
 * the plan its walk. */
#define EST_ND_RFW_W32_NUM 1 //!< a strip of 32 columns: at most 1/2 of the L1d
#define EST_ND_RFW_W32_DEN 2
#define EST_ND_RFW_W16_NUM 3 //!< of 16 columns: at most 3/4
#define EST_ND_RFW_W16_DEN 4
#define EST_ND_RFW_W8_NUM 2 //!< of 8 columns: at most 2/3
#define EST_ND_RFW_W8_DEN 3
//! The strip width of the walk with the rows first for the plan p; 0 keeps the walk of the plan.
static inline int est__rfw_2d(const est_machine_t *m, const est_plan2d_t *p, int oop)
{
    static const int W[3][3] = { { 32, EST_ND_RFW_W32_NUM, EST_ND_RFW_W32_DEN },
                                 { 16, EST_ND_RFW_W16_NUM, EST_ND_RFW_W16_DEN },
                                 { 8, EST_ND_RFW_W8_NUM, EST_ND_RFW_W8_DEN } };
    const long long l1 = m->l1d, N1 = p->N1, N2 = p->N2;
    int i;
    if (p->T > 1 || !p->col.nat || p->col.blu > 0 || p->col.nst < 2 || p->col.rd_n || p->col.tpc == 1 || p->turn ||
        p->csk || !vfft_policy_il2d_colclass(p->N1))
        return 0;
    //! The walk that it replaces fits the L1 cache: three planes out of place, two in place.
    if ((oop ? 3LL : 2LL) * 16 * N1 * N2 <= l1)
        return 0;
    //! The rows of a strip in one set of the L1 cache: see the note above.
    {
        const long long way = est__l1_way(m), pitch = 16 * N2, low = pitch & -pitch;
        if (2 * N1 * (low < way ? low : way) > est__l1_ways(m) * way)
            return 0;
    }
    for (i = 0; i < 3; i++)
        if (W[i][0] < N2 && 2LL * N1 * W[i][0] * 16 * W[i][2] <= l1 * W[i][1])
            return W[i][0];
    return 0;
}
/*! Puts the walk with the rows first onto the plan p of one transform on one thread, out of
 *  place (oop) or in place: the width (rfw) and, out of place on a column without the row
 *  plan of the skewed pass, the row plan of the walk itself (rfw_row, cskp). The other
 *  fields of p stay: the create builds the plan that they name, and runs this walk on it. */
static inline void est_rfw_2d(const est_machine_t *m, int oop, est_plan2d_t *p)
{
    p->rfw = 0;
    p->rfw_row = 0;
    if (!EST_ND_2D_RULE_RFW || !(p->rfw = est__rfw_2d(m, p, oop)))
        return;
    if (oop && !p->has_csk)
    {
        if (est__child_1d(m, p->N2, VFFT_PLACEMENT_OUT, &p->cskp, "the rows-first walk's row plan", NULL, 0))
            p->rfw = 0; //! no plan to move the rows with
        else
            p->rfw_row = 1;
    }
}
/*! Puts the walk with the rows first onto the plane plan of the plan p of one volume on one
 *  thread, where the structure is a 2D child plan for each plane (s = 1; the flat structure
 *  has no plane plan). It is the rule of est_rfw_2d on the plane N2 x N3 as a plan out of
 *  place: the create makes the plane plan out of place whatever the placement of the volume
 *  is (_ilnd_build_child in il/rank3/fftnd_il.h), and runs it on a plane where it lies, or
 *  from one plane into another. The walk gains on the whole volume as it does on a 2D plan.
 *  It does not apply to a batch of volumes, to a threaded plan, or to the planes of a plan
 *  of rank 4 to 7. */
static inline void est_rfw_3d(const est_machine_t *m, est_plan3d_t *p)
{
    if (p->s == 1 && p->T <= 1)
        est_rfw_2d(m, /*oop=*/1, &p->plane);
}
/*! Tells whether a plan of rank 3 takes the flat structure (s = 2). It does on a plane of at
 *  most EST_ND_FLAT_HI_PCT percent of the L2 (EST_ND_FLAT_HI_L3_PCT when the volume exceeds
 *  the L3) whose column pass is a plain chain (no Bluestein, no Rader stage), and that is
 *  of one of two kinds. Even: N2 and N3 even, not both powers of two, and at least
 *  EST_ND_FLAT_LO_PCT percent of the L2. Or with an odd side: a plane plan without the
 *  skewed column pass, and rows that are not one odd one-kernel transform. Otherwise the
 *  plan takes a 2D child plan for each plane (s = 1). */
static inline int est__flat_plane(const est_machine_t *m, int N1, int N2, int N3, const est_plan2d_t *pl)
{
    const est_col_t *c = &pl->col;
    const long long b = 16LL * N2 * N3;
    const int hi = b * N1 > (long long)m->l3 ? EST_ND_FLAT_HI_L3_PCT : EST_ND_FLAT_HI_PCT;
    if (c->blu > 0 || c->rd_n || 100 * b > hi * (long long)m->l2)
        return 0;
    /* A plane with an odd side: any size, unless the plane plan runs a skewed column pass (the
     * flat structure has none), or its rows are one odd one-kernel transform. */
    if ((N2 & 1) || (N3 & 1))
        return !pl->csk && !((N3 & 1) && est_in(est_n1_list, EST_NELEM(est_n1_list), N3) && !est_radix_spills(N3));
    return !(est_is_pow2(N2) && est_is_pow2(N3)) && 100 * b >= EST_ND_FLAT_LO_PCT * (long long)m->l2;
}
/*! The complex plan of rank 3 of N1 x N2 x N3, in natural order, on one thread: the structure
 *  (est__flat_plane: a 2D child plan for each plane, s = 1, or the flat structure, s = 2,
 *  with the column chain and the row plan of the 2D plan); the first axis as the scrambled
 *  pass over the planes; and the form of natural order (the strips, or the walk by cycles;
 *  the first axis has a band only with the walk by cycles). Pure. rules: EST_ND_R_ODDCT or
 *  0. The request of one volume on one thread passes the bit, for the rule ODDCT on its
 *  first axis and on the column pass of its plane child; every other caller
 *  plans without it (est_plan_3d). */
static inline int est_plan_3d_r(const est_machine_t *m, int N1, int N2, int N3, unsigned rules, est_plan3d_t *out,
                                char *why, size_t whylen)
{
    const unsigned oddct = rules & EST_ND_R_ODDCT;
    const char *rowno;
    char dummy[1];
    if (!why || !whylen) { why = dummy; whylen = sizeof dummy; }
    why[0] = 0;
    if (!out)
        return est_refuse(why, whylen, "no plan");
    memset(out, 0, sizeof *out);
    if (est__machine_ok(m, why, whylen))
        return -1;
    if (N1 < 2 || N2 < 2 || N3 < 2)
        return est_refuse(why, whylen, "%dx%dx%d: estimate plans every axis of at least 2 points", N1, N2, N3);
    if ((rowno = vfft_policy_c2c_row_refused(N3, 0)) != NULL)
        return est_refuse(why, whylen, "%dx%dx%d: its rows at the last axis N = %d have no 1D engine: %s", N1, N2, N3,
                          N3, rowno);
    out->N1 = N1;
    out->N2 = N2;
    out->N3 = N3;
    /* The plane child: no rule of the 2D plan of one thread, except WIDE (est__wide_fit). The
     * create builds it with a key of one thread at every T of the volume (il/rank3/fftnd_il.h),
     * so its chain is within the door's bound (EST_ND_R_KEY1, from est_plan_2d_r). */
    if (est_plan_2d_r(m, N2, N3, EST_ND_R_WIDE_ON | oddct, &out->plane, why, whylen))
        return -1;
    out->plane.col.wl = est_wl_2d(m, &out->plane.col, N3, out->plane.csk, out->plane.turn, EST_ND_3D_PLANE_DIV);
    //! The first axis, over the whole volume: with WIDE too.
    if (est_col_plan_r(m, N1, (long long)N2 * N3, 0, EST_ND_R_WIDE_ON | oddct, &out->col, why, whylen))
        return -1;
    (void)est__col_turned(m, &out->col, (long long)N2 * N3, 1);
    if (out->col.tpc == 1 && est__child_1d(m, N1, VFFT_PLACEMENT_IN, &out->tpcp, "the turned prime pass", why, whylen))
        return -1;
    out->s = est__flat_plane(m, N1, N2, N3, &out->plane) ? 2 : 1;
    if (out->s == 2)
    {
        /* The flat structure runs axis 1 itself, under the key of axis 1 of the plan of rank 3,
         * which the door's bound on the chains of a 2D complex plan does not reach
         * (_il2d_chain_cap): the column pass of the plane plan, planned without that bound. */
        if (est__col_2d(m, N2, N3, EST_ND_R_WIDE_ON | oddct, &out->col1, why, whylen))
            return -1;
        out->col1.wl = 0;
    }
    out->nf = est_nf_3d(m, &out->col, N2, N3, &out->nsw);
    //! The strips run the first axis without bands (il/rank3/fftnd_il.h).
    out->col.wl = out->nf == 2 ? 0 : est_wl_3d(&out->col);
    return 0;
}
//! The same without the rule ODDCT.
static inline int est_plan_3d(const est_machine_t *m, int N1, int N2, int N3, est_plan3d_t *out, char *why,
                              size_t whylen)
{
    return est_plan_3d_r(m, N1, N2, N3, 0u, out, why, whylen);
}
//! Defined below.
static inline void est__mt_rankn(const est_machine_t *m, int T, int N1, long long cols, int pow2, int nf, est_col_t *col,
                                 int *cmt, int *cmtf, int *mtnsw);
/*! Tells whether a plan of rank 3 to 7 runs threaded at T. N1 is the first extent; block, the
 *  product of the others; w = min(N1, block, T), the workers that can take part.
 *
 *  Serial while its bytes times w fit EST_ND_MT3_SERIAL_KB x T: the bound grows where fewer
 *  than T workers take part.
 *
 *  Serial too while (w - 1) / w of its bytes fit the L1 cache. That is the part a team takes
 *  off the calling thread, and the team pays only where the time of that part exceeds its
 *  wake and its join: a few microseconds, whatever the volume. A complex plan takes about
 *  that long for the bytes of the L1 cache, and so does a real volume whose rows run on the
 *  rows kernel. Without this bound two workers split a volume of 33 KiB, and are slower
 *  than one.
 *
 *  A real volume whose rows have no kernel (slowrows) takes from 1.1 to 4.7 times longer for
 *  each byte, by the length of its rows, and no bound in bytes holds across those lengths.
 *  It threads by the first bound alone, which is right for more of them than the second. */
static inline int est__threads_rankn(const est_machine_t *m, long long bytes, int N1, long long block, int T,
                                     int slowrows)
{
    long long w = T;
    if (N1 < w)
        w = N1;
    if (block < w)
        w = block;
    if (T < 2 || bytes * w <= (long long)EST_ND_MT3_SERIAL_KB * 1024 * T)
        return 0;
    return slowrows || bytes * (w - 1) > (long long)m->l1d * w;
}
/*! The turned prime pass on the first axis of a plan of rank 3 to 7 that threads at T, where
 *  est__prime_turned takes it there (est__col_turned). The pass is in natural order by itself, so
 *  it has no strips and no band (_ilnd_sw_pool in il/rank3/fftnd_il.h). tpcp receives its 1D
 *  plan; where that cannot be made, the trial build refuses the recipe. */
static inline void est__axis0_turned(const est_machine_t *m, int T, long long cols, est_col_t *col, est_recipe_t *tpcp,
                                     int *nf, int *nsw, int *cmtf)
{
    char why[400];
    if (!est__threads_rankn(m, 16LL * col->N * cols, col->N, cols, T, 0) || !est__col_turned(m, col, cols, T))
        return;
    (void)est__child_1d(m, col->N, VFFT_PLACEMENT_IN, tpcp, "the turned prime pass", why, sizeof why);
    *nf = *cmtf = 1;
    *nsw = 0;
}
/*! Threads the plan p of one thread (est_plan_3d) at T (EST_ND_MT3_*; see the note at those
 *  constants). T < 2 leaves p as the plan of one thread. */
static inline void est_mt_3d(const est_machine_t *m, int T, est_plan3d_t *p)
{
    p->T = T > 1 ? T : 1;
    p->cmt = 0;
    p->cmts = p->s;
    p->cmtf = p->nf;
    p->mtnsw = 0;
    if (T < 2)
        return;
    est__axis0_turned(m, T, (long long)p->N2 * p->N3, &p->col, &p->tpcp, &p->nf, &p->nsw, &p->cmtf);
    est__mt_rankn(m, T, p->N1, (long long)p->N2 * p->N3,
                  est_is_pow2(p->N1) && est_is_pow2(p->N2) && est_is_pow2(p->N3), p->nf, &p->col, &p->cmt, &p->cmtf,
                  &p->mtnsw);
}
/*! The rule of est_mt_3d on one first axis; est_mt_rn uses it for a plan of rank 4 to 7 too.
 *  N1 is the extent of the axis; cols, the complex values behind one index of it; pow2,
 *  whether every extent is a power of two; nf, the form of natural order of one thread;
 *  col, the pass of the first axis, whose chain may be replaced. *cmt, *cmtf and *mtnsw
 *  receive the choice; the caller has set them to serial. T >= 2.
 *
 *  Serial by est__threads_rankn. Else the partition by planes, with the strips wherever the
 *  create has a strip width for the axis (the widest whose scratch fits
 *  L2 / EST_ND_MT3_NSW_L2_DIV, or else the narrowest), and the walk by cycles where it has
 *  none. The chain is kept, except where every extent is a power of two: with strips on
 *  more columns than workers it is that of est__pick with radix 8 at most; with the walk
 *  by cycles it is the chain that ends in EST_ND_MT3_CYCLE_LAST, with the stages before it
 *  as balanced as they can be, ascending. In both cases the band that belongs to the walk
 *  by cycles of one thread is computed again. */
static inline void est__mt_rankn(const est_machine_t *m, int T, int N1, long long cols, int pow2, int nf, est_col_t *col,
                                 int *cmt, int *cmtf, int *mtnsw)
{
    int sp[8], n, i;
    if (!est__threads_rankn(m, 16LL * N1 * cols, N1, cols, T, 0))
        return;
    *cmt = 2;
    est__rd_window(m, col, T);
    n = est__sw_pool_p(col, cols, sp, 8);
    *cmtf = n > 0 ? 2 : 1;
    for (i = 0; i < n; i++)
        if (16LL * N1 * sp[i] <= (long long)m->l2 / EST_ND_MT3_NSW_L2_DIV && sp[i] > *mtnsw)
            *mtnsw = sp[i];
    if (n > 0 && !*mtnsw)
        *mtnsw = sp[0];
    //! The chain of the strips: est__pick with radix 8 at most, as the strips of a 2D plan take it.
    if (*cmtf == 2 && pow2 && cols > T)
    {
        est_pool_t P;
        int R[8], k;
        est__pool(N1, &P);
        if ((k = est__pick(&P, NULL, 0, N1, m, col->w, 0, /*wide=*/1, /*single=*/0, R)) >= 2)
        {
            memcpy(col->R, R, sizeof(int) * (size_t)k);
            col->nst = k;
            est__col_forms(col->R, col->nst, col->forms, sizeof col->forms);
            col->wl = nf == 2 ? 0 : est_wl_3d(col);
        }
    }
    else if (*cmtf == 1 && pow2 && col->nst >= 2)
    {
        /* The chain of the walk by cycles: the chain of the list that ends in
         * EST_ND_MT3_CYCLE_LAST; of those, the least sum of (log2 R)^2 over the stages before
         * it, then the fewest pairs out of ascending order, then the order of the list. */
        est_pool_t P;
        int best = -1, bi = 0;
        double bs = 0.0;
        est__pool(N1, &P);
        for (i = 0; i < P.n; i++)
        {
            const int k = P.len[i];
            double s;
            int inv;
            if (k < 2 || P.c[i][k - 1] != EST_ND_MT3_CYCLE_LAST)
                continue;
            s = est__sumsq(P.c[i], k - 1);
            inv = est__inversions(P.c[i], k - 1, 1);
            if (best < 0 || s < bs - 1e-9 || (s < bs + 1e-9 && inv < bi))
            {
                best = i;
                bs = s;
                bi = inv;
            }
        }
        if (best >= 0)
        {
            memcpy(col->R, P.c[best], sizeof(int) * (size_t)P.len[best]);
            col->nst = P.len[best];
            est__col_forms(col->R, col->nst, col->forms, sizeof col->forms);
            col->wl = nf == 2 ? 0 : est_wl_3d(col);
        }
    }
}

//! The writer of the rows.

/*! The key of the row of a column pass: rank 2 or 3, natural order, axis 0, complex, one
 *  thread (vw2__ilcol_key; the keys of the creates in il/rank2/fft2d_create_il.h and
 *  il/rank3/fftnd_il.h). The writers set the thread count on the row of a threaded plan. */
static inline void est__colkey(vw2_ilcol_key_t *ck, int rank, int n0, int n1, int n2)
{
    memset(ck, 0, sizeof *ck);
    ck->rank = rank;
    ck->n0 = n0;
    ck->n1 = n1;
    ck->n2 = n2;
    ck->ord = VW2_ORD_NAT;
    ck->nthreads = 1;
}
/*! Writes the tokens of a column pass: chain, wl, tf, ro and blu through the writer of the
 *  chain; then forms or bluforms, rd and rdw, and tpc, as the creates record them
 *  (il/rank2/il2d_tier.h). ro < 0: not written (rank 3). wlw = 0: wl and tf are not written
 *  (the strips of rank 3: the create records the band only where the walk by cycles won,
 *  il/rank3/fftnd_il.h). A chain that the door would not build as written under ck
 *  (_il2d_chain_cap, il/rank2/il2d_tier.h) is not written: the create would race it. Returns
 *  0, or -1 with the reason. */
static inline int est__put_col(vw2_store_t *st, const vw2_ilcol_key_t *ck, const est_col_t *c, int ro, int wlw,
                               char *why, size_t whylen)
{
    char b[64];
    est_sb_t s;
    int cap;
    if (c->blu <= 0 && c->nst > (cap = _il2d_chain_cap(ck, c->N)))
        return est_refuse(why, whylen, "the column chain at %d has %d stages, where the door builds at most %d as "
                          "written under the key of rank %d, axis %d, T = %d: the create would race it", c->N, c->nst,
                          cap, ck->rank, ck->axis, ck->nthreads);
    if (vw2_ilcol_chain_bank(st, ck, c->R, c->nst, wlw ? c->wl : -1, wlw ? c->wl > 0 : -1, ro, -1, -1, c->blu, 0.0) !=
        VW2_OK)
        goto refused;
    if (c->forms[0] && !vw2_ilcol_forms_bank_base(st, ck, c->blu > 0 ? "bluforms" : "forms", c->forms))
        goto refused;
    if (c->rd_n > 0)
    {
        est_sb_init(&s, b, sizeof b);
        est_sb_chain(&s, c->rd, c->rd_n);
        if (s.len >= sizeof b || !vw2_ilcol_forms_bank_base(st, ck, "rd", b))
            goto refused;
        snprintf(b, sizeof b, "%d", c->rdw);
        if (!vw2_ilcol_forms_bank_base(st, ck, "rdw", b))
            goto refused;
    }
    if (c->tpc >= 0 && vw2_ilcol_tok_seti(st, ck, "tpc", c->tpc) != VW2_OK)
        goto refused;
    return 0;
refused:
    return est_refuse(why, whylen, "the column pass at %d (rank %d, axis %d) was refused by the store's writers", c->N,
                      ck->rank, ck->axis);
}
/*! Puts a 1D child plan on the row of its parent at key, under the prefix pre. Its rows are
 *  written by est_put_rows into a store of their own, and moved with vfft_child_row_update
 *  of the create (il/wisdom/wisdom2_child.h). */
static inline int est__put_child(vw2_store_t *st, const vw2_key_t *key, const char *pre, const est_recipe_t *rc, int N,
                                 int placement, char *why, size_t whylen)
{
    struct vfft_wisdom_s *T = vfft_child_store_new();
    est_request_t rq;
    int ok;
    if (!T)
        return est_refuse(why, whylen, "out of memory");
    memset(&rq, 0, sizeof rq);
    rq.N = N;
    rq.transform = VFFT_C2C;
    rq.order = VFFT_ORDER_NATURAL;
    rq.placement = placement;
    rq.nthreads = 1;
    if (est_put_rows(&T->vw2, rc, &rq, 1, why, whylen))
    {
        vfft_child_store_free(T);
        return -1;
    }
    ok = vfft_child_row_update(st, key, pre, T);
    vfft_child_store_free(T);
    if (!ok)
        return est_refuse(why, whylen, "the child %s* at N = %d could not be put on its parent's row", pre, N);
    return 0;
}
/*! Writes the row of a 2D plan into st: the tokens of the column pass, and sw, rbk, turn and
 *  csk (il/rank2/il2d_tier.h). At T > 1 the row has nthreads=T in its key, and the threaded
 *  choices cmt, mtarm, msw and nls. On one thread it has the nls of the rule LEAF where the
 *  rule gave one (the create reads it; the measuring planner does not race that stage on
 *  one thread, and writes none), and the width rfw of the walk with the rows first where
 *  the plan runs it. Then the child plans rp_, turn_, csk_ and tpc_ (csk_ also for the row
 *  plan of the walk with the rows first), as rows of one thread, like those of the create.
 *  Returns 0, or -1 with the reason. */
static inline int est_put_rows_2d(vw2_store_t *st, const est_plan2d_t *p, char *why, size_t whylen)
{
    vw2_ilcol_key_t ck;
    vw2_key_t key;
    est__colkey(&ck, 2, p->N1, p->N2, 0);
    ck.nthreads = p->T > 1 ? p->T : 1;
    if (est__put_col(st, &ck, &p->col, p->ro, 1, why, whylen))
        return -1;
    if (vw2_ilcol_tok_seti(st, &ck, "sw", p->sw) != VW2_OK ||
        vw2_ilcol_tok_seti(st, &ck, "rbk", p->rbk) != VW2_OK || vw2_ilcol_tok_seti(st, &ck, "turn", p->turn) != VW2_OK ||
        vw2_ilcol_tok_seti(st, &ck, "csk", p->csk) != VW2_OK)
        return est_refuse(why, whylen, "the %dx%d row was refused by the store's writers", p->N1, p->N2);
    if (p->T > 1 &&
        (vw2_ilcol_tok_seti(st, &ck, "cmt", p->cmt) != VW2_OK || vw2_ilcol_tok_seti(st, &ck, "mtarm", p->mtarm) != VW2_OK ||
         vw2_ilcol_tok_seti(st, &ck, "msw", p->msw) != VW2_OK ||
         (p->nls >= 0 && vw2_ilcol_tok_seti(st, &ck, "nls", p->nls) != VW2_OK)))
        return est_refuse(why, whylen, "the %dx%d row's threaded verdict was refused by the store's writers", p->N1, p->N2);
    if (p->T <= 1 && p->nls >= 0 && vw2_ilcol_tok_seti(st, &ck, "nls", p->nls) != VW2_OK)
        return est_refuse(why, whylen, "the %dx%d row's leaf verdict was refused by the store's writers", p->N1, p->N2);
    if (p->rfw > 0 && vw2_ilcol_tok_seti(st, &ck, "rfw", p->rfw) != VW2_OK)
        return est_refuse(why, whylen, "the %dx%d row's rows-first width was refused by the store's writers", p->N1, p->N2);
    vw2__ilcol_key(&ck, &key);
    if (est__put_child(st, &key, "rp_", &p->rp, p->N2, VFFT_PLACEMENT_IN, why, whylen))
        return -1;
    if (p->has_turn && est__put_child(st, &key, "turn_", &p->turnp, p->N1, VFFT_PLACEMENT_IN, why, whylen))
        return -1;
    if ((p->has_csk || p->rfw_row) && est__put_child(st, &key, "csk_", &p->cskp, p->N2, VFFT_PLACEMENT_OUT, why, whylen))
        return -1;
    if (p->col.tpc == 1 && est__put_child(st, &key, "tpc_", &p->tpcp, p->N1, VFFT_PLACEMENT_IN, why, whylen))
        return -1;
    return 0;
}
/*! Writes the row of a plan of rank 3 into st: the tokens of the first axis (with strips: no
 *  wl and no tf), s, nf and, with strips, nsw (il/rank3/fftnd_il.h). At T > 1 the row has
 *  nthreads=T in its key, and the threaded choices cmt, cmts and cmtf; with threaded strips
 *  their width is written as nsw. There is no cmtp: the full team. Then, with s = 1, the
 *  plane child as a whole 2D row with its own child plans, under plane_; with s = 2, the
 *  tokens of axis 1 on the same row (chain1, forms1, blu1; no band) and the row plan under
 *  rp_ (_ilnd_build_flat). Then tpc_. The structure of the threaded form is that of one
 *  thread, so the row holds the child plans of that structure only. Returns 0, or
 *  -1 with the reason. */
static inline int est_put_rows_3d(vw2_store_t *st, const est_plan3d_t *p, char *why, size_t whylen)
{
    vw2_ilcol_key_t ck;
    vw2_key_t key;
    struct vfft_wisdom_s *T;
    int ok;
    est__colkey(&ck, 3, p->N1, p->N2, p->N3);
    ck.nthreads = p->T > 1 ? p->T : 1;
    if (est__put_col(st, &ck, &p->col, -1, p->nf != 2, why, whylen))
        return -1;
    if (vw2_ilcol_tok_seti(st, &ck, "s", p->s) != VW2_OK || vw2_ilcol_tok_seti(st, &ck, "nf", p->nf) != VW2_OK ||
        (p->nf == 2 && vw2_ilcol_tok_seti(st, &ck, "nsw", p->nsw) != VW2_OK))
        return est_refuse(why, whylen, "the %dx%dx%d row was refused by the store's writers", p->N1, p->N2, p->N3);
    if (p->T > 1 &&
        (vw2_ilcol_tok_seti(st, &ck, "cmt", p->cmt) != VW2_OK || vw2_ilcol_tok_seti(st, &ck, "cmts", p->cmts) != VW2_OK ||
         vw2_ilcol_tok_seti(st, &ck, "cmtf", p->cmtf) != VW2_OK ||
         (p->cmt == 2 && p->cmtf == 2 && vw2_ilcol_tok_seti(st, &ck, "nsw", p->mtnsw) != VW2_OK)))
        return est_refuse(why, whylen, "the %dx%dx%d row's threaded verdict was refused by the store's writers", p->N1,
                          p->N2, p->N3);
    vw2__ilcol_key(&ck, &key);
    if (p->s == 2)
    {
        vw2_ilcol_key_t ck1 = ck;
        ck1.axis = 1;
        if (est__put_col(st, &ck1, &p->col1, -1, 0, why, whylen))
            return -1;
        if (est__put_child(st, &key, "rp_", &p->plane.rp, p->N3, VFFT_PLACEMENT_IN, why, whylen))
            return -1;
        if (p->col.tpc == 1 && est__put_child(st, &key, "tpc_", &p->tpcp, p->N1, VFFT_PLACEMENT_IN, why, whylen))
            return -1;
        return 0;
    }
    if (!(T = vfft_child_store_new()))
        return est_refuse(why, whylen, "out of memory");
    if (est_put_rows_2d(&T->vw2, &p->plane, why, whylen))
    {
        vfft_child_store_free(T);
        return -1;
    }
    ok = vfft_child_row_update(st, &key, "plane_", T);
    vfft_child_store_free(T);
    if (!ok)
        return est_refuse(why, whylen, "the plane child %dx%d could not be put on the %dx%dx%d row", p->N2, p->N3,
                          p->N1, p->N2, p->N3);
    if (p->col.tpc == 1 && est__put_child(st, &key, "tpc_", &p->tpcp, p->N1, VFFT_PLACEMENT_IN, why, whylen))
        return -1;
    return 0;
}

//! Rank 4 to 7 (il/rank3/fftnd_il.h).

/*! The row of a plan of rank 4 to 7. It has the formulas of the row of rank 3, with the block
 *  behind one index of the first axis (n[1] x .. x n[rank-1] complex values) in the place of
 *  the plane, and the child structure only: the plan one rank down, on one thread. It has
 *  no formula of its own: the first axis is est_col_plan_r as the first axis of rank 3
 *  takes it, the form of natural order is est_nf_p, the band est_wl_3d,
 *  and the threading est__mt_rankn. */
typedef struct est_planrn_s
{
    int rank;                 //!< 4 to 7
    int n[7];                 //!< the extents
    est_col_t col;            //!< axis 0, at w = the block; with strips: no band, no [wl] [tf]
    int nf;                   //!< [nf] 1 the walk by cycles; 2 the strips
    int nsw;                  //!< [nsw] the strip width in columns (nf = 2); 0: not written
    est_recipe_t tpcp;        //!< [tpc_] n[0], in place, natural order: with col.tpc == 1
    int T;                    //!< the threads (est_mt_rn); T > 1: nthreads=T in the key
    int cmt;                  //!< [cmt] T > 1: 0 serial; 2 by planes ([cmts] is 1: the child)
    int cmtf;                 //!< [cmtf] T > 1: the form of natural order at T
    int mtnsw;                //!< [nsw] cmt = 2 with strips: their width at T
    est_plan3d_t *c3;         //!< [plane_] rank 4: the plan of rank 3 of n[1] x n[2] x n[3]
    struct est_planrn_s *cn;  //!< [plane_] rank 5 to 7: the plan one rank down, on one thread
    /* cmt = 2: the block phase at T (_ilnd_build_batch in il/rank3/fftnd_il.h). Its rows are
     * in the store of the child, under plane_. */
    /*! [pq, on the row of the batch of blocks] 1: whole blocks for each worker, the plane
     *  team. 0: all the threads on each block in turn, the batch plan of the n[0] blocks. */
    int bpq;
    est_plan3d_t *c3t;        //!< bpq = 0, rank 4: the plan of one block, of rank 3, at T
    struct est_planrn_s *cnt; //!< bpq = 0, rank 5 to 7: the plan one rank down, at T
    /*! bpq = 0, rank 5 to 7, where the policy of the queue allows groups for the batch of the
     *  n[0] blocks (est__rn_block_groups): the plan one rank down at T / n[0] threads. The
     *  queue builds those copies wherever the policy allows them, and each is built from the
     *  row of the block at that thread count (il/rank2/fft2d_create_il.h). Groups are never
     *  the way that is written. */
    struct est_planrn_s *cng;
} est_planrn_t;

//! Frees the child plans of the recipe; the plan itself belongs to the caller.
static inline void est_free_rn(est_planrn_t *p)
{
    if (!p)
        return;
    if (p->cn)
    {
        est_free_rn(p->cn);
        free(p->cn);
        p->cn = NULL;
    }
    if (p->cnt)
    {
        est_free_rn(p->cnt);
        free(p->cnt);
        p->cnt = NULL;
    }
    if (p->cng)
    {
        est_free_rn(p->cng);
        free(p->cng);
        p->cng = NULL;
    }
    free(p->c3);
    p->c3 = NULL;
    free(p->c3t);
    p->c3t = NULL;
}
/*! Tells whether the queue builds copies for groups, for the batch of blocks of a plan of rank
 *  5 to 7 at T threads: the batch of the n[0] blocks, each the plan one rank down, as the
 *  create asks for it (_ilnd_build_batch in il/rank3/fftnd_il.h), put to the policy of the
 *  queue itself. The blocks of a plan of rank 4 have rank 3, and a complex batch of rank
 *  3 has no groups. */
static inline int est__rn_block_groups(const est_planrn_t *p, int T)
{
    vfft_cfg_t bc;
    int i;
    if (p->rank < 5 || T < 2)
        return 0;
    memset(&bc, 0, sizeof bc);
    bc.transform = VFFT_C2C;
    bc.placement = VFFT_OUTOFPLACE;
    bc.dims = p->rank - 1;
    for (i = 1; i < p->rank; i++)
        bc.n[i - 1] = p->n[i];
    bc.howmany = (size_t)p->n[0];
    bc.batch_geom = VFFT_BATCH_CONTIGUOUS;
    bc.order = VFI_ORDER_NATURAL;
    bc.layout = VFI_LAYOUT_IL;
    bc.nthreads = T;
    return vfft_policy_pq_groups_ok(&bc, bc.howmany, T);
}
//! The complex values behind one index of the first axis.
static inline long long est__rn_block(const est_planrn_t *p)
{
    long long b = 1;
    int i;
    for (i = 1; i < p->rank; i++)
        b *= p->n[i];
    return b;
}
//! Defined below.
static inline void est_mt_rn(const est_machine_t *m, int T, est_planrn_t *p);
//! Defined in il/estimate/real_estimate_nd_il.h.
static inline void est__real_nd_batch_sides(const est_machine_t *m, size_t bytes, size_t K, int T, double *s, double *q);
/*! The complex plan of rank 4 to 7, in natural order, on one thread: the child of the blocks,
 *  one rank down (the plan of rank 3 at rank 4, est_plan_3d; this plan below it); the first
 *  axis as the scrambled pass over the blocks; the form of natural order; and the band,
 *  with the walk by cycles. Returns 0 with *out filled (its child plans are allocated:
 *  est_free_rn), or -1 with the reason. Pure. */
static inline int est_plan_rn(const est_machine_t *m, int rank, const int *n, est_planrn_t *out, char *why, size_t whylen)
{
    char dummy[1], sh[96];
    long long block;
    int i, bad;
    if (!why || !whylen) { why = dummy; whylen = sizeof dummy; }
    why[0] = 0;
    if (!out)
        return est_refuse(why, whylen, "no plan");
    memset(out, 0, sizeof *out);
    if (est__machine_ok(m, why, whylen))
        return -1;
    if (rank < 4 || rank > 7)
        return est_refuse(why, whylen, "rank %d: the rank-N recipe plans ranks 4 to 7", rank);
    est_shape_text(n, rank, 0, sh, sizeof sh);
    for (i = 0; i < rank; i++)
        if (n[i] < 2)
            return est_refuse(why, whylen, "%s: estimate plans every axis of at least 2 points", sh);
    out->rank = rank;
    memcpy(out->n, n, sizeof(int) * (size_t)rank);
    block = est__rn_block(out);
    if (rank == 4)
    {
        if (!(out->c3 = (est_plan3d_t *)calloc(1, sizeof *out->c3)))
            return est_refuse(why, whylen, "out of memory");
        if (est_plan_3d(m, n[1], n[2], n[3], out->c3, why, whylen))
        {
            est_free_rn(out);
            return -1;
        }
        est_mt_3d(m, 1, out->c3);
    }
    else
    {
        if (!(out->cn = (est_planrn_t *)calloc(1, sizeof *out->cn)))
            return est_refuse(why, whylen, "out of memory");
        if (est_plan_rn(m, rank - 1, n + 1, out->cn, why, whylen))
        {
            est_free_rn(out);
            return -1;
        }
        est_mt_rn(m, 1, out->cn);
    }
    //! The first axis over the whole array, as the first axis of rank 3 (with WIDE).
    bad = est_col_plan_r(m, n[0], block, 0, EST_ND_R_WIDE_ON, &out->col, why, whylen);
    if (!bad)
    {
        (void)est__col_turned(m, &out->col, block, 1);
        bad = out->col.tpc == 1 &&
              est__child_1d(m, n[0], VFFT_PLACEMENT_IN, &out->tpcp, "the turned prime pass", why, whylen);
    }
    if (bad)
    {
        est_free_rn(out);
        return -1;
    }
    out->nf = est_nf_p(m, &out->col, block, &out->nsw);
    //! The strips run the first axis without bands.
    out->col.wl = out->nf == 2 ? 0 : est_wl_3d(&out->col);
    out->T = 1;
    out->cmtf = out->nf;
    return 0;
}
/*! Threads the plan p of one thread (est_plan_rn) at T, by the rule of est_mt_3d
 *  (est__mt_rankn) on the block. T < 2 leaves p as the plan of one thread. */
static inline void est_mt_rn(const est_machine_t *m, int T, est_planrn_t *p)
{
    int pow2 = 1, i;
    for (i = 0; i < p->rank; i++)
        pow2 &= est_is_pow2(p->n[i]);
    p->T = T > 1 ? T : 1;
    p->cmt = 0;
    p->cmtf = p->nf;
    p->mtnsw = 0;
    free(p->c3t); //! a plan that was threaded before loses its batch of blocks
    p->c3t = NULL;
    if (p->cnt)
    {
        est_free_rn(p->cnt);
        free(p->cnt);
        p->cnt = NULL;
    }
    if (p->cng)
    {
        est_free_rn(p->cng);
        free(p->cng);
        p->cng = NULL;
    }
    p->bpq = 0;
    if (T < 2)
        return;
    est__axis0_turned(m, T, est__rn_block(p), &p->col, &p->tpcp, &p->nf, &p->nsw, &p->cmtf);
    est__mt_rankn(m, T, p->n[0], est__rn_block(p), pow2, p->nf, &p->col, &p->cmt, &p->cmtf, &p->mtnsw);
    /* The block phase at T (_ilnd_build_batch in il/rank3/fftnd_il.h). The plane team gives
     * every worker whole blocks; the batch plan of the n[0] blocks puts all the threads on
     * each block in turn. No rule of its own decides between them: the two sides of the rule
     * of the real batches (est__real_nd_batch_sides in il/estimate/real_estimate_nd_il.h)
     * are taken at the bytes of one block. s is the speedup of one block on T threads, from
     * its size against the L2; q = K / ceil(K / T) is that of whole blocks for each worker.
     * The batch plan is taken only where s is above q. At s = q the faster way is mixed (the
     * plane team where the blocks do not outnumber the team, the batch plan where they do,
     * or where a block is small), and the plane team is kept; below, the plane team is
     * faster.
     *
     * The plan of one block at T is the child, threaded by the rule of the child itself
     * (est_mt_3d at rank 4, this function below it). A recipe that could not be made stays
     * NULL, and the trial build refuses the plan. */
    if (p->cmt > 0)
    {
        char w2[240];
        double s = 0.0, q = 0.0;
        if (m->l2 > 0 && p->n[0] >= 2)
            est__real_nd_batch_sides(m, 16 * (size_t)est__rn_block(p), (size_t)p->n[0], T, &s, &q);
        p->bpq = !(s > q);
        if (p->bpq)
            return;
        if (p->rank == 4)
        {
            if (p->c3 && (p->c3t = (est_plan3d_t *)malloc(sizeof *p->c3t)))
            {
                *p->c3t = *p->c3;
                est_mt_3d(m, T, p->c3t);
            }
        }
        else if ((p->cnt = (est_planrn_t *)calloc(1, sizeof *p->cnt)))
        {
            //! On a failure est_plan_rn has freed what it made.
            if (est_plan_rn(m, p->rank - 1, p->n + 1, p->cnt, w2, sizeof w2))
            {
                free(p->cnt);
                p->cnt = NULL;
            }
            else
                est_mt_rn(m, T, p->cnt);
        }
        //! The copies of the queue for groups: the plan one rank down, at T / n[0] threads.
        if (p->cnt && est__rn_block_groups(p, T) && (p->cng = (est_planrn_t *)calloc(1, sizeof *p->cng)))
        {
            if (est_plan_rn(m, p->rank - 1, p->n + 1, p->cng, w2, sizeof w2))
            {
                free(p->cng);
                p->cng = NULL;
            }
            else
                est_mt_rn(m, T / p->n[0], p->cng);
        }
    }
}
/*! The key of the row of a plan of rank 4 to 7, as its create makes it (il/rank3/fftnd_il.h):
 *  natural order, axis 0, complex, one thread. The writers set the thread count on the row
 *  of a threaded plan. */
static inline void est__colkey_rn(vw2_ilcol_key_t *ck, int rank, const int *n)
{
    int i;
    est__colkey(ck, rank, n[0], n[1], n[2]);
    for (i = 3; i < rank; i++)
        ck->nx[i - 3] = n[i];
}
/*! Writes the row of a plan of rank 4 to 7 into st, as est_put_rows_3d writes the row of rank
 *  3 with s = 1: the tokens of the first axis; s, nf and nsw; at T > 1 the threaded
 *  choices; the child of the blocks as a whole row of its own rank, with its own child
 *  plans, under plane_; and then tpc_. Returns 0, or -1 with the reason. */
static inline int est_put_rows_rn(vw2_store_t *st, const est_planrn_t *p, char *why, size_t whylen)
{
    vw2_ilcol_key_t ck;
    vw2_key_t key;
    struct vfft_wisdom_s *C;
    char sh[96];
    int ok;
    est_shape_text(p->n, p->rank, 0, sh, sizeof sh);
    est__colkey_rn(&ck, p->rank, p->n);
    ck.nthreads = p->T > 1 ? p->T : 1;
    if (est__put_col(st, &ck, &p->col, -1, p->nf != 2, why, whylen))
        return -1;
    if (vw2_ilcol_tok_seti(st, &ck, "s", 1) != VW2_OK || vw2_ilcol_tok_seti(st, &ck, "nf", p->nf) != VW2_OK ||
        (p->nf == 2 && vw2_ilcol_tok_seti(st, &ck, "nsw", p->nsw) != VW2_OK))
        return est_refuse(why, whylen, "the %s row was refused by the store's writers", sh);
    if (p->T > 1 &&
        (vw2_ilcol_tok_seti(st, &ck, "cmt", p->cmt) != VW2_OK || vw2_ilcol_tok_seti(st, &ck, "cmts", 1) != VW2_OK ||
         vw2_ilcol_tok_seti(st, &ck, "cmtf", p->cmtf) != VW2_OK ||
         (p->cmt == 2 && p->cmtf == 2 && vw2_ilcol_tok_seti(st, &ck, "nsw", p->mtnsw) != VW2_OK)))
        return est_refuse(why, whylen, "the %s row's threaded verdict was refused by the store's writers", sh);
    vw2__ilcol_key(&ck, &key);
    if (!(C = vfft_child_store_new()))
        return est_refuse(why, whylen, "out of memory");
    if (p->rank == 4 ? est_put_rows_3d(&C->vw2, p->c3, why, whylen) : est_put_rows_rn(&C->vw2, p->cn, why, whylen))
    {
        vfft_child_store_free(C);
        return -1;
    }
    /* The way of the block phase (_ilnd_build_batch), in the store of the child, beside the
     * child: on the row of the batch of blocks, under the key by which the queue reads it
     * (the shape of the child, q = n[0], out of place as the child, nthreads = T); and, with
     * the batch plan, the plan of one block at T. */
    if (p->T > 1 && p->cmt > 0)
    {
        vw2_key_t bk;
        int i, bad = 0;
        if (p->bpq)
            ; //! the plane team: the row only; no batch plan is built
        else if (p->rank == 4 ? !p->c3t : !p->cnt)
            bad = est_refuse(why, whylen, "%s: no recipe of one block at %d threads", sh, p->T);
        else
            bad = p->rank == 4 ? est_put_rows_3d(&C->vw2, p->c3t, why, whylen) : est_put_rows_rn(&C->vw2, p->cnt, why, whylen);
        if (!bad && !p->bpq && p->cng) //! the row of the copies for groups, at their thread count
            bad = est_put_rows_rn(&C->vw2, p->cng, why, whylen);
        if (!bad)
        {
            vw2__pq_key(&bk, VW2_T_C2C, p->rank - 1, p->n[1], p->n[2], p->n[3], (size_t)p->n[0], VW2_ORD_NAT, VW2_PL_OOP,
                        VW2_LAY_IL, p->T);
            for (i = 3; i < p->rank - 1; i++) //! the extents of the child after its third
                bk.n[i] = p->n[i + 1];
            if (vw2_pq_bank(&C->vw2, &bk, p->bpq, 0.0) != VW2_OK)
                bad = est_refuse(why, whylen, "%s: the block batch's row (pq) was refused at %d threads", sh, p->T);
        }
        if (bad)
        {
            vfft_child_store_free(C);
            return -1;
        }
    }
    ok = vfft_child_row_update(st, &key, "plane_", C);
    vfft_child_store_free(C);
    if (!ok)
        return est_refuse(why, whylen, "the block child could not be put on the %s row", sh);
    if (p->col.tpc == 1 && est__put_child(st, &key, "tpc_", &p->tpcp, p->n[0], VFFT_PLACEMENT_IN, why, whylen))
        return -1;
    return 0;
}

#endif // VFFT_IL_ESTIMATE_ND_IL_H
