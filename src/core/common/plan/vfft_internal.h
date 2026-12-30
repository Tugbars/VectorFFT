/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/*!
 * @file vfft_internal.h
 * @brief The plan and the wisdom bundle: the two structs behind the handles of the public API.
 *
 * Why one struct holds every kind of plan. A plan is one 1D transform on one of several
 * engines, or a 2D transform, or a batch, and so on. Each kind needs a few fields of its own,
 * and leaves the rest zero. With one struct for all of them, execute and destroy tell the
 * kind by testing which pointer is set, with no tag to keep in step, and a plan can hold a
 * plan of any kind as its child. The price is a large struct of which any one plan uses a
 * small part. A plan is allocated once, with calloc, so the unused part costs memory and no
 * time.
 *
 * How to read vfft_plan_s. The fields come in groups: what every plan has, the executor,
 * and then one group for each kind of plan. A pointer that is set says that the plan is of
 * that kind, and vfft_destroy (vfft_execute.h) frees what the group owns.
 *
 * Where it sits: vfft.c includes this file after the headers of the engines, because the
 * fields name their plan types. It defines types only: no function and no variable.
 */
#ifndef VFFT_INTERNAL_H
#define VFFT_INTERNAL_H
#include "vfft_prec.h" // vfft_real: double, or float in the float library

#include "common/support/zalloc.h" // vfft_aligned_alloc and vfft_aligned_free
#include "common/plan/vfft_cfg.h"  // the internal request, vfft_cfg_t


/*!
 * @brief A wisdom bundle: one store, and the directory it lives in.
 *
 * The public API hands it out as vfft_wisdom. It wraps the store proper (vw2_store_t,
 * common/wisdom/wisdom2.h), so that the create code needs one pointer for the place where
 * choices are read and recorded: the library's own store, a directory that the caller named,
 * or a private store in which a plan plans its child plans.
 */
struct vfft_wisdom_s
{
    vfft_oop_wisdom_t oop; //!< rows in an older table format, read by the 1D creates only when vw2_off_oop is set

    //! The store: its rows in memory, and its files.
    vw2_store_t vw2;
    int vw2_off_oop;       //!< 1: the 1D creates read the table oop, not the store. No code sets it
    int vw2_off_2d;        //!< the same switch for 2D rows. No code sets it
    char dir[512];         //!< the directory of the bundle; "." when none was named
    int dir_too_long;      //!< 1: the directory named did not fit dir, and the store is in memory and read-only
    int other_cpu;         //!< 1: the store was measured on another CPU, and its rows are served as that CPU's
};

struct vfft_zr2c_kid_s; //!< the complex transform inside a real one (il/real/zr2c_build.h)
struct vfft_dst_s;      //!< DST-II, DST-III, DCT-II and DCT-III (il/real/dst.h, dct.h)
struct vfft_type1_s;    //!< DCT-I and DST-I (il/real/dct1_dst1.h)
struct vfft_type4_s;    //!< DCT-IV and DST-IV (il/real/dct4_dst4.h)
/*!
 * @brief The barrier of one group of threads, padded to two cache lines.
 *
 * A batch of volumes can run as K groups of threads, one group to a volume
 * (il/rank2/plane_queue.h). Each group waits on a barrier of its own. The padding keeps two
 * barriers off one cache line, and off the pair of lines that the prefetcher fetches
 * together, so that the waits of one group do not slow its neighbours. The array of them is
 * allocated 64-byte aligned.
 */
typedef struct
{
    _thread_pool_barrier_t b;
    char _pad[128 - sizeof(_thread_pool_barrier_t)]; //!< padding only: never read
} _vfft_grp_barrier_t;
/*!
 * @brief A plan: everything that an execute needs, decided at create.
 *
 * The file's header says why every kind of plan shares this struct. A field that is zero or
 * NULL means that the plan is not of that kind.
 */
struct vfft_plan_s
{
    //! @name What every plan has
    //! @{
    vfft_transform_t transform;
    int placement;
    /*! The layout, fixed at create. Execute goes by this field and never by the pointers that
     *  a call passes: a call whose pointers do not fit it is refused (vfft_execute.h). */
    int layout;
    //! The first extent. N2 to N7 are the further extents, and 0 above the plan's rank.
    int N;
    int N2;                                //!< the second extent; 0 for a 1D plan
    int N3;                                //!< the third; 0 below rank 3
    int N4;                                //!< the fourth; 0 below rank 4
    int N5, N6, N7;                        //!< the extents of ranks 5 to 7
    //! The batch count (howmany).
    size_t K;
    //! The thread count that the plan was created for; an execute uses at most that many.
    int nthreads;
    /*! The thread count that the pool counts the plan with (thread_pool_plan_retain), and that
     *  vfft_destroy gives back. 0 until the create hands the plan out (_vfft_create_cfg, and
     *  _vfft_create_estimate for the real-to-real transforms): a plan that its own create destroys
     *  before that gives nothing back. */
    int pool_ref;
    /*! The copy buffer of an out-of-place interleaved real plan, for a call with one buffer: the
     *  kernels cannot run with out == in, so the input is copied here first. It has the input's
     *  size and is allocated at create, because execute allocates nothing. */
    vfft_real *alias_scr;
    //! Its size in doubles.
    size_t alias_doubles;
    /*! The bytes that an execute reads and writes, set by vfft_create; with them a call whose two
     *  buffers overlap in part is refused (vfft_api.h). */
    size_t span_in, span_out;
    //! @}

    /*! @name One 1D complex transform out of place: which engine
     *  k1_on says that the plan is one. k1_il_route names its engine (the VFFT_K1_IL_ values,
     *  common/abi/route_ids.h), as the wisdom row records it. An in-place plan sets neither:
     *  it is told by the engine pointer that it holds. */
    //! @{
    int k1_on;
    int k1_il_route;
    //! @}

    /*! @name The split layout
     *  Every split plan runs on one engine, zturn-ts (split/rank1/zts.h). */
    //! @{
    /*! The plan of a 1D split transform: one transform, a contiguous batch of them, or a
     *  lane-major batch. When it is set, it is the whole execute. Owned. */
    struct vfft_zts_plan_s *zts;
#ifdef VFFT_SPLIT_BLUESTEIN                // not part of the build: no build defines the macro
    //! Bluestein's method over zturn-ts, for the lengths that zturn-ts does not serve.
    struct vfft_zts_blu_s *zts_blu;
#endif
    /*! A split plan of rank 2 or 3: its axes, each a 1D plan. zts_row runs the last axis as a
     *  contiguous batch, zts_mid the middle axis of a 3D plan as a lane-major pass over each
     *  plane, zts_col the first axis as a lane-major pass. The later passes work in place on
     *  the destination. */
    struct vfft_plan_s *zts_row, *zts_mid, *zts_col;
    /*! Rank 3 on several threads: 1 runs the planes of the middle axis on the pool's threads, 0
     *  lets the pass over each plane thread as its own plan does; measured at create. */
    int zts_pmt;
    //! @}

    /*! @name A contiguous batch of 2D planes or 3D volumes (il/rank2/plane_queue.h)
     *  The plan is a wrapper. pq_inner is the plan of one plane, built for the caller's thread
     *  count, so a loop over the planes still threads inside each plane. pq_w are clones for
     *  one thread each: in the queue form every thread takes whole planes, and a clone must
     *  not use the pool from a pool thread. The form that runs was measured at create
     *  (pq_mt). */
    //! @{
    struct vfft_plan_s *pq_inner;
    struct vfft_plan_s **pq_w;
    int pq_wn;
    size_t pq_n;                           //!< the number of planes (howmany)
    //! The distance from one plane to the next in real values, at the source and at the destination.
    size_t pq_sdist, pq_ddist;
    int pq_mt;                             //!< the form measured fastest: 0 the loop, 1 the queue, 2 the groups
    /*! The groups form: K groups of pq_G = T / K threads, one group to a volume, all at once.
     *  pq_g holds one clone for each group, built for pq_G threads, and pq_bar the barrier
     *  that the threads of each group wait on. pq_gn is K when the form exists, else 0. */
    struct vfft_plan_s **pq_g;
    int pq_gn, pq_G;
    _vfft_grp_barrier_t *pq_bar;
    //! @}

    /*! @name One 1D complex transform: the plan of its engine
     *  A plan holds one engine, so at most one of these pointers is set. The one-kernel
     *  transform has no plan: its kernels are k1_mono_ilf and k1_mono_ilb, further down. Every
     *  engine here serves both directions. Each plan is owned. */
    //! @{
    //! The pair: two passes, N = R1 x R2 (il/rank1/il2p.h).
    vfft_il2p_plan_t *k1il2p;
    //! The three-stage chain, for an odd number times a power of two (il/rank1/il2p.h).
    vfft_il3p_plan_t *k1il3p;
    //! The prime engine: Rader's or Bluestein's method (il/rank1/il_prime.h).
    vfft_ilprime_plan_t *k1ilpr;
    //! The flat chain, for lengths with odd factors (il/rank1/il_flatdit.h).
    vfft_ilfd_plan_t *k1ilfd;
    //! ZTURN-T (il/rank1/ztt.h).
    vfft_ztt_plan_t *k1ztt;
    //! ZTURN-T with conjugate-pair twiddles, at a power of two (il/rank1/zcp_plan.h).
    vfft_zcp_plan_t *k1zcp;
    /*! The four-step: N = N1 x N2 as a 2D transform with a twiddle between its two passes
     *  (il/rank1/k1_fourstep.h). */
    struct vfft_k1fs_s *k1fs;
    //! @}

    /*! @name The executor (vfft_execute.h, il/il_execute.h)
     *  Create stores here the function that runs the whole transform, so that an execute
     *  reaches the kernels with no branch on the kind of plan. */
    //! @{
    /*! The executor. It returns 0 when it ran the call and nonzero to decline it; the general
     *  path then serves the call. NULL: the plan always takes the general path. */
    int (*k1_exec)(struct vfft_plan_s *h, vfft_dir_t dir, const vfft_real *zin, vfft_real *zout);
    /*! The entry of each direction that vfft_execute jumps to. It is set only where the
     *  executor never declines: to the executor itself, or to a form of it without the branch
     *  on the direction. A plan that may hand out work to the pool keeps the entry in
     *  k1_go_mt and puts _vfft_k1_go_mt here, which arms a pin for the calling thread
     *  around it (vfft_api.h). */
    int (*k1_go[2])(struct vfft_plan_s *h, vfft_dir_t dir, const vfft_real *zin, vfft_real *zout);
    int (*k1_go_mt[2])(struct vfft_plan_s *h, vfft_dir_t dir, const vfft_real *zin, vfft_real *zout);
    //! @}

    /*! @name A contiguous batch of 1D transforms (vfft.c)
     *  The plan is a wrapper: tcb is the complete plan of one transform, and an execute runs
     *  it K times, block after block. Serving the batch as K separate transforms is why this
     *  geometry needs no kernels of its own and gains from every improvement of the 1D
     *  engines. When tcb is set, only the fields that every plan has, and those of the two
     *  groups on this batch, are in use. */
    //! @{
    //! The plan of one transform. Owned.
    struct vfft_plan_s *tcb;
    //! @}

    /*! @name A lane-major batch (il/rank1/lm_batch_il.h and the files beside it)
     *  The K transforms lie side by side: element e of transform t at z[2 (e K + t)]. A 1D
     *  batch is then one pass over columns of length N, which il2d_col (further down)
     *  describes. A real batch runs that pass at M = N / 2 on a packed plane; at a longer odd
     *  N, at M = N over its lanes read in pairs; at N = 2 and a short odd N it runs one real
     *  kernel and no pass (lm_pair, lm_short). */
    //! @{
    //! 1: the plan is a lane-major batch.
    int lm;
    /*! A 1D complex batch on ZCP (il/rank1/zcv.h), which then has no column pass: il2d_col is empty.
     *  Else NULL. */
    vfft_zcv_plan_t *lmz;
    //! A real batch: the length of its pass, M = N / 2; N for a batch in pairs.
    int lm_M;
    /*! 1: a real batch at an odd N or N = 2 (il/rank1/lm_pair_il.h). Without lm_short, its
     *  lanes read in pairs as Kc = ceil(K / 2) complex lanes: the column pass of N, and the
     *  separation. */
    int lm_pair;
    /*! 1: such a batch at a short N (vfft_policy_lm_real_short): one real kernel over all the
     *  lanes, lm_kf (N = 2: the two-point butterfly, lm_kf NULL). il2d_col.colmt says whether
     *  the lanes are split among the workers. */
    int lm_short;
    vfft_oop11_fn lm_kf;
    /*! A real batch: its packed plane, and the twiddles of its fold. A batch of lm_pair_il.h
     *  holds in lm_W the plane of its pass (two at an odd K), or, for a short kernel in place,
     *  the copy of its input. */
    vfft_real *lm_W, *lm_tw;
    //! A real batch: the order that its chain leaves; NULL when that is natural.
    int *lm_perm;
    struct vfft_plan_s *lm_row;            //!< above rank 1: the child plan, a lane-major batch of one rank less
    struct vfft_plan_s **lm_roww;          //!< its clones for the threaded blocks, lm_roww_n of them
    int lm_roww_n;
    //! The private wisdom store in which the child plan was planned.
    struct vfft_wisdom_s *lm_rowS;
    /*! A real transform of rank 4 to 7 on several threads: its blocks as a contiguous batch of one
     *  rank less; NULL when the blocks run on the clones. */
    struct vfft_plan_s *lm_rowq;
    /*! A 2D real batch: the blocks that one group of rows spans; 0 when the rows go block by block
     *  through the child plan. */
    int lm_G;
    vfft_real *lm_gscr;                    //!< its scratch areas, one for each worker
    size_t lm_gscr_sz;                     //!< the distance between them in real values
    int lm_gscr_n;                         //!< how many there are
    //! @}

    /*! @name A contiguous batch of 1D transforms on several threads
     *  The engines keep scratch in their plans, so two threads cannot share one plan. Each
     *  worker thread therefore runs its share of the transforms on a clone: a plan of its own,
     *  created from the same request. A clone is built only from a plan that may run on a pool
     *  thread, and kept only when it gives the same bits as the first plan, or as its serial twin
     *  tcb0 where FCP or the float library's prime engine runs the first one on several threads
     *  (_tc_inner_mt_safe and _tc_clone_equiv, vfft.c). Fewer clones mean fewer threads, never
     *  two different plans in one batch. The last step of the create sets the forms that ZCP and
     *  FCP have for a batch (_tc_batch_forms). */
    //! @{
    //! The clones, tcbw_n of them. NULL: the batch runs as a serial loop.
    struct vfft_plan_s **tcbw;
    int tcbw_n;
    //! The serial twin of tcb, for the calling thread's share when tcb itself runs a threaded form.
    struct vfft_plan_s *tcb0;
    /*! How the batch uses its threads: 1 gives every thread a slab of whole transforms, 0 runs
     *  a serial loop. Measured at create, or read from the wisdom store (_tc_mt_decide). */
    int tc_mt;
    /*! The size of one transform's block in real values, at the source and at the destination. The
     *  two sides of a real transform differ (N reals, and 2 (N/2 + 1) doubles of half
     *  spectrum), so both are computed once, at create, and stored. */
    size_t tcb_sn, tcb_dn;
    //! @}

    //! The one-kernel transform: its forward and its backward kernel.
    vfft_oop11_fn k1_mono_ilf, k1_mono_ilb;
    /*! Their in-place twins, for a call with one buffer on an out-of-place plan; NULL where none
     *  is needed. */
    vfft_oop11_fn k1_mono_aliasf, k1_mono_aliasb;
    /*! @name One 1D real transform at an even length: the plan of its engine
     *  As a complex plan, a real plan holds one engine, and the pointer that is set tells
     *  which. Each engine computes one direction, R2C or C2R. */
    //! @{
    /*! A real transform on a complex one of half its length: the real data is read as N/2
     *  complex points, the child transform runs, and a fold pass turns its output into the
     *  half spectrum (il/real/zr2c_build.h). */
    struct vfft_zr2c_kid_s *zr2c_kid;      //!< the complex child: its recipe, and the engines built from it; owned
    int zr2c_route;                        //!< the placement that the child runs in: 0 out of place, 1 in place
    vfft_real *zr2c_aff;                   //!< the tables of the fold, in one allocation
    vfft_real *zr2c_scratch;               //!< scratch of N + 2 doubles, for the out-of-place child
    int zr2c_fold_mt;                      //!< 1: the fold runs on the plan's threads
    //! The real pair: two passes and no fold (il/real/zrp.h).
    vfft_zrp_plan_t *zrp;                  //!< owned
    /*! The real ZTURN-T: ZTURN-T at N/2 with the fold inside its first or last stage
     *  (il/real/zttr.h). */
    vfft_zttr_plan_t *zttr;                //!< owned
    //! The one-kernel real transform, for short lengths (il/real/zrm.h).
    vfft_oop11_fn zrm;                     //!< a kernel: not owned
    //! The real four-step, for lengths above those of the real ZTURN-T (il/real/zfsr.h).
    struct vfft_zfsr_s *zfsr;              //!< owned
    //! @}

    /*! @name A real-to-real transform
     *  Each is one FFT, real or complex, between two passes over the data, and holds the plan
     *  of that FFT as a child. */
    //! @{
    /*! DST-II, DST-III, DCT-II and DCT-III: an R2C and a C2R plan at N, the rotation tables and
     *  two work buffers (il/real/dst.h, dct.h). */
    struct vfft_dst_s *dst;                //!< owned
    /*! DCT-I and DST-I: an R2C plan of the input extended to twice its length
     *  (il/real/dct1_dst1.h). */
    struct vfft_type1_s *type1;            //!< owned
    /*! DCT-IV and DST-IV: a C2C plan at N/2 for an even N, an R2C plan at N for an odd one
     *  (il/real/dct4_dst4.h). */
    struct vfft_type4_s *type4;            //!< owned
    //! @}

    //! @name One 1D real transform at an odd length: the plan of its engine
    //! @{
    //! The real flat chain: the stages of the complex flat chain on real input (il/real/zrf.h).
    struct vfft_zrf_s *zrf;                //!< owned
    //! The real Bluestein, for an odd length without a chain (il/real/zrb.h).
    struct vfft_zrb_s *zrb;                //!< owned
    //! @}
    struct vfft_ilnd_s *ilnd;              //!< a complex plan of rank 3 and above (il/rank3/fftnd_il.h); owned
    struct vfft_ilndr_s *ilndr;            //!< a real plan of rank 3 (il/rank3/fftnd_real_il.h); owned
    /*! @name A 2D interleaved plan (il/rank2/il2d_tier.h)
     *  A 2D transform is a pass over the columns and a 1D transform of every row. il2d_row is
     *  set for every 2D plan, complex or real. The two passes can each take several forms; the
     *  fields below hold the forms that were measured fastest for the plan, and their
     *  scratch. */
    //! @{
    //! The row plan: the 1D plan that transforms each row.
    struct vfft_plan_s *il2d_row;
    struct vfft_wisdom_s *il2d_rowS;       //!< the private wisdom store in which the row plan was planned
    /*! The column pass: its chain of stages, their kernels and tables, and the choices measured
     *  for it (il/rank2/il2d_col.h). A chain of one stage leaves the first axis in natural
     *  order; a chain of several leaves it digit-reversed. */
    vfft_ilcol_t il2d_col;
    /*! How the rows run. 0: one call of the row plan for each row. 2: one kernel call over a
     *  run of rows, where a row kernel exists for N2. 3: the two passes of the row plan, each
     *  as one call over a chunk of rows. The race at create chooses, and the wisdom row
     *  records the choice. */
    int il2d_rowb;                         //!< 1: the rows run as one kernel call over a run of rows
    vfft_il2p_fn il2d_rowb_f, il2d_rowb_b; //!< the row kernel for N2, forward and backward; NULL where none exists
    vfft_il2p_fn il2d_rowt_f, il2d_rowt_b; //!< the row kernel that stores its rows turned, for the turned form
    /*! 1: the rows run as the two passes of the row plan, each pass one kernel call over a
     *  chunk of rows, through a scratch area for each worker. It exists when the row plan is
     *  a pair whose kernels have forms that loop over rows. */
    int il2d_rowb2;
    const vfft_il2p_plan_t *il2d_rowb2_p;  //!< the pair of these two passes: the one of the row plan
    vfft_il2p_fn il2d_rowb2_leaf_f, il2d_rowb2_mid_f, il2d_rowb2_t2t_b, il2d_rowb2_n1_b;
    vfft_real *il2d_rowb2_scr;             //!< its scratch: one area for each thread
    int il2d_rowb2_ch;                     //!< the rows in one chunk
    /*! The pairs that the race at create times against a row plan of ZCP
     *  (il/rank2/il2d_tier.h). NULL outside that race. */
    struct il2d_pairs_s *il2d_pairs;
    /*! The turned form: the whole plane goes through the 1D engine. The row kernel writes its
     *  results turned into a scratch plane of N2 x N1, the N2 long columns run there as rows,
     *  through a 1D plan at N1, and one pass turns the plane back. It serves tall, narrow
     *  planes, where a column chain would work on very few columns at a time. */
    int il2d_turn;
    struct vfft_plan_s *il2d_turn_plan;    //!< the 1D plan at N1
    struct vfft_wisdom_s *il2d_turnS;      //!< the private wisdom store in which it was planned
    vfft_real *il2d_turn_scr;              //!< the scratch plane
    struct vfft_plan_s **il2d_turnw;       //!< its clones, for the threaded form
    int il2d_turnw_n;
    /*! The skewed form: a column pass of one stage writes into a scratch plane whose rows are
     *  8 elements longer than N2, and the row pass reads the scratch and writes the plane. At
     *  the plane's own pitch, the output streams of the stage lie a multiple of 4 KB apart
     *  and compete for the same cache sets; the longer rows spread them. */
    int il2d_csk;
    vfft_real *il2d_csk_scr;               //!< the scratch plane
    struct vfft_plan_s *il2d_csk_row;      //!< the out-of-place 1D plan at N2 that runs the rows from the scratch
    struct vfft_wisdom_s *il2d_cskS;       //!< its private wisdom store
    struct vfft_plan_s **il2d_cskw;        //!< its clones, for the threaded form
    int il2d_cskw_n;
    vfft_il2p_fn il2d_csk_f, il2d_csk_b;   //!< the kernels of the one column stage
    /*! Rows first, on one thread and in natural order: the rows run from the source to the
     *  destination, then the column chain runs in place on the destination, in strips of this
     *  many columns. 0: off. Measured against the other forms at create. */
    int il2d_rfw;
    /*! Rows first, each to its scrambled place, and then the column stages in place
     *  (il/rank2/il2d_srow.h). NULL: the plan runs one of the other walks. */
    struct vfft_il2d_srow_s *il2d_srow;
    /*! 1: the finished rows of the natural last stage are stored through the cache; 0: they
     *  are stored past it. The policy decides by whether the planes of the walk fit the caches. */
    int il2d_rows_cached;
    /*! The clones of the row plan, one for each worker thread. The row plan keeps scratch, so
     *  two threads cannot share it. */
    struct vfft_plan_s **il2d_roww;
    int il2d_roww_n;
    /*! Set only on the 2D child plan of a four-step: the twiddle between the two passes, one
     *  record for each row. The row pass multiplies each row by it before the row plan
     *  (forward), or after it by its conjugate (backward). NULL for an ordinary 2D plan. */
    const vfft_real *il2d_fs_tw;
    //! The block size of the two-level records of that table.
    int il2d_fs_B;
    /*! A 2D real plan uses the same fields, with the column pass over the N2/2 + 1 columns of
     *  the half spectrum. il2d_rscr is the work plane that the column pass of a C2R plan
     *  writes into, so that the caller's spectrum is kept; NULL for R2C. */
    vfft_real *il2d_rscr;
    /*! The row pass of a 2D real plan, chosen by a race at create. il2d_rx_lm: one kernel that
     *  transforms all the rows. il2d_rx_eng: a 1D real plan, run for each row. Both NULL: the
     *  row plan (il2d_row). On several threads the rows are split into ranges, one for each
     *  thread, and a plan runs through that thread's clone (il2d_rxw). il2d_rx_stk: the stack
     *  alignment at which the kernel was measured fastest, or -1 when it makes no difference. */
    int il2d_rx_on;
    void (*il2d_rx_lm)(const vfft_real *, const vfft_real *, vfft_real *, vfft_real *, const vfft_real *, const vfft_real *,
                       size_t, size_t, size_t, size_t, size_t);
    struct vfft_plan_s *il2d_rx_eng;
    struct vfft_plan_s **il2d_rxw;         //!< the clones of il2d_rx_eng, one for each worker thread
    int il2d_rxw_n;
    int il2d_rx_w1;                        //!< 1: on several threads the row pass still runs on one, as measured
    int il2d_rx_stk;
    struct vfft_wisdom_s *il2d_rxS;        //!< the private wisdom store of the row plans
    /*! The column pass of a 2D real plan on one thread, chosen by a race at create.
     *  il2d_cx_leaf: the whole pass as one kernel call; NULL: the chain of stages.
     *  il2d_cx_stk: the stack alignment measured for the pass (-1: any); with il2d_cx_perk
     *  set, il2d_cx_ks holds one alignment for each stage. */
    int il2d_cx_on, il2d_cx_st, il2d_cx_stk, il2d_cx_perk;
    signed char il2d_cx_ks[8];
    void (*il2d_cx_leaf)(const vfft_real *, const vfft_real *, vfft_real *, vfft_real *, const vfft_real *, const vfft_real *,
                         size_t, size_t, size_t, size_t, size_t);
    /*! The C2R column pass that works in the caller's spectrum, for a plan that may overwrite
     *  its input: one kernel call in place (il2d_cxd_leaf), from which the rows then read. It
     *  saves the work plane. Raced against the form that keeps the input. */
    int il2d_cxd_on, il2d_cxd_stk;
    void (*il2d_cxd_leaf)(const vfft_real *, const vfft_real *, vfft_real *, vfft_real *, const vfft_real *, const vfft_real *,
                          size_t, size_t, size_t, size_t, size_t);
    /*! 1: the C2R column pass lands on the caller's spectrum and the rows read it there. That
     *  is an in-place plan, or an out-of-place plan on several threads that may overwrite its
     *  input. The work plane is then neither written nor read. */
    int il2d_cip;
    int il2d_oddn2;                        //!< 1: N2 is odd, and the rows run as complex transforms on the row plan
    vfft_real *il2d_orbuf;                 //!< the work buffers of an odd row
    /*! Two more forms of a 2D R2C plan, each raced against the standard walk. il2d_tf_on: the
     *  rows are fused into the first column stage, through a staging area of R0 rows
     *  (il/rank2/il2d_real_fuse.h). The il2d_rax_ fields further down hold the form with the
     *  real transform along N1 (il/rank2/il2d_real_axis.h). */
    int il2d_tf_on;
    vfft_real *il2d_tf_stg;
    size_t il2d_tf_P;
    /*! The row pitch, in complex elements, of the C2R work plane: N2/2 + 1, or a few more, to
     *  keep its rows off the pitch at which they compete for cache sets
     *  (il/rank2/il2d_real_pitch.h). */
    size_t il2d_rscr_P;
    /*! A real plan in place: one buffer holds the real rows and the rows of the half spectrum,
     *  every row padded to il2d_ipP complex elements. 0: out of place. 1: the caller's buffer
     *  at the standard pitch, N2/2 + 1. 2: the pitch that the plan chose (VFFT_FLAG_OWN_PITCH). */
    int il2d_ip;
    size_t il2d_ipP;
    vfft_real *own_plane;                  //!< a buffer that the plan owns; vfft_destroy frees it. No code sets it
    //! The row pitch in real values that the plan chose; vfft_info reports it as the stride.
    size_t own_pitch;
    /*! The rank that the caller named, where it is above the rank of the plan: the extents of 1
     *  of the request were dropped (_vfft_api_translate in vfft_api.h). 0 otherwise. */
    int api_rank;
    /*! The R2C form on a skewed plane (il/rank2/il2d_real_pitch.h): on, its scratch plane, its
     *  row pitch. */
    int il2d_rcsk_on;
    vfft_real *il2d_rcsk_scr;
    size_t il2d_rcsk_P;
    /*! The R2C form with the real transform along N1 (il/rank2/il2d_real_axis.h): on, its
     *  planes and tables, its column pass, its row plan, and their private wisdom stores. */
    int il2d_rax_on, il2d_rax_M;
    vfft_real *il2d_rax_W, *il2d_rax_A, *il2d_rax_T, *il2d_rax_tw;
    int *il2d_rax_perm;                    //!< natural row k to the row of the scrambled pass; NULL when natural
    vfft_ilcol_t il2d_rax_col;
    struct vfft_wisdom_s *il2d_raxS;
    struct vfft_plan_s *il2d_rax_row;
    struct vfft_wisdom_s *il2d_rax_rowS;
    //! @}
    /*! The executor of a call with one buffer on an out-of-place 1D complex plan, where the
     *  ordinary executor must not take that call: the kernels of the one-kernel transform are
     *  declared restrict. NULL: the ordinary executor takes the call as it is. A caller that
     *  may pass one buffer tests this first (vfft_api.h, il/il_execute.h). */
    int (*k1_alias)(struct vfft_plan_s *h, vfft_dir_t dir, const vfft_real *zin, vfft_real *zout);
    //! The flat chain of the float library, at the lengths of vfft_fcp_serves (il/rank1/il_flatcp.h).
    vfft_fcp_plan_t *k1fcp;
};


#endif // VFFT_INTERNAL_H
