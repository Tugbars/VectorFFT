/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* vfft_internal.h - the three private handle types.
 *
 * vfft_wisdom_s, vfft_plan_s and vfft_batch_s: the structs behind the opaque
 * pointers the public API hands out. Lifted from vfft.c as migration step 15;
 * see docs/design/refactor_migration_plan.md.
 *
 * WHY THIS STEP IS THE GATE
 * -------------------------
 * 67 of the 137 function definitions in vfft.c take one of these three types -
 * 8,520 lines, 71% of the file, including _vfft_create_inner (4,006 lines) and
 * vfft_execute (656). While the definitions lived inside vfft.c, none of that
 * code could move anywhere: a function that dereferences a plan cannot be
 * extracted into a module header while the plan's layout is private to one
 * translation unit.
 *
 * Everything before this step was deliberately a rehearsal on struct-free code -
 * kernels, converters, racers that take their inputs explicitly. Ten such moves
 * ran green before this one was attempted, which is the point: the harness was
 * exercised end to end on work that reverts with one git checkout, so that when
 * it says EQUIVALENT here it is being trusted rather than tested.
 *
 * THE CASE FOR IT WAS ALREADY IN THE TREE
 * ---------------------------------------
 * Four bench translation units textually #include "vfft.c" - compiling all
 * 12,000-odd lines - for no reason other than needing these struct layouts.
 * That is the symptom this header exists to cure.
 *
 * INCLUSION CONTRACT
 * ------------------
 * This header describes LAYOUTS, not behaviour: its fields name types owned by
 * the engine headers (stride_plan_t, vfft_zturn2_plan_t, vfft_il2p_plan_t,
 * natorder_scr_t, vw2_store_t and others). It must therefore be included AFTER
 * the engine prelude, exactly as vfft.c does. It deliberately does not
 * replicate that prelude: the prelude interleaves ISA-conditional macro
 * definitions with its includes, and duplicating it would mean two places that
 * must agree about which registry is selected.
 *
 * Giving the four bench TUs a standalone spelling is step 21's business, not
 * this one's.
 *
 * NOTHING HERE IS A DECISION
 * --------------------------
 * These are field layouts. No function, no state, no macro that selects
 * behaviour - so this header can be included from anywhere in the internal DAG
 * without creating an edge that constrains anything.
 */
#ifndef VFFT_INTERNAL_H
#define VFFT_INTERNAL_H
#include "vfft_prec.h" /* vfft_real: the element type of this unit (FP32: vfftf.c) */

#include "common/support/zalloc.h"   /* the one allocator: vfft_aligned_alloc / vfft_aligned_free */
#include "common/plan/vfft_cfg.h"    /* the request the engines read (API v2) */

/* ════════════════════════════════════════════════════════════════════════
 * OPAQUE TYPES
 * ════════════════════════════════════════════════════════════════════════ */

struct vfft_wisdom_s
{
    vfft_oop_wisdom_t oop;    /* the frozen legacy OOP table (the interleaved reader's) */

    /* wisdom2 (the new store, src/core/wisdom2/README.md). Wave 1 flips the
     * OOP family here: reads via the vw2_oop_* twins, banks via
     * vw2_oop_bank_entry (memory) + guarded vw2_save (config.wisdom_write).
     * Legacy oop_wisdom.txt stays loaded ONLY as the kill-switch fallback
     * (VFFT_WISDOM2_OFF containing "oop" flips READS back to it during the
     * bake window; writes go to wisdom2 either way — banking never mutates
     * a frozen file). */
    vw2_store_t vw2;
    int vw2_off_oop;   /* kill switch, cached at bundle load */
    int vw2_off_2d;    /* kill switch: 2D reads fall back to the legacy
                          tables (3D has no legacy fallback — born in
                          wisdom2) */
    char dir[512];     /* the bundle's directory (wisdom2 opens from it) */
    int dir_too_long;  /* the directory named did not fit dir[]: the store is in memory, read-only */
};

struct vfft_zr2c_kid_s;   /* the zr2c child (il/real/zr2c_build.h) */
struct vfft_dst_s;        /* DST-II / DST-III on the real FFT (il/real/dst.h) */
struct vfft_type1_s;      /* DCT-I / DST-I on the real FFT (il/real/dct1_dst1.h) */
struct vfft_type4_s;      /* DCT-IV / DST-IV on the real FFT (il/real/dct4_dst4.h) */
/* the volume queue's GROUP BARRIER (il/rank2/plane_queue.h, 2026-10-19): the pool's
 * sense-reversing spin barrier (threads.h) on two cache lines of its own, so the K
 * groups' barriers never share a line (nor a line pair the spatial prefetcher
 * fetches together); the array is allocated 64-byte aligned */
typedef struct
{
    _thread_pool_barrier_t b;
    char _pad[128 - sizeof(_thread_pool_barrier_t)];   /* separation only -- never read */
} _vfft_grp_barrier_t;
struct vfft_plan_s
{
    vfft_transform_t transform;
    int placement;
    /* Committed layout axis (vfft_layout_t, stamped at create). Execute
     * dispatches on THIS — never on the pointer signature (the historical
     * NULL-inference is removed); a signature that contradicts it is a loud
     * refused error. Construction itself is layout-independent (split-default
     * plans are untouched by the axis; an INTERLEAVED commitment only selects
     * the z dispatch + enables the convert fallbacks). */
    int layout;
    int N;
    int N2; /* 2D second dim (0 = 1D)    */
    int N3; /* 3D third dim  (0 = 1D/2D) */
    int N4; /* 4D fourth dim (0 = rank<4)  — §6a62 */
    int N5, N6, N7; /* ranks 5 to 7: the extents after the fourth (0 = below that rank), 2026-11-22 */
    size_t K;
    int nthreads;
    vfft_real *alias_scr;      /* an OUT-OF-PLACE interleaved real plan called with one buffer (dre == sre,
                             * field trial V11; owner 2026-10-13: served, as in place) computes from a copy
                             * of its input made here: the input's size, allocated at create (execute
                             * allocates nothing), freed with the plan */
    size_t alias_doubles;
    size_t span_in, span_out;  /* the bytes an execute reads and writes (vfft_info's sizes), set by the public
                                * create: an out-of-place call whose two buffers partly overlap is refused */
    /* K=1 engine (row_major_engine.md §13; c2c OOP, howmany==1, natural).
     * Route per axis from kind-3 wisdom (or the default heuristic); the axis
     * is the plan's COMMITTED layout (h->layout, stamped at create — the old
     * execute-time buffer-contract inference is gone). k1sp is the BAILEY2V
     * plan for the SPLIT pair (owned); the IL axis is k1il2p below — the
     * hybrid k1il plan and its _sw entry points were deleted 2026-07-29.
     * Split bwd = pointer-swap identity. Kill-switch: env VFFT_NO_K1 at
     * create. */
    int k1_on;
    int k1_il_route;
    /* zturn-ts (split/rank1/zts.h, 2026-11-04): the SPLIT 1D c2c natural
     * engine for the cells its registry serves — K=1 (both placements), a
     * contiguous batch of K (the plan's lanes = 1, run K times), the
     * lane-major batch of 4 (lanes = 4). Replayed from the split natural
     * cell's eng=zts row or raced at create against the engine that holds
     * the cell (split/rank1/zts_race.h). Non-NULL = the whole execute; the
     * stride / classic-OOP fields are then unused. Owned. */
    struct vfft_zts_plan_s *zts;
#ifdef VFFT_SPLIT_BLUESTEIN   /* the split Bluestein is OUT OF THE BUILD (owner 2026-11-07: too weak to refine and release unless customers ask); its files stay behind VFFT_SPLIT_BLUESTEIN, which no build defines */
    struct vfft_zts_blu_s *zts_blu;   /* Bluestein over zturn-ts (split/rank1/zts_bluestein.h): the
                                       * lengths the split bands do not reach; the M cell inside */
#endif
    /* zturn-ts at rank 2 and 3 (split/rankn/c2c_nd_create_split.h, 2026-11-05):
     * the axes as 1D cell handles — zts_row = the last axis as the contiguous
     * batch (the caller's placement), zts_mid = a 3D plan's middle axis as a
     * lane-major pass run per plane, zts_col = the first axis as the
     * lane-major pass; the later passes in place on the destination */
    struct vfft_plan_s *zts_row, *zts_mid, *zts_col;
    int zts_pmt;   /* rank 3 at T > 1: the middle axis's planes over the pool's slots (1), or
                    * the per-plane pass under the axis cell's own verdict (0); raced at
                    * create, banked eng=tcb tcmt= on the 3D plan's own row at nthreads=T */
    /* ── 2D PLANE QUEUE (howmany > 1, sequential contiguous planes —
     * the designed 2D batching feature; docs/design/il2d_real_mt.md
     * increment 5/M6). The handle is a thin wrapper: pq_inner is the
     * PRIMARY howmany=1 2D plan built with the caller's thread budget
     * (so the serial plane loop still intra-MTs per its own banked
     * verdicts — manual batching is never beaten by building this),
     * and pq_w[0..pq_wn) are SERIAL clone plans for the queue (a queue
     * worker must not nest-dispatch into the pool; the CALLER also
     * runs a serial clone in queue mode, slot 0). Loop-vs-queue is
     * RACED at create (pq_mt); clones are BITWISE-verified against the
     * primary on a probe plane or the queue declines. */
    struct vfft_plan_s *pq_inner;
    struct vfft_plan_s **pq_w;
    int pq_wn;
    size_t pq_n;              /* plane count (howmany) */
    size_t pq_sdist, pq_ddist; /* plane strides, DOUBLES (contiguous) */
    int pq_mt;                /* raced verdict: 2 = groups, 1 = queue, 0 = loop */
    /* the GROUPS arm (2026-10-19): pq_g[0..pq_gn) are clones at pq_G = T / K threads, one
     * per volume, run all at once in ONE pool run -- slot s is group s / pq_G, member
     * s % pq_G -- through the tier's cooperative execute, each fork-join of the threaded
     * walk a wait on the group's own barrier pq_bar[g] (re-armed per execute). pq_gn = K
     * when the set exists (built, probed), 0 = the arm absent from this plan. */
    struct vfft_plan_s **pq_g;
    int pq_gn, pq_G;
    _vfft_grp_barrier_t *pq_bar;
    /* K=1 NATURAL interleaved z->z, PURE IL (il2p.h): n1t -> z scratch -> t2,
     * no split planes, BOTH directions (bwd = t2t then n1_bwd(R2), solved
     * 2026-07-29). THE IL 2-pass plan — the hybrid it displaced measured
     * 0.558x @N=64 / 0.765x @256 / 0.956x @1024 against it (scalar-DFT
     * gated) and was deleted. Owned; NULL <=> k1_il_route != 2P_PURE/MONO. */
    vfft_il2p_plan_t *k1il2p;
    /* K=1 NATURAL interleaved z->z, PURE-IL 3-STAGE CHAIN (il2p.h il3p):
     * odd·2^k N in the Bailey band (route VFFT_K1_IL_CHAIN3; both dirs,
     * gated — docs/roadmap/il_odd_chain.md). Such cells have NO split K=1
     * route, so the handle may exist with k1_sp_route == -1; that is legal
     * ONLY for INTERLEAVED-committed plans (create guards it — the split
     * dispatch can never reach an IL-only handle). Owned. */
    vfft_il3p_plan_t *k1il3p;
    /* K=1 PRIME N on the IL machinery (il_prime.h; route VFFT_K1_IL_PRIME):
     * Rader or Bluestein over il2p/il3p inner plans, both dirs, natural.
     * Same IL-only-handle rules as k1il3p. Owned. */
    vfft_ilprime_plan_t *k1ilpr;
    /* K=1 NATURAL interleaved z->z on the FLAT mixed-radix DIT (oop/
     * il_flatdit.h; route VFFT_K1_IL_FLAT, 2026-09-05): the odd-N engine —
     * chain + per-stage forms replayed from the kind-3 row (il_flat=,
     * il_forms=), both directions, in place by construction (the leaf
     * consumes zin before the last stage writes zout). Same IL-only-handle
     * rules as k1il3p. Owned. */
    vfft_ilfd_plan_t *k1ilfd;
    /* K=1 NATURAL interleaved z->z on ZTURN-T (oop/ztt.h; route
     * VFFT_K1_IL_ZTT, 2026-09-09): the run-contiguous DIT cascade, chain
     * replayed from the kind-3 row (il_ztt=), both directions, ONE fused
     * driver per direction, in place legal (the ingest consumes zin before
     * the last stage writes zout). Same IL-only-handle rules as k1il3p.
     * Owned. */
    vfft_ztt_plan_t *k1ztt;
    /* K=1 interleaved z->z on the FOUR-STEP (oop/k1_fourstep.h; route
     * VFFT_K1_IL_FS, 2026-09-15): N = N1 x N2 on the 2D interleaved tier with
     * the inter-pass twiddle fused into its row pass, both directions, both
     * order classes, both placements; the split (il_R1, il_R2) replayed from
     * the kind-3 row. Same IL-only-handle rules as k1il3p. Owned. */
    struct vfft_k1fs_s *k1fs;
    /* THE BOUND K=1 IL DISPATCH (2026-09-07, feedback_execution_purity: bind
     * at plan time, execute = pure dispatch). For a 1D c2c INTERLEAVED K=1
     * plan served by one of the IL engines above or the mono solo, create
     * binds the engine's entry here (_vfft_k1_bind_exec) and vfft_execute
     * calls it right after the signature check: no route switch, no engine
     * probing, no placement or layout branch per call. Returns 0 when
     * served; nonzero = fall through to the general dispatch (the 2D real
     * forms, on an aliased call of an out-of-place plan).
     * NULL = the general dispatch (batches, 2D/3D, the cascade, split). */
    int (*k1_exec)(struct vfft_plan_s *h, vfft_dir_t dir, const vfft_real *zin, vfft_real *zout);
    /* THE LEAN DOOR'S EXECUTOR, per direction (2026-10-11): set when the bound
     * executor never declines -- every 1D c2c and 1D real executor -- to
     * k1_exec itself, or to its per-direction form (mono: the kernel call
     * alone, no direction branch). vfft_execute jumps into it after the fast
     * path's compares and keeps no frame of its own. NULL = the full door
     * (the 2D real forms, which can decline). A plan created with more than
     * one thread enters through _vfft_k1_go_mt, which arms the caller's pin
     * around the executor kept in k1_go_mt (vfft_api.h, threads.h). */
    int (*k1_go[2])(struct vfft_plan_s *h, vfft_dir_t dir, const vfft_real *zin, vfft_real *zout);
    int (*k1_go_mt[2])(struct vfft_plan_s *h, vfft_dir_t dir, const vfft_real *zin, vfft_real *zout);
    /* TRANSFORM-CONTIGUOUS batch (config.batch_geom, 1D C2C interleaved,
     * K>1): this handle is a thin WRAPPER — `tcb` is a fully-built K=1
     * handle and execute simply runs it K times at 2*N-double strides.
     * Non-NULL <=> this is a wrapper handle, and then NOTHING else on the
     * struct is live except transform/placement/layout/N/K/nthreads and the
     * clone set below. Owned; destroy frees it. Serving a batch as K
     * independent transforms is why this geometry needs no batched
     * machinery, no layout conversion, and inherits every K=1 improvement
     * for free. */
    struct vfft_plan_s *tcb;
    /* THE LANE-MAJOR 1D BATCH (il/rank1/lm_batch_il.h, 2026-10-14): K transforms of N as
     * one column plane; il2d_col below is its pass, N2 stays 0, K = howmany; the bound
     * executor runs the column pass both directions; destroy frees the descriptor whole.
     * The real batch (r2c, step 2): the chain at M = N / 2 in il2d_col, the packed plane
     * lm_W (2 M K + 8 doubles: the three-phase form's plane; the fused strips run in the column
     * descriptor's dense scratch), the chain's permutation lm_perm (NULL = natural), the
     * fold's twiddles lm_tw (w^k, k = 0..M) */
    int lm;
    int lm_M;
    vfft_real *lm_W, *lm_tw;
    int *lm_perm;
    struct vfft_plan_s *lm_row;    /* the 2D batch's row child: the 1D batch at (N2, K); the 3D batch's child: the
                                    * 2D batch at (N2, N3, K); in role on lm_rowS */
    struct vfft_plan_s **lm_roww;  /* its clones for the threaded row blocks, lm_roww_n of them */
    int lm_roww_n;
    struct vfft_wisdom_s *lm_rowS;
    struct vfft_plan_s *lm_rowq;   /* R2C / C2R of rank 4 to 7 on threads (il/rank3/fftnd_realn_il.h): the block
                                    * phase's batch plan -- the N1 blocks as a contiguous batch one rank down,
                                    * the threads on the blocks in turn -- in role on lm_rowS; NULL = the blocks
                                    * over the clones */
    int lm_G;                      /* the 2D real batch's row group, in blocks (policy; 1 = one block a group; 0 = a
                                    * block at a time through the row child's door: a Rader, Bluestein or turned chain) */
    vfft_real *lm_gscr;            /* its dense scratches, one a worker: N2 / 2 rows of lm_G K complexes each, */
    size_t lm_gscr_sz;             /* lm_gscr_sz doubles apart, */
    int lm_gscr_n;                 /* lm_gscr_n of them */
    /* TC MT (split's per-lane trick, one level up: per-TRANSFORM). The K=1
     * IL engines are NOT reentrant — il2p/il3p own `mid` scratch, zturn owns
     * its sectioned `plane` — so worker t runs its slab of transforms on its
     * OWN identically-created K=1 handle, never on a shared one. Clones are
     * built at create ONLY when the inner route is provably pool-free both
     * directions (_tc_inner_mt_safe) and each clone is verified
     * output-equivalent to the primary (_tc_clone_equiv) — a wisdom-absent
     * cascade cell can re-race at create, and two clones with different
     * chains would emit different scrambled combs inside ONE batch. A clone
     * that fails the check is destroyed and the worker set stops growing
     * (degrade = fewer workers / serial, never a mixed batch). tcbw_n == 0
     * <=> tcbw == NULL <=> serial loop (today's path, byte-identical).
     * THE SLAB ROLE (2026-10-03): a slab worker IS the thread, so every clone
     * runs the SERIAL form of the primary's recipe -- a threaded arm the
     * cell's T-row bound (zrf / ZTT-r arms, zr2c's fold) is unbound on the
     * clone (_tc_slab_role). The primary keeps its threaded form for the
     * serial-loop arm; tcb0 is its serial twin, run by the caller's own slab
     * (slot 0), NULL when the primary is serial already. The two arms are
     * raced per cell (_tc_mt_decide). */
    struct vfft_plan_s **tcbw;
    int tcbw_n;
    struct vfft_plan_s *tcb0;
    /* The THREADING verdict for the wrapper: 1 = slabs over the clones,
     * 0 = the serial loop. Raced at create (serial vs slabs on this cell)
     * or replayed from its eng=tcb row at the plan's thread count.
     * Without clones it is 0 by construction. See _tc_mt_decide. */
    int tc_mt;
    /* Per-transform block strides IN DOUBLES for the wrapper loop. C2C has
     * one stride (2*N both ends), but the REAL transforms do NOT: r2c reads
     * N reals and writes 2*(N/2+1) CCE doubles, c2r is the mirror, and the
     * in-place real shape is 2*(N/2+1) at BOTH ends. So the stride is a
     * property of (transform, placement), computed once at create and stored
     * -- never re-derived at execute, and never assumed equal. */
    size_t tcb_sn, tcb_dn;
    vfft_oop11_fn k1_mono_ilf, k1_mono_ilb;
    /* the kernels of a call with ONE buffer on an out-of-place solo plan (k1_alias, il/il_execute.h):
     * the in-place twins of the two above, bound with them; NULL where the plan needs none */
    vfft_oop11_fn k1_mono_aliasf, k1_mono_aliasb;
    /* §D2 zr2c (2026-08-13, DESIGN_interleaved_r2c.md Phase 2): 1D
     * INTERLEAVED-CCE real transforms as reinterpret + CHILD c2c(N/2) +
     * the zr2c.h fold. zr2c_kid != NULL selects this route over
     * rplan/c2rdisp at execute. route 0 = OOP-IL child (natural OOP c2c);
     * route 1 = NAT-IP cascade child (natural in-place c2c — the usual
     * regime routing by size, validated 2026-08-13). Verdicts belong to the
     * zr2c-owned wisdom kind (owner directive); until the calibrator
     * lands, create uses the placement-matched STRUCTURAL default and
     * the VFFT_ZR2C_ROUTE env override (env beats wisdom, house rule). */
    struct vfft_zr2c_kid_s *zr2c_kid; /* the child c2c(N/2): its recipe, raced in the real
                                       * role and banked on the real row, and the engines
                                       * built from it (il/real/zr2c_build.h; owned) */
    int zr2c_route;                 /* 0 = OOP-IL child, 1 = NAT-IP child */
    vfft_real *zr2c_aff;               /* affS ++ affC (one allocation)      */
    vfft_real *zr2c_scratch;           /* N+2 dbl, route-0 placements only   */
    int zr2c_fold_mt;               /* 1 = the fold cut over the plan's threads (raced at T > 1, fold=mt) */
    /* the REAL PAIR (2026-09-29, il/real/zrp.h): the stock n1t leaf over
     * the packed view and the t2h Hermitian top stage, no fold pass; the
     * real door's other engine beside zr2c, raced per cell and banked
     * (eng=zrp pair=R1.R2). zrp != NULL selects it at execute. */
    vfft_zrp_plan_t *zrp;           /* the real pair's plan (owned)       */
    /* ZTT-r (2026-09-29, il/real/zttr.h): the ZTT at N/2 with the Hermitian
     * fold fused into the terminator (r2c) or the ingest (c2r); the real
     * door's third engine, calibrated per cell over its chains and tiles and
     * banked (eng=zttr chain= tile= stk=). zttr != NULL selects it. */
    vfft_zttr_plan_t *zttr;         /* ZTT-r's plan (owned)               */
    /* the REAL MONO (2026-09-30, il/real/zrm.h): the whole real transform of
     * N <= 64 as ONE rn1 kernel, no child, no fold, no table; the real door's
     * fourth engine, raced per cell (even N in the door, odd N in the real
     * bridge) and banked (eng=zrm). zrm != NULL selects it; the bound
     * execute calls the kernel directly. */
    vfft_oop11_fn zrm;              /* the real mono's kernel (not owned)  */
    /* the REAL FOUR-STEP (2026-09-30, il/real/zfsr.h): the c2c four-step at
     * N/2 with the Hermitian fold fused into its order sweep; the real door's
     * engine above ZTT-r's band (N >= 2^20), its split swept and raced per
     * cell and banked (eng=zfsr split=N1xN2). zfsr != NULL selects it. */
    struct vfft_zfsr_s *zfsr;       /* the real four-step's plan (owned)   */
    /* DST-II / DST-III (2026-11-14, il/real/dst.h): N reals in and out, one real FFT of length N between a
     * reorder pass and a rotation pass; the plan holds an R2C and a C2R plan at N, the rotation tables and
     * two work buffers. dst != NULL is a VFFT_DST2 or VFFT_DST3 plan, or the cosine pair's on the same plan
     * (VFFT_DCT2, VFFT_DCT3; il/real/dct.h: the passes without the sign flip and the reversal); its executors
     * are bound at create. */
    struct vfft_dst_s *dst;         /* the DST-II/III or DCT-II/III plan (owned) */
    /* DCT-I / DST-I (2026-11-14, il/real/dct1_dst1.h): N reals in and out, one R2C at 2 (N - 1) or 2 (N + 1)
     * of the input extended even or odd; the plan holds that R2C plan and two work buffers. type1 != NULL is
     * a VFFT_DCT1 or VFFT_DST1 plan; its executors are bound at create. */
    struct vfft_type1_s *type1;     /* the DCT-I / DST-I plan (owned)      */
    /* DCT-IV / DST-IV (2026-11-23, il/real/dct4_dst4.h): N reals in and out, one FFT between two passes -- a
     * C2C at N/2 at an even N, an R2C at N at an odd one; the plan holds that FFT's plan, the tables of an
     * even N and two work buffers. type4 != NULL is a VFFT_DCT4 or VFFT_DST4 plan; its executor is bound at
     * create. */
    struct vfft_type4_s *type4;     /* the DCT-IV / DST-IV plan (owned)    */
    /* the REAL FLAT DIT (2026-09-30, il/real/zrf.h): the odd-N real transform
     * on the c2c flat DIT's stages -- a real leaf (r1c), the c2c stages on the
     * digit blocks 1..(R-1)/2, the real digit-0 run one level down to a mono;
     * the odd real race's engine beside the odd routes and the mono
     * (bridge/real_bridge.h), its chain swept at create and banked
     * (eng=zrf chain= msz=). zrf != NULL selects it. */
    struct vfft_zrf_s *zrf;         /* the real flat DIT's plan (owned)    */
    /* the REAL BLUESTEIN (2026-10-01, il/real/zrb.h): the odd-N real transform
     * without a chain as a chirp-z convolution at M >= (3N-1)/2 (the half
     * spectrum's own bound) on a matched IL inner pair; the odd real race's
     * engine beside the odd routes, its M and inner swept at create and banked
     * (eng=zrb m= in= in_sh= in_tw=). zrb != NULL selects it. */
    struct vfft_zrb_s *zrb;         /* the real Bluestein's plan (owned)   */
    /* the real Bluestein over K LANES (2026-10-01, il/real/zrb_lanes.h): the
     * interleaved real batch in its lane-major geometry at an odd N without a
     * chain, the convolution on the IL column pass at M over the K lanes;
     * banked on the cell's q=K row (eng=zrbl m= chain= forms= wc=).
     * zrbl != NULL selects it. */
    struct vfft_zrbl_s *zrbl;       /* the lane Bluestein's plan (owned)   */
    struct vfft_ilnd_s *ilnd;  /* the rank-N INTERLEAVED c2c tier (fftnd_il.h), owned */
    struct vfft_ilndr_s *ilndr; /* the rank-3 INTERLEAVED REAL tier (fftnd_real_il.h, 2026-10-07), owned */
    /* ── native IL 2D c2c tier (docs/roadmap/fft2d_il_c2c_design.md):
     * n1c/t2c column chain + per-row K=1 IL child (order NATURAL). THE
     * serving for IL 2D c2c — OWNER LAW 2026-08-25: split is NOT a
     * fallback of IL, the convert wrapper is GONE; inexpressible cells
     * REFUSE at create. Cold cells race + bank (lay=il) + serve. */
    struct vfft_plan_s *il2d_row;
    struct vfft_wisdom_s *il2d_rowS;    /* the row plan's PRIVATE store: it races and replays in role, its
                                         * recipe rides on this cell's row as rp_* (il/wisdom/wisdom2_child.h) */
    /* the column chain: stage s has radix il2d_col.R[s] over sub-length
     * il2d_col.L[s] (D = L/R); stages 0..nst-2 are t2c with driver-built
     * d-major record tables (il2d_col.tf fwd / il2d_col.tb conjugated bwd), the
     * last stage is the twiddle-free n1c. nst == 1 = the M1 single-stage
     * tier (identity order along i); nst > 1 leaves i digit-reversed by
     * the chain (the scrambled contract; natural = M4 rho tables). */
    /* THE COLUMN-AXIS PASS (2026-09-06): chain, tables, banded walk, natural
     * redirection, Bluestein, column-MT verdict — il2d_col.h. The design notes
     * below describe its fields by that name. */
    vfft_ilcol_t il2d_col;
    /* banded walk (the cascade's tcut mapped to 2D — zturn.h §TILING AXIS):
     * il2d_col.wl = band width in ROWS (0 = unbanded); il2d_col.cut = DERIVED
     * (stages cut..nst-1 run depth-first per band — the suffix whose
     * L_s | wl; wide prefix stages run first); il2d_col.tfuse folds the ROW
     * PASS per band (the terminator analog). F0 law: banding changes only
     * loop order + base pointers — output memcmp-identical to unbanded. */
    /* row route (2026-09-23): 0 = the in-place NATURAL child, one door walk per
     * row; 2 = the BATCHED rows: ONE call of the row kernel at radix N2 over a
     * run of rows (vfft_il_row_fn: row / rowswap / n1ccs, the winner of the
     * 2026-11-08 race per radix; no per-row door, no per-row prologue) -- bound
     * whenever the radix has the pair; 3 = the batched TWO-PASS rows (below). The axis
     * race decides which route serves, the verdict banks as ro=0|2|3 on the
     * cell's row (_il2d_ro_of); VFFT_IL2D_ROWOOP=2|3 pins one for a probe. The
     * out-of-place row child + row scratch + copy-back (the old route 1) is
     * DELETED: it never won beside the batched routes, and the in-place K=1
     * tier serves every N2 (its last candidate is the prime engine), so no
     * forced path remains. Stateless kernels: every MT worker shares them. */
    int il2d_rowb;                 /* route 2 serving */
    vfft_il2p_fn il2d_rowb_f, il2d_rowb_b; /* the ROW kernel pair at radix N2 (vfft_il_row_fn: row / rowswap /
                                            * n1ccs, the 2026-11-08 race's winner), or NULL -- the plain row
                                            * passes (route 2, the skewed pass's rows) */
    vfft_il2p_fn il2d_rowt_f, il2d_rowt_b; /* the TURN route's row kernel: the n1ccs pair (its turned stores,
                                            * OLs = the scratch pitch, OGs = 1), or NULL */
    /* 3 = the BATCHED TWO-PASS rows (2026-09-23): the row child's own two-pass
     * factorization (R1 x R2, its bound kernel forms) through the ROW-LOOP twins
     * of its four stage kernels (n1t leaf, t2 mid; t2t + n1 backward) -- per
     * chunk of VFFT_IL2D_RB2_CHUNK rows one call per stage, staged through a
     * per-worker contiguous scratch (rows at pitch N2). The twins' ABI: count =
     * rows x Ls lanes, Gs = the input row pitch, OGs = the output row pitch.
     * Bound at create when the child is a two-pass plan whose kernels all have
     * twins (_il2d_rowloop_twin); the race / the banked ro=3 / the env pin
     * decide whether it serves. */
    int il2d_rowb2;
    vfft_il2p_fn il2d_rowb2_leaf_f, il2d_rowb2_mid_f, il2d_rowb2_t2t_b, il2d_rowb2_n1_b;
    vfft_real *il2d_rowb2_scr;        /* T slots x CHUNK rows x 2*N2 doubles */
    int il2d_rowb2_ch;             /* the TILE: rows per stage call, from the raced rbk= (KB of scratch) */
    /* the TURN route (2026-09-23): the whole plane through the 1D engine, no
     * column chain. The batched mono row kernel stores its row DFTs
     * TRANSPOSED (OLs = N1, OGs = 1) into the N2 x N1 scratch; the N2 long
     * columns run as rows of that scratch through the in-place K=1 natural
     * plan at N1 (the door's own banked 1D verdict); one back-turn writes the
     * plane. The narrow tall planes spent 95% of their time in a chain over
     * one lane pair. NATURAL cells whose N2 has the n1ccs pair; an arm of the
     * axis race (no band, no tile), banked turn=1, replayed. Threaded since
     * 2026-09-24: the turned rows over row slabs, the scratch rows through
     * worker t's clone of the N1 plan, the back-turn over row slabs (cmt). */
    int il2d_turn;
    struct vfft_plan_s *il2d_turn_plan; /* the in-place K=1 natural plan at N1 */
    struct vfft_wisdom_s *il2d_turnS;   /* its private store: turn_* on this cell's row */
    vfft_real *il2d_turn_scr;              /* the N2 x P plane, P = N1 + 8 complex (the skewed pitch) */
    struct vfft_plan_s **il2d_turnw;    /* the threaded turn: clones of il2d_turn_plan, T-1 slots */
    int il2d_turnw_n;
    /* the SKEWED column pass (csk, 2026-09-23): a single-stage column chain
     * writes its output into a private scratch at pitch N2 + 8 instead of the
     * destination plane, and the row pass reads the scratch and writes the
     * plane -- the rows are the move, no copy. R store streams a multiple of
     * 4 KB apart thrashed one L1 set (radix 16 at 4096 lanes: 1.115 -> 0.453
     * ns/pt with only the output skewed; the loads survive it). Rows out of
     * place: the batched kernels natively, the per-row route through the
     * out-of-place K=1 plan at N2. nst == 1 chains; an arm of the axis race
     * crossed with the row routes, banked csk=1, replayed. Threaded since
     * 2026-09-24: the column stage over 16-lane column blocks, the rows over
     * row slabs (route 0 through worker t's clone of the OOP row plan). */
    int il2d_csk;
    vfft_real *il2d_csk_scr;               /* the N1 x (N2 + 8) plane */
    struct vfft_plan_s *il2d_csk_row;   /* the OOP K=1 natural plan at N2: the per-row route from the scratch */
    struct vfft_wisdom_s *il2d_cskS;    /* its private store: csk_* on this cell's row */
    struct vfft_plan_s **il2d_cskw;     /* the threaded csk rows on route 0: clones of il2d_csk_row, T-1 slots */
    int il2d_cskw_n;
    vfft_il2p_fn il2d_csk_f, il2d_csk_b; /* the route's own single column stage: the n1c pair at radix N1 */
    /* ── THE ROWS-FIRST WALK (2026-11-24): a natural chain plan at one thread runs its rows FIRST, source ->
     * destination (the batched kernels natively, the per-row route through the out-of-place K=1 plan above; an
     * in-place plan its row child), then the column chain IN PLACE on the destination, strip by strip of il2d_rfw
     * columns through the dense strip scratch (il2d_col.natsscr[0]). 0 = off: the walk the axes name. An arm of the
     * one-thread create's last race, on the whole transform against the walk the axis race crowned, banked rfw=
     * (il2d_tier.h, _il2d_rfw_race_1t; the evidence at policy_il.h, vfft_policy_il2d_rowsfirst_widths). */
    int il2d_rfw;
    /* the staged natural leaf's finished rows go to the plane THROUGH the cache (1) or past it (0, the streamed
     * store): 1 where the walk's three planes fit the L2 or the plane's input and output take less than half the L3
     * (policy_il.h, vfft_policy_il2d_rows_cached: the measurements); set at create with the staging */
    int il2d_rows_cached;
    /* ── c2c MT (INC-C, docs/design/il2d_real_mt.md ported): per-worker
     * row state. The serving row path is ONE shared child -- two
     * concurrent bands would interleave plan state
     * and produce garbage, so worker t>0 gets clone slot t-1, verified
     * route-equivalent at build (_tc_clone_equiv). Worker 0 (the
     * caller) keeps the primary child/scratch. roww_n == 0 => MT
     * declines (the engagement counter shows it). */
    struct vfft_plan_s **il2d_roww; /* clone row children, T-1 slots */
    int il2d_roww_n;
    /* the K=1 FOUR-STEP's inter-pass twiddle (oop/k1_fourstep.h, 2026-09-15):
     * per row POSITION p a two-level record [coarse C[a] (N2/B)][fine F[b] (B)],
     * w(k1(p), n2) = C[a]*F[b] for n2 = a*B + b. Non-NULL only on a 2D child
     * the four-step owns: _il2d_row_exec then multiplies the row before the
     * row plan (forward) / after it with the conjugate (backward), and every
     * backward walk runs its rows BEFORE any column stage. NULL = the plain
     * 2D transform, bitwise its standing. */
    const vfft_real *il2d_fs_tw;
    int il2d_fs_B;
    /* staged band route (§10b): copy each band into scratch at il2d_col.pitch
     * (skew-selected so every suffix-stage leg stride and the leaf stride
     * are non-0 mod 4096 — the priced 2.4-3x aliasing cure), run the
     * suffix + rows there, copy back. Requires il2d_col.wl > 0. */
    /* native IL 2D REAL tier (docs/roadmap/fft2d_real_il_design.md): the
     * same il2d_* chain machinery over hp1 = N2/2+1 columns; il2d_row =
     * the TC K=N1 batched zr2c row door (one plan, one dispatch per
     * plane). il2d_rscr = the OOP c2r column-inverse plane (§2.6
     * input-preserving contract), 2*N1*hp1 doubles; NULL for r2c.
     * wl/tfuse/rowoop/staged stay 0 for real — the Hermitian fold does
     * not commute with the column stages (§2.5), rows sit OUTSIDE any
     * banded walk. */
    vfft_real *il2d_rscr;
    /* THE REAL TIER'S ROW ENGINE, by the plan's direction (il/rank2/
     * il2d_real_plan.h): the row pass's own plan, picked by the create's row
     * race in the row role and banked on the 2D real row (rx= / rxs=; a c2r
     * plan's rx_c2r= / rxs_c2r=). il2d_rx_lm = the rows kernel (r2zr: the
     * whole pass in one call; its backward for c2r); il2d_rx_eng = a real
     * engine's handle run per row (its backward for c2r), built by the
     * door's builders from the row's token (owned). Both NULL = the row route above (the door). il2d_rx_stk = the
     * row pass's stack state 0..3 (the aligned entry; -1 = entered
     * directly, its four states tied). il2d_rx_on = the row
     * plan is bound: the pass enters through the aligned entry, the door
     * included. Under T > 1 (the thread guard lifted 2026-10-06) the pass
     * threads by ROW RANGES: the rows kernel over each worker's rows, an
     * engine through that worker's clone (il2d_rxw[t-1], the same token
     * replayed from il2d_rxS); the door route threads as the door's batch
     * does. The verdict lands on the T row. */
    int il2d_rx_on;
    void (*il2d_rx_lm)(const vfft_real *, const vfft_real *, vfft_real *, vfft_real *, const vfft_real *, const vfft_real *,
                       size_t, size_t, size_t, size_t, size_t);
    struct vfft_plan_s *il2d_rx_eng;
    struct vfft_plan_s **il2d_rxw;      /* the row engine's WORKER CLONES (T-1 slots, il2d_real_plan.h): NULL
                                         * under one thread, for the rows kernel, or the door route */
    int il2d_rxw_n;
    int il2d_rx_w1;                     /* 1: under T > 1 the row pass runs on one thread (rxw=1, the race's
                                         * serial twin): the rows kernel's rows, or an engine without clones */
    int il2d_rx_stk;
    struct vfft_wisdom_s *il2d_rxS;     /* the row engines' PRIVATE store: a zr2c engine's child recipe
                                         * rides on the real row as rx_* (il/wisdom/wisdom2_child.h) */
    /* THE REAL TIER'S COLUMN PLAN, by the plan's direction
     * (il2d_real_plan.h): the serial column pass, raced on the cell's own
     * column pass (a c2r plan: its reverse pass) and banked cx= / cxs= (c2r:
     * cx_c2r= / cxs_c2r=) on the 2D real row. il2d_cx_on = bound. The form:
     * il2d_cx_leaf = the whole pass as ONE kernel call (the N1-point blocked
     * column leaf -- its backward for c2r -- or a one-stage chain's own
     * kernel); NULL = the chain, its natural leaf
     * staged (il2d_cx_st = 1) or at its natural stride (0). The stack state:
     * il2d_cx_stk, one for the pass (0..3 through the aligned entry, -1 =
     * entered directly); or, il2d_cx_perk set, il2d_cx_ks[s] per chain stage,
     * each stage under its own entry. */
    int il2d_cx_on, il2d_cx_st, il2d_cx_stk, il2d_cx_perk;
    signed char il2d_cx_ks[8];
    void (*il2d_cx_leaf)(const vfft_real *, const vfft_real *, vfft_real *, vfft_real *, const vfft_real *, const vfft_real *,
                         size_t, size_t, size_t, size_t, size_t);
    /* THE DESTROYING C2R COLUMN PLAN (il2d_real_plan.h; the request's
     * destroy_input permission, the law in policy_il.h): il2d_cxd_on = the
     * reverse column pass runs IN PLACE on the caller's CCE plane as one
     * kernel call (il2d_cxd_leaf: the one-stage chain's backward kernel, or a
     * backward one-kernel leaf) at the stack state il2d_cxd_stk (0..3 through
     * the aligned entry, -1 = entered directly), and the row pass reads that
     * plane; the column-inverse plane is not touched. Raced against the
     * scratch form per cell on the whole transform, banked cxd_c2r= /
     * cxds_c2r= on the 2D real row (cxd_c2r=off: the scratch form won). */
    int il2d_cxd_on, il2d_cxd_stk;
    void (*il2d_cxd_leaf)(const vfft_real *, const vfft_real *, vfft_real *, vfft_real *, const vfft_real *, const vfft_real *,
                          size_t, size_t, size_t, size_t, size_t);
    /* C2R'S COLUMN PASS ON THE CALLER'S PLANE (policy_il.h, 2026-12-02): 1 = the request lets the plan overwrite
     * its input (in place, or the destroy_input permission) and the plan runs on T > 1 threads, its column pass no
     * prime-column route: the reverse column pass lands on the caller's CCE plane and the rows read it there, the
     * column-inverse plane neither written nor read back (in place never beside the rows kernel, il2d_tier.h
     * _il2d_cip_on). Always on where the law admits it, no race. */
    int il2d_cip;
    /* il2d_col.colmt: INC-3: the RACED column-MT verdict for this cell
                      * (1 = thread the column pass, 0 = serial). Never a
                      * structural default — at 512x32 (hp1=17, so the
                      * strip arm over 17 columns) threading the columns
                      * MEASURED SLOWER, and the race banks that "no"
                      * exactly as it banks a "yes". */
    int il2d_oddn2;  /* ODD N2 (2026-08-27): rows ride a K=1 c2c child
                      * (il2d_row) — promote/extend + transform + take,
                      * fft2d_real_il.h primitives. hp1 = (N2+1)/2; the
                      * column machinery is count-agnostic so everything
                      * past the rows is the even path unchanged. */
    vfft_real *il2d_orbuf; /* 2 x 2*N2 doubles: the odd row's in/out pair */
    /* ── THE REAL AXIS ON N1 (2026-10-07, il/rank2/il2d_real_axis.h): a whole-plan
     * FORM of the r2c plan at an even N1 and an odd N2 -- row pairs packed into
     * one complex row (il2d_rax_W, N1/2 x N2), the c2c column chain at N1/2
     * (il2d_rax_col, scrambled, in place), the fold across columns into the
     * N1/2+1 real column spectra (il2d_rax_A), the c2c(N2) batch over those
     * rows (il2d_rax_row, into il2d_rax_T), the CCE rows and their mirrors
     * written out. Raced against the standard walk on the whole transform,
     * banked raxis=n1|n2 on the real row; the children in role under rax_*
     * (the chain) and raxr_* (the batch). il2d_rax_on = the form serves. */
    /* ── THE FUSED WALK (2026-10-07, il/rank2/il2d_real_fuse.h): the r2c rows
     * fused into column stage 0 digit by digit through a dense staging of R0
     * rows (il2d_tf_stg, pitch il2d_tf_P), the suffix and the natural leaf per
     * stage-0 sub-problem; raced against the standard walk, banked tf=1|0 on
     * the real row. il2d_tf_on = the form serves. */
    int il2d_tf_on;
    vfft_real *il2d_tf_stg;
    size_t il2d_tf_P;
    /* ── THE PITCH FORMS (2026-10-07, il/rank2/il2d_real_pitch.h). il2d_rscr_P =
     * the c2r column-inverse plane's pitch in complex: hp1, or hp1 + d off the
     * 4K-aliasing pitch (raced, cxp_c2r=d; the plane is allocated at hp1 + 3).
     * il2d_rcsk_* = the r2c one-kernel column pass on a SKEWED private plane
     * (N1 x il2d_rcsk_P): the rows land there, the kernel runs in place there,
     * the rows are copied out to the caller's plane (raced, csk=1|0). */
    size_t il2d_rscr_P;
    /* ── IN PLACE (2026-10-08, docs/roadmap/real_inplace_design.md). il2d_ip = the
     * real plan is in place: ONE padded plane holds the real rows (pitch
     * 2 il2d_ipP doubles) and the CCE rows (pitch il2d_ipP complex): 1 = the
     * caller's buffer at hp1 (FFTW's layout, door 1), 2 = the plan's own plane
     * off hp1 (door 2, the cell's pitch twin: its own _p verdicts). 0 = out of
     * place: the real plane at pitch N2, the CCE plane at hp1. */
    int il2d_ip;
    size_t il2d_ipP;
    vfft_real *own_plane;            /* door 2 (owned_buffers = 1): the plan's own padded plane, both roles */
    size_t own_pitch;             /* its row pitch in doubles (vfft_plan_stride) */
    int il2d_rcsk_on;
    vfft_real *il2d_rcsk_scr;
    size_t il2d_rcsk_P;
    int il2d_rax_on, il2d_rax_M;
    vfft_real *il2d_rax_W, *il2d_rax_A, *il2d_rax_T, *il2d_rax_tw;
    int *il2d_rax_perm;                 /* natural row k -> the scrambled pass's row; NULL = natural */
    vfft_ilcol_t il2d_rax_col;
    struct vfft_wisdom_s *il2d_raxS;
    struct vfft_plan_s *il2d_rax_row;
    struct vfft_wisdom_s *il2d_rax_rowS;
    /* ── ODD/PRIME N1 c2c (2026-08-27): the COLUMN-AXIS BLUESTEIN.
     * When N1 has no native chain, the column transform runs as a
     * chirp convolution at M = next pow2 >= 2*N1-1, riding the SHIPPED
     * pow2 chain machinery over an M x N2 scratch plane: modulate rows
     * by the chirp, fwd chain, pointwise multiply by the kernel (built
     * at create through the SAME chain => comb order matches), bwd
     * chain consumes the comb, demodulate. n1 comes out NATURAL. Zero
     * new codelets. The odd t2c/n1c EMISSION (the corpus has the odd
     * DFT bodies, radix 3..27 — the column kind was never emitted) is
     * the future raced arm for smooth-odd N1. il2d_col.blu = M (0 = off);
     * il2d_col.R/L/f/b/tf/tb hold the M-chain. */
    /* ── NATURAL n1 (2026-08-27, "M4-lite"): the leaf-only pitch
     * theorem (n1c loads legs at Ls, stores at OLs, independent —
     * verified in the emitted body) makes natural output a DRIVER
     * redirection: the leaf call for block b writes its R rows at
     * out-base perm[b*R] with OLs = (N1/R)*pitch — natural n1, zero
     * new codelets, any chain (pow2 AND odd). bwd mirrors on the
     * SOURCE side (the leaf runs first in the reversed chain and
     * gathers its legs from natural positions via Ls). il2d_col.natperm =
     * the scr->nat table, block-affine by construction (asserted at
     * create: perm[bR+r] == perm[bR] + r*(N1/R) — a wrong digit
     * convention fails the create, never serves silently). Natural
     * cells race the band axes like scrambled ones (2026-09-05: the
     * NATURAL BANDED walk in vfft_execute.h — suffix stages per band on
     * the pre-leaf scratch, the band's leaf blocks scattered, the
     * scattered rows transformed while hot; wl / cut / tfuse / rowoop
     * banked on the ord=nat row) and race the natural x MT partitions.
     * Single-stage cells stay natural-native as before; blu cells are
     * natural BY CONSTRUCTION and now accept the order. */
    /* il2d_col.natarm: natural x MT partition, RACED at create: 0 = the
                      * matched arm (digit-split prefix + block-range
                      * leaf + row slabs), 1 = column STRIPS (the whole
                      * natural pass over a column range). Plan-local
                      * (banking rides the wisdom wave). */
    /* il2d_col.natscr: 2*N1*rn: the pre-leaf plane — the natural
                          * leaf SCATTERS, so it must never write the
                          * plane it still reads (block b's natural
                          * targets can be block b' > b's unread comb
                          * rows — the clobber the first cut shipped) */
    /* AN OUT-OF-PLACE C2C PLAN CALLED WITH ONE BUFFER (out == in): the executor of that call where
     * the bound one must not take it. The solo kernels are restrict (il_solo_registry.h), so their
     * plan runs the call on the alias-tolerant n1c twins (_k1x_mono_alias, il_execute.h). NULL = the
     * bound executor takes the call as it is: the pair, the chains, ZTURN-T and the four-step see
     * the one buffer and run their in-place form. vfft_execute's lean compare leaves the call of a
     * plan that sets this to its slow path, which runs it (vfft_api.h); a contiguous batch over such
     * a plan, called with one buffer, runs it on every transform (_vfft_il_execute, _tc_mt_tramp). */
    int (*k1_alias)(struct vfft_plan_s *h, vfft_dir_t dir, const vfft_real *zin, vfft_real *zout);
};


#endif /* VFFT_INTERNAL_H */
