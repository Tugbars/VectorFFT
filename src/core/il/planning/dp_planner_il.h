/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/*!
 * @file dp_planner_il.h
 * @brief The planner of the 1D interleaved complex transform: it lists the candidates of a
 *        length, checks each one, times each one, and ranks them.
 *
 * Why every cost is a measurement of a whole plan. The planner never adds up the costs of
 * parts. A stage costs one thing on data that is in the cache and another on data that is
 * not, and that depends on the stages around it, so a sum of the costs of stages does not
 * predict the time of a plan. Each candidate is built as the complete plan that a create
 * would serve, run, and timed.
 *
 * Why there is no recursion. A planner that builds a plan of N from a plan of N / R can
 * remember the cost of the smaller plan, because the smaller plan runs on its own. The
 * engines here cannot be cut that way: each stage of a chain has a kernel for its place (the
 * first stage, the stages between, the last stage), so the rest of a chain after its first
 * stage is not a transform that runs alone at any length. There is no smaller problem to
 * measure. So the planner lists whole candidates, with one lister for each engine
 * (_il_dp_enumerate). The "dp" of the names is kept from a planner that did recurse.
 *
 * Why the order is part of the key. A plan of natural order and a plan of scrambled order
 * compute different functions, so their times are never compared. The order is an input, it
 * is part of the key of the results together with the placement, and no candidate is listed
 * for both. A configuration, in this file, is a length in one order and one placement.
 *
 * Why the check compares with a reference, and never with another candidate. Each candidate
 * is checked against a reference spectrum that is computed here, by code of its own (see The
 * reference spectrum), and read through the candidate's own output order (_il_dp_bin_of).
 * Candidates could be compared with each other only if all wrote the same order, and the
 * plans of scrambled order each write their own. The check is never loosened or skipped for
 * a kind of candidate: a numerically wrong plan could then be recorded as a winner.
 *
 * Candidates are ranked by their forward transform. The kernel forms of the backward
 * transform are chosen in a separate pass, on the winner (_il_dp_race_bwd).
 *
 * In reading order:
 * @verbatim
 *   vfft_il_cand_t, vfft_il_dp_context_t    a candidate; the planner's work area
 *   _il_dp_build, _il_dp_exec_io            build a candidate; run it once
 *   _il_dp_ref_build                        the reference spectrum
 *   _il_dp_bin_of, _il_dp_gate_err          the check of a candidate against it
 *   _il_dp_bench_dir, _il_dp_race_bwd       time a candidate; choose its backward forms
 *   _il_dp_enumerate and its listers        the candidates of each engine
 *   _il_dp_heat, _il_dp_screen              the heats that rank the candidates
 *   vfft_il_dp_plan                         the race for one configuration
 *   vfft_il_dp_emit_wisdom,
 *   vfft_il_dp_plan_and_bank                the winner as a wisdom row
 * @endverbatim
 * Where it sits: vfft.c includes it after the engines. il/rank1/k1_commit.h calls it for a
 * create that found no row, and il/real/zr2c_build.h for the complex child of a real plan.
 */
#ifndef VFFT_DP_PLANNER_IL_H
#define VFFT_DP_PLANNER_IL_H
#include "vfft_prec.h" // vfft_real: double, or float in the float library
#include "common/math/pi.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#include "common/abi/route_ids.h"     // the numbers of the engines, VFFT_K1_IL_*
#include "il_solo_registry.h"         // the one-kernel transforms
#include "il/wisdom/wisdom2_oop_il.h" // the wisdom row of a 1D interleaved transform
#include "il2p.h"                     // the pair and the three-stage chain
#include "il_flatdit.h"               // the flat chain: the engine of lengths with odd factors
#include "il_flatdit_race.h"          // its races of kernel forms and of tile widths
#include "il/planning/chain_search.h" // the measured search for the factorization of a flat chain
#include "common/support/zalloc.h"    // aligned allocation, for the planes of the work area
#include "ztt.h"                      // ZTURN-T
#include "il/planning/zcp_shapes.h"   // ZCP: its plan, and the shapes that a length has
#include "il/rank1/il_flatcp_plan.h"  // FCP: the flat chain of the float library
#include "il_prime.h"                 // the prime engine; after ztt.h, which it uses as an inner transform
#include "cpu_cache.h"                // the cache sizes of this CPU

#include "common/support/race_timing.h" // vfft_now_ns: the clock
// _il_dp_sleep_ms: a sleep of ms milliseconds, for the pause between timings.
#if defined(_WIN32)
#include <windows.h>
static inline void _il_dp_sleep_ms(int ms) { Sleep((DWORD)ms); }
#else
#include <time.h>
static inline void _il_dp_sleep_ms(int ms)
{
    struct timespec ts = { ms / 1000, (long)(ms % 1000) * 1000000L };
    nanosleep(&ts, NULL);
}
#endif

/*! The timing of one candidate (_il_dp_bench_dir). A trial is a number of runs that are timed
 *  together; the number doubles until the fastest trial lasts VFFT_IL_DP_TIME_MIN_NS. The
 *  time of the candidate is its fastest trial of VFFT_IL_DP_TIME_REPEAT, divided by the runs.
 *  A timing ends after VFFT_IL_DP_TIME_LIMIT_NS, whatever its state. */
#define VFFT_IL_DP_TIME_REPEAT   6     //!< the trials of one timing; the fastest counts
#define VFFT_IL_DP_TIME_MIN_NS   2.0e6 //!< the least time of a trial: 2 ms
#define VFFT_IL_DP_TIME_LIMIT_NS 5.0e8 //!< the most time of one timing: about 0.5 s
//! The pause after every timing, in ms: the one constant of common/support/race.h.
#define VFFT_IL_DP_PACE_MS       VFFT_RACE_PACE_MS
#define VFFT_IL_DP_PACE_N_THRESHOLD 8192 //!< no code reads it: the pause follows every timing, at every length

//! The most configurations whose results are remembered.
#define VFFT_IL_DP_CACHE_MAX     512
//! The most candidates remembered for one configuration.
#define VFFT_IL_DP_TOPK_MAX      8
//! The candidates kept for a configuration when remembered results are returned as they stand.
#define VFFT_IL_DP_BEAM_MEASURE  3
//! The candidates kept when remembered results are measured again.
#define VFFT_IL_DP_BEAM_PATIENT  8
//! The most candidates kept for the race at T threads (the fam field of the work area).
#define VFFT_IL_DP_FAM_MAX       256
//! The most tile widths kept for one chain. No code reads it.
#define VFFT_IL_DP_TILE_KEEP     16

/*! The most candidates of one configuration. It stands well above every count that the listers
 *  produce, so that it does not bind. A list that passes it is reported and refuses its
 *  configuration (_il_dp_push, vfft_il_dp_plan), and a refused configuration records nothing:
 *  a list that was cut in silence would give the best of a part. The list stands on the stack
 *  of vfft_il_dp_plan. Count the candidates again after every new choice in a lister: the
 *  count cannot be read off the shape of the loops. */
#ifndef VFFT_IL_DP_MAX_CAND // a test may set it low, to reach the overflow
#define VFFT_IL_DP_MAX_CAND      1024
#endif

/*! The tolerance of the check of a candidate against the reference, relative to the scale of
 *  the spectrum. A correct plan agrees with the reference to within a few rounding errors. The
 *  nearest wrong plans are far off: one twiddle that is wrong in its ninth digit shows several
 *  orders above that, and a wrong output order shows at the scale of the spectrum itself. The
 *  tolerance stands between the two, with a wide margin on both sides. It is never loosened
 *  to let a candidate pass. */
#ifdef VFFT_FLOAT
//! The float library: float candidates against a reference that is computed in long double.
#define VFFT_IL_DP_GATE_TOL      2e-5
#else
#define VFFT_IL_DP_GATE_TOL      1e-12
#endif

/*! The tolerances of the reference's own check, kept apart from the tolerance of a candidate.
 *  The reference is checked against a direct sum at a few bins, and the error of a direct sum
 *  grows with the length, while the error of a candidate does not. One shared constant would
 *  tie the two together: tightening the check of the candidates would make the reference fail
 *  its own check at large lengths, and whole lengths would be refused. */
#ifdef VFFT_FLOAT
#define VFFT_IL_DP_REF_TOL       2e-5 //!< the float library: the reference is stored rounded to float
//! The float library: forward then backward returns the input, to this absolute error.
#define VFFT_IL_DP_RT_TOL        1e-4
#else
#define VFFT_IL_DP_REF_TOL       1e-9
//! Forward then backward returns the input, to this absolute error; the input is of size 1.
#define VFFT_IL_DP_RT_TOL        1e-11
#endif
#define VFFT_IL_DP_REF_PROBES    8 //!< the bins at which the reference is checked

//! The order of the output.
typedef enum
{
    VFFT_IL_ORD_NATURAL   = 1, //!< the natural order of the bins
    VFFT_IL_ORD_SCRAMBLED = 2  //!< scrambled order: each engine writes its own
} vfft_il_order_t;

/*! One candidate: an engine, its factorization and its kernel forms, which is all that is
 *  needed to build the plan. cost_ns is always the measured time of this whole plan. 1e18
 *  marks a candidate that is not legal, that could not be built, or that failed the check. */
typedef struct
{
    int    route;                  //!< the engine, a VFFT_K1_IL_* value
    int    R1, R2;                 //!< the pair, the three-stage chain and the four-step: the factors; else 0
    int    c3_A, c3_B;             //!< the three-stage chain: R1 = A x B, its two middle radices
    int    il_fl[VFFT_ILFD_MAX_K]; //!< the flat chain and FCP: the radices, the first stage first
    int    il_fl_n;                //!< the flat chain and FCP: the number of stages; else 0
    int    il_scr;                 //!< the flat chain, ZTURN-T, the four-step: 1 for the candidate of scrambled order
    char   il_flf[24];             //!< the flat chain: the kernel form of each stage, as measured; empty until then
    //! The flat chain, ZTURN-T and FCP: the measured tile width in complex elements; 0 for no tiles.
    int    il_tw;
    int    il_group;               //!< FCP: the group of tiles, in complex elements; 0 for none
    int    il_row;                 //!< FCP in two parts: its row, in complex elements; 0 for the plain chain
    int    il_turned;              //!< FCP in two parts: 1 with turned rows
    int    il_T;                   //!< FCP in two parts: the threads of its plan; 0 for one
    /*! The flat chain with a Rader stage: the inner chain at p - 1 (il_rd_n radices) and the width
     *  of its window (il_rdw); 0 until measured. */
    int    il_rd[8];
    int    il_rd_n, il_rdw;
    int    il_zt[7];               //!< ZTURN-T: the chain of radices
    int    il_zt_n;                //!< ZTURN-T: the number of stages; else 0
    vfft_zcp_shape_t il_zc;        //!< ZCP: its form, its chain and its blocks; nf 0 for the other engines
    /*! The kernel forms. A kernel exists in several forms, plain and blocked, and which is
     *  fastest has to be measured. The pair packs one form code for each of its two kernels
     *  (VFFT_IL_KV_PACK, il/rank1/il2p.h), the three-stage chain three (VFFT_IL_C3KV_PACK).
     *  For the one-kernel transform it is the form of that kernel. For the four-step, 1 is
     *  the super-band form. 0 keeps the forms that the create installs. Without this field
     *  no candidate would ever run the blocked kernels. */
    int    il_kv;
    /*! The same for the backward transform, in the same code. It is measured in a pass of its
     *  own (_il_dp_race_bwd) and not in every combination with il_kv. The two directions are
     *  kept apart and never added: a plan inside a real transform runs one direction only, so
     *  a sum of both times would rank by a cost that no caller pays, and the fastest forms of
     *  the two directions differ. 0 keeps the forms that the create installs. */
    int    il_bkv;
    /*! The time of the backward transform alone with the forms of il_bkv, in nanoseconds. It
     *  is recorded as a metric of its own and never mixed with cost_ns: the store refuses to
     *  compare times of different metrics. */
    double il_bkv_ns;
    //! 1 when the backward forms were measured: an il_bkv of 0 then says that the defaults won.
    int    il_bkv_raced;
    double cost_ns;                //!< the time of one forward transform, in nanoseconds
} vfft_il_cand_t;

//! The remembered result of one configuration: its best candidates, the fastest first.
typedef struct
{
    int            N;
    int            ord;
    int            inplace;  //!< the placement: part of the key
    int            role_key; //!< the role it was measured in; 0 for the transform itself
    int            n_top;
    vfft_il_cand_t top[VFFT_IL_DP_TOPK_MAX];
} vfft_il_dp_entry_t;

//! Puts the shape of ZCP into the fields of a row.
static inline void _zcp_to_row(vfft_oop_il_entry_t *e, const vfft_zcp_shape_t *z)
{
    int s;
    for (s = 0; s < z->nf; s++) e->il_zc[s] = z->chain[s];
    e->il_zc_n = z->nf;
    e->il_line = z->line;
    e->il_tw = z->tile;
    e->il_group = z->group;
}
//! Reads it back; nf is 0 when the row has none. Nothing is checked here: the create refuses what cannot run.
static inline void _zcp_of_row(vfft_zcp_shape_t *z, const vfft_oop_il_entry_t *e)
{
    int s;
    memset(z, 0, sizeof *z);
    if (e->il_zc_n < 1 || e->il_zc_n > VFFT_ZCP_MAX_NF) return;
    z->nf = e->il_zc_n;
    for (s = 0; s < z->nf; s++) z->chain[s] = e->il_zc[s];
    z->line = e->il_line;
    z->tile = e->il_tw;
    z->group = e->il_group;
}
//! Reads the shape of FCP from a row; nf is 0 when the row has none. The create refuses what cannot run.
static inline void _fcp_of_row(vfft_fcp_shape_t *z, const vfft_oop_il_entry_t *e)
{
    memset(z, 0, sizeof *z);
    if (e->il_fl_n < 1 || e->il_fl_n > VFFT_FCP_MAX_NF) return;
    z->nf = e->il_fl_n;
    memcpy(z->chain, e->il_fl, sizeof(int) * (size_t)z->nf);
    z->tile = e->il_tw;
    z->group = e->il_group;
    z->row = e->il_line;
    z->turned = e->il_turn;
}
//! Reads it from a candidate.
static inline void _fcp_of_cand(vfft_fcp_shape_t *z, const vfft_il_cand_t *c)
{
    memset(z, 0, sizeof *z);
    z->nf = c->il_fl_n;
    memcpy(z->chain, c->il_fl, sizeof(int) * (size_t)z->nf);
    z->tile = c->il_tw;
    z->group = c->il_group;
    z->row = c->il_row;
    z->turned = c->il_turned;
}
//! Puts a candidate of FCP into the fields of a row.
static inline void _fcp_to_row(vfft_oop_il_entry_t *e, const vfft_il_cand_t *c)
{
    memcpy(e->il_fl, c->il_fl, sizeof e->il_fl);
    e->il_fl_n = c->il_fl_n;
    e->il_tw = c->il_tw;
    e->il_group = c->il_group;
    e->il_line = c->il_row;
    e->il_turn = c->il_turned;
}

struct _il_dp_built_s; //!< a built candidate; defined below
/*!
 * @brief The planner's work area: the planes it measures on, the reference spectrum, and the
 *        results it remembers.
 *
 * The caller owns it and keeps it from one create to the next. Its planes are then allocated
 * once, and a configuration that was measured in this process is not measured a second time.
 */
typedef struct
{
    //! The remembered results, by configuration.
    vfft_il_dp_entry_t entries[VFFT_IL_DP_CACHE_MAX];
    int    count;

    /*! The planes, each of 2 x max_N elements, real and imaginary parts interleaved. z_orig is
     *  the input, and is not written after it is filled. z_in is filled from it before every
     *  trial. z_out is the destination. z_ref is the reference spectrum of z_orig in natural
     *  order (_il_dp_ref_build); it is never the output of a candidate. */
    vfft_real *z_orig, *z_in, *z_out, *z_ref;
    size_t  buf_total; //!< in elements: 2 x max_N
    int     max_N;

    /*! The length whose reference z_ref holds (0 for none), and the scale of that spectrum:
     *  the largest |re| + |im|. The key is the length alone. The reference is the function
     *  and not a plan, so both orders share it. */
    int     ref_N;
    double  ref_scale;

    /*! The two ways to treat a remembered result. With believe_cached_cost set
     *  (vfft_il_dp_set_measure), a configuration that is remembered returns its result. Without
     *  (vfft_il_dp_set_patient), its remembered candidates are measured again, so that a
     *  candidate that noise ranked too low can rise. */
    int believe_cached_cost;
    int beam;

    /*! The placement of the configuration that is planned. 1: every candidate runs in place,
     *  from z_in to z_in, as the in-place create will run the winner. The check and the
     *  backward pass then read that buffer, and the timing loop restores the input every 32
     *  runs. The result is recorded on the in-place row. vfft_il_dp_plan_and_bank sets it from
     *  the request. It is part of the key of the remembered results. */
    int inplace;

    /*! The role. A plan that will run inside another plan (the complex child of a real
     *  transform) is timed as it will run there. role_run runs the candidate between the
     *  passes of the outer plan, from z_in, in the placement of the configuration, and the
     *  race ranks that time. NULL: the candidate is the transform itself. role_bwd: the outer
     *  plan runs the candidate backward (the child of a C2R plan), so the backward transform
     *  is checked and its kernel forms are measured, and the forward forms, which never run,
     *  are not. role_key is part of the key of the remembered results, because one work area
     *  may serve several roles. A race in a role records nothing for the transform itself:
     *  its caller records the result on its own row. */
    int (*role_run)(void *role_ctx, const vfft_il_cand_t *c, const struct _il_dp_built_s *b,
                    vfft_real *zin, vfft_real *zout, int inplace);
    void *role_ctx;
    int role_bwd, role_key;

    /*! The candidates for the race at T threads (_k1_il_t_race, il/rank1/k1_commit.h), kept
     *  from the last race that measured in full. Kept are every candidate that passed of ZTURN-T
     *  and of the flat chain, and every shape of ZCP that can thread, in the order of the heats;
     *  the best of each engine without threaded forms (the three-stage chain, the pair, the
     *  one-kernel transform: their time does not change with T); the best four-step, whose
     *  race at T goes over all of its splits itself; and the best chain of FCP, whose chains for
     *  several threads are searched at T. The one-thread rank must not filter here: a
     *  candidate that is second on one thread can be first on several. One slot for each
     *  order ([0] natural, [1] scrambled), with the key of the remembered results. A pass
     *  that only measures remembered candidates again does not fill it. */
    int fam_N[2], fam_ip[2], fam_role[2], fam_n[2];
    vfft_il_cand_t fam[2][VFFT_IL_DP_FAM_MAX];

    //! Counters: the timings made, and the results taken from memory.
    int n_benchmarks;
    int n_cache_hits;
} vfft_il_dp_context_t;

/*!
 * @name The work area
 *
 * Its planes are allocated apart from it (vfft_il_dp_planes_t) and handed over, so that a
 * create can make sure of its memory before it measures or records anything.
 * @{
 */

/*! The bytes of the four planes of a work area for lengths up to max_N. A refusal for want of
 *  memory names them. */
static inline size_t vfft_il_dp_planes_bytes(int max_N)
{
    return 4u * (size_t)max_N * 2u * sizeof(vfft_real);
}

/*! The four planes, held apart from a work area until one takes them. A create takes its
 *  planes before it prepares, measures or records anything, and without touching the work
 *  area, which the creates nested in it still use (_k1_il_plan_race, il/rank1/k1_commit.h). */
typedef struct
{
    vfft_real *z[4]; //!< z_orig, z_in, z_out, z_ref, in that order
    int max_N;       //!< 0: nothing is held
} vfft_il_dp_planes_t;

//! Frees held planes.
static void vfft_il_dp_planes_free(vfft_il_dp_planes_t *h)
{
    for (int i = 0; i < 4; i++)
        vfft_aligned_free(h->z[i]);
    memset(h, 0, sizeof(*h));
}

//! Allocates the four planes. Returns 0, or -1 when out of memory: nothing is then held.
static int vfft_il_dp_planes_alloc(vfft_il_dp_planes_t *h, int max_N)
{
    const size_t bytes = (size_t)max_N * 2u * sizeof(vfft_real); //! interleaved: 2 elements for each point
    memset(h, 0, sizeof(*h));
    for (int i = 0; i < 4; i++)
        if (!(h->z[i] = (vfft_real *)vfft_aligned_alloc(bytes)))
        {
            vfft_il_dp_planes_free(h);
            return -1;
        }
    h->max_N = max_N;
    return 0;
}

//! Starts a work area on the planes that h holds. It takes them: h is left empty.
static void vfft_il_dp_init_held(vfft_il_dp_context_t *ctx, vfft_il_dp_planes_t *h)
{
    memset(ctx, 0, sizeof(*ctx));
    ctx->max_N = h->max_N;
    ctx->buf_total = (size_t)h->max_N * 2u; //! interleaved: 2 elements for each point
    ctx->believe_cached_cost = 1;
    ctx->beam = VFFT_IL_DP_BEAM_MEASURE;
    ctx->z_orig = h->z[0];
    ctx->z_in   = h->z[1];
    ctx->z_out  = h->z[2];
    ctx->z_ref  = h->z[3];
    memset(h, 0, sizeof(*h));

    //! A fixed seed: every run measures on the same data.
    srand(42);
    for (size_t i = 0; i < ctx->buf_total; i++)
        ctx->z_orig[i] = (double)rand() / RAND_MAX - 0.5;
}

/*! Starts a work area with planes of its own. Returns 0, or -1 when out of memory: the work
 *  area is then empty, the caller refuses its create, and the next create starts it again. */
static int vfft_il_dp_init(vfft_il_dp_context_t *ctx, int max_N)
{
    vfft_il_dp_planes_t h;
    if (vfft_il_dp_planes_alloc(&h, max_N) != 0)
    {
        memset(ctx, 0, sizeof(*ctx));
        return -1;
    }
    vfft_il_dp_init_held(ctx, &h);
    return 0;
}

//! Frees a work area.
static void vfft_il_dp_destroy(vfft_il_dp_context_t *ctx)
{
    vfft_aligned_free(ctx->z_orig);
    vfft_aligned_free(ctx->z_in);
    vfft_aligned_free(ctx->z_out);
    vfft_aligned_free(ctx->z_ref);
    memset(ctx, 0, sizeof(*ctx));
}

//! Sets the work area to measure remembered candidates again, and to keep more of them.
static inline void vfft_il_dp_set_patient(vfft_il_dp_context_t *ctx)
{
    ctx->believe_cached_cost = 0;
    ctx->beam = VFFT_IL_DP_BEAM_PATIENT;
}
//! Sets the work area to return remembered results.
static inline void vfft_il_dp_set_measure(vfft_il_dp_context_t *ctx)
{
    ctx->believe_cached_cost = 1;
    ctx->beam = VFFT_IL_DP_BEAM_MEASURE;
}

/*! Finds the remembered result of a configuration. The key is the length, the order, and the
 *  placement and the role that the work area is set to. The order is part of it because the
 *  two orders are different functions, whose results must never share an entry. */
static vfft_il_dp_entry_t *_il_dp_lookup(vfft_il_dp_context_t *ctx, int N, int ord)
{
    for (int i = 0; i < ctx->count; i++)
        if (ctx->entries[i].N == N && ctx->entries[i].ord == ord &&
            ctx->entries[i].inplace == ctx->inplace && ctx->entries[i].role_key == ctx->role_key)
            return &ctx->entries[i];
    return NULL;
}

//! Adds an empty entry for a configuration. Returns NULL when the table is full.
static vfft_il_dp_entry_t *_il_dp_insert(vfft_il_dp_context_t *ctx, int N, int ord)
{
    if (ctx->count >= VFFT_IL_DP_CACHE_MAX) return NULL;
    vfft_il_dp_entry_t *e = &ctx->entries[ctx->count++];
    memset(e, 0, sizeof(*e));
    e->N = N;
    e->ord = ord;
    e->inplace = ctx->inplace;
    e->role_key = ctx->role_key;
    return e;
}
/*! Drops the remembered result of a configuration, so that its next race measures in full. The
 *  race at T threads needs the candidates of a full race (_k1_il_t_race,
 *  il/rank1/k1_commit.h). */
static void vfft_il_dp_forget(vfft_il_dp_context_t *ctx, int N, int ord)
{
    int i;
    for (i = 0; i < ctx->count; i++)
        if (ctx->entries[i].N == N && ctx->entries[i].ord == ord && ctx->entries[i].inplace == ctx->inplace &&
            ctx->entries[i].role_key == ctx->role_key)
        {
            ctx->entries[i] = ctx->entries[--ctx->count];
            return;
        }
}

//! @}

/*!
 * @brief Pauses after a timing.
 *
 * Heat changes the speed of a core by a few percent, which is enough to change the winner.
 * The candidates are timed one after another, so a candidate that is timed right after
 * another would start on a hotter core than its rivals. The pause follows every timing, at
 * every length: short transforms are timed fastest, so without it they would run back to
 * back and heat the core most.
 */
static void _il_dp_pace(void)
{
    _il_dp_sleep_ms(VFFT_IL_DP_PACE_MS);
}

/*!
 * @name Building and running one candidate
 * @{
 */

/*! A built candidate: the plan of whichever engine the candidate names. A candidate is built
 *  once, outside the timing loop. Building makes the twiddle tables and the work buffers, and
 *  at short lengths that takes many times longer than one transform: a loop that built inside
 *  would rank the building of tables and not the transforms. */
typedef struct _il_dp_built_s
{
    vfft_il2p_plan_t   *ip;    //!< the pair
    vfft_il3p_plan_t   *i3;    //!< the three-stage chain
    vfft_oop11_fn       mono;  //!< the one-kernel transform
    vfft_oop11_fn       monob; //!< its backward kernel; NULL when the form has none
    vfft_ilfd_plan_t   *ifd;   //!< the flat chain
    vfft_ztt_plan_t    *ztt;   //!< ZTURN-T
    vfft_zcp_plan_t    *zcp;   //!< ZCP
    vfft_fcp_plan_t    *fcp;   //!< FCP
    vfft_k1fs_plan_t   *fs;    //!< the four-step
    vfft_ilprime_plan_t *ilp;  //!< the prime engine: lent by _k1pr_ctx, never freed here
} _il_dp_built_t;
/*! The plan of the prime engine for the race in hand. The prime engine's own choice (its
 *  method and its inner transform) is measured when it is created. A race builds a candidate
 *  three times: for the check, for the forward timing and for the backward timing. Creating
 *  the prime engine each time would measure its inner transform three times, and could record
 *  three different ones. So _k1_il_plan_race (il/rank1/k1_commit.h) creates it once, before
 *  the race, and lends it to every build; without a lent plan, the prime engine stays out. */
static struct { vfft_ilprime_plan_t *plan; int N; } _k1pr_ctx;
//! Destroys the lent plan.
static void _k1pr_release(void)
{
    if (_k1pr_ctx.plan) vfft_ilprime_destroy(_k1pr_ctx.plan);
    _k1pr_ctx.plan = NULL;
    _k1pr_ctx.N = 0;
}
/*! The row order of the last four-step candidate that was built, as a copy. The check reads
 *  the output order of a candidate after the candidate has run and has been freed, and the
 *  order of a four-step lies in its 2D child plan, which is freed with it. */
static int *_il_dp_fs_map = NULL;
static int  _il_dp_fs_map_n1 = 0, _il_dp_fs_map_n2 = 0, _il_dp_fs_map_cap = 0;

/*! Where a candidate writes: z_out, or z_in itself for an in-place configuration. Every engine
 *  here may run with its output on its input: each reads its input through a work buffer, or
 *  with a kernel that allows it, before it writes. The in-place create relies on the same. */
static inline vfft_real *_il_dp_dst(const vfft_il_dp_context_t *ctx)
{
    return ctx->inplace ? ctx->z_in : ctx->z_out;
}

/*!
 * @brief Builds the plan that a candidate describes.
 *
 * The create of each engine decides whether the candidate is legal: which kernels exist,
 * which radices may stand where, whether both directions can be served. The planner repeats
 * none of those rules. A candidate that a create refuses is dropped. A candidate that names a
 * kernel form without a kernel is refused as well, and is never measured with another form
 * in its place: the race would then record a result for a kernel that never ran.
 *
 * @param N        the length
 * @param c        the candidate
 * @param b        receives the plan
 * @param inplace  1 to build for an in-place run
 * @return 0, or -1 when the candidate cannot be built; nothing is then left to free
 */
static int _il_dp_build(int N, const vfft_il_cand_t *c, _il_dp_built_t *b, int inplace)
{
    memset(b, 0, sizeof(*b));
    if (c->route == VFFT_K1_IL_2P_PURE)
    {
        b->ip = vfft_il2p_create(N, c->R1, c->R2);
        if (!b->ip) return -1;
        /* A nonzero il_kv replaces the forms that the create installed, so that the planner
         * measures exactly what a row with these forms would serve. A form without a kernel
         * refuses the candidate, in either direction. */
        if (vfft_il2p_apply_kv_forms(b->ip, c->il_kv) != 0 || vfft_il2p_apply_kv_forms_bwd(b->ip, c->il_bkv) != 0)
        {
            vfft_il2p_destroy(b->ip);
            b->ip = NULL;
            return -1;
        }
        return 0;
    }
    if (c->route == VFFT_K1_IL_CHAIN3)
    {
        //! vfft_il3p_create holds the rules of the three-stage chain; NULL drops the candidate.
        b->i3 = vfft_il3p_create(N, c->R2, c->c3_A, c->c3_B);
        if (!b->i3) return -1;
        if (vfft_il3p_apply_kv_forms(b->i3, c->il_kv) != 0 || vfft_il3p_apply_kv_forms_bwd(b->i3, c->il_bkv) != 0)
        {
            vfft_il3p_destroy(b->i3);
            b->i3 = NULL;
            return -1;
        }
        return 0;
    }
    if (c->route == VFFT_K1_IL_FLAT)
    {
        /* vfft_ilfd_create_chain holds the rules of the flat chain. A plan without its backward
         * transform is refused: one plan serves both directions. */
        b->ifd = vfft_ilfd_create_chain(N, c->il_fl, c->il_fl_n);
        if (!b->ifd) return -1;
        b->ifd->scr = c->il_scr; //! set before the forms: the kernels of the last stage depend on the order
        vfft_ilfd_bind(b->ifd);
        if (!b->ifd->bwd_ok || (c->il_scr && !b->ifd->scr_ok) ||
            (c->il_flf[0] && !vfft_ilfd_apply_forms(b->ifd, c->il_flf)) ||
            (c->il_tw > 0 && !vfft_ilfd_apply_tw(b->ifd, c->il_tw)))
        { vfft_ilfd_destroy(b->ifd); b->ifd = NULL; return -1; }
        //! The inner transform and the window of the Rader stage, as the candidate names them.
        if (c->il_rd_n > 0 && b->ifd->has_rd)
        {
            int rs = 0;
            if (!vfft_ilrd_get_inner(b->ifd, &rs, NULL, NULL, NULL) ||
                !vfft_ilrd_set_inner(b->ifd, rs, c->il_rd, c->il_rd_n, (size_t)(c->il_rdw > 0 ? c->il_rdw : 0)))
            { vfft_ilfd_destroy(b->ifd); b->ifd = NULL; return -1; }
        }
        return 0;
    }
    if (c->route == VFFT_K1_IL_ZTT)
    {
        /* vfft_ztt_create_chain_ord holds the rules of ZTURN-T. il_scr selects the plain
         * schedule, which writes scrambled order: a plan has one order for its whole life. */
        b->ztt = vfft_ztt_create_chain_ord(N, c->il_zt, c->il_zt_n, c->il_scr);
        if (!b->ztt) return -1;
        if (c->il_tw > 0 && !vfft_ztt_set_tile(b->ztt, (size_t)c->il_tw))
        { vfft_ztt_destroy(b->ztt); b->ztt = NULL; return -1; }
        vfft_ztt_bind(b->ztt, inplace); //! in place: the drivers that work on one plane
        return 0;
    }
    if (c->route == VFFT_K1_IL_ZCP)
    {
        /* vfft_zcp_plan_create holds the rules of ZCP. One thread here; the race at T threads
         * builds the threaded plan itself (_k1t_build). */
        b->zcp = vfft_zcp_plan_create(N, &c->il_zc, 1, inplace);
        return b->zcp ? 0 : -1;
    }
    if (c->route == VFFT_K1_IL_FCP)
    {
        /* vfft_fcp_plan_create holds the rules of FCP. One plan serves both placements. A candidate for
         * several threads names them. */
        vfft_fcp_shape_t z;
        _fcp_of_cand(&z, c);
        b->fcp = vfft_fcp_plan_create(N, &z, c->il_T > 1 ? c->il_T : 1);
        return b->fcp ? 0 : -1;
    }
    /* vfft_k1fs_create holds the rules of the four-step and creates its 2D child plan, in the
     * store that the caller of the race prepared (_k1fs_ctx), for one thread. */
    if (c->route == VFFT_K1_IL_FS)
    {
        b->fs = vfft_k1fs_create(N, c->R1, c->R2, c->il_scr, _k1fs_ctx.W, _k1fs_ctx.cfg, inplace, 1,
                                 c->il_kv, c->il_zt, c->il_zt_n);
        if (!b->fs) return -1;
        //! The row order is copied for the check, which runs after this plan is freed.
        if (_il_dp_fs_map_cap < b->fs->N1)
        {
            int *m = (int *)vfft_plain_realloc(_il_dp_fs_map, (size_t)b->fs->N1 * sizeof(int));
            if (!m) { vfft_k1fs_destroy(b->fs); b->fs = NULL; return -1; }
            _il_dp_fs_map = m; _il_dp_fs_map_cap = b->fs->N1;
        }
        memcpy(_il_dp_fs_map, b->fs->k1_of_p, (size_t)b->fs->N1 * sizeof(int));
        _il_dp_fs_map_n1 = b->fs->N1; _il_dp_fs_map_n2 = b->fs->N2;
        return 0;
    }
    /* The prime engine: the lent plan, or no candidate. It may run with its output on its
     * input, so one plan serves both placements. */
    if (c->route == VFFT_K1_IL_PRIME)
    {
        if (!_k1pr_ctx.plan || _k1pr_ctx.N != N) return -1;
        b->ilp = _k1pr_ctx.plan;
        return 0;
    }
    /* The one-kernel transform. il_kv is its form. In place, the kernel must allow its output
     * on its input: the form's own in-place kernel, or no candidate. */
    if (c->route == VFFT_K1_IL_MONO)
    {
        b->mono = inplace ? vfft_k1_mono_il_ip_own_fn(N, c->il_kv, 0)
                          : vfft_k1_mono_il_form_fn(N, c->il_kv, 0);
        b->monob = inplace ? vfft_k1_mono_il_ip_own_fn(N, c->il_kv, 1)
                           : vfft_k1_mono_il_form_fn(N, c->il_kv, 1);
        return (b->mono && b->monob) ? 0 : -1;
    }
    return -1; //! an engine number that this planner does not build: not a candidate
}

//! Destroys a built candidate.
static void _il_dp_free(_il_dp_built_t *b)
{
    if (b->ip) vfft_il2p_destroy(b->ip);
    if (b->i3) vfft_il3p_destroy(b->i3);
    if (b->ifd) vfft_ilfd_destroy(b->ifd);
    if (b->ztt) vfft_ztt_destroy(b->ztt);
    vfft_zcp_plan_destroy(b->zcp);
    vfft_fcp_plan_destroy(b->fcp);
    if (b->fs) vfft_k1fs_destroy(b->fs);
    //! The plan of the prime engine is lent (_k1pr_ctx): not freed here.
    memset(b, 0, sizeof(*b));
}

/*!
 * @brief Runs a built candidate once, from in to out.
 *
 * It is the one place that knows how to run each engine. The planner's own runs call it, and
 * so does an outer plan that times a candidate in its role.
 *
 * @param c    the candidate
 * @param b    its plan
 * @param in   the input
 * @param out  the output
 * @param bwd  1 for the backward transform
 * @return 0 when it ran. -1 when it was refused: a one-kernel transform without a backward
 *         kernel, an unknown engine, or a pair that has no backward transform. A refusal
 *         must reach the caller: a run that does nothing would be timed as the fastest.
 */
static int _il_dp_exec_io(const vfft_il_cand_t *c, const _il_dp_built_t *b,
                          const vfft_real *in, vfft_real *out, int bwd)
{
    switch (c->route)
    {
    case VFFT_K1_IL_2P_PURE:
        if (!bwd) { vfft_il2p_execute_fwd(b->ip, in, out); return 0; }
        /* The return value is passed on. vfft_il2p_execute_bwd returns -1 and writes nothing
         * when the pair has no backward transform. Dropping that would time an empty call: a
         * time near zero, which wins, and a row for kernels that never ran. */
        return vfft_il2p_execute_bwd(b->ip, in, out);
    case VFFT_K1_IL_CHAIN3:
        if (bwd) vfft_il3p_execute_bwd(b->i3, in, out);
        else     vfft_il3p_execute_fwd(b->i3, in, out);
        return 0;
    case VFFT_K1_IL_FLAT:
        if (bwd) vfft_ilfd_execute_bwd(b->ifd, in, out); //! the same forms, with the backward kernels
        else     vfft_ilfd_execute_fwd(b->ifd, in, out);
        return 0;
    case VFFT_K1_IL_ZTT:
        if (bwd) vfft_ztt_execute_bwd(b->ztt, in, out);  //! the backward driver, on twiddles of the opposite sign
        else     vfft_ztt_execute_fwd(b->ztt, in, out);
        return 0;
    case VFFT_K1_IL_ZCP:
        vfft_zcp_plan_execute(b->zcp, bwd, in, out);
        return 0;
    case VFFT_K1_IL_FCP:
        vfft_fcp_plan_execute(b->fcp, bwd, in, out);
        return 0;
    case VFFT_K1_IL_FS:
        if (bwd) vfft_k1fs_execute_bwd(b->fs, in, out);
        else     vfft_k1fs_execute_fwd(b->fs, in, out);
        return 0;
    case VFFT_K1_IL_MONO:
    {
        vfft_oop11_fn f = bwd ? b->monob : b->mono;
        if (!f) return -1;
        f((vfft_real *)in, 0, out, 0, 0, 0, 1, 0, 1, 0, 1); //! one transform: one column of the kernel
        return 0;
    }
    //! The whole convolution; backward with the conjugate chirp, not normalized.
    case VFFT_K1_IL_PRIME:
        if (bwd) vfft_ilprime_execute_bwd(b->ilp, in, out);
        else     vfft_ilprime_execute_fwd(b->ilp, in, out);
        return 0;
    default:
        return -1; //! an unknown engine: _il_dp_build has refused it already
    }
}

/*! Runs a built candidate forward, from z_in to where the configuration writes (_il_dp_dst).
 *  The check reads that buffer. */
static int _il_dp_exec(vfft_il_dp_context_t *ctx, const vfft_il_cand_t *c,
                       const _il_dp_built_t *b)
{
    return _il_dp_exec_io(c, b, ctx->z_in, _il_dp_dst(ctx), 0);
}

//! The same backward. Returns -1 when the candidate refuses.
static int _il_dp_exec_bwd(vfft_il_dp_context_t *ctx, const vfft_il_cand_t *c,
                           const _il_dp_built_t *b)
{
    return _il_dp_exec_io(c, b, ctx->z_in, _il_dp_dst(ctx), 1);
}

/*! Builds a candidate, runs it once forward on the input, and frees it: for the check, not for
 *  timing. Returns 0 when it ran, -1 when it could not be built (no such kernel), and -2 when
 *  it was built and refused to run. */
static int _il_dp_run_once(vfft_il_dp_context_t *ctx, int N,
                           const vfft_il_cand_t *c)
{
    _il_dp_built_t b;
    if (_il_dp_build(N, c, &b, ctx->inplace) != 0) return -1;
    memcpy(ctx->z_in, ctx->z_orig, (size_t)N * 2u * sizeof(vfft_real));
    int rc = _il_dp_exec(ctx, c, &b);
    _il_dp_free(&b);
    return rc ? -2 : 0;
}

//! @}

/*!
 * @name The reference spectrum
 *
 * The check needs a spectrum that is right by construction. This one shares nothing with the
 * candidates: no kernel, no generated twiddle table, no plan, no output order. All that it has
 * in common with them is the definition of the forward transform, which is what the check is
 * there to hold them to. One case differs: in the float library the reference of a length with
 * a prime factor above 19 comes from the transform that also makes the tables of the prime
 * engine. There the direct sums of _il_dp_ref_build hold the reference to the definition.
 * @{
 */

/*!
 * @brief The reference for a length that is not a power of two: a recursive transform over
 *        the prime factors of n, in long double.
 *
 * A direct sum would take minutes at lengths near 100000; this takes n times the sum of the
 * prime factors. It computes in long double, because what every candidate is judged against
 * must not carry more error than the kernels that it judges. It is scalar code that shares
 * nothing with the candidates, and the check of the reference (_il_dp_ref_build) still compares
 * it with direct sums at a few bins.
 *
 * @param ir      the real parts of the input, read at the stride
 * @param ii      the imaginary parts of the input
 * @param stride  the stride of the input
 * @param n       the length
 * @param outr    receives the real parts of the n results, in natural order
 * @param outi    receives the imaginary parts
 * @param scr_r   scratch of n elements; overwritten
 * @param scr_i   scratch of n elements; overwritten
 */
static void _il_dp_ref_mixed_rec(const long double *ir, const long double *ii,
                                 long stride, long n,
                                 long double *outr, long double *outi,
                                 long double *scr_r, long double *scr_i)
{
    long p = 2, q, r, k, m;
    if (n == 1) { outr[0] = ir[0]; outi[0] = ii[0]; return; }
    while (n % p) p++; //! the smallest prime factor of n
    q = n / p;
    /* The p transforms of every p-th element, each into its part of the scratch. Each uses
     * this level's output as its own scratch; the output is written only after all are done. */
    for (r = 0; r < p; r++)
        _il_dp_ref_mixed_rec(ir + r * stride, ii + r * stride, stride * p, q,
                             scr_r + r * q, scr_i + r * q, outr, outi);
    {
        //! The n-th roots of unity: one table for this level.
        long double *wr = (long double *)vfft_plain_malloc((size_t)n * 2u * sizeof(long double));
        long double *wi = wr ? wr + n : NULL;
        long j;
        //! Out of memory: the results are NaN, which the check of the reference refuses.
        if (!wr) { for (j = 0; j < n; j++) { outr[j] = 0.0L / 0.0L; outi[j] = outr[j]; } return; }
        for (j = 0; j < n; j++)
        {
            const long double a = -2.0L * VFFT_PI_L
                                  * (long double)j / (long double)n;
            wr[j] = cosl(a); wi[j] = sinl(a);
        }
        for (m = 0; m < p; m++)
            for (k = 0; k < q; k++)
            {
                const long f = k + m * q;
                long double sr = 0.0L, si = 0.0L;
                for (r = 0; r < p; r++)
                {
                    /* In long long: r * f passes the range of a 32-bit long at a prime factor
                     * near 65537, and long has 32 bits on Windows. */
                    const long j2 = (long)(((long long)r * f) % n);
                    const long double xr = scr_r[r * q + k], xi = scr_i[r * q + k];
                    sr += xr * wr[j2] - xi * wi[j2];
                    si += xr * wi[j2] + xi * wr[j2];
                }
                outr[f] = sr; outi[f] = si;
            }
        free(wr);
    }
}
/*! The reference for a length that is not a power of two, in place on z. Out of memory it leaves the
 *  input there, which the check of the reference refuses: a direct sum needs none, but it would hold
 *  the create for hours at a long length. */
static void _il_dp_ref_dft_mixed(vfft_real *z, long N)
{
    long double *buf = (long double *)vfft_plain_malloc((size_t)N * 6u * sizeof(long double));
    long double *ir, *ii, *outr, *outi, *sr, *si;
    long j;
    if (!buf) return; //! the caller's check of the reference catches it
    ir = buf; ii = ir + N; outr = ii + N; outi = outr + N; sr = outi + N; si = sr + N;
    for (j = 0; j < N; j++) { ir[j] = z[2 * j]; ii[j] = z[2 * j + 1]; }
    _il_dp_ref_mixed_rec(ir, ii, 1, N, outr, outi, sr, si);
    for (j = 0; j < N; j++) { z[2 * j] = (double)outr[j]; z[2 * j + 1] = (double)outi[j]; }
    free(buf);
}

#ifdef VFFT_FLOAT
/*! The reference of the float library for a length with a prime factor P above 19: the transform that makes the
 *  tables of a create (common/math/dft_ld.h). The one above would take N x P steps. Out of memory it leaves the
 *  input there, as that one does. */
static void _il_dp_ref_dft_prime(vfft_real *z, long N)
{
    vfft_cld_t *x = (vfft_cld_t *)vfft_plain_malloc(2 * (size_t)N * sizeof *x), *X = x ? x + N : NULL;
    long j;
    if (!x) return;
    for (j = 0; j < N; j++) { x[j].re = z[2 * j]; x[j].im = z[2 * j + 1]; }
    if (vfft_dft_ld(N, x, X, -1))
        for (j = 0; j < N; j++) { z[2 * j] = (vfft_real)X[j].re; z[2 * j + 1] = (vfft_real)X[j].im; }
    else
        vfft_replay_oom((size_t)N * sizeof *x, __FILE__, __LINE__); //! it does not note its own failures
    free(x);
}
#endif

/*!
 * @brief The reference for a power of two: a scalar radix-2 transform in double, in place, in
 *        natural order, not normalized.
 *
 * Every twiddle comes from its own angle, with no recurrence, so the result is good to a few
 * rounding errors and the tolerance of the check can stay tight. It takes N log N operations,
 * so the planner can afford it at every length; a direct sum would take seconds at 32768.
 */
#ifdef VFFT_FLOAT
/*! The float library: the radix-2 reference runs in double on a copy of the float input and is
 *  rounded once, at the end. A transform that stored floats would round at every stage. */
static void _il_dp_ref_dft_d(double *z, long N);
static void _il_dp_ref_dft(vfft_real *z, long N)
{
    double *d = (double *)vfft_plain_malloc((size_t)N * 2u * sizeof(double));
    long i;
    if (!d) return; //! the caller's check of the reference catches it
    for (i = 0; i < 2 * N; i++) d[i] = z[i];
    _il_dp_ref_dft_d(d, N);
    for (i = 0; i < 2 * N; i++) z[i] = (vfft_real)d[i];
    free(d);
}
static void _il_dp_ref_dft_d(double *z, long N)
#else
static void _il_dp_ref_dft(vfft_real *z, long N)
#endif
{
    for (long i = 1, j = 0; i < N; i++) //! the bit reversal
    {
        long bit = N >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j)
        {
            double tr = z[2 * i], ti = z[2 * i + 1];
            z[2 * i] = z[2 * j]; z[2 * i + 1] = z[2 * j + 1];
            z[2 * j] = tr;       z[2 * j + 1] = ti;
        }
    }
    for (long len = 2; len <= N; len <<= 1)
    {
        long half = len >> 1;
        for (long k = 0; k < half; k++)
        {
            double a = -2.0 * VFFT_PI * (double)k / (double)len;
            double wr = cos(a), wi = sin(a);
            for (long i = k; i < N; i += len)
            {
                double ur = z[2 * i],          ui = z[2 * i + 1];
                double vr = z[2 * (i + half)], vi = z[2 * (i + half) + 1];
                double tr = vr * wr - vi * wi;
                double ti = vr * wi + vi * wr;
                z[2 * i]          = ur + tr;   z[2 * i + 1]          = ui + ti;
                z[2 * (i + half)] = ur - tr;   z[2 * (i + half) + 1] = ui - ti;
            }
        }
    }
}

/*!
 * @brief Computes the reference spectrum for a length, or keeps the one in hand.
 *
 * Nothing else checks the reference, so it checks itself: a few bins are computed again as
 * direct sums, which share not even the twiddle angles with the transform. A reference that
 * fails is not used. The caller then refuses the whole length: ranking candidates against a
 * spectrum that was not verified would be worse than not planning.
 *
 * @param ctx  the work area
 * @param N    the length
 * @return 0, or -1 when the reference cannot be trusted
 */
static int _il_dp_ref_build(vfft_il_dp_context_t *ctx, int N)
{
    if (ctx->ref_N == N) return 0;
    ctx->ref_N = 0;

    if (N < 2) return -1;

    /* The reference is computed from the bytes that every candidate is given (z_orig). If the
     * input ever changes, ref_N must be cleared with it. */
    memcpy(ctx->z_ref, ctx->z_orig, (size_t)N * 2u * sizeof(vfft_real));
    /* A power of two takes the radix-2 reference, any other length the mixed-radix one, and in the
     * float library a length with a prime factor above 19 the one of _il_dp_ref_dft_prime. */
    if ((N & (N - 1)) == 0)
        _il_dp_ref_dft(ctx->z_ref, (long)N);
#ifdef VFFT_FLOAT
    else if (_fcp_rough(N) > 1)
        _il_dp_ref_dft_prime(ctx->z_ref, (long)N);
#endif
    else
        _il_dp_ref_dft_mixed(ctx->z_ref, (long)N);

    double scale = 0.0;
    for (long m = 0; m < N; m++)
    {
        double g = fabs(ctx->z_ref[2 * m]) + fabs(ctx->z_ref[2 * m + 1]);
        if (g > scale) scale = g;
    }
    if (!(scale > 0.0)) return -1; //! a NaN reference fails this test too

    //! The check of the reference: a few bins, each as a direct sum.
    for (int b = 0; b < VFFT_IL_DP_REF_PROBES; b++)
    {
        long m = ((long)b * N) / VFFT_IL_DP_REF_PROBES + b;
        if (m >= N) break;
        double sr = 0.0, si = 0.0;
        for (long j = 0; j < N; j++)
        {
            /* In long long: j * m passes the range of a 32-bit long at lengths near 262144, and
             * long has 32 bits on Windows. */
            double a = -2.0 * VFFT_PI *
                       (double)(((long long)j * m) % N) / (double)N;
            double cr = cos(a), ci = sin(a);
            sr += ctx->z_orig[2 * j] * cr - ctx->z_orig[2 * j + 1] * ci;
            si += ctx->z_orig[2 * j] * ci + ctx->z_orig[2 * j + 1] * cr;
        }
        double d = fabs(ctx->z_ref[2 * m] - sr) +
                   fabs(ctx->z_ref[2 * m + 1] - si);
        if (!(d / scale <= VFFT_IL_DP_REF_TOL)) return -1; //! written so that a NaN fails
    }

    ctx->ref_N     = N;
    ctx->ref_scale = scale;
    return 0;
}

//! @}

/*!
 * @name The check of a candidate
 * @{
 */

/*!
 * @brief Tells which bin of the natural order a candidate writes at a position of its output.
 *
 * A plan of natural order writes bin idx at position idx. Each plan of scrambled order has an
 * order of its own, and the formulas below derive each one again, independently of the code
 * of its engine. That independence is what lets the check catch an engine whose own map is
 * wrong, so the formulas must not be merged with the engines'.
 *
 * An engine that is not listed returns -1, and its candidates are refused until its order is
 * added here. A refusal costs one candidate. A guess could put a wrong plan in the store.
 *
 * @param c    the candidate
 * @param N    the length
 * @param idx  a position of the output
 * @return the bin, or -1 when the order of this candidate is not known here
 */
static long _il_dp_bin_of(const vfft_il_cand_t *c, int N, long idx)
{
    switch (c->route)
    {
    case VFFT_K1_IL_MONO:
    case VFFT_K1_IL_2P:
    case VFFT_K1_IL_3P:
    case VFFT_K1_IL_2P_PURE:
    case VFFT_K1_IL_CHAIN3:
    case VFFT_K1_IL_PRIME:          //! the prime engine writes natural order
    case VFFT_K1_IL_ZCP:            //! and so do ZCP
    case VFFT_K1_IL_FCP:            //! and FCP
        return idx;                 //! natural order
    case VFFT_K1_IL_ZTT:
        if (!c->il_scr) return idx; //! natural order
        /* The plain schedule of ZTURN-T. Frequency k lands at the position ic where an in-place
         * transform leaves it: its digits reversed over the chain. Inside each span of VW
         * columns of the last stage (VW = VFFT_ZTT_VW), the lanes then stand in the order in
         * which the last kernel unpacks them, the even columns of the span first and the odd
         * ones after:
         *     idx = R * (col & ~(VW - 1)) + VW * p + (the lane of column col & (VW - 1)),
         *     col = ic / R,  p = ic % R.
         * Inverted here: span = idx / (VW * R), j = idx % VW, p = (idx % (VW * R)) / VW,
         * col = VW * span + colat[j], where colat[j] is the column that lane j holds, and
         * ic = col * R + p. Reversing the digits over the reversed chain undoes the reversal
         * over the chain. */
        {
#if VFFT_ZTT_VW >= 16
            static const long colat[16] = { 0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15 };
#elif VFFT_ZTT_VW == 8 && defined(VFFT_FLOAT)
            //! The lane order of the float library's kernels (il/rank1/ztt.h).
            static const long colat[8] = { 0, 1, 4, 5, 2, 3, 6, 7 };
#elif VFFT_ZTT_VW == 8
            static const long colat[8] = { 0, 2, 4, 6, 1, 3, 5, 7 };
#else
            static const long colat[4] = { 0, 2, 1, 3 };
#endif
            const long VW = VFFT_ZTT_VW;
            const int K = c->il_zt_n;
            const long R = c->il_zt[K - 1];
            const long span = idx / (VW * R), within = idx % (VW * R);
            const long p = within / VW, j = within % VW;
            const long col = VW * span + colat[j];
            const long ic = col * R + p;
            int rch[VFFT_ZTT_MAX_NF], i;
            if (K < 2 || K > VFFT_ZTT_MAX_NF) return -1;
            for (i = 0; i < K; i++) rch[i] = c->il_zt[K - 1 - i];
            return _ztt_digitrev(ic, rch, K);
        }
    case VFFT_K1_IL_FS:
        if (!c->il_scr) return idx; //! natural order
        /* The four-step in scrambled order: position p * N2 + k2 holds bin k1(p) + N1 * k2,
         * where k1(p) is the row order of its 2D child plan (_il_dp_fs_map). */
        {
            const long N1 = c->R1, N2 = c->R2;
            const long p = idx / N2, k2 = idx % N2;
            if (!_il_dp_fs_map || _il_dp_fs_map_n1 != N1 || _il_dp_fs_map_n2 != N2 || p >= N1) return -1;
            return (long)_il_dp_fs_map[p] + N1 * k2;
        }
    case VFFT_K1_IL_FLAT:
        if (!c->il_scr) return idx; //! natural order
        /* The flat chain in scrambled order: position b * R_last + l holds bin
         * base(b) + l * N / R_last. base(b) takes the digits of b, the digit of the first radix
         * the most significant, and weights the digit of stage i by R_0 x ... x R_(i-1). */
        {
            const int K = c->il_fl_n;
            const long Rl = c->il_fl[K - 1];
            long b = idx / Rl, l = idx % Rl, bin = 0, W = 1, div = 1;
            int i;
            for (i = 0; i < K - 1; i++) {
                long d;
                div = 1;
                { int j; for (j = i + 1; j < K - 1; j++) div *= c->il_fl[j]; }
                d = (b / div) % c->il_fl[i];
                bin += d * W;
                W *= c->il_fl[i];
            }
            return bin + l * W; //! here W = N / R_last
        }
    default:
        return -1;
    }
}

/*!
 * @brief Measures how far the output of a candidate is from the reference.
 *
 * A plan that computes the wrong thing must never be ranked. Every candidate is compared with
 * the same reference, read through its own output order. So candidates that write different
 * orders can all pass, and a wrong plan cannot, because the reference does not move with the
 * candidate.
 *
 * A deviation that is not finite refuses the candidate by a test of its own. A comparison
 * would not do: every comparison with a NaN is false, so "larger than the worst so far"
 * passes an output of NaNs with an error of zero, and the reversed test still passes a single
 * NaN when a finite deviation follows it.
 *
 * @param ctx  the work area; the candidate has just run
 * @param N    the length
 * @param c    the candidate
 * @return the largest |dRe| + |dIm| over the output, divided by the scale of the spectrum;
 *         -1.0 when the candidate must be refused: its order is not known, there is no
 *         reference for N, or a deviation is not finite
 */
static double _il_dp_gate_err(vfft_il_dp_context_t *ctx, int N,
                              const vfft_il_cand_t *c)
{
    if (ctx->ref_N != N) return -1.0;
    const vfft_real *out = _il_dp_dst(ctx);
    double worst = 0.0;
    for (long idx = 0; idx < N; idx++)
    {
        long m = _il_dp_bin_of(c, N, idx);
        if (m < 0 || m >= (long)N) return -1.0;
        double d = fabs(out[2 * idx]     - ctx->z_ref[2 * m]) +
                   fabs(out[2 * idx + 1] - ctx->z_ref[2 * m + 1]);
        if (!(d < 1e300)) return -1.0; //! a NaN or an infinity: refused
        if (d > worst) worst = d;
    }
    return worst / ctx->ref_scale;
}

//! @}

/*!
 * @name Timing one candidate
 * @{
 */

/*! Runs a built candidate once in the direction that is timed: forward, or the backward
 *  transform alone. Not forward and back together: the backward kernel forms are chosen by
 *  the time of the backward transform itself, which is all that a plan that runs backward
 *  pays. In a role, the pass of the outer plan runs, with the candidate inside. */
static int _il_dp_exec_dir(vfft_il_dp_context_t *ctx, const vfft_il_cand_t *c,
                           const _il_dp_built_t *b, int bwd)
{
    if (ctx->role_run) //! in a role: the pass of the outer plan, with the candidate inside
        return ctx->role_run(ctx->role_ctx, c, b, ctx->z_in, ctx->z_out, ctx->inplace);
    if (bwd) return _il_dp_exec_bwd(ctx, c, b);
    return _il_dp_exec(ctx, c, b);
}

/*! Why a candidate was refused. Two reasons must not be confused: no such kernel exists, which
 *  is expected, because the listers offer more forms than every radix has; or a kernel exists
 *  and is the wrong one for its place, which is a defect. Without the reason, a wrong
 *  candidate would only vanish from the race. The functions below report it through `why`
 *  (NULL when the caller does not need it). The buffer is static: one create plans at a time. */
#define _ILDP_WHY(w, s) do { if (w) *(w) = (s); } while (0)
//! The text of the first reason: one shared literal, so that a caller can compare against it.
#define VFFT_IL_DP_WHY_ABSENT "no such kernel (build refused)"
static char _ildp_why_buf[128];

/*!
 * @brief Times one candidate in one direction.
 *
 * The candidate is built once, run once untimed, and then timed: the fastest of
 * VFFT_IL_DP_TIME_REPEAT trials, each of enough runs to last VFFT_IL_DP_TIME_MIN_NS. A pause
 * follows (_il_dp_pace).
 *
 * A flat chain has choices inside it that only its own data can settle: the kernel form of
 * each stage, its tile width, and the inner transform of a Rader stage. They are measured
 * here, on the planner's planes, before the candidate is timed, and written into the
 * candidate, so that a candidate that wins carries them to its row.
 *
 * A backward timing first checks the backward transform: forward and then backward must
 * return the input. Nothing else checks the backward kernels, because the check of a
 * candidate runs the forward transform. Without this, a backward form that is fast and
 * wrong would win.
 *
 * @param ctx  the work area
 * @param N    the length
 * @param c    the candidate; the choices that are measured here are written into it
 * @param bwd  1 to time the backward transform alone
 * @param why  receives the reason when the candidate is refused; may be NULL
 * @return the time of one run in nanoseconds, or 1e18 when the candidate is refused
 */
static double _il_dp_bench_dir(vfft_il_dp_context_t *ctx, int N,
                               vfft_il_cand_t *c, int bwd, const char **why)
{
    _il_dp_built_t b;
    _ILDP_WHY(why, NULL);
    /* No such kernel: a form code without a kernel, or a shape that the engine's create
     * refuses. This is expected: the listers offer more forms than every radix has. */
    if (_il_dp_build(N, c, &b, ctx->inplace) != 0)
    {
        _ILDP_WHY(why, VFFT_IL_DP_WHY_ABSENT);
        return 1e18;
    }
    /* The flat chain: the kernel form of each stage, measured on the planner's own data, with
     * each stage on the input that it really gets. The result goes into the candidate, so
     * that the winner of the configuration records it. */
    if (c->route == VFFT_K1_IL_FLAT && (!bwd || ctx->role_run))
    {
        vfft_ilfd_race_forms(b.ifd, ctx->z_in, ctx->z_out);
        (void)vfft_ilfd_forms_str(b.ifd, c->il_flf, sizeof c->il_flf);
        /* Then the tile width: the widths whose span fits the budget, measured on the whole
         * forward transform. The budget is the L1 data cache below 2048 points, where the whole
         * plane is a few KB and a tile that fits L2 would hold all of it, and L2 above. */
        c->il_tw = vfft_ilfd_race_tw(b.ifd, ctx->z_in, ctx->z_out,
                                     N < 2048 ? vfft_cpu_l1d_bytes() : vfft_cpu_l2_bytes(), 0);
        /* A Rader stage: its inner chain and the width of its window, measured inside the
         * whole forward transform. */
        if (b.ifd->has_rd)
        {
            int rs = 0;
            if (vfft_ilrd_get_inner(b.ifd, &rs, NULL, NULL, NULL))
            {
                (void)vfft_ilrd_race(b.ifd, rs, ctx->z_in, ctx->z_out, 0);
                (void)vfft_ilrd_get_inner(b.ifd, &rs, c->il_rd, &c->il_rd_n, &c->il_rdw);
            }
        }
    }

    //! One untimed run, on the input.
    memcpy(ctx->z_in, ctx->z_orig, (size_t)N * 2u * sizeof(vfft_real));
    if (_il_dp_exec_dir(ctx, c, &b, bwd) != 0)
    { _ILDP_WHY(why, "BUILT but the executor refused it"); _il_dp_free(&b); return 1e18; }
    /* The backward transform is checked here, because nothing else checks it: the check of a
     * candidate runs the forward transform (_il_dp_gate_err). The forward transform has passed
     * by now, so a failure of forward-then-backward lies in the backward kernels. A backward
     * transform that does nothing fails too: it cannot return N times the input. */
    if (bwd)
    {
        double worst = 0.0;
        long i;
        vfft_real *dst = _il_dp_dst(ctx);
        /* Out of place, the backward transform writes back into z_in (the plan runs with
         * in != out); in place, it stays in the one buffer. */
        vfft_real *back = ctx->inplace ? dst : ctx->z_in;
        /* The untimed run above was a backward transform of z_in. In place that used up the
         * input, so it is filled again before the forward transform that starts the check. */
        memcpy(ctx->z_in, ctx->z_orig, (size_t)N * 2u * sizeof(vfft_real));
        if (_il_dp_exec(ctx, c, &b) != 0)
        { _ILDP_WHY(why, "BUILT but the forward executor refused it"); _il_dp_free(&b); return 1e18; }
        if (_il_dp_exec_io(c, &b, dst, back, 1) != 0)
        { _ILDP_WHY(why, "BUILT but the backward executor refused it"); _il_dp_free(&b); return 1e18; }
        for (i = 0; i < 2L * N; i++)
        {
            double d = fabs(back[i] / (double)N - ctx->z_orig[i]);
            if (!(d < 1e300)) { worst = 1e30; break; } //! a NaN or an infinity: refused
            if (d > worst) worst = d;
        }
        /* Built, ran, and wrong: the kernel that was looked up for this place does not compute
         * its transform. That is a defect of the lookup, never a missing kernel. */
        if (worst > VFFT_IL_DP_RT_TOL)
        {
            snprintf(_ildp_why_buf, sizeof _ildp_why_buf,
#ifdef VFFT_FLOAT
                     "BUILT but WRONG: backward roundtrip err %.1e > %.0e", worst, VFFT_IL_DP_RT_TOL);
#else
                     "BUILT but WRONG: backward roundtrip err %.1e > 1e-11", worst);
#endif
            _ILDP_WHY(why, _ildp_why_buf);
            _il_dp_free(&b);
            return 1e18;
        }
        memcpy(ctx->z_in, ctx->z_orig, (size_t)N * 2u * sizeof(vfft_real)); //! out of place, the check wrote into z_in
    }
    double best = 1e30, elapsed = 0.0;
    int reps = 1, calibrated = 0;

    /* The timing. The number of runs in a trial doubles until the fastest trial lasts
     * VFFT_IL_DP_TIME_MIN_NS; the time is then the fastest trial divided by its runs. */
    for (int outer = 0; outer < 32 && elapsed < VFFT_IL_DP_TIME_LIMIT_NS; outer++)
    {
        double tmin = 1e30;
        for (int t = 0; t < VFFT_IL_DP_TIME_REPEAT; t++)
        {
            //! The input is filled again for each trial, not for each run.
            memcpy(ctx->z_in, ctx->z_orig, (size_t)N * 2u * sizeof(vfft_real));
            double t0 = vfft_now_ns();
            for (int i = 0; i < reps; i++)
            {
                /* In place, a candidate transforms its own output, and each forward transform
                 * grows the data, past the range of a double after some tens of runs. So the
                 * input is restored every 32 runs. The copy is inside the timed window, once in
                 * 32 runs and the same for every candidate, so the ranking is not biased; the
                 * recorded time carries a few percent of it at most. */
                if (ctx->inplace && i && (i & 31) == 0)
                    memcpy(ctx->z_in, ctx->z_orig, (size_t)N * 2u * sizeof(vfft_real));
                (void)_il_dp_exec_dir(ctx, c, &b, bwd);
            }
            double trial = vfft_now_ns() - t0;
            if (trial < tmin) tmin = trial;
            elapsed += trial;
            if (elapsed >= VFFT_IL_DP_TIME_LIMIT_NS) break;
        }
        if (!calibrated)
        {
            if (tmin < VFFT_IL_DP_TIME_MIN_NS)
            {
                reps *= 2;
                if (reps > (1 << 24)) calibrated = 1;
                continue;
            }
            calibrated = 1;
        }
        double per_iter = tmin / (double)reps;
        if (per_iter < best) best = per_iter;
        break;
    }

    _il_dp_free(&b);
    ctx->n_benchmarks++;
    _il_dp_pace();
    return best;
}

/*! Times a candidate by what the race ranks: the forward transform, or in a role the pass of
 *  the outer plan (backward when the role runs the candidate backward). */
static double _il_dp_bench(vfft_il_dp_context_t *ctx, int N,
                           vfft_il_cand_t *c)
{
    return _il_dp_bench_dir(ctx, N, c, ctx->role_run ? ctx->role_bwd : 0, NULL);
}


//! The most candidates of one backward pass (_il_dp_race_bwd).
#define VFFT_IL_DP_BKV_MAX_ARMS 24

/*!
 * @brief Tells which kernel form the pair's create installs for a backward kernel.
 *
 * That form is what the form code 0 already measures, and the backward pass must not offer
 * it a second time under its own code. The function must follow
 * vfft_il2p_apply_blocked_default_bwd exactly: a blocked form only from radix 32, and only
 * when the other radix is even, form 2 before form 1. Below radix 32 the plain kernel stays,
 * so there the installed form is the plain kernel.
 *
 * @param R             the radix of the kernel
 * @param partner_even  1 when the other radix of the pair is even
 * @param is_mid        1 for the kernel that the code calls mid (it takes twiddles), 0 for the
 *                      one it calls leaf (it takes none): each has its own table of forms
 * @return the form: 0 for the plain kernel, 1 or 2 for a blocked one
 */
static int _il_bwd_default_variant(int R, int partner_even, int is_mid)
{
    if (R < 32 || !partner_even) return 0; //! the plain kernel stays: form 0
    if (is_mid)
    {
        if (vfft_il2p_t2t_bwd_v_fn(R, 2, 1)) return 2;
        if (vfft_il2p_t2t_bwd_v_fn(R, 1, 1)) return 1;
    }
    else
    {
        if (vfft_il2p_n1_bwd_v_fn(R, 2, 1)) return 2;
        if (vfft_il2p_n1_bwd_v_fn(R, 1, 1)) return 1;
    }
    return 0; //! no blocked form exists: the plain kernel
}

/*!
 * @brief Chooses the backward kernel forms of a plan that is already chosen.
 *
 * It is a second pass on the winner and not one more dimension of the main list, for two
 * reasons. The list of forward candidates is long already, and a list past
 * VFFT_IL_DP_MAX_CAND refuses its configuration; multiplying it by the backward forms would
 * make lengths unplannable. And the two directions do not interact: the forward and the
 * backward kernels are different functions, so a backward form cannot change the forward
 * time. A choice that separates needs no joint search.
 *
 * Every form code is tried, 0 and 1 to 5, and not a list for each radix: _il_dp_build
 * refuses a code without a kernel before it is timed. So a new backward kernel takes part
 * from the day it exists, with no change here.
 *
 * @param ctx      the work area
 * @param N        the length
 * @param w        the chosen candidate, a pair or a three-stage chain; receives il_bkv,
 *                 il_bkv_ns and il_bkv_raced
 * @param verbose  1 prints every candidate, and the reason of each refusal
 * @return the time of the fastest backward transform in nanoseconds; 1e18 when nothing ran
 */
static double _il_dp_race_bwd(vfft_il_dp_context_t *ctx, int N,
                              vfft_il_cand_t *w, int verbose)
{
    if (!w || (w->route != VFFT_K1_IL_2P_PURE && w->route != VFFT_K1_IL_CHAIN3))
        return 1e18;
    /* The three-stage chain has backward forms for its leaf kernel only, so its code is
     * VFFT_IL_C3KV_PACK(0, 0, leaf). */
    const int c3 = (w->route == VFFT_K1_IL_CHAIN3);

    /* The forms to try, for each of the two kernels: 0, which is whatever the create
     * installed, and every form that is not the one the create installed. Two rules stand
     * behind that, and the list of forward candidates follows the same two.
     *
     * The installed form is not offered twice. From radix 32, with an even other radix, the
     * create installs a blocked form, so the code 0 and the code of that form build the same
     * plan. Timing one kernel under two names lets it beat itself by noise.
     *
     * The plain kernel is not a candidate above radix 16. It is what a create leaves in place
     * where no blocked kernel applies: the blocked kernels cannot serve an odd count. It
     * competes on speed up to radix 16, where it fits the 16 vector registers, and there it
     * already is form 0. Its code stays valid in a row, for a machine on which the blocked
     * forms lose.
     *
     * With the installed form left out, every pair of codes is a different plan, and nothing
     * has to be removed afterwards. The arrays hold 0 and the forms 1 to 5: they grow
     * together with the loop below. */
    int msv[6], lsv[6], nm = 0, nl = 0, v;
    const int mid_def  = _il_bwd_default_variant(w->R1, (w->R2 & 1) == 0, 1);
    const int leaf_def = _il_bwd_default_variant(w->R2, (w->R1 & 1) == 0, 0);
    msv[nm++] = 0;
    lsv[nl++] = 0;
    /* Forms 1 to 5; form 5 is the Cooley-Tukey kernel of an odd composite radix. A new form
     * must widen this loop, or its kernel is never timed. Offering a form that has no kernel
     * costs nothing: _il_dp_build refuses it before it counts as a candidate. */
    for (v = 1; v <= 5; v++)
    {
        if (!c3 && v != mid_def)  msv[nm++] = v;
        if (v != leaf_def) lsv[nl++] = v;
    }

    vfft_il_cand_t t = *w;
    int    best_bkv = 0, arms = 0, dropped = 0;
    double best_ns  = 1e18;

    for (int mi = 0; mi < nm; mi++)
        for (int li = 0; li < nl; li++)
        {
            const int bkv = c3 ? VFFT_IL_C3KV_PACK(0, 0, lsv[li])
                               : VFFT_IL_KV_PACK(msv[mi], lsv[li]);
            if (arms >= VFFT_IL_DP_BKV_MAX_ARMS) { dropped++; continue; }
            t.il_bkv = bkv;
            const char *why = NULL;
            double ns = _il_dp_bench_dir(ctx, N, &t, 1, &why);
            /* Not a candidate. The reason is printed: a missing kernel is expected, a wrong
             * kernel is a defect. */
            if (ns > 1e17)
            {
                if (verbose)
                    fprintf(stderr,
                            "  [il-dp] N=%d bwd %dx%d bkv=0x%02x -> not an arm: %s\n",
                            N, w->R1, w->R2, bkv, why ? why : "?");
                continue;
            }
            arms++;
            if (verbose)
                fprintf(stderr, "  [il-dp] N=%d bwd %dx%d bkv=0x%02x -> %.1f ns\n",
                        N, w->R1, w->R2, bkv, ns);
            if (ns < best_ns) { best_ns = ns; best_bkv = bkv; }
        }

    /* A race that was cut says so: a bounded race that does not say what it left out would
     * read as a complete one. */
    if (dropped)
        fprintf(stderr, "  [il-dp] N=%d bwd race CAPPED at %d arms, %d combos"
                " unmeasured\n", N, VFFT_IL_DP_BKV_MAX_ARMS, dropped);

    if (best_ns > 1e17) return 1e18; //! nothing ran: il_bkv stays 0, the installed forms
    w->il_bkv    = best_bkv;
    w->il_bkv_ns = best_ns;
    w->il_bkv_raced = 1;             //! from here on, 0 means that the installed forms won
    if (verbose)
        fprintf(stderr, "  [il-dp] N=%d bwd WINNER bkv=0x%02x %.1f ns"
                " (%d arms)\n", N, best_bkv, best_ns, arms);
    return best_ns;
}

//! @}

/*!
 * @name The listers
 *
 * One function for each engine lists that engine's candidates for a length. A lister decides
 * only what is worth trying. Whether a candidate is legal is asked of the engine's create,
 * which refuses what it cannot build: a second copy of those rules here would drift from the
 * first. Whether a kernel exists is asked of the tables of the interleaved kernels, never of
 * the split layout's, whose radices reach further. Which engines take part at a length is the
 * policy's decision (il/planning/policy_il.h): a lister only answers what its engine has for
 * N. A new engine, or a new choice inside an engine, is added here as a lister.
 * @{
 */

/*! Where the listers put their candidates. n counts what was taken, dropped what the limit
 *  refused. A list that overflows must be reported and never cut in silence: the race would
 *  then record the best of a part of the list, and of a biased part, because what is dropped
 *  is always what is listed last. Every new choice multiplies the count. */
typedef struct
{
    vfft_il_cand_t *out;
    int             n;
    int             dropped;
    int             flat; //!< 1 when the flat chain takes part: its search runs once the reference of the length exists
    int             for_real; //!< set by the caller: 1 for the complex child of R2C and C2R
    int             fcp;  //!< 1 when FCP takes part: searched like the flat chain
} vfft_il_cand_sink_t;

//! Adds a candidate, or counts it as dropped when the list is full.
static void _il_dp_push(vfft_il_cand_sink_t *s, const vfft_il_cand_t *c)
{
    if (s->n >= VFFT_IL_DP_MAX_CAND) { s->dropped++; return; }
    s->out[s->n++] = *c;
}

// The limit on the stages of the shared search must be the flat chain's own.
#if VFFT_CHAIN_MAX_K != VFFT_ILFD_MAX_K
#error "chain_search.h's VFFT_CHAIN_MAX_K must be the flat DIT's VFFT_ILFD_MAX_K"
#endif
//! The memory that the plans of one heat of flat chains may hold together.
#define VFFT_IL_DP_FLAT_HEAT_BYTES ((size_t)512 << 20)
#define VFFT_IL_DP_FLAT_SAMPLE_NS  2.0e6 //!< the least time of a sample: 2 ms, as in the heats of the main race
//! The least number of runs in a sample.
#define VFFT_IL_DP_FLAT_MIN_REPS   8
//! The radices that a flat chain may use.
static const int _il_dp_flat_pool[] = { 9, 7, 5, 3, 25, 27, 21, 23, 19, 17, 15, 13, 11, 8, 4, 16, 29, 31, 37, 41, 43, 47 };

//! Writes a chain of the search as a flat-chain candidate.
static void _il_dp_flat_cand(vfft_il_cand_t *c, const vfft_chain_t *f, int scr)
{
    memset(c, 0, sizeof *c);
    c->route = VFFT_K1_IL_FLAT;
    memcpy(c->il_fl, f->R, sizeof(int) * (size_t)f->n);
    c->il_fl_n = f->n;
    c->il_scr = scr;
}

//! The bytes of the plane that hold so many points of a chain of FCP with the first radix R0.
static inline long long _il_dp_fcp_bytes(long long points, int R0)
{
    return vfft_fcp_padded(points, R0) * (long long)VFFT_CX_BYTES;
}
/*! The product of the first s radices of a chain of FCP whose piece of the plane fills at most `bytes`,
 *  the largest there is of 2 stages or more and not the whole chain; 0 when there is none. */
static int _il_dp_fcp_piece(const int *R, int n, long bytes)
{
    long long piece = R[0];
    int s, best = 0;
    for (s = 1; s < n - 1; s++)
    {
        piece *= R[s];
        if (_il_dp_fcp_bytes(piece, R[0]) <= bytes) best = (int)piece;
    }
    return best;
}
/*! Lists the rows that a chain of FCP can have in two parts, in rising order: products of its first radices.
 *  For several threads, those with which each of two threads or more has work. Returns how many. */
static int _il_dp_fcp_rows(const vfft_il_cand_t *c, int N, int T, int row[VFFT_ILFD_MAX_K])
{
    vfft_fcp_shape_t z;
    int s, n = 0;
    _fcp_of_cand(&z, c);
    z.tile = z.group = z.turned = 0;
    z.row = 1;
    for (s = 0; s + 2 < z.nf; s++)
    {
        z.row *= z.chain[s];
        if (vfft_fcp_plan_legal(N, &z, T > 1 ? 2 : 1)) row[n++] = z.row;
    }
    return n;
}
/*! Tells whether chains in two parts are searched with turned rows. Turning a row costs two multiplications,
 *  and it saves reading a plain table of some 20 bytes for each point. While that table is a small part of
 *  the largest cache it comes in time, front to back; the search takes a third of the cache as the limit. */
static int _il_dp_fcp_turned(int N)
{
    const long l3 = vfft_cpu_l3_bytes();
    return 3 * 20LL * N > (l3 > 0 ? l3 : vfft_cpu_l2_bytes());
}
/*! Writes a chain of the search as a candidate of FCP. A chain is searched with the blocks that its length
 *  calls for: where the plane passes half of the L1 cache, the largest tile that fits there beside its
 *  twiddles, and where it passes half of the L2 cache, the largest group that fits there. Without them a
 *  long chain would be ranked by sweeps of the plane that the winner does not make.
 *
 *  In two parts, which every plan for several threads has, a chain is searched with its first row that is no
 *  shorter than the columns are high: the rows of a strip then lie in the L1 cache of a thread up to long
 *  lengths.
 *
 *  The blocks and the rows of the finalists are measured (_il_dp_fcp_list). */
static void _il_dp_fcp_cand(vfft_il_cand_t *c, int N, const int *R, int n, int T, int parts)
{
    memset(c, 0, sizeof *c);
    c->route = VFFT_K1_IL_FCP;
    memcpy(c->il_fl, R, sizeof(int) * (size_t)n);
    c->il_fl_n = n;
    if (parts)
    {
        int row[VFFT_ILFD_MAX_K], i = 0;
        const int nrow = _il_dp_fcp_rows(c, N, T, row);
        while (i + 1 < nrow && row[i] < N / row[i]) i++;
        c->il_row = nrow ? row[i] : -1; //! -1: the chain cannot be cut in two parts, and does not build
        c->il_turned = _il_dp_fcp_turned(N);
        c->il_T = T > 1 ? T : 0;
        return;
    }
    if (_il_dp_fcp_bytes(N, R[0]) > vfft_cpu_l1d_bytes() / 2)
        c->il_tw = _il_dp_fcp_piece(R, n, vfft_cpu_l1d_bytes() / 2);
    if (_il_dp_fcp_bytes(N, R[0]) > vfft_cpu_l2_bytes() / 2)
        c->il_group = _il_dp_fcp_piece(R, n, vfft_cpu_l2_bytes() / 2);
    if (c->il_group == c->il_tw) c->il_group = 0;
}

//! One candidate of a heat of flat chains: its description and its built plan.
typedef struct { vfft_il_dp_context_t *ctx; vfft_il_cand_t c; _il_dp_built_t b; int N; unsigned calls; } _il_dp_flat_arm_t;
//! What a heat needs from its caller: the work area, the length, the order, the engine, and of FCP the threads and the form.
typedef struct { vfft_il_dp_context_t *ctx; int N, scr, route, T, parts; } _il_dp_flat_hctx_t;
//! Runs the candidate once, forward.
static void _il_dp_flat_arm_run(void *v)
{
    _il_dp_flat_arm_t *a = (_il_dp_flat_arm_t *)v;
    /* In place the input is restored every 32 runs, as in the timing of one candidate. The flat chain
     * of the double library has short samples instead (_il_dp_flat_heat). */
    if (a->ctx->inplace && a->c.route == VFFT_K1_IL_FCP && (++a->calls & 31u) == 0)
        memcpy(a->ctx->z_in, a->ctx->z_orig, (size_t)a->N * 2u * sizeof(vfft_real));
    (void)_il_dp_exec_dir(a->ctx, &a->c, &a->b, 0);
}
/*! Restores the input. In place it is called before every sample: the candidate transforms its
 *  own output. */
static void _il_dp_flat_reset(void *v)
{
    const _il_dp_flat_hctx_t *h = (const _il_dp_flat_hctx_t *)v;
    memcpy(h->ctx->z_in, h->ctx->z_orig, (size_t)h->N * 2u * sizeof(vfft_real));
}
/*!
 * @brief One heat of the flat chain's search: builds the chains, checks them, and times them
 *        against each other.
 *
 * The search (il/planning/chain_search.h) decides which chains meet. This function is how
 * this planner measures them: each chain is built by _il_dp_build, checked against the
 * reference of the length, and timed on the planner's planes in one race, so that the chains
 * of a heat see the same conditions. In a role, the pass of the outer plan is timed.
 *
 * @param hv   the work area, the length and the order (_il_dp_flat_hctx_t)
 * @param f    the chains of the search
 * @param idx  the n chains of this heat, as indices into f
 * @param n    how many
 * @param fix  1: a chain whose order of radices does not build gives way to the next order of
 *             the same radices that does, and f keeps the order that was timed
 * @param ns   receives the time of each chain; 1e18 for one that was refused or wrong
 */
static void _il_dp_flat_heat(void *hv, vfft_chain_t *f, const int *idx, int n, int fix, double *ns)
{
    _il_dp_flat_hctx_t *hc = (_il_dp_flat_hctx_t *)hv;
    vfft_il_dp_context_t *ctx = hc->ctx;
    const int N = hc->N;
    static _il_dp_flat_arm_t arm[VFFT_CHAIN_HEAT]; //! static: too large for the stack; one create plans at a time
    vfft_race_arm_t ra[VFFT_CHAIN_HEAT];
    double rns[VFFT_CHAIN_HEAT], t0, est;
    int map[VFFT_CHAIN_HEAT], na = 0, k, reps;
    for (k = 0; k < n; k++)
    {
        vfft_chain_t *ch = &f[idx[k]];
        int tries = 0, ok = 0;
        ns[k] = 1e18;
        for (;;)
        {
            if (hc->route == VFFT_K1_IL_FCP) _il_dp_fcp_cand(&arm[na].c, N, ch->R, ch->n, hc->T, hc->parts);
            else _il_dp_flat_cand(&arm[na].c, ch, hc->scr);
            if (_il_dp_build(N, &arm[na].c, &arm[na].b, ctx->inplace) == 0)
            {
                double g;
                memcpy(ctx->z_in, ctx->z_orig, (size_t)N * 2u * sizeof(vfft_real));
                g = _il_dp_exec(ctx, &arm[na].c, &arm[na].b) == 0 ? _il_dp_gate_err(ctx, N, &arm[na].c) : -1.0;
                if (g >= 0.0 && g <= VFFT_IL_DP_GATE_TOL) { ok = 1; break; }
                _il_dp_free(&arm[na].b);
                if (hc->route == VFFT_K1_IL_FCP) //! its chains are all legal: a wrong one is a wrong kernel
                {
                    char cs[64];
                    vfft_chain_str(ch, cs, sizeof cs);
                    fprintf(stderr, "[il-dp] N=%d: the chain fcp %s computes wrong (error %.1e) and is left out\n", N, cs, g);
                }
            }
            if (!fix || ++tries >= 16 || !vfft_chain_next(ch)) break;
        }
        if (!ok) continue;
        arm[na].ctx = ctx; arm[na].N = N; arm[na].calls = 0;
        map[na] = k;
        ra[na].name = hc->route == VFFT_K1_IL_FCP ? "fcp" : "flat"; ra[na].run = _il_dp_flat_arm_run; ra[na].ctx = &arm[na];
        na++;
    }
    if (na == 0) return;
    _il_dp_flat_reset(hc);
    _il_dp_flat_arm_run(&arm[0]);
    _il_dp_flat_reset(hc);
    t0 = vfft_now_ns();
    _il_dp_flat_arm_run(&arm[0]);
    est = vfft_now_ns() - t0;
    reps = (int)(VFFT_IL_DP_FLAT_SAMPLE_NS / (est > 1.0 ? est : 1.0));
    //! One run of FCP that lasts as long as a sample is a sample.
    if (hc->route != VFFT_K1_IL_FCP && reps < VFFT_IL_DP_FLAT_MIN_REPS) reps = VFFT_IL_DP_FLAT_MIN_REPS;
    if (reps < 1) reps = 1;
    if (reps > (1 << 20)) reps = 1 << 20;
    //! In place the data grows with every run, and the flat chain restores it once for each sample.
    if (ctx->inplace && hc->route != VFFT_K1_IL_FCP && reps > 32) reps = 32;
    _il_dp_flat_reset(hc); //! the input, once: out of place it is not overwritten
    {
        //! One untimed run before each sample. A pause first, for candidates on one thread.
        const vfft_race_proto_t proto = { 3, reps, VFFT_RACE_MIN, 1, 1, ctx->inplace ? _il_dp_flat_reset : NULL, hc,
                                          hc->T <= 1, 1 };
        vfft_race_run(&proto, ra, na, rns);
    }
    for (k = 0; k < na; k++)
    {
        ns[map[k]] = rns[k];
        _il_dp_free(&arm[k].b);
    }
}
/*!
 * @brief Finds the flat chains of a length that are worth a place among the candidates.
 *
 * A length with several odd factors has too many chains to time each in full. So the shared
 * search (il/planning/chain_search.h) works in heats: it takes every set of radices in two
 * orders, with its lowest radix or its second-lowest as the first stage, then the orders of
 * the three best sets, and returns the finalists. They join the candidates of the
 * configuration, where their kernel forms and tile width are measured (_il_dp_bench_dir) and
 * they are ranked against the other engines.
 *
 * A single factor 2 is always the first stage: radix 2 has a kernel for that place only. A
 * prime factor above the radices takes the first stage as a Rader stage
 * (il/rank1/il_rader_stage.h).
 *
 * @param ctx      the work area
 * @param N        the length
 * @param scr      1 for scrambled order
 * @param out      receives the finalists as candidates
 * @param room     the room in out
 * @param verbose  1 prints the search
 * @return how many candidates were written
 */
static int _il_dp_flat_search(vfft_il_dp_context_t *ctx, int N, int scr, vfft_il_cand_t *out, int room, int verbose)
{
    _il_dp_flat_hctx_t hc;
    vfft_chain_engine_t e;
    vfft_chain_t fin[VFFT_CHAIN_FIN_MAX];
    vfft_chain_stats_t st;
    int nf, i, nout = 0;
    memset(&e, 0, sizeof e);
    hc.ctx = ctx; hc.N = N; hc.scr = scr; hc.route = VFFT_K1_IL_FLAT; hc.T = 1;
    e.pool = _il_dp_flat_pool;
    e.npool = (int)(sizeof _il_dp_flat_pool / sizeof _il_dp_flat_pool[0]);
    e.lead2 = 1;
    e.leadp = 0;
    /* A prime factor above the radices takes the first stage, as a Rader stage, where the
     * engine can build that stage (_ilrd_chain_prime). With two such factors, or with the
     * factor twice, there is no flat chain: a Rader stage in a later place is slower than the
     * prime engine. */
    e.leadp = _ilrd_chain_prime(N);
    if (!e.leadp && vfft_policy_prime_cell(N)) return 0;
    if (scr && e.leadp) return 0; //! a Rader stage exists for natural order only
    e.heat = _il_dp_flat_heat;
    e.hctx = &hc;
    e.budget = VFFT_IL_DP_FLAT_HEAT_BYTES;
    //! The memory of a plan: for each stage and direction, a twiddle table of N complex elements.
    e.per_stage_point = 2u * 2u * sizeof(vfft_real);
    e.tag = "[il-dp]";
    nf = vfft_chain_search(&e, N, fin, &st);
    for (i = 0; i < nf && nout < room; i++)
        _il_dp_flat_cand(&out[nout++], &fin[i], scr);
    if (verbose)
    {
        fprintf(stderr, "  [il-dp] N=%d %s flat search: %d radix set(s) (%d lowest/second-lowest-first orders), "
                        "%ld chain(s), heats of %d, %d heat(s) ->", N, scr ? "scr" : "nat", st.nsets, st.nord,
                st.chains, st.cap, st.heats);
        for (i = 0; i < nout; i++)
        {
            char cs[64];
            vfft_chain_str(&fin[i], cs, sizeof cs);
            fprintf(stderr, " %s", cs);
        }
        fprintf(stderr, "\n");
    }
    return nout;
}
/*!
 * @brief Searches the chains of FCP in one form, and lists the finalists with their blocks.
 *
 * The chains come from the shared search (il/planning/chain_search.h), where a set of radices starts
 * with the radix of the first stage: that stage has kernels of its own, and which of them starts a
 * chain matters more than the sequence of the stages behind it. A prime factor of the length above 19 is a
 * radix of those stages.
 *
 * A finalist of the plain form is then listed without blocks and, where the plane passes half of the L1
 * cache, with every tile from a sixteenth of that cache up to all of it; where the plane passes half of the
 * L2 cache, each of them again with every group from a sixteenth of that cache up to all of it.
 *
 * A finalist in two parts is listed with every row that it can have. Where a plain table of its twiddles does
 * not fit the L2 cache, each is listed with turned rows too, and where such a table would be four times as
 * large as the largest cache, with turned rows alone: it would come out of the memory each time.
 *
 * @param ctx      the work area
 * @param N        the length
 * @param T        1, or the threads of the plans
 * @param parts    1: in two parts. It must be 1 for several threads
 * @param out      receives the candidates
 * @param room     the room in out
 * @param verbose  1 prints the search
 * @return how many candidates were written
 */
static int _il_dp_fcp_list(vfft_il_dp_context_t *ctx, int N, int T, int parts, vfft_il_cand_t *out, int room, int verbose)
{
    const long l1 = vfft_cpu_l1d_bytes(), l2 = vfft_cpu_l2_bytes(), l3 = vfft_cpu_l3_bytes();
    const long long table = 20LL * N; //! the bytes of the plain twiddles of two parts
    _il_dp_flat_hctx_t hc;
    vfft_chain_engine_t e;
    vfft_chain_t fin[VFFT_CHAIN_FIN_MAX];
    vfft_chain_stats_t st;
    vfft_il_cand_t c;
    int later[VFFT_FCP_COUNT(VFFT_FCP_LATER) + VFFT_FCP_MAX_PRIMES];
    int nf, i, s, g, nout = 0;
    memset(&e, 0, sizeof e);
    hc.ctx = ctx; hc.N = N; hc.scr = 0; hc.route = VFFT_K1_IL_FCP; hc.T = T; hc.parts = parts;
    memcpy(later, VFFT_FCP_LATER, sizeof VFFT_FCP_LATER);
    e.pool = later;
    e.npool = VFFT_FCP_COUNT(VFFT_FCP_LATER) + vfft_fcp_primes(N, later + VFFT_FCP_COUNT(VFFT_FCP_LATER));
    e.head = VFFT_FCP_FIRST;
    e.nhead = VFFT_FCP_COUNT(VFFT_FCP_FIRST);
    e.heat = _il_dp_flat_heat;
    e.hctx = &hc;
    e.budget = VFFT_IL_DP_FLAT_HEAT_BYTES;
    //! The memory of a plan: its plane and its twiddles together, some 40 bytes for a point.
    e.per_stage_point = 8;
    e.tag = "[il-dp]";
    nf = vfft_chain_search(&e, N, fin, &st);
    for (i = 0; i < nf; i++)
    {
        const int R0 = fin[i].R[0];
        const long long plane = _il_dp_fcp_bytes(N, R0);
        long long tile = R0, group;
        _il_dp_fcp_cand(&c, N, fin[i].R, fin[i].n, T, parts);
        if (parts)
        {
            int row[VFFT_ILFD_MAX_K];
            const int nrow = _il_dp_fcp_rows(&c, N, T, row);
            for (s = 0; s < 2 * nrow && nout < room; s++)
            {
                c.il_row = row[s / 2];
                c.il_turned = s & 1;
                if (c.il_turned ? table > l2 : table <= 4LL * (l3 > 0 ? l3 : l2)) out[nout++] = c;
            }
            continue;
        }
        c.il_tw = c.il_group = 0;
        if (nout < room) out[nout++] = c;
        for (s = 1; s < fin[i].n - 1 && 2 * plane > l1; s++)
        {
            tile *= fin[i].R[s];
            if (_il_dp_fcp_bytes(tile, R0) * 16 < l1 || _il_dp_fcp_bytes(tile, R0) > l1) continue;
            c.il_tw = (int)tile;
            c.il_group = 0;
            if (nout < room) out[nout++] = c;
            for (g = s + 1, group = tile; g < fin[i].n - 1 && 2 * plane > l2; g++)
            {
                group *= fin[i].R[g];
                if (_il_dp_fcp_bytes(group, R0) * 16 < l2 || _il_dp_fcp_bytes(group, R0) > l2) continue;
                c.il_group = (int)group;
                if (nout < room) out[nout++] = c;
            }
        }
    }
    if (verbose)
    {
        fprintf(stderr, "  [il-dp] N=%d T=%d fcp search%s: %d radix set(s) (%d orders), %ld chain(s), heats of %d, "
                        "%d heat(s), %d candidate(s) ->", N, T, parts ? " in two parts" : "", st.nsets, st.nord,
                st.chains, st.cap, st.heats, nout);
        for (i = 0; i < nf; i++)
        {
            char cs[64];
            vfft_chain_str(&fin[i], cs, sizeof cs);
            fprintf(stderr, " %s", cs);
        }
        fprintf(stderr, "\n");
    }
    return nout;
}
/*!
 * @brief Lists the candidates of FCP: the best of its chains in every form that a length calls for.
 *
 * On one thread a length that has a kernel for the whole transform lists it, and the plain form is searched.
 * Where a buffer of the caller does not fit the L2 cache, two parts are searched too: they go over the memory
 * twice, however long the chain is.
 *
 * On several threads a plan always has two parts. The chains that are fastest there are others than on one
 * thread, so the search is made anew. The caller has the threads of the pool ready.
 *
 * @param ctx      the work area
 * @param N        the length
 * @param T        1, or the threads of the plans
 * @param out      receives the candidates
 * @param room     the room in out
 * @param verbose  1 prints the searches
 * @return how many candidates were written
 */
static int _il_dp_fcp_search(vfft_il_dp_context_t *ctx, int N, int T, vfft_il_cand_t *out, int room, int verbose)
{
    int n = 0;
    if (T > 1)
        return _il_dp_fcp_list(ctx, N, T, 1, out, room, verbose);
    if (vfft_fcp_whole(N) && n < room)
        _il_dp_fcp_cand(&out[n++], N, &N, 1, 1, 0);
    n += _il_dp_fcp_list(ctx, N, 1, 0, out + n, room - n, verbose);
    if (N * (long long)VFFT_CX_BYTES > vfft_cpu_l2_bytes())
        n += _il_dp_fcp_list(ctx, N, 1, 1, out + n, room - n, verbose);
    return n;
}

/*! Lists the four-step: one candidate for each split of the length. For natural order, where
 *  the plane is larger than the last-level cache, each split is also listed in its super-band
 *  form, once for each column chain. */
static void _il_dp_enumerate_fs(int N, vfft_il_cand_sink_t *s, int scr)
{
    int n1[8], n2[8], i;
    const int ns = vfft_k1fs_splits(N, n1, n2, 8);
    for (i = 0; i < ns; i++)
    {
        vfft_il_cand_t c;
        memset(&c, 0, sizeof c);
        c.route = VFFT_K1_IL_FS;
        c.R1 = n1[i];
        c.R2 = n2[i];
        c.il_scr = scr;
        _il_dp_push(s, &c);
        //! The super-band form (il_kv = 1): il_zt carries its column chain.
        if (!scr && _k1fs_sb_admit(N, n2[i]))
        {
            int ch[24][8], cl[24], k;
            const int nch = _k1fs_sb_chains(n1[i], ch, cl, 24, 1);
            for (k = 0; k < nch; k++)
            {
                c.il_kv = 1;
                memcpy(c.il_zt, ch[k], (size_t)cl[k] * sizeof(int));
                c.il_zt_n = cl[k];
                _il_dp_push(s, &c);
            }
            c.il_kv = 0; c.il_zt_n = 0; memset(c.il_zt, 0, sizeof c.il_zt);
        }
    }
}

/*! Lists ZTURN-T at a power of two. A power of two has one fused kernel for each of its
 *  chains: one function for the whole transform, with the kernels of the stages inlined. The
 *  chains that have one stand in a table (vfft_ztt_cells), so listing is a walk of that
 *  table, and the create refuses any other chain. With scr, the plain schedule is listed,
 *  which writes scrambled order. */
static void _il_dp_enumerate_ztt_ord(int N, vfft_il_cand_sink_t *s, int scr)
{
    vfft_il_cand_t c;
    int i, q;
    for (i = 0; i < VFFT_ZTT_NCELLS; i++)
    {
        const vfft_ztt_cell_t *cell = &vfft_ztt_cells[i];
        if (cell->n != N) continue;
        memset(&c, 0, sizeof c);
        c.route = VFFT_K1_IL_ZTT;
        /* scr: the plain schedule. It is the same chain with the fused kernels of scrambled
         * order and its own rule for tiles. At a power of two it is the only candidate of
         * scrambled order. */
        c.il_scr = scr;
        for (q = 0; q < cell->nf; q++) c.il_zt[q] = cell->chain[q];
        c.il_zt_n = cell->nf;
        _il_dp_push(s, &c); //! without tiles
        /* Each legal tile width is a candidate of its own beside the one without tiles. The
         * race decides, and the row records the width. vfft_ztt_tile_legal_ord says which
         * widths are legal. The widths offered are 16 KB and 32 KB of plane (1024 and 2048
         * complex elements). A width matters only through the stages that it lets fit in the L1
         * data cache: 32 KB is the largest that still leaves room there for the twiddles, and
         * no width below 16 KB admits a stage that 16 KB leaves out. */
        {
            for (q = 0; q < VFFT_ZTT_TILE_LADDER_N; q++)
                if (vfft_ztt_tile_legal_ord(N, cell->chain, cell->nf, (size_t)VFFT_ZTT_TILE_LADDER[q], scr))
                {
                    c.il_tw = VFFT_ZTT_TILE_LADDER[q];
                    _il_dp_push(s, &c);
                }
        }
    }
}

//! Lists ZTURN-T at a power of two, in natural order.
static void _il_dp_enumerate_ztt(int N, vfft_il_cand_sink_t *s)
{
    _il_dp_enumerate_ztt_ord(N, s, 0);
}

/*! Lists ZCP: the shapes of the length (vfft_zcp_shapes). A list that does not fit the array is
 *  reported as dropped candidates, which refuses the length. */
static void _il_dp_enumerate_zcp(int N, vfft_il_cand_sink_t *s)
{
    static vfft_zcp_shape_t z[VFFT_ZCP_SHAPES_MAX]; //! static: large for the stack, and one create plans at a time
    vfft_il_cand_t c;
    const int n = vfft_zcp_shapes(N, vfft_cpu_l1d_bytes(), vfft_cpu_l2_bytes(), z, VFFT_ZCP_SHAPES_MAX);
    int i;
    memset(&c, 0, sizeof c);
    c.route = VFFT_K1_IL_ZCP;
    for (i = 0; i < n && i < VFFT_ZCP_SHAPES_MAX; i++)
    {
        c.il_zc = z[i];
        _il_dp_push(s, &c);
    }
    if (n > VFFT_ZCP_SHAPES_MAX) s->dropped += n - VFFT_ZCP_SHAPES_MAX;
}

/*!
 * @brief Lists ZTURN-T at an odd number times a power of two.
 *
 * These lengths have no table of chains: the chains follow rules. The first and the last
 * radix are 4 or 8, as the first stage and the last stage require; the last may also be 2
 * where the natural last stage allows any number of columns. The odd part of N is cut into
 * the radices 15, 9, 7, 5 and 3, the largest first, and those stand at every choice of inner
 * places. The remaining places take 4 or 8, in every order. A chain has at most 7 stages.
 * Each chain is listed without tiles, and with every width of the list below that is legal.
 * The create applies the same rules again and refuses a radix without a kernel; the lister
 * offers nothing that the create would refuse.
 *
 * @param N    the length
 * @param s    receives the candidates
 * @param scr  1 for the plain schedule, which writes scrambled order
 */
static void _il_dp_enumerate_ztt_odd(int N, vfft_il_cand_sink_t *s, int scr)
{
    //! The tile widths offered, in complex elements: 8, 16, 32 and 48 KB of plane.
    static const int ladder[] = { 512, 1024, 2048, 3072 };
    int mids[VFFT_ZTT_MAX_NF], nm = 0, m = N, i, nf;
    long pw;
    if (!vfft_ztt_odd_band(N)) return;
    while ((m & 1) == 0) m >>= 1;
    for (i = 0; i < VFFT_ZTT_ODD_MIDS_N; i++)
        while (m % VFFT_ZTT_ODD_MIDS[i] == 0) { mids[nm++] = VFFT_ZTT_ODD_MIDS[i]; m /= VFFT_ZTT_ODD_MIDS[i]; }
    pw = N;
    for (i = 0; i < nm; i++) pw /= mids[i];
    for (nf = nm + 2; nf <= VFFT_ZTT_MAX_NF; nf++)
    {
        const int np = nf - nm; //! the places that take a power of two
        /* The last such place is the last stage of the chain. Where the natural last stage
         * allows it (VFFT_ZTT_NAT_ANY_COLS, il/rank1/ztt.h), it may be radix 2 as well. */
        const int term2 = VFFT_ZTT_NAT_ANY_COLS && !scr;
        long mask;
        for (mask = 0; mask < ((1L << np) << term2); mask++)
        {
            int pchain[VFFT_ZTT_MAX_NF], pos[VFFT_ZTT_MAX_NF];
            long prod = 1;
            //! The top bit: the last stage is radix 2, and the low bits choose the rest.
            if (term2 && (mask >> np))
            {
                if ((mask >> (np - 1)) & 1) continue; //! each chain is listed once
                for (i = 0; i < np - 1; i++) { pchain[i] = ((mask >> i) & 1) ? 8 : 4; prod *= pchain[i]; }
                pchain[np - 1] = 2;
                prod *= 2;
            }
            else
                for (i = 0; i < np; i++) { pchain[i] = ((mask >> i) & 1) ? 8 : 4; prod *= pchain[i]; }
            if (prod != pw) continue;
            for (i = 0; i < nm; i++) pos[i] = i + 1;
            for (;;)
            {
                int chain[VFFT_ZTT_MAX_NF], pi = 0, mi = 0, q, k;
                for (i = 0; i < nf; i++)
                    chain[i] = (mi < nm && pos[mi] == i) ? mids[mi++] : pchain[pi++];
                if ((N / chain[0]) % 4 == 0 || (term2 && chain[0] % VFFT_ZTT_VW == 0))
                {
                    vfft_il_cand_t c;
                    memset(&c, 0, sizeof c);
                    c.route = VFFT_K1_IL_ZTT;
                    c.il_scr = scr;
                    for (q = 0; q < nf; q++) c.il_zt[q] = chain[q];
                    c.il_zt_n = nf;
                    _il_dp_push(s, &c); //! without tiles
                    for (q = 0; q < (int)(sizeof ladder / sizeof ladder[0]); q++)
                        if (vfft_ztt_tile_legal_ord(N, chain, nf, (size_t)ladder[q], scr))
                        {
                            c.il_tw = ladder[q];
                            _il_dp_push(s, &c);
                        }
                }
                //! The next choice of inner places for the odd radices.
                k = nm - 1;
                while (k >= 0 && pos[k] == nf - 2 - (nm - 1 - k)) k--;
                if (k < 0) break;
                pos[k]++;
                for (q = k + 1; q < nm; q++) pos[q] = pos[q - 1] + 1;
            }
        }
    }
}

//! Lists the one-kernel transform: every form that has kernels for N.
static void _il_dp_enumerate_mono(int N, vfft_il_cand_sink_t *s)
{
    vfft_il_cand_t c;
    /* Every one-kernel transform of N is a candidate of its own: form 0 is the plain kernel,
     * and the further forms are the fused kernels of N (il/isa/il_solo_registry.h). The
     * measurement decides among them, and against the pairs. */
    for (int mf = 0; mf < vfft_k1_mono_il_nforms(N); mf++)
    {
        if (!vfft_k1_mono_il_form_fn(N, mf, 0) ||
            !vfft_k1_mono_il_form_fn(N, mf, 1))
            continue; //! a form needs both directions
        memset(&c, 0, sizeof c);
        c.route = VFFT_K1_IL_MONO;
        c.il_kv = mf;
        _il_dp_push(s, &c);
    }
}

//! Lists the prime engine: one candidate, when a plan was lent for this length.
static void _il_dp_enumerate_prime(int N, vfft_il_cand_sink_t *s)
{
    vfft_il_cand_t c;
    /* The prime engine is one candidate. Its method and its inner transform are its own
     * choice, measured when it was created (il/rank1/k1_commit.h). Without a lent plan
     * (_k1pr_ctx) it is not a candidate. */
    if (!_k1pr_ctx.plan || _k1pr_ctx.N != N) return;
    memset(&c, 0, sizeof c);
    c.route = VFFT_K1_IL_PRIME;
    _il_dp_push(s, &c);
}

/*!
 * @brief Lists the pairs: every N = R1 x R2 that has kernels, with every combination of
 *        kernel forms.
 *
 * The two radices are not interchangeable: R2 is the radix of the kernel that runs R1 times,
 * and R1 the radix of the kernel that runs R2 times. So R1 x R2 and R2 x R1 are two plans,
 * and the loop lists both. A kernel has several forms, and which is fastest depends on the
 * machine and on the plan around it. So the forms are candidates and not a rule: a faster
 * kernel does not make a faster plan.
 *
 * @param N  the length
 * @param s  receives the candidates
 */
static void _il_dp_enumerate_pairs(int N, vfft_il_cand_sink_t *s)
{
    vfft_il_cand_t c;
    /* The radices of the kernel without twiddles come from the generated table
     * (VFFT_IL_N1T_PAIR_RADICES): no other R2 could pass the test for kernels below. */
    static const int RAD[] = {
#define C(R) R,
        VFFT_IL_N1T_PAIR_RADICES(C)
#undef C
    };
    for (int i = 0; i < (int)(sizeof RAD / sizeof RAD[0]); i++)
    {
        int R2 = RAD[i];
        if (N % R2) continue;
        int R1 = N / R2;
        //! R1 need not be a power of two: the test for kernels below is the stricter one.
        if (R1 < 3 || R1 > 64) continue;
        /* At a power of two fewer candidates are listed: the ones left out lose there, and
         * each would cost a timing. No pair has radix 64; radix 8 and 16 list the tangent
         * kernel only; radix 32 lists all four forms; radix 4 has one. Lengths with odd factors
         * keep every form. The kernels that are not listed here stay in the tables: the
         * backward side has them as its installed forms, and rows that name them still build. */
        const int pow2_cell = (N & (N - 1)) == 0;
        if (pow2_cell && (R1 == 64 || R2 == 64)) continue;
        memset(&c, 0, sizeof c);
        c.R1 = R1; c.R2 = R2;
        if (vfft_il2p_leaf_fn(R2, 0) && vfft_il2p_mid_fn(R1, 0))
        {
            c.route = VFFT_K1_IL_2P_PURE;
            /* The kernel forms (il_kv). The first candidate below keeps the forms that the create
             * installs. Which blocked form is fastest depends on the machine, so every other
             * combination of forms is a candidate too, and the measurement decides. The plain
             * kernels are not listed from radix 32: they hold more values than there are
             * vector registers. Their form code stays valid in a row. */
            {
                /* The forms are listed as what the plan will really run and then written as
                 * codes, so no plan is listed twice: only the combination of the two installed
                 * forms is the first candidate, and the loop skips it. Form 3 is the tangent
                 * kernel, listed wherever it exists. At radix 8 and 16 it is a plain kernel,
                 * which serves an odd count too; both tangent forms of radix 32 are blocked,
                 * and serve an even count only. Form 4 is the tangent kernel with the other
                 * store order. It stays listed where it seldom wins: a different construction
                 * may win on another machine, and the race decides, not a rule. */
                int msv[5], lsv[5], nm, nl, dm, dl;
                /* The forms of each radix come from il/rank1/il2p.h (vfft_il2p_mid_arm_pool,
                 * vfft_il2p_leaf_arm_pool), which the three-stage chain uses too: the same
                 * codes, in the same order. */
                nm = vfft_il2p_mid_arm_pool(R1, msv, &dm);
                nl = vfft_il2p_leaf_arm_pool(R2, lsv, &dl);
#ifndef VFFT_FLOAT // the float library has no tangent kernels: its radices 8 and 16 keep the forms they have
                if (pow2_cell && (R1 == 8 || R1 == 16)) { nm = 1; msv[0] = 3; dm = 3; }
                if (pow2_cell && (R2 == 8 || R2 == 16)) { nl = 1; lsv[0] = 3; dl = 3; }
#endif
                /* The first candidate: the installed form of each kernel (code 0), except that
                 * a radix with one form left names it, so that the row says which kernel ran. */
                c.il_kv = VFFT_IL_KV_PACK(dm == 3 ? 3 : 0, dl == 3 ? 3 : 0);
                _il_dp_push(s, &c);
                for (int mi = 0; mi < nm; mi++)
                    for (int li = 0; li < nl; li++)
                    {
                        if (msv[mi] == dm && lsv[li] == dl)
                            continue; //! the first candidate
                        c.il_kv = VFFT_IL_KV_PACK(msv[mi], lsv[li]);
                        _il_dp_push(s, &c);
                    }
                c.il_kv = 0;
            }
        }
    }
}

/*!
 * @brief Lists the three-stage chains: N = R2 x A x B, with their kernel forms.
 *
 * Every R2 that has a first-stage kernel is tried, with the rest, R1 = N / R2, in every split
 * A x B. vfft_il3p_create holds the rules; a split that it refuses is dropped when it is
 * built. A power of two lists none: every three-stage chain loses to the best pair there,
 * and listing them would only add candidates to time.
 *
 * @param N  the length
 * @param s  receives the candidates
 */
static void _il_dp_enumerate_chain3(int N, vfft_il_cand_sink_t *s)
{
    vfft_il_cand_t c;
    {
        /* The first-stage radices are the pair's, the odd ones too: the three-stage chain
         * serves odd counts, so a length of odd factors only has chains (1215 = 15 x 9 x 9). */
        static const int LEAF3[] = {
#define C(R) R,
            VFFT_IL_N1T_PAIR_RADICES(C)
#undef C
        };
        for (int li = 0; li < (int)(sizeof LEAF3 / sizeof LEAF3[0]); li++)
        {
            const int R2 = LEAF3[li];
            if (N % R2) continue;
            const int R1 = N / R2;
            if (R1 < 9) continue; //! A and B are at least 3 each
            {
                //! A power of two is left to the pairs: there every three-stage chain loses.
                int o = R1;
                while ((o & 1) == 0) o >>= 1;
                if (o == 1) continue;
            }
            /* The three kernels must exist, in both directions, before a split is listed. The
             * create would refuse the others anyway, but a list of every split overflows at
             * large lengths, and an overflow refuses the whole length. */
            if (!vfft_il2p_leaf_fn(R2, 0) || !vfft_il2p_n1_bwd_fn(R2)) continue;
            for (int A = 3; A <= R1 / 2; A++)
            {
                if (R1 % A) continue;
                if (!vfft_il2p_mid_fn(A, 0) || !vfft_il2p_mid_fn(A, 1) ||
                    !vfft_il2p_mid_fn(R1 / A, 0) || !vfft_il2p_t2tg_bwd_fn(R1 / A))
                    continue;
                memset(&c, 0, sizeof c);
                c.route = VFFT_K1_IL_CHAIN3;
                c.R1 = R1; c.R2 = R2;
                c.c3_A = A; c.c3_B = R1 / A;
                _il_dp_push(s, &c);
                /* The kernel forms, as for the pair, with three kernels (VFFT_IL_C3KV_PACK). The
                 * candidate above keeps the three installed forms. Up to 16 combinations are
                 * all listed. Past that, one kernel changes at a time while the other two keep
                 * their installed forms: a shorter list is better than a refused length. */
                {
                    int av[5], bv[5], lv[5], na, nb, nl3, da, db, dl3;
                    na  = vfft_il2p_mid_arm_pool(A, av, &da);
                    nb  = vfft_il2p_mid_arm_pool(R1 / A, bv, &db);
                    nl3 = vfft_il2p_leaf_arm_pool(R2, lv, &dl3);
                    if (na * nb * nl3 <= 16)
                    {
                        for (int ai = 0; ai < na; ai++)
                            for (int bi = 0; bi < nb; bi++)
                                for (int li2 = 0; li2 < nl3; li2++)
                                {
                                    if (av[ai] == da && bv[bi] == db &&
                                        lv[li2] == dl3)
                                        continue;
                                    c.il_kv = VFFT_IL_C3KV_PACK(av[ai], bv[bi], lv[li2]);
                                    _il_dp_push(s, &c);
                                }
                    }
                    else
                    {
                        for (int ai = 0; ai < na; ai++)
                            if (av[ai] != da)
                            {
                                c.il_kv = VFFT_IL_C3KV_PACK(av[ai], db, dl3);
                                _il_dp_push(s, &c);
                            }
                        for (int bi = 0; bi < nb; bi++)
                            if (bv[bi] != db)
                            {
                                c.il_kv = VFFT_IL_C3KV_PACK(da, bv[bi], dl3);
                                _il_dp_push(s, &c);
                            }
                        for (int li2 = 0; li2 < nl3; li2++)
                            if (lv[li2] != dl3)
                            {
                                c.il_kv = VFFT_IL_C3KV_PACK(da, db, lv[li2]);
                                _il_dp_push(s, &c);
                            }
                    }
                    c.il_kv = 0;
                }
            }
        }
    }
}


/*! The cell that the planner asks the policy with: one transform of N, at one thread, in
 *  the interleaved layout, in scrambled order when scr is 1. Every caller of the planner gets
 *  the engines of this cell, whatever its request. for_real is 1 for the child of zr2c, which
 *  the real create plans here (_zr2c_kid_race in il/real/zr2c_build.h), and which the estimate
 *  gives the same engines (est__child_flat in il/estimate/estimate_il.h). */
static inline void vfft_il_dp_cell(int N, int scr, int for_real, vfft_cell_t *cell)
{
    memset(cell, 0, sizeof *cell);
    cell->N = N;
    cell->K = 1;
    cell->rank = 1;
    cell->T = 1;
    cell->layout = VW2_LAY_IL;
    cell->ord = scr ? VW2_ORD_SCR : VW2_ORD_NAT;
    cell->for_real = for_real;
}
/*!
 * @brief Lists every candidate of a length in one order.
 *
 * The policy (vfft_policy_pool, il/planning/policy_il.h) says which engines take part at
 * this length, and in which sequence; the listers say what each engine has. No rule about
 * lengths lives here. The order reaches each lister as scr, and one lister serves both orders
 * where its engine has both.
 *
 * @param N    the length
 * @param ord  the order, a vfft_il_order_t
 * @param s    receives the candidates; the caller sets its for_real
 */
static void _il_dp_enumerate(int N, int ord, vfft_il_cand_sink_t *s)
{
    const int scr = (ord != VFFT_IL_ORD_NATURAL);
    vfft_fam_t pool[VFFT_FAM_NFAM];
    vfft_cell_t cell;
    int np, i;
    vfft_il_dp_cell(N, scr, s->for_real, &cell);
    np = vfft_policy_pool(&cell, pool, VFFT_FAM_NFAM);
    for (i = 0; i < np && i < VFFT_FAM_NFAM; i++)
        switch (pool[i])
        {
        case VFFT_FAM_ZTT_ODD: _il_dp_enumerate_ztt_odd(N, s, scr);  break;
        case VFFT_FAM_MONO:    _il_dp_enumerate_mono(N, s);          break;
        case VFFT_FAM_PAIR:    _il_dp_enumerate_pairs(N, s);         break;
        case VFFT_FAM_CHAIN3:  _il_dp_enumerate_chain3(N, s);        break;
        //! The flat chain is searched later: _il_dp_flat_search.
        case VFFT_FAM_FLAT:    s->flat = 1;                          break;
        case VFFT_FAM_ZTT:     _il_dp_enumerate_ztt_ord(N, s, scr);  break;
        case VFFT_FAM_ZCP:     _il_dp_enumerate_zcp(N, s);           break;
        //! FCP is searched later too: _il_dp_fcp_search.
        case VFFT_FAM_FCP:     s->fcp = 1;                           break;
        case VFFT_FAM_FS:      _il_dp_enumerate_fs(N, s, scr);       break;
        case VFFT_FAM_PRIME:   _il_dp_enumerate_prime(N, s);        break;
        default:                                                     break;
        }
}

//! Compares two candidates by time, for qsort.
static int _il_dp_cand_cmp(const void *a, const void *b)
{
    double x = ((const vfft_il_cand_t *)a)->cost_ns;
    double y = ((const vfft_il_cand_t *)b)->cost_ns;
    return x < y ? -1 : (x > y ? 1 : 0);
}

//! @}

/*!
 * @name The heats
 *
 * Each candidate is first timed alone (_il_dp_bench_dir): its inner choices, its check, its
 * own time, then a pause. Those times are taken one after another, each at another moment of
 * the machine's state, so they do not rank the candidates. The candidates that passed
 * therefore meet in heats (il/planning/heats.h): groups of at most VFFT_IL_DP_HEAT, each one
 * race in which the candidates alternate round by round. The best of each heat go on to the
 * next round of heats, and the last heat orders the candidates of the configuration.
 *
 * A sample in a heat is a number of runs back to back on the same input, at least
 * VFFT_IL_DP_HEAT_MIN_REPS of them and at least VFFT_IL_DP_HEAT_SAMPLE_NS long: the speed of
 * steady repeated use, which is what the caller of a plan sees. A sample of one run after a
 * fresh copy of the input measures something else, and ranks some engines differently. One
 * untimed run opens each sample, because the other candidates of the heat push a candidate's
 * tables out of the cache between its samples. Out of place the input is written once. In
 * place a candidate transforms its own output, so the input is restored before each sample
 * and every 32 runs inside it. Each candidate is built again from its description, which
 * carries the choices that its own timing measured, and is checked again before it races.
 * The plans of one heat together stay under VFFT_IL_DP_HEAT_BYTES.
 * @{
 */
//! The most candidates in one heat.
#define VFFT_IL_DP_HEAT        VFFT_HEATS_MAX
//! The rounds of a heat.
#define VFFT_IL_DP_HEAT_ROUNDS 15
//! The memory that the plans of one heat may hold together.
#define VFFT_IL_DP_HEAT_BYTES  ((size_t)512 << 20)
//! The bytes of a plan for each point, as an estimate: tables, planes, a 2D child plan.
#define VFFT_IL_DP_HEAT_PLAN_B 256u
#define VFFT_IL_DP_HEAT_SAMPLE_NS 2.0e6 //!< the least time of a sample: 2 ms at the speed of the fastest candidate
#define VFFT_IL_DP_HEAT_MIN_REPS  8     //!< and the least number of runs in it

//! One candidate of a heat.
typedef struct
{
    vfft_il_dp_context_t *ctx;
    const vfft_il_cand_t *c;
    _il_dp_built_t b;
    int N, bwd;
    unsigned calls;
} _il_dp_heat_arm_t;
//! What a round of heats needs: the work area, the configuration and the candidates.
typedef struct { vfft_il_dp_context_t *ctx; int N, ord, verbose, nheat; vfft_il_cand_t *cand; } _il_dp_heat_ctx_t;
//! Writes a candidate as text for the log: its engine, its chain or split, its tile width.
static void _il_dp_cand_str(const vfft_il_cand_t *c, char *s, size_t sz)
{
    int off = 0, i;
    const char *r = c->route == VFFT_K1_IL_ZTT ? "ztt" : c->route == VFFT_K1_IL_ZCP ? "zcp"
                  : c->route == VFFT_K1_IL_FCP ? "fcp" : c->route == VFFT_K1_IL_FS ? "fs" : c->route == VFFT_K1_IL_FLAT ? "flat"
                  : c->route == VFFT_K1_IL_PRIME ? "prime" : c->route == VFFT_K1_IL_CHAIN3 ? "chain3"
                  : c->route == VFFT_K1_IL_2P_PURE ? "pair" : c->route == VFFT_K1_IL_MONO ? "mono" : "?";
    off += snprintf(s + off, sz - (size_t)off, "%s", r);
    if (c->route == VFFT_K1_IL_ZCP)
    {
        char zs[80];
        snprintf(s + off, sz - (size_t)off, " %s", vfft_zcp_shape_text(&c->il_zc, zs, sizeof zs));
        return;
    }
    if (c->route == VFFT_K1_IL_FCP)
    {
        char zs[80];
        vfft_fcp_shape_t z;
        _fcp_of_cand(&z, c);
        snprintf(s + off, sz - (size_t)off, " %s", vfft_fcp_shape_text(&z, zs, sizeof zs));
        return;
    }
    if (c->route == VFFT_K1_IL_FLAT)
        for (i = 0; i < c->il_fl_n && off < (int)sz - 8; i++) off += snprintf(s + off, sz - (size_t)off, "%c%d", i ? '.' : ' ', c->il_fl[i]);
    else if (c->il_zt_n)
        for (i = 0; i < c->il_zt_n && off < (int)sz - 8; i++) off += snprintf(s + off, sz - (size_t)off, "%c%d", i ? '.' : ' ', c->il_zt[i]);
    else if (c->R1 || c->R2)
        off += snprintf(s + off, sz - (size_t)off, " %dx%d", c->R1, c->R2);
    if (c->route == VFFT_K1_IL_FS && c->il_kv)
        off += snprintf(s + off, sz - (size_t)off, " form%d", c->il_kv);
    if (c->il_tw > 0 && off < (int)sz - 8)
        snprintf(s + off, sz - (size_t)off, " w%d", c->il_tw);
}
//! Runs the candidate of a heat once.
static void _il_dp_heat_arm_run(void *v)
{
    _il_dp_heat_arm_t *a = (_il_dp_heat_arm_t *)v;
    /* In place, a candidate transforms its own output: the input is restored every 32 runs, as
     * in the timing of one candidate. */
    if (a->ctx->inplace && (++a->calls & 31u) == 0)
        memcpy(a->ctx->z_in, a->ctx->z_orig, (size_t)a->N * 2u * sizeof(vfft_real));
    (void)_il_dp_exec_dir(a->ctx, a->c, &a->b, a->bwd);
}
//! Restores the input before a sample of an in-place heat.
static void _il_dp_heat_reset(void *v)
{
    const _il_dp_heat_ctx_t *h = (const _il_dp_heat_ctx_t *)v;
    memcpy(h->ctx->z_in, h->ctx->z_orig, (size_t)h->N * 2u * sizeof(vfft_real));
}
/*!
 * @brief One heat: builds its candidates again, checks them again, and times them against
 *        each other.
 *
 * @param hv   the work area, the configuration and the candidates (_il_dp_heat_ctx_t)
 * @param idx  the n candidates of this heat, as indices into the list
 * @param n    how many
 * @param ns   receives the time of each; 1e18 for a candidate that no longer builds or
 *             passes, which is then out of the race
 */
static void _il_dp_heat(void *hv, const int *idx, int n, double *ns)
{
    _il_dp_heat_ctx_t *h = (_il_dp_heat_ctx_t *)hv;
    vfft_il_dp_context_t *ctx = h->ctx;
    const int N = h->N, bwd = ctx->role_run ? ctx->role_bwd : 0;
    static _il_dp_heat_arm_t arm[VFFT_IL_DP_HEAT]; //! static: too large for the stack; one create plans at a time
    vfft_race_arm_t ra[VFFT_IL_DP_HEAT];
    double rns[VFFT_IL_DP_HEAT], fast = 1e18;
    int map[VFFT_IL_DP_HEAT], na = 0, k, reps;
    for (k = 0; k < n; k++)
    {
        vfft_il_cand_t *c = &h->cand[idx[k]];
        double g;
        ns[k] = 1e18;
        if (_il_dp_build(N, c, &arm[na].b, ctx->inplace) != 0)
        { c->cost_ns = 1e18; continue; }
        memcpy(ctx->z_in, ctx->z_orig, (size_t)N * 2u * sizeof(vfft_real));
        //! Checked right after its build, while the copied row order of a four-step is its own.
        g = _il_dp_exec(ctx, c, &arm[na].b) == 0 ? _il_dp_gate_err(ctx, N, c) : -1.0;
        if (!(g >= 0.0) || g > VFFT_IL_DP_GATE_TOL)
        { _il_dp_free(&arm[na].b); c->cost_ns = 1e18; continue; }
        arm[na].ctx = ctx; arm[na].c = c; arm[na].N = N; arm[na].bwd = bwd; arm[na].calls = 0;
        if (c->cost_ns < fast) fast = c->cost_ns;
        map[na] = k;
        ra[na].name = "il-dp"; ra[na].run = _il_dp_heat_arm_run; ra[na].ctx = &arm[na];
        na++;
    }
    if (na == 0) return;
    //! The runs in a sample, from the time of the fastest candidate when it was timed alone.
    reps = (int)(VFFT_IL_DP_HEAT_SAMPLE_NS / (fast > 1.0 && fast < 1e17 ? fast : VFFT_IL_DP_HEAT_SAMPLE_NS));
    if (reps < VFFT_IL_DP_HEAT_MIN_REPS) reps = VFFT_IL_DP_HEAT_MIN_REPS;
    if (reps > (1 << 20)) reps = 1 << 20;
    //! The input, once: out of place it is not overwritten.
    memcpy(ctx->z_in, ctx->z_orig, (size_t)N * 2u * sizeof(vfft_real));
    {
        //! Single-thread candidates: a pause first, and one untimed run before each sample.
        const vfft_race_proto_t proto = { VFFT_IL_DP_HEAT_ROUNDS, reps, VFFT_RACE_MIN, 1, 1,
                                          ctx->inplace ? _il_dp_heat_reset : NULL, h, 1, 1 };
        vfft_race_run(&proto, ra, na, rns);
    }
    h->nheat++;
    if (h->verbose)
        fprintf(stderr, "  [il-dp] N=%d ord=%d heat %d: %d arm(s), %d round(s), reps %d\n", N, h->ord, h->nheat, na,
                VFFT_IL_DP_HEAT_ROUNDS, reps);
    for (k = 0; k < na; k++)
    {
        ns[map[k]] = rns[k];
        if (h->verbose)
        {
            char cs[96];
            _il_dp_cand_str(arm[k].c, cs, sizeof cs);
            fprintf(stderr, "  [il-dp]     %-36s bench %10.1f  heat %10.1f ns\n", cs, arm[k].c->cost_ns, rns[k]);
        }
        _il_dp_free(&arm[k].b);
    }
}
/*!
 * @brief Ranks the candidates of a configuration by heats.
 *
 * The candidates that passed race in heats, and the list is put in order: first the
 * candidates of the last heat, in its order and with its times; then the others, by the times
 * of their own timings; last the candidates that are out.
 *
 * @param ctx      the work area
 * @param N        the length
 * @param ord      the order
 * @param cand     the candidates, each with its own time; put in order
 * @param ncand    how many
 * @param verbose  1 prints the heats
 * @return how many candidates are still in; 0 refuses the configuration
 */
static int _il_dp_screen(vfft_il_dp_context_t *ctx, int N, int ord, vfft_il_cand_t *cand, int ncand, int verbose)
{
    _il_dp_heat_ctx_t hc;
    int *idx = (int *)vfft_plain_malloc(sizeof(int) * (size_t)ncand), top[VFFT_IL_DP_HEAT], nl = 0, nt, heats = 0, cap, i, k;
    double tns[VFFT_IL_DP_HEAT];
    vfft_il_cand_t *tmp = (vfft_il_cand_t *)vfft_plain_malloc(sizeof(vfft_il_cand_t) * (size_t)ncand);
    size_t per = (size_t)N * VFFT_IL_DP_HEAT_PLAN_B;
    /* Out of memory for the heats: the configuration is refused. It is never ranked by the
     * times that were taken one after another. */
    if (!idx || !tmp)
    {
        fprintf(stderr, "[il-dp] N=%d ord=%d: no memory for the screening's heats -- cell refused\n", N, ord);
        free(idx); free(tmp);
        return 0;
    }
    for (i = 0; i < ncand; i++)
        if (cand[i].cost_ns < 1e17) idx[nl++] = i;
    //! The size of a heat, from the memory that its plans may hold together.
    cap = (int)(VFFT_IL_DP_HEAT_BYTES / (per ? per : 1));
    if (cap > VFFT_IL_DP_HEAT) cap = VFFT_IL_DP_HEAT;
    if (cap < 2) cap = 2;
    hc.ctx = ctx; hc.N = N; hc.ord = ord; hc.verbose = verbose; hc.nheat = 0; hc.cand = cand;
    nt = nl >= 2 ? vfft_heats_run(_il_dp_heat, &hc, idx, nl, cap, VFFT_IL_DP_HEAT, cap >= 12 ? 3 : 1, top, tns, &heats) : 0;
    k = 0;
    //! First the candidates of the last heat, in its order and with its times.
    for (i = 0; i < nt; i++)
    {
        tmp[k] = cand[top[i]];
        tmp[k].cost_ns = tns[i];
        k++;
        cand[top[i]].cost_ns = -1.0; //! marks it as placed
    }
    //! Then the others, by their own times; the candidates that are out come last.
    {
        const int rest0 = k;
        for (i = 0; i < ncand; i++)
            if (cand[i].cost_ns >= 0.0) tmp[k++] = cand[i];
        qsort(tmp + rest0, (size_t)(k - rest0), sizeof(tmp[0]), _il_dp_cand_cmp);
    }
    memcpy(cand, tmp, sizeof(cand[0]) * (size_t)ncand);
    for (i = 0, nl = 0; i < ncand; i++) if (cand[i].cost_ns < 1e17) nl++;
    if (verbose && nt > 0)
        fprintf(stderr, "  [il-dp] N=%d ord=%d screening: %d live, heats of %d, %d heat(s), %d rounds -> "
                        "route=%d %dx%d %.1f ns\n", N, ord, nl, cap, heats, VFFT_IL_DP_HEAT_ROUNDS,
                cand[0].route, cand[0].R1, cand[0].R2, cand[0].cost_ns);
    free(idx); free(tmp);
    return nl;
}

//! @}

/*!
 * @name The race for one configuration, and its rows
 * @{
 */

/*!
 * @brief Finds the fastest plan of one configuration: a length in one order, in the placement
 *        and the role that the work area is set to.
 *
 * In order: the candidates are listed; the reference of the length is computed; each
 * candidate is run once and checked against it, and one that fails is dropped, never ranked;
 * each one that passes is timed alone; the heats rank them; and the backward kernel forms of
 * the winner are chosen. The best candidates are remembered in the work area.
 *
 * @param ctx      the work area
 * @param N        the length
 * @param ord      the order, a vfft_il_order_t
 * @param best     receives the winner; may be NULL
 * @param verbose  1 prints every candidate
 * @return the time of the winner in nanoseconds; 1e18 when the configuration is refused, or
 *         has no candidate that runs
 */
static double vfft_il_dp_plan(vfft_il_dp_context_t *ctx, int N, int ord,
                              vfft_il_cand_t *best, int verbose)
{
    if (N > ctx->max_N) return 1e18;
    /* A replay plans from its rows only: neither a measurement nor a result remembered from one
     * (common/support/replay.h). */
    if (vfft_replay_refuse("the 1D length N = %d: the create would rank its engines (vfft_il_dp_plan)", N))
        return 1e18;

    vfft_il_dp_entry_t *e = _il_dp_lookup(ctx, N, ord);
    //! A remembered result is returned as it stands.
    if (e && ctx->believe_cached_cost)
    {
        ctx->n_cache_hits++;
        if (best && e->n_top) *best = e->top[0];
        return e->n_top ? e->top[0].cost_ns : 1e18;
    }

    vfft_il_cand_t cand[VFFT_IL_DP_MAX_CAND];
    int ncand, want_flat = 0, want_fcp = 0;

    if (e)
    {
        /* A remembered result that is measured again: its kept candidates are the list, so that
         * one that noise ranked too low last time can rise. */
        ncand = e->n_top;
        for (int i = 0; i < ncand; i++) cand[i] = e->top[i];
        ctx->n_cache_hits++;
    }
    else
    {
        vfft_il_cand_sink_t sink = { cand, 0, 0, 0, ctx->role_run != NULL, 0 };
        _il_dp_enumerate(N, ord, &sink);
        ncand = sink.n;
        want_flat = sink.flat;
        want_fcp = sink.fcp;

        /* A list that was cut refuses the configuration. The winner of a part of the list
         * would look like the result of a full search, and the part is biased: what overflows
         * is what was listed last. The remedy is a larger VFFT_IL_DP_MAX_CAND. */
        if (sink.dropped)
        {
            fprintf(stderr,
                    "[il-dp] N=%d ord=%d: CANDIDATE OVERFLOW — %d enumerated, "
                    "cap %d, %d DROPPED (highest-nf chains first). The search "
                    "space was TRUNCATED, so any winner would be the best of a "
                    "biased subset. Raise VFFT_IL_DP_MAX_CAND. REFUSING this "
                    "cell.\n",
                    N, ord, sink.n + sink.dropped, VFFT_IL_DP_MAX_CAND,
                    sink.dropped);
            return 1e18;
        }
    }
    /* A role that runs the candidate backward never runs its forward transform. The forward
     * kernel forms of a pair or of a three-stage chain then all give one plan, so only the
     * candidate with the installed forms stays. Its backward forms are chosen below. */
    if (ncand > 0 && ctx->role_run && ctx->role_bwd && !e)
    {
        int k = 0, i;
        for (i = 0; i < ncand; i++)
            if (!((cand[i].route == VFFT_K1_IL_2P_PURE || cand[i].route == VFFT_K1_IL_CHAIN3) && cand[i].il_kv != 0))
                cand[k++] = cand[i];
        ncand = k;
    }
    if (ncand <= 0 && !want_flat && !want_fcp) return 1e18;

    /* One reference for the whole configuration, computed before any candidate runs and
     * shared by all of them, and by the other order at this length. If it cannot be trusted,
     * the configuration is refused: a search without the check is worse than no search. */
    if (_il_dp_ref_build(ctx, N) != 0)
    {
        if (verbose)
            fprintf(stderr, "  [il-dp] N=%d ord=%d NO TRUSTED REFERENCE"
                            " -- cell refused\n", N, ord);
        return 1e18;
    }
    if (want_flat) //! the flat chain: the finalists of its search, which checks against this reference
        ncand += _il_dp_flat_search(ctx, N, ord != VFFT_IL_ORD_NATURAL, cand + ncand,
                                    VFFT_IL_DP_MAX_CAND - ncand, verbose);
    if (want_fcp)
        ncand += _il_dp_fcp_search(ctx, N, 1, cand + ncand, VFFT_IL_DP_MAX_CAND - ncand, verbose);
    if (ncand <= 0) return 1e18;

    //! Each candidate: run once, checked, and timed alone.
    int nlive = 0;
    for (int i = 0; i < ncand; i++)
    {
        cand[i].cost_ns = 1e18;
        {
            const int rc1 = _il_dp_run_once(ctx, N, &cand[i]);
            if (rc1 != 0)
            {
                if (verbose)
                    fprintf(stderr, "  [il-dp] N=%d ord=%d cand %d not a candidate: %s\n",
                            N, ord, i,
                            rc1 == -1 ? "no such kernel (build refused)"
                                      : "BUILT but the executor refused it");
                continue;
            }
        }
        double gerr = _il_dp_gate_err(ctx, N, &cand[i]);
        if (!(gerr >= 0.0) || gerr > VFFT_IL_DP_GATE_TOL) //! written so that a NaN fails
        {
            if (verbose)
            {
                if (gerr < 0.0)
                    fprintf(stderr, "  [il-dp] N=%d ord=%d cand %d FAILED GATE"
                            " (refused: no permutation map for route %d, or a"
                            " non-finite output)\n", N, ord, i, cand[i].route);
                else
                    fprintf(stderr, "  [il-dp] N=%d ord=%d cand %d FAILED GATE"
                            " relerr=%.3e\n", N, ord, i, gerr);
            }
            continue;
        }
        cand[i].cost_ns = _il_dp_bench(ctx, N, &cand[i]);
        if (cand[i].cost_ns < 1e17) nlive++;
        if (verbose)
        {
            /* The log prints the chain itself and not only its length: two chains of five stages
             * can differ by less than two percent, and the log must tell them apart. */
            char ch[80];
            int  cn = 0;
            //! ZTURN-T carries its chain in il_zt.
            for (int s = 0; s < cand[i].il_zt_n; s++)
                cn += snprintf(ch + cn, sizeof ch - (size_t)cn, "%s%d",
                               s ? "." : "", cand[i].il_zt[s]);
            if (cand[i].route == VFFT_K1_IL_ZCP) //! its text names its blocks too
                cn = vfft_zcp_shape_text(&cand[i].il_zc, ch, sizeof ch)[0] != 0;
            if (cand[i].route == VFFT_K1_IL_FCP)
            {
                vfft_fcp_shape_t z;
                _fcp_of_cand(&z, &cand[i]);
                cn = vfft_fcp_shape_text(&z, ch, sizeof ch)[0] != 0;
            }
            if (!cn) snprintf(ch, sizeof ch, "-");
            /* The tile width is printed too: two candidates that differ only in it would
             * otherwise print the same, and a log that cannot tell its candidates apart cannot
             * be checked. */
            char wbuf[24];
            const int twc = cand[i].il_tw;
            if (twc > 0)
                snprintf(wbuf, sizeof wbuf, " w=%dKB", (int)(twc * VFFT_CX_BYTES / 1024));
            else
                snprintf(wbuf, sizeof wbuf, " w=untiled");
            fprintf(stderr, "  [il-dp] N=%d ord=%d route=%d eng=%s %dx%d "
                    "chain=%s%s -> %.1f ns (gate %.1e)\n",
                    N, ord, cand[i].route,
                    cand[i].route == VFFT_K1_IL_ZTT ? "ztt" : cand[i].route == VFFT_K1_IL_ZCP ? "zcp"
                    : cand[i].route == VFFT_K1_IL_FCP ? "fcp" : cand[i].route == VFFT_K1_IL_FS ? "fs"
                    : cand[i].route == VFFT_K1_IL_PRIME ? (_k1pr_ctx.plan && _k1pr_ctx.plan->method ? "rader" : "bluestein") : "-",
                    cand[i].R1, cand[i].R2, ch,
                    wbuf, cand[i].cost_ns, gerr);
        }
    }
    if (!nlive) return 1e18;

    nlive = _il_dp_screen(ctx, N, ord, cand, ncand, verbose); //! the ranking, by heats
    if (!nlive) return 1e18;

    /* The backward kernel forms, on the winner. They cannot change the order of the list,
     * which is by forward time: this only completes the plan that won. */
    if ((cand[0].route == VFFT_K1_IL_2P_PURE || cand[0].route == VFFT_K1_IL_CHAIN3) &&
        !(ctx->role_run && !ctx->role_bwd)) //! a role that runs forward only has no backward transform
        (void)_il_dp_race_bwd(ctx, N, &cand[0], verbose);

    /* A full race: the candidates for the race at T threads are kept (the fam field), in the
     * order of the heats: every candidate of ZTURN-T and of the flat chain, every shape of ZCP
     * that can thread, and the best of each other engine. A shape of ZCP that cannot thread is
     * kept when it is the engine's best on one thread. FCP runs these chains on one thread: at T it
     * searches others (_il_dp_fcp_search). */
    if (!e)
    {
        const int o = (ord != VFFT_IL_ORD_NATURAL);
        int cnt[16], i, left = 0;
        memset(cnt, 0, sizeof cnt);
        ctx->fam_n[o] = 0;
        for (i = 0; i < nlive; i++)
        {
            const int r = cand[i].route;
            const int threads = (r == VFFT_K1_IL_ZTT || r == VFFT_K1_IL_FLAT ||
                                 (r == VFFT_K1_IL_ZCP && vfft_zcp_plan_legal(N, &cand[i].il_zc, 2)));
            if (cand[i].cost_ns >= 1e17 || r < 0 || r >= 16 || (!threads && cnt[r] >= 1))
                continue;
            cnt[r]++;
            if (ctx->fam_n[o] < VFFT_IL_DP_FAM_MAX)
                ctx->fam[o][ctx->fam_n[o]++] = cand[i];
            else
                left++;
        }
        if (left)
            fprintf(stderr, "[il-dp] N=%d ord=%d: the race at T threads has room for %d candidates; %d more, the "
                            "slowest on one thread, are left out\n", N, ord, VFFT_IL_DP_FAM_MAX, left);
        ctx->fam_N[o] = N;
        ctx->fam_ip[o] = ctx->inplace;
        ctx->fam_role[o] = ctx->role_key;
    }

    if (!e) e = _il_dp_insert(ctx, N, ord);
    if (e)
    {
        /* Only candidates that run are remembered. Remembering the ones that are out would hand
         * the next pass a list of plans that cannot run. */
        int keep = nlive < ctx->beam ? nlive : ctx->beam;
        if (keep > VFFT_IL_DP_TOPK_MAX) keep = VFFT_IL_DP_TOPK_MAX;
        e->n_top = keep;
        for (int i = 0; i < keep; i++) e->top[i] = cand[i];
    }
    if (best) *best = cand[0];
    return cand[0].cost_ns;
}


/*! Writes the child plan of a four-step that won onto its row (il/rank1/k1_fourstep.h). The
 *  private store of the race holds it (_k1fs_ctx.W). A row that is left without its child is
 *  stale: its length is measured again at its next create. */
static void _il_dp_bank_fs_child(vw2_store_t *st, int N, int scr, int inplace, const vfft_il_cand_t *c)
{
    const vw2_rec_t *r = vw2__oop_k1_scan_pl(st, N, VW2_LAY_IL, scr, inplace ? VW2_PL_IP : VW2_PL_OOP, 1);
    if (!r || !_k1fs_ctx.W || _k1fs_row_put_child(st, r, _k1fs_ctx.W, c->R1, c->R2, inplace, 1) != VW2_OK)
        fprintf(stderr, "vfft: the four-step's child at N=%d (%dx%d, %s) NOT banked on its row -- the cell will re-race\n",
                N, c->R1, c->R2, scr ? "scr" : "nat");
}
//! Tells whether two rows hold the same value in a field, or both hold none.
static int _il_dp_same_field(const vw2_rec_t *a, const vw2_rec_t *b, const char *name)
{
    const char *x = vw2_rec_get(a, name), *y = vw2_rec_get(b, name);
    return x && y ? strcmp(x, y) == 0 : x == y;
}
/*!
 * @brief Writes the backward kernel forms of a pair or of a three-stage chain on the row of the
 *        backward direction (dir=bwd).
 *
 * The row is written only when the forms were measured. A choice that was not measured must
 * leave no row at all: a row of zeros would claim a measurement that never happened. il_bkv_raced
 * says that the pass ran, and a result of 0, the installed forms, is then written as an explicit
 * 0, so that a measured row can be told from a missing one.
 *
 * A length and a placement have one such row for both orders, and a plan uses it only when the
 * row names the plan's own radices. So a winner of scrambled order leaves a row with other radices
 * alone: that one serves the plan of natural order.
 *
 * @param st       the store
 * @param N        the length
 * @param inplace  1 for the row of the in-place placement
 * @param scr      1 for a winner of scrambled order
 * @param c        the winner
 * @return the number of rows written
 */
static int _il_dp_bank_bwd(vw2_store_t *st, int N, int inplace, int scr, const vfft_il_cand_t *c)
{
    vw2_rec_t br;
    const vw2_rec_t *old;
    const char *why = NULL;
    if (!c->il_bkv_raced || (c->route != VFFT_K1_IL_2P_PURE && c->route != VFFT_K1_IL_CHAIN3))
        return 0;
    if (vw2_oop_rec_k1_bwd(&br, N, c->route, c->R1, c->R2, c->il_bkv, c->il_bkv_ns, "race", &why) != VW2_OK)
    {
        fprintf(stderr, "  [il-dp] N=%d bwd bank REFUSED: %s\n", N, why ? why : "?");
        return 0;
    }
    if (inplace) br.key.pl = VW2_PL_IP; //! the in-place placement has its own backward row
    /* The chain that the backward forms were measured with: a replay uses them only on that same
     * chain. */
    if (c->route == VFFT_K1_IL_CHAIN3)
    {
        char cb[48];
        snprintf(cb, sizeof cb, "%d.%d.%d", c->R2, c->c3_A, c->c3_B);
        (void)vw2_rec_set(&br, 1, "il_chain", cb);
    }
    old = scr ? vw2__oop_find_k1_bwd_pl(st, N, br.key.pl) : NULL;
    if (old && !(_il_dp_same_field(old, &br, "il_route") && _il_dp_same_field(old, &br, "il_pair") &&
                 _il_dp_same_field(old, &br, "il_chain")))
    {
        vw2_rec_free(&br);
        return 0;
    }
    if (vw2_bank(st, &br) == VW2_OK)
        return 1;
    vw2_rec_free(&br);
    return 0;
}
/*!
 * @brief Writes the winners of a length as rows of the wisdom store.
 *
 * The winner of natural order goes on the row of natural order: the engine, its
 * factorization, its tile width, its kernel forms and its time, and for a four-step in the
 * super-band form its column chain. The winner of scrambled order goes on the row of scrambled
 * order; the two orders never share a row. When the backward kernel forms were measured, they go
 * on a row of their own, keyed by the backward direction (_il_dp_bank_bwd). Only rows of the
 * interleaved layout are written here.
 *
 * @param st       the store; the caller opens it and saves it
 * @param N        the length
 * @param inplace  1 for the rows of the in-place placement
 * @param nat      the winner of natural order, or NULL
 * @param scr      the winner of scrambled order, or NULL
 * @return the number of rows written
 */
static int vfft_il_dp_emit_wisdom(vw2_store_t *st, int N, int inplace,
                                  const vfft_il_cand_t *nat,
                                  const vfft_il_cand_t *scr)
{
    int lines = 0;
    if (!st) return 0;

    //! The row of natural order.
    {
        int il_ok = (nat && nat->cost_ns < 1e17);
        if (il_ok)
        {
            vfft_oop_il_entry_t e;
            memset(&e, 0, sizeof e);
            e.N = N;
            e.K = 1;              //! one transform
            e.kind = VFFT_OOP_KIND_BAILEY2V;
            e.place_ip = inplace; //! the placement of the row, which is the one-thread row
            e.k1_il_route = nat->route;
            e.il_R1 = nat->R1;
            e.il_R2 = nat->R2;
            e.il_kv = nat->il_kv; //! the measured forms; an explicit 0 when the installed forms won
            e.il_kv_raced = 1;
            if (nat->route == VFFT_K1_IL_CHAIN3)
            {
                e.il_c3[0] = nat->R2;
                e.il_c3[1] = nat->c3_A;
                e.il_c3[2] = nat->c3_B;
            }
            if (nat->route == VFFT_K1_IL_FLAT)
            {
                memcpy(e.il_fl, nat->il_fl, sizeof e.il_fl);
                e.il_fl_n = nat->il_fl_n;
                memcpy(e.il_flf, nat->il_flf, sizeof e.il_flf);
                e.il_tw = nat->il_tw;
                memcpy(e.il_rd, nat->il_rd, sizeof e.il_rd);
                e.il_rd_n = nat->il_rd_n;
                e.il_rdw = nat->il_rdw;
            }
            if (nat->route == VFFT_K1_IL_ZTT)
            {
                memcpy(e.il_zt, nat->il_zt, sizeof e.il_zt);
                e.il_zt_n = nat->il_zt_n;
                e.il_tw = nat->il_tw;
            }
            if (nat->route == VFFT_K1_IL_ZCP)
                _zcp_to_row(&e, &nat->il_zc);
            if (nat->route == VFFT_K1_IL_FCP)
                _fcp_to_row(&e, nat);
            e.ns = nat->cost_ns;
            if (vw2_oop_bank_k1_il(st, &e) == VW2_OK)
                lines++;
            //! A four-step in the super-band form: its column chain, in the field il_sb.
            if (nat->route == VFFT_K1_IL_FS && nat->il_kv == 1 && nat->il_zt_n >= 2)
            {
                const vw2_rec_t *r = vw2__oop_k1_scan_pl(st, N, VW2_LAY_IL, 0, inplace ? VW2_PL_IP : VW2_PL_OOP, 1);
                char cb[48];
                int off = 0, k;
                for (k = 0; k < nat->il_zt_n && off < (int)sizeof cb - 4; k++)
                    off += snprintf(cb + off, sizeof cb - (size_t)off, "%s%d", k ? "." : "", nat->il_zt[k]);
                if (r) vw2_update_field(st, &r->key, "il_sb", cb);
            }
            if (nat->route == VFFT_K1_IL_FS)
                _il_dp_bank_fs_child(st, N, 0, inplace, nat);
        }
        if (il_ok)
            lines += _il_dp_bank_bwd(st, N, inplace, 0, nat);
    }
    /* The row of scrambled order: the whole description of its winner, never merged with the
     * row of natural order. */
    if (scr && scr->cost_ns < 1e17 && scr->route > VFFT_K1_IL_NONE)
    {
        vfft_oop_il_entry_t e;
        memset(&e, 0, sizeof e);
        e.N = N;
        e.K = 1;
        e.kind = VFFT_OOP_KIND_BAILEY2V;
        e.place_ip = inplace; //! the placement of the row, which is the one-thread row
        e.k1_il_route = scr->route;
        e.il_R1 = scr->R1;
        e.il_R2 = scr->R2;
        e.il_kv = scr->il_kv;
        e.il_kv_raced = 1;
        if (scr->route == VFFT_K1_IL_CHAIN3)
        {
            e.il_c3[0] = scr->R2;
            e.il_c3[1] = scr->c3_A;
            e.il_c3[2] = scr->c3_B;
        }
        if (scr->route == VFFT_K1_IL_FLAT)
        {
            memcpy(e.il_fl, scr->il_fl, sizeof e.il_fl);
            e.il_fl_n = scr->il_fl_n;
            memcpy(e.il_flf, scr->il_flf, sizeof e.il_flf);
            e.il_tw = scr->il_tw;
            memcpy(e.il_rd, scr->il_rd, sizeof e.il_rd);
            e.il_rd_n = scr->il_rd_n;
            e.il_rdw = scr->il_rdw;
        }
        if (scr->route == VFFT_K1_IL_ZTT)
        {
            memcpy(e.il_zt, scr->il_zt, sizeof e.il_zt);
            e.il_zt_n = scr->il_zt_n;
            e.il_tw = scr->il_tw;
        }
        e.ord_scr = 1;
        e.ns = scr->cost_ns;
        if (vw2_oop_bank_k1_il(st, &e) == VW2_OK)
        {
            lines++;
            if (scr->route == VFFT_K1_IL_FS)
                _il_dp_bank_fs_child(st, N, 1, inplace, scr);
            lines += _il_dp_bank_bwd(st, N, inplace, 1, scr);
        }
    }
    return lines;
}

/*! Plans a length in the order and the placement of the request and writes the winner as its
 *  row: the whole of measuring and recording one length. The other order has a row of its own,
 *  which the first request for it measures. scr: 1 for scrambled order. Returns the number of
 *  rows written; the backward kernel forms of a pair or of a three-stage chain are one more. */
static int vfft_il_dp_plan_and_bank(vfft_il_dp_context_t *ctx, vw2_store_t *st, int N,
                                    int inplace, int scr, int verbose)
{
    vfft_il_cand_t best;
    ctx->inplace = inplace ? 1 : 0;
    if (vfft_il_dp_plan(ctx, N, scr ? VFFT_IL_ORD_SCRAMBLED : VFFT_IL_ORD_NATURAL, &best, verbose) >= 1e17)
        return 0;
    return vfft_il_dp_emit_wisdom(st, N, inplace, scr ? NULL : &best, scr ? &best : NULL);
}

/*! Gives the remembered candidates of a configuration, the fastest first, planning it first if
 *  needed. Returns how many were written to out. */
static int vfft_il_dp_rank(vfft_il_dp_context_t *ctx, int N, int ord,
                           vfft_il_cand_t *out, int max_out)
{
    vfft_il_cand_t ignored;
    (void)vfft_il_dp_plan(ctx, N, ord, &ignored, 0);
    vfft_il_dp_entry_t *e = _il_dp_lookup(ctx, N, ord);
    if (!e) return 0;
    int n = e->n_top < max_out ? e->n_top : max_out;
    for (int i = 0; i < n; i++) out[i] = e->top[i];
    return n;
}

//! @}

#endif // VFFT_DP_PLANNER_IL_H
