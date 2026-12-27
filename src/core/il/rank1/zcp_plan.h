/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/*!
 * @file zcp_plan.h
 * @brief ZCP as a plan of the library holds it: one transform of a power of two, 8 to 16777216
 *        points, in the form that its shape names.
 *
 * @verbatim
 *   shape                       points              what runs
 *   { N }                       8 to 128, and 512   a function for the whole transform
 *   stages of radix 4 and 8     256 to 524288       the stages: on one thread il/rank1/zcp.h, on
 *                                                   several il/rank1/zcp_mt.h
 *   { N1, N2 }                  from 65536 on       two passes over the memory, il/rank1/zcp_long.h
 * @endverbatim
 * A shape comes from a wisdom row: the planner or the estimate chose it (il/planning/zcp_shapes.h).
 * Only a contiguous batch whose transforms do not lie in the L2 cache gets its stages here
 * (vfft_zcp_plan_batch).
 *
 * The plan serves both directions and calls with one buffer or two, whatever placement it was
 * created for.
 *
 * In a contiguous batch the same plan runs its transforms one after another. A batch that does not
 * fit the L2 cache wants other stages than one transform that does, so the wrapper of the batch
 * tells the plan where the arrays lie (vfft_zcp_plan_batch). It also says how many threads run
 * transforms beside each other, which decides where the stages keep their values
 * (vfft_zcp_plan_batch_area).
 *
 * The kernels exist for AVX2, and for AVX-512 in double precision (VFFT_ZCP_ON, il/rank1/zcp.h). In every
 * other build this file has the same functions without the engine: no length is served, and no plan is
 * ever created. So the creates, the planner and the estimate need no condition of their own. In single
 * precision and with AVX-512 there are no functions for whole transforms, and with AVX-512 no two passes: the
 * lengths of the engine are in il/rank1/zcp_band.h.
 *
 * It includes common/support/threads.h, whose state belongs to one translation unit, so a program has
 * it once: through vfft.c.
 */
#ifndef VFFT_ZCP_PLAN_H
#define VFFT_ZCP_PLAN_H
#include "vfft.h" // vfft_dir_t, an argument of the entries
#include "zcv.h"

#define VFFT_ZCP_OWN_MAX 128          //!< up to here a transform is one function; 512 points have one too
//! The longest transform in stages: a plane of 8 MB.
#define VFFT_ZCP_STAGES_MAX ((int)((8L << 20) / VFFT_CX_BYTES))
/*! From this length on a transform runs on line blocks: a plane of 32 KB. The legs of a first stage of
 *  radix 8 are then a multiple of 4 KB apart, so all of them would fall into one set of the L1 cache. */
#define VFFT_ZCP_BLOCKS_MIN ((int)((32L << 10) / VFFT_CX_BYTES))

//! Tells whether a shape names a function for the whole transform.
static inline int vfft_zcp_is_own(const vfft_zcp_shape_t *z) { return z->nf == 1; }
//! Tells whether a shape names two passes. A stage has radix 4 or 8, a pass at least 256 points.
static inline int vfft_zcp_is_long(const vfft_zcp_shape_t *z) { return z->nf == 2; }

#if VFFT_ZCP_ON

typedef void (*vfft_zcp_own_fn)(const vfft_real *in, vfft_real *out, size_t K);

struct vfft_plan_s;
//! The executor of a plan of the library (common/plan/vfft_internal.h, k1_go).
typedef int (*vfft_zcp_entry_fn)(struct vfft_plan_s *h, vfft_dir_t dir, const vfft_real *zin, vfft_real *zout);

/*!
 * @name The functions of whole transforms
 *
 * Up to 128 points a function runs K transforms one after another, and K = 1 is one transform. For
 * 512 points there are two: with two buffers the values between its two halves stand in the
 * output, with one buffer on the stack.
 *
 * At these lengths a call costs as much as a good part of the transform. So each has an entry with
 * the arguments of an executor, which vfft_execute jumps to and which calls the function by its
 * name. The kernels of 8 and 16 points take those arguments themselves: they are the entry.
 * @{
 */
#if VFFT_ZCP_SHORT
#define _ZCP_ENTRY(N, dirname)                                                                                             \
    static int _zcp_entry_##N##_##dirname(struct vfft_plan_s *h, vfft_dir_t dir, const vfft_real *zin, vfft_real *zout) \
    {                                                                                                                      \
        (void)h;                                                                                                           \
        (void)dir;                                                                                                         \
        VFFT_IL_SYM(zcp_n##N##_batch_##dirname)(zin, zout, 1);                                                             \
        return 0;                                                                                                          \
    }
_ZCP_ENTRY(32, fwd)
_ZCP_ENTRY(32, bwd)
_ZCP_ENTRY(64, fwd)
_ZCP_ENTRY(64, bwd)
_ZCP_ENTRY(128, fwd)
_ZCP_ENTRY(128, bwd)
#undef _ZCP_ENTRY

//! The transforms of 512 points, one after another.
static void _zcp_n512_fwd(const vfft_real *in, vfft_real *out, size_t K)
{
    for (; K; K--, in += 2 * 512, out += 2 * 512)
        (in == out ? VFFT_IL_SYM(zcp_n512_same_fwd) : VFFT_IL_SYM(zcp_n512_one_fwd))(in, out);
}
static void _zcp_n512_bwd(const vfft_real *in, vfft_real *out, size_t K)
{
    for (; K; K--, in += 2 * 512, out += 2 * 512)
        (in == out ? VFFT_IL_SYM(zcp_n512_same_bwd) : VFFT_IL_SYM(zcp_n512_one_bwd))(in, out);
}
static int _zcp_entry_512_fwd(struct vfft_plan_s *h, vfft_dir_t dir, const vfft_real *zin, vfft_real *zout)
{
    (void)h;
    (void)dir;
    (zin == zout ? VFFT_IL_SYM(zcp_n512_same_fwd) : VFFT_IL_SYM(zcp_n512_one_fwd))(zin, zout);
    return 0;
}
static int _zcp_entry_512_bwd(struct vfft_plan_s *h, vfft_dir_t dir, const vfft_real *zin, vfft_real *zout)
{
    (void)h;
    (void)dir;
    (zin == zout ? VFFT_IL_SYM(zcp_n512_same_bwd) : VFFT_IL_SYM(zcp_n512_one_bwd))(zin, zout);
    return 0;
}
#endif

static const struct
{
    int N;
    vfft_zcp_own_fn run[2];     //!< forward, backward: K transforms
    vfft_zcp_entry_fn entry[2]; //!< one transform
} _zcp_own_kernels[] = {
#if !VFFT_ZCP_SHORT
    { 0, { NULL, NULL }, { NULL, NULL } }, //!< none
#else
    { 8, { VFFT_IL_SYM(zcp_n8_batch_fwd), VFFT_IL_SYM(zcp_n8_batch_bwd) },
      { (vfft_zcp_entry_fn)VFFT_IL_SYM(zcp_n8_one_fwd), (vfft_zcp_entry_fn)VFFT_IL_SYM(zcp_n8_one_bwd) } },
    { 16, { VFFT_IL_SYM(zcp_n16_batch_fwd), VFFT_IL_SYM(zcp_n16_batch_bwd) },
      { (vfft_zcp_entry_fn)VFFT_IL_SYM(zcp_n16_one_fwd), (vfft_zcp_entry_fn)VFFT_IL_SYM(zcp_n16_one_bwd) } },
    { 32, { VFFT_IL_SYM(zcp_n32_batch_fwd), VFFT_IL_SYM(zcp_n32_batch_bwd) }, { _zcp_entry_32_fwd, _zcp_entry_32_bwd } },
    { 64, { VFFT_IL_SYM(zcp_n64_batch_fwd), VFFT_IL_SYM(zcp_n64_batch_bwd) }, { _zcp_entry_64_fwd, _zcp_entry_64_bwd } },
    { 128, { VFFT_IL_SYM(zcp_n128_batch_fwd), VFFT_IL_SYM(zcp_n128_batch_bwd) }, { _zcp_entry_128_fwd, _zcp_entry_128_bwd } },
    { 512, { _zcp_n512_fwd, _zcp_n512_bwd }, { _zcp_entry_512_fwd, _zcp_entry_512_bwd } },
#endif
};

//! The function of N points, as its place in the table; -1 when there is none.
static inline int _zcp_own_kernel(int N)
{
    int i;
    for (i = 0; i < (int)(sizeof _zcp_own_kernels / sizeof _zcp_own_kernels[0]); i++)
        if (_zcp_own_kernels[i].N == N) return i;
    return -1;
}
//! @}

//! The plan. It holds one form.
typedef struct
{
    int N;
    int T;                 //!< the threads that a call may use; 1: it stays on the calling thread
    vfft_zcp_shape_t shape; //!< of the row; a contiguous batch may run other stages (vfft_zcp_plan_batch)
    int own;               //!< the function of the whole transform, a place in _zcp_own_kernels; -1 for the other forms
    vfft_zcp_t *stages;    //!< the stages on one thread
    vfft_zcp_mt_t *split;  //!< the stages on several threads
    vfft_zcp_long_t *two;  //!< two passes
    vfft_zcp_long_t *two1; //!< the same for a call with one buffer, where that needs another plan
    int reach;             //!< in a batch: where its arrays lie (vfft_policy_batch_reach)
} vfft_zcp_plan_t;

//! Destroys a plan; NULL does nothing.
static inline void vfft_zcp_plan_destroy(vfft_zcp_plan_t *p)
{
    if (!p) return;
    vfft_zcp_destroy(p->stages);
    vfft_zcp_mt_destroy(p->split);
    vfft_zcp_long_destroy(p->two);
    vfft_zcp_long_destroy(p->two1);
    vfft_aligned_free(p);
}

/*!
 * @brief Tells whether a shape can run a length on T threads.
 *
 * A function of a whole transform runs on one thread only. The stages on several threads need line
 * blocks and two stages after them. Only stages have line blocks, tiles and groups.
 */
static inline int vfft_zcp_plan_legal(int N, const vfft_zcp_shape_t *z, int T)
{
    if (!vfft_zcp_band(N) || T < 1) return 0;
    if (z->nf <= 2 && (z->line || z->tile || z->group)) return 0;
    if (vfft_zcp_is_own(z)) return z->chain[0] == N && _zcp_own_kernel(N) >= 0 && T == 1;
    if (vfft_zcp_is_long(z)) return vfft_zcp_long_legal(N, z->chain[0], z->chain[1]);
    if (N > VFFT_ZCP_STAGES_MAX) return 0;
    return T == 1 ? vfft_zcp_shape_legal(N, z) : vfft_zcp_mt_shape_legal(N, z);
}

/*!
 * @brief Creates a plan; NULL when the shape cannot run or memory runs out.
 *
 * @param N           the length
 * @param z           the shape
 * @param T           1 for a plan on the calling thread, or the threads of its threaded form
 * @param one_buffer  1 where the output is the input. Two passes then keep their middle values in a
 *                    plane of their own, which serves two buffers too. With 0 they may stand in the
 *                    output, and a call with one buffer has passes of its own
 */
static inline vfft_zcp_plan_t *vfft_zcp_plan_create(int N, const vfft_zcp_shape_t *z, int T, int one_buffer)
{
    vfft_zcp_plan_t *p;
    int ok = 1;
    if (!vfft_zcp_plan_legal(N, z, T)) return NULL;
    p = (vfft_zcp_plan_t *)vfft_aligned_calloc(1, sizeof *p);
    if (!p) return NULL;
    p->N = N;
    p->T = T;
    p->shape = *z;
    p->own = -1;
    if (vfft_zcp_is_own(z))
        p->own = _zcp_own_kernel(N);
    else if (vfft_zcp_is_long(z))
    {
        vfft_zcp_long_shape_t s;
        vfft_zcp_long_shape(N, 1, T, z->chain[0], one_buffer, vfft_cpu_l2_bytes(), vfft_cpu_l3_bytes(), &s);
        p->two = vfft_zcp_long_create(N, 1, T, &s);
        ok = p->two != NULL;
        if (ok && !s.own_plane) //! its middle values stand in the output, which one buffer does not allow
        {
            vfft_zcp_long_shape(N, 1, T, z->chain[0], 1, vfft_cpu_l2_bytes(), vfft_cpu_l3_bytes(), &s);
            p->two1 = vfft_zcp_long_create(N, 1, T, &s);
            ok = p->two1 != NULL;
        }
    }
    else if (T == 1)
        ok = (p->stages = vfft_zcp_create(N, z)) != NULL;
    else
    {
        /* The rows stand in the output when they are large. While they are small beside the L2
         * cache, a plane of the plan is faster: the strips of one thread read what the blocks of
         * the others wrote, and in the output those lines would travel a second time. */
        const int in_output = (long long)N * (long long)_ZCP_POINT > vfft_cpu_l2_bytes() / 8;
        ok = (p->split = vfft_zcp_mt_create(N, z, T, in_output)) != NULL;
    }
    if (!ok)
    {
        vfft_zcp_plan_destroy(p);
        return NULL;
    }
    return p;
}

//! Tells whether two plans, before vfft_zcp_plan_batch, give the same bits and run in the same form.
static inline int vfft_zcp_plan_same(const vfft_zcp_plan_t *a, const vfft_zcp_plan_t *b)
{
    return a->N == b->N && a->T == b->T && vfft_zcp_shape_same(&a->shape, &b->shape);
}

/*! The entry of a plan that is one function call, for one direction; NULL for the other forms. */
static inline vfft_zcp_entry_fn vfft_zcp_plan_entry(const vfft_zcp_plan_t *p, int bwd)
{
    return p->own >= 0 ? _zcp_own_kernels[p->own].entry[bwd] : NULL;
}

/*!
 * @brief Runs one transform. The two buffers may be one.
 *
 * With more than one thread it must run on the thread that calls the library, with the pool ready.
 */
static inline void vfft_zcp_plan_execute(vfft_zcp_plan_t *p, int bwd, const vfft_real *zin, vfft_real *zout)
{
    if (p->T > 1) _vfft_zcp_mt_count++;
    if (p->stages)
        vfft_zcp_execute(p->stages, bwd, zin, zout);
    else if (p->split)
        vfft_zcp_mt_execute(p->split, bwd, zin, zout);
    else if (p->two)
        vfft_zcp_long_execute(zin == zout && p->two1 ? p->two1 : p->two, bwd, zin, zout);
    else
        _zcp_own_kernels[p->own].run[bwd](zin, zout, 1);
}

/*! The group of a shape: the largest product of leading stages that fills at most half of the L2
 *  cache, at least two stages behind the line and before the last stage. 0 where the whole plane
 *  fits the L2 cache, or where no such product exists. */
static inline int _zcp_group(int N, const vfft_zcp_shape_t *z, long l2)
{
    int s, group = 0;
    if (N * (long long)_ZCP_POINT <= l2) return 0;
    for (s = _zcp_stages_of(z, z->line) + 2; s < z->nf; s++)
        if (_zcp_product(z->chain, s) * (long long)_ZCP_POINT <= l2 / 2) group = (int)_zcp_product(z->chain, s);
    return group;
}

/*!
 * @brief The stages of a transform that does not lie in the L2 cache, VFFT_ZCP_BLOCKS_MIN to
 *        VFFT_ZCP_STAGES_MAX points.
 *
 * A line block reads one cache line of every row in turn. Each row is then a stream of its own, and the
 * hardware prefetches only some tens of streams side by side. So the blocks have few rows: 32, or 64 at the
 * powers of eight, where 32 rows would cost a stage more.
 *
 * @param N   the length
 * @param l2  the size of the L2 cache in bytes
 * @param z   out: the shape
 */
static inline void vfft_zcp_past_l2_shape(int N, long l2, vfft_zcp_shape_t *z)
{
    memset(z, 0, sizeof *z);
    z->line = _zcp_lg(N) % 3 ? 32 : 64;
    _zcp_add_part(z, z->line, 0);
    _zcp_add_part(z, N / z->line, 0);
    z->group = _zcp_group(N, z, l2);
}

/*!
 * @name A contiguous batch: K transforms, N points apart
 * @{
 */

/*!
 * @brief The stages of a transform that is read from the memory, 256 to VFFT_ZCP_STAGES_MAX points.
 *
 * The line blocks of one transform read one line of every row of the input in turn. In the memory
 * every row is a page of its own, and each line would pay for opening one. So here the first stage
 * reads its legs side by side, each a stream that the hardware prefetches, and tiles take the place
 * of the line blocks: the later stages run in the L1 cache, on the plan's plane.
 *
 * @param N         the length
 * @param l1d, l2   the sizes of the caches in bytes
 * @param z         out: the shape
 */
static inline void vfft_zcp_far_shape(int N, long l1d, long l2, vfft_zcp_shape_t *z)
{
#ifdef VFFT_FLOAT
    //! The first radices, 4096 points, fill a tile of a 48 KB cache.
    static const vfft_zcp_shape_t chains[] = {
        { 3, { 8, 8, 8 }, 0, 0, 0 },
        { 4, { 8, 8, 4, 4 }, 0, 0, 0 },
        { 4, { 8, 8, 8, 4 }, 0, 0, 0 },
        { 4, { 8, 8, 8, 8 }, 0, 0, 0 },
        { 5, { 8, 8, 8, 4, 4 }, 0, 0, 0 },
        { 5, { 8, 8, 8, 8, 4 }, 0, 0, 0 },
        { 5, { 8, 8, 8, 8, 8 }, 0, 0, 0 },
        { 6, { 8, 8, 8, 8, 4, 4 }, 0, 0, 0 },
        { 6, { 8, 8, 8, 8, 4, 8 }, 0, 0, 0 },
        { 6, { 8, 8, 8, 8, 8, 8 }, 0, 0, 0 },
        { 7, { 8, 8, 8, 8, 4, 8, 4 }, 0, 0, 0 },
        { 7, { 8, 8, 8, 8, 4, 8, 8 }, 0, 0, 0 },
    };
    const int full = 4096, shortest = VFFT_ZCP_MIN_N;
#elif VFFT_ZCP_WIDE
    //! The first radices, 8 x 8 x 8 x 4 or 8 x 4 x 8 x 8 = 2048 points, fill a tile of a 48 KB cache.
    static const vfft_zcp_shape_t chains[] = {
        { 3, { 8, 8, 4 }, 0, 0, 0 },
        { 3, { 8, 8, 8 }, 0, 0, 0 },
        { 4, { 8, 8, 4, 4 }, 0, 0, 0 },
        { 4, { 8, 8, 8, 4 }, 0, 0, 0 },
        { 4, { 8, 8, 8, 8 }, 0, 0, 0 },
        { 5, { 8, 4, 8, 8, 4 }, 0, 0, 0 },
        { 5, { 8, 8, 8, 4, 8 }, 0, 0, 0 },
        { 6, { 8, 8, 8, 4, 4, 4 }, 0, 0, 0 },
        { 6, { 8, 8, 8, 4, 4, 8 }, 0, 0, 0 },
        { 6, { 8, 8, 8, 4, 8, 8 }, 0, 0, 0 },
        { 7, { 8, 8, 8, 4, 4, 8, 4 }, 0, 0, 0 },
        { 7, { 8, 8, 8, 4, 4, 8, 8 }, 0, 0, 0 },
    };
    const int full = 2048, shortest = VFFT_ZCP_MIN_N;
#else
    //! The first radices, 4 x 8 x 8 x 8, 8 x 8 x 8 x 4 or 8 x 4 x 8 x 8 = 2048 points, fill a tile of a 48 KB cache.
    static const vfft_zcp_shape_t chains[] = {
        { 3, { 4, 8, 8 }, 0, 0, 0 },
        { 4, { 4, 4, 4, 8 }, 0, 0, 0 },
        { 4, { 4, 8, 8, 4 }, 0, 0, 0 },
        { 4, { 8, 8, 8, 4 }, 0, 0, 0 },
        { 4, { 8, 8, 8, 8 }, 0, 0, 0 },
        { 5, { 8, 4, 8, 8, 4 }, 0, 0, 0 },
        { 5, { 4, 8, 8, 8, 8 }, 0, 0, 0 },
        { 6, { 8, 8, 8, 4, 4, 4 }, 0, 0, 0 },
        { 6, { 4, 8, 8, 8, 4, 8 }, 0, 0, 0 },
        { 6, { 4, 8, 8, 8, 8, 8 }, 0, 0, 0 },
        { 7, { 8, 8, 8, 4, 4, 8, 4 }, 0, 0, 0 },
        { 7, { 4, 8, 8, 8, 4, 8, 8 }, 0, 0, 0 },
    };
    const int full = 2048, shortest = 256;
#endif
    const long point = (long)_ZCP_POINT;
    int s, inner = 1;
    *z = chains[_zcp_lg(N) - _zcp_lg(shortest)];
    if (N >= 2 * full && full * point > l1d / 3 * 2)
    {
        /* A smaller cache has no room for so many points. The fewest stages, those of radix 4 first, then
         * leave the fewest behind the tile. */
        memset(z, 0, sizeof *z);
        _zcp_add_part(z, N, 0);
    }
    //! A plane that fits two thirds of the L1 cache needs no tiles.
    if (N * point > l1d / 3 * 2)
        for (s = 2; s < z->nf; s++)
            if (_zcp_product(z->chain, s) * point <= l1d / 3 * 2)
            {
                z->tile = (int)_zcp_product(z->chain, s);
                inner = s;
            }
    //! Nor does a plane that fits the L2 cache need groups.
    if (N * point > l2)
        for (s = inner + 2; s < z->nf; s++)
            if (_zcp_product(z->chain, s) * point <= l2 / 2) z->group = (int)_zcp_product(z->chain, s);
}

/*!
 * @brief Sets a plan up to run the transforms of a contiguous batch, one after another.
 *
 * @param p        the plan of one transform
 * @param inplace  1 when the batch has one buffer
 * @param threads  the threads that run transforms of the batch at the same time, each its own; 1 where
 *                 one thread, or all threads together, run one after another
 * @param reach    where its arrays lie (vfft_policy_batch_reach): 0 in the L2 caches of the threads;
 *                 1 in the shared cache; 2 in the memory; 3 also the output, which is then written past
 *                 the caches
 * @return 1; 0 when memory runs out
 */
static inline int vfft_zcp_plan_batch(vfft_zcp_plan_t *p, int inplace, int reach, int threads)
{
    const long l1d = vfft_cpu_l1d_bytes();
    const long long l2 = vfft_cpu_l2_bytes();
    const long long plane = p->N * (long long)_ZCP_POINT;
    vfft_zcp_shape_t shape;
    vfft_zcp_t *stages;
    /* Shorter transforms take two passes too: with all threads on each of them, and where one thread
     * would sweep a plane that lies outside its L2 cache with one stage after another. That costs more
     * when several threads do it at the same time. */
    const int shorter = VFFT_ZCP_LONG && p->N >= 1 << 16 && p->N <= VFFT_ZCP_STAGES_MAX &&
                        plane >= (p->T > 1 ? (inplace ? 2L << 20 : 1L << 20) : threads >= 4 ? l2 : 2 * l2);
    if (reach >= 2 && (p->two || shorter))
    {
        /* From the memory to the memory. Two passes keep their middle values in a plane that stays
         * in the caches from one transform to the next, and write the output once, past the caches. */
        const int n1 = p->two ? p->two->shape.n1 : vfft_zcp_long_n1(p->N, 1, p->T);
        vfft_zcp_long_shape_t s;
        vfft_zcp_long_t *two;
        if (p->two && p->two->shape.own_plane && p->two->shape.stream_out) return 1;
        vfft_zcp_long_shape(p->N, 1, p->T, n1, 1, (long)l2, vfft_cpu_l3_bytes(), &s);
        s.stream_out = 1;
        two = vfft_zcp_long_create(p->N, 1, p->T, &s);
        if (!two) return 0;
        vfft_zcp_destroy(p->stages);
        vfft_zcp_mt_destroy(p->split);
        vfft_zcp_long_destroy(p->two);
        vfft_zcp_long_destroy(p->two1);
        p->stages = NULL;
        p->split = NULL;
        p->two1 = NULL;
        p->two = two;
    }
    else if (p->split && reach >= 2)
        p->split->ahead = 16;
    if (p->split || p->two) return 1;
    p->reach = reach;
    if (p->own >= 0 && p->N <= VFFT_ZCP_OWN_MAX) return 1;
    if (reach <= 1)
    {
        if (reach == 0 || p->N < VFFT_ZCP_BLOCKS_MIN) return 1;
        vfft_zcp_past_l2_shape(p->N, (long)l2, &shape);
        if (vfft_zcp_shape_same(&p->shape, &shape)) return 1;
    }
    else
    {
        //! With one buffer and line blocks of 64 rows the blocks read well enough from the memory too.
        if (inplace && p->stages && p->shape.line == 64 && p->N > 2 * VFFT_ZCP_BLOCKS_MIN) return 1;
        vfft_zcp_far_shape(p->N, l1d, (long)l2, &shape);
    }
    stages = vfft_zcp_create(p->N, &shape);
    if (!stages) return 0;
    if (reach >= 2) vfft_zcp_set_role(stages, 1, reach == 3 && !inplace);
    vfft_zcp_destroy(p->stages);
    p->stages = stages;
    return 1;
}

/*!
 * @brief Chooses where the stages keep their values in a contiguous batch that has two buffers and lies
 *        in the caches: in the output, or in the plane of the plan.
 *
 * Each output is new to the L1 cache. In the output the scattered stores of the first stage bring its
 * lines there. From the plane the last stage writes them once, front to back. The plane needs room in
 * the L1 cache beside the input and the output. It pays where the arrays of the batch do not stay in
 * that cache, but not for the shortest transforms, whose few lines come in time in any sequence.
 *
 * On several threads the plane saves more. The prefetchers of the neighbours take the lines at the two
 * ends of a thread's piece, and every stage that works in the output has to fetch them back. That costs
 * a thread the same for few transforms as for many, so with few of them the plane pays for the shortest
 * transforms too.
 *
 * @param p        the plan, after vfft_zcp_plan_batch
 * @param K        the transforms of the batch
 * @param threads  the threads that run transforms of the batch at the same time
 */
static inline void vfft_zcp_plan_batch_area(vfft_zcp_plan_t *p, size_t K, int threads)
{
    const double l1d = (double)vfft_cpu_l1d_bytes(), plane = (double)p->N * _ZCP_POINT;
    const size_t most = (K + (size_t)threads - 1) / (size_t)threads; //!< the transforms of the busiest thread
    const int shortest = 8 * plane <= l1d;
    if (!p->stages || p->reach >= 2) return; //! from the memory the stages always run in the plane
    vfft_zcp_set_role(p->stages, 3 * plane <= l1d && (threads > 1 ? !shortest || most <= 16
                                                                   : !shortest && 2 * plane * (double)most >= l1d), 0);
}

#if VFFT_ZCP_SHORT
/*! Runs K short transforms through a buffer of 2 KB and writes them past the caches. The output
 *  starts on 32 bytes. */
static inline void _zcp_own_past(vfft_zcp_own_fn run, int N, const vfft_real *in, vfft_real *out, size_t K)
{
    vfft_real buffer[2 * VFFT_ZCP_OWN_MAX] __attribute__((aligned(64)));
    const size_t turn = (size_t)(VFFT_ZCP_OWN_MAX / N);
    size_t k, i;
    for (; K; K -= k)
    {
        k = K < turn ? K : turn;
        run(in, buffer, k);
        for (i = 0; i < 2 * (size_t)N * k; i += 4) _mm256_stream_pd(out + i, _mm256_load_pd(buffer + i));
        in += 2 * (size_t)N * k;
        out += 2 * (size_t)N * k;
    }
    _mm_sfence();
}
#endif

//! Runs K transforms, one after another, N points apart. The two buffers may be one.
static inline void vfft_zcp_plan_execute_batch(vfft_zcp_plan_t *p, int bwd, const vfft_real *zin, vfft_real *zout, size_t K)
{
    size_t k;
#if VFFT_ZCP_SHORT
    if (p->own >= 0 && !p->stages)
    {
        if (p->reach == 3 && p->N <= VFFT_ZCP_OWN_MAX && zin != zout && !((uintptr_t)zout & 31))
            _zcp_own_past(_zcp_own_kernels[p->own].run[bwd], p->N, zin, zout, K);
        else
            _zcp_own_kernels[p->own].run[bwd](zin, zout, K);
        return;
    }
#endif
    for (k = 0; k < K; k++) vfft_zcp_plan_execute(p, bwd, zin + 2 * (size_t)p->N * k, zout + 2 * (size_t)p->N * k);
}
//! @}

#else // VFFT_ZCP_ON: the build has no kernels, and no plan of this engine exists

typedef struct
{
    int N, T;
    vfft_zcp_shape_t shape;
} vfft_zcp_plan_t;

struct vfft_plan_s;
typedef int (*vfft_zcp_entry_fn)(struct vfft_plan_s *h, vfft_dir_t dir, const vfft_real *zin, vfft_real *zout);

static inline void vfft_zcp_plan_destroy(vfft_zcp_plan_t *p) { (void)p; }
static inline int vfft_zcp_plan_legal(int N, const vfft_zcp_shape_t *z, int T) { (void)N; (void)z; (void)T; return 0; }
static inline vfft_zcp_plan_t *vfft_zcp_plan_create(int N, const vfft_zcp_shape_t *z, int T, int one_buffer) { (void)N; (void)z; (void)T; (void)one_buffer; return NULL; }
static inline int vfft_zcp_plan_same(const vfft_zcp_plan_t *a, const vfft_zcp_plan_t *b) { return a == b; }
static inline vfft_zcp_entry_fn vfft_zcp_plan_entry(const vfft_zcp_plan_t *p, int bwd) { (void)p; (void)bwd; return NULL; }
static inline int vfft_zcp_plan_batch(vfft_zcp_plan_t *p, int inplace, int reach, int threads) { (void)p; (void)inplace; (void)reach; (void)threads; return 1; }
static inline void vfft_zcp_plan_batch_area(vfft_zcp_plan_t *p, size_t K, int threads) { (void)p; (void)K; (void)threads; }
static inline void vfft_zcp_plan_execute(vfft_zcp_plan_t *p, int bwd, const vfft_real *zin, vfft_real *zout) { (void)p; (void)bwd; (void)zin; (void)zout; }
static inline void vfft_zcp_plan_execute_batch(vfft_zcp_plan_t *p, int bwd, const vfft_real *zin, vfft_real *zout, size_t K) { (void)p; (void)bwd; (void)zin; (void)zout; (void)K; }
#endif // VFFT_ZCP_ON

#endif // VFFT_ZCP_PLAN_H
