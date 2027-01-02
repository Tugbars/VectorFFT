/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/*!
 * @file il_flatcp_plan.h
 * @brief FCP as a plan of the library holds it: one transform in single precision, in the form that its
 *        shape names.
 *
 * @verbatim
 *   shape                    what runs
 *   one stage, { N }         a kernel for the whole transform: 11, 13, 17 and 19 points have one, and most
 *                            lengths up to 224 points without a prime factor above 7. It has its one or two
 *                            steps in one function and needs no plane and no table (Fcp_short in the
 *                            generator, src/dag-fft-compiler). The primes from 23 to VFFT_FCP_MAX_WHOLE have
 *                            one too, with a table (il_flatcp_prime.h)
 *   a chain                  the stages on the calling thread, il/rank1/il_flatcp.h
 *   a chain with a row       the stages in two parts, on several threads or on one, il/rank1/il_flatcp_mt.h
 * @endverbatim
 * A shape comes from a wisdom row: the planner measured it (il/planning/dp_planner_il.h), or the estimate
 * computed it (il/estimate/c2c_estimate_f32.h). A plan serves both directions and calls with one buffer or two.
 *
 * The kernels exist in the float library (VFFT_FCP_ON, il/rank1/il_flatcp_band.h). In the other library this
 * file has the same functions without the engine: no plan is ever created. So the creates and the planner
 * need no condition of their own.
 */
#ifndef VFFT_IL_FLATCP_PLAN_H
#define VFFT_IL_FLATCP_PLAN_H
#include "il/rank1/il_flatcp_mt.h"

/*! A kernel for a whole transform. It has the parameters of a plan's executor (k1_go in
 *  common/plan/vfft_internal.h), so a call goes to it directly. It reads the last two, and returns 0. */
typedef int (*vfft_fcp_whole_fn)(const void *plan, int dir, const vfft_real *in, vfft_real *out);

#if VFFT_FCP_ON

//! Those kernels, by length: the list stands in the registry, beside the prototypes.
typedef struct
{
    int N;
    vfft_fcp_whole_fn run[2]; //!< forward, backward
} _fcp_whole_t;
#define _FCP_WHOLE(N) { N, { VFFT_IL_SYM(fcp_whole_##N##_fwd), VFFT_IL_SYM(fcp_whole_##N##_bwd) } },
static const _fcp_whole_t _fcp_whole_kernels[] = { VFFT_FCP_WHOLE_LENGTHS(_FCP_WHOLE) };
#undef _FCP_WHOLE
#define _FCP_WHOLE(P) { P, { _fcp_whole_##P##_fwd, _fcp_whole_##P##_bwd } },
static const _fcp_whole_t _fcp_whole_primes[] = { VFFT_FCP_WHOLE_PRIMES(_FCP_WHOLE) };
#undef _FCP_WHOLE

//! The kernel of a length; NULL when there is none.
static inline const _fcp_whole_t *_fcp_whole_of(int N)
{
    int i;
    for (i = 0; i < VFFT_FCP_COUNT(_fcp_whole_kernels); i++)
        if (_fcp_whole_kernels[i].N == N) return &_fcp_whole_kernels[i];
    for (i = 0; i < VFFT_FCP_COUNT(_fcp_whole_primes); i++)
        if (_fcp_whole_primes[i].N == N) return &_fcp_whole_primes[i];
    return NULL;
}
#define _FCP_GATHER 1024 //!< the numbers of a buffer for the results of short transforms, 4 KB: two of 224 points

//! Tells whether a length has a kernel for the whole transform.
static inline int vfft_fcp_whole(int N) { return _fcp_whole_of(N) != NULL; }

//! The plan. It holds one form.
typedef struct
{
    int N;
    int T;                      //!< the threads that a call may use; 1: it stays on the calling thread
    int past;                   //!< 1: with two buffers the results go to the output past the caches
    vfft_fcp_shape_t shape;
    vfft_fcp_whole_fn whole[2]; //!< the kernel of the whole transform, forward and backward, or NULL
    vfft_fcp_t *chain;          //!< the stages on one thread
    vfft_fcp_mt_t *split;       //!< the stages in two parts
} vfft_fcp_plan_t;

//! Destroys a plan; NULL does nothing.
static inline void vfft_fcp_plan_destroy(vfft_fcp_plan_t *p)
{
    if (!p) return;
    vfft_fcp_destroy(p->chain);
    vfft_fcp_mt_destroy(p->split);
    free(p);
}

//! Tells whether a shape can run a length on up to T threads. More than one need a chain in two parts.
static inline int vfft_fcp_plan_legal(int N, const vfft_fcp_shape_t *z, int T)
{
    if (T < 1 || z->nf < 1 || z->nf > VFFT_FCP_MAX_NF) return 0;
    if (z->row) return vfft_fcp_mt_shape_legal(N, z) && vfft_fcp_mt_threads(N, z->row) >= (T > 1 ? 2 : 1);
    if (T > 1) return 0;
    if (z->nf == 1) return z->chain[0] == N && vfft_fcp_whole(N) && !z->tile && !z->group && !z->turned;
    return vfft_fcp_shape_legal(N, z);
}

/*!
 * @brief Creates a plan; NULL when the shape cannot run or memory runs out.
 *
 * @param N  the length
 * @param z  the shape
 * @param T  1 for a plan on the calling thread, or the threads of its threaded form
 */
static inline vfft_fcp_plan_t *vfft_fcp_plan_create(int N, const vfft_fcp_shape_t *z, int T)
{
    vfft_fcp_plan_t *p;
    int ok = 1;
    if (!vfft_fcp_plan_legal(N, z, T)) return NULL;
    p = (vfft_fcp_plan_t *)vfft_plain_calloc(1, sizeof *p);
    if (!p) return NULL;
    p->N = N;
    p->T = T;
    p->shape = *z;
    if (z->nf == 1)
    {
        p->whole[0] = _fcp_whole_of(N)->run[0];
        p->whole[1] = _fcp_whole_of(N)->run[1];
        ok = !vfft_fcp_short_prime(N) || _fcp_whole_prime_ready(N);
    }
    else if (z->row)
        ok = (p->split = vfft_fcp_mt_create(N, z, T)) != NULL;
    else
        ok = (p->chain = vfft_fcp_create(N, z)) != NULL;
    if (!ok)
    {
        vfft_fcp_plan_destroy(p);
        return NULL;
    }
    return p;
}

//! Tells whether the plan is a plain chain that pads the runs of its first stage (il_flatcp.h).
static inline int vfft_fcp_plan_padded(const vfft_fcp_plan_t *p) { return p->chain && p->chain->last.tail; }

/*! Sets a plan up to write its results past the caches when it has two buffers (il_flatcp.h). That is for
 *  the transforms of a batch, by the rule vfft_policy_fcp_batch_past. Returns 0 when memory runs out. The
 *  results stay the same to the last bit. */
static inline int vfft_fcp_plan_set_past(vfft_fcp_plan_t *p)
{
    if (p->chain && !vfft_fcp_set_past(p->chain)) return 0;
    if (p->split) vfft_fcp_mt_set_past(p->split);
    p->past = 1;
    return 1;
}

//! Tells whether two plans give the same bits and run in the same form.
static inline int vfft_fcp_plan_same(const vfft_fcp_plan_t *a, const vfft_fcp_plan_t *b)
{
    return a->N == b->N && a->T == b->T && vfft_fcp_shape_same(&a->shape, &b->shape);
}

/*!
 * @brief Runs one transform. The two buffers may be one.
 *
 * With more than one thread it must run on the thread that calls the library, with the pool ready.
 *
 * @param p    the plan
 * @param bwd  0 forward, 1 backward; not normalized
 */
static inline void vfft_fcp_plan_execute(const vfft_fcp_plan_t *p, int bwd, const vfft_real *zin, vfft_real *zout)
{
    if (p->whole[bwd])
        p->whole[bwd](NULL, 0, zin, zout);
    else if (p->chain)
    {
        vfft_fcp_execute(p->chain, bwd, zin, zout);
        if (p->past) _mm_sfence();
    }
    else
        vfft_fcp_mt_execute(p->split, bwd, zin, zout);
}

//! Runs K transforms, one after another, N points apart. Each runs as vfft_fcp_plan_execute runs it.
static inline void vfft_fcp_plan_execute_batch(const vfft_fcp_plan_t *p, int bwd, const vfft_real *zin, vfft_real *zout, size_t K)
{
    const size_t n = 2 * (size_t)p->N;
    const vfft_fcp_whole_fn whole = p->whole[bwd];
    const int past = p->past && zin != zout;
    size_t k;
    if (whole && past)
    {
        //! The results of some short transforms are gathered, so that they go out in whole lines.
        vfft_real results[_FCP_GATHER] __attribute__((aligned(64)));
        size_t many = _FCP_GATHER / n, i;
        for (k = 0; k < K; k += many)
        {
            if (many > K - k) many = K - k;
            for (i = 0; i < many; i++) whole(NULL, 0, zin + (k + i) * n, results + i * n);
            _fcp_past((char *)(zout + k * n), (const char *)results, many * n * sizeof(vfft_real));
        }
    }
    else if (whole)
        for (k = 0; k < K; k++) whole(NULL, 0, zin + k * n, zout + k * n);
    else if (p->chain)
        for (k = 0; k < K; k++) vfft_fcp_execute(p->chain, bwd, zin + k * n, zout + k * n);
    else
        for (k = 0; k < K; k++) vfft_fcp_mt_execute(p->split, bwd, zin + k * n, zout + k * n);
    if (past) _mm_sfence();
}

#else // VFFT_FCP_ON: the build has no kernels, and no plan of this engine exists

typedef struct
{
    int N, T;
    int past;
    vfft_fcp_shape_t shape;
    vfft_fcp_whole_fn whole[2];
} vfft_fcp_plan_t;

static inline int vfft_fcp_whole(int N) { (void)N; return 0; }
static inline int vfft_fcp_plan_legal(int N, const vfft_fcp_shape_t *z, int T) { (void)N; (void)z; (void)T; return 0; }
static inline vfft_fcp_plan_t *vfft_fcp_plan_create(int N, const vfft_fcp_shape_t *z, int T) { (void)N; (void)z; (void)T; return NULL; }
static inline void vfft_fcp_plan_destroy(vfft_fcp_plan_t *p) { (void)p; }
static inline int vfft_fcp_plan_padded(const vfft_fcp_plan_t *p) { (void)p; return 0; }
static inline int vfft_fcp_plan_set_past(vfft_fcp_plan_t *p) { (void)p; return 1; }
static inline int vfft_fcp_plan_same(const vfft_fcp_plan_t *a, const vfft_fcp_plan_t *b) { return a == b; }
static inline void vfft_fcp_plan_execute(const vfft_fcp_plan_t *p, int bwd, const vfft_real *zin, vfft_real *zout) { (void)p; (void)bwd; (void)zin; (void)zout; }
static inline void vfft_fcp_plan_execute_batch(const vfft_fcp_plan_t *p, int bwd, const vfft_real *zin, vfft_real *zout, size_t K) { (void)p; (void)bwd; (void)zin; (void)zout; (void)K; }
#endif // VFFT_FCP_ON

#endif // VFFT_IL_FLATCP_PLAN_H
