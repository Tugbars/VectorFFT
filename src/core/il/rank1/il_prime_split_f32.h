/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/*!
 * @file il_prime_split_f32.h
 * @brief The split of the float library: a transform of N = N1 N2 points where N1 is the largest prime factor of
 *        N and N2 is the rest.
 *
 * A convolution over all of N transforms 2N points or more, twice. A factor that has a chain needs none, and one
 * that has no chain needs a convolution for its own points only. In a chain, a stage of a prime P has the work
 * of P^2 / 2 additions for each vector of columns, and from a prime of about a hundred on a convolution of P
 * points has less. So the N points are taken as N1 rows of N2 points, and the transform has two passes:
 * @verbatim
 *   pass 1   for each of the N2 columns n2: the transform of its N1 points. Its result k1, times
 *            W_N^(n2 k1), is value k1 of row n2 of the work plane, which has N2 rows of N1 points
 *   pass 2   for each of the N1 columns k1 of the work plane: the transform of its N2 points. Its result
 *            k2 is value k1 of row k2 of the output
 * @endverbatim
 * Row k2 of the output holds the frequencies k1 + N1 k2 in their order, so nothing is left to transpose.
 *
 * Both passes run plans of the library itself, from their own rows of the store. Pass 1 takes a block of
 * neighbouring columns at a time, as il/rank2/il2d_turned_f32.h does: it copies them into the rows of a scratch
 * and runs the 1D plan of N1 on each row in place. The rows then go to the work plane through their twiddles. On
 * several threads each worker has its own columns, its own plan and its own scratch. Pass 2 is a lane-major batch
 * of N1 transforms of N2 points, one plan for all the threads.
 *
 * The input has been read when the first value of the output is written, so both may be one buffer. The backward
 * transform has the same two passes: the same plans run backward, with the conjugate of each twiddle.
 */
#ifndef VFFT_IL_PRIME_SPLIT_F32_H
#define VFFT_IL_PRIME_SPLIT_F32_H
#ifdef VFFT_FLOAT
#include "il/rank2/il2d_turned_f32.h"

typedef struct vfft_split_f32_s
{
    int N1, N2;
    int T;                     //!< the threads of the plan
    int team;                  //!< the workers of pass 1 that have a plan and a scratch: T, or N2 where that is less
    struct vfft_plan_s **side; //!< a plan of N1 points for each worker, in place
    struct vfft_plan_s *batch; //!< pass 2, out of place
    size_t step, row;          //!< the twiddles of a column: how many are in steps of 1, and how many in all
    vfft_real *tw;             //!< N2 rows of twiddles
    vfft_real *plane;          //!< the work plane
    vfft_real *scr;            //!< a scratch for each worker
} vfft_split_f32_t;

static void _split_f32_destroy(vfft_split_f32_t *s)
{
    int t;
    if (!s) return;
    for (t = 0; s->side && t < s->team; t++) vfft_destroy(s->side[t]);
    free(s->side);
    vfft_destroy(s->batch);
    vfft_aligned_free(s->tw);
    vfft_apart_free(s->plane);
    vfft_aligned_free(s->scr);
    free(s);
}

/*! d[k] = a[k] w^k, or a[k] times the conjugate of w^k, for k from 0 to n - 1: the twiddles of one column, whose
 *  w is W_N^n2. t holds w^j for j below step, and then w^(step i) for each i, so that a row of twiddles is about
 *  two square roots of n long. a is read to a multiple of 4 values. */
static inline __attribute__((always_inline)) void _split_f32_twiddle(vfft_real *d, const vfft_real *a, const vfft_real *t,
                                                                     size_t step, size_t n, const int conj)
{
#define TIMES_(x, re, im)                                                                                      \
    (conj ? _mm256_fmsubadd_ps(x, re, _mm256_mul_ps(_mm256_permute_ps(x, 0xB1), im))                           \
          : _mm256_fmaddsub_ps(x, re, _mm256_mul_ps(_mm256_permute_ps(x, 0xB1), im)))
    static const int KEEP[] = { -1, -1, -1, -1, -1, -1, 0, 0, 0, 0, 0, 0 };
    const vfft_real *coarse = t + 2 * step;
    size_t i, j;
    for (i = 0; i < n; i += step, coarse += 2)
    {
        const __m256 cr = _mm256_broadcast_ss(coarse), ci = _mm256_broadcast_ss(coarse + 1);
        const size_t end = n - i < step ? n - i : step;
        for (j = 0; j < end; j += 4)
        {
            const __m256 x = _mm256_loadu_ps(a + 2 * (i + j)), y = TIMES_(x, cr, ci);
            const __m256 z = TIMES_(y, _mm256_moveldup_ps(_mm256_load_ps(t + 2 * j)), _mm256_movehdup_ps(_mm256_load_ps(t + 2 * j)));
            if (end - j >= 4)
                _mm256_storeu_ps(d + 2 * (i + j), z);
            else //! the next row belongs to another column, which another thread may write
                _mm256_maskstore_ps(d + 2 * (i + j), _mm256_loadu_si256((const __m256i *)(KEEP + 6 - 2 * (end - j))), z);
        }
    }
#undef TIMES_
}

//! Pass 1 over the columns from lo to hi, as worker t.
static void _split_f32_columns(const vfft_split_f32_t *s, int t, int bwd, const vfft_real *zin, size_t lo, size_t hi)
{
    const size_t N1 = (size_t)s->N1, N2 = (size_t)s->N2, P = VFFT_IL2D_TPC_PITCH(N1), B = _il2d_turned_width(N1, N2);
    vfft_real *scr = s->scr + (size_t)t * _il2d_turned_size(N1, N2);
    struct vfft_plan_s *side = s->side[t];
    size_t l;
    for (; lo < hi; lo += B)
    {
        const size_t n = hi - lo < B ? hi - lo : B;
        _il2d_turned_copy((vfft_real *)zin + 2 * lo, N2, scr, P, N1, n, 0);
        for (l = 0; l < n; l++)
        {
            vfft_real *a = scr + 2 * l * P, *d = s->plane + 2 * (lo + l) * N1;
            const vfft_real *w = s->tw + 2 * (lo + l) * s->row;
            (void)side->k1_exec(side, bwd ? VFFT_BACKWARD : VFFT_FORWARD, a, a);
            if (bwd) _split_f32_twiddle(d, a, w, s->step, N1, 1);
            else     _split_f32_twiddle(d, a, w, s->step, N1, 0);
        }
    }
}
//! The columns of one worker.
typedef struct
{
    const vfft_split_f32_t *s;
    const vfft_real *zin;
    size_t lo, hi;
    int t, bwd;
} _split_f32_part_t;
static void _split_f32_part(void *v)
{
    const _split_f32_part_t *a = (const _split_f32_part_t *)v;
    _split_f32_columns(a->s, a->t, a->bwd, a->zin, a->lo, a->hi);
}

//! Runs the transform (vfft_prime_f32_execute).
static void _split_f32_execute(const vfft_split_f32_t *s, int bwd, const vfft_real *zin, vfft_real *zout)
{
    const size_t N2 = (size_t)s->N2;
    int T = 1;
    if (s->T > 1)
    {
        _vfft_pool_arm(s->T);
        T = thread_pool_workers_for(s->T);
    }
    if (T > s->team) T = s->team;
    if (T <= 1)
        _split_f32_columns(s, 0, bwd, zin, 0, N2);
    else
    {
        _split_f32_part_t a[THREAD_POOL_MAX_DISPATCH];
        const size_t whole = N2 < 8 * (size_t)T ? 1 : 4; //! the copy turns 4 columns at a time
        int t;
        for (t = 0; t < T; t++)
        {
            const size_t lo = N2 * (size_t)t / (size_t)T / whole * whole;
            const size_t hi = t == T - 1 ? N2 : N2 * (size_t)(t + 1) / (size_t)T / whole * whole;
            const _split_f32_part_t part = { s, zin, lo, hi, t, bwd };
            a[t] = part;
        }
        thread_pool_run(T, _split_f32_part, a, sizeof a[0]);
    }
    (void)s->batch->k1_exec(s->batch, bwd ? VFFT_BACKWARD : VFFT_FORWARD, s->plane, zout);
}

/*!
 * @brief Builds the split of N with the side N1.
 *
 * @param N    the length
 * @param N1   the side of pass 1, a divisor of N
 * @param T    the threads of the plan
 * @param W    the store: the plans of the two passes read their rows there, or are measured and recorded
 * @param cfg  the request
 * @return the split, or NULL
 */
static vfft_split_f32_t *_split_f32_build(int N, int N1, int T, struct vfft_wisdom_s *W, const vfft_cfg_t *cfg)
{
    const int N2 = N / N1;
    vfft_split_f32_t *s;
    vfft_cfg_t c;
    int t, ok;
    size_t n, i;
    if (N1 < 2 || N2 < 2 || N % N1) return NULL;
    s = (vfft_split_f32_t *)vfft_plain_calloc(1, sizeof *s);
    if (!s) return NULL;
    s->N1 = N1;
    s->N2 = N2;
    s->T = T;
    s->team = T < N2 ? T : N2;
    for (s->step = 4; s->step * s->step < (size_t)N1; s->step *= 2) {}
    s->row = s->step + ((size_t)N1 + s->step - 1) / s->step;
    s->row = (s->row + 3) & ~(size_t)3;
    s->side = (struct vfft_plan_s **)vfft_plain_calloc((size_t)s->team, sizeof *s->side);
    s->tw = (vfft_real *)vfft_aligned_alloc((size_t)N2 * s->row * sizeof(vfft_real[2]));
    s->plane = (vfft_real *)vfft_apart_alloc((size_t)N * sizeof(vfft_real[2]));
    s->scr = (vfft_real *)vfft_aligned_calloc((size_t)s->team * _il2d_turned_size((size_t)N1, (size_t)N2), sizeof(vfft_real));
    ok = s->side && s->tw && s->plane && s->scr;
    memset(&c, 0, sizeof c);
    c.transform = VFFT_C2C; c.placement = VFFT_INPLACE; c.rigor = VFFT_PATIENT;
    c.dims = 1; c.n[0] = N1; c.howmany = 1; c.order = VFI_ORDER_NATURAL; c.layout = VFI_LAYOUT_IL;
    c.nthreads = 1;
    c.wisdom = (vfft_wisdom *)W; c.wisdom_write = cfg->wisdom_write;
    for (t = 0; ok && t < s->team; t++)
        ok = (s->side[t] = _vfft_create_cfg(&c)) != NULL && s->side[t]->k1_exec;
    if (ok)
    {
        c.placement = VFFT_OUTOFPLACE;
        c.n[0] = N2; c.howmany = (size_t)N1; c.batch_geom = VFFT_BATCH_LANE_MAJOR;
        c.nthreads = T;
        s->batch = _vfft_create_cfg(&c);
        ok = s->batch && s->batch->k1_exec;
    }
    if (!ok)
    {
        _split_f32_destroy(s);
        return NULL;
    }
    for (n = 0; n < (size_t)N2; n++)
        for (i = 0; i < s->row; i++)
        {
            const long long k = i < s->step ? (long long)i : (long long)((i - s->step) * s->step);
            vfft_real *w = s->tw + 2 * (n * s->row + i);
            long double re, im;
            vfft_cs2pi_ld((long long)n * k % N, N, &re, &im);
            w[0] = (vfft_real)re;
            w[1] = (vfft_real)-im;
        }
    return s;
}

#endif // VFFT_FLOAT
#endif // VFFT_IL_PRIME_SPLIT_F32_H
