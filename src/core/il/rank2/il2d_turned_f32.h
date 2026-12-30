/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/*! @file il2d_turned_f32.h
 *  @brief The column pass of the float library at a length with a prime factor above 19.
 *
 * No chain of column kernels has such a factor, and the 1D plan of the length has it. So the columns go
 * through that plan (il/rank1/il_prime_f32.h, il/rank1/il_flatcp_prime.h): a block of neighbouring columns is
 * copied into the rows of a scratch, the plan runs on each row in place, and the rows are copied back. The
 * scratch holds one block, so its size depends on the length of the columns and not on their number. It fits
 * half of the L2 cache as long as eight columns do (vfft_policy_il2d_turned_lanes).
 *
 * It is the turned pass of il/rank2/il2d_tier.h (the fields tpc.. of vfft_ilcol_t). Every plan with a column
 * pass takes it: planes, the first axis of a volume, and lane-major batches. On several threads each worker
 * has its own columns, cut at whole cache lines or whole vectors (_il2d_lanes_cut), its own copy of the plan and
 * its own scratch. */
#ifndef VFFT_TRANSFORMS_FFT2D_IL2D_TURNED_F32_H
#define VFFT_TRANSFORMS_FFT2D_IL2D_TURNED_F32_H

//! The row pitch of the scratch, in complex values: whole lines, an odd number of them (VFFT_IL2D_SROW_PITCH).
#define VFFT_IL2D_TPC_PITCH(N) ((((size_t)(N) + 7) / 8 | 1) * 8)
//! The columns of a block of a plane with rn columns: those of the rule, or all of them.
static inline size_t _il2d_turned_width(size_t N, size_t rn)
{
    const size_t B = vfft_policy_il2d_turned_lanes(N);
    return rn < B ? rn : B;
}
//! The reals of the scratch of one worker: a block, in whole pages, and one page between two workers.
static inline size_t _il2d_turned_size(size_t N, size_t rn)
{
    return ((2 * _il2d_turned_width(N, rn) * VFFT_IL2D_TPC_PITCH(N) + 1023) & ~(size_t)1023) + 1024;
}
/*! Turns 4 x 4 complex values: row i of a becomes column i of b. The distances between the rows of a and of b are
 *  `as` and `bs`, in complex values. A value has the size of a double. The halves of two rows meet in a load, so
 *  only four shuffles are left. */
static inline __attribute__((always_inline)) void _il2d_turned_4x4(const float *a, size_t as, float *b, size_t bs)
{
#define ROWS_(i, j)                                                                                      \
    _mm256_insertf128_pd(_mm256_castpd128_pd256(_mm_loadu_pd((const double *)(a + 2 * ((i) * as + (j))))), \
                         _mm_loadu_pd((const double *)(a + 2 * (((i) + 2) * as + (j)))), 1)
    const __m256d x0 = ROWS_(0, 0), x1 = ROWS_(1, 0), x2 = ROWS_(0, 2), x3 = ROWS_(1, 2);
#undef ROWS_
    _mm256_storeu_pd((double *)b, _mm256_unpacklo_pd(x0, x1));
    _mm256_storeu_pd((double *)(b + 2 * bs), _mm256_unpackhi_pd(x0, x1));
    _mm256_storeu_pd((double *)(b + 4 * bs), _mm256_unpacklo_pd(x2, x3));
    _mm256_storeu_pd((double *)(b + 6 * bs), _mm256_unpackhi_pd(x2, x3));
}
/*! Turns two columns of four rows: from the rows of the plane z to two rows of the scratch S, or back (out). The
 *  distances between the rows are rn and P. */
static inline __attribute__((always_inline)) void _il2d_turned_4x2(float *z, size_t rn, float *S, size_t P, const int out)
{
    double *d = (double *)z, *s = (double *)S;
    if (out)
    {
        const __m256d a = _mm256_loadu_pd(s), b = _mm256_loadu_pd(s + P);
        const __m256d lo = _mm256_unpacklo_pd(a, b), hi = _mm256_unpackhi_pd(a, b); //! rows 0 and 2, rows 1 and 3
        _mm_storeu_pd(d, _mm256_castpd256_pd128(lo));
        _mm_storeu_pd(d + rn, _mm256_castpd256_pd128(hi));
        _mm_storeu_pd(d + 2 * rn, _mm256_extractf128_pd(lo, 1));
        _mm_storeu_pd(d + 3 * rn, _mm256_extractf128_pd(hi, 1));
    }
    else
    {
        const __m256d a = _mm256_insertf128_pd(_mm256_castpd128_pd256(_mm_loadu_pd(d)), _mm_loadu_pd(d + 2 * rn), 1);
        const __m256d b = _mm256_insertf128_pd(_mm256_castpd128_pd256(_mm_loadu_pd(d + rn)), _mm_loadu_pd(d + 3 * rn), 1);
        _mm256_storeu_pd(s, _mm256_unpacklo_pd(a, b));
        _mm256_storeu_pd(s + P, _mm256_unpackhi_pd(a, b));
    }
}
/*! Copies w columns of n values between the plane z, whose rows lie rn apart, and the rows of the scratch S:
 *  to the scratch, or back (out). It goes down the rows of the plane, so it needs each of its lines once. */
static inline __attribute__((always_inline)) void _il2d_turned_copy(float *z, size_t rn, float *S, size_t P, size_t n, size_t w,
                                                                    const int out)
{
    size_t r, c, i;
    for (r = 0; r + 4 <= n; r += 4)
    {
        for (c = 0; c + 4 <= w; c += 4)
            if (out)
                _il2d_turned_4x4(S + 2 * (c * P + r), P, z + 2 * (r * rn + c), rn);
            else
                _il2d_turned_4x4(z + 2 * (r * rn + c), rn, S + 2 * (c * P + r), P);
        for (; c + 2 <= w; c += 2)
            _il2d_turned_4x2(z + 2 * (r * rn + c), rn, S + 2 * (c * P + r), P, out);
        for (; c < w; c++)
            for (i = r; i < r + 4; i++)
                if (out)
                    vfftf__cx1(z + 2 * (i * rn + c), S + 2 * (c * P + i));
                else
                    vfftf__cx1(S + 2 * (c * P + i), z + 2 * (i * rn + c));
    }
    for (; r < n; r++)
        for (c = 0; c < w; c++)
            if (out)
                vfftf__cx1(z + 2 * (r * rn + c), S + 2 * (c * P + r));
            else
                vfftf__cx1(S + 2 * (c * P + r), z + 2 * (r * rn + c));
}
//! Runs the pass over the columns [k, end) as worker w, a block at a time.
static void _il2d_tpc_cols_range_w(const vfft_ilcol_t *c, int w, const vfft_real *src, vfft_real *dst, size_t rn, size_t k,
                                   size_t end, int rev)
{
    const size_t N = (size_t)c->N, P = VFFT_IL2D_TPC_PITCH(N), B = _il2d_turned_width(N, c->rn);
    vfft_real *S = c->tpcscr + (size_t)w * _il2d_turned_size(N, c->rn);
    struct vfft_plan_s *pl = w > 0 ? c->tpcw[w - 1] : c->tpcplan;
    size_t l;
    for (; k < end; k += B)
    {
        const size_t n = end - k < B ? end - k : B;
        _il2d_turned_copy((vfft_real *)src + 2 * k, rn, S, P, N, n, 0);
        for (l = 0; l < n; l++)
            _vfft_exec6((vfft_plan)pl, rev ? VFFT_BACKWARD : VFFT_FORWARD, S + 2 * l * P, NULL, S + 2 * l * P, NULL);
        _il2d_turned_copy(dst + 2 * k, rn, S, P, N, n, 1);
    }
}
//! The same on one thread, with the plan itself.
static void _il2d_tpc_cols_range(const vfft_ilcol_t *c, const vfft_real *src, vfft_real *dst, size_t rn, size_t c0, size_t c1,
                                 int rev)
{
    _il2d_tpc_cols_range_w(c, 0, src, dst, rn, c0, c1, rev);
}
//! The columns of one worker.
typedef struct
{
    const vfft_ilcol_t *c;
    const vfft_real *src;
    vfft_real *dst;
    size_t rn, lo, hi;
    int rev, w;
} _il2d_turned_arg_t;
static void _il2d_turned_tramp(void *v)
{
    const _il2d_turned_arg_t *a = (const _il2d_turned_arg_t *)v;
    _il2d_tpc_cols_range_w(a->c, a->w, a->src, a->dst, a->rn, a->lo, a->hi, a->rev);
}
static inline int _il2d_lanes_team(size_t rn, int T);
static inline size_t _il2d_lanes_cut(size_t rn, int team, int t);
//! The workers of the pass at T threads: one at least.
static inline int _il2d_turned_team(size_t rn, int T) { return T > 1 ? _il2d_lanes_team(rn, T) : 1; }
/*! Runs the pass on up to T threads. Returns 0, with nothing done, where the columns are too few for two workers,
 *  or the copies of the plan are too few. */
static int _il2d_tpc_cols_mt(const vfft_ilcol_t *c, const vfft_real *src, vfft_real *dst, size_t rn, int rev, int T)
{
    _il2d_turned_arg_t a[THREAD_POOL_MAX_DISPATCH];
    int t;
    T = _il2d_turned_team(rn, thread_pool_workers_for(T));
    if (T < 2 || !c->tpcplan || c->tpcw_n < T - 1)
        return 0;
    for (t = 0; t < T; t++)
        a[t] = (_il2d_turned_arg_t){ c, src, dst, rn, _il2d_lanes_cut(rn, T, t), _il2d_lanes_cut(rn, T, t + 1), rev, t };
    thread_pool_run(T, _il2d_turned_tramp, a, sizeof a[0]); //! the caller runs a[0]
    return 1;
}

#endif // VFFT_TRANSFORMS_FFT2D_IL2D_TURNED_F32_H
