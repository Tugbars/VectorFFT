/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/*!
 * @file lm_pair_il.h
 * @brief The lane-major batch of 1D real transforms at an odd N, or at N = 2: two real
 *        lanes read as one complex lane, the complex column pass of N, and a pass that
 *        separates the two spectra.
 *
 * Why. The real batch of il/rank1/lm_batch_il.h packs two neighbouring reals of one
 * transform into one complex value, and runs its chain at N / 2: an odd N has no such half,
 * and N = 2 leaves a chain of one point. But in a lane-major row, lanes 2j and 2j + 1 are two
 * reals of two transforms side by side, which is how one complex value is stored. So the K
 * real lanes are read, as they lie, as Kc = ceil(K / 2) complex lanes z = a + i b, and the
 * column pass of the complex batch runs over them at the length N itself. That pass serves
 * every N: chains, the Rader stage, Bluestein and the turned prime pass, with their threaded
 * forms. a and b are real, so their spectra are Hermitian, and one pass over the bins
 * separates them (f < H = N / 2 + 1, the mirror N - f taken mod N):
 * @verbatim
 *   A[f] = (Z[f] + conj Z[N - f]) / 2        B[f] = (Z[f] - conj Z[N - f]) / (2i)
 * @endverbatim
 * C2R is the transpose: the pass forms Z[f] = A[f] + i B[f] and Z[N - f] = conj(A[f] - i B[f])
 * from the bins, and the backward column pass writes a + i b, the reals of the two lanes. A
 * bin that is its own mirror (bin 0, and bin 1 at N = 2) gives its real part only, as every
 * C2R of the library takes it.
 *
 * The data flow, out of place and in place alike:
 * @verbatim
 *   R2C, even K   the pass from the caller's plane into lm_W; the separation into the spectrum
 *   R2C, odd K    the caller's rows into lm_W at a pitch of Kc complex values, the last lane
 *                 with a zero partner; the pass into the second plane; the separation
 *   C2R, even K   the unseparation into lm_W; the backward pass into the caller's plane
 *   C2R, odd K    the unseparation; the backward pass into the second plane; its rows into
 *                 the caller's plane without the zero partner
 * @endverbatim
 * Every read of the caller's input comes before the first write into its output, so one
 * buffer serves both placements, and C2R out of place leaves its input as it was. An odd K
 * needs the copy because a row of K reals is not a whole number of complex values.
 *
 * Threads. The pass runs in the threaded form of the plan. The edges run over whole rows,
 * split among the workers where the pass is threaded, and on the calling thread otherwise:
 * their work is one read and one write of the plane, which a pass that runs on one thread
 * does not need help with.
 *
 * The row. The plan has the key of the real batch (rank 1, N, K, real, lane-major), with the
 * chain of N and the forms of the pass over Kc lanes on it. An odd N, or N = 2, never meets
 * the row of an even N. The estimate plans it as the complex lane-major batch of N over Kc
 * lanes (il/estimate/real_estimate_lm_il.h). The real batches of rank 2 to 7 with such a last
 * extent take this plan as the child of their blocks (il/rank2/lm_batch2dr_il.h).
 *
 * The short lengths (vfft_policy_lm_real_short: 2, and an odd N up to 11) do not pair their
 * lanes: one real kernel reads the reals of every lane and writes its bins, in one read and one
 * write of the plane (the section of the short transforms, below).
 *
 * vfft.c includes it right after il/rank1/lm_batch_il.h, whose pass, race and order of rows
 * it runs.
 */
#ifndef VFFT_IL_LM_PAIR_IL_H
#define VFFT_IL_LM_PAIR_IL_H

/*!
 * @brief One row of bins of the separation.
 *
 * @param P  row f of the pass: Kc complex values
 * @param Q  row N - f of the pass; P itself for a row that is its own mirror
 * @param z  the K bins of row f
 * @param w  the complex lanes, Kc
 * @param K  the real lanes: 2 w, or 2 w - 1 at an odd K
 */
static inline void _lmp_sep_row(const vfft_real *P, const vfft_real *Q, vfft_real *z, size_t w, size_t K)
{
    size_t j = 0;
    //! Its own mirror: A = Re Z and B = Im Z, with imaginary parts that are exactly zero.
    if (P == Q)
    {
        for (; j < w; j++)
        {
            z[4 * j] = P[2 * j];
            z[4 * j + 1] = 0.0;
            if (2 * j + 1 < K)
            {
                z[4 * j + 2] = P[2 * j + 1];
                z[4 * j + 3] = 0.0;
            }
        }
        return;
    }
#ifndef VFFT_FLOAT
    {
        //! Two complex lanes a step: four real lanes of bins, A and B of each pair side by side.
        const size_t wv = K / 2;
        const __m256d half = _mm256_set1_pd(0.5), cj = _mm256_setr_pd(0.0, -0.0, 0.0, -0.0);
        for (; j + 2 <= wv; j += 2)
        {
            const __m256d p = _mm256_loadu_pd(P + 2 * j), q = _mm256_xor_pd(_mm256_loadu_pd(Q + 2 * j), cj);
            const __m256d a = _mm256_mul_pd(half, _mm256_add_pd(p, q)), d = _mm256_mul_pd(half, _mm256_sub_pd(p, q));
            const __m256d b = _mm256_xor_pd(_mm256_permute_pd(d, 5), cj); //! -i d
            _mm256_storeu_pd(z + 4 * j, _mm256_permute2f128_pd(a, b, 0x20));
            _mm256_storeu_pd(z + 4 * j + 4, _mm256_permute2f128_pd(a, b, 0x31));
        }
    }
#endif
    for (; j < w; j++)
    {
        const vfft_real pr = P[2 * j], pi = P[2 * j + 1], qr = Q[2 * j], qi = -Q[2 * j + 1];
        z[4 * j] = (vfft_real)0.5 * (pr + qr);
        z[4 * j + 1] = (vfft_real)0.5 * (pi + qi);
        if (2 * j + 1 < K)
        {
            z[4 * j + 2] = (vfft_real)0.5 * (pi - qi);
            z[4 * j + 3] = (vfft_real)-0.5 * (pr - qr);
        }
    }
}
/*!
 * @brief One row of bins of the unseparation.
 *
 * @param z  the K bins of row f
 * @param P  row f of the plane of the pass: Z[f] = A + i B
 * @param Q  row N - f: Z[N - f] = conj(A - i B); NULL for a row that is its own mirror,
 *           which takes Z = Re A + i Re B
 * @param w  the complex lanes, Kc
 * @param K  the real lanes: 2 w, or 2 w - 1 at an odd K, whose last B is zero
 */
static inline void _lmp_unsep_row(const vfft_real *z, vfft_real *P, vfft_real *Q, size_t w, size_t K)
{
    size_t j = 0;
    if (!Q)
    {
        for (; j < w; j++)
        {
            P[2 * j] = z[4 * j];
            P[2 * j + 1] = (2 * j + 1 < K) ? z[4 * j + 2] : (vfft_real)0.0;
        }
        return;
    }
#ifndef VFFT_FLOAT
    {
        const size_t wv = K / 2;
        const __m256d cj = _mm256_setr_pd(0.0, -0.0, 0.0, -0.0), sg = _mm256_setr_pd(-0.0, 0.0, -0.0, 0.0);
        for (; j + 2 <= wv; j += 2)
        {
            const __m256d v0 = _mm256_loadu_pd(z + 4 * j), v1 = _mm256_loadu_pd(z + 4 * j + 4);
            const __m256d a = _mm256_permute2f128_pd(v0, v1, 0x20), b = _mm256_permute2f128_pd(v0, v1, 0x31);
            const __m256d ib = _mm256_xor_pd(_mm256_permute_pd(b, 5), sg); //! i B
            _mm256_storeu_pd(P + 2 * j, _mm256_add_pd(a, ib));
            _mm256_storeu_pd(Q + 2 * j, _mm256_xor_pd(_mm256_sub_pd(a, ib), cj));
        }
    }
#endif
    for (; j < w; j++)
    {
        const int hasb = 2 * j + 1 < K;
        const vfft_real ar = z[4 * j], ai = z[4 * j + 1], br = hasb ? z[4 * j + 2] : (vfft_real)0.0,
                        bi = hasb ? z[4 * j + 3] : (vfft_real)0.0;
        P[2 * j] = ar - bi;
        P[2 * j + 1] = ai + br;
        Q[2 * j] = ar + bi;
        Q[2 * j + 1] = br - ai;
    }
}

//! The edge passes of the plan.
enum { _LMP_COPYIN, _LMP_SEP, _LMP_UNSEP, _LMP_COPYOUT };
//! The argument of one worker of an edge pass: the rows [lo, hi) of the phase.
typedef struct { const struct vfft_plan_s *h; const vfft_real *src; vfft_real *dst; size_t lo, hi; int phase; } _lmp_edge_arg_t;
/*! Runs the rows of one worker. The plane of the pass has rows of Kc complex values; where the
 *  chain leaves its bins out of order, bin f is in row perm[f]. */
static void _lmp_edge_tramp(void *v)
{
    const _lmp_edge_arg_t *a = (const _lmp_edge_arg_t *)v;
    const struct vfft_plan_s *h = a->h;
    const size_t N = (size_t)h->N, K = h->K, Kc = (K + 1) / 2, pw = 2 * Kc;
    const int *perm = h->lm_perm;
    size_t r;
    switch (a->phase)
    {
    case _LMP_COPYIN: //! row e of the reals into row e of the plane, with a zero partner for the last lane
        for (r = a->lo; r < a->hi; r++)
        {
            memcpy(a->dst + r * pw, a->src + r * K, K * sizeof(vfft_real));
            a->dst[r * pw + K] = 0.0;
        }
        break;
    case _LMP_COPYOUT: //! row e of the plane into row e of the reals, without the zero partner
        for (r = a->lo; r < a->hi; r++)
            memcpy(a->dst + r * K, a->src + r * pw, K * sizeof(vfft_real));
        break;
    case _LMP_SEP: //! bin row f from the rows f and N - f of the pass
        for (r = a->lo; r < a->hi; r++)
        {
            const size_t m = r ? N - r : 0;
            const vfft_real *P = a->src + (perm ? (size_t)perm[r] : r) * pw;
            const vfft_real *Q = m == r ? P : a->src + (perm ? (size_t)perm[m] : m) * pw;
            _lmp_sep_row(P, Q, a->dst + 2 * r * K, Kc, K);
        }
        break;
    default: //! _LMP_UNSEP: the rows f and N - f of the pass from bin row f
        for (r = a->lo; r < a->hi; r++)
        {
            const size_t m = r ? N - r : 0;
            vfft_real *P = a->dst + (perm ? (size_t)perm[r] : r) * pw;
            vfft_real *Q = m == r ? NULL : a->dst + (perm ? (size_t)perm[m] : m) * pw;
            _lmp_unsep_row(a->src + 2 * r * K, P, Q, Kc, K);
        }
        break;
    }
}
/*! Runs one edge pass over its rows: N rows for the copies, H for the separations. The rows
 *  are split among the workers where the pass of the plan is threaded; each worker takes
 *  whole rows, so the bins are those of one thread to the last bit. */
static void _lmp_edges(const struct vfft_plan_s *h, int phase, const vfft_real *src, vfft_real *dst)
{
    _lmp_edge_arg_t a[THREAD_POOL_MAX_DISPATCH];
    const size_t rows = (phase == _LMP_COPYIN || phase == _LMP_COPYOUT) ? (size_t)h->N : (size_t)h->N / 2 + 1;
    int T = (h->nthreads > 1 && h->il2d_col.colmt) ? thread_pool_workers_for(h->nthreads) : 1, t;
    if (T > THREAD_POOL_MAX_DISPATCH)
        T = THREAD_POOL_MAX_DISPATCH;
    if ((size_t)T > rows)
        T = (int)rows;
    for (t = 0; t < (T < 2 ? 1 : T); t++)
    {
        a[t].h = h; a[t].src = src; a[t].dst = dst; a[t].phase = phase;
        a[t].lo = T < 2 ? 0 : rows * (size_t)t / (size_t)T;
        a[t].hi = T < 2 ? rows : rows * (size_t)(t + 1) / (size_t)T;
    }
    if (T < 2)
        _lmp_edge_tramp(&a[0]);
    else
        thread_pool_run(T, _lmp_edge_tramp, a, sizeof a[0]);
}

//! The executor of a short N, below.
static int _lms_exec(struct vfft_plan_s *h, const vfft_real *in, vfft_real *out);
//! The R2C executor: the pass over the lanes read in pairs (through a copy at an odd K), and the separation.
static int _lmp_exec_r2c(struct vfft_plan_s *h, vfft_dir_t dir, const vfft_real *xin, vfft_real *zout)
{
    const size_t Kc = (h->K + 1) / 2;
    vfft_real *W0 = h->lm_W;
    (void)dir; //! an R2C plan runs forward only; the other direction is refused earlier
    if (h->lm_short)
        return _lms_exec(h, xin, zout);
    if (h->K & 1)
    {
        vfft_real *W1 = W0 + 2 * (size_t)h->N * Kc;
        _lmp_edges(h, _LMP_COPYIN, xin, W0);
        _lm_cols(h, W0, W1, 0);
        _lmp_edges(h, _LMP_SEP, W1, zout);
    }
    else
    {
        _lm_cols(h, xin, W0, 0);
        _lmp_edges(h, _LMP_SEP, W0, zout);
    }
    return 0;
}
//! The C2R executor: the unseparation, and the backward pass (through a copy at an odd K).
static int _lmp_exec_c2r(struct vfft_plan_s *h, vfft_dir_t dir, const vfft_real *zin, vfft_real *xout)
{
    const size_t Kc = (h->K + 1) / 2;
    vfft_real *W0 = h->lm_W;
    (void)dir; //! a C2R plan runs backward only
    if (h->lm_short)
        return _lms_exec(h, zin, xout);
    _lmp_edges(h, _LMP_UNSEP, zin, W0);
    if (h->K & 1)
    {
        vfft_real *W1 = W0 + 2 * (size_t)h->N * Kc;
        _lm_cols(h, W0, W1, 1);
        _lmp_edges(h, _LMP_COPYOUT, W1, xout);
    }
    else
        _lm_cols(h, W0, xout, 1);
    return 0;
}

/*!
 * @name The short transforms: one real kernel over all the lanes
 *
 * At a last extent that vfft_policy_lm_real_short names (2, or an odd 3 to 11), the whole
 * transform of a lane is one kernel that holds its values in registers. The one-kernel real
 * transform (il/real/zrm.h) reads element l of transform k at x[l Ls + k] and writes bin l at
 * z[2 (l OLs + k)]: with Ls = OLs = K that is the lane-major batch itself, every lane in one
 * call, with one read and one write of the plane. N = 2 is the two-point butterfly, here.
 *
 * In place, the bins of a lane lie over reals of other lanes that a later step still reads,
 * so the input is first copied into lm_W. On several threads, where the plan says so
 * (il2d_col.colmt), the lanes are cut among the workers in blocks of 8, so that every lane
 * is computed as on one thread, to the last bit.
 */
//! @{

/*! The two-point butterfly over the lanes [lo, hi): R2C z0 = x0 + x1 and z1 = x0 - x1 with
 *  zero imaginary parts; C2R x0 = Re z0 + Re z1 and x1 = Re z0 - Re z1. */
static void _lms_two(const vfft_real *src, vfft_real *dst, size_t K, size_t lo, size_t hi, int c2r)
{
    size_t t = lo;
    if (!c2r)
    {
        const vfft_real *x0 = src, *x1 = src + K;
        vfft_real *z0 = dst, *z1 = dst + 2 * K;
#ifndef VFFT_FLOAT
        const __m256d zero = _mm256_setzero_pd();
        for (; t + 4 <= hi; t += 4)
        {
            const __m256d a = _mm256_loadu_pd(x0 + t), b = _mm256_loadu_pd(x1 + t);
            const __m256d s = _mm256_add_pd(a, b), d = _mm256_sub_pd(a, b);
            const __m256d sl = _mm256_unpacklo_pd(s, zero), sh = _mm256_unpackhi_pd(s, zero);
            const __m256d dl = _mm256_unpacklo_pd(d, zero), dh = _mm256_unpackhi_pd(d, zero);
            _mm256_storeu_pd(z0 + 2 * t, _mm256_permute2f128_pd(sl, sh, 0x20));
            _mm256_storeu_pd(z0 + 2 * t + 4, _mm256_permute2f128_pd(sl, sh, 0x31));
            _mm256_storeu_pd(z1 + 2 * t, _mm256_permute2f128_pd(dl, dh, 0x20));
            _mm256_storeu_pd(z1 + 2 * t + 4, _mm256_permute2f128_pd(dl, dh, 0x31));
        }
#endif
        for (; t < hi; t++)
        {
            const vfft_real a = x0[t], b = x1[t];
            z0[2 * t] = a + b;
            z0[2 * t + 1] = 0.0;
            z1[2 * t] = a - b;
            z1[2 * t + 1] = 0.0;
        }
    }
    else
    {
        const vfft_real *z0 = src, *z1 = src + 2 * K;
        vfft_real *x0 = dst, *x1 = dst + K;
#ifndef VFFT_FLOAT
        for (; t + 4 <= hi; t += 4)
        {
            //! The real parts of four bins: [r0 i0 r1 i1] [r2 i2 r3 i3] -> [r0 r1 r2 r3].
            const __m256d p0 = _mm256_loadu_pd(z0 + 2 * t), p1 = _mm256_loadu_pd(z0 + 2 * t + 4);
            const __m256d q0 = _mm256_loadu_pd(z1 + 2 * t), q1 = _mm256_loadu_pd(z1 + 2 * t + 4);
            const __m256d a = _mm256_unpacklo_pd(_mm256_permute2f128_pd(p0, p1, 0x20), _mm256_permute2f128_pd(p0, p1, 0x31));
            const __m256d b = _mm256_unpacklo_pd(_mm256_permute2f128_pd(q0, q1, 0x20), _mm256_permute2f128_pd(q0, q1, 0x31));
            _mm256_storeu_pd(x0 + t, _mm256_add_pd(a, b));
            _mm256_storeu_pd(x1 + t, _mm256_sub_pd(a, b));
        }
#endif
        for (; t < hi; t++)
        {
            const vfft_real a = z0[2 * t], b = z1[2 * t];
            x0[t] = a + b;
            x1[t] = a - b;
        }
    }
}
//! The argument of one worker: the lanes [lo, hi), or for the copy of the input the doubles [lo, hi).
typedef struct { const struct vfft_plan_s *h; const vfft_real *src; vfft_real *dst; size_t lo, hi; int c2r, copy; } _lms_arg_t;
//! Runs the lanes of one worker through the kernel, or copies its part of the input.
static void _lms_tramp(void *v)
{
    const _lms_arg_t *a = (const _lms_arg_t *)v;
    const struct vfft_plan_s *h = a->h;
    const size_t K = h->K;
    if (a->copy)
        memcpy(a->dst + a->lo, a->src + a->lo, (a->hi - a->lo) * sizeof(vfft_real));
    else if (!h->lm_kf)
        _lms_two(a->src, a->dst, K, a->lo, a->hi, a->c2r);
    else if (!a->c2r)
        h->lm_kf(a->src + a->lo, NULL, a->dst + 2 * a->lo, NULL, NULL, NULL, K, 0, K, 0, a->hi - a->lo);
    else
        h->lm_kf(a->src + 2 * a->lo, NULL, a->dst + a->lo, NULL, NULL, NULL, K, 0, K, 0, a->hi - a->lo);
}
//! The workers of the plan: where the lanes are split, one for each block of 8 lanes at most.
static int _lms_workers(const struct vfft_plan_s *h)
{
    int T;
    if (h->nthreads <= 1 || !h->il2d_col.colmt)
        return 1;
    T = thread_pool_workers_for(h->nthreads);
    if ((size_t)T > h->K / 8)
        T = (int)(h->K / 8);
    if (T > THREAD_POOL_MAX_DISPATCH)
        T = THREAD_POOL_MAX_DISPATCH;
    return T < 1 ? 1 : T;
}
//! Runs one phase on the workers: the kernel over lane blocks of 8, or the copy of n doubles.
static void _lms_run(const struct vfft_plan_s *h, const vfft_real *src, vfft_real *dst, int c2r, int copy, size_t n)
{
    _lms_arg_t a[THREAD_POOL_MAX_DISPATCH];
    const int T = _lms_workers(h);
    const size_t K = h->K, blocks = K / 8;
    int t;
    for (t = 0; t < T; t++)
    {
        a[t].h = h; a[t].src = src; a[t].dst = dst; a[t].c2r = c2r; a[t].copy = copy;
        if (copy)
        {
            a[t].lo = n * (size_t)t / (size_t)T;
            a[t].hi = n * (size_t)(t + 1) / (size_t)T;
        }
        else
        {
            a[t].lo = T < 2 ? 0 : 8 * (blocks * (size_t)t / (size_t)T);
            a[t].hi = (T < 2 || t == T - 1) ? K : 8 * (blocks * (size_t)(t + 1) / (size_t)T);
        }
    }
    if (T < 2)
        _lms_tramp(&a[0]);
    else
        thread_pool_run(T, _lms_tramp, a, sizeof a[0]);
}
//! The executor of both directions: in place through the copy in lm_W.
static int _lms_exec(struct vfft_plan_s *h, const vfft_real *in, vfft_real *out)
{
    const int c2r = h->transform == VFFT_C2R;
    const size_t n = c2r ? 2 * ((size_t)h->N / 2 + 1) * h->K : (size_t)h->N * h->K;
    if (in == out)
    {
        _lms_run(h, in, h->lm_W, c2r, 1, n);
        in = h->lm_W;
    }
    _lms_run(h, in, out, c2r, 0, 0);
    return 0;
}
//! One candidate of the race of the short transform: serial, or the lanes split among the workers.
typedef struct { struct vfft_plan_s *h; vfft_real *in, *out; int colmt; } _lms_cand_t;
static void _lms_cand_run(void *v)
{
    _lms_cand_t *a = (_lms_cand_t *)v;
    a->h->il2d_col.colmt = a->colmt;
    (void)_lms_exec(a->h, a->in, a->out);
}
/*!
 * @brief Settles whether the short transform splits its lanes among the workers.
 *
 * On one thread, or where the lanes give fewer than two blocks of 8, it runs serial and reads
 * nothing. Otherwise the choice is on the row of the batch (cmt=, with lms=1, which says that
 * the row is that of the short transform and not of the lanes in pairs): read from there, or
 * raced, serial against split, and recorded. A replay without it is refused.
 *
 * @return 0; -1 when the planes of the race could not be allocated, or a replay was refused
 */
static int _lms_settle(struct vfft_plan_s *h, struct vfft_wisdom_s *W, const vfft_cfg_t *cfg, const vw2_ilcol_key_t *key)
{
    const int T = h->nthreads, N = h->N;
    const int usable = W && !W->vw2_off_2d && !cfg->recalibrate;
    int R[8], nst = 0, cmt = -1;
    h->il2d_col.colmt = 0;
    if (T <= 1 || thread_pool_workers_for(T) < 2 || h->K < 16)
        return 0;
    if (usable && vw2_ilcol_chain_lookup(&W->vw2, key, R, &nst, NULL, NULL, NULL, &cmt, NULL, NULL) && nst == 1 &&
        R[0] == N && vw2_ilcol_tok_geti(&W->vw2, key, "lms", 0) == 1 && (cmt == 0 || cmt == 1))
    {
        h->il2d_col.colmt = cmt;
        return 0;
    }
    if (vfft_replaying())
    {
        char kb[224];
        vw2_ilcol_key_text(key, kb, sizeof kb);
        vfft_replay_refuse("the short real batch of %s: the row holds no threaded choice of its kernel (cmt= with lms=1)", kb);
        return -1;
    }
    {
        const size_t PN = 2 * ((size_t)N / 2 + 1) * h->K + 8;
        vfft_real *in = (vfft_real *)vfft_aligned_alloc(PN * sizeof(vfft_real));
        vfft_real *out = (vfft_real *)vfft_aligned_alloc(PN * sizeof(vfft_real));
        _lms_cand_t ac[2];
        vfft_race_arm_t arms[2];
        double ns[2] = { 0, 0 };
        size_t q;
        if (!in || !out)
        {
            vfft_aligned_free(in);
            vfft_aligned_free(out);
            _vfft_warn("vfft_create: lane-major interleaved real batch N=%d x K=%zu: out of memory (measuring its threads "
                       "needs %.1f MB of planes)", N, h->K, 2.0 * (double)PN * sizeof(vfft_real) / 1048576.0);
            return -1;
        }
        for (q = 0; q < PN; q++)
            in[q] = out[q] = (vfft_real)((double)(q % 97) * 0.01 - 0.5);
        ac[0].h = ac[1].h = h;
        ac[0].in = ac[1].in = in;
        ac[0].out = ac[1].out = out;
        ac[0].colmt = 0;
        ac[1].colmt = 1;
        arms[0].name = "serial";
        arms[1].name = "lanes";
        arms[0].run = arms[1].run = _lms_cand_run;
        arms[0].ctx = &ac[0];
        arms[1].ctx = &ac[1];
        {
            //! Threaded candidates: two untimed passes first, and no pause.
            vfft_race_proto_t proto = (vfft_race_proto_t){ 7, 1, VFFT_RACE_MIN, 1, 2, NULL, NULL, 0 };
            proto.reps = _il2d_race_reps(_lms_cand_run, &ac[0], 0.0);
            _vfft_create_race_count++;
            vfft_race_run(&proto, arms, 2, ns);
        }
        cmt = ns[1] < ns[0];
        h->il2d_col.colmt = cmt;
        if (getenv("VFFT_IL2D_LOG"))
            fprintf(stderr, "[lms] %d x %zu T=%d: serial=%.0f lanes=%.0f -> cmt=%d\n", N, h->K, T, ns[0], ns[1], cmt);
        vfft_aligned_free(in);
        vfft_aligned_free(out);
    }
    if (W && !W->vw2_off_2d)
    {
        int changed = vw2_ilcol_chain_bank(&W->vw2, key, &N, 1, -1, -1, -1, cmt, T, -1, 0.0) >= 0;
        changed |= vw2_ilcol_tok_seti(&W->vw2, key, "lms", 1) == VW2_OK;
        if (changed)
            _vw2_persist(W, cfg);
    }
    return 0;
}
//! @}

/*! Creates the plan of a short lane-major real batch (vfft_policy_lm_real_short): one real
 *  kernel over all the lanes, R2C or C2R by the request. Returns NULL, with a warning, when
 *  the request is refused. */
static vfft_plan _vfft_create_lms_il(const vfft_cfg_t *cfg, struct vfft_wisdom_s *W, int N, size_t K)
{
    const int T = _vfft_plan_threads(cfg), c2r = cfg->transform == VFFT_C2R;
    vw2_ilcol_key_t ck;
    struct vfft_plan_s *h;
    memset(&ck, 0, sizeof ck);
    ck.rank = 1; ck.n0 = N; ck.n1 = K; ck.ord = VW2_ORD_NAT; ck.real = 1; ck.nthreads = T; ck.lm = 1;
    h = (struct vfft_plan_s *)vfft_plain_calloc(1, sizeof *h);
    if (!h)
    {
        _vfft_warn("vfft_create: lane-major interleaved %s batch N=%d x K=%zu: out of memory (the plan)",
                   _vfft_tname(cfg->transform), N, K);
        return NULL;
    }
    h->transform = c2r ? VFFT_C2R : VFFT_R2C;
    h->placement = cfg->placement;
    h->layout = (int)VFI_LAYOUT_IL;
    h->N = N;
    h->N2 = 0;
    h->K = K;
    h->nthreads = T;
    h->lm = 1;
    h->lm_pair = 1;
    h->lm_short = 1;
    h->lm_M = N;
    h->lm_kf = N == 2 ? NULL : vfft_zrm_fn(N, c2r);
    h->il2d_col.N = N;
    h->il2d_col.rn = K;
    //! In place: the copy of the input, 2 (N/2 + 1) K doubles at most.
    if (cfg->placement == VFFT_INPLACE)
    {
        h->lm_W = (vfft_real *)vfft_aligned_alloc((2 * ((size_t)N / 2 + 1) * K + 8) * sizeof(vfft_real));
        if (!h->lm_W)
        {
            _vfft_warn("vfft_create: lane-major interleaved %s batch N=%d x K=%zu in place: out of memory (the copy of its "
                       "input needs %.1f MB)", _vfft_tname(cfg->transform), N, K,
                       (2.0 * ((double)N / 2 + 1) * (double)K + 8.0) * sizeof(vfft_real) / 1048576.0);
            free(h);
            return NULL;
        }
    }
    //! Out of memory in the race, which has warned, or a replay refused.
    if (_lms_settle(h, W, cfg, &ck))
    {
        vfft_destroy((vfft_plan)h);
        return NULL;
    }
    h->k1_exec = c2r ? _lmp_exec_c2r : _lmp_exec_r2c;
    h->k1_go[VFFT_FORWARD] = c2r ? NULL : _lmp_exec_r2c;
    h->k1_go[VFFT_BACKWARD] = c2r ? _lmp_exec_c2r : NULL;
    return (vfft_plan)h;
}

/*! Creates the plan of a lane-major batch of 1D real transforms at an odd N or at N = 2, R2C
 *  or C2R by the request: the column pass of N over Kc lanes, in natural order, on the row of
 *  the real batch that the two directions share. Returns NULL, with a warning, when the
 *  request is refused. */
static vfft_plan _vfft_create_lmp_il(const vfft_cfg_t *cfg, struct vfft_wisdom_s *W, int N, size_t K)
{
    const int T = _vfft_plan_threads(cfg), c2r = cfg->transform == VFFT_C2R;
    const size_t Kc = (K + 1) / 2, planes = (K & 1) ? 2 : 1;
    vw2_ilcol_key_t ck;
    vfft_ilcol_t col;
    char forms[64];
    int bwl = -1, btf = -1, bro = -1, bcmt = -1, bcmtt = -1, bblu = -1, oom = 0;
    struct vfft_plan_s *h;
    //! A short N: one real kernel over all the lanes, where the build has it.
    if (vfft_policy_lm_real_short(N) && (N == 2 || vfft_zrm_fn(N, c2r)))
        return _vfft_create_lms_il(cfg, W, N, K);
    memset(&ck, 0, sizeof ck);
    ck.rank = 1; ck.n0 = N; ck.n1 = K; ck.ord = VW2_ORD_NAT; ck.real = 1; ck.nthreads = T; ck.lm = 1;
    _il2d_blu_ctx.W = W;
    _il2d_blu_ctx.cfg = cfg;
    _il2d_blu_ctx.N2 = Kc;
    _il2d_blu_chain_hook = _il2d_blu_m_chain;
    memset(&col, 0, sizeof col);
    forms[0] = 0;
    if (!_il2d_col_build(W, cfg, &ck, N, Kc, /*nat_req=*/1, &col, forms, sizeof forms,
                         &bwl, &btf, &bro, &bcmt, &bcmtt, &bblu, &oom))
    {
        if (!oom) //! out of memory: the warning of the builder stands
            _vfft_warn("vfft_create: lane-major interleaved %s batch N=%d x K=%zu: no column pass serves N over its "
                       "%zu lanes in pairs (the column builder refused); unsupported", _vfft_tname(cfg->transform), N, K, Kc);
        return NULL;
    }
    h = (struct vfft_plan_s *)vfft_plain_calloc(1, sizeof *h);
    if (!h)
    {
        _vfft_warn("vfft_create: lane-major interleaved %s batch N=%d x K=%zu: out of memory (the plan)",
                   _vfft_tname(cfg->transform), N, K);
        _il2d_col_free(&col);
        return NULL;
    }
    h->transform = c2r ? VFFT_C2R : VFFT_R2C;
    h->placement = cfg->placement;
    h->layout = (int)VFI_LAYOUT_IL;
    h->N = N;
    h->N2 = 0;
    h->K = K;
    h->nthreads = T;
    h->lm = 1;
    h->lm_pair = 1;
    h->lm_M = N;
    h->il2d_col = col;
    h->il2d_col.N = N;
    h->il2d_col.rn = Kc;
    h->il2d_col.wl = 0;
    h->il2d_col.cut = 0;
    h->il2d_col.tfuse = 0;
    h->il2d_col.wc = 0;
    //! A chain that leaves its bins out of order: the separations read bin f at the row that holds it.
    if (!h->il2d_col.nat && !h->il2d_col.blu && !h->il2d_col.tpc)
    {
        int ok;
        h->lm_perm = _lmr_perm_of(h->il2d_col.R, h->il2d_col.nst, N, &ok);
        if (!ok)
        {
            _vfft_warn("vfft_create: lane-major interleaved %s batch N=%d x K=%zu: the chain's order of rows does not "
                       "derive; unsupported", _vfft_tname(cfg->transform), N, K);
            _il2d_col_free(&h->il2d_col);
            free(h);
            return NULL;
        }
    }
    h->lm_W = (vfft_real *)vfft_aligned_alloc((planes * 2 * (size_t)N * Kc + 8) * sizeof(vfft_real));
    //! Out of memory for the plane of the pass (two at an odd K): refused.
    if (!h->lm_W)
    {
        _vfft_warn("vfft_create: lane-major interleaved %s batch N=%d x K=%zu: out of memory (the plane of its pass "
                   "needs %.1f MB)", _vfft_tname(cfg->transform), N, K,
                   ((double)planes * 2.0 * (double)N * (double)Kc + 8.0) * sizeof(vfft_real) / 1048576.0);
        free(h->lm_perm);
        _il2d_col_free(&h->il2d_col);
        free(h);
        return NULL;
    }
    //! The scratch of the serial dense tiles, which are raced below, as for the complex batch.
    if (T <= 1 && !h->il2d_col.blu && !h->il2d_col.tpc)
        (void)_lm_sscr_build(&h->il2d_col, N, Kc, 1);
    //! Out of memory in the race, which has warned.
    if (_lm_race(h, W, cfg, &ck, bcmt))
    {
        vfft_destroy((vfft_plan)h);
        return NULL;
    }
    //! The executor of the direction of the plan; the other direction is refused.
    h->k1_exec = c2r ? _lmp_exec_c2r : _lmp_exec_r2c;
    h->k1_go[VFFT_FORWARD] = c2r ? NULL : _lmp_exec_r2c;
    h->k1_go[VFFT_BACKWARD] = c2r ? _lmp_exec_c2r : NULL;
    //! The rows of the 1D plan of a turned prime pass go on the row of this plan, as for the even batch.
    if (W && !W->vw2_off_2d && h->il2d_col.tpcS)
    {
        vw2_key_t pk;
        vw2__ilcol_key(&ck, &pk);
        if (vfft_child_row_update(&W->vw2, &pk, "tpc_", h->il2d_col.tpcS))
            _vw2_persist(W, cfg);
    }
    (void)bcmtt; (void)bwl; (void)btf; (void)bro; (void)bblu;
    return (vfft_plan)h;
}
#endif // VFFT_IL_LM_PAIR_IL_H
