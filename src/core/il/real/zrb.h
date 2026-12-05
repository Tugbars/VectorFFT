/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/*!
 * @file zrb.h
 * @brief The real Bluestein: the real transform of an odd N that has no chain, as a
 *        convolution of length M.
 *
 * It is for a prime N, or a composite N with a factor that the flat chain has no kernel for.
 * The half spectrum comes from the structure of the convolution itself, and never from a
 * complex transform of the input widened to complex.
 *
 * Forward (R2C). With c[n] = e^(-i pi n^2 / N), w^(nk) = c[n] c[k] conj(c[k-n]), so
 * @verbatim
 *   X[k] = c[k] sum_n (x[n] c[n]) conj(c[k-n]),   k = 0 .. h,   h = (N - 1) / 2
 * @endverbatim
 * The input times the chirp, a[n] = x[n] c[n], is a real load: two products for a sample.
 * The convolution runs at the length M through a matched pair of inner transforms, forward
 * and backward. The kernel is transformed once at create, through the same forward
 * transform, so the pointwise product is made in the output order of that transform, and
 * the backward transform takes that order back. The chirp at the output is applied to the
 * bins 0 .. h only.
 *
 * Why M can be short. Only those bins are wanted, so the wrapped convolution has to keep
 * only j = k - n in [-(N - 1), h] free of aliasing: M >= (3N - 1)/2, and not 2N - 1 as for a
 * complex transform. M is given to the plan: any length that the inner plan can be built
 * for (a power of two, a length of ZTURN-T, a pair). It is often less than half of the M of
 * the complex Bluestein of the same N.
 *
 * Backward (C2R). A Hermitian spectrum makes the inverse a convolution of the half spectrum.
 * With g[0] = X[0] and g[k] = 2 X[k] for k = 1 .. h,
 * @verbatim
 *   x[n] = Re( conj(c[n]) sum_{k <= h} (g[k] conj(c[k])) c[n-k] ),   n = 0 .. N - 1
 * @endverbatim
 * (N + 1)/2 inputs give N outputs, with j = n - k in [-h, N - 1]: the same bound on M. The
 * output is a real store: the real part of one complex product. Without normalization:
 * c2r(r2c(x)) = N x. Both placements are one sequence: every read of the caller's array
 * comes before the first write.
 *
 * The plan is given M and the inner plan (its kind, its shape and its tile, as the prime
 * engine describes them). The race of an odd length tries them at create, and records
 * eng=zrb (il/real/odd_build.h, il/wisdom/wisdom2_real_il.h). K rows run as a loop over the
 * transform of one row (vfft_zrb_execute_fwd_rows, vfft_zrb_execute_bwd_rows).
 */
#ifndef VFFT_ZRB_H
#define VFFT_ZRB_H

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <immintrin.h>

// The inner plan of length M and its source, the exact values of the chirp, the packed product.
#include "il_prime.h"

//! The plan of the real Bluestein.
typedef struct vfft_zrb_s
{
    int N, h;                  //!< h = (N-1)/2: the bins beside bin 0
    int M;                     //!< the length of the convolution, >= (3N-1)/2
    _ilprime_inner_t inner;    //!< the matched pair of inner transforms of M
    double *c;                 //!< the chirp c[n], n < N: 2N doubles
    double *kf, *kb;           //!< the kernels, in the output order of the inner, times 1/M
    double *za, *zb;           //!< two packed planes of M
    char ikind[8], ishape[64]; //!< the name of the inner plan, as recorded on the row
    int itw;                   //!< the tile of the inner plan; 0: none
    /*! The threaded form (il/real/zrb_mt.h): 0 serial, 1 blocks, 2 tiles, the forms of the inner
     *  ZTURN-T; set for mt_t threads. */
    int mt, mt_t;
} vfft_zrb_plan_t;

//! Returns the smallest M that an odd N allows: (3N - 1)/2.
static inline int vfft_zrb_min_m(int N) { return N + (N - 1) / 2; }

//! Frees the plan.
static inline void vfft_zrb_destroy(vfft_zrb_plan_t *p)
{
    if (!p) return;
    _ilprime_inner_free(&p->inner);
    vfft_aligned_free(p->c);
    vfft_aligned_free(p->kf); vfft_aligned_free(p->kb);
    vfft_aligned_free(p->za); vfft_aligned_free(p->zb);
    free(p);
}

//! Writes the plan as text: "M/kind:shape[/tW]".
static inline void vfft_zrb_str(const vfft_zrb_plan_t *p, char *b, size_t sz)
{
    if (p->itw > 0) snprintf(b, sz, "%d/%s:%s/t%d", p->M, p->ikind, p->ishape, p->itw);
    else            snprintf(b, sz, "%d/%s:%s", p->M, p->ikind, p->ishape);
}

/*! Creates the plan for (N, M). The inner plan comes from the source prov, which builds the
 *  one that a description names (_ilprime_inner_from_desc in il/rank1/k1_commit.h); or,
 *  without a source, from the rule of il/rank1/il_prime.h. The caller names the inner plan
 *  afterwards (vfft_zrb_name_inner). Returns NULL when M is below the bound, or when the
 *  inner plan cannot be built. */
static inline vfft_zrb_plan_t *vfft_zrb_create(int N, int M, _ilprime_inner_provider_fn prov, void *ctx)
{
    vfft_zrb_plan_t *p;
    int ok, n, j;
    if (N < 3 || !(N & 1) || M < vfft_zrb_min_m(N)) return NULL;
    p = (vfft_zrb_plan_t *)calloc(1, sizeof *p);
    if (!p) return NULL;
    p->N = N; p->h = (N - 1) / 2; p->M = M;
    snprintf(p->ikind, sizeof p->ikind, "?");
    _ilprime_inner_provider = prov;
    _ilprime_inner_provider_ctx = ctx;
    ok = _ilprime_inner_make(M, &p->inner);
    _ilprime_inner_provider = 0;
    _ilprime_inner_provider_ctx = 0;
    if (!ok) { vfft_zrb_destroy(p); return NULL; }
    p->c  = _ilprime_alloc((size_t)2 * N);
    p->kf = _ilprime_alloc((size_t)2 * M);
    p->kb = _ilprime_alloc((size_t)2 * M);
    p->za = _ilprime_alloc((size_t)2 * M);
    p->zb = _ilprime_alloc((size_t)2 * M);
    if (!p->c || !p->kf || !p->kb || !p->za || !p->zb) { vfft_zrb_destroy(p); return NULL; }
    //! c[n] = e^(-i pi n^2 / N): the numerator of the angle is reduced mod 2N first.
    for (n = 0; n < N; n++)
    {
        const long long m2 = ((long long)n * n) % (2LL * N);
        double co, si;
        vfft_cs2pi_exact(m2, 2LL * N, &co, &si);
        p->c[2 * n] = co; p->c[2 * n + 1] = -si;
    }
    //! The forward kernel: conj(c[j]) for j in [-(N-1), h], with a negative j at M + j.
    memset(p->za, 0, (size_t)2 * M * sizeof(double));
    for (j = 0; j <= p->h; j++) { p->za[2 * j] = p->c[2 * j]; p->za[2 * j + 1] = -p->c[2 * j + 1]; }
    for (j = 1; j < N; j++) { p->za[2 * (M - j)] = p->c[2 * j]; p->za[2 * (M - j) + 1] = -p->c[2 * j + 1]; }
    _ilprime_inner_fwd(&p->inner, p->za, p->zb);
    for (j = 0; j < 2 * M; j++) p->kf[j] = p->zb[j] / (double)M;
    //! The backward kernel: c[j] for j in [-h, N-1].
    memset(p->za, 0, (size_t)2 * M * sizeof(double));
    for (j = 0; j < N; j++) { p->za[2 * j] = p->c[2 * j]; p->za[2 * j + 1] = p->c[2 * j + 1]; }
    for (j = 1; j <= p->h; j++) { p->za[2 * (M - j)] = p->c[2 * j]; p->za[2 * (M - j) + 1] = p->c[2 * j + 1]; }
    _ilprime_inner_fwd(&p->inner, p->za, p->zb);
    for (j = 0; j < 2 * M; j++) p->kb[j] = p->zb[j] / (double)M;
    return p;
}

//! Sets the name of the inner plan: its kind, its shape and its tile.
static inline void vfft_zrb_name_inner(vfft_zrb_plan_t *p, const char *kind, const char *shape, int tw)
{
    snprintf(p->ikind, sizeof p->ikind, "%s", kind);
    snprintf(p->ishape, sizeof p->ishape, "%s", shape);
    p->itw = tw;
}

//! The edge passes.

//! za[n] = x[n] c[n] for n < N: a real load, two products for a sample.
static inline void _zrb_chirp_in(const double *x, const double *c, double *za, int N)
{
    int n = 0;
#if defined(__AVX512F__)
    //! Eight samples in a step: each half of the real vector goes to the two lanes of its samples.
    {
        const __m512i lo = _mm512_setr_epi64(0, 0, 1, 1, 2, 2, 3, 3), hi = _mm512_setr_epi64(4, 4, 5, 5, 6, 6, 7, 7);
        for (; n + 8 <= N; n += 8)
        {
            const __m512d xv = _mm512_loadu_pd(x + n);
            const __m512d c0 = _mm512_loadu_pd(c + 2 * n), c1 = _mm512_loadu_pd(c + 2 * n + 8);
            _mm512_storeu_pd(za + 2 * n, _mm512_mul_pd(_mm512_permutexvar_pd(lo, xv), c0));
            _mm512_storeu_pd(za + 2 * n + 8, _mm512_mul_pd(_mm512_permutexvar_pd(hi, xv), c1));
        }
    }
#endif
#if defined(__AVX2__)
    for (; n + 4 <= N; n += 4)
    {
        const __m256d xv = _mm256_loadu_pd(x + n);
        const __m256d c0 = _mm256_loadu_pd(c + 2 * n), c1 = _mm256_loadu_pd(c + 2 * n + 4);
        //! The reals are spread as [x0 x0 x1 x1] and [x2 x2 x3 x3].
        _mm256_storeu_pd(za + 2 * n, _mm256_mul_pd(_mm256_permute4x64_pd(xv, 0x50), c0));
        _mm256_storeu_pd(za + 2 * n + 4, _mm256_mul_pd(_mm256_permute4x64_pd(xv, 0xFA), c1));
    }
#endif
    for (; n < N; n++) { za[2 * n] = x[n] * c[2 * n]; za[2 * n + 1] = x[n] * c[2 * n + 1]; }
}

//! out[k] = a[k] c[k] for k < cnt, as packed complex values.
static inline void _zrb_cmul_out(const double *a, const double *c, double *out, int cnt)
{
    int k = 0;
#if defined(__AVX512F__)
    //! Four points in a step, with the operations of the 256-bit step.
    for (; k + 4 <= cnt; k += 4)
    {
        const __m512d av = _mm512_loadu_pd(a + 2 * k), cv = _mm512_loadu_pd(c + 2 * k);
        const __m512d cr = _mm512_movedup_pd(cv), ci = _mm512_permute_pd(cv, 0xFF);
        const __m512d t = _mm512_mul_pd(_mm512_permute_pd(av, 0x55), ci);
        _mm512_storeu_pd(out + 2 * k, _mm512_fmaddsub_pd(av, cr, t));
    }
#endif
#if defined(__AVX2__)
    for (; k + 2 <= cnt; k += 2)
    {
        const __m256d av = _mm256_loadu_pd(a + 2 * k), cv = _mm256_loadu_pd(c + 2 * k);
        const __m256d cr = _mm256_movedup_pd(cv), ci = _mm256_permute_pd(cv, 0xF);
        //! t = [ai ci, ar ci], and the result is [ar cr - ai ci, ai cr + ar ci].
        const __m256d t = _mm256_mul_pd(_mm256_permute_pd(av, 0x5), ci);
        _mm256_storeu_pd(out + 2 * k, _mm256_fmaddsub_pd(av, cr, t));
    }
#endif
    for (; k < cnt; k++)
    {
        const double ar = a[2 * k], ai = a[2 * k + 1], cr = c[2 * k], ci = c[2 * k + 1];
        out[2 * k] = ar * cr - ai * ci;
        out[2 * k + 1] = ar * ci + ai * cr;
    }
}

//! a[i] *= b[i] over cnt packed complex values; an odd count ends with a scalar step.
static inline void _zrb_cmul(double *a, const double *b, int cnt)
{
    const int ev = cnt & ~1;
    _ilprime_cmul_vec(a, b, (size_t)ev);
    if (ev < cnt)
    {
        const double ar = a[2 * ev], ai = a[2 * ev + 1], br = b[2 * ev], bi = b[2 * ev + 1];
        a[2 * ev] = ar * br - ai * bi;
        a[2 * ev + 1] = ar * bi + ai * br;
    }
}

//! x[n] = Re(conj(c[n]) a[n]) = cr ar + ci ai for n < N: a real store.
static inline void _zrb_real_out(const double *a, const double *c, double *x, int N)
{
    int n = 0;
#if defined(__AVX512F__)
    /* Eight samples in a step: one permute of two sources gathers the real lanes of the
     * products, another the imaginary lanes, and the two are added. It is the horizontal add
     * of the 256-bit step, with the columns in order. */
    {
        const __m512i ev = _mm512_setr_epi64(0, 2, 4, 6, 8, 10, 12, 14), od = _mm512_setr_epi64(1, 3, 5, 7, 9, 11, 13, 15);
        for (; n + 8 <= N; n += 8)
        {
            const __m512d p0 = _mm512_mul_pd(_mm512_loadu_pd(a + 2 * n), _mm512_loadu_pd(c + 2 * n));
            const __m512d p1 = _mm512_mul_pd(_mm512_loadu_pd(a + 2 * n + 8), _mm512_loadu_pd(c + 2 * n + 8));
            _mm512_storeu_pd(x + n, _mm512_add_pd(_mm512_permutex2var_pd(p0, ev, p1), _mm512_permutex2var_pd(p0, od, p1)));
        }
    }
#endif
#if defined(__AVX2__)
    for (; n + 4 <= N; n += 4)
    {
        const __m256d p0 = _mm256_mul_pd(_mm256_loadu_pd(a + 2 * n), _mm256_loadu_pd(c + 2 * n));
        const __m256d p1 = _mm256_mul_pd(_mm256_loadu_pd(a + 2 * n + 4), _mm256_loadu_pd(c + 2 * n + 4));
        const __m256d s = _mm256_hadd_pd(p0, p1); //! [x0 x2 x1 x3]
        _mm256_storeu_pd(x + n, _mm256_permute4x64_pd(s, 0xD8));
    }
#endif
    for (; n < N; n++) x[n] = a[2 * n] * c[2 * n] + a[2 * n + 1] * c[2 * n + 1];
}

//! The transforms.

//! R2C: N reals in, and the bins 0 .. h out (2 (h + 1) doubles). x == X is allowed.
static inline void vfft_zrb_execute_fwd(const vfft_zrb_plan_t *p, const double *x, double *X)
{
    const int N = p->N, M = p->M;
    _zrb_chirp_in(x, p->c, p->za, N);
    memset(p->za + 2 * N, 0, (size_t)2 * (M - N) * sizeof(double));
    _ilprime_inner_fwd(&p->inner, p->za, p->zb);
    _zrb_cmul(p->zb, p->kf, M);
    _ilprime_inner_bwd(&p->inner, p->zb, p->za);
    _zrb_cmul_out(p->za, p->c, X, p->h + 1);
}

//! C2R: the bins 0 .. h in, with bin 0 taken as real, and N reals out. X == x is allowed.
static inline void vfft_zrb_execute_bwd(const vfft_zrb_plan_t *p, const double *X, double *x)
{
    const int N = p->N, M = p->M, h = p->h;
    double *za = p->za;
    int k;
    za[0] = X[0]; za[1] = 0.0;
    //! g[k] conj(c[k]), with g[k] = 2 X[k].
    for (k = 1; k <= h; k++)
    {
        const double gr = 2.0 * X[2 * k], gi = 2.0 * X[2 * k + 1], cr = p->c[2 * k], ci = p->c[2 * k + 1];
        za[2 * k] = gr * cr + gi * ci;
        za[2 * k + 1] = gi * cr - gr * ci;
    }
    memset(za + 2 * (h + 1), 0, (size_t)2 * (M - h - 1) * sizeof(double));
    _ilprime_inner_fwd(&p->inner, za, p->zb);
    _zrb_cmul(p->zb, p->kb, M);
    _ilprime_inner_bwd(&p->inner, p->zb, za);
    _zrb_real_out(za, p->c, x, N);
}

/*! R2C over K lanes of a lane-major batch (element e of lane t at x[e K + t], bin f of lane t
 *  at X[2 (f K + t)]): the transform of one row for each lane, with its two edge passes at
 *  the stride of the lanes. The edges are N scalar reads and writes, against the M log M of
 *  the convolution. It is the second candidate of the race of the batch, beside the form on
 *  the column pass (il/real/zrb_lanes.h). Out of place. */
static inline void vfft_zrb_execute_fwd_lanes(const vfft_zrb_plan_t *p, const double *x, double *X, int K)
{
    const int N = p->N, M = p->M, h = p->h;
    const size_t ks = (size_t)K;
    double *za = p->za;
    for (int t = 0; t < K; t++)
    {
        const double *xt = x + t;
        int n, k;
        for (n = 0; n < N; n++)
        {
            const double v = xt[(size_t)n * ks];
            za[2 * n] = v * p->c[2 * n]; za[2 * n + 1] = v * p->c[2 * n + 1];
        }
        memset(za + 2 * N, 0, (size_t)2 * (M - N) * sizeof(double));
        _ilprime_inner_fwd(&p->inner, za, p->zb);
        _zrb_cmul(p->zb, p->kf, M);
        _ilprime_inner_bwd(&p->inner, p->zb, za);
        for (k = 0; k <= h; k++)
        {
            const double ar = za[2 * k], ai = za[2 * k + 1], cr = p->c[2 * k], ci = p->c[2 * k + 1];
            double *o = X + 2 * ((size_t)k * ks + (size_t)t);
            o[0] = ar * cr - ai * ci;
            o[1] = ar * ci + ai * cr;
        }
    }
}
//! C2R over K lanes, in the same way.
static inline void vfft_zrb_execute_bwd_lanes(const vfft_zrb_plan_t *p, const double *X, double *x, int K)
{
    const int N = p->N, M = p->M, h = p->h;
    const size_t ks = (size_t)K;
    double *za = p->za;
    for (int t = 0; t < K; t++)
    {
        int n, k;
        za[0] = X[2 * t]; za[1] = 0.0;
        for (k = 1; k <= h; k++)
        {
            const double *i = X + 2 * ((size_t)k * ks + (size_t)t);
            const double gr = 2.0 * i[0], gi = 2.0 * i[1], cr = p->c[2 * k], ci = p->c[2 * k + 1];
            za[2 * k] = gr * cr + gi * ci;
            za[2 * k + 1] = gi * cr - gr * ci;
        }
        memset(za + 2 * (h + 1), 0, (size_t)2 * (M - h - 1) * sizeof(double));
        _ilprime_inner_fwd(&p->inner, za, p->zb);
        _zrb_cmul(p->zb, p->kb, M);
        _ilprime_inner_bwd(&p->inner, p->zb, za);
        for (n = 0; n < N; n++)
            x[(size_t)n * ks + (size_t)t] = za[2 * n] * p->c[2 * n] + za[2 * n + 1] * p->c[2 * n + 1];
    }
}

//! R2C of K rows, each at its pitch, in doubles.
static inline void vfft_zrb_execute_fwd_rows(const vfft_zrb_plan_t *p, const double *x, size_t xp,
                                             double *X, size_t Xp, size_t K)
{
    for (size_t r = 0; r < K; r++) vfft_zrb_execute_fwd(p, x + r * xp, X + r * Xp);
}
//! C2R of K rows, each at its pitch.
static inline void vfft_zrb_execute_bwd_rows(const vfft_zrb_plan_t *p, const double *X, size_t Xp,
                                             double *x, size_t xp, size_t K)
{
    for (size_t r = 0; r < K; r++) vfft_zrb_execute_bwd(p, X + r * Xp, x + r * xp);
}

#endif // VFFT_ZRB_H
