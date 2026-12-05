/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/*!
 * @file zrb_lanes.h
 * @brief The real Bluestein over K lanes: a lane-major batch of real transforms of an odd N
 *        that has no chain.
 *
 * In a lane-major batch, element e of lane t is at x[e K + t], and bin f of lane t at
 * z[2 (f K + t)]. The engine is the convolution of the real Bluestein of one transform
 * (il/real/zrb.h), at M >= (3N - 1)/2, with every edge pass a row operation over the lanes,
 * and with the convolution run by the interleaved column pass of length M over the K lanes
 * (il/rank2/il2d_cols.h: its chain of column kernels, its tables and its walk).
 *
 * R2C: row n of the plane of M x K is row n of x times c[n] (a real row: two products for a
 * lane), and the rows N .. M - 1 are zero; the column chain forward; row r times the value r
 * of the kernel; the chain backward (the Hermitian transpose, with natural order at its
 * output); and the rows 0 .. h, times c[r], go into the half spectrum. The kernel is held in
 * the scrambled order of the chain: it is transformed once at create, through the same
 * column pass, on one lane. C2R: the rows 0 .. h are (X[0] as real, 2 X[k]) times
 * conj(c[k]); the two passes; and the rows 0 .. N - 1, as Re(conj(c[n]) y[n]), go into the K
 * real lanes. Both placements are one sequence: every read of the caller's plane comes
 * before the first write. Without normalization.
 *
 * The plan is given M, the column chain of M (with the forms of its kernels) and the lane
 * tile wc (the lanes of one pass through the chain). The race of the batch tries them at
 * create, and records eng=zrbl on the real row at q = K (il/real/real_create_il.h,
 * il/wisdom/wisdom2_real_il.h).
 *
 * It needs il/rank2/il2d_cols.h before it: the column pass and its builders are statics of
 * that file. vfft.c includes it right after.
 */
#ifndef VFFT_ZRB_LANES_H
#define VFFT_ZRB_LANES_H

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <immintrin.h>

#include "zrb.h" // vfft_zrb_min_m, and the exact values of the chirp

//! The plan of the real Bluestein over K lanes.
typedef struct vfft_zrbl_s
{
    int N, h;              //!< h = (N-1)/2
    int M, K;              //!< the length of the convolution, and the lanes
    int nst, Rs[8], Ls[8]; //!< the column chain of M
    vfft_il2p_fn ff[8], fb[8];
    double *tf[8], *tb[8];
    double *c;             //!< the chirp: 2N doubles
    double *kf, *kb;       //!< the kernels, in the order of the chain, times 1/M: 2M each
    double *scr;           //!< the plane of M x K
    int wc;                //!< the lanes of one column pass; 0: all K
    char forms[64];        //!< the forms of the kernels, as applied ("": the defaults)
} vfft_zrbl_plan_t;

//! Frees the plan.
static inline void vfft_zrbl_destroy(vfft_zrbl_plan_t *p)
{
    int s;
    if (!p) return;
    for (s = 0; s < p->nst; s++) { vfft_aligned_free(p->tf[s]); vfft_aligned_free(p->tb[s]); }
    vfft_aligned_free(p->c);
    vfft_aligned_free(p->kf); vfft_aligned_free(p->kb);
    vfft_aligned_free(p->scr);
    free(p);
}

//! Writes the plan as text: "M/R.R.R[/f<forms>]/wW".
static inline void vfft_zrbl_str(const vfft_zrbl_plan_t *p, char *b, size_t sz)
{
    int s, off = snprintf(b, sz, "%d/", p->M);
    for (s = 0; s < p->nst && off < (int)sz - 4; s++)
        off += snprintf(b + off, sz - (size_t)off, "%s%d", s ? "." : "", p->Rs[s]);
    if (p->forms[0] && off < (int)sz - 4) off += snprintf(b + off, sz - (size_t)off, "/f%s", p->forms);
    if (off < (int)sz - 4) snprintf(b + off, sz - (size_t)off, "/w%d", p->wc);
}

/*! Creates the plan for (N, K, M, chain). Returns NULL when M is below the bound, when the
 *  chain does not multiply to M, when a stage has no pair of kernels, or when there is
 *  no memory for the plan. */
static inline vfft_zrbl_plan_t *vfft_zrbl_create(int N, int K, int M, const int *Rs, int nst,
                                                 const char *forms, int wc)
{
    vfft_zrbl_plan_t *p;
    double *za, *zb;
    int n, j, s;
    if (N < 3 || !(N & 1) || K < 1 || M < vfft_zrb_min_m(N) || nst < 1 || nst > 8) return NULL;
    if (_il2d_chain_prod(Rs, nst) != (long)M) return NULL;
    p = (vfft_zrbl_plan_t *)calloc(1, sizeof *p);
    if (!p) return NULL;
    p->N = N; p->h = (N - 1) / 2; p->M = M; p->K = K; p->nst = nst; p->wc = wc > 0 && wc < K ? wc : 0;
    memcpy(p->Rs, Rs, sizeof(int) * (size_t)nst);
    if (forms) snprintf(p->forms, sizeof p->forms, "%s", forms);
    if (!_il2d_resolve(p->Rs, nst, p->ff, p->fb) || !_il2d_apply_forms(p->Rs, nst, p->forms, p->ff, p->fb))
    { free(p); return NULL; }
    if (_il2d_build_tables(M, nst, p->Rs, p->Ls, p->tf, p->tb)) { p->nst = 0; vfft_zrbl_destroy(p); return NULL; }
    p->c = _ilprime_alloc((size_t)2 * N);
    p->kf = _ilprime_alloc((size_t)2 * M);
    p->kb = _ilprime_alloc((size_t)2 * M);
    p->scr = _ilprime_alloc((size_t)2 * M * (size_t)K);
    za = (double *)vfft_aligned_calloc((size_t)2 * M, sizeof(double));
    zb = (double *)vfft_aligned_alloc((size_t)2 * M * sizeof(double));
    if (!p->c || !p->kf || !p->kb || !p->scr || !za || !zb) { vfft_aligned_free(za); vfft_aligned_free(zb); vfft_zrbl_destroy(p); return NULL; }
    for (n = 0; n < N; n++)
    {
        const long long m2 = ((long long)n * n) % (2LL * N);
        double co, si;
        vfft_cs2pi_exact(m2, 2LL * N, &co, &si);
        p->c[2 * n] = co; p->c[2 * n + 1] = -si;
    }
    //! The forward kernel: conj(c[j]) for j in [-(N-1), h]; one lane through the chain.
    for (j = 0; j <= p->h; j++) { za[2 * j] = p->c[2 * j]; za[2 * j + 1] = -p->c[2 * j + 1]; }
    for (j = 1; j < N; j++) { za[2 * (M - j)] = p->c[2 * j]; za[2 * (M - j) + 1] = -p->c[2 * j + 1]; }
    _il2d_col_pass(za, zb, M, 1, 1, nst, p->Rs, p->Ls, p->ff, p->tf, 0);
    for (j = 0; j < 2 * M; j++) p->kf[j] = zb[j] / (double)M;
    //! The backward kernel: c[j] for j in [-h, N-1].
    memset(za, 0, (size_t)2 * M * sizeof(double));
    for (j = 0; j < N; j++) { za[2 * j] = p->c[2 * j]; za[2 * j + 1] = p->c[2 * j + 1]; }
    for (j = 1; j <= p->h; j++) { za[2 * (M - j)] = p->c[2 * j]; za[2 * (M - j) + 1] = p->c[2 * j + 1]; }
    _il2d_col_pass(za, zb, M, 1, 1, nst, p->Rs, p->Ls, p->ff, p->tf, 0);
    for (j = 0; j < 2 * M; j++) p->kb[j] = zb[j] / (double)M;
    vfft_aligned_free(za); vfft_aligned_free(zb);
    (void)s;
    return p;
}

//! The edge passes, each over the K lanes of one row.

//! dst[t] = x[t] (cr + i ci): a real row times one complex value.
static inline void _zrbl_row_rmul(double *dst, const double *x, double cr, double ci, int K)
{
    int t = 0;
#if defined(__AVX512F__)
    //! Eight lanes in a step: each half of the real vector goes to the two slots of its lanes.
    {
        const __m512d cz = _mm512_setr_pd(cr, ci, cr, ci, cr, ci, cr, ci);
        const __m512i lo = _mm512_setr_epi64(0, 0, 1, 1, 2, 2, 3, 3), hi = _mm512_setr_epi64(4, 4, 5, 5, 6, 6, 7, 7);
        for (; t + 8 <= K; t += 8)
        {
            const __m512d xv = _mm512_loadu_pd(x + t);
            _mm512_storeu_pd(dst + 2 * t, _mm512_mul_pd(_mm512_permutexvar_pd(lo, xv), cz));
            _mm512_storeu_pd(dst + 2 * t + 8, _mm512_mul_pd(_mm512_permutexvar_pd(hi, xv), cz));
        }
    }
#endif
#if defined(__AVX2__)
    const __m256d cv = _mm256_setr_pd(cr, ci, cr, ci);
    for (; t + 4 <= K; t += 4)
    {
        const __m256d xv = _mm256_loadu_pd(x + t);
        _mm256_storeu_pd(dst + 2 * t, _mm256_mul_pd(_mm256_permute4x64_pd(xv, 0x50), cv));
        _mm256_storeu_pd(dst + 2 * t + 4, _mm256_mul_pd(_mm256_permute4x64_pd(xv, 0xFA), cv));
    }
#endif
    for (; t < K; t++) { dst[2 * t] = x[t] * cr; dst[2 * t + 1] = x[t] * ci; }
}

//! x[t] = Re(conj(c) y[t]) = cr yr + ci yi: a complex row into a real row.
static inline void _zrbl_row_reout(double *x, const double *y, double cr, double ci, int K)
{
    int t = 0;
#if defined(__AVX512F__)
    //! Eight lanes in a step: one permute gathers each half of the products, and they are added.
    {
        const __m512d cz = _mm512_setr_pd(cr, ci, cr, ci, cr, ci, cr, ci);
        const __m512i ev = _mm512_setr_epi64(0, 2, 4, 6, 8, 10, 12, 14), od = _mm512_setr_epi64(1, 3, 5, 7, 9, 11, 13, 15);
        for (; t + 8 <= K; t += 8)
        {
            const __m512d p0 = _mm512_mul_pd(_mm512_loadu_pd(y + 2 * t), cz);
            const __m512d p1 = _mm512_mul_pd(_mm512_loadu_pd(y + 2 * t + 8), cz);
            _mm512_storeu_pd(x + t, _mm512_add_pd(_mm512_permutex2var_pd(p0, ev, p1), _mm512_permutex2var_pd(p0, od, p1)));
        }
    }
#endif
#if defined(__AVX2__)
    const __m256d cv = _mm256_setr_pd(cr, ci, cr, ci);
    for (; t + 4 <= K; t += 4)
    {
        const __m256d p0 = _mm256_mul_pd(_mm256_loadu_pd(y + 2 * t), cv);
        const __m256d p1 = _mm256_mul_pd(_mm256_loadu_pd(y + 2 * t + 4), cv);
        _mm256_storeu_pd(x + t, _mm256_permute4x64_pd(_mm256_hadd_pd(p0, p1), 0xD8));
    }
#endif
    for (; t < K; t++) x[t] = y[2 * t] * cr + y[2 * t + 1] * ci;
}

//! The transforms.

//! R2C: N x K reals in, lane-major, and (h + 1) x K bins out. x == X is allowed.
static inline void vfft_zrbl_execute_fwd(const vfft_zrbl_plan_t *p, const double *x, double *X)
{
    const int N = p->N, M = p->M, K = p->K;
    const size_t rk = (size_t)K;
    double *scr = p->scr;
    int r;
    for (r = 0; r < N; r++)
        _zrbl_row_rmul(scr + 2 * (size_t)r * rk, x + (size_t)r * rk, p->c[2 * r], p->c[2 * r + 1], K);
    memset(scr + 2 * (size_t)N * rk, 0, 2 * (size_t)(M - N) * rk * sizeof(double));
    _il2d_col_pass(scr, scr, M, rk, (size_t)p->wc, p->nst, p->Rs, p->Ls, p->ff, p->tf, 0);
    for (r = 0; r < M; r++)
        _il2d_row_cmul(scr + 2 * (size_t)r * rk, scr + 2 * (size_t)r * rk, p->kf[2 * r], p->kf[2 * r + 1], rk);
    _il2d_col_pass(scr, scr, M, rk, (size_t)p->wc, p->nst, p->Rs, p->Ls, p->fb, p->tb, 1);
    for (r = 0; r <= p->h; r++)
        _il2d_row_cmul(X + 2 * (size_t)r * rk, scr + 2 * (size_t)r * rk, p->c[2 * r], p->c[2 * r + 1], rk);
}

//! C2R: (h + 1) x K bins in, with bin 0 taken as real, and N x K reals out. X == x is allowed.
static inline void vfft_zrbl_execute_bwd(const vfft_zrbl_plan_t *p, const double *X, double *x)
{
    const int N = p->N, M = p->M, K = p->K, h = p->h;
    const size_t rk = (size_t)K;
    double *scr = p->scr;
    int r, t;
    for (t = 0; t < K; t++) { scr[2 * t] = X[2 * t]; scr[2 * t + 1] = 0.0; }
    for (r = 1; r <= h; r++) //! 2 X[r] conj(c[r])
        _il2d_row_cmul(scr + 2 * (size_t)r * rk, X + 2 * (size_t)r * rk, 2.0 * p->c[2 * r], -2.0 * p->c[2 * r + 1], rk);
    memset(scr + 2 * (size_t)(h + 1) * rk, 0, 2 * (size_t)(M - h - 1) * rk * sizeof(double));
    _il2d_col_pass(scr, scr, M, rk, (size_t)p->wc, p->nst, p->Rs, p->Ls, p->ff, p->tf, 0);
    for (r = 0; r < M; r++)
        _il2d_row_cmul(scr + 2 * (size_t)r * rk, scr + 2 * (size_t)r * rk, p->kb[2 * r], p->kb[2 * r + 1], rk);
    _il2d_col_pass(scr, scr, M, rk, (size_t)p->wc, p->nst, p->Rs, p->Ls, p->fb, p->tb, 1);
    for (r = 0; r < N; r++)
        _zrbl_row_reout(x + (size_t)r * rk, scr + 2 * (size_t)r * rk, p->c[2 * r], p->c[2 * r + 1], K);
}

#endif // VFFT_ZRB_LANES_H
