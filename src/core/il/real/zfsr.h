/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/*!
 * @file zfsr.h
 * @brief The real four-step: the 1D real transform above the lengths of the real ZTURN-T, on
 *        the complex four-step, with the fold inside the pass that orders the output.
 *
 * x[N] is read as z[M], M = N/2, and the complex four-step (il/rank1/k1_fourstep.h) runs on
 * it as it runs for a 1D complex request: the signal as N1 rows of N2 (M = N1 x N2), the
 * column chain across the rows, the twiddle between the passes, and the 1D plan on every
 * row. Its scrambled order leaves frequency k1(p) + N1 k2 at position k2 of row p. The fold
 * of a real transform pairs bin f with bin M - f, and there the pair is a pair of rows, at
 * mirrored positions:
 * @verbatim
 *   (k1, k2)  <->  (N1 - k1, N2 - 1 - k2)     k1 > 0
 *   (0,  k2)  <->  (0,       N2 - k2)         the row that is paired with itself
 * @endverbatim
 * So the fold is done inside the pass that puts the output of the four-step in order. R2C
 * ends in one sweep that reads a block of 16 x 16 and its mirror block, folds, and writes
 * X[f] and X[M - f] as whole aligned runs, in natural order. C2R starts with the mirror of
 * that sweep (runs of X in, the backward fold, both blocks into the plane), and the last
 * backward column stage of the four-step writes the real output of the caller. There is no
 * fold pass, no transpose to natural order and no copy back: zr2c at these lengths pays for
 * all three, around the same child.
 *
 * Two rules of the sweep. Without them it costs several times the order pass of the complex
 * four-step.
 * @verbatim
 *   whole aligned lines  every output run leaves as whole aligned lines, streamed. X[f]
 *                        for k1 = k1b .. k1b + 15 is an aligned run. Its mirrors are the 15
 *                        upper entries of the aligned run [M - f0 - 16, M - f0 - 1], whose
 *                        first entry is the mirror of k1b + 16. So each block folds a
 *                        seventeenth lane for that one entry (1/16 of the fold is done
 *                        twice), and no store is split, or has to read its line first
 *   factored twiddles    the twiddle of a pair is w^f = w^k1 w^(N1 k2), from two small
 *                        tables (N1 + 1 and N2/2 + 1 entries, each rounded once). Tables
 *                        of the whole pairs are as large as the data: two more streams
 *                        through memory
 * @endverbatim
 * The plane is the plan's own (M complex values), so both placements are the same sequence:
 * the caller's buffer is read whole before it is written.
 *
 * The plan is given the split (N1, N2) and the child of the four-step. The create of a 1D
 * real transform tries the splits of M: the child of each split (the 2D plan of N1 x N2,
 * which holds its row plan of N2 as rp_ tokens) races into a private store of the plan
 * (_k1fs_store_new in il/rank1/k1_fourstep.h). The best split is raced against the other
 * engines, and recorded as eng=zfsr split=N1xN2, with the rows of the child under fs_
 * (il/real/zrp_build.h, il/wisdom/wisdom2_real_il.h). A later create fills the private store
 * from that row. The 2D rows and the complex rows of the store are never read or written.
 */
#ifndef VFFT_ZFSR_H
#define VFFT_ZFSR_H

#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <immintrin.h>

#include "k1_fourstep.h" // the complex four-step: its plan, its create, its scrambled execute
#include "tw_exact.h"    // cos and sin of 2 pi e / n, each rounded once

#define VFFT_ZFSR_TB 16 //!< the block of the sweep: 16 x 16 complex values, and its mirror

//! Counts the sweeps that ran threaded; defined in vfft.c.
extern long _vfft_zfsr_mt_count;

//! The plan of the real four-step. It frees everything that it points to.
typedef struct vfft_zfsr_s
{
    int N, M, N1, N2;
    vfft_k1fs_plan_t *fs;    //!< the complex four-step of M, in scrambled order, out of place
    struct vfft_wisdom_s *S; //!< the private store of the child: the rows that it reads
    double *plane;           //!< M complex values: the plane of the four-step, 64-byte aligned
    double *V;               //!< (cos, sin)(2 pi k1 / N), k1 = 0 .. N1
    double *U;               //!< (cos, sin)(2 pi N1 k2 / N), k2 = 0 .. N2/2
} vfft_zfsr_plan_t;

//! Frees the plan, with its child and the private store.
static void vfft_zfsr_destroy(vfft_zfsr_plan_t *p)
{
    if (!p) return;
    vfft_k1fs_destroy(p->fs);
    _vfft_wisdom_free((vfft_wisdom *)p->S);
    vfft_aligned_free(p->plane);
    vfft_aligned_free(p->V);
    vfft_aligned_free(p->U);
    free(p);
}

/*! Tells whether N has a real four-step at all: N/2 is a power of two among the lengths of the
 *  complex four-step. The sweep of the fold walks blocks of 16 x 16 and their mirrors, so
 *  the splits of the complex four-step that are not powers of two are not used here. */
static inline int vfft_zfsr_band(int N)
{
    return N >= 4 && (N & 1) == 0 && ((N / 2) & (N / 2 - 1)) == 0 && vfft_k1fs_band(N / 2);
}

/*! Creates the plan. S is the private store of the child: empty (the child races into it), or
 *  filled (the child reads its rows from it). The plan takes it over from here, and frees it
 *  on a failure too. Returns NULL when the split cannot be used, or when memory runs out. */
static vfft_zfsr_plan_t *vfft_zfsr_create(int N, int N1, int N2, struct vfft_wisdom_s *S,
                                          const vfft_cfg_t *cfg, int nthreads)
{
    vfft_zfsr_plan_t *p;
    vfft_cfg_t cc;
    const int M = N / 2;
    int k;
    if (!vfft_zfsr_band(N) || (long)N1 * (long)N2 != (long)M ||
        N1 % VFFT_ZFSR_TB || N2 % (2 * VFFT_ZFSR_TB))
    {
        _vfft_wisdom_free((vfft_wisdom *)S);
        return NULL;
    }
    p = (vfft_zfsr_plan_t *)vfft_plain_calloc(1, sizeof *p);
    if (!p)
    {
        _vfft_wisdom_free((vfft_wisdom *)S);
        return NULL;
    }
    p->N = N; p->M = M; p->N1 = N1; p->N2 = N2;
    p->S = S;
    cc = *cfg; //! the request of the child: its own store, nothing saved, no new race
    cc.wisdom = (vfft_wisdom *)S;
    cc.wisdom_write = 0;
    cc.recalibrate = 0;
    p->fs = S ? vfft_k1fs_create(M, N1, N2, /*scr=*/1, S, &cc, /*inplace=*/0, nthreads, 0, NULL, 0) : NULL;
    p->plane = (double *)vfft_aligned_alloc((2 * (size_t)M + 8) * sizeof(double));
    p->V = (double *)vfft_aligned_alloc(2 * ((size_t)N1 + 2) * sizeof(double));
    p->U = (double *)vfft_aligned_alloc(2 * ((size_t)N2 / 2 + 2) * sizeof(double));
    if (!p->fs || !p->plane || !p->V || !p->U) { vfft_zfsr_destroy(p); return NULL; }
    for (k = 0; k <= N1; k++)
        vfft_cs2pi_exact((long long)k, (long long)N, &p->V[2 * k], &p->V[2 * k + 1]);
    for (k = 0; k <= N2 / 2; k++)
        vfft_cs2pi_exact((long long)k, 2LL * (long long)N2, &p->U[2 * k], &p->U[2 * k + 1]);
    p->U[2 * (N2 / 2 + 1)] = p->U[2 * (N2 / 2 + 1) + 1] = 0.0;
    return p;
}

#if defined(__AVX512F__)
#include "zfsr_avx512.h" // the gather, the scatter and the two sweeps at 512 bits
#else
/*! Gathers a block and its mirror block. A block is k1 = k1b .. k1b + 15 (the rows p_of_k1)
 *  and k2 = k2b .. k2b + 15; its mirror block is the rows of N1 - k1, at the positions
 *  N2 - 1 - k2. Both go into a local buffer with k2 as the outer index: [i][j] is the bin
 *  k1b + j + N1 (k2b + i), and its partner is at the same [i][j]. Two complex values are
 *  transposed by one permute of 128-bit lanes. The lane k1 = 0 of the mirror block reads its
 *  own row, which is a valid address; _zfsr_fix_fwd then corrects the row that is paired
 *  with itself, after the sweep. */
static inline void _zfsr_gather(const vfft_zfsr_plan_t *p, const double *plane, int k1b, int k2b,
                                double *bufA, double *bufB)
{
    const int N1 = p->N1, N2 = p->N2, cmax = N2 - 1 - k2b;
    const int *P = p->fs->p_of_k1;
    int i, j;
    for (j = 0; j < VFFT_ZFSR_TB; j += 2)
    {
        const double *r0 = plane + 2 * ((size_t)P[k1b + j] * (size_t)N2 + (size_t)k2b);
        const double *r1 = plane + 2 * ((size_t)P[k1b + j + 1] * (size_t)N2 + (size_t)k2b);
        const double *q0 = plane + 2 * ((size_t)P[(N1 - k1b - j) % N1] * (size_t)N2);
        const double *q1 = plane + 2 * ((size_t)P[N1 - k1b - j - 1] * (size_t)N2);
        for (i = 0; i < VFFT_ZFSR_TB; i += 2)
        {
            const __m256d a = _mm256_loadu_pd(r0 + 2 * i), c = _mm256_loadu_pd(r1 + 2 * i);
            const __m256d d = _mm256_loadu_pd(q0 + 2 * (cmax - i - 1)), e = _mm256_loadu_pd(q1 + 2 * (cmax - i - 1));
            _mm256_store_pd(bufA + 2 * (i * VFFT_ZFSR_TB + j), _mm256_permute2f128_pd(a, c, 0x20));
            _mm256_store_pd(bufA + 2 * ((i + 1) * VFFT_ZFSR_TB + j), _mm256_permute2f128_pd(a, c, 0x31));
            _mm256_store_pd(bufB + 2 * (i * VFFT_ZFSR_TB + j), _mm256_permute2f128_pd(d, e, 0x31));
            _mm256_store_pd(bufB + 2 * ((i + 1) * VFFT_ZFSR_TB + j), _mm256_permute2f128_pd(d, e, 0x20));
        }
    }
}
/*! Scatters both blocks into the plane: whole 32-byte vectors at aligned addresses, streamed.
 *  The plane is aligned to 64 bytes, and both N2 and the edges of the blocks are multiples
 *  of 16 complex values. */
static inline void _zfsr_scatter(const vfft_zfsr_plan_t *p, double *plane, int k1b, int k2b,
                                 const double *bufA, const double *bufB)
{
    const int N1 = p->N1, N2 = p->N2, cmax = N2 - 1 - k2b;
    const int *P = p->fs->p_of_k1;
    int i, j;
    for (j = 0; j < VFFT_ZFSR_TB; j += 2)
    {
        double *r0 = plane + 2 * ((size_t)P[k1b + j] * (size_t)N2 + (size_t)k2b);
        double *r1 = plane + 2 * ((size_t)P[k1b + j + 1] * (size_t)N2 + (size_t)k2b);
        double *q0 = plane + 2 * ((size_t)P[(N1 - k1b - j) % N1] * (size_t)N2);
        double *q1 = plane + 2 * ((size_t)P[N1 - k1b - j - 1] * (size_t)N2);
        for (i = 0; i < VFFT_ZFSR_TB; i += 2)
        {
            const __m256d u = _mm256_load_pd(bufA + 2 * (i * VFFT_ZFSR_TB + j));
            const __m256d v = _mm256_load_pd(bufA + 2 * ((i + 1) * VFFT_ZFSR_TB + j));
            const __m256d s = _mm256_load_pd(bufB + 2 * (i * VFFT_ZFSR_TB + j));
            const __m256d t = _mm256_load_pd(bufB + 2 * ((i + 1) * VFFT_ZFSR_TB + j));
            _mm256_stream_pd(r0 + 2 * i, _mm256_permute2f128_pd(u, v, 0x20));
            _mm256_stream_pd(r1 + 2 * i, _mm256_permute2f128_pd(u, v, 0x31));
            _mm256_stream_pd(q0 + 2 * (cmax - i - 1), _mm256_permute2f128_pd(t, s, 0x20));
            _mm256_stream_pd(q1 + 2 * (cmax - i - 1), _mm256_permute2f128_pd(t, s, 0x31));
        }
    }
}

/*! Loads the twiddles of the lanes of a block, w^(k1b + j): two lanes in a vector, each value
 *  doubled over its complex value, as (c_j, c_j, c_j+1, c_j+1). */
static inline void _zfsr_lane_tw(const vfft_zfsr_plan_t *p, int k1b, __m256d *vc, __m256d *vs)
{
    int j;
    for (j = 0; j < VFFT_ZFSR_TB; j += 2)
    {
        const __m256d v = _mm256_loadu_pd(p->V + 2 * (k1b + j)); //! (c_j, s_j, c_j+1, s_j+1)
        vc[j / 2] = _mm256_movedup_pd(v);
        vs[j / 2] = _mm256_permute_pd(v, 0xF);
    }
}

/*!
 * @brief The last sweep of R2C, over the rows k1 in [k1lo, k1hi): from the plane of the
 *        four-step to X, the half spectrum of M + 1 bins, in natural order.
 *
 * For a pair (f, m = M - f), with A = Z[f] and B = Z[m] (the fold of il/real/zr2c.h), and
 * with (c, s) = (cos, sin)(2 pi f / N):
 * @verbatim
 *   t = A - conj(B);   x = t (1/2 - s/2, -c/2);   X[f] = conj(B) + x;   X[m] = conj(A - x)
 * @endverbatim
 */
static void _zfsr_sweep_fwd_range(const vfft_zfsr_plan_t *p, const double *plane, double *X, int k1lo, int k1hi)
{
    const int N1 = p->N1, N2 = p->N2, M = p->M;
    const int *P = p->fs->p_of_k1;
    const __m256d CONJ = _mm256_setr_pd(0.0, -0.0, 0.0, -0.0);
    const __m256d HALF = _mm256_set1_pd(0.5), NHALF = _mm256_set1_pd(-0.5);
    const int stream = (((uintptr_t)X & 31) == 0);
    __attribute__((aligned(64))) double bufA[VFFT_ZFSR_TB * VFFT_ZFSR_TB * 2];
    __attribute__((aligned(64))) double bufB[VFFT_ZFSR_TB * VFFT_ZFSR_TB * 2];
    /* m16 holds the mirrors of the seventeenth lane, for each i; mb holds one mirror run, and
     * the slot of lane 0, which this run does not use. */
    __attribute__((aligned(64))) double m16[VFFT_ZFSR_TB * 2];
    __attribute__((aligned(64))) double mb[(VFFT_ZFSR_TB + 2) * 2];
    __m256d vc[VFFT_ZFSR_TB / 2], vs[VFFT_ZFSR_TB / 2];
    int k1b, k2b, i, j;
    for (k1b = k1lo; k1b < k1hi; k1b += VFFT_ZFSR_TB)
    {
        const int kx = (k1b + VFFT_ZFSR_TB) % N1;
        const double *a16row = plane + 2 * (size_t)P[kx] * (size_t)N2;
        const double *b16row = plane + 2 * (size_t)P[(N1 - kx) % N1] * (size_t)N2;
        const __m256d c16 = _mm256_set1_pd(p->V[2 * (k1b + VFFT_ZFSR_TB)]), s16 = _mm256_set1_pd(p->V[2 * (k1b + VFFT_ZFSR_TB) + 1]);
        _zfsr_lane_tw(p, k1b, vc, vs);
        for (k2b = 0; k2b < N2 / 2; k2b += VFFT_ZFSR_TB)
        {
            const int cmax = N2 - 1 - k2b;
            _zfsr_gather(p, plane, k1b, k2b, bufA, bufB);
            //! The seventeenth lane, k1 = k1b + 16: its mirrors only, two positions in a vector.
            for (i = 0; i < VFFT_ZFSR_TB; i += 2)
            {
                const __m256d a = _mm256_loadu_pd(a16row + 2 * (k2b + i));
                const __m256d br = _mm256_loadu_pd(b16row + 2 * (cmax - i - 1));
                const __m256d cb = _mm256_xor_pd(_mm256_permute2f128_pd(br, br, 0x01), CONJ);
                const __m256d u = _mm256_loadu_pd(p->U + 2 * (k2b + i));
                const __m256d c2 = _mm256_movedup_pd(u), s2 = _mm256_permute_pd(u, 0xF);
                const __m256d c = _mm256_fnmadd_pd(s16, s2, _mm256_mul_pd(c16, c2));
                const __m256d s = _mm256_fmadd_pd(s16, c2, _mm256_mul_pd(c16, s2));
                const __m256d wr = _mm256_fnmadd_pd(HALF, s, HALF), wi = _mm256_mul_pd(NHALF, c);
                const __m256d t = _mm256_sub_pd(a, cb);
                const __m256d x = _mm256_fmaddsub_pd(wr, t, _mm256_mul_pd(wi, _mm256_permute_pd(t, 0x5)));
                _mm256_store_pd(m16 + 2 * i, _mm256_xor_pd(_mm256_sub_pd(a, x), CONJ));
            }
            for (i = 0; i < VFFT_ZFSR_TB; i++)
            {
                const size_t f0 = (size_t)k1b + (size_t)N1 * (size_t)(k2b + i);
                const double *ra = bufA + 2 * i * VFFT_ZFSR_TB, *rb = bufB + 2 * i * VFFT_ZFSR_TB;
                double *of = X + 2 * f0, *om = X + 2 * ((size_t)M - f0 - VFFT_ZFSR_TB);
                const __m256d c2 = _mm256_set1_pd(p->U[2 * (k2b + i)]), s2 = _mm256_set1_pd(p->U[2 * (k2b + i) + 1]);
                for (j = 0; j < VFFT_ZFSR_TB; j += 2)
                {
                    const __m256d a = _mm256_load_pd(ra + 2 * j);
                    const __m256d cb = _mm256_xor_pd(_mm256_load_pd(rb + 2 * j), CONJ);
                    const __m256d c = _mm256_fnmadd_pd(vs[j / 2], s2, _mm256_mul_pd(vc[j / 2], c2));
                    const __m256d s = _mm256_fmadd_pd(vs[j / 2], c2, _mm256_mul_pd(vc[j / 2], s2));
                    const __m256d wr = _mm256_fnmadd_pd(HALF, s, HALF), wi = _mm256_mul_pd(NHALF, c);
                    const __m256d t = _mm256_sub_pd(a, cb);
                    const __m256d x = _mm256_fmaddsub_pd(wr, t, _mm256_mul_pd(wi, _mm256_permute_pd(t, 0x5)));
                    const __m256d xf = _mm256_add_pd(cb, x);
                    const __m256d xm = _mm256_xor_pd(_mm256_sub_pd(a, x), CONJ);
                    if (stream) _mm256_stream_pd(of + 2 * j, xf);
                    else _mm256_storeu_pd(of + 2 * j, xf);
                    /* The lanes (j, j+1) go to the slots (16-j, 15-j) of the mirror run. Slot 16
                     * belongs to lane 0, and not to this run. */
                    _mm256_storeu_pd(mb + 2 * (VFFT_ZFSR_TB - 1 - j), _mm256_permute2f128_pd(xm, xm, 0x01));
                }
                _mm_store_pd(mb, _mm_load_pd(m16 + 2 * i)); //! slot 0: the mirror of k1b + 16
                if (stream) for (j = 0; j < 2 * VFFT_ZFSR_TB; j += 4) _mm256_stream_pd(om + j, _mm256_load_pd(mb + j));
                else        for (j = 0; j < 2 * VFFT_ZFSR_TB; j += 4) _mm256_storeu_pd(om + j, _mm256_load_pd(mb + j));
            }
        }
    }
    if (stream) _mm_sfence();
}
#endif // the 256-bit gather, scatter and forward sweep
/*! The fold of the row that is paired with itself, k1 = 0, forward: (0, k2) with (0, N2 - k2);
 *  its centre, bin M/2; and the bins 0 and M. */
static void _zfsr_fix_fwd(const vfft_zfsr_plan_t *p, const double *plane, double *X)
{
    const int N1 = p->N1, N2 = p->N2, M = p->M;
    {
        const double *r = plane + 2 * (size_t)p->fs->p_of_k1[0] * (size_t)N2;
        const double z0r = r[0], z0i = r[1];
        int k2;
        for (k2 = 1; k2 < N2 / 2; k2++)
        {
            const size_t f = (size_t)N1 * (size_t)k2, m = (size_t)M - f;
            const double Ar = r[2 * k2], Ai = r[2 * k2 + 1];
            const double Br = r[2 * (N2 - k2)], Bi = r[2 * (N2 - k2) + 1];
            const double S = 0.5 - 0.5 * p->U[2 * k2 + 1], C = 0.5 * p->U[2 * k2];
            const double t1 = Ar - Br, t2 = Ai + Bi;
            const double xr = S * t1 + C * t2, xi = S * t2 - C * t1;
            X[2 * f] = Br + xr; X[2 * f + 1] = xi - Bi;
            X[2 * m] = Ar - xr; X[2 * m + 1] = xi - Ai;
        }
        X[M] = r[2 * (N2 / 2)]; X[M + 1] = -r[2 * (N2 / 2) + 1]; //! bin M/2: conj(Z)
        X[0] = z0r + z0i; X[1] = 0.0;
        X[2 * (size_t)M] = z0r - z0i; X[2 * (size_t)M + 1] = 0.0;
    }
}

#if !defined(__AVX512F__)
/*!
 * @brief The first sweep of C2R, over the rows k1 in [k1lo, k1hi): from X, the half spectrum,
 *        to the plane of the four-step, scaled by 2 as the backward fold of zr2c is.
 *
 * For a pair, with F = X[f] and Mv = X[m]:
 * @verbatim
 *   t = F - conj(Mv);   cy = t (s, -c);   E = F + conj(Mv)
 *   Zhat[f] = E - cy;   Zhat[m] = conj(E + cy)
 * @endverbatim
 */
static void _zfsr_sweep_bwd_range(const vfft_zfsr_plan_t *p, const double *X, double *plane, int k1lo, int k1hi)
{
    const int N1 = p->N1, N2 = p->N2, M = p->M;
    const __m256d CONJ = _mm256_setr_pd(0.0, -0.0, 0.0, -0.0);
    const __m256d NEG = _mm256_set1_pd(-0.0);
    __attribute__((aligned(64))) double bufA[VFFT_ZFSR_TB * VFFT_ZFSR_TB * 2];
    __attribute__((aligned(64))) double bufB[VFFT_ZFSR_TB * VFFT_ZFSR_TB * 2];
    __m256d vc[VFFT_ZFSR_TB / 2], vs[VFFT_ZFSR_TB / 2];
    int k1b, k2b, i, j;
    for (k1b = k1lo; k1b < k1hi; k1b += VFFT_ZFSR_TB)
    {
        _zfsr_lane_tw(p, k1b, vc, vs);
        for (k2b = 0; k2b < N2 / 2; k2b += VFFT_ZFSR_TB)
        {
            for (i = 0; i < VFFT_ZFSR_TB; i++)
            {
                const size_t f0 = (size_t)k1b + (size_t)N1 * (size_t)(k2b + i);
                double *ra = bufA + 2 * i * VFFT_ZFSR_TB, *rb = bufB + 2 * i * VFFT_ZFSR_TB;
                const double *xf = X + 2 * f0, *xm = X + 2 * ((size_t)M - f0);
                const __m256d c2 = _mm256_set1_pd(p->U[2 * (k2b + i)]), s2 = _mm256_set1_pd(p->U[2 * (k2b + i) + 1]);
                for (j = 0; j < VFFT_ZFSR_TB; j += 2)
                {
                    const __m256d F = _mm256_loadu_pd(xf + 2 * j);
                    const __m256d mv = _mm256_loadu_pd(xm - 2 * (j + 1));
                    const __m256d cm = _mm256_xor_pd(_mm256_permute2f128_pd(mv, mv, 0x01), CONJ);
                    const __m256d c = _mm256_fnmadd_pd(vs[j / 2], s2, _mm256_mul_pd(vc[j / 2], c2));
                    const __m256d s = _mm256_fmadd_pd(vs[j / 2], c2, _mm256_mul_pd(vc[j / 2], s2));
                    const __m256d wi = _mm256_xor_pd(c, NEG);
                    const __m256d t = _mm256_sub_pd(F, cm);
                    const __m256d cy = _mm256_fmaddsub_pd(s, t, _mm256_mul_pd(wi, _mm256_permute_pd(t, 0x5)));
                    const __m256d E = _mm256_add_pd(F, cm);
                    _mm256_store_pd(ra + 2 * j, _mm256_sub_pd(E, cy));
                    _mm256_store_pd(rb + 2 * j, _mm256_xor_pd(_mm256_add_pd(E, cy), CONJ));
                }
            }
            _zfsr_scatter(p, plane, k1b, k2b, bufA, bufB);
        }
    }
    _mm_sfence();
}
#endif // the 256-bit backward sweep
//! The fold of the row that is paired with itself, k1 = 0, backward.
static void _zfsr_fix_bwd(const vfft_zfsr_plan_t *p, const double *X, double *plane)
{
    const int N1 = p->N1, N2 = p->N2, M = p->M;
    {
        double *r = plane + 2 * (size_t)p->fs->p_of_k1[0] * (size_t)N2;
        const double X0 = X[0], XN = X[2 * (size_t)M];
        int k2;
        for (k2 = 1; k2 < N2 / 2; k2++)
        {
            const size_t f = (size_t)N1 * (size_t)k2, m = (size_t)M - f;
            const double Fr = X[2 * f], Fi = X[2 * f + 1], Mr = X[2 * m], Mi = X[2 * m + 1];
            const double s = p->U[2 * k2 + 1], c = p->U[2 * k2];
            const double t1 = Fr - Mr, t2 = Fi + Mi;
            const double yr = c * t2 + s * t1, yi = c * t1 - s * t2;
            const double Epr = Fr + Mr, Epi = Fi - Mi;
            r[2 * k2] = Epr - yr; r[2 * k2 + 1] = Epi + yi;
            r[2 * (N2 - k2)] = Epr + yr; r[2 * (N2 - k2) + 1] = yi - Epi;
        }
        r[2 * (N2 / 2)] = 2.0 * X[M]; r[2 * (N2 / 2) + 1] = -2.0 * X[M + 1]; //! bin M/2
        r[0] = X0 + XN; r[1] = X0 - XN;
    }
}

/* The sweep on the threads of the plan: the blocks of k1 are cut evenly over the workers. Each
 * block writes runs of X of its own, or its own halves of the rows of the plane, so the
 * workers do not overlap, and the output equals that of the serial sweep bit for bit. Then
 * comes the row that is paired with itself. The sweep runs on the calling thread only, before
 * or after the four-step, and never from a worker: the thread pool does not nest. */

//! The range of one worker.
typedef struct { const vfft_zfsr_plan_t *p; const double *src; double *dst; int bwd, k1lo, k1hi; } _zfsr_sw_arg_t;
//! Runs the range of one worker.
static void _zfsr_sw_tramp(void *v)
{
    const _zfsr_sw_arg_t *a = (const _zfsr_sw_arg_t *)v;
    if (a->k1lo >= a->k1hi) return;
    if (a->bwd) _zfsr_sweep_bwd_range(a->p, a->src, a->dst, a->k1lo, a->k1hi);
    else _zfsr_sweep_fwd_range(a->p, a->src, a->dst, a->k1lo, a->k1hi);
}
//! Runs the sweep of one direction, serial or on the thread pool, and then the row k1 = 0.
static void _zfsr_order_sweep(const vfft_zfsr_plan_t *p, const double *src, double *dst, int bwd)
{
    const int T = thread_pool_workers_for(p->fs->nthreads);
    if (T <= 1)
    {
        if (bwd) _zfsr_sweep_bwd_range(p, src, dst, 0, p->N1);
        else _zfsr_sweep_fwd_range(p, src, dst, 0, p->N1);
    }
    else
    {
        _zfsr_sw_arg_t a[THREAD_POOL_MAX_DISPATCH];
        const int nb = p->N1 / VFFT_ZFSR_TB;
        int t;
        for (t = 0; t < T; t++)
        {
            a[t].p = p; a[t].src = src; a[t].dst = dst; a[t].bwd = bwd;
            a[t].k1lo = (int)((long)nb * t / T) * VFFT_ZFSR_TB;
            a[t].k1hi = (int)((long)nb * (t + 1) / T) * VFFT_ZFSR_TB;
        }
        thread_pool_run(T, _zfsr_sw_tramp, a, sizeof a[0]);
        _vfft_zfsr_mt_count++;
    }
    if (bwd) _zfsr_fix_bwd(p, src, dst);
    else _zfsr_fix_fwd(p, src, dst);
}

//! R2C: x[N], read as z[M], to X (N + 2 doubles). x == X is allowed: the padded array.
static inline void vfft_zfsr_execute_fwd(const vfft_zfsr_plan_t *p, const double *x, double *X)
{
    vfft_k1fs_execute_fwd(p->fs, x, p->plane);
    _zfsr_order_sweep(p, p->plane, X, 0);
}
//! C2R: X (N + 2 doubles) to x[N], without normalization: N times x. X == x is allowed.
static inline void vfft_zfsr_execute_bwd(const vfft_zfsr_plan_t *p, const double *X, double *x)
{
    _zfsr_order_sweep(p, X, p->plane, 1);
    vfft_k1fs_execute_bwd(p->fs, p->plane, x);
}

#endif // VFFT_ZFSR_H
