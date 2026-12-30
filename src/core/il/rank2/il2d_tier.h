/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/*!
 * @file il2d_tier.h
 * @brief The interleaved 2D plan, complex and real: its row and column passes, their
 *        threaded forms, and the races that choose the plan.
 *
 * A 2D transform is a pass over the columns and a 1D transform of every row. This file holds
 * the functions that run the two passes, in every form that a plan can take, and the races
 * of the create that choose among those forms. The serial walk of the 2D complex plan is in
 * il/il_execute.h; the create that calls the races is in il/rank2/fft2d_create_il.h; the
 * descriptor of a column pass is in il/rank2/il2d_col.h, and its walks are in
 * il/rank2/il2d_cols.h. The plans of rank 3 and above, and the lane-major batches, build
 * their column passes here as well (_il2d_col_build).
 *
 * Why a plan is a sequence of races, and not one search. An earlier choice decides which
 * later questions exist, and what they are measured on:
 * @verbatim
 *   the chain       the factorization of N1 over the kernel radices: the chain race, over
 *                   the whole pool, with each chain timed in the forms that the plan runs
 *                   (_il2d_race_chains). Without a chain: the Bluestein, or the turned
 *                   prime pass (_il2d_tpc_race). A chain with a Rader stage is raced
 *                   against the Bluestein
 *   the forms       the kernel form of each stage that has more than one
 *                   (_il2d_race_forms)
 *   the band width  the banded walk: a column pass touches every row, and bands keep the
 *                   work in the cache. It is measured, and not computed: the best width
 *                   depends on the caches and on the sub-lengths of the chain. The cut
 *                   follows from the width (the first stage whose sub-length divides it),
 *                   and is never set by hand
 *   the rows        how the rows run: the row plan for each row, the row kernel, the two
 *                   passes; and the forms that change the whole walk: turned, skewed, rows
 *                   first
 *   the threading   on several threads: serial or threaded, and the threaded form: bands,
 *                   strips, the tile, the stages and blocks of a natural chain
 * @endverbatim
 * A 2D complex plan races the band width, the rows and the threading together, on its whole
 * execute (_il2d_axis_race); on several threads it then tries the other chains of the pool
 * in their threaded forms (_il2d_chain_race_t). A 2D real plan races the band width on its
 * column pass (_il2d_real_wlrace) and the threading on its whole transform
 * (_il2d_real_colmt_race); its row pass is raced in il/rank2/il2d_real_plan.h.
 *
 * Why the thread count is in the key of a row. Threads that share one transform change how
 * the work is cut: the number of bands, the workers that a form can use, the widths that
 * are allowed. A cut that wins on 2 threads can lose on 8, and the form itself changes with
 * the thread count. So the row of a threaded plan is its own, keyed by its thread count and
 * complete in itself: nothing is read across thread counts.
 *
 * Why the counter of threaded column passes is defined in vfft.c. _vfft_il2d_col_mt_count is
 * incremented here and defined there, with external linkage. Defined static in this header,
 * it would be one copy for each file that includes it, and the public function would read
 * another object than the one that is incremented: it would report zero while threaded
 * passes ran.
 *
 * Include it after vfft_internal.h, as vfft.c does. It declares functions of
 * il/rank2/il2d_real_plan.h and il/rank1/lm_batch_il.h, which vfft.c includes later.
 */
#ifndef VFFT_TRANSFORMS_FFT2D_IL2D_TIER_H
#define VFFT_TRANSFORMS_FFT2D_IL2D_TIER_H

#include <stdlib.h>
#include <string.h>

#include "vfft_internal.h"                  // the plan and the wisdom bundle
#include "il2d_cols.h"                      // the walks of the column pass, and the chain builders
#include "fft2d_real_il.h"                  // the row helpers of the real plans
#include "common/support/build_isa.h"       // the instruction set of the build
#include "common/support/threads.h"         // the thread pool
#include "common/support/race_timing.h"     // the clock of the races
#include "il/wisdom/wisdom2_2d_il_reader.h" // the rows of the 2D plans
#include "il/wisdom/wisdom2_child.h"        // a child plan: its store and its rows

//! Counts the threaded column passes. Defined in vfft.c: see the file header.
extern long _vfft_il2d_col_mt_count;
extern long _vfft_il2d_row_mt_count; //!< the threaded row passes of a real plan

/* The twiddle of a four-step between its two passes, on one row (il/rank1/k1_fourstep.h): the
 * row at position p of the plane is multiplied by W_N^(k1(p) n2), with n2 = a B + b, from
 * the two-level record of that position: the coarse values C[a], N2 / B of them, and the
 * fine values F[b], B of them. conj gives the conjugate, for the backward transform.
 *
 * It is written by hand for both precisions, as (x F[b]) C[a]. The fine value does not
 * change with a, so its two doubled forms, (fr, fr) and (fi, fi), are laid out once for a
 * call, VFFT_IL2D_FS_HB values at a time, and each of the two products is one swap, one
 * product and one fused multiply-add or subtract. The conjugate is the sign of fi and of
 * ci. Whole vectors first, then value by value where a run is not a whole number of them. */
#ifdef VFFT_FLOAT
/* The float library: 4 values in a 256-bit vector, 8 in a 512-bit one. The arithmetic is in
 * float throughout: written in double, the product would convert every sample to double and
 * back, and cost more than the transform of the row. */
#define VFFT_IL2D_FS_HB 128 //!< the fine values laid out at a time: 2 KB of stack
//! Multiplies one row by the twiddle of a four-step: see the note above.
static void _il2d_fs_twiddle(vfft_real *row, const vfft_real *rec, int B, size_t n2, int conj)
{
    const size_t na = (n2 + (size_t)B - 1) / (size_t)B; //! rounded up: a partial last run
    const vfft_real *C = rec, *F = rec + 2 * na;
    const float sg = conj ? -1.0f : 1.0f;
    const __m256 sgv = _mm256_set1_ps(conj ? -0.0f : 0.0f);
    __attribute__((aligned(64))) float frd[2 * VFFT_IL2D_FS_HB], fid[2 * VFFT_IL2D_FS_HB];
    size_t a, b, b0;
    for (b0 = 0; b0 < (size_t)B; b0 += VFFT_IL2D_FS_HB)
    {
        const size_t hl = ((size_t)B - b0 < (size_t)VFFT_IL2D_FS_HB) ? (size_t)B - b0 : (size_t)VFFT_IL2D_FS_HB;
        const vfft_real *Fb = F + 2 * b0;
        for (b = 0; b + 4 <= hl; b += 4)
        {
            const __m256 f = _mm256_loadu_ps(Fb + 2 * b);
            _mm256_store_ps(frd + 2 * b, _mm256_moveldup_ps(f));
            _mm256_store_ps(fid + 2 * b, _mm256_xor_ps(_mm256_movehdup_ps(f), sgv));
        }
        for (; b < hl; b++)
        {
            frd[2 * b] = frd[2 * b + 1] = Fb[2 * b];
            fid[2 * b] = fid[2 * b + 1] = sg * Fb[2 * b + 1];
        }
        for (a = 0; a < na; a++)
        {
            const float cr = C[2 * a], ci = sg * C[2 * a + 1];
            vfft_real *r = row + 2 * (a * (size_t)B + b0);
            const size_t run = n2 - a * (size_t)B; //! the values of this coarse run: B, or fewer
            const size_t bl = run <= b0 ? 0 : (run - b0 < hl ? run - b0 : hl);
            b = 0;
#if defined(VFFT_BUILD_ISA_AVX512)
            {
                const __m512 vcr = _mm512_set1_ps(cr), vci = _mm512_set1_ps(ci);
                for (; b + 8 <= bl; b += 8)
                {
                    const __m512 x = _mm512_loadu_ps(r + 2 * b);
                    //! X f: xr fr - xi fi, xi fr + xr fi.
                    const __m512 z = _mm512_fmaddsub_ps(x, _mm512_load_ps(frd + 2 * b),
                                                        _mm512_mul_ps(_mm512_permute_ps(x, 0xB1), _mm512_load_ps(fid + 2 * b)));
                    _mm512_storeu_ps(r + 2 * b, _mm512_fmaddsub_ps(z, vcr, _mm512_mul_ps(_mm512_permute_ps(z, 0xB1), vci)));
                }
            }
#endif
            {
                const __m256 vcr = _mm256_set1_ps(cr), vci = _mm256_set1_ps(ci);
                for (; b + 4 <= bl; b += 4)
                {
                    const __m256 x = _mm256_loadu_ps(r + 2 * b);
                    //! X f: xr fr - xi fi, xi fr + xr fi.
                    const __m256 z = _mm256_fmaddsub_ps(x, _mm256_load_ps(frd + 2 * b),
                                                        _mm256_mul_ps(_mm256_permute_ps(x, 0xB1), _mm256_load_ps(fid + 2 * b)));
                    _mm256_storeu_ps(r + 2 * b, _mm256_fmaddsub_ps(z, vcr, _mm256_mul_ps(_mm256_permute_ps(z, 0xB1), vci)));
                }
            }
            for (; b < bl; b++)
            {
                const float fr = frd[2 * b], fi = fid[2 * b];
                const float xr = r[2 * b], xi = r[2 * b + 1];
                const float zr = xr * fr - xi * fi, zi = xi * fr + xr * fi;
                r[2 * b] = zr * cr - zi * ci;
                r[2 * b + 1] = zi * cr + zr * ci;
            }
        }
    }
}
#else
//! The double library: 2 values in a 256-bit vector, 4 in a 512-bit one.
#define VFFT_IL2D_FS_HB 64 //!< the fine values laid out at a time: 2 KB of stack
//! Multiplies one row by the twiddle of a four-step: see the note above.
static void _il2d_fs_twiddle(vfft_real *row, const vfft_real *rec, int B, size_t n2, int conj)
{
    const size_t na = (n2 + (size_t)B - 1) / (size_t)B; //! rounded up: a partial last run
    const vfft_real *C = rec, *F = rec + 2 * na;
    const double sg = conj ? -1.0 : 1.0;
    const __m256d sgv = _mm256_set1_pd(conj ? -0.0 : 0.0);
    __attribute__((aligned(64))) double frd[2 * VFFT_IL2D_FS_HB], fid[2 * VFFT_IL2D_FS_HB];
    size_t a, b, b0;
    for (b0 = 0; b0 < (size_t)B; b0 += VFFT_IL2D_FS_HB)
    {
        const size_t hl = ((size_t)B - b0 < (size_t)VFFT_IL2D_FS_HB) ? (size_t)B - b0 : (size_t)VFFT_IL2D_FS_HB;
        const vfft_real *Fb = F + 2 * b0;
        b = 0;
#if defined(VFFT_BUILD_ISA_AVX512)
        {
            const __m512d sgz = _mm512_set1_pd(conj ? -0.0 : 0.0);
            for (; b + 4 <= hl; b += 4)
            {
                const __m512d f = _mm512_loadu_pd(Fb + 2 * b);
                _mm512_store_pd(frd + 2 * b, _mm512_movedup_pd(f));
                _mm512_store_pd(fid + 2 * b, _mm512_xor_pd(_mm512_permute_pd(f, 0xFF), sgz));
            }
        }
#endif
        for (; b + 2 <= hl; b += 2)
        {
            const __m256d f = _mm256_loadu_pd(Fb + 2 * b);
            _mm256_store_pd(frd + 2 * b, _mm256_movedup_pd(f));
            _mm256_store_pd(fid + 2 * b, _mm256_xor_pd(_mm256_permute_pd(f, 0xF), sgv));
        }
        for (; b < hl; b++)
        {
            frd[2 * b] = frd[2 * b + 1] = Fb[2 * b];
            fid[2 * b] = fid[2 * b + 1] = sg * Fb[2 * b + 1];
        }
        for (a = 0; a < na; a++)
        {
            const double cr = C[2 * a], ci = sg * C[2 * a + 1];
            vfft_real *r = row + 2 * (a * (size_t)B + b0);
            const size_t run = n2 - a * (size_t)B; //! the values of this coarse run: B, or fewer
            const size_t bl = run <= b0 ? 0 : (run - b0 < hl ? run - b0 : hl);
            b = 0;
#if defined(VFFT_BUILD_ISA_AVX512)
            {
                const __m512d vcr = _mm512_set1_pd(cr), vci = _mm512_set1_pd(ci);
                for (; b + 4 <= bl; b += 4)
                {
                    const __m512d x = _mm512_loadu_pd(r + 2 * b);
                    //! X f: xr fr - xi fi, xi fr + xr fi.
                    const __m512d z = _mm512_fmaddsub_pd(x, _mm512_load_pd(frd + 2 * b),
                                                         _mm512_mul_pd(_mm512_permute_pd(x, 0x55), _mm512_load_pd(fid + 2 * b)));
                    _mm512_storeu_pd(r + 2 * b, _mm512_fmaddsub_pd(z, vcr, _mm512_mul_pd(_mm512_permute_pd(z, 0x55), vci)));
                }
            }
#endif
            {
                const __m256d vcr = _mm256_set1_pd(cr), vci = _mm256_set1_pd(ci);
                for (; b + 2 <= bl; b += 2)
                {
                    const __m256d x = _mm256_loadu_pd(r + 2 * b);
                    //! X f: xr fr - xi fi, xi fr + xr fi.
                    const __m256d z = _mm256_fmaddsub_pd(x, _mm256_load_pd(frd + 2 * b),
                                                         _mm256_mul_pd(_mm256_permute_pd(x, 0x5), _mm256_load_pd(fid + 2 * b)));
                    _mm256_storeu_pd(r + 2 * b, _mm256_fmaddsub_pd(z, vcr, _mm256_mul_pd(_mm256_permute_pd(z, 0x5), vci)));
                }
            }
            for (; b < bl; b++)
            {
                const double fr = frd[2 * b], fi = fid[2 * b];
                const double xr = r[2 * b], xi = r[2 * b + 1];
                const double zr = xr * fr - xi * fi, zi = xi * fr + xr * fi;
                r[2 * b] = zr * cr - zi * ci;
                r[2 * b + 1] = zi * cr + zr * ci;
            }
        }
    }
}
#endif
//! Returns the twiddle record of position p; NULL when the plan is no child of a four-step.
static const vfft_real *_il2d_fs_rec(const struct vfft_plan_s *h, size_t rn, size_t p)
{
    return h->il2d_fs_tw ? h->il2d_fs_tw + p * 2 * ((rn + (size_t)h->il2d_fs_B - 1) / (size_t)h->il2d_fs_B + (size_t)h->il2d_fs_B) : NULL;
}

/*! Runs one row of the row pass through the in-place row plan: one execute for each row. The
 *  forms that take many rows in one call go through _il2d_rows_exec and never come here. p
 *  is the position of the row in the plane: the twiddle of a four-step depends on it, and
 *  every other plan ignores it. */
static void _il2d_row_exec(struct vfft_plan_s *h, vfft_dir_t dir,
                           vfft_real *row, size_t rn, size_t p)
{
    const vfft_real *tw = _il2d_fs_rec(h, rn, p);
    if (tw && dir == VFFT_FORWARD)
        _il2d_fs_twiddle(row, tw, h->il2d_fs_B, rn, 0);
    _vfft_exec6(h->il2d_row, dir, row, NULL, row, NULL);
    if (tw && dir != VFFT_FORWARD)
        _il2d_fs_twiddle(row, tw, h->il2d_fs_B, rn, 1);
}

/* The row passes of a 2D real plan. There is one function for each direction, and both the
 * execute and the races of a create call it, so a race times what the execute runs. The
 * plain form is the row plan (il2d_row, the 1D real plan of N2) over every row; for an odd
 * N2 it is the complex plan of N2, with the row promoted before it or extended after it. */

/*! Returns the row pitch of the real plane, in doubles: N2 out of place; in place, the padded
 *  row of the one plane, 2 il2d_ipP. */
static inline size_t _il2d_rp(const struct vfft_plan_s *h)
{
    return h->il2d_ip ? 2 * h->il2d_ipP : (size_t)h->N2;
}
/*! Returns the row pitch of the half-spectrum plane, in doubles: 2 (N2/2 + 1) out of place;
 *  in place, the same padded row, 2 il2d_ipP. */
static inline size_t _il2d_cpd(const struct vfft_plan_s *h)
{
    return h->il2d_ip ? 2 * h->il2d_ipP : 2 * ((size_t)h->N2 / 2 + 1);
}
//! Defined in il/il_execute.h.
static inline void _tc_one(struct vfft_plan_s *in, vfft_dir_t dir, vfft_real *s, vfft_real *d);
/*!
 * @brief Fetches the cache lines of a row for writing, before the row is transformed in
 *        place.
 *
 * On several threads, a row that is transformed in place lies in lines that a worker of the
 * other pass wrote last: the column pass cuts the plane by strips of columns, and the row
 * pass by ranges of rows. Read, each line arrives shared, and the write back makes it
 * exclusive: two transfers between cores for a line, where a row written to a plane of its
 * own takes one. A prefetch for writing fetches the lines exclusive at once. The gain is the
 * ownership and not the latency: a read prefetch in its place gains nothing.
 *
 * _il2d_row_owns says where it is used: only where another core wrote the row last, because
 * the plan threads the columns or the rows; and only where the row fits half the L1, so that
 * its lines are still there when the row plan reads them. Used everywhere on several
 * threads, it costs a few percent on the small planes, where no pass is threaded, and on the
 * rows past half the L1.
 *
 * @param p  the row
 * @param n  the reals of the row
 */
static inline void _il2d_row_own(const vfft_real *p, size_t n)
{
    _il2d_lines_fetch(p, n, 1);
}
//! Returns 1 where a row is fetched for writing: see _il2d_row_own.
static inline int _il2d_row_owns(const struct vfft_plan_s *h, int rows_mt)
{
    return (rows_mt || h->il2d_col.colmt) &&
           (long)(2 * ((size_t)h->N2 / 2 + 1) * sizeof(vfft_real)) <= vfft_cpu_l1d_bytes() / 2;
}
/* The row-plan form in place: the in-place 1D plan on every row of the plane. A row whose
 * source is another plane is copied onto its own row first: backward, from the plane that
 * the column pass wrote, at its pitch Pz. A row that is in place already may be fetched for
 * writing (_il2d_row_own).
 *
 * The row plan is a contiguous batch, and its own choice for threads (tc_mt) decides here as
 * in its own execute (il/il_execute.h). With slabs, the rows are split across the clones of
 * the batch, each a serial in-place plan, and the caller runs the serial form of the first
 * plan: that counts as a threaded row pass. Otherwise it is the serial loop: every row on
 * the first plan, which uses its own threaded form on each row when it has one. */
typedef struct
{
    struct vfft_plan_s *h;
    const vfft_real *s;
    vfft_real *d;
    int bwd, tid, mt, own;
    size_t lo, hi, Pz;
} _il2d_door_ip_t;
//! Runs the rows [lo, hi) of one worker.
static void _il2d_door_ip_range(void *v)
{
    const _il2d_door_ip_t *a = (const _il2d_door_ip_t *)v;
    const struct vfft_plan_s *h = a->h;
    struct vfft_plan_s *row = h->il2d_row;
    struct vfft_plan_s *in = a->tid > 0 ? row->tcbw[a->tid - 1]
                                        : (row->tcb ? ((a->mt && row->tcb0) ? row->tcb0 : row->tcb) : row);
    const size_t rp = _il2d_rp(h), hp1 = (size_t)h->N2 / 2 + 1;
    size_t r;
    for (r = a->lo; r < a->hi; r++)
    {
        vfft_real *dst = a->d + r * rp;
        const vfft_real *src = a->bwd ? a->s + r * 2 * a->Pz : a->s + r * rp;
        if (src != dst)
            memcpy(dst, src, (a->bwd ? 2 * hp1 : (size_t)h->N2) * sizeof(vfft_real));
        else if (a->own)
            _il2d_row_own(dst, 2 * hp1); //! its lines were written last by another core
        _tc_one(in, a->bwd ? VFFT_BACKWARD : VFFT_FORWARD, dst, dst);
    }
}
//! Runs the row-plan form in place over all the rows; on the clones of the batch where it threads.
static void _il2d_door_ip(struct vfft_plan_s *h, const vfft_real *s, vfft_real *d, int bwd, size_t Pz)
{
    _il2d_door_ip_t a[THREAD_POOL_MAX_DISPATCH];
    const size_t n1 = (size_t)h->N;
    struct vfft_plan_s *row = h->il2d_row;
    int T = (h->nthreads > 1 && row->tcb && row->tc_mt) ? thread_pool_workers_for(h->nthreads) : 1, t, own;
    if (T > row->tcbw_n + 1)
        T = row->tcbw_n + 1;
    if ((size_t)T > n1)
        T = (int)n1;
    if (T < 1)
        T = 1;
    own = h->nthreads > 1 && _il2d_row_owns(h, T > 1);
    for (t = 0; t < T; t++)
    {
        a[t].h = h;
        a[t].s = s;
        a[t].d = d;
        a[t].bwd = bwd;
        a[t].tid = t;
        a[t].mt = T > 1;
        a[t].own = own;
        a[t].Pz = Pz;
        a[t].lo = n1 * (size_t)t / (size_t)T;
        a[t].hi = n1 * (size_t)(t + 1) / (size_t)T;
    }
    if (T < 2)
    {
        _il2d_door_ip_range(&a[0]);
        return;
    }
    thread_pool_run(T, _il2d_door_ip_range, a, sizeof a[0]);
    _vfft_il2d_row_mt_count++; //! a threaded row pass: see vfft.c
}
//! il/rank2/il2d_real_plan.h, included later.
static void _il2d_rowx_fwd(struct vfft_plan_s *h, const vfft_real *sre, vfft_real *dre);
//! The plain R2C row pass: the row plan over every row.
static void _il2d_real_rows_fwd_route(struct vfft_plan_s *h, const vfft_real *sre,
                                      vfft_real *dre)
{
    const size_t hp1 = (size_t)h->N2 / 2 + 1, rp = _il2d_rp(h), cpd = _il2d_cpd(h);
    if (h->il2d_oddn2)
    { //! an odd N2: promote, the complex plan of N2, keep N2/2 + 1 bins
        const size_t rn2 = (size_t)h->N2;
        vfft_real *b1 = h->il2d_orbuf, *b2 = h->il2d_orbuf + 2 * rn2;
        size_t r;
        for (r = 0; r < (size_t)h->N; r++)
        {
            _il2d_row_promote(sre + r * rp, b1, rn2);
            _vfft_exec6((vfft_plan)h->il2d_row, VFFT_FORWARD, b1, NULL,
                        b2, NULL);
            memcpy(dre + r * cpd, b2, 2 * hp1 * sizeof(vfft_real));
        }
        return;
    }
    if (h->il2d_ip)
    { //! in place: the row-plan form on the one plane
        _il2d_door_ip(h, sre, dre, 0, 0);
        return;
    }
    _vfft_exec6(h->il2d_row, VFFT_FORWARD, (vfft_real *)sre, NULL, dre, NULL);
}

/*! The R2C row pass. Where the race of the row pass set a form of its own (the rows kernel, a
 *  1D real plan for each row, or the plain pass above), that form runs, entered at the stack
 *  alignment of the plan; else the plain pass runs. */
static void _il2d_real_rows_fwd(struct vfft_plan_s *h, const vfft_real *sre,
                                vfft_real *dre)
{
    if (h->il2d_rx_on)
    {
        _il2d_rowx_fwd(h, sre, dre);
        return;
    }
    _il2d_real_rows_fwd_route(h, sre, dre);
}

//! il/rank2/il2d_real_plan.h, included later.
static void _il2d_rowx_bwd(struct vfft_plan_s *h, const vfft_real *zsrc, vfft_real *dre);
//! The plain C2R row pass: the row plan, backward, over every row.
static void _il2d_real_rows_bwd_route(struct vfft_plan_s *h, const vfft_real *zsrc,
                                      vfft_real *dre)
{
    const size_t hp1 = (size_t)h->N2 / 2 + 1;
    //! An odd N2. The inverse is not scaled (a factor of N2), as the C2R of an even N2.
    if (h->il2d_oddn2)
    {
        const size_t rn2 = (size_t)h->N2, rp = _il2d_rp(h);
        //! The pitch of the source.
        const size_t Pz = (zsrc == h->il2d_rscr && h->il2d_rscr_P) ? h->il2d_rscr_P : h->il2d_col.rn;
        vfft_real *b1 = h->il2d_orbuf, *b2 = h->il2d_orbuf + 2 * rn2;
        size_t r;
        for (r = 0; r < (size_t)h->N; r++)
        {
            _il2d_row_extend(zsrc + r * 2 * Pz, b1, rn2, hp1);
            _vfft_exec6((vfft_plan)h->il2d_row, VFFT_BACKWARD, b1, NULL,
                        b2, NULL);
            _il2d_row_re(b2, dre + r * rp, rn2);
        }
        return;
    }
    if (h->il2d_ip)
    { //! in place: a row from another plane is moved first
        const size_t Pz = (zsrc == h->il2d_rscr && h->il2d_rscr_P) ? h->il2d_rscr_P : h->il2d_col.rn;
        _il2d_door_ip(h, zsrc, dre, 1, Pz);
        return;
    }
    _vfft_exec6(h->il2d_row, VFFT_BACKWARD, (vfft_real *)zsrc, NULL, dre, NULL);
}

/*! The C2R row pass. Where the race of the C2R row pass set a form of its own (the backward
 *  rows kernel, the backward of a 1D real plan for each row, or the plain pass above), that
 *  form runs, entered at the stack alignment of the plan; else the plain pass runs. */
static void _il2d_real_rows_bwd(struct vfft_plan_s *h, const vfft_real *zsrc,
                                vfft_real *dre)
{
    if (h->il2d_rx_on)
    {
        _il2d_rowx_bwd(h, zsrc, dre);
        return;
    }
    _il2d_real_rows_bwd_route(h, zsrc, dre);
}

/* The turned prime column pass. The float library has it at every length with a prime factor above
 * 19, in a form of its own (il/rank2/il2d_turned_f32.h); this is the double library's. At a prime N,
 * which has no chain, the Bluestein of the column
 * axis is slow, while the 1D prime engine at the same N is fast. The turned pass runs the
 * axis through that engine: the lanes [c0, c1) of the plane are transposed into the scratch
 * (row c is lane c, with a row pitch of N + 8); the natural in-place 1D plan of N runs on
 * every row there; and the rows are transposed back into the lanes of the plane. The two
 * transposes cost far less than the Bluestein pass loses. Both directions: the 1D plan runs
 * its own backward transform. A plane of rank 3 is this pass over N2 N3 lanes. */
#ifdef VFFT_FLOAT
#include "il2d_turned_f32.h"
#else
#define VFFT_IL2D_TPC_PITCH(N) ((size_t)(N) + 8) //!< the scratch's row pitch, in complex values
#if defined(__AVX512F__)
/* The turn of a 4 x 4 block of complex values at 512 bits, for the turns below and for the
 * turn back of the turned form. Four vectors of four values, one for each row, become the
 * vectors of the four columns, by two rounds of a shuffle of 128-bit lanes. The turn is its
 * own inverse, so it serves both ways. */
#define VFFT_IL2D_TURN4 1
static inline __attribute__((always_inline)) void _il2d_turn4(const __m512d a0, const __m512d a1, const __m512d a2,
                                                              const __m512d a3, __m512d *o0, __m512d *o1,
                                                              __m512d *o2, __m512d *o3)
{
    const __m512d t0 = _mm512_shuffle_f64x2(a0, a1, 0x88), t1 = _mm512_shuffle_f64x2(a0, a1, 0xDD);
    const __m512d t2 = _mm512_shuffle_f64x2(a2, a3, 0x88), t3 = _mm512_shuffle_f64x2(a2, a3, 0xDD);
    *o0 = _mm512_shuffle_f64x2(t0, t2, 0x88);
    *o1 = _mm512_shuffle_f64x2(t1, t3, 0x88);
    *o2 = _mm512_shuffle_f64x2(t0, t2, 0xDD);
    *o3 = _mm512_shuffle_f64x2(t1, t3, 0xDD);
}
#endif
/*! Transposes in: S[c][r] = src[r][c] for the lanes c in [c0, c1) and the rows r in [ra, rb).
 *  src has the row pitch rn, and S the row pitch P. It moves blocks of 2 x 2 complex values
 *  by one permute of 128-bit lanes; at 512 bits, blocks of 4 x 4 first (_il2d_turn4). The
 *  rows go in blocks: the source lines of a block then stay in the L1 while the groups of
 *  lanes pass over them, one after another. */
static void _il2d_tpc_turn_in(const vfft_real *src, size_t rn, size_t ra, size_t rb, size_t c0, size_t c1,
                              vfft_real *S, size_t P)
{
    const size_t RB = 256;
    size_t r0, c, r;
    for (r0 = ra; r0 < rb; r0 += RB)
    {
        const size_t r1 = (r0 + RB < rb) ? r0 + RB : rb;
        c = c0;
#ifdef VFFT_IL2D_TURN4
        for (; c + 4 <= c1; c += 4)
        { //! four lanes in a step; the rows left over go one by one
            vfft_real *s0 = S + 2 * (c * P), *s1 = S + 2 * ((c + 1) * P), *s2 = S + 2 * ((c + 2) * P),
                      *s3 = S + 2 * ((c + 3) * P);
            for (r = r0; r + 4 <= r1; r += 4)
            {
                __m512d o0, o1, o2, o3;
                _il2d_turn4(_mm512_loadu_pd(src + 2 * (r * rn + c)), _mm512_loadu_pd(src + 2 * ((r + 1) * rn + c)),
                            _mm512_loadu_pd(src + 2 * ((r + 2) * rn + c)), _mm512_loadu_pd(src + 2 * ((r + 3) * rn + c)),
                            &o0, &o1, &o2, &o3);
                _mm512_storeu_pd(s0 + 2 * r, o0);
                _mm512_storeu_pd(s1 + 2 * r, o1);
                _mm512_storeu_pd(s2 + 2 * r, o2);
                _mm512_storeu_pd(s3 + 2 * r, o3);
            }
            for (; r < r1; r++)
            {
                _mm_storeu_pd(s0 + 2 * r, _mm_loadu_pd(src + 2 * (r * rn + c)));
                _mm_storeu_pd(s1 + 2 * r, _mm_loadu_pd(src + 2 * (r * rn + c + 1)));
                _mm_storeu_pd(s2 + 2 * r, _mm_loadu_pd(src + 2 * (r * rn + c + 2)));
                _mm_storeu_pd(s3 + 2 * r, _mm_loadu_pd(src + 2 * (r * rn + c + 3)));
            }
        }
#endif
        for (; c + 2 <= c1; c += 2)
        {
            vfft_real *sa = S + 2 * (c * P), *sb = S + 2 * ((c + 1) * P);
            for (r = r0; r + 2 <= r1; r += 2)
            {
                const __m256d a = _mm256_loadu_pd(src + 2 * (r * rn + c));
                const __m256d b = _mm256_loadu_pd(src + 2 * ((r + 1) * rn + c));
                _mm256_storeu_pd(sa + 2 * r, _mm256_permute2f128_pd(a, b, 0x20));
                _mm256_storeu_pd(sb + 2 * r, _mm256_permute2f128_pd(a, b, 0x31));
            }
            if (r < r1)
            {
                _mm_storeu_pd(sa + 2 * r, _mm_loadu_pd(src + 2 * (r * rn + c)));
                _mm_storeu_pd(sb + 2 * r, _mm_loadu_pd(src + 2 * (r * rn + c + 1)));
            }
        }
        if (c < c1)
        {
            vfft_real *sa = S + 2 * (c * P);
            for (r = r0; r < r1; r++)
                _mm_storeu_pd(sa + 2 * r, _mm_loadu_pd(src + 2 * (r * rn + c)));
        }
    }
}
/*! Transposes out: dst[r][c] = S[c][r] for the lanes c in [c0, c1), the reverse of
 *  _il2d_tpc_turn_in. dst has the row pitch rn, and S the row pitch P. */
static void _il2d_tpc_turn_out(const vfft_real *S, size_t P, vfft_real *dst, size_t rn, size_t N,
                               size_t c0, size_t c1)
{
    const size_t RB = 256;
    size_t r0, c, r;
    for (r0 = 0; r0 < N; r0 += RB)
    {
        const size_t r1 = (r0 + RB < N) ? r0 + RB : N;
        c = c0;
#ifdef VFFT_IL2D_TURN4
        for (; c + 4 <= c1; c += 4)
        { //! four lanes in a step; the rows left over go one by one
            const vfft_real *t0 = S + 2 * (c * P), *t1 = S + 2 * ((c + 1) * P), *t2 = S + 2 * ((c + 2) * P),
                            *t3 = S + 2 * ((c + 3) * P);
            for (r = r0; r + 4 <= r1; r += 4)
            {
                __m512d o0, o1, o2, o3;
                _il2d_turn4(_mm512_loadu_pd(t0 + 2 * r), _mm512_loadu_pd(t1 + 2 * r), _mm512_loadu_pd(t2 + 2 * r),
                            _mm512_loadu_pd(t3 + 2 * r), &o0, &o1, &o2, &o3);
                _mm512_storeu_pd(dst + 2 * (r * rn + c), o0);
                _mm512_storeu_pd(dst + 2 * ((r + 1) * rn + c), o1);
                _mm512_storeu_pd(dst + 2 * ((r + 2) * rn + c), o2);
                _mm512_storeu_pd(dst + 2 * ((r + 3) * rn + c), o3);
            }
            for (; r < r1; r++)
            {
                _mm_storeu_pd(dst + 2 * (r * rn + c), _mm_loadu_pd(t0 + 2 * r));
                _mm_storeu_pd(dst + 2 * (r * rn + c + 1), _mm_loadu_pd(t1 + 2 * r));
                _mm_storeu_pd(dst + 2 * (r * rn + c + 2), _mm_loadu_pd(t2 + 2 * r));
                _mm_storeu_pd(dst + 2 * (r * rn + c + 3), _mm_loadu_pd(t3 + 2 * r));
            }
        }
#endif
        for (; c + 2 <= c1; c += 2)
        {
            const vfft_real *ta = S + 2 * (c * P), *tb = S + 2 * ((c + 1) * P);
            for (r = r0; r + 2 <= r1; r += 2)
            {
                const __m256d a = _mm256_loadu_pd(ta + 2 * r), b = _mm256_loadu_pd(tb + 2 * r);
                _mm256_storeu_pd(dst + 2 * (r * rn + c), _mm256_permute2f128_pd(a, b, 0x20));
                _mm256_storeu_pd(dst + 2 * ((r + 1) * rn + c), _mm256_permute2f128_pd(a, b, 0x31));
            }
            if (r < r1)
            {
                _mm_storeu_pd(dst + 2 * (r * rn + c), _mm_loadu_pd(ta + 2 * r));
                _mm_storeu_pd(dst + 2 * (r * rn + c + 1), _mm_loadu_pd(tb + 2 * r));
            }
        }
        if (c < c1)
        {
            const vfft_real *ta = S + 2 * (c * P);
            for (r = r0; r < r1; r++)
                _mm_storeu_pd(dst + 2 * (r * rn + c), _mm_loadu_pd(ta + 2 * r));
        }
    }
}
/*! The pass over the lanes [c0, c1): the turn in, the 1D plan on each row, the turn out. w
 *  names the plan of the worker: 0 is the plan itself, and w > 0 its clone. */
static void _il2d_tpc_cols_range_w(const vfft_ilcol_t *c, int w, const vfft_real *src, vfft_real *dst,
                                   size_t rn, size_t c0, size_t c1, int rev)
{
    const size_t N = (size_t)c->N, P = VFFT_IL2D_TPC_PITCH(N);
    vfft_real *S = c->tpcscr;
    struct vfft_plan_s *pl = (w > 0 && w <= c->tpcw_n) ? c->tpcw[w - 1] : c->tpcplan;
    size_t l;
    _il2d_tpc_turn_in(src, rn, 0, N, c0, c1, S, P);
    for (l = c0; l < c1; l++)
        _vfft_exec6((vfft_plan)pl, rev ? VFFT_BACKWARD : VFFT_FORWARD,
                    S + 2 * l * P, NULL, S + 2 * l * P, NULL);
    _il2d_tpc_turn_out(S, P, dst, rn, N, c0, c1);
}
//! The same on the plan itself: the serial pass.
static void _il2d_tpc_cols_range(const vfft_ilcol_t *c, const vfft_real *src, vfft_real *dst,
                                 size_t rn, size_t c0, size_t c1, int rev)
{
    _il2d_tpc_cols_range_w(c, 0, src, dst, rn, c0, c1, rev);
}
static void _il2d_turn_back_range(const vfft_real *T, size_t P, vfft_real *dst, size_t N2, size_t ra, size_t rb);
/* The turned prime pass on several threads, in three phases, in the order of the turned form
 * (_il2d_turn_exec_mt). First the turn in, by rows of the source: every lane of a range of
 * rows goes into its rows of the scratch. Then the 1D plan on the scratch row of each lane,
 * by lanes, through the clone of each worker; worker 0 has the plan itself, and the clones
 * hold the same stored plan, which the build checks. Last the turn out, by rows of the
 * destination (_il2d_turn_back_range). A worker writes whole rows of the destination, so the
 * lanes need no cut: every worker takes part at any number of lanes, and the plans run on
 * min(T, rn) of them. In place, the source is read in the first phase only, and the last
 * phase writes the rows that its worker read. Every value is the one that the serial pass
 * gives, bit for bit. */
typedef struct
{
    const vfft_ilcol_t *c;
    const vfft_real *src;
    vfft_real *dst;
    size_t rn, lo, hi;
    int rev, w, ph;
} _il2d_tpc_mt_arg;
//! Runs the range of one worker in one of the three phases.
static void _il2d_tpc_mt_tramp(void *v)
{
    const _il2d_tpc_mt_arg *a = (const _il2d_tpc_mt_arg *)v;
    const vfft_ilcol_t *c = a->c;
    const size_t P = VFFT_IL2D_TPC_PITCH((size_t)c->N);
    size_t l;
    if (a->lo >= a->hi)
        return;
    if (a->ph == 0) //! phase 0: the rows [lo, hi) of the source, every lane
        _il2d_tpc_turn_in(a->src, a->rn, a->lo, a->hi, 0, a->rn, c->tpcscr, P);
    else if (a->ph == 1)
    {
        //! Phase 1: the lanes [lo, hi), each on its scratch row, on the plan of worker w.
        struct vfft_plan_s *pl = a->w > 0 ? c->tpcw[a->w - 1] : c->tpcplan;
        for (l = a->lo; l < a->hi; l++)
            _vfft_exec6((vfft_plan)pl, a->rev ? VFFT_BACKWARD : VFFT_FORWARD, c->tpcscr + 2 * l * P, NULL,
                        c->tpcscr + 2 * l * P, NULL);
    }
    else //! phase 2: the rows [lo, hi) of the destination, every lane
        _il2d_turn_back_range(c->tpcscr, P, a->dst, a->rn, a->lo, a->hi);
}
//! Runs one phase: `units` rows or lanes, cut evenly over T workers, the caller as worker 0.
static void _il2d_tpc_mt_phase(const vfft_ilcol_t *c, const vfft_real *src, vfft_real *dst, size_t rn, int rev,
                               int ph, size_t units, int T)
{
    _il2d_tpc_mt_arg a[THREAD_POOL_MAX_DISPATCH];
    int t;
    for (t = 0; t < T; t++)
    {
        a[t].c = c;
        a[t].src = src;
        a[t].dst = dst;
        a[t].rn = rn;
        a[t].rev = rev;
        a[t].w = t;
        a[t].ph = ph;
        a[t].lo = units * (size_t)t / (size_t)T;
        a[t].hi = units * (size_t)(t + 1) / (size_t)T;
    }
    thread_pool_run(T, _il2d_tpc_mt_tramp, a, sizeof a[0]); //! the caller runs a[0]
}
#endif // VFFT_FLOAT
/*! Tells whether a column chain runs in natural order through the map of its last stage (the
 *  field nat of the descriptor): where the pass is to leave the axis in natural order
 *  (nat_req), on a chain of two stages or more, and not on a Bluestein, which leaves the axis
 *  natural by construction. The build of the column pass and that of a candidate chain set nat
 *  by it (_il2d_col_build, _il2d_chainst_build), and the estimate asks it of its recipe
 *  (il/estimate/real_estimate_nd_il.h). */
static inline int _il2d_col_nat_chain(int nat_req, int blu, int nst)
{
    return nat_req && !blu && nst >= 2;
}
/*! The facts of a column pass that decide how its threaded pass runs (_il2d_cols_mt_desc): the
 *  threaded form and the chain. A built descriptor gives them (_il2d_cols_form_of); the
 *  estimate gives them from its recipe, before anything is built
 *  (il/estimate/real_estimate_nd_il.h). Both then ask _il2d_cols_mt_kind the same question. */
typedef struct
{
    int natarm; //!< the threaded form: 0 plain, 1 the strips, 2 the tile
    int nat;    //!< a natural chain (_il2d_col_nat_chain)
    int nst;    //!< the stages of the chain
    int R0, Rl; //!< its first and its last radix
    int tile;   //!< the tile can run the chain (_il2d_col_tile_serves)
    int blu;    //!< a Bluestein axis
    int tpc;    //!< the turned prime pass
    int wl;     //!< the band width in rows; 0: no bands
} _il2d_cmt_form_t;
//! The ways in which the threaded column pass runs, as _il2d_cols_mt_kind names them.
enum
{
    _IL2D_CMT_SERIAL, //!< not threaded: the caller runs the serial pass
    _IL2D_CMT_TPC,    //!< the turned prime pass; in the double library in its three phases
    _IL2D_CMT_STRIPS, //!< the strips: one range of lanes for each worker
    _IL2D_CMT_TILE,   //!< the tile: the sub-transforms of the first stage
    _IL2D_CMT_BLOCKS, //!< a natural chain by stages, and its last stage by blocks
    _IL2D_CMT_RANGES  //!< the bands, or one range of lanes for each worker on all T workers
};
/*! The workers of the turned prime pass: each runs the 1D plans of its lanes, every lane on a
 *  scratch row of its own, so one lane is enough for a worker. */
static inline int _il2d_cols_lane_team(size_t rn, int T)
{
    return rn < (size_t)T ? (int)rn : T;
}
/* The lanes of a plane among the workers of a pass by lanes: the strips, the windows of a
 * Bluestein, the ranges of a pass without bands.
 *
 * Such a pass cuts every row of the plane at the same lanes. Where a cut lies inside a cache
 * line, the two workers beside it write that line in every row, and the line changes cores
 * once for each row: with few lanes for a worker, that costs several times the pass itself.
 * So the cuts are at whole cache lines, on a plane whose rows are a whole number of lines
 * apart. A line holds _IL2D_LINE_LANES complex values, and a plane starts at a line: the
 * planes of a plan do, and the buffers of vfft_malloc. On such a plane, fewer lines than
 * workers run on as many workers as there are lines, and one line on one thread.
 *
 * Where the rows are not a whole number of lines apart (an odd count of lanes, or half a
 * line over), a cut at any lane lies inside a line in some rows and at a line in the others.
 * There the cuts are at whole vectors: the finer grain shares the lanes more evenly, and no
 * range starts inside a vector, where its lanes would take other paths through the kernels
 * than in the serial pass. A whole line is a whole number of vectors too. */
#define _IL2D_LINE_LANES ((size_t)(64 / (2 * sizeof(vfft_real))))
//! The grain of the cut of rn lanes: a cache line, or a vector where the rows are not whole lines apart.
static inline size_t _il2d_lanes_grain(size_t rn)
{
    return rn % _IL2D_LINE_LANES == 0 ? _IL2D_LINE_LANES : (size_t)VFFT_IL_VW / 2;
}
//! The grains that rn lanes fill; the last one may be partial.
static inline size_t _il2d_lanes_grains(size_t rn)
{
    const size_t g = _il2d_lanes_grain(rn);
    return (rn + g - 1) / g;
}
//! The workers of a pass by lanes: a grain of lanes each at least.
static inline int _il2d_lanes_team(size_t rn, int T)
{
    const size_t ng = _il2d_lanes_grains(rn);
    return ng < (size_t)T ? (int)ng : T;
}
/*! The first lane of worker t in a team of _il2d_lanes_team; t = team gives rn, the end of the
 *  last worker. Every worker gets one grain at least. */
static inline size_t _il2d_lanes_cut(size_t rn, int team, int t)
{
    if (t >= team)
        return rn;
    return _il2d_lanes_grain(rn) * (_il2d_lanes_grains(rn) * (size_t)t / (size_t)team);
}
/*! The widest range of a worker under that cut, which a scratch that holds the range of a
 *  worker is sized for. */
static inline size_t _il2d_lanes_widest(size_t rn, int T)
{
    const int team = _il2d_lanes_team(rn, T);
    const size_t w = team > 0 ? _il2d_lanes_grain(rn) * ((_il2d_lanes_grains(rn) + (size_t)team - 1) / (size_t)team) : rn;
    return w > rn ? rn : w;
}
/*!
 * @brief Tells how the threaded column pass of a form runs at T workers, and on how many.
 *
 * One definition for the pass itself (_il2d_cols_mt_desc) and for the estimate, which writes a
 * threaded verdict only where the pass runs threaded, and checks the plan it built with it.
 * Each form gives its work out in its own units, and below two workers the pass runs serial:
 * @verbatim
 *   the turned prime pass  its 1D plans, by lanes: min(T, lanes) workers; in the float library
 *                          ranges of lanes, as for the strips
 *   the strips (natarm 1)  ranges of lanes, cut at whole cache lines or vectors
 *                          (_il2d_lanes_team): one worker for each at most; on every chain
 *                          but a Bluestein, a turned pass and a natural chain of one stage
 *   the tile (natarm 2)    the sub-transforms of the first stage: min(T, R0), where the tile
 *                          can run the chain and N1 / R0 is a multiple of the last radix
 *   a natural chain        the blocks of its last stage: min(T, N1 / R_last)
 *   else                   the bands, or the lanes of a pass without bands: only where
 *                          every one of the T workers gets one unit, else serial; the bands
 *                          on all T workers, the lanes on the team of _il2d_lanes_team
 * @endverbatim
 * A tile that cannot run falls to the walk of a natural chain, as the pass does. So a plain
 * form (natarm 0) over fewer lanes than workers runs serial where the strips run the same
 * work on min(T, lanes) workers.
 *
 * @param f     the form and the chain
 * @param N1    the rows of the pass
 * @param rn    its lanes (the row pitch of the plane)
 * @param T     the workers
 * @param team  receives the workers that run it; 1 where it runs serial
 * @return one of _IL2D_CMT_*
 */
static inline int _il2d_cols_mt_kind(const _il2d_cmt_form_t *f, int N1, size_t rn, int T, int *team)
{
    const size_t units = f->wl <= 0 ? rn : (size_t)N1 / (size_t)f->wl;
    int n;
    *team = 1;
    if (T < 2)
        return _IL2D_CMT_SERIAL;
    if (f->tpc)
    {
        n = VFFT_CX_BYTES == 8 ? _il2d_lanes_team(rn, T) : _il2d_cols_lane_team(rn, T);
        if (n < 2)
            return _IL2D_CMT_SERIAL;
        *team = n;
        return _IL2D_CMT_TPC;
    }
    if (f->natarm == 1 && !f->blu && (!f->nat || f->nst >= 2))
    {
        n = _il2d_lanes_team(rn, T);
        if (n < 2)
            return _IL2D_CMT_SERIAL;
        *team = n;
        return _IL2D_CMT_STRIPS;
    }
    if (f->natarm == 2 && f->tile && f->R0 >= 2 && ((size_t)N1 / (size_t)f->R0) % (size_t)f->Rl == 0)
    {
        n = f->R0 < T ? f->R0 : T;
        if (n >= 2)
        {
            *team = n;
            return _IL2D_CMT_TILE;
        }
    }
    if (f->nat)
    {
        const size_t nb = (size_t)N1 / (size_t)f->Rl;
        n = nb < (size_t)T ? (int)nb : T;
        if (n < 2 || f->nst < 2)
            return _IL2D_CMT_SERIAL;
        *team = n;
        return _IL2D_CMT_BLOCKS;
    }
    if (units < (size_t)T)
        return _IL2D_CMT_SERIAL; //! fewer bands or lanes than workers
    n = f->wl <= 0 ? _il2d_lanes_team(rn, T) : T; //! lanes: the team of their cut
    if (n < 2)
        return _IL2D_CMT_SERIAL;
    *team = n;
    return _IL2D_CMT_RANGES;
}
#ifndef VFFT_FLOAT
/*! Runs the turned prime pass on T threads, in its three phases. Returns 0, with nothing done,
 *  where fewer than two workers can run the plans, or the clones of the plan are too few. */
static int _il2d_tpc_cols_mt(const vfft_ilcol_t *c, const vfft_real *src, vfft_real *dst, size_t rn, int rev, int T)
{
    const size_t N = (size_t)c->N;
    int Tl;
    T = thread_pool_workers_for(T);
    Tl = _il2d_cols_lane_team(rn, T);                //! the workers of the plans: a lane each
    if (Tl < 2 || !c->tpcplan || c->tpcw_n < Tl - 1) //! the races run it before c->tpc is set
        return 0;
    _il2d_tpc_mt_phase(c, src, dst, rn, rev, 0, N, T);
    _il2d_tpc_mt_phase(c, src, dst, rn, rev, 1, rn, Tl);
    _il2d_tpc_mt_phase(c, src, dst, rn, rev, 2, N, T);
    return 1;
}
#endif
/*! The turned pass as a candidate at the thread count T of the plan: threaded above one thread,
 *  where the threaded pass can run, and serial otherwise. rev is the backward pass, the
 *  column pass of a C2R plan. */
static void _il2d_tpc_arm(const vfft_ilcol_t *c, const vfft_real *src, vfft_real *dst, size_t rn, int T, int rev)
{
    if (T > 1 && _il2d_tpc_cols_mt(c, src, dst, rn, rev, T))
        return;
    _il2d_tpc_cols_range(c, src, dst, rn, 0, rn, rev);
}
//! The context of the forward turned pass as a candidate of the race against the Rader chain.
typedef struct
{
    const vfft_ilcol_t *c;
    const vfft_real *src;
    vfft_real *dst;
    size_t rn;
    int T;
} _il2d_tpc_arm_ctx_t;
//! The candidate: the forward turned pass.
static void _il2d_tpc_arm_run(void *v)
{
    const _il2d_tpc_arm_ctx_t *a = (const _il2d_tpc_arm_ctx_t *)v;
    _il2d_tpc_arm(a->c, a->src, a->dst, a->rn, a->T, 0);
}

/*!
 * @brief The serial column pass by the descriptor alone, in both directions.
 *
 * A plan of rank 3 and above runs it on each column axis, and a real plan on its plane of
 * N2/2 + 1 columns. By the descriptor it is the natural pass, the turned prime pass, the
 * Bluestein, the banded walk or the plain walk. The bands hold no row pass here: the plan
 * that owns the rows runs them. The serial walk of the 2D complex plan, which folds the row
 * pass into the bands, is in il/il_execute.h.
 *
 * @param c        the descriptor
 * @param src      the source plane
 * @param dst      the destination plane
 * @param reverse  1 for the backward pass
 * @param stage    the staging area of the last stage of a natural chain; NULL stores that
 *                 stage at its natural stride
 */
static void _il2d_col_exec_st(const vfft_ilcol_t *c, const vfft_real *src,
                              vfft_real *dst, int reverse, vfft_real *stage)
{
    const size_t hp1 = c->rn;
    //! Natural order: the last stage is redirected. No bands: the create keeps wl at 0.
    if (c->nat)
    {
        _il2d_col_pass_nat(src, dst, c->N, hp1, hp1, c->nst, c->R,
                           c->L,
                           reverse ? c->b : c->f,
                           reverse ? c->tb : c->tf, reverse,
                           c->natperm, c->natscr, stage);
        return;
    }
    //! A prime axis: the turned pass.
    if (c->blu && c->tpc)
    {
        _il2d_tpc_cols_range(c, src, dst, hp1, 0, hp1, reverse);
        return;
    }
    /* A prime axis: the Bluestein over the plane. reverse is the inverse transform, with the
     * conjugated chirp and kernel. */
    if (c->blu)
    {
        _il2d_blu_cols(src, dst, c->N, hp1, c->blu, c->nst,
                       c->R, c->L, c->f, c->b,
                       c->tf, c->tb,
                       reverse ? c->bluchb : c->bluchf,
                       reverse ? c->blukb : c->blukf,
                       c->bluscr);
        return;
    }
    /* The banded walk. It changes the order of the loops and not the arithmetic, so the
     * values are those of the plain walk, bit for bit. Forward, the wide stages before the
     * cut run over the whole plane, and then every band of wl rows runs the stages from the
     * cut on. Backward, every band runs those stages in reverse, and the first of them moves
     * the band from the source to the destination; the wide stages then run in place there,
     * on the destination plane. */
    if (c->wl > 0)
    {
        const int cut = c->cut, nst = c->nst;
        const size_t wl = (size_t)c->wl;
        vfft_il2p_fn const *fns = reverse ? c->b : c->f;
        vfft_real *const *tabs = reverse ? c->tb : c->tf;
        size_t b0;
        if (!reverse)
        {
            if (cut > 0)
                _il2d_col_stages(src, dst, c->N, hp1, 0, cut,
                                 c->R, c->L, fns, tabs, 0);
            for (b0 = 0; b0 < (size_t)c->N; b0 += wl)
            {
                const vfft_real *bs = (cut > 0) ? dst + 2 * b0 * hp1
                                                : src + 2 * b0 * hp1;
                _il2d_col_stages(bs, dst + 2 * b0 * hp1, (int)wl, hp1,
                                 cut, nst, c->R, c->L, fns,
                                 tabs, 0);
            }
        }
        else
        {
            for (b0 = 0; b0 < (size_t)c->N; b0 += wl)
                _il2d_col_stages(src + 2 * b0 * hp1,
                                 dst + 2 * b0 * hp1, (int)wl, hp1, cut,
                                 nst, c->R, c->L, fns, tabs,
                                 1);
            if (cut > 0)
                _il2d_col_stages(dst, dst, c->N, hp1, 0, cut,
                                 c->R, c->L, fns, tabs, 1);
        }
        return;
    }
    _il2d_col_pass(src, dst, c->N, hp1, 0, c->nst, c->R,
                   c->L, reverse ? c->b : c->f,
                   reverse ? c->tb : c->tf, reverse);
}
//! The same, with the last stage of a natural chain at its natural stride.
static void _il2d_col_exec(const vfft_ilcol_t *c, const vfft_real *src,
                           vfft_real *dst, int reverse)
{
    _il2d_col_exec_st(c, src, dst, reverse, NULL);
}

/* The column pass of a 2D real plan, over its N2/2 + 1 columns. The execute and the races of
 * the create go through the same functions, so a race times what the execute runs. The rows
 * stay outside the column pass: forward, every row is done before the first stage; backward,
 * the rows follow the last stage.
 *
 * Declared here and defined later. The first three are in il/rank2/il2d_real_plan.h, which
 * vfft.c includes after this file: the pass of the column plan forward, the same for C2R,
 * and the C2R column pass in place on the caller's plane. The last one is below. */
static void _il2d_colx_fwd(struct vfft_plan_s *h, const vfft_real *src, vfft_real *dst);
static void _il2d_colx_bwd(struct vfft_plan_s *h, const vfft_real *src, vfft_real *dst);
static void _il2d_cxd_cols(struct vfft_plan_s *h, vfft_real *z);
static int _il2d_real_cols_mt(struct vfft_plan_s *h, const vfft_real *src, vfft_real *dst, int reverse, int T);
/*! The column pass of a real plan as the execute runs it; every race of the create comes
 *  through here too. Where the plan has a column plan (il/rank2/il2d_real_plan.h), that
 *  runs, and it threads by its own choice. Else the pass of the chain runs: threaded where
 *  the choice of the plan is threaded and the threaded walk can run, and serial otherwise. */
static void _il2d_real_cols(struct vfft_plan_s *h, const vfft_real *src,
                            vfft_real *dst, int reverse)
{
    //! The column plan of R2C: the pass at its stack alignment, the last stage in its raced form.
    if (!reverse && h->il2d_cx_on)
    {
        _il2d_colx_fwd(h, src, dst);
        return;
    }
    //! The column plan of C2R: the reversed chain, or the backward pass as one kernel call.
    if (reverse && h->il2d_cx_on)
    {
        _il2d_colx_bwd(h, src, dst);
        return;
    }
    if (h->il2d_col.colmt && h->nthreads > 1 && _il2d_real_cols_mt(h, src, dst, reverse, h->nthreads))
        return;
    _il2d_col_exec(&h->il2d_col, src, dst, reverse);
}

/*! The whole C2R as the execute runs it, for the execute and for every race that times it. The
 *  reversed column pass writes onto the caller's plane z (il2d_cip;
 *  vfft_policy_il2d_c2r_cols_inplace_ok in il/planning/policy_il.h) or onto the work plane,
 *  and the rows then go from there into y. In place, y is z. With il2d_cip, the spectrum
 *  of the caller in z is overwritten. */
static void _il2d_c2r_whole(struct vfft_plan_s *h, vfft_real *z, vfft_real *y)
{
    vfft_real *const l = h->il2d_cip ? z : h->il2d_rscr;
    _il2d_real_cols(h, z, l, /*reverse=*/1);
    _il2d_real_rows_bwd(h, l, y);
}

/* The threaded column pass of a real plan. It has two forms, and each only limits the loops
 * of the serial pass to the range of a worker: the arithmetic does not change, so the values
 * are those of the serial pass, bit for bit.
 *
 * Bands (wl > 0): the workers take separate sets of bands of wl rows, and run the stages
 * from the cut on. No line has to move between cores: a worker reads the rows that the row
 * pass has just written. The wide stages before the cut run before the bands (stage 0 spans
 * the whole plane), each of them split by its digits (below).
 *
 * Strips (wl == 0): the workers take separate ranges of columns, and run the whole chain. A
 * chain of one stage can be split in no other way (L[0] == N1: one block, and no rows to
 * cut), and it pays for every line that moves between cores, so it scales far less than the
 * bands. The bounds of a strip are not rounded to cache lines. A row of N2/2 + 1 complex
 * values is seldom a whole number of lines, so the start of a row moves against the lines
 * from row to row: rounding would not take the shared lines away, and on a narrow plane it
 * would leave fewer workers. */

//! The argument of one worker of the threaded column pass.
typedef struct
{
    const vfft_ilcol_t *c; //!< the plan's, or that of a candidate of the chain race
    int N1;
    vfft_real *stage;      //!< the staging area of the last stage; NULL: at its natural stride
    const vfft_real *src;
    vfft_real *dst;
    int reverse;
    size_t lo, hi;         //!< a range of bands, or of columns
    int strip;             //!< 1: strips; 0: bands
    int natleaf;           //!< 1: this call runs a range of blocks of the last stage
    int tid;               //!< the worker: its slot of the staging area
    int stk;               //!< the stack alignment of the column plan; >= 0: the aligned call
} _il2d_cmt_arg;
static vfft_real *_il2d_nat_stage_of(struct vfft_plan_s *h, int tid); //!< below
//! il/rank2/il2d_real_plan.h: the aligned call.
static inline void _il2d_rowx_call(void (*fn)(const void *, const vfft_real *, vfft_real *), const void *h,
                                   const vfft_real *s, vfft_real *d, int stk);

/* A wide stage split by its digits. The kernel of a stage walks the digits itself: for each
 * digit it moves its table on by the records of one digit, and its input and its output on
 * by one row. So a call that runs only the digits [d0, d0 + nd) differs in three arguments:
 * the base, moved on by d0 rows; the table, moved on by the records of d0 digits; and the
 * number of digits, nd. Digit d owns the rows b L + d + j D: whole rows, and separate rows
 * for separate digits. The lanes are untouched, and no new kernel is needed. So a stage that
 * spans the whole plane, the last serial part of a banded column pass, can run in parallel:
 * over its D digits. */

//! The argument of one worker of a stage split by its digits.
typedef struct
{
    const vfft_real *src;
    vfft_real *dst;
    size_t spitch, dpitch, cnt; //!< the row pitches of src and of dst, and the lanes
    int nrows, R, L;
    vfft_il2p_fn fn;
    const vfft_real *tab;
    size_t d0, nd;              //!< the first digit, and the number of digits
    int ahead;                  //!< 1 = the rows of the next digit are fetched ahead
} _il2d_dmt_arg;

//! Runs the digits [d0, d0 + nd) of one stage, in every block of the stage.
static void _il2d_dmt_tramp(void *v)
{
    _il2d_dmt_arg *a = (_il2d_dmt_arg *)v;
    const int D = a->L / a->R;
    int b;
    //! A Rader stage: the digits of this worker through its engine, whose tag is the table.
    if (!a->fn)
    {
        _il2d_rd0_hook((const void *)a->tab, a->src, a->spitch, a->dst, a->dpitch, 0, 0, a->cnt, a->d0, a->nd);
        return;
    }
    for (b = 0; b < a->nrows / a->L; b++)
    {
        if (a->spitch == a->dpitch && !a->ahead)
        {
            const size_t off =
                2 * ((size_t)b * a->L * a->spitch + a->d0 * a->spitch);
            a->fn(a->src + off, NULL, a->dst + off, NULL,
                  a->tab + a->d0 * (size_t)(a->R - 1) * VFFT_IL_T2CREC, NULL,
                  (size_t)D * a->spitch, a->spitch, (size_t)D * a->spitch,
                  a->nd, a->cnt);
        }
        else
        {
            /* Two pitches: the kernel moves its input and its output on by one pitch for each
             * digit: one call for each digit, as _il2d_col_stage_x does (il/rank2/il2d_cols.h).
             * So are the digits whose rows are fetched ahead. */
            size_t d;
            for (d = a->d0; d < a->d0 + a->nd; d++)
            {
                const size_t row = (size_t)b * a->L + d;
                if (a->ahead && d == a->d0)
                    _il2d_group_fetch(a->dst, a->dpitch, 0, a->cnt, row, (size_t)D, a->R, 1);
                if (a->ahead && d + 1 < a->d0 + a->nd)
                {
                    _il2d_group_fetch(a->src, a->spitch, 0, a->cnt, row + 1, (size_t)D, a->R, 0);
                    _il2d_group_fetch(a->dst, a->dpitch, 0, a->cnt, row + 1, (size_t)D, a->R, 1);
                }
                a->fn(a->src + 2 * row * a->spitch, NULL, a->dst + 2 * row * a->dpitch, NULL,
                      a->tab + d * (size_t)(a->R - 1) * VFFT_IL_T2CREC, NULL,
                      (size_t)D * a->spitch, a->spitch, (size_t)D * a->dpitch, 1, a->cnt);
            }
        }
    }
}

/*! Runs one stage with its digits split over T workers; src has the row pitch spitch, and dst
 *  dpitch. Returns 1 when it ran threaded, and 0 when the caller has to run the stage on one
 *  thread: the stage has fewer digits than workers, or no table. */
static int _il2d_stage_digits_mt_x(const vfft_real *src, size_t spitch, vfft_real *dst, size_t dpitch,
                                   int nrows, size_t cnt, int R, int L, vfft_il2p_fn fn,
                                   const vfft_real *tab, int T, int ahead)
{
    const size_t D = (size_t)(L / R), cx = 2 * sizeof(vfft_real);
    _il2d_dmt_arg a[THREAD_POOL_MAX_DISPATCH];
    int t;
    if (!tab || D < (size_t)T || T < 2)
        return 0; //! a stage of D == 1 has no table, and no digits to split
    ahead = ahead && vfft_policy_il2d_fetch_next(R, D * spitch * cx, spitch * cx, cnt * cx);
    for (t = 0; t < T; t++)
    {
        a[t].src = src;
        a[t].dst = dst;
        a[t].spitch = spitch;
        a[t].dpitch = dpitch;
        a[t].cnt = cnt;
        a[t].nrows = nrows;
        a[t].R = R;
        a[t].L = L;
        a[t].fn = fn;
        a[t].tab = tab;
        a[t].ahead = ahead;
        a[t].d0 = D * (size_t)t / (size_t)T;
        a[t].nd = D * (size_t)(t + 1) / (size_t)T - a[t].d0;
    }
    thread_pool_run(T, _il2d_dmt_tramp, a, sizeof a[0]); //! the caller runs a[0]
    return 1;
}
//! The same with one row pitch.
static int _il2d_stage_digits_mt(const vfft_real *src, vfft_real *dst,
                                 int nrows, size_t pitch, size_t cnt,
                                 int R, int L, vfft_il2p_fn fn,
                                 const vfft_real *tab, int T)
{
    return _il2d_stage_digits_mt_x(src, pitch, dst, pitch, nrows, cnt, R, L, fn, tab, T, /*ahead=*/0);
}

/*! The work of one worker of the threaded column pass. The trampoline enters it at the stack
 *  alignment of the column plan where the plan has one, every worker at the same alignment,
 *  as the serial pass is entered; else it calls it directly. */
static void _il2d_cmt_body(const void *v, const vfft_real *src, vfft_real *dst)
{
    const _il2d_cmt_arg *a = (const _il2d_cmt_arg *)v;
    const vfft_ilcol_t *c = a->c;
    const size_t hp1 = c->rn; //! the row pitch and the lanes of the plane
    vfft_il2p_fn const *fns = a->reverse ? c->b : c->f;
    vfft_real *const *tabs = a->reverse ? c->tb : c->tf;
    /* A natural chain by blocks: the last stage over the blocks [lo, hi). Forward, it goes
     * through the staging slot of this worker where the pass is staged, which gives the bits
     * of the stage at its natural stride: the same values in the same order. Backward, the
     * stage gathers at its stride: the column plan of C2R has no staged form, because the
     * gather costs little at the pitch of the plane. */
    if (a->natleaf)
    {
        const int nst = c->nst, Rl = c->R[nst - 1];
        _il2d_nat_leaf_range(src, dst, a->N1, hp1, hp1, Rl, fns[nst - 1], c->natperm, a->lo, a->hi, a->reverse,
                             a->stage ? _il2d_stage_slot(a->stage, a->tid, Rl, hp1) : NULL);
        return;
    }
    /* The tile (natural, natarm = 2): the sub-transforms [lo, hi) that the first stage
     * leaves, each of D0 = N1 / R0 rows of the scratch, which this worker alone touches.
     * Forward: the middle stages in place on the tile, then its blocks of the last stage,
     * from the scratch to the destination. Backward: its blocks of the last stage are
     * gathered from the source into the scratch, then the middle stages run in reverse, in
     * place. _il2d_cols_mt_desc runs the first stage across the plane before this (forward)
     * or after it (backward). */
    if (a->strip == 3)
    {
        const int nst = c->nst, R0 = c->R[0], Rl = c->R[nst - 1];
        const size_t D0 = (size_t)a->N1 / (size_t)R0;
        vfft_real *slot = a->stage ? _il2d_stage_slot(a->stage, a->tid, Rl, hp1) : NULL;
        size_t t;
        for (t = a->lo; t < a->hi; t++)
        {
            if (!a->reverse)
            {
                vfft_real *tile = (vfft_real *)src + 2 * t * D0 * hp1; //! the scratch: writable
                if (nst > 2)
                    _il2d_col_stages2(tile, tile, (int)D0, hp1, hp1, 1, nst - 1, c->R, c->L, fns, tabs, 0);
                _il2d_nat_leaf_range(src, dst, a->N1, hp1, hp1, Rl, fns[nst - 1], c->natperm, t * D0 / (size_t)Rl,
                                     (t + 1) * D0 / (size_t)Rl, 0, slot);
            }
            else
            {
                vfft_real *tile = dst + 2 * t * D0 * hp1;
                _il2d_nat_leaf_range(src, dst, a->N1, hp1, hp1, Rl, fns[nst - 1], c->natperm, t * D0 / (size_t)Rl,
                                     (t + 1) * D0 / (size_t)Rl, 1, slot);
                if (nst > 2)
                    _il2d_col_stages2(tile, tile, (int)D0, hp1, hp1, 1, nst - 1, c->R, c->L, fns, tabs, 1);
            }
        }
        return;
    }
    /* The strips (natarm = 1): the whole chain over the columns [lo, hi) of this worker, in
     * strips of msw columns (0: the whole range). A natural chain goes through the dense
     * scratch of the worker, whose pitch is the width of the strip: the chain then runs in
     * the L2, and the plane is read once and written once. A strip wider than that scratch
     * goes through the shared plane before the last stage. A scrambled chain goes through
     * the same scratch where the plan built one (the lane-major batches, _lm_sscr_build);
     * else a scrambled chain, or a chain of one stage, runs in place on the plane. */
    if (a->strip == 2)
    {
        const size_t sw = c->msw > 0 ? (size_t)c->msw : a->hi - a->lo;
        const int dense = c->nat && c->natdense && c->natsscr && a->tid < c->nnatsscr;
        size_t k;
        for (k = a->lo; k < a->hi; k += sw)
        {
            const size_t w = (k + sw < a->hi) ? sw : a->hi - k;
            if (!c->nat)
            {
                if (c->natdense && c->natsscr && a->tid < c->nnatsscr && w <= (size_t)c->natswcap)
                    _il2d_col_pass_scr_strip(src, dst, a->N1, hp1, k, w, c->nst, c->R, c->L, fns, tabs, a->reverse,
                                             c->natsscr[a->tid > 0 ? a->tid : 0]);
                else
                    _il2d_col_pass_range(src, dst, a->N1, hp1, k, k + w, c->nst, c->R, c->L, fns, tabs, a->reverse);
            }
            else if (dense && w <= (size_t)c->natswcap)
                _il2d_col_pass_nat_strip(src, dst, a->N1, hp1, k, w, c->nst, c->R, c->L, fns, tabs, a->reverse,
                                         c->natperm, c->natsscr[a->tid > 0 ? a->tid : 0], c->ahead, NULL);
            else
                _il2d_col_pass_nat_range(src, dst, a->N1, hp1, k, k + w, c->nst, c->R, c->L, fns, tabs, a->reverse,
                                         c->natperm, c->natscr,
                                         a->stage ? _il2d_stage_slot(a->stage, a->tid, c->R[c->nst - 1], hp1) : NULL);
        }
        return;
    }
    //! One range of columns for each worker: the window of a Bluestein, or the chain in place.
    if (a->strip)
    {
        if (c->blu)
        {
            _il2d_blu_cols_range(src, dst, a->N1, hp1, a->lo, a->hi,
                                 c->blu, c->nst, c->R, c->L, c->f, c->b, c->tf, c->tb,
                                 a->reverse ? c->bluchb : c->bluchf,
                                 a->reverse ? c->blukb : c->blukf,
                                 c->bluscr);
            return;
        }
        _il2d_col_pass_range(src, dst, a->N1, hp1, a->lo, a->hi,
                             c->nst, c->R, c->L, fns, tabs, a->reverse);
        return;
    }
    //! The bands [lo, hi): the stages from the cut on, band by band.
    {
        const size_t wl = (size_t)c->wl;
        size_t b;
        for (b = a->lo; b < a->hi; b++)
        {
            const size_t b0 = b * wl;
            const vfft_real *bs = src + 2 * b0 * hp1;
            _il2d_col_stages(bs, dst + 2 * b0 * hp1, (int)wl, hp1,
                             c->cut, c->nst, c->R, c->L, fns, tabs, a->reverse);
        }
    }
}
//! Enters the work of a worker, at the stack alignment of the column plan where it has one.
static void _il2d_cmt_tramp(void *v)
{
    _il2d_cmt_arg *a = (_il2d_cmt_arg *)v;
    if (a->stk >= 0)
        _il2d_rowx_call(_il2d_cmt_body, a, a->src, a->dst, a->stk);
    else
        _il2d_cmt_body(a, a->src, a->dst);
}

/*! Tells whether the tile can run (natarm = 2, _il2d_cols_mt_desc): a natural chain of two
 *  stages or more whose first stage is no Rader stage, on an axis with no Bluestein and no
 *  turned prime pass, with the plane before the last stage built. The lane-major batches
 *  race it, and the estimate names it, as the threaded form of such a pass. */
static inline int _il2d_col_tile_serves(const vfft_ilcol_t *c)
{
    return c->nat && c->nst >= 2 && !c->blu && !c->tpc && c->f[0] && c->b[0] && c->natscr;
}
//! The form and the chain of a built descriptor, as _il2d_cols_mt_kind reads them.
static inline void _il2d_cols_form_of(const vfft_ilcol_t *c, _il2d_cmt_form_t *f)
{
    f->natarm = c->natarm;
    f->nat = c->nat != 0;
    f->nst = c->nst;
    f->R0 = c->nst > 0 ? c->R[0] : 1;
    f->Rl = c->nst > 0 ? c->R[c->nst - 1] : 1;
    f->tile = _il2d_col_tile_serves(c);
    f->blu = c->blu != 0;
    f->tpc = c->tpc != 0;
    f->wl = c->wl;
}

/*!
 * @brief The threaded column pass by a descriptor.
 *
 * The descriptor is the plan's own (through _il2d_real_cols_mt), or that of a candidate of
 * the chain race on several threads (_il2d_arm_chain_mt), so that the race times the pass
 * that the plan will run. The form follows the descriptor: the turned prime pass; the strips
 * (natarm = 1); the tile (natarm = 2); a natural chain by stages and blocks; else the bands,
 * or one range of columns for each worker where the pass has no bands. Which of them runs,
 * and on how many workers, is _il2d_cols_mt_kind's answer, which the estimate asks too.
 *
 * @param c        the descriptor
 * @param N1       the rows
 * @param src      the source plane
 * @param dst      the destination plane
 * @param reverse  1 for the backward pass
 * @param T        the thread count of the plan
 * @param stage    the staging area of the last stage of a natural chain, T slots; NULL: the
 *                 stage stores at its natural stride
 * @param stk      the stack alignment of the column plan; -1: none
 * @return 1 when it ran threaded; 0 when the caller has to run the serial pass
 */
static int _il2d_cols_mt_desc(const vfft_ilcol_t *c, int N1, const vfft_real *src, vfft_real *dst, int reverse, int T,
                              vfft_real *stage, int stk)
{
    const size_t hp1 = c->rn; //! the row pitch and the lanes of the plane
    const int strip = (c->wl <= 0);
    size_t units = strip ? hp1 : ((size_t)N1 / (size_t)c->wl);
    _il2d_cmt_arg a[THREAD_POOL_MAX_DISPATCH];
    _il2d_cmt_form_t fm;
    int t, kind, team;
    /* T is the thread count that the plan holds. The pool bounds it by the workers that it has
     * now, and by the size of the argument array. */
    T = thread_pool_workers_for(T);
    _il2d_cols_form_of(c, &fm);
    kind = _il2d_cols_mt_kind(&fm, N1, hp1, T, &team);
    if (kind == _IL2D_CMT_SERIAL)
        return 0;
    if (kind == _IL2D_CMT_TPC)
        return _il2d_tpc_cols_mt(c, src, dst, hp1, reverse, T); //! the threaded turned pass
    /* The strips (natarm = 1): every worker runs the whole chain over its columns. For every
     * chain but a Bluestein axis, a turned prime axis and a natural chain of one stage. */
    if (kind == _IL2D_CMT_STRIPS)
    {
        const int Ts = team;
        for (t = 0; t < Ts; t++)
        {
            a[t].c = c;
            a[t].N1 = N1;
            a[t].stage = stage;
            a[t].src = src;
            a[t].dst = dst;
            a[t].reverse = reverse;
            a[t].strip = 2;
            a[t].natleaf = 0;
            a[t].tid = t;
            a[t].stk = stk;
            a[t].lo = _il2d_lanes_cut(hp1, Ts, t);
            a[t].hi = _il2d_lanes_cut(hp1, Ts, t + 1);
        }
        thread_pool_run(Ts, _il2d_cmt_tramp, a, sizeof a[0]); //! the caller runs a[0]
        return 1;
    }
    /* The tile (natarm = 2): the tile of the 2D complex plan (_il2d_c2c_mt) without its row
     * transform. The first stage runs across the plane, from the source into the scratch;
     * its digit is the row inside a sub-transform. Then every sub-transform, N1 / R0 rows of
     * the scratch, belongs to one worker: its middle stages and its blocks of the last
     * stage. Backward is the mirror. The plane crosses the cores once each way, where the
     * walk by stages crosses them at every stage: it is the threaded form of a long chain
     * over few lanes, as a lane-major batch of 8 has. */
    if (kind == _IL2D_CMT_TILE)
    {
        const int R0 = c->R[0];
        const int Tt = team;
        vfft_real *scr = c->natscr;
        {
            if (!reverse && !_il2d_stage_digits_mt(src, scr, N1, hp1, hp1, R0, c->L[0], c->f[0], c->tf[0], T))
                _il2d_col_stages(src, scr, N1, hp1, 0, 1, c->R, c->L, c->f, c->tf, 0);
            for (t = 0; t < Tt; t++)
            {
                a[t].c = c;
                a[t].N1 = N1;
                a[t].stage = stage;
                a[t].src = reverse ? src : scr;
                a[t].dst = reverse ? scr : dst;
                a[t].reverse = reverse;
                a[t].strip = 3;
                a[t].natleaf = 0;
                a[t].tid = t;
                a[t].stk = stk;
                a[t].lo = (size_t)R0 * (size_t)t / (size_t)Tt;
                a[t].hi = (size_t)R0 * (size_t)(t + 1) / (size_t)Tt;
            }
            thread_pool_run(Tt, _il2d_cmt_tramp, a, sizeof a[0]); //! the caller runs a[0]
            if (reverse && !_il2d_stage_digits_mt(scr, dst, N1, hp1, hp1, R0, c->L[0], c->b[0], c->tb[0], T))
                _il2d_col_stages(scr, dst, N1, hp1, 0, 1, c->R, c->L, c->b, c->tb, 0);
            return 1;
        }
    }
    if (kind == _IL2D_CMT_BLOCKS)
    {
        /* A natural chain by stages and blocks. Forward: the stages before the last one, each
         * split by its digits (stage 0 from the source into the scratch, the others in place
         * there), then the last stage by ranges of blocks, from the scratch to the
         * destination. Backward is the mirror: the blocks are gathered first, the stages run
         * in reverse after, and stage 0 goes from the scratch to the destination. There are
         * no bands here: the last stage moves rows across the bands. */
        const int Rl = c->R[c->nst - 1];
        const size_t nb = (size_t)N1 / (size_t)Rl;
        const int Tb = team;
        vfft_real *scr = c->natscr;
        int s;
        if (!reverse)
        {
            for (s = 0; s < c->nst - 1; s++)
            {
                const vfft_real *ssrc = (s == 0) ? src : scr;
                if (!_il2d_stage_digits_mt(ssrc, scr, N1, hp1, hp1,
                                           c->R[s], c->L[s],
                                           c->f[s], c->tf[s], T))
                    _il2d_col_stages(ssrc, scr, N1, hp1, s, s + 1,
                                     c->R, c->L, c->f,
                                     c->tf, 0);
            }
        }
        for (t = 0; t < Tb; t++)
        {
            a[t].c = c;
            a[t].N1 = N1;
            a[t].stage = stage;
            a[t].src = reverse ? src : scr;
            a[t].dst = reverse ? scr : dst;
            a[t].reverse = reverse;
            a[t].strip = 0;
            a[t].natleaf = 1;
            a[t].tid = t;
            a[t].stk = stk;
            a[t].lo = nb * (size_t)t / (size_t)Tb;
            a[t].hi = nb * (size_t)(t + 1) / (size_t)Tb;
        }
        thread_pool_run(Tb, _il2d_cmt_tramp, a, sizeof a[0]);
        if (reverse)
        {
            for (s = c->nst - 2; s >= 0; s--)
            {
                vfft_real *out = (s == 0) ? dst : scr;
                if (!_il2d_stage_digits_mt(scr, out, N1, hp1, hp1,
                                           c->R[s], c->L[s],
                                           c->b[s], c->tb[s], T))
                    _il2d_col_stages(scr, out, N1, hp1, s, s + 1,
                                     c->R, c->L, c->b,
                                     c->tb, 0);
            }
        }
        return 1;
    }
    //! The bands on all T workers, or the lanes on the team of the kind (_IL2D_CMT_RANGES).
    /* Forward, the wide stages before the cut are done before any band: the legs of stage 0
     * span the whole plane. Backward, they run after the bands, in reverse. */
    if (!strip && !reverse && c->cut > 0)
    {
        /* The digits of each wide stage are split over the workers: whole rows, the lanes
         * untouched. The stages keep their order, with one run of the pool for each: a run
         * and its wait cost far less than a stage at these sizes. A stage that cannot be
         * split (fewer digits than workers, or no table) runs on one thread. */
        int s;
        for (s = 0; s < c->cut; s++)
        {
            const vfft_real *ssrc = (s == 0) ? src : dst;
            if (!_il2d_stage_digits_mt(ssrc, dst, N1, hp1, hp1,
                                       c->R[s], c->L[s],
                                       c->f[s], c->tf[s], T))
                _il2d_col_stages(ssrc, dst, N1, hp1, s, s + 1,
                                 c->R, c->L, c->f,
                                 c->tf, 0);
        }
    }
    for (t = 0; t < team; t++)
    {
        a[t].c = c;
        a[t].N1 = N1;
        a[t].stage = stage;
        //! After the wide stages of a forward pass, the bands read the destination: in place.
        a[t].src = (!strip && !reverse && c->cut > 0) ? dst : src;
        a[t].dst = dst;
        a[t].reverse = reverse;
        a[t].strip = strip;
        a[t].natleaf = 0;
        a[t].tid = t;
        a[t].stk = stk;
        //! Lanes are cut by _il2d_lanes_cut, at whole cache lines or vectors; bands are whole rows.
        a[t].lo = strip ? _il2d_lanes_cut(units, team, t) : units * (size_t)t / (size_t)team;
        a[t].hi = strip ? _il2d_lanes_cut(units, team, t + 1) : units * (size_t)(t + 1) / (size_t)team;
    }
    thread_pool_run(team, _il2d_cmt_tramp, a, sizeof a[0]); //! the caller runs a[0]
    if (!strip && reverse && c->cut > 0)
    {
        /* Backward: the wide stages in reverse order, in place on the destination, each split
         * by its digits in the same way. */
        int s;
        for (s = c->cut - 1; s >= 0; s--)
            if (!_il2d_stage_digits_mt(dst, dst, N1, hp1, hp1,
                                       c->R[s], c->L[s],
                                       c->b[s], c->tb[s], T))
                _il2d_col_stages(dst, dst, N1, hp1, s, s + 1,
                                 c->R, c->L, c->b,
                                 c->tb, 0);
    }
    return 1;
}
/*! The threaded column pass of the plan: its descriptor, the stack alignment of its column
 *  plan and the staging of its last stage. It counts the pass for vfft_il2d_col_mt_passes().
 *  Returns 1 when it ran threaded. */
static int _il2d_real_cols_mt(struct vfft_plan_s *h, const vfft_real *src,
                              vfft_real *dst, int reverse, int T)
{
    const int stk = (h->il2d_cx_on && !h->il2d_cx_perk) ? h->il2d_cx_stk : -1;
    vfft_real *stage = (!reverse && h->il2d_cx_on && h->il2d_cx_st) ? _il2d_nat_stage_of(h, 0) : NULL;
    if (!_il2d_cols_mt_desc(&h->il2d_col, h->N, src, dst, reverse, T, stage, stk))
        return 0;
    _vfft_il2d_col_mt_count++; //! counted for vfft_il2d_col_mt_passes()
    return 1;
}

/* The threaded 2D complex plan. Unlike in a real plan, the row transform commutes with the
 * stages of the column pass: both are linear over the complex numbers. That is what lets the
 * complex walk fold the rows into its bands (tfuse), and what a real plan cannot do. So the
 * unit of work of a banded plan is a whole band: its stages from the cut on, and its rows.
 * The bands are split over the workers, and the folded part needs no join between a row
 * pass and a column pass, and moves no line between cores. Only the wide stages before the
 * cut need the split by digits. The row plan keeps state of its own while it runs, so worker
 * t > 0 runs its clone (il2d_roww[t-1]), which the build checks to be equivalent. Every form
 * only limits the loops of the serial walk: the values are those of that walk, bit for bit. */

//! Runs one row on the row plan of worker tid: the plan itself for worker 0, else its clone.
static void _il2d_row_exec_t(struct vfft_plan_s *h, int tid,
                             vfft_dir_t dir, vfft_real *row, size_t rn, size_t p)
{
    if (tid <= 0)
    {
        _il2d_row_exec(h, dir, row, rn, p);
        return;
    }
    //! A clone: the twiddle of a four-step goes around its call, as in _il2d_row_exec.
    {
        struct vfft_plan_s *c = h->il2d_roww[tid - 1];
        const vfft_real *tw = _il2d_fs_rec(h, rn, p);
        if (tw && dir == VFFT_FORWARD)
            _il2d_fs_twiddle(row, tw, h->il2d_fs_B, rn, 0);
        _vfft_exec6((vfft_plan)c, dir, row, NULL, row, NULL);
        if (tw && dir != VFFT_FORWARD)
            _il2d_fs_twiddle(row, tw, h->il2d_fs_B, rn, 1);
    }
}

/*! Returns the way the rows run, as the ro= token records it: 0 = one call of the row plan for
 *  each row; 2 = the row kernel over a run of rows; 3 = the two passes of the row plan, over
 *  one chunk of rows after another. */
static int _il2d_ro_of(const struct vfft_plan_s *h)
{
    return h->il2d_rowb2 ? 3 : h->il2d_rowb ? 2
                                            : 0;
}

#define VFFT_IL2D_RB2_CHUNK 64 //!< the most rows in a chunk: a worker's scratch is CHUNK x N2
/* The rows in a chunk of the two passes are raced, as the tile of ZTURN-T is. The candidates
 * are sizes of a chunk in KB: as many rows of N2 points as they hold, between 2 and CHUNK. The
 * choice is recorded as rbk= beside ro=3, and VFFT_IL2D_RB2_KB sets it by hand. */
static const int VFFT_IL2D_RB2_KB_LADDER[4] = {4, 8, 16, 32};
//! Returns the rows of a chunk of kb KB.
static size_t _il2d_rb2_rows(int kb, size_t rn)
{
    size_t r = (size_t)kb * 1024 / ((size_t)VFFT_CX_BYTES * rn);
    return r < 2 ? 2 : (r > VFFT_IL2D_RB2_CHUNK ? VFFT_IL2D_RB2_CHUNK : r);
}
//! The executor of a one-kernel 1D plan: defined in il/il_execute.h.
static int _k1x_mono(struct vfft_plan_s *h, vfft_dir_t dir, const vfft_real *zin, vfft_real *zout);
/*!
 * @brief Runs a run of rows on a row plan that is one kernel, by calling the kernel itself.
 *
 * In float the way through the plan costs as much as a short row (VFFT_POLICY_IL_ND_EXEC). A
 * kernel keeps nothing, so every worker runs the same one. ZCP and FCP have kernels for whole
 * transforms too, which the plan names as its direct entries.
 *
 * @return 1 when the rows ran; 0 when the row plan is not one kernel, and nothing ran
 */
static inline int _il2d_rows_mono(const struct vfft_plan_s *rp, vfft_dir_t dir, const vfft_real *in, size_t pin,
                                  vfft_real *out, size_t pout, size_t nrows)
{
    vfft_oop11_fn fn;
    size_t i;
    if (!VFFT_POLICY_IL_ND_EXEC || !rp)
        return 0;
    if ((rp->k1fcp && rp->k1fcp->whole[0]) || (rp->k1zcp && vfft_zcp_plan_entry(rp->k1zcp, 0)))
    {
        for (i = 0; i < nrows; i++)
            rp->k1_go[dir]((struct vfft_plan_s *)rp, dir, in + 2 * i * pin, out + 2 * i * pout);
        return 1;
    }
    if (rp->k1_exec != _k1x_mono)
        return 0;
    fn = (dir == VFFT_FORWARD) ? rp->k1_mono_ilf : rp->k1_mono_ilb;
    for (i = 0; i < nrows; i++)
        fn(in + 2 * i * pin, NULL, out + 2 * i * pout, NULL, NULL, NULL, 1, 0, 1, 0, 1);
    return 1;
}
/*! Returns the form of a stage kernel of a pair that loops over rows: the same body, with the
 *  loop over the rows inside the kernel (count = rows x Ls lanes, input pitch Gs, output
 *  pitch OGs). NULL where the kernel set has none; the row plan then cannot run as its two
 *  passes over chunks of rows. */
static vfft_il2p_fn _il2d_rowloop_twin(vfft_il2p_fn f)
{
    if (!f)
        return 0;
#ifdef VFFT_FLOAT
    return 0; //! the float library has no kernels that loop over rows
#else
#define T_(a, b)              \
    if (f == (vfft_il2p_fn)a) \
        return b;
    T_(VFFT_IL_SYM(radix4_z_n1t_fwd), VFFT_IL_SYM(radix4_z_n1tr_fwd))
    T_(VFFT_IL_SYM(radix8_z_n1t_fwd), VFFT_IL_SYM(radix8_z_n1tr_fwd))
    T_(VFFT_IL_SYM(radix16_z_n1t_fwd), VFFT_IL_SYM(radix16_z_n1tr_fwd))
    T_(VFFT_IL_SYM(radix4_z_t2_fwd), VFFT_IL_SYM(radix4_z_t2r_fwd))
    T_(VFFT_IL_SYM(radix8_z_t2_fwd), VFFT_IL_SYM(radix8_z_t2r_fwd))
    T_(VFFT_IL_SYM(radix16_z_t2_fwd), VFFT_IL_SYM(radix16_z_t2r_fwd))
    T_(VFFT_IL_SYM(radix4_z_t2t_bwd), VFFT_IL_SYM(radix4_z_t2tr_bwd))
    T_(VFFT_IL_SYM(radix8_z_t2t_bwd), VFFT_IL_SYM(radix8_z_t2tr_bwd))
    T_(VFFT_IL_SYM(radix16_z_t2t_bwd), VFFT_IL_SYM(radix16_z_t2tr_bwd))
    T_(VFFT_IL_SYM(radix4_z_n1_bwd), VFFT_IL_SYM(radix4_z_n1r_bwd))
    T_(VFFT_IL_SYM(radix8_z_n1_bwd), VFFT_IL_SYM(radix8_z_n1r_bwd))
    T_(VFFT_IL_SYM(radix16_z_n1_bwd), VFFT_IL_SYM(radix16_z_n1r_bwd))
    T_(VFFT_IL_SYM(radix8_z_n1ttan_fwd), VFFT_IL_SYM(radix8_z_n1trtan_fwd))
    T_(VFFT_IL_SYM(radix16_z_n1ttan_fwd), VFFT_IL_SYM(radix16_z_n1trtan_fwd))
    T_(VFFT_IL_SYM(radix8_z_t2tan_fwd), VFFT_IL_SYM(radix8_z_t2rtan_fwd))
    T_(VFFT_IL_SYM(radix16_z_t2tan_fwd), VFFT_IL_SYM(radix16_z_t2rtan_fwd))
    T_(VFFT_IL_SYM(radix8_z_t2ttan_bwd), VFFT_IL_SYM(radix8_z_t2trtan_bwd))
    T_(VFFT_IL_SYM(radix16_z_t2ttan_bwd), VFFT_IL_SYM(radix16_z_t2trtan_bwd))
    T_(VFFT_IL_SYM(radix8_z_n1tan_bwd), VFFT_IL_SYM(radix8_z_n1rtan_bwd))
    T_(VFFT_IL_SYM(radix16_z_n1tan_bwd), VFFT_IL_SYM(radix16_z_n1rtan_bwd))
#undef T_
    return 0;
#endif
}

static void _il2d_rows_exec2(struct vfft_plan_s *h, int tid, vfft_dir_t dir,
                             const vfft_real *in, size_t pin, vfft_real *out, size_t pout,
                             size_t rn, size_t p0, size_t pstep, size_t nrows);
/*!
 * @brief Runs the row pass over a run of rows, in place.
 *
 * Every loop over rows of the 2D complex plan comes through here: the serial walks, the last
 * stage of a natural chain, the threaded workers and the band of a four-step. So every form
 * runs its rows in the same way, and the row kernel, which keeps no state, gives the same
 * bits on any thread.
 *
 * With the row kernel (il2d_rowb), the run is one kernel call: lane k is row k, the rows side
 * by side in a vector, and no call for each row. With the two passes (il2d_rowb2), it is two
 * calls for each chunk. Else it is a loop over the rows on the row plan, or on the clone of
 * worker tid. In the child plan of a four-step, the twiddle goes on every row around the
 * run, as _il2d_row_exec puts it: before the transform forward, and after it, conjugated,
 * backward.
 *
 * @param h      the plan
 * @param tid    the worker: 0 runs the row plan, and t > 0 its clone
 * @param dir    the direction
 * @param base   the first row
 * @param rn     the length of a row, in complex values
 * @param pitch  the row pitch, in complex values
 * @param p0     the position of the first row in the plane, for the twiddle of a four-step
 * @param pstep  the step of that position from one row to the next
 * @param nrows  the rows
 */
static void _il2d_rows_exec(struct vfft_plan_s *h, int tid, vfft_dir_t dir,
                            vfft_real *base, size_t rn, size_t pitch,
                            size_t p0, size_t pstep, size_t nrows)
{
    _il2d_rows_exec2(h, tid, dir, base, pitch, base, pitch, rn, p0, pstep, nrows);
}
/*! The same run of rows from `in`, at the row pitch pin, to `out`, at the row pitch pout: the
 *  rows are then the move, as in the skewed form and in the rows-first walk. The row kernel
 *  and the two passes read and write at their own pitches. The loop over the rows runs the
 *  out-of-place 1D plan (il2d_csk_row) when in is not out, and the row plan in place
 *  otherwise. The twiddle of a four-step goes on the rows in `out`. Forward it comes before the
 *  transform, so the run has to be in place. Backward it follows the transform, so the row
 *  kernel and the two passes may move the rows (_il2d_fs_rows_bwd). */
static void _il2d_rows_exec2(struct vfft_plan_s *h, int tid, vfft_dir_t dir,
                             const vfft_real *in, size_t pin, vfft_real *out, size_t pout,
                             size_t rn, size_t p0, size_t pstep, size_t nrows)
{
    size_t i;
    const int inplace = (in == out);
    vfft_real *base = out;
    const size_t pitch = pout;
    /* The two passes of the row plan. For each chunk, the first pass goes from the rows into
     * the scratch of the worker, whose rows have the pitch rn, and the second from the
     * scratch to the rows; backward, the two backward kernels go the same way. The twiddle of
     * a four-step goes on every row around the run, as with the row kernel. */
    if (h->il2d_rowb2)
    {
        const vfft_il2p_plan_t *p = h->il2d_rowb2_p;
        const size_t R1 = (size_t)p->R1, R2 = (size_t)p->R2;
        vfft_real *scr = h->il2d_rowb2_scr + (size_t)(tid > 0 ? tid : 0) * 2 * (size_t)VFFT_IL2D_RB2_CHUNK * rn;
        const int fwd = (dir == VFFT_FORWARD);
        /* The rows in a chunk were raced (rbk=): a chunk that does not fit the L1 loses to one
         * call of the row plan for each row. */
        const size_t ch = h->il2d_rowb2_ch > 0 ? (size_t)h->il2d_rowb2_ch : 2;
        size_t i0;
        if (h->il2d_fs_tw && fwd)
            for (i = 0; i < nrows; i++)
            {
                const vfft_real *tw = _il2d_fs_rec(h, rn, p0 + i * pstep);
                if (tw)
                    _il2d_fs_twiddle(base + 2 * i * pitch, tw, h->il2d_fs_B, rn, 0);
            }
        for (i0 = 0; i0 < nrows; i0 += ch)
        {
            const size_t n = (nrows - i0 < ch) ? nrows - i0 : ch;
            const vfft_real *bi = in + 2 * i0 * pin;
            vfft_real *b = base + 2 * i0 * pitch;
            if (fwd)
            {
                h->il2d_rowb2_leaf_f(bi, NULL, scr, NULL, NULL, NULL, R1, pin, R2, rn, n * R1);
                h->il2d_rowb2_mid_f(scr, NULL, b, NULL, p->tw, NULL, R2, rn, R2, pitch, n * R2);
            }
            else
            {
                h->il2d_rowb2_t2t_b(bi, NULL, scr, NULL, p->twb, NULL, R2, pin, R1, rn, n * R2);
                h->il2d_rowb2_n1_b(scr, NULL, b, NULL, NULL, NULL, R1, rn, R1, pitch, n * R1);
            }
        }
        if (h->il2d_fs_tw && !fwd)
            for (i = 0; i < nrows; i++)
            {
                const vfft_real *tw = _il2d_fs_rec(h, rn, p0 + i * pstep);
                if (tw)
                    _il2d_fs_twiddle(base + 2 * i * pitch, tw, h->il2d_fs_B, rn, 1);
            }
        return;
    }
    //! The row kernel: one call over the run.
    if (h->il2d_rowb)
    {
        const int fwd = (dir == VFFT_FORWARD);
        if (h->il2d_fs_tw && fwd)
            for (i = 0; i < nrows; i++)
            {
                const vfft_real *tw = _il2d_fs_rec(h, rn, p0 + i * pstep);
                if (tw)
                    _il2d_fs_twiddle(base + 2 * i * pitch, tw, h->il2d_fs_B, rn, 0);
            }
        (fwd ? h->il2d_rowb_f : h->il2d_rowb_b)(in, NULL, base, NULL, NULL, NULL,
                                                1, pin, 1, pitch, nrows);
        if (h->il2d_fs_tw && !fwd)
            for (i = 0; i < nrows; i++)
            {
                const vfft_real *tw = _il2d_fs_rec(h, rn, p0 + i * pstep);
                if (tw)
                    _il2d_fs_twiddle(base + 2 * i * pitch, tw, h->il2d_fs_B, rn, 1);
            }
        return;
    }
    //! A row plan that is one kernel: the loop over the kernel, where the policy has it.
    if (!h->il2d_fs_tw && _il2d_rows_mono(inplace ? h->il2d_row : h->il2d_csk_row, dir, in, pin, base, pitch, nrows))
        return;
    /* A call for each row, from another plane: the out-of-place 1D plan of N2. Worker t > 0
     * runs its clone, in the threaded skewed form. */
    if (!inplace)
    {
        struct vfft_plan_s *rp = (tid > 0) ? h->il2d_cskw[tid - 1] : h->il2d_csk_row;
        for (i = 0; i < nrows; i++)
            _vfft_exec6((vfft_plan)rp, dir, (vfft_real *)(in + 2 * i * pin), NULL, base + 2 * i * pitch, NULL);
        return;
    }
    //! A call for each row, in place: the row plan, or the clone of the worker.
    for (i = 0; i < nrows; i++)
        _il2d_row_exec_t(h, tid, dir, base + 2 * i * pitch, rn, p0 + i * pstep);
}
/*!
 * @brief Runs the rows [lo, hi) of a threaded row pass, from a plane to the destination plane.
 *
 * The column pass before it left the lines of these rows in the caches of the other workers.
 * With a call of the row plan for each row, the lines of the next row are fetched while one
 * runs (vfft_policy_il2d_fetch_row): those of the destination for writing, and those of
 * another source for reading. The row kernel and the two passes take many rows in one call; in
 * the float library the row kernel, where the row has one, takes a few rows in a call, and the
 * lines of the next ones are fetched in the same way.
 *
 * @param h     the plan
 * @param tid   the worker: 0 runs the row plan, and t > 0 its clone
 * @param dir   the direction
 * @param in    the source plane; equal to `out` in place
 * @param pin   the row pitch of `in`, in complex values
 * @param out   the destination plane, at the row pitch N2
 * @param lo    the first row
 * @param hi    the row after the last one
 */
static void _il2d_rows_mt(struct vfft_plan_s *h, int tid, vfft_dir_t dir, const vfft_real *in, size_t pin,
                          vfft_real *out, size_t lo, size_t hi)
{
    const size_t rn = (size_t)h->N2;
    const int ahead = h->il2d_col.ahead && (!h->il2d_rowb || VFFT_POLICY_IL_ND_EXEC) && !h->il2d_rowb2 &&
                      vfft_policy_il2d_fetch_row(2 * rn * sizeof(vfft_real), in != out);
    size_t r;
    if (ahead && h->il2d_rowb)
    {
        const size_t u = vfft_policy_il2d_fetch_rows(2 * rn * sizeof(vfft_real)); //!< the rows of one call
        size_t i;
        for (r = lo; r < hi; r += u)
        {
            const size_t n = hi - r < u ? hi - r : u, m = hi - r - n < u ? hi - r - n : u;
            for (i = 0; r == lo && i < n; i++)
                _il2d_lines_fetch(out + 2 * (r + i) * rn, 2 * rn, 1);
            for (i = 0; i < m; i++)
            {
                if (in != out)
                    _il2d_lines_fetch(in + 2 * (r + n + i) * pin, 2 * rn, 0);
                _il2d_lines_fetch(out + 2 * (r + n + i) * rn, 2 * rn, 1);
            }
            _il2d_rows_exec2(h, tid, dir, in + 2 * r * pin, pin, out + 2 * r * rn, rn, rn, r, 1, n);
        }
        return;
    }
    if (!ahead)
    {
        _il2d_rows_exec2(h, tid, dir, in + 2 * lo * pin, pin, out + 2 * lo * rn, rn, rn, lo, 1, hi - lo);
        return;
    }
    for (r = lo; r < hi; r++)
    {
        if (r == lo)
            _il2d_lines_fetch(out + 2 * r * rn, 2 * rn, 1);
        if (r + 1 < hi)
        {
            if (in != out)
                _il2d_lines_fetch(in + 2 * (r + 1) * pin, 2 * rn, 0);
            _il2d_lines_fetch(out + 2 * (r + 1) * rn, 2 * rn, 1);
        }
        _il2d_rows_exec2(h, tid, dir, in + 2 * r * pin, pin, out + 2 * r * rn, rn, rn, r, 1, 1);
    }
}
/*!
 * @brief Runs rows of the backward of a four-step, from the source plane to the destination.
 *
 * The conjugated twiddle between the two passes goes on the transformed rows, so these rows
 * come before every column stage. Out of place they are the first pass over the plane, and so
 * they are the move. The row kernel and the two passes read one plane and write the other. The
 * row plan runs in place, so the loop over the rows moves each row just before its transform,
 * which then finds it in the cache. A copy of the whole plane ahead of the rows would be one
 * more pass over the memory, on one thread.
 *
 * @param h    the child plan of the four-step
 * @param tid  the worker: 0 runs the row plan, and t > 0 its clone
 * @param src  the source plane
 * @param dst  the destination plane; equal to src in place
 * @param rn   the length of a row, and the row pitch of both planes, in complex values
 * @param lo   the first row
 * @param hi   the row after the last one
 */
static void _il2d_fs_rows_bwd(struct vfft_plan_s *h, int tid, const vfft_real *src, vfft_real *dst,
                              size_t rn, size_t lo, size_t hi)
{
    size_t r;
    if (src == dst || h->il2d_rowb || h->il2d_rowb2)
    {
        _il2d_rows_exec2(h, tid, VFFT_BACKWARD, src + 2 * lo * rn, rn, dst + 2 * lo * rn, rn, rn, lo, 1, hi - lo);
        return;
    }
    for (r = lo; r < hi; r++)
    {
        memcpy(dst + 2 * r * rn, src + 2 * r * rn, 2 * rn * sizeof(vfft_real));
        _il2d_row_exec_t(h, tid, VFFT_BACKWARD, dst + 2 * r * rn, rn, r);
    }
}

/* The row pitch of the scratch of the skewed form, in complex values: N2 + 8, so that the R
 * output streams of the column stage never lie a multiple of 4 KB apart. */
#define VFFT_IL2D_CSK_PITCH(N2) ((size_t)(N2) + 8)
/*! Runs the skewed form: the one column stage goes from the plane, with legs N2 apart, into
 *  the scratch, with legs N2 + 8 apart, and the rows go from the scratch into the
 *  destination: the rows are the move. It serves both directions, because the two passes
 *  commute, and both placements, because the plane is read whole before the rows write it. */
static void _il2d_csk_exec(struct vfft_plan_s *h, vfft_dir_t dir, const vfft_real *sre, vfft_real *dre)
{
    const size_t N1 = (size_t)h->N, rn = (size_t)h->N2, P = VFFT_IL2D_CSK_PITCH(rn);
    const int fwd = (dir == VFFT_FORWARD);
    vfft_real *T = h->il2d_csk_scr;
    (fwd ? h->il2d_csk_f : h->il2d_csk_b)(sre, NULL, T, NULL, NULL, NULL, rn, 0, P, 0, rn);
    _il2d_rows_exec2(h, 0, dir, T, P, dre, rn, rn, 0, 1, N1);
}

/*! Runs the rows-first walk (il2d_rfw; vfft_policy_il2d_rowsfirst_widths in
 *  il/planning/policy_il.h). The rows go from the source into the destination: the rows are
 *  the move, and a plan in place runs them where they are. Then the natural column chain
 *  runs in place on the destination, one strip of il2d_rfw columns after another, through
 *  the dense scratch of a strip. It is the walk of the threaded strips
 *  (_il2d_col_pass_nat_strip) with the destination as its source, which works because a
 *  strip is read whole into the scratch before any row of it is written. It serves both
 *  directions: the passes commute. One thread only: the scratch is one block. */
static void _il2d_rfw_exec(struct vfft_plan_s *h, vfft_dir_t dir, const vfft_real *sre, vfft_real *dre)
{
    const vfft_ilcol_t *c = &h->il2d_col;
    const size_t rn = (size_t)h->N2, w = (size_t)h->il2d_rfw;
    const int fwd = (dir == VFFT_FORWARD);
    size_t k;
    _il2d_rows_exec2(h, 0, dir, sre, rn, dre, rn, rn, 0, 1, (size_t)h->N);
    for (k = 0; k < rn; k += w)
        _il2d_col_pass_nat_strip(dre, dre, c->N, rn, k, (rn - k < w) ? rn - k : w, c->nst, c->R, c->L,
                                 fwd ? c->f : c->b, fwd ? c->tf : c->tb, !fwd, c->natperm, c->natsscr[0], /*ahead=*/0, NULL);
}
/*! Tells whether the plan can run that walk: complex, on one thread, with a natural chain of
 *  two stages or more, no Bluestein axis, neither the turned form nor the skewed form, and a
 *  way to move its rows: in place; or, out of place, by the row kernel, by the two passes or
 *  by the out-of-place row plan. */
static int _il2d_rfw_ok(const struct vfft_plan_s *h)
{
    return h->transform == VFFT_C2C && h->nthreads <= 1 && h->il2d_row && h->il2d_col.nat && h->il2d_col.nst >= 2 &&
           h->il2d_col.natperm && !h->il2d_col.blu && !h->il2d_turn && !h->il2d_csk &&
           (h->placement == VFFT_INPLACE || h->il2d_rowb || h->il2d_rowb2 || h->il2d_csk_row);
}

/* The row pitch of the scratch of the turned form, in complex values: N1 + 8, so that the N2
 * column streams never lie a multiple of 4 KB apart. At a pitch of N1, for every N1 from 256
 * up, the streams would all meet in one set of the L1 data cache, and the gain of the form
 * would fall to nothing as N2 grows. */
#define VFFT_IL2D_TURN_PITCH(N1) ((size_t)(N1) + 8)
/*! The turn back of the turned form, over the rows [ra, rb) of the destination: the scratch T
 *  of N2 x N1, whose row c is column c of the plane, goes into the plane dst of N1 x N2. It
 *  moves blocks of 2 x 2 complex values by one permute of 128-bit lanes; at 512 bits,
 *  blocks of 4 x 4 first (_il2d_turn4). The rows go in blocks, so that a block of rows of
 *  dst stays in the L1 while every pair of columns lands in it: N2 is small where this form
 *  wins, and a short row of dst would else be fetched again for every pair of columns. An
 *  odd N1 or N2 is finished value by value. */
static void _il2d_turn_back_range(const vfft_real *T, size_t P, vfft_real *dst, size_t N2, size_t ra, size_t rb)
{
    const size_t RB = 256;
    size_t r0, c, r;
    for (r0 = ra; r0 < rb; r0 += RB)
    {
        const size_t r1 = (r0 + RB < rb) ? r0 + RB : rb;
        c = 0;
#ifdef VFFT_IL2D_TURN4
        //! Four columns in a step, at 512 bits; the rows left over go value by value.
        for (; c + 4 <= N2; c += 4)
        {
            const vfft_real *t0 = T + 2 * (c * P), *t1 = T + 2 * ((c + 1) * P), *t2 = T + 2 * ((c + 2) * P),
                            *t3 = T + 2 * ((c + 3) * P);
            for (r = r0; r + 4 <= r1; r += 4)
            {
                __m512d o0, o1, o2, o3;
                _il2d_turn4(_mm512_loadu_pd(t0 + 2 * r), _mm512_loadu_pd(t1 + 2 * r), _mm512_loadu_pd(t2 + 2 * r),
                            _mm512_loadu_pd(t3 + 2 * r), &o0, &o1, &o2, &o3);
                _mm512_storeu_pd(dst + 2 * (r * N2 + c), o0);
                _mm512_storeu_pd(dst + 2 * ((r + 1) * N2 + c), o1);
                _mm512_storeu_pd(dst + 2 * ((r + 2) * N2 + c), o2);
                _mm512_storeu_pd(dst + 2 * ((r + 3) * N2 + c), o3);
            }
            for (; r < r1; r++)
            {
                _mm_storeu_pd(dst + 2 * (r * N2 + c), _mm_loadu_pd(t0 + 2 * r));
                _mm_storeu_pd(dst + 2 * (r * N2 + c + 1), _mm_loadu_pd(t1 + 2 * r));
                _mm_storeu_pd(dst + 2 * (r * N2 + c + 2), _mm_loadu_pd(t2 + 2 * r));
                _mm_storeu_pd(dst + 2 * (r * N2 + c + 3), _mm_loadu_pd(t3 + 2 * r));
            }
        }
#endif
        for (; c + 2 <= N2; c += 2)
        {
            const vfft_real *ta = T + 2 * (c * P), *tb = T + 2 * ((c + 1) * P);
            for (r = r0; r + 2 <= r1; r += 2)
            {
#ifdef VFFT_FLOAT
                {
                    //! The turn back: to the rows r and r + 1, at the columns c and c + 1.
                    float tmp[8];
                    vfftf__turn2(tmp, tmp + 4, ta + 2 * r, tb + 2 * r);
                    vfftf__cx1(dst + 2 * (r * N2 + c), tmp);
                    vfftf__cx1(dst + 2 * (r * N2 + c + 1), tmp + 2);
                    vfftf__cx1(dst + 2 * ((r + 1) * N2 + c), tmp + 4);
                    vfftf__cx1(dst + 2 * ((r + 1) * N2 + c + 1), tmp + 6);
                }
#else
                const __m256d a = _mm256_loadu_pd(ta + 2 * r), b = _mm256_loadu_pd(tb + 2 * r);
                _mm256_storeu_pd(dst + 2 * (r * N2 + c), _mm256_permute2f128_pd(a, b, 0x20));
                _mm256_storeu_pd(dst + 2 * ((r + 1) * N2 + c), _mm256_permute2f128_pd(a, b, 0x31));
#endif
            }
            if (r < r1)
            {
#ifdef VFFT_FLOAT
                vfftf__cx1(dst + 2 * (r * N2 + c), ta + 2 * r);
                vfftf__cx1(dst + 2 * (r * N2 + c + 1), tb + 2 * r);
#else
                _mm_storeu_pd(dst + 2 * (r * N2 + c), _mm_loadu_pd(ta + 2 * r));
                _mm_storeu_pd(dst + 2 * (r * N2 + c + 1), _mm_loadu_pd(tb + 2 * r));
#endif
            }
        }
        if (c < N2)
        {
            const vfft_real *ta = T + 2 * (c * P);
            for (r = r0; r < r1; r++)
#ifdef VFFT_FLOAT
                vfftf__cx1(dst + 2 * (r * N2 + c), ta + 2 * r);
#else
                _mm_storeu_pd(dst + 2 * (r * N2 + c), _mm_loadu_pd(ta + 2 * r));
#endif
        }
    }
}
//! The turn back over the whole plane.
static void _il2d_turn_back(const vfft_real *T, size_t P, vfft_real *dst, size_t N1, size_t N2)
{
    _il2d_turn_back_range(T, P, dst, N2, 0, N1);
}

/*! Runs the turned form. The rows go through the row kernel that stores its results turned
 *  (leg l of row k lands at T[l][k]: Ls = 1, Gs = N2, OLs = the pitch P of the scratch,
 *  OGs = 1); the N2 columns then run as rows of T, through the in-place 1D plan of N1; and
 *  the scratch is turned back. It serves both directions, because the two passes commute.
 *  It serves both placements too: T is the plan's own, and the whole plane is read before
 *  any row of the destination is written. */
static void _il2d_turn_exec(struct vfft_plan_s *h, vfft_dir_t dir, const vfft_real *sre, vfft_real *dre)
{
    const size_t N1 = (size_t)h->N, rn = (size_t)h->N2, P = VFFT_IL2D_TURN_PITCH(N1);
    vfft_real *T = h->il2d_turn_scr;
    size_t c;
    (dir == VFFT_FORWARD ? h->il2d_rowt_f : h->il2d_rowt_b)(sre, NULL, T, NULL, NULL, NULL, 1, rn, P, 1, N1);
    for (c = 0; c < rn; c++)
        _vfft_exec6((vfft_plan)h->il2d_turn_plan, dir, T + 2 * c * P, NULL, T + 2 * c * P, NULL);
    _il2d_turn_back(T, P, dre, N1, rn);
}

/*! Returns the staging slot of worker tid, or NULL when the plan has no staging area. Every
 *  natural plan has one, with a slot for each thread (il/rank2/fft2d_create_il.h). */
static vfft_real *_il2d_nat_stage_buf(struct vfft_plan_s *h, int tid)
{
    const int Rl = h->il2d_col.R[h->il2d_col.nst - 1];
    return h->il2d_col.natstage ? _il2d_stage_slot(h->il2d_col.natstage, tid, Rl, h->il2d_col.rn) : NULL;
}
/*! Returns the staging slot of the forward last stage: the slot of the worker where the plan
 *  chose the staged form (natst, recorded as nls=, raced at create against the stage at its
 *  natural stride), and NULL where the stage stores at its natural stride. */
static vfft_real *_il2d_nat_stage_of(struct vfft_plan_s *h, int tid)
{
    return h->il2d_col.natst ? _il2d_nat_stage_buf(h, tid) : NULL;
}
/*!
 * @brief Tells whether the backward transform of a natural plan runs through the walk of the
 *        forward.
 *
 * Why. The inverse DFT along the column axis is the forward DFT with its output index
 * negated. So a natural backward can run the walk of the forward: the wide stages with the
 * forward kernels and tables, the bands, and the forward last stage through the staging,
 * with the backward row transform folded in after it, as the forward folds its rows in. The
 * staging then writes natural row i to row (N1 - i) mod N1 (_il2d_nat_stage_out_rev). The
 * memory pattern is that of the forward. The other backward, the mirrored walk, gathers the
 * rows first, runs the stages in reverse with the backward kernels, and runs the rows last,
 * as a sweep of its own over the plane: it costs a good deal more than the forward with the
 * same chain.
 *
 * It holds wherever the last stage can be staged: on the serial walks, banded or not, in the
 * threaded form by blocks, and in the tile. They apply the same kernels at the same points,
 * so the threaded forms keep the bits of the serial walk. It does not hold for the strips: a
 * strip cannot hold whole rows, so that form, and the serial run of such a plan, keep the
 * mirrored walk. Nor does it hold for the child plan of a four-step, whose backward twiddle
 * wants the rows before every column stage.
 *
 * The backward takes the staging area wherever the plan has one, whatever the plan chose
 * between the staged last stage and the stage at its natural stride (natst): that choice
 * was measured for the forward, and every natural plan has the buffer.
 */
static int _il2d_nat_bwd_fused(struct vfft_plan_s *h)
{
    return h->il2d_col.nat && h->il2d_col.nst >= 2 && h->il2d_col.natarm != 1 && !h->il2d_fs_tw &&
           _il2d_nat_stage_buf(h, 0) != NULL;
}
/*!
 * @brief Runs the last stage of a natural chain over the blocks [blo, bhi), through the
 *        staging slot of worker tid, with the rows of each block folded in or not.
 *
 * With fuse, the rows of a block run inside, after the stage. Forward: the rows of the block
 * are finished in the staging, and stored to their natural rows. Backward with fuse, which
 * is the backward through the walk of the forward: the forward last stage from the scratch
 * plane, the backward rows, and the block stored to the rows (N1 - i) mod N1. Backward
 * without fuse is the gather of the mirrored walk: from the natural rows into the scratch
 * plane, with no rows.
 *
 * @param h     the plan
 * @param tid   the worker
 * @param dir   the direction
 * @param from  the plane before the last stage; for the mirrored gather, the natural plane
 * @param to    the destination; for the mirrored gather, the plane before the last stage
 * @param blo   the first block
 * @param bhi   one past the last block
 * @param fuse  1 runs the rows of each block inside
 * @param sp    the row pitch of the plane before the last stage, as the walk of the caller
 *              lays it, and of the staging here: rn, or the natural pass's own pitch
 *              (VFFT_IL2D_NAT_PITCH in il/rank2/il2d_col.h)
 * @return 1 when the rows ran inside; 0 when the caller has to run them
 */
static int _il2d_nat_leaf_blocks(struct vfft_plan_s *h, int tid, vfft_dir_t dir,
                                 const vfft_real *from, vfft_real *to, size_t blo, size_t bhi, int fuse, size_t sp)
{
    const int nst = h->il2d_col.nst, Rl = h->il2d_col.R[nst - 1];
    const size_t rn = h->il2d_col.rn, nstride_rows = (size_t)(h->N / Rl);
    const int fwd = (dir == VFFT_FORWARD);
    vfft_il2p_fn fn = fwd ? h->il2d_col.f[nst - 1] : h->il2d_col.b[nst - 1];
    //! Forward, the staging follows the plan's choice; a folded backward takes any that exists.
    vfft_real *stage = (!fwd && fuse) ? _il2d_nat_stage_buf(h, tid) : _il2d_nat_stage_of(h, tid);
    /* In the threaded tile, the natural rows that a block is stored to are fetched for writing
     * while the last stage and the rows of the block run: other workers used their lines last.
     * Not where a worker has one tile only: the rows next to these are then the ones that the
     * other workers write at that moment, and the hardware prefetcher, which runs on past the
     * end of a row, takes lines away from them. */
    const int own = h->il2d_col.ahead && h->il2d_col.natarm == 2 && h->il2d_col.R[0] > h->nthreads && h->il2d_rows_cached &&
                    vfft_policy_il2d_fetch_next(Rl, 2 * nstride_rows * rn * sizeof(vfft_real), /*next=*/64, 2 * rn * sizeof(vfft_real));
    size_t b;
    //! No staging, or no rows inside: the stage at its natural stride; forward, its rows after it.
    if (!stage || !fuse)
    {
        _il2d_nat_leaf_range(from, to, h->N, rn, sp, Rl, fn, h->il2d_col.natperm, blo, bhi, !fwd, stage);
        if (fwd && fuse)
        {
            for (b = blo; b < bhi; b++)
            {
                const size_t r0 = (size_t)h->il2d_col.natperm[b * (size_t)Rl];
                _il2d_rows_exec(h, tid, dir, to + 2 * r0 * rn, rn, nstride_rows * rn, r0, nstride_rows, (size_t)Rl);
            }
            return 1;
        }
        return 0;
    }
    /* The backward through the walk of the forward: the forward last stage from the scratch
     * plane into the staging, the backward rows there, and the block to the rows
     * (N1 - i) mod N1. */
    if (!fwd)
    {
        vfft_il2p_fn ff = h->il2d_col.f[nst - 1];
        for (b = blo; b < bhi; b++)
        {
            const size_t coff = 2 * b * (size_t)Rl * sp;
            const size_t nrow0 = (size_t)h->il2d_col.natperm[b * (size_t)Rl];
            int r;
            for (r = 0; own && r < Rl; r++)
                _il2d_lines_fetch(to + 2 * (((size_t)h->N - nrow0 - (size_t)r * nstride_rows) % (size_t)h->N) * rn, 2 * rn, 1);
            ff(from + coff, NULL, stage, NULL, NULL, NULL, sp, 0, sp, 0, rn);
            _il2d_rows_exec(h, tid, dir, stage, rn, sp, nrow0, nstride_rows, (size_t)Rl);
            _il2d_nat_stage_out_rev(stage, to, nrow0, nstride_rows, Rl, rn, 0, rn, sp, !h->il2d_rows_cached, (size_t)h->N);
        }
        return 1;
    }
    //! Forward: the last stage into the staging, the rows there, and the block to its natural rows.
    for (b = blo; b < bhi; b++)
    {
        const size_t coff = 2 * b * (size_t)Rl * sp;
        const size_t nrow0 = (size_t)h->il2d_col.natperm[b * (size_t)Rl];
        if (own)
            _il2d_group_fetch(to, rn, 0, rn, nrow0, nstride_rows, Rl, 1);
        fn(from + coff, NULL, stage, NULL, NULL, NULL, sp, 0, sp, 0, rn);
        _il2d_rows_exec(h, tid, dir, stage, rn, sp, nrow0, nstride_rows, (size_t)Rl);
        //! Finished rows are stored past the cache, or through it where the caches hold the plane.
        _il2d_nat_stage_out(stage, to, nrow0, nstride_rows, Rl, rn, 0, rn, sp, !h->il2d_rows_cached);
    }
    return 1;
}

/*! The column stage of the threaded skewed form over the blocks [lo, hi), of 16 columns each, the
 *  unit of the column kernels: from the plane into the scratch. The row pass of the last
 *  execute left the lines of both in the caches of the other workers. So the kernel takes one
 *  block in a call, and the next block is fetched while it runs, where the policy allows it. */
static void _il2d_csk_cols_mt(struct vfft_plan_s *h, int fwd, const vfft_real *src, size_t lo, size_t hi)
{
    const size_t rn = (size_t)h->N2, P = VFFT_IL2D_CSK_PITCH(rn), cx = 2 * sizeof(vfft_real);
    const int ahead = h->il2d_col.ahead && vfft_policy_il2d_fetch_next(h->N, rn * cx, 16 * cx, 16 * cx);
    const size_t nb = ahead ? 1 : hi - lo; //! the blocks of one call
    vfft_il2p_fn fn = fwd ? h->il2d_csk_f : h->il2d_csk_b;
    size_t j;
    for (j = lo; j < hi; j += nb)
    {
        if (ahead && j + 1 < hi)
        {
            _il2d_group_fetch(src, rn, 16 * (j + 1), 16, 0, 1, h->N, 0);
            _il2d_group_fetch(h->il2d_csk_scr, P, 16 * (j + 1), 16, 0, 1, h->N, 1);
        }
        fn(src + 2 * 16 * j, NULL, h->il2d_csk_scr + 2 * 16 * j, NULL, NULL, NULL, rn, 0, P, 0, 16 * nb);
    }
}

//! The argument of one worker of the threaded 2D complex plan.
typedef struct
{
    struct vfft_plan_s *h;
    const vfft_real *src;
    vfft_real *dst;
    vfft_dir_t dir;
    int fwd;
    size_t lo, hi; //!< a range of bands, columns, rows, blocks or tiles: by the mode
    int mode, tid; //!< the work (the cases of the trampoline), and the worker
} _il2d_c2c_mt_arg;

//! Runs the work of one worker of the threaded 2D complex plan: the mode names it.
static void _il2d_c2c_mt_tramp(void *v)
{
    _il2d_c2c_mt_arg *a = (_il2d_c2c_mt_arg *)v;
    struct vfft_plan_s *h = a->h;
    const size_t rn = (size_t)h->N2;
    vfft_il2p_fn const *fns = a->fwd ? h->il2d_col.f : h->il2d_col.b;
    vfft_real *const *tabs = a->fwd ? h->il2d_col.tf : h->il2d_col.tb;
    size_t b;
    switch (a->mode)
    {
    case 0:
        /* Bands: the stages from the cut on, and then, where the rows are folded in (tfuse),
         * the rows of the band. The rows come last in the band in both directions; backward,
         * the stages run in reverse. The one exception is the backward of a four-step
         * (il2d_fs_tw): its rows hold the conjugated twiddle between the two passes and have
         * to come before every column stage, so the band is moved to the destination first,
         * and its rows run before the stages. */
        for (b = a->lo; b < a->hi; b++)
        {
            const size_t b0 = b * (size_t)h->il2d_col.wl;
            const vfft_real *bs = (a->fwd && h->il2d_col.cut > 0)
                                      ? a->dst + 2 * b0 * rn
                                      : a->src + 2 * b0 * rn;
            vfft_real *bd = a->dst + 2 * b0 * rn;
            const int hookb = (h->il2d_fs_tw != NULL) && !a->fwd;
            if (hookb && h->il2d_col.tfuse)
            {
                if (bd != bs)
                    memcpy(bd, bs, 2 * (size_t)h->il2d_col.wl * rn * sizeof(vfft_real));
                _il2d_rows_exec(h, a->tid, a->dir, bd, rn, rn, b0, 1, (size_t)h->il2d_col.wl);
                bs = bd;
            }
            _il2d_col_stages(bs, bd, h->il2d_col.wl, rn, h->il2d_col.cut,
                             h->il2d_col.nst, h->il2d_col.R, h->il2d_col.L, fns,
                             tabs, !a->fwd);
            if (h->il2d_col.tfuse && !hookb)
                _il2d_rows_exec(h, a->tid, a->dir, bd, rn, rn, b0, 1, (size_t)h->il2d_col.wl);
        }
        break;
    case 1:
    /* Strips: the whole chain over the columns [lo, hi), in strips of msw columns where the
     * race sized them: a strip that stays in the L2 makes the column pass one sweep. */
    {
        const size_t sw = h->il2d_col.msw > 0 ? (size_t)h->il2d_col.msw : a->hi - a->lo;
        size_t k;
        for (k = a->lo; k < a->hi; k += sw)
            _il2d_col_pass_range(a->src, a->dst, h->N, rn, k,
                                 (k + sw < a->hi) ? k + sw : a->hi,
                                 h->il2d_col.nst, h->il2d_col.R, h->il2d_col.L, fns,
                                 tabs, !a->fwd);
    }
    break;
    case 5:
    case 13:
    /* Mode 5, the strips of a natural chain: the whole natural pass over the columns [lo, hi),
     * in strips of msw columns where they were sized. A strip goes through the dense scratch
     * of the worker when its width fits: one block of N1 x w in the L2, at the pitch of the
     * strip. Through the shared scratch, at the pitch of the plane, the pieces of every strip
     * would lie in the L2 sets of the input rows. VFFT_IL2D_DENSE=0 keeps the shared scratch.
     *
     * Mode 13 is mode 5 with the strips of every worker from the last to the first, for the
     * strips in place on a plane whose blocks are a strip and a remainder (_il2d_c2c_mt;
     * vfft_policy_il2d_strips_last_first in il/planning/policy_il.h). The strips are
     * independent, so the output is that of mode 5, bit for bit. */
    {
        const size_t sw = h->il2d_col.msw > 0 ? (size_t)h->il2d_col.msw : a->hi - a->lo;
        const int dense = h->il2d_col.natdense && h->il2d_col.natsscr && a->tid < h->il2d_col.nnatsscr;
        const size_t ns = sw ? (a->hi - a->lo + sw - 1) / sw : 0; //! the strips of this worker
        const int lf = a->mode == 13;
        size_t i;
        for (i = 0; i < ns; i++)
        {
            const size_t k = a->lo + (lf ? ns - 1 - i : i) * sw;
            const size_t w = (k + sw < a->hi) ? sw : a->hi - k;
            if (dense && w <= (size_t)h->il2d_col.natswcap)
                _il2d_col_pass_nat_strip(a->src, a->dst, h->N, rn, k, w,
                                         h->il2d_col.nst, h->il2d_col.R, h->il2d_col.L, fns,
                                         tabs, !a->fwd, h->il2d_col.natperm,
                                         h->il2d_col.natsscr[a->tid > 0 ? a->tid : 0], h->il2d_col.ahead, NULL);
            else
                _il2d_col_pass_nat_range(a->src, a->dst, h->N, rn, k, k + w,
                                         h->il2d_col.nst, h->il2d_col.R, h->il2d_col.L, fns,
                                         tabs, !a->fwd, h->il2d_col.natperm,
                                         h->il2d_col.natscr, _il2d_nat_stage_of(h, a->tid));
        }
    }
    break;
    case 4:
        /* A natural chain by blocks: the last stage over the blocks [lo, hi). Forward, from the
         * scratch plane to the plane, with the rows folded in; backward, the gather from the
         * natural plane into the scratch plane. */
        (void)_il2d_nat_leaf_blocks(h, a->tid, a->dir, a->src, a->dst, a->lo, a->hi, /*fuse=*/a->fwd, VFFT_IL2D_NAT_PITCH(rn));
        break;
    case 3: //! a Bluestein axis: the window of columns of this worker
        _il2d_blu_cols_range(a->src, a->dst, h->N, rn, a->lo, a->hi,
                             h->il2d_col.blu, h->il2d_col.nst, h->il2d_col.R, h->il2d_col.L,
                             h->il2d_col.f, h->il2d_col.b, h->il2d_col.tf, h->il2d_col.tb,
                             a->fwd ? h->il2d_col.bluchf : h->il2d_col.bluchb,
                             a->fwd ? h->il2d_col.blukf : h->il2d_col.blukb,
                             h->il2d_col.bluscr);
        break;
    case 6: //! the threaded skewed form, its column stage: the blocks [lo, hi)
        _il2d_csk_cols_mt(h, a->fwd, a->src, a->lo, a->hi);
        break;
    case 7:
        /* The rows [lo, hi) of the skewed form, from the scratch into the destination, on the
         * row plan of this worker. */
        _il2d_rows_mt(h, a->tid, a->dir, h->il2d_csk_scr, VFFT_IL2D_CSK_PITCH(rn), a->dst, a->lo, a->hi);
        break;
    case 8:
        /* The threaded turned form, phase 1: the rows [4 lo, 4 hi) through the row kernel that
         * stores turned, into the scratch of N2 x P. */
        (a->fwd ? h->il2d_rowt_f : h->il2d_rowt_b)(a->src + 2 * 4 * a->lo * rn, NULL,
                                                   h->il2d_turn_scr + 2 * 4 * a->lo, NULL, NULL, NULL,
                                                   1, rn, VFFT_IL2D_TURN_PITCH((size_t)h->N), 1, 4 * (a->hi - a->lo));
        break;
    case 9:
    /* The turned form, phase 2: the rows [lo, hi) of the scratch, which are the columns of the
     * plane, through the in-place 1D plan of N1 of this worker. */
    {
        struct vfft_plan_s *tp = (a->tid > 0) ? h->il2d_turnw[a->tid - 1] : h->il2d_turn_plan;
        const size_t P = VFFT_IL2D_TURN_PITCH((size_t)h->N);
        size_t c;
        for (c = a->lo; c < a->hi; c++)
            _vfft_exec6((vfft_plan)tp, a->dir, h->il2d_turn_scr + 2 * c * P, NULL,
                        h->il2d_turn_scr + 2 * c * P, NULL);
    }
    break;
    case 11:
    /* The tile, forward. The tiles [lo, hi) are the sub-transforms that the first stage leaves,
     * each of N1 / R0 rows of the scratch. The middle stages run in place on the tile, and
     * then its blocks of the last stage, with the rows folded in. */
    {
        const int R0 = h->il2d_col.R[0], Rl = h->il2d_col.R[h->il2d_col.nst - 1];
        const size_t D0 = (size_t)h->N / (size_t)R0, np = VFFT_IL2D_NAT_PITCH(rn);
        size_t t;
        for (t = a->lo; t < a->hi; t++)
        {
            vfft_real *tile = (vfft_real *)a->src + 2 * t * D0 * np; //! the scratch: writable
            if (h->il2d_col.nst > 2)
                _il2d_col_stages2(tile, tile, (int)D0, np, rn, 1, h->il2d_col.nst - 1,
                                  h->il2d_col.R, h->il2d_col.L, fns, tabs, 0);
            _il2d_nat_leaf_blocks(h, a->tid, a->dir, a->src, a->dst,
                                  t * D0 / (size_t)Rl, (t + 1) * D0 / (size_t)Rl, 1, np);
        }
    }
    break;
    case 12:
    /* The tile, backward: the last stage gathers the natural rows of the tile into the
     * scratch, and then the middle stages run in reverse, in place. */
    {
        const int R0 = h->il2d_col.R[0], Rl = h->il2d_col.R[h->il2d_col.nst - 1];
        const size_t D0 = (size_t)h->N / (size_t)R0, np = VFFT_IL2D_NAT_PITCH(rn);
        size_t t;
        for (t = a->lo; t < a->hi; t++)
        {
            vfft_real *tile = a->dst + 2 * t * D0 * np;
            (void)_il2d_nat_leaf_blocks(h, a->tid, a->dir, a->src, a->dst,
                                        t * D0 / (size_t)Rl, (t + 1) * D0 / (size_t)Rl, 0, np);
            if (h->il2d_col.nst > 2)
                _il2d_col_stages2(tile, tile, (int)D0, np, rn, 1, h->il2d_col.nst - 1,
                                  h->il2d_col.R, h->il2d_col.L, fns, tabs, 1);
        }
    }
    break;
    case 10: //! the turned form, phase 3: the turn back of the rows [lo, hi)
        _il2d_turn_back_range(h->il2d_turn_scr, VFFT_IL2D_TURN_PITCH((size_t)h->N), a->dst,
                              rn, a->lo, a->hi);
        break;
    case 14: //! the rows [lo, hi) of the backward of a four-step, from the source to the destination
        _il2d_fs_rows_bwd(h, a->tid, a->src, a->dst, rn, a->lo, a->hi);
        break;
    default: //! a range of rows, on the destination plane
        _il2d_rows_mt(h, a->tid, a->dir, a->dst, rn, a->dst, a->lo, a->hi);
    }
}

//! Runs one phase on T workers: `units` cut evenly, with the caller as worker 0.
static void _il2d_c2c_mt_phase(struct vfft_plan_s *h, const vfft_real *src,
                               vfft_real *dst, vfft_dir_t dir, int fwd,
                               int mode, size_t units, int T)
{
    _il2d_c2c_mt_arg a[THREAD_POOL_MAX_DISPATCH];
    int t;
    for (t = 0; t < T; t++)
    {
        a[t].h = h;
        a[t].src = src;
        a[t].dst = dst;
        a[t].dir = dir;
        a[t].fwd = fwd;
        a[t].mode = mode;
        a[t].tid = t;
        a[t].lo = units * (size_t)t / (size_t)T;
        a[t].hi = units * (size_t)(t + 1) / (size_t)T;
    }
    thread_pool_run(T, _il2d_c2c_mt_tramp, a, sizeof a[0]); //! the caller runs a[0]
}
/*! Runs one phase by lanes (the strips, modes 1, 5 and 13; the windows of a Bluestein, mode 3)
 *  on a team of _il2d_lanes_team: the rn lanes cut by _il2d_lanes_cut, at whole cache lines
 *  or vectors. */
static void _il2d_c2c_mt_lanes(struct vfft_plan_s *h, const vfft_real *src,
                               vfft_real *dst, vfft_dir_t dir, int fwd,
                               int mode, size_t rn, int team)
{
    _il2d_c2c_mt_arg a[THREAD_POOL_MAX_DISPATCH];
    int t;
    for (t = 0; t < team; t++)
    {
        a[t].h = h;
        a[t].src = src;
        a[t].dst = dst;
        a[t].dir = dir;
        a[t].fwd = fwd;
        a[t].mode = mode;
        a[t].tid = t;
        a[t].lo = _il2d_lanes_cut(rn, team, t);
        a[t].hi = _il2d_lanes_cut(rn, team, t + 1);
    }
    thread_pool_run(team, _il2d_c2c_mt_tramp, a, sizeof a[0]); //! the caller runs a[0]
}

/* The threaded skewed form and the threaded turned form. Both only limit the loops of their
 * serial executes: the same kernels on separate ranges, so the values are those of the
 * serial run, bit for bit. Each returns 1 when it ran threaded, and 0 when the caller has to
 * run the serial form; the counter of threaded column passes shows which one ran.
 *
 * The skewed form: the column stage over blocks of 16 columns, then the rows over ranges of
 * rows. A call for each row goes through the clone, for worker t, of the out-of-place row
 * plan; the row kernel and the two passes keep no state, and use the scratch of the worker. */

//! Runs the skewed form on T threads.
static int _il2d_csk_exec_mt(struct vfft_plan_s *h, const vfft_real *sre, vfft_real *dre, vfft_dir_t dir, int T)
{
    const size_t rn = (size_t)h->N2, N1 = (size_t)h->N;
    const int fwd = (dir == VFFT_FORWARD);
    int Tc, Tr;
    T = thread_pool_workers_for(T);
    if (T < 2 || (rn % 16) != 0)
        return 0;
    if (!h->il2d_rowb && !h->il2d_rowb2 && h->il2d_cskw_n < T - 1)
        return 0; //! a call for each row needs the clones
    Tc = (rn / 16 < (size_t)T) ? (int)(rn / 16) : T;
    Tr = (N1 < (size_t)T) ? (int)N1 : T;
    if (Tc < 2 && Tr < 2)
        return 0;
    if (Tc >= 2)
        _il2d_c2c_mt_phase(h, sre, dre, dir, fwd, 6, rn / 16, Tc);
    else
        (fwd ? h->il2d_csk_f : h->il2d_csk_b)(sre, NULL, h->il2d_csk_scr, NULL, NULL, NULL,
                                              rn, 0, VFFT_IL2D_CSK_PITCH(rn), 0, rn);
    if (Tr >= 2)
        _il2d_c2c_mt_phase(h, sre, dre, dir, fwd, 7, N1, Tr);
    else
        _il2d_rows_exec2(h, 0, dir, h->il2d_csk_scr, VFFT_IL2D_CSK_PITCH(rn), dre, rn, rn, 0, 1, N1);
    _vfft_il2d_col_mt_count++;
    return 1;
}
/*! Runs the turned form on T threads: the rows that are stored turned, over ranges of rows; the
 *  rows of the scratch, which are the columns of the plane, through the clone, for worker t,
 *  of the 1D plan of N1; and the turn back, over ranges of rows of the destination. */
static int _il2d_turn_exec_mt(struct vfft_plan_s *h, const vfft_real *sre, vfft_real *dre, vfft_dir_t dir, int T)
{
    const size_t rn = (size_t)h->N2, N1 = (size_t)h->N, P = VFFT_IL2D_TURN_PITCH(N1);
    const int fwd = (dir == VFFT_FORWARD);
    int Tr, Tc;
    size_t c;
    T = thread_pool_workers_for(T);
    if (T < 2 || (N1 % 4) != 0)
        return 0;
    Tc = (rn < (size_t)T) ? (int)rn : T;
    if (h->il2d_turnw_n < Tc - 1)
        return 0; //! the rows of the scratch need the clones
    Tr = (N1 / 4 < (size_t)T) ? (int)(N1 / 4) : T;
    if (Tr >= 2)
        _il2d_c2c_mt_phase(h, sre, dre, dir, fwd, 8, N1 / 4, Tr);
    else
        (fwd ? h->il2d_rowt_f : h->il2d_rowt_b)(sre, NULL, h->il2d_turn_scr, NULL, NULL, NULL, 1, rn, P, 1, N1);
    if (Tc >= 2)
        _il2d_c2c_mt_phase(h, sre, dre, dir, fwd, 9, rn, Tc);
    else
        for (c = 0; c < rn; c++)
            _vfft_exec6((vfft_plan)h->il2d_turn_plan, dir, h->il2d_turn_scr + 2 * c * P, NULL,
                        h->il2d_turn_scr + 2 * c * P, NULL);
    if (Tr >= 2)
        _il2d_c2c_mt_phase(h, sre, dre, dir, fwd, 10, N1, T);
    else
        _il2d_turn_back(h->il2d_turn_scr, P, dre, N1, rn);
    _vfft_il2d_col_mt_count++;
    return 1;
}

/* VFFT_IL2D_PHASES is read once: an execute calls no getenv. The lock of the C runtime on the
 * environment would make the workers start their phases one after another. */
static int _il2d_phlog_flag = -1;
//! Returns 1 when VFFT_IL2D_PHASES asks for the time of each phase, on stderr.
static inline int _il2d_phlog_on(void)
{
    if (_il2d_phlog_flag < 0)
        _il2d_phlog_flag = getenv("VFFT_IL2D_PHASES") != NULL;
    return _il2d_phlog_flag;
}
/*!
 * @brief Runs the 2D complex plan on T threads, in the form that the plan holds.
 *
 * The turned form and the skewed form have walks of their own. Else the form follows the
 * column pass: the turned prime pass and the Bluestein run the columns and then the rows; a
 * natural chain runs the tile, the strips, or its stages and blocks; a banded chain runs its
 * bands; and every other chain runs strips of columns and then ranges of rows.
 *
 * @param h    the plan
 * @param sre  the source plane
 * @param dre  the destination plane
 * @param dir  the direction
 * @param T    the thread count of the plan
 * @return 1 when it ran threaded; 0 when the caller has to run the serial walk
 */
static int _il2d_c2c_mt(struct vfft_plan_s *h, const vfft_real *sre,
                        vfft_real *dre, vfft_dir_t dir, int T)
{
    const size_t rn = (size_t)h->N2;
    const int fwd = (dir == VFFT_FORWARD);
    int s;
    if (h->il2d_turn)
        return _il2d_turn_exec_mt(h, sre, dre, dir, T); //! the turned form: a walk of its own
    if (h->il2d_csk)
        return _il2d_csk_exec_mt(h, sre, dre, dir, T);  //! the skewed form: a walk of its own
    if (h->il2d_col.staged)
        return 0;                                       //! the staged band: one scratch for all
    /* T is the thread count that the plan holds. The pool bounds it by the workers that it has
     * now, and by the size of the argument array. */
    T = thread_pool_workers_for(T);
    if (T < 2 || h->il2d_roww_n < T - 1)
        return 0; //! the forms below run rows: they need the clones
    /* The turned prime pass, threaded (_il2d_tpc_cols_mt), and then the rows over ranges of
     * rows: the order of the serial walk (il/il_execute.h). */
    if (h->il2d_col.tpc)
    {
        const int Tr = (size_t)h->N < (size_t)T ? h->N : T;
        if (!_il2d_tpc_cols_mt(&h->il2d_col, sre, dre, rn, !fwd, T))
            return 0;
        _il2d_c2c_mt_phase(h, sre, dre, dir, fwd, 2, (size_t)h->N, Tr);
        _vfft_il2d_col_mt_count++;
        return 1;
    }
    //! A Bluestein axis: the windows of columns, and then the rows.
    if (h->il2d_col.blu)
    {
        const int Ts = _il2d_lanes_team(rn, T);
        const int Tr = (size_t)h->N < (size_t)T ? h->N : T;
        if (Ts < 2 && Tr < 2)
            return 0;
        if (Ts >= 2)
            _il2d_c2c_mt_lanes(h, sre, dre, dir, fwd, 3, rn, Ts);
        else
            _il2d_blu_cols(sre, dre, h->N, rn, h->il2d_col.blu, h->il2d_col.nst,
                           h->il2d_col.R, h->il2d_col.L, h->il2d_col.f, h->il2d_col.b,
                           h->il2d_col.tf, h->il2d_col.tb,
                           fwd ? h->il2d_col.bluchf : h->il2d_col.bluchb,
                           fwd ? h->il2d_col.blukf : h->il2d_col.blukb,
                           h->il2d_col.bluscr);
        _il2d_c2c_mt_phase(h, sre, dre, dir, fwd, 2, (size_t)h->N, Tr);
        _vfft_il2d_col_mt_count++;
        return 1;
    }
    if (h->il2d_col.nat)
    {
        /* A natural chain. By stages and blocks: the stages before the last one split by their
         * digits (stage 0 from the source into the scratch, the others in place there), the
         * last stage by ranges of blocks (mode 4, from the scratch to the destination), and
         * then ranges of rows on the destination. The mirrored backward gathers first, runs
         * the stages in reverse, and ends with stage 0 from the scratch to the destination.
         * There are no bands: the last stage moves rows across the bands. */
        const int Rl = h->il2d_col.R[h->il2d_col.nst - 1];
        const size_t nb = (size_t)h->N / (size_t)Rl;
        const int Tb = nb < (size_t)T ? (int)nb : T;
        const int Tr = (size_t)h->N < (size_t)T ? h->N : T;
        const size_t np = VFFT_IL2D_NAT_PITCH(rn); //! the row pitch of the scratch and the staging
        vfft_real *scr = h->il2d_col.natscr;
        int rows_done = 0;
        if (h->il2d_col.nst < 2 || (Tb < 2 && Tr < 2))
            return 0;
        /* The tile: stage 0 across the plane (its digit is the row inside a sub-transform of
         * the first stage), and then every sub-transform is a tile that one worker owns: the
         * middle stages in the L2, and the natural rows of the last stage with the row
         * transform folded in. The plane crosses the cores once each way. */
        if (h->il2d_col.natarm == 2)
        {
            const int R0 = h->il2d_col.R[0];
            const size_t D0 = (size_t)h->N / (size_t)R0;
            const int Tt = (R0 < T) ? R0 : T;
            if (R0 < 2 || Tt < 2 || D0 % (size_t)Rl)
                return 0;
            //! The walk of the forward; a folded backward runs it with the backward rows.
            if (fwd || _il2d_nat_bwd_fused(h))
            {
                if (!_il2d_stage_digits_mt_x(sre, rn, scr, np, h->N, rn, R0, h->il2d_col.L[0],
                                             h->il2d_col.f[0], h->il2d_col.tf[0], T, h->il2d_col.ahead))
                    _il2d_col_stage_x(sre, rn, scr, np, h->N, rn, 0, h->il2d_col.R, h->il2d_col.L,
                                      h->il2d_col.f, h->il2d_col.tf);
                _il2d_c2c_mt_phase(h, scr, dre, dir, /* the forward walk */ 1, 11, (size_t)R0, Tt);
            }
            else
            {
                _il2d_c2c_mt_phase(h, sre, scr, dir, fwd, 12, (size_t)R0, Tt);
                if (!_il2d_stage_digits_mt_x(scr, np, dre, rn, h->N, rn, R0, h->il2d_col.L[0],
                                             h->il2d_col.b[0], h->il2d_col.tb[0], T, h->il2d_col.ahead))
                    _il2d_col_stage_x(scr, np, dre, rn, h->N, rn, 0, h->il2d_col.R, h->il2d_col.L,
                                      h->il2d_col.b, h->il2d_col.tb);
                //! The mirrored walk: the rows after its columns.
                _il2d_c2c_mt_phase(h, sre, dre, dir, fwd, 2, (size_t)h->N, Tr);
            }
            _vfft_il2d_col_mt_count++;
            return 1;
        }
        //! The strips: raced at create against the form by stages and blocks.
        if (h->il2d_col.natarm == 1)
        {
            const int Ts = _il2d_lanes_team(rn, T);
            const int phlog = _il2d_phlog_on(); //! the time of each phase
            double p0 = 0, p1 = 0;
            if (Ts < 2 && Tr < 2)
                return 0;
            if (phlog)
                p0 = vfft_now_ns();
            //! In place, the strips go last to first where the policy says so (mode 13).
            if (Ts >= 2)
                _il2d_c2c_mt_lanes(h, sre, dre, dir, fwd,
                                   ((const void *)sre == (const void *)dre &&
                                    vfft_policy_il2d_strips_last_first(rn, Ts, h->il2d_col.msw))
                                       ? 13
                                       : 5,
                                   rn, Ts);
            else
                _il2d_col_pass_nat(sre, dre, h->N, rn, np, h->il2d_col.nst,
                                   h->il2d_col.R, h->il2d_col.L,
                                   fwd ? h->il2d_col.f : h->il2d_col.b,
                                   fwd ? h->il2d_col.tf : h->il2d_col.tb, !fwd,
                                   h->il2d_col.natperm, scr, _il2d_nat_stage_of(h, 0));
            if (phlog)
                p1 = vfft_now_ns();
            _il2d_c2c_mt_phase(h, sre, dre, dir, fwd, 2, (size_t)h->N, Tr);
            if (phlog)
                fprintf(stderr, "[il2d-phases] %dx%zu T=%d strips msw=%d nls=%d: cols=%.0f rows=%.0f ns\n",
                        h->N, rn, T, h->il2d_col.msw, h->il2d_col.natst, p1 - p0, vfft_now_ns() - p1);
            _vfft_il2d_col_mt_count++;
            return 1;
        }
        //! The walk of the forward; a folded backward runs it with the backward rows.
        if (fwd || _il2d_nat_bwd_fused(h))
        {
            //! Stage 0 goes from the plane into the scratch; the others run in place there.
            for (s = 0; s < h->il2d_col.nst - 1; s++)
            {
                const vfft_real *ssrc = (s == 0) ? sre : scr;
                const size_t sp = (s == 0) ? rn : np;
                if (!_il2d_stage_digits_mt_x(ssrc, sp, scr, np, h->N, rn,
                                             h->il2d_col.R[s], h->il2d_col.L[s],
                                             h->il2d_col.f[s], h->il2d_col.tf[s], T, /*ahead=*/0))
                    _il2d_col_stage_x(ssrc, sp, scr, np, h->N, rn, s,
                                      h->il2d_col.R, h->il2d_col.L, h->il2d_col.f,
                                      h->il2d_col.tf);
            }
            if (Tb >= 2)
                _il2d_c2c_mt_phase(h, scr, dre, dir, /* the forward walk */ 1, 4, nb, Tb);
            else
                (void)_il2d_nat_leaf_blocks(h, 0, dir, scr, dre, 0, nb, 1, np);
            rows_done = 1; //! the rows ran inside the last stage
        }
        else
        {
            //! The mirrored walk: the gather, and then the stages in reverse.
            if (Tb >= 2)
                _il2d_c2c_mt_phase(h, sre, scr, dir, fwd, 4, nb, Tb);
            else
                (void)_il2d_nat_leaf_blocks(h, 0, dir, sre, scr, 0, nb, 0, np);
            for (s = h->il2d_col.nst - 2; s >= 0; s--)
            {
                vfft_real *out = (s == 0) ? dre : scr;
                const size_t op = (s == 0) ? rn : np;
                if (!_il2d_stage_digits_mt_x(scr, np, out, op, h->N, rn,
                                             h->il2d_col.R[s], h->il2d_col.L[s],
                                             h->il2d_col.b[s], h->il2d_col.tb[s], T, /*ahead=*/0))
                    _il2d_col_stage_x(scr, np, out, op, h->N, rn, s,
                                      h->il2d_col.R, h->il2d_col.L, h->il2d_col.b,
                                      h->il2d_col.tb);
            }
        }
        if (!rows_done)
            _il2d_c2c_mt_phase(h, sre, dre, dir, fwd, 2, (size_t)h->N, Tr);
        _vfft_il2d_col_mt_count++;
        return 1;
    }
    /* The bands. A plan whose threaded form is the strips (natarm == 1) takes the walk by
     * strips below, whatever the bands of its serial walk. */
    if (h->il2d_col.wl > 0 && h->il2d_col.natarm != 1)
    {
        /* Fewer bands than workers lowers the number of workers, and does not turn the form
         * down: 4 bands on 4 workers still beat the serial walk, and the wide stages keep all
         * T workers, because they are split by digits and not by bands. */
        const size_t nb = (size_t)h->N / (size_t)h->il2d_col.wl;
        const int Tb = nb < (size_t)T ? (int)nb : T;
        //! VFFT_IL2D_PHASES: the time of each phase of this walk, on stderr.
        const int phlog = _il2d_phlog_on();
        double ph0 = 0, ph1 = 0, ph2 = 0, ph3 = 0;
        if (Tb < 2)
            return 0;
        if (phlog)
            ph0 = vfft_now_ns();
        if (fwd && h->il2d_col.cut > 0)
            for (s = 0; s < h->il2d_col.cut; s++)
            {
                const vfft_real *ssrc = (s == 0) ? sre : dre;
                if (!_il2d_stage_digits_mt(ssrc, dre, h->N, rn, rn,
                                           h->il2d_col.R[s], h->il2d_col.L[s],
                                           h->il2d_col.f[s], h->il2d_col.tf[s],
                                           T))
                    _il2d_col_stages(ssrc, dre, h->N, rn, s, s + 1,
                                     h->il2d_col.R, h->il2d_col.L, h->il2d_col.f,
                                     h->il2d_col.tf, 0);
            }
        /* The backward of a four-step: the rows, with their conjugated twiddle, before any
         * column stage. They run from the source to the destination, and the bands then run
         * there. */
        if (h->il2d_fs_tw && !fwd && !h->il2d_col.tfuse)
        {
            _il2d_c2c_mt_phase(h, sre, dre, dir, fwd, 14, (size_t)h->N, T);
            sre = dre;
        }
        if (phlog)
            ph1 = vfft_now_ns();
        _il2d_c2c_mt_phase(h, sre, dre, dir, fwd, 0, nb, Tb);
        if (phlog)
            ph2 = vfft_now_ns();
        if (!h->il2d_col.tfuse && !(h->il2d_fs_tw && !fwd))
            _il2d_c2c_mt_phase(h, sre, dre, dir, fwd, 2, (size_t)h->N,
                               T);
        if (phlog)
        {
            ph3 = vfft_now_ns();
            fprintf(stderr, "[il2d-phases] %dx%zu T=%d wl=%d cut=%d nst=%d tfuse=%d: prefix=%.0f bands=%.0f rows=%.0f ns\n",
                    h->N, rn, T, h->il2d_col.wl, h->il2d_col.cut, h->il2d_col.nst, h->il2d_col.tfuse,
                    ph1 - ph0, ph2 - ph1, ph3 - ph2);
        }
        if (!fwd && h->il2d_col.cut > 0)
            for (s = h->il2d_col.cut - 1; s >= 0; s--)
                if (!_il2d_stage_digits_mt(dre, dre, h->N, rn, rn,
                                           h->il2d_col.R[s], h->il2d_col.L[s],
                                           h->il2d_col.b[s], h->il2d_col.tb[s],
                                           T))
                    _il2d_col_stages(dre, dre, h->N, rn, s, s + 1,
                                     h->il2d_col.R, h->il2d_col.L, h->il2d_col.b,
                                     h->il2d_col.tb, 0);
        _vfft_il2d_col_mt_count++; //! counted for vfft_il2d_col_mt_passes()
        return 1;
    }
    /* No bands: strips of columns, and then ranges of rows. The rows follow the column pass in
     * both directions, as in the serial walk; the two passes commute. The backward of a
     * four-step runs its rows, with their twiddle, first: they run from the source to the
     * destination, and the columns then run in place there. */
    {
        const int Ts = _il2d_lanes_team(rn, T);
        const int Tr = (size_t)h->N < (size_t)T ? h->N : T;
        if (Ts < 2 && Tr < 2)
            return 0;
        if (h->il2d_fs_tw && !fwd)
        {
            _il2d_c2c_mt_phase(h, sre, dre, dir, fwd, 14, (size_t)h->N, Tr);
            if (Ts >= 2)
                _il2d_c2c_mt_lanes(h, dre, dre, dir, fwd, 1, rn, Ts);
            else
                _il2d_col_pass(dre, dre, h->N, rn, rn, h->il2d_col.nst,
                               h->il2d_col.R, h->il2d_col.L, h->il2d_col.b,
                               h->il2d_col.tb, 1);
            _vfft_il2d_col_mt_count++;
            return 1;
        }
        if (Ts >= 2)
            _il2d_c2c_mt_lanes(h, sre, dre, dir, fwd, 1, rn, Ts);
        else
            _il2d_col_pass(sre, dre, h->N, rn, rn, h->il2d_col.nst,
                           h->il2d_col.R, h->il2d_col.L,
                           fwd ? h->il2d_col.f : h->il2d_col.b,
                           fwd ? h->il2d_col.tf : h->il2d_col.tb, !fwd);
        _il2d_c2c_mt_phase(h, sre, dre, dir, fwd, 2, (size_t)h->N, Tr);
    }
    _vfft_il2d_col_mt_count++;
    return 1;
}

/*! Returns the cut of the banded walk for a band of wl rows: the first stage whose sub-length
 *  divides wl. -1 when wl cannot be a band; the walk then stays without bands. It applies
 *  the rule vfft_policy_il2d_wl_cut (il/planning/policy_il.h) to the chain of the plan. */
static int _il2d_real_wl_cut(const struct vfft_plan_s *h, int wl)
{
    return vfft_policy_il2d_wl_cut(h->N, h->il2d_col.nst, h->il2d_col.L, wl);
}

/* The candidates of the 2D races (common/support/race.h). They share one context, and they
 * run the functions that the execute runs. In the race of the threaded column pass, the
 * threaded candidate reports whether it could run threaded: the race runs to its end either
 * way, and its caller records the "no" afterwards. */

//! The context of the candidates of the 2D races.
typedef struct
{
    struct vfft_plan_s *h;
    vfft_real *a, *z;  //!< the real plane, and the complex plane
    int isr;           //!< 1: R2C, from a to z; 0: C2R, from z to a
    int ok;            //!< 1: the threaded candidate ran threaded
    //! The chain of a candidate of the chain race.
    int N1;
    size_t N2;
    int nst;
    const int *R;
    int *Ls;
    vfft_il2p_fn *ff;
    vfft_real **tf;
    /* The chain race in natural order. A candidate is timed through the natural pass, with a
     * map of its own: the best chain can differ between the scrambled order and the natural
     * order, because the radix of the last stage sets how far its rows are spread. So a
     * natural plan races in the pass that it runs, and records on its own row, ord=nat. */
    int nat;
    const int *perm;
    vfft_real *nscr;
    int sw;            //!< the width of a strip of the strips; 0: not sized
    vfft_real *nstage; //!< the staging of the last stage, for a chain candidate
    int lst;           //!< 1: the last stage staged; 0: at its natural stride
    vfft_real *zo;     //!< the destination of the threading race, in the placement of the plan
    int wl, cut;       //!< a banded chain candidate: the band and its cut; wl = 0: no bands
    int T;             //!< above 1: a chain candidate runs the threaded pass (_il2d_arm_chain_mt)
    int wc;            //!< a lane-major chain candidate: its lane tile; 0: none
    int lmarm;         //!< a lane-major chain candidate: its threaded form + 1; 0: a serial form
    int lmmsw;         //!< the strip width of its dense lanes; 0: the whole range of a worker
    size_t np;         //!< the row pitch of nscr and the staging in a serial natural run; 0: N2
} _il2d_race_ctx_t;
//! Returns the row pitch of the buffers of a serial natural candidate: np, or N2 where np is 0.
static inline size_t _il2d_race_np(const _il2d_race_ctx_t *c)
{
    return c->np ? c->np : c->N2;
}
/*! Returns the pitch at which the serial walk of a plan lays the natural pass's own buffers
 *  (VFFT_IL2D_NAT_PITCH in il/rank2/il2d_col.h). The walks of the 2D complex plan
 *  (il/il_execute.h) use the natural pass's own pitch; every other plan (a real plan, an
 *  axis of rank 3, a lane-major batch) uses the row. A serial natural candidate of a race
 *  takes its pitch from here, so that it is the walk that the plan runs. */
static inline size_t _il2d_key_np(const vw2_ilcol_key_t *key, size_t rn)
{
    return (key->rank == 2 && !key->real && !key->lm) ? VFFT_IL2D_NAT_PITCH(rn) : rn;
}

/* A lane-major batch in the chain race (il/rank1/lm_batch_il.h, il/rank2/lm_batch2d_il.h and
 * lm_batch2dr_il.h, il/rank3/lm_batch3d_il.h and lm_batch3dr_il.h). Every candidate is timed
 * in the serial forms in which its create runs it, through the pass of that create, on a
 * plan that holds the candidate (_lm_chain_plan):
 *
 *   - the complex pass (a 1D batch, and the first axis of a 2D or 3D complex batch): at each
 *     lane tile that the rule of the serial forms allows for the chain, and without a tile;
 *   - the executor of a 1D real batch: the fused strips at each width, the whole plane as
 *     one strip, and the three-phase form where the scratch is too small;
 *   - the first axis of a 2D or 3D real batch, which is the complex pass on the spectrum: at
 *     each width, and without a tile.
 *
 * The candidate runs in the placement and the direction of the plan: in place where the
 * create runs the pass in place (always for the spectrum of R2C), and backward for C2R. The
 * dense scratch is the one that the create builds at the thread count of the plan, so a
 * width beyond it runs what the plan runs there. The builder of the column pass fills the
 * request part of the structure below from the key and the request (_il2d_lmform_of). The
 * shared parts of the race are in il/rank1/lm_batch_il.h (_lm_chain_open, _lm_chain_close).
 * The race gives back the width with which the winning chain ran best. */

//! The forms of a lane-major batch in the chain race.
typedef struct
{
    int kind;          //!< 0: complex; 1: a 1D real batch; 2: axis 0 of a 2D or 3D real batch
    int ip;            //!< 1: the pass runs in place
    int rev;           //!< 1: backward, for C2R
    int T;             //!< the thread count of the plan
    vfft_ilcol_t sscr; //!< the dense scratch of a scrambled chain, and of any chain on one thread
    vfft_ilcol_t snat; //!< that of a natural chain on several threads; else empty
    vfft_real *W, *tw; //!< a 1D real batch: the three-phase plane, the twiddles of the fold
    int wc;            //!< out: the lane tile with which the winning chain ran best
    int mt;            //!< out: the threaded form that won with a natural chain; -1: serial
    int msw;           //!< out: the strip width of its dense lanes; 0: a worker's whole range
} _il2d_lmform_t;
//! Defined in il/rank1/lm_batch_il.h, which vfft.c includes after this file.
static int _lm_chain_open(_il2d_lmform_t *f, int N1, size_t rn, int nat_req);
static void _lm_chain_close(_il2d_lmform_t *f);
static int _lm_chain_forms(const _il2d_lmform_t *f, int N1, size_t rn, const int *R, int nat, int *wcs);
static int _lm_chain_mt_forms(const struct vfft_plan_s *h, int T, int *arms, int *msws);
static struct vfft_plan_s *_lm_chain_plan(const _il2d_lmform_t *f, int N1, size_t rn, int nst, const int *R,
                                          const int *L, vfft_il2p_fn const *ff, vfft_il2p_fn const *fb,
                                          vfft_real *const *tf, vfft_real *const *tb, int nat, const int *perm,
                                          vfft_real *nscr);
static void _lm_chain_plan_free(struct vfft_plan_s *h);
static void _lm_chain_arm(void *v);
//! Candidate: the column pass of a real plan as the plan holds it, in place on the complex plane.
static void _il2d_arm_cols(void *v)
{
    _il2d_race_ctx_t *c = (_il2d_race_ctx_t *)v;
    _il2d_real_cols(c->h, c->z, c->z, 0);
}
//! Candidate: the threaded column pass by bands, or by the stages and blocks of a natural chain.
static void _il2d_arm_cols_mt(void *v)
{
    _il2d_race_ctx_t *c = (_il2d_race_ctx_t *)v;
    c->h->il2d_col.natarm = 0; //! bands, or stages and blocks
    if (c->ok && !_il2d_real_cols_mt(c->h, c->z, c->z, 0, c->h->nthreads))
        c->ok = 0;             //! the threaded pass cannot run on this plan
}
//! Candidate: the threaded column pass by strips of c->sw columns; 0: a worker's whole range.
static void _il2d_arm_cols_mt_sw(void *v)
{
    _il2d_race_ctx_t *c = (_il2d_race_ctx_t *)v;
    c->h->il2d_col.natarm = 1;
    c->h->il2d_col.msw = c->sw;
    if (c->ok && !_il2d_real_cols_mt(c->h, c->z, c->z, 0, c->h->nthreads))
        c->ok = 0;
}
/*! Candidate of the race of the threaded column pass: the whole transform. The column pass
 *  runs in the mode and the form that the context names (colmt, natarm, msw). The rows run
 *  as the plan has them at this point of the create, in the row-plan form: the row pass is
 *  raced later, under this choice. R2C runs the rows, and then the columns on the complex
 *  plane; C2R runs the whole transform as the execute does (_il2d_c2r_whole). In place, a
 *  is z. A pass that is timed alone never pays for the lines that move between the cores
 *  from one pass to the next, and the choice has to count them. */
static void _il2d_arm_whole(void *v)
{
    _il2d_race_ctx_t *c = (_il2d_race_ctx_t *)v;
    struct vfft_plan_s *h = c->h;
    h->il2d_col.colmt = c->lst;  //! the mode of the candidate
    h->il2d_col.natarm = c->nat; //! its form
    h->il2d_col.msw = c->sw;
    if (c->isr)
    {
        _il2d_real_rows_fwd(h, c->a, c->z);
        _il2d_real_cols(h, c->z, c->z, 0);
    }
    else
    {
        _il2d_c2r_whole(h, c->z, c->a);
    }
}
//! The same with the row pass on one thread (rxw=1; _il2d_rowx_T in il/rank2/il2d_real_plan.h).
static void _il2d_arm_whole_w1(void *v)
{
    _il2d_race_ctx_t *c = (_il2d_race_ctx_t *)v;
    c->h->il2d_rx_w1 = 1;
    _il2d_arm_whole(v);
    c->h->il2d_rx_w1 = 0;
}
//! Candidate of the 2D complex plan: the serial walk.
static void _il2d_arm_exec_st(void *v)
{
    _il2d_race_ctx_t *c = (_il2d_race_ctx_t *)v;
    c->h->il2d_col.colmt = 0;
    c->h->il2d_col.natst = 1; //! the serial walk stages its last stage
    _vfft_exec6((vfft_plan)c->h, VFFT_FORWARD, c->z, NULL, c->zo ? c->zo : c->z, NULL);
}
/*! Candidate of the 2D complex plan: the threaded walk by bands, or by the stages and blocks
 *  of a natural chain. msw is set to 0: without bands, the walk of a scrambled plane is the
 *  strips over the whole range of each worker, and that is the form which the plan would
 *  run. A width left by the candidate of the widths, which runs before, would time that
 *  other form under this name. */
static void _il2d_arm_exec_mt(void *v)
{
    _il2d_race_ctx_t *c = (_il2d_race_ctx_t *)v;
    c->h->il2d_col.colmt = 1;
    c->h->il2d_col.natarm = 0;
    c->h->il2d_col.msw = 0;
    c->h->il2d_col.natst = c->lst;
    _vfft_exec6((vfft_plan)c->h, VFFT_FORWARD, c->z, NULL, c->zo ? c->zo : c->z, NULL);
}
//! Candidate, natural order only: the strips of the natural pass, the whole range of a worker.
static void _il2d_arm_exec_mt_strip(void *v)
{
    _il2d_race_ctx_t *c = (_il2d_race_ctx_t *)v;
    c->h->il2d_col.colmt = 1;
    c->h->il2d_col.natarm = 1;
    c->h->il2d_col.msw = 0;
    c->h->il2d_col.natst = c->lst;
    _vfft_exec6((vfft_plan)c->h, VFFT_FORWARD, c->z, NULL, c->zo ? c->zo : c->z, NULL);
}
//! Candidate, natural order only: the tile.
static void _il2d_arm_exec_mt_tile(void *v)
{
    _il2d_race_ctx_t *c = (_il2d_race_ctx_t *)v;
    c->h->il2d_col.colmt = 1;
    c->h->il2d_col.natarm = 2;
    c->h->il2d_col.msw = 0;
    c->h->il2d_col.natst = c->lst;
    _vfft_exec6((vfft_plan)c->h, VFFT_FORWARD, c->z, NULL, c->zo ? c->zo : c->z, NULL);
}
//! Candidate, for every chain: strips of c->sw columns.
static void _il2d_arm_exec_mt_sw(void *v)
{
    _il2d_race_ctx_t *c = (_il2d_race_ctx_t *)v;
    c->h->il2d_col.colmt = 1;
    c->h->il2d_col.natarm = 1;
    c->h->il2d_col.msw = c->sw;
    c->h->il2d_col.natst = c->lst;
    _vfft_exec6((vfft_plan)c->h, VFFT_FORWARD, c->z, NULL, c->zo ? c->zo : c->z, NULL);
}
/*!
 * @brief Lists the strip widths to race: from 8 to 256 columns, where a strip of N1 x sw
 *        complex values fits the L2.
 *
 * In the float library the list moves up by one step, from 16 to 512, where a strip of 512
 * columns can run: it has the bytes of 256 columns in double.
 *
 * On several threads, every width up to the range of columns of a worker (N2 / T) is a
 * candidate: a worker walks its range in strips of sw, and the last one is narrower where sw
 * does not divide the range (mode 5 of _il2d_c2c_mt_tramp; the strips of _il2d_cmt_body). So
 * a plane where no width divides N2 still walks a narrow dense strip in the L2, and not the
 * whole range of each worker. On one thread, for the tile of the serial walk, sw has to
 * divide N2. The width 8 is in the list because, at N1 = 8192, a dense strip of 16 columns
 * takes the whole L2, and every stage then goes through the L3; the column kernels take any
 * count from 1. N2 is a size_t: the columns of a lane-major batch are its lanes.
 *
 * @param N1   the rows
 * @param N2   the columns
 * @param T    the thread count
 * @param out  receives the widths
 * @param max  the size of out
 * @return the number of widths
 */
static int _il2d_sw_ladder(int N1, size_t N2, int T, int *out, int max)
{
    static const int SW[] = {8, 16, 32, 64, 128, 256, 512};
    const int up = VFFT_CX_BYTES == 8 && (T > 1 ? N2 / (size_t)T : N2) >= 512 &&
                   vfft_policy_fits_l2_lanes((size_t)N1, 512);
    int i, n = 0;
    for (i = up; i < 6 + up && n < max; i++)
    {
        const int w = SW[i];
        if ((size_t)w > N2 || (T > 1 ? (size_t)w > N2 / (size_t)T : N2 % (size_t)w != 0))
            continue;
        if (!vfft_policy_fits_l2_lanes((size_t)N1, (size_t)w))
            continue;
        out[n++] = w;
    }
    return n;
}
//! Candidate: the execute of the plan as it stands, forward and in place.
static void _il2d_arm_exec(void *v)
{
    _il2d_race_ctx_t *c = (_il2d_race_ctx_t *)v;
    _vfft_exec6((vfft_plan)c->h, VFFT_FORWARD, c->z, NULL, c->z, NULL);
}
//! Candidate of the chain race: the column pass of the candidate alone, natural or plain.
static void _il2d_arm_chain(void *v)
{
    _il2d_race_ctx_t *c = (_il2d_race_ctx_t *)v;
    if (c->nat)
        _il2d_col_pass_nat(c->z, c->z, c->N1, c->N2, _il2d_race_np(c), c->nst, c->R, c->Ls,
                           c->ff, c->tf, /*reverse=*/0, c->perm, c->nscr, c->nstage);
    else
        _il2d_col_pass(c->z, c->z, c->N1, c->N2, 0, c->nst, c->R, c->Ls,
                       c->ff, c->tf, /*reverse=*/0);
}
/* The candidates of the chain race run the walk that the plan will run. Timed as the column
 * pass without bands alone, a chain is judged wrongly: on a plane larger than the L2, every
 * stage of that pass is a sweep of the whole plane through memory, so the race would choose
 * the chain with the fewest stages. But the walk that the plan runs is banded: only the wide
 * stages before the cut sweep the plane, and the stages from the cut on run inside a band
 * that stays in the L2. There the cost is the radix of the wide stage: a wide stage of radix
 * 32 runs 64 streams 16 KB apart, beyond the reach of the prefetchers and of the first-level
 * TLB, and costs several copies of the plane where a stage of radix 8 costs one. So every
 * candidate is timed as the column walk that it would run, out of place from z into zo, as
 * the create runs it: without bands, and banded at every width that the rule of the bands
 * allows for it (the fixed widths, and the sub-lengths of its stages that fit the L2). Its
 * score is its best form. The rows are not in these candidates, because their cost does not
 * depend on the chain. For the chain that wins, the width itself is raced again later, on
 * the whole execute of the plan. */

//! Candidate of the chain race: the column pass without bands, out of place.
static void _il2d_arm_chain_oop(void *v)
{
    _il2d_race_ctx_t *c = (_il2d_race_ctx_t *)v;
    if (c->nat)
        _il2d_col_pass_nat(c->z, c->zo, c->N1, c->N2, _il2d_race_np(c), c->nst, c->R, c->Ls,
                           c->ff, c->tf, /*reverse=*/0, c->perm, c->nscr, c->nstage);
    else
        _il2d_col_pass(c->z, c->zo, c->N1, c->N2, 0, c->nst, c->R, c->Ls,
                       c->ff, c->tf, /*reverse=*/0);
}
//! Candidate of the chain race: the banded column walk at the width c->wl, out of place.
static void _il2d_arm_chain_banded(void *v)
{
    _il2d_race_ctx_t *c = (_il2d_race_ctx_t *)v;
    const int cut = c->cut, nst = c->nst, N1 = c->N1;
    const size_t rn = c->N2, wl = (size_t)c->wl;
    size_t b0;
    /* The column part of the natural banded walk (il/il_execute.h): the wide stages from z
     * into nscr; then, for each band, the stages from the cut on in place on nscr, and the
     * blocks of the staged last stage to their natural rows of zo. nscr and the staging have
     * the pitch of the walk. */
    if (c->nat)
    {
        const int Rl = c->R[nst - 1];
        const size_t np = _il2d_race_np(c);
        _il2d_col_stages_x(c->z, rn, c->nscr, np, N1, rn, 0, cut, c->R, c->Ls, c->ff, c->tf, 0);
        for (b0 = 0; b0 < (size_t)N1; b0 += wl)
        {
            const size_t blo = b0 / (size_t)Rl, bhi = (b0 + wl) / (size_t)Rl;
            if (cut > 0)
                _il2d_col_stages2(c->nscr + 2 * b0 * np, c->nscr + 2 * b0 * np, (int)wl, np, rn, cut, nst - 1,
                                  c->R, c->Ls, c->ff, c->tf, 0);
            else
                _il2d_col_stages_x(c->z + 2 * b0 * rn, rn, c->nscr + 2 * b0 * np, np, (int)wl, rn, cut, nst - 1,
                                   c->R, c->Ls, c->ff, c->tf, 0);
            _il2d_nat_leaf_range(c->nscr, c->zo, N1, rn, np, Rl, c->ff[nst - 1], c->perm, blo, bhi, 0, c->nstage);
        }
        return;
    }
    //! The scrambled banded walk: the wide stages from z into zo, then each band in place on zo.
    if (cut > 0)
        _il2d_col_stages(c->z, c->zo, N1, rn, 0, cut, c->R, c->Ls, c->ff, c->tf, 0);
    for (b0 = 0; b0 < (size_t)N1; b0 += wl)
        _il2d_col_stages((cut > 0 ? c->zo : c->z) + 2 * b0 * rn, c->zo + 2 * b0 * rn, (int)wl, rn, cut, nst,
                         c->R, c->Ls, c->ff, c->tf, 0);
}
/*!
 * @brief Candidate of the chain race on several threads: the candidate through the threaded
 *        column pass.
 *
 * Why. On several threads the plan runs its column pass threaded, where the race of the
 * threaded pass says so, and the cost of that pass follows the digits of the chain and not
 * the number of its stages: a wide stage with fewer digits than workers (D = L / R < T)
 * cannot be split, and runs on one thread inside the threaded pass. A chain that wins the
 * serial race can be far behind there. So, on several threads, every form of every
 * candidate is timed through the function that the plan will run: the walk without bands,
 * as the stages and blocks of a natural chain or as strips, and the banded walk at every
 * width allowed. That function is _il2d_cols_mt_desc, over a descriptor of the candidate,
 * from z into zo as the serial forms. Where a form cannot run threaded, its serial form
 * stands in. The race of the threaded pass still decides afterwards, for the winner,
 * between serial and threaded.
 */
static void _il2d_arm_chain_mt(void *v)
{
    _il2d_race_ctx_t *c = (_il2d_race_ctx_t *)v;
    vfft_ilcol_t cv;
    memset(&cv, 0, sizeof cv);
    cv.N = c->N1;
    cv.rn = c->N2;
    cv.nst = c->nst;
    memcpy(cv.R, c->R, (size_t)c->nst * sizeof cv.R[0]);
    memcpy(cv.L, c->Ls, (size_t)c->nst * sizeof cv.L[0]);
    memcpy(cv.f, c->ff, (size_t)c->nst * sizeof cv.f[0]);
    memcpy(cv.tf, c->tf, (size_t)c->nst * sizeof cv.tf[0]);
    cv.wl = c->wl;
    cv.cut = c->cut;
    cv.nat = c->nat;
    cv.natperm = (int *)c->perm;
    cv.natscr = c->nscr;
    //! Where the form cannot run on T threads: its serial form, as the plan would run it.
    if (!_il2d_cols_mt_desc(&cv, c->N1, c->z, c->zo, 0, c->T, c->nat ? c->nstage : NULL, -1))
    {
        if (c->wl > 0)
            _il2d_arm_chain_banded(v);
        else
            _il2d_arm_chain_oop(v);
    }
}
/*! Lists the band widths that the chain race offers a candidate: the fixed widths that have a
 *  cut in the chain, and the sub-lengths of its stages that the rule of the bands allows and
 *  that fit the L2. They are the widths that the plan itself may run. VFFT_IL2D_WL narrows
 *  the list to that one width; a width that is not in the list empties it, which asks for
 *  the walk without bands. Returns the number of widths. */
static int _il2d_race_widths(int N1, size_t N2, int nst, const int *Ls, int *wlc, int cap)
{
    int nwl = 0, p, s2;
    for (p = 0; p < VFFT_IL2D_WL_LADDER_N && nwl < cap; p++)
        if (vfft_policy_il2d_wl_cut(N1, nst, Ls, VFFT_IL2D_WL_LADDER[p]) >= 0)
            wlc[nwl++] = VFFT_IL2D_WL_LADDER[p];
    for (s2 = 1; s2 < nst && nwl < cap; s2++)
    {
        const int w = Ls[s2];
        int dup = 0, p2;
        if (!vfft_policy_il2d_band_ok(N1, nst, Ls, w))
            continue;
        /* w x N2 complex values, counted in size_t: a band beyond 2 GiB, or a plane of the first
         * axis of rank 3 with more lanes than an int holds, does not wrap. */
        if (!vfft_policy_fits_l2_lanes((size_t)w, N2))
            continue;
        for (p2 = 0; p2 < nwl; p2++)
            if (wlc[p2] == w)
                dup = 1;
        if (!dup)
            wlc[nwl++] = w;
    }
    {
        const char *e = vfft_dev_switch("VFFT_IL2D_WL");
        if (e)
        {
            const int w = atoi(e);
            int p2, hit = 0;
            for (p2 = 0; p2 < nwl; p2++)
                if (wlc[p2] == w)
                    hit = 1;
            if (hit)
            {
                wlc[0] = w;
                nwl = 1;
            }
            else
                nwl = 0; //! the variable asks for the walk without bands
        }
    }
    return nwl;
}
/*! The reset of a race in place (the hook of common/support/race.h). A candidate in place
 *  transforms its own output, so before every timed sample the plane is laid again from a
 *  saved copy of its first values. */
typedef struct
{
    vfft_real *p;
    const vfft_real *seed;
    size_t n;
} _il2d_ip_reset_t;
//! Lays the plane again from its saved copy.
static void _il2d_ip_reset(void *v)
{
    const _il2d_ip_reset_t *r = (const _il2d_ip_reset_t *)v;
    memcpy(r->p, r->seed, r->n * sizeof(vfft_real));
}
/* The runs in one sample of the races that time a column pass or a plane: the races of the
 * width, of the forms, of the chain, of the prime column and of the threading, below. The
 * clock of Windows steps by 100 ns, so one call of the pass of a small plane, which takes a
 * few tens of nanoseconds, reads 0 or 100 ns, and a sample of one call would choose by
 * chance. A sample is sized to about 0.3 ms of work, from one timed call, as the races of
 * the row plan and of the column plan size theirs. A candidate in place multiplies the
 * plane by up to `grow` in a call (the length that it transforms: the transforms are not
 * scaled), so its sample is kept finite: grow^reps stays below 1e290 for a plane that
 * starts near 1 and is laid again before every sample (_il2d_ip_reset). grow <= 1 is a
 * candidate out of place, whose input never changes. In float a long sample in place overflows:
 * the kernels take the same time on infinities and on finite values, so the sample is not cut. */
static int _il2d_race_reps_ns(void (*run)(void *), void *ctx, double grow, double target_ns);
//! Returns the runs in one sample, sized to 0.3 ms of the work of the candidate.
static int _il2d_race_reps(void (*run)(void *), void *ctx, double grow)
{
    return _il2d_race_reps_ns(run, ctx, grow, 3.0e5);
}
/* The same, sized to target_ns of the work of the candidate. Threaded candidates are sized on
 * a threaded candidate, to about 1 ms (VFFT_IL2D_MT_SAMPLE_NS), and race with one untimed
 * execute before every sample (warm_each). The share of the cache that each worker holds
 * settles over the first executes after another form ran, and a sample of one execute
 * would time that passage, not the steady state in which the plan runs. The plans of rank 3
 * follow the same rule (il/rank3/fftnd_il.h). */
#define VFFT_IL2D_MT_SAMPLE_NS 1.0e6
//! Returns the runs in one sample, sized to target_ns of the work of the candidate.
static int _il2d_race_reps_ns(void (*run)(void *), void *ctx, double grow, double target_ns)
{
    double t0, est;
    int reps, cap = 4096;
    //! A replay runs and times no candidate: the place that called should have refused before.
    if (vfft_replay_refuse("the create sized a race of a column pass (_il2d_race_reps_ns)"))
        return 1;
    run(ctx);
    t0 = vfft_now_ns();
    run(ctx);
    est = vfft_now_ns() - t0;
    reps = (int)(target_ns / (est > 1.0 ? est : 1.0));
    if (grow > 1.0)
    {
        const double g = 290.0 / log10(grow);
        if (g < (double)cap)
            cap = g < 1.0 ? 1 : (int)g;
    }
    if (reps > cap)
        reps = cap;
    if (reps < 1)
        reps = 1;
    return reps;
}
/*!
 * @brief Races the band width of the column walk of a 2D real plan, sets the winner on the
 *        plan and records it.
 *
 * The candidates are the walk without bands, the fixed widths, and the sub-lengths of the
 * stages that fit the L2 (a row here is N2/2 + 1 complex values). They are timed on the
 * column pass alone, the only thing that the width changes: the rows stay outside the
 * column pass of a real plan. The minimum of 3 samples counts, in place on a scratch plane
 * that is laid again before every sample. The winner is recorded, with the chain, on the row
 * of the real plan, under the tokens of its direction. This race has to run after the
 * fields of the plan are set: it executes the plan.
 *
 * @param h    the plan
 * @param W    the wisdom bundle
 * @param cfg  the request
 * @param N1   the rows
 * @param N2   the columns
 * @return -1 always: this race does not choose between the serial and the threaded pass
 */
static int _il2d_real_wlrace(struct vfft_plan_s *h,
                             struct vfft_wisdom_s *W,
                             const vfft_cfg_t *cfg, int N1, int N2)
{
    const size_t CN = (size_t)N1 * h->il2d_col.rn; //! the plane, at the pitch of the plan
    const int isr = (h->transform == VFFT_R2C);
    vfft_real *bz = (vfft_real *)vfft_aligned_alloc((2 * CN + 8) * sizeof(vfft_real));
    //! The candidates run in place: the copy from which the reset lays the plane again.
    vfft_real *bseed = (vfft_real *)vfft_aligned_alloc((2 * CN + 8) * sizeof(vfft_real));
    size_t i;
    int bmode = -1;
    if (!bz || !bseed)
    {
        vfft_aligned_free(bz);
        vfft_aligned_free(bseed);
        return -1;
    }
    for (i = 0; i < 2 * CN + 8; i++)
        bz[i] = 1.0 + 1e-6 * (double)(i & 511);
    memcpy(bseed, bz, (2 * CN + 8) * sizeof(vfft_real));
    _il2d_race_ctx_t rc = {h, NULL, bz, isr, 1, 0, 0, 0, NULL, NULL, NULL, NULL};
    _il2d_ip_reset_t brs = {bz, bseed, 2 * CN + 8};
    const vfft_race_arm_t cols_arm = {"cols", _il2d_arm_cols, &rc};
    /* On several threads every width is timed through the threaded pass alone: the width
     * belongs to the column pass, and that pass runs a width on one thread where it cannot
     * run threaded. Whether the column pass is threaded is left to the race of the whole
     * transform.
     *
     * The minimum of 3 samples counts, with the plane laid again before each. Candidates on
     * one thread pause before the race (VFFT_RACE_PACE_MS). */
    const int mt = h->nthreads > 1;
    vfft_race_proto_t proto = {3, 1, VFFT_RACE_MIN, 0, 0, _il2d_ip_reset, &brs, 1};
    /* Threaded candidates: two untimed passes of each first, and no pause, because the pool
     * parks its workers during a pause. */
    if (mt)
    {
        proto.warm = 2;
        proto.pace = 0;
    }
    {
        const size_t hp1 = (size_t)N2 / 2 + 1;
        int wlc[14], nwl = 0, wi, s2;
        double cbest = 1e300;
        int bwl = 0, bcut = 0;
        h->il2d_col.wl = 0;
        h->il2d_col.cut = 0;
        h->il2d_col.colmt = mt;
        h->il2d_col.natarm = 0;
        //! Sized on the pass without bands: the widths cost about the same.
        proto.reps = _il2d_race_reps(_il2d_arm_cols, &rc, (double)N1);
        vfft_race_run(&proto, &cols_arm, 1, &cbest);
        for (wi = 0; wi < VFFT_IL2D_WL_LADDER_N && nwl < 14; wi++)
            if (_il2d_real_wl_cut(h, VFFT_IL2D_WL_LADDER[wi]) >= 0)
                wlc[nwl++] = VFFT_IL2D_WL_LADDER[wi];
        for (s2 = 1; s2 < h->il2d_col.nst && nwl < 14; s2++)
        {
            const int w2 = h->il2d_col.L[s2];
            int dup = 0;
            if (!vfft_policy_il2d_band_ok(N1, h->il2d_col.nst, h->il2d_col.L, w2))
                continue; //! the rule of the bands, as for the complex plans
            if (!vfft_policy_fits_l2_lanes((size_t)w2, hp1))
                continue;
            for (wi = 0; wi < nwl; wi++)
                if (wlc[wi] == w2)
                    dup = 1;
            if (!dup)
                wlc[nwl++] = w2;
        }
        //! The log names every width that was raced, and not the winner alone.
        if (getenv("VFFT_IL2D_LOG"))
        {
            fprintf(stderr, "[il2d-real] wl ladder %dx%d:", h->N, h->N2);
            for (wi = 0; wi < nwl; wi++)
                fprintf(stderr, " %d", wlc[wi]);
            fputc(10, stderr);
        }
        for (wi = 0; wi < nwl; wi++)
        {
            const int cut = _il2d_real_wl_cut(h, wlc[wi]);
            double ns = 1e300;
            h->il2d_col.wl = wlc[wi];
            h->il2d_col.cut = cut;
            vfft_race_run(&proto, &cols_arm, 1, &ns);
            if (ns < cbest)
            {
                cbest = ns;
                bwl = wlc[wi];
                bcut = cut;
            }
        }
        h->il2d_col.wl = bwl;
        h->il2d_col.cut = bcut;
        h->il2d_col.colmt = 0; //! left to the race of the whole transform
        vfft_aligned_free(bz);
        vfft_aligned_free(bseed);
        if (getenv("VFFT_IL2D_LOG"))
            fprintf(stderr, "[il2d-real] wlrace %s %dx%d%s -> wl=%d (%.0f ns cols)\n",
                    isr ? "r2c" : "c2r", N1, N2, mt ? " (the threaded pass)" : "", bwl, cbest);
        vw2_2d_rl_bank(&W->vw2, N1, N2, !isr, h->il2d_col.R, h->il2d_col.nst,
                       bwl, -1, -1, (N1 & (N1 - 1)) ? h->il2d_col.blu : -1,
                       cbest, vfft_policy_ord_rankn(cfg), h->nthreads, h->il2d_ip);
        _vw2_persist(W, cfg);
    }
    (void)bmode;
    return -1;
}

/* The race of the threaded column pass of a 2D real plan. There is no default, and no size
 * below which the question is not asked: where threading the column pass measures slower, as
 * on a narrow plane whose strips hold a few columns each, that "no" is recorded just as a
 * "yes" is. A row is read back only at the thread count at which it was raced, which is in
 * its key. The race has to run after the stages of the plan are set.
 *
 * Declared here and defined later: the name of a token for a plan at its own pitch
 * (il/rank2/il2d_real_plan.h); below, the dense scratch of the strips, and their widths. */
static const char *_il2d_tkp(const struct vfft_plan_s *h, const char *base, char *buf, size_t sz);
static int _il2d_real_sscr_build(vfft_ilcol_t *c, int N1, size_t rn, int T);
static int _il2d_real_sw_ladder(int N1, size_t rn, int T, int *out, int max);
static void _il2d_nat_sscr_free(vfft_ilcol_t *c);
/*!
 * @brief Races the column pass of a 2D real plan between its serial and its threaded forms,
 *        on the whole transform; sets the winner on the plan and records it.
 *
 * The candidates: the serial pass; the threaded pass by bands, or by the stages and blocks
 * of a natural chain (natarm = 0); and the strips (natarm = 1), where every worker runs the
 * whole chain over its range of columns, in strips of every width that the list allows
 * (msw; 0 is the whole range of a worker). A natural chain runs its strips through the dense
 * scratch of each worker, which is built here, and freed again when the winner does not use
 * it. The winner is recorded as cmt=, with mtarm= and msw= under the names of the direction,
 * and of the pitch for a plan at its own pitch.
 *
 * There is one more candidate where the row pass of the plan threads (the rows kernel, or a
 * 1D real plan with clones): the serial column pass with the rows on one thread too. The
 * row pass was raced while the columns were threaded. Where the columns end serial, the
 * plane stays in the cache of the caller, and threaded rows would move it to the workers
 * and back. Its win is recorded as rxw=1 beside cmt=0.
 *
 * @param h    the plan
 * @param W    the wisdom bundle
 * @param cfg  the request
 * @param N1   the rows
 * @param N2   the columns
 */
static void _il2d_real_colmt_race(struct vfft_plan_s *h,
                                  struct vfft_wisdom_s *W,
                                  const vfft_cfg_t *cfg, int N1,
                                  int N2)
{
    const size_t CN = 2 * (size_t)N1 * h->il2d_col.rn;   //! the half-spectrum plane, in doubles
    const int c2r = h->transform == VFFT_C2R, ord = vfft_policy_ord_rankn(cfg), ip = h->il2d_ip;
    const size_t RN = ip ? CN : (size_t)N1 * (size_t)N2; //! the real plane; in place, the one plane
    /* The half-spectrum plane is laid again before every sample where the transform overwrites
     * it: in place, where it is the one plane, and for a C2R whose column pass writes onto
     * its own input (il2d_cip). */
    const int rz = ip || (c2r && h->il2d_cip);
    vfft_real *z = (vfft_real *)vfft_aligned_alloc((CN + 8) * sizeof(vfft_real));
    vfft_real *a = ip ? z : (vfft_real *)vfft_aligned_alloc((RN + 8) * sizeof(vfft_real));
    vfft_real *seed = rz ? (vfft_real *)vfft_aligned_alloc((CN + 8) * sizeof(vfft_real)) : NULL;
    _il2d_ip_reset_t rs;
    _il2d_race_ctx_t rc[10];
    vfft_race_arm_t arms[10];
    char names[10][16], tkb_a[16], tkb_w[16], vb[16];
    const char *tk_mtarm = _il2d_tkp(h, c2r ? "mtarm_c2r" : "mtarm", tkb_a, sizeof tkb_a);
    const char *tk_msw = _il2d_tkp(h, c2r ? "msw_c2r" : "msw", tkb_w, sizeof tkb_w);
    double ns[10], t0, est;
    int lad[6], nl = 0, na = 0, i, best = 0, strips_ok, reps, lg = 1, w1arm = -1;
    /* 1: the row pass of the plan threads: the rows kernel on four rows or more, or a 1D real
     * plan through its clones. */
    const int rw1 = h->il2d_rx_on && !h->il2d_rx_w1 && (h->il2d_rx_lm ? N1 >= 4 : (h->il2d_rx_eng && h->il2d_rxw_n > 0));
    size_t q;
    if (!z || !a || (rz && !seed))
    {
        vfft_aligned_free(z);
        if (!ip)
            vfft_aligned_free(a);
        vfft_aligned_free(seed);
        return;
    }
    //! The input: a real plane for R2C; for C2R a half-spectrum plane with real DC and Nyquist.
    {
        unsigned sd = 0x9e3779b9u ^ (unsigned)N1 ^ ((unsigned)N2 << 12);
        vfft_real *in = c2r ? z : a;
        const size_t nin = c2r ? CN : RN;
        for (q = 0; q < nin + 8; q++)
        {
            sd = sd * 1664525u + 1013904223u;
            in[q] = (double)(sd >> 8) / (double)(1u << 24) - 0.5;
        }
        if (c2r)
            for (q = 0; q < (size_t)N1; q++)
                z[q * 2 * h->il2d_col.rn + 1] = z[q * 2 * h->il2d_col.rn + 2 * ((size_t)N2 / 2) + 1] = 0.0;
        if (rz)
        {
            memcpy(seed, z, (CN + 8) * sizeof(vfft_real));
            rs.p = z;
            rs.seed = seed;
            rs.n = CN + 8;
        }
    }
    strips_ok = !h->il2d_col.blu && !h->il2d_col.tpc && (!h->il2d_col.nat || h->il2d_col.nst >= 2);
    if (strips_ok)
    {
        nl = _il2d_real_sw_ladder(N1, h->il2d_col.rn, h->nthreads, lad, 6);
        if (h->il2d_col.nat)
            (void)_il2d_real_sscr_build(&h->il2d_col, N1, h->il2d_col.rn, thread_pool_workers_for(h->nthreads));
    }
    h->il2d_col.colmt = 0;
    h->il2d_col.natarm = 0;
    h->il2d_col.msw = 0;
    //! A candidate: ctx.lst is the mode (colmt), ctx.nat the form (natarm), ctx.sw the width.
#define _IL2D_CMT_ARM(NAME_, MODE_, SHAPE_, SW_)                                   \
    do                                                                             \
    {                                                                              \
        _il2d_race_ctx_t c0 = {h, a, z, !c2r, 1, 0, 0, 0, NULL, NULL, NULL, NULL}; \
        c0.lst = (MODE_);                                                          \
        c0.nat = (SHAPE_);                                                         \
        c0.sw = (SW_);                                                             \
        rc[na] = c0;                                                               \
        snprintf(names[na], sizeof names[na], "%s", NAME_);                        \
        arms[na].name = names[na];                                                 \
        arms[na].run = _il2d_arm_whole;                                            \
        arms[na].ctx = &rc[na];                                                    \
        na++;                                                                      \
    } while (0)
    _IL2D_CMT_ARM("serial", 0, 0, 0);
    _IL2D_CMT_ARM("threaded", 1, 0, 0);
    if (strips_ok)
    {
        _IL2D_CMT_ARM("strips", 1, 1, 0);
        for (i = 0; i < nl && na < 10; i++)
        {
            char nm[16];
            snprintf(nm, sizeof nm, "strips/sw%d", lad[i]);
            _IL2D_CMT_ARM(nm, 1, 1, lad[i]);
        }
    }
    //! The serial column pass with the rows on one thread as well: see the description above.
    if (rw1 && na < 10)
    {
        _IL2D_CMT_ARM("serial/w1", 0, 0, 0);
        w1arm = na - 1;
        arms[w1arm].run = _il2d_arm_whole_w1;
    }
#undef _IL2D_CMT_ARM
    /* A threaded candidate whose column pass does not run threaded on this plan is out: its
     * time would be that of the serial candidate. The counter of threaded passes tells. */
    for (i = 1; i < na; i++)
    {
        const long e0 = _vfft_il2d_col_mt_count;
        if (rz)
            memcpy(z, seed, (CN + 8) * sizeof(vfft_real));
        _il2d_arm_whole(&rc[i]);
        rc[i].ok = _vfft_il2d_col_mt_count != e0;
    }
    if (w1arm >= 0)
        rc[w1arm].ok = 1; //! its columns are serial by intent
    /* The runs in a sample come from the time of the serial candidate: about 0.3 ms of work.
     * Where the half-spectrum plane is transformed onto itself, it grows by a factor of N1
     * with every pass, and the runs are held down so that a sample stays finite. */
    if (rz)
        memcpy(z, seed, (CN + 8) * sizeof(vfft_real));
    _il2d_arm_whole(&rc[0]);
    if (rz)
        memcpy(z, seed, (CN + 8) * sizeof(vfft_real));
    t0 = vfft_now_ns();
    _il2d_arm_whole(&rc[0]);
    est = vfft_now_ns() - t0;
    reps = (int)(3.0e5 / (est > 1.0 ? est : 1.0));
    if (reps < 1)
        reps = 1;
    if (reps > 4096)
        reps = 4096;
    if (rz)
    {
        while ((1 << lg) < N1)
            lg++;
        if (reps > 900 / lg)
            reps = 900 / lg;
        if (reps > 32)
            reps = 32;
        if (reps < 1)
            reps = 1;
    }
    {
        /* The minimum of 3 samples, the candidates in the same order every round, two untimed
         * passes of each first. The candidates are threaded: no pause (VFFT_RACE_PACE_MS). */
        vfft_race_proto_t proto = {3, 1, VFFT_RACE_MIN, 0, 2, NULL, NULL, 0};
        proto.reps = reps;
        if (rz)
        {
            proto.reset = _il2d_ip_reset;
            proto.reset_ctx = &rs;
        }
        _vfft_create_race_count++;
        vfft_race_run(&proto, arms, na, ns);
    }
    for (i = 1; i < na; i++)
        if (rc[i].ok && ns[i] < ns[best])
            best = i;
    h->il2d_col.colmt = rc[best].lst; //! the mode, the form and the width of the winner
    h->il2d_col.natarm = rc[best].nat;
    h->il2d_col.msw = rc[best].sw;
    /* Where that candidate raced, its win puts the rows on one thread; where it did not race,
     * what the row pass recorded (rxw=) stands. */
    if (w1arm >= 0)
        h->il2d_rx_w1 = best == w1arm;
    if (h->il2d_col.natarm != 1 || !h->il2d_col.nat)
        _il2d_nat_sscr_free(&h->il2d_col); //! only the strips use the dense scratch
    vfft_aligned_free(z);
    if (!ip)
        vfft_aligned_free(a);
    vfft_aligned_free(seed);
    if (getenv("VFFT_IL2D_LOG"))
    {
        fprintf(stderr, "[il2d-real] colmt race %s%dx%d T=%d (the whole transform, reps=%d):", c2r ? "c2r " : "", N1, N2, h->nthreads, reps);
        for (i = 0; i < na; i++)
            fprintf(stderr, " %s=%.0f%s", names[i], ns[i], rc[i].ok ? "" : "(no)");
        fprintf(stderr, " -> %s\n", names[best]);
    }
    //! After a failed allocation the race may have missed a threaded form: its result is not stored.
    if (vfft_alloc_failed())
        return;
    vw2_2d_rl_bank(&W->vw2, N1, N2, c2r,
                   h->il2d_col.R, h->il2d_col.nst,
                   h->il2d_col.wl, h->il2d_col.colmt, h->nthreads,
                   (N1 & (N1 - 1)) ? h->il2d_col.blu : -1,
                   ns[best], ord, h->nthreads, h->il2d_ip);
    snprintf(vb, sizeof vb, "%d", h->il2d_col.natarm);
    (void)vw2_2d_rl_tok_sets(&W->vw2, N1, N2, ord, h->nthreads, tk_mtarm, vb, h->il2d_ip);
    snprintf(vb, sizeof vb, "%d", h->il2d_col.msw);
    (void)vw2_2d_rl_tok_sets(&W->vw2, N1, N2, ord, h->nthreads, tk_msw, vb, h->il2d_ip);
    //! The rows on one thread: rxw=, beside the rx= of the row pass (il/rank2/il2d_real_plan.h).
    if (best == w1arm)
        (void)vw2_2d_rl_tok_sets(&W->vw2, N1, N2, ord, h->nthreads, c2r ? "rxw_c2r" : "rxw", "1", h->il2d_ip);
    _vw2_persist(W, cfg);
}

/* The chain of the Bluestein of a column axis, at the length M of its convolution. It is read
 * from the row of the plan itself when that row holds one (its product is M), and else it is
 * chosen by the chain race at M x N2 and recorded on that same row. This structure is the
 * context of the create in progress; the create of a plan of rank 2 or 3 sets it first. */
static struct
{
    struct vfft_wisdom_s *W;
    const vfft_cfg_t *cfg;
    size_t N2; //!< the row of the axis in complex values; the lanes of a lane-major batch
    /* The chain of M is a choice of the plan, and it is recorded on the row of the plan: never
     * on the row M x N2, which belongs to a plan of M x N2 in scrambled order that a caller
     * may build.
     *   key     that row
     *   rep_R   the chain of M that the builder has already read from the row
     *   commit  1: this build is the plan itself, so the chain and blu=M are recorded here;
     *           a candidate that is only being raced records nothing */
    const vw2_ilcol_key_t *key;
    const int *rep_R;
    int rep_nst;
    int commit;
} _il2d_blu_ctx;
#define VFFT_IL2D_RACE_OOM (-2) //!< _il2d_race_chains could not allocate its planes
static int _il2d_race_chains(int N1, size_t N2, int ncand, int (*cand)[8],
                             const int *lens, double *best_ns, int nat, int banded, int *best_wl, int T,
                             _il2d_lmform_t *lm, size_t np);
static int _il2d_race_forms(int N1, size_t N2, const int *Rs, int nst,
                            vfft_il2p_fn *ff, vfft_il2p_fn *fb, char *forms,
                            size_t fsz, int half, int T, int nat, int lm);
static void _il2d_forms_serve_key(struct vfft_wisdom_s *W,
                                  const vfft_cfg_t *cfg,
                                  const vw2_ilcol_key_t *key, const char *base,
                                  int N, size_t rn,
                                  const int *Rs, int nst,
                                  vfft_il2p_fn *ff, vfft_il2p_fn *fb,
                                  char *forms, size_t fsz, int T, int nat);
static void _il2d_forms_serve(struct vfft_wisdom_s *W,
                              const vfft_cfg_t *cfg, int is_real, int N1,
                              int N2, const int *Rs, int nst,
                              vfft_il2p_fn *ff, vfft_il2p_fn *fb,
                              char *forms, size_t fsz, int ord);
/*!
 * @brief Gives the chain of the Bluestein of the column axis, at the length M, and the forms
 *        of its stages.
 *
 * @param M      the length of the convolution
 * @param Rs     receives the radices
 * @param nst    receives the number of stages
 * @param forms  receives the forms of the stages, as text; "" where no stage had a choice
 * @param fsz    the size of forms
 * @return 1 with a chain; 0 with none (no store, no context, or no candidate that builds);
 *         -1 when the chain race ran out of memory
 */
static int _il2d_blu_m_chain(int M, int *Rs, int *nst, char *forms,
                             size_t fsz)
{
    struct vfft_wisdom_s *W = _il2d_blu_ctx.W;
    const vfft_cfg_t *cfg = _il2d_blu_ctx.cfg;
    const size_t N2 = _il2d_blu_ctx.N2;
    const vw2_ilcol_key_t *key = _il2d_blu_ctx.key;
    vfft_il2p_fn ff[8], fb[8];
    forms[0] = 0;
    if (!W || W->vw2_off_2d || N2 == 0 || !key)
        return 0;
    /* The chain of M that the row of the plan holds: the builder read it, checked that its
     * product is the M of the row, and handed it over here. It is never read from the row
     * M x N2 in scrambled order. That row belongs to a plan of its own, and to record there
     * would replace its chain, and with the chain its width, its forms and its threading. */
    if (_il2d_blu_ctx.rep_R && _il2d_blu_ctx.rep_nst > 0 &&
        _il2d_chain_prod(_il2d_blu_ctx.rep_R, _il2d_blu_ctx.rep_nst) == M)
    {
        memcpy(Rs, _il2d_blu_ctx.rep_R,
               (size_t)_il2d_blu_ctx.rep_nst * sizeof(int));
        *nst = _il2d_blu_ctx.rep_nst;
        if (getenv("VFFT_IL2D_LOG"))
            fprintf(stderr, "[il2d] blu inner M=%d x %zu: replay chain src=wisdom\n", M, N2);
        if (_il2d_resolve(Rs, *nst, ff, fb))
            _il2d_forms_serve_key(W, cfg, key, "bluforms", M, N2,
                                  Rs, *nst, ff, fb, forms, fsz, 1, 0);
        return 1;
    }
    {
        int cand[VFFT_IL2D_POOL_MAX][8], lens[VFFT_IL2D_POOL_MAX];
        int cur[8], ncand = 0, dropped = 0, win;
        double bns = 0;
        _il2d_enum_rec(M, 0, cur, cand, lens, &ncand, &dropped);
        if (ncand < 1)
            return 0;
        //! A replay takes the chain of M that its row hands over, or refuses before the race.
        if (ncand > 1 && vfft_replaying())
        {
            char kb[224];
            vw2_ilcol_key_text(key, kb, sizeof kb);
            vfft_replay_refuse("the Bluestein of the column pass of %s: no chain of its convolution M = %d on the row "
                               "that this build reads (blu=%d chain=)", kb, M, M);
            return -1;
        }
        //! The chain of M runs without bands; an enumerator that drops candidates warns itself.
        win = (ncand > 1) ? _il2d_race_chains(M, N2, ncand, cand, lens, &bns, 0, /*banded=*/0, NULL, 1, NULL, 0) : 0;
        if (win == VFFT_IL2D_RACE_OOM)
            return -1; //! out of memory, which the race recorded
        if (win < 0)
            return 0;
        memcpy(Rs, cand[win], sizeof cand[win]);
        *nst = lens[win];
        /* The winner is recorded on the row of the plan, as chain= and blu=M, with a time of 0,
         * so that a row which exists is updated field by field and keeps its other choices.
         * Only when this build is the plan itself: for a candidate that is only being raced,
         * chain= keeps the chain of N until the race has a winner. */
        if (_il2d_blu_ctx.commit)
        {
            vw2_ilcol_chain_bank(&W->vw2, key, Rs, *nst,
                                 -1, -1, -1, -1, -1, M, 0.0);
            _vw2_persist(W, cfg);
        }
        if (getenv("VFFT_IL2D_LOG"))
            fprintf(stderr, "[il2d] blu inner M=%d x %zu: chain race -> %d candidates,"
                            " winner %s\n",
                    M, N2, ncand,
                    _il2d_blu_ctx.commit ? "banked on the cell's row"
                                         : "(N-arm arm, unbanked)");
        if (_il2d_resolve(Rs, *nst, ff, fb))
            _il2d_forms_serve_key(W, cfg, key, "bluforms", M, N2,
                                  Rs, *nst, ff, fb, forms, fsz, 1, 0);
        return 1;
    }
}

/*! Candidate of the race of the forms on several threads: the candidate through the threaded
 *  column pass, over a descriptor of its own. Where the threaded pass cannot run, the serial
 *  pass stands in for it. */
static void _il2d_arm_forms_mt(void *v)
{
    _il2d_race_ctx_t *c = (_il2d_race_ctx_t *)v;
    vfft_ilcol_t cv;
    memset(&cv, 0, sizeof cv);
    cv.N = c->N1;
    cv.rn = c->N2;
    cv.nst = c->nst;
    memcpy(cv.R, c->R, (size_t)c->nst * sizeof cv.R[0]);
    memcpy(cv.L, c->Ls, (size_t)c->nst * sizeof cv.L[0]);
    memcpy(cv.f, c->ff, (size_t)c->nst * sizeof cv.f[0]);
    memcpy(cv.tf, c->tf, (size_t)c->nst * sizeof cv.tf[0]);
    cv.nat = c->nat;
    cv.natperm = (int *)c->perm;
    cv.natscr = c->nscr;
    if (!_il2d_cols_mt_desc(&cv, c->N1, c->z, c->z, 0, c->T, c->nat ? c->nstage : NULL, -1))
        _il2d_arm_chain(v);
}
/*!
 * @brief Races the forms of the stages of a column pass, one stage at a time.
 *
 * Some radices have more than one kernel form (vfft_il2p_col_forms): the blocked forms of
 * radix 32 and 64, and the half-store forms of the last stage. The race goes through the
 * stages that have a choice. The forms of a stage are timed on the whole column pass, with
 * the other stages at their current choice: the pass is the only thing that a form changes.
 * The race has the frame of the chain race, on a plane at the pitch of the pass itself, so
 * that the candidates meet the pitch that the plan has. The default form of the kernel
 * table keeps a tie, and another form has to beat it by the margin of the races
 * (VFFT_RACE_HYST).
 *
 * On several threads, a 2D real plan times every form through the pass that it runs: the
 * stages and blocks of a natural chain, with its own map, scratch and staging, and the
 * strips otherwise. On one thread it is the scrambled pass in place. A lane-major batch
 * (lm = 1) runs its last stage at its natural stride, so its natural candidates run without
 * the staging.
 *
 * @param N1     the rows
 * @param N2     the columns: the row of the pass, in complex values
 * @param Rs     the radices of the chain
 * @param nst    the stages
 * @param ff     the forward kernels; receives those of the chosen forms
 * @param fb     the backward kernels; receives those of the chosen forms
 * @param forms  receives the names of the chosen forms, joined by dots; "" without a choice
 * @param fsz    the size of forms
 * @param half   1: the half-store forms of the last stage are candidates (the 2D R2C plan
 *               only: _il2d_forms_serve_key)
 * @param Tw     the thread count
 * @param nat    1: natural order
 * @param lm     1: a lane-major batch
 * @return 1 when a stage had a choice; 0 otherwise
 */
static int _il2d_race_forms(int N1, size_t N2, const int *Rs, int nst,
                            vfft_il2p_fn *ff, vfft_il2p_fn *fb, char *forms,
                            size_t fsz, int half, int Tw, int nat, int lm)
{
    const size_t T = (size_t)N1 * N2;
    const char *pick[8];
    int Ls[8], s, any = 0, off = 0;
    vfft_real *tf[8], *tb[8], *z, *zseed;
    int *perm = NULL; //! of a natural chain: its map, its scratch and its staging
    vfft_real *nscr = NULL, *nstage = NULL;
    const int natpass = Tw > 1 && nat && nst > 1;
    _il2d_ip_reset_t zrs;
    size_t i;
    forms[0] = 0;
    for (s = 0; s < nst; s++)
    {
        const char *nm[VFFT_IL2P_COL_MAXFORMS];
        if (vfft_il2p_col_forms(Rs[s], half && s == nst - 1, nm) > 1)
            any = 1;
        pick[s] = nm[0];
    }
    if (!any)
        return 0;
    //! Aligned planes, as a plan runs on; zseed is the copy from which the reset lays z again.
    z = (vfft_real *)vfft_aligned_alloc(2 * T * sizeof(vfft_real));
    zseed = (vfft_real *)vfft_aligned_alloc(2 * T * sizeof(vfft_real));
    if (!z || !zseed)
    {
        vfft_aligned_free(z);
        vfft_aligned_free(zseed);
        return 0;
    }
    for (i = 0; i < 2 * T; i++)
        z[i] = 1.0 + 1e-6 * (double)(i & 1023);
    memcpy(zseed, z, 2 * T * sizeof(vfft_real));
    zrs.p = z;
    zrs.seed = zseed;
    zrs.n = 2 * T;
    if (_il2d_build_tables(N1, nst, Rs, Ls, tf, tb))
    {
        vfft_aligned_free(z);
        vfft_aligned_free(zseed);
        return 0;
    }
    if (natpass)
    {
        perm = _il2d_nat_perm(Rs, nst, N1);
        nscr = (vfft_real *)vfft_aligned_alloc(2 * T * sizeof(vfft_real));
        if (!lm)
            nstage = _il2d_stage_alloc(Tw, 64, N2); //! the last radix is at most 64
        //! Without them there is no natural pass to time: the scrambled strips stand in.
        if (!perm || !nscr || (!lm && !nstage))
        {
            free(perm);
            vfft_aligned_free(nscr);
            _il2d_stage_free(nstage);
            perm = NULL;
            nscr = NULL;
            nstage = NULL;
        }
    }
    for (s = 0; s < nst; s++)
    {
        const char *nm[VFFT_IL2P_COL_MAXFORMS], *an[VFFT_IL2P_COL_MAXFORMS];
        const int last = (s == nst - 1);
        vfft_il2p_fn ffa[VFFT_IL2P_COL_MAXFORMS][8], fba[VFFT_IL2P_COL_MAXFORMS][8];
        _il2d_race_ctx_t rc[VFFT_IL2P_COL_MAXFORMS];
        vfft_race_arm_t arm[VFFT_IL2P_COL_MAXFORMS];
        /* The minimum of 3 samples, the plane laid again before each. Candidates on one thread
         * pause before the race (VFFT_RACE_PACE_MS); threaded ones run two untimed passes of
         * each first, and do not pause. */
        vfft_race_proto_t proto = {3, 1, VFFT_RACE_MIN, 0, 0, _il2d_ip_reset, &zrs, 1};
        double ns[VFFT_IL2P_COL_MAXFORMS];
        if (Tw > 1)
        {
            proto.warm = 2;
            proto.pace = 0;
        }
        const int nf = vfft_il2p_col_forms(Rs[s], half && last, nm);
        int f, na = 0, win = 0;
        if (nf < 2)
            continue;
        /* A form without a pair of kernels at this stage is no candidate. The backward of a
         * half-store form is the kernel with whole stores. */
        for (f = 0; f < nf; f++)
        {
            memcpy(ffa[na], ff, sizeof ffa[na]);
            memcpy(fba[na], fb, sizeof fba[na]);
            ffa[na][s] = last ? vfft_il2p_n1c_form_fn(Rs[s], nm[f], 0)
                              : vfft_il2p_t2c_form_fn(Rs[s], nm[f], 0);
            fba[na][s] = last ? vfft_il2p_n1c_form_fn(Rs[s], nm[f], 1)
                              : vfft_il2p_t2c_form_fn(Rs[s], nm[f], 1);
            if (!ffa[na][s] || !fba[na][s])
                continue;
            memset(&rc[na], 0, sizeof rc[na]);
            rc[na].z = z;
            rc[na].ok = 1;
            rc[na].N1 = N1;
            rc[na].N2 = N2;
            rc[na].nst = nst;
            rc[na].R = Rs;
            rc[na].Ls = Ls;
            rc[na].ff = ffa[na];
            rc[na].tf = tf;
            rc[na].nat = perm != NULL;
            rc[na].perm = perm;
            rc[na].nscr = nscr;
            rc[na].nstage = nstage;
            rc[na].T = Tw;
            an[na] = nm[f];
            arm[na].name = nm[f];
            arm[na].run = Tw > 1 ? _il2d_arm_forms_mt : _il2d_arm_chain;
            arm[na].ctx = &rc[na];
            na++;
        }
        //! Nothing to race without a second form, or when the default itself did not build.
        if (na < 2 || strcmp(an[0], nm[0]))
            continue;
        //! The runs in a sample are sized on the default form.
        proto.reps = _il2d_race_reps(arm[0].run, arm[0].ctx, (double)N1);
        vfft_race_run(&proto, arm, na, ns);
        //! To take the stage, a form beats the default by the margin, and the best so far.
        for (f = 1; f < na; f++)
            if (vfft_race_beats(ns[f], ns[0], VFFT_RACE_HYST) && ns[f] < ns[win])
                win = f;
        pick[s] = an[win];
        ff[s] = ffa[win][s];
        fb[s] = fba[win][s];
        if (getenv("VFFT_IL2D_LOG"))
        {
            fprintf(stderr, "[il2d] forms %dx%zu stage %d r%d%s:", N1, N2, s, Rs[s],
                    Tw > 1 ? (perm ? " (the threaded natural pass)" : " (the threaded pass)") : "");
            for (f = 0; f < na; f++)
                fprintf(stderr, " %s %.0f ns%s", an[f], ns[f], f == win ? "*" : "");
            fprintf(stderr, "\n");
        }
    }
    for (s = 0; s < nst; s++)
    {
        vfft_aligned_free(tf[s]);
        vfft_aligned_free(tb[s]);
    }
    vfft_aligned_free(z);
    vfft_aligned_free(zseed);
    free(perm);
    vfft_aligned_free(nscr);
    _il2d_stage_free(nstage);
    for (s = 0; s < nst && off < (int)fsz - 8; s++)
        off += snprintf(forms + off, fsz - off, "%s%s", s ? "." : "", pick[s]);
    return 1;
}

/*! Sets the forms of the stages of a 2D plan at create. In order: the environment; the forms=
 *  recorded on the row of the chain; the race of the forms, whose result is recorded on that
 *  row. Without a store, or without a choice, the default forms of the kernel table stand.
 *  ff and fb come in holding the defaults. */
static void _il2d_forms_serve(struct vfft_wisdom_s *W,
                              const vfft_cfg_t *cfg, int is_real, int N1,
                              int N2, const int *Rs, int nst,
                              vfft_il2p_fn *ff, vfft_il2p_fn *fb,
                              char *forms, size_t fsz, int ord)
{
    //! One body for every plan: the key of a 2D plan, then the function that works by key.
    const vw2_ilcol_key_t ck = {2, N1, N2, 0, ord, 0, is_real};
    _il2d_forms_serve_key(W, cfg, &ck, "forms", N1, (size_t)N2, Rs, nst, ff, fb, forms, fsz, 1, 0);
}

/*!
 * @brief Runs one heat of the chain race: the chains idx[0 .. n) as the candidates of one
 *        race.
 *
 * The tables of every chain that builds, and its map for natural order, are built first.
 * Then every candidate is sampled once in each round, and the rounds alternate their order,
 * so that a drift of the machine (a throttled state lasts minutes) reaches all the chains
 * alike. Timed one after another, each in a burst of its own, two runs on a cold machine
 * chose different chains. The minimum of 3 samples counts, each of about 0.3 ms of executes
 * (_il2d_race_reps).
 *
 * With banded = 1, a chain is timed in the forms that the plan runs: the walk without bands,
 * and the banded walk at every width that the rule of the bands allows for it, each out of
 * place from z into zo. Its score is its best form. With banded = 2 it is those forms
 * without the widths, and with banded = 0 the pass without bands alone, in place, as the
 * Bluestein of a column axis runs its chain. The candidates of one heat stay within
 * VFFT_RACE_MAX_ARMS: the caller sizes its heats by the widths.
 *
 * A lane-major batch (lm != NULL) never runs banded, nor with a staged last stage. Its
 * candidates are the serial forms in which its create runs the chain, each through the pass
 * of that create on a plan that holds the chain (_lm_chain_arm), in the placement and the
 * direction of the plan; in place, the plane is laid again from zseed before every sample.
 * The score of a chain is its best form, and lm->wc names the serial form of the winner. On
 * several threads, a natural chain is also timed in every threaded form of its transposed
 * pass that can run (_lm_chain_mt_forms), because the cost of those forms follows the
 * chain. lm->mt names the threaded form that won (-1: a serial one), and the lane-major race
 * keeps the chain with its form.
 *
 * @param N1      the rows
 * @param N2      the columns, or the lanes
 * @param cand    the pool of chains
 * @param lens    the number of stages of each chain
 * @param idx     the chains of this heat, as indices into the pool
 * @param n       how many
 * @param nat     1: natural order
 * @param z       the plane
 * @param zseed   the saved copy of z, laid again before every sample where the candidates
 *                run in place (banded = 0, or a lane-major batch in place)
 * @param nscr    the plane before the last stage, for natural order
 * @param nstage  the staging of the last stage
 * @param wns     receives the time of the winner
 * @param zo      the destination plane of the forms out of place
 * @param banded  0, 1 or 2: see above
 * @param wwl     receives the band width of the winner; may be NULL
 * @param T       the thread count
 * @param lm      the forms of a lane-major batch, or NULL
 * @param zn      the size of the planes, in doubles
 * @param np      the pitch at which the serial natural candidates lay nscr and the staging
 *                (_il2d_key_np); 0: N2
 * @return the index of the winner in the pool; -1 when no candidate builds
 */
static int _il2d_race_heat(int N1, size_t N2, int (*cand)[8], const int *lens, const int *idx, int n,
                           int nat, vfft_real *z, const vfft_real *zseed, vfft_real *nscr, vfft_real *nstage, double *wns,
                           vfft_real *zo, int banded, int *wwl, int T, _il2d_lmform_t *lm, size_t zn, size_t np)
{
    struct
    {
        vfft_il2p_fn ff[8], fb[8];
        int Ls[8];
        vfft_real *tf[8], *tb[8];
        int *perm;
        int ci;
        struct vfft_plan_s *lmh; //! a lane-major batch: the plan that holds this chain
    } cb[VFFT_IL2D_HEAT];
    _il2d_race_ctx_t rc[VFFT_RACE_MAX_ARMS];
    vfft_race_arm_t arms[VFFT_RACE_MAX_ARMS];
    double ns[VFFT_RACE_MAX_ARMS];
    int armc[VFFT_RACE_MAX_ARMS]; //! the chain of each candidate, as an index into cb
    int na = 0, nc = 0, a, s2, k, win = -1;
    *wns = 1e300;
    if (wwl)
        *wwl = 0;
    for (k = 0; k < n && nc < VFFT_IL2D_HEAT; k++)
    {
        const int ci = idx[k];
        int *perm = NULL;
        int wlc[14], nwl = 0, w, tarm = 0, tarms[10], tmsw[10];
        if (!_il2d_resolve(cand[ci], lens[ci], cb[nc].ff, cb[nc].fb))
            continue;
        if (nat && lens[ci] > 1)
        {
            perm = _il2d_nat_perm(cand[ci], lens[ci], N1);
            if (!perm)
                continue; //! no natural order for this chain: no candidate
        }
        if (_il2d_build_tables(N1, lens[ci], cand[ci], cb[nc].Ls, cb[nc].tf, cb[nc].tb))
        {
            free(perm);
            continue;
        }
        cb[nc].lmh = NULL;
        /* A lane-major batch: the serial forms in which its create runs this chain, on a plan
         * that holds it. A chain that the create cannot hold is no candidate: for a real
         * batch, a chain for which the order of the fold cannot be derived. */
        if (lm)
        {
            cb[nc].lmh = _lm_chain_plan(lm, N1, N2, lens[ci], cand[ci], cb[nc].Ls, cb[nc].ff, cb[nc].fb,
                                        cb[nc].tf, cb[nc].tb, nat && perm != NULL, perm, nscr);
            if (cb[nc].lmh)
                nwl = _lm_chain_forms(lm, N1, N2, cand[ci], nat && perm != NULL, wlc);
            /* On several threads, a natural chain is timed in every threaded form too. The
             * chain that runs best on one core is not the one that runs best on T threads: the
             * cost of the tile follows the first radix, which sets the sub-transforms that the
             * workers share, and the cost of the form by stages follows the digits into which
             * each stage is cut. So every chain is timed in each threaded form of the
             * transposed pass that can run here, beside its forms on one thread, and the
             * winner brings its form with it. */
            if (cb[nc].lmh && T > 1)
                tarm = _lm_chain_mt_forms(cb[nc].lmh, T, tarms, tmsw);
        }
        else if (banded == 1) //! banded = 2: no widths (il/planning/policy_il.h)
            nwl = _il2d_race_widths(N1, N2, lens[ci], cb[nc].Ls, wlc, 14);
        /* No plan holds the chain, or the heat is full: a chain that does not fit waits for the
         * next heat. The caller sizes the heats so that this is rare. */
        if ((lm && !cb[nc].lmh) || na + (lm ? 0 : 1) + nwl + tarm > VFFT_RACE_MAX_ARMS)
        {
            const int full = !lm || cb[nc].lmh;
            for (s2 = 0; s2 < lens[ci]; s2++)
            {
                vfft_aligned_free(cb[nc].tf[s2]);
                vfft_aligned_free(cb[nc].tb[s2]);
            }
            free(perm);
            _lm_chain_plan_free(cb[nc].lmh);
            if (full)
                break;
            continue;
        }
        cb[nc].perm = perm;
        cb[nc].ci = ci;
        //! w = -1: no bands. Then every width; for a lane-major batch, its serial forms.
        for (w = lm ? 0 : -1; w < nwl; w++)
        {
            _il2d_race_ctx_t c0 = {NULL, NULL, z, 0, 1, N1, (size_t)N2,
                                   lens[ci], cand[ci], cb[nc].Ls, cb[nc].ff, cb[nc].tf,
                                   nat && perm != NULL, perm, nscr, 0, nstage};
            c0.zo = zo;
            if (lm)
            {
                c0.h = cb[nc].lmh;
                c0.wc = wlc[w];
            }
            else
            {
                c0.wl = w < 0 ? 0 : wlc[w];
                c0.cut = w < 0 ? 0 : vfft_policy_il2d_wl_cut(N1, lens[ci], cb[nc].Ls, wlc[w]);
            }
            c0.T = T;
            c0.np = np;
            rc[na] = c0;
            arms[na].name = "chain";
            arms[na].run = lm                  ? _lm_chain_arm      //! lane-major: its serial form
                           : (T > 1 && banded) ? _il2d_arm_chain_mt //! the plan's threaded pass
                           : w < 0             ? (banded ? _il2d_arm_chain_oop : _il2d_arm_chain)
                                               : _il2d_arm_chain_banded;
            arms[na].ctx = &rc[na];
            armc[na] = nc;
            na++;
        }
        //! The threaded candidates: the plan of the chain on T threads, in each threaded form.
        for (w = 0; w < tarm; w++)
        {
            _il2d_race_ctx_t c0 = {NULL, NULL, z, 0, 1, N1, (size_t)N2,
                                   lens[ci], cand[ci], cb[nc].Ls, cb[nc].ff, cb[nc].tf,
                                   nat && perm != NULL, perm, nscr, 0, nstage};
            c0.zo = zo;
            c0.h = cb[nc].lmh;
            c0.wc = 0;
            c0.T = T;
            c0.lmarm = 1 + tarms[w];
            c0.lmmsw = tmsw[w];
            rc[na] = c0;
            arms[na].name = "chain";
            arms[na].run = _lm_chain_arm;
            arms[na].ctx = &rc[na];
            armc[na] = nc;
            na++;
        }
        nc++;
    }
    if (na > 0)
    {
        /* The minimum of 3 samples, the order reversed every other round. Candidates on one
         * thread pause before the race (VFFT_RACE_PACE_MS); threaded ones run two untimed
         * passes of each first and do not pause, because the pool parks its workers during a
         * pause of the race. */
        vfft_race_proto_t proto = {3, 1, VFFT_RACE_MIN, 1, 0, NULL, NULL, 1};
        _il2d_ip_reset_t hrs = {z, zseed, lm ? zn : 2 * (size_t)N1 * (size_t)N2};
        int best, anymt = 0;
        for (a = 0; a < na; a++)
            anymt |= rc[a].lmarm > 0;
        if ((T > 1 && banded && !lm) || anymt)
        {
            proto.warm = 2;
            proto.pace = 0;
        }
        //! Candidates in place transform their own output: the plane is laid again every sample.
        if ((!banded || lm) && zseed)
        {
            proto.reset = _il2d_ip_reset;
            proto.reset_ctx = &hrs;
        }
        /* The runs in a sample are sized on the first candidate of the heat. A candidate in
         * place grows the plane by the length that it transforms: 2 M for a 1D real batch. */
        proto.reps = _il2d_race_reps(arms[0].run, arms[0].ctx,
                                     lm       ? (lm->ip ? (lm->kind == 1 ? 2.0 * N1 : (double)N1) : 0.0)
                                     : banded ? 0.0
                                              : (double)N1);
        best = vfft_race_run(&proto, arms, na, ns);
        if (best >= 0)
        {
            win = cb[armc[best]].ci;
            *wns = ns[best];
            if (wwl)
                *wwl = rc[best].wl;
            /* The serial lane tile of the winner: that of the winning candidate, or, where a
             * threaded form won, that of the best serial form of the same chain. And the
             * threaded form that won; -1 for a serial one. */
            if (lm)
            {
                int bs = best;
                lm->mt = rc[best].lmarm - 1;
                lm->msw = rc[best].lmarm ? rc[best].lmmsw : 0;
                if (rc[best].lmarm)
                {
                    bs = -1;
                    for (a = 0; a < na; a++)
                        if (armc[a] == armc[best] && !rc[a].lmarm && (bs < 0 || ns[a] < ns[bs]))
                            bs = a;
                }
                lm->wc = bs >= 0 ? rc[bs].wc : 0;
            }
        }
        if (getenv("VFFT_IL2D_LOG"))
        {
            static const char *mtn[3] = {"/by-stage", "/dense-lanes", "/tile"};
            fprintf(stderr, "[il2d] chain race %dx%zu (%s%s): %d chain(s), %d arm(s)", N1, N2,
                    nat ? "nat" : "scr",
                    lm                  ? (lm->ip ? (anymt ? ", the lane-major forms one-thread and threaded, in place"
                                                           : ", the lane-major serial forms, in place")
                                                  : (anymt ? ", the lane-major forms one-thread and threaded" : ", the lane-major serial forms"))
                    : (T > 1 && banded) ? ", the threaded pass"
                                        : "",
                    nc, na);
            for (a = 0; a < na; a++)
            {
                int q;
                fprintf(stderr, " ");
                for (q = 0; q < lens[cb[armc[a]].ci]; q++)
                    fprintf(stderr, "%s%d", q ? "." : "", cand[cb[armc[a]].ci][q]);
                if (lm && rc[a].lmarm)
                    fprintf(stderr, "%s%s%d", mtn[rc[a].lmarm - 1], rc[a].lmmsw ? "/" : "", rc[a].lmmsw ? rc[a].lmmsw : 0);
                else if (lm)
                    fprintf(stderr, "/sw%d", rc[a].wc);
                else if (rc[a].wl > 0)
                    fprintf(stderr, "/wl%d", rc[a].wl);
                fprintf(stderr, "=%.0f", ns[a]);
            }
            fprintf(stderr, " -> arm %d\n", best);
        }
    }
    for (a = 0; a < nc; a++)
    {
        for (s2 = 0; s2 < lens[cb[a].ci]; s2++)
        {
            vfft_aligned_free(cb[a].tf[s2]);
            vfft_aligned_free(cb[a].tb[s2]);
        }
        free(cb[a].perm);
        _lm_chain_plan_free(cb[a].lmh);
    }
    return win;
}

/*!
 * @brief Races a whole pool of chains, in heats, and returns the winner.
 *
 * The pool is cut into even heats of at most VFFT_IL2D_HEAT chains; the winners of the heats
 * are raced again in the same way, until one is left. So every chain of the pool is timed,
 * and each race stays small enough for its candidates to meet the same state of the
 * machine.
 *
 * @param N1       the rows
 * @param N2       the columns; the lanes of a lane-major batch
 * @param ncand    the chains in the pool
 * @param cand     the pool
 * @param lens     the number of stages of each chain
 * @param best_ns  receives the time of the winner, from the last race that it ran
 * @param nat      1: natural order
 * @param banded   the forms in which a chain is timed: see _il2d_race_heat
 * @param best_wl  receives the band width of the winner; may be NULL
 * @param Tw       the thread count
 * @param lm       a lane-major batch: every chain is timed in the serial forms in which its
 *                 create runs it, in the placement of the plan, and the lane tile of the
 *                 winner comes back in lm->wc. NULL for every other plan
 * @param np       the pitch at which the serial walk of the plan lays the natural pass's own
 *                 buffers (_il2d_key_np); 0: N2. The rows of nscr are sized for it
 * @return the index of the winner; -1 when no candidate builds; VFFT_IL2D_RACE_OOM when the
 *         planes could not be allocated: nothing is raced, and a warning gives the cause
 */
static int _il2d_race_chains(int N1, size_t N2, int ncand, int (*cand)[8],
                             const int *lens, double *best_ns, int nat, int banded, int *best_wl, int Tw,
                             _il2d_lmform_t *lm, size_t np)
{
    const size_t T = (size_t)N1 * N2;
    /* The size of the planes, in doubles. The candidate of a 1D real lane-major batch runs the
     * executor of the batch, whose spectrum side has M + 1 rows of K bins: 2 K doubles more
     * than the N K reals. */
    const size_t zn = 2 * T + ((lm && lm->kind == 1) ? 2 * (size_t)N2 : 0);
    /* The planes are aligned, as every plane that a plan runs on. lmip: a lane-major batch in
     * place, which has one plane, laid again from its saved copy. nslot: the slots of the
     * staging, one for each worker of the threaded candidates. zo: the destination of the
     * forms out of place. zseed: the copy from which the reset lays z again, for candidates
     * in place. nstage: the staging; the last radix is at most 64. */
    const int lmip = lm && lm->ip;
    const size_t nslot = (size_t)(Tw > 1 ? Tw : 1);
    vfft_real *z = (vfft_real *)vfft_aligned_alloc(zn * sizeof(vfft_real));
    vfft_real *zo = !banded ? NULL : lmip ? z
                                          : (vfft_real *)vfft_aligned_alloc(zn * sizeof(vfft_real));
    vfft_real *zseed = (banded && !lmip) ? NULL : (vfft_real *)vfft_aligned_alloc(zn * sizeof(vfft_real));
    vfft_real *nscr = nat ? (vfft_real *)vfft_aligned_alloc(2 * (size_t)N1 * VFFT_IL2D_NAT_CAP(N2) * sizeof(vfft_real)) : NULL;
    vfft_real *nstage = (nat && !lm) ? _il2d_stage_alloc((int)nslot, 64, N2) : NULL;
    int *surv = (int *)vfft_plain_malloc((size_t)(ncand > 0 ? ncand : 1) * sizeof(int));
    int *next = (int *)vfft_plain_malloc((size_t)(ncand > 0 ? ncand : 1) * sizeof(int));
    /* The chains in one heat: VFFT_IL2D_HEAT, or as many as the limit of candidates holds when
     * every chain brings its widths: the walk without bands and at most 14 widths. A
     * lane-major chain brings its serial forms: the walk or the whole plane, and at most the
     * widths of the serial list. */
    int lad[6];
    /* A lane-major chain: the whole plane as one strip too; and, on several threads, its
     * threaded forms: by stages, the tile, and the dense lanes over the range of each worker
     * and in strips of each width of the threaded list. */
    const int lmn = lm ? 2 + _il2d_sw_ladder(N1, N2, 1, lad, 6) + (Tw > 1 ? 3 + _il2d_sw_ladder(N1, N2, Tw, lad, 6) : 0) : 1;
    const int heat = lm            ? (VFFT_RACE_MAX_ARMS / lmn < VFFT_IL2D_HEAT ? VFFT_RACE_MAX_ARMS / lmn : VFFT_IL2D_HEAT)
                     : banded == 1 ? (VFFT_RACE_MAX_ARMS / 15 < VFFT_IL2D_HEAT ? VFFT_RACE_MAX_ARMS / 15 : VFFT_IL2D_HEAT)
                                   : VFFT_IL2D_HEAT;
    int ns = ncand, win = -1, wwl = 0, i, rounds = 0, heats = 0;
    double wns = 1e300;
    size_t q;
    if (best_wl)
        *best_wl = 0;
    /* Out of memory: the planes that the candidates run on (z, its destination or its saved
     * copy, and nscr for natural order; for a lane-major batch its scratch, and for a 1D real
     * batch its plane and twiddles), or the staging. The race is refused with that cause,
     * and nothing is raced: without the staging, a race would time a form that is not the
     * one that the plan runs. */
    if (!z || (banded && !zo) || ((!banded || lmip) && !zseed) || (nat && !nscr) || (nat && !lm && !nstage) ||
        !surv || !next || (lm && !_lm_chain_open(lm, N1, N2, nat)))
    {
        const double mb = (2.0 * (double)zn + (nat ? 2.0 * (double)T : 0.0) + ((lm && lm->kind == 1) ? 2.0 * (double)T : 0.0)) *
                              (double)sizeof(vfft_real) / 1048576.0 +
                          ((nat && !lm) ? (double)nslot * (double)vfft_apart_stride(_il2d_stage_slot_bytes(64, N2)) / 1048576.0 : 0.0);
        vfft_aligned_free(z);
        if (zo != z)
            vfft_aligned_free(zo);
        vfft_aligned_free(zseed);
        vfft_aligned_free(nscr);
        _il2d_stage_free(nstage);
        free(surv);
        free(next);
        _vfft_warn("vfft_create: IL column pass %dx%zu: out of memory (measuring its chains needs %.1f MB of planes)",
                   N1, N2, mb);
        return VFFT_IL2D_RACE_OOM;
    }
    for (q = 0; q < zn; q++)
        z[q] = 1.0 + 1e-6 * (double)(q & 1023);
    if (zseed)
        memcpy(zseed, z, zn * sizeof(vfft_real));
    for (i = 0; i < ncand; i++)
        surv[i] = i;
    while (ns > 0)
    {
        const int nh = (ns + heat - 1) / heat;
        int h, nn = 0;
        rounds++;
        heats += nh;
        for (h = 0; h < nh; h++)
        {
            const int lo = (int)((long)ns * h / nh), hi = (int)((long)ns * (h + 1) / nh);
            double hns;
            int hwl = 0;
            const int w = _il2d_race_heat(N1, N2, cand, lens, surv + lo, hi - lo, nat, z, zseed, nscr, nstage, &hns,
                                          zo, banded, &hwl, Tw, lm, zn, np);
            if (w >= 0)
            {
                next[nn++] = w;
                win = w;
                wns = hns;
                wwl = hwl;
            }
        }
        if (nh == 1)
            break; //! one heat: its winner wins the race
        memcpy(surv, next, (size_t)nn * sizeof(int));
        ns = nn;
        win = -1;
        wns = 1e300;
    }
    if (getenv("VFFT_IL2D_LOG") && heats > 1)
        fprintf(stderr, "[il2d] chain race %dx%zu (%s): %d chain(s) in %d heat(s) over %d round(s)\n",
                N1, N2, nat ? "nat" : "scr", ncand, heats, rounds);
    if (best_wl)
        *best_wl = wwl;
    if (lm)
        _lm_chain_close(lm);
    vfft_aligned_free(z);
    if (zo != z)
        vfft_aligned_free(zo);
    vfft_aligned_free(zseed);
    vfft_aligned_free(nscr);
    _il2d_stage_free(nstage);
    free(surv);
    free(next);
    *best_ns = wns;
    return win;
}

//! The context of the candidates of the race between the chain of N and the Bluestein of an axis.
typedef struct
{
    vfft_real *sc;
    int N1;
    size_t N2;
    int nst;
    const int *R;
    int *L;
    vfft_il2p_fn *f;
    vfft_real **tf;
    int M2, bnst;
    int *bR, *bL;
    vfft_il2p_fn *bf, *bb;
    vfft_real **btf, **btb;
    vfft_real *bchf, *bkf, *bscr;
    /* Natural order: the chain is timed in the pass that the plan will run, the natural pass,
     * and never in the scrambled pass, which the plan does not run. */
    int nat;
    const int *perm;
    vfft_real *nscr;
    int T;     //!< above 1: every candidate runs the threaded pass (_il2d_n1arm_mt)
    size_t np; //!< the row pitch of nscr in the serial natural candidate (_il2d_key_np); 0: N2
    /* A lane-major batch in natural order: its descriptor. The chain is then timed through the
     * transposed pass that the batch runs (il/rank1/lm_batch_il.h): by stages on several
     * threads, and else the pass through its scratch plane, in place on sc. NULL otherwise. */
    const vfft_ilcol_t *lmtx;
} _il2d_n1arm_ctx_t;
//! Both are defined in il/rank1/lm_batch_il.h.
static int _lmtx_mt(const vfft_ilcol_t *c, const vfft_real *src, vfft_real *dst, int bwd, int T);
static void _lmtx_st(const vfft_ilcol_t *c, const vfft_real *src, vfft_real *dst, int bwd, size_t wc);
#ifdef VFFT_FLOAT
static int _lmtx_signed(vfft_ilcol_t *c, int own); //!< likewise
#endif
/*! Runs a candidate of that race on several threads. The plan runs its column pass threaded,
 *  so the chain and the Bluestein are timed through the threaded pass: _il2d_cols_mt_desc
 *  over a descriptor of the candidate, as the chain race does (_il2d_arm_chain_mt). A
 *  choice that is timed on one thread can be several times slower on T threads than the
 *  other candidate. Returns 0 when the candidate cannot run on T threads: the caller then
 *  runs its serial pass. */
static int _il2d_n1arm_mt(const _il2d_n1arm_ctx_t *c, int blu)
{
    vfft_ilcol_t cv;
    if (c->T < 2)
        return 0;
    memset(&cv, 0, sizeof cv);
    cv.N = c->N1;
    cv.rn = c->N2;
    //! The Bluestein over the window of each worker, with the forward chirp and kernel.
    if (blu)
    {
        cv.blu = c->M2;
        cv.nst = c->bnst;
        memcpy(cv.R, c->bR, (size_t)c->bnst * sizeof cv.R[0]);
        memcpy(cv.L, c->bL, (size_t)c->bnst * sizeof cv.L[0]);
        memcpy(cv.f, c->bf, (size_t)c->bnst * sizeof cv.f[0]);
        memcpy(cv.b, c->bb, (size_t)c->bnst * sizeof cv.b[0]);
        memcpy(cv.tf, c->btf, (size_t)c->bnst * sizeof cv.tf[0]);
        memcpy(cv.tb, c->btb, (size_t)c->bnst * sizeof cv.tb[0]);
        cv.bluchf = c->bchf;
        cv.blukf = c->bkf;
        cv.bluscr = c->bscr;
    }
    else
    {
        cv.nst = c->nst;
        memcpy(cv.R, c->R, (size_t)c->nst * sizeof cv.R[0]);
        memcpy(cv.L, c->L, (size_t)c->nst * sizeof cv.L[0]);
        memcpy(cv.f, c->f, (size_t)c->nst * sizeof cv.f[0]);
        memcpy(cv.tf, c->tf, (size_t)c->nst * sizeof cv.tf[0]);
        cv.nat = c->nat;
        cv.natperm = (int *)c->perm;
        cv.natscr = c->nscr;
    }
    return _il2d_cols_mt_desc(&cv, c->N1, c->sc, c->sc, 0, c->T, NULL, -1);
}
//! Candidate: the chain of N.
static void _il2d_n1arm_chain(void *v)
{
    _il2d_n1arm_ctx_t *c = (_il2d_n1arm_ctx_t *)v;
    //! A lane-major batch in natural order: its transposed pass, in place on the plane.
    if (c->lmtx)
    {
        if (c->T > 1 && _lmtx_mt(c->lmtx, c->sc, c->sc, 0, c->T))
            return;
        _lmtx_st(c->lmtx, c->sc, c->sc, 0, 0);
        return;
    }
    if (_il2d_n1arm_mt(c, 0))
        return;
    if (c->nat)
        _il2d_col_pass_nat(c->sc, c->sc, c->N1, c->N2, c->np ? c->np : c->N2, c->nst, c->R, c->L,
                           c->f, c->tf, 0, c->perm, c->nscr, NULL);
    else
        _il2d_col_pass(c->sc, c->sc, c->N1, c->N2, c->N2, c->nst, c->R,
                       c->L, c->f, c->tf, 0);
}
//! Candidate: the Bluestein.
static void _il2d_n1arm_blu(void *v)
{
    _il2d_n1arm_ctx_t *c = (_il2d_n1arm_ctx_t *)v;
    if (_il2d_n1arm_mt(c, 1))
        return;
    _il2d_blu_cols(c->sc, c->sc, c->N1, c->N2, c->M2, c->bnst, c->bR, c->bL,
                   c->bf, c->bb, c->btf, c->btb, c->bchf, c->bkf, c->bscr);
}

static void _il2d_tpc_drop(vfft_ilcol_t *c);
static int _il2d_sw_ladder(int N1, size_t N2, int T, int *out, int max);
//! Frees the dense scratch of the strips.
static void _il2d_nat_sscr_free(vfft_ilcol_t *c)
{
    int t;
    if (c->natsscr)
    {
        for (t = 0; t < c->nnatsscr; t++)
            vfft_aligned_free(c->natsscr[t]);
        free(c->natsscr);
    }
    c->natsscr = NULL;
    c->nnatsscr = 0;
    c->natswcap = 0;
}
/*! Builds the dense scratch of the threaded strips: T blocks of N1 rows of
 *  _il2d_scr_cap(swcap) complex values, where swcap is the widest strip that a worker runs:
 *  the widest width of the list, or the whole range of a worker where that fits the L2. N2
 *  is a size_t: the columns of a lane-major batch are its lanes. Returns 1 when the
 *  descriptor has the scratch. */
static int _il2d_nat_sscr_build(vfft_ilcol_t *c, int N1, size_t N2, int T)
{
    int lad[6], nl, k, swcap = 0, t;
    if (!c->nat || T < 2 || c->natsscr)
        return c->natsscr != NULL;
    nl = _il2d_sw_ladder(N1, N2, T, lad, 6);
    for (k = 0; k < nl; k++)
        if (lad[k] > swcap)
            swcap = lad[k];
    /* Without a strip width (msw = 0) a worker runs its whole range, and the scratch holds the
     * widest of them (_il2d_lanes_widest). With a narrower scratch, the workers with the
     * wider range would leave the dense scratch for the walk in place, which is several times
     * slower. */
    {
        const size_t wmax = _il2d_lanes_widest(N2, T);
        if (wmax >= 2 && vfft_policy_fits_l2_lanes((size_t)N1, wmax) && wmax > (size_t)swcap)
            swcap = (int)wmax;
    }
    if (swcap < 2)
        return 0;
    c->natsscr = (vfft_real **)vfft_plain_calloc((size_t)T, sizeof *c->natsscr);
    if (!c->natsscr)
        return 0;
    for (t = 0; t < T; t++)
    {
        c->natsscr[t] = (vfft_real *)vfft_aligned_alloc(2 * (size_t)N1 * _il2d_scr_cap((size_t)swcap) * sizeof(vfft_real));
        if (!c->natsscr[t])
        {
            c->nnatsscr = t;
            _il2d_nat_sscr_free(c);
            return 0;
        }
    }
    c->nnatsscr = T;
    c->natswcap = swcap;
    /* VFFT_IL2D_DENSE is read once, here: workers that call getenv at the start of every phase
     * would queue on the lock of the C runtime on the environment. */
    {
        const char *dpin = vfft_dev_switch("VFFT_IL2D_DENSE");
        c->natdense = !(dpin && atoi(dpin) == 0);
    }
    return 1;
}
/*! Builds the strip scratch of the rows-first walk (one thread, _il2d_rfw_exec): one block of
 *  N1 rows of _il2d_scr_cap(w) complex values, where w is the widest strip that the plan
 *  runs. A block that holds that width already stays. Returns 0 when out of memory. */
static int _il2d_rfw_scr_build(vfft_ilcol_t *c, int N1, int w)
{
    if (!c->nat || w < 1)
        return 0;
    if (c->natsscr && c->nnatsscr >= 1 && c->natswcap >= w)
        return 1;
    _il2d_nat_sscr_free(c);
    c->natsscr = (vfft_real **)vfft_plain_calloc(1, sizeof *c->natsscr);
    if (!c->natsscr)
        return 0;
    c->natsscr[0] = (vfft_real *)vfft_aligned_alloc(2 * (size_t)N1 * _il2d_scr_cap((size_t)w) * sizeof(vfft_real));
    if (!c->natsscr[0])
    {
        free(c->natsscr);
        c->natsscr = NULL;
        return 0;
    }
    c->nnatsscr = 1;
    c->natswcap = w;
    c->natdense = 1;
    return 1;
}
/*! Lists the strip widths of a real plan. Its number of columns is N2/2 + 1, or a padded
 *  width, so no width has to divide it: every width below the range of a worker that keeps
 *  N1 x w complex values in the L2 is listed, and the last strip of a range is narrower. */
static int _il2d_real_sw_ladder(int N1, size_t rn, int T, int *out, int max)
{
    static const int SW[] = {8, 16, 32, 64, 128, 256};
    const size_t per = rn / (size_t)(T > 1 ? T : 1);
    int i, n = 0;
    for (i = 0; i < 6 && n < max; i++)
        if ((size_t)SW[i] < per && vfft_policy_fits_l2_lanes((size_t)N1, (size_t)SW[i]))
            out[n++] = SW[i];
    return n;
}
/*! Builds the dense scratch of the strips of a real plan: T blocks of N1 rows of
 *  _il2d_scr_cap(swcap) complex values, where swcap is the widest width of the list, or the
 *  whole range of a worker where that fits the L2. Returns 1 when the descriptor has the
 *  scratch at the end. */
static int _il2d_real_sscr_build(vfft_ilcol_t *c, int N1, size_t rn, int T)
{
    int lad[6], nl, k, swcap = 0, t;
    const size_t per = _il2d_lanes_widest(rn, T > 1 ? T : 1); //! the widest range of a worker
    if (!c->nat || T < 2 || c->natsscr)
        return c->natsscr != NULL;
    nl = _il2d_real_sw_ladder(N1, rn, T, lad, 6);
    for (k = 0; k < nl; k++)
        if (lad[k] > swcap)
            swcap = lad[k];
    if (per >= 2 && vfft_policy_fits_l2_lanes((size_t)N1, per) && (int)per > swcap)
        swcap = (int)per;
    if (swcap < 2)
        return 0;
    c->natsscr = (vfft_real **)vfft_plain_calloc((size_t)T, sizeof *c->natsscr);
    if (!c->natsscr)
        return 0;
    for (t = 0; t < T; t++)
    {
        c->natsscr[t] = (vfft_real *)vfft_aligned_alloc(2 * (size_t)N1 * _il2d_scr_cap((size_t)swcap) * sizeof(vfft_real));
        if (!c->natsscr[t])
        {
            c->nnatsscr = t;
            _il2d_nat_sscr_free(c);
            return 0;
        }
    }
    c->nnatsscr = T;
    c->natswcap = swcap;
    //! VFFT_IL2D_DENSE is read once, here: an execute calls no getenv.
    {
        const char *dpin = vfft_dev_switch("VFFT_IL2D_DENSE");
        c->natdense = !(dpin && atoi(dpin) == 0);
    }
    return 1;
}
/*! Frees everything that a column pass owns: its tables, the buffers of natural order, of the
 *  Bluestein and of the staged band, and the turned prime pass. Afterwards the descriptor
 *  holds nothing but zeros. */
static void _il2d_col_free(vfft_ilcol_t *c)
{
    int s;
    /* The engine of the Rader stage. Its tags, in the table slots of stage 0, are blocks of
     * this set of tables, and are freed with the tables below. */
    if (c->rd0)
    {
        _ilrd_col0_ctx_clear(c->rd0);
        if (_il2d_rd0_free_hook)
            _il2d_rd0_free_hook(c->rd0);
        c->rd0 = NULL;
    }
    for (s = 0; s < c->nst && s < 8; s++)
    {
#ifdef VFFT_FLOAT
        if (c->rec[s])
            c->tb[s] = NULL; //! one table for both directions (_lmtx_signed)
#endif
        vfft_aligned_free(c->tf[s]);
        vfft_aligned_free(c->tb[s]);
    }
    free(c->natperm);
    vfft_aligned_free(c->natscr);
    _il2d_nat_sscr_free(c);
    vfft_aligned_free(c->bluchf);
    vfft_aligned_free(c->bluchb);
    vfft_aligned_free(c->blukf);
    vfft_aligned_free(c->blukb);
    vfft_aligned_free(c->bluscr);
    vfft_aligned_free(c->bandscr);
    _il2d_tpc_drop(c);
    memset(c, 0, sizeof *c);
}

/*!
 * @brief Builds the engine of a Rader stage, for a column pass whose chain begins with a
 *        prime above the kernels (R[0] >= VFFT_IL2D_RADER_MIN).
 *
 * The engine is built once the chain is settled, and before any set of tables for the chain,
 * the descriptor's or those of the races: every such set names the engine through the tags
 * that _il2d_build_tables takes from the engine context of the build. The inner chain and
 * the width of the window come from the row of the column pass (rd=, rdw=) where the row
 * holds them.
 *
 * @param W         the wisdom bundle
 * @param cfg       the request
 * @param key       the key of the row of the column pass
 * @param c         the descriptor
 * @param p         the first radix of the chain
 * @param N         the rows
 * @param rn        the row, in complex values
 * @param T         the thread count: the engine has a work buffer for each thread
 * @param replayed  receives 1 when the engine came from the row; may be NULL
 * @return 1 when the stage has its engine, or the chain has no such stage; 0 when the engine
 *         could not be built
 */
static int _il2d_col_rd0_attach(struct vfft_wisdom_s *W, const vfft_cfg_t *cfg,
                                const vw2_ilcol_key_t *key, vfft_ilcol_t *c, int p, int N, size_t rn, int T,
                                int *replayed)
{
    int req[8], nreq = 0, Wr = 0;
    char rd[64] = "", rdw[16] = "";
    if (replayed)
        *replayed = 0;
    if (!VFFT_IL2D_RADER_RADIX(p) || c->rd0)
        return 1;
    /* The choice that the row holds for the stage (rd=, rdw=). It is not read when the request
     * recalibrates, nor without the row of the chain. */
    if (W && !W->vw2_off_2d && !cfg->recalibrate &&
        vw2_ilcol_forms_lookup_base(&W->vw2, key, "rd", rd, sizeof rd))
    {
        const char *q = rd;
        long prod = 1;
        while (*q && nreq < 8)
        {
            char *e;
            const long r = strtol(q, &e, 10);
            if (e == q || r < 2)
            {
                nreq = 0;
                break;
            }
            req[nreq++] = (int)r;
            prod *= r;
            if (*e == '.')
                q = e + 1;
            else if (*e == '\0')
                q = e;
            else
            {
                nreq = 0;
                break;
            }
        }
        if (nreq && prod != p - 1)
            nreq = 0;
        if (nreq && vw2_ilcol_forms_lookup_base(&W->vw2, key, "rdw", rdw, sizeof rdw))
            Wr = atoi(rdw);
    }
    c->rd0 = _ilrd_col0_build(p, N, rn, T < 1 ? 1 : T, nreq ? req : NULL, nreq, Wr > 0 ? (size_t)Wr : 0);
    //! A recorded inner chain that no longer builds: the default, and the race records again.
    if (!c->rd0 && nreq)
    {
        nreq = 0;
        c->rd0 = _ilrd_col0_build(p, N, rn, T < 1 ? 1 : T, NULL, 0, 0);
    }
    if (!c->rd0)
        return 0;
    if (replayed)
        *replayed = nreq > 0;
    if (getenv("VFFT_IL2D_LOG"))
    {
        char d[64];
        int w = 0;
        _ilrd_col0_desc(c->rd0, d, sizeof d, &w);
        fprintf(stderr, "[il2d] rader %dx%zu: stage 0 p=%d inner %s W=%d %s\n", N, rn, p, d, w,
                nreq ? "src=wisdom" : "(the default; the race follows)");
    }
    _ilrd_col0_ctx_set(c->rd0, N);
    return 1;
}

/*! Records the choice of the engine on the row of the column pass (rd=, rdw=). Nothing is
 *  recorded without the row: the row of a chain that was set by hand is made after the
 *  build, and the next create of the plan records. */
static void _il2d_col_rd0_bank(struct vfft_wisdom_s *W, const vfft_cfg_t *cfg,
                               const vw2_ilcol_key_t *key, const void *rd0, int N, size_t rn, const char *how)
{
    char d[64], wb[16];
    int w = 0, b1;
    if (!W || W->vw2_off_2d || !_ilrd_col0_desc(rd0, d, sizeof d, &w))
        return;
    snprintf(wb, sizeof wb, "%d", w);
    b1 = vw2_ilcol_forms_bank_base(&W->vw2, key, "rd", d);
    if (b1 && vw2_ilcol_forms_bank_base(&W->vw2, key, "rdw", wb))
        _vw2_persist(W, cfg);
    if (getenv("VFFT_IL2D_LOG"))
        fprintf(stderr, "[il2d] rader %dx%zu: %s -> inner %s W=%d, %s\n", N, rn, how, d, w,
                b1 ? "banked" : "not banked (no chain row)");
}
//! One candidate of the race of the engine: an engine of its own.
typedef struct
{
    _il2d_n1arm_ctx_t *h;
    vfft_ilrd_t *rd;
    char name[40];
} _il2d_rd0_arm_t;
//! Puts the engine of the candidate into the tag of stage 0, and runs the column pass.
static void _il2d_rd0_arm_run(void *v)
{
    _il2d_rd0_arm_t *a = (_il2d_rd0_arm_t *)v;
    ((_ilrd_ctab_t *)a->h->tf[0])->rd = a->rd;
    _il2d_n1arm_chain(a->h);
}
/*!
 * @brief Races the engine of the Rader stage of a column pass: its inner chain of length
 *        p - 1, and then the width of its window.
 *
 * Every candidate is an engine of its own, put into the tags of the stage and timed on the
 * column pass that the plan runs: the natural pass, or the plain pass, as the race between
 * the chain of N and the Bluestein times the chain. The winner stays in the stage, and is
 * recorded as rd= and rdw= on the row of the column pass. The race runs once for a plan: a
 * row that holds rd= builds its engine in _il2d_col_rd0_attach. The candidates are timed on
 * one thread at every thread count: the inner chain is a choice for each column.
 *
 * @param W    the wisdom bundle
 * @param cfg  the request
 * @param key  the key of the row of the column pass
 * @param c    the descriptor, with its engine built
 * @param N    the rows
 * @param rn   the row, in complex values
 * @param T    the thread count
 */
static void _il2d_col_rd0_race(struct vfft_wisdom_s *W, const vfft_cfg_t *cfg,
                               const vw2_ilcol_key_t *key, vfft_ilcol_t *c, int N, size_t rn, int T)
{
    vfft_ilrd_t *cur = (vfft_ilrd_t *)c->rd0, *win;
    _ilrd_inner_t cand[VFFT_ILRD_MAX_INNERS];
    _il2d_rd0_arm_t cx[VFFT_ILRD_MAX_INNERS + 4];
    vfft_race_arm_t arms[VFFT_ILRD_MAX_INNERS + 4];
    double ns[VFFT_ILRD_MAX_INNERS + 4];
    _il2d_n1arm_ctx_t h;
    _il2d_ip_reset_t rs;
    /* The minimum of 3 samples, the plane laid again before each. The candidates run on one
     * thread, and pause before the race (VFFT_RACE_PACE_MS). */
    vfft_race_proto_t proto = {3, 1, VFFT_RACE_MIN, 0, 0, _il2d_ip_reset, &rs, 1};
    const size_t scn = 2 * (size_t)N * rn;
    vfft_real *sc, *scs;
    int n, na = 0, i, best, nst_w, Rs_w[VFFT_ILRD_MAX_NST];
    size_t W_w, wc[4], q;
    const int p = cur ? cur->p : 0;
    if (!cur || !c->tf[0] || !c->tb[0] || c->blu)
        return;
    sc = (vfft_real *)vfft_aligned_alloc(scn * sizeof(vfft_real));
    scs = (vfft_real *)vfft_aligned_alloc(scn * sizeof(vfft_real));
    if (!sc || !scs)
    {
        vfft_aligned_free(sc);
        vfft_aligned_free(scs);
        return;
    }
    for (q = 0; q < scn; q++)
        sc[q] = 1.0 + 1e-6 * (double)(q & 511);
    memcpy(scs, sc, scn * sizeof(vfft_real));
    memset(&h, 0, sizeof h);
    h.sc = sc;
    h.N1 = N;
    h.N2 = rn;
    h.nst = c->nst;
    h.R = c->R;
    h.L = c->L;
    h.f = c->f;
    h.tf = c->tf;
    h.nat = c->nat;
    h.perm = c->natperm;
    h.nscr = c->natscr;
    h.np = _il2d_key_np(key, rn);
    h.lmtx = (key->lm && c->nat) ? c : NULL; //! lane-major, natural: through the transposed pass
    rs.p = sc;
    rs.seed = scs;
    rs.n = scn;
    n = _ilrd_enum_inners(p - 1, cand, VFFT_ILRD_MAX_INNERS);
    //! The inner chains, at the default width; the chain of the engine in place is among them.
    for (i = 0; i < n; i++)
    {
        vfft_ilrd_t *rd = (vfft_ilrd_t *)_ilrd_col0_build(p, N, rn, T < 1 ? 1 : T, cand[i].Rs, cand[i].nst, 0);
        int j, off = 0;
        if (!rd)
            continue;
        rd->fwdpre = cur->fwdpre; //! the twiddle placement of the pass, kept
        cx[na].h = &h;
        cx[na].rd = rd;
        cx[na].name[0] = '\0';
        for (j = 0; j < cand[i].nst && off < (int)sizeof cx[na].name - 6; j++)
            off += snprintf(cx[na].name + off, sizeof cx[na].name - (size_t)off, "%s%d", j ? "." : "", cand[i].Rs[j]);
        arms[na].name = cx[na].name;
        arms[na].run = _il2d_rd0_arm_run;
        arms[na].ctx = &cx[na];
        na++;
    }
    //! No candidate built: the default stays, and is recorded, so that the row gives it next time.
    if (na == 0)
    {
        vfft_aligned_free(sc);
        vfft_aligned_free(scs);
        _il2d_col_rd0_bank(W, cfg, key, cur, N, rn, "no inner candidate; the default");
        return;
    }
    ((_ilrd_ctab_t *)c->tf[0])->rd = cx[0].rd;
    proto.reps = _il2d_race_reps(_il2d_n1arm_chain, &h, (double)N);
    best = vfft_race_run(&proto, arms, na, ns);
    if (best < 0)
        best = 0;
    if (getenv("VFFT_IL2D_LOG"))
    {
        fprintf(stderr, "[il2d] rader %dx%zu p=%d inner race (reps=%d):", N, rn, p, proto.reps);
        for (i = 0; i < na; i++)
            fprintf(stderr, " %s=%.0f", cx[i].name, ns[i]);
        fprintf(stderr, " -> %s\n", cx[best].name);
    }
    win = cx[best].rd;
    memcpy(Rs_w, win->Rs, sizeof Rs_w);
    nst_w = win->nst;
    W_w = win->W;
    for (i = 0; i < na; i++)
        if (cx[i].rd != win)
            _ilrd_free(cx[i].rd);
    //! The widths around that of the winner: half, double, four times, and all the columns.
    na = 0;
    cx[na].h = &h;
    cx[na].rd = win;
    snprintf(cx[na].name, sizeof cx[na].name, "W%zu", W_w);
    arms[na].name = cx[na].name;
    arms[na].run = _il2d_rd0_arm_run;
    arms[na].ctx = &cx[na];
    na++;
    wc[0] = W_w / 2;
    wc[1] = W_w * 2;
    wc[2] = W_w * 4;
    wc[3] = _ilrd_one_window(win->ncol);
    for (i = 0; i < 4; i++)
    {
        vfft_ilrd_t *rd;
        int dup = 0, j;
        if (wc[i] < VFFT_ILRD_W_MIN || wc[i] > _ilrd_one_window(win->ncol) || wc[i] == W_w)
            continue;
        for (j = 1; j < na; j++)
            if (cx[j].rd->W == wc[i])
                dup = 1;
        if (dup)
            continue;
        rd = (vfft_ilrd_t *)_ilrd_col0_build(p, N, rn, T < 1 ? 1 : T, Rs_w, nst_w, wc[i]);
        if (!rd || rd->W == W_w)
        {
            if (rd)
                _ilrd_free(rd);
            continue;
        }
        rd->fwdpre = cur->fwdpre;
        cx[na].h = &h;
        cx[na].rd = rd;
        snprintf(cx[na].name, sizeof cx[na].name, "W%zu", rd->W);
        arms[na].name = cx[na].name;
        arms[na].run = _il2d_rd0_arm_run;
        arms[na].ctx = &cx[na];
        na++;
    }
    if (na > 1)
    {
        best = vfft_race_run(&proto, arms, na, ns);
        if (best < 0)
            best = 0;
        if (getenv("VFFT_IL2D_LOG"))
        {
            fprintf(stderr, "[il2d] rader %dx%zu p=%d width race:", N, rn, p);
            for (i = 0; i < na; i++)
                fprintf(stderr, " %s=%.0f", cx[i].name, ns[i]);
            fprintf(stderr, " -> %s\n", cx[best].name);
        }
        for (i = 0; i < na; i++)
            if (i != best)
                _ilrd_free(cx[i].rd);
        win = cx[best].rd;
    }
    vfft_aligned_free(sc);
    vfft_aligned_free(scs);
    //! The winner becomes the engine of the stage: in the tags, the descriptor and the context.
    ((_ilrd_ctab_t *)c->tf[0])->rd = win;
    ((_ilrd_ctab_t *)c->tb[0])->rd = win;
    _ilrd_col0_ctx_clear(cur);
    if (cur != win)
        _ilrd_free(cur);
    c->rd0 = win;
    _ilrd_col0_ctx_set(win, N);
    _il2d_col_rd0_bank(W, cfg, key, win, N, rn, "raced");
}

/*! Sets the forms of the stages of a column pass at create, by the key of its row: for any
 *  rank and any axis. In order: VFFT_IL2D_FORMS; the forms recorded on the row under `base`;
 *  the race of the forms, whose result is recorded there. _il2d_forms_serve is the same for
 *  the first axis of a 2D plan. */
static void _il2d_forms_serve_key(struct vfft_wisdom_s *W,
                                  const vfft_cfg_t *cfg,
                                  const vw2_ilcol_key_t *key, const char *base,
                                  int N, size_t rn,
                                  const int *Rs, int nst,
                                  vfft_il2p_fn *ff, vfft_il2p_fn *fb,
                                  char *forms, size_t fsz, int T, int nat)
{
    const char *pin = vfft_dev_switch("VFFT_IL2D_FORMS");
    /* The half-store forms of the last stage are candidates for the 2D R2C plan only: its
     * column pass runs in place at the pitch of the half-spectrum plane, and the last stage
     * is the one that stores to the plane. A C2R plan keeps its own list: its backward last
     * stage stores into the scratch plane, which is another question. A C2R plan that reads
     * a half-store form recorded by R2C runs the kernel with whole stores:
     * vfft_il2p_n1c_form_fn gives that kernel for the backward direction. */
    const int half = key->rank == 2 && key->real && cfg->transform == VFFT_R2C;
    int s, any = 0;
    forms[0] = 0;
    //! Which radices have a choice is asked of vfft_il2p_col_forms, and not repeated here.
    for (s = 0; s < nst; s++)
    {
        const char *nm[VFFT_IL2P_COL_MAXFORMS];
        if (vfft_il2p_col_forms(Rs[s], half && s == nst - 1, nm) > 1)
            any = 1;
    }
    if (!any)
        return;
    if (pin && *pin)
    {
        if (_il2d_apply_forms(Rs, nst, pin, ff, fb))
            snprintf(forms, fsz, "%s", pin);
        else
            _vfft_warn("VFFT_IL2D_FORMS=%s does not fit chain at %dx%zu - ignored",
                       pin, N, rn);
        return;
    }
    if (!W || W->vw2_off_2d)
        return;
    if (!cfg->recalibrate &&
        vw2_ilcol_forms_lookup_base(&W->vw2, key, base, forms, fsz))
    {
        if (_il2d_apply_forms(Rs, nst, forms, ff, fb))
        {
            if (getenv("VFFT_IL2D_LOG"))
                fprintf(stderr, "[il2d] %s %dx%zu: replay %s src=wisdom\n", base, N, rn, forms);
            return;
        }
        _vfft_warn("banked %s=%s does not fit chain at %dx%zu - re-racing",
                   base, forms, N, rn);
        (void)_il2d_resolve(Rs, nst, ff, fb);
    }
    if (_il2d_race_forms(N, rn, Rs, nst, ff, fb, forms, fsz, half, T, nat, key->lm) && forms[0])
    {
        const int banked = vw2_ilcol_forms_bank_base(&W->vw2, key, base, forms);
        if (banked)
            _vw2_persist(W, cfg);
        if (getenv("VFFT_IL2D_LOG"))
            fprintf(stderr, "[il2d] %s %dx%zu: raced -> %s, %s\n", base, N, rn, forms,
                    banked ? "banked" : "NOT banked yet (no chain row; the create re-banks once it lands)");
    }
}

/* The turned prime pass of a column axis: its build, its race and its replay (the fields are
 * described at tpc in il/rank2/il2d_col.h). It is for axis 0 of every key, complex and real:
 * the half-spectrum plane of a real plan is a plane of rn lanes as a complex plane is, and
 * the threaded form gives each worker a clone of its own (_il2d_tpc_cols_mt). It is not for
 * axis 1: the copies of that axis for the workers of a plan of rank 3 share one plan and one
 * scratch (il/rank3/fftnd_il.h), and the names of the rows of the child plan (tpc_) hold no
 * axis. VFFT_IL2D_TPC=1 or 0 sets the choice, and nothing is then recorded. A row without
 * the token races the pass at its next create. */

//! Tells whether the key can have a turned prime pass: axis 0 only.
static int _il2d_tpc_key_admits(const vw2_ilcol_key_t *key)
{
    return key->axis == 0;
}
/*! Tells whether this column pass of N rows can have one: a prime axis (the mark blu), on axis
 *  0, where a 1D plan of N can be served (vfft_policy_c2c_1d_served; the estimate plans the
 *  pass by the same rule). */
static int _il2d_tpc_admits(const vw2_ilcol_key_t *key, const vfft_ilcol_t *c, int N)
{
    return c->blu > 0 && _il2d_tpc_key_admits(key) && vfft_policy_c2c_1d_served(N);
}
/*!
 * @brief Tells whether the turned pass is raced against a Rader chain that beat the
 *        Bluestein.
 *
 * It is, for a chain that is the prime alone, on every plan; and, on a lane-major batch in
 * natural order, for any chain that begins with a Rader stage (N = p m, with the stage at
 * p): there the turned pass can be about twice as fast as the Rader chain. The race runs
 * where the race between the chain of N and the Bluestein runs: for a plan without a row,
 * or when the request recalibrates. The chain of a lane-major batch is timed in the form
 * that its chain race chose in this build (lmsw, lmmt, lmmsw), so a composite chain needs
 * that race. The 2D and 3D plans time the chain through the pass of the race between the
 * chain and the Bluestein, whose threaded form is raced after this one; there a composite
 * chain keeps the rule of the prime alone, as a scrambled lane-major batch does. A win
 * gives the plan the turned pass, with the mark of a prime column (blu = M, tpc = 1).
 *
 * A real column pass too. It is timed on the forward pass, as the race between the chain
 * and the Bluestein times it: the backward pass of a column costs the same. Its win marks
 * the column pass that the two directions share, and is recorded under the tpc token of the
 * direction of the request. The other direction races its own turned pass against the
 * Bluestein at its next create (_il2d_tpc_replay). VFFT_IL2D_TPC sets the choice, and
 * nothing is then recorded.
 */
static int _il2d_tpc_meets_rader(const vw2_ilcol_key_t *key, const vfft_ilcol_t *c, int N)
{
    if (!(c->nst >= 1 && VFFT_IL2D_RADER_RADIX(c->R[0]) && c->rd0 && _il2d_tpc_key_admits(key) &&
          vfft_policy_c2c_1d_served(N) && !vfft_dev_switch("VFFT_IL2D_TPC")))
        return 0;
    return c->nst == 1 || (key->lm && c->nat && c->lmsw >= 0);
}
/*! Returns the name of the token of the choice: tpc= for a complex key. A real key has one for
 *  each direction, as the shared row of a real plan names the choices of its column pass
 *  (vw2__rl_tok in il/wisdom/wisdom2_2d_il_reader.h): tpc for R2C and tpc_c2r for C2R, with
 *  _p for a plan at its own pitch. Each direction times its own pass (_il2d_tpc_race). */
static const char *_il2d_tpc_tok(const vw2_ilcol_key_t *key, const vfft_cfg_t *cfg, char *buf, size_t sz)
{
    if (!key->real)
        return "tpc";
    snprintf(buf, sz, "%s%s", cfg->transform == VFFT_C2R ? "tpc_c2r" : "tpc", key->ip == 2 ? "_p" : "");
    return buf;
}
//! Returns 1 when the column pass runs backward: the pass of a C2R plan on its half-spectrum plane.
static int _il2d_tpc_rev(const vw2_ilcol_key_t *key, const vfft_cfg_t *cfg)
{
    return key->real && cfg->transform == VFFT_C2R;
}
//! Both are defined below.
static int _il2d_clone_set(const struct vfft_plan_s *prim, struct vfft_wisdom_s *S, const vfft_cfg_t *cfg,
                           int N, int placement, int T, struct vfft_plan_s ***out, int *out_n, const char *what);
static void _il2d_clone_set_drop(struct vfft_plan_s ***arr, int *n);

/* A child plan and its shortlist (il/wisdom/wisdom2_child.h). The 1D plan of one pass of a 2D
 * complex plan (the row plan, the turn plan, the row plan of the skewed form, the turned
 * prime column plan) is created against a private store, which is filled from the row of
 * the 2D plan. Where that row holds nothing for the child, the 1D plan would have to race
 * in every plane that has that length. The shortlist makes it one race: the first
 * candidates of the race are recorded at the length and the placement, and every other
 * plane starts from them. */

//! These are defined in il/rank1/k1_commit.h.
static int _k1_il_shortlist_stores(int N, int inplace, struct vfft_wisdom_s **out, int max);
static struct vfft_wisdom_s *_k1_il_pair_store(int N, int R1, int R2);
static int _k1_rows_renewed(const struct vfft_wisdom_s *W);
//! Tells whether the store keeps shortlists: it names the build, and has its 2D rows on.
static int _il2d_shortlist_on(const struct vfft_wisdom_s *W)
{
    return W && W->vw2.isa != 0 && !W->vw2_off_2d;
}
/*! How many planes of its size the larger plan holds while the 2D plan under creation is a part
 *  of one: the plane of a volume (il/rank3/fftnd_il.h), or the plane of a batch
 *  (il/rank2/fft2d_create_il.h); 1 for a plan of its own. The plane fits the caches while the
 *  volume or the batch around it may not, so the count decides with the size whether its staged
 *  last stage stores its finished rows through the cache (il2d_rows_cached; the rule is
 *  vfft_policy_il2d_part_rows_cached of il/planning/policy_il.h). */
static size_t _il2d_part_planes = 1;
/*! The planes of the volume whose axis 0 runs after this plane, and reads its rows again
 *  (VFFT_POLICY_ILND_PLANES_FIRST); 0 for none. */
static size_t _il2d_part_again = 0;
/*! The race of the chains of axis 0 of a volume that runs its planes first: the create of the volume
 *  (il/rank3/fftnd_il.h) sets it around the build of that axis, and the pool of chains is then
 *  raced in the passes that such a volume runs. It has the result of _il2d_race_chains. NULL
 *  elsewhere. */
static int (*_il2d_vol_chain_hook)(int N, size_t rn, int ncand, int (*cand)[8], const int *lens, double *best_ns) = NULL;
//! The store of the larger create that this plan is a part of, and its request; NULL without one.
static struct vfft_wisdom_s *_il2d_sl_root = NULL;
static const vfft_cfg_t *_il2d_sl_root_cfg = NULL;
/*! Returns the store that keeps the shortlists for a create on W: W itself when it keeps
 *  them; else the store of the create of rank 3 that this plan is a part of. That create
 *  sets it around the create of its plane (il/rank3/fftnd_il.h): the 2D plane inside a 3D
 *  plan is planned on a private store, and its row races are those of every plane with that
 *  row length. NULL: there is none, and the child races by itself, as the 2D child of a
 *  four-step does. *pcfg receives the request with which that store is saved. */
static struct vfft_wisdom_s *_il2d_shortlist_store(struct vfft_wisdom_s *W, const vfft_cfg_t *cfg, const vfft_cfg_t **pcfg)
{
    if (_il2d_shortlist_on(W))
    {
        *pcfg = cfg;
        return W;
    }
    *pcfg = _il2d_sl_root_cfg;
    return _il2d_sl_root;
}
//! Returns the transform of the request, as the row of the shortlist names it.
static int _il2d_shortlist_t(const vfft_cfg_t *cc)
{
    return cc->transform == VFFT_R2C ? VW2_T_R2C : cc->transform == VFFT_C2R ? VW2_T_C2R
                                                                             : VW2_T_C2C;
}
/*! Tells whether a shortlist names only engines that ZCP has replaced at its length, in a store
 *  whose old rows are measured again (_k1_rows_renewed, il/rank1/k1_commit.h). */
static int _il2d_shortlist_superseded(const struct vfft_wisdom_s *SW, int N, int ip, int T)
{
    int c, nc = 0, zcp = 0;
    if (vfft_zcp_band(N) && _k1_rows_renewed(SW))
        nc = vfft_shortlist_count(&SW->vw2, VW2_T_C2C, N, ip, T);
    for (c = 1; c <= nc && !zcp; c++)
    {
        struct vfft_wisdom_s *S = vfft_shortlist_get(&SW->vw2, VW2_T_C2C, N, ip, T, c);
        vfft_oop_il_entry_t e;
        zcp = S && vw2_oop_lookup_k1_il_cell(&S->vw2, N, 0, ip, T, &e) && e.k1_il_route == VFFT_K1_IL_ZCP;
        vfft_child_store_free(S);
    }
    return nc > 0 && !zcp;
}
/*!
 * @brief Creates the child plan of one pass: from the row of its parent, from the shortlist,
 *        or by a race.
 *
 * The private store *S comes filled from the row of the parent (vfft_child_store_for). Where
 * it is empty, and the store of the shortlists holds a shortlist at the length and the
 * placement, the child is created from the first candidate of the shortlist, and nothing is
 * raced. Where there is no shortlist, the child races as a 1D transform, and the first
 * candidates of that race are recorded as the shortlist: the one race that every plane with
 * that length shares. Without a store that keeps shortlists, the child races as it would
 * alone.
 *
 * @param W    the wisdom bundle of the parent
 * @param cfg  the request of the parent
 * @param cc   the request of the child; its store is set here
 * @param S    the private store of the child; replaced by that of the candidate when the
 *             shortlist gives one
 * @param due  receives 1 when what the child holds is new to this plan (from the shortlist,
 *             or raced here): the plane then times the candidates of the shortlist in the
 *             plane (_il2d_child_final). May be NULL
 * @return the plan; NULL when it could not be created
 */
static struct vfft_plan_s *_il2d_child_create(struct vfft_wisdom_s *W, const vfft_cfg_t *cfg, vfft_cfg_t *cc,
                                              struct vfft_wisdom_s **S, int *due)
{
    const int N = cc->n[0], ip = (cc->placement == VFFT_INPLACE), t = _il2d_shortlist_t(cc);
    const int Tc = cc->nthreads > 1 ? cc->nthreads : 1; //! the child's own thread count
    const int one = t == VW2_T_C2C && cc->howmany <= 1; //! 1: the child is one complex transform
    const vfft_cfg_t *scfg = NULL;
    struct vfft_wisdom_s *SW = _il2d_shortlist_store(W, cfg, &scfg);
    struct vfft_plan_s *p;
    int listed = 0, old;
    if (due)
        *due = 0;
    if (!*S)
        return NULL;
    /* An old list (_il2d_shortlist_superseded) is raced again where this plan measures its row plans
     * in any case (due), and where the new list can be saved. Elsewhere it is used as it stands:
     * a plan of rank 3 with a complete row measures nothing, and would race the length in every
     * process. */
    old = SW && one && !cfg->recalibrate && (due || (scfg && _vw2_may_save(SW, scfg))) &&
          _il2d_shortlist_superseded(SW, N, ip, Tc);
    for (;; old = 0)
    {
        if (SW && (*S)->vw2.nrec == 0 && !cfg->recalibrate && !old)
        {
            struct vfft_wisdom_s *c1 = vfft_shortlist_get(&SW->vw2, t, N, ip, Tc, 1);
            if (c1)
            {
                vfft_child_store_free(*S);
                *S = c1;
                listed = 1;
            }
        }
        cc->wisdom = (vfft_wisdom *)*S;
        p = (struct vfft_plan_s *)_vfft_create_cfg(cc);
        if (p || !old)
            break;
        //! The race did not run, for want of memory: the old list serves.
    }
    if (!p || !SW)
        return p;
    /* The 1D plan raced here: there was no shortlist yet, or its first candidate did not build
     * as written, or the request recalibrates. The first candidates of the race are the
     * shortlist from now on: first the rows of the child itself for one transform, and
     * after them, for a complex plan, the next candidates of the planner. */
    if (vfft_child_store_raced_q1(*S))
    {
        struct vfft_wisdom_s *cand[VFFT_SHORTLIST_MAX];
        int n = 0, k;
        cand[0] = vfft_child_store_q1(*S);
        if (cand[0])
        {
            n = 1;
            if (one)
                n += _k1_il_shortlist_stores(N, ip, cand + 1, VFFT_SHORTLIST_MAX - 1);
            if (vfft_shortlist_put(&SW->vw2, t, N, ip, Tc, cand, n) && scfg)
                _vw2_persist(SW, scfg);
            for (k = 0; k < n; k++)
                vfft_child_store_free(cand[k]);
        }
        if (getenv("VFFT_IL2D_LOG"))
            fprintf(stderr, "[il2d] shortlist %s N=%d (%s): raced here, %d candidate(s) banked\n",
                    t == VW2_T_R2C ? "r2c" : t == VW2_T_C2R ? "c2r"
                                                            : "c2c",
                    N, ip ? "in place" : "out of place", n);
        listed = 1;
    }
    if (due)
        *due = listed;
    return p;
}

/*! Builds the turned prime pass of a column axis: its 1D plan of N, in place and in natural
 *  order, on a private store filled from the row of the column pass (the tpc_ tokens); its
 *  scratch; and, on several threads, the clones of the plan. It returns 0 when the plan or
 *  the scratch cannot be built. */
static int _il2d_tpc_build(struct vfft_wisdom_s *W, const vfft_cfg_t *cfg, const vw2_ilcol_key_t *key,
                           vfft_ilcol_t *c, int N, size_t rn)
{
    vfft_cfg_t tc;
    c->N = N; //! the pass reads it; the caller of the builder sets it later
    //! A child plan: its private store, filled from the tpc_ tokens of the column row.
    if (!c->tpcS)
    {
        vw2_key_t pk;
        vw2__ilcol_key(key, &pk);
        c->tpcS = vfft_child_store_for(W ? &W->vw2 : NULL, &pk, "tpc_");
        if (!c->tpcS)
            return 0;
    }
    memset(&tc, 0, sizeof tc);
    tc.transform = VFFT_C2C;
    tc.placement = VFFT_INPLACE;
    tc.rigor = cfg->rigor;
    tc.dims = 1;
    tc.n[0] = c->N;
    tc.howmany = 1;
    tc.order = VFI_ORDER_NATURAL;
    tc.layout = VFI_LAYOUT_IL;
    tc.nthreads = 1;
    tc.wisdom = (vfft_wisdom *)c->tpcS;
    tc.wisdom_write = 0;
    tc.recalibrate = cfg->recalibrate;
    if (key->rank == 2 && !key->real && !key->lm)
        //! A 2D complex plane: one race of N for every plane with that column length.
        c->tpcplan = _il2d_child_create(W, cfg, &tc, &c->tpcS, NULL);
    else
        c->tpcplan = (struct vfft_plan_s *)_vfft_create_cfg(&tc);
    if (!c->tpcplan)
        return 0;
#ifdef VFFT_FLOAT
    const int team = _il2d_turned_team(rn, key->nthreads); //! few columns give fewer workers their work
    c->tpcscr = (vfft_real *)vfft_aligned_alloc((size_t)team * _il2d_turned_size((size_t)N, rn) * sizeof(vfft_real));
#else
    const int team = key->nthreads;
    c->tpcscr = (vfft_real *)vfft_aligned_alloc(2 * VFFT_IL2D_TPC_PITCH(c->N) * rn * sizeof(vfft_real));
#endif
    if (!c->tpcscr)
    {
        vfft_destroy(c->tpcplan);
        c->tpcplan = NULL;
        return 0;
    }
    if (team > 1 && !c->tpcw)
        /* The clones of the threaded form, at the thread count of the plan
         * (_il2d_tpc_cols_mt); in the float library for the workers of the pass. When they do
         * not build, the pass stays serial, and a warning names the turned prime pass. */
        (void)_il2d_clone_set(c->tpcplan, c->tpcS, cfg, c->N, VFFT_INPLACE, team, &c->tpcw, &c->tpcw_n,
                              "turned prime pass");
    return 1;
}
//! Frees the turned prime pass: the clones, the plan, its store and the scratch.
static void _il2d_tpc_drop(vfft_ilcol_t *c)
{
    _il2d_clone_set_drop(&c->tpcw, &c->tpcw_n);
    if (c->tpcplan)
        vfft_destroy(c->tpcplan);
    c->tpcplan = NULL;
    vfft_child_store_free(c->tpcS);
    c->tpcS = NULL;
    if (c->tpcscr)
        vfft_aligned_free(c->tpcscr);
    c->tpcscr = NULL;
    c->tpc = 0;
}
//! Frees the tables of the Bluestein when the turned pass runs in its place; blu = M stays.
static void _il2d_blu_drop_tables(vfft_ilcol_t *c)
{
    vfft_aligned_free(c->bluchf);
    vfft_aligned_free(c->bluchb);
    vfft_aligned_free(c->blukf);
    vfft_aligned_free(c->blukb);
    vfft_aligned_free(c->bluscr);
    c->bluchf = c->bluchb = c->blukf = c->blukb = c->bluscr = NULL;
}
/*! The Bluestein as a candidate of the race of the turned pass. On several threads it runs
 *  through the threaded pass in which the plan runs a Bluestein, each worker on its window
 *  of columns (_il2d_blu_cols_range); else it is the serial pass. The turned pass is timed
 *  in the same way (_il2d_tpc_arm): a race on one thread can choose the form that is slower
 *  on the threads of the plan. rev is the backward pass, the column pass of a C2R plan,
 *  with the conjugated chirp and kernel. */
static void _il2d_tpc_blu_arm(const vfft_ilcol_t *c, vfft_real *z, vfft_real *zo, int N, size_t rn, int Tc, int rev)
{
    if (Tc > 1)
    {
        vfft_ilcol_t cv;
        memset(&cv, 0, sizeof cv);
        cv.N = N;
        cv.rn = rn;
        cv.blu = c->blu;
        cv.nst = c->nst;
        memcpy(cv.R, c->R, sizeof cv.R);
        memcpy(cv.L, c->L, sizeof cv.L);
        memcpy(cv.f, c->f, sizeof cv.f);
        memcpy(cv.b, c->b, sizeof cv.b);
        memcpy(cv.tf, c->tf, sizeof cv.tf);
        memcpy(cv.tb, c->tb, sizeof cv.tb);
        cv.bluchf = c->bluchf;
        cv.bluchb = c->bluchb;
        cv.blukf = c->blukf;
        cv.blukb = c->blukb;
        cv.bluscr = c->bluscr;
        if (_il2d_cols_mt_desc(&cv, N, z, zo, rev, Tc, NULL, -1))
            return;
    }
    _il2d_blu_cols(z, zo, N, rn, c->blu, c->nst, c->R, c->L, c->f, c->b, c->tf, c->tb,
                   rev ? c->bluchb : c->bluchf, rev ? c->blukb : c->blukf, c->bluscr);
}
/*!
 * @brief Races the turned prime pass against the Bluestein of a prime column axis, sets the
 *        winner on the descriptor and records it.
 *
 * Both run through the functions that the plan runs, threaded at the thread count of the
 * plan where they thread, and each direction times its own pass. The minimum of 3 counts,
 * with the two taking turns. The loser is freed: the tables of the Bluestein when the turned
 * pass wins, and the turned pass otherwise. VFFT_IL2D_TPC=1 takes the turned pass without a
 * race, and 0 leaves the Bluestein; nothing is then recorded.
 *
 * @param W    the wisdom bundle
 * @param cfg  the request
 * @param key  the key of the row of the column pass
 * @param c    the descriptor, built as a Bluestein
 * @param N    the rows
 * @param rn   the row, in complex values
 */
static void _il2d_tpc_race(struct vfft_wisdom_s *W, const vfft_cfg_t *cfg,
                           const vw2_ilcol_key_t *key, vfft_ilcol_t *c, int N, size_t rn)
{
    const char *pin = vfft_dev_switch("VFFT_IL2D_TPC");
    const int Tc = key->nthreads;            //! the thread count of the plan
    const int rev = _il2d_tpc_rev(key, cfg); //! each direction times its own pass
    const size_t T = (size_t)N * rn;
    vfft_real *z, *zo, tb = 1e300, tt = 1e300;
    size_t i;
    int r;
    char tkb[16];
    const char *tk = _il2d_tpc_tok(key, cfg, tkb, sizeof tkb);
    if (!_il2d_tpc_admits(key, c, N))
        return;
    if (pin && atoi(pin) == 0)
        return;
    if (!_il2d_tpc_build(W, cfg, key, c, N, rn))
    {
        if (getenv("VFFT_IL2D_LOG"))
            fprintf(stderr, "[il2d] tpc: the 1D in-place plan at N=%d could not be built\n", N);
        return;
    }
    if (pin)
    {
        c->tpc = 1;
        _il2d_blu_drop_tables(c);
        return;
    }
    z = (vfft_real *)vfft_aligned_alloc(2 * T * sizeof(vfft_real));
    zo = (vfft_real *)vfft_aligned_alloc(2 * T * sizeof(vfft_real));
    if (!z || !zo)
    {
        if (z)
            vfft_aligned_free(z);
        if (zo)
            vfft_aligned_free(zo);
        _il2d_tpc_drop(c);
        return;
    }
    for (i = 0; i < 2 * T; i++)
        z[i] = (double)(i % 977) / 977.0 - 0.5;
    //! One untimed pass of each, and then the minimum of 3, the two taking turns.
    if (Tc > 1)
        _vfft_pool_arm(Tc);
    _il2d_tpc_blu_arm(c, z, zo, N, rn, Tc, rev);
    _il2d_tpc_arm(c, z, zo, rn, Tc, rev);
    for (r = 0; r < 3; r++)
    {
        const double t0 = vfft_now_ns();
        _il2d_tpc_blu_arm(c, z, zo, N, rn, Tc, rev);
        const double t1 = vfft_now_ns();
        _il2d_tpc_arm(c, z, zo, rn, Tc, rev);
        const double t2 = vfft_now_ns();
        if (t1 - t0 < tb)
            tb = t1 - t0;
        if (t2 - t1 < tt)
            tt = t2 - t1;
    }
    vfft_aligned_free(z);
    vfft_aligned_free(zo);
    c->tpc = (tt < tb);
    if (getenv("VFFT_IL2D_LOG"))
        fprintf(stderr, "[il2d] tpc race at N=%d x %zu lanes, T=%d%s%s: blu %.0f us, turned %.0f us -> %s\n",
                N, rn, Tc, key->real ? " real " : "", key->real ? (rev ? "c2r" : "r2c") : "", tb / 1e3, tt / 1e3,
                c->tpc ? "TURNED" : "blu");
    vw2_ilcol_tok_seti(&W->vw2, key, tk, c->tpc);
    _vw2_persist(W, cfg);
    if (c->tpc)
        _il2d_blu_drop_tables(c);
    else
        _il2d_tpc_drop(c);
}
/*! Sets the turned prime pass from the row of the column pass, or from VFFT_IL2D_TPC: the pass
 *  is built when the token says 1. A row without the token races it now (_il2d_tpc_race). */
static void _il2d_tpc_replay(struct vfft_wisdom_s *W, const vfft_cfg_t *cfg,
                             const vw2_ilcol_key_t *key, vfft_ilcol_t *c, int N, size_t rn)
{
    const char *pin = vfft_dev_switch("VFFT_IL2D_TPC");
    char tkb[16];
    int want;
    if (!_il2d_tpc_admits(key, c, N))
        return;
    want = pin ? atoi(pin) : vw2_ilcol_tok_geti(&W->vw2, key, _il2d_tpc_tok(key, cfg, tkb, sizeof tkb), -1);
    if (want < 0)
    {
        _il2d_tpc_race(W, cfg, key, c, N, rn);
        return;
    }
    if (want != 1)
        return;
    if (!_il2d_tpc_build(W, cfg, key, c, N, rn))
        return;
    c->tpc = 1;
    _il2d_blu_drop_tables(c);
}

/*! Fills the forms of a lane-major batch for the chain race (_il2d_lmform_t) from its key and
 *  its request: the kind of batch, by the rank and the class of the key; the placement of
 *  the pass (the pass on the spectrum of R2C is always in place); the direction of the
 *  pass; and the thread count of the plan. */
static void _il2d_lmform_of(const vw2_ilcol_key_t *key, const vfft_cfg_t *cfg, _il2d_lmform_t *f)
{
    const int c2r = key->real && cfg->transform == VFFT_C2R;
    /* A 1D real batch at an odd N or N = 2 reads its lanes in pairs and runs the pass of the
     * complex batch at N, out of place into the plane of the plan (il/rank1/lm_pair_il.h). */
    const int pair = key->real && key->rank == 1 && ((key->n0 & 1) || key->n0 == 2);
    memset(f, 0, sizeof *f);
    f->kind = (!key->real || pair) ? 0 : key->rank == 1 ? 1
                                                        : 2;
    f->rev = c2r;
    f->ip = !pair && ((f->kind == 2 && !c2r) || cfg->placement == VFFT_INPLACE);
    f->T = key->nthreads;
}

/*! Returns the fewest stages, of two or more, among the chains of the pool at N; 99 when the
 *  pool holds none. It is what vfft_policy_il2d_chain_races (il/planning/policy_il.h), the
 *  rule that leaves long chains out of the race, counts from. */
static int _il2d_chain_fewest(int N)
{
    int cand[VFFT_IL2D_POOL_MAX][8], lens[VFFT_IL2D_POOL_MAX];
    int cur[8], n = 0, dropped = 0, i, k = 99;
    _il2d_enum_rec(N, 0, cur, cand, lens, &n, &dropped);
    for (i = 0; i < n; i++)
        if (lens[i] >= 2 && lens[i] < k)
            k = lens[i];
    return k;
}
/*!
 * @brief Returns the most stages that a column chain of N may have under the key of a
 *        column pass.
 *
 * Up to this count, a chain that a row names is built as it is named, and a chain of the pool
 * takes part in the race; a longer chain is neither built nor raced (vfft_policy_il2d_chain_races
 * in il/planning/policy_il.h, counted from the fewest stages of the pool, _il2d_chain_fewest).
 * The rule holds under the key of a 2D complex plan: rank 2, complex, not lane-major, on axis 0.
 * Every plan that is built as a 2D complex plan has such a key: the plan of a 2D request, the
 * copies of a batch of them, the plane child of a plan of rank 3 and above, the column of the
 * real axis of a 2D real plan, and the 2D child of the four-step. Every other key takes every
 * chain. The estimate asks the same question of the chains that it writes under such keys
 * (il/estimate/estimate_nd_il.h, il/estimate/estimate_il.h), so that a row it writes is built
 * as written.
 *
 * The pool is enumerated only where the rule can leave a chain out. The rule admits more
 * chains as the fewest stages grow, so a longest chain that takes part at the least fewest
 * takes part at any: on several threads, and on a column that is a power of two or a length
 * for the prime engine, every chain does, and the enumeration is skipped.
 *
 * @param key  the key of the row of the column pass
 * @param N    the column length
 * @return the most stages; VFFT_IL2D_CHAIN_MAX where the key is not under the rule
 */
static int _il2d_chain_cap(const vw2_ilcol_key_t *key, int N)
{
    int fewest, nst;
    if (key->rank != 2 || key->real || key->lm || key->axis != 0 ||
        vfft_policy_il2d_chain_races(N, key->nthreads, VFFT_IL2D_CHAIN_MAX, 0))
        return VFFT_IL2D_CHAIN_MAX;
    fewest = _il2d_chain_fewest(N);
    for (nst = VFFT_IL2D_CHAIN_MAX; nst > 1; nst--)
        if (vfft_policy_il2d_chain_races(N, key->nthreads, nst, fewest))
            break;
    return nst;
}
#ifdef VFFT_FLOAT
/*! Builds the column pass of an axis that has no chain (vfft_policy_il2d_turned): the turned pass, with nothing
 *  raced against it. Its row holds the length as the chain, and tpc=1; the choices made later, and the rows of
 *  its 1D plan (tpc_), go on that row. blu is the mark of an axis without a chain, in natural order. */
static int _il2d_col_turned(struct vfft_wisdom_s *W, const vfft_cfg_t *cfg, const vw2_ilcol_key_t *key, int N, size_t rn,
                            vfft_ilcol_t *c, int *bwl, int *btf, int *bro, int *bcmt, int *bcmtt, int *bblu, int *oom)
{
    int R[8], nst = 0;
    if (cfg->recalibrate || !vw2_ilcol_chain_lookup(&W->vw2, key, R, &nst, bwl, btf, bro, bcmt, bcmtt, bblu))
    {
        *bwl = *btf = *bro = *bcmt = *bcmtt = -1;
        vw2_ilcol_chain_bank(&W->vw2, key, &N, 1, -1, -1, -1, -1, -1, -1, 0.0);
        vw2_ilcol_tok_seti(&W->vw2, key, "tpc", 1);
        _vw2_persist(W, cfg);
    }
    *bblu = -1;
    c->rn = rn;
    c->nst = 1;
    c->R[0] = c->L[0] = c->blu = N;
    /* A volume lends its first axis a race for the chains. This axis has none, and a batch inside its
     * 1D plan is raced as any batch is. */
    _il2d_vol_chain_hook = NULL;
    if (!_il2d_tpc_build(W, cfg, key, c, N, rn))
    {
        _vfft_warn("vfft_create: IL column pass %dx%zu: the 1D plan of its columns could not be built", N, rn);
        if (oom)
            *oom = vfft_alloc_failed();
        _il2d_col_free(c);
        return 0;
    }
    c->tpc = 1;
    return 1;
}
#endif
/*!
 * @brief Builds the column pass of one axis of an interleaved plan: N rows of rn complex
 *        values, under the key of its row.
 *
 * In order: the chain (the environment, else the row, else the chain race over the pool of
 * factorizations); the forms of its stages; the Bluestein where N has no chain; the
 * redirection of the last stage when the caller asks for natural order; the engine of a
 * Rader stage and its race; the race between the chain of N and the Bluestein; and the
 * tables of the stages. The create of a 2D complex plan calls it with a key of rank 2. A
 * plan of rank 3 and above calls it for each column axis, with the axis in the names of its
 * tokens. A real plan and a lane-major batch call it with their own keys.
 *
 * @param W        the wisdom bundle
 * @param cfg      the request
 * @param key      the key of the row of the column pass
 * @param N        the rows: the length of the axis
 * @param rn       the row, in complex values
 * @param nat_req  1: the pass is to leave the axis in natural order
 * @param c        the descriptor to fill
 * @param forms    receives the forms of the stages, as text
 * @param fsz      the size of forms
 * @param bwl      receives the band width that the row holds; -1 where it holds none
 * @param btf      receives the choice of the row to fold the rows into the bands; -1 likewise
 * @param bro      receives the way of the rows on the row; -1 likewise
 * @param bcmt     receives the choice of the row for the threaded column pass; -1 likewise
 * @param bcmtt    receives the thread count of that choice; -1 likewise
 * @param bblu     receives the choice of the row between the chain of N and the Bluestein;
 *                 -1 likewise
 * @param oom      receives 1 when the request is refused for want of memory: the warning
 *                 names that cause, and the caller keeps it and writes no other. May be NULL
 * @return 1; 0 when the request is refused, with a warning, and the descriptor is freed
 */
static int _il2d_col_build(struct vfft_wisdom_s *W, const vfft_cfg_t *cfg,
                           const vw2_ilcol_key_t *key, int N, size_t rn, int nat_req,
                           vfft_ilcol_t *c, char *forms, size_t fsz,
                           int *bwl, int *btf, int *bro, int *bcmt, int *bcmtt, int *bblu, int *oom)
{
    int il2d_bwl = -1, il2d_btf = -1, il2d_bro = -1;
    int il2d_bcmt = -1, il2d_bcmtt = -1, il2d_bblu = -1;
    int il2d_tbl_done = 0;
    int il2d_rd_replayed = 0; //! 1: the engine of the Rader stage came from the row
    if (oom)
        *oom = 0;
    /* The extents first: the races below run the pass of the descriptor itself, and the
     * transposed pass of a lane-major batch in natural order reads them there. */
    c->N = N;
    c->rn = rn;
    _il2d_blu_ctx.N2 = rn;   //! for the chain of a Bluestein: the row of this axis
    _il2d_blu_ctx.key = key; //! and the row that its chain is recorded on
    _il2d_blu_ctx.rep_R = NULL;
    _il2d_blu_ctx.rep_nst = 0;
    _il2d_blu_ctx.commit = 0;
    if (key->lm)
    {
        c->lmsw = -1; //! no chain race in this build yet
        c->lmmt = -1;
        c->lmmsw = 0;
    }
#ifdef VFFT_FLOAT
    if (vfft_policy_il2d_turned(N))
        return _il2d_col_turned(W, cfg, key, N, rn, c, bwl, btf, bro, bcmt, bcmtt, bblu, oom);
#endif
    int chain_ok = 0;
    /* Why the row was not taken, for the refusal of a replay: 0 no row, 1 its chain does not
     * build at N, 2 the rule of the long chains takes it out. */
    int row_why = 0, row_nst = 0;
    {
        /* The chain, in order: the environment; the chain on the row; the race over the whole
         * pool of factorizations. The race times the column pass alone: the chain changes
         * nothing else in the plan. */
        chain_ok = _il2d_env_chain(N, c->R, c->f, c->b, &c->nst); //! set in the environment
        if (!chain_ok && !cfg->recalibrate &&
            /* A request to recalibrate reaches the column pass too: it measures again, and
             * replaces the row even where the row holds a chain. */
            vw2_ilcol_chain_lookup(&W->vw2, key, c->R,
                                   &c->nst, &il2d_bwl,
                                   &il2d_btf, &il2d_bro,
                                   &il2d_bcmt,
                                   &il2d_bcmtt, &il2d_bblu))
        {
            row_why = 1;
            row_nst = c->nst;
            if (VFFT_CX_BYTES == 8)
                il2d_bblu = 0; //! the float library has no Bluestein here (_il2d_blu_build): the chain has to be one of N
        }
        if (row_why == 1 &&
            _il2d_chain_prod(c->R, c->nst) ==
                (il2d_bblu > 0 ? il2d_bblu : N) &&
            _il2d_resolve(c->R, c->nst, c->f, c->b))
        {
            chain_ok = 1;
            /* A long chain on the row (_il2d_chain_cap): the rule takes such a chain out of the
             * race, so the row is raced again: the chain, and with it the choices that were
             * raced on it (the band, the folded rows, the way of the rows, the threading of the
             * columns). It never runs. */
            if (il2d_bblu <= 0 && c->nst > _il2d_chain_cap(key, N))
            {
                chain_ok = 0;
                row_why = 2;
                il2d_bwl = il2d_btf = il2d_bro = il2d_bcmt = il2d_bcmtt = -1;
            }
        }
        /* A row that holds a Bluestein (il2d_bblu > 0) builds it further down, where the chain of
         * N and the Bluestein are settled: at every rank. */
        if (!chain_ok)
        {
            int cand[VFFT_IL2D_POOL_MAX][8], lens[VFFT_IL2D_POOL_MAX];
            int cur[8], ncand = 0, dropped = 0;
            _il2d_enum_rec(N, 0, cur, cand, lens, &ncand,
                           &dropped);
            //! The enumerator warns by itself when it drops candidates.
            /* The long chains (_il2d_chain_cap): on a composite or odd column of a 2D complex
             * plan on one thread, a chain is no candidate when it has more stages than one
             * above the fewest of the pool. */
            {
                const int cap = _il2d_chain_cap(key, N);
                int ci, cm = 0;
                for (ci = 0; ci < ncand; ci++)
                    if (lens[ci] <= cap)
                    {
                        if (cm != ci)
                        {
                            memcpy(cand[cm], cand[ci], sizeof cand[0]);
                            lens[cm] = lens[ci];
                        }
                        cm++;
                    }
                ncand = cm;
            }
            /* A replay takes the chain of its row, or refuses here, before the race. */
            if (ncand >= 1 && vfft_replaying())
            {
                char kb[224];
                vw2_ilcol_key_text(key, kb, sizeof kb);
                if (row_why == 2)
                    vfft_replay_refuse("the column chain of %s: the row holds a chain of %d stages, which the rule "
                                       "of the long chains takes out (vfft_policy_il2d_chain_races at N = %d, T = %d, "
                                       "the fewest %d)", kb, row_nst, N, key->nthreads, _il2d_chain_fewest(N));
                else
                    vfft_replay_refuse("the column chain of %s: %s", kb,
                                       row_why ? "the chain of the row does not build at this N" : "no row holds it");
                _il2d_col_free(c);
                return 0;
            }
            /* One candidate is still a race: it is timed and recorded, so that the plan has a
             * row for its forms and its widths. */
            /* Every candidate begins with this one prime, by the rule of the enumerator: the
             * engine is built before the race, so that the tables of every candidate name it. */
            if (ncand >= 1 && VFFT_IL2D_RADER_RADIX(cand[0][0]) &&
                !_il2d_col_rd0_attach(W, cfg, key, c, cand[0][0], N, rn, key->nthreads, NULL))
            {
                _vfft_warn("vfft_create: IL column pass %dx%zu - the Rader stage at %d could not be "
                           "built; unsupported",
                           N, rn, cand[0][0]);
                _il2d_col_free(c);
                return 0;
            }
            if (c->rd0 && key->lm && nat_req)
                ((vfft_ilrd_t *)c->rd0)->fwdpre = 1; //! the transposed pass: the twiddle before
            if (ncand >= 1)
            {
                double bns = 0;
                int bwl = 0;
                _il2d_lmform_t lmf;
                if (key->lm)
                    _il2d_lmform_of(key, cfg, &lmf);
                /* banded = 2: the forms that the plan runs, without the band widths. It is the
                 * rule for a composite or odd column of a 2D complex plan on one thread, within
                 * the L2 (vfft_policy_il2d_bands_race in il/planning/policy_il.h). */
                const int bnd = (key->rank == 2 && !key->real && !key->lm && key->axis == 0 &&
                                 !vfft_policy_il2d_bands_race(N, (long long)rn, key->nthreads))
                                    ? 2
                                    : 1;
                /* The thread count: the race times the forms that the plan runs. A lane-major
                 * batch is timed in the serial forms of its create, in its placement, and on
                 * several threads in its threaded forms too; the lane tile of the winner is
                 * kept, and its threaded form is settled later (_lm_race). A 2D real plan on
                 * several threads is timed through its threaded column pass. Every other plan
                 * is timed on one thread; its band width is raced again on the whole execute.
                 * The last argument is the pitch at which the serial walk of the plan lays the
                 * natural pass's own buffers. */
                int win = _il2d_vol_chain_hook
                              ? _il2d_vol_chain_hook(N, rn, ncand, cand, lens, &bns)
                              : _il2d_race_chains(N, rn, ncand, cand,
                                            lens, &bns, nat_req, /*banded=*/bnd, &bwl,
                                            key->lm ? key->nthreads : (key->rank == 2 && key->real) ? key->nthreads
                                                                                                    : 1,
                                            key->lm ? &lmf : NULL,
                                            _il2d_key_np(key, rn));
                /* Out of memory: the planes of the race could not be allocated, and the race has
                 * warned. That says nothing about the chains of N: the request is refused with
                 * that cause, and no other engine is tried. */
                if (win == VFFT_IL2D_RACE_OOM)
                {
                    if (oom)
                        *oom = 1;
                    _il2d_col_free(c);
                    return 0;
                }
                /* The race takes nat_req, and not the order of the key: the key names the row,
                 * and nat_req says which pass this build will run. They agree for a 2D plan, and
                 * for axis 1 of a plan of rank 3. They differ for axis 0 of a plan of rank 3,
                 * which runs scrambled for both orders (il/rank3/fftnd_il.h): to race by the
                 * name of the row there would time a pass that the plan never runs, and would
                 * leave out every chain that has no natural order. */
                if (win >= 0 &&
                    _il2d_resolve(cand[win], lens[win], c->f,
                                  c->b))
                {
                    memcpy(c->R, cand[win],
                           sizeof cand[win]);
                    c->nst = lens[win];
                    chain_ok = 1;
                    if (key->lm)
                    {
                        c->lmsw = lmf.wc; //! the lane tile with which it ran best
                        c->lmmt = lmf.mt; //! the threaded form that won with it
                        c->lmmsw = lmf.msw;
                    }
                    if (getenv("VFFT_IL2D_LOG"))
                    {
                        if (key->lm)
                            fprintf(stderr, "[il2d] chain race %dx%zu: the winner served best at sw=%d (%.0f ns; the lane-major race keeps the tile)\n",
                                    N, rn, lmf.wc, bns);
                        else
                            fprintf(stderr, "[il2d] chain race %dx%zu: the winner's serving form had wl=%d (%.0f ns; the axis race re-races the width)\n",
                                    N, rn, bwl, bns);
                    }
                    vw2_ilcol_chain_bank(&W->vw2, key,
                                         c->R, c->nst,
                                         -1, -1, -1, -1, -1, -1,
                                         bns);
                    _vw2_persist(W, cfg);
                }
            }
            /* There is no chain by rule to fall back on: a race in which no candidate builds
             * gives no chain, and then it is the Bluestein below, or a refusal. */
            //! No winner: the engine that was built for the race goes too.
            if (!chain_ok && c->rd0)
            {
                _ilrd_col0_ctx_clear(c->rd0);
                if (_il2d_rd0_free_hook)
                    _il2d_rd0_free_hook(c->rd0);
                c->rd0 = NULL;
            }
        }
    }
    //! The engine of the Rader stage, before any set of tables for this chain.
    if (chain_ok && il2d_bblu <= 0 && c->nst >= 1 && VFFT_IL2D_RADER_RADIX(c->R[0]) &&
        !_il2d_col_rd0_attach(W, cfg, key, c, c->R[0], N, rn, key->nthreads, &il2d_rd_replayed))
    {
        _vfft_warn("vfft_create: IL column pass %dx%zu - the Rader stage at %d could not be "
                   "built; unsupported",
                   N, rn, c->R[0]);
        _il2d_col_free(c);
        return 0;
    }
    if (c->rd0 && key->lm && nat_req)
        ((vfft_ilrd_t *)c->rd0)->fwdpre = 1; //! the transposed pass: the twiddle before
    /* The forms of the stages. Those of the chain of a Bluestein on the row are set where that
     * chain is given (bluforms=, _il2d_blu_m_chain). A 2D real plan on several threads races
     * its forms through its threaded pass. */
    if (chain_ok && il2d_bblu <= 0)
    {
        _il2d_forms_serve_key(W, cfg, key, "forms", N, rn, c->R, c->nst,
                              c->f, c->b, forms, fsz,
                              (key->rank == 2 && key->real) ? key->nthreads : 1, nat_req);
    }
    /* In the float library an axis that comes here has a chain, the others have the turned pass: a race
     * without a winner had no memory for any. The Bluestein pass is written for double alone. */
    if (!chain_ok && VFFT_CX_BYTES == 8)
    {
        _vfft_warn("vfft_create: IL column pass %dx%zu: out of memory (no chain of the column could be built)", N, rn);
        if (oom)
            *oom = 1;
        _il2d_col_free(c);
        return 0;
    }
    if (!chain_ok)
    {
        /* No chain: the Bluestein of the column axis (the field blu in il/rank2/il2d_col.h;
         * _il2d_blu_build). With kernels for the odd radices, that means a prime N, or an N
         * that no chain can express. It leaves the axis in natural order by construction, so
         * it serves every order. */
        int bluoom = 0;
        _il2d_blu_ctx.commit = 1; //! no chain: this build is the plan itself
        c->blu = _il2d_blu_build(N, rn, c->R,
                                 c->L, c->f, c->b,
                                 c->tf, c->tb, &c->nst,
                                 &c->bluchf, &c->bluchb,
                                 &c->blukf, &c->blukb,
                                 &c->bluscr, &bluoom);
        _il2d_blu_ctx.commit = 0;
        //! Out of memory while building the Bluestein, which has warned: refused with that cause.
        if (!c->blu && bluoom)
        {
            if (oom)
                *oom = 1;
            _il2d_col_free(c);
            return 0;
        }
        if (c->blu)
        {
            chain_ok = 1;
            _il2d_tpc_race(W, cfg, key, c, N, rn); //! the turned pass against this Bluestein
        }
        /* The row of the plan is recorded where the chain of the Bluestein is given, at every
         * rank, and before the forms of that chain are set: to record the forms updates a
         * field, and needs the row. */
    }
    if (chain_ok && il2d_bblu <= 0 && _il2d_col_nat_chain(nat_req, c->blu, c->nst))
    {
        /* Natural order (the field nat in il/rank2/il2d_col.h): the last stage is redirected,
         * by the caller of the kernels, for any chain. It is built before the race between
         * the chain and the Bluestein, so that the chain is timed in the pass that it will
         * run. The builder of the map refuses any chain whose order it cannot derive. Not for
         * a Bluestein on the row (il2d_bblu > 0): c->R is then the chain of M, the axis is
         * natural by construction, and the map would divide by zero. */
        c->natperm = _il2d_nat_perm(c->R, c->nst, N);
        /* Aligned to a cache line: the pieces of a row that the workers of the strips hold
         * must not share a line. Its rows are sized for the natural pass's own pitch. */
        if (c->natperm)
            c->natscr = (vfft_real *)vfft_aligned_alloc(
                                                        2 * (size_t)N * VFFT_IL2D_NAT_CAP(rn) * sizeof(vfft_real));
        //! Out of memory for the plane before the last stage: refused with that cause.
        if (c->natperm && !c->natscr)
        {
            free(c->natperm);
            c->natperm = NULL;
            _vfft_warn("vfft_create: IL column pass %dx%zu order=NATURAL: out of memory (the natural leaf's scratch "
                       "needs %.1f MB)",
                       N, rn, 2.0 * (double)N * (double)VFFT_IL2D_NAT_CAP(rn) * sizeof(vfft_real) / 1048576.0);
            if (oom)
                *oom = 1;
            {
                _il2d_col_free(c);
                return 0;
            }
        }
        if (!c->natperm)
        {
            free(c->natperm);
            c->natperm = NULL;
            _vfft_warn("vfft_create: IL 2D c2c %dx%zu "
                       "order=NATURAL - the natural leaf "
                       "permutation could not be built for "
                       "this chain; unsupported",
                       N, rn);
            {
                _il2d_col_free(c);
                return 0;
            }
        }
        c->nat = 1;
        /* A lane-major batch in natural order runs the transposed pass (il/rank1/lm_batch_il.h):
         * its forward stages take the column kernel with the twiddle before the butterfly.
         * They are set here, so that every race below times the pass that the batch runs. */
        if (key->lm)
        {
            int s;
            for (s = 0; s < c->nst - 1; s++)
                if (!(s == 0 && !c->b[0]) && !(c->p[s] = vfft_il2p_t2cp_col_fn(c->R[s])))
                {
                    _vfft_warn("vfft_create: IL lane-major column pass %dx%zu order=NATURAL - no forward stage with the "
                               "twiddle before the butterfly at radix %d; unsupported",
                               N, rn, c->R[s]);
                    _il2d_col_free(c);
                    return 0;
                }
        }
    }
    /* The race of the engine of the Rader stage: its inner chain and its width, on the pass
     * that the plan runs, and before the race below times the chain with it. The tables of
     * the descriptor, with the tags, come first; il2d_tbl_done then keeps the build further
     * down from making the tables again. */
    if (chain_ok && !c->blu && il2d_bblu <= 0 && c->rd0 && !il2d_rd_replayed)
    {
        if (!il2d_tbl_done)
        {
            if (_il2d_build_tables(N, c->nst, c->R, c->L, c->tf, c->tb))
            {
                _vfft_warn("vfft_create: IL column pass %dx%zu - stage tables failed; unsupported", N, rn);
                _il2d_col_free(c);
                return 0;
            }
            il2d_tbl_done = 1;
        }
        _il2d_col_rd0_race(W, cfg, key, c, N, rn, key->nthreads);
    }
    if (chain_ok && !c->blu && !vfft_dev_switch("VFFT_IL2D_CHAIN"))
    {
        /* The chain of N against the Bluestein. In scrambled order the two leave the axis in
         * different orders, each consistent with itself: the chain in the scrambled order of
         * the chain, the Bluestein in natural order. In natural order both are natural: the
         * chain through the redirected last stage, and the Bluestein by construction. Either
         * way the choice is by speed alone. VFFT_IL2D_BLU=1 takes the Bluestein and 0 the
         * chain, and nothing is then recorded. Without it, the two are raced, the minimum of
         * 3 on a scratch plane through the functions that the plan runs; the choice is
         * recorded as blu= on the row of the chain, and read from there later. A chain
         * without an odd radix is never raced, and neither is a chain of kernel radices: the
         * Bluestein is a candidate against a chain with a Rader stage only
         * (vfft_policy_il2d_blu_races). VFFT_IL2D_BLU=1 still takes the Bluestein for any
         * chain with an odd radix. */
        int hasodd = 0, s3;
        const char *be = vfft_dev_switch("VFFT_IL2D_BLU");
        for (s3 = 0; s3 < c->nst; s3++)
            if (c->R[s3] & 1)
                hasodd = 1;
        if (hasodd && !be && !vfft_policy_il2d_blu_races(c->nst >= 1 && VFFT_IL2D_RADER_RADIX(c->R[0])))
            hasodd = 0; //! no Bluestein candidate: the chain runs
        /* The row may hold the choice already. blu > 0: the Bluestein won, and the chain on the
         * row is the chain of M, resolved above: its tables are built and taken, with no
         * timing. blu == 0: the chain won, and there is nothing to do. Only a row without the
         * choice (-1), or the environment, runs the race below.
         *
         * A recorded Bluestein is taken whether or not the chain has an odd radix: the row
         * holds the chain of M, a power of two, which has none. To ask for an odd radix here
         * would run the chain of M as the chain of a prime N, and give a wrong result.
         *
         * The chain is timed on the column pass that the plan runs, so the tables of N have
         * to exist before the race; il2d_tbl_done keeps the build further down from building
         * them a second time. */
        if (il2d_bblu > 0 && !be && !cfg->recalibrate)
        {
            int bR[8], bL[8], bnst = 0, M2;
            vfft_il2p_fn bf[8], bb[8];
            vfft_real *btf[8], *btb[8];
            vfft_real *bchf, *bchb, *bkf, *bkb, *bscr;
            memset(btf, 0, sizeof btf);
            memset(btb, 0, sizeof btb);
            /* The chain on the row is the chain of M (the lookup above checked its product
             * against blu): it is handed to the function that gives the chain, which then
             * does not read a row itself. */
            int bluoom = 0;
            _il2d_blu_ctx.rep_R = c->R;
            _il2d_blu_ctx.rep_nst = c->nst;
            M2 = _il2d_blu_build(N, rn, bR, bL, bf, bb,
                                 btf, btb, &bnst, &bchf, &bchb,
                                 &bkf, &bkb, &bscr, &bluoom);
            _il2d_blu_ctx.rep_R = NULL;
            _il2d_blu_ctx.rep_nst = 0;
            /* Out of memory while building the recorded Bluestein, which has warned: refused with
             * that cause. The descriptor holds the chain of M here, and not a chain of N, so
             * nothing may go on from this point. */
            if (!M2 && bluoom)
            {
                if (oom)
                    *oom = 1;
                _il2d_col_free(c);
                return 0;
            }
            if (M2 == il2d_bblu)
            {
                memcpy(c->R, bR, sizeof bR);
                memcpy(c->L, bL, sizeof bL);
                memcpy(c->f, bf, sizeof bf);
                memcpy(c->b, bb, sizeof bb);
                memcpy(c->tf, btf, sizeof btf);
                memcpy(c->tb, btb, sizeof btb);
                c->nst = bnst;
                c->blu = M2;
                c->bluchf = bchf;
                c->bluchb = bchb;
                c->blukf = bkf;
                c->blukb = bkb;
                c->bluscr = bscr;
                il2d_tbl_done = 1;
                _il2d_tpc_replay(W, cfg, key, c, N, rn); //! tpc= from the row, or the race
                if (c->nat)
                {
                    free(c->natperm);
                    vfft_aligned_free(c->natscr);
                    c->natperm = NULL;
                    c->natscr = NULL;
                    c->nat = 0;
                }
                if (getenv("VFFT_IL2D_LOG"))
                    fprintf(stderr, "[il2d] N-arm %dx%zu (c2c): "
                                    "replay BLUESTEIN M=%d src=wisdom\n",
                            N, rn, M2);
                hasodd = 0; //! the choice is taken
            }
            else
            {
                for (s3 = 0; s3 < bnst; s3++)
                {
                    vfft_aligned_free(btf[s3]);
                    vfft_aligned_free(btb[s3]);
                }
                vfft_aligned_free(bchf);
                vfft_aligned_free(bchb);
                vfft_aligned_free(bkf);
                vfft_aligned_free(bkb);
                vfft_aligned_free(bscr);
            }
        }
        else if (hasodd && il2d_bblu == 0 && !be && !cfg->recalibrate)
        {
            if (getenv("VFFT_IL2D_LOG"))
                fprintf(stderr, "[il2d] N-arm %dx%zu (c2c): replay "
                                "chain src=wisdom\n",
                        N, rn);
            hasodd = 0; //! the chain won: no race
        }
        if (hasodd && (!be || atoi(be) == 1) &&
            (il2d_tbl_done || !_il2d_build_tables(N, c->nst, c->R, c->L,
                                                  c->tf, c->tb)))
        {
            il2d_tbl_done = 1;
            int bR[8], bL[8], bnst = 0, M2;
            vfft_il2p_fn bf[8], bb[8];
            vfft_real *btf[8], *btb[8];
            vfft_real *bchf, *bchb, *bkf, *bkb, *bscr;
            int bluoom = 0;
            memset(btf, 0, sizeof btf);
            memset(btb, 0, sizeof btb);
            M2 = _il2d_blu_build(N, rn, bR, bL, bf, bb,
                                 btf, btb, &bnst, &bchf, &bchb,
                                 &bkf, &bkb, &bscr, &bluoom);
            /* Out of memory while building the Bluestein, which has warned. The race cannot run,
             * and a chain that is kept because memory ran out was not chosen: the request is
             * refused with that cause. */
            if (!M2 && bluoom)
            {
                if (oom)
                    *oom = 1;
                _il2d_col_free(c);
                return 0;
            }
            if (M2)
            {
                vfft_real *sc = (vfft_real *)vfft_aligned_alloc(
                    2 * (size_t)N * rn * sizeof(vfft_real));
                double tc = 1e300, tbu = 1e300;
                int rr, use_blu = (be != NULL); //! 1: set by the environment
                size_t i3;
                //! Out of memory for the plane of the race: refused, and nothing is recorded.
                if (!sc && !use_blu)
                {
                    _vfft_warn("vfft_create: IL column pass %dx%zu: out of memory (racing the chain against the "
                               "Bluestein needs %.1f MB of planes)",
                               N, rn, 2.0 * 2.0 * (double)N * (double)rn * sizeof(vfft_real) / 1048576.0);
                    for (s3 = 0; s3 < bnst; s3++)
                    {
                        vfft_aligned_free(btf[s3]);
                        vfft_aligned_free(btb[s3]);
                    }
                    vfft_aligned_free(bchf);
                    vfft_aligned_free(bchb);
                    vfft_aligned_free(bkf);
                    vfft_aligned_free(bkb);
                    vfft_aligned_free(bscr);
                    if (oom)
                        *oom = 1;
                    _il2d_col_free(c);
                    return 0;
                }
                if (sc && !use_blu)
                {
                    const size_t scn = 2 * (size_t)N * rn;
                    //! In place: the copy from which the reset lays the plane again.
                    vfft_real *scs = (vfft_real *)vfft_aligned_alloc(scn * sizeof(vfft_real));
                    //! Out of memory for that copy: the same refusal.
                    if (!scs)
                    {
                        _vfft_warn("vfft_create: IL column pass %dx%zu: out of memory (racing the chain against the "
                                   "Bluestein needs %.1f MB of planes)",
                                   N, rn, 2.0 * 2.0 * (double)N * (double)rn * sizeof(vfft_real) / 1048576.0);
                        vfft_aligned_free(sc);
                        for (s3 = 0; s3 < bnst; s3++)
                        {
                            vfft_aligned_free(btf[s3]);
                            vfft_aligned_free(btb[s3]);
                        }
                        vfft_aligned_free(bchf);
                        vfft_aligned_free(bchb);
                        vfft_aligned_free(bkf);
                        vfft_aligned_free(bkb);
                        vfft_aligned_free(bscr);
                        if (oom)
                            *oom = 1;
                        _il2d_col_free(c);
                        return 0;
                    }
                    for (i3 = 0; i3 < scn; i3++)
                        sc[i3] = 1.0 + 1e-6 * (double)(i3 & 511);
                    if (scs)
                    {
                        _il2d_n1arm_ctx_t rc = {
                            sc, N, rn, c->nst, c->R,
                            c->L, c->f, c->tf, M2, bnst, bR,
                            bL, bf, bb, btf, btb, bchf, bkf, bscr,
                            c->nat, c->natperm, c->natscr, key->nthreads, //! both threaded
                            _il2d_key_np(key, rn)};
                        const vfft_race_arm_t arms[2] = {
                            {"chain", _il2d_n1arm_chain, &rc},
                            {"bluestein", _il2d_n1arm_blu, &rc}};
                        _il2d_ip_reset_t srs = {sc, scs, scn};
                        /* The minimum of 3 samples, the two in the same order, the plane laid again
                         * before each. On one thread they pause before the race; threaded, they do
                         * not (a pause parks the workers), and the pool is made ready for T. */
                        vfft_race_proto_t proto = {3, 1, VFFT_RACE_MIN, 0, 0, _il2d_ip_reset, &srs, 1};
                        double ns[2];
                        (void)rr;
                        rc.lmtx = (key->lm && c->nat) ? c : NULL; //! the transposed pass
                        if (key->nthreads > 1)
                        {
                            proto.pace = 0;
                            _vfft_pool_arm(key->nthreads);
                        }
                        memcpy(scs, sc, scn * sizeof(vfft_real));
                        proto.reps = _il2d_race_reps(_il2d_n1arm_chain, &rc, (double)N);
                        vfft_race_run(&proto, arms, 2, ns);
                        tc = ns[0];
                        tbu = ns[1];
                    }
                    vfft_aligned_free(scs);
                }
                vfft_aligned_free(sc);
                if (!use_blu)
                    use_blu = (tbu < tc);
                if (getenv("VFFT_IL2D_LOG"))
                    fprintf(stderr, "[il2d] N-arm race %dx%zu "
                                    "(c2c %s, T=%d): chain=%.0f blu=%.0f "
                                    "-> %s\n",
                            N, rn, c->nat ? "nat" : "scr", key->nthreads,
                            tc, tbu,
                            use_blu ? "BLUESTEIN" : "chain");
                /* The Rader chain beat the Bluestein, and the turned pass (the 1D plan of N on
                 * every lane) is raced against it (_il2d_tpc_meets_rader). The race has the
                 * protocol of the race of the forms of a lane-major batch (_lm_race_nat): 7
                 * rounds, 9 in place, the order alternated, the sample sized, the plane laid
                 * again before every sample. The chain runs in the form in which the plan would
                 * run it. For a lane-major batch that is the candidate of the chain race, in
                 * the form that the race chose (_lm_chain_arm: the lane tile lmsw; on several
                 * threads, the threaded form lmmt of a natural chain, with its strips lmmsw).
                 * On several threads, a chain whose threaded form is raced after this one (not
                 * natural: the prime alone) runs through the threaded pass as well: the turned
                 * pass has to beat every form in which the chain may run. The 2D and 3D plans
                 * run the chain through the pass of the race above. A win gives the turned
                 * pass, with the mark of a prime column (blu = M, tpc = 1). */
                if (!use_blu && !be && _il2d_tpc_meets_rader(key, c, N))
                {
                    const size_t tn = 2 * (size_t)N * rn;
                    const int Tc = key->nthreads, lmc = key->lm && c->lmsw >= 0;
                    vfft_real *tz = (vfft_real *)vfft_aligned_alloc(tn * sizeof(vfft_real));
                    vfft_real *tzo = (vfft_real *)vfft_aligned_alloc(tn * sizeof(vfft_real));
                    vfft_real *tsd = (vfft_real *)vfft_aligned_alloc(tn * sizeof(vfft_real));
                    _il2d_lmform_t lf;
                    struct vfft_plan_s *lh = NULL;
                    int lfo = 0;
                    memset(&lf, 0, sizeof lf);
                    /* The candidate of the chain race for a lane-major batch: its scratch at T,
                     * and a plan that holds this chain. */
                    if (lmc)
                    {
                        _il2d_lmform_of(key, cfg, &lf);
                        lfo = _lm_chain_open(&lf, N, rn, c->nat);
                        if (lfo)
                            lh = _lm_chain_plan(&lf, N, rn, c->nst, c->R, c->L, c->f, c->b, c->tf, c->tb, c->nat,
                                                c->natperm, c->natscr);
                    }
                    if (tz && tzo && tsd && (!lmc || lh) && _il2d_tpc_build(W, cfg, key, c, N, rn))
                    {
                        /* ip: the candidates of a lane-major batch run in its placement. n1a: the
                         * chain runs through the pass of the race above as well. chip: a candidate
                         * writes the plane that it reads. */
                        const int ip = lmc && lf.ip;
                        const int n1a = !lmc || (Tc > 1 && !c->nat);
                        const int chip = n1a || ip;
                        _il2d_n1arm_ctx_t rc2 = {
                            tz, N, rn, c->nst, c->R,
                            c->L, c->f, c->tf, M2, bnst, bR,
                            bL, bf, bb, btf, btb, bchf, bkf, bscr,
                            c->nat, c->natperm, c->natscr, Tc, //! threaded above one thread
                            _il2d_key_np(key, rn)};
                        _il2d_race_ctx_t lca;
                        _il2d_tpc_arm_ctx_t tac = {c, tz, ip ? tz : tzo, rn, Tc};
                        _il2d_ip_reset_t trs = {tz, tsd, tn};
                        /* Threaded candidates: two untimed passes first, and no pause. On one
                         * thread: a pause before the race. */
                        vfft_race_proto_t tp = Tc > 1
                                                   ? (vfft_race_proto_t){chip ? 9 : 7, 1, VFFT_RACE_MIN, 1, 2, _il2d_ip_reset, &trs, 0}
                                                   : (vfft_race_proto_t){chip ? 9 : 7, 1, VFFT_RACE_MIN, 1, 0, _il2d_ip_reset, &trs, 1};
                        vfft_race_arm_t ta[3];
                        double tns[3];
                        int na3 = 0, tw;
                        rc2.lmtx = NULL;
                        memset(&lca, 0, sizeof lca);
                        if (lmc)
                        {
                            lca.h = lh;
                            lca.z = tz;
                            lca.zo = ip ? tz : tzo;
                            lca.wc = c->lmsw;
                            lca.T = Tc;
                            lca.lmarm = (Tc > 1 && c->nat && c->lmmt >= 0) ? 1 + c->lmmt : 0;
                            lca.lmmsw = c->lmmsw;
                            ta[na3].name = "chain";
                            ta[na3].run = _lm_chain_arm;
                            ta[na3++].ctx = &lca;
                        }
                        if (n1a)
                        {
                            ta[na3].name = "chain";
                            ta[na3].run = _il2d_n1arm_chain;
                            ta[na3++].ctx = &rc2;
                        }
                        ta[na3].name = "turned";
                        ta[na3].run = _il2d_tpc_arm_run;
                        ta[na3++].ctx = &tac;
                        if (Tc > 1)
                            _vfft_pool_arm(Tc);
                        for (i3 = 0; i3 < tn; i3++)
                            tz[i3] = 1.0 + 1e-6 * (double)(i3 & 511);
                        memcpy(tsd, tz, tn * sizeof(vfft_real));
                        tp.reps = _il2d_race_reps(ta[0].run, ta[0].ctx, chip ? (double)N : 0.0);
                        tw = vfft_race_run(&tp, ta, na3, tns);
                        if (getenv("VFFT_IL2D_LOG"))
                        {
                            int a3;
                            fprintf(stderr, "[il2d] tpc vs the Rader chain at %dx%zu, T=%d %s (reps %d):", N, rn, Tc,
                                    ip ? "ip" : "oop", tp.reps);
                            for (a3 = 0; a3 < na3; a3++)
                                fprintf(stderr, " %s%s=%.1f us", ta[a3].name,
                                        a3 == na3 - 1 ? "" : (lmc && a3 == 0) ? (lca.lmarm ? "/crowned-threaded" : "/crowned-serial")
                                                                              : "/n-arm-pass",
                                        tns[a3] / 1e3);
                            fprintf(stderr, " -> %s\n", tw == na3 - 1 ? "TURNED" : "rader chain");
                        }
                        if (tw == na3 - 1)
                            use_blu = 2; //! the turned pass: the mark blu = M, and tpc = 1
                        else
                            _il2d_tpc_drop(c);
                    }
                    else
                        _il2d_tpc_drop(c);
                    _lm_chain_plan_free(lh);
                    if (lfo)
                        _lm_chain_close(&lf);
                    vfft_aligned_free(tz);
                    vfft_aligned_free(tzo);
                    vfft_aligned_free(tsd);
                }
                //! The choice is recorded with the chain that the plan runs.
                if (!be)
                {
                    vw2_ilcol_chain_bank(&W->vw2, key,
                                         use_blu ? bR : c->R,
                                         use_blu ? bnst : c->nst,
                                         -1, -1, -1, -1, -1,
                                         use_blu ? M2 : 0, 0.0);
                    //! The token of the direction of the request: tpc or tpc_c2r for a real key.
                    if (use_blu == 2)
                    {
                        char tkb[16];
                        vw2_ilcol_tok_seti(&W->vw2, key, _il2d_tpc_tok(key, cfg, tkb, sizeof tkb), 1);
                    }
                    _vw2_persist(W, cfg);
                }
                if (use_blu)
                {
                    //! The engine of the chain of N goes with that chain.
                    if (c->rd0)
                    {
                        _ilrd_col0_ctx_clear(c->rd0);
                        if (_il2d_rd0_free_hook)
                            _il2d_rd0_free_hook(c->rd0);
                        c->rd0 = NULL;
                    }
                    for (s3 = 0; s3 < c->nst; s3++)
                    {
                        vfft_aligned_free(c->tf[s3]);
                        vfft_aligned_free(c->tb[s3]);
                    }
                    memcpy(c->R, bR, sizeof bR);
                    memcpy(c->L, bL, sizeof bL);
                    memcpy(c->f, bf, sizeof bf);
                    memcpy(c->b, bb, sizeof bb);
                    memcpy(c->tf, btf, sizeof btf);
                    memcpy(c->tb, btb, sizeof btb);
                    c->nst = bnst;
                    c->blu = M2;
                    c->bluchf = bchf;
                    c->bluchb = bchb;
                    c->blukf = bkf;
                    c->blukb = bkb;
                    c->bluscr = bscr;
                    //! A Bluestein leaves the axis natural by construction: no map is needed.
                    if (c->nat)
                    {
                        free(c->natperm);
                        vfft_aligned_free(c->natscr);
                        c->natperm = NULL;
                        c->natscr = NULL;
                        c->nat = 0;
                    }
                    //! The turned pass won against the Rader chain: the tables of the Bluestein go.
                    if (use_blu == 2)
                    {
                        c->tpc = 1;
                        _il2d_blu_drop_tables(c);
                    }
                    else if (!be)
                    {
                        /* The Bluestein beat the chain: the turned pass races the Bluestein now, as
                         * in the build without a chain, so that tpc= is on the row from the create
                         * that took the Bluestein. A later create reads tpc= from the row, and
                         * races it only where the row has none. */
                        _il2d_tpc_race(W, cfg, key, c, N, rn);
                    }
                }
                else
                {
                    for (s3 = 0; s3 < bnst; s3++)
                    {
                        vfft_aligned_free(btf[s3]);
                        vfft_aligned_free(btb[s3]);
                    }
                    vfft_aligned_free(bchf);
                    vfft_aligned_free(bchb);
                    vfft_aligned_free(bkf);
                    vfft_aligned_free(bkb);
                    vfft_aligned_free(bscr);
                }
            }
        }
        else if (hasodd && be && atoi(be) == 0)
            ; //! the environment keeps the chain
    }
    if (!chain_ok)
    {
        /* No chain and no Bluestein: the request is refused, with a warning. The split library
         * is never used in place of the interleaved one. */
        _vfft_warn("vfft_create: IL 2D c2c %dx%zu — N has no "
                   "native column chain (radices 4..64, no "
                   "leftover factor)%s",
                   N, rn,
                   " and the Bluestein column route could "
                   "not be built");
        {
            _il2d_col_free(c);
            return 0;
        }
    }

    if (!c->blu && !il2d_tbl_done &&
        _il2d_build_tables(N, c->nst, c->R, c->L, c->tf, c->tb))
    {
        _vfft_warn("vfft_create: IL column pass %dx%zu — stage tables failed; unsupported",
                   N, rn);
        _il2d_col_free(c);
        return 0;
    }
#ifdef VFFT_FLOAT
    //! A lane-major batch in natural order: its stages on the kernels of FCP, as the race of its chains timed them.
    if (key->lm && c->nat && !_lmtx_signed(c, 1))
    {
        _vfft_warn("vfft_create: IL lane-major column pass %dx%zu: out of memory (the tables of its stages)", N, rn);
        if (oom)
            *oom = 1;
        _il2d_col_free(c);
        return 0;
    }
#endif
    //! A Rader stage has to have its engine, and the descriptor its tags.
    if (!c->blu && c->nst >= 1 && VFFT_IL2D_RADER_RADIX(c->R[0]) && (!c->rd0 || !c->tf[0] || !c->tb[0]))
    {
        _vfft_warn("vfft_create: IL column pass %dx%zu - the Rader stage at %d has no engine on the plan; unsupported",
                   N, rn, c->R[0]);
        _il2d_col_free(c);
        return 0;
    }
    _ilrd_col0_ctx_clear(c->rd0); //! the build is over: no later set of tables names this engine
    c->N = N;
    c->rn = rn;
    *bwl = il2d_bwl;
    *btf = il2d_btf;
    *bro = il2d_bro;
    *bcmt = il2d_bcmt;
    *bcmtt = il2d_bcmtt;
    *bblu = il2d_bblu;
    return 1;
}

/* The pairs of a race, where the row plan is ZCP. ZCP takes one call for each row. The two passes
 * of a pair (ro=3) take a chunk of rows in each call, but need more operations. Which of the two is
 * faster depends on the plane and on the machine, so the race of the whole execute times both: the
 * create builds the pairs of N2 beside its row plan, and each of them is a candidate with every
 * chunk. A pair that wins becomes the row plan, and is recorded as such (the rp_ tokens, with ro=3
 * and rbk=); the others are freed. A length with a row kernel needs no pair: the kernel is its way
 * to take many rows in one call. */
#define VFFT_IL2D_PAIRS 3 //!< the most pairs of a length: 4x16, 8x8 and 16x4 at 64
struct il2d_pairs_s
{
    int n;                                    //!< the pairs
    struct vfft_plan_s *p[VFFT_IL2D_PAIRS];   //!< each as a 1D plan of N2
    struct vfft_wisdom_s *S[VFFT_IL2D_PAIRS]; //!< the private store that it was created from
    //! Its kernels that loop over rows: the first and the second pass forward, the same backward.
    vfft_il2p_fn k[VFFT_IL2D_PAIRS][4];
};
//! Puts pair i of the race on the plan, as the pair of the two passes.
static void _il2d_pair_on(struct vfft_plan_s *h, int i)
{
    const struct il2d_pairs_s *P = h->il2d_pairs;
    h->il2d_rowb2_p = P->p[i]->k1il2p;
    h->il2d_rowb2_leaf_f = P->k[i][0];
    h->il2d_rowb2_mid_f = P->k[i][1];
    h->il2d_rowb2_t2t_b = P->k[i][2];
    h->il2d_rowb2_n1_b = P->k[i][3];
}
/*! Builds the pairs of a race: every pair of N2 whose four kernels have forms that loop over rows
 *  (_il2d_rowloop_twin), which are those of radix 4, 8 and 16. Nothing is built where the row plan
 *  is not ZCP, where N2 has a row kernel, and in a replay, which measures nothing. */
static void _il2d_pairs_build(struct vfft_plan_s *h, const vfft_cfg_t *cfg)
{
    const int N2 = h->N2, T = h->nthreads > 1 ? h->nthreads : 1;
    struct il2d_pairs_s *P;
    int R1;
    if (!h->il2d_row->k1zcp || h->il2d_rowb_f || vfft_replaying())
        return;
    P = (struct il2d_pairs_s *)vfft_plain_calloc(1, sizeof *P);
    for (R1 = 4; P && R1 <= 16; R1 *= 2)
    {
        const int R2 = N2 / R1;
        struct vfft_wisdom_s *S;
        struct vfft_plan_s *p;
        vfft_cfg_t pc;
        if (R1 * R2 != N2 || R2 < 4 || R2 > 16 || (S = _k1_il_pair_store(N2, R1, R2)) == NULL)
            continue;
        memset(&pc, 0, sizeof pc);
        pc.transform = VFFT_C2C;
        pc.placement = VFFT_INPLACE;
        pc.rigor = cfg->rigor;
        pc.dims = 1;
        pc.n[0] = N2;
        pc.howmany = 1;
        pc.order = VFI_ORDER_NATURAL;
        pc.layout = VFI_LAYOUT_IL;
        pc.nthreads = 1;
        pc.wisdom = (vfft_wisdom *)S;
        pc.wisdom_write = 0;
        p = (struct vfft_plan_s *)_vfft_create_cfg(&pc);
        if (p && p->k1il2p)
        {
            vfft_il2p_fn *k = P->k[P->n];
            k[0] = _il2d_rowloop_twin(p->k1il2p->leaf_f);
            k[1] = _il2d_rowloop_twin(p->k1il2p->mid_f);
            k[2] = _il2d_rowloop_twin(p->k1il2p->t2t_b);
            k[3] = _il2d_rowloop_twin(p->k1il2p->n1_b_r2);
            if (k[0] && k[1] && k[2] && k[3])
            {
                P->p[P->n] = p;
                P->S[P->n++] = S;
                continue;
            }
        }
        if (p)
            vfft_destroy(p);
        vfft_child_store_free(S);
    }
    if (P && P->n)
        h->il2d_rowb2_scr = (vfft_real *)vfft_aligned_alloc((size_t)T * 2 * (size_t)VFFT_IL2D_RB2_CHUNK * (size_t)N2 *
                                                            sizeof(vfft_real));
    h->il2d_pairs = P;
    if (h->il2d_rowb2_scr)
        _il2d_pair_on(h, 0);
}
/*! Ends the race for the pairs. The pair that won becomes the row plan, in place of ZCP: the clones
 *  of the old row plan are freed, and its rows count as measured by this plan, so that they go on
 *  its row. Every other pair is freed, and with them the scratch where no pair won. */
static void _il2d_pairs_settle(struct vfft_plan_s *h)
{
    struct il2d_pairs_s *P = h->il2d_pairs;
    int i, k;
    if (!P)
        return;
    for (i = 0; i < P->n; i++)
    {
        struct vfft_plan_s *p = P->p[i];
        struct vfft_wisdom_s *S = P->S[i];
        if (h->il2d_rowb2 && h->il2d_rowb2_p == p->k1il2p)
        {
            p = h->il2d_row;
            S = h->il2d_rowS;
            h->il2d_row = P->p[i];
            h->il2d_rowS = P->S[i];
            for (k = 0; k < h->il2d_rowS->vw2.nrec; k++)
                h->il2d_rowS->vw2.rec[k].own = 1;
            _il2d_clone_set_drop(&h->il2d_roww, &h->il2d_roww_n);
        }
        vfft_destroy(p);
        vfft_child_store_free(S);
    }
    if (!h->il2d_rowb2)
    {
        vfft_aligned_free(h->il2d_rowb2_scr);
        h->il2d_rowb2_scr = NULL;
        h->il2d_rowb2_p = NULL;
        h->il2d_rowb2_leaf_f = h->il2d_rowb2_mid_f = h->il2d_rowb2_t2t_b = h->il2d_rowb2_n1_b = NULL;
    }
    free(P);
    h->il2d_pairs = NULL;
}

/*!
 * @brief One configuration of the race of the whole execute (_il2d_axis_race), as a
 *        candidate.
 *
 * It holds the way of the rows, the band width, the tile and, on several threads, the
 * threaded form. The candidate sets them on the plan, and runs one whole forward execute
 * through the walk that the plan runs: the natural banded walk in natural order, and the
 * scrambled one otherwise.
 * @verbatim
 *   mt      1: the candidate runs threaded, in the form that natarm, msw and natst name (a
 *           form of the threading race, _il2d_c2c_mt_race); 0: the serial walk
 *   natarm  the threaded form. 0: the bands, at a band width; without bands, the stages and
 *           blocks of a natural chain, or one range of columns for each worker; and the
 *           walk of the turned form or of the skewed form. 1: the strips. 2: the tile
 *   msw     the width of a strip of the strips; 0: the whole range of a worker
 *   natst   1: the last stage of a natural chain staged; 0: at its natural stride
 *   grp     the group of the form: the configurations that are raced in one form
 * @endverbatim
 */
typedef struct
{
    struct vfft_plan_s *h;
    vfft_real *z;
    vfft_real *zo;   //!< the destination: z in place, a second plane out of place
    int wl, cut, ro; //!< the band, its cut, and the way of the rows
    int wc;          //!< the column tile of the walk without bands; 0: the whole plane
    int kb;          //!< ro = 3: the chunk of the two passes, in KB
    int pair;        //!< ro = 3: the pair, as an index into il2d_pairs; 0 where the row plan is the pair
    int csk;         //!< 1: the skewed form
    int mt;
    int natarm, msw, natst;
    int grp;
    char name[48];
} _il2d_axis_arm_t;
static void _il2d_axis_arm_set(const _il2d_axis_arm_t *c);
//! The candidate: sets its configuration on the plan, and runs one forward execute.
static void _il2d_arm_axis(void *v)
{
    _il2d_axis_arm_t *c = (_il2d_axis_arm_t *)v;
    _il2d_axis_arm_set(c);
    _vfft_exec6((vfft_plan)c->h, VFFT_FORWARD, c->z, NULL, c->zo, NULL);
}
//! Sets the configuration of a candidate on the plan; nothing runs.
static void _il2d_axis_arm_set(const _il2d_axis_arm_t *c)
{
    struct vfft_plan_s *h = c->h;
    h->il2d_col.wl = c->wl;
    h->il2d_col.cut = c->cut;
    h->il2d_col.tfuse = (c->wl > 0);
    h->il2d_col.wc = c->wc;
    h->il2d_rowb = (c->ro == 2);  //! ro = 2: the row kernel
    h->il2d_rowb2 = (c->ro == 3); //! ro = 3: the two passes of the row plan
    h->il2d_turn = (c->ro == 4);  //! ro = 4: the turned form
    h->il2d_csk = c->csk;         //! the skewed form
    if (c->ro == 3)
    {
        h->il2d_rowb2_ch = (int)_il2d_rb2_rows(c->kb, (size_t)h->N2);
        if (h->il2d_pairs)
            _il2d_pair_on(h, c->pair);
    }
    //! Threaded: the candidate runs in one threaded form; _il2d_axis_race groups them by form.
    if (c->mt)
    {
        h->il2d_col.colmt = 1;
        h->il2d_col.natarm = c->natarm;
        h->il2d_col.msw = c->msw;
        h->il2d_col.natst = c->natst;
    }
    else
    {
        /* The serial walk: every candidate on one thread, and the serial ones ("+s") on several.
         * Its last stage is staged, as a plan that stays serial runs it (_il2d_c2c_mt_race). */
        h->il2d_col.colmt = 0;
        h->il2d_col.natarm = 0;
        h->il2d_col.msw = 0;
        h->il2d_col.natst = 1;
    }
}
/*!
 * @brief Races the candidates ac[idx[0 .. n)) of the race of the whole execute.
 *
 * The rounds alternate their order, and the minimum counts. A race holds at most
 * VFFT_RACE_MAX_ARMS candidates: a larger set is cut into even, interleaved parts, and the
 * winners of the parts race again in the same way.
 *
 * @param ac      the candidates
 * @param idx     the candidates to race, as indices into ac
 * @param n       how many
 * @param rounds  the samples of each candidate
 * @param reps    the runs in one sample
 * @param warm    the untimed passes of each candidate first. Above 0 the candidates are
 *                threaded: no pause, and one untimed execute before every sample
 * @param bns     receives the time of the winner, from the last race that it ran
 * @param ns_out  receives the time of each candidate in the race that it ran; may be NULL
 * @param rs      the reset of a plane in place, laid again before every sample; NULL: none
 * @return the index of the winner in ac; -1 when n is 0
 */
static int _il2d_axis_heat(_il2d_axis_arm_t *ac, const int *idx, int n, int rounds, int reps, int warm, double *bns,
                           double *ns_out, _il2d_ip_reset_t *rs)
{
    vfft_race_arm_t arms[VFFT_RACE_MAX_ARMS];
    double ns[VFFT_RACE_MAX_ARMS], wns[VFFT_RACE_MAX_ARMS];
    int wins[VFFT_RACE_MAX_ARMS], nw = 0, c0, i;
    const int nch = (n + VFFT_RACE_MAX_ARMS - 1) / VFFT_RACE_MAX_ARMS;
    if (n <= 0)
        return -1;
    //! Part c0 holds the candidates c0, c0 + nch, c0 + 2 nch, and so on.
    for (c0 = 0; c0 < nch; c0++)
    {
        const vfft_race_proto_t proto = {rounds, reps, VFFT_RACE_MIN, 1, warm, rs ? _il2d_ip_reset : NULL, rs, 0,
                                         warm > 0 ? 1 : 0};
        int m = 0, best = 0;
        for (i = c0; i < n; i += nch)
        {
            arms[m].name = ac[idx[i]].name;
            arms[m].run = _il2d_arm_axis;
            arms[m].ctx = &ac[idx[i]];
            m++;
        }
        vfft_race_run(&proto, arms, m, ns);
        for (i = 0; i < m; i++)
        {
            if (ns[i] < ns[best])
                best = i;
            if (ns_out)
                ns_out[c0 + i * nch] = ns[i];
        }
        wns[nw] = ns[best];
        wins[nw++] = idx[c0 + best * nch];
    }
    if (nw == 1)
    {
        *bns = wns[0];
        return wins[0];
    }
    return _il2d_axis_heat(ac, wins, nw, rounds, reps, warm, bns, NULL, rs);
}

static int _il2d_axis_heat(_il2d_axis_arm_t *ac, const int *idx, int n, int rounds, int reps, int warm, double *bns,
                           double *ns_out, _il2d_ip_reset_t *rs);
/*! Sets the choice of the race on the plan: the band width and its cut, the column tile of the
 *  serial walk, the way of the rows with the chunk and the pair of the two passes, and the skewed
 *  form. */
static void _il2d_axis_set_cfg(struct vfft_plan_s *h, int N2, int bwl, int bro, int bwc, int bkb, int bpair, int bcsk)
{
    int cut = 0;
    //! The cut of the winning width; 0 where it has none.
    if (bwl > 0)
    {
        const int r = vfft_policy_il2d_cut_of(h->il2d_col.nst, h->il2d_col.L, bwl);
        if (r >= 0)
            cut = r;
    }
    h->il2d_col.wl = bwl;
    h->il2d_col.cut = cut;
    h->il2d_col.tfuse = (bwl > 0);
    h->il2d_col.wc = bwc;
    h->il2d_rowb = (bro == 2);
    h->il2d_rowb2 = (bro == 3);
    h->il2d_turn = (bro == 4);
    h->il2d_csk = bcsk;
    if (bro == 3)
    {
        h->il2d_rowb2_ch = (int)_il2d_rb2_rows(bkb, (size_t)N2);
        if (h->il2d_pairs)
            _il2d_pair_on(h, bpair);
    }
}
/*! Records the choice on the row of the plan, at the thread count of the plan: the row of a
 *  threaded plan is its own. With mt, the choice of the threading is recorded with it, in
 *  the tokens of the threading race (_il2d_c2c_mt_race: cmt, cmtt, mtarm, msw, nls, mtns). On
 *  several threads nothing is recorded after a failed allocation (vfft_alloc_failed): the way
 *  and the threading are one choice, and the next create makes it again. */
static void _il2d_axis_bank(struct vfft_plan_s *h, struct vfft_wisdom_s *W, const vfft_cfg_t *cfg, int N1, int N2,
                            int mt, int bwc, int bkb, double best)
{
    const int ord = vfft_policy_ord_rankn(cfg);
    if (h->nthreads > 1 && vfft_alloc_failed())
        return;
    vw2_2d_il_chain_bank(&W->vw2, N1, N2, h->il2d_col.R, h->il2d_col.nst,
                         h->il2d_col.wl, h->il2d_col.tfuse, _il2d_ro_of(h),
                         mt ? h->il2d_col.colmt : -1, mt ? h->nthreads : -1,
                         (N1 & (N1 - 1)) ? h->il2d_col.blu : -1, best, ord, h->nthreads, _il2d_ip_row(cfg));
    //! sw= the column tile, rbk= the chunk of the two passes, turn= and csk= the two forms.
    vw2_2d_il_tok_seti(&W->vw2, N1, N2, ord, h->nthreads, "sw", bwc, _il2d_ip_row(cfg));
    vw2_2d_il_tok_seti(&W->vw2, N1, N2, ord, h->nthreads, "rbk", bkb, _il2d_ip_row(cfg));
    vw2_2d_il_tok_seti(&W->vw2, N1, N2, ord, h->nthreads, "turn", h->il2d_turn, _il2d_ip_row(cfg));
    vw2_2d_il_tok_seti(&W->vw2, N1, N2, ord, h->nthreads, "csk", h->il2d_csk, _il2d_ip_row(cfg));
    if (mt)
    {
        vw2_2d_il_tok_seti(&W->vw2, N1, N2, ord, h->nthreads, "mtarm", h->il2d_col.natarm, _il2d_ip_row(cfg));
        vw2_2d_il_tok_seti(&W->vw2, N1, N2, ord, h->nthreads, "msw", h->il2d_col.msw, _il2d_ip_row(cfg));
        if (h->il2d_col.nat)
            vw2_2d_il_tok_seti(&W->vw2, N1, N2, ord, h->nthreads, "nls", h->il2d_col.natst, _il2d_ip_row(cfg));
        vw2_2d_il_tok_seti(&W->vw2, N1, N2, ord, h->nthreads, "mtns", (int)best, _il2d_ip_row(cfg));
    }
    _vw2_persist(W, cfg);
}
/*!
 * @brief Races the whole execute of a 2D complex plan over its band widths, the ways of its
 *        rows and its tiles; on several threads, over its threaded forms as well.
 *
 * Why the whole execute. A band width gains much on some planes and loses on others, so it
 * is measured for each plan and never set by rule; and the best width depends on the way the
 * rows run, so the two are raced together, on the column chain and the rows at once.
 *
 * The way of the rows is raced only where a question is left (vfft_policy_il2d_row_fixed).
 * A row kernel that holds its whole row in the registers is the way of the rows: one call of
 * the row plan for each row, and the two passes, are no candidates beside it. Above those
 * lengths they race. The two passes are those of the row plan where it is a pair; where it is
 * ZCP, they are those of the pairs built for this race (il2d_pairs), and each pair is a
 * candidate. The turned form is a candidate only where the skewed form is none:
 * when both axes are one kernel, the column goes first, which is two walks over the plane
 * and not three. There is no way 1.
 *
 * On several threads, with a pool, every configuration is timed in its serial walk and in
 * every threaded form that it has: a threaded chain then meets the threaded turned form and
 * the threaded skewed form. A race on one thread would often choose a way that has no
 * threaded walk. The threaded walks do not use the column tile of the serial walk, nor, for
 * a natural plan, any band width: such configurations run serial only. The width is a
 * matter of the bands, and to time the strips at every width would choose a width by noise.
 * Each form races the configurations that it can run, and the winners of the forms meet in
 * one final: the way and the threaded form are one choice, recorded together.
 *
 * The order in the key of every row recorded here is the order of the request, and never
 * the natural flag of the pass. A natural plan whose chain is natural by construction (one
 * stage, or a Bluestein axis) has il2d_col.nat == 0. By that flag, its choices would land
 * on the scrambled row: the natural plan would race at every create, and the scrambled plan
 * would run on a measurement of the natural one.
 *
 * @param h         the plan
 * @param W         the wisdom bundle
 * @param cfg       the request
 * @param N1        the rows
 * @param N2        the columns
 * @param cand      0: the race of the chain of the plan; the winner is set on the plan and
 *                  recorded. 1 (several threads only; the chain race on T threads,
 *                  _il2d_chain_race_t): the chain of the descriptor is a candidate, timed in
 *                  its threaded forms only, and nothing is set or recorded
 * @param win_out   receives the winning configuration; may be NULL
 * @param best_out  receives its time; may be NULL
 * @return cand = 0: 1 on several threads, where the threading was chosen with the way, and
 *         0 on one thread or without memory. cand = 1: 1 with a winner, 0 when no threaded
 *         form can run
 */
static int _il2d_axis_race(struct vfft_plan_s *h, struct vfft_wisdom_s *W,
                           const vfft_cfg_t *cfg, int N1, int N2, int cand, _il2d_axis_arm_t *win_out,
                           double *best_out)
{
    const size_t T = (size_t)N1 * N2;
    vfft_real *z = (vfft_real *)vfft_aligned_alloc(2 * T * sizeof(vfft_real));
    /* The planes are aligned, as every plane that a plan runs on. The race runs in the placement
     * of the plan: a plan out of place races from one plane to another, as it runs. Racing
     * from z to z would rank a form that depends on the placement, as the skewed form does,
     * the other way round. */
    vfft_real *zo = (h->placement == VFFT_OUTOFPLACE) ? (vfft_real *)vfft_aligned_alloc(2 * T * sizeof(vfft_real)) : z;
    int wlc[14], nwl = 1, wi, ro, bwl = 0, bro = 0, bwc = 0, bkb = 8, bpair = 0, bcsk = 0, csk;
    int swl[6], nsw = 0;
    double best = 1e300;
    size_t i;
    int reps = (int)(1e6 / (double)(T + 1));
    /* 1: several threads, and a pool. Every configuration is then timed in its serial walk and
     * in every threaded form that it has: see the description of the function. */
    const int mt = (h->nthreads > 1 && thread_pool_workers_for(h->nthreads) >= 2);
    vfft_real *zseed = NULL; //! in place on several threads: the saved copy of the plane
    _il2d_ip_reset_t zrs;
    _il2d_ip_reset_t *zrsp = NULL;
    if (reps < 2)
        reps = 2;
    if (!z || !zo)
    {
        vfft_aligned_free(z);
        if (zo != z)
            vfft_aligned_free(zo);
        return 0;
    }
    for (i = 0; i < 2 * T; i++)
        z[i] = 1.0 + 1e-6 * (double)(i & 1023);
    if (mt && zo == z && (zseed = (vfft_real *)vfft_aligned_alloc(2 * T * sizeof(vfft_real))) != NULL)
    {
        memcpy(zseed, z, 2 * T * sizeof(vfft_real));
        zrs.p = z;
        zrs.seed = zseed;
        zrs.n = 2 * T;
        zrsp = &zrs;
    }
    //! The band widths: 0, for the walk without bands, and the widths that the chain allows.
    wlc[0] = 0;
    {
        int p, s2;
        for (p = 0; p < VFFT_IL2D_WL_LADDER_N && nwl < 14; p++)
        {
            const int w = VFFT_IL2D_WL_LADDER[p];
            int cut = -1;
            cut = vfft_policy_il2d_wl_cut(N1, h->il2d_col.nst, h->il2d_col.L, w);
            if (cut >= 0)
                wlc[nwl++] = w;
        }
        /* The sub-lengths of the stages as widths. For a very long N1 the fixed widths end at
         * 256, which leaves the cut deep in the chain: several wide stages then sweep the
         * whole plane in every execute. The sub-lengths L[s] are the natural band widths:
         * wl == L[s] takes every stage from s on into the bands, which stay in the L2, and
         * leaves s wide stages. A width is a candidate when its band fits the L2 of this
         * machine (vfft_policy_fits_l2_lanes). The race decides: such a width is a candidate, and
         * never a default of the plan. */
        for (s2 = 1; s2 < h->il2d_col.nst && nwl < 14; s2++)
        {
            const int w = h->il2d_col.L[s2];
            int dup = 0, p2;
            if (!vfft_policy_il2d_band_ok(N1, h->il2d_col.nst, h->il2d_col.L, w))
                continue;
            if (!vfft_policy_fits_l2_lanes((size_t)w, (size_t)N2))
                continue;
            for (p2 = 0; p2 < nwl; p2++)
                if (wlc[p2] == w)
                    dup = 1;
            if (!dup)
                wlc[nwl++] = w;
        }
    }
    //! By rule, a composite or odd column on one thread within the L2 races no band.
    if (!vfft_policy_il2d_bands_race(N1, N2, h->nthreads))
        nwl = 1;
    /* VFFT_IL2D_WL=w sets the band width by hand (0: no bands): the race keeps that one
     * candidate. A width that is not among the candidates is ignored. */
    {
        const char *e = vfft_dev_switch("VFFT_IL2D_WL");
        if (e)
        {
            const int w = atoi(e);
            int p2, hit = 0;
            for (p2 = 0; p2 < nwl; p2++)
                if (wlc[p2] == w)
                    hit = 1;
            if (hit)
            {
                wlc[0] = w;
                nwl = 1;
            }
        }
    }
    //! The column tile of the walk without bands: every width of the list, beside wl = 0.
    nsw = _il2d_sw_ladder(N1, N2, 1, swl, 6);
    /* Every configuration (the way of the rows, the band width, the tile) is a candidate of
     * one race, whose rounds alternate their order. Timed each in a block of its own, a drift
     * of the machine favours whichever candidate ran in the cooler moment, and can choose a
     * width that loses by several per cent. */
    {
        //! On the heap: on several threads, a configuration runs in every threaded form it has.
        const int amax = 2048;
        _il2d_axis_arm_t *ac = (_il2d_axis_arm_t *)vfft_plain_calloc((size_t)amax, sizeof *ac);
        int *idx = (int *)vfft_plain_malloc((size_t)amax * sizeof(int));
        double *ans = (double *)vfft_plain_malloc((size_t)amax * sizeof(double));
        int na = 0, a, win = -1, lad[6], nl = 0;
        /* 1: the row kernel is the way of the rows, with no call for each row and no two passes
         * beside it, because it holds its row in the registers. */
        const int rofix = vfft_policy_il2d_row_fixed(N2, h->il2d_rowb_f != NULL, vfft_il_row_split(N2));
        //! The pairs whose two passes race: those built for the race, or the row plan.
        const int npair = h->il2d_pairs ? h->il2d_pairs->n : 1;
        if (!ac || !idx || !ans)
        {
            free(ac);
            free(idx);
            free(ans);
            if (zo != z)
                vfft_aligned_free(zo);
            vfft_aligned_free(z);
            vfft_aligned_free(zseed);
            return 0;
        }
        //! The strip widths of the threaded strips; the turned and the skewed forms have none.
        if (mt)
            nl = _il2d_sw_ladder(N1, N2, h->nthreads, lad, 6);
        for (csk = 0; csk <= (h->il2d_csk_scr ? 1 : 0); csk++)
            for (ro = 0; ro <= 4; ro++)
                for (wi = 0; wi < nwl && na < amax; wi++)
                {
                    int s2, cut = 0;
                    const int w = wlc[wi];
                    (void)s2;
                    /* The skewed form: no bands and no tile, with the row ways 0, 2 and 3 (way 0
                     * through the out-of-place 1D plan of N2, where that was built). It is never
                     * combined with the turned form. */
                    if (csk && (w != 0 || ro == 4 || (ro == 0 && !h->il2d_csk_row)))
                        continue;
                    /* The ways of the rows. 0: one call of the row plan for each row. 2: the row
                     * kernel, where the length has one. 3: the two passes of a pair, where its
                     * stage kernels have forms that loop over rows. There is no way 1. Ways
                     * 0 and 3 only where the row kernel leaves the question open (rofix). 4: the
                     * turned form, the whole plane through the 1D engine: one candidate, without
                     * bands or tile, and only where its plan of N1 was built and the skewed form
                     * is not a candidate. */
                    if (ro == 1 || (ro == 2 && !h->il2d_rowb_f) || (ro == 3 && (!h->il2d_rowb2_leaf_f || rofix)) ||
                        (ro == 0 && rofix) || (ro == 4 && (!h->il2d_turn_plan || w != 0 || h->il2d_csk_scr)))
                        continue;
                    //! The cut of the width; 0 where it has none.
                    if (w > 0)
                    {
                        const int r = vfft_policy_il2d_cut_of(h->il2d_col.nst, h->il2d_col.L, w);
                        if (r >= 0)
                            cut = r;
                    }
                    {
                        int sub, ki, f;
                        for (sub = 0; sub <= (w == 0 && ro != 4 && !csk ? nsw : 0) && na < amax; sub++)
                            for (ki = 0; ki < (ro == 3 ? 4 * npair : 1) && na < amax; ki++)
                            {
                                const int kc = ki % 4, pair = ki / 4; //! every chunk of every pair
                                const int kb = ro == 3 ? VFFT_IL2D_RB2_KB_LADDER[kc] : 0;
                                /* The forms of the configuration: {mt, natarm, msw, natst, group}.
                                 * First the serial walk: on several threads the candidate "+s", by
                                 * which a plane that stays serial chooses its way. Then, on several
                                 * threads, every threaded form that the threading race has for it
                                 * (_il2d_c2c_mt_race): the one walk of the turned form or of the
                                 * skewed form; the bands of a scrambled width; and, without bands
                                 * or tile, the stages and blocks, the strips whole and at each
                                 * width, and the tile, with the last stage of a natural chain
                                 * staged and at its natural stride. A column tile, and a band
                                 * width of a natural plane, have no threaded walk, so such
                                 * configurations run serial only. */
                                int fv[1 + 2 * 9][5], nfv = 0;
                                if (ro == 3 && kc > 0 &&
                                    _il2d_rb2_rows(kb, (size_t)N2) == _il2d_rb2_rows(VFFT_IL2D_RB2_KB_LADDER[kc - 1], (size_t)N2))
                                    continue; //! the same chunk in rows: one candidate
#define _IL2D_AXF(M_, A_, S_, L_, G_) \
    do                                \
    {                                 \
        fv[nfv][0] = (M_);            \
        fv[nfv][1] = (A_);            \
        fv[nfv][2] = (S_);            \
        fv[nfv][3] = (L_);            \
        fv[nfv][4] = (G_);            \
        nfv++;                        \
    } while (0)
                                _IL2D_AXF(0, 0, 0, 1, 0);
                                if (mt && !(sub > 0 || (w > 0 && h->il2d_col.nat)))
                                {
                                    if (ro == 4 || csk)
                                        _IL2D_AXF(1, 0, 0, 1, 1);
                                    else if (w > 0)
                                        _IL2D_AXF(1, 0, 0, 1, 2);
                                    else
                                    {
                                        int nv, k;
                                        for (nv = 0; nv < ((h->il2d_col.nat && h->il2d_col.natstage) ? 2 : 1); nv++)
                                        {
                                            const int lst = nv ? 0 : 1, g0 = 3 + 9 * nv;
                                            //! By stages and blocks, where the rule allows.
                                            if (!h->il2d_col.nat || vfft_policy_il2d_blocks_race(N1, N2, h->nthreads))
                                                _IL2D_AXF(1, 0, 0, lst, g0);
                                            if (h->il2d_col.nat)
                                                _IL2D_AXF(1, 1, 0, lst, g0 + 1);
                                            if (h->il2d_col.nat && h->il2d_col.R[0] >= 2)
                                                _IL2D_AXF(1, 2, 0, lst, g0 + 2);
                                            for (k = 0; k < nl; k++)
                                                _IL2D_AXF(1, 1, lad[k], lst, g0 + 3 + k);
                                        }
                                    }
                                }
#undef _IL2D_AXF
                                for (f = 0; f < nfv && na < amax; f++)
                                {
                                    size_t used;
                                    ac[na].h = h;
                                    ac[na].z = z;
                                    ac[na].zo = zo;
                                    ac[na].wl = w;
                                    ac[na].cut = cut;
                                    ac[na].ro = ro;
                                    ac[na].kb = kb;
                                    ac[na].pair = pair;
                                    ac[na].csk = csk;
                                    ac[na].mt = fv[f][0];
                                    ac[na].natarm = fv[f][1];
                                    ac[na].msw = fv[f][2];
                                    ac[na].natst = fv[f][3];
                                    ac[na].grp = fv[f][4];
                                    ac[na].wc = sub ? swl[sub - 1] : 0;
                                    if (sub)
                                        snprintf(ac[na].name, sizeof ac[na].name, "sw%d%s", ac[na].wc,
                                                 ro == 2 ? "+rowb" : ro == 4 ? "+turn"
                                                                             : "");
                                    else
                                        snprintf(ac[na].name, sizeof ac[na].name, "wl%d%s", w,
                                                 ro == 2 ? "+rowb" : ro == 4 ? "+turn"
                                                                             : "");
                                    used = strlen(ac[na].name);
                                    if (ro == 3)
                                        used += (size_t)snprintf(ac[na].name + used, sizeof ac[na].name - used, "+rb2k%d", kb);
                                    if (ro == 3 && h->il2d_pairs)
                                    {
                                        const vfft_il2p_plan_t *q = h->il2d_pairs->p[pair]->k1il2p;
                                        used += (size_t)snprintf(ac[na].name + used, sizeof ac[na].name - used, ":%dx%d", q->R1, q->R2);
                                    }
                                    if (csk && used < sizeof ac[na].name)
                                        used += (size_t)snprintf(ac[na].name + used, sizeof ac[na].name - used, "+csk");
                                    //! The name of the form: "+s" for the serial walk.
                                    if (mt && used < sizeof ac[na].name)
                                    {
                                        if (!ac[na].mt)
                                            snprintf(ac[na].name + used, sizeof ac[na].name - used, "+s");
                                        else if (ro == 4 || csk || w > 0)
                                            snprintf(ac[na].name + used, sizeof ac[na].name - used, "/%s",
                                                     w > 0 ? "bands" : "walk");
                                        else
                                            snprintf(ac[na].name + used, sizeof ac[na].name - used, "/%s%s",
                                                     ac[na].natarm == 2 ? "tile" : ac[na].natarm == 1 ? "strips"
                                                                               : h->il2d_col.nat      ? "block"
                                                                                                      : "matched",
                                                     (h->il2d_col.nat && !ac[na].natst) ? "/str" : "");
                                        if (ac[na].mt && ac[na].msw > 0)
                                        {
                                            used = strlen(ac[na].name);
                                            snprintf(ac[na].name + used, sizeof ac[na].name - used, "%d", ac[na].msw);
                                        }
                                    }
                                    na++;
                                }
                            }
                    }
                }
        //! One thread: every configuration in one race, the minimum of 2, the order alternated.
        if (!mt)
        {
            for (a = 0; a < na; a++)
                idx[a] = a;
            win = _il2d_axis_heat(ac, idx, na, 2, reps, 0, &best, ans, NULL);
        }
        else
        {
            /* Several threads: a winner for each form, and then a final. Were the way, the width
             * and the tiles chosen in one threaded form, and the form chosen afterwards for
             * that choice alone, a configuration that is best in another form would never be
             * timed in it. So each form races every configuration that it can run (the minimum
             * of 3, alternated). A threaded winner has to run threaded on T threads. The
             * winners, and the winner of the serial walks, then meet in one final on the whole
             * execute (the minimum of 5): the way and the threaded form are one choice,
             * recorded together (cmt, mtarm, msw, nls beside the other tokens). */
            int gw[32], ng = 0, g, pass;
            double gns[32];
            /* By rule, a composite or odd column larger than the L1 races no serial walk on
             * several threads (il/planning/policy_il.h). Where no threaded form can run, a
             * second pass races the serial walks alone: the plane cannot thread. */
            const int serial_ok = cand || vfft_policy_il2d_serial_races(N1, N2, h->nthreads);
            for (pass = 0; pass < 2 && !(pass && (serial_ok || ng)); pass++)
                for (g = pass ? 0 : (cand || !serial_ok) ? 1
                                                         : 0;
                     g < (pass ? 1 : 21) && ng < 32; g++)
                {
                    int n = 0, w2, gr;
                    double t2 = 1e300;
                    for (a = 0; a < na; a++)
                        if ((g == 0) ? !ac[a].mt : (ac[a].mt && ac[a].grp == g))
                            idx[n++] = a;
                    if (n == 0)
                        continue;
                    if (zrsp)
                        _il2d_ip_reset(zrsp);
                    gr = _il2d_race_reps_ns(_il2d_arm_axis, &ac[idx[0]], zrsp ? (double)T : 0.0, VFFT_IL2D_MT_SAMPLE_NS);
                    w2 = _il2d_axis_heat(ac, idx, n, 3, gr, 2, &t2, NULL, zrsp);
                    if (w2 < 0)
                        continue;
                    if (ac[w2].mt)
                    {
                        _il2d_axis_arm_set(&ac[w2]);
                        if (!_il2d_c2c_mt(h, z, zo, VFFT_FORWARD, h->nthreads))
                            continue; //! cannot run on T threads: not in the final
                    }
                    gns[ng] = t2;
                    gw[ng++] = w2;
                }
            {
                double fns[32];
                int fr = 1, fw;
                //! The samples of the final: about 1 ms of its fastest candidate.
                for (g = 0; g < ng; g++)
                {
                    int r2;
                    if (zrsp)
                        _il2d_ip_reset(zrsp);
                    r2 = _il2d_race_reps_ns(_il2d_arm_axis, &ac[gw[g]], zrsp ? (double)T : 0.0, VFFT_IL2D_MT_SAMPLE_NS);
                    if (r2 > fr)
                        fr = r2;
                }
                fw = _il2d_axis_heat(ac, gw, ng, 5, fr, 2, &best, fns, zrsp);
                win = fw;
                if (getenv("VFFT_IL2D_LOG"))
                {
                    fprintf(stderr, "[il2d] axis race %dx%d (%s, T=%d%s): %d arm(s), %d form champion(s):", N1, N2,
                            h->il2d_col.nat ? "nat" : "scr", h->nthreads, cand ? ", a candidate chain" : "", na, ng);
                    for (g = 0; g < ng; g++)
                        fprintf(stderr, " %s=%.0f(%.0f)", ac[gw[g]].name, fns[g], gns[g]);
                    fprintf(stderr, "\n");
                }
            }
        }
        if (win >= 0)
        {
            bwl = ac[win].wl;
            bro = ac[win].ro;
            bwc = ac[win].wc;
            bkb = ac[win].ro == 3 ? ac[win].kb : 8;
            bpair = ac[win].pair;
            bcsk = ac[win].csk;
        }
        if (getenv("VFFT_IL2D_LOG"))
        {
            if (!mt)
            {
                fprintf(stderr, "[il2d] axis race %dx%d (%s, T=%d):", N1, N2, h->il2d_col.nat ? "nat" : "scr", 1);
                for (a = 0; a < na; a++)
                    fprintf(stderr, " %s=%.0f", ac[a].name, ans[a]);
                fprintf(stderr, " -> wl=%d sw=%d ro=%d, %s\n", bwl, bwc, bro, win >= 0 ? ac[win].name : "-");
            }
            else
                fprintf(stderr, "[il2d] axis race %dx%d (%s, T=%d) -> wl=%d sw=%d ro=%d, %s (%.0f ns)\n", N1, N2,
                        h->il2d_col.nat ? "nat" : "scr", h->nthreads, bwl, bwc, bro, win >= 0 ? ac[win].name : "-",
                        best);
        }
        //! The threaded form of the winner; for a serial winner, colmt = 0 and a staged last stage.
        if (mt)
        {
            const int wm = win >= 0 && ac[win].mt;
            h->il2d_col.colmt = wm;
            h->il2d_col.natarm = wm ? ac[win].natarm : 0;
            h->il2d_col.msw = wm ? ac[win].msw : 0;
            h->il2d_col.natst = wm ? ac[win].natst : 1;
        }
        if (win_out && win >= 0)
            *win_out = ac[win];
        if (best_out)
            *best_out = best;
        free(ac);
        free(idx);
        free(ans);
    }
    //! A candidate chain: its winner only; nothing is set on the plan, and nothing recorded.
    if (cand)
    {
        if (zo != z)
            vfft_aligned_free(zo);
        vfft_aligned_free(z);
        vfft_aligned_free(zseed);
        return best < 1e299;
    }
    //! The winner is set and recorded; on several threads its threaded form was set above.
    _il2d_axis_set_cfg(h, N2, bwl, bro, bwc, bkb, bpair, bcsk);
    _il2d_axis_bank(h, W, cfg, N1, N2, mt, bwc, bkb, best);
    if (zo != z)
        vfft_aligned_free(zo);
    vfft_aligned_free(z);
    vfft_aligned_free(zseed);
    return mt; //! 1: the threading was chosen with the way
}

/* The chain race on several threads. The column chain was chosen by the race on one thread
 * (_il2d_col_build: the column pass in its serial forms), and a chain that ties or loses
 * there can win by several per cent when it is threaded. So, on several threads, after the
 * race of the whole execute has chosen a configuration for that chain, every other chain of
 * the pool is tried: the same list that the build of the column pass makes, with no filter
 * by the ranks of the race on one thread. Each chain is built on the descriptor of the plan,
 * with its tables, the forms of its stages raced as that build races them, and its natural
 * order, and it is raced in its threaded forms by the race of the whole execute
 * (_il2d_axis_race with cand = 1: a winner for each form and their final, nothing recorded).
 * The serial walk on several threads is the walk on one thread, whose chain the race on one
 * thread chose. The winners of the chains and the choice for the first chain meet in one
 * final on the whole execute: the minimum of 5, samples of about 1 ms, one untimed execute
 * before each. A new chain is put on the plan, the tables of the old one are freed, its
 * choice is recorded on the row of the plan at T, and its forms go back to the create,
 * which records them. A chain with a Rader stage, a Bluestein and the turned prime pass
 * keep what they have: they have no pool of chains to race. */

//! The chain of a column pass, with what belongs to it: taken off a descriptor, or put on one.
typedef struct
{
    int nst, R[8], L[8], nat;
    vfft_il2p_fn f[8], b[8];
    vfft_real *tf[8], *tb[8];
    int *natperm;
    vfft_real *natscr, *natstage;
    int own_natscr; //!< 1: natscr belongs to this chain; the descriptor had none
    char forms[64];
} _il2d_chainst_t;
//! Takes the chain off a descriptor.
static void _il2d_chainst_get(const vfft_ilcol_t *c, _il2d_chainst_t *s)
{
    s->nst = c->nst;
    memcpy(s->R, c->R, sizeof s->R);
    memcpy(s->L, c->L, sizeof s->L);
    memcpy(s->f, c->f, sizeof s->f);
    memcpy(s->b, c->b, sizeof s->b);
    memcpy(s->tf, c->tf, sizeof s->tf);
    memcpy(s->tb, c->tb, sizeof s->tb);
    s->nat = c->nat;
    s->natperm = c->natperm;
    s->natscr = c->natscr;
    s->natstage = c->natstage;
}
//! Puts a chain on a descriptor.
static void _il2d_chainst_put(vfft_ilcol_t *c, const _il2d_chainst_t *s)
{
    c->nst = s->nst;
    memcpy(c->R, s->R, sizeof c->R);
    memcpy(c->L, s->L, sizeof c->L);
    memcpy(c->f, s->f, sizeof c->f);
    memcpy(c->b, s->b, sizeof c->b);
    memcpy(c->tf, s->tf, sizeof c->tf);
    memcpy(c->tb, s->tb, sizeof c->tb);
    c->nat = s->nat;
    c->natperm = s->natperm;
    c->natscr = s->natscr;
    c->natstage = s->natstage;
}
//! Frees a chain: its tables, its map, its staging, and natscr where the chain owns it.
static void _il2d_chainst_free(_il2d_chainst_t *s)
{
    int k;
    for (k = 0; k < s->nst && k < 8; k++)
    {
        vfft_aligned_free(s->tf[k]);
        vfft_aligned_free(s->tb[k]);
    }
    free(s->natperm);
    if (s->own_natscr)
        vfft_aligned_free(s->natscr);
    _il2d_stage_free(s->natstage);
    memset(s, 0, sizeof *s);
}
/*! Builds a candidate chain as the build of the column pass does: the kernels, the tables of
 *  the stages, and the forms of the stages by their race, on one thread, as that race runs
 *  for a complex plan. For natural order, and a chain of two stages or more, also its map,
 *  the plane before the last stage (that of the descriptor, which has the same size, or one
 *  of its own) and the staging of the last stage, T slots. It returns 0 for a chain that
 *  cannot be built in this way. */
static int _il2d_chainst_build(int N1, int N2, const int *R, int nst, int nat_req, int T, const vfft_ilcol_t *prim,
                               _il2d_chainst_t *s)
{
    const int nat = _il2d_col_nat_chain(nat_req, 0, nst); //! a candidate chain is never a Bluestein
    memset(s, 0, sizeof *s);
    if (nst < 1 || nst > 8)
        return 0;
    s->nst = nst;
    memcpy(s->R, R, (size_t)nst * sizeof(int));
    if (!_il2d_resolve(s->R, nst, s->f, s->b))
        return 0;
    if (_il2d_build_tables(N1, nst, s->R, s->L, s->tf, s->tb))
    {
        memset(s, 0, sizeof *s);
        return 0;
    }
    (void)_il2d_race_forms(N1, (size_t)N2, s->R, nst, s->f, s->b, s->forms, sizeof s->forms, 0, 1, nat, 0);
    if (nat)
    {
        s->natperm = _il2d_nat_perm(s->R, nst, N1);
        s->natscr = prim->natscr;
        if (!s->natscr)
        {
            s->natscr = (vfft_real *)vfft_aligned_alloc(2 * (size_t)N1 * VFFT_IL2D_NAT_CAP(N2) * sizeof(vfft_real));
            s->own_natscr = 1;
        }
        s->natstage = _il2d_stage_alloc(T, s->R[nst - 1], (size_t)N2);
        if (!s->natperm || !s->natscr || !s->natstage)
        {
            _il2d_chainst_free(s);
            return 0;
        }
        s->nat = 1;
    }
    return 1;
}
//! A candidate of the final: a configuration, and the chain that it runs on.
typedef struct
{
    _il2d_axis_arm_t a;
    const _il2d_chainst_t *st;
} _il2d_chain_arm_t;
//! The candidate: puts its chain on the descriptor, and runs the execute of its configuration.
static void _il2d_arm_chain_t(void *v)
{
    _il2d_chain_arm_t *c = (_il2d_chain_arm_t *)v;
    _il2d_chainst_put(&c->a.h->il2d_col, c->st);
    _il2d_arm_axis(&c->a);
}
/*! Races the candidates a[0 .. n) under proto. A race holds at most VFFT_RACE_MAX_ARMS
 *  candidates: a larger set is cut into even, interleaved parts, and the winners of the
 *  parts race again. Returns the index of the winner, and its time in *bns. */
static int _il2d_heat_arms(const vfft_race_arm_t *a, int n, const vfft_race_proto_t *proto, double *bns)
{
    vfft_race_arm_t arms[VFFT_RACE_MAX_ARMS];
    double ns[VFFT_RACE_MAX_ARMS];
    int wins[VFFT_RACE_MAX_ARMS], nw = 0, c0, i, m, best;
    const int nch = (n + VFFT_RACE_MAX_ARMS - 1) / VFFT_RACE_MAX_ARMS;
    if (n <= 0)
        return -1;
    for (c0 = 0; c0 < nch; c0++)
    {
        for (m = 0, i = c0; i < n; i += nch)
            arms[m++] = a[i];
        vfft_race_run(proto, arms, m, ns);
        for (best = 0, i = 1; i < m; i++)
            if (ns[i] < ns[best])
                best = i;
        wins[nw++] = c0 + best * nch;
        *bns = ns[best];
    }
    if (nw == 1)
        return wins[0];
    for (i = 0; i < nw; i++)
        arms[i] = a[wins[i]];
    vfft_race_run(proto, arms, nw, ns);
    for (best = 0, i = 1; i < nw; i++)
        if (ns[i] < ns[best])
            best = i;
    *bns = ns[best];
    return wins[best];
}
/*!
 * @brief Runs the chain race on several threads: see the description above.
 *
 * @param h        the plan, with the configuration that the race of the whole execute chose
 * @param W        the wisdom bundle
 * @param cfg      the request
 * @param N1       the rows
 * @param N2       the columns
 * @param prim     the winning configuration of that race, for the chain of the plan
 * @param prim_ns  its time
 * @param fm       the forms of the stages of the plan; receives those of the chain that the
 *                 plan runs at the end
 * @param fmsz     the size of fm
 */
static void _il2d_chain_race_t(struct vfft_plan_s *h, struct vfft_wisdom_s *W, const vfft_cfg_t *cfg, int N1, int N2,
                               const _il2d_axis_arm_t *prim, double prim_ns, char *fm, size_t fmsz)
{
    //! Static, to keep the pool off the stack: a create runs on one thread.
    static int cand[VFFT_IL2D_POOL_MAX][8], lens[VFFT_IL2D_POOL_MAX];
    int cur[8], ncand = 0, dropped = 0, i, k, nk = 0, win = 0, built = 0;
    const int T = h->nthreads;
    const int nat_req = vfft_policy_rankn_axis_nat(2, 0, vfft_policy_ord_rankn(cfg));
    const size_t PN = (size_t)N1 * (size_t)N2;
    _il2d_chainst_t prim_st, *st = NULL;
    _il2d_chain_arm_t *ca = NULL;
    vfft_race_arm_t *arms = NULL;
    vfft_real *z = NULL, *zo = NULL, *zseed = NULL;
    _il2d_ip_reset_t zrs;
    double t0 = vfft_now_ns(), bns = 1e300;
    if (T < 2 || !prim || h->il2d_col.blu || h->il2d_col.tpc || h->il2d_col.rd0 || h->il2d_col.nst < 1)
        return;
    _il2d_enum_rec(N1, 0, cur, cand, lens, &ncand, &dropped);
    if (ncand < 2)
        return;
    st = (_il2d_chainst_t *)vfft_plain_calloc((size_t)ncand + 1, sizeof *st);
    ca = (_il2d_chain_arm_t *)vfft_plain_calloc((size_t)ncand + 1, sizeof *ca);
    arms = (vfft_race_arm_t *)vfft_plain_calloc((size_t)ncand + 1, sizeof *arms);
    if (!st || !ca || !arms)
        goto done;
    memset(&prim_st, 0, sizeof prim_st);
    _il2d_chainst_get(&h->il2d_col, &prim_st);
    snprintf(prim_st.forms, sizeof prim_st.forms, "%s", fm ? fm : "");
    ca[0].a = *prim;
    ca[0].st = &prim_st;
    nk = 1;
    for (i = 0; i < ncand; i++)
    {
        _il2d_axis_arm_t w;
        double wns = 1e300;
        if (lens[i] == prim_st.nst && !memcmp(cand[i], prim_st.R, (size_t)lens[i] * sizeof(int)))
            continue; //! the chain of the plan: prim is its choice
        if (!_il2d_chainst_build(N1, N2, cand[i], lens[i], nat_req, T, &h->il2d_col, &st[nk]))
            continue;
        built++;
        _il2d_chainst_put(&h->il2d_col, &st[nk]);
        //! The dense scratch of the strips does not depend on the chain.
        if (st[nk].nat)
            (void)_il2d_nat_sscr_build(&h->il2d_col, N1, (size_t)N2, T);
        memset(&w, 0, sizeof w);
        k = _il2d_axis_race(h, W, cfg, N1, N2, 1, &w, &wns);
        _il2d_chainst_put(&h->il2d_col, &prim_st);
        if (!k)
        {
            _il2d_chainst_free(&st[nk]);
            continue;
        }
        ca[nk].a = w;
        ca[nk].st = &st[nk];
        nk++;
    }
    /* The races of the other chains left their candidates on the plan. Its own choice goes back
     * on it, and stays where no final runs. */
    _il2d_axis_arm_set(prim);
    if (nk < 2)
        goto done;
    /* The final: the winner of every chain, and the choice for the chain of the plan, in one
     * race on the whole execute. */
    z = (vfft_real *)vfft_aligned_alloc(2 * PN * sizeof(vfft_real));
    zo = (h->placement == VFFT_OUTOFPLACE) ? (vfft_real *)vfft_aligned_alloc(2 * PN * sizeof(vfft_real)) : z;
    if (!z || !zo)
        goto done;
    for (i = 0; i < (int)(2 * PN); i++)
        z[i] = 1.0 + 1e-6 * (double)(i & 1023);
    memset(&zrs, 0, sizeof zrs);
    //! In place, the plane is laid again before every sample.
    if (zo == z && (zseed = (vfft_real *)vfft_aligned_alloc(2 * PN * sizeof(vfft_real))) != NULL)
    {
        memcpy(zseed, z, 2 * PN * sizeof(vfft_real));
        zrs.p = z;
        zrs.seed = zseed;
        zrs.n = 2 * PN;
    }
    {
        int reps = 1;
        for (k = 0; k < nk; k++)
        {
            int r2;
            ca[k].a.z = z;
            ca[k].a.zo = zo;
            arms[k].name = ca[k].a.name;
            arms[k].run = _il2d_arm_chain_t;
            arms[k].ctx = &ca[k];
            if (zseed)
                _il2d_ip_reset(&zrs);
            r2 = _il2d_race_reps_ns(_il2d_arm_chain_t, &ca[k], zseed ? (double)PN : 0.0, VFFT_IL2D_MT_SAMPLE_NS);
            if (r2 > reps)
                reps = r2; //! about 1 ms of the fastest candidate
        }
        {
            const vfft_race_proto_t proto = {5, reps, VFFT_RACE_MIN, 1, 2, zseed ? _il2d_ip_reset : NULL,
                                             zseed ? &zrs : NULL, 0, 1};
            win = _il2d_heat_arms(arms, nk, &proto, &bns);
        }
    }
    if (win < 0)
        win = 0;
    if (getenv("VFFT_IL2D_LOG"))
    {
        int q;
        fprintf(stderr, "[il2d] chain race at T=%d %dx%d: %d chain(s) in the pool, %d built, %d champion(s), %.1f s ->",
                T, N1, N2, ncand, built + 1, nk, (vfft_now_ns() - t0) / 1e9);
        for (q = 0; q < ca[win].st->nst; q++)
            fprintf(stderr, "%s%d", q ? "." : " ", ca[win].st->R[q]);
        fprintf(stderr, " %s %.0f ns (the one-thread chain's verdict %.0f in its axis race)%s\n", ca[win].a.name, bns,
                prim_ns, win ? "" : " -- kept");
    }
    //! The first chain stays: the final left the chain of its last candidate on the descriptor.
    if (win == 0)
        _il2d_chainst_put(&h->il2d_col, &prim_st);
    /* A new chain goes on the plan. The tables, the map and the staging of the first chain are
     * freed; its plane stays where the new chain shares it. The forms go back to the create,
     * which records forms= on the row again. They stay here after a failed allocation: the new
     * chain is not recorded then (_il2d_axis_bank), and the row keeps the forms of its own chain. */
    if (win > 0)
    {
        _il2d_chainst_t old = prim_st;
        if (fm && fmsz && !vfft_alloc_failed())
            snprintf(fm, fmsz, "%s", st[win].forms);
        _il2d_chainst_put(&h->il2d_col, &st[win]);
        if (st[win].natscr == old.natscr)
            old.natscr = NULL;               //! shared: the plan keeps it
        old.own_natscr = 1;                  //! the descriptor's own: freed here unless shared
        _il2d_chainst_free(&old);
        memset(&st[win], 0, sizeof st[win]); //! the plan owns it now
        ca[win].st = NULL;
    }
    /* The configuration of the winner goes on the plan (the final ran every candidate on it),
     * and its choice on the row. */
    {
        const _il2d_axis_arm_t *wa = &ca[win].a;
        const int kb = wa->ro == 3 ? wa->kb : 8;
        _il2d_axis_arm_set(wa);
        _il2d_axis_set_cfg(h, N2, wa->wl, wa->ro, wa->wc, kb, wa->pair, wa->csk);
        h->il2d_col.colmt = wa->mt;
        h->il2d_col.natarm = wa->mt ? wa->natarm : 0;
        h->il2d_col.msw = wa->mt ? wa->msw : 0;
        h->il2d_col.natst = wa->mt ? wa->natst : 1;
        if (win > 0)
            _il2d_axis_bank(h, W, cfg, N1, N2, 1, wa->wc, kb, bns);
    }
done:
    if (st)
        for (k = 1; k < nk; k++) //! the chains of the candidates; the winner's went to the plan
            if (st[k].nst)
                _il2d_chainst_free(&st[k]);
    free(st);
    free(ca);
    free(arms);
    if (zo && zo != z)
        vfft_aligned_free(zo);
    vfft_aligned_free(z);
    vfft_aligned_free(zseed);
}

/*! Puts the rows of the child plans on the row of the 2D plan (il/wisdom/wisdom2_child.h):
 *  those that raced in this create, and those that the row did not hold yet. The row is
 *  saved as any winner is. It is the last act of the create of a 2D plan. */
static void _il2d_children_put(struct vfft_wisdom_s *W, const vfft_cfg_t *cfg, struct vfft_plan_s *h,
                               int N1, int N2, int ord, int T)
{
    vw2_ilcol_key_t ck;
    vw2_key_t pk;
    int changed = 0;
    if (!W || W->vw2_off_2d)
        return;
    memset(&ck, 0, sizeof ck);
    ck.rank = 2;
    ck.n0 = N1;
    ck.n1 = N2;
    ck.ord = ord;
    ck.nthreads = T;
    ck.ip = _il2d_ip_row(cfg);
    vw2__ilcol_key(&ck, &pk);
    changed |= vfft_child_row_update(&W->vw2, &pk, "rp_", h->il2d_rowS);
    changed |= vfft_child_row_update(&W->vw2, &pk, "turn_", h->il2d_turnS);
    changed |= vfft_child_row_update(&W->vw2, &pk, "csk_", h->il2d_cskS);
    changed |= vfft_child_row_update(&W->vw2, &pk, "tpc_", h->il2d_col.tpcS);
    if (changed)
        _vw2_persist(W, cfg);
}

/*! The same for a 2D real plan: the row plan (rp_, or rp_c2r_ for C2R: the rows of the two
 *  directions differ) and the plans of the row pass (rx_, or rx_c2r_: each direction has its
 *  own) go on the row of the real plan. */
static void _il2d_real_children_put(struct vfft_wisdom_s *W, const vfft_cfg_t *cfg, struct vfft_plan_s *h,
                                    int N1, int N2, int ord, int T)
{
    vw2_ilcol_key_t ck;
    vw2_key_t pk;
    int changed = 0;
    if (!W || W->vw2_off_2d)
        return;
    memset(&ck, 0, sizeof ck);
    ck.rank = 2;
    ck.n0 = N1;
    ck.n1 = N2;
    ck.ord = ord;
    ck.real = 1;
    ck.nthreads = T;
    ck.ip = h->il2d_ip;
    vw2__ilcol_key(&ck, &pk);
    changed |= vfft_child_row_update(&W->vw2, &pk, h->transform == VFFT_C2R ? "rp_c2r_" : "rp_", h->il2d_rowS);
    changed |= vfft_child_row_update(&W->vw2, &pk, h->transform == VFFT_C2R ? "rx_c2r_" : "rx_", h->il2d_rxS);
    changed |= vfft_child_row_update(&W->vw2, &pk, "tpc_", h->il2d_col.tpcS);
    //! The real transform along N1 (il/rank2/il2d_real_axis.h): its column pass and its rows.
    if (h->il2d_rax_on)
    {
        /* The turned prime pass of its column pass: the 1D plan goes on the row of that column
         * pass, in the store of the form, before that store goes on the row as rax_. The form
         * builds its column pass under the key of rank 2, M x N2, scrambled, one thread. */
        if (h->il2d_rax_col.tpcS && h->il2d_raxS)
        {
            vw2_ilcol_key_t rk;
            vw2_key_t rkk;
            memset(&rk, 0, sizeof rk);
            rk.rank = 2;
            rk.n0 = h->il2d_rax_M;
            rk.n1 = N2;
            rk.ord = VW2_ORD_SCR;
            rk.nthreads = 1;
            vw2__ilcol_key(&rk, &rkk);
            (void)vfft_child_row_update(&h->il2d_raxS->vw2, &rkk, "tpc_", h->il2d_rax_col.tpcS);
        }
        changed |= vfft_child_row_update(&W->vw2, &pk, "rax_", h->il2d_raxS);
        changed |= vfft_child_row_update(&W->vw2, &pk, "raxr_", h->il2d_rax_rowS);
    }
    if (changed)
        _vw2_persist(W, cfg);
}

/* The clones of the row plans, for the threaded 2D complex plan. Worker t > 0 needs a row
 * plan of its own: a plan runs through scratch of its own, and two bands that use that state
 * at once give wrong values, not a slower run. The clones are built for the forms that the
 * plan runs. Each is checked to be equivalent to the first plan (_tc_clone_equiv, the check
 * of the clones of a 1D batch, which holds for any 1D complex plan), and has to be a plan
 * without a batch of its own, so that it never asks the pool for workers. Any failure frees
 * the whole set: the threaded form then does not run, and the counter of threaded passes
 * shows it. A set is never half built. */
static int _tc_clone_equiv(const struct vfft_plan_s *a,
                           const struct vfft_plan_s *b);
/*!
 * @brief Builds the clones of a 1D child plan, for the workers 1 .. T-1.
 *
 * @param prim       the plan to clone
 * @param S          its private store: a clone is created from the rows of that store, and
 *                   never from a 1D row
 * @param cfg        the request of the 2D plan
 * @param N          the length
 * @param placement  the placement of the plan
 * @param T          the thread count; at most 64 are used
 * @param out        receives the clones; a set that exists already is left alone
 * @param out_n      receives their number, T - 1
 * @param what       the name of the plan, for the warning
 * @return 1 when the set was built; 0 otherwise, with nothing kept
 */
static int _il2d_clone_set(const struct vfft_plan_s *prim, struct vfft_wisdom_s *S, const vfft_cfg_t *cfg,
                           int N, int placement, int T,
                           struct vfft_plan_s ***out, int *out_n, const char *what)
{
    const int n = (T > 64 ? 64 : T) - 1;
    vfft_cfg_t rc;
    struct vfft_plan_s **arr;
    int t;
    if (n <= 0 || *out || !prim || !S)
        return 0;
    memset(&rc, 0, sizeof rc);
    rc.transform = VFFT_C2C;
    rc.placement = placement;
    rc.rigor = cfg->rigor;
    rc.dims = 1;
    rc.n[0] = N;
    rc.howmany = 1;
    rc.order = VFI_ORDER_NATURAL;
    rc.layout = VFI_LAYOUT_IL;
    rc.nthreads = 1;
    rc.wisdom = (vfft_wisdom *)S; //! the private store of the child plan
    rc.wisdom_write = 0;
    arr = (struct vfft_plan_s **)vfft_plain_calloc((size_t)n, sizeof *arr);
    if (!arr)
        return 0;
    for (t = 0; t < n; t++)
    {
        struct vfft_plan_s *c = (struct vfft_plan_s *)_vfft_create_cfg(&rc);
        arr[t] = c;
        if (!c || !_tc_clone_equiv(prim, c) || c->tcb || c->tcbw)
        {
            int u;
            _vfft_warn("il2d c2c MT: %s clone %d %s at N=%d — MT "
                       "declines for this plan",
                       what, t, c ? "route-mismatched" : "failed to create", N);
            for (u = 0; u <= t; u++)
                if (arr[u])
                    vfft_destroy(arr[u]);
            free(arr);
            return 0;
        }
    }
    *out = arr;
    *out_n = n;
    return 1;
}
/*! Builds the clones that the form of the plan needs: those of the 1D plan of N1 for the
 *  turned form; those of the out-of-place row plan for the skewed form with a call for each
 *  row (its row kernel and its two passes keep no state); else those of the row plan. */
static void _il2d_c2c_build_clones(struct vfft_plan_s *h,
                                   const vfft_cfg_t *cfg, int T)
{
    if (h->il2d_turn)
    {
        _il2d_clone_set(h->il2d_turn_plan, h->il2d_turnS, cfg, h->N, VFFT_INPLACE, T,
                        &h->il2d_turnw, &h->il2d_turnw_n, "turn");
        return;
    }
    if (h->il2d_csk)
    {
        if (!h->il2d_rowb && !h->il2d_rowb2)
            _il2d_clone_set(h->il2d_csk_row, h->il2d_cskS, cfg, h->N2, VFFT_OUTOFPLACE, T,
                            &h->il2d_cskw, &h->il2d_cskw_n, "csk row");
        return;
    }
    _il2d_clone_set(h->il2d_row, h->il2d_rowS, cfg, h->N2, VFFT_INPLACE, T,
                    &h->il2d_roww, &h->il2d_roww_n, "row");
}
/*! Builds the clones of every form, before the race of the whole execute on several threads.
 *  A candidate whose clones are missing would run serial: that is what an execute would do,
 *  but it is not the comparison that the race is for. After the race, the sets that the
 *  chosen form does not use are freed (_il2d_c2c_drop_unneeded_clones). */
static void _il2d_c2c_build_clone_sets_all(struct vfft_plan_s *h, const vfft_cfg_t *cfg, int T)
{
    _il2d_clone_set(h->il2d_row, h->il2d_rowS, cfg, h->N2, VFFT_INPLACE, T, &h->il2d_roww, &h->il2d_roww_n, "row");
    if (h->il2d_csk_row)
        _il2d_clone_set(h->il2d_csk_row, h->il2d_cskS, cfg, h->N2, VFFT_OUTOFPLACE, T, &h->il2d_cskw, &h->il2d_cskw_n, "csk row");
    if (h->il2d_turn_plan)
        _il2d_clone_set(h->il2d_turn_plan, h->il2d_turnS, cfg, h->N, VFFT_INPLACE, T, &h->il2d_turnw, &h->il2d_turnw_n, "turn");
}
//! Frees a set of clones.
static void _il2d_clone_set_drop(struct vfft_plan_s ***arr, int *n)
{
    int t;
    if (!*arr)
        return;
    for (t = 0; t < *n; t++)
        if ((*arr)[t])
            vfft_destroy((*arr)[t]);
    free(*arr);
    *arr = NULL;
    *n = 0;
}
//! Frees the sets of clones that the form of the plan does not use.
static void _il2d_c2c_drop_unneeded_clones(struct vfft_plan_s *h)
{
    if (h->il2d_turn)
    {
        _il2d_clone_set_drop(&h->il2d_roww, &h->il2d_roww_n);
        _il2d_clone_set_drop(&h->il2d_cskw, &h->il2d_cskw_n);
        return;
    }
    if (h->il2d_csk)
    {
        _il2d_clone_set_drop(&h->il2d_roww, &h->il2d_roww_n);
        _il2d_clone_set_drop(&h->il2d_turnw, &h->il2d_turnw_n);
        if (h->il2d_rowb || h->il2d_rowb2)
            _il2d_clone_set_drop(&h->il2d_cskw, &h->il2d_cskw_n);
        return;
    }
    _il2d_clone_set_drop(&h->il2d_cskw, &h->il2d_cskw_n);
    _il2d_clone_set_drop(&h->il2d_turnw, &h->il2d_turnw_n);
}

/* The last stage on one thread. The last stage of a natural chain writes the rows of a block
 * into its staging, and the rows run there (staged); or it stores them at their natural
 * stride, and the rows run in the plane. The threaded forms race the two (nls=). On one
 * thread the staged form is not always the faster: on short columns with long rows the
 * stage at its natural stride gains several per cent. The staging was fitted on
 * power-of-two planes, where the stores at the natural stride meet in the same cache sets.
 * So the plan on one thread, once its walk is settled, times both on its whole forward
 * transform: the minimum of 7 alternated samples of about 1 ms, with an untimed execute
 * before each. The winner stays, and is recorded as nls= on the row of the plan, which the
 * create reads on one thread. */

//! One candidate of that race: the plan, with its last stage staged or not.
typedef struct
{
    struct vfft_plan_s *h;
    vfft_real *z, *zo;
    int natst;
} _il2d_leaf_arm_t;
//! The candidate: sets the form of the last stage, and runs one forward execute.
static void _il2d_arm_leaf(void *v)
{
    _il2d_leaf_arm_t *c = (_il2d_leaf_arm_t *)v;
    c->h->il2d_col.natst = c->natst;
    _vfft_exec6((vfft_plan)c->h, VFFT_FORWARD, c->z, NULL, c->zo, NULL);
}
//! Races the two forms of the last stage on one thread, and records the winner as nls=.
static void _il2d_leaf_race_1t(struct vfft_plan_s *h, struct vfft_wisdom_s *W, const vfft_cfg_t *cfg, int N1, int N2)
{
    const size_t PN = (size_t)N1 * (size_t)N2;
    const int ord = vfft_policy_ord_rankn(cfg);
    _il2d_leaf_arm_t la[2];
    vfft_race_arm_t arms[2];
    double ns[2] = {0, 0};
    vfft_real *z, *zo, *zseed = NULL;
    _il2d_ip_reset_t zrs;
    size_t q;
    int k, reps = 1, win = 0;
    if (h->transform != VFFT_C2C || h->nthreads > 1 || !W || W->vw2_off_2d || !h->il2d_col.nat || !h->il2d_col.natstage ||
        h->il2d_turn || h->il2d_csk || h->il2d_col.nst < 2)
        return;
    z = (vfft_real *)vfft_aligned_alloc(2 * PN * sizeof(vfft_real));
    zo = (h->placement == VFFT_OUTOFPLACE) ? (vfft_real *)vfft_aligned_alloc(2 * PN * sizeof(vfft_real)) : z;
    if (!z || !zo)
    {
        if (zo != z)
            vfft_aligned_free(zo);
        vfft_aligned_free(z);
        return;
    }
    for (q = 0; q < 2 * PN; q++)
        z[q] = 1.0 + 1e-6 * (double)(q & 1023);
    memset(&zrs, 0, sizeof zrs);
    //! In place, the plane is laid again before every sample.
    if (zo == z && (zseed = (vfft_real *)vfft_aligned_alloc(2 * PN * sizeof(vfft_real))) != NULL)
    {
        memcpy(zseed, z, 2 * PN * sizeof(vfft_real));
        zrs.p = z;
        zrs.seed = zseed;
        zrs.n = 2 * PN;
    }
    if (zo != z || zseed)
    {
        for (k = 0; k < 2; k++)
        {
            int r2;
            la[k].h = h;
            la[k].z = z;
            la[k].zo = zo;
            la[k].natst = 1 - k; //! candidate 0 staged, candidate 1 at its natural stride
            arms[k].name = k ? "strided" : "staged";
            arms[k].run = _il2d_arm_leaf;
            arms[k].ctx = &la[k];
            if (zseed)
                _il2d_ip_reset(&zrs);
            r2 = _il2d_race_reps_ns(_il2d_arm_leaf, &la[k], zseed ? (double)PN : 0.0, VFFT_IL2D_MT_SAMPLE_NS);
            if (r2 > reps)
                reps = r2;
        }
        {
            const vfft_race_proto_t proto = {7, reps, VFFT_RACE_MIN, 1, 2, zseed ? _il2d_ip_reset : NULL,
                                             zseed ? &zrs : NULL, 1, 1};
            vfft_race_run(&proto, arms, 2, ns);
        }
        win = ns[1] < ns[0];
        if (getenv("VFFT_IL2D_LOG"))
            fprintf(stderr, "[il2d] leaf at one thread %dx%d: staged %.0f ns, strided %.0f ns -> %s\n", N1, N2, ns[0], ns[1],
                    win ? "strided" : "staged");
    }
    h->il2d_col.natst = win ? 0 : 1;
    if (vw2_2d_il_tok_seti(&W->vw2, N1, N2, ord, 1, "nls", h->il2d_col.natst, _il2d_ip_row(cfg)) == 0)
        _vw2_persist(W, cfg);
    if (zo != z)
        vfft_aligned_free(zo);
    vfft_aligned_free(z);
    vfft_aligned_free(zseed);
}

/* The rows-first walk on one thread. The walk of _il2d_rfw_exec (the rows from the source to
 * the destination, then the column chain in place on the destination, in strips) is a
 * candidate on a composite or odd column, where a strip fits the L1 twice
 * (vfft_policy_il2d_rowsfirst_widths in il/planning/policy_il.h gives the widths). The plan
 * on one thread, once its widths, its rows and its last stage are settled, times the walk
 * that it has against the rows-first walk at each of those widths, on its whole forward
 * transform: the minimum of 7 alternated samples of about 1 ms, with an untimed execute
 * before each. The winner stays, and is recorded as rfw= on the row of the plan: the strip
 * width, or 0 for the walk that the plan had. _il2d_rfw_set reads it back. Out of place,
 * with a call for each row, the rows run through the out-of-place 1D plan of N2
 * (il2d_csk_row, the csk_ tokens on the row). The create builds that plan for this
 * candidate where the skewed form has none. When the walk loses, that plan is freed, and
 * the strip scratch with it. */

//! One candidate of that race: the plan with a strip width, or 0 for the walk that it has.
typedef struct
{
    struct vfft_plan_s *h;
    vfft_real *z, *zo;
    int rfw;
} _il2d_rfw_arm_t;
//! The candidate: sets the width on the plan, and runs one forward execute.
static void _il2d_arm_rfw(void *v)
{
    _il2d_rfw_arm_t *c = (_il2d_rfw_arm_t *)v;
    c->h->il2d_rfw = c->rfw;
    _vfft_exec6((vfft_plan)c->h, VFFT_FORWARD, c->z, NULL, c->zo, NULL);
}
/*! Sets a recorded strip width on the plan: the rows-first walk is on when the plan can run it
 *  and its scratch is built, and off otherwise. */
static void _il2d_rfw_set(struct vfft_plan_s *h, int w)
{
    h->il2d_rfw = 0;
    if (w > 0 && w < h->N2 && _il2d_rfw_ok(h) && _il2d_rfw_scr_build(&h->il2d_col, h->N, w))
        h->il2d_rfw = w;
}
//! Races the rows-first walk on one thread against the walk of the plan; records rfw=.
static void _il2d_rfw_race_1t(struct vfft_plan_s *h, struct vfft_wisdom_s *W, const vfft_cfg_t *cfg, int N1, int N2)
{
    const size_t PN = (size_t)N1 * (size_t)N2;
    const int ord = vfft_policy_ord_rankn(cfg);
    _il2d_rfw_arm_t ra[4];
    vfft_race_arm_t arms[4];
    char nm[4][16];
    double ns[4] = {0, 0, 0, 0};
    vfft_real *z = NULL, *zo = NULL, *zseed = NULL;
    _il2d_ip_reset_t zrs;
    size_t q;
    int wd[3], nw, k, reps = 1, win = 0;
    h->il2d_rfw = 0;
    if (!W || W->vw2_off_2d)
        return;
    nw = _il2d_rfw_ok(h) ? vfft_policy_il2d_rowsfirst_widths(N1, N2, h->nthreads, wd, 3) : 0;
    if (nw > 0 && !_il2d_rfw_scr_build(&h->il2d_col, N1, wd[0])) //! wd[0] is the widest
        nw = 0;
    if (nw > 0)
    {
        z = (vfft_real *)vfft_aligned_alloc(2 * PN * sizeof(vfft_real));
        zo = (h->placement == VFFT_OUTOFPLACE) ? (vfft_real *)vfft_aligned_alloc(2 * PN * sizeof(vfft_real)) : z;
    }
    memset(&zrs, 0, sizeof zrs);
    if (nw > 0 && z && zo)
    {
        for (q = 0; q < 2 * PN; q++)
            z[q] = 1.0 + 1e-6 * (double)(q & 1023);
        //! In place, the plane is laid again before every sample.
        if (zo == z && (zseed = (vfft_real *)vfft_aligned_alloc(2 * PN * sizeof(vfft_real))) != NULL)
        {
            memcpy(zseed, z, 2 * PN * sizeof(vfft_real));
            zrs.p = z;
            zrs.seed = zseed;
            zrs.n = 2 * PN;
        }
    }
    if (nw > 0 && z && zo && (zo != z || zseed))
    {
        for (k = 0; k <= nw; k++)
        {
            int r2;
            ra[k].h = h;
            ra[k].z = z;
            ra[k].zo = zo;
            ra[k].rfw = k ? wd[k - 1] : 0; //! candidate 0: the walk that the plan has
            if (k)
                snprintf(nm[k], sizeof nm[k], "w%d", wd[k - 1]);
            else
                snprintf(nm[k], sizeof nm[k], "served");
            arms[k].name = nm[k];
            arms[k].run = _il2d_arm_rfw;
            arms[k].ctx = &ra[k];
            if (zseed)
                _il2d_ip_reset(&zrs);
            r2 = _il2d_race_reps_ns(_il2d_arm_rfw, &ra[k], zseed ? (double)PN : 0.0, VFFT_IL2D_MT_SAMPLE_NS);
            if (r2 > reps)
                reps = r2;
        }
        {
            const vfft_race_proto_t proto = {7, reps, VFFT_RACE_MIN, 1, 2, zseed ? _il2d_ip_reset : NULL,
                                             zseed ? &zrs : NULL, 1, 1};
            vfft_race_run(&proto, arms, nw + 1, ns);
        }
        for (k = 1; k <= nw; k++)
            if (ns[k] < ns[win])
                win = k;
        if (getenv("VFFT_IL2D_LOG"))
        {
            fprintf(stderr, "[il2d] rows first at one thread %dx%d:", N1, N2);
            for (k = 0; k <= nw; k++)
                fprintf(stderr, " %s=%.0f%s", nm[k], ns[k], k == win ? "*" : "");
            fprintf(stderr, "\n");
        }
    }
    h->il2d_rfw = win ? wd[win - 1] : 0;
    /* The walk of the plan stays: the strip scratch is freed, and so is the out-of-place row
     * plan that was built for this candidate alone. */
    if (!h->il2d_rfw)
    {
        _il2d_nat_sscr_free(&h->il2d_col);
        if (h->il2d_csk_row && !h->il2d_csk_scr && !VFFT_POLICY_IL2D_SROW) //! else _il2d_srow_settle frees it
        {
            vfft_destroy(h->il2d_csk_row);
            h->il2d_csk_row = NULL;
            vfft_child_store_free(h->il2d_cskS);
            h->il2d_cskS = NULL;
        }
    }
    if (nw > 0 && vw2_2d_il_tok_seti(&W->vw2, N1, N2, ord, 1, "rfw", h->il2d_rfw, _il2d_ip_row(cfg)) == 0)
        _vw2_persist(W, cfg);
    if (zo != z)
        vfft_aligned_free(zo);
    vfft_aligned_free(z);
    vfft_aligned_free(zseed);
}

/* The final of a child plan, in the plane (il/wisdom/wisdom2_child.h). The 1D plan that the
 * form of the plan runs (the row plan; the row plan of the skewed form, with a call for each
 * row; the turn plan) was created from the first candidate of the shortlist: the winner of
 * the 1D race at its length. The other candidates of that shortlist now take its place in
 * turn, each on a store of its own and with clones of its own for the workers, and all are
 * timed on the whole forward transform of the plan as it stands, with its chain, its walk
 * and its threaded form, at its thread count: the minimum of 7 alternated samples of about
 * 1 ms, with an untimed execute before each. The fastest stays on the plan, and the row of
 * the plan gets its rows under the prefix of the child (_il2d_children_put). There is no
 * final for a plan that reads its own row, nor where the row kernel or the two passes run
 * the rows (no 1D plan runs for a row), nor where the shortlist has one candidate. */

//! One candidate of that final: a child plan, its clones and its store.
typedef struct
{
    struct vfft_plan_s *h;
    vfft_real *z, *zo;
    struct vfft_plan_s **slot;   //!< the field of the plan that holds the child
    struct vfft_plan_s ***wslot; //!< and the field that holds its clones
    struct vfft_plan_s *p;       //!< the child of this candidate
    struct vfft_plan_s **w;      //!< its clones, wn of them
    int wn;
    struct vfft_wisdom_s *S;     //!< its private store
    char name[48];
} _il2d_child_arm_t;
//! The candidate: puts its child and its clones on the plan, and runs one forward execute.
static void _il2d_arm_child(void *v)
{
    _il2d_child_arm_t *c = (_il2d_child_arm_t *)v;
    *c->slot = c->p;
    *c->wslot = c->w;
    _vfft_exec6((vfft_plan)c->h, VFFT_FORWARD, c->z, NULL, c->zo, NULL);
}
/*!
 * @brief Runs the final of the child plan of a 2D complex plan: see the description above.
 *
 * @param h         the plan
 * @param W         the wisdom bundle
 * @param cfg       the request
 * @param N1        the rows
 * @param N2        the columns
 * @param due_row   1: the row plan is new to this plan (_il2d_child_create)
 * @param due_turn  1: the turn plan is new to it
 * @param due_csk   1: the out-of-place row plan is new to it
 */
static void _il2d_child_final(struct vfft_plan_s *h, struct vfft_wisdom_s *W, const vfft_cfg_t *cfg, int N1, int N2,
                              int due_row, int due_turn, int due_csk)
{
    const int T = h->nthreads > 1 ? h->nthreads : 1;
    const size_t PN = (size_t)N1 * (size_t)N2;
    struct vfft_plan_s **slot, ***wslot;
    struct vfft_wisdom_s **Sslot;
    _il2d_child_arm_t ca[VFFT_SHORTLIST_MAX];
    vfft_race_arm_t arms[VFFT_SHORTLIST_MAX];
    double ns[VFFT_SHORTLIST_MAX], t0;
    vfft_real *z = NULL, *zo = NULL, *zseed = NULL;
    _il2d_ip_reset_t zrs;
    const char *what;
    int *wn, N, ip, due, nc, na = 0, k, win = 0, need_w;
    const vfft_cfg_t *scfg = NULL;
    struct vfft_wisdom_s *SW = _il2d_shortlist_store(W, cfg, &scfg);
    if (h->transform != VFFT_C2C || !SW)
        return;
    if (h->il2d_srow)
    {
        //! Rows first, each to its scrambled place: the out-of-place row plan, where no row kernel runs them.
        if (h->il2d_rowb_f)
            return;
        slot = &h->il2d_csk_row;
        wslot = &h->il2d_cskw;
        wn = &h->il2d_cskw_n;
        Sslot = &h->il2d_cskS;
        N = N2;
        ip = 0;
        due = due_csk;
        what = "scrambled rows-first row";
    }
    else if (h->il2d_turn)
    {
        slot = &h->il2d_turn_plan;
        wslot = &h->il2d_turnw;
        wn = &h->il2d_turnw_n;
        Sslot = &h->il2d_turnS;
        N = N1;
        ip = 1;
        due = due_turn;
        what = "turn";
    }
    else if (h->il2d_rowb || h->il2d_rowb2)
        return;
    else if (h->il2d_csk || (h->il2d_rfw > 0 && h->placement == VFFT_OUTOFPLACE))
    {
        //! The out-of-place row plan: the rows of the skewed form, and of the rows-first walk.
        slot = &h->il2d_csk_row;
        wslot = &h->il2d_cskw;
        wn = &h->il2d_cskw_n;
        Sslot = &h->il2d_cskS;
        N = N2;
        ip = 0;
        due = due_csk;
        what = h->il2d_csk ? "csk row" : "rows-first row";
    }
    else
    {
        slot = &h->il2d_row;
        wslot = &h->il2d_roww;
        wn = &h->il2d_roww_n;
        Sslot = &h->il2d_rowS;
        N = N2;
        ip = 1;
        due = due_row;
        what = "row";
    }
    if (!due || !*slot || !*Sslot)
        return;
    nc = vfft_shortlist_count(&SW->vw2, VW2_T_C2C, N, ip, 1);
    if (nc < 2)
        return;
    t0 = vfft_now_ns();          //! the create measures from here on
    need_w = (T > 1 && *wn > 0); //! 1: every candidate brings clones of its own
    memset(ca, 0, sizeof ca);
    ca[0].p = *slot;
    ca[0].w = *wslot;
    ca[0].wn = *wn;
    ca[0].S = *Sslot;
    snprintf(ca[0].name, sizeof ca[0].name, "1:%s", _vfft_plan_route((vfft_plan)*slot));
    na = 1;
    /* Candidate k is created from its rows on the shortlist. A create that has to race is not
     * that candidate, and is left out. */
    for (k = 2; k <= nc && na < VFFT_SHORTLIST_MAX; k++)
    {
        _il2d_child_arm_t *a = &ca[na];
        vfft_cfg_t cc;
        a->S = vfft_shortlist_get(&SW->vw2, VW2_T_C2C, N, ip, 1, k);
        if (!a->S)
            continue;
        memset(&cc, 0, sizeof cc);
        cc.transform = VFFT_C2C;
        cc.placement = ip ? VFFT_INPLACE : VFFT_OUTOFPLACE;
        cc.rigor = cfg->rigor;
        cc.dims = 1;
        cc.n[0] = N;
        cc.howmany = 1;
        cc.order = VFI_ORDER_NATURAL;
        cc.layout = VFI_LAYOUT_IL;
        cc.nthreads = 1;
        cc.wisdom = (vfft_wisdom *)a->S;
        cc.wisdom_write = 0;
        a->p = (struct vfft_plan_s *)_vfft_create_cfg(&cc);
        if (a->p && !vfft_child_store_raced(a->S) && need_w &&
            !_il2d_clone_set(a->p, a->S, cfg, N, cc.placement, T, &a->w, &a->wn, what))
        {
            vfft_destroy(a->p);
            a->p = NULL;
        }
        if (!a->p || vfft_child_store_raced(a->S))
        {
            if (a->p)
                vfft_destroy(a->p);
            _il2d_clone_set_drop(&a->w, &a->wn);
            vfft_child_store_free(a->S);
            memset(a, 0, sizeof *a);
            continue;
        }
        snprintf(a->name, sizeof a->name, "%d:%s", k, _vfft_plan_route((vfft_plan)a->p));
        na++;
    }
    if (na >= 2)
    {
        z = (vfft_real *)vfft_aligned_alloc(2 * PN * sizeof(vfft_real));
        zo = (h->placement == VFFT_OUTOFPLACE) ? (vfft_real *)vfft_aligned_alloc(2 * PN * sizeof(vfft_real)) : z;
    }
    if (na >= 2 && z && zo)
    {
        size_t q;
        int reps = 1;
        for (q = 0; q < 2 * PN; q++)
            z[q] = 1.0 + 1e-6 * (double)(q & 1023);
        memset(&zrs, 0, sizeof zrs);
        //! In place, the plane is laid again before every sample.
        if (zo == z && (zseed = (vfft_real *)vfft_aligned_alloc(2 * PN * sizeof(vfft_real))) != NULL)
        {
            memcpy(zseed, z, 2 * PN * sizeof(vfft_real));
            zrs.p = z;
            zrs.seed = zseed;
            zrs.n = 2 * PN;
        }
        for (k = 0; k < na; k++)
        {
            int r2;
            ca[k].h = h;
            ca[k].z = z;
            ca[k].zo = zo;
            ca[k].slot = slot;
            ca[k].wslot = wslot;
            arms[k].name = ca[k].name;
            arms[k].run = _il2d_arm_child;
            arms[k].ctx = &ca[k];
            if (zseed)
                _il2d_ip_reset(&zrs);
            r2 = _il2d_race_reps_ns(_il2d_arm_child, &ca[k], zseed ? (double)PN : 0.0, VFFT_IL2D_MT_SAMPLE_NS);
            if (r2 > reps)
                reps = r2; //! about 1 ms of the fastest candidate
        }
        if (zo != z || zseed)
        {
            const vfft_race_proto_t proto = {7, reps, VFFT_RACE_MIN, 1, 2, zseed ? _il2d_ip_reset : NULL,
                                             zseed ? &zrs : NULL, T > 1 ? 0 : 1, 1};
            vfft_race_run(&proto, arms, na, ns);
            for (k = 1; k < na; k++)
                if (ns[k] < ns[win])
                    win = k;
            if (getenv("VFFT_IL2D_LOG"))
            {
                fprintf(stderr, "[il2d] %s final %dx%d T=%d: %d candidate(s) of the shortlist at N=%d, %.2f s:", what, N1, N2, T,
                        na, N, (vfft_now_ns() - t0) / 1e9);
                for (k = 0; k < na; k++)
                    fprintf(stderr, " %s=%.0f%s", ca[k].name, ns[k], k == win ? "*" : "");
                fprintf(stderr, "\n");
            }
        }
    }
    //! The winner goes on the plan, with its store as the store of the child; the rest are freed.
    for (k = 0; k < na; k++)
    {
        if (k == win)
            continue;
        vfft_destroy(ca[k].p);
        _il2d_clone_set_drop(&ca[k].w, &ca[k].wn);
        vfft_child_store_free(ca[k].S);
    }
    *slot = ca[win].p;
    *wslot = ca[win].w;
    *wn = ca[win].wn;
    *Sslot = ca[win].S;
    for (k = 0; k < ca[win].S->vw2.nrec; k++)
        ca[win].S->vw2.rec[k].own = 1; //! now rows of this plan: they go on its row
    if (zo && zo != z)
        vfft_aligned_free(zo);
    vfft_aligned_free(z);
    vfft_aligned_free(zseed);
}

static int _il2d_c2c_mt(struct vfft_plan_s *h, const vfft_real *sre,
                        vfft_real *dre, vfft_dir_t dir, int T);
/*!
 * @brief Races the 2D complex plan between its serial walk and its threaded forms, sets the
 *        winner on the plan and records it.
 *
 * The candidates run the whole walk through the code that the execute runs: the minimum of
 * 3, on a scratch plane, in the placement of the plan. The choice is recorded as cmt= and
 * cmtt= (the thread count of the race) on the row of the chain, with the threaded form
 * beside it (mtarm=, msw=, nls=) and the time as mtns=. A "no" is recorded just as a "yes"
 * is. Where no threaded form can run at all, for want of clones or of enough bands or
 * columns, that is the choice: cmt=0. After a failed allocation nothing is recorded
 * (vfft_alloc_failed): the memory for the clones or the scratch of a form may be what was missing.
 *
 * @param h    the plan
 * @param W    the wisdom bundle
 * @param cfg  the request
 * @param N1   the rows
 * @param N2   the columns
 */
static void _il2d_c2c_mt_race(struct vfft_plan_s *h,
                              struct vfft_wisdom_s *W,
                              const vfft_cfg_t *cfg, int N1, int N2)
{
    const size_t PN = (size_t)N1 * N2;
    //! Aligned planes, in the placement of the plan, as in the race of the whole execute.
    vfft_real *z = (vfft_real *)vfft_aligned_alloc(2 * PN * sizeof(vfft_real));
    vfft_real *zo = (h->placement == VFFT_OUTOFPLACE) ? (vfft_real *)vfft_aligned_alloc(2 * PN * sizeof(vfft_real)) : z;
    vfft_real *zseed = NULL;
    double st = 1e300, mt = 1e300;
    int p;
    size_t i;
    if (!z || !zo)
    {
        vfft_aligned_free(z);
        if (zo != z)
            vfft_aligned_free(zo);
        return;
    }
    for (i = 0; i < 2 * PN; i++)
        z[i] = 1.0 + 1e-6 * (double)(i & 511);
    //! In place, the candidates transform their own output: a saved copy of the plane.
    zseed = (zo == z) ? (vfft_real *)vfft_aligned_alloc(2 * PN * sizeof(vfft_real)) : NULL;
    if (zseed)
        memcpy(zseed, z, 2 * PN * sizeof(vfft_real));
    if (!_il2d_c2c_mt(h, z, zo, VFFT_FORWARD, h->nthreads))
    {
        h->il2d_col.colmt = 0; //! no threaded form can run: that is the choice
        vfft_aligned_free(z);
        if (zo != z)
            vfft_aligned_free(zo);
        vfft_aligned_free(zseed);
        if (vfft_alloc_failed())
            return;
        vw2_2d_il_chain_bank(&W->vw2, N1, N2, h->il2d_col.R, h->il2d_col.nst,
                             h->il2d_col.wl, h->il2d_col.tfuse, _il2d_ro_of(h),
                             0, h->nthreads,
                             (N1 & (N1 - 1)) ? h->il2d_col.blu : -1, 0.0, vfft_policy_ord_rankn(cfg), h->nthreads, _il2d_ip_row(cfg));
        _vw2_persist(W, cfg);
        return;
    }
    {
        _il2d_race_ctx_t rc0 = {h, NULL, z, 0, 1, 0, 0, 0, NULL, NULL, NULL, NULL};
        _il2d_race_ctx_t rc[VFFT_RACE_MAX_ARMS];
        vfft_race_arm_t arms[VFFT_RACE_MAX_ARMS];
        char names[VFFT_RACE_MAX_ARMS][20];
        double ns[VFFT_RACE_MAX_ARMS];
        /* By rule (il/planning/policy_il.h): no serial candidate on a composite or odd column
         * larger than the L1, since a threaded form ran above; and no candidate by stages and
         * blocks on a natural plane where the rule of the blocks leaves it out. */
        const int serial_ok = vfft_policy_il2d_serial_races(N1, N2, h->nthreads);
        const int blocks_ok = !h->il2d_col.nat || vfft_policy_il2d_blocks_race(N1, N2, h->nthreads);
        const int a0 = serial_ok ? 1 : 0; //! the first threaded candidate
        int lad[6], nl, a, na = 0, best = a0, k, nv;
        /* The minimum of 3 samples, the candidates in the same order every round, two untimed
         * passes of each first: a cold threaded candidate reads far slower than it runs. The
         * candidates are threaded: no pause (VFFT_RACE_PACE_MS). */
        vfft_race_proto_t proto = {3, 1, VFFT_RACE_MIN, 0, 2, NULL, NULL, 0};
        _il2d_ip_reset_t mrs = {z, zseed, 2 * PN};
        if (zseed)
        {
            proto.reset = _il2d_ip_reset;
            proto.reset_ctx = &mrs;
        }
        (void)p;
        for (a = 0; a < VFFT_RACE_MAX_ARMS; a++)
        {
            rc[a] = rc0;
            rc[a].sw = 0;
            rc[a].lst = 1;
            rc[a].zo = zo;
            ns[a] = 1e300;
        }
        if (serial_ok)
        {
            arms[na].name = "serial";
            arms[na].run = _il2d_arm_exec_st;
            arms[na].ctx = &rc[na];
            na++;
        }
        //! The turned form and the skewed form have one threaded walk each.
        if (h->il2d_turn || h->il2d_csk)
        {
            arms[na].name = "threaded";
            arms[na].run = _il2d_arm_exec_mt;
            arms[na].ctx = &rc[na];
            na++;
            nl = 0;
        }
        else
            nl = _il2d_sw_ladder(N1, N2, h->nthreads, lad, 6);
        /* A natural plan races every threaded form with its last stage staged (nst = 1) and at
         * its natural stride (nst = 0): on several threads the form of the last stage is a
         * choice of the plan. A scrambled plan has no such choice. */
        for (nv = 0; nv < ((h->il2d_turn || h->il2d_csk) ? 0 : (h->il2d_col.nat && h->il2d_col.natstage) ? 2
                                                                                                         : 1);
             nv++)
        {
            const int nst = nv ? 0 : 1;
            const char *tag = (h->il2d_col.nat && !nst) ? "/str" : "";
            if (blocks_ok)
            {
                snprintf(names[na], sizeof names[na], "%s%s", h->il2d_col.nat ? "block" : "bands", tag);
                rc[na].lst = nst;
                arms[na].name = names[na];
                arms[na].run = _il2d_arm_exec_mt;
                arms[na].ctx = &rc[na];
                na++;
            }
            if (h->il2d_col.nat)
            {
                snprintf(names[na], sizeof names[na], "strips%s", tag);
                rc[na].lst = nst;
                arms[na].name = names[na];
                arms[na].run = _il2d_arm_exec_mt_strip;
                arms[na].ctx = &rc[na];
                na++;
            }
            //! The tile.
            if (h->il2d_col.nat && h->il2d_col.R[0] >= 2 && na < VFFT_RACE_MAX_ARMS)
            {
                snprintf(names[na], sizeof names[na], "tile%s", tag);
                rc[na].lst = nst;
                arms[na].name = names[na];
                arms[na].run = _il2d_arm_exec_mt_tile;
                arms[na].ctx = &rc[na];
                na++;
            }
            for (k = 0; k < nl && na < VFFT_RACE_MAX_ARMS; k++)
            {
                rc[na].sw = lad[k];
                rc[na].lst = nst;
                snprintf(names[na], sizeof names[na], "strips%d%s", lad[k], tag);
                arms[na].name = names[na];
                arms[na].run = _il2d_arm_exec_mt_sw;
                arms[na].ctx = &rc[na];
                na++;
            }
        }
        /* The samples: about 1 ms of a threaded candidate (the serial one runs T times longer),
         * with one untimed execute before each: see _il2d_race_reps_ns. */
        proto.reps = _il2d_race_reps_ns(arms[na > a0 ? a0 : 0].run, arms[na > a0 ? a0 : 0].ctx, zseed ? (double)PN : 0.0,
                                        VFFT_IL2D_MT_SAMPLE_NS);
        proto.warm_each = 1;
        vfft_race_run(&proto, arms, na, ns);
        st = serial_ok ? ns[0] : 1e300; //! no serial candidate: the best threaded form wins
        for (a = a0 + 1; a < na; a++)
            if (ns[a] < ns[best])
                best = a;
        mt = ns[best];
        h->il2d_col.natarm = (arms[best].run == _il2d_arm_exec_mt)        ? 0
                             : (arms[best].run == _il2d_arm_exec_mt_tile) ? 2
                                                                          : 1;
        h->il2d_col.msw = rc[best].sw;
        h->il2d_col.natst = rc[best].lst;
        if (getenv("VFFT_IL2D_LOG"))
        {
            fprintf(stderr, "[il2d-c2c] threaded arms %dx%d T=%d (%s):", N1, N2, h->nthreads, h->il2d_col.nat ? "nat" : "scr");
            for (a = 0; a < na; a++)
                fprintf(stderr, " %s=%.0f", arms[a].name, ns[a]);
            fprintf(stderr, "\n");
        }
    }
    h->il2d_col.colmt = (mt < st);
    if (!h->il2d_col.colmt)
    {
        h->il2d_col.natarm = 0;
        h->il2d_col.msw = 0;
        h->il2d_col.natst = 1;
    }
    vfft_aligned_free(z);
    if (zo != z)
        vfft_aligned_free(zo);
    vfft_aligned_free(zseed);
    if (getenv("VFFT_IL2D_LOG"))
        fprintf(stderr, "[il2d-c2c] colmt race %dx%d T=%d: st=%.0f "
                        "mt=%.0f -> %s%s\n",
                N1, N2, h->nthreads, st, mt,
                h->il2d_col.colmt ? "THREADED" : "serial",
                (h->il2d_col.colmt && h->il2d_col.natarm) ? " (strips)" : "");
    if (vfft_alloc_failed())
        return;
    /* The choice goes on the row that the plan has, by a time of 0, which updates fields: a
     * record with a time makes the row again, and would drop the tokens of the race of the
     * whole execute (sw, rbk, turn, csk). The measured time is recorded as mtns=. */
    {
        const int ord = vfft_policy_ord_rankn(cfg);
        //! Every row holds chain=: it tells whether the plan has a row.
        const int have_row = vw2_2d_il_tok_geti(&W->vw2, N1, N2, ord, h->nthreads, "chain", -1, _il2d_ip_row(cfg)) >= 0;
        vw2_2d_il_chain_bank(&W->vw2, N1, N2, h->il2d_col.R, h->il2d_col.nst,
                             h->il2d_col.wl, h->il2d_col.tfuse, _il2d_ro_of(h),
                             h->il2d_col.colmt, h->nthreads,
                             (N1 & (N1 - 1)) ? h->il2d_col.blu : -1,
                             have_row ? 0.0 : (h->il2d_col.colmt ? mt : st), ord, h->nthreads, _il2d_ip_row(cfg));
        //! The threaded form, beside cmt and cmtt: it is read back at that thread count only.
        vw2_2d_il_tok_seti(&W->vw2, N1, N2, ord, h->nthreads, "mtarm", h->il2d_col.natarm, _il2d_ip_row(cfg));
        vw2_2d_il_tok_seti(&W->vw2, N1, N2, ord, h->nthreads, "msw", h->il2d_col.msw, _il2d_ip_row(cfg));
        if (h->il2d_col.nat)
            vw2_2d_il_tok_seti(&W->vw2, N1, N2, ord, h->nthreads, "nls", h->il2d_col.natst, _il2d_ip_row(cfg));
        vw2_2d_il_tok_seti(&W->vw2, N1, N2, ord, h->nthreads, "mtns", (int)(h->il2d_col.colmt ? mt : st), _il2d_ip_row(cfg));
    }
    _vw2_persist(W, cfg);
}

#endif // VFFT_TRANSFORMS_FFT2D_IL2D_TIER_H
