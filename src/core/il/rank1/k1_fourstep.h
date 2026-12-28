/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/*!
 * @file k1_fourstep.h
 * @brief The four-step: the engine of the long 1D interleaved complex transform, which runs
 *        as a 2D transform with a twiddle between its two passes.
 *
 * The idea. The N points are seen as a plane of N1 rows of N2 points, N = N1 x N2, and the
 * transform becomes three steps:
 * @verbatim
 *   step 1   the columns: N2 transforms of length N1, their points N2 apart
 *   step 2   a twiddle: the point of row k1 and column n2 is multiplied by W_N^(k1 n2)
 *   step 3   the rows: N1 transforms of length N2
 * @endverbatim
 * Each step works on a part of the plane at a time, a row or a band of rows, where a chain
 * of stages over the whole length sweeps all N points once for each stage. Which lengths it
 * serves, and with which sides, is in il/rank1/k1_fourstep_band.h.
 *
 * The 2D child plan. Steps 1 and 3 are a 2D transform, so the plan holds a 2D child plan of
 * N1 x N2 and runs it. The column chain, the band width, the row plan and the threaded form
 * are choices of the 2D engine (il/rank2/il2d_tier.h), made by its own create. Step 2 runs
 * inside the child, where it handles a row: the child holds a pointer to the twiddle table
 * of this plan, with one record for each row of the plane.
 *
 * The child always runs in scrambled order (vfft_policy_k1fs_inner_order). Its column chain
 * leaves the rows of the plane in a permuted sequence, row p holding frequency k1(p), and
 * the twiddle records are built for the position p, so that nothing is permuted at run
 * time. One child serves both orders of the 1D transform.
 *
 * The order of the output. After step 3, element p x N2 + k2 of the plane holds frequency
 * k1(p) + N1 x k2: a fixed permutation of the plan.
 * @verbatim
 *   scrambled order   the plane as it is, with no further pass. The backward transform
 *                     takes the same permutation as its input.
 *   natural order     form 0: a transpose with the permutation of the rows folded in. Row p
 *                     goes to column k1(p) of the output, in one sweep, block by block. The
 *                     child runs from the caller's array into a work plane of the plan, and
 *                     the transpose writes the destination.
 *                     form 1, the super-band form: no transpose. The plan runs the columns
 *                     with a chain of its own, and writes natural order from its row pass.
 * @endverbatim
 * In place, in natural order, the destination is the array that the child read. The child
 * has read it whole before the first store of the transpose, so nothing is copied back.
 *
 * Backward. The same steps in reverse: in natural order the inverse transpose first; then
 * the child backward, with the conjugated twiddle after each row plan, and every row before
 * any column stage.
 *
 * Planning. The planner's race builds its candidates with vfft_k1fs_create, in the private
 * store of the race (_k1fs_ctx). A replay builds the split that the row records, with its
 * child from the fs_ fields of that row (_k1fs_build_own).
 */
#ifndef VFFT_OOP_K1_FOURSTEP_H
#define VFFT_OOP_K1_FOURSTEP_H

#include <math.h>
#include <string.h>
#include <immintrin.h>
#include <stdint.h>
#include "common/support/zalloc.h"
#include "il/wisdom/wisdom2_child.h" // the private store of a child plan
#include "tw_exact.h"                // cos and sin of 2 pi p / n, rounded once, for the twiddle tables

/* Functions of the 2D engine that this file calls. They are defined in il/rank2/il2d_cols.h
 * and il/rank2/il2d_tier.h, which vfft.c includes after this file. */
static int *_il2d_nat_perm(const int *Rs, int nst, int N1);
static void _il2d_col_stages(const vfft_real *src, vfft_real *dst, int nrows, size_t rn, int s_lo, int s_hi,
                             const int *Rst, const int *Lst, vfft_il2p_fn const *fns, vfft_real *const *tabs,
                             int reverse);
static int _il2d_stage_digits_mt(const vfft_real *src, vfft_real *dst, int nrows, size_t pitch, size_t cnt,
                                 int R, int L, vfft_il2p_fn fn, const vfft_real *tab, int T);
static void _il2d_row_exec_t(struct vfft_plan_s *h, int tid, vfft_dir_t dir, vfft_real *row, size_t rn, size_t p);
static void _il2d_rows_exec(struct vfft_plan_s *h, int tid, vfft_dir_t dir, vfft_real *base, size_t rn,
                            size_t pitch, size_t p0, size_t pstep, size_t nrows); //!< a run of rows
static int _il2d_resolve(const int *Rs, int m, vfft_il2p_fn *ff, vfft_il2p_fn *fb);
static int _il2d_build_tables(int N1, int nst, const int *Rs, int *Ls, vfft_real **tf, vfft_real **tb);
static long _il2d_chain_prod(const int *Rs, int m);
static void _il2d_enum_rec(int L, int depth, int *cur, int (*out)[8], int *lens, int *n, int *dropped);
static void _il2d_enum_rec_body(int L, int depth, int *cur, int (*out)[8], int *lens, int *n, int *dropped);
static int _il2d_col_chains(int N1);
static int _ilrd_col0_fast(int p); //!< il/rank1/il_rader_stage.h

#include "k1_fourstep_band.h" // which lengths the four-step serves, and the sides of its splits

/*! Reads a split from the environment variable VFFT_K1_FS=N1xN2, for an experiment: a replay
 *  then builds that split and not the one of the row. Nothing is recorded, and a value that
 *  is not a split of N is ignored. Returns 1 when a split was read. */
static int _k1fs_pin(int N, int *n1, int *n2)
{
    const char *e = vfft_dev_switch("VFFT_K1_FS");
    int a = 0, b = 0;
    if (!e || sscanf(e, "%dx%d", &a, &b) != 2) return 0;
    if (a < 4 || b < 4 || (long)a * (long)b != (long)N) return 0;
    *n1 = a; *n2 = b;
    return 1;
}

/*! Tells whether the 2D engine has a column chain for a column length N1. It asks the lister
 *  of the 2D engine itself, and keeps no copy of its radices. */
static int _k1fs_col_chainable(int N1)
{
    return _il2d_col_chains(N1);
}
/*! Tells whether N2 can be the row length of a split: the 1D create serves it. A row length
 *  with a prime factor above the chain radices is admitted when the 1D create serves it and
 *  it is at most VFFT_K1FS_PSIDE_ROW_MAX: no row is a four-step itself. */
static int _k1fs_row_servable(int N2)
{
    vfft_cell_t c;
    if (N2 < 4) return 0;
    memset(&c, 0, sizeof c);
    c.N = N2; c.K = 1; c.rank = 1; c.T = 1;
    c.layout = VW2_LAY_IL; c.ord = VW2_ORD_NAT;
    if (vfft_policy_prime_cell(N2))
        return N2 <= VFFT_K1FS_PSIDE_ROW_MAX && vfft_policy_k1_direct_cell(&c) && !vfft_policy_prime_cell_unservable(N2);
    return vfft_policy_races(&c);
}
/*! Gives the factor that stands beside the prime p in the column side of p m: 1 where a row of m
 *  points fits the L1, or where no factor makes one fit; else the least factor of 3 or more
 *  that does. It becomes the other stages of the column chain. hi bounds the column side, and
 *  l1 is the count of points that the L1 holds. */
static int _k1fs_beside_prime(int p, int m, int hi, long l1)
{
    int k;
    if (m <= l1) return 1;
    for (k = 3; (long)p * k <= hi && m / k >= VFFT_K1FS_PSIDE_COLS; k++)
        if (m % k == 0 && m / k <= l1 && _k1fs_col_chainable(p * k) && _k1fs_row_servable(m / k)) return k;
    return 1;
}
/*!
 * @brief Gives the split that serves a length with a prime factor above the chain radices best
 *        on several threads: the prime on a side of its own.
 *
 * In the column side, a Rader stage transforms many columns side by side in the vector
 * registers. In the rows, every row of a prime length is a 1D plan of the prime engine, one
 * transform at a time. So the prime is the whole column side where its Rader stage is fast
 * (_ilrd_col0_fast) and has enough columns (vfft_k1fs_pside_cols_ok); a factor stands beside it
 * only to bring long rows into the L1 (_k1fs_beside_prime). Else it is the whole row side: a
 * factor beside it would only make each of those row transforms longer. Of two such primes,
 * the larger one is placed first. Where the smaller one is the column side and the rows would
 * not fit the L1, the larger one is the whole row side, for the same reason. A length of three
 * such primes or more has no split of this kind where its rows would not fit the L1: one side
 * must hold two of them, which only a short row does well.
 *
 * @param N   the length
 * @param n1  receives the column side
 * @param n2  receives the row side
 * @return 1, or 0 when N has no such split
 */
static int vfft_k1fs_prime_split(int N, int *n1, int *n2)
{
    const long l1 = vfft_cpu_l1d_bytes() / (long)(2 * sizeof(vfft_real));
    int P[8], np = 0, m = N, d, lo, hi, pass, i;
    if (!vfft_k1fs_prime_composite(N)) return 0;
    for (d = 2; (long)d * d <= (long)m; d++)
        for (; m % d == 0; m /= d)
            if (d > VFFT_K1FS_CHAIN_MAX_PRIME && (!np || P[np - 1] != d) && np < 8) P[np++] = d;
    if (m > VFFT_K1FS_CHAIN_MAX_PRIME && (!np || P[np - 1] != m) && np < 8) P[np++] = m;
    vfft_k1fs_prime_col_range(N, &lo, &hi);
    for (pass = 0; pass < 2; pass++) //! first the column side, then the row side
        for (i = np - 1; i >= 0; i--)
        {
            int a, b;
            if (!pass && (!vfft_k1fs_pside_cols_ok(N / P[i]) || !_ilrd_col0_fast(P[i]))) continue;
            if (!pass && i < np - 1 && N / P[i] > l1) break; //! the larger prime is the whole row side
            a = pass ? N / P[i] : P[i] * _k1fs_beside_prime(P[i], N / P[i], hi, l1);
            b = N / a;
            if (a < lo || a > hi || b < VFFT_K1FS_PSIDE_MIN || b > VFFT_K1FS_PSIDE_ROW_MAX) continue;
            if (!pass && b > l1 && vfft_policy_rough47(b) > 1) continue; //! long rows with such a prime in them
            if (!_k1fs_col_chainable(a) || !_k1fs_row_servable(b)) continue;
            *n1 = a;
            *n2 = b;
            return 1;
        }
    return 0;
}
/*!
 * @brief Lists the splits N1 x N2 of a length.
 *
 * A power of two: both sides from the list of power-of-two sides (VFFT_K1FS_SIDES), and
 * 4096 x 8192 for the longest inner transform (VFFT_K1FS_INNER_MAX_N). Any other
 * length: every pair of divisors with both sides between VFFT_K1FS_SIDE_MIN and
 * VFFT_K1FS_SIDE_MAX whose column side has a chain and whose row side the 1D create serves;
 * of those, the VFFT_K1FS_MAX_SPLITS most balanced, the most balanced first. A composite
 * length with a prime factor above the chain radices takes the ranges of sides that
 * il/rank1/k1_fourstep_band.h gives for it, and its list always holds the split of
 * vfft_k1fs_prime_split, in the place of the least balanced one where it has to.
 *
 * @param N    the length
 * @param n1   receives the column sides
 * @param n2   receives the row sides
 * @param max  the room in n1 and n2
 * @return how many splits were written
 */
static int vfft_k1fs_splits(int N, int *n1, int *n2, int max)
{
    int i, j, n = 0;
    if (N == VFFT_K1FS_INNER_MAX_N && max > 0)
    {
        n1[0] = 4096;
        n2[0] = N / 4096;
        return 1;
    }
    if ((N & (N - 1)) == 0)
    {
        for (i = 0; i < VFFT_K1FS_NSIDES && n < max; i++)
        {
            const int a = VFFT_K1FS_SIDES[i];
            if (N % a) continue;
            for (j = 0; j < VFFT_K1FS_NSIDES; j++)
                if (VFFT_K1FS_SIDES[j] == N / a)
                {
                    n1[n] = a;
                    n2[n] = N / a;
                    n++;
                    break;
                }
        }
        return n;
    }
    /* Every pair of divisors is looked at, and the most balanced are kept in order as the scan
     * goes; on a tie, the smaller column side, which the scan meets first. So no buffer limits
     * the number of pairs that a length may have. */
    {
        int d, cap = max < VFFT_K1FS_MAX_SPLITS ? max : VFFT_K1FS_MAX_SPLITS;
        int lo = VFFT_K1FS_SIDE_MIN, hi = VFFT_K1FS_SIDE_MAX, rlo = VFFT_K1FS_SIDE_MIN, rhi = VFFT_K1FS_SIDE_MAX;
        const int prime = N >= VFFT_K1FS_PRIME_MIN_N && N <= VFFT_K1FS_MAX_N && vfft_k1fs_prime_composite(N);
        double bal[VFFT_K1FS_MAX_SPLITS];
        //! A length with a large prime factor: the ranges of sides for it.
        if (prime)
        {
            vfft_k1fs_prime_col_range(N, &lo, &hi);
            rlo = VFFT_K1FS_PSIDE_MIN;
            rhi = VFFT_K1FS_PSIDE_ROW_MAX;
        }
        else if (N < VFFT_K1FS_MIN_N || N > VFFT_K1FS_INNER_MAX_N)
            return 0;
        if (cap <= 0) return 0;
        for (d = lo; d <= hi; d++)
        {
            const int e = N / d;
            double b;
            if (N % d || e < rlo || e > rhi) continue;
            b = fabs(log((double)d) - log((double)e));
            if (n == cap && b >= bal[cap - 1]) continue; //! no more balanced than the last one kept
            if (!_k1fs_col_chainable(d) || !_k1fs_row_servable(e)) continue;
            for (i = n < cap ? n++ : cap - 1; i > 0 && bal[i - 1] > b; i--)
            {
                n1[i] = n1[i - 1]; n2[i] = n2[i - 1]; bal[i] = bal[i - 1];
            }
            n1[i] = d; n2[i] = e; bal[i] = b;
        }
        if (prime && n == cap && vfft_k1fs_prime_split(N, &lo, &hi))
        {
            for (i = 0; i < n && n1[i] != lo; i++) ;
            if (i == n)
            {
                n1[n - 1] = lo;
                n2[n - 1] = hi;
            }
        }
        return n;
    }
}

//! The plan of a four-step.
typedef struct vfft_k1fs_s
{
    int N, N1, N2;
    int scr;                   //!< the order: 1 scrambled (the plane as it is), 0 natural
    int inplace;               //!< the placement of the request
    int nthreads;
    struct vfft_plan_s *c2d;   //!< the 2D child plan of N1 x N2
    //! The twiddles of step 2: one record of 2 (N2 / B + B) values for each row of the plane.
    vfft_real *tw;
    int B;                     //!< the period of the fine part of a record
    int *k1_of_p;              //!< from row p of the plane to the frequency k1 that it holds
    int *p_of_k1;              //!< its inverse
    vfft_real *plane;          //!< natural order: the work plane, N complex elements
    /*! Form 1 of natural order, the super-band form: the plan runs the columns itself, with a
     *  chain of its own, takes the row plans of the child for the rows, and writes the output
     *  in natural order from that row pass, with no transpose pass. */
    int form;                  //!< natural order: 0 the transpose pass, 1 the super-band form
    int sbnst, sbR[8], sbL[8]; //!< form 1: its column chain and the spans of its stages
    vfft_il2p_fn sbf[8], sbb[8];
    vfft_real *sbtf[8], *sbtb[8];
    int sbR0, sbwl, nsb;       //!< form 1: a super-band is R_0 blocks of wl rows; nsb of them
    int *sbK;                  //!< form 1: for each (j, i), the first column of the run
    vfft_real *sbscr;          //!< form 1: for each thread, a work buffer of R_0 x wl rows
    //! The private store of the child, where this plan owns it (_k1fs_build_own); otherwise NULL.
    struct vfft_wisdom_s *own;
} vfft_k1fs_plan_t;

/*! For the planner's race: the private store in which the candidates plan their children, and
 *  the request. _k1_il_plan_race sets it for the length of a race; NULL outside one. */
static struct { struct vfft_wisdom_s *W; const vfft_cfg_t *cfg; } _k1fs_ctx;

/*! Creates an empty private store for a child plan. The choices of the 2D child of a
 *  four-step, and of the row plan of that child, belong to whoever records the four-step.
 *  They are measured into a private store, which lives in memory and is never saved, and the
 *  row that records the four-step carries them. A replay fills a private store from that
 *  row and from nothing else: a four-step never reads or writes the stored rows of a 2D
 *  transform of N1 x N2, or of a 1D transform of N2. */
static struct vfft_wisdom_s *_k1fs_store_new(void)
{
    struct vfft_wisdom_s *S = (struct vfft_wisdom_s *)vfft_plain_calloc(1, sizeof *S);
    if (S)
        S->vw2.writable = 1; //! rows are kept in memory: no folder, nothing saved
    return S;
}
/*! Builds the keys of the rows of a child: the row of the 2D child (in the order of the
 *  algorithm, at the thread count of the plan, keyed out of place whatever the placement);
 *  the row of its row plan (in place, natural order, one thread); and the row of the backward
 *  kernel forms of that row plan. Returns 0 when a key cannot be built. */
static int _k1fs_child_keys(int N1, int N2, int inplace, int T, vw2_key_t *k2d, vw2_key_t *krow,
                            vw2_key_t *kbwd)
{
    char b[160];
    const int n = snprintf(b, sizeof b, "t=c2c n=%dx%d q=1 ord=%s place=oop lay=il", N1, N2,
                           vfft_policy_k1fs_inner_order() == VFI_ORDER_NATURAL ? "nat" : "scr");
    (void)inplace;
    if (T > 1)
        snprintf(b + n, sizeof b - (size_t)n, " nthreads=%d", T);
    if (vw2__key_parse(b, k2d) != 1)
        return 0;
    snprintf(b, sizeof b, "t=c2c n=%d q=1 ord=nat place=ip role=comp lay=il", N2);
    if (vw2__key_parse(b, krow) != 1)
        return 0;
    snprintf(b, sizeof b, "t=c2c n=%d q=1 ord=nat place=ip dir=bwd role=comp lay=il", N2);
    return vw2__key_parse(b, kbwd) == 1;
}
/*! Finds the rows of a child in a store; each is NULL where it is missing. The row of the
 *  backward forms is missing wherever the engine of the row plan has none. */
static void _k1fs_child_rows(const struct vfft_wisdom_s *S, int N1, int N2, int inplace, int T,
                             const vw2_rec_t **r2d, const vw2_rec_t **rrow, const vw2_rec_t **rbwd)
{
    vw2_key_t a, b, c;
    *r2d = *rrow = *rbwd = NULL;
    if (!S || !_k1fs_child_keys(N1, N2, inplace, T, &a, &b, &c))
        return;
    *r2d = vw2_lookup(&S->vw2, &a);
    *rrow = vw2_lookup(&S->vw2, &b);
    *rbwd = vw2_lookup(&S->vw2, &c);
}
static int _k1fs_seed(struct vfft_wisdom_s *S, const vw2_key_t *k, const vw2_rec_t *src);
static struct vfft_wisdom_s *_k1fs_store_new(void);
/*! Copies the 1D rows of length N2 from the caller's store W into the private store S, for
 *  VFFT_HIGHN_PLAN=borrow: the rows that the row plan of the child replays. W is only read.
 *  Returns how many rows were copied. */
static int _k1fs_borrow_rows(struct vfft_wisdom_s *S, const struct vfft_wisdom_s *W, int N2)
{
    int i, n = 0;
    if (!S || !W)
        return 0;
    for (i = 0; i < W->vw2.nrec; i++)
    {
        const vw2_rec_t *r = &W->vw2.rec[i];
        if (r->key.t != VW2_T_C2C || r->key.rank != 1 || r->key.n[0] != N2 || r->key.lay != VW2_LAY_IL ||
            r->key.nthreads != 0 || (r->key.role != VW2_ROLE_COMP && r->key.role != VW2_ROLE_METHOD) ||
            vw2__is_seed(r))
            continue;
        if (_k1fs_seed(S, &r->key, r) == 0)
            n++;
    }
    if (n)
        vw2_disown(&S->vw2); //! copied rows do not count as measured here
    return n;
}
/*! The store from which a 2D child takes the rows for its row plan, set around the create of
 *  the child. The row plan of a 2D child replays from its row. A child without such a row,
 *  as every candidate of a race is, would otherwise build a default row plan under the
 *  planner's race, which refuses to nest, and measure the row again at its replay. So the
 *  four-step names its store here, and the 2D create fills the store of an empty row plan
 *  from it (_k1fs_child_row_store). */
static const struct vfft_wisdom_s *_k1fs_rowsrc = NULL;
static int _k1fs_rowsrc_n1 = 0, _k1fs_rowsrc_n2 = 0;
//! Tells whether the 2D create of N1 x N2 that runs now is that of a four-step's child.
static int _k1fs_child_is(int N1, int N2)
{
    return N1 == _k1fs_rowsrc_n1 && N2 == _k1fs_rowsrc_n2;
}
/*! Makes a private store with the rows for the row plan of a child of N1 x N2, from the store
 *  that the four-step named: the 1D rows of length N2 in it, or else the rows that a 2D row
 *  of N1 x N2 in it carries for its row plan. Returns NULL when there are none. */
static struct vfft_wisdom_s *_k1fs_child_row_store(int N1, int N2)
{
    const struct vfft_wisdom_s *W = _k1fs_rowsrc;
    struct vfft_wisdom_s *S;
    int i, n = 0;
    if (!W || !_k1fs_child_is(N1, N2))
        return NULL;
    S = _k1fs_store_new();
    if (!S)
        return NULL;
    for (i = 0; i < W->vw2.nrec; i++)
    {
        const vw2_rec_t *r = &W->vw2.rec[i];
        if (r->key.t != VW2_T_C2C || r->key.rank != 1 || r->key.n[0] != N2 || r->key.lay != VW2_LAY_IL ||
            r->key.nthreads != 0)
            continue;
        if (_k1fs_seed(S, &r->key, r) == 0)
            n++;
    }
    //! No 1D row: the rows that a 2D row of N1 x N2 carries for its row plan.
    if (n == 0)
    {
        _vfft_wisdom_free((vfft_wisdom *)S);
        S = NULL;
        for (i = 0; i < W->vw2.nrec && !S; i++)
        {
            const vw2_rec_t *r = &W->vw2.rec[i];
            if (r->key.t == VW2_T_C2C && r->key.rank == 2 && r->key.n[0] == N1 && r->key.n[1] == N2 &&
                r->key.lay == VW2_LAY_IL && vfft_child_row_has(r, "rp_"))
            {
                S = vfft_child_store_from_row(r, "rp_");
                if (S && S->vw2.nrec == 0)
                {
                    _vfft_wisdom_free((vfft_wisdom *)S);
                    S = NULL;
                }
            }
        }
        return S;
    }
    vw2_disown(&S->vw2); //! copied rows do not count as measured here
    return S;
}
//! Copies one row into a private store, under the given key. Returns 0, or -1 on failure.
static int _k1fs_seed(struct vfft_wisdom_s *S, const vw2_key_t *k, const vw2_rec_t *src)
{
    vw2_rec_t r;
    int i;
    memset(&r, 0, sizeof r);
    r.key = *k;
    for (i = 0; i < src->ntok; i++)
        if (vw2_rec_set(&r, src->tok[i].sect, src->tok[i].name, src->tok[i].val) != VW2_OK)
        {
            vw2_rec_free(&r);
            return -1;
        }
    if (vw2_bank(&S->vw2, &r) != VW2_OK)
    {
        vw2_rec_free(&r);
        return -1;
    }
    return 0;
}

//! Destroys the plan of a four-step, with its child.
static void vfft_k1fs_destroy(vfft_k1fs_plan_t *p)
{
    if (!p) return;
    if (p->c2d)
    {
        p->c2d->il2d_fs_tw = NULL;
        vfft_destroy((vfft_plan)p->c2d);
    }
    if (p->own)
        _vfft_wisdom_free((vfft_wisdom *)p->own);
    vfft_aligned_free(p->tw);
    vfft_aligned_free(p->plane);
    free(p->k1_of_p);
    free(p->p_of_k1);
    free(p->sbK);
    vfft_aligned_free(p->sbscr);
    {
        int q;
        for (q = 0; q < p->sbnst; q++) { vfft_aligned_free(p->sbtf[q]); vfft_aligned_free(p->sbtb[q]); }
    }
    free(p);
}

//! Scrambled order: the position in the plane of frequency k.
static inline long vfft_k1fs_pos_of_bin(const vfft_k1fs_plan_t *p, long k)
{
    const long k1 = k % p->N1, k2 = k / p->N1;
    return (long)p->p_of_k1[k1] * p->N2 + k2;
}

/*!
 * @brief Creates the plan of a four-step for one split.
 *
 * It creates the 2D child through the ordinary create, in the store W, and gives the child
 * the table of the twiddles of step 2. The child must be a 2D plan of the native engine with
 * a column chain of scrambled order; any other child refuses the plan.
 *
 * @param N         the length
 * @param N1        the column side of the split
 * @param N2        the row side
 * @param scr       1 for scrambled order
 * @param W         the store in which the child is planned
 * @param cfg       the request, for how the child is planned; may be NULL
 * @param inplace   1 for an in-place plan
 * @param nthreads  the thread count
 * @param form      for natural order: 0 the transpose pass, 1 the super-band form
 * @param sbchain   form 1: its column chain
 * @param sbn       form 1: the number of stages of that chain
 * @return the plan, or NULL
 */
static vfft_k1fs_plan_t *vfft_k1fs_create(int N, int N1, int N2, int scr,
                                          struct vfft_wisdom_s *W, const vfft_cfg_t *cfg,
                                          int inplace, int nthreads, int form, const int *sbchain, int sbn)
{
    vfft_k1fs_plan_t *p;
    vfft_cfg_t rc;
    int nst, B, na, q, a, b;
    size_t rec;
    if (N != N1 * N2 || N1 < 4 || N2 < 4) return NULL;
    if (!vfft_k1fs_band_t(N, nthreads > 0 ? nthreads : 1) && !vfft_k1fs_inner_band(N)) return NULL;
    if (!scr && form == 1 && (N2 % 16)) return NULL; //! the runs of form 1 go 16 columns at a time
    p = (vfft_k1fs_plan_t *)vfft_plain_calloc(1, sizeof *p);
    if (!p) return NULL;
    p->N = N; p->N1 = N1; p->N2 = N2; p->scr = scr; p->inplace = inplace;
    p->nthreads = nthreads > 0 ? nthreads : 1;
    memset(&rc, 0, sizeof rc);
    rc.transform = VFFT_C2C;
    /* The placement of the child is the one that it runs in. With the transpose pass of
     * natural order, the child runs out of place for either placement, from the caller's
     * array into the work plane. In scrambled order, and in form 1, it keeps the placement
     * of the request. */
    rc.placement = (inplace && (scr || form == 1)) ? VFFT_INPLACE : VFFT_OUTOFPLACE;
    rc.rigor = cfg ? cfg->rigor : VFFT_MEASURE;
    rc.dims = 2;
    rc.n[0] = N1;
    rc.n[1] = N2;
    rc.howmany = 1;
    rc.order = vfft_policy_k1fs_inner_order(); //! scrambled, always (il/planning/policy_il.h)
    rc.layout = VFI_LAYOUT_IL;
    rc.nthreads = p->nthreads;
    rc.wisdom = (vfft_wisdom *)W;
    rc.wisdom_write = cfg ? cfg->wisdom_write : 0;
    rc.recalibrate = cfg ? cfg->recalibrate : 0;
    //! The child takes the rows for its row plan from this store (_k1fs_child_row_store).
    {
        const struct vfft_wisdom_s *ps = _k1fs_rowsrc;
        const int pn1 = _k1fs_rowsrc_n1, pn2 = _k1fs_rowsrc_n2;
        _k1fs_rowsrc = W; _k1fs_rowsrc_n1 = N1; _k1fs_rowsrc_n2 = N2;
        p->c2d = (struct vfft_plan_s *)_vfft_create_cfg(&rc);
        _k1fs_rowsrc = ps; _k1fs_rowsrc_n1 = pn1; _k1fs_rowsrc_n2 = pn2;
    }
    //! The child must be a 2D plan of the native engine with a column chain of scrambled order.
    if (!p->c2d || !p->c2d->il2d_row || p->c2d->il2d_col.nat || p->c2d->il2d_col.blu)
    {
        vfft_k1fs_destroy(p);
        return NULL;
    }
    /* The order of the rows: row p of the plane holds frequency k1(p). For a column chain of
     * one stage that is p itself; otherwise it is the digit reversal of the chain. */
    p->k1_of_p = (int *)vfft_plain_malloc((size_t)N1 * sizeof(int));
    p->p_of_k1 = (int *)vfft_plain_malloc((size_t)N1 * sizeof(int));
    if (!p->k1_of_p || !p->p_of_k1) { vfft_k1fs_destroy(p); return NULL; }
    nst = p->c2d->il2d_col.nst;
    if (nst >= 2)
    {
        int *perm = _il2d_nat_perm(p->c2d->il2d_col.R, nst, N1);
        if (!perm) { vfft_k1fs_destroy(p); return NULL; }
        memcpy(p->k1_of_p, perm, (size_t)N1 * sizeof(int));
        free(perm);
    }
    else
        for (q = 0; q < N1; q++) p->k1_of_p[q] = q;
    p->form = (!scr && form == 1) ? 1 : 0;
    /* Form 1: its own column chain, with its kernels, tables and spans, and its own order of
     * the rows. The conditions that its runs need are checked here, not assumed. */
    if (p->form)
    {
        int j, i, m;
        if (!sbchain || sbn < 2 || sbn > 8 || _il2d_chain_prod(sbchain, sbn) != (long)N1)
        { vfft_k1fs_destroy(p); return NULL; }
        memcpy(p->sbR, sbchain, (size_t)sbn * sizeof(int));
        if (!_il2d_resolve(p->sbR, sbn, p->sbf, p->sbb)) { vfft_k1fs_destroy(p); return NULL; }
        if (_il2d_build_tables(N1, sbn, p->sbR, p->sbL, p->sbtf, p->sbtb) != 0) { vfft_k1fs_destroy(p); return NULL; }
        p->sbnst = sbn;
        p->sbR0 = p->sbR[0];
        p->sbwl = p->sbR[sbn - 1];
        if (p->sbR0 < 4 || p->sbR0 > 16 || (p->sbR0 & 1) || p->sbwl < 4 || p->sbwl > 32 ||
            N1 % (p->sbR0 * p->sbwl) || p->sbL[sbn - 1] != p->sbwl)
        { vfft_k1fs_destroy(p); return NULL; }
        p->nsb = N1 / (p->sbR0 * p->sbwl);
        {
            int *perm = _il2d_nat_perm(p->sbR, sbn, N1);
            if (!perm) { vfft_k1fs_destroy(p); return NULL; }
            memcpy(p->k1_of_p, perm, (size_t)N1 * sizeof(int));
            free(perm);
        }
        p->sbK = (int *)vfft_plain_malloc((size_t)p->nsb * (size_t)p->sbwl * sizeof(int));
        if (!p->sbK) { vfft_k1fs_destroy(p); return NULL; }
        for (j = 0; j < p->nsb; j++)
            for (i = 0; i < p->sbwl; i++)
            {
                const int base = p->k1_of_p[(size_t)j * p->sbwl + i];
                if (base % p->sbR0) { vfft_k1fs_destroy(p); return NULL; }
                for (m = 1; m < p->sbR0; m++)
                    if (p->k1_of_p[(size_t)m * (size_t)(N1 / p->sbR0) + (size_t)j * p->sbwl + i] != base + m)
                    { vfft_k1fs_destroy(p); return NULL; }
                p->sbK[j * p->sbwl + i] = base;
            }
        p->sbscr = (vfft_real *)vfft_aligned_alloc((size_t)p->nthreads * 2 * (size_t)p->sbR0 * (size_t)p->sbwl *
                                           (size_t)N2 * sizeof(vfft_real));
        if (!p->sbscr) { vfft_k1fs_destroy(p); return NULL; }
    }
    for (q = 0; q < N1; q++) p->p_of_k1[p->k1_of_p[q]] = q;
    /* The twiddle records of step 2. A twiddle is the product of a coarse value and a fine
     * value: B is the largest power of two with B x B <= N2, and a record holds N2 / B
     * coarse values, rounded up, and B fine ones. Where B does not divide the row length,
     * the last coarse value serves fewer than B points. */
    B = 1;
    while ((B << 1) * (B << 1) <= N2) B <<= 1;
    p->B = B;
    na = (N2 + B - 1) / B;
    rec = 2 * ((size_t)na + (size_t)B);
    p->tw = (vfft_real *)vfft_aligned_alloc((size_t)N1 * rec * sizeof(vfft_real));
    if (!p->tw) { vfft_k1fs_destroy(p); return NULL; }
    for (q = 0; q < N1; q++)
    {
        const long k1 = p->k1_of_p[q];
        vfft_real *C = p->tw + (size_t)q * rec, *F = C + 2 * (size_t)na;
        /* The coarse values, W_N^(k1 a B). The exponent is reduced in integers and the value
         * is rounded once, so each record is the correctly rounded twiddle. */
        for (a = 0; a < na; a++)
        {
            const long e = (long)(((long long)k1 * (long long)a * (long long)B) % N);
            double c, sn;
            vfft_cs2pi_exact((long long)e, (long long)N, &c, &sn);
            C[2 * a] = c;
            C[2 * a + 1] = -sn;
        }
        //! The fine values, W_N^(k1 b).
        for (b = 0; b < B; b++)
        {
            const long e = (long)(((long long)k1 * (long long)b) % N);
            double c, sn;
            vfft_cs2pi_exact((long long)e, (long long)N, &c, &sn);
            F[2 * b] = c;
            F[2 * b + 1] = -sn;
        }
    }
    p->c2d->il2d_fs_tw = p->tw;
    p->c2d->il2d_fs_B = B;
    if (!scr)
    {
        p->plane = (vfft_real *)vfft_aligned_alloc(2 * (size_t)N * sizeof(vfft_real));
        if (!p->plane) { vfft_k1fs_destroy(p); return NULL; }
    }
    return p;
}

/* Where the child of a four-step is stored. The planner's race builds every four-step
 * candidate of a length in one private store, and writes the child of the winner on the
 * one-thread row. A row at T threads carries the child at T, written by the race of splits
 * at T. A plan that serves owns its store (_k1fs_build_own). */

/*! Tells whether a row carries the child of its four-step: fields that start with fs_, other
 *  than the older fs_row_ fields. */
static int _k1fs_row_has_child(const vw2_rec_t *r)
{
    int i;
    if (!r)
        return 0;
    for (i = 0; i < r->ntok; i++)
    {
        const char *nm = r->tok[i].name;
        if (r->tok[i].sect == 1 && !strncmp(nm, "fs_", 3) && strncmp(nm, "fs_row_", 7))
            return 1;
    }
    return 0;
}
/*! Makes a private store filled from the child that a row carries, under the keys of the child
 *  for this split, placement and thread count. Returns NULL when the fields do not parse. */
static struct vfft_wisdom_s *_k1fs_store_from_row(const vw2_rec_t *r, int N1, int N2, int ip, int T)
{
    vw2_rec_t r2, rr, rb;
    vw2_key_t k2, kr, kb;
    struct vfft_wisdom_s *S = NULL;
    int ok;
    memset(&r2, 0, sizeof r2);
    memset(&rr, 0, sizeof rr);
    memset(&rb, 0, sizeof rb);
    ok = r && vw2__fs_get(&r2, r, "fs_", "fs_row_") > 0 && vw2__fs_get(&rr, r, "fs_row_", "fs_row_bwd_") >= 0 &&
         vw2__fs_get(&rb, r, "fs_row_bwd_", NULL) >= 0 && _k1fs_child_keys(N1, N2, ip, T, &k2, &kr, &kb);
    if (ok && (S = _k1fs_store_new()) != NULL &&
        (_k1fs_seed(S, &k2, &r2) || (rr.ntok > 0 && _k1fs_seed(S, &kr, &rr)) || (rb.ntok > 0 && _k1fs_seed(S, &kb, &rb))))
    {
        _vfft_wisdom_free((vfft_wisdom *)S);
        S = NULL;
    }
    /* The filled rows are marked as not measured, so that a row measured later shows that the
     * child was measured. */
    if (S)
        vw2_disown(&S->vw2);
    vw2_rec_free(&r2);
    vw2_rec_free(&rr);
    vw2_rec_free(&rb);
    return S;
}
//! Copies a private store: the race of splits at T starts from the child of the plan in hand.
static struct vfft_wisdom_s *_k1fs_store_dup(const struct vfft_wisdom_s *S)
{
    struct vfft_wisdom_s *D = _k1fs_store_new();
    int i;
    if (!D || !S)
        return D;
    for (i = 0; i < S->vw2.nrec; i++)
        if (_k1fs_seed(D, &S->vw2.rec[i].key, &S->vw2.rec[i]))
        {
            _vfft_wisdom_free((vfft_wisdom *)D);
            return NULL;
        }
    vw2_disown(&D->vw2);
    return D;
}
/*!
 * @brief Builds a four-step on a private store of its own.
 *
 * The store is filled from the child that the row r carries, or is empty when r is NULL, in
 * which case the child is measured into it. A build from a row whose store changed, because
 * part of the child was measured or the 2D row completed its own children, is still the
 * split of the row, built and correct: it is returned with *grew = 1, so that the caller
 * writes the row again. The plan owns the store.
 *
 * @param N     the length
 * @param N1    the column side
 * @param N2    the row side
 * @param scr   1 for scrambled order
 * @param cfg   the request
 * @param ip    1 for an in-place plan
 * @param T     the thread count
 * @param form  for natural order: 0 or 1
 * @param sbc   form 1: its column chain
 * @param sbn   form 1: the number of stages of that chain
 * @param r     the row that carries the child, or NULL
 * @param grew  receives 1 when the store changed; may be NULL
 * @return the plan, or NULL when the split does not build
 */
static vfft_k1fs_plan_t *_k1fs_build_own(int N, int N1, int N2, int scr, const vfft_cfg_t *cfg, int ip, int T,
                                         int form, const int *sbc, int sbn, const vw2_rec_t *r, int *grew)
{
    struct vfft_wisdom_s *S = r ? _k1fs_store_from_row(r, N1, N2, ip, T) : _k1fs_store_new();
    vfft_cfg_t cc;
    vfft_k1fs_plan_t *p;
    if (grew)
        *grew = 0;
    //! The child of the row does not parse: an empty store, and *grew says so.
    if (!S && r)
    {
        S = _k1fs_store_new();
        r = NULL;
        if (grew)
            *grew = 1;
    }
    if (!S)
        return NULL;
    cc = *cfg; //! the request of the child: its own store, nothing saved, nothing measured again
    cc.wisdom = (vfft_wisdom *)S;
    cc.wisdom_write = 0;
    cc.recalibrate = 0;
    p = vfft_k1fs_create(N, N1, N2, scr, S, &cc, ip, T, form, sbc, sbn);
    if (!p)
    {
        _vfft_wisdom_free((vfft_wisdom *)S);
        return NULL;
    }
    p->own = S;
    if (r && vfft_child_store_raced(S) && grew)
        *grew = 1;
    return p;
}
/*! Writes the rows of a child from the store S onto the row `row`, in place of its old fs_
 *  fields. The row is rewritten: pointers into the store are stale afterwards. Returns
 *  VW2_OK, or an error when the row of the child is missing. */
static int _k1fs_row_put_child(vw2_store_t *st, const vw2_rec_t *row, const struct vfft_wisdom_s *S,
                               int N1, int N2, int ip, int T)
{
    const vw2_rec_t *r2, *rr, *rb;
    vw2_rec_t nr;
    int i, rc;
    if (!st || !row || !S)
        return VW2_EKEY;
    _k1fs_child_rows(S, N1, N2, ip, T, &r2, &rr, &rb);
    if (!r2)
        return VW2_EKEY;
    (void)rr; (void)rb; //! the 2D row carries its own row plan: nothing goes under fs_row_
    memset(&nr, 0, sizeof nr);
    nr.key = row->key;
    for (i = 0; i < row->ntok; i++)
        if (!(row->tok[i].sect == 1 && !strncmp(row->tok[i].name, "fs_", 3)) &&
            vw2_rec_set(&nr, row->tok[i].sect, row->tok[i].name, row->tok[i].val) != VW2_OK)
        {
            vw2_rec_free(&nr);
            return VW2_ENOMEM;
        }
    if (vw2__fs_put(&nr, "fs_", r2))
    {
        vw2_rec_free(&nr);
        return VW2_ENOMEM;
    }
    rc = vw2_bank(st, &nr);
    if (rc != VW2_OK)
        vw2_rec_free(&nr);
    return rc;
}

//! The side of a block of the transpose, in complex elements.
#define VFFT_K1FS_TB 16
//! Transposes one block that is smaller than a full one, element by element.
static void _k1fs_transpose_tail(const vfft_k1fs_plan_t *p, const vfft_real *src, vfft_real *dst,
                                 int bwd, int k1b, int k2b, int h, int w)
{
    const int N1 = p->N1, N2 = p->N2;
    int i, j;
    for (j = 0; j < h; j++)
    {
        const size_t pr = (size_t)p->p_of_k1[k1b + j] * (size_t)N2;
        for (i = 0; i < w; i++)
        {
            const size_t pl = 2 * (pr + (size_t)(k2b + i));
            const size_t ot = 2 * ((size_t)(k2b + i) * (size_t)N1 + (size_t)(k1b + j));
            if (!bwd) { dst[ot] = src[pl]; dst[ot + 1] = src[pl + 1]; }
            else      { dst[pl] = src[ot]; dst[pl + 1] = src[ot + 1]; }
        }
    }
}
/*!
 * @brief Transposes the rows k1lo to k1hi of natural order, with the permutation of the rows
 *        folded in.
 *
 * Forward: row p of the plane goes to column k1(p) of the output. Backward: the inverse. The
 * work goes in blocks of 16 x 16 complex elements through a local buffer of 4 KB: two by two
 * elements turn with one permute of 128-bit halves, and the rows of the output leave as
 * whole lines. The stores bypass the cache where the destination is aligned to 32 bytes and
 * the row length is even: the sweep is limited by memory traffic, and a store that bypasses
 * the cache does not first fetch the line that it overwrites. Elsewhere they are ordinary
 * stores, with the same bytes.
 *
 * It is one function over a range of k1, so that the thread pool can share the blocks among
 * the workers: their ranges do not overlap in either direction, and the result equals the
 * serial one bit for bit. A side that is not a power of two leaves blocks of fewer than 16
 * rows or columns, which go element by element.
 *
 * @param p     the plan
 * @param src   the source
 * @param dst   the destination
 * @param bwd   1 for the inverse transpose
 * @param k1lo  the first row of natural order
 * @param k1hi  one past the last
 */
static void _k1fs_transpose_range(const vfft_k1fs_plan_t *p, const vfft_real *src, vfft_real *dst,
                                  int bwd, int k1lo, int k1hi)
{
    const int N1 = p->N1, N2 = p->N2;
#ifdef VFFT_FLOAT
    //! The float library: 4 complex elements in 32 bytes.
    const int stream = (((uintptr_t)dst & 31) == 0) && (((bwd ? N2 : N1) & 3) == 0);
#else
    const int stream = (((uintptr_t)dst & 31) == 0) && (((bwd ? N2 : N1) & 1) == 0);
#endif
    __attribute__((aligned(64))) vfft_real buf[VFFT_K1FS_TB * VFFT_K1FS_TB * 2];
    int k1b, k2b, i, j, q;
    for (k1b = k1lo; k1b < k1hi; k1b += VFFT_K1FS_TB)
        for (k2b = 0; k2b < N2; k2b += VFFT_K1FS_TB)
        {
            const int h = (k1hi - k1b < VFFT_K1FS_TB) ? k1hi - k1b : VFFT_K1FS_TB;
            const int w = (N2 - k2b < VFFT_K1FS_TB) ? N2 - k2b : VFFT_K1FS_TB;
            if (h < VFFT_K1FS_TB || w < VFFT_K1FS_TB)
            {
                _k1fs_transpose_tail(p, src, dst, bwd, k1b, k2b, h, w);
                continue;
            }
            //! Forward: rows of the plane in, rows of the output out.
            if (!bwd)
            {
                for (j = 0; j < VFFT_K1FS_TB; j += 2)
                {
                    const vfft_real *r0 = src + 2 * ((size_t)p->p_of_k1[k1b + j] * (size_t)N2 + (size_t)k2b);
                    const vfft_real *r1 = src + 2 * ((size_t)p->p_of_k1[k1b + j + 1] * (size_t)N2 + (size_t)k2b);
                    for (i = 0; i < VFFT_K1FS_TB; i += 2)
                    {
#ifdef VFFT_FLOAT
                        vfftf__turn2(buf + 2 * (i * VFFT_K1FS_TB + j), buf + 2 * ((i + 1) * VFFT_K1FS_TB + j), r0 + 2 * i, r1 + 2 * i);
#else
                        const __m256d a = _mm256_loadu_pd(r0 + 2 * i), c = _mm256_loadu_pd(r1 + 2 * i);
                        _mm256_store_pd(buf + 2 * (i * VFFT_K1FS_TB + j), _mm256_permute2f128_pd(a, c, 0x20));
                        _mm256_store_pd(buf + 2 * ((i + 1) * VFFT_K1FS_TB + j), _mm256_permute2f128_pd(a, c, 0x31));
#endif
                    }
                }
                for (i = 0; i < VFFT_K1FS_TB; i++)
                {
                    vfft_real *o = dst + 2 * ((size_t)(k2b + i) * (size_t)N1 + (size_t)k1b);
                    const vfft_real *b = buf + 2 * i * VFFT_K1FS_TB;
#ifdef VFFT_FLOAT
                    (void)q;
                    vfftf__copy(o, b, 2 * VFFT_K1FS_TB, stream);
#else
                    if (stream) for (q = 0; q < 2 * VFFT_K1FS_TB; q += 4) _mm256_stream_pd(o + q, _mm256_load_pd(b + q));
                    else        for (q = 0; q < 2 * VFFT_K1FS_TB; q += 4) _mm256_storeu_pd(o + q, _mm256_load_pd(b + q));
#endif
                }
            }
            else
            {
                //! Backward: rows of the output in, rows of the plane out.
                for (i = 0; i < VFFT_K1FS_TB; i += 2)
                {
                    const vfft_real *r0 = src + 2 * ((size_t)(k2b + i) * (size_t)N1 + (size_t)k1b);
                    const vfft_real *r1 = src + 2 * ((size_t)(k2b + i + 1) * (size_t)N1 + (size_t)k1b);
                    for (j = 0; j < VFFT_K1FS_TB; j += 2)
                    {
#ifdef VFFT_FLOAT
                        vfftf__turn2(buf + 2 * (j * VFFT_K1FS_TB + i), buf + 2 * ((j + 1) * VFFT_K1FS_TB + i), r0 + 2 * j, r1 + 2 * j);
#else
                        const __m256d a = _mm256_loadu_pd(r0 + 2 * j), c = _mm256_loadu_pd(r1 + 2 * j);
                        _mm256_store_pd(buf + 2 * (j * VFFT_K1FS_TB + i), _mm256_permute2f128_pd(a, c, 0x20));
                        _mm256_store_pd(buf + 2 * ((j + 1) * VFFT_K1FS_TB + i), _mm256_permute2f128_pd(a, c, 0x31));
#endif
                    }
                }
                for (j = 0; j < VFFT_K1FS_TB; j++)
                {
                    vfft_real *o = dst + 2 * ((size_t)p->p_of_k1[k1b + j] * (size_t)N2 + (size_t)k2b);
                    const vfft_real *b = buf + 2 * j * VFFT_K1FS_TB;
#ifdef VFFT_FLOAT
                    (void)q;
                    vfftf__copy(o, b, 2 * VFFT_K1FS_TB, stream);
#else
                    if (stream) for (q = 0; q < 2 * VFFT_K1FS_TB; q += 4) _mm256_stream_pd(o + q, _mm256_load_pd(b + q));
                    else        for (q = 0; q < 2 * VFFT_K1FS_TB; q += 4) _mm256_storeu_pd(o + q, _mm256_load_pd(b + q));
#endif
                }
            }
        }
    if (stream) _mm_sfence();
}
//! The share of one worker in the transpose.
typedef struct
{
    const vfft_k1fs_plan_t *p;
    const vfft_real *src;
    vfft_real *dst;
    int bwd, k1lo, k1hi;
} _k1fs_tp_arg_t;
//! Runs the share of one worker.
static void _k1fs_tp_tramp(void *v)
{
    const _k1fs_tp_arg_t *a = (const _k1fs_tp_arg_t *)v;
    if (a->k1lo < a->k1hi)
        _k1fs_transpose_range(a->p, a->src, a->dst, a->bwd, a->k1lo, a->k1hi);
}
/*! Transposes the whole plane, in either direction. On several threads, the blocks of 16 rows
 *  are shared evenly among the workers. */
static void _k1fs_transpose(const vfft_k1fs_plan_t *p, const vfft_real *src, vfft_real *dst, int bwd)
{
    const int T = thread_pool_workers_for(p->nthreads);
    if (T <= 1)
    {
        _k1fs_transpose_range(p, src, dst, bwd, 0, p->N1);
        return;
    }
    //! Whole blocks to each worker; the last one also takes the rows past the last whole block.
    {
        _k1fs_tp_arg_t a[THREAD_POOL_MAX_DISPATCH];
        const int nb = p->N1 / VFFT_K1FS_TB;
        int t;
        for (t = 0; t < T; t++)
        {
            a[t].p = p; a[t].src = src; a[t].dst = dst; a[t].bwd = bwd;
            a[t].k1lo = (int)((long)nb * t / T) * VFFT_K1FS_TB;
            a[t].k1hi = (t == T - 1) ? p->N1 : (int)((long)nb * (t + 1) / T) * VFFT_K1FS_TB;
        }
        thread_pool_run(T, _k1fs_tp_tramp, a, sizeof a[0]);
    }
}

/* Form 1, the super-band form. The first stage of its column chain has radix R_0, and the
 * digit of that stage is the lowest digit of the frequency k1. So the R_0 rows that stand
 * N1 / R_0 apart in the plane hold R_0 consecutive frequencies, which are neighbours in a
 * row of the output. The form writes them together, as one run of R_0 elements: it writes
 * natural order in whole vectors, and needs no transpose pass.
 *
 * A super-band is R_0 blocks of wl rows, one block from each of the R_0 parts of the plane;
 * wl is the last radix of the chain. The stages before the last sweep the whole plane. The
 * last stage, the twiddle and the row plans then run on one super-band at a time, in a work
 * buffer of the worker, and the runs of that super-band are stored. */

/*!
 * @brief Stores the runs of R0 rows: for each k2, the elements at k2 of the R0 rows go to R0
 *        consecutive elements of the output.
 *
 * The output is seen as N2 rows of N1 elements, and the run of k2 lies in its row k2. The
 * work goes in blocks of 16 values of k2 through a local buffer: the rows are taken in
 * pairs, two by two elements turn with one permute of 128-bit halves, and each run leaves
 * in whole vectors. The stores bypass the cache where the output is aligned to 32 bytes.
 *
 * @param rows  the R0 rows, of rn complex elements each
 * @param R0    the number of rows: even, at most 16
 * @param rn    the row length, a multiple of 16
 * @param out   the output, in natural order
 * @param N1    the column side: the length of a row of the output
 * @param c0    the first column of the runs
 */
static void _k1fs_run_store(const vfft_real *const *rows, int R0, size_t rn, vfft_real *out, int N1, int c0)
{
    __attribute__((aligned(64))) vfft_real buf[16 * 16 * 2];
    const int stream = (((uintptr_t)out & 31) == 0);
    size_t k2b;
    int m, t, q;
    for (k2b = 0; k2b < rn; k2b += 16)
    {
        for (m = 0; m < R0; m += 2)
        {
            const vfft_real *a0 = rows[m] + 2 * k2b, *a1 = rows[m + 1] + 2 * k2b;
            for (t = 0; t < 16; t += 2)
            {
#ifdef VFFT_FLOAT
                vfftf__turn2(buf + 2 * (t * R0 + m), buf + 2 * ((t + 1) * R0 + m), a0 + 2 * t, a1 + 2 * t);
#else
                const __m256d a = _mm256_loadu_pd(a0 + 2 * t), c = _mm256_loadu_pd(a1 + 2 * t);
                _mm256_store_pd(buf + 2 * (t * R0 + m), _mm256_permute2f128_pd(a, c, 0x20));
                _mm256_store_pd(buf + 2 * ((t + 1) * R0 + m), _mm256_permute2f128_pd(a, c, 0x31));
#endif
            }
        }
        for (t = 0; t < 16; t++)
        {
            vfft_real *o = out + 2 * ((k2b + (size_t)t) * (size_t)N1 + (size_t)c0);
            const vfft_real *b = buf + 2 * t * R0;
#ifdef VFFT_FLOAT
            (void)q;
            vfftf__copy(o, b, 2 * (size_t)R0, stream); //! bypasses the cache where `stream` is set
#else
            if (stream) for (q = 0; q < 2 * R0; q += 4) _mm256_stream_pd(o + q, _mm256_load_pd(b + q));
            else        for (q = 0; q < 2 * R0; q += 4) _mm256_storeu_pd(o + q, _mm256_load_pd(b + q));
#endif
        }
    }
    if (stream) _mm_sfence();
}
/*! The inverse of _k1fs_run_store: reads the runs from an input in natural order into the R0
 *  rows. The rows are in the work buffer of the worker, so the stores are ordinary ones. */
static void _k1fs_run_load(vfft_real *const *rows, int R0, size_t rn, const vfft_real *in, int N1, int c0)
{
    __attribute__((aligned(64))) vfft_real buf[16 * 16 * 2];
    size_t k2b;
    int m, t, q;
    for (k2b = 0; k2b < rn; k2b += 16)
    {
        for (t = 0; t < 16; t += 2)
        {
            const vfft_real *s0 = in + 2 * ((k2b + (size_t)t) * (size_t)N1 + (size_t)c0);
            const vfft_real *s1 = in + 2 * ((k2b + (size_t)t + 1) * (size_t)N1 + (size_t)c0);
            for (m = 0; m < R0; m += 2)
            {
#ifdef VFFT_FLOAT
                vfftf__turn2(buf + 2 * (m * 16 + t), buf + 2 * ((m + 1) * 16 + t), s0 + 2 * m, s1 + 2 * m);
#else
                const __m256d a = _mm256_loadu_pd(s0 + 2 * m), c = _mm256_loadu_pd(s1 + 2 * m);
                _mm256_store_pd(buf + 2 * (m * 16 + t), _mm256_permute2f128_pd(a, c, 0x20));
                _mm256_store_pd(buf + 2 * ((m + 1) * 16 + t), _mm256_permute2f128_pd(a, c, 0x31));
#endif
            }
        }
        for (m = 0; m < R0; m++)
        {
            vfft_real *o = rows[m] + 2 * k2b;
            const vfft_real *b = buf + 2 * m * 16;
#ifdef VFFT_FLOAT
            (void)q;
            vfftf__copy(o, b, 32, 0);
#else
            for (q = 0; q < 32; q += 4) _mm256_storeu_pd(o + q, _mm256_load_pd(b + q));
#endif
        }
    }
}
/*!
 * @brief Runs one super-band forward.
 *
 * Each of its R_0 blocks is copied from the plane into the work buffer of the worker. There
 * the last column stage runs on it, and then the row plans with their twiddles. The runs
 * are then stored to the output.
 *
 * @param p    the plan
 * @param tid  the worker
 * @param j    the super-band
 * @param out  the output, in natural order
 */
static void _k1fs_sb_fwd(const vfft_k1fs_plan_t *p, int tid, int j, vfft_real *out)
{
    const int R0 = p->sbR0, wl = p->sbwl, N1 = p->N1;
    const size_t rn = (size_t)p->N2, bstride = (size_t)N1 / (size_t)R0;
    vfft_real *scr = p->sbscr + (size_t)tid * 2 * (size_t)R0 * (size_t)wl * rn;
    const vfft_real *rows[16];
    int m, i;
    for (m = 0; m < R0; m++)
    {
        const size_t r0 = (size_t)m * bstride + (size_t)j * (size_t)wl;
        vfft_real *blk = scr + 2 * (size_t)m * (size_t)wl * rn;
        memcpy(blk, p->plane + 2 * r0 * rn, 2 * (size_t)wl * rn * sizeof(vfft_real));
        _il2d_col_stages(blk, blk, wl, rn, p->sbnst - 1, p->sbnst, p->sbR, p->sbL, p->sbf, p->sbtf, 0);
        _il2d_rows_exec(p->c2d, tid, VFFT_FORWARD, blk, rn, rn, r0, 1, (size_t)wl);
    }
    for (i = 0; i < wl; i++)
    {
        for (m = 0; m < R0; m++) rows[m] = scr + 2 * ((size_t)m * (size_t)wl + (size_t)i) * rn;
        _k1fs_run_store(rows, R0, rn, out, N1, p->sbK[j * wl + i]);
    }
}
/*! Runs one super-band backward, in the reverse sequence: the runs are loaded from the input,
 *  the row plans run with their conjugated twiddles, then the last column stage, and each
 *  block is copied back to the plane. */
static void _k1fs_sb_bwd(const vfft_k1fs_plan_t *p, int tid, int j, const vfft_real *in)
{
    const int R0 = p->sbR0, wl = p->sbwl, N1 = p->N1;
    const size_t rn = (size_t)p->N2, bstride = (size_t)N1 / (size_t)R0;
    vfft_real *scr = p->sbscr + (size_t)tid * 2 * (size_t)R0 * (size_t)wl * rn;
    vfft_real *rows[16];
    int m, i;
    for (i = 0; i < wl; i++)
    {
        for (m = 0; m < R0; m++) rows[m] = scr + 2 * ((size_t)m * (size_t)wl + (size_t)i) * rn;
        _k1fs_run_load(rows, R0, rn, in, N1, p->sbK[j * wl + i]);
    }
    for (m = 0; m < R0; m++)
    {
        const size_t r0 = (size_t)m * bstride + (size_t)j * (size_t)wl;
        vfft_real *blk = scr + 2 * (size_t)m * (size_t)wl * rn;
        _il2d_rows_exec(p->c2d, tid, VFFT_BACKWARD, blk, rn, rn, r0, 1, (size_t)wl);
        _il2d_col_stages(blk, blk, wl, rn, p->sbnst - 1, p->sbnst, p->sbR, p->sbL, p->sbb, p->sbtb, 1);
        memcpy(p->plane + 2 * r0 * rn, blk, 2 * (size_t)wl * rn * sizeof(vfft_real));
    }
}
//! The share of one worker: the super-bands lo to hi, in one direction.
typedef struct { const vfft_k1fs_plan_t *p; int dir, tid, lo, hi; vfft_real *out; const vfft_real *in; } _k1fs_sb_arg_t;
//! Runs the share of one worker.
static void _k1fs_sb_tramp(void *v)
{
    const _k1fs_sb_arg_t *a = (const _k1fs_sb_arg_t *)v;
    int j;
    for (j = a->lo; j < a->hi; j++)
        if (a->dir == VFFT_FORWARD) _k1fs_sb_fwd(a->p, a->tid, j, a->out);
        else _k1fs_sb_bwd(a->p, a->tid, j, a->in);
}
/*! Runs all the super-bands, shared among at most T workers. A worker reads and writes only
 *  its own super-bands and its own work buffer. */
static void _k1fs_sb_phase(const vfft_k1fs_plan_t *p, vfft_dir_t dir, const vfft_real *in, vfft_real *out, int T)
{
    _k1fs_sb_arg_t a[THREAD_POOL_MAX_DISPATCH];
    const int Ts = p->nsb < T ? p->nsb : T;
    int t;
    if (Ts < 2)
    {
        a[0].p = p; a[0].dir = dir; a[0].tid = 0; a[0].lo = 0; a[0].hi = p->nsb; a[0].out = out; a[0].in = in;
        _k1fs_sb_tramp(&a[0]);
        return;
    }
    for (t = 0; t < Ts; t++)
    {
        a[t].p = p; a[t].dir = dir; a[t].tid = t; a[t].out = out; a[t].in = in;
        a[t].lo = (int)((long)p->nsb * t / Ts);
        a[t].hi = (int)((long)p->nsb * (t + 1) / Ts);
    }
    thread_pool_run(Ts, _k1fs_sb_tramp, a, sizeof a[0]);
}
/*!
 * @brief Runs form 1 in either direction.
 *
 * Forward: the column stages before the last, each over the whole plane, on several threads
 * where the stage allows it; then the super-bands. Backward: the super-bands first, then
 * those stages in reverse, and the last of them writes the destination.
 *
 * In place needs one work plane and no copy. Forward, stage 0 reads the caller's array whole
 * into the plane before any run is stored into it. Backward, every run is read from the
 * array before stage 0 writes it.
 *
 * @param p     the plan
 * @param dir   the direction
 * @param zin   the input
 * @param zout  the output; equal to zin in place
 */
static void _k1fs_sb_execute(const vfft_k1fs_plan_t *p, vfft_dir_t dir, const vfft_real *zin, vfft_real *zout)
{
    const int N1 = p->N1, nst = p->sbnst;
    const size_t rn = (size_t)p->N2;
    int T = thread_pool_workers_for(p->nthreads);
    int s;
    //! Each worker past the first needs a copy of the row plan of the child.
    if (T - 1 > p->c2d->il2d_roww_n) T = p->c2d->il2d_roww_n + 1;
    if (dir == VFFT_FORWARD)
    {
        for (s = 0; s < nst - 1; s++)
        {
            const vfft_real *src = (s == 0) ? zin : p->plane;
            if (T < 2 || !_il2d_stage_digits_mt(src, p->plane, N1, rn, rn, p->sbR[s], p->sbL[s], p->sbf[s], p->sbtf[s], T))
                _il2d_col_stages(src, p->plane, N1, rn, s, s + 1, p->sbR, p->sbL, p->sbf, p->sbtf, 0);
        }
        _k1fs_sb_phase(p, dir, NULL, zout, T);
        return;
    }
    _k1fs_sb_phase(p, dir, zin, NULL, T);
    for (s = nst - 2; s >= 0; s--)
    {
        vfft_real *dst = (s == 0) ? zout : p->plane;
        if (T < 2 || !_il2d_stage_digits_mt(p->plane, dst, N1, rn, rn, p->sbR[s], p->sbL[s], p->sbb[s], p->sbtb[s], T))
            _il2d_col_stages(p->plane, dst, N1, rn, s, s + 1, p->sbR, p->sbL, p->sbb, p->sbtb, 0);
    }
}
/*! Tells whether form 1 is a candidate for N with the row side N2. The form saves the
 *  transpose pass, which pays only where the plane does not fit in the last-level cache; the
 *  size of that cache is read from the CPU, and a CPU with no L3 admits the form for every
 *  size. The stores of its runs also need a row side that is a multiple of 16. */
static int _k1fs_sb_admit(int N, int N2)
{
    return (N2 % 16) == 0 && vfft_policy_exceeds_l3((long)N * VFFT_CX_BYTES);
}
/*!
 * @brief Lists the column chains of N1 that form 1 can race.
 *
 * They are the chains of the lister of the 2D engine with at least two stages, a first radix
 * that is even and from 4 to 16 (the rows of a run are taken in pairs, at most 16 of them),
 * and a last radix from 4 to 32 (the rows of a block).
 *
 * @param N1     the column side
 * @param out    receives the chains
 * @param lens   receives their numbers of stages
 * @param max    the room in out and lens
 * @param tight  1 for the short list: a first radix of 8, a last radix of 8 or 16, and at
 *               most three stages
 * @return how many chains were written
 */
static int _k1fs_sb_chains(int N1, int (*out)[8], int *lens, int max, int tight)
{
    int cand[VFFT_IL2D_POOL_MAX][8], cl[VFFT_IL2D_POOL_MAX], cur[8], nc = 0, dropped = 0, k, n = 0;
    _il2d_enum_rec(N1, 0, cur, cand, cl, &nc, &dropped);
    for (k = 0; k < nc && n < max; k++)
    {
        const int R0 = cand[k][0], Rl = cand[k][cl[k] - 1];
        if (cl[k] < 2 || R0 < 4 || R0 > 16 || (R0 & 1) || Rl < 4 || Rl > 32) continue;
        if (tight && (R0 != 8 || (Rl != 8 && Rl != 16) || cl[k] > 3)) continue;
        memcpy(out[n], cand[k], 8 * sizeof(int));
        lens[n] = cl[k];
        n++;
    }
    return n;
}

/*!
 * @brief Runs the four-step: both directions, both placements (zin equal to zout in place),
 *        both orders.
 *
 * Scrambled order is the child alone. Natural order with form 0 goes through the work plane
 * for either placement. Forward, the child runs from the input into the plane, and the
 * transpose writes the output. Backward, the inverse transpose runs from the input into the
 * plane, and the child writes the output. In place, each pass has read the caller's array
 * whole before the next one writes it.
 *
 * @param p     the plan
 * @param dir   the direction
 * @param zin   the input
 * @param zout  the output
 */
static void vfft_k1fs_execute(const vfft_k1fs_plan_t *p, vfft_dir_t dir, const vfft_real *zin, vfft_real *zout)
{
    if (p->scr)
    {
        _vfft_exec6((vfft_plan)p->c2d, dir, (vfft_real *)zin, NULL, zout, NULL);
        return;
    }
    if (p->form == 1)
    {
        _k1fs_sb_execute(p, dir, zin, zout);
        return;
    }
    if (dir == VFFT_FORWARD)
    {
        _vfft_exec6((vfft_plan)p->c2d, dir, (vfft_real *)zin, NULL, p->plane, NULL);
        _k1fs_transpose(p, p->plane, zout, 0);
        return;
    }
    _k1fs_transpose(p, zin, p->plane, 1);
    _vfft_exec6((vfft_plan)p->c2d, dir, p->plane, NULL, zout, NULL);
}
//! The two directions as separate functions.
static inline void vfft_k1fs_execute_fwd(const vfft_k1fs_plan_t *p, const vfft_real *zin, vfft_real *zout)
{ vfft_k1fs_execute(p, VFFT_FORWARD, zin, zout); }
static inline void vfft_k1fs_execute_bwd(const vfft_k1fs_plan_t *p, const vfft_real *zin, vfft_real *zout)
{ vfft_k1fs_execute(p, VFFT_BACKWARD, zin, zout); }

#endif // VFFT_OOP_K1_FOURSTEP_H
