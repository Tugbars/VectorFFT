/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/*!
 * @file il_rader_stage.h
 * @brief The Rader stage of the flat chain: a prime radix above the kernels, run as a Rader
 *        convolution over the columns of the stage.
 *
 * The stage. Stage s of the flat chain computes transforms of p points on nb blocks of D
 * columns. Element (b, l, c) is at b x L + l x D + c, where L = p x D is the span of a block,
 * and leg l of block b takes the twiddle w_M^(l Q_b) on the way in (M = N / D, and Q_b is
 * the natural index of the block; stage 0 has no twiddle). A block is then a plane of p
 * rows of D complex elements, and Rader's method over its columns is arithmetic on whole
 * rows:
 * @verbatim
 *   y_l      = x_l w^(l Q)             y_0 = x_0
 *   X_0      = the sum of the y_l
 *   a_q      = y_(g^q)                 q = 0 .. p - 2
 *   b_q      = (a * kernel)_q          the cyclic convolution of length p - 1
 *   X_(g^-q) = x_0 + b_q
 * @endverbatim
 * g is a primitive root modulo p. No column is handled by itself, and no data is turned.
 *
 * The convolution is an inner chain of length p - 1 that runs forward down the rows, in
 * place in the work buffer of a window, with the column kernels, the tables and the loop of
 * il/rank2/il2d_cols.h; then a multiply of each row by one value of the kernel; then the
 * chain backward. The kernel is the forward chain of w^(g^-q), with the factor 1 / (p - 1)
 * in it, in the order in which the chain leaves its output. The sequences of g and the
 * kernel are those that il/rank1/il_prime.h builds for Rader's method over a whole length.
 *
 * The execute works on windows of W columns. The gather copies the rows g^q of the window
 * into the work buffer, with their twiddles where the stage has twiddles, and sums the row
 * of X_0. The two passes of the chain and the multiply run in the buffer. The scatter adds
 * x_0 and writes the rows g^-q; on the last stage it writes them to their natural
 * positions. The data is read once and written once, and the buffer stays in the cache. A
 * window is also the unit of the threaded form: each worker gets a range of columns and a
 * work buffer of its own. In place is safe: the rows of a window are read whole before any
 * of them is written.
 *
 * The inner chain. p - 1 is factored over the column kernels: t2c for every stage but the
 * last, and n1c for the last. Where p - 1 has a prime factor above the kernels itself, that
 * prime takes stage 0 of the inner chain as a Rader stage of its own, over the work buffer.
 * That goes one level deep: the inner chain of the nested stage must factor over the
 * kernels. A create picks the chain by rule, and never one that starts with radix 64
 * (_ilrd_unlead64). The planner measures the chains and the widths of the window
 * (vfft_ilrd_race), and a replay builds the recorded ones (vfft_ilrd_set_inner).
 *
 * Backward, in natural order, the stage is the same with the conjugated kernel, the two
 * sequences of g exchanged and the twiddles conjugated, as in _ilprime_exec_rader. The
 * backward transform of scrambled order has no Rader stage: a chain with one has
 * scr_ok = 0.
 *
 * vfft.c includes this file after il/rank2/il2d_cols.h and il/rank1/il_flatdit.h. The flat
 * chain reaches it through the function pointers that the end of this file sets, so a
 * translation unit without this file builds no Rader stage.
 */
#ifndef VFFT_IL_RADER_STAGE_H
#define VFFT_IL_RADER_STAGE_H

#include <stdlib.h>
#include <string.h>
#include "numtheory.h" // vfft_is_prime, vfft_powmod, vfft_primitive_root
#include "dft_ld.h"    // the Rader kernel in extended precision

#define VFFT_ILRD_POOL_MAX 47 //!< the largest radix with kernels: a prime above it is a Rader stage
#define VFFT_ILRD_MAX_NST 8
#define VFFT_ILRD_MAX_SLOTS 64     //!< work buffers: the calling thread and the workers
#define VFFT_ILRD_SCR_COMPLEX 4096 //!< a work buffer holds (p - 1) x W complex elements at most
#define VFFT_ILRD_W_MAX 64
#define VFFT_ILRD_W_MIN 2

/*! What a column chain of the 2D engine holds in the place of the table of its stage 0, where
 *  that stage is a Rader stage: the stage, and a direction. It is allocated and freed with
 *  the tables of the chain, and does not own the stage. */
typedef struct { struct vfft_ilrd_s *rd; int bwd; } _ilrd_ctab_t;

//! A Rader stage.
typedef struct vfft_ilrd_s {
    int p;                    //!< the prime radix
    size_t D, L, nb, ncol;    //!< leg distance, block span (p x D), blocks, columns (nb x D)
    int last;                 //!< 1 for the last stage: the output goes to the natural positions
    const size_t *natbase;    //!< last stage: from a block to its natural position
    size_t nstride;           //!< last stage: the distance between the legs of the output, N / p
    int *gpow, *ginvpow;      //!< g^q and g^(-q) modulo p, for q below p - 1
    vfft_real *omf, *omb;     //!< the kernels of length p - 1, forward and backward
    vfft_real *twf, *twb;     //!< the twiddles, forward and conjugated; NULL on stage 0
    /*! How the twiddles apply. 0: none. 1: the twiddle of the flat chain, on the way in, one
     *  set for each block. 2: the twiddle of stage 0 of a column chain that runs from the
     *  input side, one set for each group of twrun columns (set d = c / twrun): on the way
     *  out forward, and conjugated on the way in backward. A nested Rader stage has mode 2. */
    int twmode;
    /*! Mode 2: the forward takes its twiddle on the way in too. Set for stage 0 of the natural
     *  column pass of a lane-major batch (_lmtx_stage in il/rank1/lm_batch_il.h), which runs
     *  its stages in reverse, stage 0 last. */
    int fwdpre;
    size_t twrun;
    //! The inner chain of length p - 1: its radices, spans, kernels and tables.
    int nst, Rs[VFFT_ILRD_MAX_NST], Ls[VFFT_ILRD_MAX_NST];
    vfft_il2p_fn ff[VFFT_ILRD_MAX_NST], fb[VFFT_ILRD_MAX_NST];
    vfft_real *tf[VFFT_ILRD_MAX_NST], *tb[VFFT_ILRD_MAX_NST];
    struct vfft_ilrd_s *nest; //!< the nested Rader stage, where Rs[0] is one; else NULL
    size_t W;                 //!< the width of a window, in columns
    vfft_real *scr[VFFT_ILRD_MAX_SLOTS];
    int nslot;
    /*! As stage 0 of a column chain of the 2D engine: the number of digits of the stage,
     *  N1 / p. The legs of digit d are the rows l x Dp + d. */
    size_t Dp;
} vfft_ilrd_t;

/* The rows of a window: n complex elements.
 *
 * The gather writes a row into the work buffer and reads it back at once, to add it to the
 * sum of the rows. A processor passes a value that is still on its way to the cache to a read
 * that follows only where one write holds the whole read. A read that spans two writes
 * waits until both have reached the cache, and that wait is longer than the work on the
 * row. So the functions that write such a row (_ilrd_row_copy, _ilrd_row_cmul) and the one
 * that reads it back (_ilrd_row_add) move the same fixed pieces: two complex values at a
 * time, and a last odd one as one piece. memcpy does not keep to pieces (it cuts by the
 * length), and a loop over single values is the compiler's to cut, so neither writes these
 * rows.
 *
 * The sum of the scatter (_ilrd_row_sum) is not written that way: it leaves a last odd value
 * to a plain loop. It writes a row of the output, and the twiddle that may read that row
 * back reads whole vectors and then single values, each within one write however the loop
 * is cut. A fixed step for the odd value is not free there: with it the compiler stores a
 * field of the run to the stack in every row of the scatter, and on threads the pass then
 * runs up to two times slower on most plans. (With the fields of the run held in local
 * variables it does not.) */
//! Adds the row src to the row dst, in the pieces of the gather.
static inline void _ilrd_row_add(vfft_real *dst, const vfft_real *src, size_t n)
{
    size_t k = 0;
    const size_t n2 = 2 * n;
#if defined(__AVX2__)
    for (; k + 4 <= n2; k += 4)
        _mm256_storeu_pd(dst + k, _mm256_add_pd(_mm256_loadu_pd(dst + k), _mm256_loadu_pd(src + k)));
    if (k < n2) {
        _mm_storeu_pd(dst + k, _mm_add_pd(_mm_loadu_pd(dst + k), _mm_loadu_pd(src + k)));
        k += 2;
    }
#endif
    for (; k < n2; k++) dst[k] += src[k];
}
//! Stores the sum of the rows a and b in dst: the scatter's, with a plain loop for a last odd value.
static inline void _ilrd_row_sum(vfft_real *dst, const vfft_real *a, const vfft_real *b, size_t n)
{
    size_t k = 0;
    const size_t n2 = 2 * n;
#if defined(__AVX2__)
    for (; k + 4 <= n2; k += 4)
        _mm256_storeu_pd(dst + k, _mm256_add_pd(_mm256_loadu_pd(a + k), _mm256_loadu_pd(b + k)));
#endif
    for (; k < n2; k++) dst[k] = a[k] + b[k];
}
//! Copies the row src to the row dst, in the pieces of the gather.
static inline void _ilrd_row_copy(vfft_real *dst, const vfft_real *src, size_t n)
{
    size_t k = 0;
    const size_t n2 = 2 * n;
#if defined(__AVX2__)
    for (; k + 4 <= n2; k += 4) _mm256_storeu_pd(dst + k, _mm256_loadu_pd(src + k));
    if (k < n2) {
        _mm_storeu_pd(dst + k, _mm_loadu_pd(src + k));
        k += 2;
    }
#endif
    for (; k < n2; k++) dst[k] = src[k];
}
/*! Stores in dst the row src times the complex value (cr, ci). The whole vectors are those
 *  of _il2d_row_cmul; a last odd value is computed as one of its vectors computes it,
 *  (sr cr - si ci, si cr + sr ci), and stored as one piece. */
static inline void _ilrd_row_cmul(vfft_real *dst, const vfft_real *src, vfft_real cr, vfft_real ci, size_t n)
{
#if defined(__AVX2__)
    const size_t ne = n & ~(size_t)1;
    _il2d_row_cmul(dst, src, cr, ci, ne);
    if (n & 1) {
        const __m128d v = _mm_loadu_pd(src + 2 * ne);
        const __m128d t = _mm_mul_pd(_mm_xor_pd(_mm_permute_pd(v, 1), _mm_set_pd(0.0, -0.0)), _mm_set1_pd(ci));
        _mm_storeu_pd(dst + 2 * ne, _mm_fmadd_pd(v, _mm_set1_pd(cr), t));
    }
#else
    _il2d_row_cmul(dst, src, cr, ci, n);
#endif
}

/*! Tells whether r is one of the radices that an inner chain takes as its last stage by
 *  itself, with the column kernel n1c of il/rank2/il2d_cols.h in both directions. */
static int _ilrd_closing_ok(int r)
{
    static const int C[] = { 26, 22, 14, 12, 10, 6, 2 };
    size_t i;
    for (i = 0; i < sizeof C / sizeof C[0]; i++)
        if (C[i] == r) return vfft_il2p_n1c_fn(r, 0) && vfft_il2p_n1c_fn(r, 1);
    return 0;
}
//! Returns the largest prime factor of n.
static int _ilrd_largest_prime_factor(int n)
{
    int p = 2, m = 1;
    while ((long long)p * p <= n) {
        while (n % p == 0) { m = p; n /= p; }
        p++;
    }
    return n > 1 ? n : m;
}
/*!
 * @brief Reorders an inner chain so that it does not start with radix 64.
 *
 * The kernel of radix 64 spills registers as the first stage of an inner chain. And a
 * stored chain whose first radix is above VFFT_ILRD_POOL_MAX is read as a nested prime
 * (_ilrd_build_inner), so a chain that starts with 64 could not be built again from its
 * row. A chain that starts with 64 moves its first other radix to stage 0, and the 64s
 * before it one stage on: the same radices and the same number of stages (64.64.3 becomes
 * 3.64.64, and 64.32.9 becomes 32.64.9).
 *
 * @param Rs  the chain; reordered in place
 * @param n   its number of stages
 * @return 1 when the chain does not start with 64, as given or reordered; 0 when it cannot
 *         be reordered, and is left as it was: the radix that would come first has no
 *         kernel for a stage before the last, or the 64 would become the last stage
 *         without its n1c kernel
 */
static int _ilrd_unlead64(int *Rs, int n)
{
    int j = 1, k, r;
    if (n < 1) return 0;
    if (Rs[0] != 64) return 1;
    while (j < n && Rs[j] == 64) j++;
    if (j == n) return 0;
    r = Rs[j];
    if (!vfft_il2p_t2c_fn(r, 0) || !vfft_il2p_t2c_fn(r, 1)) return 0;
    if (j == n - 1 && (!vfft_il2p_n1c_fn(64, 0) || !vfft_il2p_n1c_fn(64, 1))) return 0;
    for (k = j; k > 0; k--) Rs[k] = Rs[k - 1];
    Rs[0] = r;
    return 1;
}
/*! Picks the stages from stage n on, by rule: the radix that takes the rest as the last
 *  stage, where there is one; else the largest radix that has its kernels in both
 *  directions. bar64 keeps 64 out of stage 0. Returns the number of stages, or 0 when the
 *  rest does not factor over the kernels. */
static int _ilrd_pick_greedy(int rem, int *Rs, int n, int bar64)
{
    static const int POOL[] = { 64, 32, 16, 8, 4, 47, 43, 41, 37, 31, 29, 27, 25, 23, 21, 19, 17, 15, 13, 11, 9, 7, 5, 3 };
    const int npool = (int)(sizeof POOL / sizeof POOL[0]);
    int i;
    while (rem > 1 && n < VFFT_ILRD_MAX_NST) {
        int hit = 0;
        if (_ilrd_closing_ok(rem)) { Rs[n++] = rem; rem = 1; break; }
        for (i = 0; i < npool; i++) {
            const int r = POOL[i];
            if (rem % r || (bar64 && n == 0 && r == 64)) continue;
            if (rem == r) {
                if (!vfft_il2p_n1c_fn(r, 0) || !vfft_il2p_n1c_fn(r, 1)) continue;
            } else if (!vfft_il2p_t2c_fn(r, 0) || !vfft_il2p_t2c_fn(r, 1)) continue;
            Rs[n++] = r; rem /= r; hit = 1; break;
        }
        if (!hit) break;
    }
    return rem == 1 ? n : 0;
}
/*! Picks the inner chain for the length M = p - 1, by rule, and never one that starts with
 *  64: the pick reordered (_ilrd_unlead64), or, where that cannot be, the pick again with 64
 *  kept out of stage 0. *nestp receives the prime that takes stage 0 as a nested Rader
 *  stage, or 0. Returns 0 when M has no chain. */
static int _ilrd_pick_chain(int M, int *Rs, int *nst, int *nestp)
{
    int n = 0, q;
    *nestp = 0;
    if (M < 2) return 0;
    q = _ilrd_largest_prime_factor(M);
    if (q > VFFT_ILRD_POOL_MAX) { //! a nested Rader stage takes stage 0
        if (!vfft_is_prime(q)) return 0;
        Rs[n++] = q; *nestp = q;
    }
    n = _ilrd_pick_greedy(*nestp ? M / q : M, Rs, n, 0);
    if (n >= 1 && !_ilrd_unlead64(Rs, n))
        n = _ilrd_pick_greedy(M, Rs, 0, 1);
    if (n < 1) return 0;
    *nst = n;
    return 1;
}

//! Destroys a Rader stage, with its nested stage.
static void _ilrd_free(vfft_ilrd_t *rd)
{
    int i;
    if (!rd) return;
    if (rd->nest) _ilrd_free(rd->nest);
    free(rd->gpow); free(rd->ginvpow);
    vfft_aligned_free(rd->omf); vfft_aligned_free(rd->omb);
    vfft_aligned_free(rd->twf); vfft_aligned_free(rd->twb);
    for (i = 0; i < VFFT_ILRD_MAX_NST; i++) { vfft_aligned_free(rd->tf[i]); vfft_aligned_free(rd->tb[i]); }
    for (i = 0; i < VFFT_ILRD_MAX_SLOTS; i++) vfft_aligned_free(rd->scr[i]);
    free(rd);
}

//! Returns the size of a work buffer, in real values.
static size_t _ilrd_scr_doubles(const vfft_ilrd_t *rd)
{
    return 2 * ((size_t)(rd->p - 1) + 2) * rd->W; //! the rows of the convolution, x_0, and the sum
}
/*! Allocates the work buffer k of a stage, and of its nested stage, on first use. Returns 1,
 *  or 0 on failure. */
static int _ilrd_slot(vfft_ilrd_t *rd, int k)
{
    if (k < 0 || k >= VFFT_ILRD_MAX_SLOTS) return 0;
    if (!rd->scr[k]) {
        rd->scr[k] = (vfft_real *)vfft_aligned_alloc(_ilrd_scr_doubles(rd) * sizeof(vfft_real));
        if (!rd->scr[k]) return 0;
        memset(rd->scr[k], 0, _ilrd_scr_doubles(rd) * sizeof(vfft_real));
        if (k + 1 > rd->nslot) rd->nslot = k + 1;
    }
    return rd->nest ? _ilrd_slot(rd->nest, k) : 1;
}

static void _ilrd_window(const vfft_ilrd_t *rd, const vfft_real *src, vfft_real *dst,
                         size_t c0, size_t c1, int bwd, int slot);
static void _ilrd_nest_live(const vfft_ilrd_t *ne, vfft_real *sc, size_t rn, size_t w, int bwd, int slot);

/*! Runs the inner chain over the rows of a work buffer, forward or in reverse. A row holds rn
 *  elements, of which the first w are in use. A nested Rader stage is stage 0 of the chain. */
static void _ilrd_inner_run(const vfft_ilrd_t *rd, vfft_real *sc, size_t rn, size_t w, int reverse, int slot)
{
    const int M = rd->p - 1;
    int si;
    for (si = 0; si < rd->nst; si++) {
        const int s = reverse ? rd->nst - 1 - si : si;
        const int R = rd->Rs[s], D = rd->Ls[s] / R;
        int b;
        if (s == 0 && rd->nest) {
            /* The nested Rader stage. Its columns are the digits of this buffer, M / q of
             * them, times the rn elements of a row: column d x rn + l. Only the w elements
             * in use of each digit run (_ilrd_nest_live). */
            _ilrd_nest_live(rd->nest, sc, rn, w, reverse, slot);
            continue;
        }
        for (b = 0; b < M / rd->Ls[s]; b++) {
            const size_t off = 2 * (size_t)b * (size_t)rd->Ls[s] * rn;
            const vfft_il2p_fn fn = reverse ? rd->fb[s] : rd->ff[s];
            const vfft_real *tab = reverse ? rd->tb[s] : rd->tf[s];
            if (D == 1) fn(sc + off, NULL, sc + off, NULL, NULL, NULL, rn, 0, rn, 0, w);
            else fn(sc + off, NULL, sc + off, NULL, tab, NULL, (size_t)D * rn, rn, (size_t)D * rn, (size_t)D, w);
        }
    }
}

/*! One window, as a list of runs. A run is n adjacent columns that share one source (row 0 of
 *  its first column, with the legs ss apart), one destination (legs ds apart) and one set of
 *  twiddles gi (p complex values, or NULL). The columns of the runs fill the W columns of
 *  the window in sequence. They are gathered side by side into the work buffer; the inner
 *  chain and the multiply then run once over all of them; and the scatter returns each run
 *  to its own rows. The windows of the flat chain, and those of a column chain of the 2D
 *  engine, are both lists of runs. */
typedef struct { const vfft_real *s0; vfft_real *d0; size_t ss, ds, n; const vfft_real *gi; } _ilrd_run_t;
//! Runs Rader's method on one window, given as a list of runs.
static void _ilrd_window_runs(const vfft_ilrd_t *rd, const _ilrd_run_t *runs, int nr, int bwd, int slot)
{
    const int p = rd->p, M = p - 1;
    const int *gat = bwd ? rd->ginvpow : rd->gpow, *sct = bwd ? rd->gpow : rd->ginvpow;
    const vfft_real *om = bwd ? rd->omb : rd->omf;
    //! Whether the twiddle applies on the way in (pre) or on the way out (post).
    const int pre = (rd->twmode == 1) || (rd->twmode == 2 && (bwd || rd->fwdpre));
    const int post = (rd->twmode == 2 && !bwd && !rd->fwdpre);
    const size_t W = rd->W;
    vfft_real *sc = rd->scr[slot], *x0 = sc + 2 * (size_t)M * W, *dc = x0 + 2 * W;
    size_t o = 0, w = 0;
    int r, q;
    (void)p;
    for (r = 0; r < nr; r++) w += runs[r].n;
    if (!w) return;
    //! The gather, run by run: the row x_0, the rows g^q with their twiddles, and the sum.
    for (r = 0, o = 0; r < nr; o += runs[r].n, r++) {
        const _ilrd_run_t *u = &runs[r];
        _ilrd_row_copy(x0 + 2 * o, u->s0, u->n);
        _ilrd_row_copy(dc + 2 * o, u->s0, u->n);
        for (q = 0; q < M; q++) {
            const int l = gat[q];
            const vfft_real *row = u->s0 + 2 * (size_t)l * u->ss;
            vfft_real *d = sc + 2 * ((size_t)q * W + o);
            //! The row goes into the buffer in the pieces in which the sum reads it back.
            if (pre && u->gi) _ilrd_row_cmul(d, row, u->gi[2 * l], u->gi[2 * l + 1], u->n);
            else _ilrd_row_copy(d, row, u->n);
            _ilrd_row_add(dc + 2 * o, d, u->n);
        }
    }
    _ilrd_inner_run(rd, sc, W, w, 0, slot);
    for (q = 0; q < M; q++)
        _il2d_row_cmul(sc + 2 * (size_t)q * W, sc + 2 * (size_t)q * W, om[2 * q], om[2 * q + 1], w);
    _ilrd_inner_run(rd, sc, W, w, 1, slot);
    //! The scatter, run by run: the sum to row 0, and x_0 + b_q to the rows g^-q.
    for (r = 0, o = 0; r < nr; o += runs[r].n, r++) {
        const _ilrd_run_t *u = &runs[r];
        memcpy(u->d0, dc + 2 * o, 2 * u->n * sizeof(vfft_real));
        for (q = 0; q < M; q++) {
            vfft_real *orow = u->d0 + 2 * (size_t)sct[q] * u->ds;
            _ilrd_row_sum(orow, x0 + 2 * o, sc + 2 * ((size_t)q * W + o), u->n);
            if (post && u->gi) _il2d_row_cmul(orow, orow, u->gi[2 * sct[q]], u->gi[2 * sct[q] + 1], u->n);
        }
    }
}

/*! Runs the columns c0 to c1 of a stage of the flat chain as one window, from src to dst,
 *  which may be the same. A run is the columns of one block; where the twiddles go by groups
 *  of columns (mode 2), it is the columns of one group. */
static void _ilrd_window(const vfft_ilrd_t *rd, const vfft_real *src, vfft_real *dst,
                         size_t c0, size_t c1, int bwd, int slot)
{
    const int p = rd->p;
    const vfft_real *tw = bwd ? rd->twb : rd->twf;
    const size_t D = rd->D, L = rd->L;
    const size_t grp = (rd->twmode == 2 && rd->twrun) ? rd->twrun : 0;
    _ilrd_run_t runs[VFFT_ILRD_W_MAX + 2];
    int nr = 0;
    size_t k;
    if (c1 <= c0) return;
    for (k = c0; k < c1;) {
        const size_t b = k / D;
        size_t cb = ((b + 1) * D < c1) ? (b + 1) * D : c1;
        const size_t c = k - b * D;
        if (grp) { const size_t ge = (k / grp + 1) * grp; if (ge < cb) cb = ge; }
        runs[nr].s0 = src + 2 * (b * L + c);
        runs[nr].ss = D;
        runs[nr].d0 = rd->last ? dst + 2 * (rd->natbase[b] + c) : dst + 2 * (b * L + c);
        runs[nr].ds = rd->last ? rd->nstride : D;
        runs[nr].n = cb - k;
        runs[nr].gi = 0;
        if (tw && rd->twmode == 1) runs[nr].gi = tw + 2 * (size_t)p * b;
        else if (tw && grp) runs[nr].gi = tw + 2 * (size_t)p * (k / grp);
        nr++;
        k = cb;
        if (nr == VFFT_ILRD_W_MAX + 1) { _ilrd_window_runs(rd, runs, nr, bwd, slot); nr = 0; }
    }
    if (nr) _ilrd_window_runs(rd, runs, nr, bwd, slot);
}

/*! Runs a nested Rader stage over the columns in use of a work buffer. Its columns are the
 *  M / q digits of the outer buffer times the rn elements of a row: column d x rn + l, with
 *  the legs (M / q) x rn apart, and the twiddle set d. An outer window that uses w < rn
 *  elements runs the nested stage over those only, digit by digit, packed into windows of
 *  the nested stage as _ilrd_window packs a range of columns. At w = rn these are the same
 *  runs and windows as for the whole range. The elements past w are never read back, and a
 *  threaded column pass gives each worker a few columns of a wide row: to run the others too
 *  would cost several times the work. */
static void _ilrd_nest_live(const vfft_ilrd_t *ne, vfft_real *sc, size_t rn, size_t w, int bwd, int slot)
{
    const vfft_real *tw = bwd ? ne->twb : ne->twf;
    const size_t grp = (ne->twmode == 2 && ne->twrun) ? ne->twrun : 0;
    const size_t nd = rn ? ne->ncol / rn : 0;
    _ilrd_run_t runs[VFFT_ILRD_W_MAX + 2];
    int nr = 0;
    size_t acc = 0, d, k;
    if (!w || !nd) return;
    if (w > rn) w = rn;
    for (d = 0; d < nd; d++)
        for (k = 0; k < w;) {
            const size_t c = d * rn + k;
            size_t n = w - k;
            if (n > ne->W - acc) n = ne->W - acc;
            if (grp) { const size_t ge = (c / grp + 1) * grp - c; if (ge < n) n = ge; }
            runs[nr].s0 = sc + 2 * c;
            runs[nr].ss = ne->D;
            runs[nr].d0 = sc + 2 * c;
            runs[nr].ds = ne->D;
            runs[nr].n = n;
            runs[nr].gi = 0;
            if (tw && ne->twmode == 1) runs[nr].gi = tw; //! one block: set 0
            else if (tw && grp) runs[nr].gi = tw + 2 * (size_t)ne->p * (c / grp);
            nr++; acc += n; k += n;
            if (acc == ne->W || nr == VFFT_ILRD_W_MAX + 1) { _ilrd_window_runs(ne, runs, nr, bwd, slot); nr = 0; acc = 0; }
        }
    if (nr) _ilrd_window_runs(ne, runs, nr, bwd, slot);
}

/*! Builds the twiddles of mode 2, those of stage 0 of a column chain that runs from the input
 *  side: for set d (the group of columns d = c / twrun, d below Dp) and leg l, the value
 *  w_span^(l d), as (cos, -sin) forward, and its conjugate. Returns 0 on failure. */
static int _ilrd_dif_tw(vfft_ilrd_t *rd, int span, size_t Dp, size_t twrun)
{
    size_t d;
    int l;
    const size_t P = (size_t)rd->p;
    rd->twf = (vfft_real *)vfft_aligned_alloc(2 * Dp * P * sizeof(vfft_real));
    rd->twb = (vfft_real *)vfft_aligned_alloc(2 * Dp * P * sizeof(vfft_real));
    if (!rd->twf || !rd->twb) return 0;
    for (d = 0; d < Dp; d++)
        for (l = 0; l < rd->p; l++) {
            double c, sn;
            vfft_cs2pi_exact((long long)(((size_t)l * d) % (size_t)span), (long long)span, &c, &sn);
            rd->twf[2 * (d * P + (size_t)l)] = c;  rd->twf[2 * (d * P + (size_t)l) + 1] = -sn;
            rd->twb[2 * (d * P + (size_t)l)] = c;  rd->twb[2 * (d * P + (size_t)l) + 1] = sn;
        }
    rd->twmode = 2;
    rd->twrun = twrun;
    return 1;
}

static vfft_ilrd_t *_ilrd_create(int pr, size_t D, size_t L, size_t nb, int depth,
                                 const int *req, int nreq, size_t Wreq);

/*! Builds the inner chain of a stage: its radices, by the rule or as requested; its kernels
 *  and tables; and the nested Rader stage, where the first radix is a prime above the
 *  kernels. Returns 0 when the chain does not build. */
static int _ilrd_build_inner(vfft_ilrd_t *rd, int depth, const int *req, int nreq)
{
    const int M = rd->p - 1;
    int nestp = 0, s;
    if (req && nreq > 0) {
        long prod = 1;
        if (nreq > VFFT_ILRD_MAX_NST) return 0;
        for (s = 0; s < nreq; s++) prod *= req[s];
        if (prod != M) return 0;
        memcpy(rd->Rs, req, sizeof(int) * (size_t)nreq);
        rd->nst = nreq;
        if (req[0] > VFFT_ILRD_POOL_MAX) { if (!vfft_is_prime(req[0])) return 0; nestp = req[0]; }
    } else if (!_ilrd_pick_chain(M, rd->Rs, &rd->nst, &nestp)) return 0;
    if (nestp) {
        if (depth >= 1) return 0;                  //! one level of nesting only
        if (vfft_dev_switch("VFFT_RD_ONE_LEVEL")) return 0; //! for an experiment: no nested Rader stage
        /* Stage 0 is the nested Rader stage, over the work buffer: its legs are
         * (M / nestp) x W apart, it has that many columns and one block, and it takes no
         * twiddle of the flat chain. */
        rd->nest = _ilrd_create(nestp, (size_t)(M / nestp) * rd->W, (size_t)M * rd->W, 1, depth + 1, 0, 0, 0);
        if (!rd->nest) return 0;
        /* Stage 0 of a column chain that runs from the input side has the twiddles of its
         * span on its outputs. */
        if (!_ilrd_dif_tw(rd->nest, M, (size_t)(M / nestp), rd->W)) return 0;
        if (rd->nst > 1 && !_il2d_resolve(rd->Rs + 1, rd->nst - 1, rd->ff + 1, rd->fb + 1)) return 0;
        rd->ff[0] = rd->fb[0] = 0;
    } else if (!_il2d_resolve(rd->Rs, rd->nst, rd->ff, rd->fb)) return 0;
    if (_il2d_build_tables(M, rd->nst, rd->Rs, rd->Ls, rd->tf, rd->tb)) return 0;
    for (s = 0; s < rd->nst; s++) if (!rd->Ls[s]) return 0;
    return 1;
}

/*! The width of the one window that holds ncol columns: ncol made even upwards. A width is
 *  even, so that a row of the work buffer is a whole number of vectors. An odd count takes
 *  the next even width and leaves the last column of the window unused: a window runs its
 *  columns in use only (_ilrd_window_runs). Made even downwards, the count would leave its
 *  last column to a window of its own, and a window of one column costs most of a full one:
 *  the gather, the scatter and the kernels of the inner chain are called for each row of the
 *  convolution whatever the width. A width beyond the next even count gains nothing, and it
 *  spreads the rows of the work buffer further apart in the cache. */
static inline size_t _ilrd_one_window(size_t ncol)
{
    return (ncol + 1) & ~(size_t)1;
}
/*! The default width of a window: the size of the work buffer divided by the p - 1 rows of
 *  the convolution, made even, and kept within VFFT_ILRD_W_MIN and VFFT_ILRD_W_MAX; and with
 *  fewer columns than that, the one window that holds them (_ilrd_one_window). */
static size_t _ilrd_default_W(int pr, size_t ncol)
{
    size_t W = VFFT_ILRD_SCR_COMPLEX / (size_t)(pr - 1);
    if (W > VFFT_ILRD_W_MAX) W = VFFT_ILRD_W_MAX;
    W &= ~(size_t)1;
    if (W > ncol) W = _ilrd_one_window(ncol);
    if (W < VFFT_ILRD_W_MIN) W = VFFT_ILRD_W_MIN;
    return W;
}
/*!
 * @brief Creates a Rader stage for the prime pr.
 *
 * @param pr     the prime radix, above VFFT_ILRD_POOL_MAX
 * @param D      the distance between the legs
 * @param L      the span of a block
 * @param nb     the number of blocks
 * @param depth  0, or 1 for a nested stage
 * @param req    the inner chain to build, or NULL for the rule
 * @param nreq   its number of stages
 * @param Wreq   the width of a window, or 0 for the default
 * @return the stage, or NULL
 */
static vfft_ilrd_t *_ilrd_create(int pr, size_t D, size_t L, size_t nb, int depth,
                                 const int *req, int nreq, size_t Wreq)
{
    vfft_ilrd_t *rd;
    const int M = pr - 1;
    size_t W;
    int q;
    if (pr <= VFFT_ILRD_POOL_MAX || !vfft_is_prime(pr)) return 0;
    rd = (vfft_ilrd_t *)vfft_plain_calloc(1, sizeof *rd);
    if (!rd) return 0;
    rd->p = pr; rd->D = D; rd->L = L; rd->nb = nb; rd->ncol = nb * D;
    W = _ilrd_default_W(pr, rd->ncol);
    if (Wreq >= VFFT_ILRD_W_MIN) { //! a requested width: made even, at most the one window of the columns
        W = Wreq & ~(size_t)1;
        if (W > _ilrd_one_window(rd->ncol)) W = _ilrd_one_window(rd->ncol);
        if (W < VFFT_ILRD_W_MIN) W = VFFT_ILRD_W_MIN;
    }
    rd->W = W;
    rd->gpow = (int *)vfft_plain_malloc((size_t)M * sizeof(int));
    rd->ginvpow = (int *)vfft_plain_malloc((size_t)M * sizeof(int));
    rd->omf = (vfft_real *)vfft_aligned_alloc(2 * (size_t)M * sizeof(vfft_real));
    rd->omb = (vfft_real *)vfft_aligned_alloc(2 * (size_t)M * sizeof(vfft_real));
    if (!rd->gpow || !rd->ginvpow || !rd->omf || !rd->omb) { _ilrd_free(rd); return 0; }
    {
        const int g = vfft_primitive_root(pr), ginv = (int)vfft_powmod(g, M - 1, pr);
        long long gp = 1, gip = 1;
        for (q = 0; q < M; q++) {
            rd->gpow[q] = (int)gp; rd->ginvpow[q] = (int)gip;
            gp = gp * g % pr; gip = gip * ginv % pr;
        }
    }
    if (!_ilrd_build_inner(rd, depth, req, nreq) || !_ilrd_slot(rd, 0)) { _ilrd_free(rd); return 0; }
    /* The kernels: the forward chain of w^(perm[m]), in the order of the chain's output, with
     * the factor 1 / (p - 1). The sequence is one column, a row of one element. A nested
     * stage is built for the width of a window, so the kernel goes through a second nested
     * stage built for a width of one: the same chain and the same values, with a work
     * buffer of its own. */
    {
        vfft_real *za = (vfft_real *)vfft_aligned_alloc(2 * (size_t)M * sizeof(vfft_real));
        vfft_ilrd_t *serving = rd->nest, *one = 0;
        int d, m;
        if (!za) { _ilrd_free(rd); return 0; }
        if (serving) {
            one = _ilrd_create(serving->p, (size_t)(M / serving->p), (size_t)M, 1, depth + 1, 0, 0, 0);
            if (!one || !_ilrd_dif_tw(one, M, (size_t)(M / serving->p), 1)) {
                _ilrd_free(one); vfft_aligned_free(za); _ilrd_free(rd); return 0;
            }
            rd->nest = one;
        }
        /* Up to M = 2^22, a limit set by the memory of the extended-precision tables, both
         * kernels come from one DFT in extended precision (dft_ld.h), each entry rounded
         * once, in the order of the chain's output; that order is read back from the
         * transform of a sequence whose spectrum is a ramp. Above that length, the chain
         * transforms the sequences in working precision. */
        int exact = 0;
        if (M <= (1 << 22)) {
            int *pos = (int *)vfft_plain_malloc((size_t)M * sizeof(int));
            vfft_rader_label(M, za);
            _ilrd_inner_run(rd, za, 1, 1, 0, 0);
            if (pos && vfft_rader_positions(M, za, pos))
                exact = vfft_rader_kernels_ld(M, rd->gpow, pr, pos, rd->omf, rd->omb);
            else
                fprintf(stderr, "[rd-exact] leaf %d: the chain's order did not read back; the double kernel instead\n", pr);
            free(pos);
        }
        for (d = 0; !exact && d < 2; d++) {
            const int *perm = d ? rd->gpow : rd->ginvpow;
            const double sign = d ? 1.0 : -1.0, inv = 1.0 / (double)M;
            vfft_real *om = d ? rd->omb : rd->omf;
            for (m = 0; m < M; m++) {
                double c, sn; //! the angle is sign x 2 pi perm / p: its sine is sign x sn
                vfft_cs2pi_exact((long long)perm[m], (long long)pr, &c, &sn);
                za[2 * m] = c; za[2 * m + 1] = sign * sn;
            }
            _ilrd_inner_run(rd, za, 1, 1, 0, 0);
            for (m = 0; m < 2 * M; m++) om[m] = za[m] * inv;
        }
        rd->nest = serving;
        if (one) _ilrd_free(one);
        vfft_aligned_free(za);
    }
    return rd;
}

/*! Makes stage s of a plan of the flat chain a Rader stage, with the inner chain by the rule
 *  or as requested (req), and the width W (0 for the default). It replaces the Rader stage
 *  that the plan holds for s, if any. The lists of calls are not built again here. */
static int _ilrd_build_stage(vfft_ilfd_plan_t *p, int s, const int *req, int nreq, size_t W)
{
    const size_t D = p->D[s], L = (size_t)p->R[s] * D, nb = p->nblk[s];
    vfft_ilrd_t *rd = _ilrd_create(p->R[s], D, L, nb, 0, req, nreq, W);
    if (!rd) return 0;
    if (s >= 1) { //! the twiddles on the way in: p values for each block, of order N / D
        const size_t M = (size_t)p->N / D;
        size_t b;
        int l;
        rd->twf = (vfft_real *)vfft_aligned_alloc(2 * nb * (size_t)p->R[s] * sizeof(vfft_real));
        rd->twb = (vfft_real *)vfft_aligned_alloc(2 * nb * (size_t)p->R[s] * sizeof(vfft_real));
        if (!rd->twf || !rd->twb) { _ilrd_free(rd); return 0; }
        rd->twmode = 1;
        for (b = 0; b < nb; b++) {
            const size_t Q = _ilfd_block_Q(p, s, b);
            for (l = 0; l < p->R[s]; l++) {
                double c, sn; //! forward w^(l Q) = (c, -sn); backward its conjugate
                vfft_cs2pi_exact((long long)(((size_t)l * (Q % M)) % M), (long long)M, &c, &sn);
                rd->twf[2 * (b * (size_t)p->R[s] + l)] = c;
                rd->twf[2 * (b * (size_t)p->R[s] + l) + 1] = -sn;
                rd->twb[2 * (b * (size_t)p->R[s] + l)] = c;
                rd->twb[2 * (b * (size_t)p->R[s] + l) + 1] = sn;
            }
        }
    }
    if (p->rd[s]) _ilrd_free((vfft_ilrd_t *)p->rd[s]);
    p->rd[s] = rd;
    p->has_rd = 1;
    p->scr_ok = 0;
    if (p->natbase) { //! built again after the create: the natural positions are known
        rd->last = (s == p->K - 1) && !p->scr;
        rd->natbase = p->natbase;
        rd->nstride = (size_t)p->N / (size_t)p->R[s];
    }
    if (p->mtb) { free(p->mtb); p->mtb = 0; } //! the records of the workers named the old stage
    return 1;
}
/* Stage 0 of a column chain of the 2D engine. It is the same Rader stage, over a plane of
 * N1 = p x D0 rows: the legs of digit d are the rows l x D0 + d, and a window gathers
 * columns across the digits and across the elements of a row. The twiddles are those of a
 * stage that runs from the input side, one set for each digit (mode 2; none at D0 = 1).
 * The work buffer is that of the calling thread (thread_pool_self_slot: 0 for the caller,
 * i + 1 for worker i), so every caller runs the stage without a worker number of its own.
 * The 2D engine finds the stage in the place of the tables of stage 0, as two records, one
 * for each direction (_il2d_rd0_hook in il/rank2/il2d_cols.h). */
/*! Runs the Rader stage on nd digits from d0, on w elements of each row. In src a row has
 *  the pitch spitch and the elements start at sk; in dst they are dpitch and dk. v is the
 *  record of the direction. */
static void _ilrd_col0_run(const void *v, const vfft_real *src, size_t spitch, vfft_real *dst, size_t dpitch,
                           size_t sk, size_t dk, size_t w, size_t d0, size_t nd)
{
    const _ilrd_ctab_t *tag = (const _ilrd_ctab_t *)v;
    const vfft_ilrd_t *rd = tag->rd;
    const int bwd = tag->bwd;
    const size_t W = rd->W, D0 = rd->Dp;
    const vfft_real *tw = bwd ? rd->twb : rd->twf;
    /* The work buffer: that of the calling thread, where the stage was built for the threads
     * of the plan. A stage with one buffer belongs to a plan that was created for one thread
     * (a copy for a worker of the 3D engine, or any one-thread plan), and uses that buffer
     * whichever thread runs it: a plan runs one execute at a time. */
    int slot = thread_pool_self_slot();
    _ilrd_run_t runs[VFFT_ILRD_W_MAX + 2];
    if (slot >= rd->nslot) slot = 0;
    int nr = 0;
    size_t acc = 0, d, k;
    if (!w || !nd) return;
    for (d = d0; d < d0 + nd; d++)
        for (k = 0; k < w;) {
            size_t n = w - k;
            if (n > W - acc) n = W - acc;
            runs[nr].s0 = src + 2 * (d * spitch + sk + k);
            runs[nr].ss = D0 * spitch;
            runs[nr].d0 = dst + 2 * (d * dpitch + dk + k);
            runs[nr].ds = D0 * dpitch;
            runs[nr].n = n;
            runs[nr].gi = tw ? tw + 2 * (size_t)rd->p * d : 0;
            nr++; acc += n; k += n;
            /* The window is full, or the list of runs is: a window wider than VFFT_ILRD_W_MAX
             * over short runs would otherwise write past the end of runs[]. */
            if (acc == W || nr == VFFT_ILRD_W_MAX + 1) { _ilrd_window_runs(rd, runs, nr, bwd, slot); nr = 0; acc = 0; }
        }
    if (nr) _ilrd_window_runs(rd, runs, nr, bwd, slot);
}
/*! Tells whether stage 0 of a column chain can be a Rader stage for the prime p: p is above
 *  the kernels, and p - 1 has an inner chain, with at most one level of nesting. A Rader
 *  stage in any other place is built by the same rule (_ilrd_create without a requested
 *  chain), so this is also the test of the stage of a flat chain (_ilrd_chain_prime). */
static int _ilrd_col0_ok(int p)
{
    int Rs[VFFT_ILRD_MAX_NST], nst = 0, nestp = 0;
    if (p <= VFFT_ILRD_POOL_MAX || !vfft_is_prime(p)) return 0;
    if (!_ilrd_pick_chain(p - 1, Rs, &nst, &nestp)) return 0;
    if (nestp) { //! the inner chain of the nested stage must factor over the kernels
        int R2[VFFT_ILRD_MAX_NST], n2 = 0, q2 = 0;
        if (!_ilrd_pick_chain(nestp - 1, R2, &n2, &q2) || q2) return 0;
    }
    return 1;
}
/*! Tells whether a Rader stage for the prime p runs a column at full speed. Its convolution has
 *  p - 1 points: they factor over the kernels, so that no second Rader stage is nested in it,
 *  and one column of them fits the work buffer. */
static int _ilrd_col0_fast(int p)
{
    int Rs[VFFT_ILRD_MAX_NST], nst = 0, nestp = 0;
    return p > VFFT_ILRD_POOL_MAX && p - 1 <= VFFT_ILRD_SCR_COMPLEX && vfft_is_prime(p) &&
           _ilrd_pick_chain(p - 1, Rs, &nst, &nestp) && !nestp;
}
/*!
 * @brief Gives the prime that a chain of length L takes as its Rader stage.
 *
 * A length whose part above the kernel radices is one prime p, once, has chains with p as a
 * Rader stage and the kernel radices of L / p beside it (vfft_policy_il2d_rader_prime). The
 * stage exists only where the engine can build it (_ilrd_col0_ok). The lists of chains that
 * hold a Rader stage ask this rule: the column chains of a 2D plan (_il2d_enum_rec_w in
 * il/rank2/il2d_cols.h, through _il2d_rd0_prime_hook), the flat chains of one transform
 * (_il_dp_flat_search in il/planning/dp_planner_il.h), the flat chains that are the inner
 * transform of the prime engine (_ilprime_fd_chains in il/rank1/k1_commit.h), and the
 * estimate's flat chains (est_rader_flat_chain and est_prime_route in
 * il/estimate/estimate_il.h).
 *
 * @param L  the length of the chain
 * @return the prime p, or 0 when no chain of L can hold a Rader stage
 */
static int _ilrd_chain_prime(int L)
{
    const int p = vfft_policy_il2d_rader_prime(L);
    return (p && _ilrd_col0_ok(p)) ? p : 0;
}
/*! Builds the Rader stage for stage 0 of a column chain, over a plane of N1 rows of rn
 *  elements, with T work buffers: the calling thread and T - 1 workers. The inner chain and
 *  the width are as requested, or else by the rule and the default. Returns NULL when the
 *  stage does not build. */
static void *_ilrd_col0_build(int p, int N1, size_t rn, int T, const int *req, int nreq, size_t Wreq)
{
    const size_t D0 = (size_t)(N1 / p);
    vfft_ilrd_t *rd;
    int k;
    if (p <= VFFT_ILRD_POOL_MAX || N1 % p || rn == 0) return 0;
    rd = _ilrd_create(p, D0 * rn, (size_t)N1 * rn, 1, 0, req, nreq, Wreq);
    if (!rd) return 0;
    rd->Dp = D0;
    if (D0 > 1 && !_ilrd_dif_tw(rd, N1, D0, 1)) { _ilrd_free(rd); return 0; }
    for (k = 1; k < T && k < VFFT_ILRD_MAX_SLOTS; k++)
        if (!_ilrd_slot(rd, k)) { _ilrd_free(rd); return 0; }
    return rd;
}
/*! The Rader stage of the column chain that is being built. Planning builds one column chain
 *  at a time. While it does, every set of tables that it builds for that chain, those of the
 *  plan and those of the candidates of its races, names this stage through a record of
 *  its own (_ilrd_col0_tag_fn). The build sets this pointer, and clears it when it ends
 *  or when the plan is freed. */
static struct { vfft_ilrd_t *rd; int N1; } _ilrd_col0_ctx;
//! Sets, and clears, the Rader stage of the build.
static void _ilrd_col0_ctx_set(void *rd, int N1) { _ilrd_col0_ctx.rd = (vfft_ilrd_t *)rd; _ilrd_col0_ctx.N1 = N1; }
static void _ilrd_col0_ctx_clear(const void *rd) { if (!rd || _ilrd_col0_ctx.rd == rd) { _ilrd_col0_ctx.rd = 0; _ilrd_col0_ctx.N1 = 0; } }
/*! Writes the choice of the Rader stage of a column chain as the fields of a row: the radices
 *  of the inner chain joined by dots, where a radix above the kernels is the nested stage;
 *  and the width of a window. */
static int _ilrd_col0_desc(const void *v, char *rd, size_t rsz, int *W)
{
    const vfft_ilrd_t *e = (const vfft_ilrd_t *)v;
    int i, off = 0;
    if (!e) return 0;
    rd[0] = '\0';
    for (i = 0; i < e->nst && off < (int)rsz - 1; i++)
        off += snprintf(rd + off, rsz - (size_t)off, "%s%d", i ? "." : "", e->Rs[i]);
    if (W) *W = (int)e->W;
    return 1;
}
/*! Makes the record of one direction for a set of tables of a column chain. Returns NULL
 *  when the chain is not the one that is being built, and when memory runs out, which sets
 *  *oom to 1. */
static void *_ilrd_col0_tag_fn(int N1, int p, int bwd, int *oom)
{
    _ilrd_ctab_t *t;
    if (!_ilrd_col0_ctx.rd || _ilrd_col0_ctx.N1 != N1 || _ilrd_col0_ctx.rd->p != p) return 0;
    t = (_ilrd_ctab_t *)vfft_aligned_alloc(sizeof *t);
    if (!t) { *oom = 1; return 0; }
    t->rd = _ilrd_col0_ctx.rd;
    t->bwd = bwd ? 1 : 0;
    return t;
}

//! For il/rank1/il_flatdit.h: makes stage s a Rader stage, by the rule.
static int _ilrd_build_hook_fn(vfft_ilfd_plan_t *p, int s) { return _ilrd_build_stage(p, s, 0, 0, 0); }
/*! For il/rank1/il_flatdit.h: tells a Rader stage whether it is the last stage, once the
 *  table of natural positions of the plan exists. */
static void _ilrd_last_hook_fn(vfft_ilfd_plan_t *p, int s)
{
    vfft_ilrd_t *rd = (vfft_ilrd_t *)p->rd[s];
    if (!rd) return;
    rd->last = (s == p->K - 1) && !p->scr;
    rd->natbase = p->natbase;
    rd->nstride = (size_t)p->N / (size_t)p->R[s];
}

/* The race of the inner chain, on the plan in use. The candidates are the column chains of
 * p - 1 over the kernels, with a nested prime fixed at stage 0, each set of radices in two
 * sequences (the largest first; and the smallest first, with a radix that must be last
 * kept last), never starting with 64, and at most VFFT_ILRD_MAX_INNERS of them. Then the
 * widths of a window, around the default. Every candidate is a whole Rader stage with its
 * own tables and work buffers, put into the plan between samples, and a sample is the whole
 * forward transform. The plan is left with the fastest. */
#define VFFT_ILRD_MAX_INNERS 10
typedef struct { int Rs[VFFT_ILRD_MAX_NST]; int nst; } _ilrd_inner_t;

/*! Adds a chain to the list, reordered so that it does not start with 64. A chain that cannot
 *  be reordered is left out. */
static void _ilrd_enum_put(const int *cur, int nst, _ilrd_inner_t *out, int *n)
{
    _ilrd_inner_t o;
    memcpy(o.Rs, cur, sizeof(int) * (size_t)nst); o.nst = nst;
    if (!_ilrd_unlead64(o.Rs, o.nst)) return;
    out[(*n)++] = o;
}
/*! Lists the chains of the rest rem, with the radices in the sequence of POOL from i0 on,
 *  after the `depth` stages that cur holds, of which `fixed` are a nested prime. */
static void _ilrd_enum_rec(int rem, int i0, int *cur, int depth, int fixed, _ilrd_inner_t *out, int *n, int max)
{
    static const int POOL[] = { 64, 32, 16, 8, 4, 47, 43, 41, 37, 31, 29, 27, 25, 23, 21, 19, 17, 15, 13, 11, 9, 7, 5, 3 };
    const int npool = (int)(sizeof POOL / sizeof POOL[0]);
    int i;
    if (*n >= max || depth >= VFFT_ILRD_MAX_NST) return;
    if (rem == 1) {
        if (depth - fixed < 1) return;
        _ilrd_enum_put(cur, depth, out, n);
        return;
    }
    //! A radix that takes the rest as the last stage; also right after a nested prime.
    if (depth >= 1 && _ilrd_closing_ok(rem)) {
        cur[depth] = rem;
        _ilrd_enum_put(cur, depth + 1, out, n);
        if (*n >= max) return;
    }
    for (i = i0; i < npool; i++) {
        const int r = POOL[i];
        if (rem % r) continue;
        if (rem == r) { if (!vfft_il2p_n1c_fn(r, 0) || !vfft_il2p_n1c_fn(r, 1)) continue; }
        else if (!vfft_il2p_t2c_fn(r, 0) || !vfft_il2p_t2c_fn(r, 1)) continue;
        cur[depth] = r;
        _ilrd_enum_rec(rem / r, i, cur, depth + 1, fixed, out, n, max);
    }
}
/*! Lists the candidate inner chains of the length M: every set of radices with the largest
 *  first, and then the same sets with the smallest first. Returns how many. */
static int _ilrd_enum_inners(int M, _ilrd_inner_t *out, int max)
{
    int cur[VFFT_ILRD_MAX_NST], n = 0, nsets, i, j, k;
    const int q = _ilrd_largest_prime_factor(M);
    int fixed = 0;
    if (q > VFFT_ILRD_POOL_MAX) {
        if (!vfft_is_prime(q)) return 0;
        cur[0] = q; fixed = 1;
        _ilrd_enum_rec(M / q, 0, cur, 1, 1, out, &n, max);
    } else
        _ilrd_enum_rec(M, 0, cur, 0, 0, out, &n, max);
    nsets = n;
    //! The second sequence: the smallest first, with a radix that must be last kept last.
    for (i = 0; i < nsets && n < max; i++) {
        _ilrd_inner_t o = out[i];
        const int last = o.Rs[o.nst - 1];
        const int closing = (o.nst - fixed >= 2) && _ilrd_closing_ok(last) && !vfft_il2p_t2c_fn(last, 0);
        const int hi = closing ? o.nst - 1 : o.nst;
        for (j = fixed; j < hi; j++)
            for (k = j + 1; k < hi; k++)
                if (o.Rs[k] < o.Rs[j]) { const int t = o.Rs[j]; o.Rs[j] = o.Rs[k]; o.Rs[k] = t; }
        if (o.Rs[0] != 64 && memcmp(o.Rs, out[i].Rs, sizeof(int) * (size_t)o.nst)) out[n++] = o;
    }
    return n;
}

//! One candidate of the race: the plan, with one Rader stage for stage s.
typedef struct { vfft_ilfd_plan_t *p; int s; vfft_ilrd_t *rd; const vfft_real *zin; vfft_real *zout; char name[40]; } _ilrd_race_ctx_t;
//! Runs one candidate: puts its Rader stage into the plan, and runs the forward transform.
static void _ilrd_race_arm_run(void *v)
{
    _ilrd_race_ctx_t *c = (_ilrd_race_ctx_t *)v;
    if (c->p->rd[c->s] != c->rd) { c->p->rd[c->s] = c->rd; vfft_ilfd_bind(c->p); }
    vfft_ilfd_execute_fwd(c->p, c->zin, c->zout);
}
/*! Builds a Rader stage for stage s with the given inner chain and width, with the twiddles
 *  and the natural positions of that stage, and leaves the plan as it was. Returns NULL when
 *  it does not build. */
static vfft_ilrd_t *_ilrd_arm_engine(vfft_ilfd_plan_t *p, int s, const int *Rs, int nst, size_t W)
{
    vfft_ilrd_t *keep = (vfft_ilrd_t *)p->rd[s], *rd;
    p->rd[s] = 0;
    if (!_ilrd_build_stage(p, s, Rs, nst, W)) { p->rd[s] = keep; return 0; }
    rd = (vfft_ilrd_t *)p->rd[s];
    p->rd[s] = keep;
    if (_ilfd_race_log()) {
        int i;
        fprintf(stderr, "[k1fd-race] N=%d rader s%d arm: p=%d D=%zu L=%zu nb=%zu ncol=%zu W=%zu nst=%d Ls=", p->N, s, rd->p, rd->D, rd->L, rd->nb, rd->ncol, rd->W, rd->nst);
        for (i = 0; i < rd->nst; i++) fprintf(stderr, "%s%d", i ? "." : "", rd->Ls[i]);
        fprintf(stderr, " twmode=%d twrun=%zu last=%d\n", rd->twmode, rd->twrun, rd->last);
    }
    return rd;
}
/*!
 * @brief Measures the inner chains of a Rader stage, then the widths of its window, and
 *        leaves the plan with the fastest.
 *
 * @param p     the plan
 * @param s     the stage
 * @param zin   the input
 * @param zout  the output
 * @param pace  1 for a pause before the race
 * @return the time of the winner, in nanoseconds; 1e18 when nothing was measured, and the
 *         plan is then unchanged
 */
static double vfft_ilrd_race(vfft_ilfd_plan_t *p, int s, const vfft_real *zin, vfft_real *zout, int pace)
{
    _ilrd_inner_t cand[VFFT_ILRD_MAX_INNERS];
    _ilrd_race_ctx_t cx[VFFT_ILRD_MAX_INNERS + 4];
    vfft_race_arm_t arms[VFFT_ILRD_MAX_INNERS + 4];
    double ns[VFFT_ILRD_MAX_INNERS + 4], best_ns = 1e18;
    vfft_ilrd_t *cur = (vfft_ilrd_t *)p->rd[s], *win;
    int n, na = 0, i, best, reps, nst_w;
    int Rs_w[VFFT_ILRD_MAX_NST];
    size_t W_w, wc[4];
    if (!cur) return 1e18;
    n = _ilrd_enum_inners(cur->p - 1, cand, VFFT_ILRD_MAX_INNERS);
    reps = _ilfd_race_reps(p, zin, zout);
    for (i = 0; i < n; i++) { //! the chains, at the default width
        vfft_ilrd_t *rd = _ilrd_arm_engine(p, s, cand[i].Rs, cand[i].nst, 0);
        int j, off = 0;
        if (!rd) continue;
        cx[na].p = p; cx[na].s = s; cx[na].rd = rd; cx[na].zin = zin; cx[na].zout = zout;
        for (j = 0; j < cand[i].nst && off < (int)sizeof cx[na].name - 6; j++)
            off += snprintf(cx[na].name + off, sizeof cx[na].name - (size_t)off, "%s%d", j ? "." : "", cand[i].Rs[j]);
        arms[na].name = cx[na].name; arms[na].run = _ilrd_race_arm_run; arms[na].ctx = &cx[na];
        na++;
    }
    if (na == 0) { vfft_ilfd_bind(p); return 1e18; }
    {
        const vfft_race_proto_t proto = { VFFT_ILFD_RACE_ROUNDS, reps, VFFT_RACE_MIN, 1, 1, NULL, NULL, pace };
        best = vfft_race_run(&proto, arms, na, ns);
        if (best < 0) best = 0;
        if (_ilfd_race_log()) {
            fprintf(stderr, "[k1fd-race] N=%d rader s%d p=%d inner: reps=%d", p->N, s, cur->p, reps);
            for (i = 0; i < na; i++) fprintf(stderr, " %s=%.1f", cx[i].name, ns[i]);
            fprintf(stderr, " -> %s\n", cx[best].name);
        }
    }
    win = cx[best].rd; best_ns = ns[best];
    memcpy(Rs_w, win->Rs, sizeof Rs_w); nst_w = win->nst; W_w = win->W;
    for (i = 0; i < na; i++) if (cx[i].rd != win) _ilrd_free(cx[i].rd);
    _ilrd_free(cur);
    p->rd[s] = win;
    vfft_ilfd_bind(p); //! the lists of calls named the freed stage until here
    //! The widths around that of the winner: half, double, four times, and all the columns.
    {
        const size_t ncol = win->ncol;
        int nw = 0, k;
        wc[nw++] = W_w / 2; wc[nw++] = W_w * 2; wc[nw++] = W_w * 4; wc[nw++] = _ilrd_one_window(ncol);
        if (_ilfd_race_log()) fprintf(stderr, "[k1fd-race] N=%d rader s%d width arms: W=%zu ncol=%zu\n", p->N, s, W_w, ncol);
        na = 0;
        cx[na].p = p; cx[na].s = s; cx[na].rd = win; cx[na].zin = zin; cx[na].zout = zout;
        snprintf(cx[na].name, sizeof cx[na].name, "W%zu", W_w);
        arms[na].name = cx[na].name; arms[na].run = _ilrd_race_arm_run; arms[na].ctx = &cx[na]; na++;
        for (k = 0; k < nw; k++) {
            vfft_ilrd_t *rd;
            int dup = 0, j;
            if (wc[k] < VFFT_ILRD_W_MIN || wc[k] > _ilrd_one_window(ncol) || wc[k] == W_w) continue;
            for (j = 1; j < na; j++) if (cx[j].rd->W == wc[k]) dup = 1;
            if (dup) continue;
            rd = _ilrd_arm_engine(p, s, Rs_w, nst_w, wc[k]);
            if (!rd || rd->W == W_w) { _ilrd_free(rd); continue; }
            cx[na].p = p; cx[na].s = s; cx[na].rd = rd; cx[na].zin = zin; cx[na].zout = zout;
            snprintf(cx[na].name, sizeof cx[na].name, "W%zu", rd->W);
            arms[na].name = cx[na].name; arms[na].run = _ilrd_race_arm_run; arms[na].ctx = &cx[na]; na++;
        }
        if (na > 1) {
            const vfft_race_proto_t proto = { VFFT_ILFD_RACE_ROUNDS, reps, VFFT_RACE_MIN, 1, 1, NULL, NULL, pace };
            best = vfft_race_run(&proto, arms, na, ns);
            if (best < 0) best = 0;
            if (_ilfd_race_log()) {
                fprintf(stderr, "[k1fd-race] N=%d rader s%d width:", p->N, s);
                for (i = 0; i < na; i++) fprintf(stderr, " %s=%.1f", cx[i].name, ns[i]);
                fprintf(stderr, " -> %s\n", cx[best].name);
            }
            best_ns = ns[best];
            for (i = 0; i < na; i++) if (i != best) _ilrd_free(cx[i].rd);
            p->rd[s] = cx[best].rd;
        }
    }
    if (p->mtb) { free(p->mtb); p->mtb = 0; }
    vfft_ilfd_bind(p);
    return best_ns;
}

/*! Builds stage s again with a stored inner chain and width, and then the lists of calls.
 *  Returns 1, or 0 on failure. */
static int vfft_ilrd_set_inner(vfft_ilfd_plan_t *p, int s, const int *Rs, int nst, size_t W)
{
    if (s < 0 || s >= p->K || !p->rd[s]) return 0;
    if (!_ilrd_build_stage(p, s, Rs, nst, W)) return 0;
    vfft_ilfd_bind(p);
    return 1;
}
/*! Reports the first Rader stage of a plan and its choice: the stage, the radices of the
 *  inner chain, and the width. Returns 0 when the plan has none. */
static int vfft_ilrd_get_inner(const vfft_ilfd_plan_t *p, int *s_out, int *Rs, int *nst, int *W)
{
    int s;
    for (s = 0; s < p->K; s++) {
        const vfft_ilrd_t *rd = (const vfft_ilrd_t *)p->rd[s];
        if (!rd) continue;
        if (s_out) *s_out = s;
        if (Rs) memcpy(Rs, rd->Rs, sizeof(int) * (size_t)rd->nst);
        if (nst) *nst = rd->nst;
        if (W) *W = (int)rd->W;
        return 1;
    }
    return 0;
}
//! For il/rank1/il_flatdit.h: destroys a Rader stage.
static void _ilrd_free_hook_fn(void *rd) { _ilrd_free((vfft_ilrd_t *)rd); }
//! For il/rank1/il_flatdit.h: runs the columns c0 to c1 of a call record, window by window.
static void _ilrd_run_hook_fn(const vfft_ilfd_plan_t *p, const vfft_ilfd_call_t *c,
                              size_t c0, size_t c1, const vfft_real *zin, vfft_real *zout)
{
    const vfft_ilrd_t *rd = (const vfft_ilrd_t *)c->rd;
    const vfft_real *src = (c->in_sel == _ILFD_ZIN) ? zin : p->stg;
    vfft_real *dst = (c->out_sel == _ILFD_ZOUT) ? zout : p->stg;
    size_t k;
    for (k = c0; k < c1; k += rd->W) {
        const size_t e = (k + rd->W < c1) ? k + rd->W : c1;
        _ilrd_window(rd, src, dst, k, e, c->rdir, c->rdslot);
    }
}
//! For il/rank1/il_flatdit_mt.h: returns the width of a window of a stage.
static size_t _ilrd_width_hook_fn(const void *rd) { return rd ? ((const vfft_ilrd_t *)rd)->W : 1; }
/*! For il/rank1/il_flatdit_mt.h: allocates, for every Rader stage, the work buffers of the
 *  workers that run it at T threads (vfft_ilfd_mt_stage_busy). A stage with fewer windows
 *  than threads runs on one worker for each window, and the other workers never touch it:
 *  a buffer for each of them would be (p + 1) x W complex elements that no run uses. */
static int _ilrd_mt_hook_fn(vfft_ilfd_plan_t *p, int T)
{
    int s, k;
    for (s = 0; s < p->K; s++)
        if (p->rd[s]) {
            const int busy = vfft_ilfd_mt_stage_busy(p, s, T);
            for (k = 1; k < busy; k++)
                if (!_ilrd_slot((vfft_ilrd_t *)p->rd[s], k)) return 0;
        }
    return 1;
}

/* The function pointers that il/rank1/il_flatdit.h declares without a value are set
 * here, to the functions of this file. */
static int (*_ilfd_rd_build_hook)(vfft_ilfd_plan_t *, int) = _ilrd_build_hook_fn;
static void (*_ilfd_rd_last_hook)(vfft_ilfd_plan_t *, int) = _ilrd_last_hook_fn;
static void (*_ilfd_rd_free_hook)(void *) = _ilrd_free_hook_fn;
static void (*_ilfd_rd_run_hook)(const vfft_ilfd_plan_t *, const vfft_ilfd_call_t *, size_t, size_t,
                                 const vfft_real *, vfft_real *) = _ilrd_run_hook_fn;
static int (*_ilfd_rd_mt_hook)(vfft_ilfd_plan_t *, int) = _ilrd_mt_hook_fn;
static size_t (*_ilfd_rd_width_hook)(const void *) = _ilrd_width_hook_fn;
/* The same for the function pointers of stage 0 of a column chain, which
 * il/rank2/il2d_cols.h declares. */
static void (*_il2d_rd0_hook)(const void *, const vfft_real *, size_t, vfft_real *, size_t, size_t, size_t,
                              size_t, size_t, size_t) = _ilrd_col0_run;
static int (*_il2d_rd0_ok_hook)(int) = _ilrd_col0_ok;
static int (*_il2d_rd0_prime_hook)(int) = _ilrd_chain_prime;
static void (*_il2d_rd0_free_hook)(void *) = _ilrd_free_hook_fn;
static void *(*_il2d_rd0_tag_hook)(int, int, int, int *) = _ilrd_col0_tag_fn;

/* Functions for the test tools, with external linkage: a flat chain built from its radices,
 * with a Rader stage wherever a radix is a prime above the kernels. They let a tool build,
 * run and measure such a chain directly. */
//! Creates a flat chain from its radices.
void *vfft_tool_ilfd_chain(int N, const int *R, int K)
{
    return vfft_ilfd_create_chain(N, R, K);
}
//! Runs it, forward or backward.
void vfft_tool_ilfd_exec(void *plan, const vfft_real *zin, vfft_real *zout, int bwd)
{
    if (bwd) vfft_ilfd_execute_bwd((vfft_ilfd_plan_t *)plan, zin, zout);
    else vfft_ilfd_execute_fwd((vfft_ilfd_plan_t *)plan, zin, zout);
}
//! Destroys it.
void vfft_tool_ilfd_destroy(void *plan) { vfft_ilfd_destroy((vfft_ilfd_plan_t *)plan); }
/*! Runs the race of the inner chain on the Rader stage of the chain. Returns the time of the
 *  winner in nanoseconds, or 1e18 when the chain has no Rader stage. */
double vfft_tool_ilfd_race_inner(void *plan, const vfft_real *zin, vfft_real *zout)
{
    vfft_ilfd_plan_t *p = (vfft_ilfd_plan_t *)plan;
    int s = 0;
    if (!vfft_ilrd_get_inner(p, &s, NULL, NULL, NULL)) return 1e18;
    return vfft_ilrd_race(p, s, zin, zout, 0);
}
/*! Runs the chain on T threads, in the form of blocks. Returns 1 when it ran, or 0 when it
 *  declined and the caller must run the serial transform. */
int vfft_tool_ilfd_exec_mt(void *plan, const vfft_real *zin, vfft_real *zout, int bwd, int T)
{
    vfft_ilfd_plan_t *p = (vfft_ilfd_plan_t *)plan;
    if (T < 2) return 0;
    thread_pool_ensure(T);
    p->mt = 1; p->mt_t = T;
    if (!vfft_ilfd_mt_bind(p, T)) return 0;
    return vfft_ilfd_execute_mt(p, zin, zout, bwd);
}
//! Describes the Rader stages of the chain as text: "s0:p=191 W=20 inner=19.10" for each stage.
int vfft_tool_ilfd_rd_desc(const void *plan, char *buf, size_t sz)
{
    const vfft_ilfd_plan_t *p = (const vfft_ilfd_plan_t *)plan;
    size_t n = 0;
    int s, i;
    buf[0] = 0;
    for (s = 0; s < p->K; s++) {
        const vfft_ilrd_t *rd = (const vfft_ilrd_t *)p->rd[s];
        if (!rd) continue;
        n += (size_t)snprintf(buf + n, sz > n ? sz - n : 0, "%ss%d:p=%d W=%zu inner=", n ? " " : "", s, rd->p, rd->W);
        for (i = 0; i < rd->nst; i++)
            n += (size_t)snprintf(buf + n, sz > n ? sz - n : 0, "%s%d%s", i ? "." : "", rd->Rs[i], (i == 0 && rd->nest) ? "n" : "");
        if (rd->nest) {
            n += (size_t)snprintf(buf + n, sz > n ? sz - n : 0, "(nest W=%zu inner=", rd->nest->W);
            for (i = 0; i < rd->nest->nst; i++)
                n += (size_t)snprintf(buf + n, sz > n ? sz - n : 0, "%s%d", i ? "." : "", rd->nest->Rs[i]);
            n += (size_t)snprintf(buf + n, sz > n ? sz - n : 0, ")");
        }
    }
    return (int)n;
}

#endif // VFFT_IL_RADER_STAGE_H
