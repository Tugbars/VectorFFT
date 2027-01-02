/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/*!
 * @file il_flatcp.h
 * @brief FCP: the flat chain of the float library, a 1D interleaved complex transform. The planner gives it
 *        the lengths of vfft_fcp_serves (il_flatcp_band.h): powers of two have engines of their own, though a
 *        chain runs them too. This file has the chain on one thread; il_flatcp_plan.h has the plan that the
 *        library holds.
 *
 * The chain. N = R0 x R1 x .. x Rk, a stage for each radix, and every stage works on one plane:
 * @verbatim
 *   first stage    first   the transforms over the R0 legs of every column of the input, N / R0 elements
 *                          apart, without twiddles. It writes the R0 results of a column side by side, one
 *                          run, to the place where the later stages want it
 *   middle stages  middle  each joins R neighbouring runs of the plane into one, in place
 *   last stage     last    the same; its result is in natural order and goes to the output
 * @endverbatim
 * So the reordering of a decimation in time is a part of the first stage, which has to write its results
 * in any case, and no stage after it moves a value to another place within a vector. That is the one
 * difference in the plan from the flat chain of the double library (il_flatdit.h), which reorders in its
 * last stage: there a vector holds two values and the shuffles for it are cheap, and with four they are not.
 *
 * The twiddles. As in ZCP the digits are signed: a digit of radix R lies in -((R - 1) / 2) .. R / 2 and
 * not in 0 .. R - 1. The legs k and R - k of a stage then stand for the digits k and -k, and their twiddles
 * are conjugates. The two legs are added and subtracted first, one fused operation for each of the two
 * results applies the quotient of the sine and the cosine, and the cosine, which is left as a common
 * factor, goes into the constants of the butterfly that follows. The primes from 11 on have too many
 * constants for that: there the sum and the difference are multiplied by the cosine and the sine. The
 * kernels say the rest (Fcp_stage in the generator, src/dag-fft-compiler). The primes above 19 have no
 * kernels of their own, but one set of functions for all (il_flatcp_prime.h), and only as later stages.
 *
 * The columns of the first stage are then numbers from a negative one to a positive one. Column -c of the
 * array is column N / R0 - c with its elements one row higher up: element 0 of it is at N - c, and the
 * elements from 1 on are where the formula says. So the kernel takes element 0 apart, and the one group of
 * four columns that spans column 0 takes those four from a buffer (_fcp_run_first).
 *
 * The runs. A vector holds four values, and a run of the first stage has R0 of them. Where R0 is no
 * multiple of 4 a run is rounded up to whole vectors, and what fills it up counts for nothing. The plane is
 * then longer than N and is always the plan's own, and the last stage writes the pieces of a run one behind
 * the other, each over the end of the one before.
 *
 * Tiles and groups. A middle stage whose runs are short enough runs piece by piece of the plane: all the
 * stages of a tile on one tile, which stays in the L1 cache, then the next tile; and when the tiles of a
 * group are done, the stages of the group on it, which stays in the L2 cache. The later stages sweep the
 * whole plane. The pieces change the sequence of the butterflies and nothing else: every shape of one chain
 * gives the same bits.
 *
 * Out of place and in place. With two buffers and whole vectors the plane is the destination. Else it is
 * the plan's own, and the last stage writes the caller's buffer. A plan serves both.
 *
 * Past the caches. In a batch that does not fit the caches the lines of each output are in the memory when
 * its transform begins, and a store to such a line reads it first. A plan can be set up for that
 * (vfft_fcp_set_past): with two buffers all stages, the last one too, then work in the plan's own memory,
 * which stays in the caches, and the results are copied to the output with stores that go past them.
 *
 * Both directions read one table: it holds the forward twiddles, and the kernels of the backward transform
 * turn the signs. Nothing is normalized. The buffers of the caller need the alignment of one complex value.
 *
 * Over columns. Two more sets of kernels have the same butterflies and work on all columns of a plane at
 * once: a first stage, and a later stage with the same signed digits. The transforms of rank 2 to 7 use
 * them (il/rank2/il2d_srow.h), and the lane-major batches (il/rank1/lm_batch_il.h). The table of a later
 * stage is made here (vfft_fcp_column_table).
 *
 * Nothing here chooses a shape: the planner measures one (il/planning/dp_planner_il.h), or the estimate
 * computes one (il/estimate/c2c_estimate_f32.h).
 */
#ifndef VFFT_IL_FLATCP_H
#define VFFT_IL_FLATCP_H
#include "vfft_prec.h"

#include "il/rank1/il_flatcp_band.h" // VFFT_FCP_ON: whether this build has the kernels
#include <stdio.h>
#include <string.h>

//! How a transform is cut: the fields of its wisdom row. The sizes are in points.
typedef struct
{
    int nf;                     //!< the number of stages; 1 where one kernel takes the whole transform
    int chain[VFFT_FCP_MAX_NF]; //!< their radices, the first stage first
    int tile;                   //!< a tile, the product of the first radices; 0 for none
    int group;                  //!< a group, the same; 0 for none
    int row;                    //!< in two parts (il_flatcp_mt.h): a row, the same; 0 for the plain chain
    int turned;                 //!< in two parts: 1: the rows are turned between the parts
} vfft_fcp_shape_t;

//! Tells whether two shapes are the same.
static inline int vfft_fcp_shape_same(const vfft_fcp_shape_t *a, const vfft_fcp_shape_t *b)
{
    return a->nf == b->nf && a->tile == b->tile && a->group == b->group && a->row == b->row && a->turned == b->turned &&
           !memcmp(a->chain, b->chain, sizeof(int) * (size_t)a->nf);
}

/*! Writes a shape as text, like "16.5.4.4.5 t320 g1280" or "8.5.5.8.4 r200 turned": the chain, then its pieces.
 *  Returns b. A buffer of 80 characters holds every shape. */
static inline const char *vfft_fcp_shape_text(const vfft_fcp_shape_t *z, char *b, size_t cap)
{
    size_t at = 0;
    int s;
    if (cap) b[0] = 0;
    for (s = 0; s < z->nf && at < cap; s++) at += (size_t)snprintf(b + at, cap - at, "%s%d", s ? "." : "", z->chain[s]);
    if (z->tile && at < cap) at += (size_t)snprintf(b + at, cap - at, " t%d", z->tile);
    if (z->group && at < cap) at += (size_t)snprintf(b + at, cap - at, " g%d", z->group);
    if (z->row && at < cap) snprintf(b + at, cap - at, " r%d%s", z->row, z->turned ? " turned" : "");
    return b;
}

#if VFFT_FCP_ON
#include "common/math/dft_ld.h"    // cos and sin in long double
#include "common/support/zalloc.h" // aligned allocation
#include <immintrin.h>
#include <stdint.h>
#include VFFT_FCP_REGISTRY_H // the kernels
#include "il/rank1/il_flatcp_prime.h" // the stages of the larger primes

/*! @name The kernels
 *  Every distance is in bytes, and no pointer needs more than the alignment of a value.
 *  @{ */
typedef void (*vfft_fcp_first_fn)(const char *in0, const char *in, size_t S, const unsigned *place, size_t n, char *W);
typedef void (*vfft_fcp_middle_fn)(char *z, const char *tw, size_t L, size_t G);
typedef void (*vfft_fcp_last_fn)(const char *z, char *out, const char *tw, size_t L, size_t S, size_t pieces,
                                 size_t vectors, ptrdiff_t skip, int tail);

//! The kernels of a radix of the first stage, and those of a radix of the later stages: forward and backward.
typedef struct
{
    int radix;
    vfft_fcp_first_fn run[2];
} _fcp_first_t;
typedef struct
{
    int radix;
    vfft_fcp_middle_fn middle[2];
    vfft_fcp_last_fn last[2];
} _fcp_later_t;

#define _FCP_FIRST(R) { R, { VFFT_IL_SYM(radix##R##_fcp_first_fwd), VFFT_IL_SYM(radix##R##_fcp_first_bwd) } }
#define _FCP_LATER(R)                                                                        \
    { R, { VFFT_IL_SYM(radix##R##_fcp_middle_fwd), VFFT_IL_SYM(radix##R##_fcp_middle_bwd) }, \
      { VFFT_IL_SYM(radix##R##_fcp_last_fwd), VFFT_IL_SYM(radix##R##_fcp_last_bwd) } }
static const _fcp_first_t _fcp_first_kernels[] = {
    _FCP_FIRST(2),  _FCP_FIRST(3),  _FCP_FIRST(4),  _FCP_FIRST(5),  _FCP_FIRST(6),  _FCP_FIRST(7),
    _FCP_FIRST(8),  _FCP_FIRST(9),  _FCP_FIRST(10), _FCP_FIRST(11), _FCP_FIRST(12), _FCP_FIRST(13),
    _FCP_FIRST(14), _FCP_FIRST(15), _FCP_FIRST(16), _FCP_FIRST(17), _FCP_FIRST(19), _FCP_FIRST(20),
    _FCP_FIRST(21), _FCP_FIRST(24), _FCP_FIRST(25), _FCP_FIRST(28),
};
static const _fcp_later_t _fcp_later_kernels[] = {
    _FCP_LATER(3), _FCP_LATER(4),  _FCP_LATER(5),  _FCP_LATER(7),  _FCP_LATER(8),
    _FCP_LATER(9), _FCP_LATER(11), _FCP_LATER(13), _FCP_LATER(17), _FCP_LATER(19),
};
#undef _FCP_FIRST
#undef _FCP_LATER

//! The kernels of a radix; NULL when there are none.
static inline const _fcp_first_t *_fcp_first_of(int R)
{
    int i;
    for (i = 0; i < VFFT_FCP_COUNT(_fcp_first_kernels); i++)
        if (_fcp_first_kernels[i].radix == R) return &_fcp_first_kernels[i];
    return NULL;
}
/*! For a prime above 19 it makes the numbers of that prime, once in the process: the caller holds the create
 *  lock, and NULL comes back when memory runs out too. */
static inline const _fcp_later_t *_fcp_later_of(int R)
{
    static const _fcp_later_t prime = { 0, { _fcp_prime_middle_fwd, _fcp_prime_middle_bwd },
                                        { _fcp_prime_last_fwd, _fcp_prime_last_bwd } };
    int i;
    for (i = 0; i < VFFT_FCP_COUNT(_fcp_later_kernels); i++)
        if (_fcp_later_kernels[i].radix == R) return &_fcp_later_kernels[i];
    return R > 19 && R <= VFFT_FCP_MAX_PRIME && vfft_is_prime(R) && _fcp_prime_of(R) ? &prime : NULL;
}
//! @}

#define _FCP_POINT sizeof(vfft_real[2]) //!< the bytes of a complex value
#define _FCP_COLS 4                     //!< the values in a vector, in each build
#define _FCP_VECTOR (_FCP_COLS * _FCP_POINT)

//! The bytes of a run of the first stage in the plane: R0 values in whole vectors.
static inline size_t _fcp_run_bytes(int R0) { return (size_t)vfft_fcp_padded(R0, R0) * _FCP_POINT; }

//! A middle stage.
typedef struct
{
    vfft_fcp_middle_fn run[2]; //!< forward, backward
    size_t tw;                 //!< where its records start in the table
    size_t L;                  //!< the length of a run before the stage
    size_t span;               //!< the length after it
} _fcp_stage_t;

//! A last stage.
typedef struct
{
    vfft_fcp_last_fn run[2];
    size_t tw;              //!< where its records start in the table
    size_t L, S;            //!< from one leg to the next, in the plane and in the output
    size_t pieces, vectors; //!< its run: pieces of so many vectors,
    ptrdiff_t skip;         //!< and in the output from the end of one piece to the next
    int tail;               //!< the values that count in the last vector of a piece; 0: all
} _fcp_last_t;

//! The chain on one thread. Sizes and distances are in bytes.
typedef struct
{
    int N;
    vfft_fcp_shape_t shape;
    vfft_fcp_first_fn first[2];
    size_t S;                          //!< the distance between the legs of the first stage
    int columns, below;                //!< its columns, and how many of them have negative numbers
    unsigned *place;                   //!< where the run of each column begins in the plane
    _fcp_stage_t middle[VFFT_FCP_MAX_NF];
    int in_tile, in_group, nmiddle;    //!< the middle stages end here: those of a tile, of a group, all
    size_t tile, group, plane_bytes;   //!< the pieces of the plane, and the plane
    _fcp_last_t last;
    int past;                          //!< 1: with two buffers the results go to the output past the caches
    char *tw, *plane;
    char *results;                     //!< for that, where the last stage cannot write over the plane
    void *tw_mem, *plane_mem;          //!< the allocations that hold the first two
} vfft_fcp_t;

//! Destroys a chain; NULL does nothing.
static inline void vfft_fcp_destroy(vfft_fcp_t *p)
{
    if (!p) return;
    free(p->place);
    vfft_aligned_free(p->tw_mem);
    vfft_apart_free(p->plane_mem);
    vfft_aligned_free(p->results);
    free(p);
}

//! The product of the first s radices.
static inline int _fcp_product(const vfft_fcp_shape_t *z, int s)
{
    int product = 1;
    while (s > 0) product *= z->chain[--s];
    return product;
}

//! The number of leading stages whose product is `points`; 0 when there is no such number.
static inline int _fcp_stages_of(const vfft_fcp_shape_t *z, int points)
{
    int s;
    for (s = 1; s <= z->nf; s++)
        if (_fcp_product(z, s) == points) return s;
    return 0;
}

//! Tells whether a chain has the product N, two stages or more with kernels, and four columns in the first one.
static inline int _fcp_chain_legal(int N, const vfft_fcp_shape_t *z)
{
    long long product = 1;
    int s;
    if (N > VFFT_FCP_MAX_N || z->nf < 2 || z->nf > VFFT_FCP_MAX_NF || !_fcp_first_of(z->chain[0])) return 0;
    for (s = 0; s < z->nf; s++)
    {
        if (s && !_fcp_later_of(z->chain[s])) return 0;
        product *= z->chain[s];
        if (product > N) return 0;
    }
    return product == N && N / z->chain[0] >= _FCP_COLS;
}

/*! Tells whether a shape is a plain chain that this file runs: a tile has the first stage and one middle
 *  stage at least, a group one more, and the last stage is in neither. */
static inline int vfft_fcp_shape_legal(int N, const vfft_fcp_shape_t *z)
{
    int inner = 1;
    if (!_fcp_chain_legal(N, z) || z->row || z->turned) return 0;
    if (z->tile)
    {
        inner = _fcp_stages_of(z, z->tile);
        if (inner < 2 || inner >= z->nf) return 0;
    }
    if (z->group)
    {
        const int g = _fcp_stages_of(z, z->group);
        if (g < 2 || g <= inner || g >= z->nf) return 0;
    }
    return 1;
}

/*!
 * @name Twiddles
 * @{
 */

/*! The N-th roots of one, w^k = exp(-2 pi i k / N), as products of two short tables: a create evaluates
 *  some 2 sqrt(N) angles, and not one for each value of a record. */
typedef struct
{
    long N;
    int bits;             //!< how many low bits of k the table fine takes
    vfft_cld_t *fine;     //!< conjugates of the powers of the low bits
    vfft_cld_t *coarse;   //!< of the high bits
} _fcp_circle_t;

static inline void _fcp_circle_free(_fcp_circle_t *c)
{
    vfft_aligned_free(c->fine);
    vfft_aligned_free(c->coarse);
}

//! Fills the tables; returns 0 when memory runs out.
static inline int _fcp_circle_init(_fcp_circle_t *c, long N)
{
    long i, ncoarse;
    c->N = N;
    c->bits = 0;
    while ((1L << (2 * c->bits)) < N) c->bits++;
    ncoarse = (N >> c->bits) + 1;
    c->fine = (vfft_cld_t *)vfft_aligned_alloc(((size_t)1 << c->bits) * sizeof *c->fine);
    c->coarse = (vfft_cld_t *)vfft_aligned_alloc((size_t)ncoarse * sizeof *c->coarse);
    if (!c->fine || !c->coarse) { _fcp_circle_free(c); return 0; }
    for (i = 0; i < 1L << c->bits; i++) vfft_cs2pi_ld(i, N, &c->fine[i].re, &c->fine[i].im);
    for (i = 0; i < ncoarse; i++) vfft_cs2pi_ld(i << c->bits, N, &c->coarse[i].re, &c->coarse[i].im);
    return 1;
}

//! The conjugate of w^k, for any k.
static inline vfft_cld_t _fcp_power(const _fcp_circle_t *t, long long k)
{
    const vfft_cld_t *a, *b;
    vfft_cld_t w;
    k %= t->N;
    if (k < 0) k += t->N;
    a = &t->fine[k & ((1L << t->bits) - 1)];
    b = &t->coarse[k >> t->bits];
    w.re = a->re * b->re - a->im * b->im;
    w.im = a->re * b->im + a->im * b->re;
    return w;
}

/*! The two numbers that a kernel takes for the twiddle w^k = c (1 + i r): the cosine c and the quotient r.
 *  Where the cosine is 0 it stands as 2^-30: c r is the sine all the same, and the cosine is then wrong by
 *  less than a float can tell beside a sine of 1. The quotient is then 2^30, and a kernel applies it before
 *  the cosine: values from about 1e29 on overflow there (vfftf.h states the limit). */
static inline void _fcp_turn(const _fcp_circle_t *t, long long k, long double *c, long double *r)
{
    vfft_cld_t w = _fcp_power(t, k);
    const long long quarters = 4 * (k % t->N);
    if (quarters && quarters % t->N == 0 && quarters % (2LL * t->N)) w.re = 1.0L / (1L << 30);
    *c = w.re;
    *r = -w.im / w.re;
}

/*! One value of a record: in all lanes of its vector the same, or, `turned`, with the sign of the
 *  real parts turned. */
static inline vfft_real *_fcp_value(vfft_real *lane, long double v, int turned)
{
    lane[0] = (vfft_real)(turned ? -v : v);
    lane[1] = (vfft_real)v;
    return lane + 2 * _FCP_COLS;
}

/*!
 * @brief Writes one column of the record of a butterfly, and returns the place behind it.
 *
 * With the twiddles W^j = cj (1 + i rj) of the legs j, a record holds the quotients rj and the constants
 * of the butterfly with the cosines multiplied in. The products are formed in long double, before the one
 * rounding. For a prime from 11 on it holds the cosine and the sine of W^j for each pair of legs. The
 * generator has the same list (Fcp_stage.record). Its whole transforms use the records of the radices up
 * to 9. The record of a prime above 19 begins with the address of the numbers of that prime.
 *
 * @param lane  the column's place in the first vector of the record
 * @param R     the radix
 * @param t     the circle of N points
 * @param k     the twiddle of leg 1 is w^k
 */
static inline vfft_real *_fcp_record(vfft_real *lane, int R, const _fcp_circle_t *t, long long k)
{
    static const long double half = 0.70710678118654752440084436210484904L; //! sqrt(1/2)
    static const long double root = 0.55901699437494742410229341718281906L; //! sqrt(5) / 4
    //! The sine of a third of a turn, the sines of 1 and 2 fifths, and of 0 to 6 sevenths both.
    static const long double sin3 = 0.86602540378443864676372317075293618L;
    static const long double s1 = 0.95105651629515357211643933337938214L, s2 = 0.58778525229247312916870595463907277L;
    static const long double cos7[] = {
        1.0L, 0.62348980185873353052500488400423981L, -0.22252093395631440428890256449679476L,
        -0.90096886790241912623610231950744505L, -0.90096886790241912623610231950744505L,
        -0.22252093395631440428890256449679476L, 0.62348980185873353052500488400423981L };
    static const long double sin7[] = {
        0.0L, 0.78183148246802980870844452667405775L, 0.97492791218182360701813168299393122L,
        0.43388373911755812047576833284835875L, -0.43388373911755812047576833284835875L,
        -0.97492791218182360701813168299393122L, -0.78183148246802980870844452667405775L };
    long double c[5], r[5];
    int j, m;
    if (R == 9)
    {
        //! 3 x 3: the twiddles of the first three butterflies, then w^k times the ninth roots of one.
        lane = _fcp_record(lane, 3, t, 3 * k);
        lane = _fcp_record(lane, 3, t, k);
        lane = _fcp_record(lane, 3, t, k + t->N / 9);
        return _fcp_record(lane, 3, t, k - t->N / 9);
    }
    if (R > 19)
    {
        const _fcp_prime_t *p = _fcp_prime_of(R);
        memcpy(lane, &p, sizeof p);
        lane += 2 * _FCP_COLS;
        for (j = 0; j < R / 2; j++)
        {
            const vfft_cld_t w = _fcp_power(t, (2 * p->digit[j] > R ? p->digit[j] - R : p->digit[j]) * k);
            lane = _fcp_value(lane, w.re, 0);
            lane = _fcp_value(lane, -w.im, 0);
        }
        return lane;
    }
    if (R > 9)
    {
        //! The pairs in the sequence of the kernel (Fcp_stage.pair_digit): the digits are the powers of g.
        const int g = R == 13 ? 2 : R == 17 ? 3 : 4;
        int digit = 1;
        for (j = 0; j < R / 2; j++, digit = digit * g % R)
        {
            const vfft_cld_t w = _fcp_power(t, (2 * digit > R ? digit - R : digit) * k);
            lane = _fcp_value(lane, w.re, 0);
            lane = _fcp_value(lane, -w.im, 1);
        }
        return lane;
    }
    for (j = 1; j <= R / 2; j++) _fcp_turn(t, j * k, &c[j], &r[j]);
    switch (R)
    {
    case 3:
        lane = _fcp_value(lane, r[1], 1);
        lane = _fcp_value(lane, c[1], 0);
        lane = _fcp_value(lane, c[1] / 2, 0);
        lane = _fcp_value(lane, sin3 * c[1], 1);
        break;
    case 4:
        lane = _fcp_value(lane, r[2], 1);
        lane = _fcp_value(lane, c[2], 0);
        lane = _fcp_value(lane, r[1], 1);
        lane = _fcp_value(lane, c[1], 0);
        lane = _fcp_value(lane, c[1], 1);
        break;
    case 5:
        lane = _fcp_value(lane, r[1], 1);
        lane = _fcp_value(lane, r[2], 1);
        lane = _fcp_value(lane, c[2] / c[1], 0);
        lane = _fcp_value(lane, c[1], 0);
        lane = _fcp_value(lane, c[1] / 4, 0);
        lane = _fcp_value(lane, c[1] * root, 0);
        lane = _fcp_value(lane, c[2] * s2 / (c[1] * s1), 0);
        lane = _fcp_value(lane, c[1] * s1, 1);
        lane = _fcp_value(lane, c[2] * s1 / (c[1] * s2), 0);
        lane = _fcp_value(lane, c[1] * s2, 1);
        break;
    case 7:
        for (j = 1; j <= 3; j++) lane = _fcp_value(lane, r[j], 1);
        for (j = 1; j <= 3; j++) lane = _fcp_value(lane, c[j], 0);
        for (m = 1; m <= 3; m++)
        {
            for (j = 1; j <= 3; j++) lane = _fcp_value(lane, c[j] * cos7[j * m % 7], 0);
            for (j = 2; j <= 3; j++) lane = _fcp_value(lane, c[j] * sin7[j * m % 7] / (c[1] * sin7[m]), 0);
            lane = _fcp_value(lane, c[1] * sin7[m], 1);
        }
        break;
    case 8:
        lane = _fcp_value(lane, r[4], 1);
        lane = _fcp_value(lane, c[4], 0);
        lane = _fcp_value(lane, r[2], 1);
        lane = _fcp_value(lane, c[2], 0);
        lane = _fcp_value(lane, c[2], 1);
        lane = _fcp_value(lane, r[1], 1);
        lane = _fcp_value(lane, r[3], 1);
        lane = _fcp_value(lane, c[3] / c[1], 0);
        lane = _fcp_value(lane, c[1], 0);
        lane = _fcp_value(lane, c[1], 1);
        lane = _fcp_value(lane, half * c[1], 0);
        break;
    }
    return lane;
}

//! The vectors of a record.
static inline size_t _fcp_record_vectors(int R)
{
    return R == 3 ? 4 : R == 4 ? 5 : R == 5 ? 10 : R == 7 ? 24 : R == 8 ? 11 : R == 9 ? 16 : (size_t)(R > 19 ? R : R - 1);
}
//! @}

/*! Allocates memory that starts `offset` bytes into a 4 KB page. The place of a table within its page
 *  decides which of its loads the processor holds back for an earlier store with the same low twelve bits
 *  of the address. *mem receives what vfft_aligned_free takes. */
static inline char *_fcp_alloc_at(size_t bytes, size_t offset, void **mem)
{
    char *raw = (char *)vfft_aligned_alloc(bytes + 4096 + offset);
    *mem = raw;
    return raw ? (char *)(((uintptr_t)raw + 4095) & ~(uintptr_t)4095) + offset : NULL;
}

/*!
 * @brief Fills the table of a later stage: a record for every vector of its runs.
 *
 * @param tw      where the records go
 * @param t       the circle of N points
 * @param R       the radix
 * @param before  the points of a run before the stage
 * @param R0      the radix of the first stage: the runs consist of runs of the first stage
 */
static inline void _fcp_fill_records(char *tw, const _fcp_circle_t *t, int R, int before, int R0)
{
    const long long step = t->N / before / R; //! the twiddle of leg 1 of column k is w^(k step)
    const int padded = (int)(_fcp_run_bytes(R0) / _FCP_POINT);
    int run, i;
    for (run = 0; run < before; run += R0)
        for (i = 0; i < padded; i++)
        {
            const long long k = run + (i < R0 ? i : 0);
            _fcp_record((vfft_real *)tw + 2 * (i % _FCP_COLS), R, t, k * step);
            if (i % _FCP_COLS == _FCP_COLS - 1) tw += _fcp_record_vectors(R) * _FCP_VECTOR;
        }
}
//! The bytes of that table.
static inline size_t _fcp_records_bytes(int R, int before, int R0)
{
    return (size_t)(before / R0) * _fcp_run_bytes(R0) * _fcp_record_vectors(R);
}

//! Describes the middle stage of radix R after `before` points.
static inline _fcp_stage_t _fcp_middle(int R, int before, int R0, size_t tw)
{
    const _fcp_later_t *k = _fcp_later_of(R);
    _fcp_stage_t m;
    m.run[0] = k->middle[0];
    m.run[1] = k->middle[1];
    m.tw = tw;
    m.L = (size_t)(before / R0) * _fcp_run_bytes(R0);
    m.span = m.L * (size_t)R;
    return m;
}

//! Describes the last stage, of radix R, of a chain with `before` points in front of it.
static inline _fcp_last_t _fcp_last(int R, int before, int R0, size_t tw)
{
    const _fcp_later_t *k = _fcp_later_of(R);
    const size_t run = _fcp_run_bytes(R0);
    _fcp_last_t l;
    l.run[0] = k->last[0];
    l.run[1] = k->last[1];
    l.tw = tw;
    l.L = (size_t)(before / R0) * run;
    l.S = (size_t)before * _FCP_POINT;
    l.tail = R0 % _FCP_COLS;
    l.pieces = l.tail ? (size_t)(before / R0) : 1;
    l.vectors = l.L / l.pieces / _FCP_VECTOR;
    l.skip = l.tail ? (ptrdiff_t)((size_t)R0 * _FCP_POINT) - (ptrdiff_t)run : 0;
    return l;
}

/*! How many columns have negative numbers, when the stages from .. to - 1 read their digits. */
static inline int _fcp_below(const vfft_fcp_shape_t *z, int from, int to)
{
    int below = 0, weight = 1, s;
    for (s = to - 1; s >= from; s--)
    {
        below += (z->chain[s] - 1) / 2 * weight;
        weight *= z->chain[s];
    }
    return below;
}

/*! The place of the column with the number q among all columns, when the stages from .. to - 1 join them:
 *  its digits read in the other sequence. */
static inline int _fcp_place(const vfft_fcp_shape_t *z, int from, int to, int q)
{
    int place = 0, weight = 1, s;
    for (s = from; s < to; s++) weight *= z->chain[s];
    for (s = to - 1; s >= from; s--)
    {
        const int R = z->chain[s], low = (R - 1) / 2;
        const int digit = ((q + low) % R + R) % R - low;
        weight /= R;
        place += (digit < 0 ? digit + R : digit) * weight;
        q = (q - digit) / R;
    }
    return place;
}

/*!
 * @brief Creates a plain chain; NULL when the shape is not legal or memory runs out.
 *
 * @param N  the length
 * @param z  the shape
 */
static inline vfft_fcp_t *vfft_fcp_create(int N, const vfft_fcp_shape_t *z)
{
    vfft_fcp_t *p;
    _fcp_circle_t circle;
    size_t off[VFFT_FCP_MAX_NF], bytes = 0, run;
    int R0, s, i;
    if (!vfft_fcp_shape_legal(N, z)) return NULL;
    p = (vfft_fcp_t *)vfft_plain_calloc(1, sizeof *p);
    if (!p) return NULL;
    R0 = z->chain[0];
    run = _fcp_run_bytes(R0);
    p->N = N;
    p->shape = *z;
    p->first[0] = _fcp_first_of(R0)->run[0];
    p->first[1] = _fcp_first_of(R0)->run[1];
    p->columns = N / R0;
    p->below = _fcp_below(z, 1, z->nf);
    p->S = (size_t)p->columns * _FCP_POINT;
    p->plane_bytes = (size_t)p->columns * run;
    for (s = 1; s < z->nf; s++)
    {
        off[s] = bytes;
        bytes += _fcp_records_bytes(z->chain[s], _fcp_product(z, s), R0);
    }
    p->place = (unsigned *)vfft_plain_malloc((size_t)p->columns * sizeof *p->place);
    p->tw = _fcp_alloc_at(bytes, 1024, &p->tw_mem);
    p->plane_mem = vfft_apart_alloc(p->plane_bytes + 4096);
    p->plane = (char *)p->plane_mem;
    if (!p->place || !p->tw || !p->plane || !_fcp_circle_init(&circle, N))
    {
        vfft_fcp_destroy(p);
        return NULL;
    }
    for (i = 0; i < p->columns; i++) p->place[i] = (unsigned)((size_t)_fcp_place(z, 1, z->nf, i - p->below) * run);
    for (s = 1; s < z->nf; s++) _fcp_fill_records(p->tw + off[s], &circle, z->chain[s], _fcp_product(z, s), R0);
    _fcp_circle_free(&circle);

    //! The middle stages: those of a tile, those of a group, and the others.
    p->nmiddle = z->nf - 2;
    for (s = 0; s < p->nmiddle; s++) p->middle[s] = _fcp_middle(z->chain[s + 1], _fcp_product(z, s + 1), R0, off[s + 1]);
    p->in_tile = z->tile ? _fcp_stages_of(z, z->tile) - 1 : 0;
    p->in_group = z->group ? _fcp_stages_of(z, z->group) - 1 : p->in_tile;
    p->group = z->group ? (size_t)(z->group / R0) * run : p->plane_bytes;
    p->tile = z->tile ? (size_t)(z->tile / R0) * run : p->group;
    p->last = _fcp_last(z->chain[z->nf - 1], _fcp_product(z, z->nf - 1), R0, off[z->nf - 1]);
    return p;
}

/*! Sets a chain up to write its results past the caches, when it runs with two buffers. Returns 0 when memory
 *  runs out. The last stage reads and writes a value of each leg at the same place of the plane, unless the
 *  runs are padded: its results then need memory of their own. */
static inline int vfft_fcp_set_past(vfft_fcp_t *p)
{
    if (p->last.tail && !p->results)
    {
        p->results = (char *)vfft_aligned_alloc((size_t)p->N * _FCP_POINT);
        if (!p->results) return 0;
    }
    p->past = 1;
    return 1;
}

/*! Copies values to the output past the caches. The first and the last ones may share their lines with
 *  others, and go there by ordinary stores. _mm_sfence must follow before another thread reads the output. */
static inline void _fcp_past(char *out, const char *from, size_t bytes)
{
    if ((uintptr_t)out % _FCP_POINT) //! no stream of whole values begins there
    {
        memcpy(out, from, bytes);
        return;
    }
    for (; bytes && (uintptr_t)out % _FCP_VECTOR; bytes -= _FCP_POINT, out += _FCP_POINT, from += _FCP_POINT)
        memcpy(out, from, _FCP_POINT);
    for (; bytes >= _FCP_VECTOR; bytes -= _FCP_VECTOR, out += _FCP_VECTOR, from += _FCP_VECTOR)
        _mm256_stream_ps((float *)out, _mm256_loadu_ps((const float *)from));
    memcpy(out, from, bytes);
}

/*! The start of a work plane for a call: 2 KB away from the output, modulo 4 KB. With both at the same
 *  place within a page, the loads of the last stage from the plane would wait for its stores to the
 *  output. The plane's memory has 4 KB of slack for this. */
static inline char *_fcp_plane_for(char *plane, const void *zout)
{
    return plane + (((uintptr_t)zout + 2048 - (uintptr_t)plane) & (4096 - 64));
}

//! The values of the four columns around column 0 in their row 0: those of negative numbers stand at the end.
static inline void _fcp_around(float *to, const char *in, ptrdiff_t at, size_t bytes)
{
    const __m64 *x[_FCP_COLS];
    int i;
    for (i = 0; i < _FCP_COLS; i++, at += _FCP_POINT) x[i] = (const __m64 *)(in + at + (at < 0 ? (ptrdiff_t)bytes : 0));
    //! One store of the whole vector: the kernel loads all of it.
    _mm256_storeu_ps(to, _mm256_insertf128_ps(
                             _mm256_castps128_ps256(_mm_loadh_pi(_mm_loadl_pi(_mm_setzero_ps(), x[0]), x[1])),
                             _mm_loadh_pi(_mm_loadl_pi(_mm_setzero_ps(), x[2]), x[3]), 1));
}

/*!
 * @brief Runs the first stage on neighbouring columns.
 *
 * @param first  the kernel
 * @param in     the input
 * @param bytes  its size: element 0 of a column with a negative number is so much further on
 * @param S      the distance between the legs
 * @param at     the first column, as a distance from column 0; it may be negative
 * @param place  where the run of each column goes in the plane
 * @param n      how many groups of four columns
 * @param W      the plane
 */
static inline void _fcp_run_first(vfft_fcp_first_fn first, const char *in, size_t bytes, size_t S, ptrdiff_t at,
                                  const unsigned *place, size_t n, char *W)
{
    if (at < 0)
    {
        size_t k = (size_t)-at / _FCP_VECTOR; //! the groups with negative numbers alone
        if (k > n) k = n;
        if (k)
        {
            first(in + (ptrdiff_t)bytes + at, in + (ptrdiff_t)S + at, S, place, k, W);
            at += (ptrdiff_t)(k * _FCP_VECTOR);
            place += k * _FCP_COLS;
            n -= k;
        }
        if (n && at < 0)
        {
            float around[2 * _FCP_COLS];
            _fcp_around(around, in, at, bytes);
            first((const char *)around, in + (ptrdiff_t)S + at, S, place, 1, W);
            at += (ptrdiff_t)_FCP_VECTOR;
            place += _FCP_COLS;
            n--;
        }
    }
    if (n) first(in + at, in + (ptrdiff_t)S + at, S, place, n, W);
}

//! Runs the middle stages from..to - 1 on a piece of the plane.
static inline void _fcp_run_middle(const _fcp_stage_t *m, int from, int to, int bwd, char *piece, size_t bytes, const char *tw)
{
    for (; from < to; from++) m[from].run[bwd](piece, tw + m[from].tw, m[from].L, bytes / m[from].span);
}

//! Runs a last stage.
static inline void _fcp_run_last(const _fcp_last_t *l, int bwd, const char *z, char *out, const char *tw)
{
    l->run[bwd](z, out, tw + l->tw, l->L, l->S, l->pieces, l->vectors, l->skip, l->tail);
}

/*!
 * @brief Runs a chain. The two buffers may be one. After a run past the caches the caller must call
 *        _mm_sfence.
 *
 * @param p    the chain
 * @param bwd  0 forward, 1 backward; not normalized
 */
static inline void vfft_fcp_execute(const vfft_fcp_t *p, int bwd, const vfft_real *zin, vfft_real *zout)
{
    const char *in = (const char *)zin;
    const size_t bytes = (size_t)p->N * _FCP_POINT;
    const int whole = p->columns / _FCP_COLS, past = p->past && zin != zout;
    char *W = p->last.tail || past || zin == zout ? _fcp_plane_for(p->plane, zout) : (char *)zout;
    char *results = !past ? (char *)zout : p->results ? p->results : W;
    _fcp_run_first(p->first[bwd], in, bytes, p->S, -(ptrdiff_t)p->below * (ptrdiff_t)_FCP_POINT, p->place, (size_t)whole, W);
    if (p->columns % _FCP_COLS) //! the last group ends with the last column, and repeats some of the one before it
        _fcp_run_first(p->first[bwd], in, bytes, p->S,
                       (ptrdiff_t)(p->columns - _FCP_COLS - p->below) * (ptrdiff_t)_FCP_POINT,
                       p->place + p->columns - _FCP_COLS, 1, W);
    if (p->in_group)
    {
        size_t g, t;
        for (g = 0; g < p->plane_bytes; g += p->group)
        {
            for (t = 0; t < p->group; t += p->tile)
                _fcp_run_middle(p->middle, 0, p->in_tile, bwd, W + g + t, p->tile, p->tw);
            _fcp_run_middle(p->middle, p->in_tile, p->in_group, bwd, W + g, p->group, p->tw);
        }
    }
    _fcp_run_middle(p->middle, p->in_group, p->nmiddle, bwd, W, p->plane_bytes, p->tw);
    _fcp_run_last(&p->last, bwd, W, results, p->tw);
    if (past) _fcp_past((char *)zout, results, bytes);
}
/*!
 * @brief Makes the table of a stage over the columns of a plane (vfft_il2p_signed_col_fn).
 *
 * All columns of a row have the same twiddles, so the table has one record for each digit, with each
 * constant once: the two numbers that _fcp_value gives a column.
 *
 * @param L       the rows of a block, after the stage
 * @param R       the radix, one of a column kernel: the digits are the L / R rows of a block before it
 * @param values  receives the numbers in the record of a digit
 * @return the table, for vfft_aligned_free, or NULL when memory runs out
 */
static inline vfft_real *vfft_fcp_column_table(int L, int R, size_t *values)
{
    const size_t constants = _fcp_record_vectors(R), digits = (size_t)(L / R);
    //! In vectors, of which it fills the first column. Of the radices of the column kernels, 7 has the most, 24.
    vfft_real record[24 * 2 * _FCP_COLS];
    vfft_real *table = (vfft_real *)vfft_aligned_alloc(digits * constants * _FCP_POINT), *to = table;
    _fcp_circle_t t;
    size_t d, i;
    *values = 2 * constants;
    if (!table || !_fcp_circle_init(&t, L)) { vfft_aligned_free(table); return NULL; }
    for (d = 0; d < digits; d++)
    {
        _fcp_record(record, R, &t, (long long)d);
        for (i = 0; i < constants; i++, to += 2) memcpy(to, record + 2 * _FCP_COLS * i, _FCP_POINT);
    }
    _fcp_circle_free(&t);
    return table;
}

#else // VFFT_FCP_ON: the build has no kernels, and no stage asks for a table

static inline vfft_real *vfft_fcp_column_table(int L, int R, size_t *values) { (void)L; (void)R; (void)values; return NULL; }
#endif // VFFT_FCP_ON

#endif // VFFT_IL_FLATCP_H
