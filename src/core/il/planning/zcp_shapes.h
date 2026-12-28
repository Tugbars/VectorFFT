/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/*!
 * @file zcp_shapes.h
 * @brief The shapes of ZCP: those that the planner measures for a length or a lane-major batch, and
 *        the one that the estimate takes.
 *
 * A shape names the form of a transform and how it is cut (il/rank1/zcp.h, zcp_plan.h); a lane-major
 * batch has a cut, which is a shape, the lanes and the threads (il/rank1/zcv.h). Nothing here reads
 * the machine: the sizes of the caches are arguments, and the rules are stated in them. Only the
 * length at which one transform changes to two passes is the same on every CPU.
 *
 * The rules in short:
 * @verbatim
 *   stages     as few as possible: a stage is a sweep over the data. Those of radix 4 come first,
 *              where a stage has the fewest twiddles. On several threads and in a lane-major batch
 *              some come last: the last stage then writes the output at four places at a time, not
 *              at eight
 *   a line     its block, 64 bytes for each row, fills at most two thirds of the L1 cache; the
 *              rest is for the twiddles. Where the input and the output do not fit the L2 cache
 *              together, the block has 32 or 64 rows: every row is a stream that the hardware has to
 *              prefetch, and it follows only some tens of them
 *   a group    half of the L2 cache, and only where the whole plane does not fit the L2 cache
 *   threads    where the transform and its two copies fit the L1 caches of all the threads
 *              together, or where it is so long that the one meeting of the threads costs little; a
 *              lane-major batch where it fills more than half of the L1 cache
 *   lanes      two lines of the plane at a time: they share one load of the twiddles. On several
 *              threads one line, where the lanes of a thread are few
 *   a tile     of a lane-major batch fills at most two thirds of the L1 cache, or, where the plane
 *              of its lanes does not fit the L2 cache, half of that
 *   two passes one transform above a plane of 8 MB, where the stages end, and on several threads one that
 *              is a few times as large as the L2 cache; a lane-major batch where the stages would sweep
 *              a plane beyond the L2 cache more often than twice
 * @endverbatim
 *
 * In a build without the kernels no length has a shape.
 */
#ifndef VFFT_ZCP_SHAPES_H
#define VFFT_ZCP_SHAPES_H
#include <limits.h>
#include "il/rank1/zcp_plan.h"

#define VFFT_ZCP_SHAPES_MAX 256 //!< the most shapes that a length has (vfft_zcp_shapes)
#define VFFT_ZCV_CUTS_MAX 512   //!< the most cuts that a lane-major batch has (vfft_zcv_cuts)

#if VFFT_ZCP_ON

//! Tells whether some bytes fill at most two thirds of a cache.
static inline int _zcp_two_thirds(long long bytes, long cache) { return 3 * bytes <= 2 * (long long)cache; }

//! The longest line whose block fills at most two thirds of the L1 cache; 512 rows is the limit of the kernels.
static inline int _zcp_line_max(long l1d)
{
    int line = 64;
    while (line < 512 && _zcp_two_thirds(2LL * line * (long long)_ZCP_LINE, l1d)) line *= 2;
    return line;
}

/*!
 * @brief The shape of one transform on one thread.
 *
 * From a plane of 32 KB on it runs on line blocks. Where the input and the output, or one buffer and the
 * plane, fit the L2 cache together, the stages after the line are 8.8, 8.8.8 or 4.8.8.8. The line takes
 * what these leave: at most 256 rows before 8.8, and before the others as many as the L1 cache holds.
 * A longer transform has blocks of few rows (vfft_zcp_past_l2_shape).
 */
static inline void _zcp_shape_one(int N, long l1d, long l2, vfft_zcp_shape_t *z)
{
    static const vfft_zcp_shape_t small[] = {
#ifdef VFFT_FLOAT
        { 3, { 8, 8, 8 }, 0, 0, 0 },       // 512, 1024 and 2048: each has a kernel for the whole transform
        { 4, { 8, 8, 4, 4 }, 0, 0, 0 },
        { 4, { 8, 8, 8, 4 }, 0, 0, 0 },
#elif VFFT_ZCP_WIDE
        { 0, { 0 }, 0, 0, 0 },             // 256 points run on another engine; 512 and 1024 have a kernel
        { 3, { 8, 8, 8 }, 0, 0, 0 },
        { 4, { 8, 8, 4, 4 }, 0, 0, 0 },
#else
        { 3, { 4, 8, 8 }, 0, 0, 0 },       // 256 and 1024 have a kernel for the whole transform,
        { 0, { 0 }, 0, 0, 0 },             // and 512 a function of its own
        { 4, { 4, 8, 8, 4 }, 0, 0, 0 },
#endif
    };
    int rest;
    memset(z, 0, sizeof *z);
    if (_zcp_own_kernel(N) >= 0)
    {
        z->nf = 1;
        z->chain[0] = N;
        return;
    }
    if (N < VFFT_ZCP_BLOCKS_MIN)
    {
        *z = small[_zcp_lg(N) + 3 - _zcp_lg(VFFT_ZCP_BLOCKS_MIN)]; //! the three lengths below the line blocks
        return;
    }
    if (2 * N * (long long)_ZCP_POINT > l2)
    {
        vfft_zcp_past_l2_shape(N, l2, z);
        return;
    }
    rest = N / 64 <= 256 ? 64 : N / 512 <= _zcp_line_max(l1d) ? 512 : 2048;
    _zcp_add_part(z, N / rest, 0);
    _zcp_add_part(z, rest, 0);
    z->line = N / rest;
}

/*!
 * @brief The shape of one transform on several threads: line blocks, then strips of the plane.
 *
 * The threads share out both parts, so each part needs a strip for every thread. What else decides the
 * length of the line depends on the CPU:
 * - A thread owns a piece of every row of the caller's array. Where the prefetcher of the L2 cache runs on
 *   past the end of a piece, it takes the first lines of the neighbour's piece away from the neighbour. There
 *   the parts are of equal length, and the line gets more points only where a piece would have 256 bytes or
 *   less. The strips keep 64 rows, which are three stages.
 * - Elsewhere a row of 1 KB is best. The strips step from row to row, and rows of 4 KB, a page each, take up
 *   to twice the time.
 *
 * The strips end with their stages of radix 4. Where the plane fits the L2 cache, a last part of radix 8
 * alone has three stages of radix 4 in place of its last two: the last stage then writes to four rows at a
 * time and not to eight. Where short pieces cost time, rows of 1 KB keep the two stages.
 *
 * @param short_runs  1 where short pieces cost nothing (vfft_cpu_short_runs)
 */
static inline void _zcp_shape_threads(int N, int T, int short_runs, long l1d, long l2, vfft_zcp_shape_t *z)
{
    const int half = 1 << (_zcp_lg(N) + 1) / 2, top = _zcp_line_max(l1d);
    const int strips = T * _ZCP_STRIP_COLS; //!< the fewest points of a row, and the fewest rows, for T threads
    const int want = short_runs ? strips : (int)(256 / _ZCP_POINT) * T + 1; //!< a piece of more than 256 bytes
    int rest;
    memset(z, 0, sizeof *z);
    z->line = short_runs ? (int)(1024 / _ZCP_POINT) : half;
    if (z->line > top) z->line = top;
    while (z->line < want && z->line < top && N / (2 * z->line) >= (strips > 64 ? strips : 64)) z->line *= 2;
    rest = N / z->line;
    _zcp_add_part(z, z->line, 0);
    if (_zcp_lg(rest) % 3 == 0 && rest >= 64 && N * (long long)_ZCP_POINT <= l2 &&
        (short_runs || z->line * (int)_ZCP_POINT > 1024))
    {
        if (rest > 64) _zcp_add_part(z, rest / 64, 0);
        z->chain[z->nf++] = 4;
        z->chain[z->nf++] = 4;
        z->chain[z->nf++] = 4;
    }
    else
        _zcp_add_part(z, rest, VFFT_ZCP_MAX_NF);
}

/*!
 * @brief The shape that the estimate takes for one transform.
 *
 * @param N        the length, one that the engine has (vfft_zcp_band)
 * @param T        the threads that the transform may use
 * @param inplace  1 for one buffer
 * @param short_runs  1 where short pieces cost the threads nothing (vfft_cpu_short_runs)
 * @param l1d, l2  the sizes of the caches in bytes
 * @param z        out: the shape
 * @return the threads that the shape is for: 1 or T
 */
static inline int vfft_zcp_shape_of(int N, int T, int inplace, int short_runs, long l1d, long l2, vfft_zcp_shape_t *z)
{
    const long long bytes = N * (long long)_ZCP_POINT;
    /* Two passes. One thread takes them where the stages end. On several threads they are ahead sooner:
     * with one buffer from twice the L2 cache on, with two from four times. Where short pieces cost
     * nothing the stages keep their lead up to four times with one buffer too. */
    if (VFFT_ZCP_LONG && (N > VFFT_ZCP_STAGES_MAX || (T > 1 && N >= 1 << 16 && bytes >= (inplace && !short_runs ? 2LL : 4LL) * l2)))
    {
        memset(z, 0, sizeof *z);
        z->nf = 2;
        z->chain[0] = vfft_zcp_long_n1(N, 1, T);
        z->chain[1] = N / z->chain[0];
        return T;
    }
    /* Several threads. Either the input, the plane and the output fit the L1 caches of all the
     * threads together, where one thread would work in its L2 cache; or the transform is long, and
     * the one meeting of the threads is a small part of its time. Two threads save less, so they
     * need a longer transform. Between the two the threads lose lines to each other's prefetchers;
     * where they do not, every length from the first on takes them. */
    if (T > 1 && N >= 2 * VFFT_ZCP_BLOCKS_MIN &&
        (short_runs || 3 * bytes <= T * (long long)l1d || bytes >= (T >= 4 ? 5 : 10) * (long long)l1d))
    {
        _zcp_shape_threads(N, T, short_runs, l1d, l2, z);
        return T;
    }
    _zcp_shape_one(N, l1d, l2, z);
    return 1;
}

//! Adds a shape to a list, where it is legal; a list that is full counts on.
static inline void _zcp_push(int N, const vfft_zcp_shape_t *z, vfft_zcp_shape_t *out, int max, int *n)
{
    int i;
    if (!vfft_zcp_plan_legal(N, z, 1)) return;
    for (i = 0; i < *n && i < max; i++)
        if (vfft_zcp_shape_same(&out[i], z)) return;
    if (*n < max) out[*n] = *z;
    (*n)++;
}

/*!
 * @brief Lists the shapes that the planner measures for a length.
 *
 * The function of the length, where there is one. Then the chains of radix 4 and 8 in every
 * sequence: those of the fewest stages, and while the plane fits the L2 cache also those of one
 * stage more. From a plane of 32 KB on each comes with every line that has a kernel, below 64 KB
 * also without one, and beyond the L2 cache with a group and without. Then the shapes of the
 * estimate: where the L1 cache holds no long line they have a stage more than the others. The two
 * passes stand on the list from 65536 points on where the plane does not fit the L2 cache, at the
 * split of the estimate and its neighbours. The list is the same for every thread count: at T
 * threads each shape is measured on one thread and on all.
 *
 * @param N        the length
 * @param l1d, l2  the sizes of the caches in bytes
 * @param out      receives the shapes
 * @param max      the room in out
 * @return how many shapes there are; more than max when the room was too small
 */
static inline int vfft_zcp_shapes(int N, long l1d, long l2, vfft_zcp_shape_t *out, int max)
{
    vfft_zcp_shape_t z;
    int n = 0, lg, more, i;
    if (!vfft_zcp_band(N)) return 0;
    lg = _zcp_lg(N);
    memset(&z, 0, sizeof z);
    z.nf = 1;
    z.chain[0] = N;
    _zcp_push(N, &z, out, max, &n);
    for (more = 0; N >= 256 && N <= VFFT_ZCP_STAGES_MAX && more < (N * (long long)_ZCP_POINT <= l2 ? 2 : 1); more++)
    {
        //! One stage more: two of radix 8 become three of radix 4.
        int fours, nf = _zcp_fewest(lg, &fours);
        unsigned order;
        nf += more;
        fours += 3 * more;
        if (nf > VFFT_ZCP_MAX_NF || fours > nf) break;
        //! Bit s of order is 1 where stage s has radix 4.
        for (order = 0; order < 1u << nf; order++)
        {
            int s, set = 0;
            for (s = 0; s < nf; s++) set += order >> s & 1;
            if (set != fours) continue;
            memset(&z, 0, sizeof z);
            z.nf = nf;
            for (s = 0; s < nf; s++) z.chain[s] = order >> s & 1 ? 4 : 8;
            if (N < 2 * VFFT_ZCP_BLOCKS_MIN)
            {
                _zcp_push(N, &z, out, max, &n);
                for (i = 0; i < (int)(sizeof _zcp_whole_kernels / sizeof _zcp_whole_kernels[0]); i++)
                    if (_zcp_product(_zcp_whole_kernels[i].shape.chain, _zcp_whole_kernels[i].shape.nf) == N)
                        _zcp_push(N, &_zcp_whole_kernels[i].shape, out, max, &n);
                if (N < VFFT_ZCP_BLOCKS_MIN) continue;
            }
            for (s = 2; s <= 3; s++)
            {
                z.line = (int)_zcp_product(z.chain, s);
                z.group = 0;
                _zcp_push(N, &z, out, max, &n);
                z.group = _zcp_group(N, &z, l2);
                _zcp_push(N, &z, out, max, &n);
            }
        }
    }
    if (N <= VFFT_ZCP_STAGES_MAX)
    {
        //! As for a cache that holds everything, with a group and without; and as it is.
        _zcp_shape_one(N, l1d, LONG_MAX, &z);
        _zcp_push(N, &z, out, max, &n);
        z.group = _zcp_group(N, &z, l2);
        _zcp_push(N, &z, out, max, &n);
        _zcp_shape_one(N, l1d, l2, &z);
        _zcp_push(N, &z, out, max, &n);
        if (N >= 2 * VFFT_ZCP_BLOCKS_MIN)
        {
            //! As for eight threads, 16 and 32, on either kind of CPU.
            for (i = 0; i < 6; i++)
            {
                _zcp_shape_threads(N, 8 << i / 2, i & 1, l1d, l2, &z);
                _zcp_push(N, &z, out, max, &n);
            }
        }
    }
    if (N >= 1 << 16 && (N >= VFFT_ZCP_STAGES_MAX || N * (long long)_ZCP_POINT > l2))
    {
        const int n1 = vfft_zcp_long_n1(N, 1, 1);
        for (i = -1; i <= 1; i++)
        {
            memset(&z, 0, sizeof z);
            z.nf = 2;
            z.chain[0] = i < 0 ? n1 / 2 : n1 << i;
            z.chain[1] = N / z.chain[0];
            _zcp_push(N, &z, out, max, &n);
        }
    }
    return n;
}

/*!
 * @name Lane-major batches: K transforms side by side
 * @{
 */

//! The lanes of the busiest of T threads that take `lanes` lanes at a time.
static inline int _zcv_busiest(size_t K, int T, int lanes) { return ((int)K / lanes + T - 1) / T * lanes; }

/*! The tile of the stages on some lanes. Where their plane fits the L2 cache: the most leading stages
 *  that fill at most two thirds of the L1 cache. Else: the most that fill at most half of the L2
 *  cache, so that few stages are left to sweep the plane. 0 where the plane needs no tile. */
static inline int _zcv_tile(int N, const vfft_zcp_shape_t *z, int lanes, long l1d, long l2)
{
    const long long element = lanes * (long long)_ZCP_POINT;
    int s, tile = 0;
    if (_zcp_two_thirds(N * element, l1d)) return 0;
    for (s = 2; s < z->nf; s++)
    {
        const long points = _zcp_product(z->chain, s);
        if (N * element <= l2 ? _zcp_two_thirds(points * element, l1d) : 2 * points * element <= l2) tile = (int)points;
    }
    return tile;
}

/*! The stages on some lanes, and their tile. The last stage has radix 4 where the length has one, unless
 *  the chain with all of radix 4 at its start has a larger tile. */
static inline void _zcv_stages(int N, int lanes, long l1d, long l2, vfft_zcp_shape_t *z)
{
    vfft_zcp_shape_t first;
    memset(&first, 0, sizeof first);
    memset(z, 0, sizeof *z);
    _zcp_add_part(&first, N, 0);
    _zcp_add_part(z, N, 1);
    first.tile = _zcv_tile(N, &first, lanes, l1d, l2);
    z->tile = _zcv_tile(N, z, lanes, l1d, l2);
    if (first.tile > z->tile) *z = first;
}

//! Tells whether a batch runs in two passes: `rows` is the size of one line of its lanes in bytes.
static inline int _zcv_two_passes(int N, size_t K, int T, long l2)
{
    const long long rows = N * (long long)_ZCP_LINE;
    if (!VFFT_ZCP_LONG || N < 1 << 16) return 0;
    /* Two passes go through the memory twice. The stages do so once for the tiles and once for each
     * stage behind them, and they are ahead while that is no more. The limit is twice as high for two
     * lines of lanes on one thread. Several threads share the bus to the memory, more lanes than go
     * through the stages at a time need a plane beside the two buffers, and with one line of lanes every
     * line loads its twiddles alone. */
    return N > VFFT_ZCP_STAGES_MAX || rows >= (T == 1 && K == 2 * (size_t)_ZCV_LANES ? 4LL : 2LL) * l2;
}

/*!
 * @brief Tells whether the threads cut the transforms themselves, instead of taking some lanes each.
 *
 * All threads then work alike, whatever the number of lanes, but they meet once, before the last stage.
 * It pays where no thread would have more than two lines of lanes, and where these are enough work beside
 * the meeting: ten times the L1 cache. By lanes, one line is work for one thread and two for two. There a
 * shorter transform is enough, since more of the threads take part; more than eight threads count as
 * eight.
 */
static inline int _zcv_by_phases(int N, size_t K, int T, long l1d)
{
    const int lanes = _zcv_busiest(K, T, _ZCV_LANES);
    const size_t two = 2 * (size_t)_ZCV_LANES; //! the lanes of two lines
    long long work = N * (long long)lanes * (long long)_ZCP_POINT;
    if (T < 2 || K > 32 || K > two * (size_t)T) return 0;
    if (K <= two) work = work * (T < 8 ? T : 8) * lanes / (int)K;
    return work >= 10LL * l1d;
}

/*! The lanes that the stages take at a time. On several threads one line, where the busiest thread then
 *  has fewer lanes, or where its lanes fill at most a quarter of the L2 cache. */
static inline int _zcv_lanes(int N, size_t K, int T, long l2)
{
    const int one = _ZCV_LANES, two = 2 * _ZCV_LANES, most = _zcv_busiest(K, T, two);
    if (K == (size_t)one) return one;
    return T > 1 && (_zcv_busiest(K, T, one) < most || 4 * N * (long long)most * (long long)_ZCP_POINT <= l2) ? one : two;
}

//! Gives a cut up to T threads: no more than it has pieces for.
static inline void _zcv_set_threads(int N, size_t K, int T, vfft_zcv_cut_t *c)
{
    const int pieces = vfft_zcv_pieces(N, K, c);
    c->threads = T < pieces ? T : pieces;
}

/*!
 * @brief The cut that the estimate takes for a lane-major batch.
 *
 * @param N        the length, and
 * @param K        the lanes: a batch that the engine has (vfft_zcp_band_lanes)
 * @param T        the threads that the batch may use
 * @param l1d, l2  the sizes of the caches in bytes
 * @param c        out: the cut
 */
static inline void vfft_zcv_cut_of(int N, size_t K, int T, long l1d, long l2, vfft_zcv_cut_t *c)
{
    memset(c, 0, sizeof *c);
    //! Half of the L1 cache or less is not enough work for a second thread.
    if (2 * N * (long long)K * (long long)_ZCP_POINT <= l1d) T = 1;
    if (_zcv_two_passes(N, K, T, l2))
    {
        c->shape.nf = 2;
        c->shape.chain[0] = vfft_zcp_long_n1(N, (int)K, T);
        c->shape.chain[1] = N / c->shape.chain[0];
    }
    else if (_zcv_short_kernel(N, K) >= 0)
    {
        c->shape.nf = 1;
        c->shape.chain[0] = N;
    }
    else if (_zcv_by_phases(N, K, T, l1d))
    {
        //! The pieces of a transform are as many as the radix of its last stage.
        c->phases = 1;
        c->lanes = K >= 2 * (size_t)_ZCV_LANES ? 2 * _ZCV_LANES : _ZCV_LANES;
        _zcp_add_part(&c->shape, N, 0);
        c->shape.tile = N / c->shape.chain[c->shape.nf - 1];
    }
    else
    {
        c->lanes = _zcv_lanes(N, K, T, l2);
        _zcv_stages(N, c->lanes, l1d, l2, &c->shape);
    }
    _zcv_set_threads(N, K, T, c);
}

/*! Adds a cut to a list, where it is legal, with as many of its threads as it has pieces for; a list
 *  that is full counts on. */
static inline void _zcv_push(int N, size_t K, const vfft_zcv_cut_t *cut, vfft_zcv_cut_t *out, int max, int *n)
{
    vfft_zcv_cut_t c = *cut;
    int i;
    if (!_zcv_form_legal(N, K, cut)) return;
    _zcv_set_threads(N, K, cut->threads, &c);
    if (cut->threads > 1 && c.threads == 1) return; //! the list has it already, on one thread
    for (i = 0; i < *n && i < max; i++)
        if (vfft_zcv_cut_same(&out[i], &c)) return;
    if (*n < max) out[*n] = c;
    (*n)++;
}

/*!
 * @brief Lists the cuts that the planner measures for a lane-major batch on T threads.
 *
 * Each on one thread, and at T > 1 also on all, or on as many as it has pieces for. The short kernel,
 * where there is one. The chains of the fewest stages of radix 8 and 4 in every sequence, on one line of
 * lanes and on two, with the tile of the estimate, with the one for the other cache, and without; and where
 * no thread needs more than two lines, the threads that cut the transforms. The two passes, at the split
 * of the estimate and its neighbours.
 *
 * @param N, K     the batch
 * @param T        its threads
 * @param l1d, l2  the sizes of the caches in bytes
 * @param out      receives the cuts
 * @param max      the room in out
 * @return how many cuts there are; more than max when the room was too small
 */
static inline int vfft_zcv_cuts(int N, size_t K, int T, long l1d, long l2, vfft_zcv_cut_t *out, int max)
{
    vfft_zcv_cut_t c;
    int n = 0, all, i, s, lanes;
    if (!vfft_zcp_band_lanes(N, K)) return 0;
    for (all = 0; all < (T > 1 ? 2 : 1); all++)
    {
        const int threads = all ? T : 1;
        int fours, nf = _zcp_fewest(_zcp_lg(N), &fours);
        unsigned order;
        memset(&c, 0, sizeof c);
        c.threads = threads;
        c.shape.nf = 1;
        c.shape.chain[0] = N;
        _zcv_push(N, K, &c, out, max, &n);
        for (order = 0; N >= 256 && N <= VFFT_ZCP_STAGES_MAX && order < 1u << nf; order++)
        {
            int set = 0;
            for (s = 0; s < nf; s++) set += order >> s & 1;
            if (set != fours) continue;
            memset(&c, 0, sizeof c);
            c.shape.nf = nf;
            for (s = 0; s < nf; s++) c.shape.chain[s] = order >> s & 1 ? 4 : 8;
            for (lanes = _ZCV_LANES; lanes <= 2 * _ZCV_LANES; lanes += _ZCV_LANES)
            {
                const long long plane = N * (long long)lanes * (long long)_ZCP_POINT;
                c.lanes = lanes;
                c.threads = threads;
                c.shape.tile = 0;
                _zcv_push(N, K, &c, out, max, &n);
                c.shape.tile = _zcv_tile(N, &c.shape, lanes, l1d, l2);
                _zcv_push(N, K, &c, out, max, &n);
                //! The same as if the L2 cache held the plane, or did not.
                c.shape.tile = _zcv_tile(N, &c.shape, lanes, l1d, plane <= l2 ? (long)(plane / 2) : (long)plane);
                _zcv_push(N, K, &c, out, max, &n);
                if (all && K <= 2 * (size_t)_ZCV_LANES * (size_t)T)
                {
                    c.phases = 1;
                    c.shape.tile = N / c.shape.chain[nf - 1];
                    _zcv_push(N, K, &c, out, max, &n);
                    c.phases = 0;
                }
            }
        }
        for (i = -1; N >= 1 << 16 && i <= 1; i++)
        {
            const int n1 = vfft_zcp_long_n1(N, (int)K, threads);
            memset(&c, 0, sizeof c);
            c.threads = threads;
            c.shape.nf = 2;
            c.shape.chain[0] = i < 0 ? n1 / 2 : n1 << i;
            c.shape.chain[1] = N / c.shape.chain[0];
            _zcv_push(N, K, &c, out, max, &n);
        }
    }
    return n;
}
//! @}

#else // VFFT_ZCP_ON

static inline int vfft_zcp_shape_of(int N, int T, int inplace, int short_runs, long l1d, long l2, vfft_zcp_shape_t *z)
{
    (void)N; (void)T; (void)inplace; (void)short_runs; (void)l1d; (void)l2;
    memset(z, 0, sizeof *z);
    return 0;
}
static inline int vfft_zcp_shapes(int N, long l1d, long l2, vfft_zcp_shape_t *out, int max)
{
    (void)N; (void)l1d; (void)l2; (void)out; (void)max;
    return 0;
}
static inline void vfft_zcv_cut_of(int N, size_t K, int T, long l1d, long l2, vfft_zcv_cut_t *c)
{
    (void)N; (void)K; (void)T; (void)l1d; (void)l2;
    memset(c, 0, sizeof *c);
}
static inline int vfft_zcv_cuts(int N, size_t K, int T, long l1d, long l2, vfft_zcv_cut_t *out, int max)
{
    (void)N; (void)K; (void)T; (void)l1d; (void)l2; (void)out; (void)max;
    return 0;
}
#endif // VFFT_ZCP_ON

#endif // VFFT_ZCP_SHAPES_H
