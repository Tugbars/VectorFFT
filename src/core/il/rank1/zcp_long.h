/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/*!
 * @file zcp_long.h
 * @brief The longest transforms of ZCP (il/rank1/zcp.h) and the longest batches side by side, in two
 *        passes over the memory: 65536 to 16777216 points a transform, on one thread or on several.
 *
 * The idea. A transform that does not fit the caches spends most of its time on moving its values in
 * and out of the memory. Here they move twice, whatever the length. With N = n1 n2 the input is a
 * matrix of n1 rows and n2 columns:
 * @verbatim
 *   pass 1   takes a strip of w1 columns, their transforms of n1 points, and writes the results,
 *            numbered k1, to the middle plane
 *   pass 2   takes a block of w2 values of k1 out of the middle plane, multiplies the value of k1
 *            in column j by W_N^(k1 j), takes the transforms of n2 points along j, and writes
 *            them to the output in natural order
 * @endverbatim
 * Each strip, and each block, goes through a buffer of its thread, 16 w n bytes, which is meant for
 * the L2 cache. A kernel takes no fewer than 16 columns, so a pass of 4096 points needs 1 MB of it.
 * The n = 64 A points of a pass, A = 4 to 64, are 64 groups of A points that stand 64 apart:
 * @verbatim
 *   step A   the DFTs of A points of every group: out of the memory, into the buffer
 *   step B   the DFTs of 64 points across the groups: out of the buffer, into the memory
 * @endverbatim
 * The stages inside a step run in a second buffer, which is meant for the L1 cache: up to 16 KB, and up
 * to 32 KB side by side. The steps are the kernels zcp_long_* and zcv_long_* of the generator
 * (lib/gen/zcp_long.ml); this file has their tables and the loops around them.
 *
 * Numbers of columns, and of values in a line, are given here for double precision; in single precision
 * they are twice as large, and the bytes the same. There a line has the order 0, 1, 4, 5, 2, 3, 6, 7.
 *
 * The middle plane. It holds lines of 64 bytes: the real parts of 4 values, then their imaginary
 * parts, in the order 0, 2, 1, 3. It stands in one of two places:
 * @verbatim
 *   in the output     No third array goes through the caches. The line of k1 and of the columns j ..
 *                     j + 3 lies in row j + k1 % 4, from place k1 - k1 % 4 on. These are lines
 *                     that pass 2 writes for the same block. It needs two buffers.
 *   in a plane of     In tiles of one strip by one block. The tiles of a block are neighbours, so
 *   its own           pass 1 writes a row of a tile at a time, and pass 2 reads a block from its
 *                     start to its end.
 * @endverbatim
 *
 * Stores past the caches. An ordinary store to a line that no cache holds first reads that line from
 * the memory. Where the arrays do not fit the L3 cache together, both passes write with non-temporal
 * stores, which save the read. A part of the middle plane that the L3 cache can hold (`kept`) is
 * written with ordinary stores all the same: pass 2 finds it there, and starts with it.
 *
 * Prefetches. Step A of each pass reads a few lines at each of 4 or 8 places that are far apart, then
 * the next few at each. The prefetchers of the hardware do not foresee these lines, so the kernels
 * fetch them ahead: some groups or units ahead into the L2 cache, or a few butterflies ahead into the
 * L1 cache alone.
 *
 * Side by side. K transforms, element j of transform k at place j K + k, are one matrix with n2 K
 * columns. A line of the middle plane then holds one point of 4 transforms, nothing is transposed
 * between the passes, and one table of twiddles serves all transforms. K is 4, 8, 16, 32 or 64, in single
 * precision from 8 on.
 *
 * Backward is the forward transform with the real and the imaginary parts exchanged in the input
 * and in the output: step A of pass 1 and step B of pass 2 have a kernel for each direction, and
 * everything between them serves both. Not normalized.
 *
 * Threads. The strips are shared out among the threads, and then the blocks. No block can start
 * before the last strip is done, so each pass is one hand-out of the pool. The bits of the result
 * depend on n1 alone, not on the threads nor on the other fields of the shape.
 *
 * Only vfft.c includes this file: it includes common/support/threads.h, whose state belongs to one
 * translation unit.
 */
#ifndef VFFT_ZCP_LONG_H
#define VFFT_ZCP_LONG_H
#include "zcp.h" // VFFT_ZCP_ON: whether this build has the kernels

#if VFFT_ZCP_LONG
#include "common/support/threads.h" // the thread pool
#include "common/support/zalloc.h"  // aligned allocation
#include "tw_exact.h"               // cos and sin, rounded once
#include <immintrin.h>              // _mm_sfence
#include <stddef.h>
#include <stdint.h>
#include <string.h>
#include VFFT_ZCP_REGISTRY_H // the kernels

//! How a transform is cut, and how its values go through the caches. The caller chooses it. A flag is 0 or 1.
typedef struct
{
    int n1;            //!< the points of pass 1; pass 2 has N / n1. Each is a power of two, 256 to 4096
    int w1, w2;        //!< the columns of a strip and of a block, all transforms counted: 1, 2 or 4 calls of a kernel
    int own_plane;     //!< 1: the middle values have a plane of their own; 0: they stand in the output
    int stream_middle; //!< 1: pass 1 writes past the caches; 0: with ordinary stores
    int stream_out;    //!< the same for pass 2
    int kept;          //!< 64ths of an own plane that pass 1 writes with ordinary stores all the same
    int ahead1;        //!< how far pass 1 fetches ahead, 0 for not at all: up to 63 groups, or butterflies
    int ahead2;        //!< the same for pass 2: up to 15 units, or butterflies
    int non_temporal;  //!< 1: the distances count butterflies, and the lines go to the L1 cache alone; 0: to the L2
} vfft_zcp_long_shape_t;

/*!
 * @name The kernels
 * Every distance is in bytes. A pointer needs no alignment, but a stream form writes only to places
 * that are multiples of 32 bytes.
 * @{
 */
typedef void (*vfft_zcp_long_first_fn)(const char *in, size_t leg, char *work, char *out, size_t row,
                                       const vfft_real *tw, ptrdiff_t ahead, int lead);
typedef void (*vfft_zcp_long_second_fn)(const char *in, ptrdiff_t leg, ptrdiff_t lane, const vfft_real *tw,
                                        int quad, char *work, char *out, size_t row, size_t group,
                                        char *temp, ptrdiff_t ahead, int lead);
typedef void (*vfft_zcp_long_side_fn)(const char *in, ptrdiff_t leg, const ptrdiff_t *point,
                                      const vfft_real *tw, int quad, char *work, char *out, size_t row,
                                      size_t group, char *temp, ptrdiff_t ahead, int lead);
typedef void (*vfft_zcp_long_plane_fn)(const char *in, size_t group, const vfft_real *tw, char *work,
                                       char *out, const ptrdiff_t *place, ptrdiff_t line, int kept);
typedef void (*vfft_zcp_long_out_fn)(const char *in, size_t group, const vfft_real *tw, char *work,
                                     char *out, const ptrdiff_t *place);

//! The forms of a kernel of step A: without prefetches, with prefetches to the L2, to the L1 alone.
#define _ZCP_LONG_FORMS(stem, end) \
    { VFFT_IL_SYM(stem##end), VFFT_IL_SYM(stem##_l2##end), VFFT_IL_SYM(stem##_nta##end) }

//! Step A of pass 1, by A = 4 .. 64 and by direction.
#define _ZCP_LONG_FIRST(A) { _ZCP_LONG_FORMS(zcp_long_first_##A, _fwd), _ZCP_LONG_FORMS(zcp_long_first_##A, _bwd) }
static const vfft_zcp_long_first_fn _zcp_long_first[5][2][3] = {
    _ZCP_LONG_FIRST(4), _ZCP_LONG_FIRST(8), _ZCP_LONG_FIRST(16), _ZCP_LONG_FIRST(32), _ZCP_LONG_FIRST(64)
};
#undef _ZCP_LONG_FIRST

//! Step A of pass 2 for one transform, by A.
static const vfft_zcp_long_second_fn _zcp_long_second[5][3] = {
    _ZCP_LONG_FORMS(zcp_long_second_4, ), _ZCP_LONG_FORMS(zcp_long_second_8, ),
    _ZCP_LONG_FORMS(zcp_long_second_16, ), _ZCP_LONG_FORMS(zcp_long_second_32, ),
    _ZCP_LONG_FORMS(zcp_long_second_64, )
};

//! Step A of pass 2 side by side, by A and by the lines that a call takes at one time, 1 or 2.
#define _ZCP_LONG_SIDE(A) { _ZCP_LONG_FORMS(zcv_long_second_##A##_v1, ), _ZCP_LONG_FORMS(zcv_long_second_##A##_v2, ) }
static const vfft_zcp_long_side_fn _zcp_long_side[5][2][3] = {
    _ZCP_LONG_SIDE(4), _ZCP_LONG_SIDE(8), _ZCP_LONG_SIDE(16), _ZCP_LONG_SIDE(32), _ZCP_LONG_SIDE(64)
};
#undef _ZCP_LONG_SIDE

//! Step B of pass 1: ordinary stores, past the caches, and the first `kept` results ordinary.
static const vfft_zcp_long_plane_fn _zcp_long_plane[3] = {
    VFFT_IL_SYM(zcp_long_points64_plane), VFFT_IL_SYM(zcp_long_points64_plane_stream),
    VFFT_IL_SYM(zcp_long_points64_plane_mixed)
};

//! Step B of pass 2: ordinary stores and past the caches, forward and backward.
static const vfft_zcp_long_out_fn _zcp_long_out[2][2] = {
    { VFFT_IL_SYM(zcp_long_points64_out_fwd), VFFT_IL_SYM(zcp_long_points64_out_bwd) },
    { VFFT_IL_SYM(zcp_long_points64_out_stream_fwd), VFFT_IL_SYM(zcp_long_points64_out_stream_bwd) }
};
//! @}

#define _ZCP_LONG_POINT ((int)VFFT_CX_BYTES) //!< the bytes of one complex value
#define _ZCP_LONG_LINE 64                    //!< a line of the middle plane and of the buffers
#define _ZCP_LONG_V VFFT_ZCP_LINE_POINTS     //!< the values of a line: 4, in float 8
#define _ZCP_LONG_CALL (4 * _ZCP_LONG_V)     //!< the columns that a kernel takes in one call: 4 lines
#define _ZCP_LONG_PAGE 4096                  //!< a page of the memory
#define _ZCP_LONG_B 128                      //!< the numbers of a table of step B: 63 twiddles, and one place free

/*! A unit of a block, which step A of pass 2 takes in one call: a line of neighbouring j by as many
 *  values of k1, or side by side 4 j by one value of k1 and one or two lines of transforms. */
typedef struct
{
    ptrdiff_t at; //!< where it starts in the middle plane, seen from its block
    size_t to;    //!< where its results go in the buffer
    size_t tw;    //!< its table, seen from the first one of the block, in numbers
    int quad;     //!< its j are the group with this number: 4 of them, and for one transform those of a line
} _zcp_long_unit_t;

//! The plan. Sizes and distances are in bytes; an array [2] holds forward and backward.
typedef struct
{
    int K;                       //!< the transforms side by side; 1 for one
    int T;                       //!< the threads that it has buffers for
    vfft_zcp_long_shape_t shape;
    int n2;                      //!< the points of pass 2
    int a1, a2;                  //!< A in each pass: n1 / 64 and n2 / 64

    //! The kernels of step A, [..][0] without prefetches and [..][1] with those of the shape.
    vfft_zcp_long_first_fn first[2][2];
    vfft_zcp_long_second_fn second[2]; //!< for one transform
    vfft_zcp_long_side_fn side[2];     //!< for transforms side by side

    //! The twiddles, by step and by pass.
    vfft_real *tw_a1;            //!< the later stages of step A of pass 1
    vfft_real *tw_b1, *tw_b2;    //!< step B: a table for each result of step A
    vfft_real *tw_a2;            //!< step A of pass 2: a table for a line of values of k1, or side by side for one
    size_t tw_a2_len;            //!< the numbers of one of these tables

    //! The middle plane.
    char *middle;                //!< the own plane, or NULL
    int k1s;                     //!< the values of k1 in a block
    int strips;                  //!< own plane: the strips in 64 columns of every transform
    ptrdiff_t tile;              //!< own plane: from a tile to the next one of the block
    ptrdiff_t leg2;              //!< from column j to column j + 64
    ptrdiff_t lane2;             //!< from k1 to k1 + 1, within 4 neighbours
    ptrdiff_t block;             //!< from a block to the next one
    ptrdiff_t line1;             //!< from a line that a call of pass 1 writes to the next one
    ptrdiff_t *place1;           //!< where result i of table ka goes, seen from its strip: [64 ka + i]
    ptrdiff_t place2[64];        //!< where result i goes in the output, seen from its block

    //! Pass 2 reads a block unit by unit.
    int unit_j;                  //!< the neighbouring j of a unit: those of a line for one transform, else 4
    int unit_lines;              //!< the lines that a unit has side by side: 2 from two lines of transforms on, else 1
    int units;                   //!< the units of a block
    int tables;                  //!< the tables of tw_a2 that belong to a block
    _zcp_long_unit_t unit[256];  //!< the units, in the order in which pass 2 takes them
    ptrdiff_t point[16][4];      //!< side by side: from j = 4 q to j = 4 q + r

    //! The buffers: 64 groups of A rows, then those of the stages inside a step.
    size_t row1, row2;           //!< from a row to the next one, for each pass
    size_t group1, group2;       //!< from a group to the next one
    size_t work_at, temp_at;     //!< where the buffer of the stages, and the one of a butterfly, start
    char *buffers;               //!< one for each thread
    size_t buffer_bytes;         //!< the size of one

    void *mem[6];                //!< the allocations behind the tables and the plane
    int nmem;
} vfft_zcp_long_t;

/*!
 * @name The shape
 *
 * The rules. A plane is an array of 16 N K bytes, and to fit means to lie in the L3 cache, together with
 * the other planes that are named.
 * @verbatim
 *   passes       of equal length, or the second one twice as long
 *   middle plane one transform with two buffers that stay in the caches: in the output, so that no third
 *                plane goes through them. Two planes stay while they take at most three quarters of the
 *                L3 cache and of the L2 caches of the threads together: nearer to the full size, each
 *                pushes out a part of the other. Else a plane of its own, which pass 2 reads from its
 *                start to its end
 *   stores       one transform: ordinary ones while two planes fit; only the output goes past the caches
 *                when the two buffers fit and do not stay. Side by side: while three fit.
 *                Beyond that both passes write past the caches. But where two planes fit and the third
 *                does not, a batch on several threads leaves the middle plane in the L3 cache, and
 *                the output too when the L2 caches of the threads have room for the rest
 *   widths       one transform: 32 columns if the buffer of the pass, 16 w n bytes, then fills at most
 *                a quarter of the L2 cache, else 16. The prefetched lines and the tables of the pass go
 *                through that cache too
 *   prefetches   64 rows ahead into the L2 cache. A batch on one thread whose planes fit has none: its
 *                lines come out of the L3 cache, sooner than a prefetch could help.
 *                Or one butterfly ahead into the L1 cache alone, so that lines which are read once
 *                push nothing out of the L2 and the L3 cache: from 4 threads on where two planes do not
 *                fit, and for the batch whose middle plane stays in the L3 cache. One thread has to wait
 *                for its lines, and the L1 cache has few places for lines on their way
 *   kept         only with the prefetches into the L1 cache alone, since the input would push it out
 *                otherwise: the whole middle plane if it fits by itself, else as many 64ths of it as
 *                two thirds of the L3 cache hold
 * @endverbatim
 * The sizes of the caches do not give these numbers: the 64 rows; the 4 threads; at most 32 columns for
 * one transform; side by side, strips of 64 columns and blocks of 32, or of K where K is larger.
 * @{
 */

/*! The exceptions: single lengths of one transform at which a measured choice stands in the place of a
 *  rule. The rules are complete without this table. The choices come from a CPU with 2 MB of L2 and
 *  36 MB of L3 cache, and vfft_zcp_long_shape takes them only where the caches have these sizes: in a
 *  smaller L2 cache 32 columns of 2048 points have no room, and a larger L3 cache can keep a part of the
 *  plane that this one could not. The split is chosen without the sizes of the caches (vfft_zcp_long_n1),
 *  so the two n1 hold on every CPU. A field that is 0 leaves the rule as it is. */
typedef struct
{
    int N;
    int threaded;  //!< 0: on one thread; 1: on several
    int n1;        //!< the points of pass 1
    int own_plane; //!< 1: the middle values have a plane of their own
    int wide;      //!< 1: a pass of 2048 points takes 32 columns too
    int none_kept; //!< 1: nothing of the middle plane is kept, and the prefetches go to the L1 cache alone
} _zcp_long_exception_t;

static const _zcp_long_exception_t _zcp_long_exceptions[] = {
#ifdef VFFT_FLOAT
    { 0, 0, 0, 0, 0, 0 }, //!< none
#else
    { 1 << 19, 1, 0, 1, 0, 0 },
    { 1 << 21, 0, 2048, 0, 0, 0 },
    { 1 << 22, 0, 0, 0, 1, 0 },
    { 1 << 22, 1, 1024, 0, 0, 0 },
    { 1 << 23, 0, 0, 0, 1, 0 },
    { 1 << 24, 1, 0, 0, 0, 1 },
#endif
};

//! The exception for a length; NULL where the rules hold.
static inline const _zcp_long_exception_t *_zcp_long_exception(int N, int K, int T)
{
    const _zcp_long_exception_t *e = _zcp_long_exceptions;
    const _zcp_long_exception_t *end = e + sizeof _zcp_long_exceptions / sizeof _zcp_long_exceptions[0];
    for (; K == 1 && e < end; e++)
        if (e->N == N && e->threaded == (T > 1)) return e;
    return NULL;
}

//! Tells whether two passes of n1 and n2 points make a transform of N points.
static inline int vfft_zcp_long_legal(int N, int n1, int n2)
{
    return n1 >= 256 && n1 <= 4096 && !(n1 & (n1 - 1)) && n2 >= 256 && n2 <= 4096 && !(n2 & (n2 - 1)) &&
           n1 * n2 == N;
}

/*!
 * @brief Chooses the points of pass 1, on every CPU the same.
 *
 * @param N  the points of a transform, a power of two from 65536 to 16777216
 * @param K  the transforms side by side; 1 for one
 * @param T  the threads
 */
static inline int vfft_zcp_long_n1(int N, int K, int T)
{
    const _zcp_long_exception_t *e = _zcp_long_exception(N, K, T);
    return e && e->n1 ? e->n1 : 1 << _zcp_lg(N) / 2;
}

/*!
 * @brief Chooses the shape by the rules above.
 *
 * @param N, K        the points of a transform, and the transforms side by side (1 for one)
 * @param T           the threads
 * @param n1          the points of pass 1: vfft_zcp_long_n1, or another legal split
 * @param one_buffer  1: the input is the output. Side by side the shape is the same for both, and it
 *                    counts three planes for both
 * @param l2, l3      the sizes of the L2 and of the L3 cache in bytes. Without an L3 cache (0) no plane
 *                    fits, as in common/policy/policy_cache.h
 * @param s           out: the shape
 */
static inline void vfft_zcp_long_shape(int N, int K, int T, int n1, int one_buffer, long l2, long l3,
                                       vfft_zcp_long_shape_t *s)
{
    const long long plane = (long long)N * K * _ZCP_LONG_POINT;
    const int two_fit = 2 * plane <= l3, three_fit = 3 * plane <= l3;
    const int two_stay = 2 * plane <= (l3 + (long long)T * l2) / 4 * 3;
    const int n2 = N / n1, measured = l2 == (2L << 20) && l3 == (36L << 20);
    const _zcp_long_exception_t *e = measured ? _zcp_long_exception(N, K, T) : NULL;
    memset(s, 0, sizeof *s);
    s->n1 = n1;
    s->own_plane = K > 1 || one_buffer || !two_fit || !two_stay;
    s->stream_middle = K > 1 ? !three_fit : !two_fit;
    s->stream_out = s->stream_middle || (K == 1 && !one_buffer && !two_stay);
    s->non_temporal = !two_fit && T >= 4;
    if (K > 1)
    {
        s->w1 = 4 * _ZCP_LONG_CALL;
        s->w2 = K > 2 * _ZCP_LONG_CALL ? K : 2 * _ZCP_LONG_CALL;
        if (T > 1 && two_fit && !three_fit)
        {
            s->stream_middle = 0;
            //! Three quarters of each L2 cache: the last quarter is for the buffer of the pass.
            s->stream_out = 3 * plane > l3 + T * (l2 / 4 * 3LL);
            s->non_temporal = 1; //! the input would push the middle plane out
        }
    }
    else
    {
        const long long two = 2LL * _ZCP_LONG_CALL * _ZCP_LONG_POINT; //! the bytes of a row for two calls
        s->w1 = 4 * two * n1 <= l2 ? 2 * _ZCP_LONG_CALL : _ZCP_LONG_CALL;
        s->w2 = 4 * two * n2 <= l2 ? 2 * _ZCP_LONG_CALL : _ZCP_LONG_CALL;
    }
    if (s->non_temporal && s->stream_middle)
    {
        //! The rule is known up to a plane of 256 MB. Longer batches keep the 64ths of that one.
        const long long longest = 256LL << 20, known = plane < longest ? plane : longest;
        s->kept = known <= l3 ? 64 : (int)(l3 / 3 * 2LL * 64 / known);
    }
    if (s->non_temporal)
        s->ahead1 = s->ahead2 = 1;
    else if (K == 1 || T > 1 || !three_fit)
    {
        s->ahead1 = 4096 / n1;
        s->ahead2 = n2 == 256 ? 8 : 4096 / n2; //! 16 units would be one more than pass 2 allows
    }

    if (!e) return;
    if (e->own_plane) s->own_plane = 1;
    if (e->wide && n1 == 2048) s->w1 = 2 * _ZCP_LONG_CALL;
    if (e->wide && n2 == 2048) s->w2 = 2 * _ZCP_LONG_CALL;
    if (e->none_kept)
    {
        s->kept = 0;
        s->non_temporal = s->ahead1 = s->ahead2 = 1;
    }
}

//! The butterflies in the first stage of step A over n / 64 points: the most that a prefetch into the L1 may skip.
static inline int _zcp_long_butterflies(int n) { return n == 4096 ? 16 : n >= 1024 ? 4 : 1; }

//! Tells whether a strip or a block may have w columns: one, two or four calls of a kernel.
static inline int _zcp_long_width(int w)
{
    return w == _ZCP_LONG_CALL || w == 2 * _ZCP_LONG_CALL || w == 4 * _ZCP_LONG_CALL;
}

//! Tells whether the kernels can run a shape.
static inline int _zcp_long_shape_legal(int N, int K, const vfft_zcp_long_shape_t *s)
{
    if ((s->own_plane | s->stream_middle | s->stream_out | s->non_temporal) & ~1) return 0; //! not 0 or 1
    if (s->n1 < 1 || !vfft_zcp_long_legal(N, s->n1, N / s->n1)) return 0;
    if (!_zcp_long_width(s->w1) || !_zcp_long_width(s->w2)) return 0;
    if (s->w1 > 64 * K) return 0; //! a strip lies within the 64 columns of every transform
    if (K != 1 && (K < _ZCP_LONG_V || K % _ZCP_LONG_V || s->w1 % K || s->w2 % K || !s->own_plane)) return 0;
    if (s->kept < 0 || s->kept > 64 || s->ahead1 < 0 || s->ahead1 > 63 || s->ahead2 < 0 || s->ahead2 > 15) return 0;
    return !s->non_temporal || (s->ahead1 <= _zcp_long_butterflies(s->n1) &&
                                s->ahead2 <= _zcp_long_butterflies(N / s->n1));
}
//! @}

/*!
 * @name The tables
 * W_n = exp(-2 pi i / n). A number is its real and its imaginary part; a line has the real parts of
 * _ZCP_LONG_V numbers and then their imaginary parts.
 * @{
 */

//! Writes W_n^a; the imaginary part goes `step` places on.
static inline void _zcp_long_root(vfft_real *tw, int step, long long a, long long n)
{
    double c, s;
    vfft_cs2pi_exact(a % n, n, &c, &s);
    tw[0] = (vfft_real)c;
    tw[step] = (vfft_real)-s;
}

//! Writes the numbers W_n^(h a) for h = 1, 2, 3, and returns what follows them.
static inline vfft_real *_zcp_long_three(vfft_real *tw, long long a, long long n)
{
    int h;
    for (h = 1; h < 4; h++, tw += 2) _zcp_long_root(tw, 1, h * a, n);
    return tw;
}

//! Writes the line of W_n^((k + lane) m) for the lanes in their sequence, and returns what follows it.
static inline vfft_real *_zcp_long_lanes(vfft_real *tw, long long k, long long m, long long n)
{
    int i;
    for (i = 0; i < _ZCP_LONG_V; i++) _zcp_long_root(tw + i, _ZCP_LONG_V, (k + _ZCP_LANE[i]) * m, n);
    return tw + 2 * _ZCP_LONG_V;
}

//! The radix of the first stage of step A over A points.
static inline int _zcp_long_radix(int A) { return A == 8 || A == 32 ? 8 : 4; }

//! The numbers of twiddles that the later stages of step A read.
static inline int _zcp_long_later(int A) { return (A == 64 ? 3 * 4 : 0) + (A > 8 ? 3 * (A / 4) : 0); }

//! Step A of pass 1: the twiddles of its later stages.
static inline void _zcp_long_fill_a1(vfft_real *tw, int A)
{
    int k;
    for (k = 0; A == 64 && k < 4; k++) tw = _zcp_long_three(tw, k, 16);
    for (k = 0; A > 8 && k < A / 4; k++) tw = _zcp_long_three(tw, k, A);
}

//! Step B: for each result ka of step A the twiddles of its three stages of radix 4.
static inline void _zcp_long_fill_b(vfft_real *tables, int A)
{
    int ka, k;
    for (ka = 0; ka < A; ka++)
    {
        vfft_real *tw = _zcp_long_three(tables + _ZCP_LONG_B * ka, ka, 4LL * A);
        for (k = 0; k < 4; k++) tw = _zcp_long_three(tw, ka + A * k, 16LL * A);
        for (k = 0; k < 16; k++) tw = _zcp_long_three(tw, ka + A * k, 64LL * A);
    }
}

//! Step A of pass 2 for a line of values from k1 on: the factors W_N^(k1 j) are part of its twiddles.
static inline void _zcp_long_fill_a2(vfft_real *tw, long long k1, long long n1, long long n2)
{
    const int A = (int)(n2 / 64), R = _zcp_long_radix(A), V = _ZCP_LONG_V;
    int j, r, m, d, h;
    for (j = 0; j < 64 / V; j++) tw = _zcp_long_lanes(tw, k1, V * j, n1 * n2);
    for (r = 0; r < V; r++)
        for (m = 0; m < R; m++) tw = _zcp_long_lanes(tw, k1, r + m * (n2 / R), n1 * n2);
    for (d = 0; A == 64 && d < 4; d++)
        for (h = 1; h < 4; h++) tw = _zcp_long_lanes(tw, k1 + n1 * d, h, 16 * n1);
    for (d = 0; A > 8 && d < A / 4; d++)
        for (h = 1; h < 4; h++) tw = _zcp_long_lanes(tw, k1 + n1 * d, h, A * n1);
}

/*! The same side by side, for one value of k1. A line holds r = 0, 1, 2, 3 in its first places; all else are
 *  numbers. */
static inline void _zcp_long_fill_a2_side(vfft_real *tw, long long k1, long long n1, long long n2)
{
    const int A = (int)(n2 / 64), R = _zcp_long_radix(A);
    int j, r, m, d;
    for (j = 0; j < 16; j++, tw += 2) _zcp_long_root(tw, 1, k1 * 4 * j, n1 * n2);
    for (m = 0; m < R; m++, tw += 2 * _ZCP_LONG_V)
        for (r = 0; r < _ZCP_LONG_V; r++) _zcp_long_root(tw + r, _ZCP_LONG_V, k1 * (r % 4 + m * (n2 / R)), n1 * n2);
    for (d = 0; A == 64 && d < 4; d++) tw = _zcp_long_three(tw, k1 + n1 * d, 16 * n1);
    for (d = 0; A > 8 && d < A / 4; d++) tw = _zcp_long_three(tw, k1 + n1 * d, A * n1);
}
//! @}

//! Destroys a plan; NULL does nothing.
static inline void vfft_zcp_long_destroy(vfft_zcp_long_t *p)
{
    if (!p) return;
    while (p->nmem) vfft_aligned_free(p->mem[--p->nmem]);
    vfft_apart_free(p->buffers);
    vfft_aligned_free(p);
}

//! The start of the first page at or behind a place.
static inline void *_zcp_long_page(void *at)
{
    return (void *)(((uintptr_t)at + _ZCP_LONG_PAGE - 1) & ~(uintptr_t)(_ZCP_LONG_PAGE - 1));
}

/*! Allocates zeroed memory for the plan, from the start of a page on; NULL on failure. The own plane
 *  has to start on a line, because the stores past the caches need that. The page is for the rest:
 *  a table then lies on as few pages as it can. Zeroing touches every page here, and not in the
 *  first execute. */
static inline void *_zcp_long_alloc(vfft_zcp_long_t *p, size_t bytes)
{
    void *raw = vfft_aligned_calloc(1, bytes + _ZCP_LONG_PAGE);
    if (!raw) return NULL;
    p->mem[p->nmem++] = raw;
    return _zcp_long_page(raw);
}

/*! The buffer of thread t. It starts on a page: its parts are then on as few pages as they can be, and
 *  the buffer of the stages keeps its place against the rows of the groups. Two threads share no
 *  page, and at least 8 KB lie between their buffers (vfft_apart_slots_alloc). */
static inline char *_zcp_long_buffer(const vfft_zcp_long_t *p, int t)
{
    return (char *)_zcp_long_page(vfft_apart_slot(p->buffers, (size_t)t, p->buffer_bytes + _ZCP_LONG_PAGE));
}

//! Where column c and the k1-th value of a block stand in the own plane, for a c at which a line starts.
static inline ptrdiff_t _zcp_long_tile_at(const vfft_zcp_long_t *p, int block, int c, int k1)
{
    const int w1 = p->shape.w1;
    return block * p->block + c / w1 * p->tile + ((ptrdiff_t)k1 * w1 + c % w1) * _ZCP_LONG_POINT;
}

//! Computes every size and distance of the plan.
static inline void _zcp_long_measure(vfft_zcp_long_t *p)
{
    const vfft_zcp_long_shape_t *s = &p->shape;
    int i, r, legs, later;

    /* The middle plane. A tile is a strip by a block, with the k1 as rows; the strips of 64 columns
     * (of every transform) stand one after another, then one line stays free. Without it the
     * distance would be a power of two, and the A places that step A of pass 2 reads at one time
     * would fall into a few sets of the L1 cache. */
    p->k1s = s->w2 / p->K;
    p->strips = 64 * p->K / s->w1;
    p->tile = (ptrdiff_t)s->w1 * p->k1s * _ZCP_LONG_POINT;
    if (s->own_plane)
    {
        p->leg2 = p->strips * p->tile + _ZCP_LONG_LINE;
        p->lane2 = (ptrdiff_t)s->w1 * _ZCP_LONG_POINT;
        p->block = p->a2 * p->leg2;
        p->line1 = _ZCP_LONG_LINE;
    }
    else
    {
        p->leg2 = (ptrdiff_t)64 * s->n1 * _ZCP_LONG_POINT;
        p->lane2 = (ptrdiff_t)s->n1 * _ZCP_LONG_POINT;
        p->block = (ptrdiff_t)s->w2 * _ZCP_LONG_POINT;
        p->line1 = _ZCP_LONG_V * p->lane2;
    }
    for (i = 0; i < 64; i++) p->place2[i] = (ptrdiff_t)i * p->a2 * s->n1 * p->K * _ZCP_LONG_POINT;

    //! The units of pass 2: 64 / unit_j groups of j, and across them the lines of a row of the block.
    p->unit_j = p->K == 1 ? _ZCP_LONG_V : 4;
    p->unit_lines = p->K <= _ZCP_LONG_V ? 1 : 2;
    p->units = 64 / p->unit_j * (s->w2 / (_ZCP_LONG_V * p->unit_lines));
    p->tables = p->K == 1 ? p->k1s / _ZCP_LONG_V : p->k1s;
    for (i = 0; p->K > 1 && i < 16; i++)
        for (r = 0; r < 4; r++)
            p->point[i][r] = _zcp_long_tile_at(p, 0, (4 * i + r) * p->K, 0) - _zcp_long_tile_at(p, 0, 4 * i * p->K, 0);
    legs = _ZCP_LONG_V * _zcp_long_radix(p->a2); //! the twiddles of the legs of the first stage
    later = _zcp_long_later(p->a2);
    p->tw_a2_len = p->K == 1 ? 2 * _ZCP_LONG_V * (size_t)(64 / _ZCP_LONG_V + legs + later)
                             : 2 * (size_t)(16 + legs + later);

    /* The buffers. A group stands 4 lines further from the next one than it is long: step B reads the
     * same row of all 64 groups, and at a power of two these lines would share a few sets. */
    p->row1 = (size_t)s->w1 * _ZCP_LONG_POINT;
    p->row2 = (size_t)s->w2 * _ZCP_LONG_POINT;
    p->group1 = (size_t)p->a1 * p->row1 + 4 * _ZCP_LONG_LINE;
    p->group2 = (size_t)p->a2 * p->row2 + 4 * _ZCP_LONG_LINE;
    //! 64 groups fill whole pages, since a group is a multiple of 64 bytes: `work` starts on a page too.
    p->work_at = 64 * (p->group1 > p->group2 ? p->group1 : p->group2);
    //! The stages of a step take up to 64 rows through `work`: of the lines of a unit, 4 lines at least.
    p->temp_at = p->work_at + (size_t)64 * (p->K == 1 ? _ZCP_LONG_V : 8) * _ZCP_LONG_LINE;
    p->buffer_bytes = p->temp_at + 1024 * _ZCP_LONG_V; //! what a kernel keeps for itself: 16 V lines at most
}

//! Picks the kernels of step A.
static inline void _zcp_long_pick(vfft_zcp_long_t *p)
{
    const int form = 1 + p->shape.non_temporal;
    int i1 = 0, i2 = 0, bwd, i;
    while (4 << i1 < p->a1) i1++;
    while (4 << i2 < p->a2) i2++;
    for (i = 0; i < 2; i++)
    {
        for (bwd = 0; bwd < 2; bwd++) p->first[bwd][i] = _zcp_long_first[i1][bwd][i * form];
        p->second[i] = _zcp_long_second[i2][i * form];
        p->side[i] = _zcp_long_side[i2][p->unit_lines - 1][i * form];
    }
}

/*! Lists the units of a block. In an own plane the units of the same k1 follow one another, so their
 *  twiddles stay in the L1 cache; in the output those of the same rows do, which share their pages. */
static inline void _zcp_long_list_units(vfft_zcp_long_t *p)
{
    const int own = p->shape.own_plane, groups = 64 / p->unit_j;
    const int across = p->units / groups;   //! the units of the same j
    const int sharing = across / p->tables; //! those of them that share a table
    int u;
    for (u = 0; u < p->units; u++)
    {
        const int quad = own ? u % groups : u / across, place = own ? u / groups : u % across;
        const int table = place / sharing, k1 = p->K == 1 ? _ZCP_LONG_V * table : table;
        const int column = p->unit_j * quad * p->K + place % sharing * _ZCP_LONG_V * p->unit_lines;
        _zcp_long_unit_t *it = &p->unit[u];
        it->at = own ? _zcp_long_tile_at(p, 0, column, k1) : column * p->lane2 + (ptrdiff_t)k1 * _ZCP_LONG_POINT;
        it->to = (size_t)(p->unit_j * quad) * p->group2 + (size_t)(place * p->unit_lines) * _ZCP_LONG_LINE;
        it->tw = (size_t)table * p->tw_a2_len;
        it->quad = quad;
    }
}

//! Fills the tables of the plan.
static inline void _zcp_long_fill(vfft_zcp_long_t *p)
{
    const vfft_zcp_long_shape_t *s = &p->shape;
    int ka, i, k1, r;
    _zcp_long_fill_a1(p->tw_a1, p->a1);
    _zcp_long_fill_b(p->tw_b1, p->a1);
    _zcp_long_fill_b(p->tw_b2, p->a2);
    _zcp_long_list_units(p);
    if (p->K == 1)
        for (k1 = 0; k1 < s->n1; k1 += _ZCP_LONG_V)
            _zcp_long_fill_a2(p->tw_a2 + (size_t)(k1 / _ZCP_LONG_V) * p->tw_a2_len, k1, s->n1, p->n2);
    else
        for (k1 = 0; k1 < s->n1; k1++)
            _zcp_long_fill_a2_side(p->tw_a2 + (size_t)k1 * p->tw_a2_len, k1, s->n1, p->n2);
    for (ka = 0; ka < p->a1; ka++)
        for (i = 0; i < 64; i++)
        {
            k1 = ka + p->a1 * i;
            r = k1 % _ZCP_LONG_V;
            p->place1[64 * ka + i] = s->own_plane ? _zcp_long_tile_at(p, k1 / p->k1s, 0, k1 % p->k1s)
                                                  : ((ptrdiff_t)r * s->n1 + (k1 - r)) * _ZCP_LONG_POINT;
        }
}

/*!
 * @brief Creates a plan; NULL when memory runs out, and for arguments outside of what follows.
 *
 * @param N      the points of a transform, 65536 to 16777216
 * @param K      the transforms side by side: 1, 4 (not in float), 8, 16, 32 or 64
 * @param T      the most threads that will run it, 1 to THREAD_POOL_MAX_DISPATCH (64). The plan that
 *               owns this one holds the pool's workers: nothing is retained here
 * @param shape  how it is cut, one that the kernels can run (_zcp_long_shape_legal). `kept` is rounded
 *               up to whole blocks, and counts only where an own plane is written past the caches. A
 *               shape without an own plane needs two buffers
 */
static inline vfft_zcp_long_t *vfft_zcp_long_create(int N, int K, int T, const vfft_zcp_long_shape_t *shape)
{
    vfft_zcp_long_t *p;
    vfft_zcp_long_shape_t *s;
    int least;
    if (T < 1 || T > THREAD_POOL_MAX_DISPATCH || !_zcp_long_shape_legal(N, K, shape)) return NULL;
    p = (vfft_zcp_long_t *)vfft_aligned_calloc(1, sizeof *p);
    if (!p) return NULL;
    s = &p->shape;
    *s = *shape;
    p->K = K;
    p->T = T;
    p->n2 = N / s->n1;
    p->a1 = s->n1 / 64;
    p->a2 = p->n2 / 64;
    _zcp_long_measure(p);
    _zcp_long_pick(p);
    least = 64 * p->k1s / s->n1; //! the 64ths of one block
    if (least > 1) s->kept = (s->kept + least - 1) / least * least;
    if (!s->own_plane || !s->stream_middle) s->kept = 0;

    p->tw_a1 = (vfft_real *)_zcp_long_alloc(p, 2 * (size_t)_zcp_long_later(p->a1) * sizeof(vfft_real));
    p->tw_b1 = (vfft_real *)_zcp_long_alloc(p, (size_t)p->a1 * _ZCP_LONG_B * sizeof(vfft_real));
    p->tw_b2 = (vfft_real *)_zcp_long_alloc(p, (size_t)p->a2 * _ZCP_LONG_B * sizeof(vfft_real));
    p->tw_a2 = (vfft_real *)_zcp_long_alloc(p, (size_t)(K == 1 ? s->n1 / _ZCP_LONG_V : s->n1) * p->tw_a2_len *
                                                   sizeof(vfft_real));
    p->place1 = (ptrdiff_t *)_zcp_long_alloc(p, (size_t)s->n1 * sizeof(ptrdiff_t));
    if (s->own_plane) p->middle = (char *)_zcp_long_alloc(p, (size_t)(s->n1 / p->k1s) * (size_t)p->block);
    p->buffers = (char *)vfft_apart_slots_alloc((size_t)T, p->buffer_bytes + _ZCP_LONG_PAGE);
    if (p->nmem < 5 + s->own_plane || !p->buffers) //! every allocation that succeeds counts itself
    {
        vfft_zcp_long_destroy(p);
        return NULL;
    }
    memset(p->buffers, 0, (size_t)T * vfft_apart_stride(p->buffer_bytes + _ZCP_LONG_PAGE) - 2 * VFFT_APART_BYTES);
    _zcp_long_fill(p);
    return p;
}

/*!
 * @brief Pass 1 for the strips c0 .. c1 - 1.
 *
 * A prefetch looks `reach` groups ahead: with distances in butterflies the next group is enough. Behind
 * the last groups come those of the next strip; at the end of the share there are none.
 */
static inline void _zcp_long_pass1(const vfft_zcp_long_t *p, int bwd, const char *in, char *middle, char *buffer,
                                   int c0, int c1)
{
    const vfft_zcp_long_shape_t *s = &p->shape;
    const size_t row = (size_t)p->n2 * p->K * _ZCP_LONG_POINT, call = _ZCP_LONG_CALL * _ZCP_LONG_POINT;
    const int calls = s->w1 / _ZCP_LONG_CALL, reach = s->non_temporal ? 1 : s->ahead1;
    const int stream = s->stream_middle && !((uintptr_t)middle & (_ZCP_LONG_LINE - 1));
    const vfft_zcp_long_plane_fn step_b = _zcp_long_plane[!stream ? 0 : s->kept ? 2 : 1];
    char *work = buffer + p->work_at;
    int c, j, h, ka;
    for (c = c0; c < c1; c++)
    {
        const char *strip = in + (size_t)c * p->row1;
        char *to = middle + (s->own_plane ? c / p->strips * p->leg2 + c % p->strips * p->tile
                                          : (ptrdiff_t)c * s->w1 * p->lane2);
        for (j = 0; j < 64; j++)
        {
            const int wraps = j + reach >= 64;
            const int fetch = s->ahead1 && (!wraps || c + 1 < c1);
            const ptrdiff_t ahead = (wraps ? reach - 64 : reach) * (ptrdiff_t)row + (wraps ? (ptrdiff_t)p->row1 : 0);
            const vfft_zcp_long_first_fn step_a = p->first[bwd][fetch];
            const char *from = strip + (size_t)j * row;
            char *group = buffer + (size_t)j * p->group1;
            for (h = 0; h < calls; h++)
                step_a(from + h * call, 64 * row, work, group + h * call, p->row1, p->tw_a1, ahead, s->ahead1);
        }
        for (ka = 0; ka < p->a1; ka++)
        {
            const char *from = buffer + (size_t)ka * p->row1;
            for (h = 0; h < calls; h++)
                step_b(from + h * call, p->group1, p->tw_b1 + _ZCP_LONG_B * ka, work, to + 4 * h * p->line1,
                       p->place1 + 64 * ka, p->line1, s->kept);
        }
    }
    if (s->stream_middle) _mm_sfence();
}

//! Pass 2 for the blocks b0 .. b1 - 1. The prefetches are as in pass 1, counted in units.
static inline void _zcp_long_pass2(const vfft_zcp_long_t *p, int bwd, const char *middle, char *out, char *buffer,
                                   int b0, int b1)
{
    const vfft_zcp_long_shape_t *s = &p->shape;
    const size_t row = (size_t)s->n1 * p->K * _ZCP_LONG_POINT, call = _ZCP_LONG_CALL * _ZCP_LONG_POINT;
    const int calls = s->w2 / _ZCP_LONG_CALL, reach = s->non_temporal ? 1 : s->ahead2;
    const int stream = s->stream_out && !((uintptr_t)out & (_ZCP_LONG_LINE - 1));
    const vfft_zcp_long_out_fn step_b = _zcp_long_out[stream][bwd];
    char *work = buffer + p->work_at, *temp = buffer + p->temp_at;
    int b, u, h, ka;
    for (b = b0; b < b1; b++)
    {
        const char *block = middle + b * p->block;
        const vfft_real *tables = p->tw_a2 + (size_t)(b * p->tables) * p->tw_a2_len;
        for (u = 0; u < p->units; u++)
        {
            const _zcp_long_unit_t *it = &p->unit[u];
            const int wraps = u + reach >= p->units;
            const int fetch = s->ahead2 && b + wraps < b1;
            const ptrdiff_t next = wraps ? it[reach - p->units].at + p->block : it[reach].at;
            if (p->K == 1)
                p->second[fetch](block + it->at, p->leg2, p->lane2, tables + it->tw, it->quad, work, buffer + it->to,
                                 p->row2, p->group2, temp, next - it->at, s->ahead2);
            else
                p->side[fetch](block + it->at, p->leg2, p->point[it->quad], tables + it->tw, it->quad, work,
                               buffer + it->to, p->row2, p->group2, temp, next - it->at, s->ahead2);
        }
        for (ka = 0; ka < p->a2; ka++)
        {
            const char *from = buffer + (size_t)ka * p->row2;
            char *to = out + (size_t)ka * row + (size_t)b * p->row2;
            for (h = 0; h < calls; h++)
                step_b(from + h * call, p->group2, p->tw_b2 + _ZCP_LONG_B * ka, work, to + h * call, p->place2);
        }
    }
    if (s->stream_out) _mm_sfence();
}

//! What one thread needs to know about a pass.
typedef struct
{
    const vfft_zcp_long_t *p;
    int pass, bwd;
    int T, t; //!< the threads, and this one
    const char *in;
    char *out;
} _zcp_long_arg;

//! Runs the share of one thread in one pass.
static void _zcp_long_share(void *v)
{
    const _zcp_long_arg *a = (const _zcp_long_arg *)v;
    const vfft_zcp_long_t *p = a->p;
    char *buffer = _zcp_long_buffer(p, a->t), *middle = p->shape.own_plane ? p->middle : a->out;
    if (a->pass == 1)
    {
        const int strips = p->n2 * p->K / p->shape.w1;
        _zcp_long_pass1(p, a->bwd, a->in, middle, buffer, strips * a->t / a->T, strips * (a->t + 1) / a->T);
    }
    else
    {
        //! First the blocks that are still in the L3 cache, then the others: every thread has a part of both.
        const int blocks = p->shape.n1 / p->k1s, kept = blocks * p->shape.kept / 64, rest = blocks - kept;
        _zcp_long_pass2(p, a->bwd, middle, a->out, buffer, kept * a->t / a->T, kept * (a->t + 1) / a->T);
        _zcp_long_pass2(p, a->bwd, middle, a->out, buffer, kept + rest * a->t / a->T, kept + rest * (a->t + 1) / a->T);
    }
}

/*!
 * @brief Runs a plan on as many of its threads as the pool has.
 *
 * With more than one thread it must run on the thread that calls the library, never on a worker: the
 * pool does not nest. An output that does not start on 64 bytes is written with ordinary stores.
 *
 * @param p          the plan. A plan runs one transform, or batch, at a time
 * @param backward   0 forward, 1 backward; not normalized
 * @param zin, zout  the input and the output. They may be one buffer where the shape has an own
 *                   plane; otherwise they must not overlap
 */
static inline void vfft_zcp_long_execute(vfft_zcp_long_t *p, int backward, const vfft_real *zin, vfft_real *zout)
{
    _zcp_long_arg a[THREAD_POOL_MAX_DISPATCH];
    const int T = p->T > 1 ? thread_pool_workers_for(p->T) : 1;
    int pass, t;
    for (pass = 1; pass <= 2; pass++)
    {
        for (t = 0; t < T; t++)
        {
            a[t].p = p;
            a[t].pass = pass;
            a[t].bwd = backward;
            a[t].T = T;
            a[t].t = t;
            a[t].in = (const char *)zin;
            a[t].out = (char *)zout;
        }
        thread_pool_run(T, _zcp_long_share, a, sizeof a[0]);
    }
}

#elif VFFT_ZCP_ON // the build has the stages of ZCP and not the two passes: no length has them

typedef struct
{
    int n1, own_plane, stream_out;
} vfft_zcp_long_shape_t;
typedef struct
{
    vfft_zcp_long_shape_t shape;
} vfft_zcp_long_t;

static inline int vfft_zcp_long_legal(int N, int n1, int n2) { (void)N; (void)n1; (void)n2; return 0; }
static inline int vfft_zcp_long_n1(int N, int K, int T) { (void)K; (void)T; return 1 << _zcp_lg(N) / 2; }
static inline void vfft_zcp_long_shape(int N, int K, int T, int n1, int one_buffer, long l2, long l3, vfft_zcp_long_shape_t *s) { (void)N; (void)K; (void)T; (void)n1; (void)one_buffer; (void)l2; (void)l3; memset(s, 0, sizeof *s); }
static inline vfft_zcp_long_t *vfft_zcp_long_create(int N, int K, int T, const vfft_zcp_long_shape_t *shape) { (void)N; (void)K; (void)T; (void)shape; return NULL; }
static inline void vfft_zcp_long_destroy(vfft_zcp_long_t *p) { (void)p; }
static inline void vfft_zcp_long_execute(vfft_zcp_long_t *p, int backward, const vfft_real *zin, vfft_real *zout) { (void)p; (void)backward; (void)zin; (void)zout; }
#endif // VFFT_ZCP_LONG

#endif // VFFT_ZCP_LONG_H
