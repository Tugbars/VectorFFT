/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/*!
 * @file il_flatcp_mt.h
 * @brief FCP in two parts: one transform on several threads, with one meeting of all threads between
 *        the parts.
 *
 * The idea is that of ZCP (zcp_mt.h). The input is read as an array of `row` rows with N / row columns.
 * The first stages of the chain, whose radices have the product `row`, transform each column by itself, and
 * after them the plane holds N / row runs of `row` points, its rows, one for each column. Every later stage
 * combines equal places of different rows. So the transform has two parts, and no two threads write the
 * same values in one part:
 * @verbatim
 *   columns  a thread takes some columns of the input. They go through the first stages in the thread's
 *            buffer, and each becomes one row of the plane
 *   meeting  every thread waits until all have finished their columns
 *   strips   a thread takes some strips of the plane, 16 places of every row. A strip is copied to the
 *            thread's buffer, goes through the later stages there, and the last one writes it to the output
 * @endverbatim
 * A thread moves the data twice, whatever the length of the chain. The two parts are one hand-out of the
 * thread pool: a second hand-out would cost more than the meeting.
 *
 * The columns. The transform of a column is a plain chain of `row` points whose legs lie further apart: its
 * first stage takes elements N / R0 apart, and neighbouring columns stand side by side in the vectors, as
 * in the plain chain (il_flatcp.h). Its last stage writes the row in natural order and without gaps, so
 * the plane has N points for every first radix. Columns have signed numbers here too.
 *
 * The strips. Before the last stage a strip with many rows is worked on in parts, one for each leg of the
 * last stage, each in the L1 cache.
 *
 * The twiddles of the strips come in two forms, and the shape says which:
 * @verbatim
 *   plain   the records of the plain chain in another sequence: for one strip those of all the later
 *           stages, so that a thread reads them front to back. They take 8 to 32 bytes for each point
 *           of the transform, up to 57 where a row is not made of whole strips, and up to 85 on one
 *           thread, where a row may be shorter than a strip; its values take 8
 *   turned  a row is multiplied by powers of its own when it is written: the value at place p in the row
 *           of column q by W^(q p). What is left of the twiddles is the same at every place of a row, so
 *           one small table serves all strips. The powers are products of two short lists
 * @endverbatim
 * The multiplications take less time than a plain table does that no longer fits the caches.
 *
 * With two buffers the plane may be the output: a strip is read completely before it is written, and no
 * other strip has its places. Where the output does not stay in the caches (vfft_fcp_mt_set_past) the
 * plane is the plan's own, and a strip takes its results to the output past the caches, two whole lines of
 * each row. That needs rows of whole lines.
 *
 * On one thread the same two parts run without the pool. The plain chain reads and writes long streams that
 * the hardware fetches ahead, and is faster while its plane fits the L2 cache.
 *
 * Any number of threads runs a plan, up to one for each piece of the split: the split is computed at each
 * call from the threads that the pool gives. The results do not depend on it.
 *
 * In the library only vfft.c includes this file: it includes common/support/threads.h, whose state belongs
 * to one translation unit.
 */
#ifndef VFFT_IL_FLATCP_MT_H
#define VFFT_IL_FLATCP_MT_H
#include "il/rank1/il_flatcp.h"

#if VFFT_FCP_ON
#include "common/support/cpu_cache.h"
#include "common/support/threads.h"

#define _FCP_MT_BLOCK 16 //!< the columns that go through the first stages together: two cache lines
#define _FCP_MT_STRIP 16 //!< the places of a row in a strip: two cache lines

//! A stage of the strips. Its runs are counted in rows: their bytes depend on the width of the strip.
typedef struct
{
    vfft_fcp_middle_fn run[2]; //!< forward, backward
    int radix;
    int rows;                  //!< the rows of a run before the stage
    size_t tw;                 //!< where its records start within those of a strip
} _fcp_join_t;

//! The plan. Sizes and distances are in bytes.
typedef struct
{
    int N;
    int T;                       //!< the most threads of a run
    int row, rows;               //!< the points of a row of the plane, and the rows: the columns of the input
    int past;                    /*!< with two buffers: 0 the rows of the plane stand in the output; 1 they
                                  *   stand in the plan's plane, and the results go to the output past the
                                  *   caches */

    //! @name The columns
    //! @{
    vfft_fcp_first_fn first[2];
    size_t S;                    //!< the distance between the legs of the first stage
    int below;                   //!< how many columns have negative numbers
    int runs, runs_below;        //!< the first stage makes so many runs of each column; of them with negative numbers
    unsigned *run_at;            //!< where each of these runs begins within the column's place in the buffer
    unsigned place[_FCP_MT_BLOCK]; //!< where the columns of a block stand in the buffer
    size_t column_bytes;         //!< the size of one of them
    _fcp_stage_t middle[VFFT_FCP_MAX_NF];
    int nmiddle;
    _fcp_last_t to_row;          //!< the stage that writes the row
    size_t *row_at;              //!< where the row of each column begins in the plane
    vfft_real *turn;             //!< the two lists of each column, `turn_values` numbers; NULL in the plain form
    size_t turn_values;
    char *tw;
    void *tw_mem;
    //! @}

    //! @name The strips
    //! @{
    int strips;
    int parts, part;             //!< the parts of a strip before its last stage, and the rows of one
    _fcp_join_t join[VFFT_FCP_MAX_NF];
    int njoin;
    vfft_fcp_last_fn last[2];
    int legs_rows;               //!< the rows of a leg of the last stage
    size_t last_tw, strip_tw;    //!< where its records start within those of a strip, and the records of a strip
    int tables;                  //!< the strips with records of their own: all, or, turned, one of each width
    char *strips_tw;
    void *strips_tw_mem;
    //! @}

    char *plane;
    char *buffers;               //!< a buffer for each thread
    size_t buffer_bytes;
    thread_flag_t *flag;         //!< the meeting
    unsigned run;                //!< the number of this run
} vfft_fcp_mt_t;

//! Destroys a plan; NULL does nothing.
static inline void vfft_fcp_mt_destroy(vfft_fcp_mt_t *p)
{
    if (!p) return;
    free(p->run_at);
    free(p->row_at);
    vfft_aligned_free(p->turn);
    vfft_aligned_free(p->tw_mem);
    vfft_aligned_free(p->strips_tw_mem);
    vfft_apart_free(p->plane);
    vfft_apart_free(p->buffers);
    vfft_aligned_free(p->flag);
    free(p);
}

//! The most threads that have work in both parts of such a transform: a group of columns and a strip for each.
static inline int vfft_fcp_mt_threads(int N, int row)
{
    const int columns = N / row / _FCP_COLS, strips = (row + _FCP_MT_STRIP - 1) / _FCP_MT_STRIP;
    return columns < strips ? columns : strips;
}

/*! Tells whether a shape is a chain in two parts: a legal chain without tiles and groups, whose row is the
 *  product of two radices or more, with two stages or more behind them. */
static inline int vfft_fcp_mt_shape_legal(int N, const vfft_fcp_shape_t *z)
{
    int q;
    if (!z->row || z->tile || z->group || !_fcp_chain_legal(N, z)) return 0;
    q = _fcp_stages_of(z, z->row);
    return q >= 2 && q + 2 <= z->nf;
}

/*! Fills the records of one strip: for every later stage one for each vector of its runs.
 *
 * @param table  where they stand among those of the strips
 */
static inline void _fcp_mt_fill_strip(const vfft_fcp_mt_t *p, const vfft_fcp_shape_t *z, const _fcp_circle_t *t,
                                      int strip, int table)
{
    const int from = strip * _FCP_MT_STRIP;
    const int places = p->row - from < _FCP_MT_STRIP ? p->row - from : _FCP_MT_STRIP;
    int s, r, v, i;
    for (s = z->nf - p->njoin - 1; s < z->nf; s++)
    {
        const int before = _fcp_product(z, s), R = z->chain[s];
        const long long step = p->N / before / R;
        const size_t at = s == z->nf - 1 ? p->last_tw : p->join[s - (z->nf - p->njoin - 1)].tw;
        char *tw = p->strips_tw + (size_t)table * p->strip_tw + at;
        for (r = 0; r < before; r += p->row)
            for (v = 0; v < places; v += _FCP_COLS, tw += _fcp_record_vectors(R) * _FCP_VECTOR)
                for (i = 0; i < _FCP_COLS; i++)
                {
                    const long long k = p->turn ? r : r + from + (v + i < places ? v + i : v);
                    _fcp_record((vfft_real *)tw + 2 * i, R, t, k * step);
                }
    }
}

/*! Fills the two lists of a column: W^(q v) for the places v within a strip, the real parts of a vector and
 *  then its imaginary parts, each number twice; and W^(q p) for the first place p of every strip. */
static inline void _fcp_mt_fill_turn(const vfft_fcp_mt_t *p, const _fcp_circle_t *t, int column)
{
    const long long q = column - p->below;
    vfft_real *to = p->turn + (size_t)column * p->turn_values;
    int i;
    for (i = 0; i < _FCP_MT_STRIP; i++)
    {
        const vfft_cld_t w = _fcp_power(t, q * i);
        vfft_real *lane = to + 4 * _FCP_COLS * (i / _FCP_COLS) + 2 * (i % _FCP_COLS);
        lane[0] = lane[1] = (vfft_real)w.re;
        lane[2 * _FCP_COLS] = lane[2 * _FCP_COLS + 1] = (vfft_real)-w.im;
    }
    to += 4 * _FCP_MT_STRIP;
    for (i = 0; i < p->strips; i++, to += 2)
    {
        const vfft_cld_t w = _fcp_power(t, q * i * _FCP_MT_STRIP);
        to[0] = (vfft_real)w.re;
        to[1] = (vfft_real)-w.im;
    }
}

/*!
 * @brief Creates a plan in two parts; NULL when the shape is not legal or memory runs out.
 *
 * @param N  the length
 * @param z  the shape
 * @param T  the most threads that will run it
 */
static inline vfft_fcp_mt_t *vfft_fcp_mt_create(int N, const vfft_fcp_shape_t *z, int T)
{
    vfft_fcp_mt_t *p;
    _fcp_circle_t circle;
    size_t off[VFFT_FCP_MAX_NF], bytes = 0, run, strip_bytes;
    const int nf = z->nf;
    int R0, Rl, q, s, i;
    if (!vfft_fcp_mt_shape_legal(N, z) || T < 1 || T > THREAD_POOL_MAX_DISPATCH) return NULL;
    p = (vfft_fcp_mt_t *)vfft_plain_calloc(1, sizeof *p);
    if (!p) return NULL;
    R0 = z->chain[0];
    Rl = z->chain[nf - 1];
    q = _fcp_stages_of(z, z->row);
    run = _fcp_run_bytes(R0);
    p->N = N;
    p->row = z->row;
    p->rows = N / z->row;
    p->T = vfft_fcp_mt_threads(N, z->row);
    if (p->T > T) p->T = T;

    //! The columns.
    p->first[0] = _fcp_first_of(R0)->run[0];
    p->first[1] = _fcp_first_of(R0)->run[1];
    p->S = (size_t)(N / R0) * _FCP_POINT;
    p->below = _fcp_below(z, q, nf);
    p->runs = p->row / R0;
    p->runs_below = _fcp_below(z, 1, q);
    p->column_bytes = (size_t)p->runs * run;
    for (i = 0; i < _FCP_MT_BLOCK; i++) p->place[i] = (unsigned)((size_t)i * p->column_bytes);
    for (s = 1; s < q; s++)
    {
        off[s] = bytes;
        bytes += _fcp_records_bytes(z->chain[s], _fcp_product(z, s), R0);
    }
    p->nmiddle = q - 2;
    for (s = 0; s < p->nmiddle; s++) p->middle[s] = _fcp_middle(z->chain[s + 1], _fcp_product(z, s + 1), R0, off[s + 1]);
    p->to_row = _fcp_last(z->chain[q - 1], _fcp_product(z, q - 1), R0, off[q - 1]);

    //! The strips: all stages but the last one run on the rows of one leg of the last, where the strip is large.
    p->strips = (p->row + _FCP_MT_STRIP - 1) / _FCP_MT_STRIP;
    strip_bytes = (size_t)p->rows * _FCP_MT_STRIP * _FCP_POINT;
    p->legs_rows = p->rows / Rl;
    p->parts = (long long)strip_bytes > vfft_cpu_l1d_bytes() / 3 * 2 ? Rl : 1;
    p->part = p->rows / p->parts;
    for (s = q; s < nf; s++)
    {
        const _fcp_later_t *k = _fcp_later_of(z->chain[s]);
        const int rows = _fcp_product(z, s) / p->row;
        if (s == nf - 1)
        {
            p->last[0] = k->last[0];
            p->last[1] = k->last[1];
            p->last_tw = p->strip_tw;
        }
        else
        {
            _fcp_join_t *j = &p->join[p->njoin++];
            j->run[0] = k->middle[0];
            j->run[1] = k->middle[1];
            j->radix = z->chain[s];
            j->rows = rows;
            j->tw = p->strip_tw;
        }
        p->strip_tw += (size_t)rows * (_FCP_MT_STRIP / _FCP_COLS) * _fcp_record_vectors(z->chain[s]) * _FCP_VECTOR;
    }

    p->tables = p->strips;
    if (z->turned)
    {
        p->tables = p->strips > 1 && p->row % _FCP_MT_STRIP ? 2 : 1;
        p->turn_values = 4 * _FCP_MT_STRIP + (size_t)(p->strips + _FCP_COLS - 1) / _FCP_COLS * (2 * _FCP_COLS); //! whole vectors
        p->turn = (vfft_real *)vfft_aligned_alloc((size_t)p->rows * p->turn_values * sizeof *p->turn);
    }
    p->run_at = (unsigned *)vfft_plain_malloc((size_t)p->runs * sizeof *p->run_at);
    p->row_at = (size_t *)vfft_plain_malloc((size_t)p->rows * sizeof *p->row_at);
    p->tw = _fcp_alloc_at(bytes, 1024, &p->tw_mem);
    p->strips_tw = _fcp_alloc_at(p->strip_tw * (size_t)p->tables, 1024, &p->strips_tw_mem);
    //! A buffer holds a block of columns, or a strip and, for a last strip of odd width, its results.
    p->buffer_bytes = _FCP_MT_BLOCK * p->column_bytes;
    if (p->buffer_bytes < 2 * strip_bytes) p->buffer_bytes = 2 * strip_bytes;
    p->buffers = (char *)vfft_apart_slots_alloc((size_t)p->T, p->buffer_bytes);
    p->plane = (char *)vfft_apart_alloc((size_t)N * _FCP_POINT + 4096);
    p->flag = (thread_flag_t *)vfft_aligned_calloc((size_t)p->T, sizeof(thread_flag_t));
    if (!p->run_at || !p->row_at || !p->tw || !p->strips_tw || !p->buffers || !p->plane || !p->flag ||
        (z->turned && !p->turn) || !_fcp_circle_init(&circle, N))
    {
        vfft_fcp_mt_destroy(p);
        return NULL;
    }
    for (i = 0; i < p->runs; i++) p->run_at[i] = (unsigned)((size_t)_fcp_place(z, 1, q, i - p->runs_below) * run);
    for (i = 0; i < p->rows; i++)
        p->row_at[i] = (size_t)_fcp_place(z, q, nf, i - p->below) * (size_t)p->row * _FCP_POINT;
    for (s = 1; s < q; s++) _fcp_fill_records(p->tw + off[s], &circle, z->chain[s], _fcp_product(z, s), R0);
    for (i = 0; i < p->tables; i++) _fcp_mt_fill_strip(p, z, &circle, z->turned && i ? p->strips - 1 : i, i);
    for (i = 0; i < p->rows && p->turn; i++) _fcp_mt_fill_turn(p, &circle, i);
    _fcp_circle_free(&circle);
    return p;
}

//! Sets a plan up to write its results past the caches, when it runs with two buffers and its rows are whole lines.
static inline void vfft_fcp_mt_set_past(vfft_fcp_mt_t *p) { p->past = (size_t)p->row * _FCP_POINT % 64 == 0; }

/*! Asks for the lines of a row that is written next. The rows of neighbouring columns lie scattered over the
 *  plane, and each is too short for the hardware to see it coming. */
static inline void _fcp_mt_ask(const char *row, size_t bytes)
{
    const char *line = (const char *)((uintptr_t)row & ~(uintptr_t)63), *end = row + bytes;
    for (; line < end; line += 64) __builtin_prefetch(line, 1, 3); //! PREFETCHW: every AVX2 CPU since Broadwell has it
}

//! The product of the values of a vector and as many numbers, whose real and imaginary parts stand twice each.
static inline __m256 _fcp_mt_times(__m256 x, __m256 re, __m256 im)
{
    return _mm256_fmaddsub_ps(x, re, _mm256_mul_ps(_mm256_shuffle_ps(x, x, 0xB1), im));
}

/*! Turns a row of n values: the one at place p = 16 i + v is multiplied by W^(16 q i) and by W^(q v), or by
 *  the conjugates of both. `turn` has the two lists of its column (_fcp_mt_fill_turn). */
static inline void _fcp_mt_turn(float *x, int n, const float *turn, int bwd)
{
    const __m256 sign = _mm256_set1_ps(bwd ? -0.0f : 0.0f);
    const float *base = turn + 4 * _FCP_MT_STRIP;
    __m256 re[_FCP_MT_STRIP / _FCP_COLS], im[_FCP_MT_STRIP / _FCP_COLS];
    int v;
    for (v = 0; v < _FCP_MT_STRIP / _FCP_COLS; v++)
    {
        re[v] = _mm256_load_ps(turn + 4 * _FCP_COLS * v);
        im[v] = _mm256_xor_ps(_mm256_load_ps(turn + 4 * _FCP_COLS * v + 2 * _FCP_COLS), sign);
    }
    for (; n > 0; n -= _FCP_MT_STRIP, base += 2)
    {
        const __m256 bre = _mm256_broadcast_ss(base), bim = _mm256_xor_ps(_mm256_broadcast_ss(base + 1), sign);
        if (n >= _FCP_MT_STRIP)
            for (v = 0; v < _FCP_MT_STRIP / _FCP_COLS; v++, x += 2 * _FCP_COLS)
                _mm256_storeu_ps(x, _fcp_mt_times(_fcp_mt_times(_mm256_loadu_ps(x), bre, bim), re[v], im[v]));
        else
            for (v = 0; v * _FCP_COLS < n; v++, x += 2 * _FCP_COLS)
            {
                //! The last vector of the row may hold fewer values. The places behind them belong to the next row.
                const __m256i count = _mm256_cmpgt_epi32(_mm256_set1_epi32(2 * (n - v * _FCP_COLS)),
                                                         _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7));
                _mm256_maskstore_ps(x, count, _fcp_mt_times(_fcp_mt_times(_mm256_maskload_ps(x, count), bre, bim), re[v], im[v]));
            }
    }
}

/*! The first part: the columns lo .. hi - 1 of the input, counted from the first one with a negative number.
 *  lo is a multiple of 4, and so is hi, unless the columns end there. */
static inline void _fcp_mt_columns(const vfft_fcp_mt_t *p, int bwd, const char *in, char *W, char *buffer, int lo, int hi)
{
    const size_t row = (size_t)p->row * _FCP_POINT;
    int c, i, n;
    for (c = lo; c < hi; c += n)
    {
        n = hi - c < _FCP_MT_BLOCK ? (hi - c) / _FCP_COLS * _FCP_COLS : _FCP_MT_BLOCK;
        if (!n) //! the last group ends with the last column, and repeats some of the one before it
        {
            n = _FCP_COLS;
            c = hi - n;
        }
        for (i = 0; i < p->runs; i++)
        {
            const ptrdiff_t at = (ptrdiff_t)(i - p->runs_below) * p->rows + (c - p->below);
            _fcp_run_first(p->first[bwd], in, (size_t)p->N * _FCP_POINT, p->S, at * (ptrdiff_t)_FCP_POINT, p->place,
                           (size_t)n / _FCP_COLS, buffer + p->run_at[i]);
        }
        _fcp_mt_ask(W + p->row_at[c], row);
        for (i = 0; i < n; i++)
        {
            char *column = buffer + p->place[i];
            if (i + 1 < n) _fcp_mt_ask(W + p->row_at[c + i + 1], row);
            _fcp_run_middle(p->middle, 0, p->nmiddle, bwd, column, p->column_bytes, p->tw);
            _fcp_run_last(&p->to_row, bwd, column, W + p->row_at[c + i], p->tw);
            if (p->turn) _fcp_mt_turn((float *)(W + p->row_at[c + i]), p->row, p->turn + (size_t)(c + i) * p->turn_values, bwd);
        }
    }
}

/*! Copies `places` values of each of the rows, which begin at `from`, to the buffer, `width` bytes for each.
 *  What is left of the last vector becomes 0: it takes part in the arithmetic and counts for nothing. */
static inline void _fcp_mt_pull(const char *from, size_t row, char *to, size_t width, int places, int rows)
{
    int i;
    if (places == _FCP_MT_STRIP)
        for (; rows; rows--, from += row, to += width)
        {
            const __m256 a = _mm256_loadu_ps((const float *)from), b = _mm256_loadu_ps((const float *)(from + 32));
            const __m256 c = _mm256_loadu_ps((const float *)(from + 64)), d = _mm256_loadu_ps((const float *)(from + 96));
            _mm256_store_ps((float *)to, a);
            _mm256_store_ps((float *)(to + 32), b);
            _mm256_store_ps((float *)(to + 64), c);
            _mm256_store_ps((float *)(to + 96), d);
        }
    else
        for (; rows; rows--, from += row, to += width)
        {
            float last[2 * _FCP_COLS] = { 0 };
            const int full = places / _FCP_COLS * _FCP_COLS;
            for (i = 0; i < full; i += _FCP_COLS)
                _mm256_store_ps((float *)to + 2 * i, _mm256_loadu_ps((const float *)from + 2 * i));
            if (full == places) continue;
            for (i = 2 * full; i < 2 * places; i++) last[i - 2 * full] = ((const float *)from)[i];
            _mm256_store_ps((float *)to + 2 * full, _mm256_loadu_ps(last));
        }
}

//! Copies the results of a strip of 16 places to the output past the caches: two lines of each row.
static inline void _fcp_mt_push(const char *results, char *out, size_t row, int rows)
{
    for (; rows; rows--, results += 128, out += row)
    {
        const __m256 a = _mm256_load_ps((const float *)results), b = _mm256_load_ps((const float *)(results + 32));
        const __m256 c = _mm256_load_ps((const float *)(results + 64)), d = _mm256_load_ps((const float *)(results + 96));
        _mm256_stream_ps((float *)out, a);
        _mm256_stream_ps((float *)(out + 32), b);
        _mm256_stream_ps((float *)(out + 64), c);
        _mm256_stream_ps((float *)(out + 96), d);
    }
}

/*! The second part: the strips lo .. hi - 1 of the plane. past: their results go to the output past the
 *  caches. */
static inline void _fcp_mt_strips(const vfft_fcp_mt_t *p, int bwd, const char *W, char *out, int past, char *buffer, int lo, int hi)
{
    const size_t row = (size_t)p->row * _FCP_POINT, legs = (size_t)p->legs_rows;
    int i, u, s, r;
    for (i = lo; i < hi; i++)
    {
        const int left = p->row - i * _FCP_MT_STRIP, places = left < _FCP_MT_STRIP ? left : _FCP_MT_STRIP;
        const size_t at = (size_t)i * _FCP_MT_STRIP * _FCP_POINT;
        const size_t vectors = (size_t)(places + _FCP_COLS - 1) / _FCP_COLS, width = vectors * _FCP_VECTOR;
        const int table = !p->turn ? i : places < _FCP_MT_STRIP ? p->tables - 1 : 0;
        const char *tw = p->strips_tw + (size_t)table * p->strip_tw;
        for (u = 0; u < p->parts; u++)
        {
            const size_t first = (size_t)u * (size_t)p->part;
            char *part = buffer + first * width;
            _fcp_mt_pull(W + at + first * row, row, part, width, places, p->part);
            for (s = 0; s < p->njoin; s++)
            {
                const _fcp_join_t *j = &p->join[s];
                j->run[bwd](part, tw + j->tw, (size_t)j->rows * width, (size_t)(p->part / (j->rows * j->radix)));
            }
        }
        if (past && places == _FCP_MT_STRIP)
        {
            char *results = buffer + (size_t)p->rows * width;
            p->last[bwd](buffer, results, tw + p->last_tw, legs * width, legs * width, legs, vectors, 0, 0);
            _fcp_mt_push(results, out + at, row, p->rows);
        }
        else if (places % _FCP_COLS == 0)
            p->last[bwd](buffer, out + at, tw + p->last_tw, legs * width, legs * row, legs, vectors,
                         (ptrdiff_t)row - (ptrdiff_t)width, 0);
        else
        {
            /* The last strip of rows whose length is no multiple of 4. Its last vector would write over the
             * next row, whose places another thread has written, so its results go by way of the buffer. */
            char *results = buffer + (size_t)p->rows * width;
            p->last[bwd](buffer, results, tw + p->last_tw, legs * width, legs * width, legs, vectors, 0, 0);
            for (r = 0; r < p->rows; r++)
                memcpy(out + at + (size_t)r * row, results + (size_t)r * width, (size_t)places * _FCP_POINT);
        }
    }
}

//! What one thread needs to know about a run.
typedef struct
{
    const vfft_fcp_mt_t *p;
    int bwd, T, w; //!< the direction, the threads, this thread
    int past;      //!< 1: the results go past the caches
    const char *in;
    char *W, *out; //!< the plane and the output
} _fcp_mt_arg;

//! Runs the share of one thread.
static void _fcp_mt_share(void *v)
{
    const _fcp_mt_arg *a = (const _fcp_mt_arg *)v;
    const vfft_fcp_mt_t *p = a->p;
    const long groups = p->rows / _FCP_COLS;
    char *buffer = (char *)vfft_apart_slot(p->buffers, (size_t)a->w, p->buffer_bytes);
    //! The last thread takes the columns that are left over; they go with a group of its own.
    _fcp_mt_columns(p, a->bwd, a->in, a->W, buffer, (int)(a->w * groups / a->T) * _FCP_COLS,
                    a->w + 1 == a->T ? p->rows : (int)((a->w + 1) * groups / a->T) * _FCP_COLS);
    if (a->T > 1) thread_pool_meet(p->flag, a->T, a->w, p->run);
    _fcp_mt_strips(p, a->bwd, a->W, a->out, a->past, buffer, (int)((long)a->w * p->strips / a->T),
                   (int)((long)(a->w + 1) * p->strips / a->T));
    if (a->past) _mm_sfence(); //! before the pool tells the caller that this share is done
}

/*!
 * @brief Runs the transform on as many of the plan's threads as the pool has. The two buffers may be one.
 *
 * It must run on the thread that calls the library, never on a worker: the pool does not nest.
 */
static inline void vfft_fcp_mt_execute(vfft_fcp_mt_t *p, int bwd, const vfft_real *zin, vfft_real *zout)
{
    _fcp_mt_arg a[THREAD_POOL_MAX_DISPATCH];
    const int T = p->T > 1 ? thread_pool_workers_for(p->T) : 1;
    const int past = p->past && zin != zout && (uintptr_t)zout % 64 == 0;
    char *W = past || zin == zout ? _fcp_plane_for(p->plane, zout) : (char *)zout;
    int w;
    p->run++;
    for (w = 0; w < T; w++)
    {
        a[w].p = p;
        a[w].bwd = bwd;
        a[w].T = T;
        a[w].w = w;
        a[w].past = past;
        a[w].in = (const char *)zin;
        a[w].W = W;
        a[w].out = (char *)zout;
    }
    thread_pool_run(T, _fcp_mt_share, a, sizeof a[0]);
}
#endif // VFFT_FCP_ON

#endif // VFFT_IL_FLATCP_MT_H
