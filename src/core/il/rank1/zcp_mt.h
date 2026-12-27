/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/*!
 * @file zcp_mt.h
 * @brief ZCP on several threads: one transform in two parts, with one meeting of all threads
 *        between them.
 *
 * The idea. The first stages of the chain work on line blocks (il/rank1/zcp.h). Their product is
 * `row`, and after them the plane holds N / row runs of `row` points, its rows. Every later stage
 * combines equal places of different rows. So the transform has two parts that share no line of
 * memory among the threads that write it:
 * @verbatim
 *   blocks   a thread takes some lines of the input, four columns each, in single precision eight.
 *            The columns go through the first stages in the thread's buffer, and each becomes one row
 *            of the plane
 *   meeting  every thread waits until all have finished their blocks
 *   strips   a thread takes some strips of the plane, 128 bytes of every row: two neighbouring lines, with
 *            AVX-512 one. A strip goes through all the later stages in the thread's buffer (the first of them reads
 *            the plane, pull), and the last one writes it to the output (push)
 * @endverbatim
 * Each thread moves the data twice, whatever the length of the chain, and both parts leave the
 * plane's lines in the caches of the thread that uses them. The two parts are one hand-out of the
 * thread pool: a second hand-out would cost more than the meeting.
 *
 * The twiddles of the strips are the records of the serial plan in the sequence of the strips:
 * for each strip the records of all later stages, so that a thread reads them front to back.
 *
 * Which columns a thread takes. The strips of a thread are the places c0 .. c1 of the output's
 * rows, and its blocks the columns c0 .. c1 of the input's rows: the same part of the array.
 * With one buffer, or where the output of one transform is the input of the next, the lines that
 * a thread reads are then those that it wrote before, and lie in its own L2 cache.
 *
 * Any number of threads runs a plan, up to one for each piece of the split: the split is computed at
 * each call from the threads that the pool gives. The results do not depend on it.
 *
 * Only vfft.c includes this file: it includes common/support/threads.h, whose state belongs to one
 * translation unit.
 */
#ifndef VFFT_ZCP_MT_H
#define VFFT_ZCP_MT_H
#include "zcp.h"

#if VFFT_ZCP_ON
#include "common/support/threads.h"

typedef void (*vfft_zcp_pull_fn)(const char *in, char *out, const char *tw, size_t S, size_t OS, int G);
typedef void (*vfft_zcp_push_fn)(const char *in, char *out, const char *tw, size_t S, size_t OS,
                                 size_t pitch, int J);

#define _ZCP_STRIP ((size_t)128)                       //!< the width of a strip in bytes
#define _ZCP_STRIP_LINES ((int)(_ZCP_STRIP / _ZCP_LINE)) //!< its lines: two, with AVX-512 one
#define _ZCP_STRIP_COLS (_ZCP_STRIP_LINES * _ZCP_COLS)   //!< and its columns

/*!
 * @name The meeting
 * Every thread stores the number of the run in a flag of its own and then waits until all flags
 * hold it. A flag has two cache lines to itself, so a thread that arrives disturbs nobody but the
 * readers of its flag; a counter that all threads increment would travel through every core once
 * for each arrival.
 * @{
 */
typedef struct
{
    volatile int run;
    char pad[128 - sizeof(int)];
} _zcp_flag_t;

//! Waits until all T threads are here. `run` differs from the number of the run before.
static inline void _zcp_meet(_zcp_flag_t *flag, int T, int w, unsigned run)
{
    int i;
    _thread_pool_publish(&flag[w].run, (int)run);
    for (i = 0; i < T; i++)
        while (flag[i].run != (int)run) _mm_pause();
    __asm__ __volatile__("" ::: "memory"); //! nothing that follows is read before the wait
}
//! @}

//! The plan. Sizes and distances are in bytes; an array of two holds forward and backward.
typedef struct
{
    int T;                       //!< the threads that it has buffers for
    vfft_zcp_t *first;           //!< the first stages: a serial plan with line blocks, whose plane is used
    int *start;                  //!< the first block of each line of the input, and one entry more
    int row;                     //!< the points of a row of the plane
    int rows;                    //!< the rows
    int plane_is_output;         //!< 1: with two buffers the rows stand in the output, not in the plan's plane
    /*! The later stages of one strip. Before the last stage they run on one part of the rows after
     *  another: `parts` parts of `part` rows. */
    int part, parts;
    vfft_zcp_pull_fn pull;
    int pulls;                   //!< the butterflies of pull on one part
    _zcp_pass_t mid;             //!< the stages between pull and push, in the buffer
    vfft_zcp_push_fn push[2];
    size_t strip_tw;             //!< the records of one strip
    size_t last_tw, last_S, last_OS;
    int last_n;
    char *tw;                    //!< the records, strip after strip
    void *tw_mem;
    char *scratch;               //!< the buffers of the threads
    size_t scratch_bytes;        //!< the size of one
    int ahead;                   //!< the lines of the input that are asked for at a time (_zcp_mt_blocks); 0: none
    _zcp_flag_t *flag;
    unsigned run;                //!< the number of this run
} vfft_zcp_mt_t;

//! Destroys a plan; NULL does nothing.
static inline void vfft_zcp_mt_destroy(vfft_zcp_mt_t *p)
{
    if (!p) return;
    vfft_zcp_destroy(p->first);
    vfft_aligned_free(p->start);
    vfft_aligned_free(p->tw_mem);
    vfft_apart_free(p->scratch);
    vfft_aligned_free(p->flag);
    vfft_aligned_free(p);
}

/*! Tells whether a shape runs on several threads: legal, with line blocks and without a group, and
 *  with at least two stages after the blocks. */
static inline int vfft_zcp_mt_shape_legal(int N, const vfft_zcp_shape_t *z)
{
    return vfft_zcp_shape_legal(N, z) && z->line && !z->group && _zcp_stages_of(z, z->line) + 2 <= z->nf;
}

/*!
 * @brief Creates a threaded plan; NULL when the shape is not legal or memory runs out.
 *
 * @param N                the length
 * @param z                the shape; its line blocks give the rows of the plane
 * @param T                the most threads that will run it
 * @param plane_is_output  1: with two buffers the rows stand in the output. That saves the memory
 *                         traffic of a plane; a plane of its own is better while all three arrays
 *                         fit the caches of the threads, since the strips then read what the blocks
 *                         of the other threads wrote only once
 */
static inline vfft_zcp_mt_t *vfft_zcp_mt_create(int N, const vfft_zcp_shape_t *z, int T, int plane_is_output)
{
    vfft_zcp_mt_t *p;
    _zcp_circle_t circle;
    size_t at = 0;
    int nf, q, s, i, bwd, strip;
    char *tw;
    if (!vfft_zcp_mt_shape_legal(N, z) || T < 1 || T > THREAD_POOL_MAX_DISPATCH) return NULL;
    p = (vfft_zcp_mt_t *)vfft_aligned_calloc(1, sizeof *p);
    if (!p) return NULL;
    nf = z->nf;
    q = _zcp_stages_of(z, z->line);
    p->row = z->line;
    p->rows = N / z->line;
    //! No more threads than _zcp_mt_share has pieces for: the others would only come to the meeting.
    p->T = (p->row < p->rows ? p->row : p->rows) / _ZCP_STRIP_COLS;
    if (p->T > T) p->T = T;
    p->plane_is_output = plane_is_output;
    //! With two stages or more before the last one, a part is one butterfly of the last stage.
    p->part = nf - 1 - q >= 2 ? p->rows / z->chain[nf - 1] : p->rows;
    p->parts = p->rows / p->part;

    //! Where each stage finds its records within those of a strip: one for each line, for every row of its runs.
    p->mid.piece = (size_t)p->part * _ZCP_STRIP;
    for (s = q; s < nf; s++)
    {
        const size_t run = (size_t)(_zcp_product(z->chain, s) / p->row); //! its runs, in rows
        if (s == nf - 1)
        {
            p->last_tw = at;
            p->last_S = run * _ZCP_STRIP;
            p->last_OS = run * (size_t)p->row * _ZCP_POINT;
            p->last_n = (int)run;
        }
        else if (s > q)
        {
            p->mid.stage[p->mid.n].run = _ZCP_R(zcp_mid, z->chain[s]);
            p->mid.stage[p->mid.n].tw = at;
            p->mid.stage[p->mid.n].S = run * _ZCP_STRIP;
            p->mid.stage[p->mid.n++].span = run * (size_t)z->chain[s] * _ZCP_STRIP;
        }
        at += (size_t)_ZCP_STRIP_LINES * _zcp_record_bytes(z->chain[s]) * run;
    }
    p->strip_tw = at;
    p->pull = _ZCP_R(zcp_pull, z->chain[q]);
    p->pulls = p->part / z->chain[q];
    for (bwd = 0; bwd < 2; bwd++) p->push[bwd] = _ZCP_RD(zcp_push, z->chain[nf - 1], bwd);

    p->first = _zcp_create(N, z, 1);
    p->start = (int *)vfft_aligned_calloc((size_t)(p->rows / _ZCP_COLS + 1), sizeof(int));
    p->tw = _zcp_alloc_at(p->strip_tw * (size_t)(p->row / _ZCP_STRIP_COLS), 1024, &p->tw_mem);
    //! A buffer holds a line block (one line for each of `row` rows) or a strip (its lines of every row).
    p->scratch_bytes = (size_t)(p->row > _ZCP_STRIP_LINES * p->rows ? p->row : _ZCP_STRIP_LINES * p->rows) * _ZCP_LINE;
    p->scratch = (char *)vfft_apart_slots_alloc((size_t)p->T, p->scratch_bytes);
    p->flag = (_zcp_flag_t *)vfft_aligned_calloc((size_t)p->T, sizeof(_zcp_flag_t));
    if (!p->first || !p->start || !p->tw || !p->scratch || !p->flag || !_zcp_circle_init(&circle, N))
    {
        vfft_zcp_mt_destroy(p);
        return NULL;
    }
    for (i = 0; i < p->first->nblocks; i++) p->start[p->first->blocks[i].line / _ZCP_LINE + 1] = i + 1;
    tw = p->tw;
    for (strip = 0; strip < p->row / _ZCP_STRIP_COLS; strip++)
        for (s = q; s < nf; s++)
        {
            const long L = _zcp_product(z->chain, s);
            long k;
            for (k = _ZCP_STRIP_COLS * strip; k < L; k += p->row)
                for (i = 0; i < _ZCP_STRIP_LINES; i++) tw = _zcp_record(tw, &circle, N, k + i * _ZCP_COLS, L, z->chain[s]);
        }
    _zcp_circle_free(&circle);
    return p;
}

//! What one thread needs to know about a run.
typedef struct
{
    vfft_zcp_mt_t *p;
    int bwd, T, w; //!< the direction, the threads, this thread
    unsigned run;  //!< the number of the run
    const char *in;
    char *W, *out; //!< the plane and the output
} _zcp_mt_arg;

/*! Asks for the lines lo .. hi - 1 of every row of the input, one row after another. The input has as
 *  many rows as a row of the plane has points. */
static inline void _zcp_mt_ask(const vfft_zcp_mt_t *p, const char *in, int lo, int hi)
{
    const size_t from = (size_t)lo * _ZCP_LINE, to = (size_t)hi * _ZCP_LINE;
    size_t at;
    int r;
    for (r = 0; r < p->row; r++)
        for (at = from; at < to; at += 64) _mm_prefetch(in + (size_t)r * p->first->step + at, _MM_HINT_T1);
}
/*! The first part: the lines lo .. hi - 1 of the input. A block reads one line of every row. Where the
 *  input lies in the memory, each of these lines would open another page of it. So with p->ahead the
 *  lines are asked for in runs, for the next blocks at a time. */
static inline void _zcp_mt_blocks(const vfft_zcp_mt_t *p, int bwd, const char *in, char *W, char *buffer, int lo, int hi)
{
    const vfft_zcp_t *f = p->first;
    const int turn = p->ahead ? p->ahead : hi - lo;
    int next;
    if (p->ahead) _zcp_mt_ask(p, in, lo, lo + turn < hi ? lo + turn : hi);
    for (; lo < hi; lo = next)
    {
        next = lo + turn < hi ? lo + turn : hi;
        if (p->ahead && next < hi) _zcp_mt_ask(p, in, next, next + turn < hi ? next + turn : hi);
        f->block[bwd](in, buffer, f->tab, f->S, f->step, f->na, f->rows, f->blocks + p->start[lo],
                      f->blocks + p->start[next], W, f->tw);
    }
}

//! The second part: the strips lo .. hi - 1 of the plane.
static inline void _zcp_mt_strips(const vfft_zcp_mt_t *p, int bwd, const char *W, char *out, char *buffer, int lo, int hi)
{
    const size_t row = (size_t)p->row * _ZCP_POINT;
    const char *tw = p->tw + (size_t)lo * p->strip_tw;
    int i, u;
    for (i = lo; i < hi; i++, tw += p->strip_tw)
    {
        const size_t strip = (size_t)i * _ZCP_STRIP;
        for (u = 0; u < p->parts; u++)
        {
            char *part = buffer + (size_t)u * p->mid.piece;
            p->pull(W + strip + (size_t)u * (size_t)p->part * row, part, tw, row, _ZCP_STRIP, p->pulls);
            _zcp_run_pass(&p->mid, part, p->mid.piece, tw);
        }
        p->push[bwd](buffer, out + strip, tw + p->last_tw, p->last_S, p->last_OS, row, p->last_n);
    }
}

//! Runs the share of one thread.
static void _zcp_mt_share(void *v)
{
    const _zcp_mt_arg *a = (const _zcp_mt_arg *)v;
    vfft_zcp_mt_t *p = a->p;
    char *buffer = (char *)vfft_apart_slot(p->scratch, (size_t)a->w, p->scratch_bytes);
    /* The columns of the input and the places of a row are cut alike, in pieces of the smaller of
     * the two numbers: columns c0 .. c1 - 1 of each piece. The unit is the columns of a strip. */
    const int cut = p->row < p->rows ? p->row : p->rows, unit = _ZCP_STRIP_COLS;
    const int c0 = (int)((long)a->w * (cut / unit) / a->T) * unit;
    const int c1 = (int)((long)(a->w + 1) * (cut / unit) / a->T) * unit;
    int b;
    for (b = 0; b < p->rows; b += cut)
        _zcp_mt_blocks(p, a->bwd, a->in, a->W, buffer, (b + c0) / _ZCP_COLS, (b + c1) / _ZCP_COLS);
    _zcp_meet(p->flag, a->T, a->w, a->run);
    for (b = 0; b < p->row; b += cut)
        _zcp_mt_strips(p, a->bwd, a->W, a->out, buffer, (b + c0) / unit, (b + c1) / unit);
}

/*!
 * @brief Runs the transform on as many of the plan's threads as the pool has.
 *
 * It must run on the thread that calls the library, never on a worker: the pool does not nest. The
 * two buffers may be one.
 */
static inline void vfft_zcp_mt_execute(vfft_zcp_mt_t *p, int bwd, const vfft_real *zin, vfft_real *zout)
{
    _zcp_mt_arg a[THREAD_POOL_MAX_DISPATCH];
    const int T = thread_pool_workers_for(p->T);
    char *W = p->plane_is_output && zin != zout ? (char *)zout : _zcp_plane_for(p->first->plane, zout);
    int w;
    p->run++;
    for (w = 0; w < T; w++)
    {
        a[w].p = p;
        a[w].bwd = bwd;
        a[w].T = T;
        a[w].w = w;
        a[w].run = p->run;
        a[w].in = (const char *)zin;
        a[w].W = W;
        a[w].out = (char *)zout;
    }
    thread_pool_run(T, _zcp_mt_share, a, sizeof a[0]);
}
#endif // VFFT_ZCP_ON

#endif // VFFT_ZCP_MT_H
