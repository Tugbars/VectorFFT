/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/*!
 * @file zcv.h
 * @brief ZCP for a lane-major batch: K transforms of a power of two side by side, K = 4, 8, 16, 32
 *        or 64, 8 to 16777216 points. In single precision K = 8 to 64, from 256 points on, and with
 *        AVX-512 the same, up to the longest transform in stages.
 *
 * Element e of transform t stands at z[2 (e K + t)], so a line of 64 bytes holds one element of
 * four neighbouring transforms, its lanes, and in single precision of eight. The stages are those of
 * one transform (il/rank1/zcp.h); the lanes of a line take the place that the columns have there. All
 * lanes share their twiddles, so a record holds each factor once for every lane. The middle stages and
 * the last stage in place for one line of lanes are the kernels of one transform; kernels of their own
 * serve two lines under one record, and the first and the last stage, which see the caller's distance
 * between elements.
 *
 * Four forms:
 * @verbatim
 *   short    up to 128 points: one kernel is the whole transform, for a run of lanes
 *   lanes    the stages on one or two lines of lanes at a time. When the batch has just that many
 *            lanes and two buffers, the output is the work plane; else a plane of the thread is, and
 *            the last stage writes the lanes to their places. On several threads each takes lanes of
 *            its own
 *   phases   for batches with few lanes for each thread: the threads cut the transforms themselves.
 *            All stages but the last are one tile for each digit of the last one, and a thread takes
 *            some tiles of some lanes. Then all threads meet, and each takes some butterflies of the
 *            last stage, for all lanes
 *   long     from 65536 points on: two passes over the memory, il/rank1/zcp_long.h
 * @endverbatim
 * A tile holds the first stage too, unlike that of one transform: the first stage reads its legs a
 * whole number of elements apart, and an element of the batch is one or two lines, so nothing of
 * the input is read twice.
 *
 * How a batch is cut comes from its wisdom row (vfft_zcv_cut_t). Nothing here chooses it: the planner
 * and the estimate do (il/planning/zcp_shapes.h). A build without the kernels has the same functions
 * and no plan.
 *
 * Only vfft.c includes this file: it includes common/support/threads.h, whose state belongs to one
 * translation unit.
 */
#ifndef VFFT_ZCV_H
#define VFFT_ZCV_H
#include "zcp_mt.h"

/*! How a batch runs: the fields of its wisdom row. The shape names the form: one factor { N } is a
 *  short kernel, two factors { N1, N2 } are the two passes, and more are stages. */
typedef struct
{
    vfft_zcp_shape_t shape;
    int lanes;   //!< stages: the lanes that go through them at a time, one line of them or two; else 0
    int threads; //!< the threads that the batch uses; each has a piece of its own (vfft_zcv_pieces)
    int phases;  //!< stages: 1 where the threads cut the transforms, and not the lanes
} vfft_zcv_cut_t;

//! Tells whether two cuts are the same.
static inline int vfft_zcv_cut_same(const vfft_zcv_cut_t *a, const vfft_zcv_cut_t *b)
{
    return vfft_zcp_shape_same(&a->shape, &b->shape) && a->lanes == b->lanes && a->threads == b->threads &&
           a->phases == b->phases;
}

//! Writes a cut as text, for a message: 8.8.8.8 tile 512, 8 lanes, 4 threads.
static inline const char *vfft_zcv_cut_text(const vfft_zcv_cut_t *c, char *b, size_t cap)
{
    size_t at = strlen(vfft_zcp_shape_text(&c->shape, b, cap));
    if (c->lanes && at < cap) at += (size_t)snprintf(b + at, cap - at, ", %d lanes", c->lanes);
    if (at < cap)
        (void)snprintf(b + at, cap - at, ", %d thread%s%s", c->threads, c->threads == 1 ? "" : "s", c->phases ? " by phases" : "");
    return b;
}

#if VFFT_ZCP_ON
#include "zcp_long.h"

extern long _vfft_zcp_mt_count; //!< defined in vfft.c: counts the threaded runs

typedef void (*vfft_zcv_short_fn)(const vfft_real *in, vfft_real *out, int pairs);
typedef void (*vfft_zcv_first_fn)(const char *in, char *W, const int *tab, int n, size_t S, size_t leg);
typedef void (*vfft_zcv_out_fn)(const char *in, char *out, const char *tw, size_t S, size_t OS,
                                size_t pitch, int n);

#define _ZCV_LANES VFFT_ZCP_LINE_POINTS //!< the lanes that a line holds: 4, in float 8
#define _ZCV_TURN 16                    //!< phases: the butterflies of the last stage that all lanes run before the next ones

/*! The kernels of whole short batches. A kernel runs `pairs` pairs of neighbouring lanes. It takes
 *  one pair or a few at a time, and `lines` is the least number of lines that holds whole takes:
 *  the unit in which the lanes are dealt out to threads. */
static const struct
{
    int N, K, lines;
    vfft_zcv_short_fn run[2]; //!< forward, backward
} _zcv_short_kernels[] = {
#if !VFFT_ZCP_SHORT
    { 0, 0, 1, { NULL, NULL } }, //!< none
#else
#define _ZCV_SHORT(N, K, lines) { N, K, lines, { VFFT_IL_SYM(zcv_n##N##_k##K##_fwd), VFFT_IL_SYM(zcv_n##N##_k##K##_bwd) } }
    _ZCV_SHORT(8, 4, 1),   _ZCV_SHORT(8, 8, 1),   _ZCV_SHORT(8, 16, 1),   _ZCV_SHORT(8, 32, 1),   _ZCV_SHORT(8, 64, 1),
    _ZCV_SHORT(16, 4, 1),  _ZCV_SHORT(16, 8, 1),  _ZCV_SHORT(16, 16, 1),  _ZCV_SHORT(16, 32, 1),  _ZCV_SHORT(16, 64, 1),
    _ZCV_SHORT(32, 4, 1),  _ZCV_SHORT(32, 8, 1),  _ZCV_SHORT(32, 16, 1),  _ZCV_SHORT(32, 32, 1),  _ZCV_SHORT(32, 64, 1),
    _ZCV_SHORT(64, 4, 1),  _ZCV_SHORT(64, 8, 1),  _ZCV_SHORT(64, 16, 1),  _ZCV_SHORT(64, 32, 1),  _ZCV_SHORT(64, 64, 2),
    _ZCV_SHORT(128, 4, 1), _ZCV_SHORT(128, 8, 1), _ZCV_SHORT(128, 16, 1), _ZCV_SHORT(128, 32, 1), _ZCV_SHORT(128, 64, 2),
#undef _ZCV_SHORT
#endif
};

/*! The kernels that have a number of lanes in their name: _ZCV_RD(2, first, R, bwd) is the first stage
 *  of radix R on two lines of lanes, zcv_first8, and zcv_first16 where a line holds eight. */
#if VFFT_ZCP_WIDE
#define _ZCV_RD(lines, kind, R, bwd) ((lines) == 1 ? _ZCP_RD(zcv_##kind##8, R, bwd) : _ZCP_RD(zcv_##kind##16, R, bwd))
#define _ZCV_MID(R) _ZCP_R(zcv_mid16, R)
#define _ZCV_LAST(R, bwd) _ZCP_RD(zcv_last16, R, bwd)
#else
#define _ZCV_RD(lines, kind, R, bwd) ((lines) == 1 ? _ZCP_RD(zcv_##kind##4, R, bwd) : _ZCP_RD(zcv_##kind##8, R, bwd))
#define _ZCV_MID(R) _ZCP_R(zcv_mid8, R)
#define _ZCV_LAST(R, bwd) _ZCP_RD(zcv_last8, R, bwd)
#endif

//! The stages on one or two lines of lanes. Sizes and distances are in bytes; an array of two holds forward and backward.
typedef struct
{
    int lanes;                   //!< one line of them, or two
    vfft_zcp_shape_t shape;      //!< its chain and its tile; tile N when the plane is one tile
    vfft_zcv_first_fn first[2];
    int leg;                     //!< the elements between the legs of the first stage
    int *tab;                    //!< for each run of the plane, the elements that its first butterfly reads
    int tiles, runs;             //!< the tiles, and the runs of the first stage in one
    _zcp_pass_t pass[2];         //!< the middle stages: in the tile, and over the plane
    size_t last_tw, last_S;
    int last_n;                  //!< the butterflies of the last stage
    vfft_zcp_mid_fn last[2];     //!< in the plane, which is the output
    vfft_zcv_out_fn last_out[2]; //!< from the plane to the output
    char *tw;
    void *tw_mem;
} vfft_zcv_t;

//! Destroys the stages; NULL does nothing.
static inline void vfft_zcv_destroy(vfft_zcv_t *p)
{
    if (!p) return;
    vfft_aligned_free(p->tab);
    vfft_aligned_free(p->tw_mem);
    vfft_aligned_free(p);
}

/*! Tells whether a shape is legal for a batch: at least three stages of radix 4 or 8 with the
 *  product N; a tile of the first stages, at least two and not the last, or 0 or N for none. */
static inline int vfft_zcv_shape_legal(int N, const vfft_zcp_shape_t *z)
{
    vfft_zcp_shape_t chain = *z;
    int s;
    if (z->line || z->group || z->nf < 3 || z->nf > VFFT_ZCP_MAX_NF) return 0;
    for (s = 0; s < z->nf; s++)
        if (z->chain[s] != 4 && z->chain[s] != 8) return 0;
    if (_zcp_product(z->chain, z->nf) != (long)N) return 0;
    if (z->tile == N) chain.tile = 0;
    if (!chain.tile) return 1;
    s = _zcp_stages_of(z, chain.tile);
    return s >= 2 && s < z->nf;
}

/*!
 * @brief Creates the stages; NULL when the shape is not legal or memory runs out.
 *
 * @param N      the length
 * @param lanes  one line of them, or two
 * @param z      the shape: a chain and a tile
 */
static inline vfft_zcv_t *vfft_zcv_create(int N, int lanes, const vfft_zcp_shape_t *z)
{
    vfft_zcv_t *p;
    _zcp_circle_t circle;
    size_t off[VFFT_ZCP_MAX_NF], bytes = 0;
    const size_t element = (size_t)lanes * _ZCP_POINT;
    const int lines = lanes / _ZCV_LANES;
    long c, high, runs;
    int s, bwd, nf, R0, Rl;
    if ((lanes != _ZCV_LANES && lanes != 2 * _ZCV_LANES) || !vfft_zcv_shape_legal(N, z)) return NULL;
    p = (vfft_zcv_t *)vfft_aligned_calloc(1, sizeof *p);
    if (!p) return NULL;
    nf = z->nf;
    R0 = z->chain[0];
    Rl = z->chain[nf - 1];
    p->lanes = lanes;
    p->shape = *z;
    if (!z->tile) p->shape.tile = N;
    p->leg = N / R0;
    p->tiles = N / p->shape.tile;
    p->runs = p->shape.tile / R0;

    //! The records of the stages 1, 2, .., one for each column.
    for (s = 1; s < nf; s++)
    {
        off[s] = bytes;
        bytes += _zcp_record_bytes(z->chain[s]) * (size_t)_zcp_product(z->chain, s);
    }
    p->tw = _zcp_alloc_at(bytes, 1024, &p->tw_mem);
    p->tab = (int *)vfft_aligned_alloc(2 * (size_t)(N / R0) * sizeof(int));
    if (!p->tw || !p->tab || !_zcp_circle_init(&circle, N)) { vfft_zcv_destroy(p); return NULL; }
    for (s = 1; s < nf; s++)
    {
        const long L = _zcp_product(z->chain, s);
        vfft_real *tw = (vfft_real *)(p->tw + off[s]);
        long k;
        int i;
        for (k = 0; k < L; k++, tw += _zcp_record_bytes(z->chain[s]) / sizeof *tw)
            for (i = 0; i < _ZCP_COLS; i++) _zcp_record_lane(tw + i, &circle, k * (N / (L * z->chain[s])), z->chain[s]);
    }
    _zcp_circle_free(&circle);

    /* The column c of each run, from its place: the legs 1, 2, .. of a negative column stand at c
     * and N / R0 elements on, and its leg 0 at c + N. */
    runs = N / R0;
    high = _zcp_largest(z->chain, 1, nf);
    for (c = high - runs + 1; c <= high; c++)
    {
        const long run = _zcp_place(z->chain, 1, nf, c);
        p->tab[2 * run] = (int)c;
        p->tab[2 * run + 1] = (int)(c < 0 ? c + N : c);
    }

    p->pass[0].piece = (size_t)p->shape.tile * element;
    p->pass[1].piece = (size_t)N * element;
    for (s = 1; s < nf - 1; s++)
    {
        const long L = _zcp_product(z->chain, s), span = L * z->chain[s];
        _zcp_pass_t *pass = &p->pass[span <= p->shape.tile ? 0 : 1];
        pass->stage[pass->n].run = lines == 1 ? _ZCP_R(zcp_mid, z->chain[s]) : _ZCV_MID(z->chain[s]);
        pass->stage[pass->n].tw = off[s];
        pass->stage[pass->n].S = (size_t)L * element;
        pass->stage[pass->n++].span = (size_t)span * element;
    }
    p->last_tw = off[nf - 1];
    p->last_n = (int)_zcp_product(z->chain, nf - 1);
    p->last_S = (size_t)p->last_n * element;
    for (bwd = 0; bwd < 2; bwd++)
    {
        p->first[bwd] = _ZCV_RD(lines, first, R0, bwd);
        p->last[bwd] = lines == 1 ? _ZCP_RD(zcp_last, Rl, bwd) : _ZCV_LAST(Rl, bwd);
        p->last_out[bwd] = _ZCV_RD(lines, lasto, Rl, bwd);
    }
    return p;
}

/*! Runs all stages that fit the tile on the tiles lo .. hi - 1 of the plane W. `pitch` is the
 *  distance between two elements of the input. */
static inline void _zcv_run_tiles(const vfft_zcv_t *p, int bwd, const char *in, size_t pitch, char *W, int lo, int hi)
{
    const size_t tile = p->pass[0].piece;
    int t;
    for (t = lo; t < hi; t++)
    {
        p->first[bwd](in, W + (size_t)t * tile, p->tab + 2 * t * p->runs, p->runs, pitch, (size_t)p->leg * pitch);
        _zcp_run_pass(&p->pass[0], W + (size_t)t * tile, tile, p->tw);
    }
}

//! Runs the butterflies lo .. hi - 1 of the last stage, in place when W is the output.
static inline void _zcv_run_last(const vfft_zcv_t *p, int bwd, char *W, char *out, size_t pitch, int lo, int hi)
{
    const char *tw = p->tw + p->last_tw + (size_t)lo * _zcp_record_bytes(p->shape.chain[p->shape.nf - 1]);
    char *from = W + (size_t)lo * (size_t)p->lanes * _ZCP_POINT;
    if (W == out)
        p->last[bwd](from, tw, p->last_S, hi - lo);
    else
        p->last_out[bwd](from, out + (size_t)lo * pitch, tw, p->last_S, (size_t)p->last_n * pitch, pitch, hi - lo);
}

/*! Runs the whole transform on the lanes from in on; W is the output itself, or a plane with room
 *  for all points of the lanes. */
static inline void _zcv_run(const vfft_zcv_t *p, int bwd, const char *in, char *out, size_t pitch, char *W)
{
    _zcv_run_tiles(p, bwd, in, pitch, W, 0, p->tiles);
    _zcp_run_pass(&p->pass[1], W, p->pass[1].piece, p->tw);
    _zcv_run_last(p, bwd, W, out, pitch, 0, p->last_n);
}

//! The form of a batch: the file header names them.
typedef enum { VFFT_ZCV_SHORT, VFFT_ZCV_BY_LANES, VFFT_ZCV_PHASES, VFFT_ZCV_LONG } vfft_zcv_form_t;

//! The plan of a batch.
typedef struct
{
    int K, T;
    vfft_zcv_cut_t cut;         //!< what it was created from
    vfft_zcv_form_t form;
    int pieces;                 //!< what is dealt out to the threads (vfft_zcv_pieces)
    vfft_zcv_short_fn run[2];   //!< the short kernel
    int lines;                  //!< the lanes that go through a kernel together, in lines
    vfft_zcv_t *stages;         //!< the stages on `lines` lines; NULL for the other forms
    vfft_zcp_long_t *two;       //!< the two passes; they serve calls with one buffer too
    char *plane;                //!< a plane for each thread, or one with all lanes for all (phases)
    size_t plane_bytes;
    thread_flag_t *flag;        //!< phases: the meeting
    unsigned run_number;
} vfft_zcv_plan_t;

//! Destroys the plan of a batch; NULL does nothing.
static inline void vfft_zcv_plan_destroy(vfft_zcv_plan_t *p)
{
    if (!p) return;
    vfft_zcv_destroy(p->stages);
    vfft_zcp_long_destroy(p->two);
    vfft_apart_free(p->plane);
    vfft_aligned_free(p->flag);
    vfft_aligned_free(p);
}

//! The short kernel of a batch; -1 when it has none.
static inline int _zcv_short_kernel(int N, size_t K)
{
    int i;
    for (i = 0; i < (int)(sizeof _zcv_short_kernels / sizeof _zcv_short_kernels[0]); i++)
        if (_zcv_short_kernels[i].N == N && (size_t)_zcv_short_kernels[i].K == K) return i;
    return -1;
}

//! Tells whether a batch can be cut this way, whatever the threads are.
static inline int _zcv_form_legal(int N, size_t K, const vfft_zcv_cut_t *c)
{
    if (!vfft_zcp_band_lanes(N, K)) return 0;
    if (c->shape.nf <= 2 && (c->lanes || c->phases || c->shape.line || c->shape.tile || c->shape.group)) return 0;
    if (c->shape.nf == 1) return c->shape.chain[0] == N && _zcv_short_kernel(N, K) >= 0;
    if (c->shape.nf == 2) return vfft_zcp_long_legal(N, c->shape.chain[0], c->shape.chain[1]);
    return vfft_zcv_shape_legal(N, &c->shape) && (c->lanes == _ZCV_LANES || c->lanes == 2 * _ZCV_LANES) &&
           (size_t)c->lanes <= K && (!c->phases || c->shape.tile == N / c->shape.chain[c->shape.nf - 1]);
}

/*! The pieces of a batch that threads can take: the runs of lanes that go through the kernels together,
 *  and by phases the tiles of each. The two passes divide among any number of threads. */
static inline int vfft_zcv_pieces(int N, size_t K, const vfft_zcv_cut_t *c)
{
    if (c->shape.nf == 2) return THREAD_POOL_MAX_DISPATCH;
    if (c->shape.nf == 1) return (int)K / (_ZCV_LANES * _zcv_short_kernels[_zcv_short_kernel(N, K)].lines);
    return (int)K / c->lanes * (c->phases ? N / c->shape.tile : 1);
}

//! Tells whether a batch can be cut this way, with a piece for each thread.
static inline int vfft_zcv_cut_legal(int N, size_t K, const vfft_zcv_cut_t *c)
{
    return _zcv_form_legal(N, K, c) && c->threads >= 1 && c->threads <= THREAD_POOL_MAX_DISPATCH &&
           c->threads <= vfft_zcv_pieces(N, K, c);
}

/*!
 * @brief Creates the plan of a batch; NULL when the cut is not legal or memory runs out.
 *
 * @param N  the length
 * @param K  the lanes: 4, 8, 16, 32 or 64; in float from 8 on
 * @param c  how the batch is cut
 */
static inline vfft_zcv_plan_t *vfft_zcv_plan_create(int N, size_t K, const vfft_zcv_cut_t *c)
{
    vfft_zcv_plan_t *p;
    if (!vfft_zcv_cut_legal(N, K, c)) return NULL;
    p = (vfft_zcv_plan_t *)vfft_aligned_calloc(1, sizeof *p);
    if (!p) return NULL;
    p->K = (int)K;
    p->T = c->threads;
    p->cut = *c;
    p->pieces = vfft_zcv_pieces(N, K, c);
    p->lines = c->lanes / _ZCV_LANES;
    if (c->shape.nf == 1)
    {
        const int i = _zcv_short_kernel(N, K);
        p->form = VFFT_ZCV_SHORT;
        p->run[0] = _zcv_short_kernels[i].run[0];
        p->run[1] = _zcv_short_kernels[i].run[1];
        p->lines = _zcv_short_kernels[i].lines;
        return p;
    }
    if (c->shape.nf == 2)
    {
        vfft_zcp_long_shape_t s;
        vfft_zcp_long_shape(N, (int)K, p->T, c->shape.chain[0], 0, vfft_cpu_l2_bytes(), vfft_cpu_l3_bytes(), &s);
        p->form = VFFT_ZCV_LONG;
        p->two = vfft_zcp_long_create(N, (int)K, p->T, &s);
        if (p->two) return p;
        vfft_zcv_plan_destroy(p);
        return NULL;
    }
    p->form = c->phases ? VFFT_ZCV_PHASES : VFFT_ZCV_BY_LANES;
    p->stages = vfft_zcv_create(N, c->lanes, &c->shape);
    //! 4 KB of slack for the place of a plane within its page (_zcp_plane_for).
    p->plane_bytes = (size_t)N * (c->phases ? K : (size_t)c->lanes) * _ZCP_POINT + 4096;
    p->plane = (char *)vfft_apart_slots_alloc(c->phases ? 1 : (size_t)p->T, p->plane_bytes);
    if (c->phases) p->flag = (thread_flag_t *)vfft_aligned_calloc((size_t)p->T, sizeof(thread_flag_t));
    if (!p->stages || !p->plane || (c->phases && !p->flag)) { vfft_zcv_plan_destroy(p); return NULL; }
    return p;
}

//! What one thread needs to know about a run.
typedef struct
{
    vfft_zcv_plan_t *p;
    int bwd, T, w; //!< the direction, the threads, this thread
    int lo, hi;    //!< its pieces
    const char *in;
    char *out;
} _zcv_arg;

//! Runs the lines lo to hi of a batch through the stages, in the plane of thread w.
static inline void _zcv_lanes_run(const vfft_zcv_plan_t *p, int bwd, int w, int lo, int hi, const char *in, char *out)
{
    const size_t pitch = (size_t)p->K * _ZCP_POINT, step = (size_t)p->lines * _ZCP_LINE;
    const vfft_zcv_t *s = p->stages;
    char *plane = (char *)vfft_apart_slot(p->plane, (size_t)w, p->plane_bytes);
    in += (size_t)lo * _ZCP_LINE;
    out += (size_t)lo * _ZCP_LINE;
    for (; lo < hi; lo += p->lines, in += step, out += step)
        _zcv_run(s, bwd, in, out, pitch, s->lanes == p->K && in != out ? out : _zcp_plane_for(plane, out));
}
//! Runs the pieces of one thread: whole transforms on lanes of its own.
static void _zcv_lanes_share(void *v)
{
    const _zcv_arg *a = (const _zcv_arg *)v;
    const vfft_zcv_plan_t *p = a->p;
    const int lo = a->lo * p->lines, hi = a->hi * p->lines;
    if (p->form == VFFT_ZCV_SHORT)
        p->run[a->bwd]((const vfft_real *)(a->in + (size_t)lo * _ZCP_LINE),
                       (vfft_real *)(a->out + (size_t)lo * _ZCP_LINE), 2 * (hi - lo));
    else
        _zcv_lanes_run(p, a->bwd, a->w, lo, hi, a->in, a->out);
}

/*! Runs the tiles of one thread, meets the others, and runs its butterflies of the last stage. Of more
 *  lanes than go through the stages together, each run has a part of the plane to itself. A piece is one
 *  tile of one run, and the runs of a tile follow one another: they read neighbouring lines. */
static void _zcv_phases_share(void *v)
{
    const _zcv_arg *a = (const _zcv_arg *)v;
    vfft_zcv_plan_t *p = a->p;
    const vfft_zcv_t *s = p->stages;
    const int runs = p->K / s->lanes, end = (int)((long)s->last_n * (a->w + 1) / a->T);
    const size_t pitch = (size_t)p->K * _ZCP_POINT, step = (size_t)p->lines * _ZCP_LINE, part = s->pass[1].piece;
    char *W = runs == 1 && a->in != a->out ? a->out : _zcp_plane_for(p->plane, a->out);
    int i, next;
    for (i = a->lo; i < a->hi; i++)
        _zcv_run_tiles(s, a->bwd, a->in + (size_t)(i % runs) * step, pitch, W + (size_t)(i % runs) * part, i / runs,
                       i / runs + 1);
    thread_pool_meet(p->flag, a->T, a->w, p->run_number);
    //! A few butterflies for all runs, and then the next ones: the output is written from front to back.
    for (i = (int)((long)s->last_n * a->w / a->T); i < end; i = next)
    {
        int k;
        next = runs == 1 || i + _ZCV_TURN > end ? end : i + _ZCV_TURN;
        for (k = 0; k < runs; k++)
            _zcv_run_last(s, a->bwd, W + (size_t)k * part, a->out + (size_t)k * step, pitch, i, next);
    }
}

/*!
 * @brief Runs a batch on as many of the plan's threads as the pool has.
 *
 * It must run on the thread that calls the library when the plan has more than one thread. The two
 * buffers may be one.
 */
static inline void vfft_zcv_plan_execute(vfft_zcv_plan_t *p, int bwd, const vfft_real *zin, vfft_real *zout)
{
    _zcv_arg a[THREAD_POOL_MAX_DISPATCH];
    int T, w;
    if (p->T > 1) _vfft_zcp_mt_count++;
    if (p->two)
    {
        vfft_zcp_long_execute(p->two, bwd, zin, zout);
        return;
    }
    if (p->T == 1)
    {
        //! A short batch takes a few nanoseconds in all, so nothing is prepared for one thread.
        if (p->form == VFFT_ZCV_SHORT)
            p->run[bwd](zin, zout, p->K / 2);
        else
            _zcv_lanes_run(p, bwd, 0, 0, p->K / _ZCV_LANES, (const char *)zin, (char *)zout);
        return;
    }
    T = thread_pool_workers_for(p->T);
    p->run_number++;
    for (w = 0; w < T; w++)
    {
        a[w].p = p;
        a[w].bwd = bwd;
        a[w].T = T;
        a[w].w = w;
        a[w].lo = p->pieces * w / T;
        a[w].hi = p->pieces * (w + 1) / T;
        a[w].in = (const char *)zin;
        a[w].out = (char *)zout;
    }
    thread_pool_run(T, p->form == VFFT_ZCV_PHASES ? _zcv_phases_share : _zcv_lanes_share, a, sizeof a[0]);
}

#else // VFFT_ZCP_ON: the build has no kernels, and no plan of a batch exists

typedef struct
{
    int T;
    vfft_zcv_cut_t cut;
} vfft_zcv_plan_t;

static inline int vfft_zcv_cut_legal(int N, size_t K, const vfft_zcv_cut_t *c) { (void)N; (void)K; (void)c; return 0; }
static inline vfft_zcv_plan_t *vfft_zcv_plan_create(int N, size_t K, const vfft_zcv_cut_t *c) { (void)N; (void)K; (void)c; return NULL; }
static inline void vfft_zcv_plan_destroy(vfft_zcv_plan_t *p) { (void)p; }
static inline void vfft_zcv_plan_execute(vfft_zcv_plan_t *p, int bwd, const vfft_real *zin, vfft_real *zout) { (void)p; (void)bwd; (void)zin; (void)zout; }
#endif // VFFT_ZCP_ON

#endif // VFFT_ZCV_H
