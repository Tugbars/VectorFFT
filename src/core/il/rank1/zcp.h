/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/*!
 * @file zcp.h
 * @brief ZCP: the 1D interleaved complex transform of a power of two, from 256 points to a plane of
 *        8 MB, on one thread. It exists for AVX2, in double and in single precision, and for AVX-512 in
 *        double precision.
 *
 * The idea. ZCP keeps the plan of ZTURN-T (ztt.h): a chain of stages, every partial transform in
 * one contiguous run, a first stage that puts each input where the later stages need it, and a
 * last stage that writes natural order. What differs is how a stage meets its twiddles. The
 * digits are signed: a digit of radix R lies in -(R/2 - 1) .. R/2 and not in 0 .. R - 1. The legs
 * k and R - k of a butterfly then stand for the digits k and -k, and their twiddles are conjugates.
 * The two legs x and y are added and subtracted first,
 * @verbatim
 *     w x + conj(w) y   and   w x - conj(w) y,   w = c + i t = c (1 + i t/c),
 * @endverbatim
 * which takes one fused operation for each real number with the factor t/c, and the common factor
 * c goes into the fused operations of the next butterfly. So a stage of radix 8 multiplies by its
 * seven twiddles and takes its butterfly with 68 operations for four columns, 46 of them fused,
 * and a stage of radix 4 with 24. A pair of legs also shares its record: a stage of radix 8 reads
 * 9 vectors of twiddles for four columns and not 14.
 * @verbatim
 *   first stage    first  reads the caller's interleaved input, legs N / R0 apart, and writes the
 *                         work plane in lines of 64 bytes: the real parts of four values, then
 *                         their imaginary parts, in the sequence 0, 2, 1, 3. No twiddles
 *   middle stages  mid    each combines R adjacent runs of length L into one, in place
 *   last stage     last   the same combination; it writes interleaved values in natural order
 *   backward              the forward transform with real and imaginary parts exchanged in the
 *                         input and again in the output: the first and the last stage exchange
 *                         them as they load and store. One table of twiddles and one set of
 *                         middle stages serve both directions. Not normalized.
 * @endverbatim
 * The chain. Every radix is 4 or 8, and a chain has at least three stages.
 *
 * In single precision a line holds eight values, in the sequence 0, 1, 4, 5, 2, 3, 6, 7, and the kernels
 * take eight columns where this header says four. A run of the first stage has to fill a line, so there the
 * first radix is 8. With AVX-512 a line has 128 bytes, a vector of eight real parts and one of imaginary
 * parts, in the sequence 0, 4, 1, 5, 2, 6, 3, 7, and the first radix is 8 too.
 *
 * Line blocks. The legs of the first stage lie N / R0 elements apart. Where that is a multiple of
 * 4 KB, all legs of a column fall into one set of the L1 data cache; and the runs that the first
 * stage writes lie all over the plane. So from a plane of 32 KB on the first stages run on line
 * blocks: four neighbouring columns of the input, one cache line of every row, go through their first
 * stages in a small buffer, and the last of these stages writes each column to its place in the
 * plane. One pass over the input then does the work of two or three stages. The transforms of a batch
 * that is read from the memory use tiles instead (vfft_zcp_far_shape in zcp_plan.h).
 *
 * Tiles and groups. A middle stage whose runs are short enough runs piece by piece of the plane:
 * all the stages of a tile on one tile, which stays in the L1 cache, then the next tile; and after
 * them all the stages of a group on one group, which stays in the L2 cache. The later stages sweep
 * the whole plane. Pieces change the sequence of the butterflies and nothing else: every shape of
 * one chain gives the same bits.
 *
 * Out of place and in place. Out of place the plane is the destination. With one buffer the plan's
 * own plane takes its place, and the last stage writes the caller's buffer. A plan serves both.
 *
 * Where a length has a kernel for its whole transform (zcp_whole: 256, 1024 and 2048 points, in single
 * precision and with AVX-512 also 512), the plan runs that: the same stages in one function, with the loop
 * counts as constants.
 *
 * Nothing here chooses a shape: the planner measures one, or the estimate computes one.
 */
#ifndef VFFT_ZCP_H
#define VFFT_ZCP_H
#include "vfft_prec.h" // vfft_real: double, or float in the float library

#include "il/rank1/zcp_band.h" // VFFT_ZCP_ON: whether this build has the kernels

#define VFFT_ZCP_MAX_NF 8 //!< the most stages of a chain

//! How a transform is cut: the fields of its wisdom row. All sizes are in points.
typedef struct
{
    int nf;                     //!< the number of stages
    int chain[VFFT_ZCP_MAX_NF]; //!< their radices, the first stage first
    int line;                   //!< a column of a line block: the product of the first radices; 0 for none
    int tile;                   //!< without line blocks: a tile; 0 for none
    int group;                  //!< a group; 0 for none
} vfft_zcp_shape_t;

//! Tells whether two shapes are the same.
static inline int vfft_zcp_shape_same(const vfft_zcp_shape_t *a, const vfft_zcp_shape_t *b)
{
    int s;
    if (a->nf != b->nf || a->line != b->line || a->tile != b->tile || a->group != b->group) return 0;
    for (s = 0; s < a->nf; s++)
        if (a->chain[s] != b->chain[s]) return 0;
    return 1;
}

//! Writes a shape as text, for a message: 8.8.8.8 line 64.
static inline const char *vfft_zcp_shape_text(const vfft_zcp_shape_t *z, char *b, size_t cap)
{
    size_t at = 0;
    int s;
    if (cap) b[0] = 0;
    for (s = 0; s < z->nf && at < cap; s++) at += (size_t)snprintf(b + at, cap - at, "%s%d", s ? "." : "", z->chain[s]);
    if (z->line && at < cap) at += (size_t)snprintf(b + at, cap - at, " line %d", z->line);
    if (z->tile && at < cap) at += (size_t)snprintf(b + at, cap - at, " tile %d", z->tile);
    if (z->group && at < cap) (void)snprintf(b + at, cap - at, " group %d", z->group);
    return b;
}

#if VFFT_ZCP_ON
#include "tw_exact.h"              // cos and sin in long double
#include "common/support/zalloc.h" // aligned allocation
#include "cpu_cache.h"             // the size of the L1 data cache
#include <immintrin.h>             // _mm_sfence
#include <stdint.h>
#include VFFT_ZCP_REGISTRY_H // the kernels, and zcp_block_t

/*! @name The kernels
 *  Every distance is in bytes, and no pointer needs an alignment, the output of lastn apart: a vector.
 *  @{ */
typedef void (*vfft_zcp_first_fn)(const char *in, char *W, const size_t *tab, size_t S, size_t Q,
                                  size_t step, int na, int nb);
typedef void (*vfft_zcp_block_fn)(const char *in, char *B, const size_t *tab, size_t S, size_t step,
                                  int na, int rows, const zcp_block_t *b, const zcp_block_t *end,
                                  char *W, const char *tw);
typedef void (*vfft_zcp_mid_fn)(char *io, const char *tw, size_t S, int G);
typedef void (*vfft_zcp_out_fn)(const char *in, char *out, const char *tw, size_t S);
typedef void (*vfft_zcp_whole_fn)(const char *in, char *W, char *out, const size_t *tab, int na,
                                  int nb, const char *tw);

//! A kernel by its radix, 4 or 8, and by its radix and direction.
#define _ZCP_R(kind, R) ((R) == 8 ? VFFT_IL_SYM(radix8_##kind) : VFFT_IL_SYM(radix4_##kind))
#define _ZCP_RD(kind, R, bwd) ((bwd) ? _ZCP_R(kind##_bwd, R) : _ZCP_R(kind##_fwd, R))

//! The line-block kernels, by the radices of the stages that each runs.
static const struct
{
    int nf, chain[3];
    vfft_zcp_block_fn run[2]; //!< forward, backward
} _zcp_block_kernels[] = {
#if VFFT_ZCP_WIDE
    { 2, { 8, 4 },    { VFFT_IL_SYM(zcp_block_8x4_fwd), VFFT_IL_SYM(zcp_block_8x4_bwd) } },
    { 2, { 8, 8 },    { VFFT_IL_SYM(zcp_block_8x8_fwd), VFFT_IL_SYM(zcp_block_8x8_bwd) } },
    { 3, { 8, 4, 4 }, { VFFT_IL_SYM(zcp_block_8x4x4_fwd), VFFT_IL_SYM(zcp_block_8x4x4_bwd) } },
    { 3, { 8, 4, 8 }, { VFFT_IL_SYM(zcp_block_8x4x8_fwd), VFFT_IL_SYM(zcp_block_8x4x8_bwd) } },
#else
    { 2, { 4, 8 },    { VFFT_IL_SYM(zcp_block_4x8_fwd), VFFT_IL_SYM(zcp_block_4x8_bwd) } },
    { 2, { 8, 8 },    { VFFT_IL_SYM(zcp_block_8x8_fwd), VFFT_IL_SYM(zcp_block_8x8_bwd) } },
    { 3, { 4, 4, 8 }, { VFFT_IL_SYM(zcp_block_4x4x8_fwd), VFFT_IL_SYM(zcp_block_4x4x8_bwd) } },
    { 3, { 4, 8, 8 }, { VFFT_IL_SYM(zcp_block_4x8x8_fwd), VFFT_IL_SYM(zcp_block_4x8x8_bwd) } },
#endif
    { 3, { 8, 8, 4 }, { VFFT_IL_SYM(zcp_block_8x8x4_fwd), VFFT_IL_SYM(zcp_block_8x8x4_bwd) } },
    { 3, { 8, 8, 8 }, { VFFT_IL_SYM(zcp_block_8x8x8_fwd), VFFT_IL_SYM(zcp_block_8x8x8_bwd) } },
};

//! The kernels of a whole transform, by its shape.
static const struct
{
    vfft_zcp_shape_t shape;
    int any_plane; //!< 0: the plane must be the output itself
    vfft_zcp_whole_fn run[2];
} _zcp_whole_kernels[] = {
#if VFFT_ZCP_WIDE
#ifndef VFFT_FLOAT
    { { 3, { 8, 8, 4 }, 0, 0, 0 }, 1, { VFFT_IL_SYM(zcp_whole_256_fwd), VFFT_IL_SYM(zcp_whole_256_bwd) } },
#endif
    { { 3, { 8, 8, 8 }, 0, 0, 0 }, 1, { VFFT_IL_SYM(zcp_whole_512_fwd), VFFT_IL_SYM(zcp_whole_512_bwd) } },
    { { 4, { 8, 8, 4, 4 }, 0, 0, 0 }, 1, { VFFT_IL_SYM(zcp_whole_1024_fwd), VFFT_IL_SYM(zcp_whole_1024_bwd) } },
    { { 4, { 8, 8, 8, 4 }, 0, 0, 0 }, 1, { VFFT_IL_SYM(zcp_whole_2048_fwd), VFFT_IL_SYM(zcp_whole_2048_bwd) } },
#else
    { { 3, { 4, 8, 8 }, 0, 0, 0 }, 1, { VFFT_IL_SYM(zcp_whole_256_fwd), VFFT_IL_SYM(zcp_whole_256_bwd) } },
    { { 4, { 4, 8, 8, 4 }, 0, 0, 0 }, 1, { VFFT_IL_SYM(zcp_whole_1024_fwd), VFFT_IL_SYM(zcp_whole_1024_bwd) } },
    { { 4, { 8, 8, 8, 4 }, 0, 512, 0 }, 0, { VFFT_IL_SYM(zcp_whole_2048_fwd), VFFT_IL_SYM(zcp_whole_2048_bwd) } },
#endif
};

//! The first stage for the whole array, by its radix and that of the last stage.
static inline vfft_zcp_first_fn _zcp_first_kernel(int R0, int Rl, int bwd)
{
#if !VFFT_ZCP_WIDE
    if (R0 == 4 && Rl == 8) return bwd ? VFFT_IL_SYM(radix4_zcp_first8_bwd) : VFFT_IL_SYM(radix4_zcp_first8_fwd);
    if (R0 == 4) return bwd ? VFFT_IL_SYM(radix4_zcp_first4_bwd) : VFFT_IL_SYM(radix4_zcp_first4_fwd);
#endif
    (void)R0;
    if (Rl == 8) return bwd ? VFFT_IL_SYM(radix8_zcp_first8_bwd) : VFFT_IL_SYM(radix8_zcp_first8_fwd);
    return bwd ? VFFT_IL_SYM(radix8_zcp_first4_bwd) : VFFT_IL_SYM(radix8_zcp_first4_fwd);
}
//! @}

#define _ZCP_POINT (2 * sizeof(vfft_real)) //!< the bytes of one complex value
#define _ZCP_COLS VFFT_ZCP_LINE_POINTS     //!< the columns that a line of the plane holds: 4 or 8
#define _ZCP_LINE (_ZCP_COLS * _ZCP_POINT) //!< a line of the plane: 64 bytes, with AVX-512 128

/*! The column that lane i of a vector holds, within its group of four or eight. With this sequence the
 *  conversion from and to interleaved values stays inside the 16-byte lanes of a register. */
#ifdef VFFT_FLOAT
static const int _ZCP_LANE[_ZCP_COLS] = { 0, 1, 4, 5, 2, 3, 6, 7 };
#elif VFFT_ZCP_WIDE
static const int _ZCP_LANE[_ZCP_COLS] = { 0, 4, 1, 5, 2, 6, 3, 7 };
#else
static const int _ZCP_LANE[_ZCP_COLS] = { 0, 2, 1, 3 };
#endif

//! Some middle stages that run together, on one piece of the plane after the other.
typedef struct
{
    int n;
    size_t piece;
    struct
    {
        vfft_zcp_mid_fn run;
        size_t tw;   //!< where its records start in the table
        size_t S;    //!< the length of a run before the stage
        size_t span; //!< the length after it
    } stage[VFFT_ZCP_MAX_NF];
} _zcp_pass_t;

//! The plan. Sizes and distances are in bytes; an array of two holds forward and backward.
typedef struct
{
    int N;
    vfft_zcp_shape_t shape;
    /*! The first pass, over line blocks or as the first stage alone: the distance of its legs in
     *  the input (S), and of its rows (step); the places of the runs (tab), of which na belong to
     *  positive numbers and nb to negative ones; and the distance Q between the runs of the
     *  columns that one turn takes. */
    size_t S, step, Q;
    size_t *tab;
    int na, nb;
    vfft_zcp_first_fn first[2];
    vfft_zcp_block_fn block[2]; //!< NULL without line blocks
    zcp_block_t *blocks;
    int nblocks, rows;
    vfft_zcp_whole_fn whole[2]; //!< the kernel of the whole transform, or NULL
    int whole_any_plane;
    _zcp_pass_t pass[3];        //!< the middle stages after the first pass: tiles, groups, sweeps
    //! The last stage: its records, the length of its runs, its kernels.
    size_t last_tw, last_S;
    vfft_zcp_mid_fn last[2];      //!< in the plane, which is the output
    vfft_zcp_out_fn last_out[2];  //!< from the plane to the output
    vfft_zcp_out_fn last_past[2]; //!< the same, past the caches
    char *tw;                     //!< the records of all stages, one stage after another
    /*! The work plane, N points, and behind it the buffer of the line blocks. A run whose plane
     *  is the output has its buffer at the start of this memory. */
    char *plane;
    void *tw_mem, *plane_mem;     //!< the allocations that hold them
    int own_plane;                //!< 1: run in the plan's plane out of place too (vfft_zcp_set_role)
    int past;                     //!< 1: write the output past the caches
} vfft_zcp_t;

//! Destroys a plan; NULL does nothing.
static inline void vfft_zcp_destroy(vfft_zcp_t *p)
{
    if (!p) return;
    vfft_aligned_free(p->tab);
    vfft_aligned_free(p->blocks);
    vfft_aligned_free(p->tw_mem);
    vfft_aligned_free(p->plane_mem);
    vfft_aligned_free(p);
}

/*!
 * @name Signed digits
 * A number x has the digits d_a, d_(a+1), .. over the stages a, a + 1, .. of a chain, the last
 * stage the fastest: x = d_(b-1) + R_(b-1) (d_(b-2) + ..), each digit in -(R/2 - 1) .. R/2.
 * @{
 */

//! The largest number that the stages a .. b - 1 can write. The smallest is this minus their product plus 1.
static inline long _zcp_largest(const int *chain, int a, int b)
{
    long x = 0;
    int s;
    for (s = a; s < b; s++) x = chain[s] * x + chain[s] / 2;
    return x;
}

/*! Where the number x stands when its digits are read in the other sequence, stage a the
 *  fastest, with a negative digit d at the place R + d. */
static inline long _zcp_place(const int *chain, int a, int b, long x)
{
    long place = 0;
    int s, u;
    for (s = b - 1; s >= a; s--)
    {
        const int R = chain[s], low = R / 2 - 1;
        const long digit = ((x + low) % R + R) % R - low;
        long weight = 1;
        for (u = a; u < s; u++) weight *= chain[u];
        place += (digit + R) % R * weight;
        x = (x - digit) / R;
    }
    return place;
}
//! @}

/*!
 * @name Twiddles
 * @{
 */

/*! cos and sin of 2 pi k / n for k below n / 4, in long double, as products of two short tables:
 *  a create evaluates some 2 sqrt(n) angles, and not one for each record. */
typedef struct
{
    int bits;                   //!< how many low bits of k the table fine takes
    long double (*fine)[2];     //!< cos, sin of the low bits
    long double (*coarse)[2];   //!< of the high bits
} _zcp_circle_t;

static inline void _zcp_circle_free(_zcp_circle_t *c)
{
    vfft_aligned_free(c->fine);
    vfft_aligned_free(c->coarse);
}

//! Fills the tables; returns 0 when memory runs out.
static inline int _zcp_circle_init(_zcp_circle_t *c, long n)
{
    long i, nfine, ncoarse;
    c->bits = 0;
    while ((1L << (2 * c->bits)) < n / 4) c->bits++;
    nfine = 1L << c->bits;
    ncoarse = (n / 4 + nfine - 1) >> c->bits;
    c->fine = vfft_aligned_alloc((size_t)nfine * sizeof *c->fine);
    c->coarse = vfft_aligned_alloc((size_t)ncoarse * sizeof *c->coarse);
    if (!c->fine || !c->coarse) { _zcp_circle_free(c); return 0; }
    for (i = 0; i < nfine; i++) vfft_cs2pi_ld(i, n, &c->fine[i][0], &c->fine[i][1]);
    for (i = 0; i < ncoarse; i++) vfft_cs2pi_ld(i << c->bits, n, &c->coarse[i][0], &c->coarse[i][1]);
    return 1;
}

//! The product of two complex numbers.
static inline void _zcp_times(const long double *a, const long double *b, long double *ab)
{
    const long double re = a[0] * b[0] - a[1] * b[1], im = a[0] * b[1] + a[1] * b[0];
    ab[0] = re;
    ab[1] = im;
}

/*!
 * @brief Writes one lane of a twiddle record.
 *
 * With ck + i tk the forward twiddle of leg k, the record of radix 4 holds the vectors c1, t1/c1,
 * c2, t2, and that of radix 8 holds c1, t1/c1, c3/c1, t3/c3, sqrt(1/2) c1, c2, t2/c2, c4, t4. The
 * quotients are formed in long double, before the one rounding: a quotient of rounded values
 * would carry both roundings into every result.
 *
 * @param rec   the lane of the record's first vector
 * @param c     the circle of n points
 * @param k     the twiddle of leg 1 is exp(-2 pi i k / n)
 * @param R     the radix of the stage
 */
static inline void _zcp_record_lane(vfft_real *rec, const _zcp_circle_t *c, long k, int R)
{
    long double w1[2], w2[2], w3[2], w4[2];
    long double value[9];
    int i;
    const int n = R == 4 ? 4 : 9;
    _zcp_times(c->fine[k & ((1L << c->bits) - 1)], c->coarse[k >> c->bits], w1);
    _zcp_times(w1, w1, w2);
    if (R == 4)
    {
        value[0] = w1[0];
        value[1] = (0 - w1[1]) / w1[0];
        value[2] = w2[0];
        value[3] = 0 - w2[1];
    }
    else
    {
        _zcp_times(w1, w2, w3);
        _zcp_times(w2, w2, w4);
        value[0] = w1[0];
        value[1] = (0 - w1[1]) / w1[0];
        value[2] = w3[0] / w1[0];
        value[3] = (0 - w3[1]) / w3[0];
        value[4] = 0.70710678118654752440084436210484904L * w1[0]; //! sqrt(1/2)
        value[5] = w2[0];
        value[6] = (0 - w2[1]) / w2[0];
        value[7] = w4[0];
        value[8] = 0 - w4[1];
    }
    for (i = 0; i < n; i++) rec[i * _ZCP_COLS] = (vfft_real)value[i];
}

//! The bytes of the record of one line's columns in a stage of radix R.
static inline size_t _zcp_record_bytes(int R)
{
    return (size_t)(R == 4 ? 4 : 9) * _ZCP_COLS * sizeof(vfft_real);
}

/*! Writes the record of the columns of one line, from column k on, of a stage of radix R after runs
 *  of L points, and returns where the next record goes. */
static inline char *_zcp_record(char *tw, const _zcp_circle_t *c, long n, long k, long L, int R)
{
    int i;
    for (i = 0; i < _ZCP_COLS; i++)
        _zcp_record_lane((vfft_real *)tw + i, c, (k + _ZCP_LANE[i]) * (n / (L * R)), R);
    return tw + _zcp_record_bytes(R);
}
//! @}

//! The product of the first s radices.
static inline long _zcp_product(const int *chain, int s)
{
    long product = 1;
    while (s > 0) product *= chain[--s];
    return product;
}

//! log2 of a power of two.
static inline int _zcp_lg(long n)
{
    int lg = 0;
    while (n > 1) { n >>= 1; lg++; }
    return lg;
}

/*! 2^lg points in the fewest stages of radix 8 and 4: returns how many stages, and in *fours how
 *  many of them have radix 4. */
static inline int _zcp_fewest(int lg, int *fours)
{
    *fours = (3 - lg % 3) % 3;
    return (lg - 2 * *fours) / 3 + *fours;
}

/*! Appends the stages of a part of a chain: the fewest. Up to `last` of those of radix 4 stand at the
 *  end of the part, and the others at its start: behind one of radix 8 where the first stage of a chain
 *  must have that radix. */
static inline void _zcp_add_part(vfft_zcp_shape_t *z, long points, int last)
{
    int s, fours, nf = _zcp_fewest(_zcp_lg(points), &fours);
    const int eight = z->nf == 0 && _ZCP_COLS == 8 && nf > fours;
    if (last > fours) last = fours;
    for (s = 0; s < nf; s++)
        z->chain[z->nf++] = (s >= eight && s < eight + fours - last) || s >= nf - last ? 4 : 8;
}

//! The number of stages whose product is `points`; 0 when no leading stages have that product.
static inline int _zcp_stages_of(const vfft_zcp_shape_t *z, int points)
{
    int s;
    for (s = 1; s <= z->nf; s++)
        if (_zcp_product(z->chain, s) == points) return s;
    return 0;
}

//! The line-block kernel for the first stages of a shape; -1 when there is none.
static inline int _zcp_block_kernel(const vfft_zcp_shape_t *z)
{
    const int q = _zcp_stages_of(z, z->line);
    int i, s;
    for (i = 0; i < (int)(sizeof _zcp_block_kernels / sizeof _zcp_block_kernels[0]); i++)
    {
        for (s = 0; s < q && _zcp_block_kernels[i].nf == q && _zcp_block_kernels[i].chain[s] == z->chain[s];)
            s++;
        if (q && s == q) return i;
    }
    return -1;
}

/*!
 * @brief Tells whether a shape is legal for a length.
 *
 * At least three stages of radix 4 or 8 with the product N, the first one with runs of whole lines.
 * Line blocks: their first stages must have a kernel, and leave at least one stage after them. The size
 * of a tile is the product of the first radix and of at least one middle radix, and it needs a shape
 * without line blocks. A group holds at least two middle stages more than the tile or the line block.
 * Neither reaches the last stage.
 */
static inline int vfft_zcp_shape_legal(int N, const vfft_zcp_shape_t *z)
{
    int s, inner = 1;
    if (z->nf < 3 || z->nf > VFFT_ZCP_MAX_NF || z->chain[0] < _ZCP_COLS) return 0;
    for (s = 0; s < z->nf; s++)
        if (z->chain[s] != 4 && z->chain[s] != 8) return 0;
    if (_zcp_product(z->chain, z->nf) != (long)N) return 0;
    if (z->line)
    {
        inner = _zcp_stages_of(z, z->line);
        //! A row of the plane holds a line at least, for that is what a line block is wide.
        if (z->tile || inner >= z->nf || N / z->line < _ZCP_COLS || _zcp_block_kernel(z) < 0) return 0;
    }
    if (z->tile)
    {
        inner = _zcp_stages_of(z, z->tile);
        if (inner < 2 || inner >= z->nf) return 0;
    }
    if (z->group)
    {
        const int g = _zcp_stages_of(z, z->group);
        if (g < inner + 2 || g >= z->nf) return 0;
    }
    return 1;
}

/*! Allocates memory that starts `offset` bytes into a 4 KB page. The place of a table or a plane
 *  within its page decides which loads the processor holds back for an earlier store to an
 *  address with the same low twelve bits. *mem receives what vfft_aligned_free takes. */
static inline char *_zcp_alloc_at(size_t bytes, size_t offset, void **mem)
{
    char *raw = (char *)vfft_aligned_alloc(bytes + 4096 + offset);
    *mem = raw;
    return raw ? (char *)(((uintptr_t)raw + 4095) & ~(uintptr_t)4095) + offset : NULL;
}

//! Fills the places of the line blocks: the runs in the buffer, and the columns in the plane.
static inline void _zcp_fill_blocks(vfft_zcp_t *p, int q)
{
    const vfft_zcp_shape_t *z = &p->shape;
    const long m = p->N / z->line, column = z->line * (long)_ZCP_POINT;
    const long largest_run = _zcp_largest(z->chain, 1, q), largest = _zcp_largest(z->chain, q, z->nf);
    long i;
    int turned, r, u;
    //! A column of a negative number has its legs one row earlier: its runs start with run 1.
    for (turned = 0; turned < 2; turned++)
        for (r = 0; r < p->rows; r++)
        {
            const long x = r + turned <= largest_run ? r + turned : r + turned - p->rows;
            p->tab[turned * p->rows + r] = _ZCP_POINT * (size_t)(z->chain[0] * _zcp_place(z->chain, 1, q, x));
        }
    p->nblocks = 0;
    for (i = 0; i < m / _ZCP_COLS; i++)
        for (turned = 0; turned < 2; turned++)
        {
            zcp_block_t *b = &p->blocks[p->nblocks];
            b->line = (size_t)i * _ZCP_LINE;
            b->turned = turned;
            b->n = 0;
            for (u = 0; u < _ZCP_COLS; u++)
            {
                const long c = _ZCP_COLS * i + u;
                if ((c > largest) != turned) continue;
                b->from[b->n] = (size_t)(u * column);
                b->to[b->n++] = (size_t)(column * _zcp_place(z->chain, q, z->nf, turned ? c - m : c));
            }
            if (b->n) p->nblocks++;
        }
}

/*!
 * @brief Creates a plan for a shape; NULL when the shape is not legal or memory runs out.
 *
 * @param N           the length
 * @param z           the shape
 * @param first_only  1: only the first pass over line blocks will run, as in a threaded plan
 *                    (zcp_mt.h): the records of the later stages are left out
 */
static inline vfft_zcp_t *_zcp_create(int N, const vfft_zcp_shape_t *z, int first_only)
{
    vfft_zcp_t *p;
    _zcp_circle_t circle;
    size_t off[VFFT_ZCP_MAX_NF], bytes = 0;
    int nf, R0, Rl, with_records, s, i, bwd, q;
    if (!vfft_zcp_shape_legal(N, z)) return NULL;
    p = (vfft_zcp_t *)vfft_aligned_calloc(1, sizeof *p);
    if (!p) return NULL;
    nf = z->nf;
    R0 = z->chain[0];
    Rl = z->chain[nf - 1];
    p->N = N;
    p->shape = *z;
    p->S = _ZCP_POINT * (size_t)(N / R0);

    //! The records of the stages 1, 2, .., for every line of columns of a stage one.
    with_records = first_only ? _zcp_stages_of(z, z->line) : nf;
    for (s = 1; s < with_records; s++)
    {
        off[s] = bytes;
        bytes += _zcp_record_bytes(z->chain[s]) * (size_t)(_zcp_product(z->chain, s) / _ZCP_COLS);
    }
    p->tw = _zcp_alloc_at(bytes, 1024, &p->tw_mem);
    p->plane = _zcp_alloc_at((size_t)N * _ZCP_POINT + 2 * 4096 + (size_t)z->line * _ZCP_LINE, 0, &p->plane_mem);
    if (!p->tw || !p->plane || !_zcp_circle_init(&circle, N)) { vfft_zcp_destroy(p); return NULL; }
    for (s = 1; s < with_records; s++)
    {
        const long L = _zcp_product(z->chain, s);
        char *tw = p->tw + off[s];
        long k;
        for (k = 0; k < L; k += _ZCP_COLS) tw = _zcp_record(tw, &circle, N, k, L, z->chain[s]);
    }
    _zcp_circle_free(&circle);

    //! The first pass.
    if (z->line)
    {
        const long m = N / z->line;
        q = _zcp_stages_of(z, z->line);
        p->rows = z->line / R0;
        p->step = _ZCP_POINT * (size_t)m;
        p->na = (int)_zcp_largest(z->chain, 1, q) + 1;
        for (bwd = 0; bwd < 2; bwd++) p->block[bwd] = _zcp_block_kernels[_zcp_block_kernel(z)].run[bwd];
        p->tab = (size_t *)vfft_aligned_alloc(2 * (size_t)p->rows * sizeof(size_t));
        p->blocks = (zcp_block_t *)vfft_aligned_alloc(2 * (size_t)(m / _ZCP_COLS) * sizeof(zcp_block_t));
        if (!p->tab || !p->blocks) { vfft_zcp_destroy(p); return NULL; }
        _zcp_fill_blocks(p, q);
    }
    else
    {
        const long turns = N / R0 / Rl; //! a turn takes the Rl columns around a multiple of Rl
        q = 1;
        p->Q = _ZCP_POINT * (size_t)_zcp_product(z->chain, nf - 1);
        p->step = _ZCP_POINT * (size_t)Rl;
        p->na = (int)_zcp_largest(z->chain, 1, nf - 1);
        p->nb = (int)turns - 1 - p->na;
        for (bwd = 0; bwd < 2; bwd++) p->first[bwd] = _zcp_first_kernel(R0, Rl, bwd);
        p->tab = (size_t *)vfft_aligned_alloc((size_t)turns * sizeof(size_t));
        if (!p->tab) { vfft_zcp_destroy(p); return NULL; }
        for (i = 0; i < turns; i++)
            p->tab[i] = _ZCP_POINT * (size_t)(R0 * _zcp_place(z->chain, 1, nf, Rl * (i <= p->na ? i : i - turns)));
        for (i = 0; i < (int)(sizeof _zcp_whole_kernels / sizeof _zcp_whole_kernels[0]); i++)
            if (vfft_zcp_shape_same(&_zcp_whole_kernels[i].shape, z))
            {
                p->whole[0] = _zcp_whole_kernels[i].run[0];
                p->whole[1] = _zcp_whole_kernels[i].run[1];
                p->whole_any_plane = _zcp_whole_kernels[i].any_plane;
            }
    }

    if (first_only) return p;

    //! The middle stages after it, each with the smallest piece that holds its runs.
    p->pass[0].piece = _ZCP_POINT * (size_t)z->tile;
    p->pass[1].piece = _ZCP_POINT * (size_t)z->group;
    p->pass[2].piece = _ZCP_POINT * (size_t)N;
    for (s = q; s < nf - 1; s++)
    {
        const long L = _zcp_product(z->chain, s), span = L * z->chain[s];
        _zcp_pass_t *pass = &p->pass[span <= z->tile ? 0 : span <= z->group ? 1 : 2];
        //! Where a run is one line, radix 4 has a kernel for that: the other one takes two lines at a time.
        pass->stage[pass->n].run = z->chain[s] == 4 && L == _ZCP_COLS ? VFFT_IL_SYM(radix4_zcp_mid1)
                                                                      : _ZCP_R(zcp_mid, z->chain[s]);
        pass->stage[pass->n].tw = off[s];
        pass->stage[pass->n].S = _ZCP_POINT * (size_t)L;
        pass->stage[pass->n++].span = _ZCP_POINT * (size_t)span;
    }

    p->last_tw = off[nf - 1];
    p->last_S = _ZCP_POINT * (size_t)_zcp_product(z->chain, nf - 1);
    for (bwd = 0; bwd < 2; bwd++)
    {
        /* Where the plane and the output do not fit the L1 cache together, the last stage asks
         * for the lines that it will write: they have left that cache. */
        const int ahead = 2 * (long)N * (long)_ZCP_POINT > vfft_cpu_l1d_bytes();
        p->last[bwd] = _ZCP_RD(zcp_last, Rl, bwd);
        p->last_out[bwd] = ahead ? _ZCP_RD(zcp_lastp, Rl, bwd) : _ZCP_RD(zcp_lasto, Rl, bwd);
        p->last_past[bwd] = _ZCP_RD(zcp_lastn, Rl, bwd);
    }
    return p;
}

//! Creates a plan for a shape; NULL when the shape is not legal or memory runs out.
static inline vfft_zcp_t *vfft_zcp_create(int N, const vfft_zcp_shape_t *z)
{
    return _zcp_create(N, z, 0);
}

/*!
 * @brief Sets a plan up as one transform of a batch.
 *
 * @param p          the plan
 * @param own_plane  1: the stages run in the plan's plane, also with two buffers. The plane then
 *                   stays in the cache from one transform to the next, and the destination is
 *                   written once
 * @param past       1: the last stage writes the output past the caches, where the buffers do not
 *                   overlap and the output starts on a multiple of a vector. It needs the plan's plane
 */
static inline void vfft_zcp_set_role(vfft_zcp_t *p, int own_plane, int past)
{
    p->own_plane = own_plane || past;
    p->past = past;
}

/*! The start of the work plane for a call: 2 KB away from the output, modulo 4 KB. With both at
 *  the same place within a page, the loads of the last stage from the plane would wait for its
 *  stores to the output. The plane's memory has 4 KB of slack for this. */
static inline char *_zcp_plane_for(const char *plane, const void *zout)
{
    return (char *)plane + (((uintptr_t)zout + 2048 - (uintptr_t)plane) & (4096 - _ZCP_LINE));
}

//! Runs the stages of a pass on every piece of the plane.
static inline void _zcp_run_pass(const _zcp_pass_t *pass, char *W, size_t bytes, const char *tw)
{
    char *piece;
    int i;
    if (!pass->n) return;
    for (piece = W; piece < W + bytes; piece += pass->piece)
        for (i = 0; i < pass->n; i++)
            pass->stage[i].run(piece, tw + pass->stage[i].tw, pass->stage[i].S, (int)(pass->piece / pass->stage[i].span));
}

/*!
 * @brief Runs a plan. The two buffers may be one.
 *
 * @param p    the plan
 * @param bwd  0 forward, 1 backward; not normalized
 */
static inline void vfft_zcp_execute(const vfft_zcp_t *p, int bwd, const vfft_real *zin, vfft_real *zout)
{
    const size_t bytes = (size_t)p->N * _ZCP_POINT;
    const char *in = (const char *)zin;
    char *out = (char *)zout, *plane = _zcp_plane_for(p->plane, zout);
    char *W = zin == zout || p->own_plane ? plane : out;
    if (p->whole[bwd] && (W == out || p->whole_any_plane) && !p->past)
    {
        p->whole[bwd](in, W, out, p->tab, p->na, p->nb, p->tw);
        return;
    }
    if (p->block[bwd])
        p->block[bwd](in, W == out ? plane : plane + bytes + 4096, p->tab, p->S, p->step, p->na, p->rows,
                      p->blocks, p->blocks + p->nblocks, W, p->tw);
    else
        p->first[bwd](in, W, p->tab, p->S, p->Q, p->step, p->na, p->nb);
    _zcp_run_pass(&p->pass[0], W, bytes, p->tw);
    _zcp_run_pass(&p->pass[1], W, bytes, p->tw);
    _zcp_run_pass(&p->pass[2], W, bytes, p->tw);
    if (W == out)
        p->last[bwd](W, p->tw + p->last_tw, p->last_S, (int)(p->last_S / _ZCP_LINE));
    else if (p->past && zin != zout && !((uintptr_t)out & (_ZCP_LINE / 2 - 1)))
    {
        p->last_past[bwd](W, out, p->tw + p->last_tw, p->last_S);
        _mm_sfence();
    }
    else
        p->last_out[bwd](W, out, p->tw + p->last_tw, p->last_S);
}
#endif // VFFT_ZCP_ON

#endif // VFFT_ZCP_H
