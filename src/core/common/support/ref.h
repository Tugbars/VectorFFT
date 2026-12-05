/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/*!
 * @file ref.h
 * @brief The interface of a reference library in the benchmarks.
 *
 * Declarations only: the table of functions of a reference (ref_vtable_t), and the helpers
 * that do not depend on which reference it is. The code that fills the table for a library
 * lives with the benchmarks, because it binds an external library, and src/core must not.
 *
 * A reference for FFTW must load it at run time (LoadLibraryA and GetProcAddress): MKL
 * exports wrappers under the fftw_ names, so a link that sees mkl_rt first would time those
 * wrappers under the name of FFTW.
 */
#ifndef VFFT_COMMON_REF_H
#define VFFT_COMMON_REF_H

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>


#if defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
#  define REF_STATIC_ASSERT(c, m) _Static_assert((c), m)
#else
#  define REF_STATIC_ASSERT(c, m) \
     typedef char ref_sa_##__LINE__[(c) ? 1 : -1]
#endif

#define REF_DIE(...) do { \
    fprintf(stderr, "[ref] FATAL %s:%d — ", __FILE__, __LINE__); \
    fprintf(stderr, __VA_ARGS__); fputc('\n', stderr); abort(); } while (0)

/*! Stops when a candidate is timed without a plan. Every plan must exist before the timed
 *  region: FFTW_MEASURE overwrites its arrays while it plans, so a plan made after the input
 *  is filled destroys the input, and every number after that is worthless. It stands at the
 *  top of a timed body. */
#define REF_ASSERT_BOUND(arm) do { \
    if (!(arm)->plan) REF_DIE("arm '%s' timed with no plan — planning must " \
        "precede the timed region (FFTW_MEASURE overwrites its arrays)", (arm)->name); \
  } while (0)

//! Stops when no barrier (the pause, or the cache-emptying pass) ran since the last sample.
#define REF_ASSERT_PREBARRIER(st) do { \
    if (!(st)->barrier_done) REF_DIE("timed sample with no preceding barrier"); \
  } while (0)

/*! The direction of a plan. It belongs to the plan, and is never an argument of an execute:
 *  the distances of a DFTI descriptor are tied to its arguments, not to a direction, so one
 *  descriptor used for both directions without exchanging them reads out of bounds. One
 *  plan object for each direction, always. */
typedef enum { REF_FWD = +1, REF_BWD = -1 } ref_dir_t;

/*!
 * @brief The role of a candidate in a benchmark row.
 *
 * Which role of the reference gives the published ratio depends on the mode:
 * @verbatim
 *   modes that mirror our layout (the default, --oop, --pad, --kzb, --k1*, --2d)
 *       the ratio is against MIRROR; HOME is the diagnostic, and it is mandatory
 *   modes of the reference's own layout (--r2c, --c2r, --padr2c, --2dr2c, --2dc2r, --zr2c)
 *       the reference runs in its own layout behind an adapter that is not timed, and
 *       gives the ratio; MIRROR is the diagnostic
 * @endverbatim
 * Never put a ratio against MIRROR beside a ratio against HOME in one row.
 * @verbatim
 *   MIRROR    the reference forced into our layout
 *   HOME      the reference in its best layout, with an adapter that is not timed
 *   LOOP      our engine for one transform, looped over the memory of the reference
 *   OURS      the candidate of this library
 *   CONTROL   a memcpy or nothing: the noise floor, mandatory in every row
 * @endverbatim
 */
typedef enum {
    REF_ROLE_MIRROR = 0,
    REF_ROLE_HOME,
    REF_ROLE_LOOP,
    REF_ROLE_OURS,
    REF_ROLE_CONTROL
} ref_role_t;

//! Returns the short name of a role.
static inline const char *ref_role_name(ref_role_t r)
{
    switch (r) {
    case REF_ROLE_MIRROR:  return "mir";
    case REF_ROLE_HOME:    return "home";
    case REF_ROLE_LOOP:    return "loop";
    case REF_ROLE_OURS:    return "ours";
    case REF_ROLE_CONTROL: return "ctrl";
    }
    return "?";
}

//! Which role gives the published ratio in a mode. Set once for each row.
typedef enum { REF_REGIME_MIRROR = 0, REF_REGIME_HOME } ref_regime_t;

/*!
 * @brief How hard the reference plans.
 *
 * MEASURE is the only one whose result is published. ESTIMATE cannot be expressed here, on
 * purpose: it plans a transform of another structure, with other kernels at the same
 * length, and one of its plans gave wrong results in our tests. PATIENT and EXHAUSTIVE are
 * for diagnosis only: their plans differ widely in speed from one run to the next, and they
 * always run with a time limit.
 */
typedef enum {
    REF_PLAN_MEASURE = 0, //!< the only one that is published
    REF_PLAN_PATIENT,     //!< diagnosis only
    REF_PLAN_EXHAUSTIVE   //!< diagnosis only
} ref_rigour_t;

//! The options of a reference plan.
typedef struct {
    ref_rigour_t rigour;
    unsigned preserve_input : 1; //!< c2r: the plan keeps its input; this is the published form
    unsigned unaligned      : 1; //!< diagnosis; the test memory is aligned anyway
    unsigned wisdom_only    : 1; //!< a phase of the two-phase run that makes or reads wisdom
    unsigned diagnostic     : 1; //!< the row is a diagnostic, never published
} ref_flags_t;

/*! The transform of a shape. Real-to-real transforms cannot be expressed, on purpose: the
 *  trigonometric transforms were never measured against a reference, and such a candidate
 *  would put a comparison that nobody checked into a published column. */
typedef enum {
    REF_C2C = 0, //!< complex to complex
    REF_R2C,     //!< real to N/2 + 1 interleaved complex values
    REF_C2R      //!< N/2 + 1 interleaved complex values to real
} ref_kind_t;

//! The layout of the data.
typedef enum {
    REF_LAYOUT_SPLIT_LM = 0, //!< split, the transforms side by side: re[e*K + lane]
    REF_LAYOUT_SPLIT_TC,     //!< split, one transform after another
    REF_LAYOUT_IL_TC         //!< interleaved, one transform after another
} ref_layout_t;

//! The shape of a transform, for a reference plan.
typedef struct {
    ref_kind_t   kind;
    ref_layout_t layout;
    int          rank;   //!< 1 or 2
    size_t       n0, n1; //!< n1 is 0 for rank 1
    size_t       K;      //!< the number of transforms
    ptrdiff_t    istride, idist;
    ptrdiff_t    ostride, odist;
    unsigned     inplace : 1;
} ref_shape_t;

/*! Checks at compile time the strides of a shape that is built from constants. A wrong set
 *  of strides is a write out of bounds when the plan is made, not a wrong answer later: the
 *  check of the results comes far too late for it. A shape that is built at run time is
 *  checked by ref_shape_check. */
#define REF_ASSERT_STRIDES(sh) \
    REF_STATIC_ASSERT((sh).istride > 0 && (sh).ostride > 0, \
                      "stride triple must be positive — a wrong triple is an " \
                      "OOB WRITE at plan time")

//! Checks a shape built at run time. Returns 1 when it can be used.
static inline int ref_shape_check(const ref_shape_t *s)
{
    if (!s || s->rank < 1 || s->rank > 2)          return 0;
    if (s->n0 == 0 || (s->rank == 2 && s->n1 == 0)) return 0;
    if (s->K == 0)                                  return 0;
    if (s->istride <= 0 || s->ostride <= 0)         return 0;
    if (s->K > 1 && (s->idist == 0 || s->odist == 0)) return 0;
    return 1;
}

/*! Returns the distance between the two planes of split data: the size rounded up to whole
 *  4 KB pages, and 64 bytes more. FFTW takes the differences between the plane pointers into
 *  the key of its wisdom. Planes that are allocated separately miss the wisdom from one
 *  launch to the next, the plan then changes between launches, and their numbers cannot be
 *  compared. One block that holds both planes, at a distance derived from the size, makes
 *  the difference a function of the size alone. */
static inline size_t ref_plane_stride(size_t bytes)
{
    return ((bytes + 4095u) & ~(size_t)4095u) + 64u; //! whole 4 KB pages, and 64 bytes more
}

//! The two planes of split data, in one block.
typedef struct { double *re, *im; void *blk; size_t stride; } ref_planes_t;

//! What a plan can do.
typedef struct {
    unsigned destroys_input : 1; //!< the plan uses up its input (the default of FFTW for c2r)
    unsigned preserve_avail : 1; //!< a plan that keeps its input exists for this shape
    unsigned inplace_avail  : 1;
    unsigned split_avail    : 1;
    unsigned threads_avail  : 1; //!< threads exist for this plan
    unsigned natural_order  : 1; //!< the output is in natural order
} ref_caps_t;

struct ref_plan;
typedef struct ref_plan ref_plan_t;

//! The functions of one reference library.
typedef struct {
    const char *name;                               //!< "mkl" or "fftw"
    const char *(*version)(void);                   //!< the version text: it shows what is bound
    int         (*available)(void);                 //!< 0: the mode prints n/a

    ref_plan_t *(*plan)(ref_dir_t dir, const ref_shape_t *shape,
                        const ref_planes_t *planes, ref_flags_t flags);

    void        (*execute)(ref_plan_t *plan, void *in, void *out);

    void        (*destroy)(ref_plan_t *plan);

    /* Free text for the CSV: the plan as FFTW prints it, or a summary of the descriptor of
     * MKL. The text of FFTW comes from the C heap, so it is released with free(), and never
     * with fftw_free(). */
    char       *(*describe)(const ref_plan_t *plan);

    ref_caps_t  (*caps)(const ref_plan_t *plan);
    uint64_t    (*plan_id)(const ref_plan_t *plan); //!< equal across launches: the wisdom was used
    double      (*plan_ms)(const ref_plan_t *plan);
} ref_vtable_t;

//! One candidate of a benchmark row.
typedef struct {
    const char        *name;
    ref_role_t         role;
    const ref_vtable_t *vt;                //!< NULL for this library and for the control
    ref_plan_t        *plan;               //!< NULL for this library and for the control
    void             (*run)(void *ctx);    //!< the timed body
    void             (*refill)(void *ctx); //!< restores an input that the plan used up; not timed
    void              *ctx;
    double             ns_min, ns_med;     //!< both statistics of REF_STAT_MIN5
} ref_arm_t;

/*! Five samples give both statistics from the same data: the median is published, and the
 *  least sample is kept beside it. */
#define REF_STAT_MIN5 5

/*!
 * @brief The sequence of the candidates in a round.
 *
 * The sequence changes from round to round, so that no candidate always follows the same
 * one. Up to 4 candidates: every permutation in turn. From 5: a random permutation from a
 * seed, which is printed. A rotation is not enough: it keeps every pair of neighbours, and
 * the effect of the candidate that ran just before is exactly what has to average out.
 */
typedef struct { unsigned n_arms; unsigned round; uint64_t seed; } ref_sched_t;

//! Returns n!.
static inline unsigned ref_factorial(unsigned n)
{ unsigned f = 1u; while (n > 1u) f *= n--; return f; }

//! Fills perm[0..n-1] with the permutation of this round.
static inline void ref_sched_perm(const ref_sched_t *sc, unsigned *perm)
{
    unsigned n = sc->n_arms, i;
    for (i = 0; i < n; i++) perm[i] = i;
    if (n <= 4u) {
        unsigned rank = sc->round % ref_factorial(n); //! the permutation number, decoded
        for (i = 0; i < n; i++) {
            unsigned f = ref_factorial(n - 1u - i), j = rank / f, k;
            rank %= f;
            { unsigned t = perm[i + j]; for (k = i + j; k > i; k--) perm[k] = perm[k-1]; perm[i] = t; }
        }
    } else {
        uint64_t x = sc->seed ^ (0x9E3779B97F4A7C15ull * (sc->round + 1u));
        for (i = n; i > 1u; i--) {                   //! a random shuffle
            x ^= x << 13; x ^= x >> 7; x ^= x << 17; //! the random numbers
            { unsigned j = (unsigned)(x % i), t = perm[i-1u]; perm[i-1u] = perm[j]; perm[j] = t; }
        }
    }
}

/*! Refuses to time a candidate that uses up its input and has no refill: from the second
 *  round on, such a loop would transform its own output. Returns 0 when the caller allowed
 *  it, and must then mark the row as unsound. */
static inline int ref_race_check(const ref_arm_t *arms, unsigned n, int allow_unsound)
{
    unsigned i;
    for (i = 0; i < n; i++) {
        const ref_arm_t *a = &arms[i];
        if (!a->vt || !a->plan) continue;
        if (a->vt->caps(a->plan).destroys_input && !a->refill) {
            if (!allow_unsound)
                REF_DIE("arm '%s' destroys its input and has no refill — a "
                        "destructive timing loop transforms garbage from round 2. "
                        "Provide refill(), or pass --unsound-destroy to stamp the "
                        "row UNSOUND.", a->name);
            return 0; //! the caller marks the row as unsound
        }
    }
    return 1;
}

/*! Returns the ratio of the reference's time to ours. It stops when a HOME candidate is
 *  asked for the published ratio in a mode that mirrors our layout, where HOME is only the
 *  diagnostic. */
static inline double ref_ratio(ref_regime_t regime, const ref_arm_t *ours,
                        const ref_arm_t *ref)
{
    if (regime == REF_REGIME_MIRROR && ref->role == REF_ROLE_HOME)
        REF_DIE("HOME arm '%s' used as the verdict in a MIRROR-regime mode — "
                "publish it as the diagnostic and race the mirror", ref->name);
    if (ours->ns_med <= 0.0) REF_DIE("ours ns_med not populated");
    return ref->ns_med / ours->ns_med;
}

/*! Gives the name of a CSV file for one reference. The name of the reference goes into the
 *  file name, so a run against one reference never overwrites the table of another. */
static inline const char *csv_for(const char *base, const char *refname,
                           char *buf, size_t cap)
{
    const char *dot = strrchr(base, '.');
    size_t stem = dot ? (size_t)(dot - base) : strlen(base);
    snprintf(buf, cap, "%.*s__%s%s", (int)stem, base, refname, dot ? dot : "");
    return buf;
}

#endif // VFFT_COMMON_REF_H
