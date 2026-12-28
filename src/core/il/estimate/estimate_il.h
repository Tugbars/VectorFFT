/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/*!
 * @file estimate_il.h
 * @brief The estimate: the plan of a 1D interleaved complex transform chosen by formulas, with
 *        nothing measured (VFFT_FLAG_ESTIMATE, include/vfft.h).
 *
 * The estimate is a planning method that the caller selects; no other create falls back to
 * it. From N, the request and the cache sizes of this machine, est_plan_1d computes what a
 * race would have recorded on the row of the request: the engine, and every parameter of it.
 * The code calls that the recipe. est_put_rows writes the recipe as rows, through the
 * writers of the store, into a store that the create holds in memory only
 * (il/estimate/c2c_estimate_il.h). The create then builds the plan from those rows, as it
 * builds any plan from a stored row. No store of the library is read or written.
 *
 * What this file plans: one 1D interleaved complex transform, in either order, in either
 * placement, at any thread count. A contiguous batch of them runs the plan of that one
 * transform: on one thread once for each transform, and on T threads in the way that
 * est_batch_whole chooses (est__batch_one in il/estimate/c2c_estimate_il.h). The other
 * requests of the estimate are planned in the other files of il/estimate/.
 *
 * The formulas are pure. est_plan_1d reads the machine and the request, and nothing else: no
 * clock, no store, no allocation. The facts that the formulas need are those of the
 * library: the lists of the radices of the kernels (VFFT_IL_*_RADICES); the ranges and the
 * limits of il/rank1/ztt.h, il/rank1/k1_fourstep_band.h and il/planning/policy_il.h; the
 * rule of the tile widths of il/rank1/ztt.h; and the default three-stage chain of
 * il/rank1/il2p.h. Where a rule or a table stands inside the body of a function of an
 * engine or of the planner, it is repeated here, and its source is named. Before the plan
 * is built, the estimate create runs the constructors of the engines on the recipe: a
 * recipe that a change of the kernel lists has broken is refused there, and never raced.
 *
 * A request for T > 1 threads, where one transform runs on the T threads, takes its engine
 * among those that use the threads, as the create's choice at T does (_k1_il_t_race in
 * il/rank1/k1_commit.h): an engine that has no threaded form is passed over where the
 * transform runs threaded, and a length that the four-step with a prime side serves at T
 * only takes that four-step (est_c2c). A batch that hands whole transforms to the threads
 * (est_batch_whole) runs each transform in the serial form of a copy of the plan, and takes
 * its engine by the tests of one thread; the one exception is a length that the four-step
 * serves at T only and that has no flat chain with a Rader stage, which takes the four-step
 * at T. The four-step has no copies (est_c2c_copies), so that batch runs all the threads on
 * each transform. The rules of the threaded forms follow the rows that races record at 8
 * threads, and they are used at every T > 1.
 *
 * vfft.c reaches this file after the interleaved engines, the planner of one transform, the
 * four-step, and the writers of the rows of the store (vw2_oop_bank_k1_il,
 * vw2_prime_method_bank, _k1fs_child_keys). il/estimate/c2c_estimate_il.h includes it.
 */
#ifndef VFFT_IL_ESTIMATE_IL_H
#define VFFT_IL_ESTIMATE_IL_H

#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <string.h>

//! The machine, the request and the recipe.

//! The machine that the formulas plan for; read once for each create (_vfft_create_estimate).
typedef struct est_machine_s
{
    /*! VFFT_IL_VW (il/isa/il_isa.h). The formulas follow the rules of this build, so
     *  est_plan_1d refuses any other count. */
    int lanes;
    long l1d;  //!< bytes, vfft_cpu_l1d_bytes(): the L1 data cache of a P-core
    long l2;   //!< bytes, vfft_cpu_l2_bytes(): the band width of the four-step
    /*! Bytes, vfft_cpu_l3_bytes(); shared; 0 when it is not reported. It sets the super-band
     *  of the threaded four-step, and the rule of the strips
     *  at rank 3 (il/estimate/estimate_nd_il.h). */
    long l3;
    int cores; //!< vfft_topology()->ncores; reported only: no rule reads it
    /*! vfft_cpu_l1d_ways(); 0 when it is not reported. It is for the rule of the sets of the
     *  L1 cache of a column chain, and for the first radix of that chain (est__l1_ways
     *  and est_col_lead in il/estimate/estimate_nd_il.h). */
    int l1d_ways;
    /*! vfft_cpu_l2_ways(); 0 when it is not reported. It is for the sets of the L2 cache in the
     *  natural pass of a lane-major batch (est__l2_ways and est__lm_crowd in
     *  il/estimate/estimate_nd_il.h). */
    int l2_ways;
    int short_runs; //!< vfft_cpu_short_runs(): for the line of a power of two on several threads
} est_machine_t;

/*! The request, which is the key of the row. The values are those of
 *  the public enums (include/vfft.h). */
typedef struct est_request_s
{
    int N;         //!< vfft_config_t.n[0]
    int transform; //!< VFFT_C2C; est_plan_1d refuses any other
    int order;     //!< natural or scrambled: ord=nat or ord=scr on the row
    int placement; //!< out of place or in place: place=oop or place=ip
    int nthreads;  //!< T; 0 or 1 is one thread; nthreads=T on a row of T > 1
    //! The K transforms of a contiguous batch; 0 or 1 is one. q=K on the row of the batch itself.
    size_t howmany;
} est_request_t;

/*! The recipe: what the row of a 1D complex plan holds. Each field has the name that the
 *  record of the store gives it (vfft_oop_il_entry_t in il/wisdom/wisdom2_oop_il.h); the
 *  token of the row is in [brackets]. Zero means absent. */
typedef struct est_recipe_s
{
    /*! [il_route] The engine, VFFT_K1_IL_* (common/abi/route_ids.h): MONO, 2P_PURE, CHAIN3,
     *  FLAT, ZTT, ZCP, FS or PRIME. */
    int k1_il_route;
    /*! [il_pair] The pair: R1 is the second pass, and R2 the first. The three-stage chain:
     *  R1 = A B and R2 is its first pass, as the planner records it
     *  (il/planning/dp_planner_il.h). The four-step: its split N1 x N2 on one thread. */
    int il_R1, il_R2;
    int il_c3[3];               //!< [il_chain] the three-stage chain: {R2, A, B}
    int il_fl[VFFT_ILFD_MAX_K]; //!< [il_flat] the flat chain, first stage first
    int il_fl_n;
    /*! [il_forms] The kernel forms of the stages 1 .. K - 1: t, m, n or o, joined by '.'.
     *  Empty: the defaults of the create. */
    char il_flf[24];
    //! [il_tw] Flat chain: the block span of a stage. ZTURN-T: the tile width. 0: no tiles.
    int il_tw;
    /*! [il_rd] The flat chain on one thread: the inner chain of the Rader stage, at p - 1
     *  (est_rader_window). With il_rd_n = 0 the engine chooses the chain and the width. */
    int il_rd[VFFT_ILRD_MAX_NST];
    int il_rd_n;
    int il_rdw;                 //!< [il_rdw] the window of that stage, in columns
    /*! [il_ztt] The chain of ZTURN-T. For the threaded four-step: the chain of
     *  its super-band form [il_mtsb]. */
    int il_zt[VFFT_ZTT_MAX_NF];
    int il_zt_n;
    //! [il_zcp il_line il_tw il_group] ZCP: the shape of the transform (il/rank1/zcp_plan.h).
    vfft_zcp_shape_t il_zc;
    /*! [il_kv] The kernel forms of the forward plan; always written (il_kv_raced = 1). The
     *  pair: second pass | first pass << 4. The three-stage chain: A | B << 4 | first pass
     *  << 8. Else 0. */
    int il_kv;
    /*! [il_kv] of the row dir=bwd: the backward forms of a pair (second pass | first pass << 4)
     *  or of a three-stage chain (first pass << 8). */
    int il_bkv;
    /*! [il_mt] T > 1. The flat chain, ZTURN-T and the prime engine: the threaded form, 0
     *  serial, 1 blocks, 2 tiles (il/rank1/k1_commit.h). ZCP: 1 where the transform uses the
     *  threads, 0 where it stays on one. The four-step: the N1 of its split at T. */
    int il_mt;
    /*! [il_mt_tw] T > 1, the width of the form by tiles: that of the flat chain; for ZTURN-T,
     *  its tile width on one thread, or the span that a chain without tiles takes at T. */
    int il_mt_tw;
    /*! The 2D child of the four-step, as the tokens of its 2D row (fs_), with its row plan at
     *  N2 as fs_row_ and the backward companion of that plan as fs_row_bwd_. It is the child
     *  of a four-step plan, or of the four-step inner plan of the prime engine. */
    char fs[4096];
    /*! T > 1, the four-step inner plan of the prime engine: its child at T, as the fs_ tokens
     *  of the row of T. _ilprime_create_banked (il/rank1/k1_commit.h) builds the inner plan
     *  at T from the row of T, with the rows of its child under the keys of T. fs stays the
     *  child of one thread, for the row of the method. */
    char fs_t[4096];
    /*! The row of the method of the prime engine (vw2_prime_method_bank in
     *  il/wisdom/wisdom2_oop_il.h). The row of the engine
     *  itself says il_route=prime il_kv=0. */
    struct
    {
        int method;             //!< [eng=rader|bluestein] 1 Rader, 2 Bluestein
        char in_kind[8];        //!< [in] 2p, 3p, ztt, fs or fd
        //! [in_sh] R1.R2, R2.A.B, a chain of ZTURN-T, N1.N2, or the flat chain with its Rader stage
        char in_shape[64];
        int in_tw;              //!< [in_tw] the tile width of an inner ZTURN-T; 0: no tiles
    } prime;
    /*! [tcmt] The row of the batch itself (eng=tcb, q=K, nthreads=T): a batch on T threads
     *  whose plan can be copied (every engine but the four-step). 1: whole transforms for
     *  each thread. 0: all the threads on each transform (est_batch_whole). */
    int tcmt;
} est_recipe_t;

//! Facts of the code.

#define EST__R(R) R,
//! The lengths of the one-kernel transform, the engine MONO (il/isa/il_solo_registry.h).
static const int est_n1_list[] = { VFFT_IL_N1_PAIR_RADICES(EST__R) };
/*! The radices of the pair: the list of the kernels of its first pass, from which the planner
 *  lists the pairs and the three-stage chains (il/planning/dp_planner_il.h). The second
 *  pass, and the later stages of a three-stage chain, have the
 *  same list (VFFT_IL_T2_PAIR_RADICES, VFFT_IL_T2TG_BWD_RADICES). */
static const int est_pair_list[] = { VFFT_IL_N1T_PAIR_RADICES(EST__R) };
/*! The kernels of form 5, the Cooley-Tukey form of an odd composite radix, by pass
 *  and by direction (il/rank1/il2p.h). */
static const int est_ct_mid_fwd[] = { VFFT_IL_T2_CT_FWD_RADICES(EST__R) };
static const int est_ct_leaf_fwd[] = { VFFT_IL_N1T_CT_FWD_RADICES(EST__R) };
static const int est_ct_mid_bwd[] = { VFFT_IL_T2T_CT_BWD_RADICES(EST__R) };
static const int est_ct_leaf_bwd[] = { VFFT_IL_N1_CT_BWD_RADICES(EST__R) };
#undef EST__R
/*! The primes of the pair list from 23 up: a pair or a three-stage chain never takes one
 *  as its first pass. */
static const int est_large_list[] = { 23, 29, 31, 37, 41, 43, 47 };
/*! The largest radix whose direct kernel does not spill. The 16 YMM registers of AVX2 hold a
 *  butterfly up to about radix 16. An odd composite radix above this (21, 25, 27, .., 63)
 *  spills in its direct kernel, the one on conjugate pairs, and the estimate never names
 *  that kernel. The one-kernel transform, the column chain of the four-step, the inner
 *  chain of the Rader stage and the pair of an inner plan of a convolution take such a
 *  radix as two (25 as 5.5, 27 as 9.3, 21 as 7.3). The pair and the three-stage chain keep
 *  it, in form 5 (est_nib_fwd), which the races of the planner choose at almost every such
 *  pass. The primes 17 to 47 cannot be split, and stay. */
#define EST_ODD_SPLIT_MAX 16
//! Tells whether the direct kernel of R spills: an odd composite above EST_ODD_SPLIT_MAX.
static inline int est_radix_spills(int R) { return R > EST_ODD_SPLIT_MAX && (R & 1) && !vfft_is_prime(R); }
/*! The most stages of a column chain of N1 that the door builds as written under the key of a
 *  2D complex plan of T threads (_il2d_chain_cap in il/rank2/il2d_tier.h). A row that names
 *  a longer chain is raced again, so every column chain that the estimate writes under such a
 *  key stays within it: the column of a 2D plan and of the copies of a batch of them, the
 *  plane child of a plan of rank 3 and above, the column of the real axis, and the child of
 *  the four-step. */
static inline int est_chain_cap(long long N1, int T)
{
    vw2_ilcol_key_t k;
    memset(&k, 0, sizeof k);
    k.rank = 2;
    k.n0 = (int)N1;
    k.nthreads = T;
    return _il2d_chain_cap(&k, (int)N1);
}
#define EST__R(R) R,
/*! The odd radices of the column chains of a 2D plan, in the order
 *  of their list (il/planning/policy_il.h). */
static const int est_odd2d[] = { VFFT_IL2D_COL_ODD_RADICES(EST__R) };
#undef EST__R
/*! The range of the tile widths of ZTURN-T: the widths that the planner
 *  tries (VFFT_ZTT_TILE_LADDER in il/planning/policy_il.h). */
#define EST_ZTT_TILE_LO VFFT_ZTT_TILE_LADDER[0]
#define EST_ZTT_TILE_HI VFFT_ZTT_TILE_LADDER[VFFT_ZTT_TILE_LADDER_N - 1]

#define EST_NELEM(a) ((int)(sizeof(a) / sizeof((a)[0]))) //!< the count of a list

//! Tells whether R is in a list of n radices.
static inline int est_in(const int *list, int n, long long R)
{
    int i;
    for (i = 0; i < n; i++)
        if (list[i] == R)
            return 1;
    return 0;
}

//! Small arithmetic.

//! Tells whether n is a power of two.
static inline int est_is_pow2(long long n) { return n > 0 && (n & (n - 1)) == 0; }
//! floor(log2(n)).
static inline int est_lg(long long n)
{
    int k = 0;
    while (n > 1) { n >>= 1; k++; }
    return k;
}
//! The exponent of 2 in n.
static inline int est_v2(long long n)
{
    int a = 0;
    if (n <= 0) return 0;
    while ((n & 1) == 0) { n >>= 1; a++; }
    return a;
}
//! The largest prime factor of n; 1 for n < 2.
static inline long long est_lpf(long long n)
{
    long long d, best = 1;
    if (n < 2) return 1;
    for (d = 2; d * d <= n; d++)
        while (n % d == 0) { best = d; n /= d; }
    return n > 1 ? n : best;
}
//! 2^n in the fewest stages of radix 8 and 4: ceil(n / 3) stages, *f4 of them of radix 4 (n >= 2).
static inline void est_mincounts(int n, int *e8, int *f4)
{
    const int k = (n + 2) / 3, f = 3 * k - n;
    *e8 = k - f;
    *f4 = f;
}
//! The product of a chain.
static inline long long est_prod(const int *c, int n)
{
    long long p = 1;
    int i;
    for (i = 0; i < n; i++) p *= c[i];
    return p;
}

//! Text.

/*! A text in a buffer of a fixed size. len counts what would have been written, so a text
 *  that did not fit can be told from one that did. */
typedef struct { char *b; size_t cap, len; } est_sb_t;
//! Starts an empty text in b.
static inline void est_sb_init(est_sb_t *s, char *b, size_t cap)
{
    s->b = b; s->cap = cap; s->len = 0;
    if (b && cap) b[0] = 0;
}
//! Appends formatted text; past the end of the buffer only len grows.
static inline void est_sb_add(est_sb_t *s, const char *fmt, ...)
{
    va_list ap;
    char *dst = NULL;
    size_t room = 0;
    int n;
    if (s->b && s->len < s->cap) { dst = s->b + s->len; room = s->cap - s->len; }
    va_start(ap, fmt);
    n = vsnprintf(dst, room, fmt, ap);
    va_end(ap);
    if (n > 0) s->len += (size_t)n;
}
//! Appends a chain, as a.b.c.
static inline void est_sb_chain(est_sb_t *s, const int *c, int n)
{
    int i;
    for (i = 0; i < n; i++) est_sb_add(s, "%s%d", i ? "." : "", c[i]);
}
/*! Reads a chain a.b.c, as est_sb_chain writes it, into c[0 .. cap): every run of digits is
 *  one number. Returns the count. */
static inline int est_chain_read(const char *s, int *c, int cap)
{
    int n = 0, v = 0;
    for (;; s++)
    {
        if (*s >= '0' && *s <= '9') { v = 10 * v + (*s - '0'); continue; }
        if (v && n < cap) c[n++] = v;
        v = 0;
        if (!*s) break;
    }
    return n;
}
/*! Writes a shape as text into b, for a message: the extents n[0 .. rank) as n0xn1x.., and
 *  then " x K" for a batch of K transforms (K = 0: no batch). Returns b. */
static inline const char *est_shape_text(const int *n, int rank, size_t K, char *b, size_t cap)
{
    est_sb_t s;
    int i;
    est_sb_init(&s, b, cap);
    for (i = 0; i < rank; i++) est_sb_add(&s, "%s%d", i ? "x" : "", n[i]);
    if (K) est_sb_add(&s, " x %zu", K);
    return b;
}
/*! Writes the reason of a refusal into why, and returns -1. In the build of a plan, which is a
 *  replay (common/support/replay.h), an allocation that failed is the reason: the text names
 *  it first, and what the place that refuses says follows in parentheses. A refusal that
 *  quotes another one which already names it does not name it again. The text is formatted
 *  apart first, so an argument may be why itself. */
static inline int est_refuse(char *why, size_t whylen, const char *fmt, ...)
{
    if (why && whylen)
    {
        char msg[1024];
        va_list ap;
        va_start(ap, fmt);
        vsnprintf(msg, sizeof msg, fmt, ap);
        va_end(ap);
        if (vfft_replay_out_of_memory() && !strstr(msg, vfft_replay_why()))
            snprintf(why, whylen, "%s (%s)", vfft_replay_why(), msg);
        else
            snprintf(why, whylen, "%s", msg);
    }
    return -1;
}

//! The machine.

/*! s1 = floor(log2(L1d / 24)): the largest power of two of complex values whose data, 16
 *  bytes each, fills at most two thirds of the L1 data cache. The rest is for the twiddle
 *  streams; the planner gives the same reason for its limit of 2048
 *  (il/planning/dp_planner_il.h). s1 is 11 at 48 KiB, and 10 at 32 KiB, where L1d / 16 would
 *  give 11 and tile widths that are too large for that cache. */
static inline int est_s1(const est_machine_t *m) { return est_lg(m->l1d / 24); }
/*! Puts a tile width of the L1 formula onto the range that the planner tries. At an L1d of
 *  48 to 95 KiB the formula gives 1024 and 2048, and nothing moves; at 32 KiB both become
 *  1024. 0 (no tiles) stays 0. */
static inline int est_ztt_clamp(long long t)
{
    if (t <= 0) return 0;
    return t < EST_ZTT_TILE_LO ? EST_ZTT_TILE_LO : (t > EST_ZTT_TILE_HI ? EST_ZTT_TILE_HI : (int)t);
}
//! A transform stays serial at T > 1 while its complex data fits two L1 caches: 16 Nc <= 2 L1d.
static inline int est_serial(const est_machine_t *m, long long Nc) { return 16LL * Nc <= 2LL * m->l1d; }
/*! Tells whether M is a length of ZTURN-T in this build: a power of two from the lower limit
 *  of the policy to the limit of the engine, or a length of
 *  its odd range (il/planning/policy_il.h). */
static inline int est_ztt_len(long long M)
{
    if (M < 2 || M > VFFT_ZTT_MAX_N) return 0;
    return (est_is_pow2(M) && M >= VFFT_POLICY_ZTT_MIN_N) || vfft_policy_ztt_odd_band((int)M);
}

//! The kernel forms of the pair.

/*! The forward form of one pass of a pair (leaf = 1: the first pass). 5, the Cooley-Tukey
 *  form, at an odd composite radix. 3, tangent arithmetic, at 8 and 16. At 32: tangent
 *  arithmetic as the second pass (3), and with its 256-bit stores as the first pass (4).
 *  Else 0, the default of the create. The kernels are in il/rank1/il2p.h. */
static inline int est_nib_fwd(int R, int leaf)
{
    if (leaf ? est_in(est_ct_leaf_fwd, EST_NELEM(est_ct_leaf_fwd), R) : est_in(est_ct_mid_fwd, EST_NELEM(est_ct_mid_fwd), R))
        return 5;
    if (R == 8 || R == 16) return 3;
    if (R == 32) return leaf ? 4 : 3;
    return 0;
}
/*! The backward form: 5 at an odd composite radix; 3, tangent arithmetic, at 8 and 16 in
 *  either pass, and at 32 with leaf = 1. Radix 32 has no backward tangent kernel for
 *  the other pass (il/rank1/il2p.h). */
static inline int est_nib_bwd(int R, int leaf)
{
    if (leaf ? est_in(est_ct_leaf_bwd, EST_NELEM(est_ct_leaf_bwd), R) : est_in(est_ct_mid_bwd, EST_NELEM(est_ct_mid_bwd), R))
        return 5;
    if (R == 8 || R == 16) return 3;
    if (R == 32 && leaf) return 3;
    return 0;
}

//! ZTURN-T.

/*! Tells whether the create of ZTURN-T accepts a chain (_ztt_create in il/rank1/ztt.h): 2 to
 *  VFFT_ZTT_MAX_NF stages; the first and the last radix 4 or 8; the middle radices 4, 8, 3, 5,
 *  7, 9 or 15; the product N; and (N / R0) % 4 == 0. At 8 lanes: (N / R0) % 8 == 0; for
 *  natural order R0 % 8 == 0; for scrambled order R_last % 8 == 0 and
 *  (N / R_last) % 8 == 0. One exception, natural order in double at 8 lanes
 *  (VFFT_ZTT_NAT_ANY_COLS): R0 % 8 == 0 is the only condition, and the last radix may be 2. */
static inline int est_ztt_ok(long long N, const int *c, int nf, int scr)
{
    int s;
    if (nf < 2 || nf > VFFT_ZTT_MAX_NF || N < 16 || N > VFFT_ZTT_MAX_N) return 0;
    for (s = 0; s < nf; s++)
    {
        const int R = c[s], mid = s > 0 && s < nf - 1;
        if (!(R == 4 || R == 8 || (mid && (R == 3 || R == 5 || R == 7 || R == 9 || R == 15)) ||
              (s == nf - 1 && _ztt_nat_term2_ok(R, scr)))) return 0;
    }
    if (est_prod(c, nf) != N) return 0;
    if (VFFT_ZTT_NAT_ANY_COLS && !scr) //! that first stage takes any column count
        return c[0] % 8 == 0;
    if ((N / c[0]) % 4) return 0;
    if (VFFT_IL_VW == 8)
    {
        if ((N / c[0]) % 8) return 0;
        if (!scr && c[0] % 8) return 0;
        if (scr && (c[nf - 1] % 8 || (N / c[nf - 1]) % 8)) return 0;
    }
    return 1;
}
//! The rule of the tile widths for the order (vfft_ztt_tile_legal_ord in il/rank1/ztt.h).
static inline int est_ztt_tile_ok(long long N, const int *c, int nf, long long t, int scr)
{
    return t >= 0 && vfft_ztt_tile_legal_ord((int)N, c, nf, (size_t)t, scr);
}
//! The chain of 2^n with the fewest stages: a first 8, the 4s that it needs, then 8s; 4.4 at 16.
static inline int est_ztt_f0(int n, int *c)
{
    int e, f, k = 0, i;
    if (n < 2) return 0;
    est_mincounts(n, &e, &f);
    if (e == 0) { for (i = 0; i < f; i++) c[k++] = 4; return k; }
    c[k++] = 8;
    for (i = 0; i < f; i++) c[k++] = 4;
    for (i = 0; i < e - 1; i++) c[k++] = 8;
    return k;
}
/*! Appends stages whose product is 2^b: b/3 eights when 3 divides b; else stages of radix 4,
 *  with one 8 in second place when b is odd. Returns the count appended; -1 when b = 1,
 *  which has no such stages. */
static inline int est_ztt_fill(int b, int *c)
{
    int k = 0, i;
    if (b <= 0) return 0;
    if (b % 3 == 0) { for (i = 0; i < b / 3; i++) c[k++] = 8; return k; }
    if (b % 2 == 0) { for (i = 0; i < b / 2; i++) c[k++] = 4; return k; }
    if (b < 5) return -1;
    c[k++] = 4;
    c[k++] = 8;
    for (i = 0; i < (b - 5) / 2; i++) c[k++] = 4;
    return k;
}
/*! The chain and the tile width for natural order, out of place. Up to 2^s1: the chain with
 *  the fewest stages, without tiles. Above: the tiled stages first. s is the one value of
 *  {s1 - 2, s1 - 1, s1} with 3 | (n - s). The chain is 8, the stages of 2^(s - 3)
 *  (est_ztt_fill), and then (n - s)/3 eights. The tile width is 2^s (2^(s1 - 1) when
 *  s = s1 - 2), put onto the range of the planner. head, which may be NULL, receives the
 *  count of the tiled stages at the start (the first 8 and the stages of est_ztt_fill), or
 *  0 for a chain without tiles: the chain of scrambled order moves exactly those stages
 *  (est_ztt_scr). Returns the count of stages. */
static inline int est_ztt_nat_oop_h(const est_machine_t *m, int n, int *c, int *tw, int *head)
{
    const int s1 = est_s1(m);
    int s, k = 0, f, i;
    long long t;
    *tw = 0;
    if (head) *head = 0;
    if (n <= s1) return est_ztt_f0(n, c);
    for (s = s1 - 2; s <= s1; s++)
        if ((n - s) % 3 == 0) break;
    c[k++] = 8;
    f = est_ztt_fill(s - 3, c + k);
    if (f < 0) return est_ztt_f0(n, c); //! an L1d so small that s - 3 = 1: no tiles
    k += f;
    for (i = 0; i < (n - s) / 3; i++) c[k++] = 8;
    if (k > VFFT_ZTT_MAX_NF) return est_ztt_f0(n, c);
    if (head) *head = 1 + f;
    t = (s == s1 - 2) ? (1LL << (s1 - 1)) : (1LL << s);
    *tw = est_ztt_clamp(t);
    if (!est_ztt_tile_ok(1LL << n, c, k, *tw, 0)) *tw = 0;
    return k;
}
/*! Natural order, in place: the chain with the fewest stages. The tile width is the longest
 *  product of its first stages that is 2^(s1 - 1) or 2^s1 (else 2^(s1 - 1)), put onto the
 *  range of the planner. No tiles up to 2^s1. */
static inline int est_ztt_nat_ip(const est_machine_t *m, int n, int *c, int *tw)
{
    const int s1 = est_s1(m), k = est_ztt_f0(n, c);
    const long long wlo = 1LL << (s1 - 1), whi = 1LL << s1;
    long long p = 1, t = wlo;
    int i;
    *tw = 0;
    if (n <= s1) return k;
    for (i = 0; i < k - 1; i++)
    {
        p *= c[i];
        if (p == wlo || p == whi) t = p;
    }
    *tw = est_ztt_clamp(t);
    if (!est_ztt_tile_ok(1LL << n, c, k, *tw, 0)) *tw = 0;
    return k;
}
//! 2^r as 8s and then the 4s that are needed (r >= 2), or the 4s first; no stage for r < 2.
static inline int est_bits(int r, int fours_first, int *c)
{
    int e, f, k = 0, i;
    if (r < 2) return 0;
    est_mincounts(r, &e, &f);
    if (fours_first) { for (i = 0; i < f; i++) c[k++] = 4; for (i = 0; i < e; i++) c[k++] = 8; }
    else { for (i = 0; i < e; i++) c[k++] = 8; for (i = 0; i < f; i++) c[k++] = 4; }
    return k;
}
/*! Scrambled order. Up to 2^s1: the 4s that are needed first, then 8s, without tiles. Above:
 *  the chain of natural order out of place, with its tiled first stages moved to the end,
 *  because the plain schedule tiles the last stages (il/rank1/ztt.h). At 8 lanes those
 *  stages are also reversed, so that the chain ends in 8. The tile width is 2^(s1 - 1) up
 *  to n = s1 + 2, and 2^s1 above; the other of the two when the rule of the plain schedule
 *  refuses it; and no tiles when it refuses both. */
static inline int est_ztt_scr(const est_machine_t *m, int n, int *c, int *tw)
{
    const int s1 = est_s1(m);
    int nat[16], ntw, k, i, j, cut = 0;
    long long w[2];
    *tw = 0;
    if (n <= s1) return est_bits(n, 1, c);
    k = est_ztt_nat_oop_h(m, n, nat, &ntw, &cut);
    j = 0;
    for (i = cut; i < k; i++) c[j++] = nat[i];
    for (i = 0; i < cut; i++) c[j++] = VFFT_IL_VW == 8 ? nat[cut - 1 - i] : nat[i];
    w[0] = est_ztt_clamp(1LL << (s1 - 1));
    w[1] = est_ztt_clamp(1LL << s1);
    if (n > s1 + 2) { const long long x = w[0]; w[0] = w[1]; w[1] = x; }
    for (i = 0; i < 2; i++)
        if (est_ztt_tile_ok(1LL << n, c, k, w[i], 1)) { *tw = (int)w[i]; break; }
    return k;
}
/*! The chain of the inner plan of a convolution, Rader's or Bluestein's, which runs in
 *  scrambled order (il/rank1/k1_commit.h): 8s first, then the 4s that are needed; at 8
 *  lanes the 4s first and then 8s, because its last stage has to be 8. No tiles up to
 *  2^s1; above, 2^(s1 - 1) on the range of the planner, and no tiles when the rule of the
 *  plain schedule refuses that width. */
static inline int est_ztt_conv(const est_machine_t *m, int n, int *c, int *tw)
{
    const int k = est_bits(n, VFFT_IL_VW == 8, c);
    *tw = n <= est_s1(m) ? 0 : est_ztt_clamp(1LL << (est_s1(m) - 1));
    if (!est_ztt_tile_ok(1LL << n, c, k, *tw, 1)) *tw = 0;
    return k;
}
/*! The chain of a length of the odd range. 4 lanes: a first 4, the odd part with its largest
 *  radices first, and then the rest of the power of two as 8s and the 4s that are needed;
 *  a chain of more than 7 stages starts with 8. 8 lanes: the chain of natural order starts
 *  with 8 (t0tp exists for 8 only there), and in double a chain of 2^4 times odd ends in 2
 *  (8, the odd radices, 2); the chain of scrambled order ends in 8 (tld), and starts with
 *  4 when the power of two is 2^7. No tiles. Returns 0 when no chain fits the conditions. */
static inline int est_ztt_odd(long long N, int scr, int *c)
{
    int mids[8], nm = 0, a = est_v2(N), k, i, r, head, rest[16], nr;
    long long o = N >> est_v2(N);
    for (i = 0; i < VFFT_ZTT_ODD_MIDS_N; i++)
        while (o % VFFT_ZTT_ODD_MIDS[i] == 0 && nm < 8) { mids[nm++] = VFFT_ZTT_ODD_MIDS[i]; o /= VFFT_ZTT_ODD_MIDS[i]; }
    if (o != 1) return 0;
    if (VFFT_IL_VW == 8 && scr)
    {
        head = (a - 3 == 4) ? 4 : 8;
        nr = est_bits(a - est_lg(head), 1, rest);
    }
    else if (VFFT_IL_VW == 8)
    {
        head = 8;
        nr = est_bits(a - 3, 0, rest);
        if (a - 3 == 1 && VFFT_ZTT_NAT_ANY_COLS) { rest[0] = 2; nr = 1; }
    }
    else
    {
        head = 4;
        nr = est_bits(a - 2, 0, rest);
        if (1 + nm + nr > VFFT_ZTT_MAX_NF)
        {
            head = 8;
            nr = est_bits(a - 3, 0, rest);
        }
    }
    if (nr < 1 || 1 + nm + nr > VFFT_ZTT_MAX_NF) return 0;
    k = 0;
    c[k++] = head;
    for (i = 0; i < nm; i++) c[k++] = mids[i];
    for (r = 0; r < nr; r++) c[k++] = rest[r];
    return est_ztt_ok(N, c, k, scr) ? k : 0;
}

//! The pair and the three-stage chain.

/*! Tells whether R1 x R2 is a pair of the planner (il/planning/dp_planner_il.h): R2 is the
 *  first pass and R1 = N / R2 the second, both in the list of the pair. At a power of two
 *  neither radix is 64, as in the planner. */
static inline int est_pair_legal(long long N, int R1, int R2)
{
    if (R1 < 3 || R2 < 3 || R1 > 64 || R2 > 64 || (long long)R1 * R2 != N) return 0;
    if (!est_in(est_pair_list, EST_NELEM(est_pair_list), R1) ||
        !est_in(est_pair_list, EST_NELEM(est_pair_list), R2)) return 0;
    if (est_is_pow2(N) && (R1 == 64 || R2 == 64)) return 0;
    return 1;
}
//! Tells whether R is a prime of the pair list from 23 up.
static inline int est_large(int R) { return est_in(est_large_list, EST_NELEM(est_large_list), R); }
/*! The pair of N: the most balanced pair of the planner (the smallest larger factor). When
 *  exactly one factor is a prime from 23 up, it is the second pass R1; otherwise the larger
 *  factor is the first pass R2. ct = 0 keeps out the radices whose direct kernel spills: an
 *  inner plan of a convolution names no kernel form, so it would run that kernel, while
 *  the pair of the engine itself takes them in form 5. Returns 0 when there is no pair. */
static inline int est_pair_shape_ct(long long N, int *R1, int *R2, int ct)
{
    int i, lo = 0, hi = 0;
    for (i = 0; i < EST_NELEM(est_pair_list); i++)
    {
        const int b = est_pair_list[i];
        int a, l, h;
        if (N % b) continue;
        if (N / b > 64) continue;
        a = (int)(N / b);
        if (!est_pair_legal(N, a, b) || (!ct && (est_radix_spills(a) || est_radix_spills(b)))) continue;
        l = a < b ? a : b;
        h = a < b ? b : a;
        if (!hi || h < hi) { lo = l; hi = h; }
    }
    if (!hi) return 0;
    if (est_large(lo) != est_large(hi)) { *R1 = est_large(lo) ? lo : hi; *R2 = est_large(lo) ? hi : lo; }
    else { *R1 = lo; *R2 = hi; }
    return 1;
}
//! The same with the radices of form 5 allowed: the pair of the engine itself.
static inline int est_pair_shape(long long N, int *R1, int *R2) { return est_pair_shape_ct(N, R1, R2, 1); }
/*! The second pass R1 of the pair of a power of two from 16 to 512. The first pass runs
 *  N / R2 = R1 columns, which is R1 / (lanes / 2) vectors, and it needs two of them: R1 >=
 *  VFFT_IL_VW (4 with AVX2, 8 with AVX-512), with a first pass of at least 4. Above
 *  128: the balanced 16. */
static inline int est_pair_mid_pow2(long long N)
{
    long long r = VFFT_IL_VW;
    if (N > 128)
        return 16;
    if (r > N / 4)
        r = N / 4;
    return r < 4 ? 4 : (int)r;
}
/*! The pair of the inner plan of a convolution at M. A power of two from 16 to 512 takes the
 *  second pass above; any other M takes the most balanced pair, without the radices
 *  whose direct kernel spills. */
static inline int est_inner_pair(long long M, int *R1, int *R2)
{
    if (est_is_pow2(M) && M >= 16 && M <= 512)
    {
        *R1 = est_pair_mid_pow2(M);
        *R2 = (int)(M / *R1);
        return est_pair_legal(M, *R1, *R2);
    }
    return est_pair_shape_ct(M, R1, R2, 0);
}
/*! Tells whether R2 x A x B is a three-stage chain of the planner
 *  (il/planning/dp_planner_il.h, il/rank1/il2p.h): the first pass R2 in the list of the
 *  pair; R1 = A B at least 9, and not a power of two; A and B in the list of the pair. */
static inline int est_c3_legal(long long N, int R2, int A, int B)
{
    const long long R1 = (long long)A * B;
    if (R2 < 3 || A < 3 || B < 3 || R1 * R2 != N || R1 < 9 || est_is_pow2(R1)) return 0;
    return est_in(est_pair_list, EST_NELEM(est_pair_list), R2) &&
           est_in(est_pair_list, EST_NELEM(est_pair_list), A) &&
           est_in(est_pair_list, EST_NELEM(est_pair_list), B);
}
//! Three times the variance of the logarithms of three radices: how far from balanced they are.
static inline double est_c3_spread(int a, int b, int c)
{
    const double la = log((double)a), lb = log((double)b), lc = log((double)c), mu = (la + lb + lc) / 3.0;
    return (la - mu) * (la - mu) + (lb - mu) * (lb - mu) + (lc - mu) * (lc - mu);
}
/*! Tells whether a triple would start with 14 where 16 divides N. There the races keep the
 *  twos together in the first pass (784 as 16.7.7, 1120 as 16.10.7, 480 as 16.5.6); with one
 *  to three twos in N, 14 does start the chain (882 as 14.9.7). The most balanced triple of
 *  such an N starts with 14, and is much slower than the plan that starts with 16. The first
 *  pass is the largest even factor (est_chain3_shape), so the triples to skip are those
 *  whose largest even factor is 14. */
static inline int est_c3_lead14(long long N, int a, int b, int c)
{
    int m = 0;
    if (N % 16) return 0;
    if (!(a & 1) && a > m) m = a;
    if (!(b & 1) && b > m) m = b;
    if (!(c & 1) && c > m) m = c;
    return m == 14;
}
/*! The three-stage chain of N, as c3 = {R2, A, B}. The factors: the most balanced triple of
 *  the planner, the one with the least variance of the logarithms of its radices; on a tie,
 *  the first in the order of the planner (the first pass in the order of the list, A
 *  ascending). The triples of est_c3_lead14 are skipped. The order: the first pass is the
 *  largest even factor, or else the largest factor that is not a prime from 23 up; the
 *  other two follow, descending. When that order is not one of the planner, the two swap;
 *  when that fails too, the order of the same factors with the largest first pass is
 *  taken. Returns 0 when N has no three-stage chain. */
static inline int est_chain3_shape(long long N, int c3[3])
{
    int i, A, have = 0, t[3], s[3], leaf = 0, li = -1, r0, r1;
    double best = 0;
    for (i = 0; i < EST_NELEM(est_pair_list); i++)
    {
        const int R2 = est_pair_list[i];
        long long R1;
        if (N % R2) continue;
        R1 = N / R2;
        for (A = 3; A <= R1 / 2; A++)
        {
            double sp;
            if (R1 % A || !est_c3_legal(N, R2, A, (int)(R1 / A)) || est_c3_lead14(N, R2, A, (int)(R1 / A))) continue;
            sp = est_c3_spread(R2, A, (int)(R1 / A));
            if (!have || sp < best - 1e-12) { best = sp; t[0] = R2; t[1] = A; t[2] = (int)(R1 / A); have = 1; }
        }
    }
    if (!have) return 0;
    s[0] = t[0]; s[1] = t[1]; s[2] = t[2]; //! the factors, ascending
    for (i = 1; i < 3; i++)
        for (A = i; A > 0 && s[A] < s[A - 1]; A--) { const int x = s[A]; s[A] = s[A - 1]; s[A - 1] = x; }
    for (i = 0; i < 3; i++)
        if (s[i] % 2 == 0 && s[i] >= leaf) { leaf = s[i]; li = i; }
    if (li < 0)
    {
        for (i = 0; i < 3; i++)
            if (!est_large(s[i]) && s[i] >= leaf) { leaf = s[i]; li = i; }
        if (li < 0) { leaf = s[2]; li = 2; }
    }
    r0 = s[li == 2 ? 1 : 2]; //! the other two, descending
    r1 = s[li == 0 ? 1 : 0];
    if (est_c3_legal(N, leaf, r0, r1)) { c3[0] = leaf; c3[1] = r0; c3[2] = r1; return 1; }
    if (est_c3_legal(N, leaf, r1, r0)) { c3[0] = leaf; c3[1] = r1; c3[2] = r0; return 1; }
    //! Of the orders of these factors that the planner has: the one with the largest first pass.
    {
        int found = 0;
        for (i = 0; i < EST_NELEM(est_pair_list); i++)
        {
            const int R2 = est_pair_list[i];
            long long R1;
            if (N % R2) continue;
            R1 = N / R2;
            for (A = 3; A <= R1 / 2; A++)
            {
                int u[3], q, w;
                if (R1 % A || !est_c3_legal(N, R2, A, (int)(R1 / A))) continue;
                u[0] = R2; u[1] = A; u[2] = (int)(R1 / A);
                for (q = 1; q < 3; q++)
                    for (w = q; w > 0 && u[w] < u[w - 1]; w--) { const int x = u[w]; u[w] = u[w - 1]; u[w - 1] = x; }
                if (u[0] != s[0] || u[1] != s[1] || u[2] != s[2]) continue;
                if (!found || R2 > c3[0]) { c3[0] = R2; c3[1] = A; c3[2] = (int)(R1 / A); found = 1; }
            }
        }
        return found;
    }
}

//! The flat chain.

/*! Lists the odd prime factors of an odd o, with each two 3s as one 9. Returns the count, or
 *  -1 when a factor is above the primes of the chains. */
static inline int est_odd_stages(long long o, int *c)
{
    int k = 0, p, n3 = 0, i;
    for (p = 3; p <= VFFT_POLICY_CHAIN_MAX_PRIME; p += 2)
        while (o % p == 0)
        {
            o /= p;
            if (p == 3) n3++;
            else c[k++] = p;
        }
    if (o != 1) return -1;
    for (i = 0; i < n3 / 2; i++) c[k++] = 9;
    if (n3 % 2) c[k++] = 3;
    return k;
}
//! Sorts a chain, descending.
static inline void est_sort_desc(int *c, int n)
{
    int i, j;
    for (i = 1; i < n; i++)
        for (j = i; j > 0 && c[j] > c[j - 1]; j--) { const int x = c[j]; c[j] = c[j - 1]; c[j - 1] = x; }
}
//! Sorts a chain, ascending.
static inline void est_sort_asc(int *c, int n)
{
    int i, j;
    for (i = 1; i < n; i++)
        for (j = i; j > 0 && c[j] < c[j - 1]; j--) { const int x = c[j]; c[j] = c[j - 1]; c[j - 1] = x; }
}
/*! Shortens a chain of more than VFFT_ILFD_MAX_K stages, the limit of the flat chain: two 5s
 *  become 25; failing that, a 3 and a 5 become 15; else a 3 and a 7 become 21. The new radix
 *  stands in the place of the first of its two factors. Returns the new count
 *  of stages, or -1. */
static inline int est_merge10(int *c, int K)
{
    static const int pr[3][3] = { { 5, 5, 25 }, { 5, 3, 15 }, { 7, 3, 21 } };
    while (K > VFFT_ILFD_MAX_K)
    {
        int q, done = 0;
        for (q = 0; q < 3 && !done; q++)
        {
            int i, j = -1, k = -1;
            for (i = 0; i < K; i++)
            {
                if (j < 0 && (c[i] == pr[q][0] || c[i] == pr[q][1])) { j = i; continue; }
                if (j >= 0 && k < 0 && c[i] == (c[j] == pr[q][0] ? pr[q][1] : pr[q][0])) k = i;
            }
            if (j < 0 || k < 0) continue;
            c[j] = pr[q][2];
            for (i = k; i < K - 1; i++) c[i] = c[i + 1];
            K--;
            done = 1;
        }
        if (!done) return -1;
    }
    return K;
}
/*! The flat chain of N. A lone 2 comes first when N = 2 (mod 4), as in the chain search
 *  (il/planning/chain_search.h); otherwise the largest radix comes first. Then the 8s and
 *  the 4s that are needed, and then the odd primes, descending, with each two 3s as one 9.
 *  At most VFFT_ILFD_MAX_K stages. No Rader stage is in it, so scrambled order can always
 *  be built (il/rank1/il_flatdit.h). Returns 0 when N has a prime factor above 47. */
static inline int est_flat_chain(long long N, int *c)
{
    int st[64], ns = 0, a = est_v2(N), k = 0, i, lead = -1, nodd;
    if (a >= 2) ns = est_bits(a, 0, st);
    nodd = est_odd_stages(N >> a, st + ns);
    if (nodd < 0) return 0;
    ns += nodd;
    if (a == 1) c[k++] = 2;
    else
    {
        for (i = 0; i < ns; i++)
            if (lead < 0 || st[i] > st[lead]) lead = i;
        if (lead < 0) return 0;
        c[k++] = st[lead];
        for (i = lead; i < ns - 1; i++) st[i] = st[i + 1];
        ns--;
    }
    //! The stages of powers of two (8s before 4s), and then the odd ones, descending.
    {
        int p2[32], np2 = 0, od[32], nod = 0;
        for (i = 0; i < ns; i++)
        {
            if (st[i] == 4 || st[i] == 8 || st[i] == 16) p2[np2++] = st[i];
            else od[nod++] = st[i];
        }
        est_sort_desc(p2, np2);
        est_sort_desc(od, nod);
        for (i = 0; i < np2; i++) c[k++] = p2[i];
        for (i = 0; i < nod; i++) c[k++] = od[i];
    }
    if (k < 2) return 0;
    k = est_merge10(c, k);
    return k < 2 ? 0 : k;
}
/*! The flat chain with a Rader stage, for a composite N. It exists where a chain of N can
 *  hold a Rader stage, by the rule of the engine (_ilrd_chain_prime in
 *  il/rank1/il_rader_stage.h): N has one prime factor p above 47, which appears once, and
 *  the engine builds the stage of p, whose inner chain at p - 1 may hold one nested Rader
 *  stage. Such an N runs as a flat chain with the Rader stage p as its first stage, or as
 *  its second stage after a lone 2 when N = 2 (mod 4); the rest is the flat chain above.
 *  Natural order only, in either placement: a Rader stage cannot run in scrambled order.
 *
 *  pref asks for the form that the races of the planner choose where other engines serve N
 *  too: p - 1 has no prime factor above 47, and the rest N / p is at least the lane count.
 *  The races choose the flat chain at almost every such N, in both placements, and the prime
 *  engine is slower there. The stage vectorizes along its N / p columns, never along p - 1,
 *  and it needs two vectors of them: N / p >= VFFT_IL_VW. Without pref, every chain that the
 *  engine builds: where no other engine serves N, a nested stage or a stage of few columns is
 *  still a plan. Returns 0 when N has no such chain. */
static inline int est_rader_flat_chain(long long N, int *c, int pref)
{
    const long long p = _ilrd_chain_prime((int)N), rest = p ? N / p : 0;
    int r[64], k, i, j = 0;
    if (!p || p == N || (pref && (rest < VFFT_IL_VW || est_lpf(p - 1) > VFFT_POLICY_CHAIN_MAX_PRIME)))
        return 0;
    k = est_flat_chain(rest, r);
    //! A rest of one stage.
    if (!k)
    {
        if (!(rest == 2 || rest == 4 || rest == 8 || rest == 16 ||
              (rest % 2 && rest <= VFFT_POLICY_CHAIN_MAX_PRIME && (vfft_policy_is_prime((int)rest) || rest == 9))))
            return 0;
        r[0] = (int)rest;
        k = 1;
    }
    if (k + 1 > VFFT_ILFD_MAX_K)
        return 0;
    if (r[0] == 2)
        c[j++] = 2;
    c[j++] = (int)p;
    for (i = (r[0] == 2); i < k; i++)
        c[j++] = r[i];
    return j;
}
/*! The largest window of a Rader stage, in columns. The rule is for one thread, on the chain
 *  above. The inner chain at p - 1 is the one that the engine chooses (_ilrd_pick_chain in
 *  il/rank1/il_rader_stage.h), and the window is
 *  max(the default, min(the N / p columns of the stage, EST_RD_WIN_CAP)), where the default
 *  is that of _ilrd_default_W. Why: every window reads the inner tables again, and they are
 *  large at a large p. So a stage with few columns, a large p and a small default takes
 *  all its columns at once. The limit keeps a scratch row to 512 bytes: with wider windows,
 *  the rows of an inner stage of radix 64 fill one set of the L1 cache. A threaded plan
 *  keeps the default: there one window runs the stage on one thread
 *  (il/rank1/il_flatdit_mt.h).
 *
 *  The inner chain runs on the column kernels, which have 21, 25 and 27 only in their
 *  direct form. So when the choice of the engine holds one of them
 *  (est_rader_inner_spills), the estimate takes, among the candidates of the engine
 *  (_ilrd_enum_inners), the chain with the fewest stages that holds none, with the
 *  smallest radices first. That is the order of the Rader stage of a 2D column
 *  chain (est__rader in il/estimate/estimate_nd_il.h). */
#define EST_RD_WIN_CAP 32
//! Tells whether an inner chain holds a radix whose direct kernel spills.
static inline int est_rader_inner_spills(const int *Rs, int nst)
{
    int i;
    for (i = 0; i < nst; i++)
        if (est_radix_spills(Rs[i])) return 1;
    return 0;
}
/*! Sets the inner chain and the window of the Rader stage of the flat chain of a recipe (see
 *  EST_RD_WIN_CAP). Without a Rader stage, or without an inner chain, il_rd_n stays 0, and
 *  the engine chooses both. */
static inline void est_rader_window(long long N, est_recipe_t *o)
{
    int i, p = 0, nestp = 0;
    size_t C, W, cap;
    for (i = 0; i < o->il_fl_n; i++)
        if (o->il_fl[i] > VFFT_POLICY_CHAIN_MAX_PRIME) p = o->il_fl[i];
    if (!p || !_ilrd_pick_chain(p - 1, o->il_rd, &o->il_rd_n, &nestp))
    {
        o->il_rd_n = 0;
        return;
    }
    if (est_rader_inner_spills(o->il_rd, o->il_rd_n))
    {
        _ilrd_inner_t cand[VFFT_ILRD_MAX_INNERS];
        const int n = _ilrd_enum_inners(p - 1, cand, VFFT_ILRD_MAX_INNERS);
        int best = -1;
        for (i = 0; i < n; i++)
            if (!est_rader_inner_spills(cand[i].Rs, cand[i].nst) &&
                (best < 0 || cand[i].nst < cand[best].nst ||
                 (cand[i].nst == cand[best].nst &&
                  memcmp(cand[i].Rs, cand[best].Rs, sizeof(int) * (size_t)cand[i].nst) < 0)))
                best = i;
        if (best >= 0)
        {
            memcpy(o->il_rd, cand[best].Rs, sizeof(int) * (size_t)cand[best].nst);
            o->il_rd_n = cand[best].nst;
        }
    }
    C = (size_t)(N / p);
    W = _ilrd_default_W(p, C);
    cap = C < EST_RD_WIN_CAP ? _ilrd_one_window(C) : (size_t)EST_RD_WIN_CAP;
    if (cap > W) W = cap;
    o->il_rdw = (int)W;
}
/*! The kernel forms of the stages of a flat chain: t on every middle stage; the last stage t
 *  at K = 2, and otherwise n, or o in natural order from K = 5 and on every threaded plan.
 *  Every radix of the chains has the kernel t2csgn that such a last stage runs
 *  (il/rank1/il_flatdit.h).
 *
 *  Why o on threads: n runs the groups in the sequence of the blocks, whose natural positions
 *  lie all over the output, so the workers write into the same cache lines. o runs them in the
 *  sequence of those positions, so each worker writes a part of the output of its own. */
static inline void est_flat_forms(int K, int scr, int threaded, char *f, size_t cap)
{
    est_sb_t s;
    int i;
    est_sb_init(&s, f, cap);
    if (K < 2) return;
    if (K == 2) { est_sb_add(&s, "t"); return; }
    for (i = 0; i < K - 2; i++) est_sb_add(&s, "t.");
    est_sb_add(&s, "%s", (!scr && (K >= 5 || threaded)) ? "o" : "n");
}
/*! The tile width of a flat chain. No tiles while 16 N <= 2 L1d. Otherwise: the widest block
 *  span R_s D_s of a stage s in [1, K - 2] whose runs are long enough (D_s >
 *  VFFT_ILFD_TAIL_D; vfft_ilfd_apply_tw in il/rank1/il_flatdit.h) and whose data fits the L1
 *  data cache. On one thread, when the data is larger than the L2 (16 N > L2), the limit is
 *  the L2 instead: a tile then keeps the rest of the chain inside the L2, with one pass
 *  through memory for each tile. The races of the planner choose the span of stage 1
 *  there, and not the span that fits the L1. On T threads the tiles are the pieces of the
 *  workers, and the span of the L1 stays. */
static inline int est_flat_tw(const est_machine_t *m, long long N, const int *c, int K, int T)
{
    const long long cap = (T <= 1 && 16LL * N > (long long)m->l2) ? (long long)m->l2 : (long long)m->l1d;
    long long best = 0;
    int s;
    if (16LL * N <= 2LL * m->l1d) return 0;
    for (s = 0; s < K; s++)
        if (c[s] > VFFT_POLICY_CHAIN_MAX_PRIME) return 0; //! a Rader stage: no tiles
    for (s = 1; s <= K - 2; s++)
    {
        const long long D = est_prod(c + s + 1, K - s - 1), w = c[s] * D;
        if (D > VFFT_ILFD_TAIL_D && 16LL * w <= cap && w > best) best = w;
    }
    return (int)best;
}

//! The four-step.

/* The column chain and the split of the four-step. The rules, each with its cause:
 *
 *   - No odd composite radix above EST_FS_ODD_MAX in the column chain. Its kernel spills
 *     the 16 YMM registers, and the best chain with a 25 or a 27 is slower than the best
 *     chain without. 15 stays: where a chain can start with 15, that chain is the fastest.
 *   - The odd stages come first (15.5.8, and not 8.15.5).
 *   - One thread: the row part N2 is at most EST_FS_ROW_MAX. The fastest splits keep the
 *     rows short (600 x 500, 2304 x 512); the split of the square root is slower, even
 *     with its best chain.
 *   - The short row part is taken only where the column chain then needs no radix above
 *     EST_FS_COL_RADIX_MAX. Above that, a chain of four stages has to hold 64s (3.64.32),
 *     and chains with a 64 are slower. Such lengths keep the balanced split.
 *
 * One thread, data larger than the L3 (16 N > L3), where no short row part qualifies
 * (est_fs_far). The balanced split is slow there. Where its row part is a multiple of 256
 * (the column stride is then a multiple of 4 KB) and a banded stage of a power of two
 * exceeds EST_FS_BAND_RADIX_MAX, the banded stages take twice as long. A long column alone
 * costs nothing. Three costs decide the split there:
 *
 *   the rows          a row part whose own plan is ZTURN-T runs its rows much faster than
 *                     any other. Being a multiple of 16 is not enough: a row of 2000 runs
 *                     the three-stage chain, and a row with an 11 or a 13 has no chain of
 *                     ZTURN-T
 *   the wide stages   each column stage before the band is one pass over the whole array
 *   the 25            one 25 in the column chain saves a wide stage, which outweighs what
 *                     its kernel spills
 *
 * So the split is: a row part whose plan is ZTURN-T; a column chain with at most one 25, in
 * first place; a band; the fewest wide stages; then the fewest stages;
 * then the longest row. */
#define EST_FS_ODD_MAX EST_ODD_SPLIT_MAX //!< the largest odd composite radix of a column chain
#define EST_FS_ROW_MAX 512               //!< the longest short row part
#define EST_FS_COL_RADIX_MAX 32          //!< the largest column radix beside a short row part
#define EST_FS_BAND_RADIX_MAX 8          //!< the largest banded power of two above the L3

/*! The most stages of the column chain of a four-step child of N1 columns whose key has T
 *  threads (il/rank1/k1_fourstep.h): the reach of the lists of the door,
 *  VFFT_IL2D_CHAIN_REACH, or fewer where the door builds no longer chain as written under
 *  that key (est_chain_cap). */
static inline int est_fs_cap(long long N1, int T)
{
    const int k = est_chain_cap(N1, T);
    return k < VFFT_IL2D_CHAIN_REACH ? k : VFFT_IL2D_CHAIN_REACH;
}
/*! The column chain of N1, from the radices of the column chains of a 2D plan, at most maxst
 *  stages (est_fs_cap). The odd part comes first, its largest radix first, with no odd
 *  composite radix above EST_FS_ODD_MAX (21, 25 and 27 go as 7.3, 5.5 and 9.3). Then come
 *  8s, with one 4 or one 16, and then a last radix. A chain with a prime above
 *  EST_FS_ODD_MAX puts the 8s first: no large radix starts a chain. A lone 2 goes into the
 *  last radix with the smallest odd factor p whose 2p is a radix of the last stage (6, 10,
 *  14, 22, 26), or else stays as a last radix 2; those radices exist for the last stage
 *  only. A chain of more than maxst stages takes its power of two as stages of 64, 32 or
 *  16. With one25, one 25 is allowed, and it comes first.
 *
 *  A chain that is still longer than maxst where the door takes fewer stages than its reach
 *  (the fewest stages of N1 and one more, on one thread) takes one 25 in the place of two 5s,
 *  first, as est_fs_far takes it. The rule without 21, 25 and 27 is a preference among the
 *  chains that the door builds: their column kernels are the factored ones (n1c_ct and
 *  t2c_ct in il/rank1/il2p.h), not the direct kernel that spills. The first place keeps the
 *  25 out of the last stage, where its kernel spills the 16 registers of AVX2; with the 32
 *  registers of AVX-512 it does not (est__leaf_spills). Returns the count of stages; 0 when
 *  there is no chain. */
static inline int est_fs_col_chain25(long long N1, int *c, int one25, int maxst)
{
    int odd[32], no = 0, pw[32], np = 0, close = 0, a = est_v2(N1), i, k, big;
    long long o = N1 >> est_v2(N1);
    for (i = 0; i < EST_NELEM(est_odd2d); i++)
    {
        const int r = est_odd2d[i], once = one25 && r == 25;
        if (est_radix_spills(r) && !once)
            continue;
        while (o % r == 0 && no < 32) { odd[no++] = r; o /= r; if (once) break; }
    }
    if (o != 1) return 0;
    if (a == 1)
    {
        int bi = -1;
        for (i = 0; i < no; i++)
        {
            const int q = 2 * odd[i];
            if ((q == 6 || q == 10 || q == 14 || q == 22 || q == 26) && (bi < 0 || odd[i] < odd[bi])) bi = i;
        }
        if (bi >= 0)
        {
            close = 2 * odd[bi];
            for (i = bi; i < no - 1; i++) odd[i] = odd[i + 1];
            no--;
        }
        else close = 2;
        a = 0;
    }
    if (a > 0)
    {
        const int q = a / 3, r = a % 3;
        if (r == 1 && q < 1) return 0;
        for (i = 0; i < (r == 1 ? q - 1 : q); i++) pw[np++] = 8;
        if (r == 2) pw[np++] = 4;
        if (r == 1) pw[np++] = 16;
    }
    //! More than maxst stages: the power of two as stages of 64, 32 or 16.
    if (np + no + (close != 0) > maxst && np > 0)
    {
        for (big = 64; big >= 16; big /= 2)
        {
            const int lb = est_lg(big), q = a / lb, r = a % lb;
            int cand[32], nc = 0;
            if (r == 1)
            {
                if (q < 1) continue;
                for (i = 0; i < q - 1; i++) cand[nc++] = big;
                cand[nc++] = big / 2;
                cand[nc++] = 4;
            }
            else
            {
                for (i = 0; i < q; i++) cand[nc++] = big;
                if (r >= 2) cand[nc++] = 1 << r;
            }
            if (nc && est_prod(cand, nc) == (1LL << a))
            {
                if (nc < np) { np = nc; memcpy(pw, cand, sizeof(int) * (size_t)nc); }
                break;
            }
        }
    }
    k = 0;
    /* The odd stages come first. A chain with a prime above EST_FS_ODD_MAX keeps it out of
     * first place: the powers of two come first there. */
    if (no && (odd[0] <= EST_FS_ODD_MAX || odd[0] == 25))
    {
        for (i = 0; i < no; i++) c[k++] = odd[i];
        for (i = 0; i < np; i++) c[k++] = pw[i];
    }
    else
    {
        for (i = 0; i < np; i++) c[k++] = pw[i];
        for (i = 0; i < no; i++) c[k++] = odd[i];
    }
    if (close) c[k++] = close;
    //! Longer than the door takes, below its reach: one 25.
    if (k > maxst && k <= VFFT_IL2D_CHAIN_REACH && !one25 && maxst < VFFT_IL2D_CHAIN_REACH)
        return est_fs_col_chain25(N1, c, 1, maxst);
    return (k >= 1 && k <= maxst && est_prod(c, k) == N1) ? k : 0;
}
//! The same without a 25, for a child whose key has T threads.
static inline int est_fs_col_chain(long long N1, int *c, int T) { return est_fs_col_chain25(N1, c, 0, est_fs_cap(N1, T)); }
/*! The split N1 x N2 of the four-step. A power of two: 512 x 1024 at 2^19, and N1 = 4096 from
 *  2^20; threaded, N1 = N / 2048 up to 2^20, and then 4096. Any other N: both sides in
 *  [VFFT_K1FS_SIDE_MIN, VFFT_K1FS_SIDE_MAX], N1 with a column chain, and N2 not a length of
 *  the prime engine (il/rank1/k1_fourstep.h). On one thread: the longest row part N2 of at
 *  most EST_FS_ROW_MAX whose column chain has no radix above EST_FS_COL_RADIX_MAX.
 *  Otherwise, and threaded: the most balanced split; on a tie the larger N1 (threaded: the
 *  smaller). T is the thread count of the child, whose key decides the column chain
 *  (est_fs_col_chain); the split is the threaded one where T > 1. max is the last length:
 *  VFFT_K1FS_MAX_N, or VFFT_K1FS_INNER_MAX_N for an inner transform of Bluestein's method.
 *  Returns 0 when there is no split. */
static inline int est__fs_split_to(long long N, int T, long long max, int *N1, int *N2)
{
    const int threaded = T > 1;
    long long d, best = 0;
    int c[8], b1 = 0, b2 = 0, r1 = 0, r2 = 0;
    if (N < VFFT_K1FS_MIN_N || N > max) return 0;
    if (est_is_pow2(N))
    {
        if (N < (1LL << 19)) return 0;
        if (threaded) *N1 = N <= (1LL << 20) ? (int)(N / 2048) : 4096;
        else *N1 = N == (1LL << 19) ? 512 : 4096;
        *N2 = (int)(N / *N1);
        return 1;
    }
    for (d = VFFT_K1FS_SIDE_MIN; d <= VFFT_K1FS_SIDE_MAX; d++)
    {
        const long long e = N / d, hi = d > e ? d : e;
        int nst, i, big = 0;
        if (N % d || e < VFFT_K1FS_SIDE_MIN || e > VFFT_K1FS_SIDE_MAX) continue;
        if (!(nst = est_fs_col_chain(d, c, T)) || vfft_policy_prime_cell((int)e)) continue;
        for (i = 0; i < nst; i++)
            if (c[i] > big) big = c[i];
        if (!threaded && e <= EST_FS_ROW_MAX && big <= EST_FS_COL_RADIX_MAX && e > r2)
        {
            r1 = (int)d;
            r2 = (int)e;
        }
        if (!best || hi < best || (hi == best && (threaded ? d < b1 : d > b1)))
        {
            best = hi;
            b1 = (int)d;
            b2 = (int)e;
        }
    }
    //! One thread: the short row part.
    if (r2)
    {
        *N1 = r1;
        *N2 = r2;
        return 1;
    }
    if (!best) return 0;
    *N1 = b1;
    *N2 = b2;
    return 1;
}
/*! Tells whether nb bands share out evenly over T threads. A thread takes whole bands, so the
 *  pass lasts as long as the largest share, ceil(nb / T) bands, and the other threads wait. It
 *  is even where at most an eighth of the threads' time is lost; always on one thread. */
static inline int est__bands_even(long long nb, int T)
{
    return T < 2 || 8 * nb >= 7 * T * ((nb + T - 1) / T);
}
//! The same for a transform of its own, or an inner one of Rader's method.
static inline int est_fs_split(long long N, int T, int *N1, int *N2)
{
    return est__fs_split_to(N, T, VFFT_K1FS_MAX_N, N1, N2);
}
/*! fs_wl, the band width: the widest span w < N1 of a column stage with 16 w N2 <= L2 whose
 *  N1 / w bands share out evenly over T threads (est__bands_even). It is
 *  the L2 condition of a 2D plan (il/rank2/il2d_tier.h; vfft_policy_fits_l2_lanes in
 *  il/planning/policy_il.h) on the spans of the chain, which are the products of its
 *  last stages from stage 1 on (il/rank2/il2d_cols.h), with w >= 8
 *  (vfft_policy_il2d_band_ok in il/planning/policy_il.h). Returns 0
 *  when no span qualifies. */
static inline int est_fs_wl(const est_machine_t *m, const int *c, int nst, long long N1, long long N2, int T)
{
    long long L = N1, best = 0;
    int s;
    for (s = 0; s < nst; s++)
    {
        if (s >= 1 && L >= 8 && L < N1 && m->l2 > 0 && 16LL * L * N2 <= (long long)m->l2 && L > best &&
            est__bands_even(N1 / L, T))
            best = L;
        L /= c[s];
    }
    return (int)best;
}

//! The tokens of the row of a 1D complex plan.

//! Defined below.
static inline int est_c2c(const est_machine_t *m, long long N, int scr, int ip, int T, int tt, est_recipe_t *o,
                          char *why, size_t whylen);
/*! The four-step with a prime side: defined in il/estimate/estimate_nd_il.h, beside the Rader
 *  stage of the 2D estimate, which it uses. */
static inline int est_fs_route_prime(const est_machine_t *m, long long N, int T, est_recipe_t *o, char *why,
                                     size_t whylen);
//! Defined in the same file.
static inline int est__fs_child_prime(const est_machine_t *m, int N1, int N2, int T, char *fs, size_t cap,
                                      char *why, size_t whylen);
static inline int est__fs_prime_split(long long N, int T, int *a, int *b, int *j);

/*! Writes the tokens of the row of a 1D complex plan, in the order of vw2_oop_rec_k1_il
 *  (il/wisdom/wisdom2_oop_il.h), each name with the prefix pfx. */
static inline void est_c2c_tokens(est_sb_t *s, const est_recipe_t *r, const char *pfx)
{
    est_sb_add(s, "%seng=k1 %sil_route=%s", pfx, pfx, vw2_oop_il_name[r->k1_il_route]);
    if (r->il_R1 || r->il_R2) est_sb_add(s, " %sil_pair=%d.%d", pfx, r->il_R1, r->il_R2);
    if (r->k1_il_route == VFFT_K1_IL_CHAIN3)
        est_sb_add(s, " %sil_chain=%d.%d.%d", pfx, r->il_c3[0], r->il_c3[1], r->il_c3[2]);
    if (r->k1_il_route == VFFT_K1_IL_FLAT)
    {
        est_sb_add(s, " %sil_flat=", pfx);
        est_sb_chain(s, r->il_fl, r->il_fl_n);
        if (r->il_flf[0]) est_sb_add(s, " %sil_forms=%s", pfx, r->il_flf);
        if (r->il_tw > 0) est_sb_add(s, " %sil_tw=%d", pfx, r->il_tw);
        if (r->il_rd_n > 0)
        {
            est_sb_add(s, " %sil_rd=", pfx);
            est_sb_chain(s, r->il_rd, r->il_rd_n);
            est_sb_add(s, " %sil_rdw=%d", pfx, r->il_rdw);
        }
    }
    if (r->k1_il_route == VFFT_K1_IL_ZTT)
    {
        est_sb_add(s, " %sil_ztt=", pfx);
        est_sb_chain(s, r->il_zt, r->il_zt_n);
        if (r->il_tw > 0) est_sb_add(s, " %sil_tw=%d", pfx, r->il_tw);
    }
    if (r->k1_il_route == VFFT_K1_IL_ZCP)
    {
        est_sb_add(s, " %sil_zcp=", pfx);
        est_sb_chain(s, r->il_zc.chain, r->il_zc.nf);
        if (r->il_zc.line > 0) est_sb_add(s, " %sil_line=%d", pfx, r->il_zc.line);
        if (r->il_zc.tile > 0) est_sb_add(s, " %sil_tw=%d", pfx, r->il_zc.tile);
        if (r->il_zc.group > 0) est_sb_add(s, " %sil_group=%d", pfx, r->il_zc.group);
    }
    est_sb_add(s, " %sil_kv=%d", pfx, r->il_kv);
}
/*! Writes the tokens of the row dir=bwd (vw2_oop_rec_k1_bwd in il/wisdom/wisdom2_oop_il.h),
 *  with il_chain for a three-stage chain, as the
 *  planner adds it (il/planning/dp_planner_il.h). */
static inline void est_bwd_tokens(est_sb_t *s, const est_recipe_t *r, const char *pfx)
{
    est_sb_add(s, "%seng=k1 %sil_route=%s %sil_pair=%d.%d %sil_kv=%d", pfx, pfx, vw2_oop_il_name[r->k1_il_route],
               pfx, r->il_R1, r->il_R2, pfx, r->il_bkv);
    if (r->k1_il_route == VFFT_K1_IL_CHAIN3)
        est_sb_add(s, " %sil_chain=%d.%d.%d", pfx, r->il_c3[0], r->il_c3[1], r->il_c3[2]);
}

/*! The split of one thread when the data is larger than the L3: the rules above
 *  EST_FS_ODD_MAX; 16 N > L3, as vfft_policy_exceeds_l3 in common/policy/policy_cache.h. It
 *  applies when the split N1 x N2 of one thread is not the short row part, or when its row
 *  part is a multiple of 256 and a banded stage of a power of two exceeds
 *  EST_FS_BAND_RADIX_MAX. The new split has a row part whose plan is ZTURN-T, or ZCP from 1024
 *  points on (the row plan that est_fs_child writes: natural order, in place), and a column
 *  chain with at most one 25 that has a band. Among those: the fewest wide stages, then the fewest stages, then
 *  the longest row. The function replaces N1 and N2 and returns 1 (the column chain of the
 *  child then takes the 25); 0 leaves them. */
static inline int est_fs_far(const est_machine_t *m, long long N, int *N1, int *N2)
{
    int c[8], nst, i, big = 0, bcut = 99, bnst = 99, b1 = 0, b2 = 0;
    long long d;
    est_recipe_t row;
    char why[256];
    if (est_is_pow2(N) || (m->l3 > 0 && 16LL * N <= (long long)m->l3)) return 0;
    if ((nst = est_fs_col_chain(*N1, c, 1)))
    {
        const int wl = est_fs_wl(m, c, nst, *N1, *N2, 1);
        long long L = *N1;
        int bandbig = 0;
        for (i = 0; i < nst; i++)
        {
            if (c[i] > big) big = c[i];
            if (wl > 0 && L <= wl && est_is_pow2(c[i]) && c[i] > bandbig) bandbig = c[i];
            L /= c[i];
        }
        if (*N2 <= EST_FS_ROW_MAX && big <= EST_FS_COL_RADIX_MAX && (*N2 % 256 || bandbig <= EST_FS_BAND_RADIX_MAX))
            return 0;
    }
    for (d = VFFT_K1FS_SIDE_MIN; d <= VFFT_K1FS_SIDE_MAX; d++)
    {
        const long long e = N / d;
        long long L = d;
        int wl, cut = 0;
        if (N % d || e < VFFT_K1FS_SIDE_MIN || e > VFFT_K1FS_SIDE_MAX || e % 16 || vfft_policy_prime_cell((int)e)) continue;
        if (!(nst = est_fs_col_chain25(d, c, 1, est_fs_cap(d, 1)))) continue;
        if (est_c2c(m, e, 0, 1, 1, 1, &row, why, sizeof why) != 0) continue;
        if (row.k1_il_route != VFFT_K1_IL_ZTT && (row.k1_il_route != VFFT_K1_IL_ZCP || e < 1024)) continue;
        for (i = 0, big = 0; i < nst; i++)
            if (c[i] > big) big = c[i];
        if (big > EST_FS_COL_RADIX_MAX || !(wl = est_fs_wl(m, c, nst, d, e, 1))) continue;
        while (L != wl && cut < nst) L /= c[cut++];
        if (cut < bcut || (cut == bcut && (nst < bnst || (nst == bnst && e > b2))))
        {
            bcut = cut;
            bnst = nst;
            b1 = (int)d;
            b2 = (int)e;
        }
    }
    if (!b1) return 0;
    *N1 = b1;
    *N2 = b2;
    return 1;
}

//! The child of the four-step.

/*! Writes the 2D child of the four-step at N1 x N2 as the tokens of its 2D row: fs_chain,
 *  fs_wl, fs_tf = (fs_wl > 0) (il/rank2/il2d_tier.h), the switches fs_ro=0 fs_sw=0 fs_rbk=8
 *  fs_turn=0 fs_csk=0, and two choices that the 2D create would race when the row lacks them
 *  (see inside). At T > 1: fs_cmt=1, with fs_mtarm=1 fs_msw=128 when fs_wl = 0, and both 0
 *  otherwise. Then the row plan at N2 as fs_row_ tokens: the plan of this estimate for N2 in
 *  natural order, in place, on one thread, which is the key of the row plan
 *  (il/rank1/k1_fourstep.h). Then its backward companion as fs_row_bwd_ tokens, when the row
 *  plan is a pair or a three-stage chain with backward forms. c25: the column chain may hold
 *  one 25 (the split of est_fs_far). */
static inline int est__fs_child(const est_machine_t *m, int N1, int N2, int T, int c25, char *fs, size_t cap,
                                char *why, size_t whylen)
{
    est_recipe_t row;
    est_sb_t s;
    int c[8], nst, wl;
    nst = est_fs_col_chain25(N1, c, c25, est_fs_cap(N1, T));
    if (!nst) return est_refuse(why, whylen, "the four-step %dx%d has no column chain at %d", N1, N2, N1);
    wl = est_fs_wl(m, c, nst, N1, N2, 1);
    if (est_c2c(m, N2, 0, 1, 1, 1, &row, why, whylen) != 0) return -1;
    est_sb_init(&s, fs, cap);
    est_sb_add(&s, "fs_chain=");
    est_sb_chain(&s, c, nst);
    est_sb_add(&s, " fs_wl=%d fs_tf=%d fs_ro=0", wl, wl > 0);
    /* The two choices name the column chain fs_chain with the default kernels of the create,
     * in the tokens that a race records when that choice wins:
     *
     *   fs_blu=0   a chain with an odd radix is raced against a Bluestein column, unless the
     *              row holds the result; 0 says that the chain won (il/rank2/il2d_tier.h).
     *              A chain of a power of two is never raced against one
     *   fs_forms   a stage whose radix has several column forms has them raced, unless the
     *              row holds the forms. The forms are those of vfft_il2p_col_forms
     *              (il/rank1/il2p.h): for a complex column, radix 32 has b48 and b84, and
     *              every other radix has one form. The race names each stage by its first
     *              form: b48, b88 for radix 64, and - otherwise */
    {
        int i, odd = 0, multi = 0;
        for (i = 0; i < nst; i++)
        {
            if (c[i] & 1) odd = 1;
            if (c[i] == 32) multi = 1;
        }
        if (odd) est_sb_add(&s, " fs_blu=0");
        if (multi)
        {
            est_sb_add(&s, " fs_forms=");
            for (i = 0; i < nst; i++)
                est_sb_add(&s, "%s%s", i ? "." : "", c[i] == 32 ? "b48" : c[i] == 64 ? "b88" : "-");
        }
    }
    est_sb_add(&s, " fs_sw=0 fs_rbk=8 fs_turn=0 fs_csk=0");
    if (T > 1)
        est_sb_add(&s, " fs_cmt=1 fs_mtarm=%d fs_msw=%d", wl == 0, wl == 0 ? 128 : 0);
    est_sb_add(&s, " ");
    est_c2c_tokens(&s, &row, "fs_row_");
    if ((row.k1_il_route == VFFT_K1_IL_2P_PURE || row.k1_il_route == VFFT_K1_IL_CHAIN3) && row.il_bkv)
    {
        est_sb_add(&s, " ");
        est_bwd_tokens(&s, &row, "fs_row_bwd_");
    }
    if (s.len >= cap)
        return est_refuse(why, whylen, "the four-step %dx%d: its child's tokens pass %u bytes", N1, N2, (unsigned)cap);
    return 0;
}
//! The same without a 25.
static inline int est_fs_child(const est_machine_t *m, int N1, int N2, int T, char *fs, size_t cap,
                               char *why, size_t whylen)
{
    return est__fs_child(m, N1, N2, T, 0, fs, cap, why, whylen);
}
/*! The recipe of the four-step. il_pair is the split of one thread (the same in place; at
 *  T = 1 with data above the L3, that of est_fs_far), and il_kv = 0. At T > 1, il_mt is the
 *  N1 of the split at T, and the child is that of this split (il/rank1/k1_commit.h).
 *  il_mtsb = 8.64.8 for natural order when 16 N exceeds the L3, or no L3 is reported
 *  (vfft_policy_exceeds_l3), with N1 = 4096 and N2 % 16 == 0 (il/rank1/k1_fourstep.h);
 *  otherwise the row has none. */
static inline int est_fs_route(const est_machine_t *m, long long N, int scr, int T, est_recipe_t *o,
                               char *why, size_t whylen)
{
    int N1, N2, N1T, N2T, c25 = 0;
    if (!est_fs_split(N, 1, &N1, &N2)) return est_refuse(why, whylen, "N = %lld has no four-step split", N);
    if (T <= 1) c25 = est_fs_far(m, N, &N1, &N2);
    o->k1_il_route = VFFT_K1_IL_FS;
    o->il_R1 = N1;
    o->il_R2 = N2;
    o->il_kv = 0;
    if (T <= 1) return est__fs_child(m, N1, N2, 1, c25, o->fs, sizeof o->fs, why, whylen);
    if (!est_fs_split(N, T, &N1T, &N2T))
        return est_refuse(why, whylen, "N = %lld has no four-step split for the threaded plan", N);
    o->il_mt = N1T;
    if (!scr && (m->l3 <= 0 || 16LL * N > (long long)m->l3) && N1T == 4096 && N2T % 16 == 0)
    {
        o->il_zt[0] = 8; o->il_zt[1] = 64; o->il_zt[2] = 8;
        o->il_zt_n = 3;
    }
    return est_fs_child(m, N1T, N2T, T, o->fs, sizeof o->fs, why, whylen);
}

//! The prime engine.

//! An inner plan of a convolution: kind, shape as text, tile width; ztt = 1 for ZTURN-T.
typedef struct { char kind[8], shape[64]; int tw, ztt; } est_inner_t;

//! Fills an inner plan from a chain.
static inline void est_inner_set(est_inner_t *in, const char *kind, const int *c, int n, int tw, int ztt)
{
    est_sb_t s;
    snprintf(in->kind, sizeof in->kind, "%s", kind);
    est_sb_init(&s, in->shape, sizeof in->shape);
    est_sb_chain(&s, c, n);
    in->tw = tw;
    in->ztt = ztt;
}
/*! Tells whether an inner pair or three-stage chain holds a radix whose direct kernel spills;
 *  read from its shape. The shape of a four-step inner plan is its split,
 *  and holds no radices. */
static inline int est_inner_spills(const est_inner_t *in)
{
    int c[16], n, i;
    if (strcmp(in->kind, "2p") && strcmp(in->kind, "3p"))
        return 0;
    n = est_chain_read(in->shape, c, 16);
    for (i = 0; i < n; i++)
        if (est_radix_spills(c[i]))
            return 1;
    return 0;
}
/*! A four-step inner plan at M: the split and the child of the four-step at M, in scrambled
 *  order, out of place, on one thread (il/rank1/k1_commit.h). The child goes into fs.
 *  Returns 1 when found, 0 when there is none, and -1 when refused. */
static inline int est_inner_fs(const est_machine_t *m, long long M, est_inner_t *in, char *fs, size_t cap,
                               char *why, size_t whylen)
{
    int c[2];
    /* The four-step with a prime side: an inner length with a prime factor above the chain
     * radices, as N - 1 of Rader's method may be. The split of est__fs_prime_split is taken,
     * with the child that est__fs_child_prime writes. */
    if (vfft_k1fs_prime_composite((int)M) && vfft_k1fs_band_t((int)M, 1))
    {
        int a[VFFT_K1FS_MAX_SPLITS], b[VFFT_K1FS_MAX_SPLITS], j;
        if (!est__fs_prime_split(M, 1, a, b, &j)) return 0;
        if (est__fs_child_prime(m, a[j], b[j], 1, fs, cap, why, whylen) != 0) return -1;
        c[0] = a[j];
        c[1] = b[j];
        est_inner_set(in, "fs", c, 2, 0, 0);
        return 1;
    }
    if (!vfft_k1fs_inner_band((int)M) || !est__fs_split_to(M, 1, VFFT_K1FS_INNER_MAX_N, &c[0], &c[1])) return 0;
    if (est_fs_child(m, c[0], c[1], 1, fs, cap, why, whylen) != 0) return -1;
    est_inner_set(in, "fs", c, 2, 0, 0);
    return 1;
}
/*! An inner ZTURN-T at M, in scrambled order: the chain of a convolution at a power of two,
 *  and the chain of the odd range, without tiles, at a length of that range. */
static inline int est_inner_ztt(const est_machine_t *m, long long M, est_inner_t *in)
{
    int c[16], k, tw = 0;
    if (est_is_pow2(M) && M >= VFFT_POLICY_ZTT_MIN_N && M <= VFFT_ZTT_MAX_N)
        k = est_ztt_conv(m, est_lg(M), c, &tw);
    else if (M <= VFFT_ZTT_MAX_N && vfft_policy_ztt_odd_band((int)M))
        k = est_ztt_odd(M, 1, c);
    else
        return 0;
    if (!k || !est_ztt_ok(M, c, k, 1)) return 0;
    est_inner_set(in, "ztt", c, k, tw, 1);
    return 1;
}
/*! The inner plan of Rader's method at M = N - 1: a pair, when M <= 4096 has one; else
 *  ZTURN-T; else the default three-stage chain (vfft_il3p_default_chain in
 *  il/rank1/il2p.h; the prime engine has it up to 4096, il/rank1/k1_commit.h); else the
 *  four-step, where it exists; else the flat chain with a Rader stage, where a chain of M
 *  holds one (est_rader_flat_chain, in any form that the engine builds). The flat chain is
 *  the inner kind fd, in natural order (_ilprime_inner_from_desc in il/rank1/k1_commit.h);
 *  its Rader stage chooses its own inner chain.
 *
 *  Rader's method reaches the four-step here above the limit of ZTURN-T, and the flat chain
 *  only past the reach of Bluestein's method (est_prime_route). An M with small prime factors
 *  has no flat chain with a Rader stage, so the two meet only at an M with a prime factor above
 *  the chain radices, at N > 2^23, far past the L3. There the four-step comes first by rule,
 *  and no measurement of the two inner plans has set that order yet: the four-step crosses
 *  memory a fixed few times, with its columns and rows in the cache, where the flat chain
 *  crosses it once for each stage and its Rader stage runs a convolution of p - 1 points over
 *  its columns, and the races of the planner chose the four-step over that flat chain at the
 *  only three lengths where both were measured, whole transforms near 2^19, 2^20 and 2^21. The
 *  flat chain serves the lengths that the four-step cannot split. Bluestein's method asks here at a smooth M of its own (est_prime_route),
 *  which may be short; a smooth M has no flat chain with a Rader stage. Returns 1 when found,
 *  0 when there is none, and -1 when refused. */
static inline int est_rader_inner(const est_machine_t *m, long long M, est_inner_t *in, char *fs, size_t cap,
                                  char *why, size_t whylen)
{
    int c[VFFT_ILFD_MAX_K], k, r;
    if (M <= 4096 && est_inner_pair(M, &c[0], &c[1])) { est_inner_set(in, "2p", c, 2, 0, 0); return 1; }
    if (est_inner_ztt(m, M, in)) return 1;
    if (M <= 4096 && vfft_il3p_default_chain((int)M, &c[0], &c[1], &c[2])) { est_inner_set(in, "3p", c, 3, 0, 0); return 1; }
    if ((r = est_inner_fs(m, M, in, fs, cap, why, whylen)) != 0) return r;
    if ((k = est_rader_flat_chain(M, c, 0)) > 0) { est_inner_set(in, "fd", c, k, 0, 0); return 1; }
    return 0;
}
/*! Tells whether an inner plan exists at M = N - 1 for the second case of Rader's method: a
 *  pair or the default three-stage chain up to 4096, or a length of ZTURN-T. */
static inline int est_rader_inner_exists(long long M)
{
    int c[3];
    return (M <= 4096 && (est_inner_pair(M, &c[0], &c[1]) || vfft_il3p_default_chain((int)M, &c[0], &c[1], &c[2]))) ||
           est_ztt_len(M);
}
/*! The inner plan of Bluestein's method at M, the power of two that the policy names first
 *  (vfft_policy_ilprime_blue_m in il/planning/policy_il.h): below 256 the pair (4.32 at
 *  128); up to the limit of ZTURN-T, ZTURN-T with the chain of a convolution; above it,
 *  the four-step at M. */
static inline int est_blue_inner(const est_machine_t *m, long long M, est_inner_t *in, char *fs, size_t cap,
                                 char *why, size_t whylen)
{
    int c[2];
    if (M < 256)
    {
        if (!est_inner_pair(M, &c[0], &c[1])) return 0;
        est_inner_set(in, "2p", c, 2, 0, 0);
        return 1;
    }
    if (M <= VFFT_ZTT_MAX_N) return est_inner_ztt(m, M, in);
    return est_inner_fs(m, M, in, fs, cap, why, whylen);
}
/*! The threaded form of an inner plan (il/rank1/il_prime_mt.h, il/real/zrb_mt.h).
 *
 *  A four-step: form 1. It is built at the T of the plan and runs on the threads by itself;
 *  the form gives the threads the passes around it too. Those passes cross both work planes,
 *  which at the lengths of a four-step lie beyond the L2, so on one thread they would take as
 *  long as the transforms themselves.
 *
 *  ZTURN-T: serial while 16 Nc <= 2 L1d; else by tiles (2) when the inner plan has tiles, at
 *  least 2 in its length M; else by blocks (1). The prime engine passes the larger of N and
 *  its inner length M as Nc, because the inner transform is the work that the threads share:
 *  a Bluestein length whose N is within the bound, and whose M is not, gains from its
 *  threads, while an M within the bound loses with them.
 *
 *  No other inner plan has a threaded form. */
static inline int est_inner_mt(const est_machine_t *m, const est_inner_t *in, long long Nc, long long M, int T)
{
    if (T <= 1) return 0;
    if (!strcmp(in->kind, "fs")) return 1;
    if (!in->ztt || est_serial(m, Nc)) return 0;
    return (in->tw > 0 && M / in->tw >= 2) ? 2 : 1;
}
/*! The child at T of a four-step inner plan of the split shape "s1.s2": the inner plan of the
 *  prime engine, of a child by that engine, or of the real Bluestein. The create builds such
 *  an inner plan at the T of the plan that holds it, and reads the rows of its child under the
 *  keys of that T (_ilprime_create_banked in il/rank1/k1_commit.h; _zr2c_kid_build in
 *  il/real/zr2c_build.h; il/real/odd_build.h). So the row of T holds that child at T, as the
 *  row of T of a four-step plan does (est_fs_route): the child of the four-step with a prime
 *  side where s1 s2 has a prime factor above the chain radices, as on one thread
 *  (est_inner_fs), else that of the four-step. fs_t is empty at T < 2. Returns 0, or -1 with
 *  the reason. */
static inline int est_inner_fs_child_t(const est_machine_t *m, const char *shape, int T, char *fs_t, size_t cap,
                                       char *why, size_t whylen)
{
    int s1, s2;
    fs_t[0] = 0;
    if (T < 2)
        return 0;
    if (sscanf(shape, "%d.%d", &s1, &s2) != 2)
        return est_refuse(why, whylen, "the four-step inner %s is not a split", shape);
    return vfft_k1fs_prime_composite(s1 * s2) ? est__fs_child_prime(m, s1, s2, T, fs_t, cap, why, whylen)
                                              : est_fs_child(m, s1, s2, T, fs_t, cap, why, whylen);
}
/*! The longest prime, and the largest prime factor of N - 1, at which Rader's method is taken
 *  over an inner pair with a large odd radix (est_prime_route). Up to this length N - 1 is the
 *  product of two radices, and one pass on the large odd kernel costs less than the two
 *  transforms of Bluestein's method, which are more than twice as long. Above it the other
 *  radix is large too, or the inner plan has three stages, and Bluestein's method is the
 *  faster one. */
#define EST_RADER_PAIR_N 1024
#define EST_RADER_PAIR_PRIME 43
/*! The recipe of the prime engine. It also serves the Bluestein that the create builds
 *  without a race, for an N above the limit of ZTURN-T with small prime factors only and no
 *  split of the four-step (il/rank1/c2c_oop_create_il.h). Rader's method is taken when N is
 *  prime and one of these holds:
 *
 *   - N - 1 is a length of ZTURN-T in this build.
 *   - N <= L1d / 16, N - 1 has an inner plan, and the largest prime factor of N - 1 is at most
 *     23, or at most EST_RADER_PAIR_PRIME up to EST_RADER_PAIR_N points.
 *   - N - 1 is above the lengths of ZTURN-T and has a split of the four-step over the chain
 *     radices. Bluestein's method would run the same engine at more than twice the length; its
 *     chirp passes are cheaper than the gather and the scatter of Rader's method, but by less
 *     than the two transforms cost more.
 *   - N > 2^23, and N - 1 has a split of the four-step with a prime side. Below that length the
 *     four-step with a prime side is slower than Bluestein's method.
 *   - The M of Bluestein's method would exceed the limit of the inner plans (N > 2^24), and
 *     N - 1 has a flat chain with a Rader stage (_ilrd_chain_prime). Within the reach of
 *     Bluestein's method that flat chain is several times slower: it passes over all of N - 1
 *     at every stage, and its Rader stage has a prime of up to millions of points.
 *
 *  Otherwise Bluestein's method is taken, and refused when its M exceeds that limit: every
 *  M of Bluestein's method is at least 2N - 1. The row of the engine says il_route=prime
 *  il_kv=0; the row of the method holds the inner plan, which records no kernel forms. At
 *  T > 1, il_mt on the row of the engine is the threaded form of the inner plan. */
static inline int est_prime_route(const est_machine_t *m, long long N, int T, est_recipe_t *o, char *why,
                                  size_t whylen)
{
    est_inner_t in;
    int M = 0;
    int rader = 0, r, n1, n2;
    memset(&in, 0, sizeof in);
    if (vfft_policy_is_prime((int)N))
    {
        const long long Mr = N - 1;
        if (est_ztt_len(Mr)) rader = 1;
        else if (est_lpf(Mr) <= (N <= EST_RADER_PAIR_N ? EST_RADER_PAIR_PRIME : 23) && N <= m->l1d / 16 &&
                 est_rader_inner_exists(Mr))
            rader = 1;
        else if (Mr > VFFT_ZTT_MAX_N && est_fs_split(Mr, 1, &n1, &n2))
            rader = 1; //! an N - 1 that splits over the chain radices
        else if (2 * N - 1 > VFFT_K1FS_MAX_N && vfft_k1fs_prime_composite((int)Mr) && vfft_k1fs_band_t((int)Mr, 1))
            rader = 1; //! a long N - 1 that splits with a prime side
        else if (2 * N - 1 > VFFT_POLICY_INNER_MAX_N && _ilrd_chain_prime((int)Mr))
            rader = 1; //! past Bluestein's method: an N - 1 that holds a Rader stage
    }
    if (!rader && 2 * N - 1 > VFFT_POLICY_INNER_MAX_N)
        return est_refuse(why, whylen, "N = %lld %s; Bluestein's inner (at least 2N - 1 = %lld) passes %d", N,
                          vfft_policy_is_prime((int)N) ? "is prime and Rader has no inner at N - 1 within these rules"
                                                       : "is not prime, so Rader does not apply",
                          2 * N - 1, VFFT_POLICY_INNER_MAX_N);
    if (rader)
    {
        M = (int)(N - 1);
        r = est_rader_inner(m, M, &in, o->fs, sizeof o->fs, why, whylen);
        if (r < 0) return -1;
        if (r == 0) return est_refuse(why, whylen, "N = %lld: no inner for Rader at N - 1 = %d", N, M);
    }
    else
    {
        /* The length of Bluestein's method. Ms holds the power of two first, and then the
         * lengths of the policy with small prime factors, ascending. Among those that are at
         * most 0.9 of the power of two: the smallest whose inner plan is ZTURN-T. When none
         * is: the smallest of them, if it has an inner plan that holds no radix whose direct
         * kernel spills (est_inner_spills). Else the power of two.
         *
         * Why 0.9: the races of the planner choose such a length almost everywhere up to
         * that ratio, and never above it. Why ZTURN-T first: the smallest length may lack
         * the factor 16 that a length of ZTURN-T needs, and run a three-stage inner plan
         * (1031: 2100 = 4.21.25), where the next length has ZTURN-T (2160 = 4.15.9.4) and
         * is much faster. Why no spilling radix: an inner plan with a 21, 25 or 27 is slower
         * than the power of two, while a pair, or a three-stage chain of radices up to 16,
         * is faster than it. */
        int Ms[1 + VFFT_POLICY_ILPRIME_SMOOTH_M], nm, q;
        nm = vfft_policy_ilprime_blue_m((int)N, Ms, 1 + VFFT_POLICY_ILPRIME_SMOOTH_M);
        M = Ms[0];
        for (q = 1; q < nm && M == Ms[0]; q++)
            if (10LL * Ms[q] <= 9LL * Ms[0] && Ms[q] <= VFFT_POLICY_INNER_MAX_N && est_inner_ztt(m, Ms[q], &in))
                M = Ms[q];
        if (M == Ms[0] && nm > 1 && 10LL * Ms[1] <= 9LL * Ms[0] && Ms[1] <= VFFT_POLICY_INNER_MAX_N)
        {
            r = est_rader_inner(m, Ms[1], &in, o->fs, sizeof o->fs, why, whylen);
            if (r < 0) return -1;
            if (r == 1 && !est_inner_spills(&in)) M = Ms[1];
            else memset(&in, 0, sizeof in);
        }
        if (M != Ms[0])
            goto inner_done;
        if (M > VFFT_POLICY_INNER_MAX_N)
            return est_refuse(why, whylen, "N = %lld is prime and Rader has no inner at N - 1 within these rules; "
                              "Bluestein's inner (%d) passes %d", N, M, VFFT_POLICY_INNER_MAX_N);
        r = est_blue_inner(m, M, &in, o->fs, sizeof o->fs, why, whylen);
        if (r < 0) return -1;
        if (r == 0) return est_refuse(why, whylen, "N = %lld: no inner for Bluestein at %d", N, M);
    }
inner_done:
    o->k1_il_route = VFFT_K1_IL_PRIME;
    o->il_kv = 0;
    o->prime.method = rader ? 1 : 2;
    snprintf(o->prime.in_kind, sizeof o->prime.in_kind, "%s", in.kind);
    snprintf(o->prime.in_shape, sizeof o->prime.in_shape, "%s", in.shape);
    o->prime.in_tw = in.tw;
    o->il_mt = est_inner_mt(m, &in, M > N ? M : N, M, T);
    o->fs_t[0] = 0;
    //! A four-step inner plan of the row of T is built at T: its child at T.
    return strcmp(in.kind, "fs") ? 0 : est_inner_fs_child_t(m, in.shape, T, o->fs_t, sizeof o->fs_t, why, whylen);
}

//! The 1D complex transform.

/*! Tells whether the child of zr2c at n has the flat chain among its engines: the list of the
 *  policy (vfft_policy_pool) for the cell of the planner of one transform (vfft_il_dp_cell in
 *  il/planning/dp_planner_il.h), with which the real create plans that child. */
static inline int est__child_flat(long long n)
{
    vfft_cell_t cell;
    vfft_il_dp_cell((int)n, 0, 1, &cell);
    return vfft_policy_admits(&cell, VFFT_FAM_FLAT);
}

/*! The recipe of a power of two as a pair, 16 to 512 points: the split of est_pair_mid_pow2, with
 *  the kernel forms of both directions. Returns 0, or -1 with the reason. */
static inline int est__pair_pow2(long long N, est_recipe_t *o, char *why, size_t whylen)
{
    memset(o, 0, sizeof *o);
    o->k1_il_route = VFFT_K1_IL_2P_PURE;
    o->il_R1 = est_pair_mid_pow2(N);
    o->il_R2 = (int)(N / o->il_R1);
    if (!est_pair_legal(N, o->il_R1, o->il_R2))
        return est_refuse(why, whylen, "N = %lld: the pair %d.%d is not legal", N, o->il_R1, o->il_R2);
    o->il_kv = est_nib_fwd(o->il_R1, 0) | est_nib_fwd(o->il_R2, 1) << 4;
    o->il_bkv = est_nib_bwd(o->il_R1, 0) | est_nib_bwd(o->il_R2, 1) << 4;
    return 0;
}
/*! Tells whether ZCP runs a complex transform: a power of two in natural order that it has (vfft_zcp_band:
 *  a build without its kernels has none), and not the child of a real transform. */
static inline int est__zcp_serves(long long N, int scr, int child) { return !scr && !child && vfft_zcp_band(N); }

/*! Tells whether ZTURN-T is ahead of ZCP for one transform on tt threads: with one buffer, on four threads or
 *  more, at the length between two and five L1 data caches (8192 points with 32 or 48 KB), on a CPU where
 *  short pieces cost the threads time (vfft_cpu_short_runs). There ZCP gives each thread many short pieces
 *  of the array, or stays on one thread. */
static inline int est__ztt_ahead(const est_machine_t *m, long long N, int ip, int tt)
{
    return ip && tt >= 4 && !m->short_runs && 16 * N > 2LL * m->l1d && 16 * N < 5LL * m->l1d;
}

/*! The recipe of a 1D complex transform. The first test that holds decides the engine, and
 *  T > 1 adds its threaded form. scr: scrambled order. ip: in place. T: the thread count of
 *  the plan, which keys its row, sets the threaded form, and decides whether the four-step
 *  with a prime side serves the length (step 3). tt: the threads that run one transform: T,
 *  or 1 for a batch whose threads take whole transforms (est_batch_whole, est__batch_whole_zcp).
 *
 *  Where tt > 1, in natural order, two tests come before those of one thread, because the
 *  create makes its choice at T again (_k1_il_t_race in il/rank1/k1_commit.h): a length that
 *  the four-step with a prime side serves at T only takes it ahead of the flat chain with a
 *  Rader stage (step 3), and a length that runs threaded (est_serial) takes the flat chain
 *  before the pair and the three-stage chain, which have no threaded form (step 7).
 *
 *  Where tt = 1 the tests are those of one thread, with one exception: a length that the
 *  four-step serves at T only, and that has no flat chain with a Rader stage, takes the
 *  four-step at T rather than the prime engine over the whole length. That plan has no
 *  copies (est_c2c_copies), so its batch runs all the threads on each transform. Returns 0,
 *  or -1 with the reason in why.
 *
 *  child: the transform is the child of zr2c, at N/2 of a real transform. The real create
 *  plans that child through the planner of one transform (_zr2c_kid_race in
 *  il/real/zr2c_build.h), whose list of engines (vfft_policy_pool) has no limit of length and
 *  no test of vfft_policy_prime_cell_unservable; those two belong to the race of a complex
 *  request (vfft_policy_races). So above half of VFFT_K1FS_MAX_N the child of a length that
 *  does not split has the flat chain where that list holds it (est__child_flat):
 *  with the Rader stage of its prime factor above the radices first (est_rader_flat_chain in
 *  any form), or of the radices alone. A power of two above 2^24 has no engine in the list. */
static inline int est__c2c(const est_machine_t *m, long long N, int scr, int ip, int T, int tt, int child,
                           est_recipe_t *o, char *why, size_t whylen)
{
    int c[64], k, tw = 0, R1, R2, c3[3];
    memset(o, 0, sizeof *o);
    /* 1. The reach of the engines. Above 2^24 the four-step, the race and Bluestein's method
     * end (il/rank1/k1_fourstep_band.h, vfft_policy_races; VFFT_POLICY_INNER_MAX_N is the
     * limit of the inner transform, twice as long): a complex request is served there by the prime engine alone,
     * at a prime N, which the create builds without a race (il/rank1/c2c_oop_create_il.h). */
    if (N < 2 || (N > VFFT_K1FS_MAX_N && !child && !vfft_policy_is_prime((int)N)))
        return est_refuse(why, whylen, "N = %lld is outside 2..%d and is not prime", N, VFFT_K1FS_MAX_N);
    /* 1b. ZCP, at the powers of two in natural order. It takes less time than each engine below at
     * these lengths, in either placement, in a contiguous batch and on several threads, but for one
     * length on several threads in place, which goes on to ZTURN-T (est__ztt_ahead). The child
     * of a real transform keeps the engines below: the executors of zr2c are written for their
     * plans (il/real/zr2c.h). */
    if (est__zcp_serves(N, scr, child) && !est__ztt_ahead(m, N, ip, tt))
    {
        o->k1_il_route = VFFT_K1_IL_ZCP;
        o->il_mt = vfft_zcp_shape_of((int)N, tt, ip, m->short_runs, m->l1d, m->l2, &o->il_zc) > 1;
        return 0;
    }
    //! 2. The one-kernel transform, when N has no pair, or N <= 10.
    if (est_in(est_n1_list, EST_NELEM(est_n1_list), N) && !est_radix_spills((int)N) && (!est_pair_shape(N, &R1, &R2) || N <= 10))
    {
        o->k1_il_route = VFFT_K1_IL_MONO;
        o->il_kv = 0; //! form 0: the plain kernel
        return 0;
    }
    /* 3. A length of the prime engine (vfft_policy_prime_cell in il/planning/policy_il.h). A
     * composite one whose Bluestein inner plan exceeds the limit has no engine. */
    if (vfft_policy_prime_cell((int)N))
    {
        /* The flat chain with a Rader stage (est_rader_flat_chain), wherever the measuring
         * planner races the flat chain: up to the limit of its odd lengths, and above it
         * where the four-step exists (il/planning/policy_il.h: there a length that is not a
         * power of two races the four-step, the flat chain and the prime engine). Why: the
         * chain is one transform of N, with one pass over N for each stage and the
         * convolution of p - 1 of the Rader stage; Bluestein's method is two transforms of
         * M >= 2N - 1, with its chirp and its pointwise passes over M. The rule never
         * applies where the measuring planner refuses (vfft_policy_prime_cell_unservable),
         * so both planning methods serve the same lengths. rader is its number of stages,
         * or 0 where it does not apply. */
        const int rader =
            (!scr && (N <= VFFT_ZTT_MAX_N || (vfft_k1fs_band_t((int)N, 1) && !vfft_policy_prime_cell_unservable((int)N))))
                ? est_rader_flat_chain(N, c, 1)
                : 0;
        /* The four-step with a prime side, for a length that it serves at T threads only
         * (vfft_k1fs_prime_t_only, from VFFT_K1FS_PRIME_MIN_N to VFFT_K1FS_MIN_N): T, the
         * thread count of the plan, decides whether the length is in that class, and tt
         * decides the order. The split is offered at T because it is what scales with the
         * threads (il/rank1/k1_fourstep_band.h): its rows and its columns are independent
         * transforms that the threads share, and the prime stays inside one short side. The
         * engine of one thread there, the flat chain with a Rader stage, passes over all of N
         * at every stage, and its threaded forms share each stage among the threads; the
         * create measures both at T (_k1_il_t_race). So where one transform runs on the T
         * threads (tt > 1), the split comes first. Where each transform of a batch runs on
         * one thread (tt = 1), the flat chain with a Rader stage comes first, and the split
         * serves the lengths that have none. A split whose child cannot be written leaves the
         * tests below. */
        if (!scr && vfft_k1fs_prime_t_only((int)N, T) && (tt > 1 || !rader) &&
            est_fs_route_prime(m, N, T, o, why, whylen) == 0)
            return 0;
        if (rader > 0)
        {
            k = rader;
            goto flat_chain;
        }
        /* The four-step with a prime side above VFFT_K1FS_MIN_N, at any T. A composite that
         * splits takes the four-step with the prime on one side, where the Rader stage of the
         * flat chain does not serve it, and where the measuring planner chooses the engine
         * among the splits: the band of the four-step (vfft_k1fs_band_t) at the thread count
         * of that choice. It is much faster than Bluestein's method on the whole length, and
         * more so on several threads.
         *
         * Natural order chooses its engine at the T of the plan (_k1_il_t_race in
         * il/rank1/k1_commit.h; the lengths that the four-step serves at T only are the test
         * above). Scrambled order chooses it on one thread at every T: the create copies the
         * row of one thread to T and measures only the split of its four-step there, never
         * the engine (il/rank1/c2c_oop_create_il.h). So in scrambled order the band is that of
         * one thread: the four-step above VFFT_K1FS_MIN_N, the prime engine on the whole
         * length below it, at any T. The flat chain of scrambled order has no Rader stage, so
         * for such a length the four-step is its only engine besides the prime engine.
         *
         * A split whose child cannot be written leaves the prime engine on the whole length,
         * which is the next test. Above half of VFFT_POLICY_INNER_MAX_N that engine has no
         * Bluestein inner: for a transform of its own the four-step is then the only engine
         * of the length, and its reason is the reason of the refusal. The child of zr2c
         * takes the flat chain from half of VFFT_K1FS_MAX_N on (est__child_flat, below). */
        if (N > VFFT_K1FS_MIN_N && vfft_k1fs_prime_composite((int)N) && vfft_k1fs_band_t((int)N, scr ? 1 : T))
        {
            if (est_fs_route_prime(m, N, T, o, why, whylen) == 0)
                return 0;
            if (2 * N - 1 > VFFT_POLICY_INNER_MAX_N && !child)
                return -1;
        }
        if (2 * N - 1 > VFFT_K1FS_MAX_N && child && !scr && !vfft_policy_is_prime((int)N) && est__child_flat(N) &&
            (k = est_rader_flat_chain(N, c, 0)) > 0)
            goto flat_chain;
        if (vfft_policy_prime_cell_unservable((int)N))
        {
            return est_refuse(why, whylen, "N = %lld has a prime factor above %d and is not prime: its Bluestein "
                              "inner (2N - 1) passes %d", N, VFFT_POLICY_CHAIN_MAX_PRIME, VFFT_POLICY_INNER_MAX_N);
        }
        return est_prime_route(m, N, T, o, why, whylen);
    }
    /* 4. A power of two that ZCP does not take: scrambled order, the child of a real transform, or any
     * order in a build without its kernels. */
    if (est_is_pow2(N))
    {
        const int n = est_lg(N);
        //! 4a. Above the lengths of ZTURN-T: the four-step.
        if (N >= (1LL << 19)) return est_fs_route(m, N, scr, T, o, why, whylen);
        //! 4b. The pair (est_pair_mid_pow2).
        if (N < VFFT_POLICY_ZTT_MIN_N || (!scr && N >= 32 && N <= 512))
            return est__pair_pow2(N, o, why, whylen);
        //! 4c. ZTURN-T.
        if (scr) k = est_ztt_scr(m, n, c, &tw);
        else if (!ip) k = est_ztt_nat_oop_h(m, n, c, &tw, NULL);
        else k = est_ztt_nat_ip(m, n, c, &tw);
        if (!est_ztt_ok(N, c, k, scr) || !est_ztt_tile_ok(N, c, k, tw, scr))
            return est_refuse(why, whylen, "N = %lld: no ZTURN-T chain within the create's laws", N);
        goto ztt;
    }
    /* 5. The odd range of ZTURN-T, for this build and this order (il/planning/policy_il.h;
     * natural order has a range of its own, vfft_policy_ztt_odd_band_nat). */
    if (N <= VFFT_ZTT_MAX_N && (scr ? vfft_policy_ztt_odd_band((int)N) : vfft_policy_ztt_odd_band_nat((int)N)))
    {
        k = est_ztt_odd(N, scr, c);
        if (!k) return est_refuse(why, whylen, "N = %lld: no ZTURN-T chain of at most %d stages", N, VFFT_ZTT_MAX_NF);
        tw = 0;
        goto ztt;
    }
    //! 6. Above the limit of ZTURN-T.
    if (N > VFFT_ZTT_MAX_N)
    {
        /* The four-step, in either placement: in place it pays for a copy of the plane, and
         * is still faster than the flat chain. */
        if (vfft_k1fs_band((int)N) && est_fs_split(N, 1, &R1, &R2))
            return est_fs_route(m, N, scr, T, o, why, whylen);
        /* The Bluestein that the create builds without a race (il/rank1/c2c_oop_create_il.h).
         * Above half of VFFT_K1FS_MAX_N, the child of zr2c has the flat chain. */
        if (2 * N - 1 > VFFT_K1FS_MAX_N && child && !scr && est__child_flat(N) && (k = est_flat_chain(N, c)) > 0)
            goto flat_chain;
        if (2 * N - 1 > VFFT_POLICY_INNER_MAX_N)
            return est_refuse(why, whylen, "N = %lld has no four-step split (no divisor pair with both sides in "
                              "%d..%d) and its Bluestein inner (2N - 1) passes %d", N, VFFT_K1FS_SIDE_MIN,
                              VFFT_K1FS_SIDE_MAX, VFFT_POLICY_INNER_MAX_N);
        return est_prime_route(m, N, T, o, why, whylen);
    }
    /* 7. On several threads, where the transform runs threaded (est_serial), the flat chain.
     * The pair and the three-stage chain, the next tests, have no threaded form: on T
     * threads they run as on one, and the create's choice at T measures them that way
     * against the threaded forms of the others (_k1t_build in il/rank1/k1_commit.h). Their
     * passes on one core make the time of the whole transform, where the flat chain shares
     * each stage among the threads (il/rank1/il_flatdit_mt.h). In scrambled order the create
     * keeps the engine of one thread at T, and so does this test. */
    if (!scr && tt > 1 && !est_serial(m, N) && (k = est_flat_chain(N, c)) > 0)
        goto flat_chain;
    //! 8. A pair.
    if (est_pair_shape(N, &R1, &R2))
    {
        o->k1_il_route = VFFT_K1_IL_2P_PURE;
        o->il_R1 = R1;
        o->il_R2 = R2;
        o->il_kv = est_nib_fwd(R1, 0) | est_nib_fwd(R2, 1) << 4;
        o->il_bkv = est_nib_bwd(R1, 0) | est_nib_bwd(R2, 1) << 4;
        return 0;
    }
    /* 9. A three-stage chain. il_kv is A | B << 4 | first pass << 8. il_bkv holds the first
     * pass only: the backward form of a later stage is refused (il/rank1/il2p.h). il_pair is
     * (A B).R2, as the planner records it. */
    if (est_chain3_shape(N, c3))
    {
        o->k1_il_route = VFFT_K1_IL_CHAIN3;
        memcpy(o->il_c3, c3, sizeof o->il_c3);
        o->il_R1 = c3[1] * c3[2];
        o->il_R2 = c3[0];
        o->il_kv = est_nib_fwd(c3[1], 0) | est_nib_fwd(c3[2], 0) << 4 | est_nib_fwd(c3[0], 1) << 8;
        o->il_bkv = est_nib_bwd(c3[0], 1) << 8;
        return 0;
    }
    //! 10. The flat chain.
    k = est_flat_chain(N, c);
    if (!k) return est_refuse(why, whylen, "N = %lld: no flat chain of at most %d stages", N, VFFT_ILFD_MAX_K);
flat_chain:
    o->k1_il_route = VFFT_K1_IL_FLAT;
    memcpy(o->il_fl, c, sizeof(int) * (size_t)k);
    o->il_fl_n = k;
    est_flat_forms(k, scr, T > 1 && !est_serial(m, N), o->il_flf, sizeof o->il_flf);
    o->il_tw = est_flat_tw(m, N, c, k, T);
    o->il_kv = 0;
    if (T > 1 && !est_serial(m, N)) //! by tiles at the tile width, else by blocks
    {
        o->il_mt = o->il_tw ? 2 : 1;
        o->il_mt_tw = o->il_tw ? o->il_tw : 0;
    }
    return 0;
ztt:
    o->k1_il_route = VFFT_K1_IL_ZTT;
    memcpy(o->il_zt, c, sizeof(int) * (size_t)k);
    o->il_zt_n = k;
    o->il_tw = tw;
    o->il_kv = 0;
    /* By tiles at the tile width of one thread, when that gives at least 2 tiles; else by
     * blocks (il/rank1/ztt_mt.h). A chain without tiles (an N of 2^a times odd: the tile
     * widths of the planner are powers of two) takes the form by tiles at T, at the widest
     * span of a stage that the race at T offers (vfft_ztt_mt_tile_cands: the products of the
     * first radices in natural order, and of the last radices in scrambled order) and that
     * still gives every worker a whole tile (N / span >= T). Why the widest: a wider tile
     * keeps more stages inside one worker, and the data crosses between the cores less
     * often. Without such a span: by blocks. */
    if (T > 1 && !est_serial(m, N))
    {
        o->il_mt = (tw > 0 && N / tw >= 2) ? 2 : 1;
        o->il_mt_tw = o->il_mt == 2 ? tw : 0;
        if (tw == 0)
        {
            long long span = 1, best = 0;
            int q;
            for (q = 0; q < k - 1; q++)
            {
                span *= c[scr ? k - 1 - q : q];
                if (N / span < T)
                    break;
                if (est_ztt_tile_ok(N, c, k, span, scr))
                    best = span;
            }
            if (best > 0)
            {
                o->il_mt = 2;
                o->il_mt_tw = (int)best;
            }
        }
    }
    return 0;
}
//! The recipe of a 1D complex transform of its own (est__c2c, not the child of zr2c).
static inline int est_c2c(const est_machine_t *m, long long N, int scr, int ip, int T, int tt, est_recipe_t *o,
                          char *why, size_t whylen)
{
    return est__c2c(m, N, scr, ip, T, tt, 0, o, why, whylen);
}

//! A contiguous batch on T threads.

/* The two ways of a batch on T threads. The create can run K transforms on T threads in two
 * ways:
 *
 *   all threads on each transform   the plan of one transform at T, K times: the serial
 *                                   loop of the 1D wrapper; at rank 2 and 3, the loop of
 *                                   the queue
 *   whole transforms for a thread   each worker runs a copy of the plan for one thread:
 *                                   the slabs of the 1D wrapper; at rank 2 and 3, the
 *                                   queue
 *
 * Whole transforms are taken while one transform fits the L2 of a core divided by
 * EST_BATCH_L2_DIV (twice that size when K is above T), or the whole L2 when K is a multiple
 * of T. Why: a worker then runs its transforms through the L2 of its own core. Above that
 * size, one transform threaded over T cores keeps its pieces in T L2 caches. With K below T,
 * or not a multiple of it, workers are idle at the end, and fewer of them the larger K is.
 * A batch of fewer than EST_BATCH_FLOOR bytes in all keeps the first way, and its plan at T
 * runs on one thread at that size: handing out the transforms costs more than the work.
 * With this rule the estimate loses about as little against the faster way as the races of
 * the planner do. Bounds that scale with 8 / T, and a transform out of place counted twice,
 * change nothing, so the plain form is kept.
 *
 * A batch of ZCP has bounds of its own (est__batch_whole_zcp). */
#define EST_BATCH_FLOOR (16 << 10) //!< bytes: a smaller batch keeps all threads on each transform
#define EST_BATCH_L2_DIV 8         //!< the part of the L2 that one transform may fill: L2 / 8

/*! Returns 1 for whole transforms for each thread, for K transforms of `bytes` each (16 for a
 *  point) on T threads; 0 for all the threads on each transform in turn. */
static inline int est_batch_whole(const est_machine_t *m, size_t bytes, size_t K, int T)
{
    if (T < 2 || K < 2 || (double)K * (double)bytes < EST_BATCH_FLOOR || m->l2 <= 0)
        return 0;
    if (bytes <= (size_t)m->l2 / (K > (size_t)T ? EST_BATCH_L2_DIV / 2 : EST_BATCH_L2_DIV))
        return 1;
    return K % (size_t)T == 0 && bytes <= (size_t)m->l2;
}
/*! The floor of a batch of ZCP: half of the L1 cache. A batch that fills no more stays on one thread, in
 *  either way: a transform of it is too short for the threads (vfft_zcp_shape_of), and so is the batch. */
static inline int est__batch_small_zcp(const est_machine_t *m, size_t bytes, size_t K)
{
    return 2 * (double)K * (double)bytes <= (double)m->l1d;
}
/*! est_batch_whole for ZCP. On one thread it is faster than the other engines, so the threads gain less
 *  on one transform, and a worker takes longer ones whole: of up to half of the L2, or of the whole L2
 *  when K is a multiple of T. With K below T only K workers have one, and the bound is lower by the same
 *  factor. */
static inline int est__batch_whole_zcp(const est_machine_t *m, size_t bytes, size_t K, int T)
{
    const double workers = K < (size_t)T ? (double)K : (double)T;
    if (T < 2 || K < 2 || est__batch_small_zcp(m, bytes, K)) return 0;
    return 2 * (double)bytes * T <= workers * (double)m->l2 || (K % (size_t)T == 0 && (double)bytes <= (double)m->l2);
}
/*! Tells whether the create keeps copies of this plan for a contiguous batch on T > 1 threads
 *  (the clones of the wrapper in vfft.c, kept when _tc_inner_mt_safe holds). It keeps none
 *  of the four-step, whose 2D child threads on the pool and has no serial form to switch
 *  to. It keeps none of a plan of the prime engine whose four-step inner plan is built at
 *  T either (fs_t; _ilprime_inner_threads in il/rank1/il_prime.h): that has the same
 *  child. Such a batch runs all the threads on each transform in turn. */
static inline int est_c2c_copies(const est_recipe_t *rc)
{
    return rc->k1_il_route != VFFT_K1_IL_FS && !(rc->k1_il_route == VFFT_K1_IL_PRIME && rc->fs_t[0]);
}

/*! From the machine and the request to the recipe. Returns 0 with *out filled, or -1 with the
 *  reason in why (cut to whylen; why may be NULL when whylen is 0). Pure. Beside the lengths
 *  that est_c2c refuses, it refuses a transform other than VFFT_C2C, and a machine whose
 *  lane count is not that of this build. */
static inline int est_plan_1d(const est_machine_t *m, const est_request_t *rq, est_recipe_t *out, char *why,
                              size_t whylen)
{
    const size_t bytes = rq ? 16 * (size_t)rq->N : 0; //!< of one transform
    int T, whole, zcp;
    char dummy[1];
    if (!why || !whylen) { why = dummy; whylen = sizeof dummy; }
    why[0] = 0;
    if (!m || !rq || !out) return est_refuse(why, whylen, "no machine, request or recipe");
    memset(out, 0, sizeof *out);
    if (rq->transform != VFFT_C2C)
        return est_refuse(why, whylen, "transform %d: estimate plans the 1D complex transform (VFFT_C2C) only", rq->transform);
    if (m->lanes != VFFT_IL_VW)
        return est_refuse(why, whylen, "a machine of %d lanes: the formulas follow this build's %d", m->lanes, VFFT_IL_VW);
    if (m->l1d < 1024) return est_refuse(why, whylen, "an L1d of %ld bytes", m->l1d);
    if (rq->nthreads < 0) return est_refuse(why, whylen, "nthreads %d is negative", rq->nthreads);
    if (rq->order != VFFT_ORDER_NATURAL && rq->order != VFFT_ORDER_SCRAMBLED)
        return est_refuse(why, whylen, "order %d is neither natural nor scrambled", rq->order);
    if (rq->placement != VFFT_PLACEMENT_OUT && rq->placement != VFFT_PLACEMENT_IN)
        return est_refuse(why, whylen, "placement %d is neither out of place nor in place", rq->placement);
    T = rq->nthreads > 1 ? rq->nthreads : 1;
    /* A batch on T threads that hands whole transforms to the threads (est_batch_whole) runs
     * each transform on one thread, in the serial form of a copy of the plan (_tc_slab_role
     * in vfft.c), so its engine is chosen by the tests of one thread (tt = 1). A plan that
     * has no copies (est_c2c_copies) runs all the threads on each transform instead, and its
     * tcmt stays 0. */
    zcp = est__zcp_serves(rq->N, rq->order == VFFT_ORDER_SCRAMBLED, 0);
    whole = rq->howmany > 1 && T > 1 && (zcp ? est__batch_whole_zcp : est_batch_whole)(m, bytes, rq->howmany, T);
    if (est_c2c(m, rq->N, rq->order == VFFT_ORDER_SCRAMBLED, rq->placement == VFFT_PLACEMENT_IN, T, whole ? 1 : T, out,
                why, whylen) != 0)
        return -1;
    if (T == 1 && out->k1_il_route == VFFT_K1_IL_FLAT)
        est_rader_window(rq->N, out);
    /* A transform that ZCP keeps on one thread at T leaves the other threads idle in the first way. They
     * take whole transforms then, whatever their size, unless the whole batch is below the floor. */
    if (rq->howmany > 1 && T > 1 && est_c2c_copies(out))
        out->tcmt = whole || (zcp && !out->il_mt && !est__batch_small_zcp(m, bytes, rq->howmany));
    return 0;
}

//! The writer of the rows.

/*! Converts the child of a four-step to the tokens that a race records. The recipe writes
 *  the child as the older rows do: the tokens of the 2D row under fs_, its row plan under
 *  fs_row_, and the backward companion of that plan under fs_row_bwd_. A race records the
 *  row plan inside the 2D row, as rp_ tokens (il/wisdom/wisdom2_child.h; _k1fs_row_put_child
 *  in il/rank1/k1_fourstep.h): fs_rp_k1=<its key> fs_rp_1_<name>=... Without them, the 2D
 *  create adds them to the row at its end (il/rank2/il2d_tier.h; vfft_child_row_update in
 *  il/wisdom/wisdom2_child.h). So fs_row_X becomes fs_rp_1_X under the key of the row plan,
 *  and fs_row_bwd_X becomes fs_rp_2_X under the key of its backward companion (the keys of
 *  the child of the four-step, il/rank1/k1_fourstep.h). A text that has rp_ tokens already
 *  is copied as it is; with to_rp = 0 every text is. Returns 0, or -1 when a token is
 *  malformed or the text does not fit cap. */
static inline int est__fs_text(const char *in, int n1, int n2, int to_rp, char *out, size_t cap)
{
    char buf[4096], *sp = buf, *t, kr[192], kb[192];
    size_t off = 0, j;
    int has_row = 0, has_rp = 0, has_bwd = 0, pass, w;
    vw2_key_t k2, krow, kbwd;
    if (!in || strlen(in) >= sizeof buf)
        return -1;
    out[0] = 0;
    memcpy(buf, in, strlen(in) + 1);
    while ((t = vw2__tok(&sp)) != NULL)
    {
        if (!strchr(t, '=') || strncmp(t, "fs_", 3))
            return -1; //! every token of the child is name=value under fs_
        if (!strncmp(t, "fs_rp_", 6)) has_rp = 1;
        else if (!strncmp(t, "fs_row_bwd_", 11)) has_bwd = 1;
        else if (!strncmp(t, "fs_row_", 7)) has_row = 1;
    }
    if (!to_rp || has_rp || (!has_row && !has_bwd))
    {
        if (strlen(in) >= cap)
            return -1;
        memcpy(out, in, strlen(in) + 1);
        return 0;
    }
    if (!_k1fs_child_keys(n1, n2, 0, 1, &k2, &krow, &kbwd))
        return -1;
    vw2__key_format(&krow, kr, sizeof kr);
    vw2__key_format(&kbwd, kb, sizeof kb);
    for (j = 0; kr[j]; j++) if (kr[j] == ' ') kr[j] = ',';
    for (j = 0; kb[j]; j++) if (kb[j] == ' ') kb[j] = ',';
    /* Pass 0: the tokens of the 2D row itself. Pass 1: the row plan, with its key first.
     * Pass 2: the backward companion of the row plan. */
    for (pass = 0; pass < 3; pass++)
    {
        if (pass == 1 && has_row)
        {
            w = snprintf(out + off, cap - off, "%sfs_rp_k1=%s", off ? " " : "", kr);
            if (w < 0 || (size_t)w >= cap - off) return -1;
            off += (size_t)w;
        }
        if (pass == 2 && has_bwd)
        {
            w = snprintf(out + off, cap - off, "%sfs_rp_k%d=%s", off ? " " : "", has_row ? 2 : 1, kb);
            if (w < 0 || (size_t)w >= cap - off) return -1;
            off += (size_t)w;
        }
        memcpy(buf, in, strlen(in) + 1);
        sp = buf;
        while ((t = vw2__tok(&sp)) != NULL)
        {
            const int bwd = !strncmp(t, "fs_row_bwd_", 11), row = !bwd && !strncmp(t, "fs_row_", 7);
            if (pass == 0 && !bwd && !row)
                w = snprintf(out + off, cap - off, "%s%s", off ? " " : "", t);
            else if (pass == 1 && row)
                w = snprintf(out + off, cap - off, "%sfs_rp_1_%s", off ? " " : "", t + 7);
            else if (pass == 2 && bwd)
                w = snprintf(out + off, cap - off, "%sfs_rp_%d_%s", off ? " " : "", has_row ? 2 : 1, t + 11);
            else
                continue;
            if (w < 0 || (size_t)w >= cap - off) return -1;
            off += (size_t)w;
        }
    }
    return 0;
}
/*! Tells whether a text holds the 2D row: an fs_ token that is not one of the row plan. It is
 *  what _k1fs_row_has_child asks of a row (il/rank1/k1_fourstep.h). */
static inline int est__fs_has_child(const char *fs)
{
    const char *p = fs;
    while (p && *p)
    {
        while (*p == ' ') p++;
        if (!strncmp(p, "fs_", 3) && strncmp(p, "fs_row_", 7) && strchr(p, '='))
            return 1;
        p = strchr(p, ' ');
    }
    return 0;
}
/*! Puts the fs_ tokens on the row at key, with one vw2_update_field for each, as
 *  _k1fs_row_put_child puts them on a row (il/rank1/k1_fourstep.h). Returns 0, or -1. */
static inline int est__put_fs(vw2_store_t *st, const vw2_key_t *key, const char *fs)
{
    char buf[4096], *sp = buf, *t;
    if (strlen(fs) >= sizeof buf)
        return -1;
    memcpy(buf, fs, strlen(fs) + 1);
    while ((t = vw2__tok(&sp)) != NULL)
    {
        char *eq = strchr(t, '=');
        if (!eq)
            return -1;
        *eq = 0;
        if (vw2_update_field(st, key, t, eq + 1) != VW2_OK)
            return -1;
    }
    return 0;
}
//! Reads N1.N2 from the shape of a four-step inner plan (in_sh on the row of the method).
static inline int est__split_of(const char *shape, int *n1, int *n2)
{
    return sscanf(shape, "%d.%d", n1, n2) == 2 && *n1 >= 4 && *n2 >= 4;
}
/*! Checks the recipe itself before a row is written: an engine that the create builds from a
 *  row, with a shape that multiplies to n. For a three-stage chain, il_pair is (A B).R2, as
 *  a race records it (il/planning/dp_planner_il.h); it is filled in when the recipe leaves
 *  it 0. R1 and R2 receive the il_pair of the row. Returns 0, or -1 with the reason. */
static inline int est__c2c_shape(const est_recipe_t *rc, int n, int *R1, int *R2, char *why, size_t whylen)
{
    *R1 = rc->il_R1;
    *R2 = rc->il_R2;
    switch (rc->k1_il_route)
    {
    case VFFT_K1_IL_MONO:
        return 0;
    case VFFT_K1_IL_2P_PURE:
        if (*R1 < 3 || *R2 < 3 || (long)*R1 * *R2 != n)
            return est_refuse(why, whylen, "the pair %d.%d is not a split of %d with both radices >= 3", *R1, *R2, n);
        return 0;
    case VFFT_K1_IL_CHAIN3:
        if (rc->il_c3[0] <= 0 || rc->il_c3[1] <= 0 || rc->il_c3[2] <= 0 || est_prod(rc->il_c3, 3) != n)
            return est_refuse(why, whylen, "chain3 %d.%d.%d does not multiply to %d", rc->il_c3[0], rc->il_c3[1], rc->il_c3[2], n);
        if (!*R1 && !*R2)
        {
            *R2 = rc->il_c3[0];
            *R1 = n / rc->il_c3[0];
        }
        if (*R2 != rc->il_c3[0] || (long)*R1 * *R2 != n)
            return est_refuse(why, whylen, "chain3's il_pair %d.%d is not (A B).leaf of %d.%d.%d", *R1, *R2, rc->il_c3[0],
                              rc->il_c3[1], rc->il_c3[2]);
        return 0;
    case VFFT_K1_IL_FLAT:
        if (rc->il_fl_n < 2 || rc->il_fl_n > VFFT_ILFD_MAX_K || est_prod(rc->il_fl, rc->il_fl_n) != n)
            return est_refuse(why, whylen, "the flat chain of %d stages does not multiply to %d (2..%d stages)", rc->il_fl_n,
                              n, VFFT_ILFD_MAX_K);
        return 0;
    case VFFT_K1_IL_ZTT:
        if (rc->il_zt_n < 2 || rc->il_zt_n > VFFT_ZTT_MAX_NF || est_prod(rc->il_zt, rc->il_zt_n) != n)
            return est_refuse(why, whylen, "the ZTURN-T chain of %d stages does not multiply to %d (2..%d stages)",
                              rc->il_zt_n, n, VFFT_ZTT_MAX_NF);
        return 0;
    case VFFT_K1_IL_ZCP:
        //! A legal shape has all its kernels; a threaded one is legal alike at every thread count.
        if (!vfft_zcp_plan_legal(n, &rc->il_zc, rc->il_mt > 0 ? 2 : 1))
        {
            char z[96];
            return est_refuse(why, whylen, "the ZCP shape %s does not run %d points%s",
                              vfft_zcp_shape_text(&rc->il_zc, z, sizeof z), n, rc->il_mt > 0 ? " on several threads" : "");
        }
        return 0;
    case VFFT_K1_IL_FS:
        if (*R1 < 4 || *R2 < 4 || (long)*R1 * *R2 != n)
            return est_refuse(why, whylen, "the four-step split %dx%d is not a split of %d", *R1, *R2, n);
        return 0;
    case VFFT_K1_IL_PRIME:
        if ((rc->prime.method != 1 && rc->prime.method != 2) || !rc->prime.in_kind[0] || !rc->prime.in_shape[0])
            return est_refuse(why, whylen, "a prime recipe without its method and inner");
        return 0;
    default:
        return est_refuse(why, whylen, "route %d is not one the door replays", rc->k1_il_route);
    }
}
/*! The split of the child of a four-step: the split of one thread of the plan, or at T > 1
 *  the split at T, il_mt (the create stores the child under (il_mt, T); il/rank1/k1_commit.h).
 *  For a four-step inner plan of the prime engine: its shape. Returns 0 when the recipe
 *  has no four-step child. */
static inline int est__fs_split(const est_recipe_t *rc, int n, int T, int *n1, int *n2)
{
    if (rc->k1_il_route == VFFT_K1_IL_FS)
    {
        if (T > 1 && rc->il_mt >= 4 && n % rc->il_mt == 0) { *n1 = rc->il_mt; *n2 = n / rc->il_mt; }
        else { *n1 = rc->il_R1; *n2 = rc->il_R2; }
        return 1;
    }
    if (rc->k1_il_route == VFFT_K1_IL_PRIME && !strcmp(rc->prime.in_kind, "fs"))
        return est__split_of(rc->prime.in_shape, n1, n2);
    return 0;
}

/*! Writes the rows that a race would record for the request into st, through the writers of
 *  the store. The emit of the planner (vfft_il_dp_emit_wisdom in
 *  il/planning/dp_planner_il.h) is never used: it records the child of a four-step from the
 *  state of a race. The order: the row of the method of the prime engine (a key of its own,
 *  role=method) before the row of the engine; the row of the engine as the planner fills
 *  it, with il_kv always written (il_kv_raced = 1; without it the create races,
 *  il/rank1/c2c_oop_create_il.h); the threaded tokens of the row of T; the child of the
 *  four-step; the row dir=bwd. to_rp: 1 writes the child of the four-step as a race records
 *  it, and 0 as the recipe holds it. Returns 0, or -1 with the reason. */
static inline int est_put_rows(vw2_store_t *st, const est_recipe_t *rc, const est_request_t *rq, int to_rp, char *why,
                               size_t whylen)
{
    const int N = rq->N, T = rq->nthreads > 1 ? rq->nthreads : 1, ip = (rq->placement == VFFT_PLACEMENT_IN);
    const int scr = (rq->order == VFFT_ORDER_SCRAMBLED), route = rc->k1_il_route;
    char b[128], fsb[4096], fsbT[4096];
    int R1, R2, n1 = 0, n2 = 0;
    vfft_oop_il_entry_t e;
    const vw2_rec_t *r;
    vw2_key_t key;
    fsb[0] = 0;
    fsbT[0] = 0;
    if (rq->transform != VFFT_C2C)
        return est_refuse(why, whylen, "the row writer writes c2c rows only");
    if (est__c2c_shape(rc, N, &R1, &R2, why, whylen))
        return -1;
    if (est__fs_split(rc, N, T, &n1, &n2) && est__fs_text(rc->fs, n1, n2, to_rp, fsb, sizeof fsb))
        return est_refuse(why, whylen, "the four-step child's tokens do not parse");
    if (T > 1 && route == VFFT_K1_IL_PRIME && !strcmp(rc->prime.in_kind, "fs") &&
        est__fs_text(rc->fs_t, n1, n2, to_rp, fsbT, sizeof fsbT))
        return est_refuse(why, whylen, "the prime cell's four-step inner: its child's tokens at T do not parse");
    //! The row of the method: ord=scr place=ip role=method lay=il, on one thread.
    if (route == VFFT_K1_IL_PRIME)
    {
        if (vw2_prime_method_bank(st, N, rc->prime.method, rc->prime.in_kind, rc->prime.in_shape, rc->prime.in_tw) != VW2_OK)
            return est_refuse(why, whylen, "the prime method row was refused by its writer");
        //! The child of a four-step inner plan goes on the row of the method.
        if (!strcmp(rc->prime.in_kind, "fs"))
        {
            vw2_key_t pk;
            vw2__prime_method_key(N, &pk);
            if (!fsb[0] || est__put_fs(st, &pk, fsb))
                return est_refuse(why, whylen, "the prime cell's four-step inner has no child tokens");
        }
    }
    memset(&e, 0, sizeof e);
    e.N = N;
    e.K = 1;
    e.kind = VFFT_OOP_KIND_BAILEY2V;
    e.place_ip = ip;
    e.ord_scr = scr;
    e.nthreads = T > 1 ? T : 0;
    e.k1_il_route = route;
    e.il_R1 = R1;
    e.il_R2 = R2;
    if (route == VFFT_K1_IL_CHAIN3)
        memcpy(e.il_c3, rc->il_c3, sizeof e.il_c3);
    if (route == VFFT_K1_IL_FLAT)
    {
        memcpy(e.il_fl, rc->il_fl, sizeof e.il_fl);
        e.il_fl_n = rc->il_fl_n;
        memcpy(e.il_flf, rc->il_flf, sizeof e.il_flf);
        e.il_flf[sizeof e.il_flf - 1] = 0;
        e.il_tw = rc->il_tw;
        if (rc->il_rd_n > 0)
        {
            memcpy(e.il_rd, rc->il_rd, sizeof(int) * (size_t)rc->il_rd_n);
            e.il_rd_n = rc->il_rd_n;
            e.il_rdw = rc->il_rdw;
        }
    }
    if (route == VFFT_K1_IL_ZTT)
    {
        memcpy(e.il_zt, rc->il_zt, sizeof e.il_zt);
        e.il_zt_n = rc->il_zt_n;
        e.il_tw = rc->il_tw;
    }
    if (route == VFFT_K1_IL_ZCP)
        _zcp_to_row(&e, &rc->il_zc);
    e.il_kv = rc->il_kv;
    e.il_kv_raced = 1;
    if (vw2_oop_bank_k1_il(st, &e) != VW2_OK)
        return est_refuse(why, whylen, "the c2c row was refused by its writer (vw2_oop_rec_k1_il)");
    r = vw2__oop_k1_scan_pl(st, N, VW2_LAY_IL, scr, ip ? VW2_PL_IP : VW2_PL_OOP, T);
    if (!r)
        return est_refuse(why, whylen, "the c2c row is not the door's after banking (its key holds another row)");
    key = r->key;
    //! The threaded form on the row of T: the flat chain with its width, ZTURN-T, ZCP, the prime engine.
    if (T > 1 && (route == VFFT_K1_IL_FLAT || route == VFFT_K1_IL_ZTT || route == VFFT_K1_IL_ZCP ||
                  route == VFFT_K1_IL_PRIME))
    {
        snprintf(b, sizeof b, "%d", rc->il_mt);
        if (vw2_update_field(st, &key, "il_mt", b) != VW2_OK)
            goto tok;
        if (route == VFFT_K1_IL_FLAT)
        {
            snprintf(b, sizeof b, "%d", rc->il_mt_tw);
            if (vw2_update_field(st, &key, "il_mt_tw", b) != VW2_OK)
                goto tok;
        }
        /* The width of the form by tiles on the row of T: the width that the threaded form
         * of this recipe runs (the tile width of one thread, or the span that a chain without
         * tiles takes at T). A row with il_mt and no il_mt_tw would race
         * again (_ztt_mt_replay_or_race in il/rank1/k1_commit.h). */
        if (route == VFFT_K1_IL_ZTT)
        {
            snprintf(b, sizeof b, "%d", rc->il_mt == 2 ? rc->il_mt_tw : 0);
            if (vw2_update_field(st, &key, "il_mt_tw", b) != VW2_OK)
                goto tok;
        }
        /* The inner plan at T on the row of T. At T > 1 the create reads the inner plan from
         * the row of T, and never from the row of the method (_ilprime_create_banked in
         * il/rank1/k1_commit.h). It is the inner plan of the row of the method; a four-step
         * inner plan comes with its child at T (fs_t: the inner plan is built at T). */
        if (route == VFFT_K1_IL_PRIME)
        {
            if (vw2_update_field(st, &key, "il_prime", rc->prime.method == 1 ? "rader" : "bluestein") != VW2_OK ||
                vw2_update_field(st, &key, "il_prime_in", rc->prime.in_kind) != VW2_OK ||
                vw2_update_field(st, &key, "il_prime_sh", rc->prime.in_shape) != VW2_OK)
                goto tok;
            snprintf(b, sizeof b, "%d", rc->prime.in_tw);
            if (vw2_update_field(st, &key, "il_prime_tw", b) != VW2_OK)
                goto tok;
            if (!strcmp(rc->prime.in_kind, "fs") && (!fsbT[0] || est__put_fs(st, &key, fsbT)))
                return est_refuse(why, whylen, "the prime cell's four-step inner has no child tokens for its row at T");
        }
    }
    if (route == VFFT_K1_IL_FS)
    {
        //! The split at T, and the chain of the super-band form; il_mtsb=0 when there is none.
        if (T > 1)
        {
            est_sb_t s;
            snprintf(b, sizeof b, "%d", rc->il_mt);
            if (vw2_update_field(st, &key, "il_mt", b) != VW2_OK)
                goto tok;
            est_sb_init(&s, b, sizeof b);
            if (rc->il_zt_n >= 2) est_sb_chain(&s, rc->il_zt, rc->il_zt_n);
            else est_sb_add(&s, "0");
            if (s.len >= sizeof b || vw2_update_field(st, &key, "il_mtsb", b) != VW2_OK)
                goto tok;
        }
        else if (rc->il_kv == 1 && rc->il_zt_n >= 2)
        {
            //! One thread: the chain of the super-band form, beside il_pair.
            est_sb_t s;
            est_sb_init(&s, b, sizeof b);
            est_sb_chain(&s, rc->il_zt, rc->il_zt_n);
            if (s.len >= sizeof b || vw2_update_field(st, &key, "il_sb", b) != VW2_OK)
                goto tok;
        }
        if (!fsb[0] || est__put_fs(st, &key, fsb))
            return est_refuse(why, whylen, "the four-step row has no child tokens (fs_*): the door would race it "
                              "(k1_commit.h:1573-1577)");
    }
    //! The row dir=bwd, as the planner records it, in the placement of the request.
    if ((route == VFFT_K1_IL_2P_PURE || route == VFFT_K1_IL_CHAIN3) && rc->il_bkv)
    {
        vw2_rec_t br;
        const char *w2 = NULL;
        if (vw2_oop_rec_k1_bwd(&br, N, route, R1, R2, rc->il_bkv, 0.0, "race", &w2) != VW2_OK)
            return est_refuse(why, whylen, "the dir=bwd row was refused (%s)", w2 ? w2 : "?");
        br.key.pl = ip ? VW2_PL_IP : VW2_PL_OOP;
        if (route == VFFT_K1_IL_CHAIN3)
        {
            est_sb_t s;
            est_sb_init(&s, b, sizeof b);
            est_sb_chain(&s, rc->il_c3, 3);
            if (s.len >= sizeof b || vw2_rec_set(&br, 1, "il_chain", b) != VW2_OK)
            {
                vw2_rec_free(&br);
                goto tok;
            }
        }
        if (vw2_bank(st, &br) != VW2_OK)
        {
            vw2_rec_free(&br);
            return est_refuse(why, whylen, "the dir=bwd row was refused by the store");
        }
    }
    return 0;
tok:
    return est_refuse(why, whylen, "a recipe token was refused by the store's lexical rules (wisdom2.h:462-471)");
}

#endif // VFFT_IL_ESTIMATE_IL_H
