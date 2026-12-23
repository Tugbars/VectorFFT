/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/*!
 * @file real_estimate_il.h
 * @brief The estimate create of a 1D real transform (VFFT_FLAG_ESTIMATE with R2C or C2R, rank
 *        1, one transform): the row of the real create is written from formulas, and the
 *        create builds from it with nothing measured. Both directions are in this file.
 *
 * The create (il/real/real_create_il.h): an even N goes through _real_il_build
 * (il/real/zrp_build.h), and an odd N through _real_il_odd_build (il/real/odd_build.h). Each
 * reads its row first, and races only when the row is missing. The row is that of the
 * direction, t=r2c|c2r n=N q=1 ord=nat place=oop|ip [nthreads=T] (vw2_real_il_key in
 * il/wisdom/wisdom2_real_il.h). It holds eng=, and the tokens of the engine:
 * @verbatim
 *   zrm    nothing more
 *   zrp    pair= leaf=
 *   zttr   chain= tile= stk= [mt=]
 *   zr2c   route= [fold=], and the recipe of the complex child of N/2
 *   zfsr   split=, and the child of the four-step as fs_ tokens
 *   zrf    chain= msz= tile= [mt=]
 *   zrb    m= in= in_sh= in_tw= [mt=]
 * @endverbatim
 * The recipe (est_plan_real, est_real): the engine with its parameters, and the threaded
 * forms, by the rules that stand at the functions below. The complex child of zr2c is the
 * complex estimate at N/2 (est_c2c), so the rules of the complex estimate apply to it. The
 * rules of the threaded forms follow the rows that races record at 8 threads, and are used
 * at every T > 1. zfsr at T > 1 takes the split and the child of the threaded complex
 * four-step at N/2. The threaded form by levels of zrf is taken only where the library can
 * set it (est_real).
 *
 * At 8 lanes (an AVX-512 build) the pair, the real ZTURN-T and the row kernel are chosen by
 * the same rules, with the differences that the engines of 8 lanes ask for, each at its
 * rule below: a chain of the real ZTURN-T starts with an 8, the C2R powers of two take the
 * real ZTURN-T from 2048, and on one thread the real four-step starts at N = 524288. The
 * formulas follow the lane count of the build: a recipe for 8 lanes is planned by an
 * AVX-512 build only.
 *
 * The build (est_build_real) takes the steps of est_build_c2c. The trial build: the builders
 * of the real create run on one thread, on an empty store, and what they build is
 * destroyed; a nested four-step is checked by est__fs_preflight. The row goes into a store
 * that is held in memory (the real writers, vw2_real_il_bank_*). The create runs on that
 * row (est__replay and its checks). And the plan that was built is checked against the
 * recipe (est__check_plan_real): the engine, every threaded form that the recipe names,
 * and the entry of the executor (k1_go) in the direction of the transform, so that an
 * estimate plan is entered by the same jump as a measured one. An estimate create never
 * returns a plan for which something was measured.
 *
 * il/estimate/c2c_estimate_il.h includes this file after the lane-major file. It uses the
 * pieces of the files before it (est__replay, est__meter_read, est__fs_preflight,
 * est__fs_text, est__put_fs). The real creates and their builders are defined above:
 * vfft.c includes the files of il/real/ before vfft_api.h.
 */
#ifndef VFFT_IL_REAL_ESTIMATE_IL_H
#define VFFT_IL_REAL_ESTIMATE_IL_H


//! Facts of the real code.

#define EST_ZFSR_TB 16 //!< VFFT_ZFSR_TB (il/real/zfsr.h): 16 divides N1, 32 divides N2
/*! The lanes of the real engines: the pair, the real ZTURN-T and the row kernel run on the
 *  doubles of a vector of the build, 4 with AVX2 and 8 with AVX-512 (VFFT_ZTTR_VW in
 *  il/real/zttr.h; VFFT_ZRP_VW in il/real/zrp.h). */
#define EST_REAL_VW VFFT_ZTTR_VW

/*! The lengths of the one-kernel real transform: VFFT_IL_RN1_PAIR_RADICES, with 32 (rn1b48)
 *  and 64 (rn1b444); N <= VFFT_ZRM_MAX_N = 64 (il/real/zrm.h). The same with AVX-512. */
static const int est_rn1_list[] = { 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 19, 21,
                                    22, 23, 25, 26, 27, 29, 31, 32, 37, 41, 43, 47, 53, 59, 61, 64 };
/*! The radices of the real pair: the lists VFFT_IL_T2M, R2Z and T2H, which are the same with
 *  AVX2 and with AVX-512. */
static const int est_zrp_list[] = { 4, 6, 8, 10, 12, 16, 32, 64 };
//! The budgets of the tile width of the real flat chain (il/real/odd_build.h).
static const int est_zrf_budgets[] = { 64, 128, 256, 512, 1024, 2048 };

//! The recipe.

/*! The recipe of a real request: the engine; a complex recipe as the member c (the child of
 *  zr2c at N/2, in natural order, on one thread; the child of the split of zfsr, and that
 *  of a four-step inner plan of zrb, in c.fs); and the fields of the real engines. */
typedef struct est_real_recipe_s
{
    char eng[8];                      //!< [eng] zrm, zrp, zttr, zr2c, zfsr, zrf, zrb; "k1": complex
    /*! Complex: the recipe (est_plan_1d). zr2c: the child of N/2, in natural order, T = 1,
     *  field for field as vw2_zr2c_child_t (il/wisdom/wisdom2_real_il.h); c.il_mt is the
     *  threaded form of a child by the prime engine. zfsr, and zrb with a four-step inner
     *  plan: c.fs holds the child of the four-step. */
    est_recipe_t c;

    /* The real engines: one row for each (r2c or c2r, N, placement,
     * T), with ord=nat (il/wisdom/wisdom2_real_il.h). */
    struct { int R1, R2, form; } zrp; //!< [pair=R1.R2 leaf=n1t|r2z] form 0: A (n1t); 1: B (r2z)
    //! [chain= tile= stk= mt=] The chain of M = N/2, of 2 to 8 stages; stk = 3; mt 0: absent.
    struct { int chain[8], nf; size_t tile; int stk, mt; } zttr;
    /*! [route=child_oop_il|child_nat_ip fold=st|mt] route is the placement of the child: 0 out
     *  of place, 1 in place. fold_mt is written on a row of T > 1 only. */
    struct { int route, fold_mt; } zr2c;
    struct { int n1, n2; } zfsr;      //!< [split=n1xn2] the split of N/2; its child is in c.fs
    /*! [chain= msz= tile= mt=] Odd radices, ascending, 2 to 10 of them (il/real/zrf.h).
     *  nomsz = !msz. tile: the budget in complex values; 0: no tiles. mt 2: by levels, on a
     *  row of T > 1. */
    struct { int chain[10], K, nomsz, tile, mt; } zrf;
    /*! [m= in= in_sh= in_tw= mt=] The length of the convolution and its inner plan, written as
     *  on the row of the prime engine. The child of a four-step inner plan goes into
     *  c.fs. mt 0: serial. */
    struct { int M; char kind[8], shape[64]; int tw, mt; } zrb;
    /*! [tcmt] A contiguous batch on T threads for which the create builds copies
     *  (est__real_copies): on the row of the batch itself (eng=tcb, q=K, nthreads=T), 1 for
     *  whole transforms for each thread, and 0 for all the threads
     *  on each transform (est_batch_whole). */
    int tcmt;
} est_real_recipe_t;

//! The formulas: the engine, and the threads.

/*! Tells whether M = N/2 is a length of the real ZTURN-T (vfft_zttr_create in
 *  il/real/zttr.h): 2^a times a product of 15, 9, 7, 5 and 3. The run of the last stage,
 *  L = M / R_last, comes in whole pairs of vectors (L >= 2 VW and L % (2 VW) == 0), so 8 VW
 *  divides M: a >= 5 at 4 lanes, and a >= 6 at 8. And 32 <= M <= 262144. */
static inline int est_zttr_grammar(long long M)
{
    long long o;
    int i;
    if (M < 32 || M > VFFT_ZTT_MAX_N || est_v2(M) < (EST_REAL_VW == 8 ? 6 : 5)) return 0;
    o = M >> est_v2(M);
    for (i = 0; i < VFFT_ZTT_ODD_MIDS_N; i++)
        while (o % VFFT_ZTT_ODD_MIDS[i] == 0) o /= VFFT_ZTT_ODD_MIDS[i];
    return o == 1;
}
/*! Tells whether w is a tile width of the real ZTURN-T at M with the chain c, as the sweep of
 *  il/real/zrp_build.h tests it: w < M, w divides M, and R0 R1 divides w. */
static inline int est__zttr_tile_ok(long long M, const int *c, long long w)
{
    return w < M && M % w == 0 && w % ((long long)c[0] * c[1]) == 0;
}
/*! Tells whether a whole chain is one of the real ZTURN-T: the conditions of ZTURN-T in
 *  natural order (est_ztt_ok; at 8 lanes the first stage is 8), and those of its last stage:
 *  4 or 8, over a run M / R_last of whole pairs of vectors, at least
 *  2 VW points (vfft_zttr_create). */
static inline int est__zttr_legal(long long M, const int *c, int k)
{
    return k <= VFFT_ZTT_MAX_NF && est_ztt_ok(M, c, k, 0) && (c[k - 1] == 4 || c[k - 1] == 8) &&
           M / c[k - 1] >= 2 * EST_REAL_VW && (M / c[k - 1]) % (2 * EST_REAL_VW) == 0;
}
/*! The chain of the real ZTURN-T at M = 2^a times odd: the first stage of a power of two, the
 *  odd stages mids, the other stages of powers of two, and the last radix close.
 *  2^(a - lg close) goes as 8s; as one 4 and 8s; or as two 4s and 8s. At 8 lanes its first
 *  8 comes first, as ZTURN-T requires, and without an 8 there is no chain. Returns the
 *  stage count; 0 when no chain fits the conditions. */
static inline int est__zttr_odd(long long M, int a, const int *mids, int nm, int close, int *c)
{
    const int r = a - (close == 8 ? 3 : 2);
    int p2[16], np = 0, k = 0, i;
    if (r < 0) return 0;
    if (r % 3 == 0) { for (i = 0; i < r / 3; i++) p2[np++] = 8; }
    else if (r % 3 == 2) { p2[np++] = 4; for (i = 0; i < r / 3; i++) p2[np++] = 8; }
    else { if (r < 4) return 0; p2[np++] = 4; p2[np++] = 4; for (i = 0; i < (r - 4) / 3; i++) p2[np++] = 8; }
    if (EST_REAL_VW == 8)
    {
        for (i = 0; i < np && p2[i] != 8; i++) ;
        if (i == np) return 0;
        for (; i > 0; i--) p2[i] = p2[i - 1];
        p2[0] = 8;
    }
    if (!np || np + nm + 1 > 16) return 0;
    c[k++] = p2[0];
    for (i = 0; i < nm; i++) c[k++] = mids[i];
    for (i = 1; i < np; i++) c[k++] = p2[i];
    c[k++] = close;
    return est__zttr_legal(M, c, k) ? k : 0;
}
/*! The chain of the real ZTURN-T with the fewest stages at M = 2^a times odd: the odd part by
 *  its largest radices first, of 15, 9, 7, 5 and 3 (as the planner lists the odd lengths of
 *  ZTURN-T, il/planning/dp_planner_il.h); the power of two in the fewest stages; and a last
 *  radix of 8, or else of 4. Returns 0 when there is none. */
static inline int est_zttr_fewest(long long M, int *c)
{
    int mids[16], nm = 0, a = est_v2(M), i, k, close;
    long long o = M >> a;
    for (i = 0; i < VFFT_ZTT_ODD_MIDS_N; i++)
        while (o % VFFT_ZTT_ODD_MIDS[i] == 0 && nm < 16) { mids[nm++] = VFFT_ZTT_ODD_MIDS[i]; o /= VFFT_ZTT_ODD_MIDS[i]; }
    if (o != 1 || !nm) return 0;
    for (close = 8; close >= 4; close -= 4)
        if ((k = est__zttr_odd(M, a, mids, nm, close, c)) > 0)
            return k;
    return 0;
}
/*! The chain of the real ZTURN-T at M = N/2, and its tile width. A power of two: for C2R, a 4,
 *  then 8s, then 4s; for R2C, an 8, the 4s, then 8s, and a last 4 (when no 4 is needed, two
 *  8s become three 4s). M = 2^a times odd: the first stage of a power of two, the odd primes
 *  7, 5 and 3, the other stages of powers of two, and a last 4. The real ZTURN-T has at
 *  most VFFT_ZTT_MAX_NF stages; a chain with more is replaced by the chain with the fewest
 *  stages (est_zttr_fewest). Without that, such a length would have no chain and would
 *  fall to zr2c, whose child runs on one thread, which is much slower on several threads.
 *  The tile: none below M = 4096; else the first of 2048, 3072, 1024 and 512 that is
 *  allowed. The chain is checked by est__zttr_legal. Returns the stage count; 0 when there
 *  is none.
 *
 *  At 8 lanes the first stage is 8. The R2C chain of a power of two starts with 8 as it is.
 *  The C2R chain cannot start with its 4: it is two 8s, the 4s that are needed, and then
 *  the other 8s, which is the chain that the races choose most often there. M = 2^a times
 *  odd: the stages of est__zttr_odd, with its first 8 in first place. */
static inline int est_zttr_chain(long long N, int c2r, int *c, size_t *tile)
{
    const long long M = N / 2;
    const int a = est_v2(M);
    long long o = M >> a;
    int k = 0, e, f, i;
    static const int widths[4] = { 2048, 3072, 1024, 512 };
    if (o == 1)
    {
        est_mincounts(a, &e, &f);
        //! 8 lanes, C2R: two 8s, the 4s that are needed, and then the other 8s.
        if (EST_REAL_VW == 8 && c2r)
        {
            if (e < 1) return 0;
            c[k++] = 8;
            if (e >= 2) c[k++] = 8;
            for (i = 0; i < f; i++) c[k++] = 4;
            for (i = 0; i < e - 2; i++) c[k++] = 8;
        }
        else
        {
            if (f == 0 && e >= 2) { e -= 2; f += 3; }
            if (f < 1 || (!c2r && e < 1)) return 0;
            if (c2r)
            {
                c[k++] = 4;
                for (i = 0; i < e; i++) c[k++] = 8;
                for (i = 0; i < f - 1; i++) c[k++] = 4;
            }
            else
            {
                c[k++] = 8;
                for (i = 0; i < f - 1; i++) c[k++] = 4;
                for (i = 0; i < e - 1; i++) c[k++] = 8;
                c[k++] = 4;
            }
        }
    }
    else
    {
        int mids[16], nm = 0;
        static const int op[3] = { 7, 5, 3 };
        for (i = 0; i < 3; i++)
            while (o % op[i] == 0 && nm < 16) { mids[nm++] = op[i]; o /= op[i]; }
        if (o != 1) return 0;
        if (!(k = est__zttr_odd(M, a, mids, nm, 4, c)))
            k = est_zttr_fewest(M, c);
    }
    if (!est__zttr_legal(M, c, k)) return 0;
    *tile = 0;
    if (M >= 4096)
        for (i = 0; i < 4; i++)
            if (est__zttr_tile_ok(M, c, widths[i]))
            {
                *tile = (size_t)widths[i];
                break;
            }
    return k;
}
/*! Orders the chain of the real ZTURN-T for the threaded form by tiles (il/real/zttr_mt.h). A
 *  tile has to hold the first two stages (R0 R1 divides w), so the stages of powers of two
 *  come first, ascending, then the odd stages, with the largest stage of a power of two in
 *  last place. The tile is the widest of 512, 1024, 2048 and 3072 that is allowed, and
 *  whose data, 16 w bytes, fits half of the L1 data cache (1024 at 48 and at 32 KiB). At a
 *  power of two that is the chain in ascending order; with that tile it is faster than the
 *  order of one thread. Rewrites c and *tile, and returns the stage count; 0 when no tile
 *  is allowed in that order, and then the chain of one thread stays. */
static inline int est_zttr_mt_order(const est_machine_t *m, long long M, int *c, int k, size_t *tile)
{
    static const int widths[4] = { 3072, 2048, 1024, 512 };
    int d[VFFT_ZTT_MAX_NF], p[VFFT_ZTT_MAX_NF], np = 0, n = 0, i;
    for (i = 0; i < k; i++)
        if (c[i] == 4 || c[i] == 8) p[np++] = c[i];
    if (np < 2 || k > VFFT_ZTT_MAX_NF) return 0;
    est_sort_asc(p, np);
    for (i = 0; i < np - 1; i++) d[n++] = p[i];
    for (i = 0; i < k; i++)
        if (c[i] != 4 && c[i] != 8) d[n++] = c[i];
    d[n++] = p[np - 1];
    if (!est__zttr_legal(M, d, n)) return 0;
    for (i = 0; i < 4; i++)
        if (16LL * widths[i] <= m->l1d / 2 && est__zttr_tile_ok(M, d, widths[i]))
        {
            memcpy(c, d, sizeof(int) * (size_t)n);
            *tile = (size_t)widths[i];
            return n;
        }
    return 0;
}
/*! The chain of the real flat chain: the prime factors, with each two 3s as one 9, ascending;
 *  2 to 10 stages (il/real/zrf.h), with the merges of est_merge10 above 10 stages, sorted
 *  again (29296875 = 3.5.5.5.5.5.5.5.5.25). Then the largest radix up to 9 comes first, and
 *  the rest stays ascending. The races of the planner start with 9 or 7 (3375 as 9.5.3.5.5,
 *  105 as 7.3.5); a larger first radix (23 at 1035), and the descending order, are slower.
 *  Returns 0 when there is no chain. */
static inline int est_zrf_chain(long long N, int *c)
{
    int k = est_odd_stages(N, c), b = -1, i;
    if (k < 2) return 0;
    est_sort_asc(c, k);
    if (k > VFFT_ILFD_MAX_K)
    {
        est_sort_desc(c, k);
        k = est_merge10(c, k);
        if (k < 2) return 0;
        est_sort_asc(c, k);
    }
    for (i = 0; i < k; i++)
        if (c[i] <= 9) b = i; //! ascending: the last radix up to 9 is the largest of them
    if (b > 0)
    {
        const int lead = c[b];
        for (i = b; i > 0; i--) c[i] = c[i - 1];
        c[0] = lead;
    }
    return k;
}
/*! The inner plan of the real Bluestein at M. Below 2048: a pair, or else the default
 *  three-stage chain. Otherwise as for the prime engine: a power of two takes the inner plan
 *  of Bluestein's method (ZTURN-T with the chain of a convolution up to 262144, the
 *  four-step above); any other M takes the chain of ZTURN-T of the odd range where it has
 *  one, or else the four-step where that exists. Returns 1 when found, 0 when there is
 *  none, and -1 when refused. */
static inline int est_zrb_inner(const est_machine_t *m, long long M, est_inner_t *in, char *fs, size_t cap,
                                char *why, size_t whylen)
{
    int c[3];
    if (M < 2048)
    {
        if (est_inner_pair(M, &c[0], &c[1])) { est_inner_set(in, "2p", c, 2, 0, 0); return 1; }
        if (vfft_il3p_default_chain((int)M, &c[0], &c[1], &c[2])) { est_inner_set(in, "3p", c, 3, 0, 0); return 1; }
        return 0;
    }
    if (est_is_pow2(M)) return est_blue_inner(m, M, in, fs, cap, why, whylen);
    if (est_inner_ztt(m, M, in)) return 1;
    return est_inner_fs(m, M, in, fs, cap, why, whylen);
}
/*! The length M of the real Bluestein: the smallest 2^a q, with q of 1, 3, 5, 7, 9 and 15,
 *  that is at least N + (N - 1)/2 (vfft_zrb_min_m in il/real/zrb.h) and for which an inner
 *  plan can be built. The candidates are those of the code (il/real/odd_build.h): 2^a q
 *  with a >= 2, a power of two of at least 16, up to 2^25, the last length of an inner
 *  transform (VFFT_K1FS_INNER_MAX_N). Fills the recipe; returns 0, or
 *  -1 with the reason. */
static inline int est_zrb(const est_machine_t *m, long long N, est_real_recipe_t *o, char *why, size_t whylen)
{
    static const int q[6] = { 1, 3, 5, 7, 9, 15 };
    const long long mn = N + (N - 1) / 2;
    long long cand[200], M;
    int nc = 0, i, j, a, r;
    for (i = 0; i < 6; i++)
        for (a = 2; a <= 25; a++)
        {
            M = (long long)q[i] << a;
            if (M > VFFT_K1FS_INNER_MAX_N) break;
            if (M >= mn && (q[i] != 1 || M >= 16) && nc < 200) cand[nc++] = M;
        }
    for (i = 1; i < nc; i++)
        for (j = i; j > 0 && cand[j] < cand[j - 1]; j--) { const long long x = cand[j]; cand[j] = cand[j - 1]; cand[j - 1] = x; }
    /* A three-stage inner plan is passed over for the next length whose inner plan is a pair or
     * ZTURN-T, which is the faster one even at the larger length (1009: 2048 with ZTURN-T,
     * and not 1536 with a three-stage chain). A three-stage inner plan is taken only when no
     * other length has an inner plan. */
    for (j = 0; j < 2; j++)
        for (i = 0; i < nc; i++)
        {
            est_inner_t in;
            memset(&in, 0, sizeof in);
            o->c.fs[0] = 0;
            r = est_zrb_inner(m, cand[i], &in, o->c.fs, sizeof o->c.fs, why, whylen);
            if (r < 0) return -1;
            if (r == 0 || (j == 0 && !strcmp(in.kind, "3p"))) continue;
            snprintf(o->eng, sizeof o->eng, "zrb");
            o->zrb.M = (int)cand[i];
            snprintf(o->zrb.kind, sizeof o->zrb.kind, "%s", in.kind);
            snprintf(o->zrb.shape, sizeof o->zrb.shape, "%s", in.shape);
            o->zrb.tw = in.tw;
            o->zrb.mt = 0; //! the threaded form is set in est_real
            return 0;
        }
    return est_refuse(why, whylen, "real N = %lld: no zrb length up to 2^25 has an inner (sketch 6)", N);
}

//! Defined below.
static inline int est__real_zr2c(const est_machine_t *m, long long N, int c2r, int ip, int T, est_real_recipe_t *o,
                                 char *why, size_t whylen);

/*! Completes a real recipe as the plan of one transform at T, as the create builds that plan.
 *  The create builds the real plan at the T of the request; the batch wrapper (vfft.c) builds
 *  the plan of one transform of a contiguous batch at the T of the batch, and the row batch of
 *  a 2D real plan is such a batch. A plan at T builds a four-step inner plan at its T, with the
 *  child of that inner plan from the row under the keys of T: the inner plan of a child by the
 *  prime engine (_zr2c_kid_build in il/real/zr2c_build.h) and that of the real Bluestein
 *  (_zrb_sweep and _real_il_odd_build in il/real/odd_build.h). So the row of T holds that
 *  child at T (fs_t, by est_inner_fs_child_t, the rule of the complex prime engine). The
 *  threaded form of the child of zr2c stays that of the recipe. est_real ends with this step
 *  for both engines, so every recipe that it gives at T, whoever asks for it, is the plan that
 *  the create builds at T. fs_t is empty when no child at T is written. Returns 0, or -1 with
 *  the reason. */
static inline int est__real_at_T(const est_machine_t *m, est_real_recipe_t *o, int T, char *why, size_t whylen)
{
    const char *shape = NULL;
    o->c.fs_t[0] = 0;
    if (!strcmp(o->eng, "zr2c") && o->c.k1_il_route == VFFT_K1_IL_PRIME && !strcmp(o->c.prime.in_kind, "fs"))
        shape = o->c.prime.in_shape;
    else if (!strcmp(o->eng, "zrb") && !strcmp(o->zrb.kind, "fs"))
        shape = o->zrb.shape;
    return shape ? est_inner_fs_child_t(m, shape, T, o->c.fs_t, sizeof o->c.fs_t, why, whylen) : 0;
}

/*! The recipe of a 1D real transform. The create chooses its engines by the parity of N
 *  (il/real/real_create_il.h); an even N is planned as the complex N/2. c2r: the direction.
 *  ip: in place. T: the thread count. Returns 0, or -1 with the reason. */
static inline int est_real(const est_machine_t *m, long long N, int c2r, int ip, int T, est_real_recipe_t *o,
                           char *why, size_t whylen)
{
    int c[32], k, i;
    memset(o, 0, sizeof *o);
    if (N < 2) return est_refuse(why, whylen, "real N = %lld < 2 (sketch 6: the odd door admits N >= 3, odd_build.h:50-54)", N);
    //! An odd N.
    if (N % 2)
    {
        if (est_in(est_rn1_list, EST_NELEM(est_rn1_list), N) && (N <= 17 || vfft_policy_is_prime((int)N)))
        {
            snprintf(o->eng, sizeof o->eng, "zrm");
            return 0;
        }
        //! The real Bluestein; refused above the last 1D length, and when (3N - 1)/2 exceeds 2^25, as in _zrb_ok.
        if (vfft_policy_prime_cell((int)N))
        {
            if (N > VFFT_K1FS_MAX_N || (3 * N - 1) / 2 > VFFT_K1FS_INNER_MAX_N)
                return est_refuse(why, whylen, "real N = %lld: an odd length above 16777216, the last length of the real Bluestein (sketch 6)", N);
            if (est_zrb(m, N, o, why, whylen)) return -1;
            /* The threaded form: the rule of the complex prime engine, with the bound read at
             * the length M of the convolution (est_inner_mt). An inner ZTURN-T without tiles
             * (of the odd range) takes the first of the tile widths 1024, 2048 and 512 that is
             * allowed, so that it runs by tiles, which is the faster form. */
            if (T > 1)
            {
                static const int tiles[3] = { 1024, 2048, 512 };
                est_inner_t in;
                int zc[16], t;
                memset(&in, 0, sizeof in);
                snprintf(in.kind, sizeof in.kind, "%s", o->zrb.kind);
                in.ztt = !strcmp(in.kind, "ztt");
                if (in.ztt && !est_serial(m, o->zrb.M))
                {
                    //! The chain of the inner plan, read from its shape.
                    const int nz = est_chain_read(o->zrb.shape, zc, 16);
                    for (t = 0; t < 3 && !o->zrb.tw; t++)
                        if (o->zrb.M / tiles[t] >= 2 && est_ztt_tile_ok(o->zrb.M, zc, nz, tiles[t], 1))
                            o->zrb.tw = tiles[t];
                }
                in.tw = o->zrb.tw;
                o->zrb.mt = est_inner_mt(m, &in, o->zrb.M, o->zrb.M, T);
            }
            return est__real_at_T(m, o, T, why, whylen);
        }
        k = est_zrf_chain(N, c);
        if (!k) return est_refuse(why, whylen, "real N = %lld: no zrf chain of 2..10 stages (sketch 6)", N);
        snprintf(o->eng, sizeof o->eng, "zrf");
        memcpy(o->zrf.chain, c, sizeof(int) * (size_t)k);
        o->zrf.K = k;
        //! The kernel form msz is off (msz=0 on the row) when a middle stage is 3, 5, 7, 9 or 15.
        o->zrf.nomsz = 0;
        for (i = 1; i < k - 1; i++)
            if (c[i] == 3 || c[i] == 5 || c[i] == 7 || c[i] == 9 || c[i] == 15) o->zrf.nomsz = 1;
        //! The tile: none while 8N <= L1d; else the widest budget b with 16 b <= L1d / 2.
        o->zrf.tile = 0;
        if (8 * N > (long long)m->l1d)
            for (i = 0; i < EST_NELEM(est_zrf_budgets); i++)
                if (16LL * est_zrf_budgets[i] <= m->l1d / 2) o->zrf.tile = est_zrf_budgets[i];
        /* The threaded form by levels, above the serial bound, where it can be set.
         * vfft_zrf_mt_bind refuses the form unless the first level has tiles, with a tile for
         * each worker (_zrf_mt_level_ok in il/real/zrf_mt.h), and a race records only a form
         * that was set. The tile of the first level is the widest span R_s D_s of a stage
         * (s in 1 .. K - 2, D_s > 4) within the budget (il/real/zrf.h); its tiles are
         * h D / tw, with D = N / R_0 and h = R_0 / 2. Where the form would be refused, the
         * row stays serial: a recipe that named the form there would give a plan that is
         * serial without a message, and the build refuses such a plan (EST_SERIAL). The T
         * in the test is the condition of the library itself, and not a fitted rule. */
        if (T > 1 && !est_serial(m, N / 2) && o->zrf.tile > 0)
        {
            const long long D = N / c[0], h = c[0] / 2;
            long long tw0 = 0;
            int s;
            for (s = 1; s <= k - 2 && !tw0; s++)
            {
                const long long Ds = est_prod(c + s + 1, k - s - 1), span = (long long)c[s] * Ds;
                if (Ds > 4 && span <= o->zrf.tile) tw0 = span;
            }
            if (tw0 > 0 && h * D / tw0 >= T) o->zrf.mt = 2;
        }
        return 0;
    }
    /* An even N. Each engine below has its own range; above N/2 = 2^24 only zr2c has one,
     * with the reach of its child (est__c2c with child). */
    //! 1. The one-kernel real transform.
    if (N <= 16 && est_in(est_rn1_list, EST_NELEM(est_rn1_list), N))
    {
        snprintf(o->eng, sizeof o->eng, "zrm");
        return 0;
    }
    /* 2. The real pair, for N <= 160: a pair R1.R2 of two even radices, in form B (the first
     * pass r2z). The second radix is 10 when 10 divides N; else the most balanced pair whose
     * second radix is at least 10; else the most balanced pair, with the smaller radix
     * first. The races of the planner choose these pairs, and not the most balanced ones (48
     * as 4.12 and not 6.8; 160 as 16.10 and not 10.16). The same at 8 lanes, except N = 128,
     * which stays on zr2c there: the pair is the slower of the two. */
    if (N <= 160 && !(EST_REAL_VW == 8 && N == 128))
    {
        int lo = 0, hi = 0, pass;
        //! Pass 0: R2 = 10. Pass 1: R2 >= 10. Pass 2: any pair.
        for (pass = 0; pass < 3 && !hi; pass++)
            for (i = 0; i < EST_NELEM(est_zrp_list); i++)
            {
                const int a = est_zrp_list[i], b = (int)(N / a), d = a > b ? a - b : b - a, dd = lo > hi ? lo - hi : hi - lo;
                if (N % a || !est_in(est_zrp_list, EST_NELEM(est_zrp_list), b)) continue;
                if ((pass == 0 && b != 10) || (pass == 1 && b < 10)) continue;
                if (!hi || d < dd || (d == dd && a < lo)) { lo = a; hi = b; }
            }
        if (hi)
        {
            snprintf(o->eng, sizeof o->eng, "zrp");
            o->zrp.R1 = lo;
            o->zrp.R2 = hi;
            o->zrp.form = 1;
            return 0;
        }
    }
    /* 3. The real four-step: N/2 a power of two from 2^19 to 2^24, with the split of the
     * complex four-step at N/2, and its child as fs_ tokens. At T > 1 it is the threaded
     * recipe of the complex four-step at N/2: the create builds its four-step child at T,
     * and stores the rows of the child under T (_k1fs_child_keys(n1, n2, 0, T) in
     * il/real/zrp_build.h). So the split is the threaded split (est_fs_split with threaded
     * set), and the child is that of this split at T (est_fs_child), as on the row of T of
     * the complex four-step. At 8 lanes, on one thread, the engine starts an octave lower,
     * at the limit of the real ZTURN-T, N/2 = 2^18, as the square 512 x 512: it is
     * faster there than zr2c. */
    if (EST_REAL_VW == 8 && T == 1 && N / 2 == (1LL << 18))
    {
        snprintf(o->eng, sizeof o->eng, "zfsr");
        o->zfsr.n1 = 512;
        o->zfsr.n2 = 512;
        return est_fs_child(m, 512, 512, 1, o->c.fs, sizeof o->c.fs, why, whylen);
    }
    if (est_is_pow2(N / 2) && N / 2 >= (1LL << 19))
    {
        int n1, n2;
        if (!est_fs_split(N / 2, T, &n1, &n2) || n1 % EST_ZFSR_TB || n2 % (2 * EST_ZFSR_TB))
            return est_refuse(why, whylen, "real N = %lld: no zfsr split at T = %d (sketch 6)", N, T);
        snprintf(o->eng, sizeof o->eng, "zfsr");
        o->zfsr.n1 = n1;
        o->zfsr.n2 = n2;
        return est_fs_child(m, n1, n2, T, o->c.fs, sizeof o->c.fs, why, whylen);
    }
    /* 4. The real ZTURN-T: a power of two from 512 to 524288 (R2C from 16384), or N >= 1024
     * with N/2 a length of the real ZTURN-T. Where N is not a power of two it is the fastest
     * engine from there on. The R2C powers of two up to 8192 are faster as zr2c, and the
     * races of the planner take the real ZTURN-T for R2C from 16384. At 8 lanes the C2R
     * powers of two start at 2048: below that, the races choose zr2c there. */
    if ((est_is_pow2(N) && N >= (c2r ? (EST_REAL_VW == 8 ? 2048 : 512) : 16384) && N <= 524288) ||
        (!est_is_pow2(N) && N >= 1024 && est_zttr_grammar(N / 2)))
    {
        size_t tile = 0;
        k = est_zttr_chain(N, c2r, c, &tile);
        if (k)
        {
            snprintf(o->eng, sizeof o->eng, "zttr");
            memcpy(o->zttr.chain, c, sizeof(int) * (size_t)k);
            o->zttr.nf = k;
            o->zttr.tile = tile;
            o->zttr.stk = 3;
            /* The threaded form, by the rule of the complex ZTURN-T at the length of the real
             * data, M = N/2: serial within the bound; else by tiles, with at least 2 tiles;
             * else by blocks (est_inner_mt; il/real/zttr_mt.h sets a form under the same
             * conditions). Within the bound, the form by blocks would be much slower
             * than the serial run. */
            {
                est_inner_t in;
                memset(&in, 0, sizeof in);
                in.ztt = 1;
                in.tw = (int)tile;
                o->zttr.mt = est_inner_mt(m, &in, N / 2, N / 2, T);
                //! Threaded: the order and the tile with which the threads can take tiles.
                if (o->zttr.mt && (k = est_zttr_mt_order(m, N / 2, c, k, &tile)) > 0)
                {
                    memcpy(o->zttr.chain, c, sizeof(int) * (size_t)k);
                    o->zttr.nf = k;
                    o->zttr.tile = tile;
                    in.tw = (int)tile;
                    o->zttr.mt = est_inner_mt(m, &in, N / 2, N / 2, T);
                }
                /* The form by blocks cuts every stage by its units, with one run of the pool
                 * for each stage (il/real/zttr_mt.h). So it takes the chain with the fewest
                 * stages, without tiles, as the threaded rows of the planner do. */
                if (o->zttr.mt == 1 && (k = est_zttr_fewest(N / 2, c)) > 0)
                {
                    memcpy(o->zttr.chain, c, sizeof(int) * (size_t)k);
                    o->zttr.nf = k;
                    o->zttr.tile = 0;
                }
            }
            return 0;
        }
    }
    //! 5. zr2c.
    return est__real_zr2c(m, N, c2r, ip, T, o, why, whylen);
}

/*! The recipe of zr2c at an even N. The child is the complex plan of the estimate at N/2, in
 *  natural order, on one thread, with the reach of the child of zr2c (est__c2c). The
 *  placement of the child: in place for a plan in place, and for C2R from N = 1024; else out
 *  of place. At T > 1 the recipe is completed as the plan at T (est__real_at_T). It is the
 *  last step of est_real, and also the engine of a batch whose transforms need copies that
 *  the chosen engine cannot give (est_plan_real, est_plan_2d_real). It clears o first. */
static inline int est__real_zr2c(const est_machine_t *m, long long N, int c2r, int ip, int T, est_real_recipe_t *o,
                                 char *why, size_t whylen)
{
    memset(o, 0, sizeof *o);
    {
        const int route = ip || (c2r && N >= 1024);
        if (est__c2c(m, N / 2, 0, route, 1, 1, 1, &o->c, why, whylen) != 0) return -1;
        snprintf(o->eng, sizeof o->eng, "zr2c");
        o->zr2c.route = route;
        /* A C2R child that is a pair is mirrored: its two radices change places, and both form
         * codes are computed again for the new places. A C2R child runs its
         * backward forms only (il/wisdom/wisdom2_real_il.h). */
        if (c2r && o->c.k1_il_route == VFFT_K1_IL_2P_PURE)
        {
            const int t = o->c.il_R1;
            o->c.il_R1 = o->c.il_R2;
            o->c.il_R2 = t;
            o->c.il_kv = est_nib_fwd(o->c.il_R1, 0) | est_nib_fwd(o->c.il_R2, 1) << 4;
            o->c.il_bkv = est_nib_bwd(o->c.il_R1, 0) | est_nib_bwd(o->c.il_R2, 1) << 4;
        }
        //! The child on one thread; for one transform at T, est__real_zr2c_child_mt sets its form.
        o->c.il_mt = 0;
        o->c.il_mt_tw = 0;
        /* The threaded fold (fold=mt), above the bound at N/2. A child by the prime engine
         * reads the bound at the length M of its inner plan, as the complex prime engine
         * does, and takes its own threaded form there. */
        if (T > 1 && N >= 64)
        {
            const int prime = o->c.k1_il_route == VFFT_K1_IL_PRIME;
            est_inner_t in;
            long long M = 1;
            memset(&in, 0, sizeof in);
            if (prime)
            {
                int sc[16];
                const int ns = est_chain_read(o->c.prime.in_shape, sc, 16);
                snprintf(in.kind, sizeof in.kind, "%s", o->c.prime.in_kind);
                in.tw = o->c.prime.in_tw;
                in.ztt = !strcmp(in.kind, "ztt");
                //! M is the product of the shape of the inner plan (_ilprime_desc_len).
                M = est_prod(sc, ns);
            }
            /* The fold of R2C reads the output of the child of one thread, which is in the L2 of
             * the calling core: it threads once the input and the output of the child, 16 N
             * bytes, exceed that L2. The races of the planner agree with this bound, and keep
             * R2C serial below it. */
            if (prime ? !est_serial(m, M) : (c2r ? !est_serial(m, N / 2) : 16LL * N > (long long)m->l2))
            {
                o->zr2c.fold_mt = 1;
                if (prime)
                    o->c.il_mt = est_inner_mt(m, &in, M, M, T);
            }
        }
        return est__real_at_T(m, o, T, why, whylen);
    }
}
/*! The threaded child of one transform. The threaded zr2c of the create is one candidate: the
 *  fold on the threads, and the child in its threaded form at T (zr2c+mt in
 *  il/real/zrp_build.h). A threaded fold beside a serial child is much slower: the output
 *  of a threaded child lies in the caches of the workers, and not in that of the caller. A
 *  child by ZTURN-T or by the flat chain takes the threaded form of the complex estimate at
 *  N/2 and T (est_c2c keeps these two engines and their chain at T, and adds the form), and
 *  the fold threads with it. The flat chain takes the kernel forms of its stages at T too,
 *  because its last stage has another form on threads (est_flat_forms). A four-step child
 *  takes the four-step of the complex estimate at N/2 and T, and a three-stage chain its
 *  threaded flat chain (see inside). This is for one transform only: the whole transforms of
 *  a batch, and the rows of a 2D real plan, run copies of one thread (_tc_slab_role), and the
 *  rule of the batch reads the recipe as it was before (est__real_threads_own). */
static inline void est__real_zr2c_child_mt(const est_machine_t *m, long long N, int c2r, est_real_recipe_t *o, int T)
{
    est_recipe_t t;
    char w2[16];
    const int n = (int)(N / 2);
    if (strcmp(o->eng, "zr2c") || T < 2 || N < 64)
        return;
    /* The four-step child at T. Where N/2 is in the range of the four-step at T, the child is
     * the plan of the complex estimate at N/2 and T, when that is the four-step: the N1 of
     * its threaded split as il_mt, and its child at T (est_fs_route; est_fs_route_prime for a
     * prime side). It is what the threaded candidates of the create build: zr2c+mt races the
     * splits at T where the child of one thread is the four-step already, and zr2c+fs where
     * N/2 splits at T only (vfft_k1fs_prime_t_only: a prime side below VFFT_K1FS_MIN_N; the
     * race of the child on one thread has no four-step there, il/real/zrp_build.h). The fold
     * threads with it. A four-step child of one thread is several times slower there. */
    if ((o->c.k1_il_route == VFFT_K1_IL_FS ? vfft_k1fs_band_t(n, T) : vfft_k1fs_prime_t_only(n, T)) &&
        est__c2c(m, n, 0, o->zr2c.route, T, T, 1, &t, w2, sizeof w2) == 0 && t.k1_il_route == VFFT_K1_IL_FS && t.il_mt > 0)
    {
        o->c = t;
        o->zr2c.fold_mt = 1;
        return;
    }
    /* The three-stage chain at T. It has no threaded form, so on several threads the complex
     * estimate takes the flat chain in its place (step 7 of est__c2c), and so does the child.
     * C2R gains from it wherever the complex transform runs threaded. R2C, whose child of one
     * thread is the faster of the two, gains there from four threads on. On two and three,
     * the other threads take over too little of a short child to pay for the hand-outs, so its
     * complex data must exceed three L1 caches, where the bound of est_serial is two. */
    if (o->c.k1_il_route == VFFT_K1_IL_CHAIN3)
    {
        if ((c2r || T >= 4 || 16LL * n > 3LL * m->l1d) &&
            est__c2c(m, n, 0, o->zr2c.route, T, T, 1, &t, w2, sizeof w2) == 0 && t.k1_il_route == VFFT_K1_IL_FLAT && t.il_mt > 0)
        {
            o->c = t;
            o->zr2c.fold_mt = 1;
        }
        return;
    }
    if (o->c.k1_il_route != VFFT_K1_IL_ZTT && o->c.k1_il_route != VFFT_K1_IL_FLAT)
        return;
    if (est__c2c(m, N / 2, 0, o->zr2c.route, T, T, 1, &t, w2, sizeof w2) == 0 && t.k1_il_route == o->c.k1_il_route &&
        t.il_mt > 0)
    {
        o->c.il_mt = t.il_mt;
        o->c.il_mt_tw = t.il_mt_tw;
        memcpy(o->c.il_flf, t.il_flf, sizeof o->c.il_flf);
        o->zr2c.fold_mt = 1;
    }
}

/*! Tells whether the create keeps copies of this plan for a contiguous batch on T threads
 *  (the clones of the wrapper in vfft.c: each is built in the role of a slab, and kept when
 *  _tc_inner_mt_safe holds). Every real engine has them, except: the real four-step, whose
 *  team threads on the pool; the real ZTURN-T in place, whose plan owns one scratch plane
 *  beside the array of the caller (il/real/zttr.h); and a plan whose four-step inner plan
 *  is built at T (fs_t, est__real_at_T: that of the real Bluestein, and that of
 *  a child by the prime engine), because that inner plan threads on the pool and has no
 *  serial form to switch to (_ilprime_inner_threads in il/rank1/il_prime.h). */
static inline int est__real_copies(const est_real_recipe_t *rc, int ip)
{
    return strcmp(rc->eng, "zfsr") && !(ip && !strcmp(rc->eng, "zttr")) && !rc->c.fs_t[0];
}
/* The way of a contiguous real batch on T threads (est__real_batch_whole). Whole transforms
 * for each thread are taken while the N/2 + 1 bins of one transform, 16 bytes each, fit the
 * L2 of a core, when the batch holds EST_BATCH_FLOOR bytes, or the transform is a prime one:
 * an odd N, or the half of an even N, with a prime factor above the chain radices
 * (vfft_policy_prime_cell). Whatever engine runs such a transform (the real Bluestein, the
 * one-kernel transform at 53 to 61, zr2c on a prime half), its work for each byte is many
 * times that of the others, so even a small batch pays for a copy for each transform.
 * Otherwise all the threads work on each transform; below the floor, that is the serial
 * loop.
 *
 * Why not the rule of the complex batches. Its bound of L2 / 8 (est_batch_whole) assumes
 * that one transform on T threads uses them all. A real transform mostly does not: zr2c
 * with a child of one thread threads its fold only. So all the threads on each transform
 * pay only where the plan of one transform threads its own work (est__real_threads_own:
 * the real ZTURN-T, the real Bluestein or the real flat chain in their threaded forms, or
 * a prime half whose convolution threads), and there only once its input and its output,
 * 2 x 16 (N/2 + 1) bytes, exceed the L2. With a child of one thread, whole transforms are
 * the faster way at any size.
 *
 * Two more points. An odd N (zrf, zrb, the one-kernel transform) does many times the work
 * of an even N for each byte, so its floor is half of EST_BATCH_FLOOR. And the real
 * Bluestein in its own threaded form gains from its threads on one transform from
 * EST_REAL_BATCH_ZRB_MT bytes on: there all the threads work on each transform. */
#define EST_REAL_BATCH_ZRB_MT (128 << 10) //!< bytes; see the note above
//! Tells whether the plan of one transform threads its own work: its engine is in a threaded form.
static inline int est__real_threads_own(const est_real_recipe_t *rc)
{
    if (!strcmp(rc->eng, "zttr")) return rc->zttr.mt > 0;
    if (!strcmp(rc->eng, "zrb")) return rc->zrb.mt > 0;
    if (!strcmp(rc->eng, "zrf")) return rc->zrf.mt > 0;
    if (!strcmp(rc->eng, "zr2c")) return rc->c.il_mt > 0;
    return 0;
}
//! Returns 1 for whole transforms for each thread, and 0 for all threads on each (see above).
static inline int est__real_batch_whole(const est_machine_t *m, const est_real_recipe_t *rc, long long N, size_t K)
{
    const size_t bytes = 16 * ((size_t)N / 2 + 1);
    const int prime = vfft_policy_prime_cell((int)((N & 1) ? N : N / 2));
    if (K < 2 || m->l2 <= 0)
        return 0;
    if (!strcmp(rc->eng, "zrb") && rc->zrb.mt && bytes >= EST_REAL_BATCH_ZRB_MT)
        return 0;
    if (est__real_threads_own(rc) && 2 * bytes > (size_t)m->l2)
        return 0;
    return prime || (double)K * (double)bytes >= ((N & 1) ? EST_BATCH_FLOOR / 2 : EST_BATCH_FLOOR);
}

/*! The recipe of a 1D real request (R2C or C2R, natural order): one transform, or a
 *  contiguous batch of them (howmany > 1). Each transform of a batch runs the plan of one
 *  transform; on T threads the batch runs in the way that est__real_batch_whole chooses,
 *  where the create builds copies. Pure: it reads the machine and the request only. Returns
 *  0, or -1 with the reason. */
static inline int est_plan_real(const est_machine_t *m, const est_request_t *rq, est_real_recipe_t *out, char *why,
                                size_t whylen)
{
    const int T = rq && rq->nthreads > 1 ? rq->nthreads : 1;
    char dummy[1];
    if (!why || !whylen) { why = dummy; whylen = sizeof dummy; }
    why[0] = 0;
    if (!m || !rq || !out) return est_refuse(why, whylen, "missing argument");
    memset(out, 0, sizeof *out);
    if (rq->transform != VFFT_R2C && rq->transform != VFFT_C2R)
        return est_refuse(why, whylen, "transform %d is not r2c (1) or c2r (2)", rq->transform);
    //! The checks of the machine and of the request that est_plan_1d makes.
    if (m->lanes != VFFT_IL_VW)
        return est_refuse(why, whylen, "a machine of %d lanes: the formulas follow this build's %d", m->lanes, VFFT_IL_VW);
    if (m->l1d < 1024) return est_refuse(why, whylen, "L1d %ld bytes is not a cache size", m->l1d);
    if (rq->nthreads < 0) return est_refuse(why, whylen, "nthreads %d < 0", rq->nthreads);
    if (rq->placement != VFFT_PLACEMENT_OUT && rq->placement != VFFT_PLACEMENT_IN)
        return est_refuse(why, whylen, "placement %d is not out (0) or in (1)", rq->placement);
    if (rq->order != VFFT_ORDER_NATURAL)
        return est_refuse(why, whylen, "a real plan is natural order only (vfft.c:1941-1957)");
    if (est_real(m, rq->N, rq->transform == VFFT_C2R, rq->placement == VFFT_PLACEMENT_IN, T, out, why, whylen))
        return -1;
    if (rq->howmany <= 1 && T > 1)
        est__real_zr2c_child_mt(m, rq->N, rq->transform == VFFT_C2R, out, T);
    /* At every batch size the plan of one transform is the create of the row at T, which
     * est_real gives completed (est__real_at_T): so the way of the batch below sees a four-step
     * inner plan built at T, which has no copies. */
    if (rq->howmany > 1 && T > 1)
    {
        const int ip = rq->placement == VFFT_PLACEMENT_IN;
        est_real_recipe_t zr;
        /* Whole transforms for each thread need the copies of the batch. The real ZTURN-T in
         * place owns one scratch plane, and gets no copies (_tc_inner_mt_safe in vfft.c), so
         * its batch would run serially, which is much slower. Such a batch takes zr2c, as the
         * rows of a 2D real plan do (est_plan_2d_real). */
        if (ip && !strcmp(out->eng, "zttr") &&
            !est__real_zr2c(m, rq->N, rq->transform == VFFT_C2R, 1, T, &zr, why, whylen) && est__real_copies(&zr, ip) &&
            est__real_batch_whole(m, &zr, rq->N, rq->howmany))
        {
            *out = zr;
            out->tcmt = 1;
        }
        else if (est__real_copies(out, ip))
            out->tcmt = est__real_batch_whole(m, out, rq->N, rq->howmany);
        why[0] = 0;
    }
    return 0;
}


//! The row.

//! The thread count of a request, at least 1.
static inline int est__T(const est_request_t *rq) { return rq->nthreads > 1 ? rq->nthreads : 1; }

//! The engines, by their names on the row (il/wisdom/wisdom2_real_il.h).
enum { EST_ENG_K1, EST_ENG_ZRM, EST_ENG_ZRP, EST_ENG_ZTTR, EST_ENG_ZR2C, EST_ENG_ZFSR, EST_ENG_ZRF, EST_ENG_ZRB,
       EST_ENG_BAD };
//! The engine of a recipe as one of those; EST_ENG_BAD for a name that is not one of them.
static inline int est__eng(const est_real_recipe_t *rc, const est_request_t *rq)
{
    static const char *const names[] = { "k1", "zrm", "zrp", "zttr", "zr2c", "zfsr", "zrf", "zrb" };
    int i;
    if (rq->transform == VFFT_C2C) //! a complex row has the engine k1; an empty eng reads as k1
        return (!rc->eng[0] || !strcmp(rc->eng, "k1")) ? EST_ENG_K1 : EST_ENG_BAD;
    for (i = 1; i < (int)(sizeof names / sizeof names[0]); i++)
        if (!strcmp(rc->eng, names[i]))
            return i;
    return EST_ENG_BAD;
}

/*! Fills the record of the child of zr2c: the complex recipe, field for field, as
 *  vw2_zr2c_child_t (il/wisdom/wisdom2_real_il.h). fs is the child of a four-step, already
 *  written as the row holds it. */
static inline void est__zr2c_child(const est_recipe_t *rc, int R1, int R2, const char *fs, vw2_zr2c_child_t *ch)
{
    memset(ch, 0, sizeof *ch);
    ch->route = rc->k1_il_route;
    ch->R1 = R1;
    ch->R2 = R2;
    if (rc->k1_il_route == VFFT_K1_IL_CHAIN3)
        memcpy(ch->c3, rc->il_c3, sizeof ch->c3);
    if (rc->k1_il_route == VFFT_K1_IL_FLAT)
    {
        memcpy(ch->fl, rc->il_fl, sizeof ch->fl);
        ch->fl_n = rc->il_fl_n;
        memcpy(ch->flf, rc->il_flf, sizeof ch->flf);
        ch->flf[sizeof ch->flf - 1] = 0;
    }
    //! ZTURN-T: its chain (il_ztt). The four-step: the chain of its super-band form (il_sb).
    if (rc->k1_il_route == VFFT_K1_IL_ZTT || rc->k1_il_route == VFFT_K1_IL_FS)
    {
        memcpy(ch->zt, rc->il_zt, sizeof ch->zt);
        ch->zt_n = rc->il_zt_n;
    }
    ch->tw = rc->il_tw;
    ch->kv = rc->il_kv;
    ch->bkv = rc->il_bkv;
    if (rc->k1_il_route == VFFT_K1_IL_PRIME)
    {
        ch->pm = rc->prime.method;
        snprintf(ch->pin, sizeof ch->pin, "%s", rc->prime.in_kind);
        snprintf(ch->psh, sizeof ch->psh, "%s", rc->prime.in_shape);
        ch->ptw = rc->prime.in_tw;
        //! The threaded form of a child by the prime engine; written on a threaded row only.
        ch->mt = rc->il_mt;
    }
    //! The threaded form and the width of a child by ZTURN-T or the flat chain; threaded rows only.
    if (rc->k1_il_route == VFFT_K1_IL_ZTT || rc->k1_il_route == VFFT_K1_IL_FLAT)
    {
        ch->mt = rc->il_mt;
        ch->mt_tw = rc->il_mt == 2 ? rc->il_mt_tw : 0;
    }
    /* A four-step that is built for T (est__real_zr2c_child_mt), on a threaded row only: the N1
     * of its split at T, the chain of its super-band form at T (il_mtsb; il_zt of the complex
     * recipe at T, est_fs_route), and its child at T under fs_. That is how the create
     * records such a child (_zr2c_child_of_kid in il/real/zr2c_build.h), and builds it again
     * (_zr2c_build_child). The chain of the form of one thread (il_sb) is
     * not written beside them. */
    if (rc->k1_il_route == VFFT_K1_IL_FS && rc->il_mt > 0)
    {
        int q;
        ch->mt = rc->il_mt;
        ch->zt_n = 0;
        memset(ch->zt, 0, sizeof ch->zt);
        for (q = 0; q < rc->il_zt_n && q < (int)(sizeof ch->mtsb / sizeof ch->mtsb[0]); q++)
            ch->mtsb[q] = rc->il_zt[q];
        ch->mtsb_n = rc->il_zt_n >= 2 ? q : 0;
    }
    if (fs && fs[0])
        snprintf(ch->fs, sizeof ch->fs, "%s", fs);
}

/*! Writes the row that a race would record for a real request into st (a store in memory),
 *  through the writer of the engine (il/wisdom/wisdom2_real_il.h). to_rp: 1 writes the
 *  child of a four-step as a race records it (the build), and 0 as the recipe holds it.
 *  Returns 0, or -1 with the reason. */
static inline int est_put_rows_real(vw2_store_t *st, const est_real_recipe_t *rc, const est_request_t *rq,
                                    int to_rp, char *why, size_t whylen)
{
    const int N = rq->N, T = est__T(rq), ip = (rq->placement == VFFT_PLACEMENT_IN);
    const int c2r = (rq->transform == VFFT_C2R), eng = est__eng(rc, rq);
    char fsb[4096];
    int R1, R2, n1 = 0, n2 = 0;
    fsb[0] = 0;
    switch (eng)
    {
    case EST_ENG_ZRM:
        if (vw2_real_il_bank_zrm(st, N, c2r, ip, T, 0.0) != VW2_OK) goto real;
        return 0;
    case EST_ENG_ZRP:
        if (vw2_real_il_bank_zrp(st, N, c2r, ip, T, rc->zrp.R1, rc->zrp.R2, rc->zrp.form, 0.0) != VW2_OK) goto real;
        return 0;
    case EST_ENG_ZTTR:
        if (rc->zttr.nf < 2 || rc->zttr.nf > 8)
            return est_refuse(why, whylen, "zttr chain of %d stages (2..8)", rc->zttr.nf);
        if (vw2_real_il_bank_zttr(st, N, c2r, ip, T, rc->zttr.chain, rc->zttr.nf, rc->zttr.tile, rc->zttr.stk,
                                  rc->zttr.mt, 0.0) != VW2_OK) goto real;
        return 0;
    case EST_ENG_ZRF:
        if (rc->zrf.K < 2 || rc->zrf.K > 10)
            return est_refuse(why, whylen, "zrf chain of %d stages (2..10, zrf.h:228)", rc->zrf.K);
        if (vw2_real_il_bank_zrf(st, N, c2r, ip, T, rc->zrf.chain, rc->zrf.K, rc->zrf.nomsz, rc->zrf.tile,
                                 rc->zrf.mt, 0.0) != VW2_OK) goto real;
        return 0;
    case EST_ENG_ZRB:
        if (vw2_real_il_bank_zrb(st, N, c2r, ip, T, rc->zrb.M, rc->zrb.kind, rc->zrb.shape, rc->zrb.tw,
                                 rc->zrb.mt, 0.0) != VW2_OK) goto real;
        /* The child of a four-step inner plan goes on the zrb row (il/real/odd_build.h). At
         * T > 1 it is the child at T, because the inner plan is built at the T
         * of the row (est__real_at_T). */
        if (!strcmp(rc->zrb.kind, "fs"))
        {
            vw2_key_t rk;
            if (!est__split_of(rc->zrb.shape, &n1, &n2) ||
                est__fs_text((T > 1 && rc->c.fs_t[0]) ? rc->c.fs_t : rc->c.fs, n1, n2, to_rp, fsb, sizeof fsb) ||
                !fsb[0])
                return est_refuse(why, whylen, "zrb's four-step inner has no child tokens");
            vw2_real_il_key(&rk, N, c2r, ip, T);
            if (est__put_fs(st, &rk, fsb)) goto tok;
        }
        return 0;
    case EST_ENG_ZFSR:
    {
        //! The split of N/2 and its child, through the reader of fs_ tokens of the writer itself.
        vw2_rec_t all, c2d, crow, cbwd;
        char *sp = fsb, *t;
        int rc2 = -1;
        if (est__fs_text(rc->c.fs, rc->zfsr.n1, rc->zfsr.n2, to_rp, fsb, sizeof fsb) || !est__fs_has_child(fsb))
            return est_refuse(why, whylen, "zfsr has no child tokens (fs_*): the door would race it (zrp_build.h:330-334)");
        memset(&all, 0, sizeof all); memset(&c2d, 0, sizeof c2d); memset(&crow, 0, sizeof crow); memset(&cbwd, 0, sizeof cbwd);
        while ((t = vw2__tok(&sp)) != NULL)
        {
            char *eq = strchr(t, '=');
            if (!eq) break;
            *eq = 0;
            if (vw2_rec_set(&all, 1, t, eq + 1) != VW2_OK) break;
        }
        if (!t && vw2__fs_get(&c2d, &all, "fs_", "fs_row_") > 0 && vw2__fs_get(&crow, &all, "fs_row_", "fs_row_bwd_") >= 0 &&
            vw2__fs_get(&cbwd, &all, "fs_row_bwd_", NULL) >= 0)
            rc2 = vw2_real_il_bank_zfsr(st, N, c2r, ip, T, rc->zfsr.n1, rc->zfsr.n2, &c2d, crow.ntok ? &crow : NULL,
                                        cbwd.ntok ? &cbwd : NULL, 0.0);
        vw2_rec_free(&all); vw2_rec_free(&c2d); vw2_rec_free(&crow); vw2_rec_free(&cbwd);
        if (rc2 != VW2_OK) goto real;
        return 0;
    }
    case EST_ENG_ZR2C:
    {
        //! The child of N/2, natural order, one thread, in the words of the row of a complex plan.
        vw2_zr2c_child_t ch;
        const int half = N / 2;
        if (N & 1)
            return est_refuse(why, whylen, "zr2c needs an even N");
        if (est__c2c_shape(&rc->c, half, &R1, &R2, why, whylen))
            return -1;
        /* A four-step child at T is written with its split at T (il_mt); a four-step inner plan
         * of a child by the prime engine, at T, with its child at T. */
        if (est__fs_split(&rc->c, half, T, &n1, &n2) &&
            (est__fs_text((T > 1 && rc->c.k1_il_route == VFFT_K1_IL_PRIME && rc->c.fs_t[0]) ? rc->c.fs_t : rc->c.fs,
                          n1, n2, to_rp, fsb, sizeof fsb) ||
             strlen(fsb) >= sizeof ch.fs))
            return est_refuse(why, whylen, "the zr2c child's four-step tokens do not parse or pass the row's %u-byte cap "
                              "(wisdom2_real_il.h:405)", (unsigned)sizeof ch.fs);
        est__zr2c_child(&rc->c, R1, R2, fsb, &ch);
        if (T < 2)
        {
            ch.mt = 0;
            ch.mt_tw = 0;
        }
        if (vw2_real_il_bank_zr2c(st, N, c2r, ip, T, rc->zr2c.route, rc->zr2c.fold_mt, &ch, 0.0) != VW2_OK) goto real;
        return 0;
    }
    default:
        return est_refuse(why, whylen, "engine \"%s\" is not a real engine of the door (wisdom2_real_il.h:7-44)", rc->eng);
    }
tok:
    return est_refuse(why, whylen, "a recipe token was refused by the store's lexical rules (wisdom2.h:462-471)");
real:
    return est_refuse(why, whylen, "the %s row was refused by its writer (wisdom2_real_il.h)", rc->eng);
}

//! The trial build, and the check of the plan.

/*! The trial build of a real recipe: the builders of the real create at T = 1, on c1 (a
 *  request with an empty private store), and then vfft_destroy. A nested create (zfsr, and
 *  a four-step inner plan or child) is checked without its create: the range, the split,
 *  and the two plans of its child (est__fs_preflight). Returns 0, or -1 with the reason. */
static inline int est__preflight_real(const est_real_recipe_t *rc, const est_request_t *rq, const vfft_cfg_t *c1,
                                      char *why, size_t whylen)
{
    const int N = rq->N, c2r = (rq->transform == VFFT_C2R), eng = est__eng(rc, rq);
    struct vfft_plan_s *h = NULL;
    int R1, R2;
    switch (eng)
    {
    case EST_ENG_ZRM:
        if (N > VFFT_ZRM_MAX_N || !vfft_zrm_fn(N, c2r))
            return est_refuse(why, whylen, "no real mono kernel at N=%d", N);
        h = _zrm_build_plan(c1, N);
        break;
    case EST_ENG_ZRP:
        h = _zrp_build_pair(c1, N, rc->zrp.R1, rc->zrp.R2, rc->zrp.form);
        break;
    case EST_ENG_ZTTR:
        //! Built at both lane counts; at 8 lanes the first radix of the chain is 8.
        h = _zttr_build_plan(c1, N, rc->zttr.chain, rc->zttr.nf, rc->zttr.tile, rc->zttr.stk);
        break;
    case EST_ENG_ZRF:
        h = _zrf_build_plan(c1, N, rc->zrf.chain, rc->zrf.K, rc->zrf.nomsz, rc->zrf.tile);
        break;
    case EST_ENG_ZRB:
    {
        _ilprime_inner_desc_t d;
        int n1, n2;
        if (!_ilprime_desc_parse(&d, rc->zrb.kind, rc->zrb.shape, rc->zrb.tw))
            return est_refuse(why, whylen, "zrb inner \"%s %s\" does not parse", rc->zrb.kind, rc->zrb.shape);
        /* A four-step inner plan: its range; the condition on the length of the real Bluestein,
         * M >= (3N - 1)/2 (vfft_zrb_min_m in il/real/zrb.h; vfft_zrb_create refuses below it,
         * and the create would then race the engines of an odd length); and the two
         * plans of its child. */
        if (d.kind == 4)
        {
            if (!est__split_of(rc->zrb.shape, &n1, &n2) || (long)n1 * n2 != rc->zrb.M || !vfft_k1fs_inner_band(rc->zrb.M))
                return est_refuse(why, whylen, "zrb's four-step inner %s is not M=%d in the band", rc->zrb.shape, rc->zrb.M);
            if (rc->zrb.M < vfft_zrb_min_m(N))
                return est_refuse(why, whylen, "zrb's M=%d is below (3N-1)/2 = %d at N=%d (zrb.h:59,87)", rc->zrb.M,
                                  vfft_zrb_min_m(N), N);
            if (est__fs_preflight(rc->c.fs, n1, n2, 1, why, whylen))
                return -1;
            //! The row of T holds the child of the inner plan at T (est__real_at_T).
            return (est__T(rq) > 1 && rc->c.fs_t[0]) ? est__fs_preflight(rc->c.fs_t, n1, n2, est__T(rq), why, whylen) : 0;
        }
        h = _zrb_build_plan(c1, N, rc->zrb.M, &d); //! defined in il/real/odd_build.h
        break;
    }
    case EST_ENG_ZFSR:
        //! A nested create: the range, the conditions on the split (il/real/zfsr.h), and the child.
        if (!vfft_zfsr_band(N) || (long)rc->zfsr.n1 * rc->zfsr.n2 != N / 2 || rc->zfsr.n1 % VFFT_ZFSR_TB ||
            rc->zfsr.n2 % (2 * VFFT_ZFSR_TB))
            return est_refuse(why, whylen, "zfsr split %dx%d is outside the real four-step's band or law", rc->zfsr.n1,
                              rc->zfsr.n2);
        return est__fs_preflight(rc->c.fs, rc->zfsr.n1, rc->zfsr.n2, est__T(rq), why, whylen); //! the child at T
    case EST_ENG_ZR2C:
    {
        //! The steps of the create from a row (_zr2c_replay), up to the real plan.
        const est_recipe_t *ch = &rc->c;
        vw2_zr2c_child_t zc;
        vfft_il_cand_t c;
        _zr2c_prime_t pr;
        int n1, n2;
        if (est__c2c_shape(ch, N / 2, &R1, &R2, why, whylen))
            return -1;
        /* A four-step child, and a four-step inner plan of a child by the prime engine, are
         * nested creates. A four-step child at T is checked with its split at T (il_mt). */
        if (est__fs_split(ch, N / 2, est__T(rq), &n1, &n2))
        {
            if (ch->k1_il_route == VFFT_K1_IL_FS && !vfft_k1fs_band_t(N / 2, est__T(rq)))
                return est_refuse(why, whylen, "zr2c four-step child at %d is outside the band", N / 2);
            if (ch->k1_il_route == VFFT_K1_IL_PRIME &&
                (!vfft_policy_prime_cell(N / 2) || (ch->prime.method == 1 && !vfft_policy_is_prime(N / 2)) ||
                 !vfft_k1fs_inner_band(n1 * n2) || !est__prime_inner_len_ok(N / 2, ch->prime.method, (long)n1 * n2)))
                return est_refuse(why, whylen, "zr2c prime child at %d: its four-step inner %dx%d is not a %s inner of a "
                                  "prime cell (il_prime.h:249, 299-318)", N / 2, n1, n2,
                                  ch->prime.method == 1 ? "Rader" : "Bluestein");
            //! The four-step child is at T; the four-step inner plan of the prime engine, at 1.
            if (est__fs_preflight(ch->fs, n1, n2, ch->k1_il_route == VFFT_K1_IL_FS ? est__T(rq) : 1, why, whylen))
                return -1;
            //! The row of T holds the four-step child of a child by the prime engine at T.
            return (ch->k1_il_route == VFFT_K1_IL_PRIME && est__T(rq) > 1 && ch->fs_t[0])
                       ? est__fs_preflight(ch->fs_t, n1, n2, est__T(rq), why, whylen) : 0;
        }
        if (ch->k1_il_route == VFFT_K1_IL_PRIME && !vfft_policy_prime_cell(N / 2))
            return est_refuse(why, whylen, "zr2c prime child at %d is not a prime cell", N / 2);
        est__zr2c_child(ch, R1, R2, "", &zc);
        if (!_zr2c_prime_of_child(&pr, &zc))
            return est_refuse(why, whylen, "zr2c prime child's inner does not parse");
        _zr2c_cand_of_child(&c, &zc);
        h = _zr2c_build_route(c1, N, rc->zr2c.route, &c, &pr, NULL);
        break;
    }
    default:
        return est_refuse(why, whylen, "engine \"%s\" is not a real engine of the door", rc->eng);
    }
    if (!h)
        return est_refuse(why, whylen, "%s does not build as written at N=%d (the door would race the cell)", rc->eng, N);
    vfft_destroy((vfft_plan)h);
    return 0;
}

/*! Returns 1 when the plan holds the real engine of the recipe, every threaded form that the
 *  recipe names is set (a form that cannot be set leaves the plan serial, without a
 *  message), and the entry of the executor is bound. *serial = 1: the engine is right, and
 *  a threaded form was not set. */
static inline int est__check_plan_real(const struct vfft_plan_s *h, const est_real_recipe_t *rc, const est_request_t *rq,
                                       int *serial, char *why, size_t whylen)
{
    const int T = est__T(rq), eng = est__eng(rc, rq);
    int ok = 0, want = 0, got = 0;
    *serial = 0;
    switch (eng)
    {
    case EST_ENG_ZRM: ok = h->zrm != 0; break;
    case EST_ENG_ZRP: ok = h->zrp != NULL; break;
    case EST_ENG_ZTTR: ok = h->zttr != NULL; if (ok) { want = rc->zttr.mt; got = h->zttr->mt; } break;
    case EST_ENG_ZFSR: ok = h->zfsr != NULL; break;
    case EST_ENG_ZRF: ok = h->zrf != NULL; if (ok) { want = rc->zrf.mt; got = h->zrf->mt; } break;
    case EST_ENG_ZRB: ok = h->zrb != NULL; if (ok) { want = rc->zrb.mt; got = h->zrb->mt; } break;
    case EST_ENG_ZR2C:
        ok = h->zr2c_kid != NULL && h->zr2c_route == rc->zr2c.route;
        if (ok && T > 1)
        {
            const int cr = rc->c.k1_il_route;
            want = (rc->zr2c.fold_mt != 0) * 10 +
                   ((cr == VFFT_K1_IL_PRIME || cr == VFFT_K1_IL_ZTT || cr == VFFT_K1_IL_FLAT) ? rc->c.il_mt : 0);
            got = (h->zr2c_fold_mt != 0) * 10 +
                  (h->zr2c_kid->ilp ? h->zr2c_kid->ilp->mt : h->zr2c_kid->b.ztt ? h->zr2c_kid->b.ztt->mt :
                   h->zr2c_kid->b.ifd ? h->zr2c_kid->b.ifd->mt : 0);
        }
        break;
    default: break;
    }
    if (!ok)
    {
        est_refuse(why, whylen, "the door built another engine than the recipe's (%s)", rc->eng);
        return 0;
    }
    if (T > 1 && want != got)
    {
        *serial = 1;
        est_refuse(why, whylen, "a threaded arm of %s did not take (asked %d, bound %d)", rc->eng, want, got);
        return 0;
    }
    /* Every executor of one 1D real transform binds the entry of the executor
     * (_vfft_real_bind_exec in il/il_execute.h); a plan without it would go through the full
     * execute at every call. */
    if (!h->k1_go[rq->transform == VFFT_C2R ? VFFT_BACKWARD : VFFT_FORWARD])
    {
        est_refuse(why, whylen, "the %s plan has no lean entry (k1_go): each execute would take the full door", rc->eng);
        return 0;
    }
    return 1;
}

//! The build.

/*! Builds the plan of the recipe of rq, with nothing measured. Returns the plan, or NULL with
 *  the reason in why and the outcome in rep (which may be NULL). cfg is the request as
 *  vfft_create translated it: one 1D interleaved R2C or C2R transform, or a contiguous
 *  batch of them. A batch is the wrapper of contiguous transforms over the plan of one
 *  transform (vfft.c); on T threads its own row says in which way it runs, when the create
 *  builds copies. The store and the flag for saving of cfg are not used. The create lock is
 *  held from the trial build to the end. The caller owns the plan (vfft_destroy);
 *  vfft_create then sets the entry of a threaded plan (vfft_api.h). */
static inline struct vfft_plan_s *est_build_real(const est_real_recipe_t *rc, const est_request_t *rq,
                                                 const vfft_cfg_t *cfg, est_build_report_t *rep, char *why,
                                                 size_t whylen)
{
    est_build_report_t lrep;
    struct vfft_wisdom_s *S = NULL, *P = NULL;
    struct vfft_plan_s *h = NULL;
    const struct vfft_plan_s *h1;
    est__meter_t m0;
    vfft_cfg_t c1;
    int serial = 0, T, copies;
    if (!rep)
        rep = &lrep;
    memset(rep, 0, sizeof *rep);
    rep->status = EST_REFUSED;
    if (why && whylen)
        why[0] = 0;
    if (!rc || !rq || !cfg)
    {
        est_refuse(why, whylen, "no recipe, request or configuration");
        return NULL;
    }
    T = est__T(rq);
    copies = cfg->howmany > 1 && T > 1 && est__real_copies(rc, rq->placement == VFFT_PLACEMENT_IN);
    if ((rq->transform != VFFT_R2C && rq->transform != VFFT_C2R) || cfg->transform != rq->transform ||
        cfg->dims > 1 || cfg->n[0] != rq->N || (cfg->howmany > 1 && cfg->batch_geom != VFFT_BATCH_CONTIGUOUS) ||
        (cfg->howmany > 1 ? cfg->howmany : 1) != (rq->howmany > 1 ? rq->howmany : 1) || cfg->layout != VFI_LAYOUT_IL ||
        (cfg->nthreads > 1 ? cfg->nthreads : 1) != T ||
        (cfg->placement == VFFT_INPLACE) != (rq->placement == VFFT_PLACEMENT_IN))
    {
        est_refuse(why, whylen, "estimate builds one 1D interleaved r2c or c2r transform, or a contiguous batch of them, "
                   "at the recipe's placement, thread count and batch");
        return NULL;
    }
    if (est__eng(rc, rq) == EST_ENG_BAD || est__eng(rc, rq) == EST_ENG_K1)
    {
        est_refuse(why, whylen, "recipe engine \"%s\" is not a real engine", rc->eng);
        return NULL;
    }
    vfft_env_init();      //! the floating-point mode of a create, for the trial build
    _vfft_create_lock();  //! recursive; the trial build uses the statics of a create
    _vfft_create_depth++; //! inside a create, a read of the clock enters a scope
    vfft_replay_begin();  //! to the unlock: no developer switch, and nothing measured
    est__meter_read(&m0);
    if (!(P = vfft_child_store_new()))
    {
        est_refuse(why, whylen, "out of memory");
        goto out;
    }
    c1 = *cfg; //! the trial build: one transform, one thread, an empty store
    c1.nthreads = 1;
    c1.howmany = 1;
    c1.wisdom = (vfft_wisdom *)P;
    c1.wisdom_write = 0;
    c1.recalibrate = 0;
    if (est__preflight_real(rc, rq, &c1, why, whylen))
        goto out;
    if (!(S = vfft_child_store_new()))
    {
        est_refuse(why, whylen, "out of memory");
        goto out;
    }
    if (est_put_rows_real(&S->vw2, rc, rq, 1, why, whylen))
        goto out;
    //! The row of the batch itself, under the key that the wrapper reads (_tc_mt_decide in vfft.c).
    if (copies && vw2_tcmt_bank(&S->vw2, rq->transform == VFFT_C2R ? VW2_T_C2R : VW2_T_R2C, rq->N, cfg->howmany,
                                       vfft_policy_ord_k1(cfg, rq->N, cfg->placement == VFFT_INPLACE),
                                       cfg->placement == VFFT_INPLACE ? VW2_PL_IP : VW2_PL_OOP, _vw2_lay_of(cfg), rc->tcmt,
                                       T, 0.0) != VW2_OK)
    {
        est_refuse(why, whylen, "the batch's row (eng=tcb) was refused by its writer");
        goto out;
    }
    h = est__replay(S, cfg, &m0, rep, why, whylen);
    if (h && (est__batch_one(h, cfg, copies && rc->tcmt, &h1, why, whylen) ||
              !est__check_plan_real(h1, rc, rq, &serial, why, whylen)))
    {
        rep->status = serial ? EST_SERIAL : EST_NOPLAN;
        vfft_destroy((vfft_plan)h);
        h = NULL;
    }
    else if (h && copies && rc->tcmt)
    {
        //! The first copy runs the engine of the recipe in its form of one thread (_tc_slab_role).
        est_request_t q1 = *rq;
        int s1 = 0;
        q1.nthreads = 1;
        if (!est__check_plan_real(h->tcbw[0], rc, &q1, &s1, why, whylen))
        {
            rep->status = EST_NOPLAN;
            vfft_destroy((vfft_plan)h);
            h = NULL;
        }
    }
    if (h)
        rep->status = EST_BUILT;
out:
    vfft_child_store_free(S);
    vfft_child_store_free(P);
    vfft_replay_end(NULL, 0);
    if (--_vfft_create_depth == 0)
        _vfft_scope_create_done(); //! leaves a scope that a read of the clock entered
    _vfft_create_unlock();
    return h;
}

/*! The estimate create of a real transform (from _vfft_create_estimate, for R2C and C2R at
 *  rank 1): one transform, or a contiguous batch of them; a lane-major batch goes to
 *  il/estimate/real_estimate_lm_il.h. The request, the recipe and the build. Returns NULL
 *  with the reason in the error record (vfft_error). */
static vfft_plan _vfft_create_estimate_real(const est_machine_t *m, const vfft_cfg_t *cfg)
{
    est_request_t rq;
    est_real_recipe_t rc;
    char why[640];
    struct vfft_plan_s *h;
    //! _vfft_create_estimate sends these requests elsewhere before it comes here.
    if (cfg->dims > 1 || (cfg->howmany > 1 && cfg->batch_geom != VFFT_BATCH_CONTIGUOUS))
    {
        _vfft_warn(EST_WARN_PREFIX "it plans one R2C or C2R transform at rank 1 here, or a contiguous batch");
        return NULL;
    }
    memset(&rq, 0, sizeof rq);
    rq.N = cfg->n[0];
    rq.transform = cfg->transform;
    rq.order = cfg->order == VFI_ORDER_SCRAMBLED ? VFFT_ORDER_SCRAMBLED : VFFT_ORDER_NATURAL;
    rq.placement = cfg->placement == VFFT_INPLACE ? VFFT_PLACEMENT_IN : VFFT_PLACEMENT_OUT;
    rq.nthreads = cfg->nthreads > 1 ? cfg->nthreads : 1;
    rq.howmany = cfg->howmany > 1 ? cfg->howmany : 1;
    if (est_plan_real(m, &rq, &rc, why, sizeof why))
    {
        _vfft_warn(EST_WARN_PREFIX "%s", why);
        return NULL;
    }
    h = est_build_real(&rc, &rq, cfg, NULL, why, sizeof why);
    if (!h)
        _vfft_warn(EST_WARN_PREFIX "%s", why);
    return (vfft_plan)h;
}

#endif // VFFT_IL_REAL_ESTIMATE_IL_H
