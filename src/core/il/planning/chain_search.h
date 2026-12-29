/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/*!
 * @file chain_search.h
 * @brief The measured search for the factorization of a flat chain: which radices, and in
 *        which sequence.
 *
 * Why a search, and not one race of everything. A flat chain is a sequence of radices whose
 * product is N, the first stage first. The candidates are all ordered compositions of N over
 * the radices of the engine, of up to VFFT_CHAIN_MAX_K stages: tens at a short length, tens
 * of thousands at a long one. Almost all of them are orderings of a few sets of radices, and
 * timing one chain in full, with its kernel forms, its tile width and its threaded forms, is
 * expensive. So the search goes in levels. Every level measures; nothing is cut without a
 * measurement:
 * @verbatim
 *   1. The sets of radices. Every set is raced in two orderings: its lowest radix as the
 *      first stage, and its second-lowest as the first stage, the rest from small to large
 *      both times. Two, because one fixed ordering can be the one that the cache dislikes,
 *      and would sink a set that wins in another. A set counts by its better ordering.
 *   2. The orderings of the three best sets. A set with at most VFFT_CHAIN_ORD_EXH
 *      orderings has all of them raced. A larger set is ordered stage by stage: each place
 *      takes the radix whose chain, with the rest from small to large, runs fastest. That
 *      is measured but not exhaustive, and a message says so.
 *   3. The best two orderings of each of those sets are the finalists. The engine then
 *      times them in full, and its planner ranks them.
 * @endverbatim
 * The races run in heats (il/planning/heats.h): at most VFFT_CHAIN_HEAT chains in one heat,
 * and fewer where their plans together would pass the memory budget of the engine. A single
 * factor 2 is a fixed first stage. An engine whose first stage has radices of its own fixes the
 * first stage of every set: its radix is then a part of the set, and the orderings are those of
 * the stages after it.
 *
 * The engine supplies the heat: it builds every chain of a list, checks each against its
 * reference, races those that pass in one race, and reports the time of each. This file
 * lists the sets, orders them, and runs the tournaments. The complex flat chains
 * (il/planning/dp_planner_il.h) and the real one (il/real/odd_build.h) use it.
 */
#ifndef VFFT_IL_CHAIN_SEARCH_H
#define VFFT_IL_CHAIN_SEARCH_H

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "il/planning/heats.h" // the tournament in heats

#define VFFT_CHAIN_MAX_K    10             //!< the most stages of a chain: the flat chain's VFFT_ILFD_MAX_K
#define VFFT_CHAIN_HEAT     VFFT_HEATS_MAX //!< the most chains in one heat
#define VFFT_CHAIN_ORD_EXH  256            //!< up to this many orderings of a set are all raced
#define VFFT_CHAIN_SETS_MAX 4096           //!< the room for the sets; a length up to 2^24 has 113 at most
#define VFFT_CHAIN_FIN_MAX  6              //!< the most finalists: two orderings of each of three sets

//! One chain.
typedef struct
{
    int R[VFFT_CHAIN_MAX_K]; //!< the radices, the first stage first
    int n;                   //!< how many
    int lead2;               //!< the number of fixed stages at the head: a single factor 2, a Rader prime, both, or
                             //!< a radix of the first stage alone
} vfft_chain_t;

/*! The engine's heat: it builds, checks and races the n chains f[idx[0..n)], and writes the
 *  time of each to ns (1e18 for one that was refused or wrong). With fix set, a chain that
 *  does not build gives way to the next ordering of its radices (vfft_chain_next). */
typedef void (*vfft_chain_heat_fn)(void *hctx, vfft_chain_t *f, const int *idx, int n, int fix, double *ns);

//! What the search needs from an engine.
typedef struct
{
    const int *pool;        //!< the radices of the engine
    int npool;
    int lead2;              //!< 1: a single factor 2 (N is 2 modulo 4) stands as the fixed first stage
    /*! A prime above the radices that takes the first stage as a Rader stage
     *  (il/rank1/il_rader_stage.h), after the single 2 where there is one; 0 for none. The sets are
     *  then those of N / leadp. */
    int leadp;
    /*! The radices of the first stage, where it has other kernels than the later ones: every set
     *  then starts with one of them, and the pool is for the stages after it. NULL for none. */
    const int *head;
    int nhead;
    vfft_chain_heat_fn heat;
    void *hctx;
    size_t budget;          //!< the most memory that the plans of one heat hold together, in bytes
    size_t per_stage_point; //!< a plan is estimated at N x its stages x this many bytes
    const char *tag;        //!< the name of the engine in messages
} vfft_chain_engine_t;

//! The counts of one search, for the log.
typedef struct { int nsets, nord, cap, heats; long chains; } vfft_chain_stats_t;

/*! Lists every set of radices that composes L, each with its stages from small to large,
 *  behind `depth` fixed stages. `over` counts the sets that found no room. */
static void _vfft_chain_sets_rec(const vfft_chain_engine_t *e, int L, int i0, int depth, int *cur, int lead2,
                                 const int *ord, vfft_chain_t *out, int *n, int *over)
{
    int i;
    if (L == 1)
    {
        if (depth < 2) return;
        if (*n >= VFFT_CHAIN_SETS_MAX) { (*over)++; return; }
        memset(&out[*n], 0, sizeof out[*n]);
        memcpy(out[*n].R, cur, sizeof(int) * (size_t)depth);
        out[*n].n = depth;
        out[*n].lead2 = lead2;
        (*n)++;
        return;
    }
    if (depth >= VFFT_CHAIN_MAX_K) return;
    for (i = i0; i < e->npool; i++)
        if (L % ord[i] == 0)
        {
            cur[depth] = ord[i];
            _vfft_chain_sets_rec(e, L / ord[i], i, depth + 1, cur, lead2, ord, out, n, over);
        }
}
//! Sorts the stages behind the fixed ones from small to large.
static void vfft_chain_sortval(vfft_chain_t *f)
{
    int i, j, t;
    for (i = f->lead2 + 1; i < f->n; i++)
        for (j = i; j > f->lead2 && f->R[j] < f->R[j - 1]; j--)
        { t = f->R[j]; f->R[j] = f->R[j - 1]; f->R[j - 1] = t; }
}
/*! From the small-to-large ordering: moves the second-lowest radix to the first free place and
 *  keeps the rest from small to large. Returns 0 when the set has one radix value only. */
static int vfft_chain_second_first(vfft_chain_t *f)
{
    int q = f->lead2 + 1, r, v;
    while (q < f->n && f->R[q] == f->R[f->lead2]) q++;
    if (q >= f->n) return 0;
    v = f->R[q];
    for (r = q; r > f->lead2; r--) f->R[r] = f->R[r - 1];
    f->R[f->lead2] = v;
    return 1;
}
//! Steps to the next distinct ordering of the free stages. Returns 0 after the last.
static int vfft_chain_next(vfft_chain_t *f)
{
    int i = f->n - 2, j, t;
    while (i >= f->lead2 && f->R[i] >= f->R[i + 1]) i--;
    if (i < f->lead2) return 0;
    j = f->n - 1;
    while (f->R[j] <= f->R[i]) j--;
    t = f->R[i]; f->R[i] = f->R[j]; f->R[j] = t;
    for (i = i + 1, j = f->n - 1; i < j; i++, j--) { t = f->R[i]; f->R[i] = f->R[j]; f->R[j] = t; }
    return 1;
}
//! Counts the distinct orderings of a set.
static long vfft_chain_norders(const vfft_chain_t *f)
{
    vfft_chain_t s = *f;
    long r = 1;
    int i, k = f->n - f->lead2, run = 1;
    vfft_chain_sortval(&s);
    for (i = 2; i <= k; i++) r *= i;
    for (i = f->lead2 + 1; i <= f->n; i++)
    {
        if (i < f->n && s.R[i] == s.R[i - 1]) { run++; continue; }
        for (int q = 2; q <= run; q++) r /= q;
        run = 1;
    }
    return r;
}
//! Writes a chain as text, like 9.5.7.
static void vfft_chain_str(const vfft_chain_t *f, char *b, size_t sz)
{
    int i, off = 0;
    b[0] = 0;
    for (i = 0; i < f->n && off < (int)sz - 4; i++)
        off += snprintf(b + off, sz - (size_t)off, "%s%d", i ? "." : "", f->R[i]);
}

//! What one tournament passes to the heat of the engine.
typedef struct { const vfft_chain_engine_t *e; vfft_chain_t *f; int fix; } _vfft_chain_hc_t;
//! The heat of a tournament: the heat of the engine, on this list of chains.
static void _vfft_chain_heat(void *v, const int *idx, int n, double *ns)
{
    _vfft_chain_hc_t *h = (_vfft_chain_hc_t *)v;
    h->e->heat(h->e->hctx, h->f, idx, n, h->fix, ns);
}
/*! Runs a tournament over the chains f[idx[0..n)] on the heat of the engine
 *  (il/planning/heats.h). The best `keep` of the last heat go to top, the fastest first.
 *  Returns how many were written. */
static int vfft_chain_tourney(const vfft_chain_engine_t *e, vfft_chain_t *f, const int *idx, int n, int fix,
                              int cap, int keep, int carry, int *top, int *heats)
{
    _vfft_chain_hc_t h;
    h.e = e; h.f = f; h.fix = fix;
    return vfft_heats_run(_vfft_chain_heat, &h, idx, n, cap, keep, carry, top, NULL, heats);
}
/*! Orders a set stage by stage. At each place, each radix that is still free is tried there,
 *  with the rest from small to large behind it, and the fastest chain fixes the place. *f is
 *  left in the ordering that was found. */
static void vfft_chain_stagewise(const vfft_chain_engine_t *e, vfft_chain_t *f, int cap, int *heats)
{
    vfft_chain_t c[VFFT_CHAIN_MAX_K];
    int idx[VFFT_CHAIN_MAX_K], p, q, nc, top;
    vfft_chain_sortval(f);
    for (p = f->lead2; p < f->n - 1; p++)
    {
        nc = 0;
        for (q = p; q < f->n; q++)
        {
            int r;
            if (q > p && f->R[q] == f->R[q - 1]) continue; //! the same radix: the same chain
            c[nc] = *f;
            for (r = q; r > p; r--) c[nc].R[r] = c[nc].R[r - 1];
            c[nc].R[p] = f->R[q];
            idx[nc] = nc;
            nc++;
        }
        if (nc < 2) continue;
        if (vfft_chain_tourney(e, c, idx, nc, 0, cap, 1, 1, &top, heats) == 1)
            *f = c[top];
    }
}

/*!
 * @brief Searches the chains of N and returns the finalists.
 *
 * @param e    the engine: its radices, its heat and its memory budget
 * @param N    the length
 * @param fin  receives the finalists, at most VFFT_CHAIN_FIN_MAX, each once
 * @param st   receives the counts of the search; may be NULL
 * @return how many finalists were written; 0 when N has no chain, or when out of memory
 */
static int vfft_chain_search(const vfft_chain_engine_t *e, int N, vfft_chain_t *fin, vfft_chain_stats_t *st)
{
    vfft_chain_t *sets = (vfft_chain_t *)vfft_plain_malloc(sizeof(vfft_chain_t) * VFFT_CHAIN_SETS_MAX), *ent = NULL;
    vfft_chain_t rep[3], cand[VFFT_CHAIN_FIN_MAX];
    int *ord = (int *)vfft_plain_malloc(sizeof(int) * (size_t)(e->npool > 0 ? e->npool : 1));
    int cur[VFFT_CHAIN_MAX_K], ns = 0, over = 0, i, nmax = 2, cap, top[6], best[3], nt, nb = 0, ne = 0, nc = 0,
        heats = 0, nf = 0;
    long chains = 0;
    size_t per;
    if (st) memset(st, 0, sizeof *st);
    if (!sets || !ord) { free(sets); free(ord); return 0; }
    for (i = 0; i < e->npool; i++) ord[i] = e->pool[i];
    for (i = 1; i < e->npool; i++) //! the radices from small to large, so that the stages of a set come out sorted
        for (int j = i; j > 0 && ord[j] < ord[j - 1]; j--) { const int t = ord[j]; ord[j] = ord[j - 1]; ord[j - 1] = t; }
    memset(cur, 0, sizeof cur);
    //! A Rader prime is the fixed first stage, or the second where a single 2 leads.
    if (e->leadp > 1 && N % e->leadp == 0)
    {
        const int M = N / e->leadp;
        if (e->lead2 && (M & 1) == 0 && ((M >> 1) & 1))
        {
            cur[0] = 2; cur[1] = e->leadp;
            _vfft_chain_sets_rec(e, M >> 1, 0, 2, cur, 2, ord, sets, &ns, &over);
        }
        else
        {
            cur[0] = e->leadp;
            _vfft_chain_sets_rec(e, M, 0, 1, cur, 1, ord, sets, &ns, &over);
        }
    }
    else if (e->nhead > 0)
    {
        for (i = 0; i < e->nhead; i++)
            if (N % e->head[i] == 0)
            {
                cur[0] = e->head[i];
                _vfft_chain_sets_rec(e, N / e->head[i], 0, 1, cur, 1, ord, sets, &ns, &over);
            }
    }
    else
    {
        //! A single factor 2 is the fixed first stage.
        if (e->lead2 && (N & 1) == 0 && ((N >> 1) & 1))
        {
            cur[0] = 2;
            _vfft_chain_sets_rec(e, N >> 1, 0, 1, cur, 1, ord, sets, &ns, &over);
        }
        _vfft_chain_sets_rec(e, N, 0, 0, cur, 0, ord, sets, &ns, &over);
    }
    free(ord);
    if (over)
        fprintf(stderr, "%s N=%d: chain radix-set storage (%d) exceeded, %d set(s) not raced\n",
                e->tag, N, VFFT_CHAIN_SETS_MAX, over);
    if (ns == 0) { free(sets); return 0; }
    for (i = 0; i < ns; i++)
    {
        chains += vfft_chain_norders(&sets[i]);
        if (sets[i].n > nmax) nmax = sets[i].n;
    }
    //! The size of a heat, from the memory that its plans may hold together.
    per = (size_t)N * e->per_stage_point * (size_t)nmax;
    cap = (int)(e->budget / (per ? per : 1));
    if (cap > VFFT_CHAIN_HEAT) cap = VFFT_CHAIN_HEAT;
    if (cap < 2) cap = 2;
    //! Level 1. Every set in two orderings: its lowest radix first, its second-lowest first.
    {
        int *idx = (int *)vfft_plain_malloc(sizeof(int) * 2u * (size_t)ns);
        int *eset = (int *)vfft_plain_malloc(sizeof(int) * 2u * (size_t)ns);
        ent = (vfft_chain_t *)vfft_plain_malloc(sizeof(vfft_chain_t) * 2u * (size_t)ns);
        if (!idx || !eset || !ent) { free(idx); free(eset); free(ent); free(sets); return 0; }
        for (i = 0; i < ns; i++)
        {
            ent[ne] = sets[i];
            vfft_chain_sortval(&ent[ne]);
            eset[ne] = i; idx[ne] = ne; ne++;
            ent[ne] = ent[ne - 1];
            if (vfft_chain_second_first(&ent[ne])) { eset[ne] = i; idx[ne] = ne; ne++; }
        }
        nt = vfft_chain_tourney(e, ent, idx, ne, 1, cap, 6, cap >= 12 ? 3 : 1, top, &heats);
        //! The three best sets, each by its better ordering.
        for (i = 0; i < nt && nb < 3; i++)
        {
            int k, seen = 0;
            for (k = 0; k < nb; k++) if (best[k] == eset[top[i]]) seen = 1;
            if (seen) continue;
            best[nb] = eset[top[i]];
            rep[nb] = ent[top[i]];
            nb++;
        }
        free(idx); free(eset);
    }
    //! Level 2. The orderings of each of the best sets.
    for (i = 0; i < nb; i++)
    {
        vfft_chain_t s = rep[i];
        const long no = vfft_chain_norders(&s);
        if (no <= 1)
        {
            if (nc < VFFT_CHAIN_FIN_MAX) cand[nc++] = s;
        }
        else if (no <= VFFT_CHAIN_ORD_EXH)
        {
            vfft_chain_t *ords = (vfft_chain_t *)vfft_plain_malloc(sizeof(vfft_chain_t) * (size_t)no);
            int *idx = (int *)vfft_plain_malloc(sizeof(int) * (size_t)no), no2 = 0, t2[2], g;
            if (ords && idx)
            {
                vfft_chain_sortval(&s);
                do { ords[no2] = s; idx[no2] = no2; no2++; } while (no2 < no && vfft_chain_next(&s));
                g = vfft_chain_tourney(e, ords, idx, no2, 0, cap, 2, cap >= 8 ? 2 : 1, t2, &heats);
                for (int k = 0; k < g && nc < VFFT_CHAIN_FIN_MAX; k++) cand[nc++] = ords[t2[k]];
            }
            free(ords); free(idx);
        }
        else
        {
            vfft_chain_t g = s;
            char cs[64];
            vfft_chain_str(&s, cs, sizeof cs);
            fprintf(stderr, "%s N=%d: chain set %s has %ld orderings (> %d): ordered stage by stage "
                            "(measured, not exhaustive)\n", e->tag, N, cs, no, VFFT_CHAIN_ORD_EXH);
            vfft_chain_stagewise(e, &g, cap, &heats);
            if (nc < VFFT_CHAIN_FIN_MAX) cand[nc++] = g;
            //! And the ordering that level 1 raced.
            if (nc < VFFT_CHAIN_FIN_MAX && memcmp(g.R, s.R, sizeof g.R)) cand[nc++] = s;
        }
    }
    //! Level 3. The finalists, each once.
    for (i = 0; i < nc; i++)
    {
        int k, dup = 0;
        for (k = 0; k < i; k++)
            if (cand[k].n == cand[i].n && !memcmp(cand[k].R, cand[i].R, sizeof(int) * (size_t)cand[i].n)) dup = 1;
        if (!dup) fin[nf++] = cand[i];
    }
    if (st) { st->nsets = ns; st->nord = ne; st->cap = cap; st->heats = heats; st->chains = chains; }
    free(ent);
    free(sets);
    return nf;
}

#endif // VFFT_IL_CHAIN_SEARCH_H
