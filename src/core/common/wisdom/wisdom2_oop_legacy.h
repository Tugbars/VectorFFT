/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/*!
 * @file wisdom2_oop_legacy.h
 * @brief An older, frozen table format for the rows of the 1D complex transform: its entry,
 *        its table, its loader and its lookups.
 *
 * What is still used. The entry, vfft_oop_wisdom_entry_t, is the form in which the
 * interleaved creates hold the row of one transform in memory: il/wisdom/wisdom2_oop_il.h
 * turns it into the record of the interleaved layout (vfft_oop_il_from_legacy). The table
 * and its lookups serve a create only when the store is switched off for these rows
 * (vw2_off_oop, common/plan/vfft_internal.h), and no code sets that. Nothing writes this
 * format: rows are recorded in the wisdom store (common/wisdom/wisdom2.h). The format has no
 * layout in it, so the file is in common/.
 *
 * The format of the file. One entry on a line; a line that begins with '#' and an empty line
 * are skipped:
 * @verbatim
 *     N K kind [parameters] ns
 *
 *   kind 0   LEAF       no parameters
 *                       64 512 0 117350.0
 *   kind 1   BAILEY2    R1 R2 t1p
 *                       1024 120 1 32 32 1 185550.0
 *   kind 2   MODEB      nf f0..f(nf-1) v0..v(nf-1)
 *                       1024 256 2 5 4 4 4 4 4 0 2 2 2 2 502460.0
 *   kind 3   BAILEY2V   sp_route sp_R1 sp_R2 il_route il_R1 il_R2, and optional tokens
 *   kind 4   ZSPLIT     the row of a retired engine: the line is skipped
 *   kind 5   ZR2C       zr_kv
 * @endverbatim
 * The kinds are those of common/abi/route_ids.h. t1p is the twiddle variant of the second
 * pass of BAILEY2: 0 flat, 1 log3. v0..v(nf-1) are the twiddle variants of the stages of
 * MODEB: 0 flat, 1 log3, 2 T1S. ns is the measured time, for information: only
 * vfft_oop_wisdom_lookup_ord reads it.
 */
#ifndef VFFT_WISDOM2_OOP_LEGACY_H
#define VFFT_WISDOM2_OOP_LEGACY_H

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "common/abi/route_ids.h" // VFFT_OOP_KIND_*, VFFT_K1_SP_CCOL

// The most entries of a table.
#ifndef VFFT_OOP_WISDOM_MAX
#define VFFT_OOP_WISDOM_MAX 1024
#endif
//! The most stages of a MODEB entry in the format.
#define VW2_OOP_LEGACY_MAX_STAGES 16

/*!
 * @brief One entry: the row of one length, in the form of the older format.
 *
 * The fields of kinds 0 to 2 describe a plan of the batch transform. Kind 3, BAILEY2V, is
 * the row of one transform, and holds the choices of both layouts side by side: when this
 * format was made, the layout of the buffers was known only at the execute.
 * @verbatim
 *   K             Kinds 0 to 2: the batch count. Kind 3: the count of the run that gave ns:
 *                 1 for a row timed by the interleaved engine, and the lane count, 4 or 8,
 *                 for a row of the split engine alone; never a count of the caller. The
 *                 lookup of kind 3 does not read it: one such row for each N.
 *   kind 3 line   N K 3 sp_route sp_R1 sp_R2 il_route il_R1 il_R2 ns, with the engine
 *                 numbers of common/abi/route_ids.h (VFFT_K1_SP_*, VFFT_K1_IL_*)
 *   il_c3         il_route = the chain of three: R2 of the kernel without twiddles, then the
 *                 two middle radices A and B; in a row, il_chain=R2.A.B. Zeros = absent.
 *   il_fl         il_route = the flat chain: its radices, il_flat=R0.R1..., in il_fl_n
 *                 stages (0 = absent). il_flf holds the form letter of each stage,
 *                 il_forms=.
 *   il_tw         The measured tile width in complex values, il_tw=; 0 = no tile. For the
 *                 flat chain and for ZTURN-T.
 *   il_zt         il_route = ZTURN-T: its chain, il_ztt=R0.R1..., in il_zt_n stages (0 =
 *                 absent).
 *   place_ip      1 = the row has place=ip: the row of the in-place request, measured in
 *                 place. 0 = place=oop.
 *   nthreads      The thread count of the plan (nthreads=T, format 1.3): a plan for several
 *                 threads has a row of its own. 0 or 1 = one thread.
 *   ord_scr       1 = the row has ord=scr: the flat chain for scrambled order, with its own
 *                 chain and forms, measured for that order. 0 = ord=nat.
 *   il_kv         The kernel forms of the pair, packed as VFFT_IL_KV_PACK packs them
 *                 (il/rank1/il2p.h): the form of the kernel with twiddles in the low four
 *                 bits, that of the kernel without in the next four. 0 = the plain kernel,
 *                 so a line without the token replays the plain kernels. A blocked form is
 *                 sensitive to where the code lands, so the choice is measured for each
 *                 binary. It overrides the blocked default that a create applies for radix
 *                 32 and above, and 0xF (VFFT_IL_KV_MONO) asks for the plain kernel there.
 *                 In the file it is an optional last token, after ns.
 *   il_kv_raced   1 = the forward forms were measured: the row carries il_kv, an explicit 0
 *                 included. 0 = a row with the pair only.
 *   cc_chain,     Kind 3 with sp_route = VFFT_K1_SP_CCOL: the column chain of the split
 *   cc_vars       layout, and the variants of its stages, each packed in one integer, as two
 *                 tokens before ns. cc_vars = 0 means none: the defaults.
 *   role          VW2_ROLE_COMP when the entry is the row of the choices inside a plan, and
 *                 not the winner of a request.
 *   zr_kv         Kind 5: the measured choice of the child plan of a real transform, two
 *                 bits for each transform and placement (vfft_zr2c_kv_get,
 *                 il/wisdom/wisdom2_oop_il.h). 0 = not measured: the default applies.
 * @endverbatim
 */
typedef struct {
    int    N;
    size_t K;
    int    kind;                                   //!< VFFT_OOP_KIND_*
    int    R1, R2;                                 //!< BAILEY2: the pair. Kind 3: the split pair
    int    t1p_variant;                            //!< BAILEY2, the second pass: 0 flat, 1 log3
    int    nf;                                     //!< MODEB: the number of stages
    int    factors[VW2_OOP_LEGACY_MAX_STAGES];     //!< MODEB: the radices
    int    variants[VW2_OOP_LEGACY_MAX_STAGES];    //!< MODEB: 0 flat, 1 log3, 2 T1S
    int    k1_sp_route, k1_il_route, il_R1, il_R2; //!< kind 3: the engines, the interleaved pair
    int    il_c3[3];                               //!< kind 3: the chain of three
    int    il_fl[10];                              //!< kind 3: the flat chain
    int    il_fl_n;
    char   il_flf[24];
    int    il_tw;                                  //!< the tile width; 0 = none
    int    il_zt[7];                               //!< kind 3: the chain of ZTURN-T
    int    il_zt_n;
    int    place_ip;                               //!< 1 = the in-place row
    int    nthreads;                               //!< the thread count; 0 or 1 = one
    int    ord_scr;                                //!< 1 = the row for scrambled order
    int    il_kv;
    int    il_kv_raced;                            //!< 1 = the forward forms were measured
    int    cc_chain;
    int    cc_vars;
    int    role;                                   //!< VW2_ROLE_COMP, or 0
    int    zr_kv;
    double ns;                                     //!< the measured time, for information
} vfft_oop_wisdom_entry_t;

//! The table of a file in the older format.
typedef struct {
    vfft_oop_wisdom_entry_t e[VFFT_OOP_WISDOM_MAX];
    int count;
} vfft_oop_wisdom_t;

//! Loads a file of the older format. Returns 0, or -1 when the file cannot be opened.
static inline int vfft_oop_wisdom_load(vfft_oop_wisdom_t *w, const char *path)
{
    FILE *f = fopen(path, "r");
    if (!f) return -1;
    w->count = 0;
    char line[512];
    while (fgets(line, sizeof line, f)) {
        char *s = line;
        while (*s == ' ' || *s == '\t') s++;
        if (*s == '#' || *s == '\n' || *s == '\r' || *s == '\0') continue;
        if (w->count >= VFFT_OOP_WISDOM_MAX) break;
        vfft_oop_wisdom_entry_t *e = &w->e[w->count];
        memset(e, 0, sizeof *e);
        char *carry = NULL; //! a token read ahead, which is the time
        char *tok = strtok(s, " \t\n\r");      if (!tok) continue; e->N = atoi(tok);
        tok = strtok(NULL, " \t\n\r");          if (!tok) continue; e->K = (size_t)strtoull(tok, NULL, 10);
        tok = strtok(NULL, " \t\n\r");          if (!tok) continue; e->kind = atoi(tok);
        int ok = 1;
        if (e->kind == VFFT_OOP_KIND_BAILEY2) {
            tok = strtok(NULL, " \t\n\r"); if (tok) e->R1 = atoi(tok); else ok = 0;
            tok = strtok(NULL, " \t\n\r"); if (tok) e->R2 = atoi(tok); else ok = 0;
            tok = strtok(NULL, " \t\n\r"); if (tok) e->t1p_variant = atoi(tok); else ok = 0;
        } else if (e->kind == VFFT_OOP_KIND_MODEB) {
            tok = strtok(NULL, " \t\n\r"); if (tok) e->nf = atoi(tok); else ok = 0;
            if (ok && (e->nf <= 0 || e->nf > VW2_OOP_LEGACY_MAX_STAGES)) ok = 0;
            for (int i = 0; ok && i < e->nf; i++) {
                tok = strtok(NULL, " \t\n\r");
                if (tok) e->factors[i] = atoi(tok); else ok = 0;
            }
            //! The variant of each stage follows the radices.
            for (int i = 0; ok && i < e->nf; i++) {
                tok = strtok(NULL, " \t\n\r");
                if (tok) e->variants[i] = atoi(tok); else ok = 0;
            }
        } else if (e->kind == VFFT_OOP_KIND_BAILEY2V) {
            //! Kind 3, one transform: sp_route sp_R1 sp_R2 il_route il_R1 il_R2.
            tok = strtok(NULL, " \t\n\r"); if (tok) e->k1_sp_route = atoi(tok); else ok = 0;
            tok = strtok(NULL, " \t\n\r"); if (tok) e->R1 = atoi(tok); else ok = 0;
            tok = strtok(NULL, " \t\n\r"); if (tok) e->R2 = atoi(tok); else ok = 0;
            tok = strtok(NULL, " \t\n\r"); if (tok) e->k1_il_route = atoi(tok); else ok = 0;
            tok = strtok(NULL, " \t\n\r"); if (tok) e->il_R1 = atoi(tok); else ok = 0;
            tok = strtok(NULL, " \t\n\r"); if (tok) e->il_R2 = atoi(tok); else ok = 0;
            /* A line of the column chain carries the packed chain, and then the packed variants,
             * before the time. An integer after the chain is the variants. A token with a '.'
             * is the time already, in a line written before the variants existed, and goes to
             * the read of the time below. */
            if (ok && e->k1_sp_route == VFFT_K1_SP_CCOL) {
                tok = strtok(NULL, " \t\n\r");
                if (tok) e->cc_chain = atoi(tok); else ok = 0;
                if (ok) {
                    char *t2 = strtok(NULL, " \t\n\r");
                    if (t2 && !strchr(t2, '.')) e->cc_vars = atoi(t2);
                    else carry = t2;
                }
            }
            /* K is the batch count that the row of the split layout runs, the lane count, and
             * never a count of the caller's transforms. Older lines carry 1 and still read. */
            if (ok && e->K != 1 && e->K != 4 && e->K != 8) ok = 0;
        } else if (e->kind == VFFT_OOP_KIND_ZSPLIT) {
            ok = 0; //! kind 4, the row of a retired engine: the line is skipped
        } else if (e->kind == VFFT_OOP_KIND_ZR2C) {
            /* Kind 5, a real transform of the interleaved layout: one packed token. atoi takes
             * "1234.0" as well, which a program that does not know the kind may have written
             * back in its place: it stops at the dot. */
            tok = strtok(NULL, " \t\n\r"); if (tok) e->zr_kv = atoi(tok); else ok = 0;
            if (ok && e->K != 1) ok = 0;
        }
        if (!ok) continue;
        tok = carry ? carry : strtok(NULL, " \t\n\r"); //! the time, which is optional
        e->ns = tok ? atof(tok) : 0.0;
        /* Kind 3: an optional il_kv after the time. Absent means 0, the plain kernels: what
         * every line from before this token gives. */
        if (e->kind == VFFT_OOP_KIND_BAILEY2V && tok) {
            tok = strtok(NULL, " \t\n\r");
            e->il_kv = tok ? atoi(tok) : 0;
            e->il_kv_raced = tok != NULL;
        }
        w->count++;
    }
    fclose(f);
    return 0;
}

//! Returns the entry of (N, K), or NULL.
static inline const vfft_oop_wisdom_entry_t *
vfft_oop_wisdom_lookup(const vfft_oop_wisdom_t *w, int N, size_t K)
{
    if (!w) return NULL;
    for (int i = 0; i < w->count; i++)
        if (w->e[i].N == N && w->e[i].K == K)
            return &w->e[i];
    return NULL;
}

/*! Returns the entry of one transform of length N: the kind 3 entry. The K column of such a
 *  line is the batch count of its run, so the lookup does not read it: one entry for each N. */
static inline const vfft_oop_wisdom_entry_t *
vfft_oop_wisdom_lookup_k1(const vfft_oop_wisdom_t *w, int N)
{
    if (!w) return NULL;
    for (int i = 0; i < w->count; i++)
        if (w->e[i].N == N &&
            w->e[i].kind == VFFT_OOP_KIND_BAILEY2V)
            return &w->e[i];
    return NULL;
}

/*! Returns the kind 5 entry of the real length N: the row of a real transform of the
 *  interleaved layout. Its K is 1. The row of its complex child of N / 2 is a complex row. */
static inline const vfft_oop_wisdom_entry_t *
vfft_oop_wisdom_lookup_zr2c(const vfft_oop_wisdom_t *w, int N)
{
    if (!w) return NULL;
    for (int i = 0; i < w->count; i++)
        if (w->e[i].N == N && w->e[i].K == 1 &&
            w->e[i].kind == VFFT_OOP_KIND_ZR2C)
            return &w->e[i];
    return NULL;
}

/*! Returns the order class of a kind: 1 = natural (LEAF, BAILEY2), 0 = scrambled (MODEB). It
 *  is what lets one (N, K) hold a natural and a scrambled entry side by side. */
static inline int vfft_oop_kind_natural(int kind) { return kind != VFFT_OOP_KIND_MODEB; }

/*! Returns the entry of (N, K) for an order: 1 = natural, 2 = scrambled, 0 = the faster of
 *  those present, by ns. The values are the VFFT_ORDER_* of the public header. An (N, K) can
 *  hold one entry of each class, so a request for an order is served from the table. */
static inline const vfft_oop_wisdom_entry_t *
vfft_oop_wisdom_lookup_ord(const vfft_oop_wisdom_t *w, int N, size_t K, int ord)
{
    if (!w) return NULL;
    const vfft_oop_wisdom_entry_t *best = NULL;
    for (int i = 0; i < w->count; i++) {
        const vfft_oop_wisdom_entry_t *e = &w->e[i];
        if (e->N != N || e->K != K) continue;
        if (e->kind == VFFT_OOP_KIND_BAILEY2V) continue; //! one transform: its own lookup
        if (e->kind == VFFT_OOP_KIND_ZSPLIT) continue;   //! the rows of a retired engine
        if (e->kind == VFFT_OOP_KIND_ZR2C) continue;     //! real transforms: their own lookup
        int nat = vfft_oop_kind_natural(e->kind);
        if (ord == 1 && !nat) continue;                  //! natural order is asked: not MODEB
        if (ord == 2 && nat)  continue;                  //! scrambled order is asked: MODEB only
        if (!best || e->ns < best->ns) best = e;         //! order 0: the fastest; else the only one
    }
    return best;
}

#endif // VFFT_WISDOM2_OOP_LEGACY_H
