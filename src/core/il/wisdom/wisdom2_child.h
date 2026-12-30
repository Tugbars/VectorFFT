/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/*!
 * @file wisdom2_child.h
 * @brief How the plan of one pass of a 2D or 3D plan is stored: on the row of its parent.
 *
 * Why. A plan that a 2D or 3D create builds for one of its own passes is a part of that
 * request, and not a request of its own. Such child plans are the row plan at N2, the turn
 * plan at N1, the row plan of the skewed pass, the turned prime column plan, and, in 3D,
 * the 2D plan of a plane and its row plan. A child is created against a private store, in
 * memory and never saved. It races there when the row of the parent holds nothing for it,
 * and every row that it records travels on the row of the parent, under a prefix. So a 2D
 * or 3D create never reads or writes a 1D row, and a 1D row never serves a pass of a 2D
 * plan: a transform inside a larger one does not behave as it does alone.
 *
 * The tokens. Row i of the child's store, counted from 1 in the order of the store, is
 * written on the parent row as
 * @verbatim
 *   <pre>k<i>=<its key, with commas for spaces>
 *                               rp_k1=t=c2c,n=48,q=1,ord=nat,place=ip,role=comp,lay=il
 *   <pre><i>_<name>=<value>     one for each payload token: rp_1_il_route=ztt
 * @endverbatim
 * So whatever the child recorded comes back whole: the row of its engine, the row of the
 * backward kernel forms, the row of a prime method, the fs_ tokens of the child of a
 * four-step. A 2D row that carries its own children goes under the plane_ prefix of a 3D
 * row with no special case. The prefixes:
 * @verbatim
 *   rp_           the row plan ("row_" would meet the fs_row_ tokens of a four-step child)
 *   turn_, csk_, tpc_, plane_
 *                 the turn plan, the row plan of the skewed pass, the turned prime column
 *                 plan, the 2D plan of a plane
 *   one_          on the row of a contiguous batch of the float library: the plan of one of its
 *                 transforms, at the thread counts at which the batch builds it
 *   dst_, dct_    the 1D real FFT inside a real-to-real transform: dst_ in DST-II and
 *                 DST-III (il/real/dst.h) and in DST-I, dct_ in DCT-I
 *                 (il/real/dct1_dst1.h). It is the same rule one rank lower: a real-to-real
 *                 create never reads or writes an R2C or a C2R row (il/real/real_child.h).
 * @endverbatim
 * The flow. The parent create fills the child's store from its own row; the store stays
 * empty when the row has no tokens under the prefix. It creates the child against that
 * store, with nothing saved, and with its own setting to measure again. At its end it puts
 * the rows of the store back on its row, when this process recorded a row of the store (the
 * child raced), or when the row held nothing for the child yet. The parent row is recorded
 * again and saved, as any winner is. The copies of a child plan are created against the
 * same store, so they repeat the plan of the child.
 */
#ifndef VFFT_IL_WISDOM2_CHILD_H
#define VFFT_IL_WISDOM2_CHILD_H

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "common/wisdom/wisdom2.h"
#include "common/wisdom/wisdom2_rank_rows.h" // vw2__2d_stamp_date: the date of the shortlist row
#include "vfft_internal.h"

//! Makes an empty private store: rows are recorded in memory, with no directory and no save.
static struct vfft_wisdom_s *vfft_child_store_new(void)
{
    struct vfft_wisdom_s *S = (struct vfft_wisdom_s *)vfft_plain_calloc(1, sizeof *S);
    if (S)
        S->vw2.writable = 1; //! accepted in memory only
    return S;
}
//! Frees a private store.
static void vfft_child_store_free(struct vfft_wisdom_s *S)
{
    if (S)
        _vfft_wisdom_free((vfft_wisdom *)S);
}

/*! Tells whether `name` is a child token under the prefix pre: <pre>k<i>, with *rest NULL, or
 *  <pre><i>_<rest>. lp is the length of pre. Returns 1, with the index in *idx. */
static int vfft__child_tok(const char *name, const char *pre, size_t lp, int *idx, const char **rest)
{
    const char *p;
    char *end;
    long i;
    if (strncmp(name, pre, lp))
        return 0;
    p = name + lp;
    if (*p == 'k' && p[1] >= '1' && p[1] <= '9')
    {
        i = strtol(p + 1, &end, 10);
        if (*end || i <= 0 || i > 4096)
            return 0;
        *idx = (int)i;
        *rest = NULL;
        return 1;
    }
    if (*p < '1' || *p > '9')
        return 0;
    i = strtol(p, &end, 10);
    if (*end != '_' || !end[1] || i <= 0 || i > 4096)
        return 0;
    *idx = (int)i;
    *rest = end + 1;
    return 1;
}

//! Returns 1 when the parent row holds the rows of a child under pre.
static int vfft_child_row_has(const vw2_rec_t *parent, const char *pre)
{
    const size_t lp = strlen(pre);
    const char *rest;
    int i, idx;
    if (!parent)
        return 0;
    for (i = 0; i < parent->ntok; i++)
        if (parent->tok[i].sect == 1 && vfft__child_tok(parent->tok[i].name, pre, lp, &idx, &rest) && !rest)
            return 1;
    return 0;
}

/*! Makes the store of a child from the tokens of the parent row under pre. The store is empty
 *  when the row is NULL or holds none, and when the tokens do not parse, which drops them
 *  whole: in both cases the child races. Rows that come from the parent do not count as
 *  recorded by this process. Returns NULL only when memory runs out. */
static struct vfft_wisdom_s *vfft_child_store_from_row(const vw2_rec_t *parent, const char *pre)
{
    const size_t lp = strlen(pre);
    struct vfft_wisdom_s *S = vfft_child_store_new();
    const char *rest;
    int i, k, n = 0, idx, ok = 1;
    if (!S || !parent)
        return S;
    for (i = 0; i < parent->ntok; i++)
        if (parent->tok[i].sect == 1 && vfft__child_tok(parent->tok[i].name, pre, lp, &idx, &rest) && idx > n)
            n = idx;
    for (k = 1; k <= n && ok; k++)
    {
        vw2_rec_t r;
        char kb[320];
        int have_key = 0;
        memset(&r, 0, sizeof r);
        for (i = 0; i < parent->ntok && ok; i++)
        {
            if (parent->tok[i].sect != 1 || !vfft__child_tok(parent->tok[i].name, pre, lp, &idx, &rest) || idx != k)
                continue;
            //! The key: its commas become spaces again.
            if (!rest)
            {
                size_t j;
                snprintf(kb, sizeof kb, "%s", parent->tok[i].val);
                for (j = 0; kb[j]; j++)
                    if (kb[j] == ',') kb[j] = ' ';
                have_key = (vw2__key_parse(kb, &r.key) == 1);
            }
            else if (vw2_rec_set(&r, 1, rest, parent->tok[i].val) != VW2_OK)
                ok = 0;
        }
        if (!have_key || !ok || vw2_bank(&S->vw2, &r) != VW2_OK)
        {
            vw2_rec_free(&r);
            ok = 0;
        }
    }
    if (!ok)
    {
        vfft_child_store_free(S);
        return vfft_child_store_new();
    }
    vw2_disown(&S->vw2); //! from the parent row: not recorded here
    return S;
}

//! Returns the parent row with exactly this key; NULL when there is none.
static const vw2_rec_t *vfft_child_parent_row(const vw2_store_t *st, const vw2_key_t *key)
{
    int i;
    if (!st)
        return NULL;
    for (i = 0; i < st->nrec; i++)
        if (vw2_key_eq(&st->rec[i].key, key))
            return &st->rec[i];
    return NULL;
}
//! Makes the store of a child for the parent at key, from the tokens of that row.
static struct vfft_wisdom_s *vfft_child_store_for(const vw2_store_t *st, const vw2_key_t *key, const char *pre)
{
    return vfft_child_store_from_row(vfft_child_parent_row(st, key), pre);
}

//! Returns 1 when this process recorded a row of the store: the child raced.
static int vfft_child_store_raced(const struct vfft_wisdom_s *S)
{
    int i;
    if (!S)
        return 0;
    for (i = 0; i < S->vw2.nrec; i++)
        if (S->vw2.rec[i].own)
            return 1;
    return 0;
}

/*! Writes the rows of the store as tokens of nr under pre, in the form of the file header.
 *  Returns 1 when every token was set. */
static int vfft__child_rows_onto(vw2_rec_t *nr, const char *pre, const struct vfft_wisdom_s *S)
{
    char nm[128], kb[320];
    int i, t;
    for (i = 0; i < S->vw2.nrec; i++)
    {
        const vw2_rec_t *r = &S->vw2.rec[i];
        size_t j;
        vw2__key_format(&r->key, kb, sizeof kb);
        for (j = 0; kb[j]; j++)
            if (kb[j] == ' ') kb[j] = ',';
        if (snprintf(nm, sizeof nm, "%sk%d", pre, i + 1) >= (int)sizeof nm || vw2_rec_set(nr, 1, nm, kb) != VW2_OK)
            return 0;
        for (t = 0; t < r->ntok; t++)
        {
            if (r->tok[t].sect != 1)
                continue;
            if (snprintf(nm, sizeof nm, "%s%d_%s", pre, i + 1, r->tok[t].name) >= (int)sizeof nm ||
                vw2_rec_set(nr, 1, nm, r->tok[t].val) != VW2_OK)
                return 0;
        }
    }
    return 1;
}

/*! Puts the rows of a child's store on the parent row under pre, in place of the tokens that
 *  the row had under pre, and records the parent row again; pointers into the store are
 *  stale after that. It does so only when the child raced, or when the row held nothing for
 *  the child. Returns 1 when the row changed. */
static int vfft_child_row_update(vw2_store_t *st, const vw2_key_t *key, const char *pre,
                                 const struct vfft_wisdom_s *S)
{
    const size_t lp = strlen(pre);
    const vw2_rec_t *row;
    const char *rest;
    vw2_rec_t nr;
    int i, idx;
    if (!S || !st || S->vw2.nrec == 0)
        return 0;
    row = vfft_child_parent_row(st, key);
    if (!row)
        return 0;
    if (!vfft_child_store_raced(S) && vfft_child_row_has(row, pre))
        return 0;
    memset(&nr, 0, sizeof nr);
    nr.key = row->key;
    for (i = 0; i < row->ntok; i++)
    {
        if (row->tok[i].sect == 1 && vfft__child_tok(row->tok[i].name, pre, lp, &idx, &rest))
            continue;
        if (vw2_rec_set(&nr, row->tok[i].sect, row->tok[i].name, row->tok[i].val) != VW2_OK)
            goto fail;
    }
    if (!vfft__child_rows_onto(&nr, pre, S))
        goto fail;
    if (vw2_bank(st, &nr) != VW2_OK)
        goto fail;
    return 1;
fail:
    vw2_rec_free(&nr);
    fprintf(stderr, "[wisdom2] a child's recipe (%s) could not be put on its parent's row: "
                    "that child races again at the next create\n", pre);
    return 0;
}

/*!
 * @brief The most candidates of a shortlist.
 *
 * Why a shortlist. The 1D plan that a 2D plan runs as one of its passes is raced as a 1D
 * transform, and that race ranks its candidates in the same order for every plane with that
 * length. So it runs once for a length and a placement. The first plans of its ranking are
 * kept as one row. Each plane then times those candidates as its own pass, on its whole
 * transform at its own thread count (_il2d_child_final, il/rank2/il2d_tier.h), and records
 * the winner on its row under the prefix of the child, as before. The winner of the 1D race
 * is often not the best candidate inside a plane, by a few percent, and more so with
 * threads; the best is nearly always among the first few of the ranking.
 *
 * The row. Its key is t=c2c n=N q=1 ord=nat place=ip|oop role=shortlist lay=il, with
 * nthreads=T for the row plan of a real 2D plan, which is a batch created at the thread
 * count of the plane. It is the key of the 1D request that the candidates were raced as,
 * under a role of its own and in the 2D shard (vw2_shard_route, common/wisdom/wisdom2.h): no
 * 1D request reads it, and a 2D create still reads no 1D row.
 * @verbatim
 *   t=r2c, t=c2r   the row plan of a real 2D plan: the batch of N1 real transforms of N2.
 *                  Its one candidate is the stored plan of the 1D real request: the rows of
 *                  the store with q = 1. The row of the batch itself belongs to each plane.
 *   x0_, x1_       on a real row: the stored plan of the zr2c row engine of a real 2D plan,
 *                  for its engine 0 and its engine 1, whose complex child is raced as a
 *                  part of the real transform (_il2d_rowx_zr2c, il/rank2/il2d_real_plan.h).
 *                  The race of the row engines times them in every plane, and builds them
 *                  from these.
 *   nc=<count>     the number of candidates
 *   c<c>_          candidate c, from 1 in the order of the race: its whole stored plan, as
 *                  the rows of a child under this prefix (c1_k1=<key>, c1_1_il_route=...).
 *                  Candidate 1 is the winner of the race, with everything that its create
 *                  recorded. The others carry the row of their engine and, for a pair or a
 *                  chain of three, their own measured backward forms
 *                  (_k1_il_shortlist_stores, il/rank1/k1_commit.h).
 * @endverbatim
 * Only a store that names its build keeps a shortlist: a real store, with vw2.isa not 0. The
 * private store of a child, such as a 2D plane inside a 3D plan or the child of a
 * four-step, has none, and the children of such a plan race as they did.
 */
#define VFFT_SHORTLIST_MAX 8

/*! Returns 1 when this process recorded a row of the store with q = 1: the 1D plan raced. The
 *  store of a batch child holds the row of its batch as well, with q = the batch: that row
 *  is raced in each plane, and is no part of the shortlist. */
static int vfft_child_store_raced_q1(const struct vfft_wisdom_s *S)
{
    int i;
    if (!S)
        return 0;
    for (i = 0; i < S->vw2.nrec; i++)
        if (S->vw2.rec[i].own && S->vw2.rec[i].key.q == 1)
            return 1;
    return 0;
}
/*! Returns the rows of the store with q = 1 as a store of their own, not counted as recorded
 *  here; NULL when there are none, or when memory runs out. In the float library a lane-major
 *  row goes with them: it is the second pass of a split, a part of the one transform
 *  (il/rank1/il_prime_split_f32.h). */
static struct vfft_wisdom_s *vfft_child_store_q1(const struct vfft_wisdom_s *S)
{
    struct vfft_wisdom_s *C;
    int i, t, n = 0;
    if (!S || !(C = vfft_child_store_new()))
        return NULL;
    for (i = 0; i < S->vw2.nrec; i++)
    {
        const vw2_rec_t *r = &S->vw2.rec[i];
        vw2_rec_t nr;
        int ok = 1;
        if (r->key.q != 1 && !(VFFT_CX_BYTES == 8 && r->key.lay == VW2_LAY_LM))
            continue;
        memset(&nr, 0, sizeof nr);
        nr.key = r->key;
        for (t = 0; t < r->ntok && ok; t++)
            if (r->tok[t].sect == 1 && vw2_rec_set(&nr, 1, r->tok[t].name, r->tok[t].val) != VW2_OK)
                ok = 0;
        if (!ok || vw2_bank(&C->vw2, &nr) != VW2_OK)
        {
            vw2_rec_free(&nr);
            vfft_child_store_free(C);
            return NULL;
        }
        n++;
    }
    if (!n)
    {
        vfft_child_store_free(C);
        return NULL;
    }
    vw2_disown(&C->vw2);
    return C;
}

/*! Builds the key of a shortlist row. t is VW2_T_C2C, or VW2_T_R2C or VW2_T_C2R for a real row
 *  plan. T is the thread count that the child plan is created at: one for a complex child;
 *  for the real row batch that of the plane, whose rows of one transform are raced and
 *  stored at that count. */
static void vfft_shortlist_key(int t, int N, int inplace, int T, vw2_key_t *k)
{
    memset(k, 0, sizeof *k);
    k->t = (uint8_t)t;
    k->nthreads = (uint8_t)(T > 1 ? T : 0);
    k->rank = 1;
    k->n[0] = N;
    k->q = 1;
    k->ord = VW2_ORD_NAT;
    k->pl = inplace ? VW2_PL_IP : VW2_PL_OOP;
    k->role = VW2_ROLE_SHORTLIST;
    k->lay = VW2_LAY_IL;
}
//! Returns the number of candidates that the row at (t, N, placement, T) names; 0 = no row.
static int vfft_shortlist_count(const vw2_store_t *st, int t, int N, int inplace, int T)
{
    const vw2_rec_t *r;
    const char *v;
    vw2_key_t k;
    int n;
    if (!st)
        return 0;
    vfft_shortlist_key(t, N, inplace, T, &k);
    r = vfft_child_parent_row(st, &k);
    v = r ? vw2_rec_get(r, "nc") : NULL;
    n = v ? atoi(v) : 0;
    return n < 0 ? 0 : n > VFFT_SHORTLIST_MAX ? VFFT_SHORTLIST_MAX : n;
}
/*! Returns candidate c, from 1, as a private store that a create replays; NULL when the row
 *  names no such candidate, or its tokens do not parse. */
static struct vfft_wisdom_s *vfft_shortlist_get(const vw2_store_t *st, int t, int N, int inplace, int T, int c)
{
    struct vfft_wisdom_s *S;
    vw2_key_t k;
    char pre[16];
    if (c < 1 || c > vfft_shortlist_count(st, t, N, inplace, T))
        return NULL;
    vfft_shortlist_key(t, N, inplace, T, &k);
    snprintf(pre, sizeof pre, "c%d_", c);
    S = vfft_child_store_from_row(vfft_child_parent_row(st, &k), pre);
    if (S && S->vw2.nrec == 0)
    {
        vfft_child_store_free(S);
        S = NULL;
    }
    return S;
}
/*! Makes sure that the row at (t, N, placement, T) exists: where the store has none, an empty
 *  one with nc=0 is recorded. Returns 1 when the row is there. */
static int vfft_shortlist_ensure(vw2_store_t *st, int t, int N, int inplace, int T)
{
    vw2_rec_t nr;
    vw2_key_t k;
    if (!st)
        return 0;
    vfft_shortlist_key(t, N, inplace, T, &k);
    if (vfft_child_parent_row(st, &k))
        return 1;
    memset(&nr, 0, sizeof nr);
    nr.key = k;
    if (vw2_rec_set(&nr, 1, "nc", "0") != VW2_OK || vw2_rec_set(&nr, 2, "src", "race") != VW2_OK)
    {
        vw2_rec_free(&nr);
        return 0;
    }
    vw2__2d_stamp_date(&nr);
    if (vw2_bank(st, &nr) != VW2_OK)
    {
        vw2_rec_free(&nr);
        return 0;
    }
    return 1;
}
/*! Records the stores of the candidates, S[0..n), as the row at (t, N, placement, T), in
 *  place of an older one. Returns 1 when it is recorded; the caller saves the store. */
static int vfft_shortlist_put(vw2_store_t *st, int t, int N, int inplace, int T, struct vfft_wisdom_s *const *S, int n)
{
    vw2_rec_t nr;
    char pre[16], v[16];
    int c;
    if (!st || n < 1)
        return 0;
    if (n > VFFT_SHORTLIST_MAX)
        n = VFFT_SHORTLIST_MAX;
    memset(&nr, 0, sizeof nr);
    vfft_shortlist_key(t, N, inplace, T, &nr.key);
    snprintf(v, sizeof v, "%d", n);
    if (vw2_rec_set(&nr, 1, "nc", v) != VW2_OK)
        goto fail;
    for (c = 0; c < n; c++)
    {
        snprintf(pre, sizeof pre, "c%d_", c + 1);
        if (!S[c] || S[c]->vw2.nrec == 0 || !vfft__child_rows_onto(&nr, pre, S[c]))
            goto fail;
    }
    if (vw2_rec_set(&nr, 2, "src", "race") != VW2_OK)
        goto fail;
    vw2__2d_stamp_date(&nr);
    if (vw2_bank(st, &nr) != VW2_OK)
        goto fail;
    return 1;
fail:
    vw2_rec_free(&nr);
    fprintf(stderr, "[wisdom2] the shortlist at N=%d could not be banked: the next plane with that length races it again\n", N);
    return 0;
}

#endif // VFFT_IL_WISDOM2_CHILD_H
