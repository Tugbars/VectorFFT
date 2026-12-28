/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/*!
 * @file wisdom2_2d_il_reader.h
 * @brief The rows of the interleaved plans of rank 2 and above: their reading and writing.
 *
 * One plan, one row. The row of a 2D plan has the key t=c2c (t=r2c for a real plan) rank=2
 * n=N1xN2 q=1 ord= place=oop lay=il, and holds the measured choices of the plan as tokens. An
 * in-place real plan, and an in-place complex plan of the float library, have rows of their own,
 * place=ip; the complex plans of the double library use one row in both placements.
 * @verbatim
 *   chain=      the radices of the column pass, joined by dots. The chain is raced: the
 *               largest radices first is often not the fastest.
 *   wl=         the banded column walk: the width of a band in rows; 0 = no bands
 *   tf=         1 = the row pass is folded into the walk, band by band (complex only)
 *   ro=         how the rows run: 0 = one call of the row plan for each row, 2 = one kernel
 *               call over a run of rows, 3 = the two passes of the row plan over chunks
 *   cmt=        the column pass on the threads of the plan: 1 = threaded, 0 = serial. A row
 *               from before format 1.3 names the thread count in cmtt=.
 *   blu=        the choice for N1: 0 = the chain of N1 won; M > 0 = a Bluestein of length M
 *               on the column axis won, and chain= is then the chain of M
 *   forms=      the kernel form of each stage of the chain; bluforms= those of the inner
 *               chain of that Bluestein
 *   sw=, mtarm=, msw=
 *               the strip width of the serial walk without bands; the threaded form, and
 *               the width of its strips
 *   tpc=        the turned prime column pass
 *   zcp=, ztile=, zlanes=, zthr=, zph=
 *               a lane-major 1D batch that runs on ZCP and not on the column pass: its chain, its
 *               tile, the lanes at a time, its threads, and 1 where they cut the transform
 *               (il/rank1/zcv.h)
 *   rx=, rxs=   the row engine of a real plan (il/rank2/il2d_real_plan.h)
 *   srow=       float, natural order: the walk that runs the rows first, each to its scrambled
 *               place: the chain and the form of it, or 0 where another walk won
 *               (il/rank2/il2d_srow.h)
 *   s=, cmts=, cmtp=
 *               rank 3 and above: the structure of the plan, the structure of its threaded
 *               form, and the workers of its plane phase (il/rank3/fftnd_il.h)
 *   nsp=        float, rank 3 and above: 1 = the strips of the first axis store past the cache
 * @endverbatim
 * A token that is absent means not measured, and a reader reports it as -1. The lookup goes
 * through vw2_lookup, so a row without a layout, or a split row, can come back in its second
 * phase: such a row has no chain= token, and the test for that token refuses it.
 *
 * The order is a part of the key: the row for scrambled order and the row for natural order
 * are raced and recorded apart, because the chain of a natural plan is raced under the
 * natural pass.
 */
#ifndef VFFT_WISDOM2_2D_IL_READER_H
#define VFFT_WISDOM2_2D_IL_READER_H

#include "wisdom2.h"
#include "wisdom2_rank_rows.h" // the key, the measure tokens and the recording of the rows of rank 2 and above

/*!
 * @brief Which row, and which tokens on it: the key of the column pass of one axis.
 *
 * The row of a 2D plan has rank 2 and axis 0, with the plain token names (chain=, wl=, tf=,
 * ro=, cmt=, cmtt=, blu=, forms=). A plan of rank 3 and above has a row of its rank, and
 * names the tokens of axis a >= 1 with the axis as a suffix (chain1=, wl1=, ...) on the same
 * row: one plan, one row. Axis 0 creates the row; a later axis sets fields on it.
 * @verbatim
 *   rank       2 or 3; 4 to 7 for the complex plans of those ranks (il/rank3/fftnd_il.h),
 *              with n0..n2 and nx
 *   n0, n1,    the extents; n2 = 0 at rank 2. n1 and n2 are size_t because the row of a
 *   n2         lane-major batch carries its lane count K in one of them (see lm)
 *   ord        VW2_ORD_SCR or VW2_ORD_NAT
 *   axis       0 = the plain token names; a >= 1 = the names with the suffix a
 *   real       1 = the row of a real plan (t=r2c)
 *   nthreads   the thread count of the plan (format 1.3): a plan for several threads has a
 *              row of its own, complete alone; 0 or 1 = one thread
 *   ip         1 = the row of the in-place real plan (place=ip): its own race and its own
 *              rows, never those of the out-of-place plan. 2 = the same plan at a pitch of
 *              its own, away from the caller's pitch: the same place=ip row, with the
 *              choices that depend on the pitch as a second set of tokens, named with the
 *              suffix _p. 0 = place=oop: the out-of-place real row, and the row of a complex
 *              plan. In double a complex plan has that row alone, for both placements; in
 *              float the plan in place has its own, ip = 1 (VFFT_POLICY_IL_ND_IP_ROWS).
 *   lm         1 = the row of a lane-major 1D batch (il/rank1/lm_batch_il.h): rank 1, n0 =
 *              N, and n1 = K written as q = K with lay=lm; a row of its own beside the row
 *              of the contiguous batch of q = K. The tokens of the column pass are plain.
 *   q          the K of a lane-major 3D batch (il/rank3/lm_batch3d_il.h): rank 3, n0..n2
 *              the extents, the lanes written as q = K. Ranks 1 and 2 carry K in n1 or n2.
 *              K is size_t throughout: the q of a row has 64 bits.
 *   nx         rank 4 to 7: the extents after n2; 0 below rank 4
 * @endverbatim
 */
typedef struct {
    int rank;      //!< 2 or 3; 4 to 7 with nx
    int n0;        //!< the extents; n2 = 0 at rank 2
    size_t n1, n2; //!< a lane-major row carries K in one of them
    int ord;       //!< VW2_ORD_SCR or VW2_ORD_NAT
    int axis;      //!< 0 = plain token names; a >= 1 = with the suffix a
    int real;      //!< 1 = the row of a real plan (t=r2c)
    int nthreads;  //!< the thread count of the plan; 0 or 1 = one
    int ip;        //!< 0 = place=oop, 1 = place=ip, 2 = place=ip at its own pitch
    int lm;        //!< 1 = the row of a lane-major 1D batch
    size_t q;      //!< the K of a lane-major 3D batch
    int nx[4];     //!< rank 4 to 7: the extents after n2
} vw2_ilcol_key_t;

/*! Returns the name of a token for the key: the plain name at axis 0, the name with the axis
 *  as a suffix at a later axis, and _p added for the plan at its own pitch. */
static inline const char *vw2__ilcol_tok(const vw2_ilcol_key_t *k, const char *base,
                                         char *buf, size_t sz)
{
    if (k->axis <= 0 && k->ip != 2) return base;
    if (k->axis <= 0)
        snprintf(buf, sz, "%s_p", base); //! its own pitch: a set of its own
    else
        snprintf(buf, sz, "%s%d%s", base, k->axis, k->ip == 2 ? "_p" : "");
    return buf;
}
//! Builds the key of the row from the key of the column pass.
static inline void vw2__ilcol_key(const vw2_ilcol_key_t *ck, vw2_key_t *k)
{
    /* n1 and n2 are the extents of the row, as int32. The lane count of a lane-major row is no
     * extent: it goes to the 64-bit q of the row below, and its place in n is cleared. */
    vw2__2d_key(k, ck->real ? VW2_T_R2C : VW2_T_C2C, ck->rank, ck->n0, (int)ck->n1,
                (int)ck->n2, ck->ord, VW2_LAY_IL, ck->nthreads);
    //! Rank 4 to 7: the extents after the third.
    if (ck->rank > 3)
    {
        int i;
        for (i = 3; i < ck->rank && i < VW2_MAX_DIMS; i++)
            k->n[i] = ck->nx[i - 3];
    }
    /* The lane-major batches have lay=lm: at rank 1 the 1D row with q = K (K in n1), at rank
     * 2 the 2D row with q = K (K in n2), at rank 3 to 7 the row of that rank with q = K. */
    if (ck->lm)
    {
        if (ck->rank >= 3) k->q = (int64_t)ck->q;
        else if (ck->rank == 2) { k->n[2] = 0; k->q = (int64_t)ck->n2; }
        else { k->rank = 1; k->n[1] = 0; k->q = (int64_t)ck->n1; }
        k->lay = VW2_LAY_LM;
    }
    if (ck->ip)
        k->pl = VW2_PL_IP; //! an in-place plan with a row of its own: real, or complex in float
}

/*! Writes the key of the row of a column pass as text, with the axis where it is not the first:
 *  what a refusal of a replay names (common/support/replay.h). */
static inline void vw2_ilcol_key_text(const vw2_ilcol_key_t *ck, char *out, size_t cap)
{
    vw2_key_t k;
    char kb[192];
    vw2__ilcol_key(ck, &k);
    vw2__key_format(&k, kb, sizeof kb);
    if (ck->axis > 0)
        snprintf(out, cap, "%s (axis %d)", kb, ck->axis);
    else
        snprintf(out, cap, "%s", kb);
}

/*! Reads one integer token of the row, by its plain name, which gets the suffix of the axis
 *  as the chain tokens do; dflt when the row or the token is absent. tpc=, the turned prime
 *  pass, is read this way, as is any choice of an axis that is not written with the chain. */
static inline int vw2_ilcol_tok_geti(const vw2_store_t *s, const vw2_ilcol_key_t *ck,
                                     const char *base, int dflt)
{
    vw2_key_t k;
    const vw2_rec_t *r;
    const char *v;
    char tb[16];
    vw2__ilcol_key(ck, &k);
    r = vw2_lookup(s, &k);
    if (!r) return dflt;
    v = vw2_rec_get(r, vw2__ilcol_tok(ck, base, tb, sizeof tb));
    return v ? atoi(v) : dflt;
}
//! Sets one integer token of the row. Returns VW2_OK, or -1 when the row does not exist.
static inline int vw2_ilcol_tok_seti(vw2_store_t *st, const vw2_ilcol_key_t *ck,
                                     const char *base, int val)
{
    vw2_key_t k;
    char tb[16], vb[24];
    vw2__ilcol_key(ck, &k);
    if (!vw2_lookup(st, &k)) return -1;
    snprintf(vb, sizeof vb, "%d", val);
    return vw2_update_field(st, &k, vw2__ilcol_tok(ck, base, tb, sizeof tb), vb) == VW2_OK ? VW2_OK : -1;
}

/*!
 * @brief Reads the chain of the column pass and the choices recorded with it.
 *
 * Each of wl, tf, ro, cmt, cmtt and blu may be NULL. A token that is absent gives -1: not
 * measured, or a row that holds the chain only.
 *
 * @param s     the store
 * @param ck    the key of the column pass
 * @param Rs    the radices of the chain, with room for 8
 * @param nst   their count
 * @param wl    the width of a band in rows
 * @param tf    1 = the rows are folded into the walk
 * @param ro    how the rows run
 * @param cmt   1 = the column pass is threaded
 * @param cmtt  the thread count that a row from before format 1.3 names
 * @param blu   the Bluestein length M of the column axis, or 0
 * @return 1 when the row has a chain that reads, else 0
 */
static inline int vw2_ilcol_chain_lookup(const vw2_store_t *s, const vw2_ilcol_key_t *ck,
                                         int *Rs, int *nst,
                                         int *wl, int *tf, int *ro,
                                         int *cmt, int *cmtt, int *blu)
{
    /* The order is in the key: the row for natural order has a chain raced under the natural
     * pass, and must not be the row for scrambled order. */
    vw2_key_t k;
    const vw2_rec_t *r;
    const char *cv;
    char tb[16];
    int m = 0;
    vw2__ilcol_key(ck, &k);
    r = vw2_lookup(s, &k);
    if (!r) return 0;
    cv = vw2_rec_get(r, vw2__ilcol_tok(ck, "chain", tb, sizeof tb));
    if (!cv) return 0; //! no chain: a row without a layout, or a split row
    //! The choices of the axis; absent = -1: not measured, or a row with the chain only.
    if (wl) { const char *v = vw2_rec_get(r, vw2__ilcol_tok(ck, "wl", tb, sizeof tb)); *wl = v ? atoi(v) : -1; }
    if (tf) { const char *v = vw2_rec_get(r, vw2__ilcol_tok(ck, "tf", tb, sizeof tb)); *tf = v ? atoi(v) : -1; }
    if (ro) { const char *v = vw2_rec_get(r, vw2__ilcol_tok(ck, "ro", tb, sizeof tb)); *ro = v ? atoi(v) : -1; }
    /* The choice for threads. The thread count that it was measured at is in the key of the
     * row (1.3); cmtt is read only from an older row that the load did not split. */
    if (cmt) { const char *v = vw2_rec_get(r, vw2__ilcol_tok(ck, "cmt", tb, sizeof tb)); *cmt = v ? atoi(v) : -1; }
    if (cmtt) { const char *v = vw2_rec_get(r, vw2__ilcol_tok(ck, "cmtt", tb, sizeof tb)); *cmtt = v ? atoi(v) : -1; }
    if (blu) { const char *v = vw2_rec_get(r, vw2__ilcol_tok(ck, "blu", tb, sizeof tb)); *blu = v ? atoi(v) : -1; }
    while (*cv && m < 8) {
        int v = 0;
        if (*cv < '0' || *cv > '9') return 0;
        while (*cv >= '0' && *cv <= '9') v = v * 10 + (*cv++ - '0');
        if (v < 2) return 0;
        Rs[m++] = v;
        if (*cv == '.') cv++;
        else break;
    }
    if (!m || *cv) return 0;
    *nst = m;
    return 1;
}
//! The same for a 2D complex plan of N1 x N2, at order ord and T threads; ip as in the key.
static inline int vw2_2d_il_chain_lookup(const vw2_store_t *s, int N1,
                                         int N2, int *Rs, int *nst,
                                         int *wl, int *tf, int *ro,
                                         int *cmt, int *cmtt, int *blu,
                                         int ord, int T, int ip)
{
    vw2_ilcol_key_t ck = { 2, N1, N2, 0, ord, 0, 0, T, ip };
    return vw2_ilcol_chain_lookup(s, &ck, Rs, nst, wl, tf, ro, cmt, cmtt, blu);
}

/*! Renews the measure of a row in place, after a race that confirmed the chain of the row:
 *  ns=, metric=, units=, src=race, the date and the build. The payload is not touched. A
 *  from= of an imported row is dropped: the row is a measurement of this machine now. */
static inline void vw2__ilcol_measure(vw2_store_t *st, const vw2_key_t *k, double ns)
{
    int i;
    for (i = 0; i < st->nrec; i++)
        if (vw2_key_eq(&st->rec[i].key, k)) {
            vw2_rec_t *r = &st->rec[i];
            char v[48];
            if (st->poisoned[r->shard]) return;
            snprintf(v, sizeof v, "%.1f", ns);
            if (vw2_rec_set(r, 2, "ns", v) != VW2_OK) return;
            (void)vw2_rec_set(r, 2, "metric", "fwd1");
            (void)vw2_rec_set(r, 2, "units", "ns");
            (void)vw2_rec_set(r, 2, "src", "race");
            vw2__rec_del(r, "from");
            vw2__2d_stamp_date(r);
            st->dirty[r->shard] = 1;
            r->own = 1;
            if (st->build[0]) (void)vw2_rec_set(r, 2, "bld", st->build);
            return;
        }
}

//! Starts a new row: an empty record with the key of the column pass.
static inline void vw2__ilcol_rec_new(vw2_rec_t *r, const vw2_ilcol_key_t *ck)
{
    memset(r, 0, sizeof *r);
    vw2__2d_rec_key(r, ck->real ? VW2_T_R2C : VW2_T_C2C, ck->rank, ck->n0, (int)ck->n1, (int)ck->n2, ck->ord,
                    /*migrated=*/0, /*ord_blind=*/0, VW2_LAY_IL, ck->nthreads);
    //! Rank 4 to 7: the extents after the third.
    if (ck->rank > 3)
    {
        int i;
        for (i = 3; i < ck->rank && i < VW2_MAX_DIMS; i++)
            r->key.n[i] = ck->nx[i - 3];
    }
    //! The rows of the lane-major batches, as in vw2__ilcol_key.
    if (ck->lm)
    {
        if (ck->rank >= 3) r->key.q = (int64_t)ck->q;
        else if (ck->rank == 2) { r->key.n[2] = 0; r->key.q = (int64_t)ck->n2; }
        else { r->key.rank = 1; r->key.n[1] = 0; r->key.q = (int64_t)ck->n1; }
        r->key.lay = VW2_LAY_LM;
    }
    if (ck->ip)
        r->key.pl = VW2_PL_IP; //! the in-place real plan has a row of its own
}

/*!
 * @brief Records the chain of one axis and the choices measured with it.
 *
 * Axis 0 writes the row. A later axis sets its tokens, with the suffix of the axis, on the
 * row that axis 0 wrote: the row must exist. A negative choice is not written: it is not
 * measured. The parameters are those of vw2_ilcol_chain_lookup; ns is the measured time, and
 * ns <= 0 records no measure.
 *
 * @return VW2_OK, or -1
 */
static inline int vw2_ilcol_chain_bank(vw2_store_t *st, const vw2_ilcol_key_t *ck,
                                       const int *Rs, int nst,
                                       int wl, int tf, int ro,
                                       int cmt, int cmtt, int blu, double ns)
{
    vw2_rec_t rec;
    vw2_rec_t *r = &rec;
    const char *why = NULL;
    char b[64], tn[16]; //! tn: the token names of a new row, by vw2__ilcol_tok
    int i, off = 0;
    for (i = 0; i < nst && off < (int)sizeof b - 8; i++)
        off += snprintf(b + off, sizeof b - off, "%s%d", i ? "." : "",
                        Rs[i]);
    /* When the row is updated in place. A later axis always: its tokens are on the row that
     * axis 0 wrote. Axis 0 itself when the row exists and one of these holds. This call
     * carries no measure (ns <= 0: the choice for N1 recorded after the chain race, or after
     * a chain that was replayed): a new row without a measure would be refused against the
     * measured row, by the rule of the metric, and the choice would never be recorded. Or
     * this call measured the chain that the row has (a chain race, as under a request to
     * measure again, that ended where the row stands): then every choice on the row that
     * this call does not carry stays, such as those of the other direction on the real row,
     * the children and the forms, and the measure is renewed. A chain race that ends on
     * another chain replaces the row, and with it the choices raced against the old chain. */
    {
        vw2_key_t k;
        char tb[16], vb[24];
        const vw2_rec_t *have;
        int same = 0;
        vw2__ilcol_key(ck, &k);
        have = vw2_lookup(st, &k);
        if (ck->axis > 0 && !have) {
            fprintf(stderr, "[wisdom2] il column axis %d bank refused (no row)\n", ck->axis);
            return -1;
        }
        if (have) {
            const char *hc = vw2_rec_get(have, vw2__ilcol_tok(ck, "chain", tb, sizeof tb));
            same = hc && !strcmp(hc, b);
        }
        //! The plan at its own pitch always updates in place: its tokens are on the same row.
        if (ck->axis > 0 || (have && (ns <= 0.0 || same || ck->ip == 2))) {
        if (vw2_update_field(st, &k, vw2__ilcol_tok(ck, "chain", tb, sizeof tb), b) != VW2_OK) return -1;
//! Sets one integer token of the row; on a failure the function returns -1.
#define VW2__ILCOL_UPD(base, val) do { \
        snprintf(vb, sizeof vb, "%d", (val)); \
        if (vw2_update_field(st, &k, vw2__ilcol_tok(ck, base, tb, sizeof tb), vb) != VW2_OK) return -1; \
    } while (0)
        if (wl >= 0) VW2__ILCOL_UPD("wl", wl);
        if (tf >= 0) VW2__ILCOL_UPD("tf", tf);
        if (ro >= 0) VW2__ILCOL_UPD("ro", ro);
        if (cmt >= 0 && cmtt > 0) VW2__ILCOL_UPD("cmt", cmt); //! T is in the key (1.3)
        if (blu >= 0) VW2__ILCOL_UPD("blu", blu);
#undef VW2__ILCOL_UPD
        if (ns > 0.0) vw2__ilcol_measure(st, &k, ns);         //! the time, on the confirmed row
        return VW2_OK;
        }
    }
    vw2__ilcol_rec_new(r, ck);
    if (vw2_rec_set(r, 1, vw2__ilcol_tok(ck, "chain", tn, sizeof tn), b) != VW2_OK) {
        vw2_rec_free(r);
        fprintf(stderr, "[wisdom2] il2d chain bank refused (token)\n");
        return -1;
    }
    //! The choices of the axis: a negative one is not measured, and its token is not written.
    if (wl >= 0) {
        snprintf(b, sizeof b, "%d", wl);
        if (vw2_rec_set(r, 1, vw2__ilcol_tok(ck, "wl", tn, sizeof tn), b) != VW2_OK) goto tokfail;
    }
    if (tf >= 0) {
        snprintf(b, sizeof b, "%d", tf);
        if (vw2_rec_set(r, 1, vw2__ilcol_tok(ck, "tf", tn, sizeof tn), b) != VW2_OK) goto tokfail;
    }
    if (ro >= 0) {
        snprintf(b, sizeof b, "%d", ro);
        if (vw2_rec_set(r, 1, vw2__ilcol_tok(ck, "ro", tn, sizeof tn), b) != VW2_OK) goto tokfail;
    }
    if (cmt >= 0 && cmtt > 0) { //! the thread count is in the key (1.3)
        snprintf(b, sizeof b, "%d", cmt);
        if (vw2_rec_set(r, 1, vw2__ilcol_tok(ck, "cmt", tn, sizeof tn), b) != VW2_OK) goto tokfail;
    }
    if (blu >= 0) {             //! the choice for N1
        snprintf(b, sizeof b, "%d", blu);
        if (vw2_rec_set(r, 1, vw2__ilcol_tok(ck, "blu", tn, sizeof tn), b) != VW2_OK) goto tokfail;
    }
    if (0) {
    tokfail:
        vw2_rec_free(r);
        fprintf(stderr, "[wisdom2] il2d axis bank refused (token)\n");
        return -1;
    }
    if (vw2__2d_tail(r, ns, "race", NULL, &why)) {
        fprintf(stderr, "[wisdom2] il2d chain bank refused (%s)\n",
                why ? why : "?");
        return -1;
    }
    return vw2__2d_bank(st, r, 0);
}
//! The same for a 2D complex plan of N1 x N2, at order ord and T threads; ip as in the key.
static inline int vw2_2d_il_chain_bank(vw2_store_t *st, int N1, int N2,
                                       const int *Rs, int nst,
                                       int wl, int tf, int ro,
                                       int cmt, int cmtt, int blu, double ns,
                                       int ord, int T, int ip)
{
    vw2_ilcol_key_t ck = { 2, N1, N2, 0, ord, 0, 0, T, ip };
    return vw2_ilcol_chain_bank(st, &ck, Rs, nst, wl, tf, ro, cmt, cmtt, blu, ns);
}

/*!
 * @name A lane-major 1D batch on ZCP
 *
 * The plan of such a batch is either the column pass, with the tokens above, or ZCP
 * (il/rank1/zcv.h). The token zcp= names the engine and its chain. A row that has it and a chain=
 * was measured with both engines, and ZCP won; the choices of the column pass stay beside it.
 * @{
 */

//! How ZCP runs a batch, as its row holds it.
typedef struct
{
    int R[8], nst; //!< the chain: one factor is a kernel of the whole length, two are the two passes
    int tile;      //!< the points of a tile; 0 for none
    int lanes;     //!< the lanes that go through the stages at a time; 0 without stages
    int threads;   //!< its threads
    int phases;    //!< 1: the threads cut the transform, and not the lanes
} vw2_ilcol_zcp_t;

//! Reads it. Returns 1 when the row names ZCP and its chain reads, else 0.
static inline int vw2_ilcol_zcp_lookup(const vw2_store_t *s, const vw2_ilcol_key_t *ck, vw2_ilcol_zcp_t *z)
{
    vw2_key_t k;
    const vw2_rec_t *r;
    const char *v;
    memset(z, 0, sizeof *z);
    vw2__ilcol_key(ck, &k);
    r = vw2_lookup(s, &k);
    v = r ? vw2_rec_get(r, "zcp") : NULL;
    if (!v) return 0;
    while (*v && z->nst < 8)
    {
        char *end;
        const long f = strtol(v, &end, 10);
        if (end == v || f < 2 || f > INT_MAX) return 0;
        z->R[z->nst++] = (int)f;
        v = *end == '.' ? end + 1 : end;
        if (*end && *end != '.') return 0;
    }
    if (!z->nst || *v) return 0;
    z->tile = vw2_ilcol_tok_geti(s, ck, "ztile", 0);
    z->lanes = vw2_ilcol_tok_geti(s, ck, "zlanes", 0);
    z->threads = vw2_ilcol_tok_geti(s, ck, "zthr", 1);
    z->phases = vw2_ilcol_tok_geti(s, ck, "zph", 0);
    return 1;
}

/*! Records it: on the row that the column pass made, whose measure becomes ns, or on a new row. ns <= 0
 *  records no measure. Returns VW2_OK, or -1. */
static inline int vw2_ilcol_zcp_bank(vw2_store_t *st, const vw2_ilcol_key_t *ck, const vw2_ilcol_zcp_t *z, double ns)
{
    static const char *const name[4] = { "ztile", "zlanes", "zthr", "zph" };
    const int val[4] = { z->tile, z->lanes, z->threads, z->phases };
    char chain[64], vb[24];
    vw2_key_t k;
    int i, off = 0;
    for (i = 0; i < z->nst && off < (int)sizeof chain - 12; i++)
        off += snprintf(chain + off, sizeof chain - (size_t)off, "%s%d", i ? "." : "", z->R[i]);
    if (!off) return -1;
    vw2__ilcol_key(ck, &k);
    if (vw2_lookup(st, &k))
    {
        if (vw2_update_field(st, &k, "zcp", chain) != VW2_OK) return -1;
        for (i = 0; i < 4; i++)
        {
            snprintf(vb, sizeof vb, "%d", val[i]);
            if (vw2_update_field(st, &k, name[i], vb) != VW2_OK) return -1;
        }
        if (ns > 0.0) vw2__ilcol_measure(st, &k, ns);
        return VW2_OK;
    }
    {
        vw2_rec_t rec;
        const char *why = NULL;
        int bad;
        vw2__ilcol_rec_new(&rec, ck);
        bad = vw2_rec_set(&rec, 1, "zcp", chain) != VW2_OK;
        for (i = 0; i < 4; i++)
        {
            snprintf(vb, sizeof vb, "%d", val[i]);
            bad |= vw2_rec_set(&rec, 1, name[i], vb) != VW2_OK;
        }
        if (bad)
        {
            vw2_rec_free(&rec);
            why = "token";
        }
        else if (!vw2__2d_tail(&rec, ns, "race", NULL, &why))
            return vw2__2d_bank(st, &rec, 0);
        fprintf(stderr, "[wisdom2] lane-major ZCP bank refused (%s)\n", why ? why : "?");
        return -1;
    }
}

/*! Takes the chain off a row that this process recorded: for a create that failed before both engines
 *  were measured. The row then serves nothing, so the next create measures them. */
static inline void vw2_ilcol_chain_drop(vw2_store_t *st, const vw2_ilcol_key_t *ck)
{
    vw2_key_t k;
    int i;
    vw2__ilcol_key(ck, &k);
    for (i = 0; i < st->nrec; i++)
        if (st->rec[i].own && vw2_key_eq(&st->rec[i].key, &k))
        {
            vw2__rec_del(&st->rec[i], "chain");
            st->rec[i].own = 0;
        }
}

/*! Takes ZCP off a row, whose plan is then the column pass again: a new measurement, or a cut that
 *  this build cannot run. Returns 1 when the row named ZCP. */
static inline int vw2_ilcol_zcp_drop(vw2_store_t *st, const vw2_ilcol_key_t *ck)
{
    static const char *const name[5] = { "zcp", "ztile", "zlanes", "zthr", "zph" };
    vw2_key_t k;
    int i, t;
    vw2__ilcol_key(ck, &k);
    for (i = 0; i < st->nrec; i++)
        if (vw2_key_eq(&st->rec[i].key, &k) && !st->poisoned[st->rec[i].shard] && vw2_rec_get(&st->rec[i], "zcp"))
        {
            for (t = 0; t < 5; t++) vw2__rec_del(&st->rec[i], name[t]);
            st->dirty[st->rec[i].shard] = 1;
            st->rec[i].own = 1;
            return 1;
        }
    return 0;
}
//! @}

/*! Reads one integer token of the row of a 2D complex plan: the strip width of the serial
 *  walk without bands (sw=), and the threaded form with the width of its strips (mtarm=,
 *  msw=), on the row for the thread count of the plan, and for its placement where ip is 1.
 *  An absent row or token gives dflt. */
static inline int vw2_2d_il_tok_geti(const vw2_store_t *s, int N1, int N2, int ord, int T,
                                     const char *name, int dflt, int ip)
{
    vw2_key_t k;
    const vw2_rec_t *r;
    const char *v;
    vw2_ilcol_key_t ck = { 2, N1, N2, 0, ord, 0, 0, T, ip };
    vw2__ilcol_key(&ck, &k);
    r = vw2_lookup(s, &k);
    if (!r) return dflt;
    v = vw2_rec_get(r, name);
    return v ? atoi(v) : dflt;
}
//! Sets one integer token of that row. Returns 0; -1 when the row does not exist.
static inline int vw2_2d_il_tok_seti(vw2_store_t *st, int N1, int N2, int ord, int T,
                                     const char *name, int val, int ip)
{
    vw2_key_t k;
    char vb[24];
    vw2_ilcol_key_t ck = { 2, N1, N2, 0, ord, 0, 0, T, ip };
    vw2__ilcol_key(&ck, &k);
    if (!vw2_lookup(st, &k)) return -1;
    snprintf(vb, sizeof vb, "%d", val);
    return vw2_update_field(st, &k, name, vb) == VW2_OK ? 0 : -1;
}
/*! Reads one text token of that row: the walk that runs the rows first (srow=;
 *  il/rank2/il2d_srow.h). NULL when the row or the token is absent. */
static inline const char *vw2_2d_il_tok_gets(const vw2_store_t *s, int N1, int N2, int ord, int T, const char *name, int ip)
{
    vw2_key_t k;
    const vw2_rec_t *r;
    vw2_ilcol_key_t ck = { 2, N1, N2, 0, ord, 0, 0, T, ip };
    vw2__ilcol_key(&ck, &k);
    r = vw2_lookup(s, &k);
    return r ? vw2_rec_get(r, name) : NULL;
}
//! Sets one text token of that row. Returns 0; -1 when the row does not exist.
static inline int vw2_2d_il_tok_sets(vw2_store_t *st, int N1, int N2, int ord, int T, const char *name, const char *val, int ip)
{
    vw2_key_t k;
    vw2_ilcol_key_t ck = { 2, N1, N2, 0, ord, 0, 0, T, ip };
    vw2__ilcol_key(&ck, &k);
    if (!vw2_lookup(st, &k)) return -1;
    return vw2_update_field(st, &k, name, val) == VW2_OK ? 0 : -1;
}

/*!
 * @brief Returns the token name of one direction on the row of a 2D real plan.
 *
 * The row of a 2D real plan has the key t=r2c rank=2 n=N1xN2 q=1 ord= place= lay=il, and both
 * directions share it: the C2R create reads the row with t=r2c, because the two directions
 * must have one chain. The other choices are raced for each direction: R2C and C2R have
 * different row kernels and a different column pass. So the row carries one set of tokens
 * for each direction, or the two would write over one another:
 * @verbatim
 *   R2C   wl      cmt      cmtt
 *   C2R   wl_c2r  cmt_c2r  cmtt_c2r
 * @endverbatim
 * wl= is the width of a band of the banded column walk, in rows; 0 = no bands. The rows are
 * outside the walk for a real plan, so there is no tf=. An absent token means not measured:
 * -1. A row without a layout that comes back in the second phase of the lookup has no chain=
 * token, and is refused. An old row may carry rw=, a token of a retired engine: it is dead
 * text.
 *
 * @param is_c2r  1 for C2R
 * @param which   0 = wl, 1 = cmt, 2 = cmtt
 */
static inline const char *vw2__rl_tok(int is_c2r, int which)
{
    static const char *const R2C[3] = { "wl", "cmt", "cmtt" };
    static const char *const C2R[3] = { "wl_c2r", "cmt_c2r", "cmtt_c2r" };
    return is_c2r ? C2R[which] : R2C[which];
}
//! The same, with _p added for the plan at its own pitch (ip == 2), which has its own set.
static inline const char *vw2__rl_tokp(int is_c2r, int which, int ip, char *buf, size_t sz)
{
    const char *b = vw2__rl_tok(is_c2r, which);
    if (ip != 2) return b;
    snprintf(buf, sz, "%s_p", b);
    return buf;
}
//! Returns a token name, with _p added for the plan at its own pitch.
static inline const char *vw2__rl_name(const char *base, int ip, char *buf, size_t sz)
{
    if (ip != 2) return base;
    snprintf(buf, sz, "%s_p", base);
    return buf;
}

//! Builds the key of the row of a 2D real plan; ip not 0 gives the row of the in-place plan.
static inline void vw2__2d_rl_key(vw2_key_t *k, int N1, int N2, int ord, int T, int ip)
{
    vw2__2d_key(k, VW2_T_R2C, 2, N1, N2, 0, ord, VW2_LAY_IL, T);
    if (ip)
        k->pl = VW2_PL_IP;
}
/*! Reads one text token of the row of a 2D real plan, such as the row engine (rx=, rxs=:
 *  il/rank2/il2d_real_plan.h). NULL when the row or the token is absent. */
static inline const char *vw2_2d_rl_tok_gets(const vw2_store_t *s, int N1, int N2, int ord, int T,
                                             const char *name, int ip)
{
    vw2_key_t k;
    const vw2_rec_t *r;
    vw2__2d_rl_key(&k, N1, N2, ord, T, ip);
    r = vw2_lookup(s, &k);
    return r ? vw2_rec_get(r, name) : NULL;
}
//! Sets one text token of that row. Returns 0; -1 when the row does not exist.
static inline int vw2_2d_rl_tok_sets(vw2_store_t *st, int N1, int N2, int ord, int T,
                                     const char *name, const char *val, int ip)
{
    vw2_key_t k;
    vw2__2d_rl_key(&k, N1, N2, ord, T, ip);
    if (!vw2_lookup(st, &k)) return -1;
    return vw2_update_field(st, &k, name, val) == VW2_OK ? 0 : -1;
}

/*! Reads the chain of a 2D real plan and the choices of one direction: as
 *  vw2_ilcol_chain_lookup, with the tokens of the direction is_c2r. blu is shared by both
 *  directions. Returns 1 when the row has a chain that reads. */
static inline int vw2_2d_rl_lookup(const vw2_store_t *s, int N1, int N2,
                                   int is_c2r,
                                   int *Rs, int *nst, int *wl,
                                   int *cmt, int *cmtt, int *blu, int ord, int T, int ip)
{
    vw2_key_t k;
    const vw2_rec_t *r;
    const char *cv;
    char tb[24];
    int m = 0;
    vw2__2d_rl_key(&k, N1, N2, ord, T, ip);
    r = vw2_lookup(s, &k);
    if (!r) return 0;
    cv = vw2_rec_get(r, vw2__rl_name("chain", ip, tb, sizeof tb));
    if (!cv) return 0; //! no chain here: refused
    if (wl) { const char *v = vw2_rec_get(r, vw2__rl_tokp(is_c2r, 0, ip, tb, sizeof tb)); *wl = v ? atoi(v) : -1; }
    /* cmt: 1 = the column pass is threaded, 0 = serial, at the thread count of the row, which
     * is in its key (1.3). cmtt is read only from an older row that the load did not split. */
    if (cmt) { const char *v = vw2_rec_get(r, vw2__rl_tokp(is_c2r, 1, ip, tb, sizeof tb)); *cmt = v ? atoi(v) : -1; }
    if (cmtt) { const char *v = vw2_rec_get(r, vw2__rl_tokp(is_c2r, 2, ip, tb, sizeof tb)); *cmtt = v ? atoi(v) : -1; }
    if (blu) { const char *v = vw2_rec_get(r, vw2__rl_name("blu", ip, tb, sizeof tb)); *blu = v ? atoi(v) : -1; }
    while (*cv && m < 8) {
        int v = 0;
        if (*cv < '0' || *cv > '9') return 0;
        while (*cv >= '0' && *cv <= '9') v = v * 10 + (*cv++ - '0');
        if (v < 2) return 0;
        Rs[m++] = v;
        if (*cv == '.') cv++;
        else break;
    }
    if (!m || *cv) return 0;
    *nst = m;
    return 1;
}

/*! Records the chain of a 2D real plan and the choices of one direction: as
 *  vw2_ilcol_chain_bank, with the tokens of the direction is_c2r. Returns VW2_OK, or -1. */
static inline int vw2_2d_rl_bank(vw2_store_t *st, int N1, int N2,
                                 int is_c2r,
                                 const int *Rs, int nst, int wl,
                                 int cmt, int cmtt, int blu, double ns,
                                 int ord, int T, int ip)
{
    vw2_rec_t rec;
    vw2_rec_t *r = &rec;
    const char *why = NULL;
    char b[64], t0[24], t1[24], tc[24], tbl[24];
    const char *ctk = vw2__rl_name("chain", ip, tc, sizeof tc), *btk = vw2__rl_name("blu", ip, tbl, sizeof tbl);
    const char *wtk = vw2__rl_tokp(is_c2r, 0, ip, t0, sizeof t0), *mtk = vw2__rl_tokp(is_c2r, 1, ip, t1, sizeof t1);
    int i, off = 0;
    for (i = 0; i < nst && off < (int)sizeof b - 8; i++)
        off += snprintf(b + off, sizeof b - off, "%s%d", i ? "." : "",
                        Rs[i]);
    /* The row is updated in place when its chain is the same: only the tokens of this
     * direction change, and the choices of the other direction stay. A choice that is not
     * measured (-1, or cmtt 0) never erases a recorded token. vw2_ilcol_chain_bank follows
     * the same rule. The plan at its own pitch (ip 2) always updates in place: its _p tokens
     * are on the same row, beside the others. */
    {
        vw2_key_t k;
        const vw2_rec_t *have;
        vw2__2d_rl_key(&k, N1, N2, ord, T, ip);
        have = vw2_lookup(st, &k);
        if (have && (ip == 2 || (vw2_rec_get(have, ctk) && !strcmp(vw2_rec_get(have, ctk), b)))) {
            char v[24];
            int rc = VW2_OK;
            if (ip == 2) rc |= vw2_update_field(st, &k, ctk, b);
            if (wl >= 0) { snprintf(v, sizeof v, "%d", wl); rc |= vw2_update_field(st, &k, wtk, v); }
            if (cmt >= 0 && cmtt > 0) { //! the thread count is in the key (1.3)
                snprintf(v, sizeof v, "%d", cmt);  rc |= vw2_update_field(st, &k, mtk, v);
            }
            if (blu >= 0) { snprintf(v, sizeof v, "%d", blu); rc |= vw2_update_field(st, &k, btk, v); }
            if (rc != VW2_OK)
                fprintf(stderr, "[wisdom2] il2d real merge refused (%s)\n",
                        is_c2r ? "c2r" : "r2c");
            return rc == VW2_OK ? VW2_OK : -1;
        }
    }
    memset(r, 0, sizeof *r);
    vw2__2d_rec_key(r, VW2_T_R2C, 2, N1, N2, 0, ord,
                    /*migrated=*/0, /*ord_blind=*/0, VW2_LAY_IL, T);
    if (ip)
        r->key.pl = VW2_PL_IP; //! the in-place plan has a row of its own
    if (vw2_rec_set(r, 1, ctk, b) != VW2_OK) {
        vw2_rec_free(r);
        fprintf(stderr, "[wisdom2] il2d real bank refused (token)\n");
        return -1;
    }
    if (wl >= 0) {
        snprintf(b, sizeof b, "%d", wl);
        if (vw2_rec_set(r, 1, wtk, b) != VW2_OK) {
            vw2_rec_free(r);
            fprintf(stderr, "[wisdom2] il2d real wl bank refused (token)\n");
            return -1;
        }
    }
    if (cmt >= 0 && cmtt > 0) { //! the thread count is in the key (1.3)
        snprintf(b, sizeof b, "%d", cmt);
        if (vw2_rec_set(r, 1, mtk, b) != VW2_OK) {
            vw2_rec_free(r);
            fprintf(stderr, "[wisdom2] il2d real cmt bank refused (token)\n");
            return -1;
        }
    }
    if (blu >= 0) { //! the choice for N1, for both directions
        snprintf(b, sizeof b, "%d", blu);
        if (vw2_rec_set(r, 1, btk, b) != VW2_OK) {
            vw2_rec_free(r);
            fprintf(stderr, "[wisdom2] il2d real blu bank refused (token)\n");
            return -1;
        }
    }
    if (vw2__2d_tail(r, ns, "race", NULL, &why)) {
        fprintf(stderr, "[wisdom2] il2d real bank refused (%s)\n",
                why ? why : "?");
        return -1;
    }
    return vw2__2d_bank(st, r, 0);
}

/*!
 * @brief Reads the kernel forms of the stages of a chain from its row.
 *
 * The token holds one name for each stage of the chain, joined by dots; "-" stands for a
 * stage that has one form only (radix 32 has b48 and b84, radix 64 has b88 and b416). It is
 * set on the row after the chain is recorded: a row without a chain has no forms. Both the
 * row of a complex plan and the row that the two directions of a real plan share carry it.
 *
 * base names which chain: "forms" is the chain= of the row itself; "bluforms" is the inner
 * chain of the Bluestein of the column axis, of length M, which is on the same row but is
 * another chain. One row holds the two lists, and neither can write over the other. A second
 * row with the key (M, N2) would be the row of a request for an M x N2 plan.
 *
 * @param s     the store
 * @param ck    the key of the column pass
 * @param base  "forms" or "bluforms"
 * @param out   the text of the token
 * @param osz   the size of out
 * @return 1 when the row has a chain and the token, else 0
 */
static inline int vw2_ilcol_forms_lookup_base(vw2_store_t *s, const vw2_ilcol_key_t *ck,
                                              const char *base, char *out, size_t osz)
{
    vw2_key_t k;
    const vw2_rec_t *r;
    const char *v;
    char tb[16];
    vw2__ilcol_key(ck, &k);
    r = vw2_lookup(s, &k);
    if (!r || !vw2_rec_get(r, vw2__ilcol_tok(ck, "chain", tb, sizeof tb))) return 0;
    v = vw2_rec_get(r, vw2__ilcol_tok(ck, base, tb, sizeof tb));
    if (!v || !*v) return 0;
    snprintf(out, osz, "%s", v);
    return 1;
}
//! Reads the forms of the chain of the row.
static inline int vw2_ilcol_forms_lookup(vw2_store_t *s, const vw2_ilcol_key_t *ck,
                                         char *out, size_t osz)
{
    return vw2_ilcol_forms_lookup_base(s, ck, "forms", out, osz);
}
//! Sets a forms token of the row, which must exist. Returns 1 on success.
static inline int vw2_ilcol_forms_bank_base(vw2_store_t *s, const vw2_ilcol_key_t *ck,
                                            const char *base, const char *forms)
{
    vw2_key_t k;
    char tb[16];
    vw2__ilcol_key(ck, &k);
    return vw2_update_field(s, &k, vw2__ilcol_tok(ck, base, tb, sizeof tb), forms) == VW2_OK;
}
//! Sets the forms of the chain of the row.
static inline int vw2_ilcol_forms_bank(vw2_store_t *s, const vw2_ilcol_key_t *ck,
                                       const char *forms)
{
    return vw2_ilcol_forms_bank_base(s, ck, "forms", forms);
}
/*! Makes sure that the row exists before a choice is recorded on it. Every recording after
 *  the chain is a field set on the row of axis 0, and only a chain race writes that row: a
 *  chain that was forced or served never does. A caller that records a structure, a width or
 *  a form calls this first: where there is no row, it writes one with the chain and no other
 *  token. Returns 1 when it wrote a row, which the caller saves; 0 when the row existed. */
static inline int vw2_ilcol_row_ensure(vw2_store_t *s, const vw2_ilcol_key_t *ck,
                                       const int *Rs, int nst)
{
    vw2_key_t k;
    vw2__ilcol_key(ck, &k);
    if (vw2_lookup(s, &k)) return 0;
    return vw2_ilcol_chain_bank(s, ck, Rs, nst, -1, -1, -1, -1, -1, -1, 0.0) == VW2_OK;
}
/*! Records forms that were raced before their row existed. The column builder races the
 *  forms of the stages right after the chain, and records them there; with no row yet that
 *  fails, and the result is only in the builder's buffer. The create records it here, once
 *  the row is written. Nothing is written when the row already has these forms, as for a row
 *  that was served, or when there is no row, as for an axis forced by an environment
 *  setting: a forced choice is never recorded. Returns 1 when it wrote: the caller saves. */
static inline int vw2_ilcol_forms_rebank_base(vw2_store_t *s, const vw2_ilcol_key_t *ck,
                                              const char *base, const char *forms)
{
    char have[64];
    if (!forms || !forms[0]) return 0;
    if (vw2_ilcol_forms_lookup_base(s, ck, base, have, sizeof have) && !strcmp(have, forms))
        return 0;
    return vw2_ilcol_forms_bank_base(s, ck, base, forms);
}
//! The same for the forms of the chain of the row.
static inline int vw2_ilcol_forms_rebank(vw2_store_t *s, const vw2_ilcol_key_t *ck,
                                         const char *forms)
{
    return vw2_ilcol_forms_rebank_base(s, ck, "forms", forms);
}
/*! Reads one integer token of the row of a plan of rank 3 and above; 0 when it is absent. s=
 *  is the structure (il/rank3/fftnd_il.h), on the row that the chain of axis 0 created: 1 =
 *  the child plan for each plane, 2 = the flat form. */
static inline int vw2_ilnd_int_lookup(const vw2_store_t *s, const vw2_ilcol_key_t *ck,
                                      const char *name)
{
    vw2_key_t k;
    const vw2_rec_t *r;
    const char *v;
    vw2__ilcol_key(ck, &k);
    r = vw2_lookup(s, &k);
    if (!r) return 0;
    v = vw2_rec_get(r, name);
    return v ? atoi(v) : 0;
}
//! Sets one integer token of that row. Returns 1 on success.
static inline int vw2_ilnd_int_bank(vw2_store_t *s, const vw2_ilcol_key_t *ck,
                                    const char *name, int val)
{
    vw2_key_t k;
    char b[16];
    vw2__ilcol_key(ck, &k);
    snprintf(b, sizeof b, "%d", val);
    return vw2_update_field(s, &k, name, b) == VW2_OK;
}
//! Reads one text token of that row; NULL when the row, or the token, does not exist.
static inline const char *vw2_ilnd_tok_gets(const vw2_store_t *s, const vw2_ilcol_key_t *ck, const char *name)
{
    vw2_key_t k;
    const vw2_rec_t *r;
    vw2__ilcol_key(ck, &k);
    r = vw2_lookup(s, &k);
    return r ? vw2_rec_get(r, name) : NULL;
}
//! Sets one text token of that row. Returns 1 on success.
static inline int vw2_ilnd_tok_sets(vw2_store_t *s, const vw2_ilcol_key_t *ck, const char *name, const char *val)
{
    vw2_key_t k;
    vw2__ilcol_key(ck, &k);
    return vw2_update_field(s, &k, name, val) == VW2_OK;
}
//! Reads the structure, s=.
static inline int vw2_ilnd_arm_lookup(const vw2_store_t *s, const vw2_ilcol_key_t *ck)
{
    return vw2_ilnd_int_lookup(s, ck, "s");
}
//! Records the structure, s=.
static inline int vw2_ilnd_arm_bank(vw2_store_t *s, const vw2_ilcol_key_t *ck, int arm)
{
    return vw2_ilnd_int_bank(s, ck, "s", arm);
}
/*! Reads cmts=: the structure that the threaded form (cmt=) runs with. It is raced together
 *  with the way the work is split, at the thread count of the plan. It can differ from s=,
 *  the choice at one thread, and it serves only with cmt. */
static inline int vw2_ilnd_mts_lookup(const vw2_store_t *s, const vw2_ilcol_key_t *ck)
{
    return vw2_ilnd_int_lookup(s, ck, "cmts");
}
//! Records cmts=.
static inline int vw2_ilnd_mts_bank(vw2_store_t *s, const vw2_ilcol_key_t *ck, int arm)
{
    return vw2_ilnd_int_bank(s, ck, "cmts", arm);
}
/*! Reads cmtp=: the workers of the plane phase of the form that splits by planes (cmt=2). It
 *  is raced at the thread count of the plan beside the whole team, wherever a worker of the
 *  whole team would hold one plane only, and recorded whenever it was raced, the width of
 *  the whole team included. 0 = absent = the whole team. */
static inline int vw2_ilnd_ptw_lookup(const vw2_store_t *s, const vw2_ilcol_key_t *ck)
{
    return vw2_ilnd_int_lookup(s, ck, "cmtp");
}
//! Records cmtp=.
static inline int vw2_ilnd_ptw_bank(vw2_store_t *s, const vw2_ilcol_key_t *ck, int workers)
{
    return vw2_ilnd_int_bank(s, ck, "cmtp", workers);
}

//! Reads the forms of the chain of a 2D plan, complex or real.
static inline int vw2_2d_forms_lookup(vw2_store_t *s, int is_real, int N1,
                                      int N2, char *out, size_t osz,
                                      int ord, int T)
{
    vw2_ilcol_key_t ck = { 2, N1, N2, 0, ord, 0, is_real, T };
    return vw2_ilcol_forms_lookup(s, &ck, out, osz);
}
//! Sets the forms of the chain of a 2D plan.
static inline int vw2_2d_forms_bank(vw2_store_t *s, int is_real, int N1,
                                    int N2, const char *forms, int ord, int T, int ip)
{
    vw2_ilcol_key_t ck = { 2, N1, N2, 0, ord, 0, is_real, T, ip };
    return vw2_ilcol_forms_bank(s, &ck, forms);
}
//! Records forms that were raced before the row of a 2D plan existed.
static inline int vw2_2d_forms_rebank(vw2_store_t *s, int is_real, int N1,
                                      int N2, const char *forms, int ord, int T, int ip)
{
    vw2_ilcol_key_t ck = { 2, N1, N2, 0, ord, 0, is_real, T, ip };
    return vw2_ilcol_forms_rebank(s, &ck, forms);
}

/*!
 * @brief Builds the key of the row of a contiguous batch of rank 2 or 3.
 *
 * A contiguous batch of K planes or volumes has a row of its own for the way it runs
 * (il/rank2/plane_queue.h), as the 1D batch has (common/wisdom/wisdom2_tcmt.h). The key is
 * the transform of the request (c2c, r2c or c2r), the shape, q = K, the order and the
 * placement of the request, its layout, and nthreads = T. The payload is pq=: 0 = the loop,
 * 1 = the queue, 2 = the groups; ran= is K, and ns= the time of a batch in the way that won.
 * There is one row for each shape, K, thread count, placement, order and direction: a change
 * of any of them is another row, and no row serves another. The rows with K = 1 carry no
 * pq= token. In float the row also holds, under the prefix one_, the rows of the plan that runs one
 * transform of a batch that the caches do not hold (vfft_policy_pq_own_rows in
 * il/planning/policy_il.h); there it exists on one thread too, without pq=.
 */
static inline void vw2__pq_key(vw2_key_t *k, int t, int rank, int n0, int n1, int n2, size_t K, int ord, int pl,
                               uint8_t lay, int T)
{
    vw2__2d_key(k, t, rank, n0, n1, n2, ord, lay, T);
    k->q = (int64_t)K;
    k->pl = (int8_t)pl;
}
//! Returns the recorded way of a batch: 0, 1 or 2; -1 when there is no row.
static inline int vw2_pq_lookup(const vw2_store_t *s, const vw2_key_t *k)
{
    const vw2_rec_t *r = vw2_lookup(s, k);
    const char *v = r ? vw2_rec_get(r, "pq") : NULL;
    return v ? atoi(v) : -1;
}
//! Makes sure that the batch has a row, for its one_ tokens: a row without pq=. Returns 1 when it has.
static inline int vw2_pq_row_ensure(vw2_store_t *st, const vw2_key_t *k)
{
    vw2_rec_t rec;
    char b[48];
    int i;
    for (i = 0; i < st->nrec; i++)
        if (vw2_key_eq(&st->rec[i].key, k))
            return 1;
    memset(&rec, 0, sizeof rec);
    rec.key = *k;
    snprintf(b, sizeof b, "%lld", (long long)k->q);
    if (vw2_rec_set(&rec, 2, "ran", b) != VW2_OK || vw2_rec_set(&rec, 2, "src", "race") != VW2_OK)
    {
        vw2_rec_free(&rec);
        return 0;
    }
    vw2__2d_stamp_date(&rec);
    return vw2__2d_bank(st, &rec, 0) == VW2_OK;
}
/*! Records the row of a batch, in place of an older one. ns <= 0 records no measure, as for
 *  the rows that the estimate writes. */
static inline int vw2_pq_bank(vw2_store_t *st, const vw2_key_t *k, int pq, double ns)
{
    vw2_rec_t rec;
    char b[48];
    memset(&rec, 0, sizeof rec);
    rec.key = *k;
    snprintf(b, sizeof b, "%d", pq == 2 ? 2 : pq ? 1 : 0);
    if (vw2_rec_set(&rec, 1, "pq", b) != VW2_OK)
        goto refused;
    snprintf(b, sizeof b, "%lld", (long long)k->q);
    if (vw2_rec_set(&rec, 2, "ran", b) != VW2_OK)
        goto refused;
    if (ns > 0.0)
    {
        snprintf(b, sizeof b, "%.1f", ns);
        if (vw2_rec_set(&rec, 2, "ns", b) != VW2_OK || vw2_rec_set(&rec, 2, "metric", "fwd1") != VW2_OK ||
            vw2_rec_set(&rec, 2, "units", "ns") != VW2_OK)
            goto refused;
    }
    if (vw2_rec_set(&rec, 2, "src", "race") != VW2_OK)
        goto refused;
    vw2__2d_stamp_date(&rec);
    return vw2__2d_bank(st, &rec, 0);
refused:
    vw2_rec_free(&rec);
    return -1;
}

#endif // VFFT_WISDOM2_2D_IL_READER_H
