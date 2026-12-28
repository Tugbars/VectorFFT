/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/*!
 * @file wisdom2_rank_rows.h
 * @brief What the readers and writers of the rows of rank 2 and above share: the key of a
 *        request, the key of a row, the measure and origin tokens, and the recording that
 *        keeps a row that exists.
 *
 * Nothing here knows what a layout stores in such a row. The rows of the interleaved layout
 * are read and written in il/wisdom/wisdom2_2d_il_reader.h.
 */
#ifndef VFFT_WISDOM2_RANK_ROWS_H
#define VFFT_WISDOM2_RANK_ROWS_H

#include <string.h>
#include <time.h>
#include "wisdom2.h"

/*! Builds the key of a request of rank 2 or above. lay is the layout of the caller, on a
 *  request and on a new row alike (format 1.2); a row from before 1.2, with no layout,
 *  serves both layouts through the second phase of vw2_lookup. The placement is out of place: most
 *  of these rows do not depend on it, and the caller sets it where one does. */
static inline void vw2__2d_key(vw2_key_t *k, int t, int rank,
                               int n0, int n1, int n2, int ord, uint8_t lay,
                               int nthreads)
{
    memset(k, 0, sizeof *k);
    k->t = (uint8_t)t;
    k->rank = (uint8_t)rank;
    k->n[0] = n0; k->n[1] = n1; k->n[2] = n2;
    k->q = 1;
    k->ord = (int8_t)ord;
    k->pl = VW2_PL_OOP;                                   //! the caller changes it where the row depends on it
    k->lay = lay;
    k->nthreads = (uint8_t)(nthreads > 1 ? nthreads : 0); //! the thread count of the plan (1.3)
}

//! Writes today's date on a row, as date=.
static inline void vw2__2d_stamp_date(vw2_rec_t *r)
{
    char d[16];
    time_t t = time(NULL);
    struct tm *tm = localtime(&t);
    if (tm && strftime(d, sizeof d, "%Y-%m-%d", tm))
        vw2_rec_set(r, 2, "date", d);
}

//! Sets one token of r; a refused token frees the row, and the function returns -1.
#define VW2__2D_SET(sect, n, v) do { \
    if (vw2_rec_set(r, sect, n, v) != VW2_OK) { vw2_rec_free(r); *why = "token-refused"; return -1; } \
} while (0)

/*! Writes the tokens that every such row ends with: the measure, and where the row came
 *  from. ns <= 0 writes no measure. A migrated row gets from=, and a new row the date. */
static inline int vw2__2d_tail(vw2_rec_t *r, double ns, const char *src,
                               const char *from, const char **why)
{
    VW2__2D_SET(2, "ran", "1");
    if (ns > 0.0) {
        char nsbuf[48];
        snprintf(nsbuf, sizeof nsbuf, "%.1f", ns);
        VW2__2D_SET(2, "ns", nsbuf);
        VW2__2D_SET(2, "metric", "fwd1");
        VW2__2D_SET(2, "units", "ns");
    }
    VW2__2D_SET(2, "src", src);
    if (from) VW2__2D_SET(2, "from", from);
    else vw2__2d_stamp_date(r);
    return 0;
}

/*! Writes the key of a row. A migrated row has wildcards in the fields that the older tables
 *  never held: the placement always, and the order for the real transforms, whose rows did
 *  not depend on it. */
static inline void vw2__2d_rec_key(vw2_rec_t *r, int t, int rank,
                                   int n0, int n1, int n2, int ord,
                                   int migrated, int ord_blind, uint8_t lay,
                                   int nthreads)
{
    memset(&r->key, 0, sizeof r->key);
    r->key.nthreads = (uint8_t)(nthreads > 1 ? nthreads : 0); //! the thread count of the plan (1.3)
    r->key.t = (uint8_t)t;
    r->key.rank = (uint8_t)rank;
    r->key.n[0] = n0; r->key.n[1] = n1; r->key.n[2] = n2;
    r->key.q = 1;
    if (migrated) {
        r->key.ord = ord_blind ? VW2_ORD_ANY : (int8_t)ord;
        r->key.pl = VW2_PL_ANY;
        //! The older files never held the layout: the key has none.
    } else {
        r->key.ord = (int8_t)ord; //! a new row states its order
        r->key.pl = VW2_PL_OOP;
        r->key.lay = lay;
    }
}

/*! Records a row. With fill_only, a key that the store already serves keeps its row, and the
 *  new row is freed. */
static inline int vw2__2d_bank(vw2_store_t *st, vw2_rec_t *rec, int fill_only)
{
    int rc;
    if (fill_only && vw2_lookup(st, &rec->key)) {
        vw2_rec_free(rec);
        return VW2_OK;                   //! the store serves this key: its row stays
    }
    rc = vw2_bank(st, rec);
    if (rc != VW2_OK) vw2_rec_free(rec); //! the tokens move only on success
    return rc;
}

#endif // VFFT_WISDOM2_RANK_ROWS_H
