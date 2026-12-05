/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/*!
 * @file wisdom2_oop_rows.h
 * @brief What the readers and writers of the 1D complex rows share: the parsing of tokens,
 *        the engine name, the date, and the search for the row of one transform.
 *
 * Nothing here knows what a layout stores in such a row. The rows of the interleaved layout
 * are read and written in il/wisdom/wisdom2_oop_il.h.
 */
#ifndef VFFT_WISDOM2_OOP_ROWS_H
#define VFFT_WISDOM2_OOP_ROWS_H

#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "wisdom2.h"

//! Returns the index of v in a table of n names; -1 when it is not there, or v is NULL.
static inline int vw2__oop_name_idx(const char **tab, int n, const char *v)
{
    int i;
    if (!v) return -1;
    for (i = 0; i < n; i++)
        if (!strcmp(tab[i], v)) return i;
    return -1;
}

//! Parses "a.b.c" into integers. Returns their count; 0 when any piece is malformed.
static inline int vw2__oop_split_ints(const char *s, int *out, int cap)
{
    int n = 0;
    if (!s) return 0;
    while (*s) {
        char *end;
        long v = strtol(s, &end, 10);
        if (end == s || v <= 0 || n >= cap) return 0;
        out[n++] = (int)v;
        if (*end == '\0') break;
        if (*end != '.') return 0;
        s = end + 1;
    }
    return n;
}

//! Returns the integer value of a token of a row; dflt when the row has none.
static inline int vw2__oop_geti(const vw2_rec_t *r, const char *name, int dflt)
{
    const char *v = vw2_rec_get(r, name);
    return v ? atoi(v) : dflt;
}

//! Returns the eng= of a row; "" when it has none. A reader tells the family of a row by it.
static inline const char *vw2__oop_eng(const vw2_rec_t *r)
{
    const char *e = vw2_rec_get(r, "eng");
    return e ? e : "";
}

//! Writes today's date on a row, as date=. In a create only, never on the path of an execute.
static inline void vw2__oop_stamp_date(vw2_rec_t *r)
{
    time_t t = time(NULL);
    struct tm *tmv = localtime(&t);
    char d[16];
    if (tmv && strftime(d, sizeof d, "%Y-%m-%d", tmv) > 0)
        vw2_rec_set(r, 2, "date", d);
}

/*!
 * @brief Finds the row of one transform of length N, for one layout.
 *
 * Such a row has one of three shapes (format 1.2):
 * @verbatim
 *   lay=il      the row of an interleaved caller (il_route, il_pair, il_kv)
 *   lay=split   the row of a split caller (sp_route, sp_pair, chain)
 *   no lay      a row from before 1.2, which holds both: the fallback
 * @endverbatim
 * A caller asks for each shape in turn: the row of its layout first, the old row second.
 * Inside a shape, a row with an exact key comes before one with a wildcard. The scan names
 * every field of the key that it relies on, because a scan by hand takes any value of a
 * field that it does not name.
 *
 * @param s         the store
 * @param N         the length
 * @param lay       the layout of the row: VW2_LAY_IL, VW2_LAY_SPLIT, or VW2_LAY_ANY for a
 *                  row without one
 * @param want_scr  1 for the row of scrambled order, 0 for natural order
 * @param pl        the placement: VW2_PL_IP or VW2_PL_OOP
 * @param T         the thread count
 * @return the row, or NULL
 */
static inline const vw2_rec_t *vw2__oop_k1_scan_pl(const vw2_store_t *s, int N,
                                               uint8_t lay, int want_scr, int pl, int T)
{
    int i, pass;
    for (pass = 0; pass < 2; pass++)
        for (i = 0; i < s->nrec; i++) {
            const vw2_rec_t *c = &s->rec[i];
            if (c->key.t != VW2_T_C2C || c->key.rank != 1 || c->key.n[0] != N) continue;
            if (c->key.lay != lay) continue;
            //! The thread count (1.3): a plan for several threads has a row of its own.
            if (VW2__NT(&c->key) != (T > 1 ? T : 1)) continue;
            /* The placement: the in-place request has a row of its own with place=ip, measured
             * in place. Neither placement ever reads the row of the other. */
            if (c->key.pl != pl) continue;
            /* The order: the flat chain for scrambled order records a row of its own with
             * ord=scr. The lookup for natural order never reads it, and the lookup for
             * scrambled order reads nothing else. */
            if (want_scr ? (c->key.ord != VW2_ORD_SCR) : (c->key.ord == VW2_ORD_SCR)) continue;
            //! The role: every writer of these rows sets role=comp, new or migrated.
            if (c->key.role != VW2_ROLE_COMP) continue;
            if (strcmp(vw2__oop_eng(c), "k1")) continue;
            /* The row has a companion with dir=bwd: the kernel forms of the backward
             * direction. It has the same eng=k1 and the same key otherwise, and a reader of
             * its own (vw2_oop_lookup_k1_bwd_pl, il/wisdom/wisdom2_oop_il.h). */
            if (c->key.dir != VW2_DIR_NONE) continue;
            if (vw2__is_seed(c)) continue;
            if ((pass == 0) == vw2_key_has_wildcard(&c->key)) continue;
            return c;
        }
    return NULL;
}

//! The same search, out of place and at one thread.
static inline const vw2_rec_t *vw2__oop_k1_scan_ord(const vw2_store_t *s, int N,
                                                uint8_t lay, int want_scr)
{
    return vw2__oop_k1_scan_pl(s, N, lay, want_scr, VW2_PL_OOP, 1);
}
//! The same search, for natural order, out of place and at one thread.
static inline const vw2_rec_t *vw2__oop_k1_scan(const vw2_store_t *s, int N, uint8_t lay)
{
    return vw2__oop_k1_scan_ord(s, N, lay, 0);
}

/*! Returns 1 when any row of one transform exists at this length, order, placement and
 *  thread count: with lay=il, with lay=split, or without a layout. The test is that a row
 *  exists, and not that it can be read: an interleaved caller at a key that holds only a
 *  split row sees a row whose interleaved part is not measured. */
static inline int vw2_oop_k1_row_present(const vw2_store_t *s, int N, int want_scr,
                                         int pl, int T)
{
    return vw2__oop_k1_scan_pl(s, N, VW2_LAY_IL, want_scr, pl, T) != NULL ||
           vw2__oop_k1_scan_pl(s, N, VW2_LAY_SPLIT, want_scr, pl, T) != NULL ||
           vw2__oop_k1_scan_pl(s, N, VW2_LAY_ANY, want_scr, pl, T) != NULL;
}

/*! Tells which row of one transform exists at length M, by its key as it is written: returns
 *  VW2_LAY_IL, VW2_LAY_SPLIT, or VW2_LAY_ANY for a row without a layout; -1 when there is
 *  none. The match is exact on purpose. The lookup that serves a request answers a lay=il
 *  request from a row without a layout, but a ref= must name the row as it is written: one
 *  that named the request would have no target under the exact match of vw2__ref_ok. */
static inline int vw2_oop_k1_row_lay_ord(const vw2_store_t *s, int M, int want_scr)
{
    static const int lays[3] = { VW2_LAY_IL, VW2_LAY_SPLIT, VW2_LAY_ANY };
    int i, j;
    for (i = 0; i < 3; i++) {
        vw2_key_t k;
        memset(&k, 0, sizeof k);
        k.t = VW2_T_C2C; k.rank = 1; k.n[0] = M;
        k.q = 1; k.ord = want_scr ? VW2_ORD_SCR : VW2_ORD_NAT; k.pl = VW2_PL_OOP;
        k.role = VW2_ROLE_COMP; k.lay = (uint8_t)lays[i];
        for (j = 0; j < s->nrec; j++)
            if (vw2_key_eq(&s->rec[j].key, &k)) return lays[i];
    }
    return -1;
}
//! The same, for natural order.
static inline int vw2_oop_k1_row_lay(const vw2_store_t *s, int M)
{
    return vw2_oop_k1_row_lay_ord(s, M, 0);
}

#endif // VFFT_WISDOM2_OOP_ROWS_H
