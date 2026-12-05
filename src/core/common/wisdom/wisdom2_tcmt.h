/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/*!
 * @file wisdom2_tcmt.h
 * @brief How a contiguous batch uses the threads: its row, and the reading and writing of
 *        it.
 *
 * A contiguous batch of K > 1 transforms has one choice with threads: the serial loop, or
 * slabs of ceil(K / T) whole transforms, one slab for each slot of the pool. The interleaved
 * library runs the slabs on copies of the plan (_tc_mt_decide, vfft.c); the split library
 * on the planes of its workers (split/rank1/c2c_create_split.h). The choice is measured in
 * the create, at the key of the batch itself and at the thread count of the plan, and
 * recorded as
 * @verbatim
 *   @cell t=... n=N q=K ord= place= lay=il|split nthreads=T | eng=tcb tcmt=0|1|2
 * @endverbatim
 * tcmt: 0 = the serial loop, 1 = slabs or blocks, 2 = tiles. The thread count is in the key,
 * as for every row measured with threads (format 1.3): a worker gets ceil(K / T)
 * transforms, so the winner changes with T, and K = 4 leaves half of eight workers idle.
 * eng=tcb keeps the row away from every reader of plans, which test the engine name: the
 * row of a batch can never be served as a plan. Both layouts use this file, so it is in
 * common/.
 */
#ifndef VFFT_WISDOM2_TCMT_H
#define VFFT_WISDOM2_TCMT_H

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "common/wisdom/wisdom2.h"

//! Builds the key of the row of a 1D batch.
static inline void vw2__tcmt_key(vw2_key_t *k, int t, int N, size_t K,
                                 int ord, int pl, uint8_t lay, int T)
{
    memset(k, 0, sizeof *k);
    k->t = (uint8_t)t;
    k->rank = 1;
    k->n[0] = N;
    k->q = (int64_t)K;
    k->ord = (int8_t)ord;
    k->pl = (int8_t)pl;
    k->lay = lay;
    k->nthreads = (uint8_t)(T > 1 ? T : 0);
}

//! Builds the key of the same row for a plan of rank 2 or above: how that plan uses its threads.
static inline void vw2__tcmt_key_nd(vw2_key_t *k, int t, int rank, const int *n, size_t K,
                                    int ord, int pl, uint8_t lay, int T)
{
    int i;
    vw2__tcmt_key(k, t, n[0], K, ord, pl, lay, T);
    k->rank = (uint8_t)rank;
    for (i = 1; i < rank && i < VW2_MAX_DIMS; i++) k->n[i] = n[i];
}

//! Reads tcmt from the row at a key. Returns 1 when the store has the row.
static inline int vw2__tcmt_read(const vw2_store_t *s, const vw2_key_t *k, int *tcmt)
{
    const vw2_rec_t *r = vw2_lookup(s, k);
    const char *eng, *v;
    if (!r) return 0;
    eng = vw2_rec_get(r, "eng");
    if (!eng || strcmp(eng, "tcb")) return 0;
    v = vw2_rec_get(r, "tcmt");
    if (!v) return 0;
    *tcmt = atoi(v); //! 0 = serial, 1 = slabs or blocks, 2 = tiles
    return 1;
}

//! Reads the choice of a plan of rank 2 or above. Returns 1 when the store has it.
static inline int vw2_tcmt_lookup_nd(const vw2_store_t *s, int t, int rank, const int *n,
                                     size_t K, int ord, int pl, uint8_t lay, int T, int *tcmt)
{
    vw2_key_t k;
    vw2__tcmt_key_nd(&k, t, rank, n, K, ord, pl, lay, T);
    return vw2__tcmt_read(s, &k, tcmt);
}

//! Reads the choice of a 1D batch. Returns 1 when the store has it.
static inline int vw2_tcmt_lookup(const vw2_store_t *s, int t, int N,
                                  size_t K, int ord, int pl,
                                  uint8_t lay, int T, int *tcmt)
{
    vw2_key_t k;
    const vw2_rec_t *r;
    const char *eng, *v;
    vw2__tcmt_key(&k, t, N, K, ord, pl, lay, T);
    r = vw2_lookup(s, &k);
    if (!r) return 0;
    eng = vw2_rec_get(r, "eng");
    if (!eng || strcmp(eng, "tcb")) return 0;
    v = vw2_rec_get(r, "tcmt");
    if (!v) return 0;
    *tcmt = atoi(v); //! 0 = serial, 1 = slabs or blocks, 2 = tiles
    return 1;
}

//! Records the choice at a key: eng=tcb tcmt= | ran= ns= metric=fwd1 units=ns src=race date=.
static inline int vw2__tcmt_bank_key(vw2_store_t *st, const vw2_key_t *key, size_t K, int tcmt, double ns);
//! Records the choice of a plan of rank 2 or above.
static inline int vw2_tcmt_bank_nd(vw2_store_t *st, int t, int rank, const int *n,
                                   size_t K, int ord, int pl, uint8_t lay,
                                   int tcmt, int T, double ns)
{
    vw2_key_t k;
    vw2__tcmt_key_nd(&k, t, rank, n, K, ord, pl, lay, T);
    return vw2__tcmt_bank_key(st, &k, K, tcmt, ns);
}
//! Records the choice of a 1D batch.
static inline int vw2_tcmt_bank(vw2_store_t *st, int t, int N,
                                size_t K, int ord, int pl, uint8_t lay,
                                int tcmt, int T, double ns)
{
    vw2_key_t k;
    vw2__tcmt_key(&k, t, N, K, ord, pl, lay, T);
    return vw2__tcmt_bank_key(st, &k, K, tcmt, ns);
}
static inline int vw2__tcmt_bank_key(vw2_store_t *st, const vw2_key_t *key, size_t K, int tcmt, double ns)
{
    vw2_rec_t rec;
    char b[32];
    int rc;
    memset(&rec, 0, sizeof rec);
    rec.key = *key;
    snprintf(b, sizeof b, "%d", tcmt);
    if (vw2_rec_set(&rec, 1, "eng", "tcb") != VW2_OK ||
        vw2_rec_set(&rec, 1, "tcmt", b) != VW2_OK)
        goto refuse;
    snprintf(b, sizeof b, "%zu", K);
    if (vw2_rec_set(&rec, 2, "ran", b) != VW2_OK) goto refuse;
    if (ns > 0.0)
    {
        snprintf(b, sizeof b, "%.2f", ns);
        if (vw2_rec_set(&rec, 2, "ns", b) != VW2_OK ||
            vw2_rec_set(&rec, 2, "metric", "fwd1") != VW2_OK ||
            vw2_rec_set(&rec, 2, "units", "ns") != VW2_OK)
            goto refuse;
    }
    if (vw2_rec_set(&rec, 2, "src", "race") != VW2_OK) goto refuse;
    {
        char d[16];
        time_t now = time(NULL);
        struct tm *tmv = localtime(&now);
        if (tmv && strftime(d, sizeof d, "%Y-%m-%d", tmv))
            vw2_rec_set(&rec, 2, "date", d);
    }
    rc = vw2_bank(st, &rec);
    if (rc != VW2_OK) vw2_rec_free(&rec);
    return rc;
refuse:
    vw2_rec_free(&rec);
    fprintf(stderr, "[wisdom2] tcmt bank refused (token-refused)\n");
    return -1;
}

#endif // VFFT_WISDOM2_TCMT_H
