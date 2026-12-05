/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/*!
 * @file wisdom2_zts_split.h
 * @brief The wisdom rows of the split library: the rows that serve a split 1D complex request
 *        in natural order, and their reading and writing.
 *
 * The key is that of the natural request of the split layout:
 * @verbatim
 *   @cell t=c2c n=N q=K ord=nat place=ip|oop lay=split
 * @endverbatim
 * and eng= on the row names the engine that won there:
 * @verbatim
 *   eng=zts chain=8.8.4.4 [tile=1024] [blk=8]
 *                  ZTURN-T of the split library serves the request. The lanes follow q: one
 *                  transform, or q lanes of a lane-major batch; blk is the block of its
 *                  blocked column form.
 *   another eng=   a row that another engine holds: an older version of the library wrote
 *                  such rows. vw2_zts_lookup reports it as held, with nothing to serve.
 * @endverbatim
 * A contiguous batch of K transforms is served from the row with q = 1 of its placement: it
 * is K separate transforms. A lane-major batch of K lanes has the row with q = K and
 * lay=slm. A create races only where no row holds the key, or when it is asked to measure
 * again.
 *
 * This file reads and writes only the rows with lay=split (one transform) and lay=slm
 * (lane-major). They are the rows of the split library alone: the ZTURN-T rows of the
 * interleaved library (lay=il, il_ztt=) and its lane-major rows (lay=lm) have other keys.
 */
#ifndef VFFT_WISDOM2_ZTS_SPLIT_H
#define VFFT_WISDOM2_ZTS_SPLIT_H

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "common/wisdom/wisdom2.h"
#include "split/rank1/zts.h"

//! The row of a split request, read into fields.
typedef struct
{
    int N;
    size_t K;
    int place_ip; //!< 1 = the in-place row
    int zts;      //!< 1 = eng=zts, with chain and tile read; 0 = held by `eng`
    char eng[16]; //!< the eng= of the row
    int nf;       //!< the stages of the chain
    int chain[VFFT_ZTS_MAX_NF];
    size_t tile;  //!< the tile; 0 = none
    int blk;      //!< lane-major rows: the block, blk=; 0 = one
    double ns;    //!< the measured time
} vfft_zts_entry_t;

//! Builds the key of the row for length N, count K and placement.
static inline void _vw2_zts_key(vw2_key_t *k, int N, size_t K, int place_ip)
{
    memset(k, 0, sizeof *k);
    k->t = VW2_T_C2C;
    k->rank = 1;
    k->n[0] = N;
    k->q = (int64_t)K;
    k->ord = VW2_ORD_NAT;
    k->pl = place_ip ? VW2_PL_IP : VW2_PL_OOP;
    /* A lane-major batch of K > 1 lanes has a key of its own, with lay=slm, beside the rows
     * of the contiguous batch at the same q: the rule of lay=lm of the interleaved library.
     * The row of one transform, which a contiguous batch runs K times, keeps lay=split. */
    k->lay = K > 1 ? VW2_LAY_SLM : VW2_LAY_SPLIT;
}

//! Parses a chain, "8.8.4.4", into integers. Returns their count; 0 when it is not a chain.
static inline int _vw2_zts_chain(const char *s, int *out, int cap)
{
    int n = 0;
    if (!s || !*s) return 0;
    while (*s)
    {
        char *end;
        long v = strtol(s, &end, 10);
        if (end == s || n >= cap) return 0;
        out[n++] = (int)v;
        s = end;
        if (*s == '.') s++;
        else if (*s) return 0;
    }
    return n;
}

/*! Reads the row of a request. Returns 1 when a row holds the key, and e->zts tells whether
 *  it is a row of ZTURN-T; 0 when no row holds it. Only a row with the layout of the key
 *  counts: a row without a layout is a row of an older store, and is not read here. */
static inline int vw2_zts_lookup(const vw2_store_t *s, int N, size_t K, int place_ip,
                                 vfft_zts_entry_t *e)
{
    vw2_key_t k;
    const vw2_rec_t *r;
    const char *eng, *ns;
    _vw2_zts_key(&k, N, K, place_ip);
    r = vw2_lookup(s, &k);
    if (!r || r->key.lay != k.lay) return 0;
    eng = vw2_rec_get(r, "eng");
    if (!eng) return 0;
    memset(e, 0, sizeof *e);
    e->N = N;
    e->K = K;
    e->place_ip = place_ip;
    snprintf(e->eng, sizeof e->eng, "%s", eng);
    ns = vw2_rec_get(r, "ns");
    e->ns = ns ? atof(ns) : 0.0;
    if (strcmp(eng, "zts")) return 1; //! another engine holds the key
    e->nf = _vw2_zts_chain(vw2_rec_get(r, "chain"), e->chain, VFFT_ZTS_MAX_NF);
    if (e->nf < 2) return 1;          //! a ZTURN-T row that does not parse: held, not served
    {
        const char *t = vw2_rec_get(r, "tile");
        const char *b = vw2_rec_get(r, "blk");
        e->tile = t ? (size_t)atol(t) : 0;
        e->blk = b ? atoi(b) : 0;
    }
    e->zts = 1;
    return 1;
}

//! Writes the measure and the origin tokens of a row: ran=, ns=, metric=, units=, src=, date=.
static inline int _vw2_zts_tail(vw2_rec_t *r, size_t ran, double ns)
{
    char b[48];
    snprintf(b, sizeof b, "%lld", (long long)ran);
    if (vw2_rec_set(r, 2, "ran", b) != VW2_OK) return -1;
    if (ns > 0.0)
    {
        snprintf(b, sizeof b, "%.1f", ns);
        if (vw2_rec_set(r, 2, "ns", b) != VW2_OK) return -1;
        if (vw2_rec_set(r, 2, "metric", "fwd1") != VW2_OK) return -1;
        if (vw2_rec_set(r, 2, "units", "ns") != VW2_OK) return -1;
    }
    if (vw2_rec_set(r, 2, "src", "race") != VW2_OK) return -1;
    //! The day of the race: the merge rule compares dates.
    {
        time_t now = time(NULL);
        struct tm *tmv = localtime(&now);
        if (tmv)
        {
            snprintf(b, sizeof b, "%04d-%02d-%02d", tmv->tm_year + 1900, tmv->tm_mon + 1, tmv->tm_mday);
            if (vw2_rec_set(r, 2, "date", b) != VW2_OK) return -1;
        }
    }
    return 0;
}

/*! Records the row of ZTURN-T at a key: the chain, the tile, the block (for a lane-major row
 *  with blk > 1 only), and the measured time of the forward transform. Returns 0, or -1. */
static inline int vw2_zts_bank(vw2_store_t *s, int N, size_t K, int place_ip,
                               const int *chain, int nf, size_t tile, int blk, double ns)
{
    vw2_rec_t r;
    char b[64];
    int i, off = 0;
    memset(&r, 0, sizeof r);
    _vw2_zts_key(&r.key, N, K, place_ip);
    if (nf < 2 || nf > VFFT_ZTS_MAX_NF) return -1;
    for (i = 0; i < nf; i++)
        off += snprintf(b + off, sizeof b - (size_t)off, "%s%d", i ? "." : "", chain[i]);
    if (vw2_rec_set(&r, 1, "eng", "zts") != VW2_OK ||
        vw2_rec_set(&r, 1, "chain", b) != VW2_OK)
        goto refuse;
    if (tile)
    {
        snprintf(b, sizeof b, "%zu", tile);
        if (vw2_rec_set(&r, 1, "tile", b) != VW2_OK) goto refuse;
    }
    if (blk > 1)
    {
        snprintf(b, sizeof b, "%d", blk);
        if (vw2_rec_set(&r, 1, "blk", b) != VW2_OK) goto refuse;
    }
    if (_vw2_zts_tail(&r, K, ns)) goto refuse;
    if (vw2_bank(s, &r) != VW2_OK) goto refuse;
    return 0;
refuse:
    vw2_rec_free(&r);
    fprintf(stderr, "[wisdom2] zts bank refused (N=%d q=%zu %s)\n", N, K, place_ip ? "ip" : "oop");
    return -1;
}

/*! Records that another engine holds a key: eng is the name of that engine. Nothing in the
 *  library calls it at present. */
static inline int vw2_zts_bank_held(vw2_store_t *s, int N, size_t K, int place_ip,
                                    const char *eng, double ns)
{
    vw2_rec_t r;
    memset(&r, 0, sizeof r);
    _vw2_zts_key(&r.key, N, K, place_ip);
    if (vw2_rec_set(&r, 1, "eng", eng) != VW2_OK) goto refuse;
    if (_vw2_zts_tail(&r, K, ns)) goto refuse;
    if (vw2_bank(s, &r) != VW2_OK) goto refuse;
    return 0;
refuse:
    vw2_rec_free(&r);
    fprintf(stderr, "[wisdom2] zts held-bank refused (N=%d q=%zu %s)\n", N, K, place_ip ? "ip" : "oop");
    return -1;
}

#endif // VFFT_WISDOM2_ZTS_SPLIT_H
