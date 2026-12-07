/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/*!
 * @file wisdom2_real_il.h
 * @brief The rows of the 1D real transforms of the interleaved library: which engine serves,
 *        and what that engine needs to build its plan.
 *
 * One row for each transform, N, placement and thread count, with q=1 and ord=nat, in the
 * real shard. A plan for several threads has nthreads= in its key, and nothing serves across
 * thread counts. The key is the one that the zr2c rows use. The payload names the engine,
 * and then what the engine itself reads:
 * @verbatim
 *   eng=zr2c route=child_oop_il|child_nat_ip [fold=st|mt] il_route=... il_*=...
 *        The complex transform of N/2 with a fold (il/real/zr2c_build.h). route= is the
 *        placement of the child; fold= says how the fold runs, on a row for several
 *        threads. The child, the complex plan of N/2 raced as a part of the real
 *        transform, is written in the tokens of the row of one complex transform
 *        (il_route, il_pair, il_chain, il_flat, il_forms, il_tw, il_ztt, il_sb, il_kv),
 *        with il_bkv for the backward forms that the child of a C2R runs. A four-step
 *        child (il_route=fs) adds the rows of its own child under fs_, as the zfsr row
 *        does.
 *   eng=zrp pair=R1.R2 leaf=n1t|r2z
 *        The real pair (il/real/zrp.h): n1t is form A, r2z is form B.
 *   eng=zttr chain=4.8.8.4 tile=512 stk=3 [mt=1|2]
 *        ZTURN-T for real data (il/real/zttr.h): the chain, the tile, the stack alignment;
 *        on a row for several threads, the threaded form.
 *   eng=zfsr split=1024x2048 fs_*=...
 *        The real four-step (il/real/zfsr.h): the split of N/2, and its child in the
 *        tokens of the child's own row: the payload of the 2D plan under fs_ (fs_chain,
 *        fs_wl, fs_tf, fs_ro, ...), which carries the row plan of N2 itself under rp_
 *        (il/wisdom/wisdom2_child.h). An older row carries fs_row_ tokens, which are read
 *        where they are present.
 *   eng=zrm
 *        One kernel for the whole transform, N <= 64 (il/real/zrm.h): nothing more to
 *        read.
 *   eng=zrf chain=9.9.5 msz=0|1 tile=256 [mt=1|2]
 *        The real flat chain, for odd N (il/real/zrf.h): the chain; whether the stage form
 *        with separate real and imaginary values runs where it exists; the tile in
 *        complex values, 0 for none; on a row for several threads, the threaded form.
 *   eng=zrb m=1152 in=ztt in_sh=4.4.8.9 in_tw=0 [mt=1|2]
 *        The real Bluestein, for an odd N with no chain (il/real/zrb.h): the length of the
 *        convolution, and the inner plan in the tokens of the prime row; on a row for
 *        several threads, the threaded form (il/real/zrb_mt.h: 1 = blocks, 2 = tiles).
 * @endverbatim
 * The create (il/real/real_create_il.h) reads the engine first, and lets the engine read the
 * rest. With no row it races the engines and records the winner here. The writer of the
 * zr2c rows keeps its guard against another engine (vw2_oop_zr2c_cell_taken), so a key that
 * the pair holds takes no zr2c row until the create records it again.
 */
#ifndef VFFT_WISDOM2_REAL_IL_H
#define VFFT_WISDOM2_REAL_IL_H

#include <stdio.h>
#include <string.h>

#include "wisdom2.h"
#include "wisdom2_oop_rows.h" // vw2__oop_stamp_date
#include "wisdom2_oop_il.h"   // the tokens of the row of one complex transform, for the zr2c child

//! Builds the key of the row of a 1D real transform.
static inline void vw2_real_il_key(vw2_key_t *k, int realN, int is_c2r, int is_inplace, int T)
{
    memset(k, 0, sizeof *k);
    k->t = is_c2r ? VW2_T_C2R : VW2_T_R2C;
    k->rank = 1; k->n[0] = realN;
    k->q = 1; k->ord = VW2_ORD_NAT;
    k->pl = is_inplace ? VW2_PL_IP : VW2_PL_OOP;
    k->nthreads = (uint8_t)(T > 1 ? T : 0); //! a row for each thread count (1.3)
}

/*!
 * @brief Builds the key of the row of a real-to-real transform.
 *
 * One row for each transform, in the real shard:
 * @verbatim
 *   t=dst2|dst3  n=N q=1 ord=nat place=oop [nthreads=T] | eng=dst dst_k1=... dst_1_eng=...
 *   t=dst1       ... | eng=dst dst_k1=t=r2c,n=<2(N+1)>,...
 *   t=dct1       ... | eng=dct dct_k1=t=r2c,n=<2(N-1)>,...
 *   t=dct2|dct3  ... | eng=dct dct_k1=... dct_1_eng=...
 *   t=dct4       ... | eng=dct dct_k1=t=c2c,n=<N/2>,...   (odd N: t=r2c,n=N)
 *   t=dst4       ... | eng=dst dst_k1=t=c2c,n=<N/2>,...   (odd N: t=r2c,n=N)
 * @endverbatim
 * What each transform is. A DST-II is a pass that reorders, an R2C of N and a pass that
 * rotates; a DST-III is a pass that rotates, a C2R of N and a pass that reorders
 * (il/real/dst.h). A DST-I is an R2C of 2 (N + 1) of the input extended as an odd sequence,
 * and a DCT-I an R2C of 2 (N - 1) of the input extended as an even one, each between the
 * pass that extends and the pass that takes the outputs from the half spectrum
 * (il/real/dct1_dst1.h). A DCT-II and a DCT-III are the steps of the sine pair without the
 * change of sign and the reversal (il/real/dct.h). A DCT-IV and a DST-IV are one FFT between
 * two passes: a C2C of N/2 for an even N, an R2C of N for an odd one (il/real/dct4_dst4.h);
 * their rows carry no time.
 *
 * The FFT inside is a child plan (il/wisdom/wisdom2_child.h, il/real/real_child.h): it is
 * raced in the private store of the transform, each candidate timed as the whole
 * real-to-real transform (il/real/real_role.h), and its rows travel on this row under the
 * prefix dst_ or dct_. A real-to-real create never reads or writes an R2C or a C2R row. The
 * plans do not depend on the placement, because the FFT runs out of place for either one: so
 * one row, with place=oop, serves both, as the rows of rank 2 do. A DST-II plan and a
 * DST-III plan each read both of their rows, one transform forward and the other backward;
 * DCT-I and DST-I are their own inverses and have one row each. ns is the time of one call
 * of the whole transform, for the winner of the race.
 *
 * @param k  the key to fill
 * @param t  VW2_T_DCT1 .. VW2_T_DST4
 * @param N  the length
 * @param T  the thread count
 */
static inline void vw2_r2r_key(vw2_key_t *k, int t, int N, int T)
{
    memset(k, 0, sizeof *k);
    k->t = (uint8_t)t;
    k->rank = 1; k->n[0] = N;
    k->q = 1; k->ord = VW2_ORD_NAT;
    k->pl = VW2_PL_OOP;
    k->nthreads = (uint8_t)(T > 1 ? T : 0);
}
/*! Records the row of a real-to-real transform without its child, whose rows
 *  il/wisdom/wisdom2_child.h puts on it: the eng= value, and the time of one call of the whole
 *  transform where the race gave one (ns > 0). It takes the place of any row at the key. */
static inline int vw2_r2r_bank(vw2_store_t *s, const vw2_key_t *key, const char *eng, double ns)
{
    vw2_rec_t r;
    char b[48];
    int rc;
    memset(&r, 0, sizeof r);
    r.key = *key;
    if (vw2_rec_set(&r, 1, "eng", eng) != VW2_OK ||
        vw2_rec_set(&r, 2, "ran", "1") != VW2_OK ||
        vw2_rec_set(&r, 2, "src", "race") != VW2_OK) { vw2_rec_free(&r); return -1; }
    if (ns > 0.0) {
        snprintf(b, sizeof b, "%.1f", ns);
        if (vw2_rec_set(&r, 2, "ns", b) != VW2_OK ||
            vw2_rec_set(&r, 2, "metric", "fwd1") != VW2_OK ||
            vw2_rec_set(&r, 2, "units", "ns") != VW2_OK) { vw2_rec_free(&r); return -1; }
    }
    vw2__oop_stamp_date(&r);
    rc = vw2_bank(s, &r);
    if (rc != VW2_OK) { vw2_rec_free(&r); return rc; }
    return VW2_OK;
}

/*! Returns the engine recorded for a 1D real transform ("zr2c", "zrp", "zttr", "zfsr", "zrm",
 *  "zrf", "zrb"), or NULL when there is no measured row; a seed row counts as none. For
 *  eng=zrp the pair and the form are read as well: a pair token that is missing or malformed
 *  gives NULL; *form is 0 for leaf=n1t or no leaf token, 1 for leaf=r2z. */
static inline const char *vw2_real_il_lookup(const vw2_store_t *s, int realN,
                                             int is_c2r, int is_inplace, int T,
                                             int *R1, int *R2, int *form)
{
    vw2_key_t k;
    const vw2_rec_t *r;
    const char *eng;
    *R1 = *R2 = *form = 0;
    vw2_real_il_key(&k, realN, is_c2r, is_inplace, T);
    r = vw2_lookup(s, &k);
    if (!r || vw2__is_seed(r)) return NULL;
    eng = vw2_rec_get(r, "eng");
    if (!eng) return NULL;
    if (!strcmp(eng, "zrp")) {
        const char *pair = vw2_rec_get(r, "pair"), *leaf = vw2_rec_get(r, "leaf");
        int a = 0, b = 0;
        if (!pair || sscanf(pair, "%d.%d", &a, &b) != 2 || a <= 0 || b <= 0) return NULL;
        *R1 = a; *R2 = b;
        *form = (leaf && !strcmp(leaf, "r2z")) ? 1 : 0;
    }
    return eng;
}

/*! Records the real pair at the key, in place of whatever engine held it; the store reports
 *  a change of engine on standard error. ns is the median time of the winner, and a value
 *  <= 0 writes no measure. */
static inline int vw2_real_il_bank_zrp(vw2_store_t *s, int realN, int is_c2r,
                                       int is_inplace, int T, int R1, int R2, int form, double ns)
{
    vw2_rec_t r;
    char b[48];
    int rc;
    memset(&r, 0, sizeof r);
    vw2_real_il_key(&r.key, realN, is_c2r, is_inplace, T);
    snprintf(b, sizeof b, "%d.%d", R1, R2);
    if (vw2_rec_set(&r, 1, "eng", "zrp") != VW2_OK ||
        vw2_rec_set(&r, 1, "pair", b) != VW2_OK ||
        vw2_rec_set(&r, 1, "leaf", form ? "r2z" : "n1t") != VW2_OK ||
        vw2_rec_set(&r, 2, "ran", "1") != VW2_OK ||
        vw2_rec_set(&r, 2, "src", "race") != VW2_OK) { vw2_rec_free(&r); return -1; }
    if (ns > 0.0) {
        snprintf(b, sizeof b, "%.1f", ns);
        if (vw2_rec_set(&r, 2, "ns", b) != VW2_OK ||
            vw2_rec_set(&r, 2, "metric", is_c2r ? "bwd1" : "fwd1") != VW2_OK ||
            vw2_rec_set(&r, 2, "units", "ns") != VW2_OK) { vw2_rec_free(&r); return -1; }
    }
    vw2__oop_stamp_date(&r);
    rc = vw2_bank(s, &r);
    if (rc != VW2_OK) { vw2_rec_free(&r); return rc; }
    return VW2_OK;
}

/*! Records an engine that needs nothing more to build its plan, in place of whatever engine
 *  held the key: eng=zrm, whose kernel follows from the transform and N. */
static inline int vw2_real_il_bank_eng(vw2_store_t *s, int realN, int is_c2r,
                                       int is_inplace, int T, const char *eng, double ns)
{
    vw2_rec_t r;
    char b[48];
    int rc;
    memset(&r, 0, sizeof r);
    vw2_real_il_key(&r.key, realN, is_c2r, is_inplace, T);
    if (vw2_rec_set(&r, 1, "eng", eng) != VW2_OK ||
        vw2_rec_set(&r, 2, "ran", "1") != VW2_OK ||
        vw2_rec_set(&r, 2, "src", "race") != VW2_OK) { vw2_rec_free(&r); return -1; }
    if (ns > 0.0) {
        snprintf(b, sizeof b, "%.1f", ns);
        if (vw2_rec_set(&r, 2, "ns", b) != VW2_OK ||
            vw2_rec_set(&r, 2, "metric", is_c2r ? "bwd1" : "fwd1") != VW2_OK ||
            vw2_rec_set(&r, 2, "units", "ns") != VW2_OK) { vw2_rec_free(&r); return -1; }
    }
    vw2__oop_stamp_date(&r);
    rc = vw2_bank(s, &r);
    if (rc != VW2_OK) { vw2_rec_free(&r); return rc; }
    return VW2_OK;
}
//! Records eng=zrm at the key.
static inline int vw2_real_il_bank_zrm(vw2_store_t *s, int realN, int is_c2r, int is_inplace, int T, double ns)
{
    return vw2_real_il_bank_eng(s, realN, is_c2r, is_inplace, T, "zrm", ns);
}

/*! Reads what the real flat chain recorded at the key. Returns 1 with chain[0..*K-1], *nomsz,
 *  *tile and *mt filled; 0 when the engine of the row is not zrf, or a token is malformed.
 *  max is the room in chain. */
static inline int vw2_real_il_lookup_zrf(const vw2_store_t *s, int realN, int is_c2r,
                                         int is_inplace, int T, int *chain, int max, int *K, int *nomsz,
                                         int *tile, int *mt)
{
    vw2_key_t k;
    const vw2_rec_t *r;
    const char *eng, *ch, *ms, *tl;
    long prod = 1;
    int n = 0;
    *K = 0; *nomsz = 0; *tile = 0; *mt = 0;
    vw2_real_il_key(&k, realN, is_c2r, is_inplace, T);
    r = vw2_lookup(s, &k);
    if (!r || vw2__is_seed(r)) return 0;
    eng = vw2_rec_get(r, "eng");
    if (!eng || strcmp(eng, "zrf")) return 0;
    ch = vw2_rec_get(r, "chain"); ms = vw2_rec_get(r, "msz"); tl = vw2_rec_get(r, "tile");
    if (!ch) return 0;
    while (*ch && n < max) {
        char *end;
        long v = strtol(ch, &end, 10);
        if (end == ch || v < 3 || !(v & 1)) return 0;
        chain[n++] = (int)v;
        prod *= v;
        ch = end;
        if (*ch == '.') ch++;
        else if (*ch) return 0;
    }
    if (n < 2 || *ch || prod != (long)realN) return 0;
    *K = n;
    *nomsz = (ms && ms[0] == '0') ? 1 : 0;
    if (tl) { const int v = atoi(tl); if (v < 0) return 0; *tile = v; }
    //! The threaded form, on a row for several threads: 1 or 2; absent = serial.
    {
        const char *m = vw2_rec_get(r, "mt");
        if (m) { const int v = atoi(m); if (v >= 1 && v <= 2) *mt = v; }
    }
    return 1;
}

//! Records the real flat chain at the key, in place of whatever engine held it.
static inline int vw2_real_il_bank_zrf(vw2_store_t *s, int realN, int is_c2r, int is_inplace, int T,
                                       const int *chain, int K, int nomsz, int tile, int mt, double ns)
{
    vw2_rec_t r;
    char b[64];
    int rc, off = 0;
    memset(&r, 0, sizeof r);
    vw2_real_il_key(&r.key, realN, is_c2r, is_inplace, T);
    for (int i = 0; i < K && off < (int)sizeof b - 4; i++)
        off += snprintf(b + off, sizeof b - (size_t)off, "%s%d", i ? "." : "", chain[i]);
    if (vw2_rec_set(&r, 1, "eng", "zrf") != VW2_OK ||
        vw2_rec_set(&r, 1, "chain", b) != VW2_OK ||
        vw2_rec_set(&r, 1, "msz", nomsz ? "0" : "1") != VW2_OK) { vw2_rec_free(&r); return -1; }
    snprintf(b, sizeof b, "%d", tile > 0 ? tile : 0);
    if (vw2_rec_set(&r, 1, "tile", b) != VW2_OK ||
        (mt > 0 && vw2_rec_set(&r, 1, "mt", mt == 2 ? "2" : "1") != VW2_OK) ||
        vw2_rec_set(&r, 2, "ran", "1") != VW2_OK ||
        vw2_rec_set(&r, 2, "src", "race") != VW2_OK) { vw2_rec_free(&r); return -1; }
    if (ns > 0.0) {
        snprintf(b, sizeof b, "%.1f", ns);
        if (vw2_rec_set(&r, 2, "ns", b) != VW2_OK ||
            vw2_rec_set(&r, 2, "metric", is_c2r ? "bwd1" : "fwd1") != VW2_OK ||
            vw2_rec_set(&r, 2, "units", "ns") != VW2_OK) { vw2_rec_free(&r); return -1; }
    }
    vw2__oop_stamp_date(&r);
    rc = vw2_bank(s, &r);
    if (rc != VW2_OK) { vw2_rec_free(&r); return rc; }
    return VW2_OK;
}

/*! Reads what the real Bluestein recorded at the key with q = K. Returns 1 with *M and the
 *  kind, the shape and the tile of the inner plan filled; 0 when the engine of the row is
 *  not zrb, or a token is malformed. */
static inline int vw2_real_il_lookup_zrb_q(const vw2_store_t *s, int realN, int K, int is_c2r,
                                           int is_inplace, int T, int *M, char *kind, size_t ksz,
                                           char *shape, size_t ssz, int *tw, int *mt)
{
    vw2_key_t k;
    const vw2_rec_t *r;
    const char *eng, *m, *in, *sh, *t;
    *M = 0; *tw = 0; kind[0] = 0; shape[0] = 0;
    if (mt) *mt = 0;
    vw2_real_il_key(&k, realN, is_c2r, is_inplace, T);
    k.q = K; //! q = 1: one transform; q = K: a lane-major batch
    r = vw2_lookup(s, &k);
    if (!r || vw2__is_seed(r)) return 0;
    eng = vw2_rec_get(r, "eng");
    if (!eng || strcmp(eng, "zrb")) return 0;
    m = vw2_rec_get(r, "m"); in = vw2_rec_get(r, "in"); sh = vw2_rec_get(r, "in_sh"); t = vw2_rec_get(r, "in_tw");
    if (!m || !in || !sh) return 0;
    *M = atoi(m);
    if (*M < realN + (realN - 1) / 2) return 0;
    snprintf(kind, ksz, "%s", in);
    snprintf(shape, ssz, "%s", sh);
    if (t) { const int v = atoi(t); if (v < 0) return 0; *tw = v; }
    if (mt) { const int v = vw2__oop_geti(r, "mt", 0); *mt = (v >= 0 && v <= 2) ? v : 0; }
    return 1;
}
//! The same for one transform; *mt gets the threaded form of a row for several threads.
static inline int vw2_real_il_lookup_zrb(const vw2_store_t *s, int realN, int is_c2r,
                                         int is_inplace, int T, int *M, char *kind, size_t ksz,
                                         char *shape, size_t ssz, int *tw, int *mt)
{
    return vw2_real_il_lookup_zrb_q(s, realN, 1, is_c2r, is_inplace, T, M, kind, ksz, shape, ssz, tw, mt);
}

/*! Records the real Bluestein at the key, in place of whatever engine held it. K > 1 is the
 *  row of a lane-major batch, with q = K. */
static inline int vw2_real_il_bank_zrb_q(vw2_store_t *s, int realN, int K, int is_c2r, int is_inplace, int T,
                                         int M, const char *kind, const char *shape, int tw, int mt, double ns)
{
    vw2_rec_t r;
    char b[64];
    int rc;
    memset(&r, 0, sizeof r);
    vw2_real_il_key(&r.key, realN, is_c2r, is_inplace, T);
    r.key.q = K;
    snprintf(b, sizeof b, "%d", M);
    if (vw2_rec_set(&r, 1, "eng", "zrb") != VW2_OK ||
        vw2_rec_set(&r, 1, "m", b) != VW2_OK ||
        vw2_rec_set(&r, 1, "in", kind) != VW2_OK ||
        vw2_rec_set(&r, 1, "in_sh", shape) != VW2_OK) { vw2_rec_free(&r); return -1; }
    snprintf(b, sizeof b, "%d", tw > 0 ? tw : 0);
    if (vw2_rec_set(&r, 1, "in_tw", b) != VW2_OK) { vw2_rec_free(&r); return -1; }
    //! The threaded form, on a row for several threads (il/real/zrb_mt.h).
    if (mt > 0)
    {
        snprintf(b, sizeof b, "%d", mt);
        if (vw2_rec_set(&r, 1, "mt", b) != VW2_OK) { vw2_rec_free(&r); return -1; }
    }
    if (vw2_rec_set(&r, 2, "ran", "1") != VW2_OK ||
        vw2_rec_set(&r, 2, "src", "race") != VW2_OK) { vw2_rec_free(&r); return -1; }
    if (ns > 0.0) {
        snprintf(b, sizeof b, "%.1f", ns);
        if (vw2_rec_set(&r, 2, "ns", b) != VW2_OK ||
            vw2_rec_set(&r, 2, "metric", K > 1 ? (is_c2r ? "bwdK" : "fwdK") : (is_c2r ? "bwd1" : "fwd1")) != VW2_OK ||
            vw2_rec_set(&r, 2, "units", "ns") != VW2_OK) { vw2_rec_free(&r); return -1; }
    }
    vw2__oop_stamp_date(&r);
    rc = vw2_bank(s, &r);
    if (rc != VW2_OK) { vw2_rec_free(&r); return rc; }
    return VW2_OK;
}
//! The same for one transform.
static inline int vw2_real_il_bank_zrb(vw2_store_t *s, int realN, int is_c2r, int is_inplace, int T,
                                       int M, const char *kind, const char *shape, int tw, int mt, double ns)
{
    return vw2_real_il_bank_zrb_q(s, realN, 1, is_c2r, is_inplace, T, M, kind, shape, tw, mt, ns);
}

/*! Builds the key of a real row with q = K. The Bluestein over the lanes of a batch has the
 *  row with q = K, the batch count: eng=zrbl m= chain= forms= wc=. */
static inline void vw2_real_il_key_k(vw2_key_t *k, int realN, int K, int is_c2r, int is_inplace, int T)
{
    vw2_real_il_key(k, realN, is_c2r, is_inplace, T);
    k->q = K;
}
/*! Reads what the Bluestein over lanes recorded at the key with q = K: m=, chain=, forms=
 *  and wc=. Returns 1 when the row has eng=zrbl and its tokens read. */
static inline int vw2_real_il_lookup_zrbl(const vw2_store_t *s, int realN, int K, int is_c2r,
                                          int is_inplace, int T, int *M, int *chain, int max, int *nst,
                                          char *forms, size_t fsz, int *wc)
{
    vw2_key_t k;
    const vw2_rec_t *r;
    const char *eng, *m, *ch, *fo, *w;
    long prod = 1;
    int n = 0;
    *M = 0; *nst = 0; *wc = 0; forms[0] = 0;
    vw2_real_il_key_k(&k, realN, K, is_c2r, is_inplace, T);
    r = vw2_lookup(s, &k);
    if (!r || vw2__is_seed(r)) return 0;
    eng = vw2_rec_get(r, "eng");
    if (!eng || strcmp(eng, "zrbl")) return 0;
    m = vw2_rec_get(r, "m"); ch = vw2_rec_get(r, "chain"); fo = vw2_rec_get(r, "forms"); w = vw2_rec_get(r, "wc");
    if (!m || !ch) return 0;
    *M = atoi(m);
    if (*M < realN + (realN - 1) / 2) return 0;
    while (*ch && n < max) {
        char *end;
        long v = strtol(ch, &end, 10);
        if (end == ch || v < 2) return 0;
        chain[n++] = (int)v;
        prod *= v;
        ch = end;
        if (*ch == '.') ch++;
        else if (*ch) return 0;
    }
    if (n < 1 || *ch || prod != (long)*M) return 0;
    *nst = n;
    if (fo && strcmp(fo, "-")) snprintf(forms, fsz, "%s", fo);
    if (w) { const int v = atoi(w); if (v < 0) return 0; *wc = v; }
    return 1;
}
//! Records the Bluestein over lanes at the key with q = K.
static inline int vw2_real_il_bank_zrbl(vw2_store_t *s, int realN, int K, int is_c2r, int is_inplace, int T,
                                        int M, const int *chain, int nst, const char *forms, int wc, double ns)
{
    vw2_rec_t r;
    char b[64];
    int rc, off = 0;
    memset(&r, 0, sizeof r);
    vw2_real_il_key_k(&r.key, realN, K, is_c2r, is_inplace, T);
    snprintf(b, sizeof b, "%d", M);
    if (vw2_rec_set(&r, 1, "eng", "zrbl") != VW2_OK || vw2_rec_set(&r, 1, "m", b) != VW2_OK) { vw2_rec_free(&r); return -1; }
    for (int i = 0; i < nst && off < (int)sizeof b - 4; i++)
        off += snprintf(b + off, sizeof b - (size_t)off, "%s%d", i ? "." : "", chain[i]);
    if (vw2_rec_set(&r, 1, "chain", b) != VW2_OK ||
        vw2_rec_set(&r, 1, "forms", forms && forms[0] ? forms : "-") != VW2_OK) { vw2_rec_free(&r); return -1; }
    snprintf(b, sizeof b, "%d", wc > 0 ? wc : 0);
    if (vw2_rec_set(&r, 1, "wc", b) != VW2_OK ||
        vw2_rec_set(&r, 2, "ran", "1") != VW2_OK ||
        vw2_rec_set(&r, 2, "src", "race") != VW2_OK) { vw2_rec_free(&r); return -1; }
    if (ns > 0.0) {
        snprintf(b, sizeof b, "%.1f", ns);
        if (vw2_rec_set(&r, 2, "ns", b) != VW2_OK ||
            vw2_rec_set(&r, 2, "metric", is_c2r ? "bwdK" : "fwdK") != VW2_OK ||
            vw2_rec_set(&r, 2, "units", "ns") != VW2_OK) { vw2_rec_free(&r); return -1; }
    }
    vw2__oop_stamp_date(&r);
    rc = vw2_bank(s, &r);
    if (rc != VW2_OK) { vw2_rec_free(&r); return rc; }
    return VW2_OK;
}

/*!
 * @brief The child of a zr2c row: the complex plan of N/2, as the row stores it.
 *
 * The child is raced as a part of the real transform, with the fold and at the placement of
 * the row, so it is the result of this row: its tokens are on this row and never on a
 * complex row. A zr2c create reads and writes no complex row. The tokens are those of the
 * row of one complex transform (il/wisdom/wisdom2_oop_il.h), with il_bkv for the backward
 * forms, the only forms that the child of a C2R runs. There is one row for each transform,
 * N, placement and thread count; on a row for several threads, fold= says how the fold runs.
 * The row of a prime child travels here as well, in the tokens of the prime row under
 * il_prime: the method and the inner plan, raced on the convolution of this transform with
 * no store. So a zr2c create reads and writes no prime row either.
 * @verbatim
 *   mt      il_mt, on a row for several threads: the threaded form of the child, in the
 *           tokens of the row of one complex transform at T. For ZTURN-T, the flat chain
 *           and the prime engine it is their form (1 = blocks, 2 = tiles); for the
 *           four-step, the N1 of its split at T, with its child at T under fs_. Absent =
 *           the child for one thread.
 *   mt_tw   il_mt_tw: the width of the tiles (ZTURN-T, the flat chain)
 *   mtsb    il_mtsb: the super-band chain of the four-step at T; "0" = form 0
 *   fs      il_route=fs: the rows of the child of the four-step, as the tokens fs_*,
 *           fs_row_* and fs_row_bwd_* joined by spaces. The buffer is sized for the longest
 *           row: about 1070 characters at N/2 = 500000.
 * @endverbatim
 */
typedef struct
{
    int  route;           //!< il_route: VFFT_K1_IL_*
    int  R1, R2;          //!< il_pair: the pair; for the four-step, N1 x N2
    int  c3[3];           //!< il_chain: the chain of three, R2.A.B
    int  fl[10], fl_n;    //!< il_flat: the radices of the flat chain
    char flf[24];         //!< il_forms: the form of each of its stages
    int  tw;              //!< il_tw: the tile of the flat chain or of ZTURN-T
    int  zt[7], zt_n;     //!< il_ztt: the chain of ZTURN-T; il_sb: the super-band chain
    int  kv, bkv;         //!< il_kv: the forward forms; il_bkv: the backward forms
    int  pm;              //!< il_prime: 1 Rader, 2 Bluestein; the prime engine only
    char pin[8];          //!< il_prime_in: the kind of the inner plan: 2p, 3p, ztt, fs or fd
    char psh[64];         //!< il_prime_sh: its shape
    int  ptw;             //!< il_prime_tw: its tile; 0 = none
    int  mt;              //!< il_mt: the threaded form of the child
    int  mt_tw;           //!< il_mt_tw: the width of the tiles
    int  mtsb[8], mtsb_n; //!< il_mtsb: the super-band chain at T
    char fs[4096];        //!< the rows of the child of a four-step
} vw2_zr2c_child_t;

//! Writes n integers joined by dots into b. Returns 0; not 0 when they do not fit.
static inline int vw2__zr2c_ints_str(char *b, size_t cap, const int *v, int n)
{
    size_t off = 0;
    int i;
    b[0] = 0;
    for (i = 0; i < n; i++)
    {
        int rr = snprintf(b + off, cap - off, "%s%d", i ? "." : "", v[i]);
        if (rr < 0 || (size_t)rr >= cap - off) return -1;
        off += (size_t)rr;
    }
    return 0;
}

/*! Records the zr2c row: the placement of the child, how the fold runs, and the child. A
 *  child that is not complete is not recorded: a prime child needs its method and its inner
 *  plan, and a four-step child needs the rows of its own child. */
static inline int vw2_real_il_bank_zr2c(vw2_store_t *s, int realN, int is_c2r, int is_inplace, int T,
                                        int route, int fold_mt, const vw2_zr2c_child_t *ch, double ns)
{
    vw2_rec_t r;
    char b[64];
    int rc;
    if (!ch || ch->route <= VFFT_K1_IL_NONE || ch->route > VW2_OOP_IL_ROUTE_MAX) return -1;
    memset(&r, 0, sizeof r);
    vw2_real_il_key(&r.key, realN, is_c2r, is_inplace, T);
#define VW2__ZS(n, v) do { if (vw2_rec_set(&r, 1, (n), (v)) != VW2_OK) { vw2_rec_free(&r); return -1; } } while (0)
    VW2__ZS("eng", "zr2c");
    VW2__ZS("route", route ? "child_nat_ip" : "child_oop_il");
    if (T > 1) VW2__ZS("fold", fold_mt ? "mt" : "st");
    VW2__ZS("il_route", vw2_oop_il_name[ch->route]);
    if (ch->R1 || ch->R2) { snprintf(b, sizeof b, "%d.%d", ch->R1, ch->R2); VW2__ZS("il_pair", b); }
    if (ch->route == VFFT_K1_IL_CHAIN3) { if (vw2__zr2c_ints_str(b, sizeof b, ch->c3, 3)) goto bad; VW2__ZS("il_chain", b); }
    if (ch->route == VFFT_K1_IL_FLAT && ch->fl_n >= 2)
    {
        if (vw2__zr2c_ints_str(b, sizeof b, ch->fl, ch->fl_n)) goto bad;
        VW2__ZS("il_flat", b);
        if (ch->flf[0]) VW2__ZS("il_forms", ch->flf);
    }
    if (ch->zt_n >= 2 && (ch->route == VFFT_K1_IL_ZTT || ch->route == VFFT_K1_IL_FS))
    {
        if (vw2__zr2c_ints_str(b, sizeof b, ch->zt, ch->zt_n)) goto bad;
        VW2__ZS(ch->route == VFFT_K1_IL_ZTT ? "il_ztt" : "il_sb", b);
    }
    if (ch->tw > 0) { snprintf(b, sizeof b, "%d", ch->tw); VW2__ZS("il_tw", b); }
    //! A prime child: without its method and its inner plan it is not recorded.
    if (ch->route == VFFT_K1_IL_PRIME)
    {
        if ((ch->pm != 1 && ch->pm != 2) || !ch->pin[0] || !ch->psh[0]) goto bad;
        VW2__ZS("il_prime", ch->pm == 1 ? "rader" : "bluestein");
        VW2__ZS("il_prime_in", ch->pin);
        VW2__ZS("il_prime_sh", ch->psh);
        snprintf(b, sizeof b, "%d", ch->ptw); VW2__ZS("il_prime_tw", b);
    }
    //! The threaded form of the child, on a row for several threads.
    if (ch->mt > 0)
    {
        snprintf(b, sizeof b, "%d", ch->mt); VW2__ZS("il_mt", b);
        if (ch->route == VFFT_K1_IL_ZTT || ch->route == VFFT_K1_IL_FLAT)
        {
            snprintf(b, sizeof b, "%d", ch->mt_tw); VW2__ZS("il_mt_tw", b);
        }
        if (ch->route == VFFT_K1_IL_FS)
        {
            if (ch->mtsb_n >= 2) { if (vw2__zr2c_ints_str(b, sizeof b, ch->mtsb, ch->mtsb_n)) goto bad; }
            else snprintf(b, sizeof b, "0");
            VW2__ZS("il_mtsb", b);
        }
    }
    /* The child of a four-step: without its rows it is not recorded. The four-step inner plan
     * of a prime child carries its rows in the same way. */
    if (ch->route == VFFT_K1_IL_FS || (ch->route == VFFT_K1_IL_PRIME && ch->fs[0]))
    {
        char fb[sizeof ch->fs], *sp = fb, *t;
        if (!ch->fs[0]) goto bad;
        memcpy(fb, ch->fs, sizeof fb);
        while ((t = vw2__tok(&sp)) != NULL)
        {
            char *eq = strchr(t, '=');
            if (!eq) goto bad;
            *eq = 0;
            VW2__ZS(t, eq + 1);
        }
    }
    snprintf(b, sizeof b, "%d", ch->kv);  VW2__ZS("il_kv", b);
    snprintf(b, sizeof b, "%d", ch->bkv); VW2__ZS("il_bkv", b);
#undef VW2__ZS
    if (vw2_rec_set(&r, 2, "ran", "1") != VW2_OK || vw2_rec_set(&r, 2, "src", "race") != VW2_OK) goto bad;
    if (ns > 0.0)
    {
        snprintf(b, sizeof b, "%.1f", ns);
        if (vw2_rec_set(&r, 2, "ns", b) != VW2_OK ||
            //! A C2R runs the fold and then the child backward: the metric is bwd1.
            vw2_rec_set(&r, 2, "metric", is_c2r ? "bwd1" : "fwd1") != VW2_OK ||
            vw2_rec_set(&r, 2, "units", "ns") != VW2_OK) goto bad;
    }
    vw2__oop_stamp_date(&r);
    rc = vw2_bank(s, &r);
    if (rc != VW2_OK) { vw2_rec_free(&r); return rc; }
    return VW2_OK;
bad:
    vw2_rec_free(&r);
    return -1;
}

/*! Reads the zr2c row. Returns 1 with *route, *fold_mt and the child filled; 0 when there is
 *  no usable row. A zr2c row without a child is not usable: it is from before the child was
 *  raced as a part of the real transform, so the engines race again. */
static inline int vw2_real_il_lookup_zr2c(const vw2_store_t *s, int realN, int is_c2r, int is_inplace,
                                          int T, int *route, int *fold_mt, vw2_zr2c_child_t *ch)
{
    vw2_key_t k;
    const vw2_rec_t *r;
    const char *eng, *rt, *fd, *il, *ff, *pm, *pin, *psh;
    int v[10], n;
    *route = 0; *fold_mt = 0;
    memset(ch, 0, sizeof *ch);
    vw2_real_il_key(&k, realN, is_c2r, is_inplace, T);
    r = vw2_lookup(s, &k);
    if (!r || vw2__is_seed(r)) return 0;
    eng = vw2_rec_get(r, "eng");
    if (!eng || strcmp(eng, "zr2c")) return 0;
    rt = vw2_rec_get(r, "route"); fd = vw2_rec_get(r, "fold"); il = vw2_rec_get(r, "il_route");
    if (!rt || !il) return 0;
    if (!strcmp(rt, "child_nat_ip")) *route = 1;
    else if (strcmp(rt, "child_oop_il")) return 0;
    *fold_mt = (fd && !strcmp(fd, "mt")) ? 1 : 0;
    ch->route = vw2__oop_name_idx(vw2_oop_il_name, VW2_OOP_IL_ROUTE_MAX + 1, il);
    if (ch->route <= VFFT_K1_IL_NONE) return 0;
    if (vw2__oop_split_ints(vw2_rec_get(r, "il_pair"), v, 2) == 2) { ch->R1 = v[0]; ch->R2 = v[1]; }
    if (vw2__oop_split_ints(vw2_rec_get(r, "il_chain"), v, 3) == 3) { ch->c3[0] = v[0]; ch->c3[1] = v[1]; ch->c3[2] = v[2]; }
    n = vw2__oop_split_ints(vw2_rec_get(r, "il_flat"), v, 10);
    if (n >= 2) { memcpy(ch->fl, v, sizeof(int) * (size_t)n); ch->fl_n = n; }
    ff = vw2_rec_get(r, "il_forms");
    if (ff) { strncpy(ch->flf, ff, sizeof ch->flf - 1); ch->flf[sizeof ch->flf - 1] = 0; }
    n = vw2__oop_split_ints(vw2_rec_get(r, ch->route == VFFT_K1_IL_FS ? "il_sb" : "il_ztt"), v, 7);
    if (n >= 2) { memcpy(ch->zt, v, sizeof(int) * (size_t)n); ch->zt_n = n; }
    ch->tw = vw2__oop_geti(r, "il_tw", 0);
    ch->kv = vw2__oop_geti(r, "il_kv", 0);
    ch->bkv = vw2__oop_geti(r, "il_bkv", 0);
    //! A prime child without its method and its inner plan is not usable.
    if (ch->route == VFFT_K1_IL_PRIME)
    {
        pm = vw2_rec_get(r, "il_prime"); pin = vw2_rec_get(r, "il_prime_in"); psh = vw2_rec_get(r, "il_prime_sh");
        if (!pm || !pin || !psh || strlen(pin) >= sizeof ch->pin || strlen(psh) >= sizeof ch->psh) return 0;
        if (!strcmp(pm, "rader")) ch->pm = 1;
        else if (!strcmp(pm, "bluestein")) ch->pm = 2;
        else return 0;
        strcpy(ch->pin, pin);
        strcpy(ch->psh, psh);
        ch->ptw = vw2__oop_geti(r, "il_prime_tw", 0);
    }
    ch->mt = vw2__oop_geti(r, "il_mt", 0); //! absent: the child for one thread
    ch->mt_tw = vw2__oop_geti(r, "il_mt_tw", 0);
    //! The split of the four-step at T, and its super-band chain there; "0" is form 0.
    if (ch->route == VFFT_K1_IL_FS && ch->mt > 0)
    {
        n = vw2__oop_split_ints(vw2_rec_get(r, "il_mtsb"), v, 8);
        if (n >= 2) { memcpy(ch->mtsb, v, sizeof(int) * (size_t)n); ch->mtsb_n = n; }
        if (ch->mt < 4 || ch->mt > 8 * 1024 * 1024) return 0;
    }
    /* A four-step child without the rows of its own child is not usable. The four-step inner
     * plan of a prime child may carry its rows in the same way; where they are absent, the
     * child of that inner plan races. */
    if (ch->route == VFFT_K1_IL_FS || ch->route == VFFT_K1_IL_PRIME)
    {
        size_t off = 0;
        int i;
        for (i = 0; i < r->ntok; i++)
        {
            int w;
            if (r->tok[i].sect != 1 || strncmp(r->tok[i].name, "fs_", 3)) continue;
            w = snprintf(ch->fs + off, sizeof ch->fs - off, "%s%s=%s", off ? " " : "", r->tok[i].name, r->tok[i].val);
            if (w < 0 || (size_t)w >= sizeof ch->fs - off) return 0;
            off += (size_t)w;
        }
        if (!off && ch->route == VFFT_K1_IL_FS) return 0;
    }
    //! The shape of the child: an engine without what it needs is not usable.
    if ((ch->route == VFFT_K1_IL_2P_PURE || ch->route == VFFT_K1_IL_FS) && !(ch->R1 > 0 && ch->R2 > 0)) return 0;
    if (ch->route == VFFT_K1_IL_CHAIN3 && !ch->c3[0]) return 0;
    if (ch->route == VFFT_K1_IL_FLAT && ch->fl_n < 2) return 0;
    if (ch->route == VFFT_K1_IL_ZTT && ch->zt_n < 2) return 0;
    return 1;
}

/*!
 * @brief Reads what the real four-step recorded at the key.
 *
 * The child of the real four-step, the 2D plan of N1 x N2 and its row plan of N2, is raced
 * into the private store of the plan (il/rank1/k1_fourstep.h) and travels on this row in the
 * tokens of its own rows: every payload token of the 2D row under fs_. A 2D row carries its
 * row plan itself under rp_; an older row carries the row plan under fs_row_, and its
 * backward companion under fs_row_bwd_. A replay builds the rows again from the tokens:
 * their keys follow from the split and the thread count. vw2__fs_put and vw2__fs_get
 * (il/wisdom/wisdom2_oop_il.h) write and read the tokens; the row of the complex four-step
 * carries the same child.
 *
 * It returns 1 with *n1, *n2 and the rows of the child filled: the payload only, which the
 * caller gives keys and frees; *cbwd is empty where the row plan has no backward companion.
 * It returns 0 when the engine of the row is not zfsr, a token is malformed, or the row has
 * no child: a zfsr row from before the child travelled on it is not usable, so the engines
 * race again.
 */
static inline int vw2_real_il_lookup_zfsr(const vw2_store_t *s, int realN, int is_c2r,
                                          int is_inplace, int T, int *n1, int *n2,
                                          vw2_rec_t *c2d, vw2_rec_t *crow, vw2_rec_t *cbwd)
{
    vw2_key_t k;
    const vw2_rec_t *r;
    const char *eng, *sp;
    int a = 0, b = 0;
    *n1 = *n2 = 0;
    memset(c2d, 0, sizeof *c2d);
    memset(crow, 0, sizeof *crow);
    memset(cbwd, 0, sizeof *cbwd);
    vw2_real_il_key(&k, realN, is_c2r, is_inplace, T);
    r = vw2_lookup(s, &k);
    if (!r || vw2__is_seed(r)) return 0;
    eng = vw2_rec_get(r, "eng");
    if (!eng || strcmp(eng, "zfsr")) return 0;
    sp = vw2_rec_get(r, "split");
    if (!sp || sscanf(sp, "%dx%d", &a, &b) != 2 || a <= 0 || b <= 0) return 0;
    if (vw2__fs_get(c2d, r, "fs_", "fs_row_") <= 0 || vw2__fs_get(crow, r, "fs_row_", "fs_row_bwd_") < 0 ||
        vw2__fs_get(cbwd, r, "fs_row_bwd_", NULL) < 0)
    {
        vw2_rec_free(c2d);
        vw2_rec_free(crow);
        vw2_rec_free(cbwd);
        return 0;
    }
    *n1 = a; *n2 = b;
    return 1;
}

/*! Records the real four-step at the key, in place of whatever engine held it: the split and
 *  the rows of the child; cbwd is NULL where the row plan has no backward companion. A
 *  four-step without its child cannot be replayed, and is not recorded. */
static inline int vw2_real_il_bank_zfsr(vw2_store_t *s, int realN, int is_c2r, int is_inplace, int T,
                                        int n1, int n2, const vw2_rec_t *c2d, const vw2_rec_t *crow,
                                        const vw2_rec_t *cbwd, double ns)
{
    vw2_rec_t r;
    char b[48];
    int rc;
    if (!c2d) return -1;
    memset(&r, 0, sizeof r);
    vw2_real_il_key(&r.key, realN, is_c2r, is_inplace, T);
    snprintf(b, sizeof b, "%dx%d", n1, n2);
    if (vw2_rec_set(&r, 1, "eng", "zfsr") != VW2_OK ||
        vw2_rec_set(&r, 1, "split", b) != VW2_OK ||
        vw2__fs_put(&r, "fs_", c2d) != 0 || (crow && vw2__fs_put(&r, "fs_row_", crow) != 0) ||
        (cbwd && vw2__fs_put(&r, "fs_row_bwd_", cbwd) != 0) ||
        vw2_rec_set(&r, 2, "ran", "1") != VW2_OK ||
        vw2_rec_set(&r, 2, "src", "race") != VW2_OK) { vw2_rec_free(&r); return -1; }
    if (ns > 0.0) {
        snprintf(b, sizeof b, "%.1f", ns);
        if (vw2_rec_set(&r, 2, "ns", b) != VW2_OK ||
            vw2_rec_set(&r, 2, "metric", is_c2r ? "bwd1" : "fwd1") != VW2_OK ||
            vw2_rec_set(&r, 2, "units", "ns") != VW2_OK) { vw2_rec_free(&r); return -1; }
    }
    vw2__oop_stamp_date(&r);
    rc = vw2_bank(s, &r);
    if (rc != VW2_OK) { vw2_rec_free(&r); return rc; }
    return VW2_OK;
}

/*! Reads what ZTURN-T for real data recorded at the key. Returns 1 with chain[0..*nf-1],
 *  *tile, *stk and *mt filled; 0 when the row has another engine or a malformed token. */
static inline int vw2_real_il_lookup_zttr(const vw2_store_t *s, int realN, int is_c2r,
                                          int is_inplace, int T, int chain[8], int *nf,
                                          size_t *tile, int *stk, int *mt)
{
    vw2_key_t k;
    const vw2_rec_t *r;
    const char *eng, *ch, *tl, *st;
    int n = 0;
    *nf = 0; *tile = 0; *stk = 3; *mt = 0;
    vw2_real_il_key(&k, realN, is_c2r, is_inplace, T);
    r = vw2_lookup(s, &k);
    if (!r || vw2__is_seed(r)) return 0;
    eng = vw2_rec_get(r, "eng");
    if (!eng || strcmp(eng, "zttr")) return 0;
    ch = vw2_rec_get(r, "chain"); tl = vw2_rec_get(r, "tile"); st = vw2_rec_get(r, "stk");
    if (!ch) return 0;
    while (*ch && n < 8) {
        char *end;
        long v = strtol(ch, &end, 10);
        if (end == ch || !(v == 4 || v == 8 || v == 3 || v == 5 || v == 7 || v == 9 || v == 15)) return 0;
        chain[n++] = (int)v;
        ch = end;
        if (*ch == '.') ch++;
        else if (*ch) return 0;
    }
    if (n < 2) return 0;
    *nf = n;
    if (tl) *tile = (size_t)strtoul(tl, NULL, 10);
    if (st) { int v = atoi(st); if (v >= 0 && v <= 3) *stk = v; }
    //! The threaded form, on a row for several threads: 1 = blocks, 2 = tiles; absent = serial.
    {
        const char *m = vw2_rec_get(r, "mt");
        if (m) { int v = atoi(m); if (v >= 1 && v <= 2) *mt = v; }
    }
    return 1;
}

//! Records ZTURN-T for real data at the key, in place of whatever engine held it.
static inline int vw2_real_il_bank_zttr(vw2_store_t *s, int realN, int is_c2r, int is_inplace, int T,
                                        const int *chain, int nf, size_t tile, int stk, int mt, double ns)
{
    vw2_rec_t r;
    char b[64];
    int rc, off = 0;
    memset(&r, 0, sizeof r);
    vw2_real_il_key(&r.key, realN, is_c2r, is_inplace, T);
    for (int i = 0; i < nf && off < (int)sizeof b - 4; i++)
        off += snprintf(b + off, sizeof b - (size_t)off, "%s%d", i ? "." : "", chain[i]);
    if (vw2_rec_set(&r, 1, "eng", "zttr") != VW2_OK ||
        vw2_rec_set(&r, 1, "chain", b) != VW2_OK) { vw2_rec_free(&r); return -1; }
    snprintf(b, sizeof b, "%zu", tile);
    if (vw2_rec_set(&r, 1, "tile", b) != VW2_OK) { vw2_rec_free(&r); return -1; }
    if (mt > 0)
    {
        snprintf(b, sizeof b, "%d", mt);
        if (vw2_rec_set(&r, 1, "mt", b) != VW2_OK) { vw2_rec_free(&r); return -1; }
    }
    snprintf(b, sizeof b, "%d", stk);
    if (vw2_rec_set(&r, 1, "stk", b) != VW2_OK ||
        vw2_rec_set(&r, 2, "ran", "1") != VW2_OK ||
        vw2_rec_set(&r, 2, "src", "race") != VW2_OK) { vw2_rec_free(&r); return -1; }
    if (ns > 0.0) {
        snprintf(b, sizeof b, "%.1f", ns);
        if (vw2_rec_set(&r, 2, "ns", b) != VW2_OK ||
            vw2_rec_set(&r, 2, "metric", is_c2r ? "bwd1" : "fwd1") != VW2_OK ||
            vw2_rec_set(&r, 2, "units", "ns") != VW2_OK) { vw2_rec_free(&r); return -1; }
    }
    vw2__oop_stamp_date(&r);
    rc = vw2_bank(s, &r);
    if (rc != VW2_OK) { vw2_rec_free(&r); return rc; }
    return VW2_OK;
}

#endif // VFFT_WISDOM2_REAL_IL_H
