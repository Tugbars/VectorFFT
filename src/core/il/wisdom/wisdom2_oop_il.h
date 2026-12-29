/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/*!
 * @file wisdom2_oop_il.h
 * @brief The 1D rows of the interleaved library: the row of one transform, and its reading
 *        and writing.
 *
 * vfft_oop_il_entry_t holds what a request for one interleaved transform is served from: the
 * engine (il_route), the pair, the radices of the chain of three, the radices, the forms and
 * the tile of the flat chain, the chain of ZTURN-T, the chain and the blocks of ZCP, and the
 * kernel forms (il_kv). The functions here read and write interleaved rows only:
 * @verbatim
 *   the row of one transform   eng=k1 role=comp lay=il; and the interleaved fields of a row
 *                              from before format 1.2, which has no layout
 *   its backward companion     the same key with dir=bwd: the kernel forms of the backward
 *                              direction
 *   its copy at T threads      the same row with nthreads=T
 *   the prime method           role=method: Rader or Bluestein, and the inner plan
 *   the real rows              eng=zr2c: the child plan of a 1D real transform
 * @endverbatim
 */
#ifndef VFFT_WISDOM2_OOP_IL_H
#define VFFT_WISDOM2_OOP_IL_H

#include <stdio.h>
#include "wisdom2_oop_rows.h"     // what the readers of these rows share
#include "wisdom2_oop_legacy.h"   // the entry of the older format, for vfft_oop_il_from_legacy
#include "common/abi/route_ids.h" // VFFT_K1_IL_*

/*! The row of one interleaved transform, read into fields. k1_il_route = -1 means that no
 *  row decided the engine; VFFT_K1_IL_NONE means that a race found no engine. In il_rd, a
 *  radix above the kernels stands for a nested Rader stage. */
typedef struct {
    int    N;
    size_t K;            //!< the count of the measured run (ran=)
    int    kind;         //!< VFFT_OOP_KIND_BAILEY2V: one transform
    int    k1_il_route;  //!< VFFT_K1_IL_*; -1 = not measured
    int    il_R1, il_R2; //!< the pair; for the four-step, N1 x N2
    int    il_c3[3];     //!< the chain of three: il_chain=R2.A.B; zeros = absent
    int    il_fl[10];    //!< the radices of the flat chain, or of FCP (il_flat=)
    int    il_fl_n;
    char   il_flf[24];   //!< the form letter of each stage (il_forms=)
    int    il_tw;        //!< the measured tile (flat chain, ZTURN-T, ZCP, FCP); 0 = none
    int    il_rd[8];     //!< the inner chain of its Rader stage (il_rd=)
    int    il_rd_n;
    int    il_rdw;       //!< the width of its window (il_rdw=); 0 = the default
    int    il_zt[7];     //!< the chain of ZTURN-T (il_ztt=)
    int    il_zt_n;
    int    il_zc[8];     //!< the chain of ZCP (il_zcp=): {N} a function of its own, {N1, N2} two passes
    int    il_zc_n;
    int    il_line;      //!< its line blocks (il_line=), in points; 0 = none. Of FCP: the row of its form in two parts
    int    il_turn;      //!< FCP in two parts: 1 = its rows are turned (il_turn=)
    int    il_group;     //!< the groups of tiles of ZCP and FCP (il_group=), in points; 0 = none
    int    il_mt;        //!< at T threads: the threaded form of ZCP or FCP (il_mt=); 0 = it runs on one thread
    int    place_ip;     //!< 1 = the row with place=ip
    int    nthreads;     //!< the thread count of the plan (1.3)
    int    ord_scr;      //!< 1 = the row with ord=scr
    int    il_kv;        //!< the measured kernel forms: VFFT_IL_KV_PACK, il/rank1/il2p.h
    int    il_kv_raced;  //!< 1 = the forms were measured; an explicit 0 counts
    int    role;
    double ns;           //!< the measured time, for information
} vfft_oop_il_entry_t;

//! Copies the interleaved fields of an entry of the older format.
static inline void vfft_oop_il_from_legacy(vfft_oop_il_entry_t *o,
                                           const vfft_oop_wisdom_entry_t *e)
{
    memset(o, 0, sizeof *o);
    o->N = e->N; o->K = e->K; o->kind = e->kind;
    o->k1_il_route = e->k1_il_route; o->il_R1 = e->il_R1; o->il_R2 = e->il_R2;
    memcpy(o->il_c3, e->il_c3, sizeof o->il_c3);
    memcpy(o->il_fl, e->il_fl, sizeof o->il_fl); o->il_fl_n = e->il_fl_n;
    memcpy(o->il_flf, e->il_flf, sizeof o->il_flf); o->il_tw = e->il_tw;
    memcpy(o->il_zt, e->il_zt, sizeof o->il_zt); o->il_zt_n = e->il_zt_n;
    o->place_ip = e->place_ip; o->nthreads = e->nthreads; o->ord_scr = e->ord_scr;
    o->il_kv = e->il_kv; o->il_kv_raced = e->il_kv_raced;
    o->role = e->role; o->ns = e->ns;
}

/*!
 * @brief The packing of zr_kv: the measured choice of the child plan of a real transform,
 *        two bits for each transform and placement.
 *
 * These three functions are the one definition of the packing: the create records with them,
 * the build reads with them (il/real/zr2c_build.h), and a tool that looks at a row uses them
 * as well, never shifts of its own.
 * @verbatim
 *   slot    0 = R2C out of place, 1 = R2C in place, 2 = C2R out of place, 3 = C2R in place
 *   field   0 = not measured; 1 = child engine 0, the out-of-place interleaved child;
 *           2 = child engine 1, the in-place child in natural order
 * @endverbatim
 * vfft_zr2c_kv_set takes the engine, 0 or 1. This function returns the slot.
 */
static inline int vfft_zr2c_kv_slot(int is_c2r, int is_inplace)
{ return ((is_c2r ? 1 : 0) << 1) | (is_inplace ? 1 : 0); }
//! Returns the field of a slot.
static inline int vfft_zr2c_kv_get(int kv, int slot)
{ return (kv >> (2 * slot)) & 3; }
//! Returns kv with the engine, 0 or 1, written in a slot.
static inline int vfft_zr2c_kv_set(int kv, int slot, int route)
{ return (kv & ~(3 << (2 * slot))) | (((route ? 2 : 1)) << (2 * slot)); }


/* The names of the interleaved engines, in the order of VFFT_K1_IL_* (common/abi/route_ids.h).
 * The largest engine number is the only number that this file may know, and the length of
 * the table is checked against it when the file is compiled: with a table shorter than the
 * enum, the row of a new engine would be written as il_route=?, which the store refuses
 * without a word.
 *
 * The table has no stated size on purpose: its length comes from the names, so the check
 * below compares the names with the enum. With a stated size of MAX + 1 the check would
 * compare the macro with itself, and pass with a NULL in the table: the very fault that it
 * is there to catch. */
#define VW2_OOP_IL_ROUTE_MAX VFFT_K1_IL_FCP
static const char *vw2_oop_il_name[] = { //!< its length comes from the names: see above
    //! 4 is the number of a retired engine.
    "none", "legacy3p", "legacy2p", "mono", "-", "2p", "chain3", "prime", "flat", "ztt", "fs", "zcp", "fcp"
};
//! Fails the build when the table of names and the enum differ in length.
typedef char vw2__il_name_table_is_complete[
    (sizeof vw2_oop_il_name / sizeof vw2_oop_il_name[0]) == VW2_OOP_IL_ROUTE_MAX + 1 ? 1 : -1];

/*!
 * @brief Reads the row of one interleaved transform.
 *
 * The row with lay=il is asked first, then the row from before format 1.2, which has no
 * layout. For each of the two there are three outcomes. A row whose engine reads decides. An
 * old row with no il_route token means that its race found no interleaved engine
 * (VFFT_K1_IL_NONE). A token that does not read passes to the next row. With nothing
 * anywhere, k1_il_route stays -1: not measured. K and ns are those of the row that decided;
 * K = 1 and ns = 0 when none did.
 *
 * @param s         the store
 * @param N         the length
 * @param want_scr  1 for the row of scrambled order
 * @param inplace   1 for the in-place row
 * @param T         the thread count
 * @param e         the entry to fill
 * @return 1 when a row decided the engine, and also when any row of one transform exists at
 *         the key (vw2_oop_k1_row_present): the callers test for a row, so a key that holds
 *         only a split row reads as present, with its interleaved part not measured
 */
static inline int vw2_oop_lookup_k1_il_cell(const vw2_store_t *s, int N, int want_scr,
                                            int inplace, int T, vfft_oop_il_entry_t *e)
{
    const int pl = inplace ? VW2_PL_IP : VW2_PL_OOP;
    const vw2_rec_t *ril = vw2__oop_k1_scan_pl(s, N, VW2_LAY_IL, want_scr, pl, T);
    const vw2_rec_t *rlg = vw2__oop_k1_scan_pl(s, N, VW2_LAY_ANY, want_scr, pl, T);
    int pair[2], np, got = 0, si;
    memset(e, 0, sizeof *e);
    e->place_ip = inplace;
    e->nthreads = T > 1 ? T : 0;
    e->ord_scr = want_scr;
    e->kind = VFFT_OOP_KIND_BAILEY2V;
    e->N = N;
    e->K = 1;
    e->k1_il_route = -1; //! not measured: not the same as VFFT_K1_IL_NONE
    /* The row with lay=il first, then the old row. -1 stays when neither decides, so that the
     * caller applies its own rule and does not take an absent row for "none". */
    for (si = 0; si < 2 && e->k1_il_route < 0; si++) {
        const vw2_rec_t *ri = (si == 0) ? ril : rlg;
        const char *il;
        int ilr;
        if (!ri) continue;
        il = vw2_rec_get(ri, "il_route");
        if (!il) {
            if (si == 1) { e->k1_il_route = VFFT_K1_IL_NONE; got = 1; }
            continue;          //! a row with lay=il always has the token
        }
        ilr = vw2__oop_name_idx(vw2_oop_il_name, VW2_OOP_IL_ROUTE_MAX + 1, il);
        if (ilr < 0) continue; //! it does not read: the next row
        e->k1_il_route = ilr;
        if (ilr > VFFT_K1_IL_NONE) {
            np = vw2__oop_split_ints(vw2_rec_get(ri, "il_pair"), pair, 2);
            if (np == 2) { e->il_R1 = pair[0]; e->il_R2 = pair[1]; }
            e->il_kv = vw2__oop_geti(ri, "il_kv", 0);
            e->il_kv_raced = vw2_rec_get(ri, "il_kv") != NULL; //! an explicit 0 counts
            //! The chain of three.
            {
                int c3[3];
                if (vw2__oop_split_ints(vw2_rec_get(ri, "il_chain"), c3, 3) == 3) {
                    e->il_c3[0] = c3[0]; e->il_c3[1] = c3[1]; e->il_c3[2] = c3[2];
                }
            }
            //! The flat chain: its radices, its forms, its tile. FCP: its radices, one alone at the shortest lengths.
            {
                int fl[10];
                const int nfl = vw2__oop_split_ints(vw2_rec_get(ri, "il_flat"), fl, 10);
                const char *ff = vw2_rec_get(ri, "il_forms");
                if (nfl >= (ilr == VFFT_K1_IL_FCP ? 1 : 2)) { memcpy(e->il_fl, fl, sizeof(int) * (size_t)nfl); e->il_fl_n = nfl; }
                if (ff) { strncpy(e->il_flf, ff, sizeof e->il_flf - 1); e->il_flf[sizeof e->il_flf - 1] = 0; }
                e->il_tw = vw2__oop_geti(ri, "il_tw", 0);
                //! The inner chain of its Rader stage, and the width of the window.
                {
                    int rd[8];
                    const int nrd = vw2__oop_split_ints(vw2_rec_get(ri, "il_rd"), rd, 8);
                    if (nrd >= 1) { memcpy(e->il_rd, rd, sizeof(int) * (size_t)nrd); e->il_rd_n = nrd; }
                    e->il_rdw = vw2__oop_geti(ri, "il_rdw", 0);
                }
            }
            //! ZTURN-T: its chain.
            {
                int zt[7];
                const int nzt = vw2__oop_split_ints(vw2_rec_get(ri, "il_ztt"), zt, 7);
                if (nzt >= 2) { memcpy(e->il_zt, zt, sizeof(int) * (size_t)nzt); e->il_zt_n = nzt;
                                e->il_tw = vw2__oop_geti(ri, "il_tw", 0); } //! the measured tile
            }
            //! ZCP: its chain, its blocks, and whether it runs threaded. FCP has the last three too.
            {
                int zc[8];
                const int nzc = vw2__oop_split_ints(vw2_rec_get(ri, "il_zcp"), zc, 8);
                if (nzc >= 1) { memcpy(e->il_zc, zc, sizeof(int) * (size_t)nzc); e->il_zc_n = nzc; }
                e->il_line = vw2__oop_geti(ri, "il_line", 0);
                e->il_turn = vw2__oop_geti(ri, "il_turn", 0);
                e->il_group = vw2__oop_geti(ri, "il_group", 0);
                e->il_mt = vw2__oop_geti(ri, "il_mt", 0);
            }
            //! K and ns are the numbers of this interleaved row (ran=, ns=).
            e->K = (size_t)vw2__oop_geti(ri, "ran", 1);
            { const char *ns = vw2_rec_get(ri, "ns"); e->ns = ns ? atof(ns) : 0.0; }
        }
        got = 1;
    }
    if (!got && vw2_oop_k1_row_present(s, N, want_scr, pl, T))
        got = 1; //! a row exists; its interleaved part is not measured
    return got;
}

/*! Writes the payload tokens of src on dst under a prefix. It is how the child of a
 *  four-step travels: the 2D plan of N1 x N2 and its row plan of N2 are raced into a private
 *  store (il/rank1/k1_fourstep.h), and their rows go on the row that records the four-step,
 *  the row of one complex transform or the real row, with every payload token of the 2D row
 *  under fs_. The 2D row carries its row plan itself, under rp_ (il/wisdom/wisdom2_child.h).
 *  An older row carries the row plan under fs_row_ and its backward companion under
 *  fs_row_bwd_; those are read where they are present. A replay builds the rows again from
 *  the tokens: their keys follow from the split, the placement and the thread count.
 *  Returns 0, or -1. */
static inline int vw2__fs_put(vw2_rec_t *dst, const char *pre, const vw2_rec_t *src)
{
    char nm[96];
    int i;
    for (i = 0; i < src->ntok; i++)
    {
        if (src->tok[i].sect != 1) continue;
        if (snprintf(nm, sizeof nm, "%s%s", pre, src->tok[i].name) >= (int)sizeof nm) return -1;
        if (vw2_rec_set(dst, 1, nm, src->tok[i].val) != VW2_OK) return -1;
    }
    return 0;
}
/*! Copies the payload tokens of src under the prefix pre, and not under skip, to dst, with
 *  the prefix taken off. Returns their count, or -1 on a failure. */
static inline int vw2__fs_get(vw2_rec_t *dst, const vw2_rec_t *src, const char *pre, const char *skip)
{
    const size_t lp = strlen(pre), ls = skip ? strlen(skip) : 0;
    int i, n = 0;
    for (i = 0; i < src->ntok; i++)
    {
        const char *nm = src->tok[i].name;
        if (src->tok[i].sect != 1 || strncmp(nm, pre, lp)) continue;
        if (skip && !strncmp(nm, skip, ls)) continue;
        if (vw2_rec_set(dst, 1, nm + lp, src->tok[i].val) != VW2_OK) return -1;
        n++;
    }
    return n;
}

/*! Makes the row of one transform at T > 1 threads (format 1.3). The engine of one transform
 *  does not depend on the thread count: the kernels are serial, and the threads are a
 *  setting on the engine. So the race of the engines records the row for one thread, and a
 *  plan at T gets a row of its own as a copy of it, with nthreads=T. The races of the
 *  threaded forms then record their results on that row (il_mt, il_mt_tw, il_mtsb). The row
 *  is complete alone, and the engines are never raced again for each T. An existing row for
 *  T is replaced, which a request to measure again needs. Returns 1 when the row exists
 *  now; 0 when there is no row for one thread to copy, or the store refused. */
static inline int vw2_oop_k1_row_at_T(vw2_store_t *s, int N, int want_scr, int inplace, int T)
{
    static const char *const THREADED[] = { "il_mt", "il_mt_tw", "il_mtsb", NULL };
    /* The child of a four-step (fs_*) is not copied either: that of the row for one thread is
     * the child at one thread. The threaded race of the split (il/rank1/k1_fourstep.h)
     * records the child at T beside il_mt. */
    const vw2_rec_t *r;
    vw2_rec_t nr;
    int i, k;
    if (T < 2) return 0;
    r = vw2__oop_k1_scan_pl(s, N, VW2_LAY_IL, want_scr, inplace ? VW2_PL_IP : VW2_PL_OOP, 1);
    if (!r) return 0;
    memset(&nr, 0, sizeof nr);
    nr.key = r->key;
    nr.key.nthreads = (uint8_t)T;
    for (i = 0; i < r->ntok; i++) {
        int skip = 0;
        for (k = 0; THREADED[k]; k++) if (!strcmp(r->tok[i].name, THREADED[k])) skip = 1;
        if (r->tok[i].sect == 1 && !strncmp(r->tok[i].name, "fs_", 3)) skip = 1;
        if (skip) continue;
        if (vw2_rec_set(&nr, r->tok[i].sect, r->tok[i].name, r->tok[i].val) != VW2_OK) { vw2_rec_free(&nr); return 0; }
    }
    if (vw2_bank(s, &nr) != VW2_OK) { vw2_rec_free(&nr); return 0; }
    return 1;
}

/*! Finds the backward companion of the row of one transform: the row with dir=bwd. The
 *  kernel forms of the backward direction have a row of their own, and are not more bits of
 *  il_kv, because the store has the direction in its key and has no field for kernel forms.
 *  The key is that of the forward row in every other field, so the two travel together, and
 *  a reader that knows nothing of the backward forms never asks for the row. */
static inline const vw2_rec_t *vw2__oop_find_k1_bwd_pl(const vw2_store_t *s, int N, int pl)
{
    int i, tier;
    const vw2_rec_t *r = NULL;
    /* The row with lay=il first, then the row from before 1.2: the same order as the forward
     * reader. The keys compare lay, so a result measured again is recorded as a new row with
     * lay=il; one scan that took the first match would let an older row, loaded earlier,
     * hide it for good. A backward row with lay=split is not read here. The chain of three
     * reads through this function as well. */
    for (tier = 0; tier < 2 && !r; tier++)
        for (i = 0; i < s->nrec; i++) {
            const vw2_rec_t *c = &s->rec[i];
            if (c->key.t != VW2_T_C2C || c->key.rank != 1 || c->key.n[0] != N) continue;
            if (c->key.dir != VW2_DIR_BWD) continue;
            if (c->key.pl != pl) continue; //! the backward row of this placement
            if (c->key.role != VW2_ROLE_COMP) continue;
            if (c->key.lay != (tier == 0 ? VW2_LAY_IL : VW2_LAY_ANY)) continue;
            if (strcmp(vw2__oop_eng(c), "k1")) continue;
            if (vw2__is_seed(c)) continue;
            r = c;
            break;
        }
    return r;
}
//! The same, out of place.
static inline const vw2_rec_t *vw2__oop_find_k1_bwd(const vw2_store_t *s, int N)
{
    return vw2__oop_find_k1_bwd_pl(s, N, VW2_PL_OOP);
}
/*! Returns the backward forms of the chain of three, from the same row, with the chain that
 *  they were measured at (il_chain=R2.A.B) in c3; -1 when the row is absent, has no forms,
 *  or is the row of a pair. The code holds three fields of four bits: for A, for B, and for
 *  the kernel without twiddles. */
static inline int vw2_oop_lookup_k1_bwd_chain_pl(const vw2_store_t *s, int N,
                                                 int *c3 /* [3] */, int pl)
{
    const vw2_rec_t *r = vw2__oop_find_k1_bwd_pl(s, N, pl);
    int ch[3];
    if (!r) return -1;
    if (!vw2_rec_get(r, "il_kv")) return -1;
    if (vw2__oop_split_ints(vw2_rec_get(r, "il_chain"), ch, 3) != 3) return -1;
    if (c3) { c3[0] = ch[0]; c3[1] = ch[1]; c3[2] = ch[2]; }
    return vw2__oop_geti(r, "il_kv", 0);
}
//! The same, out of place.
static inline int vw2_oop_lookup_k1_bwd_chain(const vw2_store_t *s, int N,
                                              int *c3 /* [3] */)
{
    return vw2_oop_lookup_k1_bwd_chain_pl(s, N, c3, VW2_PL_OOP);
}
/*! Returns the backward forms of a pair: the packed code, 0 or above, where 0 means that the
 *  default forms won, which is a result; -1 when no row can be used. *R1 and *R2 get the
 *  pair that the forms were measured on. The caller must compare that pair with the plan
 *  that it built: a code means something only for its pair, and the forward winner can
 *  change while this row stays. */
static inline int vw2_oop_lookup_k1_bwd_pl(const vw2_store_t *s, int N,
                                           int *R1, int *R2, int pl)
{
    int pair[2], np, kv;
    const vw2_rec_t *r = vw2__oop_find_k1_bwd_pl(s, N, pl);
    if (!r) return -1;
    if (!vw2_rec_get(r, "il_kv")) return -1; //! an older row with no forms
    kv = vw2__oop_geti(r, "il_kv", 0);
    np = vw2__oop_split_ints(vw2_rec_get(r, "il_pair"), pair, 2);
    if (np != 2) return -1;                  //! no use without the pair that it was measured at
    if (R1) *R1 = pair[0];
    if (R2) *R2 = pair[1];
    return kv;
}
//! The same, out of place.
static inline int vw2_oop_lookup_k1_bwd(const vw2_store_t *s, int N,
                                        int *R1, int *R2)
{
    return vw2_oop_lookup_k1_bwd_pl(s, N, R1, R2, VW2_PL_OOP);
}

/*! Builds the backward companion row (dir=bwd). The row is built for the store directly: the
 *  older table format has no line that could carry backward forms. Its payload is small on
 *  purpose: what the plan is (il_route, il_pair) and the forms (il_kv). The forward row with
 *  the same key states everything else. Returns VW2_OK, or -1 with the reason in *why. */
static inline int vw2_oop_rec_k1_bwd(vw2_rec_t *r, int N, int il_route,
                                     int R1, int R2, int kv, double ns,
                                     const char *src, const char **why)
{
    char pair[48], kvb[16], nsbuf[48];
    *why = NULL;
    memset(r, 0, sizeof *r);
    if (kv < 0)                       { *why = "no-bwd-verdict";        return -1; }
    /* kv = 0 is a result, "the default forms won", and is written as an explicit il_kv=0.
     * Only a negative kv means not measured. */
    /* The bound is VFFT_K1_IL_PRIME and not VW2_OOP_IL_ROUTE_MAX on purpose: only the pair,
     * the chain and the prime engine have backward forms. The flat chain, ZTURN-T and the
     * four-step never record such a row, and one made here would be read by nothing. */
    if (il_route < 0 || il_route > VFFT_K1_IL_PRIME) { *why = "il-route-out-of-range"; return -1; }
    if (R1 <= 0 || R2 <= 0)           { *why = "bwd-pair-missing";      return -1; }

    r->key.t = VW2_T_C2C; r->key.rank = 1; r->key.n[0] = N;
    r->key.q = 1; r->key.ord = VW2_ORD_NAT; r->key.pl = VW2_PL_OOP;
    r->key.role = VW2_ROLE_COMP;
    r->key.dir  = VW2_DIR_BWD; //! what tells this row from the forward one
    r->key.lay  = VW2_LAY_IL;  //! the forms are interleaved fields only
    snprintf(pair, sizeof pair, "%d.%d", R1, R2);
    snprintf(kvb,  sizeof kvb,  "%d", kv);
    snprintf(nsbuf, sizeof nsbuf, "%.1f", ns);
    if (vw2_rec_set(r, 1, "eng", "k1") != VW2_OK ||
        vw2_rec_set(r, 1, "il_route", vw2_oop_il_name[il_route]) != VW2_OK ||
        vw2_rec_set(r, 1, "il_pair", pair) != VW2_OK ||
        vw2_rec_set(r, 1, "il_kv", kvb) != VW2_OK ||
        vw2_rec_set(r, 2, "ran", "1") != VW2_OK ||
        (ns > 0.0 &&
         (vw2_rec_set(r, 2, "ns", nsbuf) != VW2_OK ||
          /* A metric of its own, bwd1. The merge refuses across metrics, which is right here:
           * a backward time must never be ranked against a forward one. */
          vw2_rec_set(r, 2, "metric", "bwd1") != VW2_OK ||
          vw2_rec_set(r, 2, "units", "ns") != VW2_OK)) ||
        vw2_rec_set(r, 2, "src", src) != VW2_OK) {
        vw2_rec_free(r);
        *why = "token-refused";
        return -1;
    }
    return VW2_OK;
}

/*! Builds the row of one interleaved transform from an entry. The row is built for the store
 *  directly, for new rows only. It carries the fields of the interleaved layout alone, so a
 *  new race of one layout cannot erase the row of the other, and a failure to plan one
 *  layout cannot stop the recording of the other: the two faults of the rows from before
 *  1.2, which held both layouts. Returns VW2_OK, or -1 with the reason in *why. */
static inline int vw2_oop_rec_k1_il(vw2_rec_t *r,
                                    const vfft_oop_il_entry_t *e,
                                    const char **why)
{
    char nsbuf[48], pair[48];
    int i;
    *why = NULL;
    memset(r, 0, sizeof *r);
    snprintf(nsbuf, sizeof nsbuf, "%.1f", e->ns);
    r->key.t = VW2_T_C2C; r->key.rank = 1; r->key.n[0] = e->N;
    r->key.q = 1;
    r->key.pl = e->place_ip ? VW2_PL_IP : VW2_PL_OOP;               //! a row for each placement
    r->key.ord = e->ord_scr ? VW2_ORD_SCR : VW2_ORD_NAT;            //! a row for each order
    r->key.role = VW2_ROLE_COMP;
    r->key.lay  = VW2_LAY_IL;
    r->key.nthreads = (uint8_t)(e->nthreads > 1 ? e->nthreads : 0); //! a row for each T (1.3)
//! Sets one token; a refused token frees the row, and the function returns -1.
#define VW2__OB_SET(sect, n, v) do { \
    if (vw2_rec_set(r, sect, n, v) != VW2_OK) { vw2_rec_free(r); *why = "token-refused"; return -1; } \
} while (0)
    VW2__OB_SET(1, "eng", "k1");
    if (e->k1_il_route <= VFFT_K1_IL_NONE || e->k1_il_route > VW2_OOP_IL_ROUTE_MAX) {
        vw2_rec_free(r); *why = "no-il-verdict"; return -1;
    }
    VW2__OB_SET(1, "il_route", vw2_oop_il_name[e->k1_il_route]);
    if (e->il_R1 || e->il_R2) {
        snprintf(pair, sizeof pair, "%d.%d", e->il_R1, e->il_R2);
        VW2__OB_SET(1, "il_pair", pair);
    }
    if (e->k1_il_route == VFFT_K1_IL_CHAIN3 && e->il_c3[0]) {
        char c3b[48]; //! the chain is the result
        snprintf(c3b, sizeof c3b, "%d.%d.%d", e->il_c3[0], e->il_c3[1], e->il_c3[2]);
        VW2__OB_SET(1, "il_chain", c3b);
    }
    if ((e->k1_il_route == VFFT_K1_IL_FLAT && e->il_fl_n >= 2) || (e->k1_il_route == VFFT_K1_IL_FCP && e->il_fl_n >= 1)) {
        char flb[64]; //! the radices and the forms are the result; of FCP, the radices and the blocks
        size_t off = 0;
        for (i = 0; i < e->il_fl_n; i++) {
            int rr = snprintf(flb + off, sizeof flb - off, "%s%d", i ? "." : "", e->il_fl[i]);
            if (rr < 0 || (size_t)rr >= sizeof flb - off) break;
            off += (size_t)rr;
        }
        VW2__OB_SET(1, "il_flat", flb);
        if (e->il_flf[0]) VW2__OB_SET(1, "il_forms", e->il_flf);
        if (e->il_tw > 0) { char twb[16]; snprintf(twb, sizeof twb, "%d", e->il_tw); VW2__OB_SET(1, "il_tw", twb); }
        if (e->il_line > 0) { char lb[16]; snprintf(lb, sizeof lb, "%d", e->il_line); VW2__OB_SET(1, "il_line", lb); }
        if (e->il_turn > 0) VW2__OB_SET(1, "il_turn", "1");
        if (e->il_group > 0) { char gb[16]; snprintf(gb, sizeof gb, "%d", e->il_group); VW2__OB_SET(1, "il_group", gb); }
        //! The measured inner chain of its Rader stage, and the width of the window.
        if (e->il_rd_n > 0) {
            char rdb[48], rwb[16];
            size_t off2 = 0;
            for (i = 0; i < e->il_rd_n; i++) {
                int rr = snprintf(rdb + off2, sizeof rdb - off2, "%s%d", i ? "." : "", e->il_rd[i]);
                if (rr < 0 || (size_t)rr >= sizeof rdb - off2) break;
                off2 += (size_t)rr;
            }
            VW2__OB_SET(1, "il_rd", rdb);
            if (e->il_rdw > 0) { snprintf(rwb, sizeof rwb, "%d", e->il_rdw); VW2__OB_SET(1, "il_rdw", rwb); }
        }
    }
    if (e->k1_il_route == VFFT_K1_IL_ZTT && e->il_zt_n >= 2) {
        char ztb[48]; //! ZTURN-T: the chain is the result
        size_t off = 0;
        for (i = 0; i < e->il_zt_n; i++) {
            int rr = snprintf(ztb + off, sizeof ztb - off, "%s%d", i ? "." : "", e->il_zt[i]);
            if (rr < 0 || (size_t)rr >= sizeof ztb - off) break;
            off += (size_t)rr;
        }
        VW2__OB_SET(1, "il_ztt", ztb);
        if (e->il_tw > 0) { char twb[16]; snprintf(twb, sizeof twb, "%d", e->il_tw); VW2__OB_SET(1, "il_tw", twb); }
    }
    if (e->k1_il_route == VFFT_K1_IL_ZCP && e->il_zc_n >= 1) {
        char zcb[64], nb[16]; //! ZCP: the chain and its blocks are the result
        size_t off = 0;
        for (i = 0; i < e->il_zc_n; i++) {
            int rr = snprintf(zcb + off, sizeof zcb - off, "%s%d", i ? "." : "", e->il_zc[i]);
            if (rr < 0 || (size_t)rr >= sizeof zcb - off) break;
            off += (size_t)rr;
        }
        VW2__OB_SET(1, "il_zcp", zcb);
        if (e->il_line > 0) { snprintf(nb, sizeof nb, "%d", e->il_line); VW2__OB_SET(1, "il_line", nb); }
        if (e->il_tw > 0) { snprintf(nb, sizeof nb, "%d", e->il_tw); VW2__OB_SET(1, "il_tw", nb); }
        if (e->il_group > 0) { snprintf(nb, sizeof nb, "%d", e->il_group); VW2__OB_SET(1, "il_group", nb); }
    }
    //! Measured forms are written even when the code is 0.
    if (e->il_kv || e->il_kv_raced) {
        char kvb[16];
        snprintf(kvb, sizeof kvb, "%d", e->il_kv);
        VW2__OB_SET(1, "il_kv", kvb);
    }
    {
        char ranb[24];
        snprintf(ranb, sizeof ranb, "%lld", (long long)e->K);
        VW2__OB_SET(2, "ran", ranb);
    }
    if (e->ns > 0.0) {
        VW2__OB_SET(2, "ns", nsbuf);
        VW2__OB_SET(2, "metric", "fwd1");
        VW2__OB_SET(2, "units", "ns");
    }
    VW2__OB_SET(2, "src", "race");
#undef VW2__OB_SET
    return VW2_OK;
}

//! Records the row of one interleaved transform, with today's date. Returns VW2_OK or an error.
static inline int vw2_oop_bank_k1_il(vw2_store_t *s,
                                     const vfft_oop_il_entry_t *e)
{
    vw2_rec_t r;
    const char *why = NULL;
    int rc;
    if (vw2_oop_rec_k1_il(&r, e, &why) != VW2_OK) {
        fprintf(stderr, "[wisdom2] oop k1 %s bank refused (%s)\n",
                "lay=il", why ? why : "?");
        return -1;
    }
    vw2__oop_stamp_date(&r);
    rc = vw2_bank(s, &r);
    if (rc != VW2_OK) { vw2_rec_free(&r); return rc; }
    return VW2_OK;
}

/*!
 * @brief Builds the key of the method row of a prime length.
 *
 * Rader or Bluestein for a prime N is raced once for a length, and not in every create. The
 * prime plan is a part both of the in-place prime engine and of the out-of-place prime
 * engine of one transform. Its row has role=method, apart from the row of one transform for
 * in place and scrambled order (ord=scr place=ip role=comp lay=il), which has every other
 * field of the key in common, and its eng= token sends it to the prime shard:
 * @verbatim
 *   t=c2c n=N q=1 ord=scr place=ip role=method lay=il | eng=rader|bluestein
 * @endverbatim
 */
static inline void vw2__prime_method_key(int N, vw2_key_t *k)
{
    memset(k, 0, sizeof *k);
    k->t = VW2_T_C2C; k->rank = 1; k->n[0] = N;
    k->q = 1; k->ord = VW2_ORD_SCR; k->pl = VW2_PL_IP;
    k->role = VW2_ROLE_METHOD; k->lay = VW2_LAY_IL;
}
//! Returns the method of a prime length: 0 = no row, 1 = Rader, 2 = Bluestein.
static inline int vw2_prime_method_lookup(const vw2_store_t *s, int N)
{
    vw2_key_t k;
    const vw2_rec_t *r;
    const char *eng;
    vw2__prime_method_key(N, &k);
    r = vw2_lookup(s, &k);
    if (!r) return 0;
    eng = vw2_rec_get(r, "eng");
    if (!eng) return 0;
    if (!strcmp(eng, "rader")) return 1;
    if (!strcmp(eng, "bluestein")) return 2;
    return 0;
}
/*! Records the row of a prime length: the method and the inner plan, which are raced together
 *  on the whole convolution. in= names the kind of the inner plan (2p, 3p or ztt), in_sh=
 *  its shape (R1.R2, R2.A.B, or the chain), and in_tw= the tile of ZTURN-T, 0 for none. */
static inline int vw2_prime_method_bank(vw2_store_t *s, int N, int method,
                                        const char *in_kind, const char *in_shape,
                                        int in_tw)
{
    vw2_rec_t r;
    int rc;
    char b[24];
    memset(&r, 0, sizeof r);
    vw2__prime_method_key(N, &r.key);
    if (vw2_rec_set(&r, 1, "eng", method == 1 ? "rader" : "bluestein") != VW2_OK ||
        vw2_rec_set(&r, 2, "ran", "1") != VW2_OK ||
        vw2_rec_set(&r, 2, "src", "race") != VW2_OK) {
        vw2_rec_free(&r);
        return -1;
    }
    if (in_kind && in_shape) {
        snprintf(b, sizeof b, "%d", in_tw);
        if (vw2_rec_set(&r, 1, "in", in_kind) != VW2_OK ||
            vw2_rec_set(&r, 1, "in_sh", in_shape) != VW2_OK ||
            vw2_rec_set(&r, 1, "in_tw", b) != VW2_OK) {
            vw2_rec_free(&r);
            return -1;
        }
    }
    vw2__oop_stamp_date(&r);
    rc = vw2_bank(s, &r);
    if (rc != VW2_OK) vw2_rec_free(&r);
    return rc;
}
/*! Reads the inner plan from the row of a prime length. Returns 1 with the tokens filled; 0
 *  when the row has none of them, or there is no row. */
static inline int vw2_prime_inner_lookup(const vw2_store_t *s, int N,
                                         char *kind, size_t ksz,
                                         char *shape, size_t ssz, int *tw)
{
    vw2_key_t k;
    const vw2_rec_t *r;
    const char *v;
    vw2__prime_method_key(N, &k);
    r = vw2_lookup(s, &k);
    if (!r) return 0;
    v = vw2_rec_get(r, "in");
    if (!v) return 0;
    snprintf(kind, ksz, "%s", v);
    v = vw2_rec_get(r, "in_sh");
    if (!v) return 0;
    snprintf(shape, ssz, "%s", v);
    v = vw2_rec_get(r, "in_tw");
    *tw = v ? atoi(v) : 0;
    return 1;
}

/*! Builds the rows of a packed zr_kv: one row for each measured slot, at most four. out has
 *  room for 4. Returns the count, or -1 with the reason in *why; a value with no measured
 *  slot gives -1 as well. */
static inline int vw2_oop_recs_from_kind5(int N, int zr_kv,
                                          const char *src, const char *from,
                                          vw2_rec_t out[4], const char **why)
{
    int slot, n = 0;
    *why = NULL;
    for (slot = 0; slot < 4; slot++) {
        int v = vfft_zr2c_kv_get(zr_kv, slot);
        vw2_rec_t *s;
        if (!v) continue;
        s = &out[n];
        memset(s, 0, sizeof *s);
        s->key.t = (slot >> 1) ? VW2_T_C2R : VW2_T_R2C;
        s->key.rank = 1; s->key.n[0] = N;
        s->key.q = 1; s->key.ord = VW2_ORD_NAT;
        s->key.pl = (slot & 1) ? VW2_PL_IP : VW2_PL_OOP;
        if (vw2_rec_set(s, 1, "eng", "zr2c") != VW2_OK ||
            vw2_rec_set(s, 1, "route", v == 1 ? "child_oop_il" : "child_nat_ip") != VW2_OK ||
            vw2_rec_set(s, 2, "ran", "1") != VW2_OK ||
            vw2_rec_set(s, 2, "src", src) != VW2_OK ||
            (from && vw2_rec_set(s, 2, "from", from) != VW2_OK)) {
            int t;
            for (t = 0; t <= n; t++) vw2_rec_free(&out[t]);
            *why = "token-refused";
            return -1;
        }
        n++;
    }
    if (!n) { *why = "zr-kv-all-unmeasured"; return -1; }
    return n;
}

/*! Returns 1 when another engine already holds the key of a real request: a row there whose
 *  eng= is not zr2c. The rows of one real transform (q = 1) belong to the interleaved zr2c
 *  rows alone, so the writers of the library never meet at this key. The test guards
 *  against a row written by hand or by an older version; such a row is refused aloud. */
static inline int vw2_oop_zr2c_cell_taken(const vw2_store_t *s, int realN,
                                          int is_c2r, int is_inplace)
{
    vw2_key_t req;
    int i;
    memset(&req, 0, sizeof req);
    req.t = is_c2r ? VW2_T_C2R : VW2_T_R2C;
    req.rank = 1; req.n[0] = realN;
    req.q = 1; req.ord = VW2_ORD_NAT;
    req.pl = is_inplace ? VW2_PL_IP : VW2_PL_OOP;
    for (i = 0; i < s->nrec; i++) {
        const vw2_rec_t *c = &s->rec[i];
        if (!vw2_key_serves(&c->key, &req)) continue;
        if (strcmp(vw2__oop_eng(c), "zr2c")) return 1;
    }
    return 0;
}

/*! Records the choice of one slot, a transform and a placement, as a row of its own. The rows
 *  of the other slots are not touched: no packed value is read and written back. ns is the
 *  median of the race of that slot; <= 0 writes no measure. Returns VW2_OK, VW2_EOWNED when
 *  another engine holds the key, or another error. */
static inline int vw2_oop_bank_zr2c_slot(vw2_store_t *s, int realN,
                                         int is_c2r, int is_inplace, int route,
                                         double ns)
{
    vw2_rec_t r;
    char b[48];
    int rc;
    if (vw2_oop_zr2c_cell_taken(s, realN, is_c2r, is_inplace)) {
        fprintf(stderr, "[wisdom2] zr2c bank refused: t=%s n=%d place=%s is owned "
                        "by another engine\n",
                is_c2r ? "c2r" : "r2c", realN, is_inplace ? "ip" : "oop");
        //! Not 0: VW2_OK is 0, and a 0 here would read as "recorded" to every caller.
        return VW2_EOWNED;
    }
    memset(&r, 0, sizeof r);
    r.key.t = is_c2r ? VW2_T_C2R : VW2_T_R2C;
    r.key.rank = 1; r.key.n[0] = realN;
    r.key.q = 1; r.key.ord = VW2_ORD_NAT;
    r.key.pl = is_inplace ? VW2_PL_IP : VW2_PL_OOP;
    if (vw2_rec_set(&r, 1, "eng", "zr2c") != VW2_OK ||
        vw2_rec_set(&r, 1, "route", route ? "child_nat_ip" : "child_oop_il") != VW2_OK ||
        vw2_rec_set(&r, 2, "ran", "1") != VW2_OK ||
        vw2_rec_set(&r, 2, "src", "race") != VW2_OK) { vw2_rec_free(&r); return -1; }
    if (ns > 0.0) {
        snprintf(b, sizeof b, "%.1f", ns);
        if (vw2_rec_set(&r, 2, "ns", b) != VW2_OK ||
            /* The C2R race times a backward transform, so a C2R slot must not claim fwd1: that
             * would say that its time compares with forward times. Against a present row
             * with bwd1 the merge would refuse it with VW2_EMETRIC, the caller would not see
             * that, and the key would race again in every create. */
            vw2_rec_set(&r, 2, "metric", is_c2r ? "bwd1" : "fwd1") != VW2_OK ||
            vw2_rec_set(&r, 2, "units", "ns") != VW2_OK) { vw2_rec_free(&r); return -1; }
    }
    vw2__oop_stamp_date(&r);
    rc = vw2_bank(s, &r);
    if (rc != VW2_OK) { vw2_rec_free(&r); return rc; }
    return VW2_OK;
}

/*! Reads the rows of the four slots of a real length, and packs them into *zr_kv with
 *  vfft_zr2c_kv_set. Returns 1 when any slot is measured. */
static inline int vw2_oop_lookup_zr2c(const vw2_store_t *s, int realN, int *zr_kv)
{
    int slot, any = 0, kv = 0;
    for (slot = 0; slot < 4; slot++) {
        vw2_key_t k;
        const vw2_rec_t *r;
        memset(&k, 0, sizeof k);
        k.t = (slot >> 1) ? VW2_T_C2R : VW2_T_R2C;
        k.rank = 1; k.n[0] = realN;
        k.q = 1; k.ord = VW2_ORD_NAT;
        k.pl = (slot & 1) ? VW2_PL_IP : VW2_PL_OOP;
        r = vw2_lookup(s, &k);
        if (!r) continue;
        if (strcmp(vw2__oop_eng(r), "zr2c")) {
            /* Another engine holds this key. The slot stays not measured, and the race of the
             * child engines runs; but it is said aloud, because a skip without a word here
             * and an overwrite without a word on the writing side is how two engines come to
             * fight over one key. */
            fprintf(stderr, "[wisdom2] zr2c: cell t=%s n=%d place=%s owned by eng=%s "
                            "-- ignoring for the zr2c route pick\n",
                    (slot >> 1) ? "c2r" : "r2c", realN,
                    (slot & 1) ? "ip" : "oop", vw2__oop_eng(r));
            continue;
        }
        /* A seed row is skipped, as in the lookup of one transform. It matters more here: the
         * build returns on any recorded choice, so a seed row would keep the race from ever
         * running at this key. Nothing measured a seed row, so it must not take the place of
         * a measurement at this key. */
        if (vw2__is_seed(r)) continue;
        {
            const char *route = vw2_rec_get(r, "route");
            if (!route) continue;
            if (!strcmp(route, "child_oop_il"))      kv = vfft_zr2c_kv_set(kv, slot, 0);
            else if (!strcmp(route, "child_nat_ip")) kv = vfft_zr2c_kv_set(kv, slot, 1);
            else continue;
            any = 1;
        }
    }
    if (any) *zr_kv = kv;
    return any;
}

#endif // VFFT_WISDOM2_OOP_IL_H
