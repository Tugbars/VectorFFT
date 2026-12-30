/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/*!
 * @file k1_commit.h
 * @brief How one 1D complex transform gets its plan: replayed from the wisdom store, or measured
 *        and recorded.
 *
 * Why every choice follows one order. Each choice in this file (the engine, its factorization,
 * its kernel forms, its use of the threads) is settled in the same order:
 *
 *   1. An environment variable that names the choice wins, and its result is never stored. It
 *      is for experiments: if experiments wrote to the store, one session would spoil every
 *      later run.
 *   2. A stored row is honoured. Having measured once is the point of the store.
 *   3. With no row, the candidates are built as complete plans and timed, and the winner is
 *      recorded.
 *   4. A default by rule serves only where nothing above applies.
 *
 * Why a replay measures nothing. A create that finds its row builds the plan from it and reads
 * no clock. Only a create without a row, or one asked to measure again, times anything. That
 * keeps a create fast once the store is filled, and it lets a test compare the plans of two
 * builds: a create that measured during the comparison would carry the clock in its result.
 *
 * In reading order:
 * @verbatim
 *   _k1_il2p_apply_kv, _k1_il3p_apply_kv     put a row's kernel forms on a pair or a chain
 *   _ilprime_create_banked                   the prime engine: its method and its inner
 *                                            transform, replayed or raced
 *   _k1_il_plan_race                         the race of the engines for one length
 *   _k1_row_superseded                       a stored row whose engine is no longer measured
 *   _k1_request_row                          the row of a request, measured where none serves
 *   _k1_il_candidate                         the engine of an in-place plan, from its row
 *   _ilfd_, _ztt_, _ilpr_mt_replay_or_race   how one engine uses its threads
 *   _k1fs_replay, _k1fs_mt_split_race        the four-step: its split, on one thread and on T
 *   _k1_il_t_race                            the whole choice again, at T threads
 * @endverbatim
 * Where it sits: vfft.c includes this file after the engines, after vfft_internal.h, and after
 * _vw2_persist, which the functions here call to save what they record.
 */
#ifndef VFFT_IL_K1_COMMIT_H
#define VFFT_IL_K1_COMMIT_H
#include "vfft_prec.h" // vfft_real: double, or float in the float library

#include <stdlib.h>
#include <string.h>

#include "vfft_internal.h"                    // the plan and the wisdom bundle
#include "il2p.h"                             // the pair and the three-stage chain
#include "il_prime.h"                         // the prime engine
#include "il/wisdom/wisdom2_oop_il.h"         // the wisdom rows of a 1D interleaved transform
#include "common/wisdom/wisdom2_oop_legacy.h" // the older table format
#include "common/support/race.h"              // the race
#include "il_prime_f32.h"                     // the prime engine of the float library

/*!
 * @brief Puts the kernel forms of a wisdom row on a three-stage chain.
 *
 * A chain is built with default kernels. Which form of each kernel is fastest was measured and
 * stands in the row, so the row's forms replace the defaults. The backward direction has a row
 * of its own, because the two directions do not agree on the fastest forms. The environment
 * variables VFFT_IL_KV and VFFT_IL_BKV are applied last and win.
 *
 * @param p   the chain; NULL does nothing
 * @param ke  the row, or NULL
 * @param st  the store, for the row of the backward direction; or NULL
 * @param N   the length
 * @param ip  1 for an in-place plan
 * @return 1 when a stored form names a kernel that this build does not have: the row is then
 *         stale, and the create measures the configuration again. Else 0. A form from the
 *         environment never counts.
 */
static int _k1_il3p_apply_kv(vfft_il3p_plan_t *p,
                             const vfft_oop_il_entry_t *ke,
                             const vw2_store_t *st, int N, int ip)
{
    int bad = 0;
    if (!p)
        return 0;
    if (ke && vfft_il3p_apply_kv_forms(p, ke->il_kv) != 0)
        bad = 1;
    //! The backward direction: its own row, used only when it was measured for this same chain.
    if (st)
    {
        int c3[3] = { 0, 0, 0 };
        int bkv = vw2_oop_lookup_k1_bwd_chain_pl(st, N, c3, ip ? VW2_PL_IP : VW2_PL_OOP);
        if (bkv >= 0 && c3[0] == p->R2 && c3[1] == p->A && c3[2] == p->B &&
            vfft_il3p_apply_kv_forms_bwd(p, bkv) != 0)
            bad = 1;
    }
    {
        const char *e = vfft_dev_switch("VFFT_IL_KV");
        if (e && e[0])
            vfft_il3p_apply_kv_forms(p, (int)strtol(e, NULL, 0));
    }
    {
        const char *e = vfft_dev_switch("VFFT_IL_BKV");
        if (e && e[0])
            vfft_il3p_apply_kv_forms_bwd(p, (int)strtol(e, NULL, 0));
    }
    return bad;
}

/*!
 * @brief Puts the kernel forms of a wisdom row on a pair.
 *
 * As for the chain: the measured forms replace the defaults that the pair was built with. A
 * stored form can also name the plain kernel where the default is a blocked one, so that a
 * machine on which the plain kernel is faster can say so in its row.
 *
 * @param p   the pair; NULL does nothing
 * @param ke  the row, or NULL
 * @param st  the store, for the row of the backward direction; or NULL
 * @param N   the length
 * @param ip  1 for an in-place plan
 * @return 1 when a stored form names a kernel that this build does not have; else 0
 */
static int _k1_il2p_apply_kv(vfft_il2p_plan_t *p,
                             const vfft_oop_il_entry_t *ke,
                             const vw2_store_t *st, int N, int ip)
{
    int bad = 0;
    if (!p)
        return 0;
    if (ke && vfft_il2p_apply_kv_forms(p, ke->il_kv) != 0) //! the same form codes as the planner uses (il/rank1/il2p.h)
        bad = 1;
    /* The backward direction has a row of its own (dir=bwd): the store keys the direction, and
     * the two directions measure different forms as fastest. It does not depend on a forward
     * row. With no row, the default forms of the backward direction stand. */
    if (st)
    {
        /* The stored forms belong to one pair of radices. The forward choice can change
         * without the backward row being measured again, and forms for 32 x 32 on a pair of
         * 64 x 16 would install kernels that do not fit. A row for another pair is ignored. */
        int bR1 = 0, bR2 = 0;
        int bkv = vw2_oop_lookup_k1_bwd_pl(st, N, &bR1, &bR2, ip ? VW2_PL_IP : VW2_PL_OOP); //! -1: no row
        if (bkv >= 0 && bR1 == p->R1 && bR2 == p->R2 &&
            vfft_il2p_apply_kv_forms_bwd(p, bkv) != 0)
            bad = 1;
    }
    /* The environment last: it wins over the row. VFFT_IL_KV packs two form codes
     * (VFFT_IL_KV_PACK, il/rank1/il2p.h). */
    {
        const char *e = vfft_dev_switch("VFFT_IL_KV");
        if (e && e[0])
            vfft_il2p_apply_kv_forms(p, (int)strtol(e, NULL, 0));
    }
    {
        const char *e = vfft_dev_switch("VFFT_IL_BKV");
        if (e && e[0])
            vfft_il2p_apply_kv_forms_bwd(p, (int)strtol(e, NULL, 0));
    }
    return bad;
}

//! One candidate of the race between a pair and the same pair with its radices swapped.
typedef struct { vfft_il2p_plan_t *p; vfft_real *rz, *r0; size_t nb; } _k1ord_arm_t;
static void _k1ord_arm_run(void *v)
{
    _k1ord_arm_t *c = (_k1ord_arm_t *)v;
    vfft_il2p_execute_fwd(c->p, c->rz, c->rz);
}
static void _k1ord_reseed(void *v)
{
    _k1ord_arm_t *c = (_k1ord_arm_t *)v;
    memcpy(c->rz, c->r0, c->nb);
}
static int _k1fs_row_sb(struct vfft_wisdom_s *W, int N, int ip, int il_kv, int *chain, int *form); //!< defined below
static int _k1_il_candidate(struct vfft_wisdom_s *W, const vfft_cfg_t *cfg,
                             int N, vfft_il2p_plan_t **il2p_out,
                             vfft_il3p_plan_t **il3p_out,
                             vfft_ilfd_plan_t **ilfd_out,
                             vfft_ztt_plan_t **ztt_out,
                             vfft_zcp_plan_t **zcp_out,
                             vfft_fcp_plan_t **fcp_out,
                             vfft_k1fs_plan_t **fs_out,
                             vfft_ilprime_plan_t **ilp_out); //!< defined below

/*!
 * @brief The inner transform of the prime engine: which engine, and its factorization.
 *
 * The prime engine turns a transform of a length N that no chain serves into a convolution,
 * and computes that with a transform of another length M: N - 1 by Rader's method, any even M
 * of 2N - 1 or more by Bluestein's. The inner transform is chosen by measuring the whole
 * convolution with each candidate. It is not taken from the row that M has as a transform of
 * its own: a transform inside a convolution does not behave as it does alone, and measuring
 * M's own configuration from inside N's create would nest one race in another. So every
 * candidate is built directly from one of these descriptions, without the planner.
 */
typedef struct {
    //! 1 pair, 2 three-stage chain, 3 ZTURN-T, 4 four-step, 5 flat chain with a Rader stage.
    int kind;
    int R1, R2;                   //!< kinds 1 and 4: the two factors
    int fl[VFFT_ILFD_MAX_K], fln; //!< kind 5: the flat chain
    int cR2, cA, cB;              //!< kind 2
    int zt[VFFT_ZTT_MAX_NF], ztn; //!< kind 3: the chain
    int tw;                       //!< kind 3: the tile width; 0 for none
    int failed;                   //!< set when this description could not be built: the plan is discarded, not replaced
    /*! Kind 4. The 2D child plan of a four-step is itself measured. In a race, the children of
     *  all candidates are planned in one private store (S). The winner's child is written on
     *  the configuration's row, and a replay plans it in a private store filled from that row
     *  (row). */
    const vw2_rec_t *row;         //!< kind 4: the stored row that carries the child, or NULL
    struct vfft_wisdom_s *S;      //!< kind 4: the private store of the race, or NULL
    struct vfft_wisdom_s *seed;   //!< kind 4: a filled private store that the plan takes over; used once
    int grew;                     //!< kind 4: 1 when the child was not rebuilt from row or seed and had to be measured
    int T;                        //!< kind 4: the thread count that the four-step is built for; 0 or 1 means one
} _ilprime_inner_desc_t;

//! Writes a description as the two texts that a wisdom row stores: the kind and the factorization.
static void _ilprime_desc_str(const _ilprime_inner_desc_t *d, char *kind, size_t ksz, char *shape, size_t ssz)
{
    if (d->kind == 1) { snprintf(kind, ksz, "2p"); snprintf(shape, ssz, "%d.%d", d->R1, d->R2); }
    else if (d->kind == 2) { snprintf(kind, ksz, "3p"); snprintf(shape, ssz, "%d.%d.%d", d->cR2, d->cA, d->cB); }
    else if (d->kind == 4) { snprintf(kind, ksz, "fs"); snprintf(shape, ssz, "%d.%d", d->R1, d->R2); }
    else if (d->kind == 5)
    {
        int q, off = 0;
        snprintf(kind, ksz, "fd");
        shape[0] = 0;
        for (q = 0; q < d->fln && off < (int)ssz - 4; q++)
            off += snprintf(shape + off, ssz - (size_t)off, "%s%d", q ? "." : "", d->fl[q]);
    }
    else
    {
        int q, off = 0;
        snprintf(kind, ksz, "ztt");
        shape[0] = 0;
        for (q = 0; q < d->ztn && off < (int)ssz - 4; q++)
            off += snprintf(shape + off, ssz - (size_t)off, "%s%d", q ? "." : "", d->zt[q]);
    }
}
//! Reads a description back from those two texts. Returns 0 when they do not parse.
static int _ilprime_desc_parse(_ilprime_inner_desc_t *d, const char *kind, const char *shape, int tw)
{
    memset(d, 0, sizeof *d);
    if (!strcmp(kind, "2p"))
        return sscanf(shape, "%d.%d", &d->R1, &d->R2) == 2 && (d->kind = 1);
    if (!strcmp(kind, "3p"))
        return sscanf(shape, "%d.%d.%d", &d->cR2, &d->cA, &d->cB) == 3 && (d->kind = 2);
    if (!strcmp(kind, "fs"))
        return sscanf(shape, "%d.%d", &d->R1, &d->R2) == 2 && d->R1 >= 4 && d->R2 >= 4 && (d->kind = 4);
    if (!strcmp(kind, "fd"))
    {
        const char *p = shape;
        while (*p && d->fln < VFFT_ILFD_MAX_K)
        {
            char *end;
            long r = strtol(p, &end, 10);
            if (end == p || r < 2) return 0;
            d->fl[d->fln++] = (int)r;
            p = (*end == '.') ? end + 1 : end;
            if (*end != '.' && *end != '\0') return 0;
        }
        return d->fln >= 2 && (d->kind = 5);
    }
    if (!strcmp(kind, "ztt"))
    {
        const char *p = shape;
        while (*p && d->ztn < VFFT_ZTT_MAX_NF)
        {
            char *end;
            long r = strtol(p, &end, 10);
            if (end == p || r < 2) return 0;
            d->zt[d->ztn++] = (int)r;
            p = (*end == '.') ? end + 1 : end;
            if (*end != '.' && *end != '\0') return 0;
        }
        d->tw = tw;
        return d->ztn >= 2 && (d->kind = 3);
    }
    return 0;
}

/*!
 * @brief Builds a four-step as the inner transform of the prime engine.
 *
 * The four-step runs in scrambled order and out of place. A convolution transforms forward
 * and back, so any order that the backward transform accepts will do, and scrambled order
 * saves the pass that would put the output in natural order. Its 2D child plan is planned in
 * the store that the description names: the store of the race, a store filled by the caller,
 * or one filled from the stored row.
 *
 * @param M  the length
 * @param d  the description; d->grew is set when the child had to be measured
 * @return the plan, or NULL
 */
static vfft_k1fs_plan_t *_ilprime_fs_inner_build(int M, _ilprime_inner_desc_t *d)
{
    vfft_cfg_t cc;
    int grew = 0;
    const int T = d->T > 1 ? d->T : 1;
    vfft_k1fs_plan_t *p;
    if ((long)d->R1 * (long)d->R2 != (long)M)
        return NULL;
    memset(&cc, 0, sizeof cc);
    cc.transform = VFFT_C2C; cc.placement = VFFT_OUTOFPLACE; cc.rigor = VFFT_MEASURE;
    cc.dims = 1; cc.n[0] = M; cc.howmany = 1; cc.order = VFI_ORDER_SCRAMBLED;
    cc.layout = VFI_LAYOUT_IL; cc.nthreads = T;
    if (d->S)
    {
        cc.wisdom = (vfft_wisdom *)d->S;
        return vfft_k1fs_create(M, d->R1, d->R2, 1, d->S, &cc, 0, T, 0, NULL, 0);
    }
    //! A store filled by the caller: the plan owns it from here on.
    if (d->seed)
    {
        cc.wisdom = (vfft_wisdom *)d->seed;
        p = vfft_k1fs_create(M, d->R1, d->R2, 1, d->seed, &cc, 0, T, 0, NULL, 0);
        if (p)
        {
            p->own = d->seed;
            d->grew = vfft_child_store_raced(d->seed);
            d->seed = NULL;
        }
        return p;
    }
    p = _k1fs_build_own(M, d->R1, d->R2, 1, &cc, 0, T, 0, NULL, 0, d->row, &grew);
    d->grew = (p != NULL) && (grew || !d->row);
    return p;
}
/*! Builds the one inner transform that a description names. Returns 0, and marks the
 *  description, when it cannot be built. */
static int _ilprime_inner_from_desc(int M, _ilprime_inner_t *in, void *v)
{
    _ilprime_inner_desc_t *d = (_ilprime_inner_desc_t *)v;
    d->failed = 0;
    if (d->kind == 4)
    {
        in->fs = _ilprime_fs_inner_build(M, d);
        in->fs_t = d->T > 1 ? d->T : 1;
        if (in->fs) return 1;
    }
    else if (d->kind == 5)
    {
        /* The flat chain at M, in natural order. Its Rader stage chooses its own inner transform
         * (il/rank1/il_rader_stage.h). */
        vfft_ilfd_plan_t *fp = vfft_ilfd_create_chain(M, d->fl, d->fln);
        if (fp && !fp->bwd_ok) { vfft_ilfd_destroy(fp); fp = NULL; }
        if (fp) { in->fd = fp; return 1; }
    }
    else if (d->kind == 1)
    {
        in->p2 = vfft_il2p_create(M, d->R1, d->R2);
        if (in->p2) return 1;
    }
    else if (d->kind == 2)
    {
        in->p3 = vfft_il3p_create(M, d->cR2, d->cA, d->cB);
        if (in->p3) return 1;
    }
#ifdef VFFT_ZTT_H
    else if (d->kind == 3)
    {
        vfft_ztt_plan_t *zp = vfft_ztt_create_chain_ord(M, d->zt, d->ztn, 1);
        if (zp && d->tw > 0 && !vfft_ztt_set_tile(zp, (size_t)d->tw)) { vfft_ztt_destroy(zp); zp = NULL; }
        if (zp) { in->pt = zp; return 1; }
    }
#endif
    d->failed = 1;
    return 0;
}

/*! Gives the splits of the four-step that are candidates for an inner transform of M: those of
 *  vfft_k1fs_splits, where the four-step serves M as an inner transform
 *  (vfft_k1fs_inner_band). Returns how many were written to n1 and n2, at most 8. */
static int _ilprime_fs_splits(int M, int *n1, int *n2)
{
    return vfft_k1fs_inner_band(M) ? vfft_k1fs_splits(M, n1, n2, 8) : 0;
}
/*!
 * @brief Tells whether Rader's method at the prime N has a split of the four-step or a flat
 *        chain with a Rader stage, that may build, as its inner transform of N - 1.
 *
 * These are the only inner candidates of the prime engine (_ilprime_inner_cands) past the
 * lengths of the pairs, the three-stage chain and ZTURN-T. A split is counted as it is listed
 * (_ilprime_fs_splits): its 2D child is measured, and may still fail. A flat chain is counted
 * by the rule that lists it (_ilprime_fd_chains): N - 1 holds a Rader stage that the engine
 * can build (_ilrd_chain_prime), and is not that prime itself. Where this says 0, no
 * candidate of these two kinds builds. vfft_policy_c2c_1d_served (il/planning/policy_il.h)
 * asks it for a prime that Bluestein's method does not reach.
 *
 * @param N  the prime
 * @return 1 when such a candidate may build
 */
static int _ilprime_rader_fs_fd_ok(int N)
{
    int n1[8], n2[8], p;
    if (N - 1 <= VFFT_K1FS_MAX_N && _ilprime_fs_splits(N - 1, n1, n2) > 0)
        return 1;
    p = _ilrd_chain_prime(N - 1);
    return p && p != N - 1;
}
/*!
 * @brief Lists the flat chains with a Rader stage for a length M.
 *
 * They exist where a chain of M can hold a Rader stage (_ilrd_chain_prime): M has exactly one
 * prime factor above the radices of the flat chain, once, and the engine can build its
 * stage. That prime becomes a Rader stage, placed first, or second after a single factor 2.
 * This is what an inner transform at N - 1 = 2 x 3 x 683 needs.
 *
 * @param M    the length
 * @param out  receives the descriptions
 * @param max  the room in out
 * @return how many were written
 */
static int _ilprime_fd_chains(int M, _ilprime_inner_desc_t *out, int max)
{
    vfft_chain_engine_t e;
    vfft_chain_t *sets;
    int cur[VFFT_CHAIN_MAX_K], ord[32], ns = 0, over = 0, i, j, n = 0, np;
    const int big = _ilrd_chain_prime(M);
    if (!big || big == M || max <= 0) return 0;
    memset(&e, 0, sizeof e);
    e.pool = _il_dp_flat_pool;
    np = (int)(sizeof _il_dp_flat_pool / sizeof _il_dp_flat_pool[0]);
    e.npool = np;
    for (i = 0; i < np; i++) ord[i] = e.pool[i];
    for (i = 1; i < np; i++)
        for (j = i; j > 0 && ord[j] < ord[j - 1]; j--) { const int t = ord[j]; ord[j] = ord[j - 1]; ord[j - 1] = t; }
    sets = (vfft_chain_t *)vfft_plain_malloc(sizeof(vfft_chain_t) * VFFT_CHAIN_SETS_MAX);
    if (!sets) return 0;
    memset(cur, 0, sizeof cur);
    {
        const int Mr = M / big;
        if ((Mr & 1) == 0 && ((Mr >> 1) & 1))
        {
            cur[0] = 2; cur[1] = big;
            _vfft_chain_sets_rec(&e, Mr >> 1, 0, 2, cur, 2, ord, sets, &ns, &over);
        }
        else
        {
            cur[0] = big;
            _vfft_chain_sets_rec(&e, Mr, 0, 1, cur, 1, ord, sets, &ns, &over);
        }
    }
    for (i = 0; i < ns && n < max; i++)
    {
        vfft_chain_t c = sets[i];
        vfft_chain_sortval(&c);
        memset(&out[n], 0, sizeof out[n]);
        out[n].kind = 5; memcpy(out[n].fl, c.R, sizeof(int) * (size_t)c.n); out[n].fln = c.n; n++;
        if (n < max && vfft_chain_second_first(&c))
        {
            memset(&out[n], 0, sizeof out[n]);
            out[n].kind = 5; memcpy(out[n].fl, c.R, sizeof(int) * (size_t)c.n); out[n].fln = c.n; n++;
        }
    }
    free(sets);
    return n;
}

/*!
 * @brief Lists every candidate for the inner transform at a length M.
 *
 * The list is a pool to measure, not a ranking: every pair of radices that has kernels, the
 * default three-stage chain, the ZTURN-T chains with and without tiles, the flat chains with a
 * Rader stage, and the splits of the four-step. A list that was cut for want of room says so,
 * because a missing candidate changes what the race can find.
 *
 * @param M    the length
 * @param out  receives the descriptions
 * @param max  the room in out
 * @return how many were written
 */
static int _ilprime_inner_cands(int M, _ilprime_inner_desc_t *out, int max)
{
    int n = 0, dropped = 0;
    if (M <= 4096)
    {
        int R2;
        for (R2 = (M < 64 ? M : 64); R2 >= 3; R2--)
        {
            int R1;
            if (M % R2) continue;
            R1 = M / R2;
            if (R1 < 3 || R1 > 64) continue;
            if (!vfft_il2p_leaf_fn(R2, 0) || !vfft_il2p_mid_fn(R1, 0)) continue;
            if (n >= max) { dropped++; continue; }
            memset(&out[n], 0, sizeof out[n]);
            out[n].kind = 1; out[n].R1 = R1; out[n].R2 = R2; n++;
        }
        {
            int cR2, cA, cB;
            if (vfft_il3p_default_chain(M, &cR2, &cA, &cB))
            {
                if (n >= max) dropped++;
                else { memset(&out[n], 0, sizeof out[n]); out[n].kind = 2; out[n].cR2 = cR2; out[n].cA = cA; out[n].cB = cB; n++; }
            }
        }
    }
#ifdef VFFT_ZTT_H
    /* ZTURN-T, from the planner's own lists: the chains of a power of two, and the chains of an
     * odd number times a power of two. The second kind matters. Rader's inner length N - 1 is
     * rarely a power of two, and without those chains Rader's method would have no candidate
     * at many primes, and Bluestein's would win unopposed. */
    {
        static vfft_il_cand_t buf[VFFT_IL_DP_MAX_CAND];
        vfft_il_cand_sink_t sink;
        int i, q;
        memset(&sink, 0, sizeof sink);
        sink.out = buf;
        _il_dp_enumerate_ztt_ord(M, &sink, 1);
        _il_dp_enumerate_ztt_odd(M, &sink, 1);
        for (i = 0; i < sink.n; i++)
        {
            if (buf[i].il_zt_n < 2 || buf[i].il_zt_n > VFFT_ZTT_MAX_NF) continue;
            if (n >= max) { dropped++; continue; }
            memset(&out[n], 0, sizeof out[n]);
            out[n].kind = 3;
            out[n].ztn = buf[i].il_zt_n;
            out[n].tw = buf[i].il_tw;
            for (q = 0; q < buf[i].il_zt_n; q++) out[n].zt[q] = buf[i].il_zt[q];
            n++;
        }
        dropped += sink.dropped;                      //! the planner's own limit, reported with ours
    }
#endif
    if (!vfft_dev_switch("VFFT_RD_ONE_LEVEL"))                 //! VFFT_RD_ONE_LEVEL: no Rader stage inside the prime engine
        n += _ilprime_fd_chains(M, out + n, max - n); //! the flat chains with a Rader stage
    //! The four-step, for a length above those of ZTURN-T: each of its splits is a candidate.
    {
        int n1[8], n2[8], ns = _ilprime_fs_splits(M, n1, n2), i;
        for (i = 0; i < ns; i++)
        {
            if (n >= max) { dropped++; continue; }
            memset(&out[n], 0, sizeof out[n]);
            out[n].kind = 4; out[n].R1 = n1[i]; out[n].R2 = n2[i]; n++;
        }
    }
    if (dropped) //! a list that was cut says so
        _vfft_warn("ilprime inner pool capped at %d (%d candidate(s) dropped) at M=%d", max, dropped, M);
    return n;
}

//! The length that a description transforms: the product of its factors.
static int _ilprime_desc_len(const _ilprime_inner_desc_t *d)
{
    int q, m = 1;
    if (d->kind == 1 || d->kind == 4) return d->R1 * d->R2; //! the pair, or the split of the four-step
    if (d->kind == 2) return d->cR2 * d->cA * d->cB;
    if (d->kind == 5) { for (q = 0; q < d->fln; q++) m *= d->fl[q]; return d->fln ? m : 0; }
    for (q = 0; q < d->ztn; q++) m *= d->zt[q];
    return d->ztn ? m : 0;
}
/*! Builds the plan of the prime engine for one method and one inner transform. Returns NULL
 *  when the inner transform cannot be built. */
static vfft_ilprime_plan_t *_ilprime_build_with(int N, int rader, _ilprime_inner_desc_t *d)
{
    vfft_ilprime_plan_t *p;
    _ilprime_inner_provider = _ilprime_inner_from_desc;
    _ilprime_inner_provider_ctx = d;
    p = rader ? _ilprime_create_rader(N) : _ilprime_create_bluestein_m(N, _ilprime_desc_len(d));
    _ilprime_inner_provider = 0;
    _ilprime_inner_provider_ctx = 0;
    if (p && d->failed) { vfft_ilprime_destroy(p); p = 0; }
    return p;
}
//! One candidate of a race between built plans of the prime engine.
typedef struct { vfft_ilprime_plan_t *p; vfft_real *zi, *zo; } _ilprime_iarm_t;
static void _ilprime_iarm_run(void *v)
{
    _ilprime_iarm_t *a = (_ilprime_iarm_t *)v;
    //! Threaded, when the plan holds a threaded form.
    if (a->p->mt > 0 && vfft_ilprime_execute_mt(a->p, a->zi, a->zo, 0))
        return;
    if (a->p->method == 1) _ilprime_exec_rader(a->p, a->zi, a->zo, 0);
    else _ilprime_exec_bluestein(a->p, a->zi, a->zo, 0);
}
/*!
 * @brief Times a few built plans of the prime engine against each other.
 *
 * @param plans  the plans
 * @param np     how many
 * @param zi     the input buffer
 * @param zo     the output buffer
 * @param T      the thread count; above 1 the plans run in the threaded forms that they hold
 * @return the index of the fastest
 */
static int _ilprime_race_plans(vfft_ilprime_plan_t **plans, int np, vfft_real *zi, vfft_real *zo, int T)
{
    _ilprime_iarm_t ctx[VFFT_RACE_MAX_ARMS];
    vfft_race_arm_t arms[VFFT_RACE_MAX_ARMS];
    double ns[VFFT_RACE_MAX_ARMS];
    //! 3 alternating samples, the minimum; one warm-up pass; the pause of single-thread candidates.
    vfft_race_proto_t proto = { 3, 1, VFFT_RACE_MIN, 1, 1, NULL, NULL, 1 };
    int a, w = 0;
    if (np <= 1) return 0;
    //! Threaded candidates do not pause: the pause would park the worker threads.
    if (T > 1)
    {
        proto.pace = 0;
        _vfft_pool_arm(T);
    }
    for (a = 0; a < np; a++)
    {
        ctx[a].p = plans[a]; ctx[a].zi = zi; ctx[a].zo = zo;
        arms[a].name = plans[a]->method == 1 ? "rader" : "bluestein";
        arms[a].run = _ilprime_iarm_run;
        arms[a].ctx = &ctx[a];
    }
    /* The runs in one sample. The clock has a resolution of 100 ns on Windows, and one short
     * convolution lasts only a few of its ticks, so a sample holds about 0.3 ms of runs. */
    {
        double t0, est;
        _ilprime_iarm_run(&ctx[0]);
        t0 = vfft_now_ns();
        _ilprime_iarm_run(&ctx[0]);
        est = vfft_now_ns() - t0;
        proto.reps = (int)(3.0e5 / (est > 1.0 ? est : 1.0));
        if (proto.reps > 4096) proto.reps = 4096;
        if (proto.reps < 1) proto.reps = 1;
    }
    vfft_race_run(&proto, arms, np, ns);
    for (a = 1; a < np; a++)
        if (ns[a] < ns[w]) w = a;
    return w;
}

/* The candidates are raced in heats. A plan at M = 262144 takes about 22 MB, so the pool is
 * not built all at once: each heat builds up to 16 plans, keeps its winner and destroys the
 * rest, and the winners of the heats meet in a final. 480 candidates give 30 winners. */
#define _ILPR_MAX_CANDS 480
#define _ILPR_HEAT      16
typedef struct { int rader; _ilprime_inner_desc_t d; } _ilprime_cand_t;
//! Defined below.
static void _k1_il_fs_warm(struct vfft_wisdom_s *S, const struct vfft_wisdom_s *W, const vfft_cfg_t *cfg, int N);

/*! The result of a race at T threads, kept until the row of the configuration exists. A prime
 *  engine that is created for several threads measures its candidates at that thread count,
 *  each in its own fastest threaded form: a candidate without a threaded form can win on one
 *  thread and lose several times over on eight. The row at T is written later, when the plan
 *  is complete (_ilpr_mt_replay_or_race), so the result waits here. */
static struct
{
    const vfft_ilprime_plan_t *p; //!< the plan it was measured for
    int N, T, method;             //!< method: 1 Rader, 2 Bluestein
    _ilprime_inner_desc_t d;
    struct vfft_wisdom_s *S;      //!< the store of a four-step inner's child, or NULL
} _ilpr_tv;
//! Forgets the kept result.
static void _ilpr_tv_clear(void)
{
    _vfft_wisdom_free((vfft_wisdom *)_ilpr_tv.S);
    memset(&_ilpr_tv, 0, sizeof _ilpr_tv);
}
/*!
 * @brief Creates the plan of the prime engine: replayed from its row, or measured and recorded.
 *
 * What is chosen is the method (Rader's or Bluestein's) together with the inner transform. A
 * stored choice is rebuilt as it stands. Without one, every candidate that can be built is
 * timed on the whole convolution, and the winner is recorded. Nothing is built by rule: when
 * no candidate builds, there is no plan. On one thread the choice lives in a row of its own,
 * which every transform that holds a prime engine reads. At T threads it lives on the row of
 * the configuration at T. The float library keeps a row of its own for each thread count
 * (_prime_f32_create).
 *
 * A composite length may come here too: Bluestein's method needs no prime, and Rader's method
 * is then left out.
 *
 * VFFT_ILPR_METHOD=rader or =blue limits the candidates to one method. Such a create never
 * reads the store and records nothing. The float library does not read the variable.
 *
 * @param W    the wisdom store. With NULL, or with a store that is switched off, no row is
 *             read and none is written: the create always measures.
 * @param cfg  the request
 * @param N    the length
 * @param won  receives the description of the inner transform that serves; may be NULL
 * @param T    the thread count of the plan
 * @return the plan, or NULL
 */
static vfft_ilprime_plan_t *_ilprime_create_banked(struct vfft_wisdom_s *W,
                                                   const vfft_cfg_t *cfg,
                                                   int N, _ilprime_inner_desc_t *won, int T)
{
#ifdef VFFT_FLOAT
    //! The engine of the float library measures its candidates and stores its choice itself.
    if (won) memset(won, 0, sizeof *won);
    return _prime_f32_create(W, cfg, N, T);
#endif
    int hint = 0;
    const int store = W && !W->vw2_off_oop;
    const char *pin = vfft_dev_switch("VFFT_ILPR_METHOD");
    const int pin_m = (pin && pin[0] == 'r') ? 1 : (pin && pin[0] == 'b') ? 2 : 0; //! 1 Rader, 2 Bluestein
    const int bank = store && !pin_m;
    if (T < 1) T = 1;
    //! Several threads: the choice on the row at T. Without one, the race at T below.
    if (bank && !cfg->recalibrate && T > 1)
    {
        const int ip = (cfg->placement == VFFT_INPLACE);
        const int scr = (vfft_policy_ord_k1(cfg, N, ip) == VW2_ORD_SCR);
        const vw2_rec_t *r = vw2__oop_k1_scan_pl(&W->vw2, N, VW2_LAY_IL, scr, ip ? VW2_PL_IP : VW2_PL_OOP, T);
        const char *pm = r ? vw2_rec_get(r, "il_prime") : NULL;
        const char *pk = r ? vw2_rec_get(r, "il_prime_in") : NULL;
        const char *ps = r ? vw2_rec_get(r, "il_prime_sh") : NULL;
        _ilprime_inner_desc_t d;
        if (pm && pk && ps && _ilprime_desc_parse(&d, pk, ps, vw2__oop_geti(r, "il_prime_tw", 0)))
        {
            vfft_ilprime_plan_t *p;
            d.row = r;   //! a four-step inner rebuilds its child from this row
            if (d.kind == 4)
                d.T = T; //! built for T threads, as it was measured
            p = _ilprime_build_with(N, !strcmp(pm, "rader"), &d);
            if (p)
            {
                /* The child could not be rebuilt from the row and was measured, in the plan's
                 * private store. The row takes the new child. */
                if (d.kind == 4 && d.grew && p->inner.fs && p->inner.fs->own)
                {
                    const vw2_key_t key = r->key;
                    const vw2_rec_t *r2 = vw2_lookup(&W->vw2, &key);
                    if (r2 && _k1fs_row_put_child(&W->vw2, r2, p->inner.fs->own, d.R1, d.R2, 0, T) == VW2_OK)
                        _vw2_persist(W, cfg);
                }
                if (getenv("VFFT_ILPR_LOG"))
                    fprintf(stderr, "[ilprime] N=%d T=%d: replay %s inner %s %s tw=%d src=wisdom (the row at T)\n",
                            N, T, p->method == 1 ? "RADER" : "BLUESTEIN", pk, ps, d.tw);
                d.row = NULL;
                if (won) *won = d;
                return p;
            }
        }
    }
    if (bank && !cfg->recalibrate && T <= 1)
    {
        char kind[8], shape[64];
        int tw = 0;
        hint = vw2_prime_method_lookup(&W->vw2, N);
        if (hint && vw2_prime_inner_lookup(&W->vw2, N, kind, sizeof kind, shape, sizeof shape, &tw))
        {
            _ilprime_inner_desc_t d;
            if (_ilprime_desc_parse(&d, kind, shape, tw))
            {
                vfft_ilprime_plan_t *p;
                vw2_key_t pk;
                vw2__prime_method_key(N, &pk);
                d.row = vw2_lookup(&W->vw2, &pk); //! a four-step inner rebuilds its child from this row
                p = _ilprime_build_with(N, hint == 1, &d);
                if (p)
                {
                    //! The child was measured again: the row takes it.
                    if (d.kind == 4 && d.grew && p->inner.fs && p->inner.fs->own)
                    {
                        const vw2_rec_t *r = vw2_lookup(&W->vw2, &pk);
                        fprintf(stderr, "vfft: the prime cell's four-step inner at N=%d (M=%d, %dx%d) did not replay -- "
                                        "its child raced in the plan's private store\n", N, p->M, d.R1, d.R2);
                        if (r && _k1fs_row_put_child(&W->vw2, r, p->inner.fs->own, d.R1, d.R2, 0, 1) == VW2_OK)
                            _vw2_persist(W, cfg);
                    }
                    if (getenv("VFFT_ILPR_LOG"))
                        fprintf(stderr, "[ilprime] N=%d: replay %s inner %s %s tw=%d src=wisdom\n",
                                N, hint == 1 ? "RADER" : "BLUESTEIN", kind, shape, tw);
                    d.row = NULL;
                    if (won) *won = d;
                    return p;
                }
            }
            //! A stored inner transform that does not build any more: the race below.
        }
    }
    //! The race. A replay refuses here: no row of the prime engine builds.
    if (vfft_replay_refuse("the prime engine at N = %d (T = %d): no row of its method and inner transform builds "
                           "(il_prime=, _ilprime_create_banked)", N, T))
        return NULL;
    {
        static _ilprime_cand_t cands[_ILPR_MAX_CANDS]; //! static: too large for the stack
        vfft_ilprime_plan_t *fin[_ILPR_MAX_CANDS / _ILPR_HEAT + 1];
        int fin_ci[_ILPR_MAX_CANDS / _ILPR_HEAT + 1];
        int nc = 0, nfin = 0, mi, h, w, wci, nbuilt = 0, hs = _ILPR_HEAT;
        int ncm[2] = { 0, 0 }, builtm[2] = { 0, 0 };   //! [0] Rader, [1] Bluestein
        vfft_real *zi, *zo;
        struct vfft_wisdom_s *pS = NULL;               //! the private store of the four-step candidates
        vfft_cfg_t pcfg;
        for (mi = 0; mi < 2; mi++)
        {
            const int rader = (mi == 0);
            //! Rader's method needs a prime N.
            if (rader && !vfft_is_prime(N)) continue;
            if (pin_m && pin_m != (rader ? 1 : 2)) continue;    //! the environment asked for one method
            static _ilprime_inner_desc_t pool[_ILPR_MAX_CANDS]; //! static: too large for the stack
            int Ms[1 + VFFT_POLICY_ILPRIME_SMOOTH_M], nM, k, n, q;
            /* A stored method does not filter here. To arrive here, the row could not be
             * rebuilt, so its method says nothing about what this build can do. */
            if (rader) { Ms[0] = N - 1; nM = 1; }
            //! The next power of two, and the smallest lengths with small factors.
            else nM = vfft_policy_ilprime_blue_m(N, Ms, 1 + VFFT_POLICY_ILPRIME_SMOOTH_M);
            for (k = 0; k < nM; k++)
            {
                n = _ilprime_inner_cands(Ms[k], pool, _ILPR_MAX_CANDS - nc);
                ncm[mi] += n; //! the candidates of this method; zero means that it did not take part
                for (q = 0; q < n; q++) { cands[nc].rader = rader; cands[nc].d = pool[q]; nc++; }
            }
        }
        if (nc == 0)
            return 0; //! nothing to build: no plan
        /* The 2D child plans of the four-step candidates are planned in one private store. The
         * row transforms of every split are created in it first, so that each child finds
         * them. The size of a heat follows the memory of the plans: a four-step at M holds
         * about 64 bytes for each point, and a heat stays under about 1 GB. */
        {
            long maxM = 0;
            int q;
            for (q = 0; q < nc; q++)
                if (cands[q].d.kind == 4)
                {
                    const long m = (long)cands[q].d.R1 * (long)cands[q].d.R2;
                    int seen = 0, j;
                    if (m > maxM) maxM = m;
                    if (!pS && (pS = _k1fs_store_new()) != NULL)
                    {
                        pcfg = *cfg; pcfg.wisdom = (vfft_wisdom *)pS; pcfg.wisdom_write = 0; pcfg.recalibrate = 0;
                    }
                    for (j = 0; j < q; j++)
                        if (cands[j].d.kind == 4 && (long)cands[j].d.R1 * (long)cands[j].d.R2 == m) seen = 1;
                    if (pS && !seen) _k1_il_fs_warm(pS, W, &pcfg, (int)m);
                    cands[q].d.S = pS;
                    if (T > 1)
                        cands[q].d.T = T; //! built for T threads, as the plan will run it
                }
            if (maxM > 0)
            {
                hs = (int)((1L << 30) / (64L * maxM));
                if (hs < 2) hs = 2;
                if (hs > _ILPR_HEAT) hs = _ILPR_HEAT;
            }
        }
        zi = _ilprime_alloc((size_t)2 * N);
        zo = _ilprime_alloc((size_t)2 * N);
        if (!zi || !zo) { vfft_aligned_free(zi); vfft_aligned_free(zo); _vfft_wisdom_free((vfft_wisdom *)pS); return 0; }
        for (h = 0; h < 2 * N; h++) zi[h] = 1.0 + 1e-6 * (double)(h & 255);
        if (T > 1)
            _vfft_pool_arm(T); //! the worker threads for the race at T
        //! The heats.
        for (h = 0; h < nc; h += hs)
        {
            vfft_ilprime_plan_t *plans[_ILPR_HEAT];
            int ci[_ILPR_HEAT], np = 0, q, a;
            //! More heats than the final can hold: said, not hidden.
            if (nfin >= (int)(sizeof fin / sizeof fin[0]))
            {
                _vfft_warn("ilprime N=%d: %d candidate(s) past heat %d not raced (the final holds %d heat winners)",
                           N, nc - h, h / hs, (int)(sizeof fin / sizeof fin[0]));
                break;
            }
            for (q = h; q < nc && q < h + hs; q++)
            {
                vfft_ilprime_plan_t *p = _ilprime_build_with(N, cands[q].rader, &cands[q].d);
                if (!p) continue;
                if (T > 1)
                    vfft_ilprime_mt_race(p, T, NULL); //! in its fastest threaded form at T, or serial where it has none
                plans[np] = p; ci[np] = q; np++;
                builtm[cands[q].rader ? 0 : 1]++;
            }
            if (np == 0) continue;
            nbuilt += np;
            w = _ilprime_race_plans(plans, np, zi, zo, T);
            for (a = 0; a < np; a++)
                if (a != w) vfft_ilprime_destroy(plans[a]);
            fin[nfin] = plans[w]; fin_ci[nfin] = ci[w]; nfin++;
        }
        if (nfin == 0) { vfft_aligned_free(zi); vfft_aligned_free(zo); _vfft_wisdom_free((vfft_wisdom *)pS); return 0; }
        //! The final.
        w = _ilprime_race_plans(fin, nfin, zi, zo, T);
        vfft_aligned_free(zi); vfft_aligned_free(zo);
        for (h = 0; h < nfin; h++)
            if (h != w) vfft_ilprime_destroy(fin[h]);
        wci = fin_ci[w];
        //! The store of the race ends here, and no description may keep it.
        for (h = 0; h < nc; h++) { cands[h].d.S = NULL; cands[h].d.row = NULL; }
        if (cands[wci].d.kind == 4 && pS && fin[w]->inner.fs && !fin[w]->inner.fs->own && !bank)
            fin[w]->inner.fs->own = _k1fs_store_dup(pS); //! nothing is recorded: the plan keeps the store of its child
        {
            char kind[8], shape[64];
            _ilprime_desc_str(&cands[wci].d, kind, sizeof kind, shape, sizeof shape);
            /* Where no candidate of Rader's method builds, Bluestein's wins without a contest.
             * The row would look as if it had won a race, so it is said. */
            if (ncm[0] > 0 && builtm[0] == 0)
                _vfft_warn("ilprime N=%d: RADER offered %d inner(s) at M=%d and built NONE -- "
                           "the banked verdict is Bluestein BY DEFAULT, not by race",
                           N, ncm[0], N - 1);
            if (ncm[1] > 0 && builtm[1] == 0)
                _vfft_warn("ilprime N=%d: BLUESTEIN offered %d inner(s) and built NONE",
                           N, ncm[1]);
            if (getenv("VFFT_ILPR_LOG"))
                fprintf(stderr, "[ilprime] N=%d T=%d: inner race %d arm(s) in %d heat(s) "
                                "[rader %d/%d, blue %d/%d] -> %s inner %s %s tw=%d mt=%d, %s\n",
                        N, T, nbuilt, nfin, builtm[0], ncm[0], builtm[1], ncm[1],
                        fin[w]->method == 1 ? "RADER" : "BLUESTEIN", kind, shape, cands[wci].d.tw, fin[w]->mt,
                        !bank ? "not banked" : T > 1 ? "banked on the row at T" : "banked");
            //! Several threads: the result waits for the row at T (_ilpr_mt_replay_or_race).
            if (bank && T > 1)
            {
                _ilpr_tv_clear();
                _ilpr_tv.p = fin[w];
                _ilpr_tv.N = N;
                _ilpr_tv.T = T;
                _ilpr_tv.method = fin[w]->method == 1 ? 1 : 2;
                _ilpr_tv.d = cands[wci].d;
                if (cands[wci].d.kind == 4 && pS)
                    _ilpr_tv.S = _k1fs_store_dup(pS); //! the child of a four-step inner, for the row
            }
            else if (bank && vw2_prime_method_bank(&W->vw2, N, fin[w]->method == 1 ? 1 : 2,
                                                   kind, shape, cands[wci].d.tw) == VW2_OK)
            {
                //! The child of a four-step inner goes on the row, so that a replay finds it.
                if (cands[wci].d.kind == 4 && pS)
                {
                    vw2_key_t pk;
                    const vw2_rec_t *r;
                    vw2__prime_method_key(N, &pk);
                    r = vw2_lookup(&W->vw2, &pk);
                    if (!r || _k1fs_row_put_child(&W->vw2, r, pS, cands[wci].d.R1, cands[wci].d.R2, 0, 1) != VW2_OK)
                        fprintf(stderr, "vfft: the prime cell's four-step child at N=%d NOT banked -- the inner's child will race again\n", N);
                }
                _vw2_persist(W, cfg);
            }
        }
        _vfft_wisdom_free((vfft_wisdom *)pS);
        if (won) *won = cands[wci].d;
        return fin[w];
    }
}

//! Defined below.
static void _k1_il_fs_warm_t(struct vfft_wisdom_s *S, const struct vfft_wisdom_s *W, const vfft_cfg_t *cfg, int N,
                             int T);
/*!
 * @brief Prepares the row transforms of the four-step candidates in a private store.
 *
 * A four-step of length N = N1 x N2 runs 1D transforms of length N2 as its rows, each with a
 * plan of its own. A race that holds the planner cannot let those plans be measured inside it:
 * a nested race is refused. So they are created here, before the race, in the private store
 * that the candidates will plan in. With VFFT_HIGHN_PLAN=borrow, the rows that the caller's
 * store holds are copied in and not measured.
 *
 * @param S    the private store
 * @param W    the caller's store, to copy rows from; may be NULL
 * @param cfg  the request
 * @param N    the length of the four-step
 */
static void _k1_il_fs_warm(struct vfft_wisdom_s *S, const struct vfft_wisdom_s *W, const vfft_cfg_t *cfg, int N)
{
    _k1_il_fs_warm_t(S, W, cfg, N, 1);
}
/*! The same for the splits that a plan at T threads considers. The row transforms themselves
 *  are plans for one thread. */
static void _k1_il_fs_warm_t(struct vfft_wisdom_s *S, const struct vfft_wisdom_s *W, const vfft_cfg_t *cfg, int N,
                             int T)
{
    if (vfft_k1fs_band_t(N, T)) //! the lengths that the four-step serves at T
    {
        int n1[8], n2[8], ns = vfft_k1fs_splits(N, n1, n2, 8), i, j;
        int have[8] = { 0, 0, 0, 0, 0, 0, 0, 0 };
        const int borrow = vfft_policy_highn_borrow();
        if (borrow && W)
            //! Copied rows count only when the row that the child's row plan needs is among them.
            for (i = 0; i < ns; i++)
            {
                vw2_key_t k2d, krow, kbwd;
                int seen = 0;
                for (j = 0; j < i; j++) if (n2[j] == n2[i]) { seen = 1; have[i] = have[j]; }
                if (seen) continue;
                _k1fs_borrow_rows(S, W, n2[i]);
                have[i] = _k1fs_child_keys(n1[i], n2[i], 0, 1, &k2d, &krow, &kbwd) && vw2_lookup(&S->vw2, &krow) != NULL;
            }
        for (i = 0; i < ns; i++)
        {
            int seen = 0;
            for (j = 0; j < i; j++) if (n2[j] == n2[i]) seen = 1;
            if (seen || have[i]) continue;
            {
                vfft_cfg_t rc;
                vfft_plan rp;
                memset(&rc, 0, sizeof rc);
                rc.transform = VFFT_C2C; rc.placement = VFFT_INPLACE; rc.rigor = cfg->rigor;
                rc.dims = 1; rc.n[0] = n2[i]; rc.howmany = 1; rc.order = VFI_ORDER_NATURAL;
                rc.layout = VFI_LAYOUT_IL; rc.nthreads = 1;
                rc.wisdom = (vfft_wisdom *)S; rc.wisdom_write = cfg->wisdom_write;
                rp = _vfft_create_cfg(&rc);
                if (rp) vfft_destroy(rp);
            }
        }
        if (getenv("VFFT_NAT_LOG"))
            fprintf(stderr, "[k1fs] N=%d: %d split(s); row cells %s\n", N, ns,
                    borrow && W ? "borrowed where banked (VFFT_HIGHN_PLAN=borrow)" : "raced from scratch");
    }
}

/*! The planner's work area: its planes and its lists of candidates. There is one, because
 *  only one create runs at a time (the create lock, vfft.c). */
static vfft_il_dp_context_t _k1_il_dp_ctx;
static int _k1_il_dp_ctx_ready = 0;
static int _k1_il_dp_busy = 0; //!< 1 while a race runs: a nested race is refused
/*!
 * @brief Makes sure that the planner has planes for a race at length N.
 *
 * The planes are taken before anything else of a race, so that running out of memory refuses
 * the create while nothing has been prepared, measured or recorded.
 *
 * @param h  receives the planes, unless the planner's work area already covers N
 * @param N  the length
 * @return 0, or -1 when out of memory (the reason is recorded)
 */
static int _k1_il_dp_hold(vfft_il_dp_planes_t *h, int N)
{
    int pn;
    if ((_k1_il_dp_ctx_ready && N <= _k1_il_dp_ctx.max_N) || h->max_N)
        return 0;
    pn = N <= VFFT_K1_IL_PLAN_MAX_N ? VFFT_K1_IL_PLAN_MAX_N
       : N > VFFT_K1_IL_PLAN_ODD_MAX_N ? N : VFFT_K1_IL_PLAN_ODD_MAX_N;
    if (vfft_il_dp_planes_alloc(h, pn) == 0)
        return 0;
    _vfft_warn("vfft_create: C2C N=%d: out of memory (measuring needs %.1f MB of planes)",
               N, (double)vfft_il_dp_planes_bytes(pn) / 1048576.0);
    return -1;
}
/*! Gives held planes (_k1_il_dp_hold) to the planner's work area. A work area that covers N already
 *  keeps its own, and the held ones are freed. */
static void _k1_il_dp_take(vfft_il_dp_planes_t *h, int N)
{
    if (_k1_il_dp_ctx_ready && N <= _k1_il_dp_ctx.max_N)
    {
        vfft_il_dp_planes_free(h);
        return;
    }
    //! A new work area on the held planes; its lists of candidates start empty.
    if (_k1_il_dp_ctx_ready)
        vfft_il_dp_destroy(&_k1_il_dp_ctx);
    vfft_il_dp_init_held(&_k1_il_dp_ctx, h);
    _k1_il_dp_ctx_ready = 1;
}
/*!
 * @brief Measures the engines of one length and records the winner.
 *
 * This is the race behind a 1D complex create that found no row. It runs in the order and the
 * placement of the request, and records that one row: every other request has a row of its own,
 * which its first create measures. The policy lists the engines (vfft_policy_pool,
 * il/planning/policy_il.h). The planner (il/planning/dp_planner_il.h) builds every candidate as
 * a complete plan: the shapes of ZCP, the one-kernel transform, the pairs with their kernel
 * forms, the three-stage chains, the flat chains, the ZTURN-T chains with their tile widths,
 * the splits of the four-step, the prime engine. It checks each against a reference spectrum
 * and times it. What a create serves afterwards was measured as a whole plan, not composed
 * from parts.
 *
 * The four-step candidates and the prime engine create plans of their own while they are
 * built. Those creates must not start a race inside this one, so their choices are settled
 * first: the row transforms of the four-step in a private store, the prime engine before the
 * planner starts.
 *
 * @param W     the wisdom store
 * @param cfg   the request
 * @param N     the length
 * @param bank  1 records the winner. 0 only ranks the candidates of natural order on one
 *              thread, and leaves the ranking in the planner's work area for the race at T
 *              threads.
 * @return with bank: the number of rows recorded, 0 when no race ran. Without: 1 when a
 *         candidate was ranked. -1 when out of memory; the reason is recorded.
 */
static int _k1_il_plan_race_ex(struct vfft_wisdom_s *W, const vfft_cfg_t *cfg, int N, int bank);
//! The race that records its winner.
static int _k1_il_plan_race(struct vfft_wisdom_s *W, const vfft_cfg_t *cfg, int N)
{
    return _k1_il_plan_race_ex(W, cfg, N, 1);
}
/*! The refusal of a replay (common/support/replay.h) at a 1D length whose row the create does
 *  not take: the key of the row and the first reason, in the order that the create tests them.
 *  Called in a replay only (vfft_replaying); it returns 1, after which the caller refuses as it
 *  does for want of memory. */
static int _k1_replay_refuse_row(int N, int scr, int ip, int T, const vfft_oop_il_entry_t *ke,
                                 int stale_fs)
{
    return vfft_replay_refuse("the 1D row c2c n=%d ord=%s pl=%s T=%d: %s", N, scr ? "scr" : "nat", ip ? "ip" : "oop", T,
                              !ke                 ? "no row holds it"
                              : !ke->il_kv_raced ? "its kernel forms were never measured (il_kv_raced)"
                              : ke->k1_il_route == VFFT_K1_IL_PRIME && !vfft_policy_prime_cell(N)
                                  ? "it names the prime engine where a chain serves N (vfft_policy_prime_cell)"
                              : stale_fs ? "it names a four-step without its child plan (_k1fs_row_stale)"
                                         : "the create measures it again");
}
/*! Tells whether a row names an engine that is no longer measured at its length. At a power of two
 *  that ZCP has, in natural order, the policy lists ZCP alone (vfft_policy_pool). A row that names
 *  another engine there was recorded before the library had ZCP. */
static int _k1_row_replaced(int N, int scr, const vfft_oop_il_entry_t *ke)
{
    return !scr && vfft_zcp_band(N) && ke->k1_il_route != VFFT_K1_IL_ZCP;
}
/*! Tells whether a store has its rows measured again when ZCP has replaced their engine
 *  (_k1_row_replaced). Three kinds of store have them served as they stand. The rows of a private
 *  store are parts of a larger plan, and come from the row of that plan. The rows of a store
 *  that was measured on another CPU are that CPU's measurements (_bundle_load in vfft.c). And a
 *  replay measures nothing. */
static int _k1_rows_renewed(const struct vfft_wisdom_s *W)
{
    return W->vw2.isa != 0 && !W->other_cpu && !vfft_replaying();
}
/*!
 * @brief Tells whether a create measures its length again because the stored row names an engine
 *        that ZCP has replaced (_k1_row_replaced).
 *
 * The plan of such a row still builds, but takes longer. So the first create that reads the row
 * measures the length again, and the new row takes its place. It does so only where the new row
 * can be saved (_vw2_may_save): without that, every process would measure the length once more.
 *
 * @param W    the wisdom store
 * @param cfg  the request
 * @param N    the length
 * @param scr  1 for a request in scrambled order, which ZCP does not have
 * @param ke   the row
 * @return 1 when the length is measured again; 0 when the row is served as it stands
 */
static int _k1_row_superseded(const struct vfft_wisdom_s *W, const vfft_cfg_t *cfg, int N, int scr,
                              const vfft_oop_il_entry_t *ke)
{
    return _k1_row_replaced(N, scr, ke) && _k1_rows_renewed(W) && _vw2_may_save(W, cfg);
}
/*! Tells whether a plan for several threads that has no row of its own can start from the
 *  one-thread row: the row exists, and ZCP has not replaced its engine. With an old row there, the
 *  length is measured from the start, on one thread too. Something is measured in any case, and
 *  where a plan on one thread wins, the one-thread row becomes the row of the plan. */
static int _k1_row_at_1(const struct vfft_wisdom_s *W, int N, int scr, int ip)
{
    vfft_oop_il_entry_t e;
    return vw2__oop_k1_scan_pl(&W->vw2, N, VW2_LAY_IL, scr, ip ? VW2_PL_IP : VW2_PL_OOP, 1) &&
           vw2_oop_lookup_k1_il_cell(&W->vw2, N, scr, ip, 1, &e) &&
           !(_k1_row_replaced(N, scr, &e) && _k1_rows_renewed(W));
}
static int _k1_il_lean_off = 0; //!< set for the second pass of a race that left out the prime engine
static int _k1_il_plan_race_ex(struct vfft_wisdom_s *W, const vfft_cfg_t *cfg, int N, int bank)
{
    vfft_il_cand_t top;
    vfft_cell_t pc; //!< the request, as the policy reads it
    int lines;
    /* Above the lowest length of the four-step, a composite with a large prime factor is first
     * raced without the prime engine: the four-step and the flat chain serve it. When that
     * race records nothing, it runs again with the prime engine (the end of this function). */
    const int lean = !_k1_il_lean_off && bank && vfft_k1fs_prime_composite(N) && vfft_k1fs_band_t(N, 1);
    struct vfft_wisdom_s *fsS;  //! the private store in which the four-step candidates plan their children
    vfft_cfg_t fscfg;
    vfft_il_dp_planes_t planes; //! the planner's planes, held from here until the work area takes them
    if (!W || W->vw2_off_oop || N < 2 || vfft_dev_switch("VFFT_NO_K1PLAN"))
        return 0;
    //! The policy says whether this length is measured at all (il/planning/policy_il.h).
    pc = vfft_policy_cell(cfg, N, 1, 1, cfg->placement == VFFT_INPLACE, 1);
    if (!vfft_policy_races(&pc))
        return 0;
    /* The planner has one work area. The four-step candidates create 2D child plans, whose row
     * plans come back to this function, and a race nested in a race would overwrite the lists
     * of the outer one. So the row transforms are created before the race, and a nested call
     * does nothing. */
    if (_k1_il_dp_busy)
        return 0;
    /* A replay races no engine: the caller named the row it did not take (_k1_replay_refuse_row),
     * and this refusal stands where it did not. */
    if (vfft_replay_refuse("the 1D length N = %d: no row of its engine that the create takes", N))
        return -1;
    /* The planes first: out of memory refuses here, before anything is prepared, measured or
     * recorded. They are held apart from the work area until the nested creates below are
     * done; those use the work area as the last create left it. */
    memset(&planes, 0, sizeof planes);
    if (_k1_il_dp_hold(&planes, N) != 0)
        return -1;
    fsS = _k1fs_store_new();
    //! Out of memory for the private store: refused with that reason.
    if (!fsS)
    {
        vfft_il_dp_planes_free(&planes);
        _vfft_warn("vfft_create: C2C N=%d: out of memory (the four-step candidates' store)", N);
        return -1;
    }
    fscfg = *cfg;
    fscfg.wisdom = (vfft_wisdom *)fsS;
    fscfg.wisdom_write = 0;
    fscfg.recalibrate = 0;
    if (vfft_policy_admits(&pc, VFFT_FAM_FS)) //! only where the four-step is measured
        _k1_il_fs_warm(fsS, W, &fscfg, N);
    /* The prime engine is built once, here, before the planner starts, and lent to the race as
     * one candidate. Building it measures its inner transform, which must not happen inside
     * the race. It is built only where vfft_policy_prime_cell tells: for a length that no chain
     * serves, and in the float library also beside the chains of FCP. A plan that loses the
     * race is destroyed below. */
    _k1pr_release();
    if (vfft_policy_prime_cell(N) && cfg->layout == VFI_LAYOUT_IL && !lean && bank)
    {
        _k1pr_ctx.plan = _ilprime_create_banked(W, cfg, N, NULL, vfft_policy_prime_threads(N, _vfft_plan_threads(cfg)));
        _k1pr_ctx.N = _k1pr_ctx.plan ? N : 0;
    }
    /* Check the planes again. The creates above may have enlarged the work area. A work area
     * that covers N now needs no new planes, and the ones held since the start are freed. */
    if (_k1_il_dp_hold(&planes, N) != 0)
    {
        _vfft_wisdom_free((vfft_wisdom *)fsS);
        _k1pr_release();
        return -1;
    }
    _k1_il_dp_take(&planes, N);
    _k1fs_ctx.W = fsS;
    _k1fs_ctx.cfg = &fscfg;
    /* The work area is shared, so its settings are set again at every create: those of the
     * create before must not carry over. */
    if (cfg->rigor != VFFT_MEASURE)
        vfft_il_dp_set_patient(&_k1_il_dp_ctx);
    else
        vfft_il_dp_set_measure(&_k1_il_dp_ctx);
    if (getenv("VFFT_NAT_LOG"))
    {
        vfft_fam_t fam[VFFT_FAM_NFAM];
        const int nf = vfft_policy_pool(&pc, fam, VFFT_FAM_NFAM);
        int i;
        fprintf(stderr, "[k1plan] N=%d: %s order, %s, a race of:", N, pc.ord == VW2_ORD_SCR ? "scrambled" : "natural",
                pc.inplace ? "in place" : "out of place");
        for (i = 0; i < nf && i < VFFT_FAM_NFAM; i++)
            fprintf(stderr, "%s %s", i ? "," : "", vfft_policy_fam_name(fam[i]));
        fprintf(stderr, "\n");
    }
    _k1_il_dp_busy = 1;
    if (bank)
        lines = vfft_il_dp_plan_and_bank(&_k1_il_dp_ctx, &W->vw2, N, pc.inplace, pc.ord == VW2_ORD_SCR,
                                         getenv("VFFT_IL_DP_VERBOSE") != NULL);
    else
    {
        //! The ranking alone: natural order, the request's placement, measured in full.
        vfft_il_cand_t nat;
        _k1_il_dp_ctx.inplace = pc.inplace;
        vfft_il_dp_forget(&_k1_il_dp_ctx, N, VFFT_IL_ORD_NATURAL);
        lines = vfft_il_dp_plan(&_k1_il_dp_ctx, N, VFFT_IL_ORD_NATURAL, &nat,
                                getenv("VFFT_IL_DP_VERBOSE") != NULL) < 1e17 ? 1 : 0;
        /* In the float library this ranking has no prime engine where the length has one beside the chains.
         * The next race on one thread must not start from it. */
        if (VFFT_CX_BYTES == 8 && vfft_policy_prime_cell(N))
            vfft_il_dp_forget(&_k1_il_dp_ctx, N, VFFT_IL_ORD_NATURAL);
    }
    _k1_il_dp_busy = 0;
    _k1fs_ctx.W = NULL;
    _k1fs_ctx.cfg = NULL;
    _vfft_wisdom_free((vfft_wisdom *)fsS);
    if (!bank)
    {
        _k1pr_release();
        return lines;
    }
    if (lines > 0)
        _vw2_persist(W, cfg);
    /* The plan of the prime engine lives on only when the race chose it, which the one-thread
     * row that was just recorded tells. The create that follows then takes it over and need not
     * build it again. For the class of lengths whose prime engine is measured at T, the race at
     * T decides (_k1_il_t_race, which the create runs next), and the plan waits for it. */
    if (_k1pr_ctx.plan)
    {
        vfft_oop_il_entry_t pe;
        const int ip_req = (cfg->placement == VFFT_INPLACE);
        const int scr_req = (vfft_policy_ord_k1(cfg, N, ip_req) == VW2_ORD_SCR);
        const int Tq = _vfft_plan_threads(cfg);
        const int primeT = !scr_req && vfft_k1fs_prime_t_only(N, Tq);
        if (!primeT && !(vw2_oop_lookup_k1_il_cell(&W->vw2, N, scr_req, ip_req, 1, &pe) &&
                         pe.k1_il_route == VFFT_K1_IL_PRIME))
            _k1pr_release();
        if (vfft_policy_prime_threads(N, Tq) != Tq) //! a plan for one thread does not serve the request
            _k1pr_release();
    }
    //! The log reads the result from the work area: asking the planner again would measure again.
    if (getenv("VFFT_NAT_LOG"))
    {
        const vfft_il_dp_entry_t *le = _il_dp_lookup(&_k1_il_dp_ctx, N,
                                                     cfg->order == VFI_ORDER_SCRAMBLED ? VFFT_IL_ORD_SCRAMBLED
                                                                                        : VFFT_IL_ORD_NATURAL);
        if (le && le->n_top > 0)
        {
            top = le->top[0];
            fprintf(stderr, "[k1plan] N=%d: ilp=%.0fns -> ILP (route %d, %d.%d, %d line(s) banked, %s cell)\n",
                    N, top.cost_ns, top.route, top.R1, top.R2, lines,
                    cfg->order == VFI_ORDER_SCRAMBLED ? "ord=scr" : "ord=nat");
        }
    }
    //! The race without the prime engine recorded nothing: once more, with it.
    if (lean && lines == 0)
    {
        if (getenv("VFFT_NAT_LOG"))
            fprintf(stderr, "[k1plan] N=%d: no split and no flat chain built -- the race again with the whole-length "
                            "prime cell\n", N);
        //! Drop the empty result, so that the second pass measures in full.
        if (_k1_il_dp_ctx_ready)
            vfft_il_dp_forget(&_k1_il_dp_ctx, N, pc.ord == VW2_ORD_SCR ? VFFT_IL_ORD_SCRAMBLED : VFFT_IL_ORD_NATURAL);
        _k1_il_lean_off = 1;
        lines = _k1_il_plan_race_ex(W, cfg, N, bank);
        _k1_il_lean_off = 0;
    }
    return lines;
}

/*!
 * @brief Gives the runners-up of the last race, each as a private store that a create can
 *        replay.
 *
 * A 2D plan runs a 1D plan as one of its passes, and the 1D plan that wins alone is not always
 * the one that wins inside the 2D plan. So the 2D create tries the first few plans of the 1D
 * race. Each comes as a private store that holds the rows of that one plan, so that an
 * ordinary create builds it by replay. The race measures the kernel forms of the backward
 * direction for its winner only; a runner-up that is a pair or a three-stage chain gets them
 * measured here, so that it serves both directions as measured when it is chosen. A four-step
 * and the prime engine are left out: their rows need stores that ended with the race.
 *
 * @param N        the length
 * @param inplace  the placement that the race ran in
 * @param out      receives the stores, in the order of the race; the caller owns them
 * @param max      the room in out
 * @return how many stores were written; 0 when this process holds no such race
 */
static int _k1_il_shortlist_stores(int N, int inplace, struct vfft_wisdom_s **out, int max)
{
    vfft_il_dp_context_t *ctx = &_k1_il_dp_ctx;
    const vfft_il_dp_entry_t *e;
    vfft_il_cand_t top[VFFT_IL_DP_TOPK_MAX];
    int ntop, k, n = 0;
    if (!_k1_il_dp_ctx_ready || _k1_il_dp_busy || N > ctx->max_N || max < 1)
        return 0;
    ctx->inplace = inplace ? 1 : 0; //! the planner keys its results by placement
    e = _il_dp_lookup(ctx, N, VFFT_IL_ORD_NATURAL);
    if (!e || e->n_top < 2)
        return 0;
    ntop = e->n_top;
    memcpy(top, e->top, sizeof top);
    _k1_il_dp_busy = 1;
    for (k = 1; k < ntop && n < max; k++)
    {
        vfft_il_cand_t c = top[k];
        struct vfft_wisdom_s *S;
        if (c.cost_ns >= 1e17 || c.route <= VFFT_K1_IL_NONE || c.route == VFFT_K1_IL_FS || c.route == VFFT_K1_IL_PRIME)
            continue;
        //! The race did not measure the backward kernel forms of a runner-up: measured now.
        if ((c.route == VFFT_K1_IL_2P_PURE || c.route == VFFT_K1_IL_CHAIN3) && !c.il_bkv_raced &&
            _il_dp_ref_build(ctx, N) == 0)
            (void)_il_dp_race_bwd(ctx, N, &c, 0);
        S = vfft_child_store_new();
        if (!S)
            break;
        if (vfft_il_dp_emit_wisdom(&S->vw2, N, inplace, &c, NULL) < 1)
        {
            vfft_child_store_free(S);
            continue;
        }
        vw2_disown(&S->vw2); //! rows to replay: the store does not count them as measured
        out[n++] = S;
    }
    _k1_il_dp_busy = 0;
    return n;
}

/*!
 * @brief Gives one pair of a power of two as a private store that a create can replay.
 *
 * The rows of a 2D plan can run as the two passes of a pair, also where the 1D race lists ZCP
 * alone (il2d_pairs, il/rank2/il2d_tier.h). The race of the 2D plan ranks those pairs, so nothing is
 * ranked here. The pair is checked against the reference spectrum, as every candidate of the
 * planner is, and its backward kernel forms are measured. Its forward forms are the ones that the
 * planner lists at a power of two (_il_dp_enumerate_pairs): the tangent kernel at radix 8 and
 * 16, and the one form of radix 4.
 *
 * @param N   the length, for a transform in place
 * @param R1  the radix of the second pass: 4, 8 or 16
 * @param R2  the radix of the first pass, the same; N = R1 x R2
 * @return the store, which the caller owns; NULL when the pair does not build or fails the check,
 *         while another race runs, and when memory runs out
 */
static struct vfft_wisdom_s *_k1_il_pair_store(int N, int R1, int R2)
{
    vfft_il_dp_context_t *ctx = &_k1_il_dp_ctx;
    vfft_il_dp_planes_t planes;
    struct vfft_wisdom_s *S = NULL;
    vfft_il_cand_t c;
    if (_k1_il_dp_busy)
        return NULL;
    memset(&planes, 0, sizeof planes);
    if (_k1_il_dp_hold(&planes, N) != 0)
        return NULL;
    _k1_il_dp_take(&planes, N);
    memset(&c, 0, sizeof c);
    c.route = VFFT_K1_IL_2P_PURE;
    c.R1 = R1;
    c.R2 = R2;
    c.il_kv = VFFT_IL_KV_PACK(R1 >= 8 ? 3 : 0, R2 >= 8 ? 3 : 0);
    ctx->inplace = 1;
    _k1_il_dp_busy = 1;
    if (_il_dp_ref_build(ctx, N) == 0 && _il_dp_run_once(ctx, N, &c) == 0)
    {
        const double err = _il_dp_gate_err(ctx, N, &c);
        if (err >= 0.0 && err <= VFFT_IL_DP_GATE_TOL && _il_dp_race_bwd(ctx, N, &c, 0) < 1e17)
            S = vfft_child_store_new();
    }
    _k1_il_dp_busy = 0;
    if (S && vfft_il_dp_emit_wisdom(&S->vw2, N, 1, &c, NULL) < 1)
    {
        vfft_child_store_free(S);
        S = NULL;
    }
    if (S)
        vw2_disown(&S->vw2); //! rows to replay: the store does not count them as measured
    return S;
}

static vfft_k1fs_plan_t *_k1fs_replay(struct vfft_wisdom_s *W, const vfft_cfg_t *cfg, int N, int scr, int ip,
                                      const vfft_oop_il_entry_t *ke);
static int _k1fs_row_stale(struct vfft_wisdom_s *W, int N, int scr, int ip, int T, const vfft_oop_il_entry_t *ke);
static int _k1_il_t_race(struct vfft_wisdom_s *W, const vfft_cfg_t *cfg, int N, int T); //!< defined below
/*!
 * @brief Builds the ZCP plan that a row names, with its threaded form.
 *
 * Whether the transform uses the threads of a row at T is part of its choice at T
 * (_k1_il_t_race): il_mt says so, and nothing more is measured. Without the token it runs on one
 * thread, as a row that was copied from the one-thread row says.
 *
 * @param ke  the row
 * @param N   the length
 * @param T   the thread count of the plan
 * @param ip  1 for a request in place
 * @return the plan; NULL when the row's shape cannot run
 */
static vfft_zcp_plan_t *_k1zcp_replay(const vfft_oop_il_entry_t *ke, int N, int T, int ip)
{
    vfft_zcp_shape_t z;
    vfft_zcp_plan_t *p;
    _zcp_of_row(&z, ke);
    p = vfft_zcp_plan_create(N, &z, T > 1 && ke->il_mt > 0 ? T : 1, ip);
    if (p && getenv("VFFT_NAT_LOG"))
    {
        char text[80];
        fprintf(stderr, "[k1zcp] N=%d: replay ZCP %s on %d thread(s) src=wisdom\n", N,
                vfft_zcp_shape_text(&z, text, sizeof text), T > 1 && ke->il_mt > 0 ? T : 1);
    }
    return p;
}
/*! Builds the FCP plan of a row, for one thread or, where the row chose the threaded form at T, for
 *  T. One plan serves both placements. NULL when the row's shape cannot run. */
static vfft_fcp_plan_t *_k1fcp_replay(const vfft_oop_il_entry_t *ke, int N, int T)
{
    vfft_fcp_shape_t z;
    vfft_fcp_plan_t *p;
    _fcp_of_row(&z, ke);
    p = vfft_fcp_plan_create(N, &z, T > 1 && ke->il_mt > 0 ? T : 1);
    if (p && getenv("VFFT_NAT_LOG"))
    {
        char text[80];
        fprintf(stderr, "[k1fcp] N=%d: replay FCP %s on %d thread(s) src=wisdom\n", N,
                vfft_fcp_shape_text(&z, text, sizeof text), p->T);
    }
    return p;
}

/*! Makes the row at T threads once the one-thread row stands. In natural order the whole choice is
 *  made again at T (_k1_il_t_race). Where that records nothing (no candidate has a threaded
 *  form, or a plan on one thread wins), and for scrambled order, the one-thread row is copied, and
 *  the threaded forms of its engine are measured later, on the copy. After a failed allocation
 *  (vfft_alloc_failed) it is not copied: the threaded candidates may be missing for want of
 *  memory, and the copy would keep the length on one thread. The create then builds from the
 *  one-thread row (_k1_row_read). Returns 0, or -1 when out of memory. */
static int _k1_row_choose_at_T(struct vfft_wisdom_s *W, const vfft_cfg_t *cfg, int N, int scr, int ip, int T)
{
    const int tr = scr ? 0 : _k1_il_t_race(W, cfg, N, T);
    if (tr == 0 && !vfft_alloc_failed() && vw2_oop_k1_row_at_T(&W->vw2, N, scr, ip, T))
        _vw2_persist(W, cfg);
    return tr < 0 ? -1 : 0;
}
/*! Reads the row of a request: the row at T, and where a create ran out of memory and so left none
 *  (_k1_row_choose_at_T), the one-thread row. */
static int _k1_row_read(const struct vfft_wisdom_s *W, int N, int scr, int ip, int T, vfft_oop_il_entry_t *e)
{
    if (vw2_oop_lookup_k1_il_cell(&W->vw2, N, scr, ip, T, e))
        return 1;
    return T > 1 && vfft_alloc_failed() && vw2_oop_lookup_k1_il_cell(&W->vw2, N, scr, ip, 1, e);
}
/*!
 * @brief Finds the row from which a 1D complex plan is built, and measures the length where no row
 *        serves.
 *
 * A request has one row: its length, its order, its placement and its thread count are the
 * key. An in-place request reads the in-place row, in which every candidate was measured in
 * place, and never the out-of-place row: the fastest plan of one placement is not the fastest
 * of the other. A request for scrambled order reads the row of scrambled order and no other.
 *
 * A plan for several threads without a row of its own starts from the one-thread row where that
 * one serves (_k1_row_at_1), and only the choice at its thread count is made
 * (_k1_row_choose_at_T).
 *
 * The engines are measured (_k1_il_plan_race; it also asks the policy whether this length is
 * measured at all) when the request asks for it, when there is no row, when the row holds a pair
 * whose kernel forms were never measured, and when the row is stale: it names an engine that ZCP
 * has replaced (_k1_row_superseded), the prime engine for a length where it does not take part,
 * or a four-step without its child plan. The race records the one-thread row. A power of two in
 * scrambled order is raced here too, and its row names the plain ZTURN-T schedule.
 *
 * A row of a replaced engine still builds. So it is served where the length could not be measured
 * again: where memory ran out, and where the race recorded nothing.
 *
 * @param W    the wisdom store
 * @param cfg  the request
 * @param N    the length
 * @param scr  1 for scrambled order
 * @param ip   1 for the in-place placement
 * @param e    receives the row
 * @return 1 with the row in e; 0 when no row serves the request; -1 when the create must refuse
 *         it: out of memory, or a replay without a row that it takes (the reason is recorded)
 */
static int _k1_request_row(struct vfft_wisdom_s *W, const vfft_cfg_t *cfg, int N, int scr, int ip,
                           vfft_oop_il_entry_t *e)
{
    const int T = _vfft_plan_threads(cfg);
    int have = vw2_oop_lookup_k1_il_cell(&W->vw2, N, scr, ip, T, e);
    //! 1: the row names a replaced engine; it still serves when memory runs out below.
    const int old = have && !cfg->recalibrate && _k1_row_superseded(W, cfg, N, scr, e);
    int rc = 0;
    if (T > 1 && !cfg->recalibrate && (!have || old) && _k1_row_at_1(W, N, scr, ip))
    {
        rc = _k1_row_choose_at_T(W, cfg, N, scr, ip, T);
        have = _k1_row_read(W, N, scr, ip, T, e);
    }
    if (rc == 0 && (cfg->recalibrate || !have || !e->il_kv_raced || _k1_row_superseded(W, cfg, N, scr, e) ||
                    (e->k1_il_route == VFFT_K1_IL_PRIME && !vfft_policy_prime_cell(N)) ||
                    _k1fs_row_stale(W, N, scr, ip, T, e)))
    {
        if (vfft_replaying() &&
            _k1_replay_refuse_row(N, scr, ip, T, have ? e : NULL, have && _k1fs_row_stale(W, N, scr, ip, T, e)))
            return -1;
        rc = _k1_il_plan_race(W, cfg, N);
        if (rc > 0 && T > 1)
            rc = _k1_row_choose_at_T(W, cfg, N, scr, ip, T);
        //! Nothing was recorded: a one-thread row that was only to be measured again serves at T.
        else if (rc == 0 && T > 1 && !have && !vfft_alloc_failed() && vw2_oop_k1_row_at_T(&W->vw2, N, scr, ip, T))
            _vw2_persist(W, cfg);
        have = _k1_row_read(W, N, scr, ip, T, e);
    }
    return rc < 0 && !old ? -1 : have;
}

/*!
 * @brief Builds the engine of a 1D complex plan from the row of its request.
 *
 * The row is the stored one, or the one that a race records first (_k1_request_row). So a first
 * create and a later one go through the same code and give the same plan.
 *
 * At most one plan comes back. A row that names the one-kernel transform builds nothing
 * here: the caller takes the kernel itself (_k1_il_mono_candidate). Where no row decides, the
 * pair whose two radices are closest is built, and without a pair the default three-stage
 * chain. The same rule for the pair stands in the out-of-place create
 * (il/rank1/c2c_oop_create_il.h); a change to one must be made in both.
 *
 * The in-place create calls it (il/rank1/c2c_ip_create_il.h).
 *
 * @param W         the wisdom store
 * @param cfg       the request
 * @param N         the length
 * @param il2p_out  receives the pair, or NULL
 * @param il3p_out  receives the three-stage chain, or NULL
 * @param ilfd_out  receives the flat chain; pass NULL when the caller cannot use one
 * @param ztt_out   receives the ZTURN-T plan; pass NULL when the caller cannot use one
 * @param zcp_out   receives the ZCP plan; pass NULL when the caller cannot use one
 * @param fcp_out   receives the FCP plan; pass NULL when the caller cannot use one
 * @param fs_out    receives the four-step; pass NULL when the caller cannot use one
 * @param ilp_out   receives the prime engine; pass NULL when the caller cannot use one
 * @return 0 when the plan is the one that the row names, or when there is no row. 1 when the
 *         row could not be built as written (its engine, chain or tile width is refused, or
 *         a form names a kernel that this build does not have): what was built is then not
 *         the row's plan, and the caller measures the length again. -1 when the race ran out
 *         of memory: nothing is built, and the reason is recorded.
 */
static int _k1_il_candidate(struct vfft_wisdom_s *W, const vfft_cfg_t *cfg,
                            int N,
                            vfft_il2p_plan_t **il2p_out,
                             vfft_il3p_plan_t **il3p_out,
                             vfft_ilfd_plan_t **ilfd_out,
                             vfft_ztt_plan_t **ztt_out,
                             vfft_zcp_plan_t **zcp_out,
                             vfft_fcp_plan_t **fcp_out,
                             vfft_k1fs_plan_t **fs_out,
                             vfft_ilprime_plan_t **ilp_out)
{
    *il2p_out = NULL;
    *il3p_out = NULL;
    if (ilfd_out) *ilfd_out = NULL;
    if (ztt_out) *ztt_out = NULL;
    if (zcp_out) *zcp_out = NULL;
    if (fcp_out) *fcp_out = NULL;
    if (fs_out) *fs_out = NULL;
    if (ilp_out) *ilp_out = NULL;
    //! VFFT_NO_IL2P switches this function off: no plan comes back.
    if (vfft_dev_switch("VFFT_NO_IL2P"))
        return 0;
    int iR1 = 0, iR2 = 0;
    int stale = 0;
    vfft_oop_il_entry_t keb;
    const vfft_oop_il_entry_t *ke = NULL; //! the row of the request, or NULL
    //! A request that names no order reads the row of natural order.
    const int ip_req = (cfg->placement == VFFT_INPLACE);
    const int scr_req = (vfft_policy_ord_k1(cfg, N, ip_req) == VW2_ORD_SCR);
    const int T = _vfft_plan_threads(cfg); //! the thread count of the plan: part of the row's key
    //! With vw2_off_oop set, the older table is read (common/wisdom/wisdom2_oop_legacy.h).
    if (W->vw2_off_oop)
    {
        const vfft_oop_wisdom_entry_t *kle = vfft_oop_wisdom_lookup_k1(&W->oop, N);
        if (kle)
        {
            vfft_oop_il_from_legacy(&keb, kle);
            ke = &keb;
        }
    }
    else
    {
        const int have = _k1_request_row(W, cfg, N, scr_req, ip_req, &keb);
        if (have < 0)
            return -1; //! nothing is built, and the caller refuses the create
        if (have)
            ke = &keb;
    }
    /* A request for scrambled order at a power of two, and still no row of scrambled order
     * after the race: nothing is built. The race is the only source of a plan in scrambled
     * order, and a pair, which writes natural order, is not one. */
    {
        const vfft_cell_t sc = vfft_policy_cell(cfg, N, 1, 1, 0, 1);
        if (scr_req && vfft_policy_scr_writer_band(&sc) && !ke)
            return 0;
    }
    /* The row names the one-kernel transform: no plan is built here, and the caller takes the
     * kernel itself (in place: _k1_il_mono_candidate). Without this return, an in-place create
     * would build a pair from a row that names one kernel. The kernel is looked up in two
     * ways, because some lengths of the float library have only the fused forms and no form 0. */
    if (ke && ke->k1_il_route == VFFT_K1_IL_MONO &&
        (vfft_k1_mono_il_fn(N, 0) || vfft_k1_mono_il_form_fn(N, ke->il_kv, 0)))
        return 0;
    /* The row names the prime engine. When the race has just run, its plan is taken over and
     * not built again: under a request to measure again, a second build would measure the
     * inner transform a second time, and could record a different one. A replay builds the
     * plan from its stored choice. */
    if (ke && ke->k1_il_route == VFFT_K1_IL_PRIME)
    {
        if (ilp_out)
        {
            if (_k1pr_ctx.plan && _k1pr_ctx.N == N)
            {
                *ilp_out = _k1pr_ctx.plan;
                _k1pr_ctx.plan = NULL;
                _k1pr_ctx.N = 0;
            }
            else
                *ilp_out = _ilprime_create_banked(W, cfg, N, NULL, _vfft_plan_threads(cfg));
            if (getenv("VFFT_NAT_LOG") && *ilp_out)
                fprintf(stderr, "[k1pr] N=%d: %s prime cell (%s, M=%d) src=wisdom\n", N,
                        ip_req ? "in place" : "out of place",
                        (*ilp_out)->method == 2 ? "SPLIT" : (*ilp_out)->method ? "RADER" : "BLUESTEIN", (*ilp_out)->M);
        }
        _k1pr_release();
        return (ilp_out && !*ilp_out) ? 1 : 0; //! 1: the row names the prime engine, and it does not build
    }
    /* The row names a three-stage chain: built as written. A chain that is refused goes on to
     * the pair below, and the row is reported stale. */
    if (ke && ke->k1_il_route == VFFT_K1_IL_CHAIN3 && ke->il_c3[0])
    {
        *il3p_out = vfft_il3p_create(N, ke->il_c3[0], ke->il_c3[1], ke->il_c3[2]);
        if (*il3p_out)
        {
            //! The row's kernel forms replace the defaults.
            stale = _k1_il3p_apply_kv(*il3p_out, ke, &W->vw2, N, ip_req);
            if (getenv("VFFT_NAT_LOG"))
                fprintf(stderr, "[k1c3] N=%d: replay chain %d.%d.%d src=wisdom\n",
                        N, ke->il_c3[0], ke->il_c3[1], ke->il_c3[2]);
            return stale;
        }
    }
    /* The row names a flat chain: the chain, the form of each stage and the tile width are
     * built as written, and the engine checks them. For a request in scrambled order the row
     * is the one of scrambled order, and the plan is the flat chain's scrambled form. A chain
     * that is refused goes on to the pair below. */
    if (ke && ke->k1_il_route == VFFT_K1_IL_FLAT && ke->il_fl_n >= 2 && ilfd_out)
    {
        vfft_ilfd_plan_t *fp;
        if (scr_req)
            fp = vfft_ilfd_create_scr_of(N, ke->il_fl, ke->il_fl_n, ke->il_flf, ke->il_tw);
        else
        {
            fp = vfft_ilfd_create_chain(N, ke->il_fl, ke->il_fl_n);
            if (fp && (!fp->bwd_ok || (ke->il_flf[0] && !vfft_ilfd_apply_forms(fp, ke->il_flf)) ||
                       (ke->il_tw > 0 && !vfft_ilfd_apply_tw(fp, ke->il_tw))))
            {
                vfft_ilfd_destroy(fp);
                fp = NULL;
            }
            //! The inner transform and the tile width of the Rader stage, from the row.
            if (fp && ke->il_rd_n > 0 && fp->has_rd)
            {
                int rs = 0;
                if (!vfft_ilrd_get_inner(fp, &rs, NULL, NULL, NULL) ||
                    !vfft_ilrd_set_inner(fp, rs, ke->il_rd, ke->il_rd_n, (size_t)(ke->il_rdw > 0 ? ke->il_rdw : 0)))
                {
                    vfft_ilfd_destroy(fp);
                    fp = NULL;
                }
            }
        }
        if (fp)
        {
            *ilfd_out = fp;
            if (getenv("VFFT_NAT_LOG"))
            {
                char chs[48];
                int q, off = 0;
                for (q = 0; q < ke->il_fl_n && off < (int)sizeof chs - 4; q++)
                    off += snprintf(chs + off, sizeof chs - (size_t)off, "%s%d", q ? "." : "", ke->il_fl[q]);
                fprintf(stderr, "[k1fd] N=%d: replay flat chain %s (forms %s, tw %d, %s) src=wisdom\n",
                        N, chs, ke->il_flf[0] ? ke->il_flf : "-", ke->il_tw,
                        scr_req ? "SCRAMBLED class" : "natural");
            }
            return 0;
        }
    }
    /* The row names a ZTURN-T chain: built as written, and the create checks it. The order is
     * the row's: a row of natural order gives the natural schedule, a row of scrambled order
     * the plain one. One plan has one order. A refused chain goes on to the pair below. */
    if (ke && ke->k1_il_route == VFFT_K1_IL_ZTT && ke->il_zt_n >= 2 && ztt_out)
    {
        vfft_ztt_plan_t *zp = vfft_ztt_create_chain_ord(N, ke->il_zt, ke->il_zt_n, scr_req);
        //! The row names a tile width that the chain refuses: no such plan exists.
        if (zp && ke->il_tw > 0 && !vfft_ztt_set_tile(zp, (size_t)ke->il_tw))
        {
            vfft_ztt_destroy(zp);
            zp = NULL;
        }
        if (zp)
        {
            *ztt_out = zp;
            if (getenv("VFFT_NAT_LOG"))
            {
                char chs[48];
                vfft_ztt_chain_str(zp, chs, sizeof chs);
                fprintf(stderr, "[k1ztt] N=%d: replay ZTURN-T chain %s tile=%zu src=wisdom\n", N, chs, zp->tile);
            }
            return 0;
        }
    }
    //! The row names ZCP: its form, its chain and its blocks are built as written.
    if (ke && ke->k1_il_route == VFFT_K1_IL_ZCP && zcp_out)
    {
        *zcp_out = _k1zcp_replay(ke, N, T, ip_req);
        if (*zcp_out)
            return 0;
    }
    //! The row names FCP: its chain and its blocks are built as written.
    if (ke && ke->k1_il_route == VFFT_K1_IL_FCP && fcp_out)
    {
        *fcp_out = _k1fcp_replay(ke, N, T);
        if (*fcp_out)
            return 0;
    }
    /* The row names a four-step: its split is built with its child plan from the row
     * (_k1fs_replay), in the placement and at the thread count of the request. */
    if (ke && ke->k1_il_route == VFFT_K1_IL_FS && fs_out && ke->il_R1 > 0 && ke->il_R2 > 0 &&
        (long)ke->il_R1 * (long)ke->il_R2 == (long)N)
    {
        vfft_k1fs_plan_t *fp = _k1fs_replay(W, cfg, N, scr_req, ip_req, ke);
        if (fp)
        {
            *fs_out = fp;
            return 0;
        }
    }
    /* A row that names one kernel, a three-stage chain, a flat chain, a ZTURN-T chain, ZCP, FCP or a
     * four-step, and that arrives here, was not built. What follows is not the row's plan, and
     * the return value says so. */
    if (ke && (ke->k1_il_route == VFFT_K1_IL_MONO || ke->k1_il_route == VFFT_K1_IL_CHAIN3 ||
               (ke->k1_il_route == VFFT_K1_IL_FLAT && ilfd_out) ||
               (ke->k1_il_route == VFFT_K1_IL_ZTT && ztt_out) ||
               (ke->k1_il_route == VFFT_K1_IL_ZCP && zcp_out) ||
               (ke->k1_il_route == VFFT_K1_IL_FCP && fcp_out) ||
               (ke->k1_il_route == VFFT_K1_IL_FS && fs_out)))
        stale = 1;
    /* The pair: the radices of the row. Without them, of all pairs that have kernels, the one
     * whose two radices are closest. */
    if (ke && ke->il_R1)
    {
        iR1 = ke->il_R1;
        iR2 = ke->il_R2;
    }
    else
    {
        for (int R2c = (N < 64 ? N : 64); R2c >= 4; R2c--)
        {
            if (N % R2c)
                continue;
            int R1c = N / R2c;
            if (R1c < 3 || R1c > 64)
                continue;
            if (!vfft_il2p_leaf_fn(R2c, 0) || !vfft_il2p_mid_fn(R1c, 0))
                continue;
            if (!iR1 || abs(R1c - R2c) < abs(iR1 - iR2))
            {
                iR1 = R1c;
                iR2 = R2c;
            }
        }
    }
    if (iR1)
    {
        *il2p_out = vfft_il2p_create(N, iR1, iR2);
        if (_k1_il2p_apply_kv(*il2p_out, ke, &W->vw2, N, ip_req)) //! the row's kernel forms replace the defaults
            stale = 1;
    }
    //! The row names a pair that the pair engine refuses.
    if (ke && ke->il_R1 && !*il2p_out &&
        (ke->k1_il_route == VFFT_K1_IL_2P_PURE || ke->k1_il_route == VFFT_K1_IL_2P ||
         ke->k1_il_route == VFFT_K1_IL_3P))
        stale = 1;
    /* The order of a pair that the rule chose. The pair (R1, R2) and the pair (R2, R1) use
     * different kernels, and which is faster has to be measured. So the two are timed once,
     * for a pair that no row names. The result is kept for the process, by length. A second
     * race could come out the other way when the two are close, and two plans of one length,
     * such as the plan of natural order and the plan of scrambled order, would then hold
     * different pairs where their results must agree bit for bit. The table needs no lock:
     * one create runs at a time. */
    static int _ord_n[8];
    static signed char _ord_pick[8]; //! 0: the order of the rule; 1: swapped
    int ord_slot = -1, ord_known = -1;
    for (int ci = 0; ci < 8; ci++)
    {
        if (_ord_n[ci] == N) { ord_slot = ci; ord_known = _ord_pick[ci]; }
        else if (_ord_n[ci] == 0 && ord_slot < 0) ord_slot = ci;
    }
    //! The result is known and says swapped: the pair is built in the other order.
    if (ord_known == 1 && *il2p_out && !(ke && ke->il_R1) && iR1 != iR2)
    {
        vfft_il2p_plan_t *sw = vfft_il2p_create(N, iR2, iR1);
        if (sw)
        {
            vfft_il2p_destroy(*il2p_out);
            *il2p_out = sw;
        }
    }
    //! Not known yet: the two orders are timed. VFFT_NO_T2B skips the race.
    if (ord_known < 0 && *il2p_out && !(ke && ke->il_R1) && iR1 != iR2 &&
        !vfft_dev_switch("VFFT_NO_T2B"))
    {
        vfft_il2p_plan_t *alt = vfft_il2p_create(N, iR2, iR1);
        int picked_swap = 0;
        if (alt)
        {
            vfft_real *rz = (vfft_real *)vfft_aligned_alloc(2 * (size_t)N * sizeof(vfft_real));
            vfft_real *r0 = (vfft_real *)vfft_aligned_alloc(2 * (size_t)N * sizeof(vfft_real));
            if (rz && r0)
            {
                for (long i = 0; i < 2L * N; i++)
                    r0[i] = (double)(i % 17) * 0.0625 - 0.5;
                const int reps = N <= 256 ? 64 : (N <= 1024 ? 24 : 8);
                const size_t nb = 2 * (size_t)N * sizeof(vfft_real);
                double ta, tb;
                {
                    _k1ord_arm_t ca = { *il2p_out, rz, r0, nb };
                    _k1ord_arm_t cb = { alt, rz, r0, nb };
                    const vfft_race_arm_t arms[2] = {
                        { "heuristic", _k1ord_arm_run, &ca },
                        { "swapped", _k1ord_arm_run, &cb } };
                    /* 5 samples of each, the minimum. The input is written again before every
                     * sample: repeated forward transforms of one buffer grow without bound. */
                    const vfft_race_proto_t proto = { 5, reps, VFFT_RACE_MIN, 0, 0,
                                                      _k1ord_reseed, &ca, 1 } /* pace: single-thread candidates */;
                    double ns[2];
                    vfft_race_run(&proto, arms, 2, ns);
                    ta = ns[0];
                    tb = ns[1];
                }
                //! The swapped pair wins only when it is faster by more than 3 percent.
                if (vfft_race_beats(tb, ta, 0.97))
                {
                    vfft_il2p_destroy(*il2p_out);
                    *il2p_out = alt;
                    alt = NULL;
                    picked_swap = 1;
                }
                if (getenv("VFFT_NAT_LOG") || getenv("VFFT_ILPR_LOG"))
                    fprintf(stderr, "[k1ord] N=%d pair race: heuristic %d.%d=%.0f "
                                    "swapped %d.%d=%.0f -> %s\n",
                            N, iR1, iR2, ta, iR2, iR1, tb,
                            picked_swap ? "SWAPPED" : "heuristic");
                /* Nothing is recorded in the store. The two candidates are the two orders of
                 * a pair that a rule chose, not the candidates of the length, so the result is
                 * no measurement of the length. The table keeps every create of this process
                 * on one order. */
            }
            vfft_aligned_free(rz);
            vfft_aligned_free(r0);
            if (alt)
                vfft_il2p_destroy(alt);
        }
        /* The result is kept even when the race could not run (the order of the rule then
         * stands), so that every later create in this process agrees with this one. */
        if (ord_slot >= 0)
        {
            _ord_n[ord_slot] = N;
            _ord_pick[ord_slot] = (signed char)picked_swap;
        }
    }
    //! No pair: the default three-stage chain.
    if (!*il2p_out)
    {
        int cR2, cA, cB;
        if (vfft_il3p_default_chain(N, &cR2, &cA, &cB))
            *il3p_out = vfft_il3p_create(N, cR2, cA, cB);
    }
    return stale;
}


/*!
 * @brief Settles how a flat chain uses its threads: replayed from the row, or measured.
 *
 * A flat chain can run serially, in blocks shared among the threads, or in tiles of a width
 * that has to be chosen (il/rank1/il_flatdit_mt.h). Which is fastest depends on the length
 * and on the thread count, and a threaded form can be slower than the serial run. So the
 * forms are measured once at the plan's thread count, and the result is stored on the plan's
 * own row, whose key holds the thread count. The order is the one of this file: the
 * environment variable VFFT_ILFD_MT=0|1|2 wins and is never stored, then the row, then the
 * race. The tile width of the one-thread plan stays what a one-thread plan replays.
 *
 * @param h    the plan, with its flat chain and its thread count
 * @param W    the wisdom store
 * @param cfg  the request
 * @param N    the length
 */
static void _ilfd_mt_replay_or_race(struct vfft_plan_s *h,
                                    struct vfft_wisdom_s *W,
                                    const vfft_cfg_t *cfg, int N)
{
    vfft_ilfd_plan_t *p = h->k1ilfd;
    const int T = h->nthreads;
    const int tw0 = p->tw;
    const vw2_rec_t *r = NULL;
    const char *pin = vfft_dev_switch("VFFT_ILFD_MT");
    int mt_tw = 0;
    if (!p || T < 2)
        return;
    //! The plan's own row: its order, its placement and its thread count are the key.
    if (W && !W->vw2_off_oop)
        r = vw2__oop_k1_scan_pl(&W->vw2, N, VW2_LAY_IL, p->scr,
                                h->placement == VFFT_INPLACE ? VW2_PL_IP : VW2_PL_OOP, T);
    //! The environment variable: used, never stored.
    if (pin)
    {
        const int v = atoi(pin);
        p->mt = (v >= 0 && v <= 2) ? v : 0;
        p->mt_t = T;
        p->mt_tw = tw0;
        if (p->mt > 0 && !vfft_ilfd_mt_bind(p, T))
            p->mt = 0;
        if (getenv("VFFT_NAT_LOG"))
            fprintf(stderr, "[k1fd-mt] N=%d T=%d %s: mt=%d src=env\n", N, T, p->scr ? "scr" : "nat", p->mt);
        return;
    }
    //! The row: the stored form and its tile width.
    if (r && !cfg->recalibrate && vw2_rec_get(r, "il_mt"))
    {
        const int v = vw2__oop_geti(r, "il_mt", 0);
        const int w = vw2__oop_geti(r, "il_mt_tw", 0);
        p->mt = (v >= 0 && v <= 2) ? v : 0;
        p->mt_t = T;
        p->mt_tw = w;
        if (p->mt == 2 && w > 0 && !vfft_ilfd_apply_tw(p, w))
        {
            _vfft_warn("banked il_mt_tw=%d does not fit the flat chain at N=%d — serial", w, N);
            p->mt = 0;
        }
        if (p->mt > 0 && !vfft_ilfd_mt_bind(p, T))
            p->mt = 0;
        if (getenv("VFFT_NAT_LOG"))
            fprintf(stderr, "[k1fd-mt] N=%d T=%d %s: replay mt=%d tw=%d src=wisdom\n",
                    N, T, p->scr ? "scr" : "nat", p->mt, p->tw);
        return;
    }
    /* The race, on buffers of its own and out of place. An in-place plan runs the same passes,
     * so the result holds for it too. */
    {
        vfft_real *zi = (vfft_real *)vfft_aligned_alloc(2 * (size_t)N * sizeof(vfft_real));
        vfft_real *zo = (vfft_real *)vfft_aligned_alloc(2 * (size_t)N * sizeof(vfft_real));
        size_t i;
        if (!zi || !zo)
        {
            vfft_aligned_free(zi); vfft_aligned_free(zo);
            p->mt = 0;
            return;
        }
        for (i = 0; i < 2 * (size_t)N; i++)
            zi[i] = 1.0 + 1e-6 * (double)(i & 1023);
        vfft_ilfd_mt_race(p, T, tw0, zi, zo, &mt_tw);
        p->mt_tw = mt_tw;
        vfft_aligned_free(zi); vfft_aligned_free(zo);
    }
    /* The result on the row: the form, and the tile width that was measured with it. Not after a
     * failed allocation: a form may have been missing for want of memory. */
    if (r && !W->vw2_off_oop && !vfft_alloc_failed())
    {
        char b[16];
        int ok = 1;
        snprintf(b, sizeof b, "%d", p->mt);
        ok = ok && vw2_update_field(&W->vw2, &r->key, "il_mt", b) == VW2_OK;
        snprintf(b, sizeof b, "%d", mt_tw);
        ok = ok && vw2_update_field(&W->vw2, &r->key, "il_mt_tw", b) == VW2_OK;
        if (ok)
            _vw2_persist(W, cfg);
    }
}

/*!
 * @brief Settles how a ZTURN-T plan uses its threads: replayed from the row, or measured.
 *
 * As for the flat chain: serial, blocks or tiles (il/rank1/ztt_mt.h), measured once at the
 * plan's thread count and stored on the plan's own row. The row is the one of the plan's
 * placement, because an in-place plan is measured in place: its passes then read and write
 * one buffer, which is another measurement. The tiles are measured at every width that the
 * chain admits, and the fastest width is stored beside the form. So a chain that runs
 * without tiles on one thread can still run in tiles on several. The tile width of the
 * one-thread plan is not changed. VFFT_ZTT_MT=0|1|2 names the form and is never stored.
 *
 * @param h    the plan, with its ZTURN-T plan and its thread count
 * @param W    the wisdom store
 * @param cfg  the request
 * @param N    the length
 */
static void _ztt_mt_replay_or_race(struct vfft_plan_s *h,
                                   struct vfft_wisdom_s *W,
                                   const vfft_cfg_t *cfg, int N)
{
    vfft_ztt_plan_t *p = h->k1ztt;
    const int T = h->nthreads;
    const int ip = (h->placement == VFFT_INPLACE);
    const char *tok_v = "il_mt"; //! the field of the row that holds the threaded form
    const vw2_rec_t *r = NULL;
    const char *pin = vfft_dev_switch("VFFT_ZTT_MT");
    if (!p || T < 2)
        return;
    //! The plan's own row: its order, its placement and its thread count are the key.
    if (W && !W->vw2_off_oop)
        r = vw2__oop_k1_scan_pl(&W->vw2, N, VW2_LAY_IL, p->scr,
                                h->placement == VFFT_INPLACE ? VW2_PL_IP : VW2_PL_OOP, T);
    //! The environment variable: used, never stored.
    if (pin)
    {
        const int v = atoi(pin);
        if (!vfft_ztt_mt_bind(p, T, (v >= 0 && v <= 2) ? v : 0)) p->mt = 0;
        if (getenv("VFFT_NAT_LOG"))
            fprintf(stderr, "[ztt-mt] N=%d T=%d %s%s: mt=%d src=env\n", N, T, p->scr ? "scr" : "nat", ip ? " ip" : "", p->mt);
        return;
    }
    //! The tile widths to measure: those that the chain admits, and the one-thread width.
    size_t cands[VFFT_ZTT_MAX_NF + 1], tw = 0;
    int nc = vfft_ztt_mt_tile_cands(p, cands, VFFT_ZTT_MAX_NF);
    {
        int q, have = 0;
        for (q = 0; q < nc; q++) have |= (cands[q] == p->tile);
        if (p->tile && !have && (size_t)N / p->tile >= 2) cands[nc++] = p->tile;
    }
    /* The row: the stored form with its tile width. A row that holds a form and no width was
     * measured with the one-thread width alone. Where the plan has widths to offer, it is
     * measured again. */
    if (r && !cfg->recalibrate && vw2_rec_get(r, tok_v) && (vw2_rec_get(r, "il_mt_tw") || nc == 0))
    {
        int v = vw2__oop_geti(r, tok_v, 0);
        const int w = vw2__oop_geti(r, "il_mt_tw", 0);
        if (v == 2 && w > 0 && !vfft_ztt_set_tile(p, (size_t)w))
        {
            _vfft_warn("banked il_mt_tw=%d does not fit the ZTURN-T chain at N=%d - serial", w, N);
            v = 0;
        }
        if (!vfft_ztt_mt_bind(p, T, (v >= 0 && v <= 2) ? v : 0)) p->mt = 0;
        if (getenv("VFFT_NAT_LOG"))
            fprintf(stderr, "[ztt-mt] N=%d T=%d %s%s: replay mt=%d tw=%zu src=wisdom\n",
                    N, T, p->scr ? "scr" : "nat", ip ? " ip" : "", p->mt, p->tile);
        return;
    }
    //! The race, in the plan's placement: serial, blocks, and tiles at every width.
    {
        const size_t nb = (size_t)2 * N * sizeof(vfft_real);
        vfft_real *zi = (vfft_real *)vfft_aligned_alloc(nb);
        vfft_real *zo = (vfft_real *)vfft_aligned_alloc(nb);
        size_t i;
        if (!zi || !zo) { vfft_aligned_free(zi); vfft_aligned_free(zo); p->mt = 0; return; }
        for (i = 0; i < 2 * (size_t)N; i++) zi[i] = 1.0 + 1e-6 * (double)(i & 1023);
        _vfft_pool_arm(T);
        if (ip) { memcpy(zo, zi, nb); vfft_ztt_mt_race(p, T, zo, zo, NULL, cands, nc, &tw); }
        else vfft_ztt_mt_race(p, T, zi, zo, NULL, cands, nc, &tw);
        vfft_aligned_free(zi); vfft_aligned_free(zo);
    }
    //! The result on the row, but not after a failed allocation (a form may have been missing).
    if (r && !W->vw2_off_oop && !vfft_alloc_failed())
    {
        const vw2_key_t key = r->key; //! copied: an update may move the row
        char b[24];
        int ok = 1;
        snprintf(b, sizeof b, "%d", p->mt);
        ok = ok && vw2_update_field(&W->vw2, &key, tok_v, b) == VW2_OK;
        snprintf(b, sizeof b, "%zu", tw);
        ok = ok && vw2_update_field(&W->vw2, &key, "il_mt_tw", b) == VW2_OK;
        if (ok)
            _vw2_persist(W, cfg);
    }
}

/*!
 * @brief Settles how the prime engine uses its threads: replayed from the row, or measured.
 *
 * The threaded forms of the prime engine are those of its inner transform, run over the whole
 * convolution (il/rank1/il_prime_mt.h). A prime engine whose inner transform is not ZTURN-T
 * has none, and its row says serial. The form is stored on the plan's own row at its thread
 * count.
 *
 * A plan that was created for several threads has measured its inner transform at that
 * thread count already, and its threaded form with it (_ilprime_create_banked). The row did
 * not exist then. It does now, so this function writes the kept result on it: the method,
 * the inner transform, the form, and the child plan of a four-step inner.
 *
 * @param h    the plan, with its prime engine and its thread count
 * @param W    the wisdom store
 * @param cfg  the request
 * @param N    the length
 */
static void _ilpr_mt_replay_or_race(struct vfft_plan_s *h,
                                    struct vfft_wisdom_s *W,
                                    const vfft_cfg_t *cfg, int N)
{
    vfft_ilprime_plan_t *p = h->k1ilpr;
    const int T = h->nthreads;
    const int ip = (h->placement == VFFT_INPLACE);
    const int scr = (vfft_policy_ord_k1(cfg, N, ip) == VW2_ORD_SCR);
    const vw2_rec_t *r = NULL;
    //! The engine of the float library made this choice in its create.
    if (!p || T < 2 || VFFT_CX_BYTES == 8)
        return;
    //! The plan's own row.
    if (W && !W->vw2_off_oop)
        r = vw2__oop_k1_scan_pl(&W->vw2, N, VW2_LAY_IL, scr, ip ? VW2_PL_IP : VW2_PL_OOP, T);
    /* The choice was measured at T by this create (_ilprime_create_banked), and the plan runs
     * in its form already. The inner transform, the form and the child plan of a four-step
     * inner go on the row at T. A form that the row held before belonged to the inner transform
     * of one thread, and is replaced. The key is copied, because an update may move the row.
     * After a failed allocation nothing goes on the row: a candidate whose race of the threaded
     * forms had no memory ran on one thread. */
    if (_ilpr_tv.p == p && _ilpr_tv.N == N && _ilpr_tv.T == T)
    {
        if (r && !W->vw2_off_oop && !vfft_alloc_failed())
        {
            const vw2_key_t key = r->key;
            char kind[8], shape[64], b[16];
            int ok;
            _ilprime_desc_str(&_ilpr_tv.d, kind, sizeof kind, shape, sizeof shape);
            ok = vw2_update_field(&W->vw2, &key, "il_prime", _ilpr_tv.method == 1 ? "rader" : "bluestein") == VW2_OK;
            ok = ok && vw2_update_field(&W->vw2, &key, "il_prime_in", kind) == VW2_OK;
            ok = ok && vw2_update_field(&W->vw2, &key, "il_prime_sh", shape) == VW2_OK;
            snprintf(b, sizeof b, "%d", _ilpr_tv.d.tw);
            ok = ok && vw2_update_field(&W->vw2, &key, "il_prime_tw", b) == VW2_OK;
            snprintf(b, sizeof b, "%d", p->mt);
            ok = ok && vw2_update_field(&W->vw2, &key, "il_mt", b) == VW2_OK;
            if (ok && _ilpr_tv.d.kind == 4 && _ilpr_tv.S)
            {
                const vw2_rec_t *r2 = vw2_lookup(&W->vw2, &key);
                //! The child plan, at the thread count that it was built for.
                ok = r2 && _k1fs_row_put_child(&W->vw2, r2, _ilpr_tv.S, _ilpr_tv.d.R1, _ilpr_tv.d.R2, 0,
                                               _ilpr_tv.d.T > 1 ? _ilpr_tv.d.T : 1) == VW2_OK;
            }
            if (ok)
                _vw2_persist(W, cfg);
            else
                fprintf(stderr, "vfft: the prime cell's verdict at T=%d (N=%d) NOT banked -- it races again\n", T, N);
        }
        if (getenv("VFFT_NAT_LOG"))
            fprintf(stderr, "[ilpr-mt] N=%d T=%d%s: raced with the inner at T, mt=%d\n", N, T, ip ? " ip" : "", p->mt);
        _ilpr_tv_clear();
        return;
    }
    //! The row: the stored form.
    if (r && !cfg->recalibrate && vw2_rec_get(r, "il_mt"))
    {
        const int v = vw2__oop_geti(r, "il_mt", 0);
        vfft_ilprime_mt_bind(p, T, (v >= 0 && v <= 2) ? v : 0);
        if (getenv("VFFT_NAT_LOG"))
            fprintf(stderr, "[ilpr-mt] N=%d T=%d%s: replay mt=%d src=wisdom\n", N, T, ip ? " ip" : "", p->mt);
        return;
    }
    //! The race: serial, blocks and tiles, on the whole convolution.
    _vfft_pool_arm(T);
    vfft_ilprime_mt_race(p, T, NULL);
    if (r && !W->vw2_off_oop && !vfft_alloc_failed())
    {
        char b[16];
        snprintf(b, sizeof b, "%d", p->mt);
        if (vw2_update_field(&W->vw2, &r->key, "il_mt", b) == VW2_OK)
            _vw2_persist(W, cfg);
    }
}

//! One candidate of the race of splits: a four-step plan and the buffers that it runs on.
typedef struct { vfft_k1fs_plan_t *p; const vfft_real *zi; vfft_real *zo; int ip; } _k1fs_mt_ctx_t;
//! What an in-place race restores before each sample: the input, copied over the work buffer.
typedef struct { vfft_real *dst; const vfft_real *src; size_t nb; } _k1fs_mt_rst_t;
//! Runs the candidate once, forward.
static void _k1fs_mt_arm_run(void *v)
{
    const _k1fs_mt_ctx_t *c = (const _k1fs_mt_ctx_t *)v;
    vfft_k1fs_execute(c->p, VFFT_FORWARD, c->ip ? c->zo : c->zi, c->zo);
}
//! Restores the input of an in-place candidate.
static void _k1fs_mt_reseed(void *v) { _k1fs_mt_rst_t *r = (_k1fs_mt_rst_t *)v; memcpy(r->dst, r->src, r->nb); }
/*! Reads a chain of radices that is written like 8.8.4. Returns the number of radices, or 0
 *  when the text is malformed. */
static int _k1fs_parse_chain(const char *v, int *out)
{
    int n = 0;
    while (v && *v && n < 8)
    {
        char *end;
        const long r = strtol(v, &end, 10);
        if (end == v || r < 2) return 0;
        out[n++] = (int)r;
        v = (*end == '.') ? end + 1 : end;
        if (*end && *end != '.') return 0;
    }
    return n;
}
//! Writes the column chain of a four-step in form 1 as text; 0 for a four-step in form 0.
static void _k1fs_chain_str(const vfft_k1fs_plan_t *p, char *b, size_t n)
{
    int k, off = 0;
    if (!p || p->form != 1) { snprintf(b, n, "0"); return; }
    for (k = 0; k < p->sbnst && off < (int)n - 4; k++)
        off += snprintf(b + off, n - (size_t)off, "%s%d", k ? "." : "", p->sbR[k]);
}
/*!
 * @brief Reads which form a four-step of natural order has on one thread.
 *
 * For natural order a four-step has two forms (il/rank1/k1_fourstep.h). In form 0, a
 * transpose pass puts the output in natural order. Form 1, the super-band form, has no
 * transpose pass and a column chain of its own, which has to be chosen. The planner writes
 * that chain on the one-thread row of the request's placement (il_sb), beside the form.
 * VFFT_K1_FSSB names a chain for an experiment, and wins.
 *
 * @param W      the wisdom store
 * @param N      the length
 * @param ip     1 for the in-place row
 * @param il_kv  the form that the caller read from the row
 * @param chain  receives the chain of form 1
 * @param form   receives 0 or 1
 * @return the number of radices in chain; 0 for form 0
 */
static int _k1fs_row_sb(struct vfft_wisdom_s *W, int N, int ip, int il_kv, int *chain, int *form)
{
    const char *e = vfft_dev_switch("VFFT_K1_FSSB");
    *form = 0;
    if (e && *e) { const int n = _k1fs_parse_chain(e, chain); if (n >= 2) { *form = 1; return n; } }
    if (il_kv == 1 && W && !W->vw2_off_oop)
    {
        const vw2_rec_t *r = vw2__oop_k1_scan_pl(&W->vw2, N, VW2_LAY_IL, 0, ip ? VW2_PL_IP : VW2_PL_OOP, 1);
        const char *v = r ? vw2_rec_get(r, "il_sb") : NULL;
        if (v) { const int n = _k1fs_parse_chain(v, chain); if (n >= 2) { *form = 1; return n; } }
    }
    return 0;
}
/*!
 * @brief Builds the four-step that a row names, with its child plan from that row.
 *
 * A four-step of length N = N1 x N2 runs a 2D plan of N1 x N2 as its child, and that child
 * was measured like any plan. Its choices are stored on the row of the four-step itself and
 * not in rows of their own, so that a four-step replays whole from one row. The build fills
 * a private store from the row and plans the child in it. A row without its child (the row
 * at T before its split was measured, or a split that the environment names) builds on an
 * empty private store, and the child is measured into it.
 *
 * The split is the one that the row names: the split measured at T where the row at T holds
 * one, else the row's two factors. When a stored child could not be rebuilt and was
 * measured, that is printed, and the completed child goes back on the row. It is printed
 * only when something was in fact measured: a child whose store changed for another reason
 * (a row in an older format, completed) is written back without a message.
 *
 * @param W    the wisdom store
 * @param cfg  the request
 * @param N    the length
 * @param scr  1 for scrambled order
 * @param ip   1 for an in-place plan
 * @param ke   the row, decoded
 * @return the plan, or NULL when the split does not build
 */
static vfft_k1fs_plan_t *_k1fs_replay(struct vfft_wisdom_s *W, const vfft_cfg_t *cfg, int N, int scr, int ip,
                                      const vfft_oop_il_entry_t *ke)
{
    const int T = _vfft_plan_threads(cfg);
    const vw2_rec_t *r = (W && !W->vw2_off_oop)
                             ? vw2__oop_k1_scan_pl(&W->vw2, N, VW2_LAY_IL, scr, ip ? VW2_PL_IP : VW2_PL_OOP, T)
                             : NULL;
    int pn1 = ke->il_R1, pn2 = ke->il_R2, sbc[8], sbn = 0, form = 0, grew = 0;
    const int pinned = _k1fs_pin(N, &pn1, &pn2);
    const int child = !pinned && _k1fs_row_has_child(r);
    long races0, scopes0;
    vfft_k1fs_plan_t *fp;
    //! The row at T holds a split and a form of its own, measured at T, with their child.
    if (!pinned && T > 1 && child && vw2_rec_get(r, "il_mt"))
    {
        const int v = vw2__oop_geti(r, "il_mt", 0);
        const char *sv = vw2_rec_get(r, "il_mtsb");
        if (v >= 4 && N % v == 0) { pn1 = v; pn2 = N / v; }
        if (sv && strcmp(sv, "0") != 0)
        {
            sbn = _k1fs_parse_chain(sv, sbc);
            form = sbn >= 2;
            if (!form) sbn = 0;
        }
    }
    else if (!scr)
        sbn = _k1fs_row_sb(W, N, ip, ke->il_kv, sbc, &form);
    /* Whether the child measures is read from two counters, taken before the build: every race
     * counts (common/support/race.h), and every outermost reading of the clock enters a
     * measurement scope (common/support/race_scope.h). */
    races0 = _vfft_create_race_count;
    scopes0 = vfft_measure_scopes();
    fp = _k1fs_build_own(N, pn1, pn2, scr, cfg, ip, T, form, sbc, sbn, child ? r : NULL, &grew);
    if (fp && grew)
    {
        if (_vfft_create_race_count != races0 || vfft_measure_scopes() != scopes0)
            fprintf(stderr, "vfft: the four-step's banked child at N=%d (%dx%d) did not replay -- it raced in the plan's "
                            "private store (the row's fs_ tokens are incomplete)\n", N, pn1, pn2);
        /* The completed child goes back on the row, so that the next create does not measure
         * again. The row is rewritten: r does not point to it after this. */
        if (r && W && !W->vw2_off_oop && _k1fs_row_put_child(&W->vw2, r, fp->own, fp->N1, fp->N2, ip, T) == VW2_OK)
            _vw2_persist(W, cfg);
    }
    if (fp && getenv("VFFT_NAT_LOG"))
        fprintf(stderr, "[k1fs] N=%d: replay FOUR-STEP %dx%d form=%d src=%s (%s, T=%d)\n", N, fp->N1, fp->N2, fp->form,
                pinned ? "pin" : child ? "wisdom" : "wisdom, child raced", ip ? "ip" : "oop", T);
    return fp;
}
/*! Tells whether a one-thread row that names a four-step lacks its child plan. Such a row is
 *  stale, and the length is measured again. A row at T gets its child from the race of
 *  splits at T (_k1fs_mt_replay_or_race). */
static int _k1fs_row_stale(struct vfft_wisdom_s *W, int N, int scr, int ip, int T, const vfft_oop_il_entry_t *ke)
{
    return ke && ke->k1_il_route == VFFT_K1_IL_FS && T == 1 && W && !W->vw2_off_oop &&
           !_k1fs_row_has_child(vw2__oop_k1_scan_pl(&W->vw2, N, VW2_LAY_IL, scr, ip ? VW2_PL_IP : VW2_PL_OOP, 1));
}
/*!
 * @brief Measures the splits of a four-step at T threads and returns the fastest as a plan.
 *
 * The split that wins on one thread is often not the one that wins on several: each split
 * has another 2D child plan, and the children do not use the threads equally well. So a
 * four-step for T threads measures every split at T, each with its child created at T. For
 * natural order, each split is measured in form 0, and in form 1 with every chain that the
 * race offers. The children of all candidates are planned in one private store, which the
 * winner keeps: its child is there.
 *
 * The 1D complex create calls it, and so does the create of a real transform whose inner
 * transform is a four-step (il/real/zr2c_build.h).
 *
 * @param p    a plan that exists at T already, or NULL. It is the candidate of its own split
 *             and form, and the plan on which the number of runs in a sample is timed.
 * @param mS   the private store for the children. The function takes it: the winner keeps
 *             it, or it is freed.
 * @param W    the caller's store; with VFFT_HIGHN_PLAN=borrow its 1D rows are copied in
 * @param cfg  the request
 * @param N    the length
 * @param scr  1 for scrambled order
 * @param ip   1 to measure in place
 * @param T    the thread count
 * @return the winner: p, or a new plan that owns mS. Every other candidate is destroyed, and
 *         p too when it lost. NULL when nothing could be measured: p is then untouched, and
 *         mS is freed.
 */
static vfft_k1fs_plan_t *_k1fs_mt_split_race(vfft_k1fs_plan_t *p, struct vfft_wisdom_s *mS,
                                             const struct vfft_wisdom_s *W, const vfft_cfg_t *cfg, int N, int scr,
                                             int ip, int T)
{
    const size_t nb = (size_t)2 * N * sizeof(vfft_real);
    vfft_real *zi = (vfft_real *)vfft_aligned_alloc(nb);
    vfft_real *zo = (vfft_real *)vfft_aligned_alloc(nb);
    vfft_cfg_t mcfg = *cfg;
    vfft_k1fs_plan_t *cand[VFFT_RACE_MAX_ARMS], *win;
    _k1fs_mt_ctx_t cx[VFFT_RACE_MAX_ARMS];
    vfft_race_arm_t arms[VFFT_RACE_MAX_ARMS];
    char names[VFFT_RACE_MAX_ARMS][40];
    double tns[VFFT_RACE_MAX_ARMS];
    _k1fs_mt_rst_t rs;
    int n1[8], n2[8], ns, na = 0, best = 0, reps, a, i;
    size_t k;
    if (!zi || !zo || !mS)
    {
        vfft_aligned_free(zi); vfft_aligned_free(zo);
        _vfft_wisdom_free((vfft_wisdom *)mS);
        return NULL;
    }
    ns = vfft_k1fs_splits(N, n1, n2, 8);
    mcfg.wisdom = (vfft_wisdom *)mS;
    mcfg.wisdom_write = 0;
    mcfg.recalibrate = 0;
    for (k = 0; k < 2 * (size_t)N; k++) zi[k] = 1.0 + 1e-6 * (double)(k & 1023);
    /* The row transforms of the candidates: with VFFT_HIGHN_PLAN=borrow, the caller's 1D rows
     * of length N2 are copied in. Without it, the rows that the one-thread child left in mS for
     * its row plan serve them (_k1fs_child_row_store). */
    for (i = 0; i < ns; i++)
    {
        if (vfft_policy_highn_borrow() && W) _k1fs_borrow_rows(mS, W, n2[i]);
    }
    _vfft_pool_arm(T);
    for (i = 0; i < ns && na < VFFT_RACE_MAX_ARMS; i++)
    {
        int ch[24][8], cl[24], nch = 0, c;
        //! Form 0. The plan that exists is the candidate of its own split and form.
        cand[na] = (p && n1[i] == p->N1 && p->form == 0) ? p
                 : vfft_k1fs_create(N, n1[i], n2[i], scr, mS, &mcfg, ip, T, 0, NULL, 0);
        if (cand[na])
        {
            cx[na].p = cand[na]; cx[na].zi = zi; cx[na].zo = zo; cx[na].ip = ip;
            snprintf(names[na], sizeof names[na], "%dx%d", n1[i], n2[i]);
            arms[na].name = names[na]; arms[na].run = _k1fs_mt_arm_run; arms[na].ctx = &cx[na];
            na++;
        }
        /* Form 1, for natural order, where the plane is larger than the last-level cache: one
         * candidate for each column chain. */
        if (scr || !_k1fs_sb_admit(N, n2[i])) continue;
        nch = _k1fs_sb_chains(n1[i], ch, cl, 24, 1);
        for (c = 0; c < nch && na < VFFT_RACE_MAX_ARMS; c++)
        {
            char cs[48];
            int q, off = 0, same = 0;
            for (q = 0; q < cl[c] && off < (int)sizeof cs - 4; q++)
                off += snprintf(cs + off, sizeof cs - (size_t)off, "%s%d", q ? "." : "", ch[c][q]);
            if (p && n1[i] == p->N1 && p->form == 1 && p->sbnst == cl[c] && memcmp(p->sbR, ch[c], (size_t)cl[c] * sizeof(int)) == 0)
                same = 1;
            cand[na] = same ? p : vfft_k1fs_create(N, n1[i], n2[i], 0, mS, &mcfg, ip, T, 1, ch[c], cl[c]);
            if (!cand[na]) continue;
            cx[na].p = cand[na]; cx[na].zi = zi; cx[na].zo = zo; cx[na].ip = ip;
            snprintf(names[na], sizeof names[na], "%dx%d/%s", n1[i], n2[i], cs);
            arms[na].name = names[na]; arms[na].run = _k1fs_mt_arm_run; arms[na].ctx = &cx[na];
            na++;
        }
    }
    if (na == 0)
    {
        vfft_aligned_free(zi); vfft_aligned_free(zo);
        _vfft_wisdom_free((vfft_wisdom *)mS);
        return NULL;
    }
    /* The runs in a sample: about 20 ms of them, from one timed run of the plan that exists,
     * or of the first candidate. */
    {
        const vfft_k1fs_plan_t *tp = p ? p : cx[0].p;
        double t0;
        if (ip) memcpy(zo, zi, nb);
        vfft_k1fs_execute(tp, VFFT_FORWARD, ip ? zo : zi, zo);
        if (ip) memcpy(zo, zi, nb);
        t0 = vfft_now_ns(); vfft_k1fs_execute(tp, VFFT_FORWARD, ip ? zo : zi, zo); t0 = vfft_now_ns() - t0;
        reps = (int)(20e6 / (t0 > 1.0 ? t0 : 1.0));
        if (reps < 2) reps = 2;
        if (reps > 64) reps = 64;
    }
    rs.dst = zo; rs.src = zi; rs.nb = nb;
    {
        //! Threaded candidates: no pause before the race.
        const vfft_race_proto_t proto = { 3, reps, VFFT_RACE_MIN, 1, 2, ip ? _k1fs_mt_reseed : NULL, ip ? &rs : NULL, 0 };
        vfft_race_run(&proto, arms, na, tns);
    }
    for (a = 1; a < na; a++) if (tns[a] < tns[best]) best = a;
    win = cx[best].p;
    //! The winner keeps the store of the race: its child plan is there.
    if (win != p)
    {
        win->own = mS;
        mS = NULL;
    }
    _vfft_wisdom_free((vfft_wisdom *)mS);
    for (a = 0; a < na; a++) if (cand[a] && cand[a] != win && cand[a] != p) vfft_k1fs_destroy(cand[a]);
    if (p != win) vfft_k1fs_destroy(p);
    if (getenv("VFFT_NAT_LOG"))
    {
        fprintf(stderr, "[k1fs-mt] N=%d T=%d %s%s: split race", N, T, scr ? "scr" : "nat", ip ? " ip" : "");
        for (a = 0; a < na; a++) fprintf(stderr, " %s=%.0f", arms[a].name, tns[a]);
        fprintf(stderr, " -> %s\n", arms[best].name);
    }
    vfft_aligned_free(zi); vfft_aligned_free(zo);
    return win;
}

//! How many candidates of each engine enter the final of the race at T threads.
#define VFFT_K1T_FINAL 3
//! One candidate of the race at T threads.
typedef struct
{
    vfft_il_cand_t c;     //!< the engine and its factorization, as the planner describes a candidate
    /*! Its threaded form at T. ZTURN-T and the flat chain: 0 serial, 1 blocks, 2 tiles. ZCP and FCP:
     *  0 one thread, 1 all of them. */
    int mt;
    size_t tw;            //!< the tile width of the form in tiles
    double ns;            //!< the time of one run at T in that form, in nanoseconds
    _il_dp_built_t b;     //!< the built plan
    vfft_k1fs_plan_t *fs; //!< a four-step at T; it owns its private store
    /*! The prime engine, built for T threads: its own race at T chose its method, inner transform
     *  and form (_ilprime_create_banked). */
    vfft_ilprime_plan_t *ilp;
    //! The buffers of the race, and 1 when it runs in place.
    const vfft_real *zi;
    vfft_real *zo;
    int ip;
} _k1t_arm_t;
//! Runs the candidate once, forward, in its threaded form where it has one.
static void _k1t_arm_run(void *v)
{
    _k1t_arm_t *a = (_k1t_arm_t *)v;
    const vfft_real *in = a->ip ? a->zo : a->zi;
    if (a->fs) { vfft_k1fs_execute(a->fs, VFFT_FORWARD, in, a->zo); return; }
    if (a->ilp)
    {
        if (!(a->ilp->mt > 0 && vfft_ilprime_execute_mt(a->ilp, in, a->zo, 0)))
            vfft_ilprime_execute_fwd(a->ilp, in, a->zo);
        return;
    }
    if (a->b.ztt && a->b.ztt->mt > 0 && vfft_ztt_execute_mt(a->b.ztt, in, a->zo, 0)) return;
    if (a->b.ifd && a->b.ifd->mt > 0 && vfft_ilfd_execute_mt(a->b.ifd, in, a->zo, 0)) return;
    (void)_il_dp_exec_io(&a->c, &a->b, in, a->zo, 0);
}
//! Destroys the plan of a candidate.
static void _k1t_arm_free(_k1t_arm_t *a)
{
    if (a->fs) vfft_k1fs_destroy(a->fs);
    else if (a->ilp)
    {
        //! The result that its race at T kept (_ilpr_tv) goes with it.
        if (_ilpr_tv.p == a->ilp)
            _ilpr_tv_clear();
        vfft_ilprime_destroy(a->ilp);
    }
    else _il_dp_free(&a->b);
    a->fs = NULL;
    a->ilp = NULL;
    memset(&a->b, 0, sizeof a->b);
}
/*! Times the two ZCP plans of one shape against each other: the candidate's, on one thread, and
 *  `all`, on T. Returns 1 when the threads are faster. */
static int _k1t_zcp_threads(const _k1t_arm_t *a, vfft_zcp_plan_t *all, int N)
{
    _k1t_arm_t one = *a, many = *a;
    const vfft_race_arm_t arms[2] = { { "one thread", _k1t_arm_run, &one }, { "all threads", _k1t_arm_run, &many } };
    _k1fs_mt_rst_t rs;
    double ns[2], t;
    int reps;
    many.b.zcp = all;
    rs.dst = a->zo; rs.src = a->zi; rs.nb = (size_t)2 * N * sizeof(vfft_real);
    if (a->ip) memcpy(a->zo, a->zi, rs.nb);
    _k1t_arm_run(&one);
    t = vfft_now_ns();
    _k1t_arm_run(&one);
    t = vfft_now_ns() - t;
    reps = (int)(VFFT_IL_DP_HEAT_SAMPLE_NS / (t > 1.0 ? t : 1.0));
    if (reps < 2) reps = 2;
    if (reps > 1 << 16) reps = 1 << 16;
    {
        //! One of the two is threaded: no pause before the race.
        const vfft_race_proto_t proto = { 5, reps, VFFT_RACE_MEDIAN, 1, 2, a->ip ? _k1fs_mt_reseed : NULL,
                                          a->ip ? &rs : NULL, 0 };
        vfft_race_run(&proto, arms, 2, ns);
    }
    return ns[1] < ns[0];
}
/*!
 * @brief Builds a candidate in the placement of the request and gives it its threaded form.
 *
 * It is called twice for a candidate. The first call measures the candidate's own threaded
 * forms and keeps the fastest in a->mt and a->tw. The plan is then destroyed, so that the
 * plans of all candidates are never held at once. The second call, for the final, builds the
 * plan again in the form that was kept, and measures nothing.
 *
 * @param a     the candidate
 * @param N     the length
 * @param T     the thread count
 * @param ip    1 for an in-place plan
 * @param zi    the input buffer
 * @param zo    the output buffer
 * @param race  1 measures the threaded forms; 0 applies a->mt and a->tw
 * @return 1, or 0 when the candidate does not build
 */
static int _k1t_build(_k1t_arm_t *a, int N, int T, int ip, vfft_real *zi, vfft_real *zo, int race)
{
    const size_t nb = (size_t)2 * N * sizeof(vfft_real);
    memset(&a->b, 0, sizeof a->b);
    if (_il_dp_build(N, &a->c, &a->b, ip) != 0)
        return 0;
    if (a->b.ztt)
    {
        vfft_ztt_plan_t *p = a->b.ztt;
        //! The tile widths to measure, chosen as in _ztt_mt_replay_or_race.
        if (race)
        {
            size_t cands[VFFT_ZTT_MAX_NF + 1], tw = 0;
            int nc = vfft_ztt_mt_tile_cands(p, cands, VFFT_ZTT_MAX_NF), q, have = 0;
            for (q = 0; q < nc; q++)
                have |= (cands[q] == p->tile);
            if (p->tile && !have && (size_t)N / p->tile >= 2)
                cands[nc++] = p->tile;
            if (ip)
            {
                memcpy(zo, zi, nb);
                vfft_ztt_mt_race(p, T, zo, zo, NULL, cands, nc, &tw);
            }
            else
                vfft_ztt_mt_race(p, T, zi, zo, NULL, cands, nc, &tw);
            a->mt = p->mt;
            a->tw = tw;
        }
        else
        {
            if (a->mt == 2 && a->tw > 0 && !vfft_ztt_set_tile(p, a->tw))
                a->mt = 0;
            if (!vfft_ztt_mt_bind(p, T, a->mt))
                p->mt = 0;
        }
    }
    else if (a->b.ifd)
    {
        vfft_ilfd_plan_t *p = a->b.ifd;
        //! Measured out of place: an in-place plan runs the same passes (_ilfd_mt_replay_or_race).
        if (race)
        {
            int mt_tw = 0;
            vfft_ilfd_mt_race(p, T, p->tw, zi, zo, &mt_tw);
            p->mt_tw = mt_tw;
            a->mt = p->mt;
            a->tw = (size_t)mt_tw;
        }
        else
        {
            p->mt = a->mt;
            p->mt_t = T;
            p->mt_tw = (int)a->tw;
            if (a->mt == 2 && a->tw > 0 && !vfft_ilfd_apply_tw(p, (int)a->tw))
                p->mt = 0;
            if (p->mt > 0 && !vfft_ilfd_mt_bind(p, T))
                p->mt = 0;
        }
    }
    else if (a->b.zcp)
    {
        //! A plan of its own for each: on one thread, and on T where the shape can thread.
        vfft_zcp_plan_t *all = race || a->mt ? vfft_zcp_plan_create(N, &a->c.il_zc, T, ip) : NULL;
        if (race)
            a->mt = all && _k1t_zcp_threads(a, all, N);
        if (all && a->mt)
        {
            vfft_zcp_plan_destroy(a->b.zcp);
            a->b.zcp = all;
        }
        else
        {
            vfft_zcp_plan_destroy(all);
            a->mt = 0;
        }
    }
    else
        a->mt = a->b.fcp && a->c.il_T > 1; //! a candidate of FCP is for one thread or for all from the start
    return 1;
}
/*! Checks a candidate at T: its forward transform of the planner's input against the planner's
 *  reference spectrum, within the planner's tolerance. The planner checked the serial run of
 *  the candidate; a threaded form is other code. Returns 1 when it passes. */
static int _k1t_gate(_k1t_arm_t *a, int N, const vfft_real *zorig, const vfft_real *zref, double scale)
{
    const size_t nb = (size_t)2 * N * sizeof(vfft_real);
    double worst = 0.0;
    long k;
    memcpy(a->ip ? a->zo : (vfft_real *)a->zi, zorig, nb);
    _k1t_arm_run(a);
    for (k = 0; k < 2 * (long)N; k += 2)
    {
        const double d = fabs(a->zo[k] - zref[k]) + fabs(a->zo[k + 1] - zref[k + 1]);
        if (!(d < 1e300)) return 0;
        if (d > worst) worst = d;
    }
    return worst / scale <= VFFT_IL_DP_GATE_TOL;
}
/*! The time of one run of a candidate at T, in the form that it holds: the median of 5 samples
 *  of at least 2 ms each. Threaded candidates are timed without a pause. */
static double _k1t_time(_k1t_arm_t *a)
{
    double t[5], t0, one;
    int s, k, reps, i, j;
    _k1t_arm_run(a);
    _k1t_arm_run(a);
    t0 = vfft_now_ns();
    _k1t_arm_run(a);
    one = vfft_now_ns() - t0;
    reps = (int)(VFFT_IL_DP_HEAT_SAMPLE_NS / (one > 1.0 ? one : 1.0));
    if (reps < 2) reps = 2;
    if (reps > 1 << 16) reps = 1 << 16;
    for (s = 0; s < 5; s++)
    {
        t0 = vfft_now_ns();
        for (k = 0; k < reps; k++)
            _k1t_arm_run(a);
        t[s] = (vfft_now_ns() - t0) / reps;
    }
    for (i = 1; i < 5; i++)
        for (j = i; j > 0 && t[j] < t[j - 1]; j--) { const double x = t[j]; t[j] = t[j - 1]; t[j - 1] = x; }
    return t[2];
}
/*!
 * @brief Makes the whole choice of a 1D complex plan again at T threads, and records it.
 *
 * Why the one-thread choice is not kept. The plan that wins on one thread is often not the
 * plan that wins on several. Two candidates that are level on one thread can be far apart at
 * T: one engine has a threaded form and the other has none, or one chain of an engine shares
 * its work among the threads better than another. A candidate that makes fewer passes over
 * memory, or works in less of it, can lose on one thread and win on several. So a create for
 * T threads that finds no row at T does not copy the one-thread row and measure only the
 * threaded forms of its engine. It measures the candidates at T:
 * @verbatim
 *   1. The candidates come from the planner's one-thread race of this length: every
 *      candidate of an engine that has threaded forms, and the best of each engine that has
 *      none. The one-thread rank removes no candidate that can use the threads. FCP runs in
 *      another form on several threads, and its chains for it are searched here, at T.
 *   2. Each is built and measures its own threaded forms at T: ZTURN-T and the flat chain as
 *      serial, blocks, and tiles at every width; ZCP on one thread and on all; the four-step over
 *      all of its splits, on a private store. A three-stage chain, a pair and a one-kernel transform run as they do
 *      on one thread. Each is checked against the planner's reference, and timed in its
 *      fastest form.
 *   3. The fastest VFFT_K1T_FINAL of each engine meet in a final at T.
 *   4. The winner is recorded as the row at T, with its threaded form. A winner that runs
 *      serially records nothing: the one-thread row then serves at T, as it would without
 *      this race, and the plans that do not thread are not reshuffled by its noise.
 * @endverbatim
 * The prime engine takes part for one class of lengths only (the head of the function).
 * Elsewhere it makes its own choice at T (_ilprime_create_banked).
 *
 * @param W    the wisdom store
 * @param cfg  the request
 * @param N    the length
 * @param T    the thread count
 * @return 1 when the row at T was recorded; 0 when it was not, and the caller copies the
 *         one-thread row; -1 when out of memory
 */
static int _k1_il_t_race(struct vfft_wisdom_s *W, const vfft_cfg_t *cfg, int N, int T)
{
    const int ip = (cfg->placement == VFFT_INPLACE);
    vfft_il_dp_context_t *ctx = &_k1_il_dp_ctx;
    const size_t nb = (size_t)2 * N * sizeof(vfft_real);
    vfft_il_cand_t *list = NULL;
    _k1t_arm_t *cand = NULL, fin[4 * VFFT_K1T_FINAL + 4], *win = NULL;
    vfft_race_arm_t arms[4 * VFFT_K1T_FINAL + 4];
    double ns[4 * VFFT_K1T_FINAL + 4], scale;
    vfft_real *zorig = NULL, *zref = NULL, *zi = NULL, *zo = NULL;
    int nl, nl2, room, nc = 0, nfin = 0, i, j, threads = 0, best = 0, rc = 0, verbose = getenv("VFFT_NAT_LOG") != NULL;
    int have_prime = 0;
    /* One class of lengths with a large prime factor takes part with two candidates of its
     * own: a composite that the four-step serves at T and not on one thread (the lengths from
     * VFFT_K1FS_PRIME_MIN_N to VFFT_K1FS_MIN_N, vfft_k1fs_prime_t_only). Its four-step, over
     * all splits at T, and its prime engine at T are measured against the threaded forms of
     * the one-thread candidates. Every other length of the prime engine keeps its own choice
     * at T: the race of splits above VFFT_K1FS_MIN_N, and the prime engine's own race at T
     * for a prime. In the float library, which has no four-step there, it is the lengths where FCP
     * and the prime engine both take part: they are measured against each other at T. */
    const int primeT = vfft_policy_prime_at_T(N, T);
    if (T < 2 || !W || W->vw2_off_oop || (vfft_policy_prime_cell(N) && !primeT))
        return 0;
    //! A replay races nothing: the row at T was not written.
    if (vfft_replay_refuse("the 1D row c2c n=%d ord=nat pl=%s T=%d: no row holds it, and the create would race the "
                           "threaded forms at T (_k1_il_t_race)", N, ip ? "ip" : "oop", T))
        return -1;
    //! Step 1. The one-thread ranking: left by the last race of this length, or raced now.
    if (!(_k1_il_dp_ctx_ready && ctx->fam_N[0] == N && ctx->fam_ip[0] == ip && ctx->fam_role[0] == 0 && ctx->fam_n[0] > 0))
    {
        const int r = _k1_il_plan_race_ex(W, cfg, N, 0);
        if (r < 0) return -1;
        if (!primeT && (r == 0 || !(ctx->fam_N[0] == N && ctx->fam_ip[0] == ip && ctx->fam_role[0] == 0 && ctx->fam_n[0] > 0)))
            return 0;
    }
    //! That class goes on with an empty ranking too: its own two candidates are measured.
    nl = (_k1_il_dp_ctx_ready && ctx->fam_N[0] == N && ctx->fam_ip[0] == ip && ctx->fam_role[0] == 0) ? ctx->fam_n[0] : 0;
    for (i = 0; i < nl; i++)
        threads |= (ctx->fam[0][i].route == VFFT_K1_IL_ZTT || ctx->fam[0][i].route == VFFT_K1_IL_FLAT ||
                    ctx->fam[0][i].route == VFFT_K1_IL_FS ||
                    (ctx->fam[0][i].route == VFFT_K1_IL_ZCP && vfft_zcp_plan_legal(N, &ctx->fam[0][i].il_zc, T)));
    /* That class adds its two: the four-step and the prime engine. At a length of FCP the search at T
     * adds its finalists. */
    room = nl + (primeT ? 2 : 0) + (vfft_fcp_serves(N) ? VFFT_IL_DP_FAM_MAX : 0);
    if (primeT || vfft_fcp_serves(N))
        threads = 1;
    if (!threads)
        return 0;                //! no candidate has a threaded form: the one-thread row serves at T
    /* The candidates, and the planner's input and reference spectrum, are copied now: the
     * creates below use the planner's work area and overwrite them. */
    if (ctx->ref_N != N && _il_dp_ref_build(ctx, N) != 0)
        return 0;
    scale = ctx->ref_scale;
    nl2 = 0;
    list = (vfft_il_cand_t *)vfft_plain_calloc((size_t)room, sizeof *list);
    cand = (_k1t_arm_t *)vfft_plain_calloc((size_t)room, sizeof *cand);
    zorig = (vfft_real *)vfft_aligned_alloc(nb);
    zref = (vfft_real *)vfft_aligned_alloc(nb);
    zi = (vfft_real *)vfft_aligned_alloc(nb);
    zo = (vfft_real *)vfft_aligned_alloc(nb);
    if (!list || !cand || !zorig || !zref || !zi || !zo)
    {
        _vfft_warn("vfft_create: interleaved C2C N=%d: out of memory (measuring on %d threads needs %.1f MB)", N, T,
                   4.0 * (double)nb / 1048576.0);
        rc = -1;
        goto out;
    }
    memcpy(list, ctx->fam[0], (size_t)nl * sizeof *list);
    nl2 = nl;
    //! The two added candidates: the four-step, over all of its splits, and the prime engine.
    if (primeT)
    {
        if (vfft_k1fs_prime_t_only(N, T)) list[nl2++].route = VFFT_K1_IL_FS;
        list[nl2++].route = VFFT_K1_IL_PRIME;
    }
    memcpy(zorig, ctx->z_orig, nb);
    memcpy(zref, ctx->z_ref, nb);
    memcpy(zi, zorig, nb);
    _vfft_pool_arm(T);
    if (vfft_fcp_serves(N))
    {
        ctx->inplace = ip; //! the work area may have served the other placement since
        nl2 += _il_dp_fcp_search(ctx, N, T, list + nl2, room - nl2, getenv("VFFT_IL_DP_VERBOSE") != NULL);
    }
    /* Step 2. Each candidate takes its fastest threaded form at T, and is checked and timed.
     * The four-step is one candidate, measured over all of its splits. */
    for (i = 0; i < nl2; i++)
    {
        _k1t_arm_t *a = &cand[nc];
        a->c = list[i];
        a->zi = zi;
        a->zo = zo;
        a->ip = ip;
        /* The prime engine, for the class above only: built for T threads, once. Its own race
         * at T settles its method, its inner transform and its threaded form. */
        if (list[i].route == VFFT_K1_IL_PRIME)
        {
            if (!primeT || have_prime) continue;
            have_prime = 1;
            /* The one-thread race of this create has built it for T threads already
             * (_k1_il_plan_race_ex keeps it): taken over, so that it is not measured twice. */
            if (_k1pr_ctx.plan && _k1pr_ctx.N == N)
            {
                a->ilp = _k1pr_ctx.plan;
                _k1pr_ctx.plan = NULL;
                _k1pr_ctx.N = 0;
            }
            else
                a->ilp = _ilprime_create_banked(W, cfg, N, NULL, T);
            if (!a->ilp) continue;
        }
        else if (list[i].route == VFFT_K1_IL_FS)
        {
            struct vfft_wisdom_s *mS = _k1fs_store_new();
            vfft_cfg_t fscfg = *cfg;
            if (!mS) continue;
            fscfg.wisdom = (vfft_wisdom *)mS;
            fscfg.wisdom_write = 0;
            fscfg.recalibrate = 0;
            fscfg.nthreads = 1;
            _k1_il_fs_warm_t(mS, W, &fscfg, N, T); //! the row transforms of the splits, created before the race
            a->fs = _k1fs_mt_split_race(NULL, mS, W, cfg, N, 0, ip, T);
            if (!a->fs) continue;
        }
        else if (!_k1t_build(a, N, T, ip, zi, zo, 1))
            continue;
        memcpy(zi, zorig, nb);
        if (!_k1t_gate(a, N, zorig, zref, scale))
        {
            if (verbose) fprintf(stderr, "[k1-T] N=%d T=%d: candidate %d (route %d) FAILS the gate at T -- dropped\n",
                                 N, T, i, list[i].route);
            _k1t_arm_free(a);
            continue;
        }
        memcpy(zi, zorig, nb);
        a->ns = _k1t_time(a);
        if (!a->fs && !a->ilp)
            _k1t_arm_free(a); //! freed here and built again for the final; a four-step and a prime engine stay built
        nc++;
    }
    //! Step 3. The fastest VFFT_K1T_FINAL of each engine, by their times at T, meet in a final.
    {
        int used[2 * VFFT_IL_DP_FAM_MAX + 2]; //! the ranking, the two added candidates, the finalists of FCP
        memset(used, 0, sizeof used);
        for (j = 0; j < nc && nfin < (int)(sizeof fin / sizeof fin[0]); j++)
        {
            int k, bi = -1, r;
            for (k = 0; k < nc; k++)
                if (!used[k] && (bi < 0 || cand[k].ns < cand[bi].ns))
                    bi = k;
            if (bi < 0) break;
            used[bi] = 1;
            r = cand[bi].c.route;
            for (k = 0, i = 0; k < nfin; k++) i += (fin[k].c.route == r);
            if (i >= VFFT_K1T_FINAL)
            {
                if (cand[bi].fs || cand[bi].ilp) _k1t_arm_free(&cand[bi]);
                continue;
            }
            fin[nfin] = cand[bi];
            memset(&cand[bi].b, 0, sizeof cand[bi].b);
            cand[bi].fs = NULL; //! moved into the final
            cand[bi].ilp = NULL;
            if (!fin[nfin].fs && !fin[nfin].ilp && !_k1t_build(&fin[nfin], N, T, ip, zi, zo, 0))
                continue;
            nfin++;
        }
        //! A four-step or a prime engine that did not reach the final is destroyed.
        for (j = 0; j < nc; j++)
            if (cand[j].fs || cand[j].ilp) _k1t_arm_free(&cand[j]);
    }
    if (nfin == 0)
        goto out;
    for (j = 0; j < nfin; j++)
    {
        arms[j].name = "k1-T";
        arms[j].run = _k1t_arm_run;
        arms[j].ctx = &fin[j];
    }
    {
        _k1fs_mt_rst_t rs;
        double t0, one;
        int reps;
        memcpy(zi, zorig, nb);
        if (ip) memcpy(zo, zorig, nb);
        _k1t_arm_run(&fin[0]);
        t0 = vfft_now_ns();
        _k1t_arm_run(&fin[0]);
        one = vfft_now_ns() - t0;
        reps = (int)(VFFT_IL_DP_HEAT_SAMPLE_NS / (one > 1.0 ? one : 1.0));
        if (reps < VFFT_IL_DP_HEAT_MIN_REPS) reps = VFFT_IL_DP_HEAT_MIN_REPS;
        if (reps > 1 << 16) reps = 1 << 16;
        rs.dst = zo; rs.src = zorig; rs.nb = nb;
        {
            const vfft_race_proto_t proto = { 7, reps, VFFT_RACE_MEDIAN, 1, 2, ip ? _k1fs_mt_reseed : NULL,
                                              ip ? &rs : NULL, 0 }; //! threaded candidates: no pause before the race
            vfft_race_run(&proto, arms, nfin, ns);
        }
    }
    for (j = 1; j < nfin; j++)
        if (ns[j] < ns[best]) best = j;
    win = &fin[best];
    if (verbose)
    {
        char s[96];
        fprintf(stderr, "[k1-T] N=%d T=%d %s: %d candidate(s) timed at T, final", N, T, ip ? "ip" : "oop", nc);
        for (j = 0; j < nfin; j++)
        {
            if (fin[j].fs) snprintf(s, sizeof s, "fs %dx%d%s", fin[j].fs->N1, fin[j].fs->N2, fin[j].fs->form ? "/sb" : "");
            else if (fin[j].ilp) snprintf(s, sizeof s, "prime %s M=%d", vfft_ilprime_name[fin[j].ilp->method], fin[j].ilp->M);
            else _il_dp_cand_str(&fin[j].c, s, sizeof s);
            fprintf(stderr, " | %s mt%d=%.0f", s, fin[j].fs ? 0 : fin[j].mt, ns[j]);
        }
        fprintf(stderr, " -> %d\n", best);
    }
    /* Step 4. The winner on the row at T, when it runs threaded. A prime engine that wins
     * records its engine on the row here. Its plan is kept for the create that follows
     * (_k1pr_ctx), which writes the rest of its choice at T (_ilpr_mt_replay_or_race). */
    if (win->fs || win->ilp || win->mt > 0)
    {
        vfft_oop_il_entry_t e;
        const vw2_rec_t *r;
        const vfft_il_cand_t *c = &win->c;
        memset(&e, 0, sizeof e);
        e.N = N;
        e.K = 1;
        e.kind = VFFT_OOP_KIND_BAILEY2V;
        e.place_ip = ip;
        e.ord_scr = 0;
        e.nthreads = T;
        e.k1_il_route = win->fs ? VFFT_K1_IL_FS : win->ilp ? VFFT_K1_IL_PRIME : c->route;
        e.il_R1 = win->fs ? win->fs->N1 : win->ilp ? 0 : c->R1;
        e.il_R2 = win->fs ? win->fs->N2 : win->ilp ? 0 : c->R2;
        e.il_kv = win->fs ? win->fs->form : win->ilp ? 0 : c->il_kv;
        e.il_kv_raced = 1;
        if (!win->fs && c->route == VFFT_K1_IL_FLAT)
        {
            memcpy(e.il_fl, c->il_fl, sizeof e.il_fl);
            e.il_fl_n = c->il_fl_n;
            memcpy(e.il_flf, c->il_flf, sizeof e.il_flf);
            e.il_tw = c->il_tw;
            memcpy(e.il_rd, c->il_rd, sizeof e.il_rd);
            e.il_rd_n = c->il_rd_n;
            e.il_rdw = c->il_rdw;
        }
        if (!win->fs && c->route == VFFT_K1_IL_ZTT)
        {
            memcpy(e.il_zt, c->il_zt, sizeof e.il_zt);
            e.il_zt_n = c->il_zt_n;
            e.il_tw = c->il_tw;
        }
        if (!win->fs && c->route == VFFT_K1_IL_ZCP)
            _zcp_to_row(&e, &c->il_zc);
        if (!win->fs && c->route == VFFT_K1_IL_FCP)
            _fcp_to_row(&e, c);
        e.ns = ns[best];
        if (vw2_oop_bank_k1_il(&W->vw2, &e) == VW2_OK &&
            (r = vw2__oop_k1_scan_pl(&W->vw2, N, VW2_LAY_IL, 0, ip ? VW2_PL_IP : VW2_PL_OOP, T)) != NULL)
        {
            const vw2_key_t key = r->key; //! copied: an update may move the row
            char b[48];
            int ok = 1;
            //! The plan is kept for the create that follows, which records its choice at T.
            if (win->ilp)
            {
                _k1pr_release();
                _k1pr_ctx.plan = win->ilp;
                _k1pr_ctx.N = N;
                win->ilp = NULL;
            }
            else if (win->fs)
            {
                snprintf(b, sizeof b, "%d", win->fs->N1);
                ok = ok && vw2_update_field(&W->vw2, &key, "il_mt", b) == VW2_OK;
                _k1fs_chain_str(win->fs, b, sizeof b);
                ok = ok && vw2_update_field(&W->vw2, &key, "il_mtsb", b) == VW2_OK;
                r = vw2__oop_k1_scan_pl(&W->vw2, N, VW2_LAY_IL, 0, ip ? VW2_PL_IP : VW2_PL_OOP, T);
                ok = ok && r && _k1fs_row_put_child(&W->vw2, r, win->fs->own, win->fs->N1, win->fs->N2, ip, T) == VW2_OK;
            }
            else
            {
                snprintf(b, sizeof b, "%d", win->mt);
                ok = ok && vw2_update_field(&W->vw2, &key, "il_mt", b) == VW2_OK;
                snprintf(b, sizeof b, "%zu", win->mt == 2 ? win->tw : (size_t)0);
                ok = ok && vw2_update_field(&W->vw2, &key, "il_mt_tw", b) == VW2_OK;
            }
            if (ok)
            {
                _vw2_persist(W, cfg);
                rc = 1;
            }
            else
                fprintf(stderr, "vfft: the 1D plan at T=%d for N=%d NOT banked -- the one-thread recipe serves\n", T, N);
        }
    }
out:
    for (j = 0; j < nfin; j++)
        _k1t_arm_free(&fin[j]);
    if (cand)
        for (j = 0; j < nl2; j++)
            if (cand[j].fs || cand[j].ilp) _k1t_arm_free(&cand[j]);
    free(list);
    free(cand);
    vfft_aligned_free(zorig); vfft_aligned_free(zref); vfft_aligned_free(zi); vfft_aligned_free(zo);
    return rc;
}

/*!
 * @brief Settles the split of a four-step at T threads: replayed from the row, or measured.
 *
 * On several threads, what a four-step has to choose is its split, and for natural order its
 * form. The split of the one-thread row is not kept: the 2D child plans of the splits use the
 * threads differently, and the fastest split on one thread is often not the fastest at T. So
 * the splits are measured at T (_k1fs_mt_split_race), and the winner is stored on the plan's
 * own row together with its child plan. The row's fields for a threaded form hold it: il_mt
 * is the first factor, il_mtsb the column chain of form 1, or 0. A replay builds the stored
 * split when the plan in hand is another.
 *
 * VFFT_K1_FS and VFFT_K1_FSSB name a split or a chain for an experiment. With either, this
 * function does nothing.
 *
 * @param h    the plan, with its four-step and its thread count; the four-step may be replaced
 * @param W    the wisdom store
 * @param cfg  the request
 * @param N    the length
 */
static void _k1fs_mt_replay_or_race(struct vfft_plan_s *h,
                                    struct vfft_wisdom_s *W,
                                    const vfft_cfg_t *cfg, int N)
{
    vfft_k1fs_plan_t *p = h->k1fs;
    const int T = h->nthreads;
    const int ip = (h->placement == VFFT_INPLACE);
    const char *tok_v = "il_mt"; //! the field of the row that holds the split: its first factor
    const char *tok_s = "il_mtsb";
    const vw2_rec_t *r = NULL;
    int n1[8], n2[8], ns, i;
    if (!p || T < 2 || vfft_dev_switch("VFFT_K1_FS") || vfft_dev_switch("VFFT_K1_FSSB"))
        return;
    //! The plan's own row: its order, its placement and its thread count are the key.
    if (W && !W->vw2_off_oop)
        r = vw2__oop_k1_scan_pl(&W->vw2, N, VW2_LAY_IL, p->scr,
                                h->placement == VFFT_INPLACE ? VW2_PL_IP : VW2_PL_OOP, T);
    ns = vfft_k1fs_splits(N, n1, n2, 8);
    //! The row holds the split and its child at T: built as stored, if the plan in hand differs.
    if (r && !cfg->recalibrate && vw2_rec_get(r, tok_v) && _k1fs_row_has_child(r))
    {
        const int v = vw2__oop_geti(r, tok_v, 0);
        const char *sv = vw2_rec_get(r, tok_s);
        int ch[8], cn = 0, form = 0;
        char cur[48];
        if (sv && strcmp(sv, "0") != 0) { cn = _k1fs_parse_chain(sv, ch); form = cn >= 2; }
        for (i = 0; i < ns; i++) if (n1[i] == v) break;
        _k1fs_chain_str(p, cur, sizeof cur);
        if (i < ns && (v != p->N1 || form != p->form || (form && strcmp(sv, cur) != 0)))
        {
            int grew = 0;
            vfft_k1fs_plan_t *q = _k1fs_build_own(N, n1[i], n2[i], p->scr, cfg, ip, T, form, ch, cn, r, &grew);
            if (q && grew)
                fprintf(stderr, "vfft: the four-step's banked child at N=%d T=%d (%dx%d) did not replay -- it raced in "
                                "the plan's private store\n", N, T, n1[i], n2[i]);
            if (q) { vfft_k1fs_destroy(p); h->k1fs = p = q; }
        }
        if (getenv("VFFT_NAT_LOG"))
        {
            _k1fs_chain_str(p, cur, sizeof cur);
            fprintf(stderr, "[k1fs-mt] N=%d T=%d %s%s: replay split %dx%d sb=%s src=wisdom\n",
                    N, T, p->scr ? "scr" : "nat", ip ? " ip" : "", p->N1, p->N2, cur);
        }
        return;
    }
    /* The race of the splits at T, in the plan's placement. The children of the candidates
     * are planned in one private store, a copy of the plan's own, which the winner keeps
     * (_k1fs_mt_split_race). */
    {
        struct vfft_wisdom_s *mS = p->own ? _k1fs_store_dup(p->own) : _k1fs_store_new();
        vfft_k1fs_plan_t *w = _k1fs_mt_split_race(p, mS, W, cfg, N, p->scr, ip, T);
        if (!w)
            return;
        h->k1fs = p = w;
    }
    //! The result on the row, but not after a failed allocation (a split may have been missing).
    if (r && W && !W->vw2_off_oop && !vfft_alloc_failed())
    {
        char b[48];
        int ok = 1;
        snprintf(b, sizeof b, "%d", p->N1);
        ok = ok && vw2_update_field(&W->vw2, &r->key, tok_v, b) == VW2_OK;
        _k1fs_chain_str(p, b, sizeof b);
        ok = ok && vw2_update_field(&W->vw2, &r->key, tok_s, b) == VW2_OK;
        /* The child plan at T goes on the row too. The row is rewritten: r does not point to
         * it after this. */
        ok = ok && _k1fs_row_put_child(&W->vw2, r, p->own, p->N1, p->N2, ip, T) == VW2_OK;
        if (ok)
            _vw2_persist(W, cfg);
        else
            fprintf(stderr, "vfft: the four-step's threaded verdict at N=%d T=%d NOT banked -- the plan races again\n", N, T);
    }
}

/*!
 * @brief Gives the kernels of an in-place plan whose row names the one-kernel transform.
 *
 * The in-place create calls it after _k1_il_candidate, which has measured the length where
 * it had no row. An in-place plan needs kernels that may read and write one buffer, so they
 * are looked up as in-place kernels: the row's form names the kernel that the in-place race
 * timed. Nothing is built, and nothing is left to free.
 *
 * @param W    the wisdom store
 * @param cfg  the request
 * @param N    the length
 * @param ilf  receives the forward kernel
 * @param ilb  receives the backward kernel
 * @return 1 when the kernels were found; 0 when the row does not name the one-kernel
 *         transform; -1 when it does and a kernel is missing, so that the row is stale
 */
static int _k1_il_mono_candidate(struct vfft_wisdom_s *W, const vfft_cfg_t *cfg,
                                 int N, vfft_oop11_fn *ilf, vfft_oop11_fn *ilb)
{
    vfft_oop_il_entry_t keb;
    const vfft_oop_il_entry_t *ke;
    /* The row of the request: the in-place row, and of scrambled order when the request names
     * that order. It is the row that the in-place race recorded. */
    const int scr_req = (vfft_policy_ord_k1(cfg, N, 1) == VW2_ORD_SCR);
    *ilf = *ilb = 0;
    if (!W || W->vw2_off_oop) return 0;
    ke = _k1_row_read(W, N, scr_req, 1, _vfft_plan_threads(cfg), &keb) ? &keb : NULL;
    if (!ke || ke->k1_il_route != VFFT_K1_IL_MONO) return 0;
    *ilf = vfft_k1_mono_il_ip_fn(N, ke->il_kv, 0);
    *ilb = vfft_k1_mono_il_ip_fn(N, ke->il_kv, 1);
    if (!*ilf || !*ilb) { *ilf = *ilb = 0; return -1; }
    return 1;
}


#endif // VFFT_IL_K1_COMMIT_H
