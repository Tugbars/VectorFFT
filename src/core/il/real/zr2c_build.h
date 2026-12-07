/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/*!
 * @file zr2c_build.h
 * @brief The real transform on a complex child (zr2c): its child plan, its create and its
 *        execute.
 *
 * The idea. A real transform of an even N on interleaved data needs no real kernels. x[N] is
 * read as z[N/2], at no cost; a complex child plan runs on it; and a fold turns the result
 * into the half spectrum (il/real/zr2c.h). C2R is the mirror, with the fold first.
 *
 * Two placements of the child, raced:
 * @verbatim
 *   0  the child runs out of place, and the fold has a separate array
 *   1  the child runs in place
 * @endverbatim
 * The choice is made for each transform, placement of the plan and thread count. It is
 * raced, and recorded on the real row. Where the two differ, the difference is large, most
 * of all for C2R out of place.
 *
 * The child is raced in the role of the real plan. The complex child does almost all the
 * work, but it is not a complex plan of its own: the real plan runs it between its own
 * passes (the fold after it in R2C, before it in C2R), in one placement and one direction.
 * So its plan is a choice of the real row. For each placement, every candidate that the
 * complex planner has for N/2 is timed inside the pass of the real plan (the role of
 * il/planning/dp_planner_il.h). Then the two whole real plans race each other, and the
 * placement and the description of the child of the winner are recorded on the real row, in
 * the words of the row of a 1D complex plan (il/wisdom/wisdom2_real_il.h). A later create
 * builds the child from that row. A zr2c create reads and writes no complex row, and a
 * recalibrate races the child again in its role, and nothing of the complex rows.
 *
 * The child is built straight from its description by the builder of the planner
 * (_il_dp_build): what runs is what was raced, and the real plan calls the engines of the
 * child directly, never through vfft_execute. It is raced on one thread. A threaded real
 * plan threads the fold (_zr2c_fold_mt), and the child in the threaded form of its own
 * engine, raced at T (_zr2c_kid_mt_race; il_mt, il_mt_tw and il_mtsb on the row of T); the
 * threaded real engines race beside it.
 *
 * A child by the prime engine has the plan of that engine as a part of its description. Its
 * method and its inner plan race on its own convolution, with no store, travel on the real
 * row (the il_prime tokens), and are built from there: the rows of the prime engine are
 * never read or written. The child of a four-step child (its 2D plan and its row plan,
 * il/rank1/k1_fourstep.h) races into a private store in the same way, and travels on the
 * real row as fs_ tokens: a zr2c create reads and writes no 2D row either.
 *
 * Include it after the complex planner (il/planning/dp_planner_il.h), after
 * il/rank1/k1_commit.h (_ilprime_create_banked, _ilprime_build_with, _k1_il_fs_warm,
 * _k1_il_dp_busy), and after _vw2_persist of vfft.c.
 */
#ifndef VFFT_TRANSFORMS_REAL_ZR2C_BUILD_H
#define VFFT_TRANSFORMS_REAL_ZR2C_BUILD_H

#include <stdlib.h>
#include <string.h>

#include "vfft_internal.h"       // struct vfft_plan_s, struct vfft_wisdom_s
#include "zr2c.h"                // the folds
#include "wisdom2_real_il.h"     // the real row: the placement and the rows of the child
#include "il/real/real_role.h"   // the role of the races: the whole pass of a plan
#include "common/support/race.h" // the race

//! Counts the creates that raced; defined in vfft.c.
extern long _vfft_create_race_count;

//! The child: its description, and the engines that are built from it, for one placement.

/*! The plan of the prime engine of a child by that engine: its method and its inner plan. It
 *  is zero for every other engine. */
typedef struct
{
    int m;                   //!< 1 Rader, 2 Bluestein
    _ilprime_inner_desc_t d; //!< the inner plan
    /*! A four-step inner plan: the rows of its child, as the fs_ tokens of the row, joined by
     *  spaces. Empty: none, and the child races at the build, with a message. */
    char fs[sizeof ((vw2_zr2c_child_t *)0)->fs];
} _zr2c_prime_t;

//! The child of a zr2c plan.
struct vfft_zr2c_kid_s
{
    vfft_il_cand_t c;          //!< the description: the complex plan of N/2 that won in the role
    _zr2c_prime_t pr;          //!< and, for the prime engine, its plan
    _il_dp_built_t b;          //!< its engines, from the builder of the planner
    vfft_ilprime_plan_t *ilp;  //!< the plan of the prime engine; freed here (b.ilp points to it)
    struct vfft_wisdom_s *fsS; //!< a four-step child: the private store of its child; freed here
    int n, inplace;
};

//! Frees the child.
static void _zr2c_kid_destroy(struct vfft_zr2c_kid_s *k)
{
    if (!k)
        return;
    _il_dp_free(&k->b);                       //! it does not free b.ilp, which points to k->ilp
    if (k->ilp)
        vfft_ilprime_destroy(k->ilp);
    _vfft_wisdom_free((vfft_wisdom *)k->fsS); //! after b, whose four-step uses the store
    free(k);
}

/*! Returns 1 when the child runs a threaded form that a clone of a batch can switch off
 *  (_tc_slab_role in vfft.c), with a serial run that gives the bits of the threaded one: that
 *  of ZTURN-T, of the flat chain, or of the prime engine. These are the threaded forms of the
 *  complex engines, raced at the thread count of the real plan (il/real/zrp_build.h). */
static inline int _zr2c_kid_arm(const struct vfft_zr2c_kid_s *k)
{
    return k && ((k->ilp && k->ilp->mt > 0) || (k->b.ztt && k->b.ztt->mt > 0) || (k->b.ifd && k->b.ifd->mt > 0));
}
/*! Returns 1 when the child runs any threaded form: one of those above, or a four-step that
 *  was built for T threads, which is the child itself or the inner plan of a child by the
 *  prime engine. Such a four-step threads through its 2D child, on the pool, and has no
 *  serial form to switch to. So a plan with one is never the clone of a batch, which is
 *  also true of the complex four-step. */
static inline int _zr2c_kid_threaded(const struct vfft_zr2c_kid_s *k)
{
    return _zr2c_kid_arm(k) || (k && k->b.fs && k->b.fs->nthreads > 1) ||
           (k && k->ilp && _ilprime_inner_threads(&k->ilp->inner));
}

//! Runs the child from in to out, in the direction that the transform needs. Returns 0 on success.
static inline int _zr2c_kid_exec(const struct vfft_zr2c_kid_s *k, const double *in, double *out, int bwd)
{
    if (k->ilp && k->ilp->mt > 0 && vfft_ilprime_execute_mt(k->ilp, in, out, bwd))
        return 0; //! the prime engine, threaded (_exec_zr2c started the pool)
    if (k->b.ztt && k->b.ztt->mt > 0 && vfft_ztt_execute_mt(k->b.ztt, in, out, bwd))
        return 0; //! ZTURN-T, threaded, in the placement of the child
    if (k->b.ifd && k->b.ifd->mt > 0 && vfft_ilfd_execute_mt(k->b.ifd, in, out, bwd))
        return 0; //! the flat chain, threaded
    //! Serial; a four-step that was built for T threads threads inside, through its 2D child.
    return _il_dp_exec_io(&k->c, &k->b, in, out, bwd);
}

/*! Fills the complex request of the child: what its parts (the plan of the prime engine, the
 *  2D child of a four-step) are created with. It names no store of the library: the parts
 *  race in private stores. */
static void _zr2c_kid_cfg(const vfft_cfg_t *cfg, int n, int inplace, vfft_cfg_t *c2)
{
    memset(c2, 0, sizeof *c2);
    c2->transform = VFFT_C2C;
    c2->placement = inplace ? VFFT_INPLACE : VFFT_OUTOFPLACE;
    c2->rigor = cfg->rigor;
    c2->dims = 1;
    c2->n[0] = n;
    c2->howmany = 1;
    c2->order = VFI_ORDER_NATURAL;
    c2->layout = VFI_LAYOUT_IL;
    c2->nthreads = 1;
}

//! Converts the description of the child to the words of the row.
static void _zr2c_child_of_cand(vw2_zr2c_child_t *o, const vfft_il_cand_t *c)
{
    memset(o, 0, sizeof *o);
    o->route = c->route;
    o->R1 = c->R1;
    o->R2 = c->R2;
    //! The chain is R2.A.B, as il_chain on the row of a complex plan.
    if (c->route == VFFT_K1_IL_CHAIN3)
    {
        o->c3[0] = c->R2;
        o->c3[1] = c->c3_A;
        o->c3[2] = c->c3_B;
    }
    if (c->route == VFFT_K1_IL_FLAT)
    {
        memcpy(o->fl, c->il_fl, sizeof(int) * (size_t)c->il_fl_n);
        o->fl_n = c->il_fl_n;
        memcpy(o->flf, c->il_flf, sizeof o->flf);
    }
    if (c->route == VFFT_K1_IL_ZTT || c->route == VFFT_K1_IL_FS)
    {
        memcpy(o->zt, c->il_zt, sizeof(int) * (size_t)c->il_zt_n);
        o->zt_n = c->il_zt_n;
    }
    o->tw = c->il_tw;
    o->kv = c->il_kv;
    o->bkv = c->il_bkv;
}
//! Converts the words of the row back to the description of the child.
static void _zr2c_cand_of_child(vfft_il_cand_t *c, const vw2_zr2c_child_t *o)
{
    memset(c, 0, sizeof *c);
    c->route = o->route;
    c->R1 = o->R1;
    c->R2 = o->R2;
    if (o->route == VFFT_K1_IL_CHAIN3)
    {
        c->c3_A = o->c3[1];
        c->c3_B = o->c3[2];
    }
    if (o->route == VFFT_K1_IL_FLAT)
    {
        memcpy(c->il_fl, o->fl, sizeof(int) * (size_t)o->fl_n);
        c->il_fl_n = o->fl_n;
        memcpy(c->il_flf, o->flf, sizeof c->il_flf);
    }
    if (o->route == VFFT_K1_IL_ZTT || o->route == VFFT_K1_IL_FS)
    {
        memcpy(c->il_zt, o->zt, sizeof(int) * (size_t)o->zt_n);
        c->il_zt_n = o->zt_n;
    }
    c->il_tw = o->tw;
    c->il_kv = o->kv;
    c->il_bkv = o->bkv;
    c->il_bkv_raced = 1;
}
/*! A four-step child: writes the rows of its child, from its private store S, as the fs_ tokens
 *  of the row, joined by spaces, into o. T is the thread count of the child: a four-step that
 *  was built for T has the row of its 2D child at T. Returns 0 when a row is missing. */
static int _zr2c_fs_str_t(char *o, size_t cap, const struct vfft_wisdom_s *S, int N1, int N2, int inplace, int T)
{
    const vw2_rec_t *r2, *rr, *rb;
    vw2_rec_t t;
    size_t off = 0;
    int i, ok = 1;
    o[0] = 0;
    _k1fs_child_rows(S, N1, N2, inplace, T, &r2, &rr, &rb);
    if (!r2)
        return 0;
    (void)rr; (void)rb; //! the 2D row holds its row plan itself (rp_ tokens)
    memset(&t, 0, sizeof t);
    if (vw2__fs_put(&t, "fs_", r2))
        ok = 0;
    for (i = 0; ok && i < t.ntok; i++)
    {
        const int w = snprintf(o + off, cap - off, "%s%s=%s", off ? " " : "", t.tok[i].name, t.tok[i].val);
        if (w < 0 || (size_t)w >= cap - off) ok = 0;
        else off += (size_t)w;
    }
    vw2_rec_free(&t);
    if (!ok)
        o[0] = 0;
    return ok;
}
//! The same on one thread.
static int _zr2c_fs_str(char *o, size_t cap, const struct vfft_wisdom_s *S, int N1, int N2, int inplace)
{
    return _zr2c_fs_str_t(o, cap, S, N1, N2, inplace, 1);
}
/*! Makes a private store from the fs_ tokens of the row, under the keys of the child of the
 *  four-step: its thread count T, and the placement of the child of the real plan. Returns
 *  NULL when the tokens cannot be read. */
static struct vfft_wisdom_s *_zr2c_fs_store_t(const char *fs, int N1, int N2, int inplace, int T)
{
    char buf[sizeof ((vw2_zr2c_child_t *)0)->fs], *sp = buf, *tk;
    vw2_rec_t all, r2, rr, rb;
    vw2_key_t k2, kr, kb;
    struct vfft_wisdom_s *S = NULL;
    int ok = 1;
    if (!fs || !fs[0] || strlen(fs) >= sizeof buf)
        return NULL;
    memcpy(buf, fs, strlen(fs) + 1);
    memset(&all, 0, sizeof all); memset(&r2, 0, sizeof r2); memset(&rr, 0, sizeof rr); memset(&rb, 0, sizeof rb);
    while (ok && (tk = vw2__tok(&sp)) != NULL)
    {
        char *eq = strchr(tk, '=');
        if (!eq) { ok = 0; break; }
        *eq = 0;
        if (vw2_rec_set(&all, 1, tk, eq + 1) != VW2_OK) ok = 0;
    }
    ok = ok && vw2__fs_get(&r2, &all, "fs_", "fs_row_") > 0 && vw2__fs_get(&rr, &all, "fs_row_", "fs_row_bwd_") >= 0 &&
         vw2__fs_get(&rb, &all, "fs_row_bwd_", NULL) >= 0 && _k1fs_child_keys(N1, N2, inplace, T, &k2, &kr, &kb);
    if (ok && (S = _k1fs_store_new()) != NULL &&
        (_k1fs_seed(S, &k2, &r2) || (rr.ntok > 0 && _k1fs_seed(S, &kr, &rr)) || (rb.ntok > 0 && _k1fs_seed(S, &kb, &rb))))
    {
        _vfft_wisdom_free((vfft_wisdom *)S);
        S = NULL;
    }
    if (S)
        vw2_disown(&S->vw2); //! copied, not raced here: not marked as new
    vw2_rec_free(&all); vw2_rec_free(&r2); vw2_rec_free(&rr); vw2_rec_free(&rb);
    return S;
}
//! The same on one thread.
static struct vfft_wisdom_s *_zr2c_fs_store(const char *fs, int N1, int N2, int inplace)
{
    return _zr2c_fs_store_t(fs, N1, N2, inplace, 1);
}
/*! For a second plan from the description of a child: the rows of the child of its four-step,
 *  in a new private store. NULL for every other engine. */
static struct vfft_wisdom_s *_zr2c_fs_dup(const struct vfft_zr2c_kid_s *k)
{
    char s[sizeof ((vw2_zr2c_child_t *)0)->fs];
    if (k->c.route != VFFT_K1_IL_FS || !_zr2c_fs_str(s, sizeof s, k->fsS, k->c.R1, k->c.R2, k->inplace))
        return NULL;
    return _zr2c_fs_store(s, k->c.R1, k->c.R2, k->inplace);
}
/*! Writes the whole description of a child in the words of the row: the child itself; for a
 *  four-step child, the rows of its child; for a child by the prime engine, the plan of that
 *  engine; and the threaded form of the child. */
static void _zr2c_child_of_kid(vw2_zr2c_child_t *o, const struct vfft_zr2c_kid_s *k)
{
    const vfft_k1fs_plan_t *f = k->b.fs;
    _zr2c_child_of_cand(o, &k->c);
    if (k->c.route == VFFT_K1_IL_FS)
    {
        /* A four-step that was built for T threads: the split at T, the chain of its super-band
         * form, and its child at T. */
        if (f && f->nthreads > 1 && f->own)
        {
            int q;
            o->mt = f->N1;
            if (f->form == 1)
            {
                for (q = 0; q < f->sbnst && q < 8; q++) o->mtsb[q] = f->sbR[q];
                o->mtsb_n = f->sbnst;
            }
            (void)_zr2c_fs_str_t(o->fs, sizeof o->fs, f->own, f->N1, f->N2, k->inplace, f->nthreads);
        }
        else
            (void)_zr2c_fs_str(o->fs, sizeof o->fs, k->fsS, k->c.R1, k->c.R2, k->inplace);
    }
    //! The threaded form of ZTURN-T and, for tiles, its width (_zr2c_kid_mt_race).
    if (k->b.ztt && k->b.ztt->mt > 0)
    {
        o->mt = k->b.ztt->mt;
        o->mt_tw = k->b.ztt->mt == 2 ? (int)k->b.ztt->tile : 0;
    }
    //! The threaded form of the flat chain, and its width.
    if (k->b.ifd && k->b.ifd->mt > 0)
    {
        o->mt = k->b.ifd->mt;
        o->mt_tw = k->b.ifd->mt == 2 ? k->b.ifd->mt_tw : 0;
    }
    if (k->c.route != VFFT_K1_IL_PRIME)
        return;
    o->pm = k->pr.m;
    _ilprime_desc_str(&k->pr.d, o->pin, sizeof o->pin, o->psh, sizeof o->psh);
    o->ptw = k->pr.d.tw;
    o->mt = k->ilp ? k->ilp->mt : 0; //! its threaded form, on the row of a threaded plan
    /* The child of a four-step inner plan: its rows go on the real row as fs_ tokens, as for a
     * four-step child. They are read under the keys of the T that the inner plan was built
     * for: the row of a threaded plan holds the child at T. */
    if (k->pr.d.kind == 4)
    {
        if (k->ilp && k->ilp->inner.fs && k->ilp->inner.fs->own)
            (void)_zr2c_fs_str_t(o->fs, sizeof o->fs, k->ilp->inner.fs->own, k->pr.d.R1, k->pr.d.R2, 0,
                                 k->ilp->inner.fs_t > 1 ? k->ilp->inner.fs_t : 1);
        else if (k->pr.fs[0])
            snprintf(o->fs, sizeof o->fs, "%s", k->pr.fs);
    }
}
//! Reads the plan of the prime engine from the row. Returns 0 when its inner plan cannot be read.
static int _zr2c_prime_of_child(_zr2c_prime_t *pr, const vw2_zr2c_child_t *o)
{
    memset(pr, 0, sizeof *pr);
    if (o->route != VFFT_K1_IL_PRIME)
        return 1;
    if ((o->pm != 1 && o->pm != 2) || !_ilprime_desc_parse(&pr->d, o->pin, o->psh, o->ptw))
        return 0;
    pr->m = o->pm;
    if (pr->d.kind == 4 && o->fs[0])
        snprintf(pr->fs, sizeof pr->fs, "%s", o->fs);
    return 1;
}

/*! A four-step child that is built for T threads: the split that the race at T chose, the
 *  chain of its super-band form (form 1), and a store with the rows of its child at T. */
typedef struct { int T, N1, N2, form, sb[8], sbn; } _zr2c_fst_t;

/*! Builds the child from its description. pr is the plan of the prime engine, for a child by
 *  that engine. fsS is the private store of the child of a four-step child; it is taken
 *  over, whatever the outcome. ft, for a four-step child, builds it for T threads from that
 *  store; NULL builds the four-step of one thread. Returns NULL when the description can
 *  no longer be built. */
static struct vfft_zr2c_kid_s *_zr2c_kid_build(const vfft_cfg_t *cfg, int n, int inplace,
                                               const vfft_il_cand_t *c, const _zr2c_prime_t *pr,
                                               struct vfft_wisdom_s *fsS, const _zr2c_fst_t *ft)
{
    vfft_cfg_t c2;
    struct vfft_zr2c_kid_s *k = (struct vfft_zr2c_kid_s *)calloc(1, sizeof *k);
    int rc;
    if (!k)
    {
        _vfft_wisdom_free((vfft_wisdom *)fsS);
        return NULL;
    }
    if (c->route == VFFT_K1_IL_FS)
        k->fsS = fsS;
    else
        _vfft_wisdom_free((vfft_wisdom *)fsS); //! only a four-step child has a store
    k->c = *c;
    k->n = n;
    k->inplace = inplace;
    _zr2c_kid_cfg(cfg, n, inplace, &c2);
    //! The prime engine: its plan, built from the method and the inner plan of the description.
    if (c->route == VFFT_K1_IL_PRIME)
    {
        _ilprime_inner_desc_t d;
        if (pr && pr->m)
        {
            const int T = _vfft_plan_threads(cfg) > 1 ? _vfft_plan_threads(cfg) : 1;
            d = pr->d;
            if (d.kind == 4)
                d.T = T; //! a four-step inner plan is built for the T of the real plan
            //! The child of the inner plan comes from the row; the plan takes the store over.
            if (d.kind == 4 && pr->fs[0])
                d.seed = T > 1 ? _zr2c_fs_store_t(pr->fs, d.R1, d.R2, 0, T)
                               : _zr2c_fs_store(pr->fs, d.R1, d.R2, 0);
            k->ilp = _ilprime_build_with(n, pr->m == 1, &d);
            if (d.seed)
                _vfft_wisdom_free((vfft_wisdom *)d.seed); //! not taken over: the build failed
            if (k->ilp && d.kind == 4 && d.grew)
                fprintf(stderr, "vfft: the real composite's prime child at N=%d: its four-step inner's child did not replay -- "
                                "it raced in the plan's private store\n", n);
        }
        if (!k->ilp)
        {
            free(k);
            return NULL;
        }
        k->pr = *pr;
        k->b.ilp = k->ilp;
        return k;
    }
    /* The four-step: its 2D child is built from the private store of the description. A store
     * that gained a row means that the child raced: those are not the rows of the
     * description, so the build fails. */
    if (c->route == VFFT_K1_IL_FS)
    {
        struct vfft_wisdom_s *sw = _k1fs_ctx.W;
        const vfft_cfg_t *sc = _k1fs_ctx.cfg;
        vfft_cfg_t cs = c2;
        int n0;
        if (!k->fsS)
        {
            free(k);
            return NULL;
        }
        n0 = k->fsS->vw2.nrec;
        cs.wisdom = (vfft_wisdom *)k->fsS;
        //! The four-step for T threads: built straight from the store, which the plan takes over.
        if (ft && ft->T > 1)
        {
            cs.wisdom_write = 0;
            cs.recalibrate = 0;
            k->b.fs = vfft_k1fs_create(n, ft->N1, ft->N2, c->il_scr, k->fsS, &cs, inplace, ft->T, ft->form,
                                       ft->form ? ft->sb : NULL, ft->form ? ft->sbn : 0);
            rc = k->b.fs ? 0 : -1;
            if (rc == 0)
            {
                k->b.fs->own = k->fsS;
                k->fsS = NULL;
                if (k->b.fs->own->vw2.nrec != n0)
                    rc = -1; //! the child raced: these are not the stored rows
            }
        }
        else
        {
            _k1fs_ctx.W = k->fsS;
            _k1fs_ctx.cfg = &cs;
            rc = _il_dp_build(n, c, &k->b, inplace);
            _k1fs_ctx.W = sw;
            _k1fs_ctx.cfg = sc;
            if (rc == 0 && k->fsS->vw2.nrec != n0)
                rc = -1;
        }
    }
    else
        rc = _il_dp_build(n, c, &k->b, inplace);
    if (rc != 0 || (c->route == VFFT_K1_IL_MONO && !(cfg->transform == VFFT_C2R ? k->b.monob : k->b.mono)))
    {
        _zr2c_kid_destroy(k);
        return NULL;
    }
    return k;
}

/* The race of the child, in the role of the real plan: the pass of the real plan with the
 * candidate inside, in one placement of the child. R2C: the child forward, and then the fold.
 * C2R: the fold, and then the child backward; out of place through a scratch array, as
 * placement 0 runs it. */

//! What the role needs: the tables of the folds, and a scratch array.
typedef struct
{
    int N, c2r;
    const double *aff; //!< [affS | affC | bwdS | bwdC], N/4 + 1 each
    double *scr;       //!< N + 2 doubles
} _zr2c_role_t;
//! One timed run of a candidate: the pass of the real plan around it. Returns 0 on success.
static int _zr2c_role_run(void *v, const vfft_il_cand_t *c, const struct _il_dp_built_s *b,
                          double *zin, double *zout, int inplace)
{
    const _zr2c_role_t *r = (const _zr2c_role_t *)v;
    const int N = r->N, top = N / 4;
    const size_t xs = (size_t)N + 2;
    const double *aS = r->aff, *aC = r->aff + (top + 1);
    const double *bS = r->aff + 2 * (top + 1), *bC = r->aff + 3 * (top + 1);
    double *dst = inplace ? zin : zout;
    int rc;
    if (!r->c2r)
    {
        rc = _il_dp_exec_io(c, b, zin, dst, 0);
        if (rc == 0)
            _zr2c_fold_fwd(dst, dst, aS, aC, N, 1, xs, xs);
        return rc;
    }
    if (inplace)
    {
        _zr2c_fold_bwd(zin, zin, bS, bC, N, 1, xs, (size_t)N);
        return _il_dp_exec_io(c, b, zin, zin, 1);
    }
    _zr2c_fold_bwd(zin, r->scr, bS, bC, N, 1, xs, (size_t)N);
    return _il_dp_exec_io(c, b, r->scr, zout, 1);
}

static vfft_il_dp_context_t _zr2c_dp_ctx; //!< the planner of the child; creates run one at a time
static int _zr2c_dp_ready = 0;

/*! The store of the real request, from which the four-step candidates of the child borrow the
 *  rows of their row plans (VFFT_HIGHN_PLAN=borrow, il/planning/policy_il.h; read only).
 *  _zr2c_build sets it for the race below it; creates run one at a time. */
static const struct vfft_wisdom_s *_zr2c_race_W = NULL;
/*!
 * @brief Races the child for one placement, and returns the time of the winner in its role.
 *
 * Every candidate of the complex planner for N/2, in natural order (the fold reads natural
 * bins), is checked and timed inside the pass of the real plan. The check: its forward
 * against the reference of the planner, and the backward of a C2R child by a round trip.
 * Nothing is recorded.
 *
 * @param cfg     the real request
 * @param N       the length of the real transform
 * @param route   the placement of the child: 0 out of place, 1 in place
 * @param best    receives the description of the winner
 * @param pr      receives the plan of the prime engine of the winner; zero for another engine
 * @param fs_out  receives the private store of the race when the winner is a four-step (the
 *                rows of its child are in it); else NULL
 * @param pcell   may be NULL. It carries the plan of the prime engine from the race of one
 *                placement to that of the other: empty, the plan is raced here and kept in
 *                it; filled, the plan is built from it and not raced again
 * @return the time in ns; 1e18 when nothing could be built; -1 when memory ran out for the
 *         buffers of the planner: a warning is given, nothing is raced, and the create
 *         refuses
 */
static double _zr2c_kid_race(const vfft_cfg_t *cfg, int N, int route, vfft_il_cand_t *best,
                             _zr2c_prime_t *pr, struct vfft_wisdom_s **fs_out, _zr2c_prime_t *pcell)
{
    const int n = N / 2, top = N / 4, c2r = cfg->transform == VFFT_C2R;
    vfft_cfg_t c2, cs;
    _zr2c_role_t role;
    struct vfft_wisdom_s *S;
    double *aff, ns;
    memset(pr, 0, sizeof *pr);
    *fs_out = NULL;
    if (_k1_il_dp_busy || n < 2)
        return 1e18;       //! a race holds the planner already: races never nest
    aff = (double *)vfft_aligned_alloc(sizeof(double) * 4u * (size_t)(top + 1));
    role.scr = (double *)vfft_aligned_alloc(sizeof(double) * ((size_t)N + 2));
    S = _k1fs_store_new(); //! the children of the four-step candidates race into it
    if (!aff || !role.scr || !S)
    {
        vfft_aligned_free(aff);
        vfft_aligned_free(role.scr);
        _vfft_wisdom_free((vfft_wisdom *)S);
        return 1e18;
    }
    _zr2c_init_aff(N, aff, aff + (top + 1), aff + 2 * (top + 1), aff + 3 * (top + 1));
    role.N = N;
    role.c2r = c2r;
    role.aff = aff;
    //! The buffers of the planner hold the half spectrum that the fold writes: N/2 + 1 values.
    if (!_zr2c_dp_ready || n + 8 > _zr2c_dp_ctx.max_N)
    {
        const int pn = n + 8 > 4096 ? n + 8 : 4096;
        if (_zr2c_dp_ready)
            vfft_il_dp_destroy(&_zr2c_dp_ctx);
        _zr2c_dp_ready = 0;
        /* Out of memory: the planner is empty and not ready (the next create starts it again).
         * Nothing is raced, and the create refuses. */
        if (vfft_il_dp_init(&_zr2c_dp_ctx, pn) != 0)
        {
            vfft_aligned_free(aff);
            vfft_aligned_free(role.scr);
            _vfft_wisdom_free((vfft_wisdom *)S);
            _vfft_warn("vfft_create: %s N=%d: out of memory (measuring the c2c(%d) child needs %.1f MB of planes)",
                       _vfft_tname(cfg->transform), N, n, (double)vfft_il_dp_planes_bytes(pn) / 1048576.0);
            return -1.0;
        }
        _zr2c_dp_ready = 1;
    }
    if (cfg->rigor != VFFT_MEASURE)
        vfft_il_dp_set_patient(&_zr2c_dp_ctx);
    else
        vfft_il_dp_set_measure(&_zr2c_dp_ctx);
    _zr2c_dp_ctx.inplace = route;
    _zr2c_dp_ctx.role_run = _zr2c_role_run;
    _zr2c_dp_ctx.role_ctx = &role;
    _zr2c_dp_ctx.role_bwd = c2r;
    _zr2c_dp_ctx.role_key = 1 + c2r;
    _zr2c_kid_cfg(cfg, n, route, &c2);
    cs = c2;
    cs.wisdom = (vfft_wisdom *)S;
    /* What the candidates of the planner are built on. The plan of the prime engine, where no
     * chain holds N/2 (vfft_policy_prime_cell): raced on its own convolution with no store,
     * with its method and its inner plan kept for the description. And the rows of the row
     * plans of the four-step, copied into the private store. */
    _k1pr_release();
    if (vfft_policy_prime_cell(n))
    {
        /* One race for both placements. The race of the prime engine does not depend on the
         * placement of the child (its own convolution, out of place, with no store), so the
         * second placement builds the plan of the first from its method and its inner plan.
         * At a long prime that saves most of the time of the create. */
        if (pcell && pcell->m)
        {
            _ilprime_inner_desc_t d = pcell->d;
            //! The child of the inner plan, from the rows of the first race, at the T of its build.
            if (d.kind == 4 && pcell->fs[0])
                d.seed = d.T > 1 ? _zr2c_fs_store_t(pcell->fs, d.R1, d.R2, 0, d.T) : _zr2c_fs_store(pcell->fs, d.R1, d.R2, 0);
            _k1pr_ctx.plan = _ilprime_build_with(n, pcell->m == 1, &d);
            if (d.seed)
                _vfft_wisdom_free((vfft_wisdom *)d.seed); //! not taken over: the build failed
            if (_k1pr_ctx.plan)
                *pr = *pcell;
        }
        //! The first placement, or a plan that could not be built from the first race: raced here.
        if (!_k1pr_ctx.plan)
        {
            /* The inner plan is raced at the T of the real plan: the real row has il_prime
             * tokens for each T. */
            _k1pr_ctx.plan = _ilprime_create_banked(NULL, &c2, n, &pr->d, _vfft_plan_threads(cfg));
            pr->m = _k1pr_ctx.plan ? (_k1pr_ctx.plan->method == 1 ? 1 : 2) : 0;
        }
        _k1pr_ctx.N = _k1pr_ctx.plan ? n : 0;
        /* The child of a four-step inner plan, which raced on the private store of the plan, goes
         * into the description now, while the raced plan is alive. The build from the
         * description then fills its store from these tokens, and the child is built from
         * them: without them, that build would race the child a second time. No 1D row is read
         * or written: the real row holds the rows of its child. */
        if (_k1pr_ctx.plan && pr->d.kind == 4 && _k1pr_ctx.plan->inner.fs && _k1pr_ctx.plan->inner.fs->own)
            (void)_zr2c_fs_str_t(pr->fs, sizeof pr->fs, _k1pr_ctx.plan->inner.fs->own, pr->d.R1, pr->d.R2, 0,
                                 _k1pr_ctx.plan->inner.fs_t > 1 ? _k1pr_ctx.plan->inner.fs_t : 1);
        if (pcell && !pcell->m && pr->m)
            *pcell = *pr; //! kept for the other placement
    }
    _k1_il_fs_warm(S, _zr2c_race_W, &cs, n);
    _k1fs_ctx.W = S;
    _k1fs_ctx.cfg = &cs;
    _k1_il_dp_busy = 1;
    ns = vfft_il_dp_plan(&_zr2c_dp_ctx, n, VFFT_IL_ORD_NATURAL, best, getenv("VFFT_ZRACE_VERBOSE") != NULL);
    _k1_il_dp_busy = 0;
    _k1fs_ctx.W = NULL;
    _k1fs_ctx.cfg = NULL;
    _k1pr_release();
    _zr2c_dp_ctx.role_run = NULL;
    _zr2c_dp_ctx.role_ctx = NULL;
    vfft_aligned_free(aff);
    vfft_aligned_free(role.scr);
    if (ns >= 1e17 || best->route != VFFT_K1_IL_PRIME)
        memset(pr, 0, sizeof *pr); //! only a child by the prime engine has one
    if (ns < 1e17 && best->route == VFFT_K1_IL_FS)
        *fs_out = S;               //! only a four-step child has these rows
    else
        _vfft_wisdom_free((vfft_wisdom *)S);
    if (getenv("VFFT_ZRACE_VERBOSE") && ns < 1e17)
        fprintf(stderr, "[zr2c] N=%d %s route %d child raced in role: route=%d %d.%d -> %.1f ns\n", N,
                c2r ? "c2r" : "r2c", route, best->route, best->R1, best->R2, ns);
    return ns;
}

//! Defined below.
static struct vfft_plan_s *_zr2c_compose(const vfft_cfg_t *cfg, int N, int route, struct vfft_zr2c_kid_s *kid);
/*! Builds the real plan for one placement of the child. The child is built from `child`, with
 *  the plan of the prime engine pr and the private store fsS of the child of a four-step,
 *  which is taken over. With child NULL, the child races in its role first, and nothing is
 *  recorded. ft builds a four-step child for T threads from fsS (_zr2c_kid_build). Returns
 *  NULL, with a warning, when the plan cannot be built. */
static struct vfft_plan_s *_zr2c_build_route_ft(const vfft_cfg_t *cfg, int N, int route,
                                                const vfft_il_cand_t *child, const _zr2c_prime_t *pr,
                                                struct vfft_wisdom_s *fsS, const _zr2c_fst_t *ft)
{
    const int half = N / 2;
    vfft_il_cand_t raced;
    _zr2c_prime_t rpr;
    struct vfft_zr2c_kid_s *kid;
    if (!child)
    {
        double ns;
        _vfft_wisdom_free((vfft_wisdom *)fsS);
        ns = _zr2c_kid_race(cfg, N, route, &raced, &rpr, &fsS, NULL);
        if (ns < 0.0)
            return NULL; //! out of memory: the race has warned
        if (ns >= 1e17)
        {
            _vfft_warn("vfft_create: zr2c child c2c(%d) has no plan in the real role", half);
            return NULL;
        }
        child = &raced;
        pr = &rpr;
    }
    kid = _zr2c_kid_build(cfg, half, route, child, pr, fsS, ft);
    if (!kid)
    {
        _vfft_warn("vfft_create: zr2c child c2c(%d) does not build from its recipe (route %d)", half, child->route);
        return NULL;
    }
    return _zr2c_compose(cfg, N, route, kid);
}
/*! Builds the real plan around a child that is built already. The child is taken over: it is
 *  destroyed when memory runs out for the tables of the plan. */
static struct vfft_plan_s *_zr2c_compose(const vfft_cfg_t *cfg, int N, int route, struct vfft_zr2c_kid_s *kid)
{
    const int top = N / 4;
    struct vfft_plan_s *h = (struct vfft_plan_s *)calloc(1, sizeof *h);
    /* The tables and the scratch are aligned to 64 bytes. The kernels read and write them in
     * streams (the fold reads the tables and writes the scratch, and the child then reads the
     * scratch from end to end), and with the 16 bytes of malloc every 32-byte access that
     * crosses a cache line touches two lines. The kernels use unaligned loads and stores, so
     * this is about speed only: every form that uses the scratch is slower without it. */
    double *aff = NULL, *scr = NULL;
    if (!(aff = vfft_aligned_alloc(sizeof(double) * 4u * (size_t)(top + 1))))
        aff = NULL;
    if (route == 0 &&
        !(scr = vfft_aligned_alloc(sizeof(double) * ((size_t)N + 2))))
        scr = NULL;
    if (!h || !aff || (route == 0 && !scr))
    {
        _zr2c_kid_destroy(kid);
        free(h);
        vfft_aligned_free(aff);
        vfft_aligned_free(scr);
        return NULL;
    }
    //! Four tables in one allocation: [affS | affC | bwdS | bwdC]; see _zr2c_init_aff.
    _zr2c_init_aff(N, aff, aff + (top + 1), aff + 2 * (top + 1),
                   aff + 3 * (top + 1));
    h->transform = cfg->transform;
    h->placement = cfg->placement;
    h->layout = (int)VFI_LAYOUT_IL;
    h->N = N;
    h->K = 1;
    h->nthreads = _vfft_plan_threads(cfg);
    h->zr2c_kid = kid;
    h->zr2c_route = route;
    h->zr2c_aff = aff;
    h->zr2c_scratch = scr;
    return h;
}
//! The same, with a four-step child of one thread.
static struct vfft_plan_s *_zr2c_build_route(const vfft_cfg_t *cfg, int N, int route,
                                             const vfft_il_cand_t *child, const _zr2c_prime_t *pr,
                                             struct vfft_wisdom_s *fsS)
{
    return _zr2c_build_route_ft(cfg, N, route, child, pr, fsS, NULL);
}

/*! The execute of a zr2c plan: two transforms, two placements of the plan, and two placements
 *  of the child. The folds run in place (il/real/zr2c.h); the scratch is used only where an
 *  out-of-place child needs a second array. */
static void _exec_zr2c(struct vfft_plan_s *h, const double *sre, double *dre)
{
    const int N = h->N, top = N / 4;
    const double *aS = h->zr2c_aff, *aC = h->zr2c_aff + (top + 1);
    const double *bS = h->zr2c_aff + 2 * (top + 1);
    const double *bC = h->zr2c_aff + 3 * (top + 1);
    const struct vfft_zr2c_kid_s *kid = h->zr2c_kid;
    size_t xs = (size_t)N + 2;
    /* The fold runs on the threads of the plan when the race chose that. It never does on the
     * clone of a batch: the flag is set only on a plan of one transform raced at T > 1. */
    const int fmt = h->zr2c_fold_mt && h->nthreads > 1;
    const int fT = fmt ? thread_pool_workers_for(h->nthreads) : 1;
#define ZR2C_FWD(zi, xo) do { if (fmt) _zr2c_fold_mt((zi), (xo), aS, aC, N, 0, fT); \
                              else _zr2c_fold_fwd((zi), (xo), aS, aC, N, 1, xs, xs); } while (0)
#define ZR2C_BWD(xi, zo) do { if (fmt) _zr2c_fold_mt((xi), (zo), bS, bC, N, 1, fT); \
                              else _zr2c_fold_bwd((xi), (zo), bS, bC, N, 1, xs, (size_t)N); } while (0)
    if (fmt || (h->nthreads > 1 && _zr2c_kid_threaded(kid)))
        _vfft_pool_arm(h->nthreads); //! the pool of the plan, which the threaded forms expect
    if (h->transform == VFFT_R2C)
    {
        if (h->zr2c_route == 0)
        {
            //! The child from sre to dre, and the fold in place in dre.
            if (h->placement == VFFT_OUTOFPLACE)
            {
                (void)_zr2c_kid_exec(kid, sre, dre, 0);
                ZR2C_FWD(dre, dre);
            }
            else
            {
                //! In place: the child from the array to the scratch; the fold goes back.
                (void)_zr2c_kid_exec(kid, sre, h->zr2c_scratch, 0);
                ZR2C_FWD(h->zr2c_scratch, dre);
            }
        }
        else
        {
            /* The copy is decided by the pointers (dre != sre), and not by the placement of the
             * plan. The child runs on dre here. With the placement as the test, an in-place plan
             * that is called with a separate dre would transform what dre held, and never read
             * sre. Placement 0 reads sre in the same call. With the pointers as the test, both
             * placements of the child give the same answer, whichever the row holds. */
            if (dre != sre)
                memcpy(dre, sre, (size_t)N * sizeof(double));
            (void)_zr2c_kid_exec(kid, dre, dre, 0);
            ZR2C_FWD(dre, dre);
        }
    }
    else //! C2R: the half spectrum in sre to N reals in dre
    {
        //! The fold from sre to the scratch, and the child from the scratch to dre.
        if (h->zr2c_route == 0)
        {
            ZR2C_BWD(sre, h->zr2c_scratch);
            (void)_zr2c_kid_exec(kid, h->zr2c_scratch, dre, 1);
        }
        else
        {
            //! The fold from sre to dre, which may be one array; the child in place on dre.
            ZR2C_BWD(sre, dre);
            (void)_zr2c_kid_exec(kid, dre, dre, 1);
        }
    }
#undef ZR2C_FWD
#undef ZR2C_BWD
}

/*! Records a zr2c plan on the real row of its transform, placement and thread count: the
 *  placement of the child, how the fold runs, and the description of the child. A plan of
 *  the prime engine that was raced with its method set by hand (VFFT_ILPR_METHOD) is not the
 *  result of a race, and is never recorded, as on the row of the prime engine. Returns -1
 *  when nothing is recorded. */
static int _zr2c_bank(struct vfft_wisdom_s *W, const vfft_cfg_t *cfg, int N,
                      const struct vfft_plan_s *h, double ns)
{
    vw2_zr2c_child_t ch;
    if (!W || W->vw2_off_oop || !h->zr2c_kid)
        return -1;
    if (h->zr2c_kid->c.route == VFFT_K1_IL_PRIME && vfft_dev_switch("VFFT_ILPR_METHOD"))
        return -1;
    _zr2c_child_of_kid(&ch, h->zr2c_kid);
    return vw2_real_il_bank_zr2c(&W->vw2, N, cfg->transform == VFFT_C2R, cfg->placement == VFFT_INPLACE,
                                 _vfft_plan_threads(cfg), h->zr2c_route, h->zr2c_fold_mt, &ch, ns);
}

/*! Sets the threaded form of the row on a child that was built from it, at T: that of the prime
 *  engine, or that of ZTURN-T or of the flat chain, with its width. The form of a four-step
 *  is its build for T (_zr2c_kid_build). A form that can no longer be set leaves the child
 *  serial, with a warning. _ztt_mt_replay_or_race in il/rank1/k1_commit.h does the same
 *  for a complex plan. */
static void _zr2c_kid_mt_bind(struct vfft_zr2c_kid_s *k, int T, const vw2_zr2c_child_t *ch, int N)
{
    const int v = (ch->mt >= 1 && ch->mt <= 2) ? ch->mt : 0;
    int ok = 1;
    if (k->ilp)
        ok = vfft_ilprime_mt_bind(k->ilp, T, ch->mt);
    else if (k->b.ztt)
    {
        if (v == 2 && ch->mt_tw > 0 && !vfft_ztt_set_tile(k->b.ztt, (size_t)ch->mt_tw))
            ok = 0;
        if (!ok || !vfft_ztt_mt_bind(k->b.ztt, T, v))
            ok = 0;
    }
    else if (k->b.ifd)
    {
        vfft_ilfd_plan_t *p = k->b.ifd;
        p->mt = v;
        p->mt_t = T;
        p->mt_tw = ch->mt_tw;
        if (v == 2 && ch->mt_tw > 0 && !vfft_ilfd_apply_tw(p, ch->mt_tw))
            ok = 0;
        if (!ok || !vfft_ilfd_mt_bind(p, T))
            ok = 0;
        if (!ok)
            p->mt = 0;
    }
    if (!ok)
        _vfft_warn("the zr2c child's banked threaded form (il_mt=%d il_mt_tw=%d) does not bind at N=%d T=%d -- its "
                   "child runs serial", ch->mt, ch->mt_tw, N, T);
}

/*! Builds the real plan that the record of a child names (that of the row, or that of a raced
 *  plan, from _zr2c_child_of_kid): the placement of the child, how the fold runs, and the
 *  child built from the description; at T with its threaded form, when the record has one.
 *  Returns NULL when the record cannot be built as it is written; that includes a four-step
 *  child for T whose child raced. */
static struct vfft_plan_s *_zr2c_build_child(const vfft_cfg_t *cfg, int N, int route, int fmt, const vw2_zr2c_child_t *ch)
{
    const int T = _vfft_plan_threads(cfg);
    vfft_il_cand_t c;
    _zr2c_prime_t pr;
    _zr2c_fst_t ft;
    struct vfft_wisdom_s *fsS = NULL;
    struct vfft_plan_s *h;
    if (!_zr2c_prime_of_child(&pr, ch))
        return NULL;
    memset(&ft, 0, sizeof ft);
    //! The four-step for T threads: its split and its chain at T, and the rows of its child at T.
    if (ch->route == VFFT_K1_IL_FS && ch->mt > 0 && T > 1)
    {
        if ((N / 2) % ch->mt)
            return NULL;
        ft.T = T;
        ft.N1 = ch->mt;
        ft.N2 = (N / 2) / ch->mt;
        ft.form = ch->mtsb_n >= 2;
        if (ft.form)
        {
            memcpy(ft.sb, ch->mtsb, sizeof(int) * (size_t)ch->mtsb_n);
            ft.sbn = ch->mtsb_n;
        }
        if (!(fsS = _zr2c_fs_store_t(ch->fs, ft.N1, ft.N2, route, T)))
            return NULL;
    }
    else if (ch->route == VFFT_K1_IL_FS && !(fsS = _zr2c_fs_store(ch->fs, ch->R1, ch->R2, route)))
        return NULL;
    _zr2c_cand_of_child(&c, ch);
    h = _zr2c_build_route_ft(cfg, N, route, &c, &pr, fsS, ft.T > 1 ? &ft : NULL);
    if (h)
    {
        h->zr2c_fold_mt = fmt && T > 1;
        //! The threaded form of the row for the child, at T.
        if (T > 1 && ch->mt > 0 && ch->route != VFFT_K1_IL_FS)
            _zr2c_kid_mt_bind(h->zr2c_kid, T, ch, N);
    }
    return h;
}

/*! Builds the plan that the row names, with its child built from the rows on it. Returns NULL
 *  when the row is missing. These count as missing too: a zr2c row without the rows of a
 *  child, a child by the prime engine without the plan of that engine, a four-step child
 *  without the rows of its child, and rows that can no longer be built. */
static struct vfft_plan_s *_zr2c_replay(const vfft_cfg_t *cfg, int N, struct vfft_wisdom_s *W)
{
    int route, fmt;
    vw2_zr2c_child_t ch;
    if (!W || W->vw2_off_oop)
        return NULL;
    if (!vw2_real_il_lookup_zr2c(&W->vw2, N, cfg->transform == VFFT_C2R, cfg->placement == VFFT_INPLACE,
                                 _vfft_plan_threads(cfg), &route, &fmt, &ch))
        return NULL;
    return _zr2c_build_child(cfg, N, route, fmt, &ch);
}

/*!
 * @brief Races the threaded form of the child at T threads. The child keeps the winner;
 *        returns 1 when that is a threaded form.
 *
 * Why. With a child on one thread, a threaded real plan threads only its fold, and gains
 * almost nothing from its threads. So the complex engine of the child runs its own race at
 * T, on the plan of the child, in the placement of the child:
 * @verbatim
 *   ZTURN-T      serial, by blocks, or by tiles at every tile width that it allows
 *                (il/rank1/ztt_mt.h)
 *   flat chain   serial, by blocks, or by tiles at its widths (il/rank1/il_flatdit_mt.h)
 *   four-step    every split at T (_k1fs_mt_split_race in il/rank1/k1_commit.h). There is
 *                no serial candidate, as for the complex four-step at T: the child of one
 *                thread is the candidate of the plain zr2c
 * @endverbatim
 * It runs in the one threaded candidate of the create, zr2c+mt (il/real/zrp_build.h), beside
 * the threaded fold. A child by the prime engine races its convolution there instead
 * (vfft_ilprime_mt_race). W lends the rows of the row plans of the four-step
 * (VFFT_HIGHN_PLAN=borrow).
 */
static int _zr2c_kid_mt_race(struct vfft_plan_s *h, const vfft_cfg_t *cfg, int T, const struct vfft_wisdom_s *W)
{
    struct vfft_zr2c_kid_s *k = h->zr2c_kid;
    const int n = k->n;
    if (T < 2 || k->ilp)
        return 0;
    if (k->b.ztt || k->b.ifd)
    {
        const size_t nb = (size_t)2 * n * sizeof(vfft_real);
        vfft_real *zi = (vfft_real *)vfft_aligned_alloc(nb);
        vfft_real *zo = (vfft_real *)vfft_aligned_alloc(nb);
        size_t i;
        if (!zi || !zo)
        {
            vfft_aligned_free(zi);
            vfft_aligned_free(zo);
            return 0;
        }
        for (i = 0; i < 2 * (size_t)n; i++)
            zi[i] = 1.0 + 1e-6 * (double)(i & 1023);
        _vfft_pool_arm(T);
        //! ZTURN-T: the tile widths at T, with the width of one thread among them.
        if (k->b.ztt)
        {
            vfft_ztt_plan_t *p = k->b.ztt;
            size_t cands[VFFT_ZTT_MAX_NF + 1], tw = 0;
            int nc = vfft_ztt_mt_tile_cands(p, cands, VFFT_ZTT_MAX_NF), q, have = 0;
            for (q = 0; q < nc; q++)
                have |= (cands[q] == p->tile);
            if (p->tile && !have && (size_t)n / p->tile >= 2)
                cands[nc++] = p->tile;
            //! The child runs in place: the candidates run on one buffer.
            if (k->inplace)
            {
                memcpy(zo, zi, nb);
                vfft_ztt_mt_race(p, T, zo, zo, NULL, cands, nc, &tw);
            }
            else
                vfft_ztt_mt_race(p, T, zi, zo, NULL, cands, nc, &tw);
        }
        else
        {
            //! The flat chain. Out of place: the run in place uses the same lists of calls.
            vfft_ilfd_plan_t *p = k->b.ifd;
            int mt_tw = 0;
            vfft_ilfd_mt_race(p, T, p->tw, zi, zo, &mt_tw);
            p->mt_tw = mt_tw;
        }
        vfft_aligned_free(zi);
        vfft_aligned_free(zo);
        return _zr2c_kid_threaded(k);
    }
    /* The four-step: every split at T. The children of the candidates race into a copy of the
     * store of the child, which holds the rows of its row plans. */
    if (k->b.fs && k->c.route == VFFT_K1_IL_FS)
    {
        struct vfft_wisdom_s *mS = k->fsS ? _k1fs_store_dup(k->fsS) : _k1fs_store_new();
        vfft_k1fs_plan_t *w;
        vfft_cfg_t c2;
        _zr2c_kid_cfg(cfg, n, k->inplace, &c2);
        w = _k1fs_mt_split_race(NULL, mS, W, &c2, n, k->c.il_scr, k->inplace, T);
        if (!w)
            return 0;
        vfft_k1fs_destroy(k->b.fs); //! the child of one thread; its store stays
        k->b.fs = w;                //! it holds the store of the race: its child at T
        return 1;
    }
    return 0;
}

/*! Tells whether N/2 is in the range where the four-step with a prime side exists at T threads
 *  and not on one thread: a composite with a prime factor above the radices of the chains,
 *  which splits with a prime side, between VFFT_K1FS_PRIME_MIN_N and VFFT_K1FS_MIN_N. There
 *  the complex create races the four-step at T (_k1_il_t_race in il/rank1/k1_commit.h). The
 *  race of the child runs on one thread, where the four-step is not offered, so zr2c and
 *  zr2c+mt keep a child of the whole length there, threaded in its own form. Above
 *  VFFT_K1FS_MIN_N the race on one thread includes the four-step, and its splits
 *  at T are raced by zr2c+mt. */
static inline int _zr2c_prime_t_band(int n, int T)
{
    return T > 1 && vfft_k1fs_prime_composite(n) && vfft_k1fs_band_t(n, T) && !vfft_k1fs_band_t(n, 1);
}
/*! Builds the real plan whose child is the four-step built for T threads, in one placement of
 *  the child. It is the race of the splits of the threaded complex create: every split of
 *  N/2 is built for T on one private store, into which the rows of its row plans are copied
 *  first (_k1_il_fs_warm_t, _k1fs_mt_split_race). The winner is the child, and holds that
 *  store, with its child at T, as the four-step child of zr2c+mt does (_zr2c_kid_mt_race).
 *  The create checks it, and races it in its role beside zr2c and zr2c+mt (the candidate
 *  zr2c+fs in il/real/zrp_build.h). As the winner it is recorded as that child
 *  (_zr2c_child_of_kid: il_mt is the N1 of the split, with its child at T), and built again
 *  at T (_zr2c_build_child). Returns NULL when no split can be built. W lends the rows of
 *  the row plans (VFFT_HIGHN_PLAN=borrow). */
static struct vfft_plan_s *_zr2c_build_fs_t(const vfft_cfg_t *cfg, int N, int route, int T,
                                            const struct vfft_wisdom_s *W)
{
    const int n = N / 2;
    struct vfft_wisdom_s *mS = _k1fs_store_new();
    struct vfft_zr2c_kid_s *k;
    vfft_k1fs_plan_t *w;
    vfft_cfg_t c2, wc;
    if (!mS)
        return NULL;
    _zr2c_kid_cfg(cfg, n, route, &c2);
    wc = c2;
    wc.wisdom = (vfft_wisdom *)mS;
    wc.wisdom_write = 0;
    wc.recalibrate = 0;
    //! The rows of the row plans come before the race: else a nested create would race them.
    _k1_il_fs_warm_t(mS, W, &wc, n, T);
    w = _k1fs_mt_split_race(NULL, mS, W, &c2, n, 0, route, T); //! takes mS over
    if (!w)
        return NULL;
    if (!(k = (struct vfft_zr2c_kid_s *)calloc(1, sizeof *k)))
    {
        vfft_k1fs_destroy(w);
        return NULL;
    }
    k->c.route = VFFT_K1_IL_FS;
    k->c.R1 = w->N1;
    k->c.R2 = w->N2;
    k->b.fs = w; //! it holds the store of the race: its child at T
    k->n = n;
    k->inplace = route;
    return _zr2c_compose(cfg, N, route, k);
}

//! One of the two candidates of the race of the placements: a finished plan and its buffers.
typedef struct { struct vfft_plan_s *h; const double *s0; double *b; } _zr2c_arm_t;
//! Runs the candidate. In a role: the whole pass of the plan around it.
static void _zr2c_arm_run(void *v)
{
    _zr2c_arm_t *c = (_zr2c_arm_t *)v;
    if (_real_il_role_run(c->h))
        return;
    _exec_zr2c(c->h, c->s0, c->b);
}
/*! Creates the zr2c plan: set by hand, read from the row, or raced. In the race, the child of
 *  each placement is raced in its role; then the two whole real plans run through
 *  _exec_zr2c, and the faster is taken. Nothing is recorded here: the race of the engines of
 *  the create records the winner of the length, zr2c included (il/real/zrp_build.h). *oom is
 *  set to 1, and NULL returned, when the race of a child ran out of memory: a warning is
 *  given, and the create refuses. */
static struct vfft_plan_s *_zr2c_build(const vfft_cfg_t *cfg, int N,
                                       struct vfft_wisdom_s *W, int *oom)
{
    *oom = 0;
    //! The four-step candidates of the child borrow their rows from this store.
    _zr2c_race_W = (W && !W->vw2_off_oop) ? W : NULL;
    //! 1. Set by hand (VFFT_ZR2C_ROUTE): it comes before the row, and is never recorded.
    {
        const char *e = vfft_dev_switch("VFFT_ZR2C_ROUTE");
        if (e && e[0])
            return _zr2c_build_route(cfg, N, atoi(e) != 0, NULL, NULL, NULL);
    }
    const int def = (cfg->placement == VFFT_INPLACE) ? 1 : 0;
    const int slot = ((cfg->transform == VFFT_C2R) << 1) | (cfg->placement == VFFT_INPLACE);

    //! 2. The row.
    if (W && !cfg->recalibrate)
    {
        struct vfft_plan_s *h = _zr2c_replay(cfg, N, W);
        if (h)
            return h;
    }

    //! 3. The race. A replay refuses here: the row of the route did not build.
    if (vfft_replay_refuse("the 1D real row %s n=%d pl=%s T=%d: its route through the complex child (route=, zr2c) "
                           "does not build from the row", cfg->transform == VFFT_C2R ? "c2r" : "r2c", N,
                           cfg->placement == VFFT_INPLACE ? "ip" : "oop", _vfft_plan_threads(cfg)))
        return NULL;
    _vfft_create_race_count++; //! counted: this create measures
    vfft_il_cand_t c0, c1;
    _zr2c_prime_t p0, p1, pc;  //! pc: the plan of the prime engine, raced once for both placements
    struct vfft_wisdom_s *f0, *f1;
    memset(&pc, 0, sizeof pc);
    struct vfft_plan_s *h0 = NULL, *h1 = NULL;
    double kns = _zr2c_kid_race(cfg, N, 0, &c0, &p0, &f0, &pc);
    //! Out of memory: refused, with the warning of the race.
    if (kns < 0.0)
    {
        *oom = 1;
        return NULL;
    }
    h0 = kns < 1e17 ? _zr2c_build_route(cfg, N, 0, &c0, &p0, f0) : NULL;
    kns = _zr2c_kid_race(cfg, N, 1, &c1, &p1, &f1, &pc);
    if (kns < 0.0)
    {
        if (h0)
            vfft_destroy((vfft_plan)h0);
        *oom = 1;
        return NULL;
    }
    h1 = kns < 1e17 ? _zr2c_build_route(cfg, N, 1, &c1, &p1, f1) : NULL;
    if (!h0 || !h1) //! one placement can be built: it runs
        return h0 ? h0 : h1;

    size_t xs = (size_t)N + 2;
    double *a = (double *)vfft_aligned_alloc((xs * 8 + 63) & ~(size_t)63);
    double *b = (double *)vfft_aligned_alloc((xs * 8 + 63) & ~(size_t)63);
    if (!a || !b)
    {
        vfft_aligned_free(a);
        vfft_aligned_free(b);
        vfft_destroy((vfft_plan)(def ? h0 : h1));
        return def ? h1 : h0;
    }
    unsigned sd = 0x243f6a88u ^ (unsigned)N ^ (unsigned)(slot << 8);
    for (size_t i = 0; i < xs; i++)
    {
        sd = sd * 1664525u + 1013904223u;
        a[i] = (double)(sd >> 8) / (double)(1u << 24) - 0.5;
        sd = sd * 1664525u + 1013904223u;
        b[i] = (double)(sd >> 8) / (double)(1u << 24) - 0.5;
    }
    const double *s0 = (cfg->placement == VFFT_OUTOFPLACE) ? a : b;
    //! The two runs that size the repeats are also the untimed runs; a sample is about 300 us.
    double t0 = vfft_now_ns();
    _exec_zr2c(h0, s0, b);
    double e0 = vfft_now_ns() - t0;
    t0 = vfft_now_ns();
    _exec_zr2c(h1, s0, b);
    double e1 = vfft_now_ns() - t0;
    double est = e0 > e1 ? e0 : e1;
    int reps = (int)(3.0e5 / (est > 1.0 ? est : 1.0));
    if (reps < 2)
        reps = 2;
    if (reps > 64)
        reps = 64;
    double n0, n1;
    {
        _zr2c_arm_t ca = { h0, s0, b }, cb = { h1, s0, b };
        const vfft_race_arm_t arms[2] = { { "route0", _zr2c_arm_run, &ca },
                                          { "route1", _zr2c_arm_run, &cb } };
        //! Nine rounds in alternating order; the median.
        const vfft_race_proto_t proto = { 9, reps, VFFT_RACE_MEDIAN, 1, 0, NULL, NULL };
        double ns[2];
        vfft_race_run(&proto, arms, 2, ns);
        n0 = ns[0];
        n1 = ns[1];
    }
    vfft_aligned_free(a);
    vfft_aligned_free(b);
    int win = (n1 < n0) ? 1 : 0; //! the faster placement, with no preference
    if (getenv("VFFT_ZRACE_VERBOSE"))
        fprintf(stderr, "[zr2c] N=%d %s %s route race: reps=%d "
                        "alt-order median | oop-il=%.0f nat-ip=%.0f -> "
                        "route=%d\n",
                N, cfg->transform == VFFT_C2R ? "c2r" : "r2c",
                cfg->placement == VFFT_INPLACE ? "ip" : "oop",
                reps, n0, n1, win);
    if (win)
    {
        vfft_destroy((vfft_plan)h0);
        return h1;
    }
    vfft_destroy((vfft_plan)h1);
    return h0;
}

#endif // VFFT_TRANSFORMS_REAL_ZR2C_BUILD_H
