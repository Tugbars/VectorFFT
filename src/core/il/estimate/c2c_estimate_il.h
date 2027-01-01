/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/*!
 * @file c2c_estimate_il.h
 * @brief The estimate create (VFFT_FLAG_ESTIMATE): a 1D interleaved complex plan built from
 *        the recipe of the formulas, through the ordinary create, with nothing measured.
 *
 * The recipe is that of il/estimate/estimate_il.h. The other requests of the estimate (rank 2
 * and up, the lane-major batches, the real transforms) are in the files that this one
 * includes at its end; they use its trial build, its create and its checks.
 *
 * vfft_create (vfft_api.h) calls _vfft_create_estimate for a request that it accepted and
 * sent to the estimate (_vfft_api_translate, _vfft_api_estimates), with VFFT_FLAG_ESTIMATE
 * or by default. That reads this machine, computes the recipe
 * (est_plan_1d), and builds it (est_build_c2c), in five steps.
 *
 * 1. The trial build. A row that the create cannot build as it is written is no error for
 * the create: it marks the row as stale, and races (il/rank1/c2c_oop_create_il.h,
 * il/rank1/c2c_ip_create_il.h). So the constructors of the create run on the recipe first,
 * on one thread, and what they build is destroyed. The child of a four-step is a nested
 * create, so it is checked without one: its column chain by the resolver of the 2D plans,
 * and its row plan by this same trial build.
 *
 * 2. The rows. The recipe is written as the rows that a race would record (est_put_rows),
 * into a store that is held in memory only (vfft_child_store_new in
 * il/wisdom/wisdom2_child.h). The rows are then marked as not new (vw2_disown): from there
 * on, a row that is marked new is one that the create recorded.
 *
 * 3. The create. The ordinary create of the library (_vfft_create_cfg) runs on that store,
 * as a nested create, so that it saves nothing. It builds the plan from the rows, binds the
 * executor and holds the pool, as for any plan from a stored row. The store of the caller is
 * not opened (for the estimate, vfft_create opens no directory), and the store of the library
 * is not loaded, because the request names its store. The whole build, from the trial build
 * to the end of the create, is a replay (common/support/replay.h): no developer switch of the
 * environment is read; where the create would drop a row of the recipe and race, it refuses
 * there, before it reads the clock, with the key of the row and the rule (the outcome
 * EST_DIVERGED); and an allocation that fails is a refusal that names it (EST_NOPLAN), never
 * a smaller plan or a race for one.
 *
 * 4. Nothing measured. Four things are read before the trial build and after the create, as
 * the proof: the count of the creates that raced (_vfft_create_race_count: only a create
 * races, and the build holds the create lock); the count of the measurement scopes that this
 * thread entered (_vfft_scope_count_thread); the count of the rows of the private store; and
 * the count of the wisdom stores that this thread loaded, the library's own or that of a
 * directory (_vfft_store_loads_thread). They count what this create did: another thread that
 * enters a scope (vfft_measure_begin) or loads the store of the library first
 * (vfft_wisdom_folder, vfft_wisdom_report) takes no create lock, and is not counted. On any
 * change, the plan is destroyed and the create refuses. A row that the create recorded again
 * under its key without measuring (il/rank1/k1_commit.h, il/rank2/il2d_tier.h) is compared
 * with the row that was written:
 * another content means that the plan is not that of the recipe, and it is destroyed and
 * refused too.
 *
 * 5. The plan of the recipe. The plan has to hold the engine of the recipe, and every
 * threaded form that the recipe names has to be set: a form that cannot be set leaves the
 * plan serial, without a message. A contiguous batch (howmany > 1) is the wrapper of the
 * create over the plan of one transform. On one thread it builds no copy, and runs that
 * plan once for each transform. On T threads the row of the batch itself (eng=tcb tcmt=,
 * written from est_batch_whole) says in which of the two ways the copies run, and the
 * wrapper has to run in that way. The recipe is checked against the plan that the wrapper
 * holds and, with whole transforms for each thread, against the first copy too
 * (est__batch_one).
 *
 * An estimate create never returns a plan for which something was measured.
 *
 * The check on the store of the library sees its first load only. Once the process has
 * loaded it (any create without a wisdom directory), a nested create that used the default
 * store would read it unseen. None does: every nested create of the interleaved library
 * names its store (il/rank1/k1_fourstep.h, il/rank1/k1_commit.h, il/rank2/il2d_tier.h).
 *
 * vfft_api.h includes this file after the table of the directory stores, which it reads.
 * The engines, the creates and the store are defined above it.
 */
#ifndef VFFT_IL_C2C_ESTIMATE_IL_H
#define VFFT_IL_C2C_ESTIMATE_IL_H

#include "il/estimate/estimate_il.h"

/*! The start of the estimate's own refusals, in vfft_error(); a check that the estimate shares
 *  with the measuring create keeps the text of that check. The estimate plans a request
 *  whether the caller named VFFT_FLAG_ESTIMATE or took it by default (_vfft_api_estimates in
 *  vfft_api.h), so the text names the planner, not the flag. */
#define EST_WARN_PREFIX "vfft_create: estimate: "

//! The outcome of a build.
enum
{
    EST_BUILT = 0,    //!< a plan, built from the recipe with nothing measured
    EST_REFUSED = 1,  //!< the recipe cannot be built as it is written
    EST_MEASURED = 2, //!< the create measured, or read a store; the plan is destroyed
    EST_SERIAL = 3,   //!< a threaded form of the recipe was not set; the plan is destroyed
    EST_NOPLAN = 4,   //!< the create built no plan, and measured nothing
    /*! The create recorded a row of the recipe again with another content, without measuring:
     *  the plan is not that of the recipe, and is destroyed. */
    EST_REWRITTEN = 5,
    /*! The create would not take a row of the recipe as it is written, and refused there,
     *  having measured nothing (common/support/replay.h). A refusal after which something was
     *  measured is EST_MEASURED. */
    EST_DIVERGED = 6
};

//! What the checks of a build saw.
typedef struct
{
    int status;                  //!< EST_*
    long races, scopes;          //!< their change over the build; 0 for EST_BUILT
    int rows_before, rows_after; //!< the rows of the private store before and after the create
    int rewritten;               //!< rows that the create recorded again without measuring
    int changed;                 //!< of those, rows whose content is not that of the recipe
    char rewritten_key[192];     //!< the key of the first such row (of the first changed one)
} est_build_report_t;

//! The trial build.

//! Defined below.
static inline int est__preflight(const est_recipe_t *rc, const est_request_t *rq, char *why, size_t whylen);

/*! Copies the value of the token `name`, from a text of tokens joined by spaces, to out.
 *  Returns 0 when the token is absent. */
static inline int est__fs_get(const char *fs, const char *name, char *out, size_t cap)
{
    const size_t ln = strlen(name);
    const char *p = fs;
    while (p && *p)
    {
        while (*p == ' ') p++;
        if (!strncmp(p, name, ln) && p[ln] == '=')
        {
            const char *v = p + ln + 1;
            const size_t n = strcspn(v, " ");
            if (n >= cap) return 0;
            memcpy(out, v, n);
            out[n] = 0;
            return 1;
        }
        p = strchr(p, ' ');
    }
    return 0;
}
/*! Reads the row plan of the child of a four-step as a recipe: the plan of N2, in place, in
 *  natural order, on one thread (il/rank1/k1_fourstep.h). The tokens may be written in
 *  either of two ways: fs_row_ and fs_row_bwd_, or fs_rp_<i>_ under fs_rp_k<i>, as a 2D
 *  create records them. The row of the method of a plan of the prime engine (role=method;
 *  the four-step with a prime side has one) gives the recipe its method, its inner plan,
 *  and the child of a four-step inner plan (its fs_ tokens). The Rader stage of a flat
 *  chain gives il_rd and il_rdw. Returns 0 when the text holds no row plan. */
static inline int est__fs_row_recipe(const char *fs, est_recipe_t *rr)
{
    char buf[4096], *sp = buf, *t, rowp[24] = "fs_row_", bwdp[24] = "fs_row_bwd_", methp[24] = "";
    int have = 0, i;
    size_t foff = 0;
    memset(rr, 0, sizeof *rr);
    if (strlen(fs) >= sizeof buf)
        return 0;
    memcpy(buf, fs, strlen(fs) + 1);
    //! As a 2D create records them: which row is the plan, and which its backward companion.
    while ((t = vw2__tok(&sp)) != NULL)
        if (!strncmp(t, "fs_rp_k", 7) && (i = atoi(t + 7)) > 0)
        {
            if (strstr(t, "dir=bwd")) snprintf(bwdp, sizeof bwdp, "fs_rp_%d_", i);
            else if (strstr(t, "role=method")) snprintf(methp, sizeof methp, "fs_rp_%d_", i);
            else if (strstr(t, "place=ip") && strstr(t, "ord=nat")) snprintf(rowp, sizeof rowp, "fs_rp_%d_", i);
        }
    memcpy(buf, fs, strlen(fs) + 1);
    sp = buf;
    while ((t = vw2__tok(&sp)) != NULL)
    {
        char *eq = strchr(t, '=');
        const char *nm, *v;
        int a[10], n;
        if (!eq) continue;
        *eq = 0;
        v = eq + 1;
        //! The row of the method: the method, the inner plan, the child of a four-step inner plan.
        if (methp[0] && !strncmp(t, methp, strlen(methp)))
        {
            nm = t + strlen(methp);
            if (!strcmp(nm, "eng")) rr->prime.method = !strcmp(v, "rader") ? 1 : !strcmp(v, "bluestein") ? 2 : 0;
            else if (!strcmp(nm, "in")) snprintf(rr->prime.in_kind, sizeof rr->prime.in_kind, "%s", v);
            else if (!strcmp(nm, "in_sh")) snprintf(rr->prime.in_shape, sizeof rr->prime.in_shape, "%s", v);
            else if (!strcmp(nm, "in_tw")) rr->prime.in_tw = atoi(v);
            else if (!strncmp(nm, "fs_", 3))
            {
                const int w = snprintf(rr->fs + foff, sizeof rr->fs - foff, "%s%s=%s", foff ? " " : "", nm, v);
                if (w > 0 && (size_t)w < sizeof rr->fs - foff) foff += (size_t)w;
            }
            continue;
        }
        //! The backward companion: its forms are the il_bkv of the plan.
        if (!strncmp(t, bwdp, strlen(bwdp)))
        {
            if (!strcmp(t + strlen(bwdp), "il_kv")) rr->il_bkv = atoi(v);
            continue;
        }
        if (strncmp(t, rowp, strlen(rowp)))
            continue;
        nm = t + strlen(rowp);
        have = 1;
        if (!strcmp(nm, "il_route")) rr->k1_il_route = vw2__oop_name_idx(vw2_oop_il_name, VW2_OOP_IL_ROUTE_MAX + 1, v);
        else if (!strcmp(nm, "il_pair") && vw2__oop_split_ints(v, a, 2) == 2) { rr->il_R1 = a[0]; rr->il_R2 = a[1]; }
        else if (!strcmp(nm, "il_chain") && vw2__oop_split_ints(v, a, 3) == 3) memcpy(rr->il_c3, a, sizeof rr->il_c3);
        else if (!strcmp(nm, "il_flat") && (n = vw2__oop_split_ints(v, a, VFFT_ILFD_MAX_K)) >= 2) { memcpy(rr->il_fl, a, sizeof(int) * (size_t)n); rr->il_fl_n = n; }
        else if (!strcmp(nm, "il_forms")) snprintf(rr->il_flf, sizeof rr->il_flf, "%s", v);
        else if (!strcmp(nm, "il_tw")) rr->il_tw = atoi(v);
        else if (!strcmp(nm, "il_ztt") && (n = vw2__oop_split_ints(v, a, VFFT_ZTT_MAX_NF)) >= 2) { memcpy(rr->il_zt, a, sizeof(int) * (size_t)n); rr->il_zt_n = n; }
        else if (!strcmp(nm, "il_zcp") && (n = vw2__oop_split_ints(v, a, VFFT_ZCP_MAX_NF)) >= 1) { memcpy(rr->il_zc.chain, a, sizeof(int) * (size_t)n); rr->il_zc.nf = n; }
        else if (!strcmp(nm, "il_line")) rr->il_zc.line = atoi(v);
        else if (!strcmp(nm, "il_group")) rr->il_zc.group = atoi(v);
        else if (!strcmp(nm, "il_kv")) rr->il_kv = atoi(v);
        else if (!strcmp(nm, "il_rd") && (n = vw2__oop_split_ints(v, a, VFFT_ILRD_MAX_NST < 10 ? VFFT_ILRD_MAX_NST : 10)) >= 1) { memcpy(rr->il_rd, a, sizeof(int) * (size_t)n); rr->il_rd_n = n; }
        else if (!strcmp(nm, "il_rdw")) rr->il_rdw = atoi(v);
    }
    //! The tile width has one token for all engines, and ZCP keeps it in its shape.
    if (rr->k1_il_route == VFFT_K1_IL_ZCP)
    {
        rr->il_zc.tile = rr->il_tw;
        rr->il_tw = 0;
    }
    return have;
}
/*! The trial build of the child of a four-step. The child cannot be built without its nested
 *  create, but its two plans can be checked without one. The column chain of the 2D child,
 *  fs_chain, has to multiply to N1 and to resolve with the resolver of the 2D plans; else
 *  the 2D create races its column chains, or a Bluestein column (il/rank2/il2d_tier.h); and
 *  it has no more stages than the door builds as written under the key of the child, whose
 *  thread count is T (est_chain_cap). Its row plan at N2 has to pass this trial build as the
 *  plan that it is: in place, in natural order, on one thread (il/rank1/k1_fourstep.h).
 *  Returns 0, or -1 with the reason. */
static inline int est__fs_preflight(const char *fs, int n1, int n2, int T, char *why, size_t whylen)
{
    char v[96];
    int R[8], m, cap;
    vfft_il2p_fn ff[8], fb[8];
    est_recipe_t rr;
    est_request_t q2;
    if (!est__fs_has_child(fs))
        return est_refuse(why, whylen, "the four-step %dx%d carries no child (fs_*)", n1, n2);
    if (!est__fs_get(fs, "fs_chain", v, sizeof v) || (m = vw2__oop_split_ints(v, R, 8)) < 1 || est_prod(R, m) != n1 ||
        !_il2d_resolve(R, m, ff, fb))
        return est_refuse(why, whylen, "the four-step's column chain fs_chain=%s does not resolve at N1 = %d "
                          "(il2d_cols.h:93-113): the 2D tier would race its column",
                          est__fs_get(fs, "fs_chain", v, sizeof v) ? v : "?", n1);
    if (m > (cap = est_chain_cap(n1, T)))
        return est_refuse(why, whylen, "the four-step's column chain fs_chain=%s has %d stages at N1 = %d, where the "
                          "door builds at most %d as written under the key of the child at T = %d: the 2D tier would "
                          "race its column", v, m, n1, cap, T);
    /* A chain with an odd radix is built from its row only when the row holds the result of
     * its race against a Bluestein column (fs_blu=0: the chain won); else the 2D create runs
     * that race (il/rank2/il2d_tier.h). A stage with several column forms is built from the
     * row only when the row holds the forms. */
    {
        int s, odd = 0, multi = 0;
        const char *nm[VFFT_IL2P_COL_MAXFORMS];
        for (s = 0; s < m; s++)
        {
            if (R[s] & 1) odd = 1;
            if (vfft_il2p_col_forms(R[s], 0, nm) > 1) multi = 1;
        }
        if (odd && (!est__fs_get(fs, "fs_blu", v, sizeof v) || atoi(v) != 0))
            return est_refuse(why, whylen, "the four-step's column chain at N1 = %d carries an odd radix and its 2D row "
                              "no N1 arm verdict fs_blu=0: the 2D tier would race it against a Bluestein column", n1);
        if (multi && (!est__fs_get(fs, "fs_forms", v, sizeof v) || !_il2d_apply_forms(R, m, v, ff, fb)))
            return est_refuse(why, whylen, "the four-step's column chain at N1 = %d has a stage with several column "
                              "forms and its 2D row no fitting fs_forms: the 2D tier would race them", n1);
    }
    if (!est__fs_row_recipe(fs, &rr))
        return est_refuse(why, whylen, "the four-step's 2D child carries no row plan at N2 = %d", n2);
    memset(&q2, 0, sizeof q2);
    q2.N = n2;
    q2.transform = VFFT_C2C;
    q2.order = VFFT_ORDER_NATURAL;
    q2.placement = VFFT_PLACEMENT_IN;
    q2.nthreads = 1;
    if (est__preflight(&rr, &q2, v, sizeof v))
        return est_refuse(why, whylen, "the four-step's row plan at N2 = %d does not build: %s", n2, v);
    return 0;
}
/*! Tells whether a four-step inner plan of the prime engine has the length that it must
 *  have. It is checked before the nested create: with a wrong M the build from the row
 *  fails, and the create races the inner plans of the prime engine (il/rank1/k1_commit.h).
 *  Rader's method: M = N - 1 (il/rank1/il_prime.h; _ilprime_fs_inner_build in
 *  il/rank1/k1_commit.h). Bluestein's method: an even M >= 2N - 1. */
static inline int est__prime_inner_len_ok(int N, int method, long M)
{
    if (method == 1)
        return M == (long)N - 1;
    return M >= 2L * N - 1 && !(M & 1);
}
/*! The trial build: the constructors of the create, in its order, on the recipe at one
 *  thread; the plans are destroyed again. Returns 0 when the recipe can be built as it is
 *  written, or -1 with the reason. */
static inline int est__preflight(const est_recipe_t *rc, const est_request_t *rq, char *why, size_t whylen)
{
    const int N = rq->N, T = rq->nthreads > 1 ? rq->nthreads : 1, ip = (rq->placement == VFFT_PLACEMENT_IN);
    const int scr = (rq->order == VFFT_ORDER_SCRAMBLED);
    int R1, R2;
    if (est__c2c_shape(rc, N, &R1, &R2, why, whylen))
        return -1;
    switch (rc->k1_il_route)
    {
    case VFFT_K1_IL_MONO:
        /* Out of place: the kernel of the form (il/rank1/c2c_oop_create_il.h). In place: the
         * in-place kernel of the form, which for form 0 is the plain
         * kernel (_k1_il_mono_candidate in il/rank1/k1_commit.h). */
        if (ip ? (!vfft_k1_mono_il_ip_fn(N, rc->il_kv, 0) || !vfft_k1_mono_il_ip_fn(N, rc->il_kv, 1))
               : (!vfft_k1_mono_il_form_fn(N, rc->il_kv, 0) || !vfft_k1_mono_il_form_fn(N, rc->il_kv, 1)))
            return est_refuse(why, whylen, "no solo kernel at N = %d (form %d, %s)", N, rc->il_kv,
                              ip ? "in place" : "out of place");
        return 0;
    case VFFT_K1_IL_2P_PURE:
    {
        //! The pair and its kernel forms; the executor also needs the backward kernels to resolve.
        vfft_il2p_plan_t *p = vfft_il2p_create(N, R1, R2);
        int bad;
        if (!p)
            return est_refuse(why, whylen, "the pair %d.%d does not build (vfft_il2p_create)", R1, R2);
        bad = vfft_il2p_apply_kv_forms(p, rc->il_kv) != 0 ||
              (rc->il_bkv && vfft_il2p_apply_kv_forms_bwd(p, rc->il_bkv) != 0) || !vfft_il2p_bwd_resolves(p);
        vfft_il2p_destroy(p);
        if (bad)
            return est_refuse(why, whylen, "the pair %d.%d: il_kv 0x%x / backward 0x%x names a kernel this build lacks",
                              R1, R2, rc->il_kv, rc->il_bkv);
        return 0;
    }
    case VFFT_K1_IL_CHAIN3:
    {
        //! The three-stage chain and its kernel forms.
        vfft_il3p_plan_t *p = vfft_il3p_create(N, rc->il_c3[0], rc->il_c3[1], rc->il_c3[2]);
        int bad;
        if (!p)
            return est_refuse(why, whylen, "chain3 %d.%d.%d does not build (vfft_il3p_create)", rc->il_c3[0], rc->il_c3[1],
                              rc->il_c3[2]);
        bad = vfft_il3p_apply_kv_forms(p, rc->il_kv) != 0 || (rc->il_bkv && vfft_il3p_apply_kv_forms_bwd(p, rc->il_bkv) != 0);
        vfft_il3p_destroy(p);
        if (bad)
            return est_refuse(why, whylen, "chain3: il_kv 0x%x / backward 0x%x names a kernel this build lacks", rc->il_kv,
                              rc->il_bkv);
        return 0;
    }
    case VFFT_K1_IL_FLAT:
    {
        //! Natural: the chain, bwd_ok, the forms, the tile. Scrambled: vfft_ilfd_create_scr_of.
        vfft_ilfd_plan_t *p;
        if (scr)
            p = vfft_ilfd_create_scr_of(N, rc->il_fl, rc->il_fl_n, rc->il_flf, rc->il_tw);
        else
        {
            p = vfft_ilfd_create_chain(N, rc->il_fl, rc->il_fl_n);
            if (p && (!p->bwd_ok || (rc->il_flf[0] && !vfft_ilfd_apply_forms(p, rc->il_flf)) ||
                      (rc->il_tw > 0 && !vfft_ilfd_apply_tw(p, rc->il_tw))))
            {
                vfft_ilfd_destroy(p);
                p = NULL;
            }
            //! The inner chain and the window of the Rader stage, set as the create sets them.
            if (p && rc->il_rd_n > 0)
            {
                int rs = 0;
                if (!p->has_rd || !vfft_ilrd_get_inner(p, &rs, NULL, NULL, NULL) ||
                    !vfft_ilrd_set_inner(p, rs, rc->il_rd, rc->il_rd_n, (size_t)rc->il_rdw))
                {
                    vfft_ilfd_destroy(p);
                    p = NULL;
                }
            }
        }
        if (!p)
            return est_refuse(why, whylen, "the flat chain does not build as written (forms \"%s\", tile %d, Rader "
                              "window %d, %s class)", rc->il_flf, rc->il_tw, rc->il_rdw, scr ? "scrambled" : "natural");
        vfft_ilfd_destroy(p);
        return 0;
    }
    case VFFT_K1_IL_ZTT:
    {
        /* The chain and the tile of ZTURN-T. The create treats a row below the lower limit of
         * the policy (il/planning/policy_il.h) as one that it cannot use, and races; so that
         * limit is refused here first. */
        vfft_ztt_plan_t *p;
        if (N < VFFT_POLICY_ZTT_MIN_N)
            return est_refuse(why, whylen, "ZTURN-T below its floor %d at %d lanes", VFFT_POLICY_ZTT_MIN_N, VFFT_IL_VW);
        p = vfft_ztt_create_chain_ord(N, rc->il_zt, rc->il_zt_n, scr);
        if (p && rc->il_tw > 0 && !vfft_ztt_set_tile(p, (size_t)rc->il_tw))
        {
            vfft_ztt_destroy(p);
            p = NULL;
        }
        if (!p)
            return est_refuse(why, whylen, "the ZTURN-T chain with tile %d does not build (%s class)", rc->il_tw,
                              scr ? "scrambled" : "natural");
        vfft_ztt_destroy(p);
        return 0;
    }
    case VFFT_K1_IL_ZCP:
        return 0; //! est__c2c_shape asked the engine itself: a legal shape has all its kernels
    case VFFT_K1_IL_FS:
    {
        /* A nested create: the range and the split, the condition of the super-band form
         * (il/rank1/k1_fourstep.h), a split at T that is in the list of the race
         * (il/rank1/k1_commit.h), and the child. */
        int n1, n2;
        if (!vfft_k1fs_band_t(N, T)) //! the range at T, with the prime sides
            return est_refuse(why, whylen, "N = %d is outside the four-step's band at T = %d", N, T);
        if (rc->il_kv == 1 && !scr && R2 % 16)
            return est_refuse(why, whylen, "the four-step's super-band form needs N2 %% 16 == 0");
        if (T > 1)
        {
            int a[VFFT_K1FS_MAX_SPLITS], bb[VFFT_K1FS_MAX_SPLITS], i, ok = 0;
            const int ns = vfft_k1fs_splits(N, a, bb, VFFT_K1FS_MAX_SPLITS);
            for (i = 0; i < ns; i++)
                if (a[i] == rc->il_mt) ok = 1;
            if (!ok)
                return est_refuse(why, whylen, "the threaded split il_mt=%d is not one of the four-step's splits of %d",
                                  rc->il_mt, N);
        }
        (void)est__fs_split(rc, N, T, &n1, &n2);
        /* The conditions of the super-band form (il/rank1/k1_fourstep.h): its chain multiplies
         * to N1 and resolves; its first radix is even, from 4 to 16; and its last stage has a
         * width from 4 to 32 that tiles N1. */
        if (!scr && rc->il_zt_n >= 2 && (T > 1 || rc->il_kv == 1))
        {
            vfft_il2p_fn ff[8], fb[8];
            const int sbn = rc->il_zt_n, R0 = rc->il_zt[0], wl = rc->il_zt[sbn - 1];
            if (sbn > 8 || est_prod(rc->il_zt, sbn) != n1 || n2 % 16 || R0 < 4 || R0 > 16 || (R0 & 1) || wl < 4 ||
                wl > 32 || n1 % (R0 * wl) || !_il2d_resolve(rc->il_zt, sbn, ff, fb))
                return est_refuse(why, whylen, "the super-band chain does not fit the split %dx%d", n1, n2);
        }
        return est__fs_preflight(rc->fs, n1, n2, T, why, whylen); //! the child at T (est_fs_route)
    }
    case VFFT_K1_IL_PRIME:
    {
        /* What the prime engine accepts (il/planning/policy_il.h), and its own build as the
         * create makes it from a row (_ilprime_create_banked in il/rank1/k1_commit.h:
         * _ilprime_desc_parse, and then _ilprime_build_with). */
        _ilprime_inner_desc_t d;
        vfft_ilprime_plan_t *p;
        int n1, n2;
        if (!vfft_policy_prime_cell(N) || vfft_policy_prime_cell_unservable(N))
            return est_refuse(why, whylen, "N = %d is not a prime cell the door serves", N);
        if (rc->prime.method == 1 && !vfft_policy_is_prime(N))
            return est_refuse(why, whylen, "Rader needs a prime N");
        if (!_ilprime_desc_parse(&d, rc->prime.in_kind, rc->prime.in_shape, rc->prime.in_tw))
            return est_refuse(why, whylen, "the prime cell's inner \"%s %s\" does not parse", rc->prime.in_kind,
                              rc->prime.in_shape);
        //! A four-step inner plan is a nested create: its range, its length, its child.
        if (d.kind == 4)
        {
            if (!est__split_of(rc->prime.in_shape, &n1, &n2) || !vfft_k1fs_inner_band(n1 * n2))
                return est_refuse(why, whylen, "the four-step inner %s is outside the band", rc->prime.in_shape);
            if (!est__prime_inner_len_ok(N, rc->prime.method, (long)n1 * n2))
                return est_refuse(why, whylen, "the four-step inner %dx%d is not a %s length at N = %d", n1, n2,
                                  rc->prime.method == 1 ? "Rader" : "Bluestein", N);
            if (est__fs_preflight(rc->fs, n1, n2, 1, why, whylen))
                return -1;
            //! At T > 1 also the child at T, which the row of T holds.
            return T > 1 ? est__fs_preflight(rc->fs_t, n1, n2, T, why, whylen) : 0;
        }
        p = _ilprime_build_with(N, rc->prime.method == 1, &d);
        if (!p)
            return est_refuse(why, whylen, "%s with the inner %s %s does not build", rc->prime.method == 1 ? "Rader" : "Bluestein",
                              rc->prime.in_kind, rc->prime.in_shape);
        vfft_ilprime_destroy(p);
        return 0;
    }
    default:
        return est_refuse(why, whylen, "route %d is not one the door replays", rc->k1_il_route);
    }
}

//! The plan that the create built.

/*! Returns 1 when the plan holds the engine of the recipe and, at T > 1, the threaded form
 *  that the recipe names is set. The create in place sets the pointers of the engine only
 *  (il/rank1/c2c_ip_create_il.h), so the engine is read from those in both placements.
 *  *serial = 1: the engine is right, and its threaded form was not set. */
static inline int est__check_plan(const struct vfft_plan_s *h, const est_recipe_t *rc, const est_request_t *rq,
                                  int *serial, char *why, size_t whylen)
{
    const int T = rq->nthreads > 1 ? rq->nthreads : 1;
    int want_mt = rc->il_mt, got_mt = 0, ok;
    *serial = 0;
    switch (rc->k1_il_route)
    {
    case VFFT_K1_IL_MONO: ok = h->k1_mono_ilf != 0; break;
    case VFFT_K1_IL_2P_PURE: ok = h->k1il2p != NULL; break;
    case VFFT_K1_IL_CHAIN3: ok = h->k1il3p != NULL; break;
    case VFFT_K1_IL_FLAT: ok = h->k1ilfd != NULL; if (ok) got_mt = h->k1ilfd->mt; break;
    case VFFT_K1_IL_ZTT: ok = h->k1ztt != NULL; if (ok) got_mt = h->k1ztt->mt; break;
    case VFFT_K1_IL_ZCP:
        ok = h->k1zcp != NULL && vfft_zcp_shape_same(&h->k1zcp->shape, &rc->il_zc);
        if (ok) got_mt = h->k1zcp->T > 1;
        break;
    case VFFT_K1_IL_PRIME: ok = h->k1ilpr != NULL; if (ok) got_mt = h->k1ilpr->mt; break;
    case VFFT_K1_IL_FS:
        ok = h->k1fs != NULL && h->k1fs->N1 == (T > 1 ? rc->il_mt : rc->il_R1);
        want_mt = got_mt = 0;
        break;
    default: ok = 0; break;
    }
    if (!ok)
    {
        est_refuse(why, whylen, "the door built another engine than the recipe's (%s)", vw2_oop_il_name[rc->k1_il_route]);
        return 0;
    }
    //! The Rader stage of the plan has to hold the inner chain and the window of the recipe.
    if (rc->k1_il_route == VFFT_K1_IL_FLAT && rc->il_rd_n > 0)
    {
        int s = 0, Rs[VFFT_ILRD_MAX_NST], nst = 0, W = 0;
        if (!vfft_ilrd_get_inner(h->k1ilfd, &s, Rs, &nst, &W) || nst != rc->il_rd_n ||
            memcmp(Rs, rc->il_rd, sizeof(int) * (size_t)nst) || W != rc->il_rdw)
        {
            est_refuse(why, whylen, "the door's Rader stage is not the recipe's (window %d against %d)", W, rc->il_rdw);
            return 0;
        }
    }
    if (T > 1 && want_mt != got_mt)
    {
        *serial = 1;
        est_refuse(why, whylen, "the threaded arm il_mt=%d did not bind (bound %d)", want_mt, got_mt);
        return 0;
    }
    return 1;
}

//! Tells whether the build serves the request: one transform, or a contiguous batch of them.
static inline int est__batch_ok(const vfft_cfg_t *cfg)
{
    return cfg->howmany <= 1 || cfg->batch_geom != VFFT_BATCH_LANE_MAJOR;
}
/*! Checks a contiguous batch (howmany > 1). The create serves it as a wrapper over the plan
 *  of one transform: at rank 1 the wrapper of contiguous transforms (tcb, in vfft.c), and at
 *  rank 2 and 3 the queue of planes or of volumes (pq_inner, il/rank2/fft2d_create_il.h).
 *  On one thread it builds no copy, and the batch is that plan, run once for each
 *  transform. On T threads it runs in the way that the recipe chose (est_batch_whole),
 *  which is read from the row of the batch and never raced. whole = 1: the copies take
 *  whole transforms (the slabs at rank 1, tc_mt; the queue, pq_mt). Otherwise all the
 *  threads work on each transform in turn: the copies of rank 1 stay idle, and the queue
 *  has none. *one receives the plan of one transform, against which the recipe is
 *  checked; with a howmany of 1 that is the plan itself. Returns 0, or
 *  -1 with the reason. */
static inline int est__batch_one(const struct vfft_plan_s *h, const vfft_cfg_t *cfg, int whole,
                                 const struct vfft_plan_s **one, char *why, size_t whylen)
{
    const int T = cfg->nthreads > 1 ? cfg->nthreads : 1;
    *one = h;
    if (cfg->howmany <= 1)
        return 0;
    if (cfg->dims < 2 ? !h->tcb || h->K != cfg->howmany || (T == 1 && (h->tcbw_n || h->tcb0)) || h->tc_mt != whole ||
                            (whole && h->tcbw_n < 1)
                      : !h->pq_inner || h->pq_n != cfg->howmany || (T == 1 && h->pq_wn) || h->pq_gn || h->pq_mt != whole ||
                            (whole && h->pq_wn < 1))
        return est_refuse(why, whylen, "the door did not serve the batch of %zu on %d thread(s) %s", cfg->howmany, T,
                          whole ? "with whole transforms per thread" : "as the plan of one transform, run once per transform");
    *one = cfg->dims < 2 ? h->tcb : h->pq_inner;
    return 0;
}

//! The rows as they were written.

//! Compares two strings, for qsort.
static int est__cmp_str(const void *a, const void *b) { return strcmp(*(const char *const *)a, *(const char *const *)b); }
/*! The content of a row as one text: its content tokens (section 1 of a row), as
 *  name=value, sorted and joined by spaces. So a row that is recorded again with its tokens
 *  in another order reads the same. Allocated; NULL when memory runs out. */
static inline char *est__payload_text(const vw2_rec_t *r)
{
    size_t len = 1, off = 0;
    int i, n = 0;
    char **v, *pool, *out;
    for (i = 0; i < r->ntok; i++)
        if (r->tok[i].sect == 1)
            len += strlen(r->tok[i].name) + strlen(r->tok[i].val) + 2;
    v = (char **)vfft_plain_malloc(((size_t)r->ntok + 1) * sizeof *v);
    pool = (char *)vfft_plain_malloc(len);
    out = (char *)vfft_plain_malloc(len);
    if (!v || !pool || !out)
    {
        free(v);
        free(pool);
        free(out);
        return NULL;
    }
    for (i = 0; i < r->ntok; i++)
        if (r->tok[i].sect == 1)
        {
            v[n++] = pool + off;
            off += (size_t)sprintf(pool + off, "%s=%s", r->tok[i].name, r->tok[i].val) + 1;
        }
    qsort(v, (size_t)n, sizeof *v, est__cmp_str);
    out[0] = 0;
    for (i = 0, off = 0; i < n; i++)
        off += (size_t)sprintf(out + off, "%s%s", i ? " " : "", v[i]);
    free(v);
    free(pool);
    return out;
}
//! A row of a store as it was written: its key, and its content as text.
typedef struct { vw2_key_t key; char *pay; } est__snap_t;
//! Frees a list of n such rows.
static inline void est__snap_free(est__snap_t *s, int n)
{
    int i;
    for (i = 0; s && i < n; i++)
        free(s[i].pay);
    free(s);
}
//! Copies the rows of a store. Returns NULL when memory runs out.
static inline est__snap_t *est__snap_take(const vw2_store_t *st)
{
    est__snap_t *s = (est__snap_t *)vfft_plain_calloc((size_t)st->nrec + 1, sizeof *s);
    int i;
    if (!s)
        return NULL;
    for (i = 0; i < st->nrec; i++)
    {
        s[i].key = st->rec[i].key;
        if (!(s[i].pay = est__payload_text(&st->rec[i])))
        {
            est__snap_free(s, st->nrec);
            return NULL;
        }
    }
    return s;
}
//! Tells whether a row r that is marked new still has the content that was written under its key.
static inline int est__snap_same(const est__snap_t *s, int n, const vw2_rec_t *r)
{
    int i, same = 0;
    for (i = 0; i < n; i++)
        if (vw2_key_eq(&s[i].key, &r->key))
        {
            char *p = est__payload_text(r);
            same = p && !strcmp(p, s[i].pay);
            free(p);
            break;
        }
    return same;
}

//! The create and its checks.

/*! What the checks read: the creates that raced, the scopes that this thread entered, and the
 *  wisdom stores that this thread loaded. The races are counted for the process, and are still
 *  this create's: a race runs inside a create only, and the build holds the create lock. */
typedef struct { long races, scopes; int loads; } est__meter_t;
//! Reads them.
static inline void est__meter_read(est__meter_t *m)
{
    m->races = _vfft_create_race_count;
    m->scopes = _vfft_scope_count_thread;
    m->loads = _vfft_store_loads_thread;
}

/*! The create on the rows in S. It runs inside the build, which holds the create lock, raised
 *  _vfft_create_depth and started the replay (common/support/replay.h) before m0 was read. The
 *  rows of S are marked as not new, and copied as they were written. The ordinary create of
 *  the library runs on S with wisdom_write = 0: a row that it would not take is a refusal
 *  (EST_DIVERGED) before anything is measured, an allocation that fails is a refusal of memory
 *  (EST_NOPLAN), and no developer switch is read. Then the checks are read against m0: they
 *  stay as the proof, and the refusal says "measured nothing" only when they saw nothing.
 *  Returns the plan, or NULL with rep->status and the reason. The caller frees S: a plan keeps
 *  no pointer to it (il/wisdom/wisdom2_child.h). */
static inline struct vfft_plan_s *est__replay(struct vfft_wisdom_s *S, const vfft_cfg_t *cfg, const est__meter_t *m0,
                                              est_build_report_t *rep, char *why, size_t whylen)
{
    vfft_cfg_t c = *cfg;
    struct vfft_plan_s *h;
    est__snap_t *snap;
    est__meter_t m1;
    char did[160];
    int i, pre, measured;
    vw2_disown(&S->vw2);
    rep->rows_before = S->vw2.nrec;
    if (!(snap = est__snap_take(&S->vw2)))
    {
        rep->status = EST_REFUSED;
        est_refuse(why, whylen, "out of memory");
        return NULL;
    }
    c.wisdom = (vfft_wisdom *)S;
    c.wisdom_write = 0;
    c.recalibrate = 0;
    _vfft_err_buf[0] = 0;
    pre = vfft_replay_refused(); //! the trial build refused: the create then builds nothing
    h = (struct vfft_plan_s *)_vfft_create_cfg(&c);
    est__meter_read(&m1);
    rep->races = m1.races - m0->races;
    rep->scopes = m1.scopes - m0->scopes;
    rep->rows_after = S->vw2.nrec;
    //! A row marked new was recorded again by the create (as vfft_child_store_raced tests).
    for (i = 0; i < S->vw2.nrec; i++)
        if (S->vw2.rec[i].own)
        {
            const int same = est__snap_same(snap, rep->rows_before, &S->vw2.rec[i]);
            if (!rep->rewritten++ || (!same && !rep->changed))
                vw2__key_format(&S->vw2.rec[i].key, rep->rewritten_key, sizeof rep->rewritten_key);
            rep->changed += !same;
        }
    est__snap_free(snap, rep->rows_before);
    measured = rep->races || rep->scopes || rep->rows_after != rep->rows_before || m1.loads != m0->loads;
    if (measured)
        snprintf(did, sizeof did, "the create measured (races %ld, measuring scopes %ld, rows %d -> %d, wisdom "
                 "stores loaded %d)", rep->races, rep->scopes, rep->rows_before, rep->rows_after, m1.loads - m0->loads);
    else
        snprintf(did, sizeof did, "measured nothing");
    if (vfft_replay_out_of_memory())
    {
        rep->status = measured ? EST_MEASURED : EST_NOPLAN;
        est_refuse(why, whylen, "in %s%s%s, and %s", pre ? "the trial build of the recipe" : "the door's build of "
                   "the recipe", _vfft_err_buf[0] ? ": " : "", _vfft_err_buf, did);
    }
    else if (vfft_replay_refused())
    {
        rep->status = measured ? EST_MEASURED : EST_DIVERGED;
        est_refuse(why, whylen, "%s does not take the recipe as written: %s, and %s",
                   pre ? "the trial build" : "the door", vfft_replay_why(), did);
    }
    else if (rep->races || rep->scopes || rep->rows_after != rep->rows_before)
    {
        rep->status = EST_MEASURED;
        est_refuse(why, whylen, "the create measured (races %ld, measuring scopes %ld, rows %d -> %d): the recipe did "
                   "not replay as written", rep->races, rep->scopes, rep->rows_before, rep->rows_after);
    }
    else if (m1.loads != m0->loads)
    {
        rep->status = EST_MEASURED;
        est_refuse(why, whylen, "the create opened a wisdom store: estimate reads none");
    }
    else if (rep->changed)
    {
        rep->status = EST_REWRITTEN;
        est_refuse(why, whylen, "the door re-wrote %d recipe row(s) with another payload, measuring nothing (first: %s): "
                   "the plan is not the recipe", rep->changed, rep->rewritten_key);
    }
    else if (!h)
    {
        rep->status = EST_NOPLAN;
        est_refuse(why, whylen, "the door built no plan, measuring nothing: %s",
                   _vfft_err_buf[0] ? _vfft_err_buf : "no reason given");
    }
    else
        return h;
    if (h)
        vfft_destroy((vfft_plan)h);
    return NULL;
}

//! The build.

/*! Builds the plan of the recipe of rq, with nothing measured. Returns the plan, or NULL with
 *  the reason in why and the outcome in rep (which may be NULL). cfg is the request as
 *  vfft_create translated it (vfft_cfg_t: 1D, interleaved, complex; one transform or a
 *  contiguous batch of them); its store and its flag for saving are not used. A batch on T
 *  threads gets a row of its own, with the way that est_batch_whole chose. A four-step plan
 *  at T > 1 has no copies, so its batch keeps the threads of the plan. The create lock is
 *  held from the trial build to the end. The caller owns the plan (vfft_destroy);
 *  vfft_create then sets the entry of a threaded plan (vfft_api.h). */
static inline struct vfft_plan_s *est_build_c2c(const est_recipe_t *rc, const est_request_t *rq, const vfft_cfg_t *cfg,
                                                est_build_report_t *rep, char *why, size_t whylen)
{
    est_build_report_t lrep;
    struct vfft_wisdom_s *S = NULL;
    struct vfft_plan_s *h = NULL;
    const struct vfft_plan_s *h1;
    est__meter_t m0;
    int serial = 0, T, copies;
    if (!rep)
        rep = &lrep;
    memset(rep, 0, sizeof *rep);
    rep->status = EST_REFUSED;
    if (why && whylen)
        why[0] = 0;
    if (!rc || !rq || !cfg)
    {
        est_refuse(why, whylen, "no recipe, request or configuration");
        return NULL;
    }
    T = rq->nthreads > 1 ? rq->nthreads : 1;
    //! The copies of a batch on T threads; a four-step plan at T > 1 has none.
    copies = cfg->howmany > 1 && T > 1 && est_c2c_copies(rc);
    if (rq->transform != VFFT_C2C || cfg->transform != VFFT_C2C || cfg->dims > 1 || cfg->n[0] != rq->N ||
        !est__batch_ok(cfg) || cfg->layout != VFI_LAYOUT_IL || (cfg->nthreads > 1 ? cfg->nthreads : 1) != T ||
        (cfg->howmany > 1 ? cfg->howmany : 1) != (rq->howmany > 1 ? rq->howmany : 1))
    {
        est_refuse(why, whylen, "estimate builds one 1D interleaved c2c transform, or a contiguous batch of them, at "
                   "the recipe's thread count and batch");
        return NULL;
    }
    vfft_env_init();      //! the floating-point mode of a create, for the trial build
    _vfft_create_lock();  //! recursive; the trial build uses the statics of a create
    _vfft_create_depth++; //! inside a create, a read of the clock enters a scope
    vfft_replay_begin();  //! to the unlock: no developer switch, and nothing measured
    est__meter_read(&m0);
    if (est__preflight(rc, rq, why, whylen))
        goto out;
    if (!(S = vfft_child_store_new()))
    {
        est_refuse(why, whylen, "out of memory");
        goto out;
    }
    if (est_put_rows(&S->vw2, rc, rq, 1, why, whylen))
        goto out;
    //! The row of the batch itself, under the key that the wrapper reads (_tc_mt_decide in vfft.c).
    if (copies && vw2_tcmt_bank(&S->vw2, VW2_T_C2C, rq->N, cfg->howmany,
                                       vfft_policy_ord_k1(cfg, rq->N, cfg->placement == VFFT_INPLACE),
                                       cfg->placement == VFFT_INPLACE ? VW2_PL_IP : VW2_PL_OOP, _vw2_lay_of(cfg), rc->tcmt,
                                       T, 0.0) != VW2_OK)
    {
        est_refuse(why, whylen, "the batch's row (eng=tcb) was refused by its writer");
        goto out;
    }
    h = est__replay(S, cfg, &m0, rep, why, whylen);
    if (h && (est__batch_one(h, cfg, copies && rc->tcmt, &h1, why, whylen) ||
              !est__check_plan(h1, rc, rq, &serial, why, whylen)))
    {
        rep->status = serial ? EST_SERIAL : EST_NOPLAN;
        vfft_destroy((vfft_plan)h);
        h = NULL;
    }
    else if (h && copies && rc->tcmt)
    {
        //! The first copy runs the engine of the recipe in its form of one thread (_tc_slab_role).
        est_request_t q1 = *rq;
        int s1 = 0;
        q1.nthreads = 1;
        if (!est__check_plan(h->tcbw[0], rc, &q1, &s1, why, whylen))
        {
            rep->status = EST_NOPLAN;
            vfft_destroy((vfft_plan)h);
            h = NULL;
        }
    }
    if (h)
        rep->status = EST_BUILT;
out:
    vfft_child_store_free(S);
    vfft_replay_end(NULL, 0);
    if (--_vfft_create_depth == 0)
        _vfft_scope_create_done(); //! leaves a scope that a read of the clock entered
    _vfft_create_unlock();
    return h;
}

// Rank 2 and 3: the formulas and the build, on the pieces of this file.
#include "il/estimate/c2c_estimate_nd_il.h"
// The lane-major batches of rank 1 to 3, on the column pieces of the build of rank 2 and 3.
#include "il/estimate/c2c_estimate_lm_il.h"
// One 1D real transform, R2C or C2R, with the create and the checks of this file.
#include "il/estimate/real_estimate_il.h"
// The real transforms of rank 2 and 3, on the column pieces of that build and the 1D real estimate.
#include "il/estimate/real_estimate_nd_il.h"
// The lane-major real batch of rank 1, on the pieces of the lane-major file.
#include "il/estimate/real_estimate_lm_il.h"
// The real transforms of rank 4 to 7.
#include "il/estimate/real_estimate_rn_il.h"
// The float library, which has rules of its own and for one 1D transform only.
#include "il/estimate/c2c_estimate_f32.h"

/*! The estimate create of vfft_create, for every request that _vfft_api_estimates sends to
 *  the estimate (with VFFT_FLAG_ESTIMATE or without it): the order, the facts of this
 *  machine, the request, the recipe and the build. Every request but one 1D complex transform, or a
 *  contiguous batch of them, goes to the create of its own file. The developer switches of
 *  the environment steer measuring creates only: the build replays its rows with none of them
 *  read (common/support/replay.h). Returns NULL with the reason in the error record
 *  (vfft_error). */
static vfft_plan _vfft_create_estimate(const vfft_cfg_t *cfg)
{
    est_machine_t m;
    est_request_t rq;
    est_recipe_t rc;
    vfft_cfg_t twin;
    char why[640];
    struct vfft_plan_s *h;
    if (_vfft_nthreads_refused(cfg)) //! the limit of the thread count, as the measuring create
        return NULL;
    /* The order. Where scrambled order is not served (vfft_policy_scr_ok in
     * il/planning/policy_il.h), the request is refused before any formula, as the measuring
     * create refuses it (_vfft_create_inner in vfft.c). Where it is served, a request of rank
     * 2 or 3 is planned as its natural twin, for one transform and for every kind of batch:
     * scrambled order is a contract that natural order meets (the plan's own backward reads
     * it), and the recipes of rank 2 and above plan the natural passes. A 1D request keeps
     * the order: its recipe plans the chain of that order. */
    if (cfg->order == VFI_ORDER_SCRAMBLED)
    {
        if (!vfft_policy_scr_ok(cfg))
        {
            _vfft_warn("vfft_create: rank %d VFFT_%s at VFFT_ORDER_SCRAMBLED: scrambled order is served for "
                       "interleaved VFFT_C2C up to rank 3; ask VFFT_ORDER_NATURAL (the default)", cfg->dims,
                       _vfft_tname(cfg->transform));
            return NULL;
        }
        if (cfg->dims >= 2)
        {
            twin = *cfg;
            twin.order = VFI_ORDER_DEFAULT; //! what a request in natural order carries (_vfft_api_translate)
            cfg = &twin;
        }
    }
#ifndef VFFT_FLOAT
    /* The DCTs and the DSTs: the transforms inside the plan are planned here, and the plan
     * around them measures nothing.
     *
     *   DST-II, DST-III  il/real/dst.h: the two real transforms of N, as an R2C and a C2R
     *                    request
     *   DCT-I, DST-I     il/real/dct1_dst1.h: the real transform of the extended input, as
     *                    an R2C request
     *   DCT-II, DCT-III  il/real/dct.h: the two real transforms of N, as for the sine
     *                    transforms
     *   DCT-IV, DST-IV   il/real/dct4_dst4.h: a complex request of N/2 at an even N, and an
     *                    R2C request of N at an odd N
     *
     * The measuring create retains the pool for the plans that it builds (_vfft_create_cfg);
     * this plan is built here, so the retain is done here. */
    {
        vfft_plan hd = NULL;
        int r2r = 1;
        switch ((int)cfg->transform)
        {
        case VFFT_DST2: case VFFT_DST3: hd = _vfft_create_dst_il(cfg, NULL, 1); break;
        case VFFT_DCT1: case VFFT_DST1: hd = _vfft_create_type1_il(cfg, NULL, 1); break;
        case VFFT_DCT2: case VFFT_DCT3: hd = _vfft_create_dct_il(cfg, NULL, 1); break;
        case VFFT_DCT4: case VFFT_DST4: hd = _vfft_create_type4_il(cfg, NULL, 1); break;
        default: r2r = 0; break;
        }
        if (r2r)
        {
            if (hd)
            {
                struct vfft_plan_s *const hp = (struct vfft_plan_s *)hd;
                hp->pool_ref = hp->nthreads;
                thread_pool_plan_retain(hp->pool_ref);
            }
            return hd;
        }
    }
#endif
    memset(&m, 0, sizeof m);
    m.lanes = VFFT_IL_VW;
    m.l1d = vfft_cpu_l1d_bytes();
    m.l2 = vfft_cpu_l2_bytes();
    m.l3 = vfft_cpu_l3_bytes();
    m.cores = vfft_topology()->ncores;
    m.l1d_ways = (int)vfft_cpu_l1d_ways();
    m.l2_ways = (int)vfft_cpu_l2_ways();
    m.short_runs = vfft_cpu_short_runs();
#ifdef VFFT_FLOAT
    return _vfft_create_estimate_f32(&m, cfg);
#endif
    /* Rank 4 to 7: one transform, or a contiguous batch (il/estimate/real_estimate_rn_il.h).
     * A lane-major batch goes on to the next test. */
    if ((cfg->transform == VFFT_R2C || cfg->transform == VFFT_C2R) && cfg->dims >= 4 &&
        !(cfg->howmany > 1 && cfg->batch_geom == VFFT_BATCH_LANE_MAJOR))
        return _vfft_create_estimate_realn(&m, cfg);
    //! A real batch is lane-major by default at rank 1, and above it when the request says so.
    if ((cfg->transform == VFFT_R2C || cfg->transform == VFFT_C2R) && cfg->howmany > 1 &&
        (cfg->dims < 2 ? cfg->batch_geom != VFFT_BATCH_CONTIGUOUS : cfg->batch_geom == VFFT_BATCH_LANE_MAJOR))
        return _vfft_create_estimate_lmr(&m, cfg);
    if ((cfg->transform == VFFT_R2C || cfg->transform == VFFT_C2R) && cfg->dims >= 2)
        return _vfft_create_estimate_real_nd(&m, cfg);
    if (cfg->transform == VFFT_R2C || cfg->transform == VFFT_C2R)
        return _vfft_create_estimate_real(&m, cfg);
    if (cfg->howmany > 1 && cfg->batch_geom == VFFT_BATCH_LANE_MAJOR)
        return _vfft_create_estimate_lm(&m, cfg);
    if (cfg->dims >= 2)
        return _vfft_create_estimate_nd(&m, cfg);
    memset(&rq, 0, sizeof rq);
    rq.N = cfg->n[0];
    rq.transform = cfg->transform;
    rq.order = cfg->order == VFI_ORDER_SCRAMBLED ? VFFT_ORDER_SCRAMBLED : VFFT_ORDER_NATURAL;
    rq.placement = cfg->placement == VFFT_INPLACE ? VFFT_PLACEMENT_IN : VFFT_PLACEMENT_OUT;
    rq.nthreads = cfg->nthreads > 1 ? cfg->nthreads : 1;
    rq.howmany = cfg->howmany;
    if (est_plan_1d(&m, &rq, &rc, why, sizeof why))
    {
        _vfft_warn(EST_WARN_PREFIX "%s", why);
        return NULL;
    }
    h = est_build_c2c(&rc, &rq, cfg, NULL, why, sizeof why);
    if (!h)
        _vfft_warn(EST_WARN_PREFIX "%s", why);
    return (vfft_plan)h;
}

#endif // VFFT_IL_C2C_ESTIMATE_IL_H
