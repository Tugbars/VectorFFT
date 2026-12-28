/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/*!
 * @file real_estimate_nd_il.h
 * @brief The estimate create of a real transform of rank 2 or 3 (VFFT_FLAG_ESTIMATE; R2C and
 *        C2R, natural order, either placement, any thread count; one transform, or a
 *        contiguous batch): the row of the real create is written from formulas into a
 *        private store, and the create builds from it with nothing measured. With
 *        VFFT_FLAG_OWN_PITCH, one transform in place is planned at the caller's pitch.
 *
 * The row of a 2D real plan (il/wisdom/wisdom2_2d_il_reader.h). One row, t=r2c, is for both
 * directions; each direction has its choices under its own names, those of C2R with the
 * suffix _c2r.
 * @verbatim
 *   the column pass   at (N1, N2/2 + 1), natural: chain, forms, blu, rd and rdw, by
 *                     est_col_plan (il/estimate/estimate_nd_il.h), as for a complex plan.
 *                     On a Bluestein column: the turned prime pass by est__real_tpc, tpc
 *                     (or tpc_c2r), with its 1D plan under tpc_
 *   the band          wl = 0, no bands. At T > 1 the threaded choices of the column, cmt,
 *                     mtarm and msw, by the rule of est_mt_2d: threaded above the serial
 *                     bound (est__real_2d_serial), as strips at the width of est__msw_ahead_2d;
 *                     only in a form that runs threaded at T (_il2d_cols_mt_kind)
 *   the row pass      rx: the rows kernel (lm) where it exists, else the plain row pass
 *                     (door); and rxs. At T > 1 the rows kernel only within the serial
 *                     bound, and then on one thread (rxw)
 *   the column plan   cx: strided on a natural chain, else plain; and cxs
 *   one thread        the walk with the row pass folded in, tf (above the L2); the real
 *                     axis, raxis (n2); the skewed pass, csk (0); the pitch of the work
 *                     plane of C2R, cxp (0); and the C2R form in the caller's spectrum,
 *                     cxd (off)
 *   the row child     rp_ or rp_c2r_. At an even N2: the 1D real estimate at N2 (the plan
 *                     of one row of the row batch, at T), and at T > 1 the way of that
 *                     batch, tcmt (est_batch_whole). At an odd N2: the complex estimate at
 *                     N2, on one thread, out of place
 * @endverbatim
 * The rules that differ from those of a complex plan, and from the 1D real estimate, stand
 * at their choices in est_plan_2d_real and est_plan_3d_real.
 *
 * The builds (est_build_real_2d, est_build_real_3d; est_build_real_ndb for a batch) take the
 * steps of the 1D builds: the rows into a private store; the checks of est__replay (nothing
 * measured, and no row recorded again with another content); and the check of the plan
 * (the column chain, the row pass, the column plan, the forms of one thread only where the
 * recipe asks for them, the threaded choices, the row child). An estimate create never
 * returns a plan for which something was measured.
 *
 * il/estimate/c2c_estimate_il.h includes this file after il/estimate/real_estimate_il.h.
 */
#ifndef VFFT_IL_REAL_ESTIMATE_ND_IL_H
#define VFFT_IL_REAL_ESTIMATE_ND_IL_H

//! The recipe of one 2D real plane.
typedef struct est_plan2dr_s
{
    int N1, N2, T, c2r, ip;
    est_col_t col;           //!< [chain forms blu rd rdw tpc (_c2r)] at (N1, N2/2 + 1), natural
    est_recipe_t tpcp;       //!< [tpc_] N1, in place, natural order: with col.tpc == 1
    int wl;                  //!< [wl | wl_c2r] the band width in rows; 0: no bands
    int cmt, mtarm, msw;     //!< [cmt mtarm msw (_c2r)] T > 1: threaded; 1 strips; their width
    char rx[96], rxs[8];     //!< [rx rxs (_c2r)] the row pass, its stack alignment; empty: none
    char cx[16], cxs[8];     //!< [cx cxs (_c2r)] the column plan, its stack alignment; empty: none
    int tf, raxis, csk, cxp; //!< [tf (_c2r), raxis, csk, cxp_c2r] one thread; -1: not written
    int has_rxe;             //!< rxe holds the 1D real estimate at N2, for the row pass
    /*! The recipe of the engine of the row pass (one thread, out of place;
     *  il/rank2/il2d_real_plan.h). rx names it by est__rx_token; a zr2c engine has
     *  its child under rx_. */
    est_real_recipe_t rxe;
    //! raxis = 1 (n1): [rax_] the complex column chain at M = N1/2 over the N2 columns, scrambled.
    est_col_t rax_col;
    //! raxis = 1: [raxr_] the complex plan of N2 for the batch of the folded rows (out of place).
    est_recipe_t raxr;
    //! raxis = 1 with rax_col.tpc == 1: the 1D plan at M of that turned prime pass (tpc_ of rax_).
    est_recipe_t raxtpcp;
    int odd;                 //!< odd N2: the row child is the complex plan of N2
    est_real_recipe_t rp;    //!< even N2: the 1D real recipe of N2, at T
    est_recipe_t rpc;        //!< odd N2: the complex recipe of N2
    int tcmt;                //!< T > 1, even N2: the way of the row batch; -1: not written
    int rxw;                 //!< [rxw (_c2r)] T > 1: 1 runs the row pass on one thread
} est_plan2dr_t;
/*! The longest row of a prime N2, in bins (two cache lines), on which the row pass runs serial
 *  at T > 1, on a plane that the serial bound keeps serial (est_plan_2d_real). */
#define EST_REAL_RXW_BINS 8

/*! Tells whether the estimate takes the rows kernel at N2: the lengths of its kernels, with
 *  both instruction sets. They are 4 to 16, odd and even, in one piece; and in two passes,
 *  which a prime cannot be cut into, the composite lengths from 18 to 32, and 36 and 40. The
 *  kernel takes one row in each lane of a vector, where every other row pass transforms a
 *  row alone. Up to 32 points it is much faster than they are, at 8 lanes as at 4; at 36 and
 *  40 by a fifth to a third. At 48 the two passes are slower than the plain row pass for R2C
 *  out of place, so that length has no kernel. */
static inline int est__rows_lm_ok(int N2)
{
    if ((N2 >= 4 && N2 <= 16) || N2 == 36 || N2 == 40)
        return 1;
    return N2 >= 18 && N2 <= 32 && !vfft_policy_is_prime(N2);
}

/*! Writes a 1D real recipe as the token of the row pass (_il2d_rowx_name in
 *  il/rank2/il2d_real_plan.h). Returns 0 when the engine has no such token. */
static inline int est__rx_token(const est_real_recipe_t *r, char *b, size_t cap)
{
    char cs[64];
    int i, o = 0;
    if (!strcmp(r->eng, "zrm"))
        snprintf(b, cap, "zrm");
    else if (!strcmp(r->eng, "zrp"))
        snprintf(b, cap, "zrp_%d.%d_%c", r->zrp.R1, r->zrp.R2, r->zrp.form ? 'b' : 'a');
    else if (!strcmp(r->eng, "zttr"))
    {
        for (i = 0; i < r->zttr.nf && o < (int)sizeof cs - 4; i++)
            o += snprintf(cs + o, sizeof cs - o, "%s%d", i ? "." : "", r->zttr.chain[i]);
        snprintf(b, cap, "zttr_%s_t%zu_s%d", cs, r->zttr.tile, r->zttr.stk);
    }
    else if (!strcmp(r->eng, "zrf"))
    {
        vfft_zrf_chain_str(r->zrf.chain, r->zrf.K, cs, sizeof cs);
        snprintf(b, cap, "zrf_%s%s_w%d", cs, r->zrf.nomsz ? "_t" : "", r->zrf.tile > 0 ? r->zrf.tile : 0);
    }
    else if (!strcmp(r->eng, "zrb"))
    {
        if (r->zrb.tw > 0)
            snprintf(b, cap, "zrb_%d_%s:%s_t%d", r->zrb.M, r->zrb.kind, r->zrb.shape, r->zrb.tw);
        else
            snprintf(b, cap, "zrb_%d_%s:%s", r->zrb.M, r->zrb.kind, r->zrb.shape);
    }
    else if (!strcmp(r->eng, "zr2c"))
        snprintf(b, cap, "zr2c_r%d", r->zr2c.route);
    else
        return 0;
    return 1;
}

/*! Writes the token of the kernel forms of the column pass of a real plane, as the race of
 *  the create writes it (il/rank2/il2d_tier.h). The forms of R2C have, at the last stage,
 *  the kernels with half stores as well, so its token is written wherever such a kernel
 *  exists. Each stage takes the default of the create, names[0], the form with full
 *  stores, which is also what the races choose most often. */
static inline void est__col_forms_real(const int *R, int nst, int c2r, char *f, size_t cap)
{
    const char *nm[VFFT_IL2P_COL_MAXFORMS];
    est_sb_t s;
    int i, any = 0;
    est_sb_init(&s, f, cap);
    for (i = 0; i < nst; i++)
        if (vfft_il2p_col_forms(R[i], !c2r && i == nst - 1, nm) > 1)
            any = 1;
    if (!any)
        return;
    for (i = 0; i < nst; i++)
    {
        (void)vfft_il2p_col_forms(R[i], !c2r && i == nst - 1, nm);
        est_sb_add(&s, "%s%s", i ? "." : "", nm[0]);
    }
    if (s.len >= cap)
        f[0] = 0;
}

/*! The column chains of a tall real plane: one chain for each power of two from 512 to 8192,
 *  for both directions, at every row width. The formula of the complex plan starts with 32
 *  from 2048 on narrow rows, and takes est__pick with radix 8 at most elsewhere; the races
 *  of the real planner start with small radices, and these chains are faster. No one
 *  formula gives the five: each is the fastest chain at its length. */
static const struct { int N, nst, R[4]; } est_col_real_tall[] = {
    { 512, 2, { 16, 32, 0, 0 } },
    { 1024, 3, { 8, 4, 32, 0 } },
    { 2048, 3, { 8, 8, 32, 0 } },
    { 4096, 4, { 8, 8, 8, 8 } },
    { 8192, 3, { 8, 16, 64, 0 } },
};

/*! The column chain of N with the fewest stages. With two stages: the most balanced (the
 *  least sum of (log2 R)^2). With three or more: the largest radix in last place, and then
 *  the most balanced. On a tie: ascending, and then the order of the list. Returns the
 *  stage count; 0 when there is none. It is for the tall plane at
 *  T > 1 (est_plan_2d_real). */
static inline int est__col_fewest(int N, int *R)
{
    est_pool_t P;
    int i, best = -1;
    est__pool(N, &P);
    for (i = 0; i < P.n; i++)
    {
        int better;
        if (best < 0) { best = i; continue; }
        if (P.len[i] != P.len[best])
            better = P.len[i] < P.len[best];
        else if (P.len[i] >= 3 && P.c[i][P.len[i] - 1] != P.c[best][P.len[best] - 1])
            better = P.c[i][P.len[i] - 1] > P.c[best][P.len[best] - 1];
        else
        {
            const double a = est__sumsq(P.c[i], P.len[i]), b = est__sumsq(P.c[best], P.len[best]);
            if (a < b - 1e-9 || a > b + 1e-9) better = a < b;
            else better = est__inversions(P.c[i], P.len[i], 1) < est__inversions(P.c[best], P.len[best], 1);
        }
        if (better) best = i;
    }
    if (best < 0)
        return 0;
    memcpy(R, P.c[best], sizeof(int) * (size_t)P.len[best]);
    return P.len[best];
}

/*! Tells whether a stage s of the chain R of N fills a set of the L1 cache: its R[s] elements
 *  are N / (R[0] .. R[s]) rows of w complex values apart, and fall into
 *  4096 / gcd(stride, 4096) sets of L1d / 4096 lines. It is the count of a first axis of
 *  one stage, taken stage by stage. */
static inline int est__chain_crowds(const est_machine_t *m, int N, const int *R, int nst, long long w)
{
    long long L = N;
    for (int s = 0; s < nst; s++)
    {
        L /= R[s];
        const long long st = 16 * L * w, low = st & -st;
        if ((long long)R[s] * (low < 4096 ? low : 4096) > (long long)m->l1d)
            return 1;
    }
    return 0;
}

/*! The turned prime pass on a real column. A Bluestein column of N rows over `lanes` lanes at
 *  T threads takes the turned pass (the 1D plan of N on every lane, il/rank2/il2d_tier.h) at
 *  T > 1 from the fewest lanes that the pass threads (EST_ND_TPC_MT_LANES), or where the length
 *  M of the Bluestein exceeds this bound (N above 1024); else the Bluestein keeps the column.
 *  On threads the turned pass is several times faster: with fewer lanes than threads the
 *  Bluestein column runs on one thread. On one thread the turned pass is faster at the long
 *  lengths, and about equal to the Bluestein at the short ones. Where no 1D plan of N can be
 *  served (vfft_policy_c2c_1d_served) there is no turned pass, and the Bluestein keeps the
 *  column. */
#define EST_REAL_TPC_BLU_M 2048
//! Tells whether a Bluestein column of N over `lanes` lanes at T takes the turned prime pass.
static inline int est__real_tpc(int N, long long lanes, int T)
{
    if (!vfft_policy_c2c_1d_served(N))
        return 0;
    return (T > 1 && lanes >= EST_ND_TPC_MT_LANES) || est__blu_m(N) > EST_REAL_TPC_BLU_M;
}

/*! The form and the chain of the threaded column of a recipe, as the create will read them from
 *  the descriptor that it builds (_il2d_cols_form_of in il/rank2/il2d_tier.h). The column of a
 *  real plane is asked in natural order, so the chain is natural by the rule of the build,
 *  _il2d_col_nat_chain. The tile is left out: this estimate writes the plain column or the
 *  strips (mtarm 0 or 1), never the tile (mtarm 2), whose facts only the built descriptor
 *  has (_il2d_col_tile_serves). */
static inline void est__cmt_form_real(const est_plan2dr_t *p, _il2d_cmt_form_t *f)
{
    memset(f, 0, sizeof *f);
    f->natarm = p->mtarm;
    f->blu = p->col.blu > 0;
    f->tpc = p->col.tpc == 1;
    f->nst = p->col.nst;
    f->nat = _il2d_col_nat_chain(1, f->blu, p->col.nst);
    f->R0 = p->col.nst > 0 ? p->col.R[0] : 1;
    f->Rl = p->col.nst > 0 ? p->col.R[p->col.nst - 1] : 1;
    f->wl = p->wl;
}

struct est_plan2dr_s;
//! Defined below.
static inline int est_plan_rax_real(const est_machine_t *m, struct est_plan2dr_s *p, char *why, size_t whylen);

/* The serial bound of a 2D real plane at T > 1 (est__real_2d_serial). As for a 2D complex plan
 * (est__threads_2d in estimate_nd_il.h), a plane threads when the part of it that leaves the
 * calling thread is larger than a percentage of the L1 data cache. With w = min(T, N1,
 * N2/2 + 1) workers, that part is (w - 1) / w of the 16 N1 (N2/2 + 1) bytes of the spectrum,
 * and (w - 3/2) / w where the rows are on the rows kernel (est__rows_lm_ok). The percentage:
 *
 *   EST_REAL_MT_LM_PCT        the rows kernel
 *   EST_REAL_MT_LM_LARGE_PCT  the rows kernel, and N1 has a prime factor above 7
 *   EST_REAL_MT_ROWS_PCT      rows of the prime engine, and an odd N2 without the rows kernel
 *   EST_REAL_MT_PCT           every other plane
 *
 * Why. How many bytes save enough follows the work for each byte. The row pass of an odd N2
 * and the rows of the prime engine do several times the work of a chain. The rows kernel does
 * the least: it transforms a row in each lane of a vector. Only the plan of one thread has it
 * (est__plan_2d_real_s), and the plan of several threads does about 3/2 of its work: that is
 * the 3/2 in the part. Beside a column with a larger prime factor the rows are less of the
 * work, and the bound is lower. */
#define EST_REAL_MT_PCT 50           //!< percent of the L1d: every other plane
#define EST_REAL_MT_ROWS_PCT 20      //!< prime-engine rows; an odd N2 without the rows kernel
#define EST_REAL_MT_LM_PCT 200       //!< the rows kernel
#define EST_REAL_MT_LM_LARGE_PCT 100 //!< the rows kernel beside a larger prime factor
//! Tells whether a 2D real plane of N1 x N2 runs serial at T: one thread, or within the bound above.
static inline int est__real_2d_serial(const est_machine_t *m, int N1, int N2, int T)
{
    const int lm = est__rows_lm_ok(N2);
    const long long hp1 = N2 / 2 + 1, bytes = 16LL * N1 * hp1;
    int pct = EST_REAL_MT_PCT;
    long long w = T;
    if (N1 < w)
        w = N1;
    if (hp1 < w)
        w = hp1;
    if (lm)
        pct = est__smooth7(N1) ? EST_REAL_MT_LM_PCT : EST_REAL_MT_LM_LARGE_PCT;
    else if ((N2 & 1) || vfft_policy_prime_cell(N2))
        pct = EST_REAL_MT_ROWS_PCT;
    //! Both sides twice, for the 3/2.
    return w < 2 || 100 * bytes * (2 * w - (lm ? 3 : 2)) <= 2LL * pct * m->l1d * w;
}
/*! The recipe of one 2D real plane, from the machine, the plane and the request, with the
 *  answer of the serial bound given: serial = 1 keeps every pass of a request at T > 1 on one
 *  thread (est__real_2d_serial; nothing reads it at T = 1). The rules stand inside, each at
 *  its choice. Returns 0, or -1 with the reason. Pure. */
static inline int est__plan_2d_real_s(const est_machine_t *m, int N1, int N2, int c2r, int ip, int T, int serial,
                                      est_plan2dr_t *p, char *why, size_t whylen)
{
    const long long hp1 = N2 / 2 + 1, bytes = 16LL * N1 * hp1;
    const int c2r128wide = c2r && T <= 1 && N1 == 128 && bytes > (long long)m->l2 * 5 / 8;
    /* tallmt: the threaded column of a tall plane. tallplain: it runs plain over a chain of two
     * stages or more while the plane, and the scratch of the last stage of natural order, which
     * has the size of the plane, fit the L3. The create runs that plain column as the matched
     * partition, with one sweep of the plane for each stage. Above the L3, the one sweep of
     * the strips is faster. */
    const int tallmt = T > 1 && N1 != 2 && !serial && N1 >= 4LL * N2;
    const int tallplain = tallmt && (m->l3 <= 0 || 2 * bytes <= (long long)m->l3);
    //! The threads of the column: one where the plane is within the bound of the threaded column.
    const int Tc = T > 1 && !serial ? T : 1;
    char dummy[1];
    if (!why || !whylen) { why = dummy; whylen = sizeof dummy; }
    why[0] = 0;
    memset(p, 0, sizeof *p);
    if (est__machine_ok(m, why, whylen))
        return -1;
    if (N1 < 1 || N2 < 2)
        return est_refuse(why, whylen, "a %dx%d plane: a first axis of at least 1 point and rows of at least 2", N1, N2);
    if (!vfft_policy_il2d_real_rows_run(N1, N2))
        return est_refuse(why, whylen, "a %dx%d plane: the rows of an even N2 run as a batch of N1 1D real transforms, "
                          "and a batch of one row has no wrapper (vfft_policy_il2d_real_rows_run)", N1, N2);
    p->N1 = N1; p->N2 = N2; p->T = T > 1 ? T : 1; p->c2r = c2r; p->ip = ip;
    if (est_col_plan(m, N1, hp1, 1, &p->col, why, whylen))
        return -1;
    /* The turned prime pass, with its 1D plan of N1: in the place of a Rader stage by
     * est__prime_turned, and of a Bluestein column by est__real_tpc. The create offers the pass on
     * the first axis of a real plane, and races it for each direction (_il2d_tpc_admits and
     * _il2d_tpc_tok in il/rank2/il2d_tier.h). */
    if (!est__col_turned(m, &p->col, hp1, Tc))
        p->col.tpc = p->col.blu > 0 ? est__real_tpc(N1, hp1, p->T) : -1;
    if (p->col.tpc == 1 &&
        est__child_1d(m, N1, VFFT_PLACEMENT_IN, &p->tpcp, "the turned prime pass", why, whylen))
        return -1;
    est__rd_window(m, &p->col, Tc);
    /* A column pass of 8 to 64 points runs as one stage at any row width, where the formula of
     * the complex plan splits it on a wide row. It is the chain of the races at these
     * columns; it is faster on wide rows, and never slower. */
    if ((N1 == 8 || N1 == 16 || N1 == 32 || N1 == 64) && p->col.blu <= 0 && p->col.nst > 1)
    {
        p->col.R[0] = N1;
        p->col.nst = 1;
        p->col.rd_n = 0;
    }
    //! One thread: the chains of a tall real plane (est_col_real_tall).
    if (p->T == 1)
        for (int i = 0; i < EST_NELEM(est_col_real_tall); i++)
            if (est_col_real_tall[i].N == N1)
            {
                memcpy(p->col.R, est_col_real_tall[i].R, sizeof(int) * (size_t)est_col_real_tall[i].nst);
                p->col.nst = est_col_real_tall[i].nst;
            }
    /* The C2R column of 128 points on a plane above 5/8 of the L2: the plain column of two
     * stages, 16.8, which the races choose on every such plane. On smaller planes the column
     * as one kernel call (b816, below) stays the faster. */
    if (c2r128wide)
    {
        p->col.R[0] = 16;
        p->col.R[1] = 8;
        p->col.nst = 2;
    }
    /* The tall plane at T > 1. Where N1 >= 4 N2, the threaded column runs plain (mtarm = 0,
     * below) on the chain with the fewest stages (est__col_fewest). The races choose the
     * plain column on such planes, with chains such as 16.32, 64.64 and 3.8.64, and it is
     * much faster there. On a plane that is nearly square the strips stay: the plain column
     * is slower on it. Above the L3 (tallplain) the column keeps the strips,
     * and its own chain. */
    if (tallplain && p->col.blu <= 0 && p->col.rd_n == 0)
    {
        int R[8];
        const int k = est__col_fewest(N1, R);
        if (k > 0)
        {
            memcpy(p->col.R, R, sizeof(int) * (size_t)k);
            p->col.nst = k;
        }
    }
    /* A Bluestein column too: its inner chain at M is recorded as bluforms, and the create of
     * R2C adds the kernels with half stores at the last stage, as on any real column
     * (_il2d_forms_serve_key in il/rank2/il2d_tier.h). Without the token, an R2C plane whose
     * inner chain ends on a radix with such a kernel would race at the create. */
    est__col_forms_real(p->col.R, p->col.nst, c2r, p->col.forms, sizeof p->col.forms);
    /* The R2C column of 16 points over rows whose length is a multiple of 512: the kernel of
     * the last stage with half stores. It is faster there, and the races choose it. At other
     * row lengths it is slightly slower, and the columns of 8, 32 and 64 points
     * gain nothing from theirs. */
    if (!c2r && p->T == 1 && N1 == 16 && N2 % 512 == 0 && p->col.nst == 1)
    {
        const char *nm[VFFT_IL2P_COL_MAXFORMS];
        const int k = vfft_il2p_col_forms(16, 1, nm);
        for (int j = 1; j < k; j++)
            if (strchr(nm[j], 'h'))
            {
                snprintf(p->col.forms, sizeof p->col.forms, "%s", nm[j]);
                break;
            }
    }
    p->wl = 0;
    p->cmt = p->mtarm = p->msw = 0;
    //! The rule of est_mt_2d for the column, at the bytes of the real plane: threaded, as strips.
    if (p->T > 1 && N1 != 2 && !serial)
    {
        /* When the threaded column runs plain. A Rader column of one stage on a plane above the
         * L3 runs plain: the create walks one stage by ranges of lanes, one range for each of
         * the T workers, where the plane has as many lanes as threads (hp1 >= T); over fewer
         * lanes the strips take its place (below). (The smaller planes with a Rader column
         * keep the strips, where the plain column is slower.) A chain of
         * two stages or more takes the matched partition there, which splits a stage only by
         * its digits (_il2d_stage_digits_mt_x in il/rank2/il2d_tier.h): a first Rader stage
         * with fewer than T digits, N1 / p, would run on one thread. So such a chain keeps
         * the strips above the L3, and runs plain only as the tall plane within the L3
         * (tallplain). A Bluestein column, and a turned column, thread by lanes only, which
         * is the one threaded form that the create has
         * for them (_il2d_real_colmt_race, _il2d_cols_mt_desc). */
        const int onestage = p->col.blu > 0 || p->col.nst < 2;
        const int plain = p->col.blu > 0 ||
                          (onestage ? tallmt || (p->col.rd_n > 0 && m->l3 > 0 && bytes > (long long)m->l3) : tallplain);
        _il2d_cmt_form_t f;
        int team;
        p->cmt = 1;
        p->mtarm = plain ? 0 : 1; //! 0: the plain threaded column
        p->msw = plain ? 0 : est__msw_ahead_2d(m, &p->col, N1, hp1, p->T);
        /* The verdict runs threaded only where its form gives two workers or more
         * (_il2d_cols_mt_kind in il/rank2/il2d_tier.h, which the pass itself follows). The
         * plain walk of a chain of one stage gives every one of the T workers a range of lanes,
         * so over fewer lanes than threads, hp1 < T, it runs serial. The strips run the same
         * work, the whole chain over a range of lanes, on the team of their cut
         * (_il2d_lanes_team): they take its place, each worker on its whole range (msw 0). A
         * Bluestein column has no strips; over
         * fewer lanes than threads it stays serial, and the verdict says so (cmt 0). */
        est__cmt_form_real(p, &f);
        if (_il2d_cols_mt_kind(&f, N1, (size_t)hp1, p->T, &team) == _IL2D_CMT_SERIAL)
        {
            f.natarm = 1;
            if (_il2d_cols_mt_kind(&f, N1, (size_t)hp1, p->T, &team) != _IL2D_CMT_SERIAL)
            {
                p->mtarm = 1;
                p->msw = 0;
            }
            else
                p->cmt = p->mtarm = p->msw = 0;
        }
    }
    p->rx[0] = p->rxs[0] = p->cx[0] = p->cxs[0] = 0;
    /*! krows: at an odd N2, the rows on a kernel (the rows kernel, or the one-kernel real
     *  transform), and no real axis. */
    int krows = 0;
    /* The row pass, for both directions at every N2. C2R at an odd N2 uses the row plan of the
     * create (_il2d_real_rowplan_c2r in il/rank2/fft2d_create_il.h). */
    {
        /* The rows kernel on one thread, in either placement, at an odd N2 as at an even one:
         * it is much faster than the plain row pass. At T > 1 too where the plane is within
         * the serial bound, and then on one thread (rxw = 1; see the note at rxw, below).
         * Else at T > 1 the plain row pass: the rows kernel split over the threads is
         * several times slower on small planes. */
        const int lm = (p->T == 1 || serial) && est__rows_lm_ok(N2);
        snprintf(p->rx, sizeof p->rx, "%s", lm ? "lm" : "door");
        snprintf(p->rxs, sizeof p->rxs, "any");
        {
            char w2[160];
            p->has_rxe = N2 >= 4 && !est_real(m, N2, c2r, 0, 1, &p->rxe, w2, sizeof w2);
        }
        /* At an odd N2 without the rows kernel, the engine of an odd length of the 1D real
         * estimate (the real flat chain or the real Bluestein) as the row pass, in both
         * directions. It is faster than the plain row pass, whose complex rows run on one
         * thread, and it is what the races choose. The one-kernel transform is not taken
         * here: see below. */
        if (!lm && (N2 & 1) && p->has_rxe && (!strcmp(p->rxe.eng, "zrf") || !strcmp(p->rxe.eng, "zrb")))
        {
            char tk[96];
            if (est__rx_token(&p->rxe, tk, sizeof tk))
                snprintf(p->rx, sizeof p->rx, "%s", tk);
        }
        /* An odd N2 without the rows kernel that the 1D real estimate gives to the one-kernel
         * real transform: the rows run on it, on one thread up to N2 = 19 (out of place, an
         * odd prime from 13 keeps the real axis on N1, below), and at T > 1 at every such
         * N2. On one thread the rows kernel has taken the lengths 5 to 15, so 3, 17 and 19
         * come here. On one thread the one-kernel transform is faster than the plain row
         * pass up to 19, equal up to 31, and slower above; out of place it is faster than
         * the real axis up to 11, and slower from 17.
         * On threads the plain rows of an odd N2 never thread (il/rank2/il2d_tier.h), while
         * the kernel's rows run on one thread where the plane is small (rxw, below: the plan
         * of one thread, through the executor of a plan that never forks) and threaded above
         * it. C2R takes the same rule, with the backward kernel; it has no real axis. */
        if (!lm && (N2 & 1))
        {
            est_real_recipe_t z;
            char w2[160];
            const int named = p->has_rxe ? !strcmp(p->rxe.eng, "zrm")
                                         : (N2 >= 3 && !est_real(m, N2, c2r, 0, 1, &z, w2, sizeof w2) && !strcmp(z.eng, "zrm"));
            const int keep_rax = !c2r && !ip && N1 >= 4 && !(N1 & 1) && N2 >= 13 && vfft_policy_is_prime(N2);
            if (named && (p->T > 1 || (N2 <= 19 && !keep_rax)))
            {
                snprintf(p->rx, sizeof p->rx, "zrm");
                krows = 1;
            }
        }
        /* An odd N2 on the rows kernel. It stands where the one-kernel transform stood, and
         * no real axis is taken beside it: at 13, the one odd prime with both, the rows
         * kernel is much faster than the real axis on N1. */
        if (lm && (N2 & 1))
            krows = 1;
        if (!c2r && !ip && p->T > 1 && N2 == 64 && N1 >= 4LL * N2)
            /* R2C at T > 1 over rows of 64 on a tall plane: the rows by the real pair 4.16 in
             * form A, which the races choose there, and which is faster. Over rows of 32 and
             * of 128, and for C2R, the plain row pass stays. */
            snprintf(p->rx, sizeof p->rx, "zrp_4.16_a");
        /* The row pass on one thread at T (rxw = 1).
         *
         * An odd N2. Its row pass runs serial (no copies for the workers,
         * il/rank2/il2d_real_plan.h) on a plane that the serial bound keeps serial, where N2
         * is not a prime, or a row has at most EST_REAL_RXW_BINS bins. There the hand-out to
         * the team moves the plane to other cores and back, for rows with little work: the
         * rows of a composite N2 run a chain, and threaded they take up to four times as
         * long on such a plane. The rows of a longer prime run several times the work of a
         * chain each, and gain from the threads from a few rows on.
         *
         * The rows kernel. Where the plane is within the serial bound, its column pass and
         * its row batch already run serial at T > 1 (the rule of the column above, and tcmt
         * below). The rows kernel runs on one thread there too, so the plan never hands work
         * to the pool, and takes the executor of the plan of one thread
         * (_il2d_real_never_forks in il/il_execute.h). It is much faster than the plain row
         * pass, which calls a 1D real plan for each row. Above the bound the plan threads. */
        p->rxw = p->T > 1 && (!strcmp(p->rx, "lm") ||
                              ((N2 & 1) && strcmp(p->rx, "door") && serial &&
                               (hp1 <= EST_REAL_RXW_BINS || !vfft_policy_is_prime(N2))));
    }
    //! The column plan; a Bluestein column has none (il/rank2/il2d_real_plan.h).
    if (p->col.blu <= 0)
    {
        snprintf(p->cx, sizeof p->cx, "%s", p->col.nst >= 2 ? "strided" : "plain");
        snprintf(p->cxs, sizeof p->cxs, "any");
        if (N1 == 128 && (p->T == 1 || !c2r) && !c2r128wide)
            /* The column of 128 points as one kernel call (vfft_il2p_col_leaf_forms): b448 for
             * R2C and b816 for C2R, each the faster form for its direction. At T > 1 only
             * that of R2C: for C2R the gain is mixed there. */
            snprintf(p->cx, sizeof p->cx, "%s", c2r ? "b816" : "b448");
    }
    p->tf = p->raxis = p->csk = p->cxp = -1;
    /* One thread. The walk with the row pass folded in (tf) saves one pass over the plane. That
     * pays where the plane streams from beyond the L2; and at every size beside an engine
     * that runs the rows one by one, whose rows it stages (in place, a row is first moved
     * onto its own row, il/rank2/il2d_tier.h). The rows kernel reads the work plane of the
     * columns where it lies, so with it the walk pays only above the L2. So the walk is
     * taken: for R2C above the L2; for C2R above the L2 with the rows kernel, and at every
     * size with an engine for each row; and for R2C over rows of 32 from 256 rows on, at
     * every size (at shorter rows it costs, and at other row lengths it is mixed). */
    if (p->T == 1)
    {
        p->tf = ((c2r && strcmp(p->rx, "lm")) || bytes > m->l2 || (!c2r && N2 == 32 && N1 >= 256)) ? 1 : 0;
        if (!c2r) { p->raxis = 0; p->csk = 0; }
        /* The real axis on N1, where N2 is an odd prime up to 2048: it is faster there, and it
         * is what the races choose. At larger primes, and at the odd
         * composites, it is slower. */
        if (!c2r && !ip && N1 >= 4 && !(N1 & 1) && (N2 & 1) && N2 <= 2048)
        {
            int q = 3, prime = N2 > 2;
            for (; prime && (long long)q * q <= N2; q += 2)
                if (N2 % q == 0) prime = 0;
            //! Rows that run on a kernel take the place of the real axis.
            if (prime) { p->raxis = krows ? 0 : 1; p->tf = 0; }
        }
        else p->cxp = 3; //! the work plane of C2R at the pitch hp1 + 3
    }
    p->odd = N2 & 1;
    p->tcmt = -1;
    if (p->raxis == 1 && est_plan_rax_real(m, p, why, whylen))
        return -1;
    if (!p->odd)
    {
        if (est_real(m, N2, c2r, ip, p->T, &p->rp, why, whylen))
            return -1;
        /* The rows thread as the rule of the batch says, and stay serial where the plane itself
         * does (the bound of the rule of the column): small planes are much slower with
         * threaded rows, and larger ones with serial rows. */
        if (p->T > 1)
        {
            p->tcmt = serial ? 0 : est_batch_whole(m, (size_t)(16 * hp1), (size_t)N1, p->T);
            if (p->tcmt == 1 && !est__real_copies(&p->rp, ip) && est__real_zr2c(m, N2, c2r, ip, p->T, &p->rp, why, whylen))
                /* Whole rows for each thread need the copies of the batch. The real ZTURN-T in
                 * place owns one scratch plane and gets none (_tc_inner_mt_safe in vfft.c), so
                 * its rows would run serially, which is much slower: such rows take zr2c. */
                return -1;
        }
    }
    else
    {
        est_request_t rq;
        est__rq1(&rq, N2, VFFT_PLACEMENT_OUT);
        if (est_plan_1d(m, &rq, &p->rpc, why, whylen))
            return -1;
    }
    return 0;
}

/*! The recipe of one 2D real plane, from the machine, the plane and the request: that of
 *  est__plan_2d_real_s, with the answer of the serial bound. Returns 0, or -1 with the
 *  reason. Pure. */
static inline int est_plan_2d_real(const est_machine_t *m, int N1, int N2, int c2r, int ip, int T, est_plan2dr_t *p,
                                   char *why, size_t whylen)
{
    return est__plan_2d_real_s(m, N1, N2, c2r, ip, T, m && N1 >= 1 && N2 >= 2 && est__real_2d_serial(m, N1, N2, T), p, why,
                               whylen);
}

/*! The recipe of the real axis on N1 (raxis = n1, il/rank2/il2d_real_axis.h; R2C, one thread,
 *  out of place, an even N1 >= 4 and an odd N2): the recipes of its two child plans, which
 *  are the complex column chain at M = N1/2 over the N2 columns, in scrambled order
 *  (est_col_plan), and the complex plan of N2 that the batch of the M + 1 folded rows runs.
 *  Returns 0, or -1 with the reason. */
static inline int est_plan_rax_real(const est_machine_t *m, struct est_plan2dr_s *p, char *why, size_t whylen)
{
    est_request_t rq;
    if (p->c2r || p->ip || p->T > 1 || p->N1 < 4 || (p->N1 & 1) || !(p->N2 & 1))
        return est_refuse(why, whylen, "the real axis on N1 serves R2C out of place on one thread, even N1 >= 4, odd N2");
    //! Its key is that of a 2D complex plan of one thread (EST_ND_R_KEY1).
    if (est_col_plan_r(m, p->N1 / 2, p->N2, 0, EST_ND_R_KEY1, &p->rax_col, why, whylen))
        return -1;
    /* The column at M has the key of a complex plan (il/rank2/il2d_real_axis.h: rank 2,
     * scrambled order, one thread), and its create offers the turned prime pass. So a
     * Bluestein chain at M keeps tpc = 1 from est_col_plan, with its 1D plan at M (tpc_ under
     * rax_), as on a complex plane. With tpc cleared, the create would race it. */
    if (p->rax_col.tpc == 1 &&
        est__child_1d(m, p->N1 / 2, VFFT_PLACEMENT_IN, &p->raxtpcp, "the real axis's turned prime pass", why, whylen))
        return -1;
    p->rax_col.wl = 0;
    est__rq1(&rq, p->N2, VFFT_PLACEMENT_OUT);
    return est_plan_1d(m, &rq, &p->raxr, why, whylen);
}

/*! Puts the 1D real row of the engine of the row pass on the row of the plane at key, under rx_
 *  (rx_c2r_ for C2R): the row of N2 that the create builds that engine from, in the store of
 *  the row pass (il/rank2/il2d_real_plan.h). It is written from the recipe rxe, as
 *  est_put_rows_real writes it for a 1D request at that placement on one thread, with the
 *  child of the engine. Returns 0, or -1 with the reason. */
static inline int est__put_rx_row(vw2_store_t *st, const vw2_key_t *key, const est_plan2dr_t *p, int placement,
                                  char *why, size_t whylen)
{
    struct vfft_wisdom_s *S = vfft_child_store_new();
    est_request_t rq;
    int ok;
    if (!S)
        return est_refuse(why, whylen, "out of memory");
    memset(&rq, 0, sizeof rq);
    rq.N = p->N2;
    rq.transform = p->c2r ? VFFT_C2R : VFFT_R2C;
    rq.order = VFFT_ORDER_NATURAL;
    rq.placement = placement;
    rq.nthreads = 1;
    rq.howmany = 1;
    if (est_put_rows_real(&S->vw2, &p->rxe, &rq, 1, why, whylen))
    {
        vfft_child_store_free(S);
        return -1;
    }
    ok = vfft_child_row_update(st, key, p->c2r ? "rx_c2r_" : "rx_", S);
    vfft_child_store_free(S);
    return ok ? 0 : est_refuse(why, whylen, "the %s row engine's child could not be put on the %dx%d row", p->rxe.eng,
                               p->N1, p->N2);
}

/*! Writes the row of the plane into st: the choices of the direction of the request, with the
 *  row child. Returns 0, or -1 with the reason. */
static inline int est_put_rows_2d_real(vw2_store_t *st, const est_plan2dr_t *p, char *why, size_t whylen)
{
    const int N1 = p->N1, N2 = p->N2, T = p->T, ip = p->ip, ord = VW2_ORD_NAT;
    const char *sfx = p->c2r ? "_c2r" : "";
    const vw2_ilcol_key_t ck = { 2, N1, N2, 0, ord, 0, 1, T, ip };
    struct vfft_wisdom_s *S;
    vw2_key_t key;
    char nm[32], b[64];
    est_sb_t s;
    int ok;
    //! EST_TOK writes a token under the name of the direction; EST_TOK_RAW, under the name given.
#define EST_TOK(BASE, VAL) do { snprintf(nm, sizeof nm, "%s%s", (BASE), sfx); \
        if (vw2_2d_rl_tok_sets(st, N1, N2, ord, T, nm, (VAL), ip)) goto refused; } while (0)
#define EST_TOK_RAW(NAME, VAL) do { if (vw2_2d_rl_tok_sets(st, N1, N2, ord, T, (NAME), (VAL), ip)) goto refused; } while (0)
    if (vw2_2d_rl_bank(st, N1, N2, p->c2r, p->col.R, p->col.nst, p->wl, T > 1 ? p->cmt : -1, T > 1 ? 1 : 0,
                       p->col.blu, 0.0, ord, T, ip) != VW2_OK)
        goto refused;
    if (p->col.forms[0] && !vw2_ilcol_forms_bank_base(st, &ck, p->col.blu > 0 ? "bluforms" : "forms", p->col.forms))
        goto refused;
    if (p->col.rd_n > 0)
    {
        est_sb_init(&s, b, sizeof b);
        est_sb_chain(&s, p->col.rd, p->col.rd_n);
        if (s.len >= sizeof b || !vw2_ilcol_forms_bank_base(st, &ck, "rd", b))
            goto refused;
        snprintf(b, sizeof b, "%d", p->col.rdw);
        if (!vw2_ilcol_forms_bank_base(st, &ck, "rdw", b))
            goto refused;
    }
    /* The choice of the turned prime pass, under the name of the direction (tpc or tpc_c2r;
     * _il2d_tpc_tok in il/rank2/il2d_tier.h), and its 1D plan on the row of the column, where
     * the create looks for it (_il2d_tpc_build). */
    if (p->col.tpc >= 0)
    {
        vw2_key_t ckk;
        snprintf(b, sizeof b, "%d", p->col.tpc); EST_TOK("tpc", b);
        vw2__ilcol_key(&ck, &ckk);
        if (p->col.tpc == 1 && est__put_child(st, &ckk, "tpc_", &p->tpcp, N1, VFFT_PLACEMENT_IN, why, whylen))
            return -1;
    }
    if (T > 1)
    {
        snprintf(b, sizeof b, "%d", p->mtarm); EST_TOK("mtarm", b);
        snprintf(b, sizeof b, "%d", p->msw); EST_TOK("msw", b);
    }
    if (p->rx[0]) { EST_TOK("rx", p->rx); EST_TOK("rxs", p->rxs); }
    if (p->rxw) EST_TOK("rxw", "1");
    if (p->cx[0]) { EST_TOK("cx", p->cx); EST_TOK("cxs", p->cxs); }
    if (p->tf >= 0) { snprintf(b, sizeof b, "%d", p->tf); EST_TOK("tf", b); }
    if (p->raxis >= 0) EST_TOK_RAW("raxis", p->raxis ? "n1" : "n2");
    if (p->csk >= 0) { snprintf(b, sizeof b, "%d", p->csk); EST_TOK_RAW("csk", b); }
    if (p->cxp >= 0) { snprintf(b, sizeof b, "%d", p->cxp); EST_TOK_RAW("cxp_c2r", b); }
    if (p->c2r && T == 1) EST_TOK_RAW("cxd_c2r", "off");
#undef EST_TOK
#undef EST_TOK_RAW
    if (!(S = vfft_child_store_new()))
        return est_refuse(why, whylen, "out of memory");
    //! The row batch of N2 x N1: the row of its plan of one row, at T, and at T > 1 its way.
    if (!p->odd)
    {
        est_request_t rq;
        memset(&rq, 0, sizeof rq);
        rq.N = N2;
        rq.transform = p->c2r ? VFFT_C2R : VFFT_R2C;
        rq.order = VFFT_ORDER_NATURAL;
        rq.placement = ip ? VFFT_PLACEMENT_IN : VFFT_PLACEMENT_OUT;
        rq.nthreads = T;
        rq.howmany = 1;
        if (est_put_rows_real(&S->vw2, &p->rp, &rq, 1, why, whylen))
            goto child_out;
        if (T > 1 && p->tcmt >= 0 &&
            vw2_tcmt_bank(&S->vw2, p->c2r ? VW2_T_C2R : VW2_T_R2C, N2, (size_t)N1, VW2_ORD_NAT,
                                 ip ? VW2_PL_IP : VW2_PL_OOP, VW2_LAY_IL, p->tcmt, T, 0.0) != VW2_OK)
        {
            est_refuse(why, whylen, "the row batch's verdict at %d x %d was refused by its writer", N2, N1);
            goto child_out;
        }
    }
    else
    {
        //! An odd N2: the complex plan of N2, out of place, natural order, one thread.
        est_request_t rq;
        est__rq1(&rq, N2, VFFT_PLACEMENT_OUT);
        if (est_put_rows(&S->vw2, &p->rpc, &rq, 1, why, whylen))
            goto child_out;
    }
    vw2__2d_rl_key(&key, N1, N2, ord, T, ip);
    ok = vfft_child_row_update(st, &key, p->c2r ? "rp_c2r_" : "rp_", S);
    vfft_child_store_free(S);
    if (!ok)
        return est_refuse(why, whylen, "the row child at N2 = %d could not be put on the %dx%d row", N2, N1, N2);
    //! A row pass by zr2c is built from the row of its child, in the store of the row pass.
    if (!strncmp(p->rx, "zr2c_r", 6))
    {
        if (!p->has_rxe || strcmp(p->rxe.eng, "zr2c"))
            return est_refuse(why, whylen, "the zr2c row engine has no recipe");
        if (est__put_rx_row(st, &key, p, VFFT_PLACEMENT_OUT, why, whylen))
            return -1;
    }
    /* A row pass by the real Bluestein with a four-step inner plan: the child of that inner plan
     * goes with the 1D real row of N2, at the placement of the plane on one thread. That is
     * the request of one row in the create (_il2d_rowx_cfg), which reads the child from that
     * row (_zrb_build_on_row in il/real/odd_build.h). Without it the create measures the
     * child. */
    if (!strncmp(p->rx, "zrb_", 4) && p->has_rxe && !strcmp(p->rxe.eng, "zrb") && !strcmp(p->rxe.zrb.kind, "fs") &&
        est__put_rx_row(st, &key, p, ip ? VFFT_PLACEMENT_IN : VFFT_PLACEMENT_OUT, why, whylen))
        return -1;
    /* The real axis on N1 (il/rank2/il2d_real_axis.h): rax_, the column chain at M = N1/2 over
     * the N2 columns (a complex row in scrambled order, on one thread); and raxr_, the
     * complex plan of N2 that the batch of the folded rows runs. */
    if (p->raxis == 1)
    {
        vw2_ilcol_key_t rk;
        est_request_t rq;
        memset(&rk, 0, sizeof rk);
        rk.rank = 2; rk.n0 = N1 / 2; rk.n1 = N2; rk.ord = VW2_ORD_SCR; rk.nthreads = 1;
        if (!(S = vfft_child_store_new()))
            return est_refuse(why, whylen, "out of memory");
        if (est__put_col(&S->vw2, &rk, &p->rax_col, -1, 0, why, whylen))
        {
            vfft_child_store_free(S);
            return -1;
        }
        //! The 1D plan of the turned prime pass, on the row of the column itself (_il2d_tpc_build).
        if (p->rax_col.tpc == 1)
        {
            vw2_key_t rkk;
            vw2__ilcol_key(&rk, &rkk);
            if (est__put_child(&S->vw2, &rkk, "tpc_", &p->raxtpcp, N1 / 2, VFFT_PLACEMENT_IN, why, whylen))
                goto child_out;
        }
        ok = vfft_child_row_update(st, &key, "rax_", S);
        vfft_child_store_free(S);
        if (!ok)
            return est_refuse(why, whylen, "the real axis's column chain could not be put on the %dx%d row", N1, N2);
        if (!(S = vfft_child_store_new()))
            return est_refuse(why, whylen, "out of memory");
        est__rq1(&rq, N2, VFFT_PLACEMENT_OUT);
        if (est_put_rows(&S->vw2, &p->raxr, &rq, 1, why, whylen))
            goto child_out;
        ok = vfft_child_row_update(st, &key, "raxr_", S);
        vfft_child_store_free(S);
        if (!ok)
            return est_refuse(why, whylen, "the real axis's row batch could not be put on the %dx%d row", N1, N2);
    }
    return 0;
child_out:
    vfft_child_store_free(S);
    return -1;
refused:
    return est_refuse(why, whylen, "the %dx%d real row was refused by the store's writers", N1, N2);
}

/*! Returns 1 when the plan is that of the recipe: the column chain, the row pass, the column
 *  plan, the forms of one thread only where the recipe asks for them, the threaded choices,
 *  and the row child. */
static inline int est__check_2d_real(const struct vfft_plan_s *h, const est_plan2dr_t *p, char *why, size_t whylen)
{
    const vfft_ilcol_t *c = &h->il2d_col;
    int i;
    if (h->N != p->N1 || h->N2 != p->N2 || h->ilnd)
        return !est_refuse(why, whylen, "the door built another shape than %dx%d", p->N1, p->N2);
    if (c->nst != p->col.nst)
        return !est_refuse(why, whylen, "the column pass has %d stages, the recipe %d", c->nst, p->col.nst);
    for (i = 0; i < c->nst; i++)
        if (c->R[i] != p->col.R[i])
            return !est_refuse(why, whylen, "the column chain differs from the recipe's at stage %d", i);
    if ((p->col.blu > 0) != (c->blu > 0))
        return !est_refuse(why, whylen, "the column pass's Bluestein arm differs from the recipe's");
    if ((p->col.tpc == 1) != (c->tpc != 0) || (p->col.tpc == 1 && !c->tpcplan))
        return !est_refuse(why, whylen, "the column's turned prime pass %s, the recipe's %s",
                           c->tpc ? "serves" : "does not serve", p->col.tpc == 1 ? "does" : "does not");
    if (p->col.tpc == 1 &&
        est__check_child(c->tpcplan, &p->tpcp, p->N1, VFFT_PLACEMENT_IN, "turned prime pass's plan", why, whylen))
        return 0;
    //! The name of the row pass, as the create writes what it has set.
    if (p->rx[0])
    {
        char nm[96];
        _il2d_rowx_name(h->il2d_rx_lm, h->il2d_rx_eng, nm, sizeof nm);
        if (!h->il2d_rx_on || strcmp(nm, p->rx))
            return !est_refuse(why, whylen, "the row engine is %s, the recipe's %s", h->il2d_rx_on ? nm : "unbound", p->rx);
        if (p->rxw && (h->il2d_rxw_n > 0 || !h->il2d_rx_w1))
            return !est_refuse(why, whylen, "the row engine %s runs threaded, the recipe's on one thread", p->rx);
    }
    if (p->cx[0] && !h->il2d_cx_on && !(p->c2r && !h->il2d_rscr))
        return !est_refuse(why, whylen, "the column form %s did not bind", p->cx);
    if ((h->il2d_tf_on && p->tf != 1) || (h->il2d_rax_on && p->raxis != 1) || (h->il2d_rcsk_on && p->csk != 1))
        return !est_refuse(why, whylen, "a one-thread form serves that the recipe did not ask for");
    if (p->raxis == 1 && !h->il2d_rax_on)
        return !est_refuse(why, whylen, "the real axis on N1 did not serve");
    if (p->raxis == 1 && (h->il2d_rax_col.tpc != 0) != (p->rax_col.tpc == 1))
        return !est_refuse(why, whylen, "the real axis's turned prime pass %s, the recipe's %s",
                           h->il2d_rax_col.tpc ? "serves" : "does not serve", p->rax_col.tpc == 1 ? "does" : "does not");
    if (p->T > 1)
    {
        if (h->nthreads != p->T)
            return !est_refuse(why, whylen, "the plan runs on %d threads, the recipe %d", h->nthreads, p->T);
        if ((c->colmt != 0) != (p->cmt != 0) || (p->cmt && (c->natarm != p->mtarm || c->msw != p->msw)))
            return !est_refuse(why, whylen, "the threaded column verdict is not the recipe's (cmt %d mtarm %d msw %d; "
                               "bound %d %d %d)", p->cmt, p->mtarm, p->msw, c->colmt, c->natarm, c->msw);
        //! A threaded verdict whose pass runs serial is not the recipe's plan either.
        if (p->cmt)
        {
            _il2d_cmt_form_t f;
            int team;
            _il2d_cols_form_of(c, &f);
            if (_il2d_cols_mt_kind(&f, h->N, c->rn, p->T, &team) == _IL2D_CMT_SERIAL)
                return !est_refuse(why, whylen, "the threaded column verdict (mtarm %d) runs serial at T=%d over %zu lanes",
                                   c->natarm, p->T, c->rn);
        }
    }
    if (!h->il2d_row || (p->odd != (h->il2d_oddn2 != 0)))
        return !est_refuse(why, whylen, "the row child at N2 = %d is not the recipe's", p->N2);
    return 1;
}

/*! Builds the plan of the recipe, with nothing measured. Returns the plan, or NULL with the
 *  reason in why and the outcome in rep (which may be NULL). cfg is the request
 *  as vfft_create translated it. */
static inline struct vfft_plan_s *est_build_real_2d(const est_plan2dr_t *p, const vfft_cfg_t *cfg,
                                                    est_build_report_t *rep, char *why, size_t whylen)
{
    est_build_report_t lrep;
    struct vfft_wisdom_s *S = NULL;
    struct vfft_plan_s *h = NULL;
    est__meter_t m0;
    if (!rep)
        rep = &lrep;
    memset(rep, 0, sizeof *rep);
    rep->status = EST_REFUSED;
    if (why && whylen)
        why[0] = 0;
    if (!p || !cfg || (cfg->transform != VFFT_R2C && cfg->transform != VFFT_C2R) ||
        (cfg->transform == VFFT_C2R) != (p->c2r != 0) || cfg->dims != 2 || cfg->n[0] != p->N1 || cfg->n[1] != p->N2 ||
        cfg->howmany > 1 || cfg->layout != VFI_LAYOUT_IL || (cfg->nthreads > 1 ? cfg->nthreads : 1) != p->T ||
        (cfg->placement == VFFT_INPLACE) != (p->ip != 0))
    {
        est_refuse(why, whylen, "estimate builds one 2D interleaved r2c or c2r plane at the recipe's shape, placement "
                   "and thread count");
        return NULL;
    }
    vfft_env_init();
    _vfft_create_lock();
    _vfft_create_depth++;
    vfft_replay_begin(); //! to the unlock: no developer switch, and nothing measured
    est__meter_read(&m0);
    if (!(S = vfft_child_store_new()))
    {
        est_refuse(why, whylen, "out of memory");
        goto out;
    }
    if (est_put_rows_2d_real(&S->vw2, p, why, whylen))
        goto out;
    h = est__replay(S, cfg, &m0, rep, why, whylen);
    if (h && !est__check_2d_real(h, p, why, whylen))
    {
        rep->status = EST_NOPLAN;
        vfft_destroy((vfft_plan)h);
        h = NULL;
    }
    if (h)
        rep->status = EST_BUILT;
out:
    vfft_child_store_free(S);
    vfft_replay_end(NULL, 0);
    if (--_vfft_create_depth == 0)
        _vfft_scope_create_done();
    _vfft_create_unlock();
    return h;
}

/* Rank 3 (il/rank3/fftnd_real_il.h). N3 is the real axis. One row, t=r2c, is for both
 * directions, with the choices of C2R under the suffix _c2r. */

//! The recipe of one real volume of rank 3.
typedef struct est_plan3dr_s
{
    int N1, N2, N3, T, c2r, ip;
    //! [chain forms blu rd rdw tpc (_c2r)] Axis 0 at (N1, N2 (N3/2 + 1)): the scrambled pass.
    est_col_t col;
    est_recipe_t tpcp;   //!< [tpc_] N1, in place, natural order: with col.tpc == 1
    int has_col1;        //!< the chain of axis 1 is written: the create builds axis 1 from it
    est_col_t col1;      //!< [chain1 forms1 blu1 rd1 rdw1] axis 1 at (N2, N3/2 + 1)
    int payonce;         //!< the pay-once structure is open: axis 0 and axis 1 admit it
    //! [s nf nsw (_c2r)] One thread: the structure (1 child) and the form (1 in place, 2 strips).
    int s, nf, nsw;
    int wl;              //!< [wl_c2r] C2R, s = 3: the band width in planes
    //! [cmt cmtt cmts cmtf (_c2r)] T > 1: 0 serial, 2 by planes; and its structure and its form.
    int cmt, cmts, cmtf;
    est_plan2dr_t plane; //!< the plane child: the 2D real recipe of (N2, N3), one thread
} est_plan3dr_t;

/*! The recipe of one real volume of rank 3, from the machine, the volume and the request.
 *  Axis 0 and axis 1 are planned by est_col_plan, as for a complex plan; the structure is
 *  the child, in place; at T > 1 the bound is that of est_mt_3d (est__threads_rankn; its
 *  bound of the L1 cache only where the rows run on the rows kernel), with the partition by
 *  planes on the child, and strips where axis 0 is a plain chain of two stages or more. A
 *  request that the bound keeps serial takes the plan of one thread: every rule of one
 *  thread asks whether the plan threads (`threads`), not how many threads the request
 *  names. The rules that differ stand inside, each at its choice. Returns 0, or -1 with the
 *  reason. Pure. */
static inline int est_plan_3d_real(const est_machine_t *m, int N1, int N2, int N3, int c2r, int ip, int T,
                                   est_plan3dr_t *p, char *why, size_t whylen)
{
    const long long hpn = N3 / 2 + 1, w0 = (long long)N2 * hpn;
    const double cube = 16.0 * N1 * (double)w0;
    char dummy[1];
    if (!why || !whylen) { why = dummy; whylen = sizeof dummy; }
    why[0] = 0;
    memset(p, 0, sizeof *p);
    if (est__machine_ok(m, why, whylen))
        return -1;
    if (N1 < 2 || N2 < 2 || N3 < 2)
        return est_refuse(why, whylen, "a %dx%dx%d volume: every axis at least 2", N1, N2, N3);
    p->N1 = N1; p->N2 = N2; p->N3 = N3; p->T = T > 1 ? T : 1; p->c2r = c2r; p->ip = ip;
    //! Whether the plan threads: the rows of the plane child are those of N3, on one thread.
    const int threads = est__threads_rankn(m, 16LL * N1 * w0, N1, (long long)N2 * N3, T, !est__rows_lm_ok(N3));
    if (est_col_plan(m, N1, w0, 0, &p->col, why, whylen))
        return -1;
    /* The turned prime pass on axis 0, with its 1D plan of N1: in the place of a Rader stage by
     * est__prime_turned, and of a Bluestein axis by est__real_tpc. The create offers the pass on
     * axis 0 of a real plan (_il2d_tpc_admits in il/rank2/il2d_tier.h), and the volume runs it
     * in place, serial or threaded by lanes (il/rank3/fftnd_real_il.h). */
    if (!est__col_turned(m, &p->col, w0, threads ? T : 1))
        p->col.tpc = p->col.blu > 0 ? est__real_tpc(N1, w0, threads ? T : 1) : -1;
    est__rd_window(m, &p->col, threads ? T : 1);
    if (p->col.tpc == 1 &&
        est__child_1d(m, N1, VFFT_PLACEMENT_IN, &p->tpcp, "the turned prime pass", why, whylen))
        return -1;
    p->col.wl = 0;
    /* The chain of axis 0, by the sets of the L1 cache (a serial plan). The formula of the
     * scrambled pass gives one chain on narrow rows, and another on wide ones (est__narrow).
     * A chain with a stage that fills a set (est__chain_crowds) takes the chain of the wide
     * rows, where that fills none: 4.8.8 and not 16.16 at 256, which is much faster there.
     * On wide rows, C2R takes the chain of the narrow rows where it fills no set, at 128
     * and at 256; R2C at 256 only, because at 128 the gain is mixed. */
    if (!threads && p->col.blu <= 0 && p->col.rd_n == 0 && p->col.nst >= 2)
    {
        int Rn[8], Rw[8], k = 0;
        //! wn: the widest narrow row. kn and kw: the chains of a narrow and of a wide row.
        const long long wn = (long long)m->l1d / (16 * EST_ND_R16);
        const int kn = est__col_chain_x(m, N1, wn, 0, 0, Rn), kw = est__col_chain_x(m, N1, wn + 1, 0, 0, Rw);
        const int *R = NULL;
        if (est__chain_crowds(m, N1, p->col.R, p->col.nst, w0))
        {
            if (kw >= 2 && !est__chain_crowds(m, N1, Rw, kw, w0)) R = Rw, k = kw;
        }
        else if (!est__narrow(m, w0) && (c2r ? (N1 == 128 || N1 == 256) : N1 == 256) && kn >= 2 &&
                 !est__chain_crowds(m, N1, Rn, kn, w0))
            R = Rn, k = kn;
        if (R)
        {
            memcpy(p->col.R, R, sizeof(int) * (size_t)k);
            p->col.nst = k;
            est__col_forms(p->col.R, k, p->col.forms, sizeof p->col.forms);
        }
    }
    /* Axis 1, by the rule of the create (il/rank3/fftnd_real_il.h). The create builds the
     * chain of axis 1 wherever axis 0 can carry the pay-once structure (_ilndr_payonce_ax0),
     * whatever structure the row holds; so its row is written there, or the create would race
     * it. The structure is open only where axis 1 can run in it too (_ilndr_payonce_ax1): not
     * over a Bluestein axis 1, which the child structure runs. The create offers no turned
     * prime pass on axis 1, so none is written. */
    {
        const int plain = p->col.blu <= 0;
        p->has_col1 = 0;
        p->payonce = 0;
        if (_ilndr_payonce_ax0(p->col.blu, p->col.tpc, p->col.R, p->col.nst) &&
            !est_col_plan(m, N2, hpn, 0, &p->col1, why, whylen))
        {
            p->col1.tpc = -1;
            p->col1.wl = 0;
            p->has_col1 = 1;
            p->payonce = _ilndr_payonce_ax1(p->col1.blu, p->col1.tpc);
        }
        why[0] = 0;
        p->s = 1;
        p->nf = 1;
        p->nsw = 0;
        /* The strips (one thread): for R2C on a volume above four times the L2, and for C2R
         * above the L3, as est_nf_3d of the complex plan; below those sizes they are slower.
         * Never on a Rader axis 0, where they are slower too. The width is that of the policy
         * of the create (vfft_policy_ilndr_strip_w). */
        if (plain && p->col.rd_n == 0 && 16LL * N1 <= m->l1d / 4 && cube > (c2r ? (double)m->l3 : 4.0 * m->l2))
        {
            p->nf = 2;
            p->nsw = vfft_policy_ilndr_strip_w(N1, (size_t)w0);
        }
        /* Axis 0 as one stage. Where the scrambled pass of a complex plan splits 16, 32 and 64,
         * the real volume runs one stage, unless its N1 elements, 16 N2 (N3/2 + 1) bytes
         * apart, fill a set of the L1 cache. They fall into 4096 / gcd(stride, 4096) of the
         * sets, and a set holds L1d / 4096 lines; so one stage is taken while
         * N1 gcd(stride, 4096) <= L1d. Where no set is filled, one stage is faster; where one
         * is, it is slower, and the races split the chain. */
        if (!threads && p->nf == 1 && (N1 == 16 || N1 == 32 || N1 == 64) && p->col.nst > 1 && p->col.rd_n == 0)
        {
            const long long st = 16 * w0, low = st & -st;
            if ((long long)N1 * (low < 4096 ? low : 4096) <= (long long)m->l1d)
            {
                p->col.R[0] = N1;
                p->col.nst = 1;
                est__col_forms(p->col.R, 1, p->col.forms, sizeof p->col.forms);
            }
        }
        /* The plane child, as the child structure calls it: the 2D plan of (N2, N3) in the
         * placement of the volume (il/rank3/fftnd_real_il.h). The structure of C2R, below,
         * reads its column pass and its row pass. */
        if (est_plan_2d_real(m, N2, N3, c2r, ip, 1, &p->plane, why, whylen))
            return -1;
        /* The structure of C2R where the plan runs serial: the child, or pay-once (s = 2).
         *
         * Pay-once runs the plain chain of axis 1 in scrambled order and writes each row
         * straight to its natural place. So it saves what the column pass of the child pays
         * for natural order, which is something only where that pass has two stages or
         * more: one stage is in natural order by itself. Against it stands the rows kernel.
         * With it, the child writes all the rows of a plane in one call; pay-once in one
         * call for each group of its last stage, the group that holds row 0 in two.
         *
         * Rows of two points take no part in that saving. Without the rows kernel, pay-once
         * calls the row plan once for each row (_ilndr_rows_bwd_payonce), which costs more
         * than such a row, while the child runs the rows of a plane as one batch. So the
         * order of axis 1 counts as a gain only on longer rows.
         *
         * With the rows kernel the size of a plane decides too. The child then moves a plane
         * three times: its column kernel takes the spectrum plane into a work plane, and the
         * rows kernel takes that one into the real plane. Pay-once moves it twice: the
         * columns in place, and the rows to their place. Three planes and the tables stay
         * in the L1 cache while a plane is within a quarter of it; there the third costs
         * little, and the child is faster by its single call of the rows kernel. On a larger
         * plane (big) the third plane leaves the L1 cache, and pay-once is faster.
         *
         * Out of place the first decides: pay-once where the column pass of the plane has
         * two stages or more, and with the rows kernel only on a big plane; the child at
         * one stage, where pay-once has nothing to save.
         *
         * In place pay-once has a second gain. Where axis 0 leaves the planes permuted (the
         * form in place of a chain of two stages or more), they go along the cycles of the
         * permutation. There the child copies one plane for each cycle and runs its
         * in-place plan from one plane into another; pay-once reads the position that holds
         * the plane and writes the rows where they belong. Without the rows kernel either
         * gain is enough. With it, pay-once needs both, to pay for the calls of the kernel
         * that it splits, and a big plane: along the cycles the child is on three planes
         * again. Where the planes are not permuted the child runs on two planes, as
         * pay-once does, and neither is the faster throughout; the child is kept.
         *
         * R2C keeps the child: pay-once is slower for it in place, and its gain out of place
         * is mixed. */
        if (c2r && !threads && p->payonce && p->nf == 1)
        {
            const int reorders = p->plane.col.blu <= 0 && p->plane.col.nst >= 2 && N3 > 2;
            const int kernel = !strcmp(p->plane.rx, "lm");
            const int walks = ip && p->col.nst >= 2;
            const int big = 16 * w0 > (long long)m->l1d / 4;
            if (!ip ? (reorders && (!kernel || big)) : kernel ? (reorders && walks && big) : (reorders || walks))
                p->s = 2;
        }
        p->cmt = 0;
        p->cmts = p->s;
        p->cmtf = p->nf;
        /* The partition by planes, on the child structure. R2C whose axis 0 has a natural form
         * beside it (a chain of two stages or more) runs the child threaded only with strips
         * (il/rank3/fftnd_real_il.h). A Bluestein axis 0, and a turned one, have no such form
         * (they are natural by construction), and thread by lanes after the
         * planes, in both directions. */
        if (threads)
        {
            const int twin = !c2r && p->col.blu <= 0 && p->col.nst >= 2;
            p->cmt = 2;
            p->cmts = 1;
            /* Strips on a plain axis 0 of two stages or more: they put its rows in natural
             * order. A chain of one stage, a kernel or a Rader stage, is in natural order by
             * itself and runs in place: strips would only copy its columns into the scratch
             * and back. The complex plan has none there either (est__sw_pool_p in
             * il/estimate/estimate_nd_il.h). */
            p->cmtf = (plain && p->col.nst >= 2) ? 2 : 1;
            /* Axis 0 as one stage at T: 16, 32 or 64 in one stage, in place (cmtf = 1), where
             * the strips have nothing to reorder. It is what the races choose on threads, and
             * it is faster. There is no test of the sets here, unlike on one thread: the
             * volumes that fill a set gain too. */
            if (plain && p->col.rd_n == 0 && p->col.nst >= 2 && (N1 == 16 || N1 == 32 || N1 == 64))
            {
                p->col.R[0] = N1;
                p->col.nst = 1;
                est__col_forms(p->col.R, 1, p->col.forms, sizeof p->col.forms);
                p->cmtf = 1;
            }
            else if (!c2r && plain && p->col.rd_n == 0 && p->col.nst >= 2 && p->payonce && m->l3 > 0 &&
                     cube <= (double)m->l3 / 3)
            {
                /* The pay-once structure by stages at T: R2C over a plain axis 0 of two stages
                 * or more, on a volume within a third of the L3 (cmts = 2, cmtf = 3; the form
                 * by stages of il/rank3/fftnd_real_il.h). The races choose it on such volumes,
                 * and it is faster at every size up to that; above, it is slower. */
                p->cmts = 2;
                p->cmtf = 3;
            }
            else if (twin && p->cmtf != 2)
                p->cmt = 0, p->cmts = p->s, p->cmtf = p->nf;
        }
    }
    /* The plane child was planned above in the placement of the volume: in place, the 2D plan
     * in place. But the pay-once structure of C2R in place, when it runs alone (the plan is
     * serial, or its threaded structure is pay-once too), calls only the row pass of the
     * child, out of place: from the plane of axis 1 into the volume
     * (il/rank3/fftnd_real_il.h). The plane is planned again in that placement. */
    if (c2r && ip && p->s == 2 && (p->cmt == 0 || (p->cmt == 2 && p->cmts == 2)) &&
        est_plan_2d_real(m, N2, N3, c2r, 0, 1, &p->plane, why, whylen))
        return -1;
    return 0;
}

/*! Writes the row of the volume into st: the choices of the direction of the request, and the
 *  plane child under plane_. Returns 0, or -1 with the reason. */
static inline int est_put_rows_3d_real(vw2_store_t *st, const est_plan3dr_t *p, char *why, size_t whylen)
{
    const char *sfx = p->c2r ? "_c2r" : "";
    vw2_ilcol_key_t ck;
    vw2_key_t key;
    struct vfft_wisdom_s *S;
    char nm[32];
    int ok;
    memset(&ck, 0, sizeof ck);
    ck.rank = 3; ck.n0 = p->N1; ck.n1 = p->N2; ck.n2 = p->N3;
    ck.ord = VW2_ORD_NAT; ck.axis = 0; ck.real = 1; ck.nthreads = p->T; ck.ip = p->ip;
    //! EST_TOKI writes an integer token under the name of the direction.
#define EST_TOKI(BASE, VAL) do { snprintf(nm, sizeof nm, "%s%s", (BASE), sfx); \
        if (vw2_ilcol_tok_seti(st, &ck, nm, (VAL)) != VW2_OK) goto refused; } while (0)
    //! The tokens of axis 0; the choice of the turned prime pass, under the name of the direction.
    {
        est_col_t c0 = p->col;
        c0.tpc = -1;
        if (est__put_col(st, &ck, &c0, -1, 0, why, whylen))
            return -1;
        if (p->col.tpc >= 0)
            EST_TOKI("tpc", p->col.tpc);
    }
    EST_TOKI("s", p->s);
    EST_TOKI("nf", p->nf);
    if (p->nf == 2)
        EST_TOKI("nsw", p->nsw);
    if (p->s == 3)
        EST_TOKI("wl", p->wl);
    if (p->T > 1)
    {
        EST_TOKI("cmt", p->cmt);
        EST_TOKI("cmtt", p->T);
        EST_TOKI("cmts", p->cmts);
        EST_TOKI("cmtf", p->cmtf);
    }
#undef EST_TOKI
    if (p->has_col1)
    {
        vw2_ilcol_key_t ck1 = ck;
        ck1.axis = 1;
        if (est__put_col(st, &ck1, &p->col1, -1, 0, why, whylen))
            return -1;
    }
    if (!(S = vfft_child_store_new()))
        return est_refuse(why, whylen, "out of memory");
    if (est_put_rows_2d_real(&S->vw2, &p->plane, why, whylen))
    {
        vfft_child_store_free(S);
        return -1;
    }
    vw2__ilcol_key(&ck, &key);
    ok = vfft_child_row_update(st, &key, "plane_", S);
    vfft_child_store_free(S);
    if (!ok)
        return est_refuse(why, whylen, "the plane child %dx%d could not be put on the %dx%dx%d row", p->N2, p->N3, p->N1,
                          p->N2, p->N3);
    //! The 1D plan of the turned prime pass of axis 0, on the row of the volume.
    if (p->col.tpc == 1 && est__put_child(st, &key, "tpc_", &p->tpcp, p->N1, VFFT_PLACEMENT_IN, why, whylen))
        return -1;
    return 0;
refused:
    return est_refuse(why, whylen, "the %dx%dx%d real row was refused by the store's writers", p->N1, p->N2, p->N3);
}

/*! Returns 1 when the plan is that of the recipe: the chain of axis 0, the structure and the
 *  form, the threaded choices, and the plane child as the 2D recipe. */
static inline int est__check_3d_real(const struct vfft_plan_s *h, const est_plan3dr_t *p, char *why, size_t whylen)
{
    const struct vfft_ilndr_s *d = h->ilndr;
    const struct vfft_plan_s *c;
    int i;
    if (!d || d->N[0] != p->N1 || d->N[1] != p->N2 || d->N[2] != p->N3)
        return !est_refuse(why, whylen, "the door built another plan than the %dx%dx%d real volume", p->N1, p->N2, p->N3);
    if (d->ax0.nst != p->col.nst || ((p->col.blu > 0) != (d->ax0.blu > 0)))
        return !est_refuse(why, whylen, "axis 0 is not the recipe's chain");
    if ((p->col.tpc == 1) != (d->ax0.tpc != 0) || (p->col.tpc == 1 && !d->ax0.tpcplan) ||
        (p->col.blu > 0 && d->ax0n_on))
        return !est_refuse(why, whylen, "axis 0's turned prime pass %s (a natural twin %s), the recipe's %s",
                           d->ax0.tpc ? "serves" : "does not serve", d->ax0n_on ? "built" : "not built",
                           p->col.tpc == 1 ? "does" : "does not");
    if (p->col.tpc == 1 &&
        est__check_child(d->ax0.tpcplan, &p->tpcp, p->N1, VFFT_PLACEMENT_IN, "turned prime pass's plan", why, whylen))
        return 0;
    for (i = 0; i < d->ax0.nst; i++)
        if (d->ax0.R[i] != p->col.R[i])
            return !est_refuse(why, whylen, "axis 0's chain differs from the recipe's at stage %d", i);
    if (d->arm != p->s || d->nf != p->nf || (p->s == 3 && d->wl != p->wl))
        return !est_refuse(why, whylen, "the structure is s=%d nf=%d, the recipe's s=%d nf=%d", d->arm, d->nf, p->s, p->nf);
    if (p->T > 1 && (d->mt != p->cmt || (p->cmt == 2 && (d->mts != p->cmts || d->mtf != p->cmtf))))
        return !est_refuse(why, whylen, "the threaded verdict is cmt=%d cmts=%d cmtf=%d, the recipe's %d %d %d", d->mt,
                           d->mts, d->mtf, p->cmt, p->cmts, p->cmtf);
    c = p->c2r ? d->cb : d->cf;
    if (!c)
        return !est_refuse(why, whylen, "no plane child");
    return est__check_2d_real(c, &p->plane, why, whylen);
}

/*! Builds the plan of the recipe, with nothing measured. Returns the plan, or NULL with the
 *  reason in why and the outcome in rep (which may be NULL). cfg is the request
 *  as vfft_create translated it. */
static inline struct vfft_plan_s *est_build_real_3d(const est_plan3dr_t *p, const vfft_cfg_t *cfg,
                                                    est_build_report_t *rep, char *why, size_t whylen)
{
    est_build_report_t lrep;
    struct vfft_wisdom_s *S = NULL;
    struct vfft_plan_s *h = NULL;
    est__meter_t m0;
    if (!rep)
        rep = &lrep;
    memset(rep, 0, sizeof *rep);
    rep->status = EST_REFUSED;
    if (why && whylen)
        why[0] = 0;
    if (!p || !cfg || (cfg->transform != VFFT_R2C && cfg->transform != VFFT_C2R) ||
        (cfg->transform == VFFT_C2R) != (p->c2r != 0) || cfg->dims != 3 || cfg->n[0] != p->N1 || cfg->n[1] != p->N2 ||
        cfg->n[2] != p->N3 || cfg->howmany > 1 || cfg->layout != VFI_LAYOUT_IL ||
        (cfg->nthreads > 1 ? cfg->nthreads : 1) != p->T || (cfg->placement == VFFT_INPLACE) != (p->ip != 0))
    {
        est_refuse(why, whylen, "estimate builds one 3D interleaved r2c or c2r volume at the recipe's shape, placement "
                   "and thread count");
        return NULL;
    }
    vfft_env_init();
    _vfft_create_lock();
    _vfft_create_depth++;
    vfft_replay_begin(); //! to the unlock: no developer switch, and nothing measured
    est__meter_read(&m0);
    if (!(S = vfft_child_store_new()))
    {
        est_refuse(why, whylen, "out of memory");
        goto out;
    }
    if (est_put_rows_3d_real(&S->vw2, p, why, whylen))
        goto out;
    h = est__replay(S, cfg, &m0, rep, why, whylen);
    if (h && !est__check_3d_real(h, p, why, whylen))
    {
        rep->status = EST_NOPLAN;
        vfft_destroy((vfft_plan)h);
        h = NULL;
    }
    if (h)
        rep->status = EST_BUILT;
out:
    vfft_child_store_free(S);
    vfft_replay_end(NULL, 0);
    if (--_vfft_create_depth == 0)
        _vfft_scope_create_done();
    _vfft_create_unlock();
    return h;
}

//! The contiguous batch of rank 2 and 3.

/* The contiguous real batch (howmany = K > 1, the default batch at rank 2 and 3). It is the
 * queue of planes or of volumes of the create (_vfft_create_pq_il in
 * il/rank2/fft2d_create_il.h) over the plan of one transform. On one thread that plan runs
 * once for each transform, and no copy is built. On T threads there are the first plan, at
 * T, and T copies of one thread, which are built from the row of one thread of the plan;
 * they run in the way that the row of the batch itself says (pq=, vw2_pq_bank, under the
 * key of the direction of the request): 1 for whole transforms for each thread, and 0 for
 * all the threads on each transform in turn. The way by groups of the queue of volumes
 * (pq=2: K copies at G = T / K threads, vfft_policy_pq_groups_ok) is never the way that is
 * written. But the create builds its copies whenever the policy allows them, each from the
 * row of the plan at G threads, so that row is written too (g3).
 *
 * The way (est__real_nd_batch_whole). All the threads on each transform run it at a speedup
 * s over one thread. Whole transforms for each thread run ceil(K / T) rounds of transforms
 * of one thread. So whole transforms are the faster way exactly when s < K / ceil(K / T).
 * s follows the size of the spectrum of one transform against the L2 of a core, s = e T:
 *
 *   below L2 / 256        e = 1/2   (here e stands for the one run of the pool of the
 *                                   queue, against very little work)
 *   L2 / 256 to L2 / 16   e = 1/8
 *   L2 / 16 to L2 / 4     e = 1/4
 *   L2 / 4 to L2          e = 1/2
 *   from the L2 on        e = 1     (one transform over the L2 caches of T cores: all the
 *                                   threads on each transform, always)
 *
 * The rule of the complex batches is worse here: it can put 2 transforms on 8 threads as
 * whole transforms, with 6 threads idle. The way by groups is never the faster. The rule
 * rests on one machine, at 8 threads. */

/*! The two sides of that rule (m->l2 > 0, K >= 1, T >= 1): *s is the speedup of one transform
 *  on T threads, e T by its bytes against the L2; *q is the speedup of whole transforms for
 *  each thread, K / ceil(K / T). */
static inline void est__real_nd_batch_sides(const est_machine_t *m, size_t bytes, size_t K, int T, double *s, double *q)
{
    const double x = (double)bytes / (double)m->l2;
    const double e = x < 1.0 / 256 ? 0.5 : x < 1.0 / 16 ? 0.125 : x < 0.25 ? 0.25 : x < 1.0 ? 0.5 : 1.0;
    *s = e * T;
    *q = (double)K / (double)((K + (size_t)T - 1) / (size_t)T);
}
//! Returns 1 for whole transforms for each thread: s < q in the rule above.
static inline int est__real_nd_batch_whole(const est_machine_t *m, size_t bytes, size_t K, int T)
{
    double s, q;
    if (T < 2 || K < 2 || m->l2 <= 0)
        return 0;
    est__real_nd_batch_sides(m, bytes, K, T, &s, &q);
    return s < q;
}

/*! Builds the plan of a contiguous batch, with nothing measured. p2 or p3 is the recipe at T;
 *  q2 or q3, the recipe of one thread of the copies (T > 1; else NULL); g3, the recipe of
 *  the groups at G (else NULL); whole, the way. Returns the plan, or NULL with the reason
 *  in why and the outcome in rep (which may be NULL). */
static inline struct vfft_plan_s *est_build_real_ndb(const est_plan2dr_t *p2, const est_plan3dr_t *p3,
                                                     const est_plan2dr_t *q2, const est_plan3dr_t *q3,
                                                     const est_plan3dr_t *g3, int whole, const vfft_cfg_t *cfg,
                                                     est_build_report_t *rep, char *why, size_t whylen)
{
    est_build_report_t lrep;
    struct vfft_wisdom_s *S = NULL;
    struct vfft_plan_s *h = NULL;
    const struct vfft_plan_s *h1;
    est__meter_t m0;
    const int rank = p3 ? 3 : 2, T = cfg && cfg->nthreads > 1 ? cfg->nthreads : 1, batch = T > 1;
    const int c2r = p3 ? p3->c2r : p2 ? p2->c2r : 0, ip = p3 ? p3->ip : p2 ? p2->ip : 0;
    if (!rep)
        rep = &lrep;
    memset(rep, 0, sizeof *rep);
    rep->status = EST_REFUSED;
    if (why && whylen)
        why[0] = 0;
    if ((!p2 && !p3) || (p2 && p3) || !cfg || (cfg->transform != VFFT_R2C && cfg->transform != VFFT_C2R) ||
        (cfg->transform == VFFT_C2R) != (c2r != 0) || cfg->dims != rank || cfg->howmany < 2 ||
        cfg->batch_geom == VFFT_BATCH_LANE_MAJOR || cfg->layout != VFI_LAYOUT_IL || (cfg->placement == VFFT_INPLACE) != (ip != 0) ||
        (p2 && (cfg->n[0] != p2->N1 || cfg->n[1] != p2->N2 || T != p2->T)) ||
        (p3 && (cfg->n[0] != p3->N1 || cfg->n[1] != p3->N2 || cfg->n[2] != p3->N3 || T != p3->T)) ||
        (batch ? (p2 ? !q2 || q2->T != 1 || q2->N1 != p2->N1 || q2->N2 != p2->N2 || q2->c2r != c2r || q2->ip != ip
                     : !q3 || q3->T != 1 || q3->N1 != p3->N1 || q3->N2 != p3->N2 || q3->N3 != p3->N3 || q3->c2r != c2r ||
                           q3->ip != ip)
               : whole) ||
        (g3 && (!p3 || !batch || g3->T < 2 || g3->T >= T || g3->N1 != p3->N1 || g3->N2 != p3->N2 || g3->N3 != p3->N3 ||
                g3->c2r != c2r || g3->ip != ip)))
    {
        est_refuse(why, whylen, "estimate builds a contiguous batch of %dD interleaved r2c or c2r transforms at the recipe's "
                   "shape, placement and thread count (on more than one thread with its copies' one-thread recipe)", rank);
        return NULL;
    }
    vfft_env_init();
    _vfft_create_lock();
    _vfft_create_depth++;
    vfft_replay_begin(); //! to the unlock: no developer switch, and nothing measured
    est__meter_read(&m0);
    if (!(S = vfft_child_store_new()))
    {
        est_refuse(why, whylen, "out of memory");
        goto out;
    }
    if (p2 ? est_put_rows_2d_real(&S->vw2, p2, why, whylen) : est_put_rows_3d_real(&S->vw2, p3, why, whylen))
        goto out;
    //! The row of one thread of the copies; and the way, on the row of the batch itself.
    if (batch)
    {
        vw2_key_t key;
        if (p2 ? est_put_rows_2d_real(&S->vw2, q2, why, whylen) : est_put_rows_3d_real(&S->vw2, q3, why, whylen))
            goto out;
        //! The copies for groups are built from the row of the plan at G.
        if (g3 && est_put_rows_3d_real(&S->vw2, g3, why, whylen))
            goto out;
        vw2__pq_key(&key, c2r ? VW2_T_C2R : VW2_T_R2C, rank, cfg->n[0], cfg->n[1], rank == 3 ? cfg->n[2] : 0, cfg->howmany,
                    vfft_policy_ord_rankn(cfg), ip ? VW2_PL_IP : VW2_PL_OOP, _vw2_lay_of(cfg), T);
        if (vw2_pq_bank(&S->vw2, &key, whole, 0.0) != VW2_OK)
        {
            est_refuse(why, whylen, "the batch's row (pq) was refused at %d threads", T);
            goto out;
        }
    }
    h = est__replay(S, cfg, &m0, rep, why, whylen);
    //! With whole transforms for each thread, the first copy is checked against its recipe too.
    if (h && (est__batch_one(h, cfg, whole, &h1, why, whylen) ||
              !(p2 ? est__check_2d_real(h1, p2, why, whylen) : est__check_3d_real(h1, p3, why, whylen)) ||
              (whole && !(p2 ? est__check_2d_real(h->pq_w[0], q2, why, whylen) : est__check_3d_real(h->pq_w[0], q3, why, whylen)))))
    {
        rep->status = EST_NOPLAN;
        vfft_destroy((vfft_plan)h);
        h = NULL;
    }
    else if (h)
        rep->status = EST_BUILT;
out:
    vfft_child_store_free(S);
    vfft_replay_end(NULL, 0);
    if (--_vfft_create_depth == 0)
        _vfft_scope_create_done();
    _vfft_create_unlock();
    return h;
}

/*! The estimate create of a real transform of rank 2 or 3 (from _vfft_create_estimate): one
 *  transform, or a contiguous batch of them; a lane-major batch goes to
 *  il/estimate/real_estimate_lm_il.h. The request, the recipe and the build. Returns NULL
 *  with the reason in the error record (vfft_error). */
static vfft_plan _vfft_create_estimate_real_nd(const est_machine_t *m, const vfft_cfg_t *cfg)
{
    char why[640];
    struct vfft_plan_s *h;
    vfft_cfg_t tight;
    const int T = cfg->nthreads > 1 ? cfg->nthreads : 1, c2r = cfg->transform == VFFT_C2R;
    const int ip = cfg->placement == VFFT_INPLACE;
    //! _vfft_create_estimate sends a lane-major batch elsewhere before it comes here.
    if ((cfg->dims != 2 && cfg->dims != 3) || (cfg->howmany > 1 && cfg->batch_geom == VFFT_BATCH_LANE_MAJOR))
    {
        _vfft_warn(EST_WARN_PREFIX "it plans one R2C or C2R transform at rank 2 or 3 here, or a contiguous batch "
                   "of them");
        return NULL;
    }
    /* VFFT_FLAG_OWN_PITCH lets the plan choose the row pitch of its in-place buffer. It is served
     * on the requests of vfft_policy_own_pitch_ok, the rule of the measuring create too. The
     * formulas and the rows of this file are those of the caller's pitch, N_last / 2 + 1
     * complex values, so that is the pitch that an estimate plan chooses: the request is
     * planned as the in-place request at that pitch, which is the request without the flag,
     * and vfft_info().stride reports the pitch from the plan, as for every in-place real plan.
     * The flag is not passed on to the build: given it, the create pads the pitch where
     * vfft_policy_il2d_ip_pitch says so, and at a padded pitch it reads the choices that
     * depend on the pitch from tokens of their own (_p), which a recipe at the caller's pitch
     * does not hold, so the create would measure them. */
    if (cfg->owned_buffers)
    {
        if (!vfft_policy_own_pitch_ok(cfg, T))
        {
            _vfft_warn("vfft_create: VFFT_FLAG_OWN_PITCH is served for one in-place interleaved 2D or 3D real transform "
                       "only (drop the flag)");
            return NULL;
        }
        tight = *cfg;
        tight.owned_buffers = 0;
        cfg = &tight;
    }
    //! Two recipes, with that of one thread for the copies: allocated, and not on the stack.
    if (cfg->dims == 2)
    {
        est_plan2dr_t *p = (est_plan2dr_t *)vfft_plain_malloc(sizeof *p), *q = (est_plan2dr_t *)vfft_plain_malloc(sizeof *q);
        if (!p || !q)
        {
            free(p);
            free(q);
            _vfft_warn(EST_WARN_PREFIX "out of memory");
            return NULL;
        }
        if (est_plan_2d_real(m, cfg->n[0], cfg->n[1], c2r, ip, T, p, why, sizeof why) ||
            (cfg->howmany > 1 && T > 1 && est_plan_2d_real(m, cfg->n[0], cfg->n[1], c2r, ip, 1, q, why, sizeof why)))
            h = NULL;
        else if (cfg->howmany > 1)
            h = est_build_real_ndb(p, NULL, T > 1 ? q : NULL, NULL, NULL,
                                   T > 1 && est__real_nd_batch_whole(m, 16 * (size_t)cfg->n[0] * ((size_t)cfg->n[1] / 2 + 1),
                                                                     cfg->howmany, T),
                                   cfg, NULL, why, sizeof why);
        else
            h = est_build_real_2d(p, cfg, NULL, why, sizeof why);
        free(p);
        free(q);
    }
    else
    {
        est_plan3dr_t *p = (est_plan3dr_t *)vfft_plain_malloc(sizeof *p), *q = (est_plan3dr_t *)vfft_plain_malloc(sizeof *q),
                      *g = (est_plan3dr_t *)vfft_plain_malloc(sizeof *g); //! allocated, not on the stack
        const int groups = cfg->howmany > 1 && T > 1 && vfft_policy_pq_groups_ok(cfg, cfg->howmany, T);
        if (!p || !q || !g)
        {
            free(p);
            free(q);
            free(g);
            _vfft_warn(EST_WARN_PREFIX "out of memory");
            return NULL;
        }
        if (est_plan_3d_real(m, cfg->n[0], cfg->n[1], cfg->n[2], c2r, ip, T, p, why, sizeof why) ||
            (cfg->howmany > 1 && T > 1 && est_plan_3d_real(m, cfg->n[0], cfg->n[1], cfg->n[2], c2r, ip, 1, q, why, sizeof why)) ||
            (groups && est_plan_3d_real(m, cfg->n[0], cfg->n[1], cfg->n[2], c2r, ip, T / (int)cfg->howmany, g, why, sizeof why)))
            h = NULL;
        else if (cfg->howmany > 1)
            h = est_build_real_ndb(NULL, p, NULL, T > 1 ? q : NULL, groups ? g : NULL,
                                   T > 1 && est__real_nd_batch_whole(m, 16 * (size_t)cfg->n[0] * (size_t)cfg->n[1] *
                                                                            ((size_t)cfg->n[2] / 2 + 1), cfg->howmany, T),
                                   cfg, NULL, why, sizeof why);
        else
            h = est_build_real_3d(p, cfg, NULL, why, sizeof why);
        free(p);
        free(q);
        free(g);
    }
    if (!h)
        _vfft_warn(EST_WARN_PREFIX "%s", why);
    return (vfft_plan)h;
}

#endif // VFFT_IL_REAL_ESTIMATE_ND_IL_H
