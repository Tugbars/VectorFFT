/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/*!
 * @file il2d_real_axis.h
 * @brief A form of the 2D R2C plan with the real transform along N1, for an even N1 and an
 *        odd N2.
 *
 * Why. The standard walk puts the step from real to complex on the rows: N1 real rows of N2
 * points, and at an odd N2 each row runs as a complex transform, which at a prime N2 costs
 * nearly a full complex transform. This form puts that step on the columns, and halves the
 * row work: M + 1 complex transforms of N2, with M = N1 / 2, in place of N1.
 * @verbatim
 *   1  pack     W[m][n] = x[2m][n] + i x[2m+1][n], m < M: a complex plane of M x N2, at the
 *               pitch N2
 *   2  columns  the complex column chain of length M down every column of W, in place and
 *               in scrambled order: the column pass that a 2D complex plan of M x N2 has,
 *               built as a child of this plan on a private store (the rax_ tokens on the
 *               row of the real plan). A prime M takes the Bluestein or the turned prime
 *               pass, and comes out natural
 *   3  fold     for every column, with Z its spectrum in W (read through the map of the
 *               chain, which puts it in natural order at no cost):
 *                 A[0] = Re Z[0] + Im Z[0],   A[M] = Re Z[0] - Im Z[0]
 *                 for k = 1 .. M/2:  E = (Z[k] + conj Z[M-k]) / 2
 *                                    O = -i (Z[k] - conj Z[M-k]) / 2
 *                                    A[k] = E + w^k O,   A[M-k] = conj(E - w^k O)
 *               with w = e^(-2 pi i / N1). A holds the spectra of the real columns, rows
 *               0 .. M: a plane of (M + 1) x N2 in natural order
 *   4  rows     complex transforms of N2 on the M + 1 rows of A: a contiguous batch, built
 *               as a child of this plan (the raxr_ tokens), out of place into T
 *   5  out      row k of the half-spectrum plane, k <= M, is the bins 0 .. hp1-1 of T[k];
 *               row N1 - k, 0 < k < M, is the conjugate of the bins (N2 - f) mod N2 of T[k]
 * @endverbatim
 * The fold works across a row, value by value.
 *
 * The form is a candidate, and never a default. It is raced at create against the standard
 * walk on the whole transform, with the row pass and the column pass of the plan as the plan
 * runs them, after a check that the two give the same plane to 1e-10, and it has to win by
 * the margin of the races (VFFT_RACE_HYST). The choice is recorded on the row of the real
 * plan, at its thread count: raxis=n1 for this form, raxis=n2 for the standard walk.
 * VFFT_IL2D_RAXIS=n1 or n2 sets it by hand, and nothing is then recorded. Which requests
 * are candidates is the rule vfft_policy_il2d_raxis_ok (il/planning/policy_il.h): R2C,
 * interleaved, out of place, one thread, an even N1 of at least 4, and an odd N2.
 *
 * vfft.c includes it after il/rank2/il2d_real_plan.h, whose row pass and column pass the
 * standard walk of the race runs, and before vfft_execute.h, which runs and frees the form.
 */
#ifndef VFFT_IL2D_REAL_AXIS_H
#define VFFT_IL2D_REAL_AXIS_H

/*! Tells whether the plan is a candidate for the form: by the rule of the request
 *  (il/planning/policy_il.h), and with a standard walk to race against. */
static int _il2d_rax_admits(const struct vfft_plan_s *h, const vfft_cfg_t *cfg)
{
    return h->il2d_row && h->il2d_oddn2 && vfft_policy_il2d_raxis_ok(cfg, h->nthreads, h->N, h->N2);
}

//! Frees everything that the form owns; the standard walk of the plan is untouched.
static void _il2d_rax_free(struct vfft_plan_s *h)
{
    vfft_aligned_free(h->il2d_rax_W);
    vfft_aligned_free(h->il2d_rax_A);
    vfft_aligned_free(h->il2d_rax_T);
    vfft_aligned_free(h->il2d_rax_tw);
    free(h->il2d_rax_perm);
    if (h->il2d_rax_row)
        vfft_destroy((vfft_plan)h->il2d_rax_row);
    vfft_child_store_free(h->il2d_rax_col.tpcS);
    h->il2d_rax_col.tpcS = NULL;
    _il2d_col_free(&h->il2d_rax_col); //! its tables and planes; zeroes the descriptor
    vfft_child_store_free(h->il2d_raxS);
    vfft_child_store_free(h->il2d_rax_rowS);
    h->il2d_rax_W = h->il2d_rax_A = h->il2d_rax_T = h->il2d_rax_tw = NULL;
    h->il2d_rax_perm = NULL;
    h->il2d_rax_row = NULL;
    h->il2d_raxS = h->il2d_rax_rowS = NULL;
    h->il2d_rax_on = 0;
    h->il2d_rax_M = 0;
}

//! Step 1, the pack: two real rows into one complex row.
static void _il2d_rax_pack(const double *x, double *W, size_t M, size_t N2)
{
    size_t m, n;
    for (m = 0; m < M; m++)
    {
        const double *a = x + 2 * m * N2, *b = a + N2;
        double *w = W + 2 * m * N2;
        n = 0;
#if defined(__AVX512F__)
        //! Eight columns in a step: one permute of two sources interleaves the two rows.
        {
            const __m512i lo = _mm512_setr_epi64(0, 8, 1, 9, 2, 10, 3, 11), hi = _mm512_setr_epi64(4, 12, 5, 13, 6, 14, 7, 15);
            for (; n + 8 <= N2; n += 8)
            {
                const __m512d va = _mm512_loadu_pd(a + n), vb = _mm512_loadu_pd(b + n);
                _mm512_storeu_pd(w + 2 * n, _mm512_permutex2var_pd(va, lo, vb));
                _mm512_storeu_pd(w + 2 * n + 8, _mm512_permutex2var_pd(va, hi, vb));
            }
        }
#endif
#if defined(__AVX2__)
        for (; n + 4 <= N2; n += 4)
        {
            const __m256d va = _mm256_loadu_pd(a + n), vb = _mm256_loadu_pd(b + n);
            const __m256d lo = _mm256_unpacklo_pd(va, vb), hi = _mm256_unpackhi_pd(va, vb);
            _mm256_storeu_pd(w + 2 * n, _mm256_permute2f128_pd(lo, hi, 0x20));
            _mm256_storeu_pd(w + 2 * n + 4, _mm256_permute2f128_pd(lo, hi, 0x31));
        }
#endif
        for (; n < N2; n++)
        {
            w[2 * n] = a[n];
            w[2 * n + 1] = b[n];
        }
    }
}

/*! Step 3, the fold: from the column spectra in W, read through perm, to the rows 0 .. M of
 *  A, in natural order. */
static void _il2d_rax_fold(const double *W, double *A, size_t M, size_t N2, const int *perm, const double *tw)
{
    const double *Z0 = W + 2 * (perm ? (size_t)perm[0] : 0) * N2;
    double *A0 = A, *AM = A + 2 * M * N2;
    size_t k, n;
    for (n = 0; n < N2; n++)
    {
        const double r = Z0[2 * n], i = Z0[2 * n + 1];
        A0[2 * n] = r + i;
        A0[2 * n + 1] = 0.0;
        AM[2 * n] = r - i;
        AM[2 * n + 1] = 0.0;
    }
    for (k = 1; 2 * k <= M; k++)
    {
        const size_t rk = perm ? (size_t)perm[k] : k, rm = perm ? (size_t)perm[M - k] : M - k;
        const double *Pk = W + 2 * rk * N2, *Pm = W + 2 * rm * N2;
        double *Ak = A + 2 * k * N2, *Am = A + 2 * (M - k) * N2;
        const double wr = tw[2 * k], wi = tw[2 * k + 1];
        const int mirror = (2 * k < M);
        n = 0;
#if defined(__AVX512F__)
        //! Four columns in a step, with the operations of the 256-bit step.
        {
            const __m512d cj = _mm512_setr_pd(0.0, -0.0, 0.0, -0.0, 0.0, -0.0, 0.0, -0.0), half = _mm512_set1_pd(0.5);
            const __m512d vwr = _mm512_set1_pd(wr), vwi = _mm512_setr_pd(-wi, wi, -wi, wi, -wi, wi, -wi, wi);
            for (; n + 4 <= N2; n += 4)
            {
                const __m512d P = _mm512_loadu_pd(Pk + 2 * n), Q = _mm512_xor_pd(_mm512_loadu_pd(Pm + 2 * n), cj);
                const __m512d E = _mm512_mul_pd(half, _mm512_add_pd(P, Q)), D = _mm512_mul_pd(half, _mm512_sub_pd(P, Q));
                //! O = -i D, and T = w^k O.
                const __m512d O = _mm512_xor_pd(_mm512_permute_pd(D, 0x55), cj);
                const __m512d T = _mm512_fmadd_pd(O, vwr, _mm512_mul_pd(_mm512_permute_pd(O, 0x55), vwi));
                _mm512_storeu_pd(Ak + 2 * n, _mm512_add_pd(E, T));
                if (mirror)
                    _mm512_storeu_pd(Am + 2 * n, _mm512_xor_pd(_mm512_sub_pd(E, T), cj));
            }
        }
#endif
#if defined(__AVX2__)
        {
            const __m256d cj = _mm256_setr_pd(0.0, -0.0, 0.0, -0.0), half = _mm256_set1_pd(0.5);
            const __m256d vwr = _mm256_set1_pd(wr), vwi = _mm256_setr_pd(-wi, wi, -wi, wi);
            for (; n + 2 <= N2; n += 2)
            {
                const __m256d P = _mm256_loadu_pd(Pk + 2 * n), Q = _mm256_xor_pd(_mm256_loadu_pd(Pm + 2 * n), cj);
                const __m256d E = _mm256_mul_pd(half, _mm256_add_pd(P, Q)), D = _mm256_mul_pd(half, _mm256_sub_pd(P, Q));
                //! O = -i D, and T = w^k O.
                const __m256d O = _mm256_xor_pd(_mm256_permute_pd(D, 0x5), cj);
                const __m256d T = _mm256_fmadd_pd(O, vwr, _mm256_mul_pd(_mm256_permute_pd(O, 0x5), vwi));
                _mm256_storeu_pd(Ak + 2 * n, _mm256_add_pd(E, T));
                if (mirror)
                    _mm256_storeu_pd(Am + 2 * n, _mm256_xor_pd(_mm256_sub_pd(E, T), cj));
            }
        }
#endif
        for (; n < N2; n++)
        {
            const double pr = Pk[2 * n], pi = Pk[2 * n + 1], qr = Pm[2 * n], qi = -Pm[2 * n + 1];
            const double er = 0.5 * (pr + qr), ei = 0.5 * (pi + qi), dr = 0.5 * (pr - qr), di = 0.5 * (pi - qi);
            const double orr = di, oi = -dr; //! -i D
            const double tr = orr * wr - oi * wi, ti = orr * wi + oi * wr;
            Ak[2 * n] = er + tr;
            Ak[2 * n + 1] = ei + ti;
            if (mirror)
            {
                Am[2 * n] = er - tr;
                Am[2 * n + 1] = -(ei - ti);
            }
        }
    }
}

//! Step 5, the mirror of a row: dst[j] = conj(src[(n - j) mod n]) for j < cnt.
static void _il2d_rax_mirror(double *dst, const double *src, size_t n, size_t cnt)
{
    size_t j = 0;
    if (cnt)
    {
        dst[0] = src[0];
        dst[1] = -src[1];
        j = 1;
    }
#if defined(__AVX512F__)
    //! Four values in a step: one shuffle of 128-bit lanes reverses the source vector.
    {
        const __m512d cj = _mm512_setr_pd(0.0, -0.0, 0.0, -0.0, 0.0, -0.0, 0.0, -0.0);
        //! dst[j .. j+3] = the conjugates of src[n-j], src[n-j-1], src[n-j-2], src[n-j-3].
        for (; j + 4 <= cnt; j += 4)
        {
            const __m512d v = _mm512_loadu_pd(src + 2 * (n - j - 3));
            _mm512_storeu_pd(dst + 2 * j, _mm512_xor_pd(_mm512_shuffle_f64x2(v, v, 0x1B), cj));
        }
    }
#endif
#if defined(__AVX2__)
    {
        const __m256d cj = _mm256_setr_pd(0.0, -0.0, 0.0, -0.0);
        //! dst[j], dst[j+1] = the conjugates of src[n-j], src[n-j-1].
        for (; j + 2 <= cnt; j += 2)
        {
            const __m256d v = _mm256_loadu_pd(src + 2 * (n - j - 1));
            _mm256_storeu_pd(dst + 2 * j, _mm256_xor_pd(_mm256_permute2f128_pd(v, v, 0x01), cj));
        }
    }
#endif
    for (; j < cnt; j++)
    {
        dst[2 * j] = src[2 * (n - j)];
        dst[2 * j + 1] = -src[2 * (n - j) + 1];
    }
}
//! Step 5, the output: the rows 0 .. M copied, and the rows N1 - k as mirrors of the rows k.
static void _il2d_rax_out(const double *T, double *z, size_t N1, size_t N2, size_t M, size_t hp1)
{
    size_t k;
    for (k = 0; k <= M; k++)
        memcpy(z + 2 * k * hp1, T + 2 * k * N2, 2 * hp1 * sizeof(double));
    for (k = 1; k < M; k++)
        _il2d_rax_mirror(z + 2 * (N1 - k) * hp1, T + 2 * k * N2, N2, hp1);
}

//! Runs the form: from x, N1 x N2 reals, to z, the half-spectrum plane of N1 x hp1.
static void _il2d_rax_exec_fwd(struct vfft_plan_s *h, const double *x, double *z)
{
    const size_t N1 = (size_t)h->N, N2 = (size_t)h->N2, M = (size_t)h->il2d_rax_M, hp1 = N2 / 2 + 1;
    _il2d_rax_pack(x, h->il2d_rax_W, M, N2);
    _il2d_col_exec(&h->il2d_rax_col, h->il2d_rax_W, h->il2d_rax_W, /*reverse=*/0);
    _il2d_rax_fold(h->il2d_rax_W, h->il2d_rax_A, M, N2, h->il2d_rax_perm, h->il2d_rax_tw);
    _vfft_exec6((vfft_plan)h->il2d_rax_row, VFFT_FORWARD, h->il2d_rax_A, NULL, h->il2d_rax_T, NULL);
    _il2d_rax_out(h->il2d_rax_T, z, N1, N2, M, hp1);
}

/*! Builds the form: its two child plans, its planes and its twiddles. Returns 0 when a part
 *  does not build; the caller then frees what was built (_il2d_rax_free). */
static int _il2d_rax_build(struct vfft_plan_s *h, struct vfft_wisdom_s *W, const vfft_cfg_t *cfg, int ord, int T)
{
    const int N1 = h->N, N2 = h->N2, M = N1 / 2;
    const size_t rn2 = (size_t)N2;
    const char *log = getenv("VFFT_IL2D_LOG");
    struct vfft_wisdom_s *const W0 = _il2d_blu_ctx.W; //! the context of this create, put back later
    const vfft_cfg_t *const c0 = _il2d_blu_ctx.cfg;
    vw2_ilcol_key_t pck;
    vw2_key_t pk;
    int k;
    memset(&pck, 0, sizeof pck);
    pck.rank = 2; pck.n0 = N1; pck.n1 = N2; pck.ord = ord; pck.real = 1; pck.nthreads = T; pck.ip = h->il2d_ip;
    vw2__ilcol_key(&pck, &pk);
    if (!h->il2d_raxS)
        h->il2d_raxS = vfft_child_store_for(W ? &W->vw2 : NULL, &pk, "rax_");
    if (!h->il2d_rax_rowS)
        h->il2d_rax_rowS = vfft_child_store_for(W ? &W->vw2 : NULL, &pk, "raxr_");
    if (!h->il2d_raxS || !h->il2d_rax_rowS)
        return 0;
    h->il2d_rax_M = M;
    /* Step 2, the column pass of M down the N2 columns, as a child: the shared builder of a
     * column pass, against the private store of the form (rax_), in scrambled order, on one
     * thread. Nothing is saved from here (wisdom_write = 0). */
    {
        vfft_cfg_t cc = *cfg;
        vw2_ilcol_key_t ck;
        char forms[64];
        int bwl = -1, btf = -1, bro = -1, bcmt = -1, bcmtt = -1, bblu = -1, ok;
        cc.wisdom = (vfft_wisdom *)h->il2d_raxS;
        cc.wisdom_write = 0;
        cc.nthreads = 1;
        memset(&ck, 0, sizeof ck);
        ck.rank = 2; ck.n0 = M; ck.n1 = N2; ck.ord = VW2_ORD_SCR; ck.nthreads = 1;
        memset(&h->il2d_rax_col, 0, sizeof h->il2d_rax_col);
        forms[0] = 0;
        _il2d_blu_ctx.W = h->il2d_raxS;
        _il2d_blu_ctx.cfg = &cc;
        ok = _il2d_col_build(h->il2d_raxS, &cc, &ck, M, rn2, /*nat_req=*/0, &h->il2d_rax_col, forms, sizeof forms,
                             &bwl, &btf, &bro, &bcmt, &bcmtt, &bblu, NULL);
        _il2d_blu_ctx.W = W0;
        _il2d_blu_ctx.cfg = c0;
        if (!ok)
        {
            if (log)
                fprintf(stderr, "[il2d-real] raxis %dx%d: no column chain at M=%d -- the form does not build\n", N1, N2, M);
            return 0;
        }
        h->il2d_rax_col.N = M;
        h->il2d_rax_col.rn = rn2;
        h->il2d_rax_col.wl = 0;
        h->il2d_rax_col.cut = 0;
        h->il2d_rax_col.nat = 0;
        h->il2d_rax_col.colmt = 0;
    }
    /* The order of the rows after the scrambled pass: the map of the chain gives the natural
     * row of each row of the pass, and the fold reads row k where the pass has left it, at
     * the row that the map names. */
    if (!h->il2d_rax_col.blu && h->il2d_rax_col.nst >= 2)
    {
        int *np = _il2d_nat_perm(h->il2d_rax_col.R, h->il2d_rax_col.nst, M);
        if (!np)
        {
            if (log)
                fprintf(stderr, "[il2d-real] raxis %dx%d: the chain's permutation at M=%d does not derive -- the form does not build\n", N1, N2, M);
            return 0;
        }
        h->il2d_rax_perm = (int *)vfft_plain_malloc((size_t)M * sizeof(int));
        if (!h->il2d_rax_perm)
        {
            free(np);
            return 0;
        }
        for (k = 0; k < M; k++)
            h->il2d_rax_perm[np[k]] = k;
        free(np);
    }
    /* Step 4, the batch of complex transforms of N2 over the M + 1 folded rows, as a child
     * (raxr_): contiguous, natural order, out of place, one thread. */
    {
        vfft_cfg_t rc;
        memset(&rc, 0, sizeof rc);
        rc.transform = VFFT_C2C;
        rc.placement = VFFT_OUTOFPLACE;
        rc.rigor = cfg->rigor;
        rc.dims = 1;
        rc.n[0] = N2;
        rc.howmany = (size_t)M + 1;
        rc.batch_geom = VFFT_BATCH_CONTIGUOUS;
        rc.layout = VFI_LAYOUT_IL;
        rc.order = VFI_ORDER_NATURAL;
        rc.nthreads = 1;
        rc.wisdom = (vfft_wisdom *)h->il2d_rax_rowS;
        rc.wisdom_write = 0;
        rc.recalibrate = cfg->recalibrate;
        h->il2d_rax_row = (struct vfft_plan_s *)_vfft_create_cfg(&rc);
        _il2d_blu_ctx.W = W0; //! a create inside this one sets the context to its own store
        _il2d_blu_ctx.cfg = c0;
        if (!h->il2d_rax_row)
        {
            if (log)
                fprintf(stderr, "[il2d-real] raxis %dx%d: the c2c batch at %d x %d does not build -- the form does not build\n", N1, N2, N2, M + 1);
            return 0;
        }
    }
    h->il2d_rax_W = (double *)vfft_aligned_alloc((2 * (size_t)M * rn2 + 8) * sizeof(double));
    h->il2d_rax_A = (double *)vfft_aligned_alloc((2 * ((size_t)M + 1) * rn2 + 8) * sizeof(double));
    h->il2d_rax_T = (double *)vfft_aligned_alloc((2 * ((size_t)M + 1) * rn2 + 8) * sizeof(double));
    h->il2d_rax_tw = (double *)vfft_aligned_alloc(2 * ((size_t)M + 1) * sizeof(double));
    if (!h->il2d_rax_W || !h->il2d_rax_A || !h->il2d_rax_T || !h->il2d_rax_tw)
        return 0;
    //! w^k = e^(-2 pi i k / N1), each rounded once (common/math/tw_exact.h).
    for (k = 0; k <= M; k++)
    {
        double c, s;
        vfft_cs2pi_exact((long long)k, (long long)N1, &c, &s);
        h->il2d_rax_tw[2 * k] = c;
        h->il2d_rax_tw[2 * k + 1] = -s;
    }
    return 1;
}

/*! Records the choice on the row of the real plan, and saves the store. Where the plan has no
 *  row yet, the row is made first. */
static void _il2d_rax_bank(struct vfft_wisdom_s *W, const vfft_cfg_t *cfg, struct vfft_plan_s *h,
                           int N1, int N2, int ord, int T, const char *val)
{
    if (!W || W->vw2_off_2d)
        return;
    if (vw2_2d_rl_tok_sets(&W->vw2, N1, N2, ord, T, "raxis", val, h->il2d_ip) != 0)
    {
        vw2_2d_rl_bank(&W->vw2, N1, N2, 0, h->il2d_col.R, h->il2d_col.nst, -1, -1, 0,
                       (N1 & (N1 - 1)) ? h->il2d_col.blu : -1, 0.0, ord, T, h->il2d_ip);
        if (vw2_2d_rl_tok_sets(&W->vw2, N1, N2, ord, T, "raxis", val, h->il2d_ip) != 0)
        {
            fprintf(stderr, "vfft: the 2D real raxis verdict NOT banked at %dx%d -- the cell will re-race\n", N1, N2);
            return;
        }
    }
    _vw2_persist(W, cfg);
}

//! The race: the standard walk against the form, on the whole transform.

//! The context of the two candidates.
typedef struct
{
    struct vfft_plan_s *h;
    const double *x;
    double *z;
} _il2d_rax_arm_t;
//! Candidate: the standard walk, the rows and then the columns.
static void _il2d_rax_arm_std(void *v)
{
    _il2d_rax_arm_t *a = (_il2d_rax_arm_t *)v;
    _il2d_real_rows_fwd(a->h, a->x, a->z);
    _il2d_real_cols(a->h, a->z, a->z, /*reverse=*/0);
}
//! Candidate: the form with the real transform along N1.
static void _il2d_rax_arm_rax(void *v)
{
    _il2d_rax_arm_t *a = (_il2d_rax_arm_t *)v;
    _il2d_rax_exec_fwd(a->h, a->x, a->z);
}

/*! Sets the form on the plan: by the environment, by raxis= on the row, or by the race. It
 *  runs after the row pass and the column pass of the standard walk are planned, because
 *  the race runs both of them. */
static void _il2d_rax_plan(struct vfft_plan_s *h, struct vfft_wisdom_s *W, const vfft_cfg_t *cfg,
                           int N1, int N2, int ord, int T)
{
    const char *log = getenv("VFFT_IL2D_LOG"), *e = vfft_dev_switch("VFFT_IL2D_RAXIS");
    h->il2d_rax_on = 0;
    if (!_il2d_rax_admits(h, cfg))
        return;
    //! Set by hand: it goes before the store, and nothing is recorded.
    if (e && e[0])
    {
        if (!strcmp(e, "n2") || !strcmp(e, "0"))
            return;
        if (!strcmp(e, "n1") || !strcmp(e, "1"))
        {
            if (_il2d_rax_build(h, W, cfg, ord, T))
                h->il2d_rax_on = 1;
            else
            {
                _il2d_rax_free(h);
                _vfft_warn("vfft_create: VFFT_IL2D_RAXIS=n1 does not build at %dx%d (the standard walk stands)", N1, N2);
            }
            return;
        }
        _vfft_warn("vfft_create: VFFT_IL2D_RAXIS=%s is not n1 or n2 (the standard walk stands)", e);
        return;
    }
    if (!W || W->vw2_off_2d)
        return;
    //! The choice on the row.
    if (!cfg->recalibrate)
    {
        const char *tok = vw2_2d_rl_tok_gets(&W->vw2, N1, N2, ord, T, "raxis", h->il2d_ip);
        if (tok)
        {
            if (strcmp(tok, "n1"))
                return; //! n2: the standard walk
            if (_il2d_rax_build(h, W, cfg, ord, T))
            {
                h->il2d_rax_on = 1;
                return;
            }
            _il2d_rax_free(h); //! it no longer builds: the race decides again
        }
    }
    //! It does not build: nothing is recorded, since it may build at another time.
    if (!_il2d_rax_build(h, W, cfg, ord, T))
    {
        _il2d_rax_free(h);
        return;
    }
    {
        const size_t hp1 = (size_t)N2 / 2 + 1, RN = (size_t)N1 * (size_t)N2, CN = 2 * (size_t)N1 * hp1;
        double *x = (double *)vfft_aligned_alloc((RN + 8) * sizeof(double));
        double *z = (double *)vfft_aligned_alloc((CN + 8) * sizeof(double));
        double *zr = (double *)vfft_aligned_alloc((CN + 8) * sizeof(double));
        _il2d_rax_arm_t as, ar;
        vfft_race_arm_t arms[2];
        double ns[2], t0, est, err;
        int reps, win;
        if (!x || !z || !zr)
        {
            vfft_aligned_free(x); vfft_aligned_free(z); vfft_aligned_free(zr);
            _il2d_rax_free(h);
            return;
        }
        {
            unsigned sd = 0x9e3779b9u ^ (unsigned)N1 ^ ((unsigned)N2 << 12);
            size_t j;
            for (j = 0; j < RN + 8; j++)
            {
                sd = sd * 1664525u + 1013904223u;
                x[j] = (double)(sd >> 8) / (double)(1u << 24) - 0.5;
            }
        }
        as.h = h; as.x = x; as.z = zr;
        ar.h = h; ar.x = x; ar.z = z;
        //! The check: the plane of the form against that of the standard walk.
        memset(zr, 0, (CN + 8) * sizeof(double));
        memset(z, 0, (CN + 8) * sizeof(double));
        _il2d_rax_arm_std(&as);
        _il2d_rax_arm_rax(&ar);
        err = _zrpr_relerr(z, zr, CN);
        if (!(err < 1e-10))
        {
            fprintf(stderr, "[il2d-real] raxis %dx%d: the real axis on N1 FAILS the gate (rel %.2e) -- dropped\n", N1, N2, err);
            vfft_aligned_free(x); vfft_aligned_free(z); vfft_aligned_free(zr);
            _il2d_rax_free(h);
            return;
        }
        arms[0].name = "n2"; arms[0].run = _il2d_rax_arm_std; arms[0].ctx = &as;
        arms[1].name = "n1"; arms[1].run = _il2d_rax_arm_rax; arms[1].ctx = &ar;
        _vfft_create_race_count++;
        t0 = vfft_now_ns();
        _il2d_rax_arm_std(&as);
        est = vfft_now_ns() - t0;
        reps = (int)(3.0e5 / (est > 1.0 ? est : 1.0));
        if (reps < 1) reps = 1;
        if (reps > 4096) reps = 4096;
        //! The median of 9 alternated rounds, with a pause first, as the race of the row pass.
        {
            const vfft_race_proto_t proto = { 9, reps, VFFT_RACE_MEDIAN, 1, 1, NULL, NULL, 1, 0 };
            vfft_race_run(&proto, arms, 2, ns);
        }
        win = vfft_race_beats(ns[1], ns[0], VFFT_RACE_HYST); //! it has to win by the margin
        if (log)
        {
            char cs[48];
            int i, off = 0;
            cs[0] = 0;
            for (i = 0; i < h->il2d_rax_col.nst && off < 40; i++)
                off += snprintf(cs + off, sizeof cs - (size_t)off, "%s%d", i ? "." : "", h->il2d_rax_col.R[i]);
            fprintf(stderr, "[il2d-real] raxis %dx%d race: reps=%d | n2 (rows then columns)=%.0f n1 (the real axis on N1: chain %s%s at M=%d)=%.0f -> %s\n",
                    N1, N2, reps, ns[0], cs, h->il2d_rax_col.blu ? " blu" : "", h->il2d_rax_M, ns[1], win ? "n1" : "n2");
        }
        vfft_aligned_free(x); vfft_aligned_free(z); vfft_aligned_free(zr);
        if (win)
            h->il2d_rax_on = 1;
        else
            _il2d_rax_free(h);
        _il2d_rax_bank(W, cfg, h, N1, N2, ord, T, win ? "n1" : "n2");
    }
}

#endif // VFFT_IL2D_REAL_AXIS_H
