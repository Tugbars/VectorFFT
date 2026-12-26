/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/*!
 * @file c2c_oop_create_il.h
 * @brief Create of one 1D complex transform, out of place, interleaved.
 *
 * Why a create is a replay. Which engine serves a length, with which factorization and which
 * kernel forms, is never decided by a rule in this file. It is read from the row that the
 * wisdom store holds for this length, order, placement and thread count. When the store has
 * no row, the planner measures the candidates and records the winner (_k1_il_plan_race,
 * il/rank1/k1_commit.h), and this create then reads the row that it just got. A plan that was
 * measured and a plan that is served from the store therefore come out of the same code, and
 * are the same plan.
 *
 * A row that this build cannot build as written (it names a kernel that the build lacks, or
 * an engine that refuses the length) counts as missing: the configuration is measured again
 * and the row replaced. A length that no interleaved engine serves is refused. The split
 * layout is never used in its place.
 *
 * In reading order:
 * @verbatim
 *   _c2c_oop_finish_il        the engine's threaded form, where the plan has threads
 *   _c2c_oop_create_k1_il     reads the row, measures on a miss, builds the engine
 *   _vfft_create_c2c_oop_il   the create: one pass, or two when the row was stale
 * @endverbatim
 * Where it sits: il/il_create.h includes this file. It calls functions of vfft.c and of
 * il/rank1/k1_commit.h, which stand before it in vfft.c.
 */
#ifndef VFFT_IL_C2C_OOP_CREATE_IL_H
#define VFFT_IL_C2C_OOP_CREATE_IL_H

/*!
 * @brief The last step of every plan built here: the threaded form of its engine.
 *
 * Whether an engine runs faster on the plan's threads, and in which threaded form, is a
 * choice of its own, stored or measured for the plan's thread count. Every plan that this
 * file returns passes through here, so that no early return can hand out a plan for several
 * threads without that choice.
 *
 * @param h      the plan
 * @param zt_mt  not used
 * @param W      the wisdom store
 * @param cfg    the request
 * @param N      the length
 * @return h
 */
static vfft_plan _c2c_oop_finish_il(struct vfft_plan_s *h, int zt_mt,
                                 struct vfft_wisdom_s *W,
                                 const vfft_cfg_t *cfg, int N)
{
    (void)zt_mt;
    if (h->k1ilfd && h->K == 1 && h->nthreads > 1)
        _ilfd_mt_replay_or_race(h, W, cfg, N); //! the flat chain
    if (h->k1ztt && h->K == 1 && h->nthreads > 1)
        _ztt_mt_replay_or_race(h, W, cfg, N);  //! ZTURN-T
    if (h->k1ilpr && h->K == 1 && h->nthreads > 1)
        _ilpr_mt_replay_or_race(h, W, cfg, N); //! the prime engine
    if (h->k1fs && h->K == 1 && h->nthreads > 1)
        _k1fs_mt_replay_or_race(h, W, cfg, N); //! the four-step: its split at this thread count
    return h;
}

/*!
 * @brief Reads the configuration's row, measures when there is none, and builds the engine.
 *
 * The row names one engine. The blocks below take the engines in a fixed order and build the
 * one that the row names, from the row's factorization and kernel forms. An engine whose
 * plan cannot be built leaves the route at "none": the route always names what was really
 * built, so that execute never follows a route to a plan that is not there.
 *
 * @param cfg    the request
 * @param W      the wisdom store
 * @param N      the length
 * @param stale  out: 1 when the stored row did not build as written, and the caller must
 *               measure the configuration again; -1 when a measurement ran out of memory
 *               (NULL is returned, and the caller refuses the create); else 0
 * @return the plan, or NULL
 */
static struct vfft_plan_s *_c2c_oop_create_k1_il(const vfft_cfg_t *cfg,
                                                 struct vfft_wisdom_s *W,
                                                 int N, int *stale)
{
    int ilr = VFFT_K1_IL_2P;
    int iR1 = 0, iR2 = 0;
    int forms_bad = 0, c3_from_row = 0;
    *stale = 0;
    /* The rows of this configuration: kin for natural order, ki for the order that the request
     * names. (With vw2_off_oop set they come from the older table.) */
    vfft_oop_il_entry_t kib, kinb;
    const vfft_oop_wisdom_entry_t *kle =
        W->vw2_off_oop ? vfft_oop_wisdom_lookup_k1(&W->oop, N) : NULL;
    if (kle)
        vfft_oop_il_from_legacy(&kinb, kle);
    const vfft_oop_il_entry_t *kin =
        W->vw2_off_oop ? (kle ? &kinb : NULL)
                       : (vw2_oop_lookup_k1_il_cell(&W->vw2, N, 0, 0, _vfft_plan_threads(cfg), &kinb) ? &kinb : NULL);
    /* A request for scrambled order reads the row of scrambled order. The default and natural
     * order read the natural row. The two rows are never compared with each other. */
    const int scr_req = (vfft_policy_ord_k1(cfg, N, /*inplace=*/0) == VW2_ORD_SCR &&
                         cfg->layout == VFI_LAYOUT_IL && !W->vw2_off_oop);
    const vfft_oop_il_entry_t *ki =
        scr_req ? (vw2_oop_lookup_k1_il_cell(&W->vw2, N, 1, 0, _vfft_plan_threads(cfg), &kib) ? &kib : NULL) : kin;
    /* A plan for several threads whose row is missing while the one-thread row exists. In
     * natural order the recipe is chosen by a race at that thread count (_k1_il_t_race).
     * Where that race records nothing, and for scrambled order, the one-thread recipe becomes
     * the row at that thread count. */
    if (cfg->layout == VFI_LAYOUT_IL && !W->vw2_off_oop && !cfg->recalibrate &&
        _vfft_plan_threads(cfg) > 1 && !ki &&
        vw2__oop_k1_scan_pl(&W->vw2, N, VW2_LAY_IL, scr_req, VW2_PL_OOP, 1))
    {
        const int tr = scr_req ? 0 : _k1_il_t_race(W, cfg, N, _vfft_plan_threads(cfg));
        //! Out of memory: the create is refused, with that reason.
        if (tr < 0)
        {
            *stale = -1;
            return NULL;
        }
        if (tr == 0 && vw2_oop_k1_row_at_T(&W->vw2, N, scr_req, 0, _vfft_plan_threads(cfg)))
            _vw2_persist(W, cfg);
        kin = vw2_oop_lookup_k1_il_cell(&W->vw2, N, 0, 0, _vfft_plan_threads(cfg), &kinb) ? &kinb : NULL;
        ki = scr_req ? (vw2_oop_lookup_k1_il_cell(&W->vw2, N, 1, 0, _vfft_plan_threads(cfg), &kib) ? &kib : NULL) : kin;
    }
    /* Measure when there is no usable row: no row at all, a row whose kernel forms were never
     * measured, a prime-engine row at a length that a chain now serves, a four-step row
     * without its child, or a request to measure again. The race records the winner before
     * the code below reads the row, so the default below never builds a plan that is served. */
    //! A prime-engine row where a chain serves N: stale.
    //! A row without measured kernel forms is measured too.
    if (cfg->layout == VFI_LAYOUT_IL &&
        !W->vw2_off_oop &&
        (cfg->recalibrate || !ki || !ki->il_kv_raced ||
         (ki->k1_il_route == VFFT_K1_IL_PRIME && !vfft_policy_prime_cell(N)) ||
         _k1fs_row_stale(W, N, scr_req, 0, _vfft_plan_threads(cfg), ki))) //! a four-step row without its child: stale
    {
        if (vfft_replaying() && _k1_replay_refuse_row(N, scr_req, 0, _vfft_plan_threads(cfg), ki,
                                  ki && _k1fs_row_stale(W, N, scr_req, 0, _vfft_plan_threads(cfg), ki)))
        {
            *stale = -1;
            return NULL;
        }
        const int lines = _k1_il_plan_race(W, cfg, N);
        //! Out of memory: refused with that reason.
        if (lines < 0)
        {
            *stale = -1;
            return NULL;
        }
        if (lines > 0)
        {
            /* The race recorded the one-thread row. The row at the plan's thread count comes
             * from it, as above. */
            if (_vfft_plan_threads(cfg) > 1)
            {
                const int tr = scr_req ? 0 : _k1_il_t_race(W, cfg, N, _vfft_plan_threads(cfg));
                if (tr < 0)
                {
                    *stale = -1;
                    return NULL;
                }
                if (tr == 0 && vw2_oop_k1_row_at_T(&W->vw2, N, scr_req, 0, _vfft_plan_threads(cfg)))
                    _vw2_persist(W, cfg);
            }
            kin = vw2_oop_lookup_k1_il_cell(&W->vw2, N, 0, 0, _vfft_plan_threads(cfg), &kinb) ? &kinb : NULL;
            ki = scr_req ? (vw2_oop_lookup_k1_il_cell(&W->vw2, N, 1, 0, _vfft_plan_threads(cfg), &kib) ? &kib : NULL) : kin;
        }
    }
    /* A route of -1 in the row means that the engine was never measured for this
     * configuration: the default below applies. A route of 0 is the result of a measurement,
     * "no engine serves this", and is taken as such. */
    const int il_banked = (ki && ki->k1_il_route >= 0);
    if (il_banked)
    {
        ilr = ki->k1_il_route;
        iR1 = ki->il_R1;
        iR2 = ki->il_R2;
    }
    if (!il_banked)
    {
        /* The default for a configuration without a measured choice: the one-kernel transform
         * where a kernel exists for N, else the pair whose two radices are closest, both at
         * most 64 (the largest pair kernels), else nothing. The planner measures the real
         * choice; this default serves only a configuration that is never measured. */
        if (vfft_k1_mono_il_fn(N, 0))
        {
            ilr = VFFT_K1_IL_MONO; //! one kernel for the whole length
        }
        else
        {
            for (int R2c = (N < 64 ? N : 64); R2c >= 4; R2c--)
            {
                if (N % R2c)
                    continue;
                int R1c = N / R2c;
                /* Odd radices are allowed: every kernel handles an odd count of columns. Only
                 * the existence of the kernels limits the pair. */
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
            ilr = iR1 ? VFFT_K1_IL_2P_PURE : VFFT_K1_IL_NONE;
        }
    }
    vfft_il2p_plan_t *il2p = NULL;
    /* The pair. Only a route that names a pair builds one, and the route is then set to what
     * was built: the pair, or none. VFFT_NO_IL2P turns the pair off. */
    if ((ilr == VFFT_K1_IL_2P || ilr == VFFT_K1_IL_3P ||
         ilr == VFFT_K1_IL_2P_PURE))
    {
        if (iR1 && !vfft_dev_switch("VFFT_NO_IL2P"))
        {
            il2p = vfft_il2p_create(N, iR1, iR2);
            if (_k1_il2p_apply_kv(il2p, ki, &W->vw2, N, 0)) //! the row's kernel forms
                forms_bad = 1;
        }
        ilr = il2p ? VFFT_K1_IL_2P_PURE : VFFT_K1_IL_NONE;
    }
    //! The three-stage chain: tried when no pair was built.
    vfft_il3p_plan_t *il3p = NULL;
    if ((ilr == VFFT_K1_IL_NONE || ilr == VFFT_K1_IL_CHAIN3) && !il2p &&
        !vfft_dev_switch("VFFT_NO_IL2P") &&
        cfg->layout == VFI_LAYOUT_IL)
    {
        int cR2, cA, cB;
        /* The row's chain first. The default chain serves only a configuration that was never
         * measured. */
        if (ki && ki->k1_il_route == VFFT_K1_IL_CHAIN3 && ki->il_c3[0])
        {
            il3p = vfft_il3p_create(N, ki->il_c3[0], ki->il_c3[1],
                                    ki->il_c3[2]);
            c3_from_row = (il3p != NULL);
            if (_k1_il3p_apply_kv(il3p, ki, &W->vw2, N, 0)) //! the row's kernel forms
                forms_bad = 1;
            if (il3p && getenv("VFFT_NAT_LOG"))
                fprintf(stderr, "[k1c3] N=%d: replay chain %d.%d.%d "
                                "src=wisdom (oop)\n", N, ki->il_c3[0],
                        ki->il_c3[1], ki->il_c3[2]);
        }
        if (!il3p && vfft_il3p_default_chain(N, &cR2, &cA, &cB))
            il3p = vfft_il3p_create(N, cR2, cA, cB);
        ilr = il3p ? VFFT_K1_IL_CHAIN3 : VFFT_K1_IL_NONE;
    }
    /* The flat chain. It is built only from a row: its chain, the kernel form of each stage,
     * its tile width, and the inner transform of a Rader stage. There is no default. */
    vfft_ilfd_plan_t *ilfd = NULL;
    if (ilr == VFFT_K1_IL_FLAT && !il2p && !il3p && !vfft_dev_switch("VFFT_NO_IL2P") &&
        cfg->layout == VFI_LAYOUT_IL && ki && ki->il_fl_n >= 2)
    {
        if (scr_req)
            ilfd = vfft_ilfd_create_scr_of(N, ki->il_fl, ki->il_fl_n, ki->il_flf, ki->il_tw);
        else
        {
            ilfd = vfft_ilfd_create_chain(N, ki->il_fl, ki->il_fl_n);
            if (ilfd && (!ilfd->bwd_ok ||
                         (ki->il_flf[0] && !vfft_ilfd_apply_forms(ilfd, ki->il_flf)) ||
                         (ki->il_tw > 0 && !vfft_ilfd_apply_tw(ilfd, ki->il_tw))))
            {
                vfft_ilfd_destroy(ilfd);
                ilfd = NULL;
            }
            //! The inner transform and the width of the Rader stage, from the row.
            if (ilfd && ki->il_rd_n > 0 && ilfd->has_rd)
            {
                int rs = 0;
                if (!vfft_ilrd_get_inner(ilfd, &rs, NULL, NULL, NULL) ||
                    !vfft_ilrd_set_inner(ilfd, rs, ki->il_rd, ki->il_rd_n, (size_t)(ki->il_rdw > 0 ? ki->il_rdw : 0)))
                {
                    vfft_ilfd_destroy(ilfd);
                    ilfd = NULL;
                }
            }
        }
        if (ilfd && getenv("VFFT_NAT_LOG"))
        {
            char chs[48];
            int q, off = 0;
            for (q = 0; q < ki->il_fl_n && off < (int)sizeof chs - 4; q++)
                off += snprintf(chs + off, sizeof chs - (size_t)off, "%s%d", q ? "." : "", ki->il_fl[q]);
            fprintf(stderr, "[k1fd] N=%d: replay flat chain %s (forms %s, tw %d, %s) "
                            "src=wisdom (oop)\n",
                    N, chs, ki->il_flf[0] ? ki->il_flf : "-", ki->il_tw,
                    scr_req ? "SCRAMBLED class" : "natural");
        }
    }
    if (ilr == VFFT_K1_IL_FLAT && !ilfd)
        ilr = VFFT_K1_IL_NONE; //! the route names only a plan that was built
    /* ZTURN-T. It is built only from a row: its chain and its tile width. The order is the
     * row's: natural order and scrambled order are two different plans. */
    vfft_ztt_plan_t *ztt = NULL;
    if (ilr == VFFT_K1_IL_ZTT && !il2p && !il3p && !ilfd && !vfft_dev_switch("VFFT_NO_IL2P") &&
        cfg->layout == VFI_LAYOUT_IL && ki && ki->il_zt_n >= 2)
    {
        ztt = vfft_ztt_create_chain_ord(N, ki->il_zt, ki->il_zt_n, scr_req);
        //! A tile width that the engine refuses at this length: no plan.
        if (ztt && ki->il_tw > 0 && !vfft_ztt_set_tile(ztt, (size_t)ki->il_tw))
        {
            vfft_ztt_destroy(ztt);
            ztt = NULL;
        }
        if (ztt && getenv("VFFT_NAT_LOG"))
        {
            char chs[48];
            vfft_ztt_chain_str(ztt, chs, sizeof chs);
            fprintf(stderr, "[k1ztt] N=%d: replay ZTURN-T chain %s tile=%zu src=wisdom (oop)\n", N, chs, ztt->tile);
        }
    }
    if (ilr == VFFT_K1_IL_ZTT && !ztt)
        ilr = VFFT_K1_IL_NONE; //! the route names only a plan that was built
    //! ZCP. It is built only from a row: its form, its chain and its blocks.
    vfft_zcp_plan_t *zcp = NULL;
    if (ilr == VFFT_K1_IL_ZCP && !il2p && !il3p && !ilfd && !ztt && !vfft_dev_switch("VFFT_NO_IL2P") &&
        cfg->layout == VFI_LAYOUT_IL && ki && !scr_req)
        zcp = _k1zcp_replay(ki, N, _vfft_plan_threads(cfg), 0);
    if (ilr == VFFT_K1_IL_ZCP && !zcp)
        ilr = VFFT_K1_IL_NONE; //! the route names only a plan that was built
    /* The four-step: the row's split, with its 2D child plan rebuilt from the same row
     * (_k1fs_replay). */
    vfft_k1fs_plan_t *fs = NULL;
    if (ilr == VFFT_K1_IL_FS && !il2p && !il3p && !ilfd && !ztt && !zcp && !vfft_dev_switch("VFFT_NO_IL2P") &&
        cfg->layout == VFI_LAYOUT_IL && ki && ki->il_R1 > 0 && ki->il_R2 > 0 &&
        (long)ki->il_R1 * (long)ki->il_R2 == (long)N)
        fs = _k1fs_replay(W, cfg, N, scr_req, 0, ki);
    if (ilr == VFFT_K1_IL_FS && !fs)
        ilr = VFFT_K1_IL_NONE; //! the route names only a plan that was built
    //! The prime engine: Rader's or Bluestein's method (il/rank1/il_prime.h).
    vfft_ilprime_plan_t *ilpr = NULL;
    /* A power of two never takes the prime engine. Elsewhere the engine is one candidate of
     * the race: a row that names it rebuilds it, with the plan that the race just built when
     * there is one. A length above the limit of the race gets it unmeasured. */
    if ((ilr == VFFT_K1_IL_NONE || ilr == VFFT_K1_IL_PRIME) &&
        !il2p && !il3p && !ilfd && !ztt && !zcp && !fs &&
        (N & (N - 1)) != 0 &&
        !vfft_dev_switch("VFFT_NO_IL2P") &&
        cfg->layout == VFI_LAYOUT_IL)
    {
        if (ilr == VFFT_K1_IL_PRIME && _k1pr_ctx.plan && _k1pr_ctx.N == N)
        {
            ilpr = _k1pr_ctx.plan;
            _k1pr_ctx.plan = NULL;
            _k1pr_ctx.N = 0;
        }
        else if (vfft_policy_prime_cell_unservable(N))
        {
            /* Only Bluestein's method could serve this length, and its inner transform would
             * pass the limit: refused here, before a long search for a plan starts. */
            _vfft_warn("vfft_create: C2C N=%d: a prime factor above 47 and a Bluestein inner (2N-1 = %ld) past "
                       "the inner pool's ceiling (%d); no engine serves it", N, 2L * N - 1, VFFT_POLICY_INNER_MAX_N);
            ilpr = NULL;
        }
        else
            ilpr = _ilprime_create_banked(W, cfg, N, NULL, _vfft_plan_threads(cfg));
        _k1pr_release();
        ilr = ilpr ? VFFT_K1_IL_PRIME : VFFT_K1_IL_NONE; //! the route names only a plan that was built
        if (ilpr && getenv("VFFT_NAT_LOG"))
            fprintf(stderr, "[k1pr] N=%d: out of place prime cell (%s, M=%d) src=%s\n", N,
                    ilpr->method ? "RADER" : "BLUESTEIN", ilpr->M,
                    (ki && ki->k1_il_route == VFFT_K1_IL_PRIME) ? "wisdom" : "door");
    }
    /* The one-kernel transform: check the kernel form that the plan will use, in both
     * directions. A row that names a form which does not exist at this length must not leave
     * the plan with kernel pointers that are NULL. */
    if (ilr == VFFT_K1_IL_MONO)
    {
        const int mf = (ki && ki->k1_il_route == VFFT_K1_IL_MONO)
                           ? ki->il_kv : 0;
        if (!vfft_k1_mono_il_form_fn(N, mf, 0) ||
            !vfft_k1_mono_il_form_fn(N, mf, 1))
            ilr = VFFT_K1_IL_NONE;
    }
    /* Did the stored row build as written? When the engine that was built is not the one that
     * the row names, the row is stale. */
    if (il_banked && !vfft_dev_switch("VFFT_NO_IL2P"))
    {
        int want = ki->k1_il_route;
        if (want == VFFT_K1_IL_2P || want == VFFT_K1_IL_3P)
            want = VFFT_K1_IL_2P_PURE; //! older names of the pair
        if (want > 0 && (ilr != want || forms_bad ||
                         (want == VFFT_K1_IL_CHAIN3 && !c3_from_row)))
            *stale = 1;
    }
    /* A plan exists when any engine was built. For the one-kernel transform the test is the
     * route: it has no plan object, and its kernels are looked up below. */
    if (vfft_policy_k1_engine_present(
            /* mono   */ ilr == VFFT_K1_IL_MONO && cfg->layout == VFI_LAYOUT_IL,
            /* pair   */ il2p && cfg->layout == VFI_LAYOUT_IL,
            /* chain3 */ il3p != NULL, /* flat */ ilfd != NULL,
            /* ztt    */ ztt != NULL,  /* zcp  */ zcp != NULL,
            /* fs     */ fs != NULL,   /* prime */ ilpr != NULL))
    {
        struct vfft_plan_s *hk =
            (struct vfft_plan_s *)calloc(1, sizeof *hk);
        if (hk)
        {
            hk->transform = VFFT_C2C;
            hk->placement = VFFT_OUTOFPLACE;
            hk->layout = (int)cfg->layout;
            hk->N = N;
            hk->K = 1;
            hk->nthreads = _vfft_plan_threads(cfg);
            hk->k1_on = 1;
            hk->k1_il_route = ilr;
            //! Each pointer is set only for the engine that was built.
            hk->k1il2p = il2p;
            hk->k1il3p = il3p;
            hk->k1ilpr = ilpr;
            hk->k1ilfd = ilfd;
            hk->k1ztt = ztt;
            hk->k1zcp = zcp;
            hk->k1fs = fs;
            //! The one-kernel transform: the kernel form that the row names, else form 0.
            {
                const int mf = (ki && ki->k1_il_route == VFFT_K1_IL_MONO)
                                   ? ki->il_kv : 0;
                hk->k1_mono_ilf = vfft_k1_mono_il_form_fn(N, mf, 0);
                hk->k1_mono_ilb = vfft_k1_mono_il_form_fn(N, mf, 1);
            }
            return hk;
        }
    }
    vfft_il2p_destroy(il2p);
    vfft_il3p_destroy(il3p);
    vfft_ilprime_destroy(ilpr);
    vfft_ilfd_destroy(ilfd);
    vfft_ztt_destroy(ztt);
    vfft_zcp_plan_destroy(zcp);
    vfft_k1fs_destroy(fs); //! every engine that was built is released
    return NULL;
}

/*!
 * @brief Create of one 1D complex transform, out of place, interleaved.
 *
 * It runs _c2c_oop_create_k1_il once. When that finds the stored row stale, it runs it a
 * second time with the request to measure again, so that the winner of the new measurement
 * replaces the row, and returns that plan. A stale row was written by another build; serving
 * a default in its place, in silence, would give a slower plan than the store promises.
 *
 * @param cfg  the request
 * @param W    the wisdom store
 * @param N    the length
 * @param K    the batch count; only 1 is served here
 * @return the plan, or NULL with the reason recorded
 */
static vfft_plan _vfft_create_c2c_oop_il(const vfft_cfg_t *cfg,
                                        struct vfft_wisdom_s *W,
                                        int N,
                                        size_t K)
{
    if (K == 1)
    {
        int stale = 0;
        struct vfft_plan_s *hk = _c2c_oop_create_k1_il(cfg, W, N, &stale);
        if (stale < 0)
            return NULL; //! out of memory: refused with that reason
        /* The stored row is stale: measure the configuration once more; the winner replaces the
         * row. */
        if (stale && !cfg->recalibrate)
        {
            vfft_cfg_t rc = *cfg;
            struct vfft_plan_s *h2;
            int stale2 = 0;
            rc.recalibrate = 1;
            fprintf(stderr, "[wisdom2] c2c N=%d out of place: the banked row does not build in this "
                            "library -- the cell is raced from scratch\n", N);
            h2 = _c2c_oop_create_k1_il(&rc, W, N, &stale2);
            //! Out of memory in the second measurement: refused, and the first plan is not served.
            if (stale2 < 0)
            {
                if (hk)
                    vfft_destroy((vfft_plan)hk);
                return NULL;
            }
            if (h2)
            {
                if (hk)
                    vfft_destroy((vfft_plan)hk);
                if (stale2)
                    fprintf(stderr, "[wisdom2] c2c N=%d out of place: the row still does not build "
                                    "after the race\n", N);
                return _c2c_oop_finish_il(h2, 0, W, &rc, N);
            }
        }
        if (hk)
            return _c2c_oop_finish_il(hk, 0, W, cfg, N);
    }
    /* No engine serves this length. The split layout is never used in place of the interleaved
     * one. A batch never arrives here: it has creates of its own. */
    _vfft_warn("vfft_create: out-of-place C2C N=%d howmany=%zu with "
               "layout=INTERLEAVED has no interleaved engine (%s); nothing to "
               "fall back to by design",
               N, K,
               K > 1 ? "a batch reaches the lane-major door or the transform-contiguous wrapper, never here"
                      : "no mono/pair/chain3/prime kernel serves this N");
    return NULL;
}

#endif // VFFT_IL_C2C_OOP_CREATE_IL_H
