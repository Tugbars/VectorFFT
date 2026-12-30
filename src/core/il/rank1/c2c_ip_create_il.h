/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/*!
 * @file c2c_ip_create_il.h
 * @brief Create of one 1D complex transform, in place, interleaved.
 *
 * Why in place has rows of its own. The same engines serve a length in place and out of
 * place, but not equally fast: in place the output overwrites the input, and an engine works
 * through its scratch. So the choice for an in-place plan is measured in place and stored in
 * a row of its own (place=ip). The row of the out-of-place plan is never read here. As out of
 * place, the create only replays the row, and measures when there is none
 * (_k1_il_candidate, il/rank1/k1_commit.h).
 *
 * Where it sits: il/il_create.h includes this file.
 */
#ifndef VFFT_IL_C2C_IP_CREATE_IL_H
#define VFFT_IL_C2C_IP_CREATE_IL_H

//! The marker of a plan that an engine serves.
#define VFFT_IL_NAT_K1 7
#define VFFT_IL_NAT_UNSET 0 //!< no engine yet

//! 1 when the request's order is natural; the default order is natural (il/planning/policy_il.h).
static inline int _ip_order_is_nat(const vfft_cfg_t *cfg, int N)
{
    return vfft_policy_ord_k1(cfg, N, /*inplace=*/1) == VW2_ORD_NAT;
}


static vfft_plan _c2c_ip_finish_il(struct vfft_plan_s *h,
                                   struct vfft_wisdom_s *W,
                                   const vfft_cfg_t *cfg, int N);

/*!
 * @brief Create of one 1D complex transform, in place, interleaved.
 *
 * The engine comes from the configuration's own in-place row. With no row, the candidates
 * are measured in place, exactly as the plan will run them, and the winner is recorded. A
 * row that does not build as written is measured again, once. A length that no interleaved
 * engine serves is refused; nothing else stands in for it.
 *
 * @param cfg  the request
 * @param W    the wisdom store
 * @param N    the length
 * @param K    the batch count; only 1 is served here
 * @return the plan, or NULL with the reason recorded
 */
static vfft_plan _c2c_ip_create_il(const vfft_cfg_t *cfg,
                                   struct vfft_wisdom_s *W,
                                   int N, size_t K)
{
    const int nat = _ip_order_is_nat(cfg, N);
    struct vfft_plan_s *h;
    vfft_il2p_plan_t *il2 = NULL;
    vfft_il3p_plan_t *il3 = NULL;
    vfft_ilfd_plan_t *ifd = NULL;         //! the flat chain
    vfft_k1fs_plan_t *fs = NULL;          //! the four-step
    vfft_ztt_plan_t *ztt = NULL;          //! ZTURN-T
    vfft_zcp_plan_t *zcp = NULL;          //! ZCP
    vfft_fcp_plan_t *fcp = NULL;          //! FCP
    vfft_oop11_fn mono_f = 0, mono_b = 0; //! the kernels of the one-kernel transform
    vfft_ilprime_plan_t *ilp = NULL;
    int have_k1 = 0, mode = VFFT_IL_NAT_UNSET;
    vfft_cfg_t rcfg;                      //! the request to measure again, for a stale row
    //! A batch never arrives here: it has creates of its own.
    if (K > 1)
    {
        _vfft_warn("vfft_create: in-place C2C N=%d howmany=%zu with layout=INTERLEAVED: a batch "
                   "reaches the lane-major door or the transform-contiguous wrapper, never this door",
                   N, K);
        return NULL;
    }
    h = (struct vfft_plan_s *)vfft_plain_calloc(1, sizeof *h);
    if (!h)
    {
        _vfft_warn("vfft_create: in-place interleaved C2C N=%d: out of memory (the plan)", N);
        return NULL;
    }
    h->transform = VFFT_C2C;
    h->placement = VFFT_INPLACE;
    h->layout = (int)cfg->layout;
    h->N = N;
    h->K = 1;
    h->nthreads = _vfft_plan_threads(cfg);
    if (getenv("VFFT_NAT_LOG"))
        fprintf(stderr, "[ipil] N=%d order=%s: IL create (no split baseline)\n",
                N, nat ? "natural" : (cfg->order == VFI_ORDER_SCRAMBLED ? "scrambled" : "default"));


    //! The engine: read from the configuration's in-place row, or measured in place and recorded.
    if (!vfft_dev_switch("VFFT_NO_NAT_ILP"))
    {
        int stale = _k1_il_candidate(W, cfg, N, &il2, &il3, &ifd, &ztt, &zcp, &fcp, &fs, &ilp);
        //! Out of memory in the measurement: refused with that reason.
        if (stale < 0)
        {
            free(h);
            return NULL;
        }
        if (!il2 && !il3 && !ifd && !ztt && !zcp && !fcp && !fs && !ilp &&
            _k1_il_mono_candidate(W, cfg, N, &mono_f, &mono_b) < 0)
            stale = 1;
        /* The stored row is stale: measure once more, and the winner replaces the row. The
         * rest of this create runs under that request. */
        if (stale && !cfg->recalibrate)
        {
            if (il2) vfft_il2p_destroy(il2);
            if (il3) vfft_il3p_destroy(il3);
            if (ilp) vfft_ilprime_destroy(ilp);
            if (ifd) vfft_ilfd_destroy(ifd);
            if (ztt) vfft_ztt_destroy(ztt);
            vfft_zcp_plan_destroy(zcp);
            vfft_fcp_plan_destroy(fcp);
            if (fs) vfft_k1fs_destroy(fs);
            il2 = NULL; il3 = NULL; ilp = NULL; ifd = NULL; ztt = NULL; zcp = NULL; fcp = NULL; fs = NULL;
            mono_f = mono_b = 0;
            fprintf(stderr, "[wisdom2] c2c N=%d in place: the banked row does not build in this "
                            "library -- the cell is raced from scratch\n", N);
            rcfg = *cfg;
            rcfg.recalibrate = 1;
            cfg = &rcfg;
            stale = _k1_il_candidate(W, cfg, N, &il2, &il3, &ifd, &ztt, &zcp, &fcp, &fs, &ilp);
            //! Out of memory in the second measurement: refused with that reason.
            if (stale < 0)
            {
                free(h);
                return NULL;
            }
            if (!il2 && !il3 && !ifd && !ztt && !zcp && !fcp && !fs && !ilp &&
                _k1_il_mono_candidate(W, cfg, N, &mono_f, &mono_b) < 0)
                stale = 1;
            if (stale)
                fprintf(stderr, "[wisdom2] c2c N=%d in place: the row still does not build after "
                                "the race\n", N);
        }
        if (ztt) vfft_ztt_bind(ztt, 1); //! in place, ZTURN-T works in its own plane
        //! A length above the limit of the race: the prime engine, unmeasured.
        if (vfft_policy_prime_engine(N) && !il2 && !il3 && !ifd && !ztt && !zcp && !fcp && !fs && !mono_f && !ilp &&
            (N & (N - 1)) != 0)
            ilp = _ilprime_create_banked(W, cfg, N, NULL, _vfft_plan_threads(cfg));
        have_k1 = vfft_policy_k1_engine_present(
            /* mono   */ mono_f != 0,   /* in place, the kernels are already looked up */
            /* pair   */ il2 != NULL, /* chain3 */ il3 != NULL,
            /* flat   */ ifd != NULL, /* ztt    */ ztt != NULL, /* zcp */ zcp != NULL, /* fcp */ fcp != NULL,
            /* fs     */ fs != NULL,  /* prime  */ ilp != NULL);
    }

    if (have_k1)
        mode = VFFT_IL_NAT_K1;

    //! Give the plan its engine.
    if (mode == VFFT_IL_NAT_K1 && have_k1)
    {
        h->k1il2p = il2;
        h->k1il3p = il3;
        h->k1ilpr = ilp;
        h->k1ilfd = ifd;
        h->k1ztt = ztt;
        h->k1zcp = zcp;
        h->k1fcp = fcp;
        h->k1fs = fs;
        h->k1_mono_ilf = mono_f;
        h->k1_mono_ilb = mono_b;
        il2 = NULL; il3 = NULL; ilp = NULL; ifd = NULL; ztt = NULL; zcp = NULL; fcp = NULL; fs = NULL;
        if (getenv("VFFT_NAT_LOG"))
            fprintf(stderr, "[ipil] N=%d: %s ILP (%s)\n", N,
                    "attach",
                    h->k1il2p ? "il2p" : h->k1il3p ? "il3p" : h->k1ilfd ? "flat"
                              : h->k1ztt ? "ztt" : h->k1zcp ? "zcp" : h->k1fcp ? "fcp" : h->k1fs ? "fs"
                              : h->k1_mono_ilf ? "mono" : "ilprime");
    }
    if (il2) vfft_il2p_destroy(il2);
    if (il3) vfft_il3p_destroy(il3);
    if (ilp) vfft_ilprime_destroy(ilp);
    if (ifd) vfft_ilfd_destroy(ifd);
    if (ztt) vfft_ztt_destroy(ztt);
    vfft_zcp_plan_destroy(zcp);
    vfft_fcp_plan_destroy(fcp);
    if (fs) vfft_k1fs_destroy(fs);
    if (!vfft_policy_k1_engine_present(
            /* mono   */ h->k1_mono_ilf != 0,
            /* pair   */ h->k1il2p != NULL, /* chain3 */ h->k1il3p != NULL,
            /* flat   */ h->k1ilfd != NULL, /* ztt    */ h->k1ztt != NULL, /* zcp */ h->k1zcp != NULL,
            /* fcp    */ h->k1fcp != NULL,
            /* fs     */ h->k1fs != NULL,   /* prime  */ h->k1ilpr != NULL))
    {
        _vfft_warn("vfft_create: in-place C2C N=%d with layout=INTERLEAVED has no "
                   "interleaved engine yet (no mono/pair/chain3/prime kernel serves "
                   "this N%s) — the IL kernel set does not cover it; nothing to fall "
                   "back to by design",
                   N, "");
        free(h);
        return NULL;
    }
    return _c2c_ip_finish_il(h, W, cfg, N);
}

/*!
 * @brief The last step of every in-place plan: the threaded form of its engine.
 *
 * As out of place (c2c_oop_create_il.h): every plan passes through here, so that none for
 * several threads is returned without its stored or measured threaded form.
 *
 * @param h    the plan
 * @param W    the wisdom store
 * @param cfg  the request
 * @param N    the length
 * @return h
 */
static vfft_plan _c2c_ip_finish_il(struct vfft_plan_s *h,
                                   struct vfft_wisdom_s *W,
                                   const vfft_cfg_t *cfg, int N)
{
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

#endif // VFFT_IL_C2C_IP_CREATE_IL_H
