/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/*!
 * @file il_slot_probe.h
 * @brief For a test: lists every place of a kernel form that the pair engine can reach, and
 *        checks one.
 *
 * Why the list is of what can be reached, and not of what the stored plans use. A kernel is
 * looked up by its radix, its form and its place in the pair: the kernel with twiddles
 * (mid) or the one without (leaf). The pairs that a store happens to hold put only a few
 * radices in each place, so a test over stored plans would never run the other entries, and
 * a wrong kernel there would pass. Listing every legal R1 x R2 at each length puts every
 * radix in both places, which is also what the planner does for a length without a row.
 *
 * The walk over the list, with its counts and its report, is in common/support/slot_check.h
 * and knows nothing of transforms. This file holds what is knowledge of the transform, and
 * stands beside the planner whose functions it calls: vfft_il_slot_list makes the list, and
 * vfft_il_slot_probe builds one candidate with the form in its place and checks it as the
 * planner checks its own, the forward transform against the reference and the backward
 * transform by forward-then-backward.
 *
 * It needs il/planning/dp_planner_il.h included before it. It is not part of a create:
 * src/tools/gates/form_slot_gate.c uses it.
 */
#ifndef VFFT_IL_SLOT_PROBE_H
#define VFFT_IL_SLOT_PROBE_H

#include "common/support/slot_check.h"

/*! The backward form codes that are checked for each kernel: 0 to 5, the same as the backward
 *  pass of the planner tries (_il_dp_race_bwd). */
#define VFFT_IL_SLOT_MAXV 6

/*!
 * @brief Lists every place of a kernel form that can be reached at the given lengths.
 *
 * @param NS     the lengths
 * @param ncell  how many
 * @param out    receives the places
 * @param cap    the room in out
 * @return how many were written; -1 when out is too small: a list cut in silence would be a
 *         test that quietly covers less
 */
static int vfft_il_slot_list(const int *NS, int ncell,
                             vfft_slot_t *out, int cap)
{
    /* The radices of the planner's own list of pairs, from the same generated table, so that
     * "can be reached" means exactly what the planner can offer. */
    static const int RAD[] = {
#define C(R) R,
        VFFT_IL_N1T_PAIR_RADICES(C)
#undef C
    };
    const int nrad = (int)(sizeof RAD / sizeof RAD[0]);
    int n = 0;
    for (int ci = 0; ci < ncell; ci++)
    {
        const int N = NS[ci];
        for (int i = 0; i < nrad; i++)
        {
            const int R2 = RAD[i];
            int R1, msv[8], lsv[8], dm, dl, nm, nl;
            if (N % R2) continue;
            R1 = N / R2;
            //! The same limits and the same test for kernels as the planner's list of pairs.
            if (R1 < 3 || R1 > 64) continue;
            if (!vfft_il2p_leaf_fn(R2, 0) || !vfft_il2p_mid_fn(R1, 0)) continue;

            //! Forward: every combination of the forms of the two kernels, as in the planner.
            nm = vfft_il2p_mid_arm_pool(R1, msv, &dm);
            nl = vfft_il2p_leaf_arm_pool(R2, lsv, &dl);
            for (int mi = 0; mi < nm; mi++)
                for (int li = 0; li < nl; li++)
                {
                    if (n >= cap) return -1;
                    out[n].N = N; out[n].R1 = R1; out[n].R2 = R2;
                    out[n].form = VFFT_IL_KV_PACK(msv[mi], lsv[li]);
                    out[n].bwd = 0;
                    n++;
                }

            //! Backward: every form code that a lookup could answer, for each of the two kernels.
            for (int m = 0; m < VFFT_IL_SLOT_MAXV; m++)
                for (int l = 0; l < VFFT_IL_SLOT_MAXV; l++)
                {
                    if (n >= cap) return -1;
                    out[n].N = N; out[n].R1 = R1; out[n].R2 = R2;
                    out[n].form = VFFT_IL_KV_PACK(m, l);
                    out[n].bwd = 1;
                    n++;
                }
        }
    }
    return n;
}

//! The text of the last reason.
static char _il_slot_why_buf[128];

/*!
 * @brief Builds the candidate of one place and checks it.
 *
 * The planner's own checks decide: this function adds no test of its own.
 *
 * @param vctx  the planner's work area, a vfft_il_dp_context_t
 * @param s     the place: a length, a pair and a form, forward or backward
 * @param why   receives the reason when the answer is not VFFT_SLOT_OK; may be NULL
 * @return VFFT_SLOT_OK; VFFT_SLOT_ABSENT when no such kernel exists; VFFT_SLOT_WRONG when a
 *         kernel exists and fails
 */
static int vfft_il_slot_probe(void *vctx, const vfft_slot_t *s, const char **why)
{
    vfft_il_dp_context_t *ctx = (vfft_il_dp_context_t *)vctx;
    vfft_il_cand_t c;
    if (why) *why = NULL;
    memset(&c, 0, sizeof c);
    c.route = VFFT_K1_IL_2P_PURE;
    c.R1 = s->R1;
    c.R2 = s->R2;

    /* Backward: _il_dp_bench_dir runs the backward transform, checks it by
     * forward-then-backward, and names the reason of a refusal. */
    if (s->bwd)
    {
        const char *w = NULL;
        double ns;
        c.il_bkv = s->form;
        ns = _il_dp_bench_dir(ctx, s->N, &c, /*bwd=*/1, &w);
        if (ns < 1e17) return VFFT_SLOT_OK;
        if (why) *why = w;
        return (w && !strcmp(w, VFFT_IL_DP_WHY_ABSENT)) ? VFFT_SLOT_ABSENT
                                                        : VFFT_SLOT_WRONG;
    }

    c.il_kv = s->form;
    /* Without a reference that can be trusted, this length cannot be judged. Saying so is
     * better than passing it; the planner refuses the length for the same reason. */
    if (_il_dp_ref_build(ctx, s->N) != 0)
    {
        if (why) *why = "no trusted reference at this N";
        return VFFT_SLOT_WRONG;
    }
    {
        const int rc = _il_dp_run_once(ctx, s->N, &c);
        double gerr;
        if (rc == -1) { if (why) *why = VFFT_IL_DP_WHY_ABSENT; return VFFT_SLOT_ABSENT; }
        if (rc != 0)
        {
            if (why) *why = "BUILT but the executor refused it";
            return VFFT_SLOT_WRONG;
        }
        gerr = _il_dp_gate_err(ctx, s->N, &c);
        if (!(gerr >= 0.0) || gerr > VFFT_IL_DP_GATE_TOL)
        {
            snprintf(_il_slot_why_buf, sizeof _il_slot_why_buf,
                     "BUILT but WRONG: forward relerr %.3e > %.1e",
                     gerr, (double)VFFT_IL_DP_GATE_TOL);
            if (why) *why = _il_slot_why_buf;
            return VFFT_SLOT_WRONG;
        }
    }
    return VFFT_SLOT_OK;
}

#endif // VFFT_IL_SLOT_PROBE_H
