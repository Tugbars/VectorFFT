/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/*!
 * @file heats.h
 * @brief A tournament in heats: many candidates ranked by races that they run together, and
 *        never by times that were taken one after another.
 *
 * Why candidates are ranked in one race. A candidate that is timed alone carries the state
 * of the machine at its own moment: a burst of other work, a step of the clock frequency or
 * a wake-up in the background lands on it and on none of its rivals. A pause before it evens
 * out the heat that it starts from, not what happens while it runs. In one race whose
 * candidates alternate round by round, whatever happens lands on all of them, and the number
 * that stands for a candidate, the fastest of its rounds, drops a round that a burst hit.
 *
 * Why in heats. One race cannot hold hundreds of candidates: their plans would not fit in
 * memory together, and a round would last too long. So the candidates are cut into balanced
 * groups of at most `cap`. The caller's function races each group. The best `carry` of each
 * heat go on to the next round of heats, until one heat is left, and the order of that heat
 * is the result.
 *
 * The search for a flat chain (il/planning/chain_search.h) and the planner
 * (il/planning/dp_planner_il.h) use it.
 */
#ifndef VFFT_IL_HEATS_H
#define VFFT_IL_HEATS_H

#include <stdlib.h>
#include <string.h>
#include "common/support/zalloc.h" // vfft_plain_malloc

#define VFFT_HEATS_MAX 32 //!< the most candidates in one heat

/*! The caller's heat: it races the n candidates idx[0..n) in one race and writes the time of
 *  each to ns; 1e18 for a candidate that was refused or wrong. n is at most VFFT_HEATS_MAX. */
typedef void (*vfft_heat_fn)(void *hctx, const int *idx, int n, double *ns);

/*!
 * @brief Runs the tournament over the candidates idx[0..n).
 *
 * @param heat   the caller's heat
 * @param hctx   passed to it
 * @param idx    the candidates
 * @param n      how many
 * @param cap    the most candidates in one heat; kept between 2 and VFFT_HEATS_MAX
 * @param keep   how many of the last heat to return
 * @param carry  how many of each earlier heat go on; kept between 1 and half of cap
 * @param top    receives the best of the last heat, the fastest first
 * @param topns  receives their times in that heat; may be NULL
 * @param heats  counts the heats that run; the caller sets it to 0
 * @return how many candidates were written to top; 0 when out of memory, or when none is left
 */
static int vfft_heats_run(vfft_heat_fn heat, void *hctx, const int *idx, int n, int cap, int keep, int carry,
                          int *top, double *topns, int *heats)
{
    int *surv = (int *)vfft_plain_malloc((size_t)(n > 0 ? n : 1) * sizeof(int));
    int *next = (int *)vfft_plain_malloc((size_t)(n > 0 ? n : 1) * sizeof(int));
    double hns[VFFT_HEATS_MAX];
    int ns = n, got = 0, h, k;
    if (cap > VFFT_HEATS_MAX)
        cap = VFFT_HEATS_MAX;
    if (cap < 2)
        cap = 2;
    //! At most half of a heat goes on. Else a round could keep every candidate, and no heat would be the last.
    if (carry > cap / 2)
        carry = cap / 2;
    if (carry < 1)
        carry = 1;
    if (!surv || !next)
    {
        free(surv);
        free(next);
        return 0;
    }
    memcpy(surv, idx, (size_t)n * sizeof(int));
    while (ns > 0)
    {
        //! One round: nh heats of nearly equal size.
        const int nh = (ns + cap - 1) / cap;
        int nn = 0;
        for (h = 0; h < nh; h++)
        {
            const int lo = (int)((long)ns * h / nh), hi = (int)((long)ns * (h + 1) / nh);
            heat(hctx, surv + lo, hi - lo, hns);
            (*heats)++;
            //! The last heat: its order is the result.
            if (nh == 1)
            {
                for (got = 0; got < keep; got++)
                {
                    int b = -1;
                    for (k = 0; k < hi - lo; k++)
                        if (hns[k] < 1e17 && (b < 0 || hns[k] < hns[b]))
                            b = k;
                    if (b < 0)
                        break;
                    top[got] = surv[lo + b];
                    if (topns)
                        topns[got] = hns[b];
                    hns[b] = 1e18;
                }
                free(surv);
                free(next);
                return got;
            }
            //! The best of this heat go on to the next round.
            for (int c = 0; c < carry; c++)
            {
                int b = -1;
                for (k = 0; k < hi - lo; k++)
                    if (hns[k] < 1e17 && (b < 0 || hns[k] < hns[b]))
                        b = k;
                if (b < 0)
                    break;
                next[nn++] = surv[lo + b];
                hns[b] = 1e18;
            }
        }
        memcpy(surv, next, (size_t)nn * sizeof(int));
        ns = nn;
    }
    free(surv);
    free(next);
    return 0;
}

#endif // VFFT_IL_HEATS_H
