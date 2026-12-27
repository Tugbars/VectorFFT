/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/*!
 * @file policy_order.h
 * @brief Which order's wisdom rows a request reads and records on, and the cell: a request
 *        reduced to what the rules depend on. For both layouts.
 *
 * Why the order has a rule of its own. The order of the output is a promise to the caller: a
 * request for scrambled order gets scrambled order, and a request for natural order gets
 * natural order. A request that names no order gets the order of its layout. The rule is
 * written once, here, so that the create that measures, the create that replays and the
 * store all read the same row.
 *
 * It needs the constants of the wisdom store (VW2_ORD_*, VW2_LAY_*) in scope.
 */
#ifndef VFFT_POLICY_ORDER_H
#define VFFT_POLICY_ORDER_H
#include "common/plan/vfft_cfg.h" // the request that the rules read

/*!
 * @brief Tells which order's wisdom row a request reads and records on.
 *
 * An order that the request names is kept: scrambled gives the scrambled row, natural the
 * natural row. A request that names no order gets:
 * @verbatim
 *   interleaved   natural order, at every rank and in both placements
 *   split         scrambled order at rank 2 and above, which is the order its engines write;
 *                 natural order at rank 1
 * @endverbatim
 * An interleaved request without an order must never be served a plan of scrambled order:
 * its caller would get a permuted spectrum without having asked for one. At rank 1 the split
 * engines read the request's order themselves, and use this answer only to name the row.
 *
 * @param cfg      the request
 * @param N        not read
 * @param rank     the rank of the transform
 * @param inplace  not read: one rule serves both placements
 * @return VW2_ORD_NAT or VW2_ORD_SCR
 */
static inline int vfft_policy_ord(const vfft_cfg_t *cfg, int N,
                                  int rank, int inplace)
{
    (void)inplace; (void)N;                                            //! not read: one rule for both placements
    if (cfg->order == VFI_ORDER_SCRAMBLED) return VW2_ORD_SCR;
    if (cfg->order == VFI_ORDER_NATURAL || rank < 2) return VW2_ORD_NAT;
    return (cfg->layout == VFI_LAYOUT_IL) ? VW2_ORD_NAT : VW2_ORD_SCR; //! no order named: the order of the layout
}

//! The order's row of a request of rank 2 and above.
static inline int vfft_policy_ord_rankn(const vfft_cfg_t *cfg)
{
    return vfft_policy_ord(cfg, 0, 2, 0);
}
/*! The order's row of a 1D request. The placement is passed for the caller's reading: an
 *  in-place request has a row of its own, in which every candidate was measured in place,
 *  and neither placement reads the other's row. */
static inline int vfft_policy_ord_k1(const vfft_cfg_t *cfg, int N, int inplace)
{
    return vfft_policy_ord(cfg, N, 1, inplace);
}

/*! The cell: a request reduced to what the rules depend on. It is filled once, at the head of
 *  a create, and passed down, so that the request is classified once and not at every place
 *  that asks a rule. */
typedef struct
{
    //! The length, the batch count, the rank and the thread count.
    int N, K, rank, T;
    int layout; //!< VW2_LAY_IL or VW2_LAY_SPLIT
    int ord;    //!< VW2_ORD_NAT or VW2_ORD_SCR: the answer of vfft_policy_ord
    int inplace;
    int recalibrate;
    int for_real; //!< 1: the complex child of R2C and C2R, which runs in executors of its own (il/real/zr2c.h)
} vfft_cell_t;

//! Fills a cell from a request.
static inline vfft_cell_t vfft_policy_cell(const vfft_cfg_t *cfg, int N, int K,
                                           int rank, int inplace, int nthreads)
{
    vfft_cell_t c;
    c.N = N;
    c.K = K;
    c.rank = rank;
    c.T = nthreads > 0 ? nthreads : 1;
    c.layout = (cfg->layout == VFI_LAYOUT_IL) ? VW2_LAY_IL : VW2_LAY_SPLIT;
    c.ord = vfft_policy_ord(cfg, N, rank, inplace);
    c.inplace = inplace;
    c.recalibrate = cfg->recalibrate;
    c.for_real = 0;
    return c;
}

#endif // VFFT_POLICY_ORDER_H
