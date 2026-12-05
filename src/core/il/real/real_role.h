/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/*!
 * @file real_role.h
 * @brief The role of a 1D real transform that runs inside another plan: its races time the
 *        whole pass of that plan.
 *
 * Some plans run a 1D real transform between passes of their own: il/real/dst.h (a pass that
 * reorders and a pass that rotates, around an R2C or a C2R of N), and il/real/dct1_dst1.h (a
 * pass that extends the input and a pass that takes the outputs, around an R2C of twice the
 * length). Such a plan chooses that transform by what the whole plan costs, and not by what
 * the transform costs alone.
 *
 * Why. Inside the plan, the input of the transform was written a moment ago by one pass, and
 * its output is read at once by the other. Out-of-order execution overlaps the three, so the
 * transform that is fastest alone need not make the fastest plan.
 *
 * So the plan sets the role around the create of its transform. Every timed run of a
 * candidate in the races of that create is then one run of the whole pass of the plan, with
 * the candidate inside:
 * @verbatim
 *   even lengths  the sweeps (the chains and tiles of the real ZTURN-T, the splits of the
 *                 real four-step), the two placements of the child of zr2c, and the race
 *                 of the engines among their winners (il/real/zr2c_build.h, zrp_build.h)
 *   odd lengths   the sweeps (the real flat chain, the real Bluestein) and the race of the
 *                 engines (il/real/odd_build.h)
 * @endverbatim
 * The checks against the reference, before a candidate is timed, run the transform alone. So
 * do the races below these: that of the complex child of zr2c (raced with the folds of zr2c
 * around it), and those of the threaded forms.
 *
 * The role names the transform and the N that it was set for, so a create that is nested
 * inside that of the transform (a child of another length, or another transform) races in
 * its own way. The role is one static of the process: creates take turns, under the create
 * lock of vfft.c. With no role set, every race times the transform alone.
 */
#ifndef VFFT_IL_REAL_ROLE_H
#define VFFT_IL_REAL_ROLE_H

#include "vfft_internal.h" // struct vfft_plan_s

//! The role: how one candidate is timed, and for which transform.
typedef struct
{
    //! One run of the whole pass of the plan, with the candidate h inside.
    void (*run)(void *ctx, struct vfft_plan_s *h);
    void *ctx;
    int transform; //!< VFFT_R2C or VFFT_C2R: what the role was set for
    int N;
} _real_il_role_t;
static _real_il_role_t _real_il_role;

//! Returns 1 when a role is set and h is a candidate for its transform.
static inline int _real_il_in_role(const struct vfft_plan_s *h)
{
    return _real_il_role.run && (int)h->transform == _real_il_role.transform && h->N == _real_il_role.N &&
           h->N2 == 0 && h->K <= 1;
}
/*! One timed run of the candidate h. Returns 1 when h races in a role: the whole pass of the
 *  plan ran. Returns 0 otherwise: nothing ran, and the caller runs the transform alone. */
static inline int _real_il_role_run(struct vfft_plan_s *h)
{
    if (!_real_il_in_role(h))
        return 0;
    _real_il_role.run(_real_il_role.ctx, h);
    return 1;
}

#endif // VFFT_IL_REAL_ROLE_H
