/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/*!
 * @file slot_check.h
 * @brief The walk that checks every kernel in every slot where a plan can put it.
 *
 * What is checked. A slot is a place for a kernel in a plan: a radix in a role (first or
 * second pass), with a form and a direction. A lookup of kernels is a table keyed by these,
 * and every kernel that it returns for a slot must be correct in that slot. An entry can be
 * reached as soon as any plan puts that radix in that role, whether or not a stored plan
 * does so today; so the check walks all the entries, not the plans in use.
 *
 * This file owns the walk, as common/support/race.h owns the protocol of a race. The caller
 * owns the list of slots, and the probe that builds one and checks it
 * (il/planning/il_slot_probe.h does that for the pair). A test program only reads its
 * arguments and calls in.
 * @verbatim
 *   for each slot   name it on stderr, unbuffered, before the probe
 *                   probe it: OK, ABSENT or WRONG, with a reason
 *                   count, and report every WRONG with its reason
 *   return          the number of WRONG slots; 0 means that the check holds
 * @endverbatim
 * Why the name is printed first. A kernel of the wrong kind is unsafe for memory: a kernel
 * with plain stores writes zout[o*OLs + k], and a slot for a kernel with transposed stores
 * passes OLs = R, so the kernel writes past the buffer of the plan, and the process may die
 * before any check runs. The last name on stderr then tells which slot killed it.
 */
#ifndef VFFT_SLOT_CHECK_H
#define VFFT_SLOT_CHECK_H

#include <stdio.h>

//! The result of a probe.
enum {
    VFFT_SLOT_OK     =  0, //!< built, ran, and passed an independent check
    VFFT_SLOT_ABSENT =  1, //!< no kernel for this radix, form and role
    VFFT_SLOT_WRONG  = -1  //!< a kernel exists and is wrong here: a defect
};

/*! One slot to check: a pair of radices, the form code to put on it, and the direction. The
 *  pair (R1, R2) is what puts a radix in a role, so a caller that lists the pairs checks
 *  every role of every radix. */
typedef struct
{
    int N;
    int R1, R2;
    int form; //!< the form code (kv forward, bkv backward)
    int bwd;  //!< 0 the forward slots, 1 the backward slots
} vfft_slot_t;

/*! The probe: builds the plan with the form of the slot, runs it, and checks the result
 *  against an independent reference. It sets *why to a short reason for ABSENT and WRONG;
 *  why may be NULL. */
typedef struct
{
    int (*probe)(void *ctx, const vfft_slot_t *s, const char **why);
    void *ctx;
} vfft_slot_probe_t;

//! The counts of a walk.
typedef struct { int live, absent, wrong; } vfft_slot_tally_t;

//! Writes the name of a slot.
static void _vfft_slot_name(const vfft_slot_t *s, char *buf, size_t n)
{
    snprintf(buf, n, "N=%d %dx%d %s form=0x%02x",
             s->N, s->R1, s->R2, s->bwd ? "bwd" : "fwd", s->form);
}

//! Walks every slot. Returns the number of WRONG ones; t and rep may be NULL.
static int vfft_slot_check(const vfft_slot_probe_t *p,
                           const vfft_slot_t *slots, int nslot,
                           vfft_slot_tally_t *t, FILE *rep, int verbose)
{
    vfft_slot_tally_t tally;
    char name[64];
    int wrong = 0;
    tally.live = tally.absent = tally.wrong = 0;
    if (!p || !p->probe || !slots) return 0;
    for (int i = 0; i < nslot; i++)
    {
        const char *why = NULL;
        int v;
        _vfft_slot_name(&slots[i], name, sizeof name);
        //! Unbuffered, and before the probe: the file header says why.
        fprintf(stderr, "\r[slot] %-34s", name);
        v = p->probe(p->ctx, &slots[i], &why);
        if (v == VFFT_SLOT_OK)
        {
            tally.live++;
            if (verbose && rep) fprintf(rep, "    ok      %s\n", name);
        }
        else if (v == VFFT_SLOT_ABSENT)
        {
            tally.absent++;
            if (verbose && rep)
                fprintf(rep, "    absent  %s   %s\n", name, why ? why : "");
        }
        else
        {
            tally.wrong++;
            wrong++;
            if (rep)
                fprintf(rep, "  *** WRONG *** %s: %s\n",
                        name, why ? why : "refused, no reason given");
        }
    }
    fprintf(stderr, "\r%50s\r", "");
    if (t) *t = tally;
    return wrong;
}

#endif // VFFT_SLOT_CHECK_H
