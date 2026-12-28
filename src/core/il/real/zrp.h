/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/*!
 * @file zrp.h
 * @brief The real pair: a real transform of an even N = R1 * R2 in two passes, without a fold
 *        pass.
 *
 * The untangling of a real transform is done inside the second pass (form A), or is never
 * needed (form B). C2R is the mirror. The first pass has the radix R2 (the code calls it
 * the leaf), and the second the radix R1 (the top).
 * @verbatim
 *   form A  the first pass is n1t. x[N], read as z[N/2] = x[2m] + i x[2m+1], is R1/2 packed
 *           columns of R2 complex legs. The ordinary n1t(R2) (count = R1/2, Ls = R1/2,
 *           OLs = R2) leaves the spectrum of the packed column c at z[c R2 + p]. t2h(R1)
 *           untangles, applies the twiddles, runs the butterfly of radix R1 and stores
 *           with the mirror, in place (Ls = OLs = R2, count = R2/2): the half spectrum
 *           X[0 .. N/2]. Backward: t2h bwd(R1) (Ls = R2, OLs = R1/2) writes the packed
 *           plane transposed, and then the ordinary n1 bwd(R2) runs in place on each
 *           column (count = Ls = OLs = R1/2): N times x, in natural order
 *   form B  the first pass is r2z. r2z(R2) reads R1 real columns, four in a vector
 *           (Ls = R1, count = R1), and stores the packed half spectrum of each column at
 *           zout[2 (c OLs + p)], with OLs = R2: half of every row of R2, the layout that
 *           lets the second pass run in place. t2m(R1) combines the R1 half spectra
 *           (Ls = OLs = R2, count = R2/2): X. Nothing is untangled, so the N/2 complex
 *           products that the packing of form A costs are not paid. Backward: t2m
 *           bwd(R1) (Ls = R2, OLs = R1) writes the half spectra of the real legs
 *           transposed (column p, leg j, at zout[2 (p R1 + j)]), and then r2z bwd(R2)
 *           (Ls = R1, OLs = R1, count = R1): N times x
 * @endverbatim
 *
 * The planes. Forward, out of place: the first pass of form A writes the half spectrum of
 * the caller (N doubles). In form B it spans 2N doubles, of which half are written, and the
 * half spectrum is N + 2 doubles: so it goes to the scratch of the plan, and the second pass
 * goes from the scratch to X. In place: the first pass into the scratch, and the second from
 * the scratch to X. Backward: the transposed plane of the second pass has to be a plane of
 * its own, because its writes are not at its reads. Form A out of place uses the real
 * output plane, where the first pass then runs in place. Form B, and every call in place,
 * go through the scratch. The scratch is 2N doubles, allocated when a placement needs it.
 *
 * The tables. tw (forward) and twb (backward) hold R2/4 + 1 sets of R1 - 1 records of 8
 * doubles, [c c c' c'][-s +s -s' +s'], the shape of a record of the t2 kernels. Set s is for
 * the columns 2s + 1 and 2s + 2, at the angles -2 pi j p / N; the last set is for the
 * columns 0 (angle 0) and R2/2. The forward records of form A are halved: the 1/2 of the
 * untangling (that of leg 0 is a constant of the kernel). The records of form B and every
 * backward record are not halved, and the backward ones are conjugated.
 *
 * With 8 lanes (AVX-512) a record is 16 doubles and holds four columns, each as a pair:
 * [c c] four times, and then [-s +s] four times. Set s is for the columns 4s + 1 .. 4s + 4,
 * in ceil((R2/2 - 1) / 4) sets; the last set holds the columns 0 and R2/2 in its lanes 0 and
 * 1. The narrower parts of the kernels read their columns at their lanes of the same
 * records.
 */
#ifndef VFFT_ZRP_H
#define VFFT_ZRP_H

#include <stdlib.h>
#include <string.h>

#include "il2p.h" // vfft_il2p_fn, the kernels of a pair, the exact twiddles

//! The forms: A is n1t and t2h (a packed first pass); B is r2z and t2m (a real first pass).
#define VFFT_ZRP_FORM_A 0
#define VFFT_ZRP_FORM_B 1

//! Returns the kernel of the second pass at radix R, in a form and a direction; 0 when none exists.
static inline vfft_il2p_fn vfft_zrp_top_fn(int R, int form, int bwd)
{
    if (form == VFFT_ZRP_FORM_A) {
        switch (R) {
#ifdef VFFT_IL_T2H_PAIR_RADICES
#define C(R) case R: return bwd ? VFFT_IL_SYM(radix##R##_z_t2h_bwd) : VFFT_IL_SYM(radix##R##_z_t2h_fwd);
        VFFT_IL_T2H_PAIR_RADICES(C)
#undef C
#endif
        default: return 0;
        }
    }
    switch (R) {
#ifdef VFFT_IL_T2M_PAIR_RADICES
#define C(R) case R: return bwd ? VFFT_IL_SYM(radix##R##_z_t2m_bwd) : VFFT_IL_SYM(radix##R##_z_t2m_fwd);
    VFFT_IL_T2M_PAIR_RADICES(C)
#undef C
#endif
    default: return 0;
    }
}

//! Returns the kernel of the first pass at radix R, in a form and a direction; 0 when none exists.
static inline vfft_il2p_fn vfft_zrp_leaf_fn(int R, int form, int bwd)
{
    if (form == VFFT_ZRP_FORM_A)
        return bwd ? vfft_il2p_n1_bwd_fn(R) : vfft_il2p_leaf_fn(R, 0);
    switch (R) {
#ifdef VFFT_IL_R2Z_PAIR_RADICES
#define C(R) case R: return bwd ? VFFT_IL_SYM(radix##R##_z_r2z_bwd) : VFFT_IL_SYM(radix##R##_z_r2z_fwd);
    VFFT_IL_R2Z_PAIR_RADICES(C)
#undef C
#endif
    default: return 0;
    }
}

//! The plan of a real pair.
typedef struct vfft_zrp_plan_s {
    int N, R1, R2, form;
    vfft_il2p_fn leaf_f, top_f, top_b, leaf_b;
    double *tw, *twb; //!< the record sets, forward and backward
    double *scratch;  //!< 2N doubles; NULL when no placement needs it
} vfft_zrp_plan_t;

//! Frees the plan.
static inline void vfft_zrp_destroy(vfft_zrp_plan_t *p)
{
    if (!p) return;
    vfft_aligned_free(p->tw);
    vfft_aligned_free(p->twb);
    vfft_aligned_free(p->scratch);
    free(p);
}

/*! Returns 1 when the pair can be built in this form: both radices are even and 4 or more, and
 *  all four kernels exist. The pair and the form are given to the plan, and it is the
 *  create that races them. */
static inline int vfft_zrp_pair_ok(int N, int R1, int R2, int form)
{
    if (N <= 0 || R1 < 4 || R2 < 4 || (R1 & 1) || (R2 & 1) || (long)R1 * (long)R2 != (long)N)
        return 0;
    return vfft_zrp_leaf_fn(R2, form, 0) && vfft_zrp_leaf_fn(R2, form, 1) &&
           vfft_zrp_top_fn(R1, form, 0) && vfft_zrp_top_fn(R1, form, 1);
}

/* The tables of the second pass (see the file header): the count of the doubles of the table
 * of one direction, for the radix R1 over the R2/2 stored columns, and its fill. bwd = 0
 * gives the forward records (halved in form A), and 1 the backward ones. The lengths need
 * not be a pair that the build has kernels for: the table follows from the contract of the
 * kernel of the second pass alone. */

/* The doubles of a vector at the vector width of the build: 4 at AVX2, 8 at AVX-512. It is
 * taken from the ISA of the build, and not from VFFT_IL_VW: the float library (vfftf.c)
 * compiles this file too, and there VFFT_IL_VW counts floats. That library has no kernels
 * of a pair, and builds no pair. */
#if defined(VFFT_BUILD_ISA_AVX512)
#define VFFT_ZRP_VW 8
#else
#define VFFT_ZRP_VW 4
#endif
//! The columns and the doubles of a record: 2 and 8, or 4 and 16.
enum { VFFT_ZRP_PER = VFFT_ZRP_VW / 2, VFFT_ZRP_REC = 2 * VFFT_ZRP_VW };
//! Returns the count of record sets: the regular ones, and the last one (columns 0 and R2/2).
static inline int vfft_zrp_tw_sets(int R2)
{
    return (R2 / 2 - 1 + VFFT_ZRP_PER - 1) / VFFT_ZRP_PER + 1;
}
//! Returns the count of the doubles of one table.
static inline size_t vfft_zrp_tw_doubles(int R1, int R2)
{
    return (size_t)vfft_zrp_tw_sets(R2) * (size_t)(R1 - 1) * (size_t)VFFT_ZRP_REC;
}
//! Fills the table of one direction.
static inline void vfft_zrp_fill_tw(double *tw, int R1, int R2, int form, int bwd)
{
    const long long N = (long long)R1 * (long long)R2;
    const int half = R2 / 2, nsets = vfft_zrp_tw_sets(R2);
    //! The forward records of form A hold the 1/2 of the untangling.
    const double fs = (!bwd && form == VFFT_ZRP_FORM_A) ? 0.5 : 1.0;
    for (int s = 0; s < nsets; s++)
        for (int j = 1; j < R1; j++) {
            double *r = tw + ((size_t)s * (size_t)(R1 - 1) + (size_t)(j - 1)) * (size_t)VFFT_ZRP_REC;
            for (int l = 0; l < VFFT_ZRP_PER; l++) {
                /* The column of lane l. In a regular set: PER s + 1 + l; a lane beyond the last
                 * regular column holds valid values that are never read. In the last set: 0 and
                 * R2/2; its lanes beyond 1 repeat R2/2, and are never read. */
                const int col = (s == nsets - 1) ? (l ? half : 0) : (VFFT_ZRP_PER * s + 1 + l);
                double c, sn;
                vfft_cs2pi_exact((long long)j * (long long)col, N, &c, &sn);
                const double sa = -sn; //! sin(-2 pi j col / N)
                r[2 * l] = fs * c;
                r[2 * l + 1] = fs * c;
                r[VFFT_ZRP_VW + 2 * l] = bwd ? sa : -fs * sa;
                r[VFFT_ZRP_VW + 2 * l + 1] = bwd ? -sa : fs * sa;
            }
        }
}

/*! Creates the plan. inplace = 1 allocates the scratch that the calls in place need. Form B
 *  needs the scratch out of place too, in both directions, so it is always allocated for
 *  form B. Form A needs it in place only: its C2R out of place writes its transposed plane
 *  into the real output. Returns 0 when the pair cannot be built or memory runs out. */
static inline vfft_zrp_plan_t *vfft_zrp_create(int N, int R1, int R2, int form, int inplace)
{
    if (!vfft_zrp_pair_ok(N, R1, R2, form)) return 0;
    vfft_zrp_plan_t *p = (vfft_zrp_plan_t *)vfft_plain_calloc(1, sizeof *p);
    if (!p) return 0;
    p->N = N; p->R1 = R1; p->R2 = R2; p->form = form;
    p->leaf_f = vfft_zrp_leaf_fn(R2, form, 0);
    p->leaf_b = vfft_zrp_leaf_fn(R2, form, 1);
    p->top_f = vfft_zrp_top_fn(R1, form, 0);
    p->top_b = vfft_zrp_top_fn(R1, form, 1);
    const size_t ntw = vfft_zrp_tw_doubles(R1, R2);
    const int need_scratch = inplace || form == VFFT_ZRP_FORM_B;
    p->tw = (double *)vfft_aligned_alloc(ntw * sizeof(double));
    p->twb = (double *)vfft_aligned_alloc(ntw * sizeof(double));
    p->scratch = need_scratch ? (double *)vfft_aligned_alloc(2u * (size_t)N * sizeof(double)) : 0;
    if (!p->tw || !p->twb || (need_scratch && !p->scratch)) { vfft_zrp_destroy(p); return 0; }
    vfft_zrp_fill_tw(p->tw, R1, R2, form, 0);
    vfft_zrp_fill_tw(p->twb, R1, R2, form, 1);
    return p;
}

//! R2C: the N reals of x to the half spectrum X[0 .. N/2], N + 2 doubles. x == X is in place.
static inline void vfft_zrp_execute_fwd(const vfft_zrp_plan_t *p, const double *x, double *X)
{
    const size_t R1 = (size_t)p->R1, R2 = (size_t)p->R2;
    if (p->form == VFFT_ZRP_FORM_A) {
        if (x == (const double *)X) {
            p->leaf_f(x, 0, p->scratch, 0, 0, 0, R1 / 2, 0, R2, 0, R1 / 2);
            p->top_f(p->scratch, 0, X, 0, p->tw, 0, R2, 0, R2, 0, R2 / 2);
            return;
        }
        p->leaf_f(x, 0, X, 0, 0, 0, R1 / 2, 0, R2, 0, R1 / 2);
        p->top_f(X, 0, X, 0, p->tw, 0, R2, 0, R2, 0, R2 / 2);
        return;
    }
    /* Form B: the plane of the first pass spans 2N doubles (half of every row), so it is in the
     * scratch. The second pass reads it there, and writes X. */
    p->leaf_f(x, 0, p->scratch, 0, 0, 0, R1, 0, R2, 0, R1);
    p->top_f(p->scratch, 0, X, 0, p->tw, 0, R2, 0, R2, 0, R2 / 2);
}

//! C2R: the half spectrum X[0 .. N/2] to x[N], N times the inverse. X == x is in place.
static inline void vfft_zrp_execute_bwd(const vfft_zrp_plan_t *p, const double *X, double *x)
{
    const size_t R1 = (size_t)p->R1, R2 = (size_t)p->R2;
    if (p->form == VFFT_ZRP_FORM_A) {
        if (X == (const double *)x) {
            p->top_b(X, 0, p->scratch, 0, p->twb, 0, R2, 0, R1 / 2, 0, R2 / 2);
            p->leaf_b(p->scratch, 0, x, 0, 0, 0, R1 / 2, 0, R1 / 2, 0, R1 / 2);
            return;
        }
        p->top_b(X, 0, x, 0, p->twb, 0, R2, 0, R1 / 2, 0, R2 / 2);
        p->leaf_b(x, 0, x, 0, 0, 0, R1 / 2, 0, R1 / 2, 0, R1 / 2);
        return;
    }
    p->top_b(X, 0, p->scratch, 0, p->twb, 0, R2, 0, R1, 0, R2 / 2);
    p->leaf_b(p->scratch, 0, x, 0, 0, 0, R1, 0, R1, 0, R1);
}

#endif // VFFT_ZRP_H
