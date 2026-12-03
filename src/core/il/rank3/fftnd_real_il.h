/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/**
 * fftnd_real_il.h — the rank-3 INTERLEAVED REAL tier (design of record:
 * docs/roadmap/fft3d_real_il_design.md, decided with the owner 2026-10-07).
 * Phase 1: R2C; phase 2: C2R (the same cell's twin). One plan per cell and
 * direction, out of place, natural order.
 *
 * A row-major real cube N1 x N2 x N3 (N3 contiguous) transforms to the CCE
 * volume N1 x N2 x hp3, hp3 = N3/2 + 1, interleaved. The real pass must come
 * FIRST in r2c and LAST in c2r, so each walk is fixed: r2c = PLANES FIRST,
 * then axis 0 over the virtual plane of N1 rows x (N2 hp3) complex; c2r =
 * AXIS 0 FIRST, then the planes. Made of two tiers' pieces: the 2D real door
 * (il/rank2, the plane) and the column-axis pass (il2d_col.h, axis 0 and the
 * pay-once form's axis 1).
 *
 * THE STRUCTURE IS A RACED ARM (s=), and so is axis 0's execution form (nf=):
 *   child    (s=1) the 2D real plan on (N2, N3) per plane (every rank-2 real
 *            verdict, raced on its own cell under the plane_ child store);
 *   pay-once (s=2) r2c: the child's row engine per plane into a PRIVATE CCE
 *            volume, the PLAIN axis-1 chain in place there (no natural leaf),
 *            then axis 0 from the private volume with its one permuting write
 *            landing planes AND row blocks at their natural places; c2r: the
 *            plain forward chain on axis 1 in place (the rows come out
 *            scrambled) and the backward rows written per LEAF GROUP to their
 *            natural rows (block-affine) — the order tax paid once, at the
 *            last pass's own write;
 *   band     (s=3, c2r only) axis 0's wide prefix stages out of place into the
 *            private volume, then per band of L[cut] planes the suffix stages
 *            in place and the band's planes' c2r (the child) while hot; every
 *            legal cut is an arm (wl_c2r= the band width in planes);
 *   nf=1     axis 0 IN PLACE at the cube pitch: r2c a one-stage chain's kernel
 *            (natural-native) or the natural pass through a cube-sized
 *            pre-leaf scratch (a Bluestein axis runs here only), the pay-once
 *            twin's pre-leaf stages in place and its LEAF out of place per row
 *            block; c2r the forward chain's stage 0 out of place and the rest
 *            in place on the private volume;
 *   nf=2     axis 0 by DENSE COLUMN STRIPS (the c2c tier's strip form): N1 x
 *            nsw complex gathered into a strip scratch, the plain chain there,
 *            the rows scattered back (r2c to natural planes, the pay-once twin
 *            to natural row blocks too; c2r in chain order);
 *   nf=3     THREADED ONLY (cmtf=3, 2026-10-19), r2c, the pay-once twin: axis
 *            0 by STAGE and by BUTTERFLY GROUP -- one fork-join per stage of
 *            the chain, each worker whole planes of the stage's groups, the
 *            leaf's writes the leaf-oop's (_ilndr_axis0_stage_range); the
 *            serial walk has no such form (a pin of 3 at one thread runs nf=1).
 * The arms run the whole transform on scratch at create (min of 3..15 paced
 * rounds, at least 48 timed executes per arm); the winner banks s= nf= nsw=
 * (r2c) or s_c2r= nf_c2r= nsw_c2r= wl_c2r= (c2r) on the rank-3 real row
 * beside axis 0's chain tokens (chain= blu= forms=) and the pay-once axis-1
 * chain (chain1=), both direction-shared; the loser's volume, scratch and
 * descriptors are freed. VFFT_ILNDR_ARM=1|2|3, VFFT_ILNDR_NF=1|2|3,
 * VFFT_ILNDR_SW=w, VFFT_ILNDR_WL=w pin, never bank.
 *
 * C2R AND THE INPUT (owner 2026-10-07): the caller's CCE volume is preserved
 * — axis 0 runs out of place into a private volume the input's size; under
 * the destroy_input permission it runs in place in the caller's volume and
 * nothing is allocated. c2r pays no order tax at all: the axis-0 pass is the
 * forward chain (bwd[n] = fwd[(N - n) mod N]), so position q holds the real
 * plane (N1 - nat[q]) mod N1 and the planes' own out-of-place writes land
 * it; the same identity on axis 1 in the pay-once form. IN PLACE a plane is
 * written where its spectrum lies (2026-11-30): the strips scatter row q to
 * plane neg0[q], a one-stage chain runs its backward kernel, a Bluestein or
 * turned axis lands natural by itself, and those planes run in place in even
 * ranges; only the in-place form of a chain of two stages or more leaves the
 * planes permuted, and its planes walk the cycles (the walk below).
 *
 * WISDOM (owner 2026-10-07): the create MAY READ the 2D shard — when the
 * rank-3 row carries no plane_ recipe, the child store is seeded from the
 * 2D real row of (N2, N3), so a plane cell the 2D tier calibrated is not
 * re-raced here — and NEVER WRITES it: the whole plan, the child's recipe
 * included, lands on the rank-3 row of wisdom2_3d.txt.
 *
 * Contracts: R2C / C2R, rank 3, howmany 1, OUT OF PLACE, DEFAULT/NATURAL
 * order, every dim >= 2 (odd N3 through the row plan's odd door; a prime N1
 * serves the child arm in place: a Bluestein axis has no plain chain). The
 * threaded forms are phase 3; a threaded request is served by the serial
 * walk until then. Everything else refuses loudly. A batch of howmany >= 2
 * as contiguous volumes is the VOLUME QUEUE's (il/rank2/plane_queue.h one
 * rank up, 2026-10-18): K of this plan's walks, one per volume, never a K
 * inside the tier.
 *
 * POSITION IN vfft.c IS LOAD-BEARING: after fftnd_il.h (whose
 * _vfft_create_rank34_il dispatches here through a forward declaration) and
 * the 2D real plan headers, before vfft_execute.h.
 */
#ifndef VFFT_IL_RANK3_FFTND_REAL_IL_H
#define VFFT_IL_RANK3_FFTND_REAL_IL_H

typedef struct vfft_ilndr_s {
    int N[3], hp3;                /* hp3 = the CCE row's pitch in complex: N3/2 + 1, or door 2's policy pitch */
    int hpn;                      /* the bins per row, N3/2 + 1 */
    size_t plane;                 /* complex per plane = N2 * hp3: the virtual row */
    int c2r;                      /* the plan's direction */
    int destroy;                  /* c2r: axis 0 in place in the caller's volume (destroy_input) */
    int ip;                       /* IN PLACE (real_inplace_design.md, 2026-10-08): one volume, every row padded
                                   * to 2 hp3 doubles, in == out; c2r destroys by nature. 1 = the caller's volume at
                                   * the bin pitch (door 1), 2 = the plan's own volume off it (door 2: the cell's
                                   * pitch twin, its own _p verdicts) */
    int arm;                      /* s=: 1 child | 2 pay-once | 3 band (c2r) */
    int nf;                       /* nf=: 1 in place | 2 strips */
    int nsw;                      /* nsw=: the strip width in columns */
    int cut, wl;                  /* the band arm: prefix stages [0, cut), band width L[cut] planes */
    vfft_ilcol_t ax0;             /* axis 0: the plain chain (chain= blu= forms=) */
    vfft_ilcol_t ax0n;            /* r2c axis 0 natural in place (ax0n_on): the natural pass at nst >= 2 or a Bluestein axis */
    int ax0n_on;
    int ax0bwd;                   /* c2r (phase 4a, 2026-10-12): axis 0 by the column plan's own BACKWARD pass -- a
                                   * Bluestein or turned axis has no stages to compose forward, and its backward lands
                                   * the planes in natural order (neg0 = pos0 = the identity); the child arm alone */
    vfft_ilcol_t ax1;             /* pay-once: axis 1 plain per plane (chain1=); ax1_on */
    int ax1_on;
    int *nat0, *nat1;             /* scr row -> natural row (the identity for a one-stage chain) */
    int *neg0, *neg1;             /* c2r: position -> the real index of the forward chain's bin, (N - nat) mod N */
    int *pos0;                    /* c2r in place: the inverse of neg0, the position holding real plane r */
    struct vfft_plan_s *cf;       /* r2c: the 2D real r2c child on (N2, N3), one thread */
    struct vfft_plan_s *cb;       /* c2r: the 2D real c2r child */
    int cbip;                     /* the plane child is in place (an in-place volume's: r2c, and c2r's child arm), else
                                   * out of place (out of place, and in place the pay-once arm alone: its row engine
                                   * is called out of place, from the axis-1 plane into the volume) */
    struct vfft_wisdom_s *childS; /* their private store: the recipe rides on the row as plane_* */
    double *V;                    /* the private CCE volume (pay-once r2c; every c2r arm unless destroy) */
    double *sscr;                 /* the strip scratch, N1 x nsw complex */
    double *pbuf;                 /* c2r in place: the cycle's first plane (the walk), or the pay-once arm's axis-1 plane
                                   * (a plane landed at its own position: its rows permute inside it) */
    char *vis;                    /* the walk's visited flags, N1 */
    int *cycs, *cycl, ncyc;       /* c2r in place: the cycles of neg0 (starts, lengths, by length descending) */
    int *seq, *cyc0;              /* the walk sequence S (every cycle from its start, S[i+1] = pos0[S[i]]) and each
                                   * cycle's first index in it */
    int *pc_a, *pc_n, *pc_next, *pc_w, npc, npc_max;   /* the threaded walk's PIECES of S: start, length, the next
                                   * piece in the cycle (whose copy the last plane reads), the worker; dealt per execute */
    double **pbw;                 /* the workers' axis-1 planes (the pay-once arm landing a plane on itself): worker t > 0
                                   * pbw[t-1] */
    int npbw;
    double **pcb;                 /* the pieces' first-plane copies (npc_max planes) */
    int mt_t;                     /* the plan's thread snapshot */
    int prof;                     /* VFFT_ILNDR_PROF, bound at create: per execute the planes' and axis 0's ns on stderr
                                   * (the threaded walk too: each phase's wall time around its fork-join, with the teams) */
    /* THE THREADED FORMS (phase 3, 2026-10-07): the plane arm transposed. mt = the verdict at the
     * plan's T (0 serial | 2 plane); mts/mtf/mtwl/mtcut = the structure, form and band the
     * threaded verdict runs with (they may differ from s=/nf=); ptw = the plane team's width
     * (0 = the full team); cw = the 2D real child's clones (worker t > 0 = slot t-1), sscrw the
     * workers' strip scratches. */
    int mt, mts, mtf, mtwl, mtcut, ptw;
    struct vfft_plan_s **cw;
    int ncw;
    double **sscrw;
    int nsscrw;
} vfft_ilndr_t;

/* the profile: phase times accumulated by the walks, printed per execute (the c2c tier's
 * VFFT_ILND_PROF shape); the serial band arm's suffix stages count as axis 0. The threaded walk
 * prints the same line from its verdict's structure and form (mts, mtf) with the pool's T and the
 * planes' and axis 0's teams; its band's phase 5 (the suffix and the band's planes on one worker)
 * counts as planes. */
typedef struct { double planes, axis0, st[8]; } _ilndr_prof_t;   /* st: the stage-wise form's ns per stage */
static _ilndr_prof_t _ilndr_prof;
static void _ilndr_prof_line(const vfft_ilndr_t *d, int arm, int nf, const char *team)
{
    fprintf(stderr, "[ilndr prof] %dx%dx%d %s %s/%s%s: planes %.0f ns, axis 0 %.0f ns (%.1f%% / %.1f%%)\n",
            d->N[0], d->N[1], d->N[2], d->c2r ? "c2r" : "r2c",
            arm == 3 ? "band" : arm == 2 ? "payonce" : "child", nf == 3 ? "stages" : nf == 2 ? "strips" : "inplace", team,
            _ilndr_prof.planes, _ilndr_prof.axis0,
            100.0 * _ilndr_prof.planes / (_ilndr_prof.planes + _ilndr_prof.axis0 + 1e-9),
            100.0 * _ilndr_prof.axis0 / (_ilndr_prof.planes + _ilndr_prof.axis0 + 1e-9));
}
static void _ilndr_prof_print(const vfft_ilndr_t *d)
{
    _ilndr_prof_line(d, d->arm, d->nf, "");
}
static void _ilndr_prof_print_mt(const vfft_ilndr_t *d, int T, int tpl, int tax)
{
    char team[96];
    int n = snprintf(team, sizeof team, " mt T=%d teams planes/axis0 %d/%d", T, tpl, tax);
    if (d->mtf == 3)
    {   /* the stage-wise form: axis 0's ns per stage (one fork-join each) */
        int s;
        n += snprintf(team + n, sizeof team - (size_t)n, " stages");
        for (s = 0; s < d->ax0.nst && n < (int)sizeof team - 16; s++)
            n += snprintf(team + n, sizeof team - (size_t)n, "%c%.0f", s ? '+' : ' ', _ilndr_prof.st[s]);
    }
    _ilndr_prof_line(d, d->mts, d->mtf, team);
}

/* a chain's natural permutation; a one-stage chain is natural-native: the identity */
static int *_ilndr_nat_perm(const int *R, int nst, int N)
{
    int *p, j;
    if (nst >= 2)
        return _il2d_nat_perm(R, nst, N);
    p = (int *)malloc((size_t)N * sizeof(int));
    if (p)
        for (j = 0; j < N; j++) p[j] = j;
    return p;
}
/* the inverse of a permutation */
static int *_ilndr_inv_of(const int *p, int N)
{
    int *q = (int *)malloc((size_t)N * sizeof(int));
    int j;
    if (q)
        for (j = 0; j < N; j++) q[p[j]] = j;
    return q;
}
static int *_ilndr_neg_of(const int *nat, int N)
{
    int *p = (int *)malloc((size_t)N * sizeof(int));
    int j;
    if (p)
        for (j = 0; j < N; j++) p[j] = (N - nat[j]) % N;
    return p;
}

/* ═══ the r2c passes ═══════════════════════════════════════════════════ */
/* the child arm's planes: the 2D real plan, real plane -> CCE plane in dst */
static void _ilndr_planes_child_range(const vfft_ilndr_t *d, struct vfft_plan_s *cf, const double *x, double *dst,
                                      int q_lo, int q_hi)
{
    const size_t rp = d->ip ? 2 * d->plane : (size_t)d->N[1] * (size_t)d->N[2];   /* in place: the padded plane is where its CCE plane lands */
    int q;
    for (q = q_lo; q < q_hi; q++)
        _vfft_exec6((vfft_plan)cf, VFFT_FORWARD, (double *)(x + (size_t)q * rp), NULL,
                     dst + 2 * (size_t)q * d->plane, NULL);
}
static void _ilndr_planes_child(const vfft_ilndr_t *d, const double *x, double *dst)
{
    _ilndr_planes_child_range(d, d->cf, x, dst, 0, d->N[0]);
}
/* the pay-once planes: the child's row engine, then the plain axis-1 chain in place */
static void _ilndr_planes_payonce_range(const vfft_ilndr_t *d, struct vfft_plan_s *cf, const double *x, double *V,
                                        int q_lo, int q_hi)
{
    const size_t rp = (size_t)d->N[1] * (size_t)d->N[2];
    const vfft_ilcol_t *a = &d->ax1;
    int q;
    for (q = q_lo; q < q_hi; q++)
    {
        double *pl = V + 2 * (size_t)q * d->plane;
        if (d->ip)
        {   /* in place: the caller's padded plane moved into the private volume, the in-place row engine there */
            memcpy(pl, x + 2 * (size_t)q * d->plane, 2 * d->plane * sizeof(double));
            _il2d_real_rows_fwd(cf, pl, pl);
        }
        else
            _il2d_real_rows_fwd(cf, x + (size_t)q * rp, pl);
        _il2d_col_stages(pl, pl, d->N[1], (size_t)d->hp3, 0, a->nst, a->R, a->L, a->f, a->tf, 0);
    }
}
static void _ilndr_planes_payonce(const vfft_ilndr_t *d, const double *x, double *V)
{
    _ilndr_planes_payonce_range(d, d->cf, x, V, 0, d->N[0]);
}
/* one strip: src columns [c0, c0+w) of every plane -> the plain chain on the strip scratch ->
 * row q to plane perm[q] (NULL = q) at the output columns [o0, o0+w) */
static void _ilndr_strip(const vfft_ilndr_t *d, double *sscr, const double *src, double *dst, size_t c0, size_t o0,
                         size_t w, const int *perm)
{
    const vfft_ilcol_t *a = &d->ax0;
    const size_t P = d->plane;
    int q;
    for (q = 0; q < d->N[0]; q++)
        memcpy(sscr + 2 * (size_t)q * w, src + 2 * ((size_t)q * P + c0), 2 * w * sizeof(double));
    _il2d_col_stages(sscr, sscr, d->N[0], w, 0, a->nst, a->R, a->L, a->f, a->tf, 0);
    for (q = 0; q < d->N[0]; q++)
        memcpy(dst + 2 * ((size_t)(perm ? perm[q] : q) * P + o0), sscr + 2 * (size_t)q * w, 2 * w * sizeof(double));
}
/* the strips over the columns [k_lo, k_hi) of the virtual row (a worker's range) */
static void _ilndr_axis0_strips_range(const vfft_ilndr_t *d, double *sscr, const double *src, double *dst,
                                      const int *perm, size_t k_lo, size_t k_hi)
{
    const size_t W = (size_t)d->nsw;
    size_t c0;
    for (c0 = k_lo; c0 < k_hi; c0 += W)
    {
        const size_t w = (c0 + W <= k_hi) ? W : k_hi - c0;
        _ilndr_strip(d, sscr, src, dst, c0, c0, w, perm);
    }
}
static void _ilndr_axis0_strips(const vfft_ilndr_t *d, const double *src, double *dst, const int *perm)
{
    _ilndr_axis0_strips_range(d, d->sscr, src, dst, perm, 0, d->plane);
}
/* the pay-once strips stay inside a row block of hp3 columns: block b (a scrambled row) lands on row
 * nat1[b]; over the blocks [b_lo, b_hi) */
static void _ilndr_axis0_strips_blocks_range(const vfft_ilndr_t *d, double *sscr, const double *src, double *dst,
                                             int b_lo, int b_hi)
{
    const size_t W = (size_t)d->nsw, hp3 = (size_t)d->hp3;
    int b;
    for (b = b_lo; b < b_hi; b++)
    {
        const size_t ib = (size_t)b * hp3, ob = (size_t)d->nat1[b] * hp3;
        size_t c0;
        for (c0 = 0; c0 < hp3; c0 += W)
        {
            const size_t w = (c0 + W <= hp3) ? W : hp3 - c0;
            _ilndr_strip(d, sscr, src, dst, ib + c0, ob + c0, w, d->nat0);
        }
    }
}
static void _ilndr_axis0_strips_blocks(const vfft_ilndr_t *d, const double *src, double *dst)
{
    _ilndr_axis0_strips_blocks_range(d, d->sscr, src, dst, 0, d->N[1]);
}
/* the pay-once in-place form: the pre-leaf stages in place on V, the leaf V -> z per row block
 * with both permutations at its write (the leaf's legs are consecutive rows: group g = rows
 * g Rl .. g Rl + Rl - 1 -> natural rows nat0[g Rl] + r N1/Rl, block-affine) */
static void _ilndr_axis0_leafoop_range(const vfft_ilndr_t *d, double *V, double *z, int b_lo, int b_hi)
{
    const vfft_ilcol_t *a = &d->ax0;
    const size_t P = d->plane, hp3 = (size_t)d->hp3;
    const int nst = a->nst, Rl = a->R[nst - 1], G = d->N[0] / Rl;
    vfft_il2p_fn fn = a->f[nst - 1];
    int b, g;
    if (nst > 1)   /* the pre-leaf stages on this range's columns, in place */
        _il2d_col_stages2(V + 2 * (size_t)b_lo * hp3, V + 2 * (size_t)b_lo * hp3, d->N[0], P,
                          (size_t)(b_hi - b_lo) * hp3, 0, nst - 1, a->R, a->L, a->f, a->tf, 0);
    for (b = b_lo; b < b_hi; b++)
    {
        const double *in = V + 2 * (size_t)b * hp3;
        double *out = z + 2 * (size_t)d->nat1[b] * hp3;
        for (g = 0; g < G; g++)
            fn(in + 2 * (size_t)g * Rl * P, NULL, out + 2 * (size_t)d->nat0[g * Rl] * P, NULL, NULL, NULL,
               P, 0, (size_t)G * P, 0, hp3);
    }
}
static void _ilndr_axis0_leafoop(const vfft_ilndr_t *d, double *V, double *z)
{
    _ilndr_axis0_leafoop_range(d, V, z, 0, d->N[1]);
}
/* THE STAGE-WISE PASS (nf = 3, threaded r2c, 2026-10-19): the pay-once twin's axis 0 as the leaf-oop runs
 * it, dealt by STAGE and by BUTTERFLY GROUP instead of by row block. Stage s couples the R[s] planes
 * {b L[s] + d + j D} (j < R[s]) of block b and digit d: a GROUP, numbered g = b D + d. The row-block deal
 * (nf = 1) cuts the virtual row into N2 blocks of hp3 columns, so a worker's pre-leaf stage reads hp3-column
 * runs of EVERY plane at the plane stride -- the planes' output sitting MODIFIED in the other workers' L2s, a
 * pattern the prefetchers do not cover (profiled 2026-10-19: ~8 us of r2c's 33-41 us axis 0 at 64^3 T=8
 * against c2r's 20-24, whose column pass reads the caller's clean volume). Here a stage's N1/R groups x P
 * lane-columns are ONE flat range cut evenly over the team, so a worker runs whole planes (R contiguous
 * planes per group, long runs from each plane writer's cache) and only a boundary group is cut by lanes.
 * The pre-leaf stages run in place on V one digit per kernel call (the kernel's digit walk entered at d:
 * the base at plane b L + d, the table at digit d's R - 1 records -- the 2D tier's digit split,
 * _il2d_dmt_tramp), the leaf V -> z with both permutations exactly as the leaf-oop writes them (planes
 * g R + r -> nat0[g R] + r N1/R, row block b -> nat1[b]): the same values through the same kernels in the
 * same lane order, so the output is bitwise the leaf-oop's and the serial walk's. One fork-join per stage.
 * Not for a Rader stage (fns[0] NULL: the engine's scratch is the pool slot's, not a group's). */
static void _ilndr_axis0_stage_range(const vfft_ilndr_t *d, double *V, double *z, int s, size_t lo, size_t hi)
{
    const vfft_ilcol_t *a = &d->ax0;
    const size_t P = d->plane, hp3 = (size_t)d->hp3;
    const int R = a->R[s], L = a->L[s], D = L / R, leaf = (s == a->nst - 1), G = d->N[0] / R;
    const vfft_il2p_fn fn = a->f[s];
    const double *tab = a->tf[s];
    size_t u = lo;
    while (u < hi)
    {
        const size_t g = u / P, l0 = u - g * P, l1 = (hi - g * P < P) ? hi - g * P : P;   /* group g, its lanes [l0, l1) */
        const size_t dg = g % (size_t)D, row0 = (g / (size_t)D) * (size_t)L + dg;         /* block g / D, digit dg: the first plane */
        if (!leaf)
        {   /* in place on V: one digit of the stage's kernel walk */
            double *p = V + 2 * (row0 * P + l0);
            if (D == 1)
                fn(p, NULL, p, NULL, NULL, NULL, P, 0, P, 0, l1 - l0);
            else
                fn(p, NULL, p, NULL, tab + dg * (size_t)(R - 1) * VFFT_IL_T2CREC, NULL,
                   (size_t)D * P, P, (size_t)D * P, 1, l1 - l0);
        }
        else
        {   /* the leaf, V -> z with the leaf-oop's writes, per row block of the lane range */
            const double *in = V + 2 * row0 * P;
            double *out = z + 2 * (size_t)d->nat0[(int)g * R] * P;
            size_t l = l0;
            while (l < l1)
            {
                const size_t b = l / hp3, le = ((b + 1) * hp3 < l1) ? (b + 1) * hp3 : l1;
                fn(in + 2 * l, NULL, out + 2 * ((size_t)d->nat1[b] * hp3 + (l - b * hp3)), NULL, NULL, NULL,
                   P, 0, (size_t)G * P, 0, le - l);
                l = le;
            }
        }
        u = g * P + l1;
    }
}
/* the child arm's axis 0 in place: the natural descriptor where one was built, else the plain
 * one-stage kernel (natural-native) */
static void _ilndr_axis0_inplace(const vfft_ilndr_t *d, double *z)
{
    if (d->ax0n_on)
        _il2d_col_exec(&d->ax0n, z, z, 0);
    else
        _il2d_col_exec(&d->ax0, z, z, 0);
}
/* THE r2c SERIAL WALK, by the arm and the form: real cube x -> CCE volume z */
static void _ilndr_execute_r2c(const vfft_ilndr_t *d, const double *x, double *z)
{
    double t0 = d->prof ? vfft_now_ns() : 0.0, t1;
    if (d->arm == 2)
        _ilndr_planes_payonce(d, x, d->V);
    else
        _ilndr_planes_child(d, x, z);
    if (d->prof) { t1 = vfft_now_ns(); _ilndr_prof.planes = t1 - t0; t0 = t1; }
    if (d->arm == 2)
    {
        if (d->nf == 2)
            _ilndr_axis0_strips_blocks(d, d->V, z);
        else
            _ilndr_axis0_leafoop(d, d->V, z);
    }
    else if (d->nf == 2)
        _ilndr_axis0_strips(d, z, z, d->nat0);
    else
        _ilndr_axis0_inplace(d, z);
    if (d->prof) { _ilndr_prof.axis0 = vfft_now_ns() - t0; _ilndr_prof_print(d); }
}

/* ═══ the c2r passes ═══════════════════════════════════════════════════ */
/* the pay-once c2r rows of one plane: position p of the scrambled axis-1 plane holds forward bin
 * nat1[p], i.e. the real row (N2 - nat1[p]) mod N2. The chain's leaf makes nat1 BLOCK-AFFINE:
 * positions g Rl + r hold bins b0 + r S (b0 = nat1[g Rl], S = N2/Rl), so each leaf group's rows
 * are an arithmetic progression (N2 - b0) - r S and the rows kernel (two rows at least, a stride
 * per side) writes a whole group per call with a descending output stride; the group that wraps
 * at row 0 takes two calls. An engine per row or the door route goes row by row. */
static void _ilndr_rows_bwd_payonce(const vfft_ilndr_t *d, struct vfft_plan_s *h, const double *pl, double *yp)
{
    const size_t hp3 = (size_t)d->hp3;
    const size_t rp3 = d->ip ? 2 * hp3 : (size_t)d->N[2];   /* the real rows' pitch: padded in place */
    const int N2 = d->N[1], nst = d->ax1.nst, Rl = nst ? d->ax1.R[nst - 1] : N2, S = N2 / Rl;
    const size_t negS = (size_t)0 - (size_t)S * rp3;   /* the descending row stride, as the kernel's size_t */
    int g, r;
    if (!(h->il2d_rx_on && h->il2d_rx_lm))
    {
        for (r = 0; r < N2; r++)
            _il2d_rows_bwd_set(h, pl + 2 * (size_t)r * hp3, hp3, (size_t)d->neg1[r], 1, 1, yp, rp3);
        return;
    }
    for (g = 0; g < N2 / Rl; g++)
    {
        const int b0 = d->nat1[g * Rl];
        const double *in = pl + 2 * (size_t)g * Rl * hp3;
        if (b0 == 0)
        {   /* rows 0, N2-S, N2-2S, ...: positions {0,1} -> rows {0, N2-S}; then positions 1.. descending */
            h->il2d_rx_lm(in, NULL, yp, NULL, NULL, NULL, hp3, 0, (size_t)(N2 - S) * rp3, 0, 2);
            if (Rl >= 3)
                h->il2d_rx_lm(in + 2 * hp3, NULL, yp + (size_t)(N2 - S) * rp3, NULL, NULL, NULL, hp3, 0, negS, 0, (size_t)(Rl - 1));
        }
        else
            h->il2d_rx_lm(in, NULL, yp + (size_t)(N2 - b0) * rp3, NULL, NULL, NULL, hp3, 0, negS, 0, (size_t)Rl);
    }
}
static void _ilndr_c2r_plane_out_w(const vfft_ilndr_t *d, struct vfft_plan_s *cb, double *pb, int arm,
                                   double *src, double *dstplane);   /* below */
/* the planes' c2r from the axis-0 output V into y, planes [q_lo, q_hi): out of place position q holds real plane
 * neg0[q] and its own write lands it; in place (V = y, every plane landed at its own position) each plane runs
 * there (the pay-once arm through its axis-1 plane pb) */
static void _ilndr_c2r_planes_on(const vfft_ilndr_t *d, struct vfft_plan_s *cb, double *pb, int arm, double *V,
                                 double *y, int q_lo, int q_hi)
{
    const size_t rp = (size_t)d->N[1] * (size_t)d->N[2];
    int q;
    for (q = q_lo; q < q_hi; q++)
    {
        double *pl = V + 2 * (size_t)q * d->plane, *yp;
        if (d->ip)
        {
            _ilndr_c2r_plane_out_w(d, cb, pb, arm, pl, pl);
            continue;
        }
        yp = y + (size_t)d->neg0[q] * rp;
        if (arm == 2)
        {
            const vfft_ilcol_t *a = &d->ax1;
            _il2d_col_stages(pl, pl, d->N[1], (size_t)d->hp3, 0, a->nst, a->R, a->L, a->f, a->tf, 0);
            _ilndr_rows_bwd_payonce(d, cb, pl, yp);
        }
        else
            _vfft_exec6((vfft_plan)cb, VFFT_BACKWARD, pl, NULL, yp, NULL);
    }
}
static void _ilndr_c2r_planes(const vfft_ilndr_t *d, double *V, double *y, int q_lo, int q_hi)
{
    _ilndr_c2r_planes_on(d, d->cb, d->pbuf, d->arm, V, y, q_lo, q_hi);
}
/* whether the in-place form nf leaves the planes permuted (the walk): the in-place form of a forward chain of two
 * stages or more; the strips scatter natural, a one-stage chain runs its backward kernel, a backward axis lands
 * natural */
static int _ilndr_c2r_walks(const vfft_ilndr_t *d, int nf)
{
    return d->ip && nf != 2 && !d->ax0bwd && d->ax0.nst >= 2;   /* every form but the natural twin (2) runs the forward chain */
}
/* THE PLANES IN PLACE (real_inplace_design.md, 2026-10-08). V is the caller's volume. One plane is
 * produced from its CCE plane at src into its real rows at dstplane (row pitch 2 hp3): the child arm
 * through the IN-PLACE 2D c2r child, built at the volume's pitch (2026-12-03: the out-of-place
 * child's tight plane and its row copy were the in-place planes' cost, research 2026-11-30 Cause 2)
 * -- on the plane itself, or from the position holding the plane into its own through the internal
 * execute (the in-place plan run from one plane into another, the source consumed; the public door
 * takes one buffer for an in-place plan); the pay-once arm's axis-1 stages in place on the source
 * and its rows landing directly -- or, when the plane lies at its own position (src == dstplane),
 * its axis-1 stages out of the volume into the buffer pb (the rows permute inside the plane) and its
 * rows from there.
 * Where axis 0 left the planes permuted (the in-place form of a chain of two stages or more: position
 * q holds the CCE plane of real plane neg0[q]) the planes walk the cycles of that permutation
 * BACKWARDS through one buffer: the cycle's first plane is copied out, then every plane is produced
 * from the position that holds it (pos0, the inverse) straight into its own place. One plane copy
 * per cycle, nothing else moved. Every other in-place form lands each plane at its own position and
 * the planes run in place in even ranges, as out of place (_ilndr_c2r_planes_on). The band's planes
 * land across bands: not an in-place arm. */
static void _vfft_il_execute(vfft_plan h, vfft_dir_t dir, vfft_real *sre, vfft_real *sim, vfft_real *dre,
                             vfft_real *dim);   /* il/il_execute.h, later in this unit */
static void _ilndr_c2r_plane_out_w(const vfft_ilndr_t *d, struct vfft_plan_s *cb, double *pb, int arm,
                                   double *src, double *dstplane)
{
    if (arm == 2)
    {   /* pay-once: the plain axis-1 chain on the source (out of it into pb when the plane lands on itself),
         * the backward rows to their natural rows */
        const vfft_ilcol_t *a = &d->ax1;
        double *pl = (src == dstplane) ? pb : src;
        _il2d_col_stages(src, pl, d->N[1], (size_t)d->hp3, 0, a->nst, a->R, a->L, a->f, a->tf, 0);
        _ilndr_rows_bwd_payonce(d, cb, pl, dstplane);
        return;
    }
    if (src == dstplane)
        _vfft_exec6((vfft_plan)cb, VFFT_BACKWARD, src, NULL, src, NULL);
    else   /* the walk: the source position is consumed (its columns may land on it) */
        _vfft_il_execute((vfft_plan)cb, VFFT_BACKWARD, src, NULL, dstplane, NULL);
}
/* one cycle of the position permutation, walked backwards from its first position q0 through the
 * buffer pb: every plane of the cycle produced from the position holding it into its own place */
static void _ilndr_c2r_cycle_w(const vfft_ilndr_t *d, struct vfft_plan_s *cb, double *pb, int arm,
                               double *V, int q0)
{
    const size_t pn = 2 * d->plane;
    double *tmp = pb;
    int cur = q0;   /* the plane being produced */
    memcpy(tmp, V + (size_t)q0 * pn, pn * sizeof(double));   /* the cycle's first position, consumed last */
    for (;;)
    {
        const int pred = d->pos0[cur];   /* the position holding real plane cur */
        if (pred == q0)
        {
            _ilndr_c2r_plane_out_w(d, cb, pb, arm, tmp, V + (size_t)cur * pn);
            break;
        }
        _ilndr_c2r_plane_out_w(d, cb, pb, arm, V + (size_t)pred * pn, V + (size_t)cur * pn);
        cur = pred;
    }
}
/* the serial walk: every cycle on the primary child and the plan's buffers */
static void _ilndr_c2r_planes_ip(const vfft_ilndr_t *d, double *V)
{
    int i;
    for (i = 0; i < d->ncyc; i++)
        _ilndr_c2r_cycle_w(d, d->cb, d->pbuf, d->arm, V, d->cycs[i]);
}
/* THE THREADED WALK CUTS THE CYCLES (2026-10-08). The cycle deal left most workers idle (the
 * cycles are few and long: N1 = 16 under chain 4.4 has one of 10 planes). The walk sequence S --
 * every cycle from its start, S[i+1] = pos0[S[i]]: plane S[i] is produced from position S[i+1]
 * into position S[i], the cycle's last plane from its first position -- is cut into PIECES of at
 * most ceil(N1/T) planes, dealt to the workers. Phase A: every piece's first plane is copied into
 * the piece's own buffer (position S[a] is overwritten first thing by its piece, while the
 * previous piece's last plane still needs it). Barrier. Phase B: every piece in order, its last
 * plane produced from the NEXT piece's copy (cyclic within the cycle). The same production per
 * plane as the serial walk: MT == ST bitwise. One copy per piece, at most T + cycles. */
static void _ilndr_c2r_copies_w(const vfft_ilndr_t *d, int tid, double *V)
{
    const size_t pn = 2 * d->plane;
    int p;
    for (p = 0; p < d->npc; p++)
        if (d->pc_w[p] == tid)
            memcpy(d->pcb[p], V + (size_t)d->seq[d->pc_a[p]] * pn, pn * sizeof(double));
}
static void _ilndr_c2r_pieces_w(const vfft_ilndr_t *d, struct vfft_plan_s *cb, int tid, int arm, double *V)
{
    double *pb = tid > 0 ? (d->pbw ? d->pbw[tid - 1] : NULL) : d->pbuf;   /* the walk's sources are other positions */
    const size_t pn = 2 * d->plane;
    int p, i;
    for (p = 0; p < d->npc; p++)
    {
        if (d->pc_w[p] != tid)
            continue;
        for (i = d->pc_a[p]; i < d->pc_a[p] + d->pc_n[p]; i++)
        {
            const int cur = d->seq[i];
            double *src = (i == d->pc_a[p] + d->pc_n[p] - 1) ? d->pcb[d->pc_next[p]] : V + (size_t)d->seq[i + 1] * pn;
            _ilndr_c2r_plane_out_w(d, cb, pb, arm, src, V + (size_t)cur * pn);
        }
    }
}
/* the pieces for T workers: at most ceil(N1/T) planes each, every cycle cut into equal pieces,
 * dealt to the least-loaded worker; 0 = more pieces than buffers (cannot engage) */
static int _ilndr_pieces_deal(const vfft_ilndr_t *d, int T)
{
    long load[THREAD_POOL_MAX_DISPATCH];
    const int N1 = d->N[0];
    const int cap = (N1 + T - 1) / T > 0 ? (N1 + T - 1) / T : 1;
    int i, j, t, npc = 0;
    for (t = 0; t < T; t++)
        load[t] = 0;
    for (i = 0; i < d->ncyc; i++)
    {
        const int L = d->cycl[i], k = (L + cap - 1) / cap, first = npc;
        if (npc + k > d->npc_max)
            return 0;
        for (j = 0; j < k; j++)
        {
            const int a = d->cyc0[i] + (int)((long)L * j / k), b = d->cyc0[i] + (int)((long)L * (j + 1) / k);
            int best = 0;
            d->pc_a[npc] = a;
            d->pc_n[npc] = b - a;
            d->pc_next[npc] = (j + 1 < k) ? npc + 1 : first;
            for (t = 1; t < T; t++)
                if (load[t] < load[best])
                    best = t;
            d->pc_w[npc] = best;
            load[best] += b - a;
            npc++;
        }
    }
    *(int *)&d->npc = npc;   /* the deal is the execute's; the struct is const to the walk */
    return npc > 0;
}
/* the cycles of neg0 at create: their starts and lengths, longest first; the walk sequence S */
static int _ilndr_cycles(vfft_ilndr_t *d)
{
    const int N1 = d->N[0];
    int q0, n = 0, i, j, k = 0;
    d->cycs = (int *)malloc((size_t)N1 * sizeof(int));
    d->cycl = (int *)malloc((size_t)N1 * sizeof(int));
    d->seq = (int *)malloc((size_t)N1 * sizeof(int));
    d->cyc0 = (int *)malloc((size_t)N1 * sizeof(int));
    if (!d->cycs || !d->cycl || !d->seq || !d->cyc0 || !d->vis)
        return 0;
    memset(d->vis, 0, (size_t)N1);
    for (q0 = 0; q0 < N1; q0++)
    {
        int cur = q0, len = 0;
        if (d->vis[q0])
            continue;
        while (!d->vis[cur])
        {
            d->vis[cur] = 1;
            len++;
            cur = d->pos0[cur];
        }
        d->cycs[n] = q0;
        d->cycl[n] = len;
        n++;
    }
    for (i = 1; i < n; i++)   /* longest first: the deal below balances the workers */
    {
        const int s = d->cycs[i], l = d->cycl[i];
        for (j = i; j > 0 && d->cycl[j - 1] < l; j--)
        {
            d->cycs[j] = d->cycs[j - 1];
            d->cycl[j] = d->cycl[j - 1];
        }
        d->cycs[j] = s;
        d->cycl[j] = l;
    }
    d->ncyc = n;
    for (i = 0; i < n; i++)
    {   /* S: cycle i from its start, position after position */
        int cur = d->cycs[i];
        d->cyc0[i] = k;
        for (j = 0; j < d->cycl[i]; j++)
        {
            d->seq[k++] = cur;
            cur = d->pos0[cur];
        }
    }
    return k == N1;
}
/* THE c2r SERIAL WALK: CCE volume z -> real cube y. Axis 0 is the forward chain on the natural
 * input (stage 0 out of place into V, or in place under destroy), then the planes; in place the
 * strips land natural (neg0) and a one-stage chain runs its backward kernel (_ilndr_c2r_walks) */
static void _ilndr_execute_c2r(const vfft_ilndr_t *d, const double *z, double *y)
{
    const vfft_ilcol_t *a = &d->ax0;
    double *V = d->destroy ? (double *)z : d->V;
    double t0 = d->prof ? vfft_now_ns() : 0.0, t1;
    if (d->arm == 3)
    {   /* the band: the wide prefix z -> V, then per band the suffix and the band's planes */
        int q0;
        if (d->prof) { _ilndr_prof.planes = 0.0; _ilndr_prof.axis0 = 0.0; }
        if (d->cut > 0)
            _il2d_col_stages(z, V, d->N[0], d->plane, 0, d->cut, a->R, a->L, a->f, a->tf, 0);
        if (d->prof) { t1 = vfft_now_ns(); _ilndr_prof.axis0 += t1 - t0; t0 = t1; }
        for (q0 = 0; q0 < d->N[0]; q0 += d->wl)
        {
            double *band = V + 2 * (size_t)q0 * d->plane;
            const double *from = d->cut > 0 ? band : z + 2 * (size_t)q0 * d->plane;
            if (d->cut < a->nst)
                _il2d_col_stages(from, band, d->wl, d->plane, d->cut, a->nst, a->R, a->L, a->f, a->tf, 0);
            if (d->prof) { t1 = vfft_now_ns(); _ilndr_prof.axis0 += t1 - t0; t0 = t1; }
            _ilndr_c2r_planes(d, V, y, q0, q0 + d->wl);
            if (d->prof) { t1 = vfft_now_ns(); _ilndr_prof.planes += t1 - t0; t0 = t1; }
        }
        if (d->prof) _ilndr_prof_print(d);
        return;
    }
    if (d->ax0bwd)
        _il2d_col_exec(a, z, V, 1);   /* the Bluestein / turned axis: its own backward pass, natural out */
    else if (d->nf == 2)
        _ilndr_axis0_strips(d, z, V, d->ip ? d->neg0 : NULL);   /* in place each row to its own plane */
    else if (d->ip && a->nst == 1)
        _il2d_col_stages(V, V, d->N[0], d->plane, 0, 1, a->R, a->L, a->b, a->tb, 1);   /* in place: the backward kernel */
    else
        _il2d_col_stages(z, V, d->N[0], d->plane, 0, a->nst, a->R, a->L, a->f, a->tf, 0);
    if (d->prof) { t1 = vfft_now_ns(); _ilndr_prof.axis0 = t1 - t0; t0 = t1; }
    if (_ilndr_c2r_walks(d, d->nf))
        _ilndr_c2r_planes_ip(d, V);   /* the planes left permuted: the walk to their positions */
    else
        _ilndr_c2r_planes(d, V, y, 0, d->N[0]);
    if (d->prof) { _ilndr_prof.planes = vfft_now_ns() - t0; _ilndr_prof_print(d); }
}
/* ═══ THE THREADED WALKS (phase 3): pure loop restrictions of the serial walks, so MT == ST bitwise.
 * r2c: workers take disjoint PLANE RANGES (the structure on their clone), then disjoint ROW-BLOCK
 * ranges of the virtual row for axis 0 (a block = hp3 columns, so the pay-once leaf's permuted writes
 * stay in rows nobody else writes) or, under the stage-wise form (nf = 3), one fork-join per stage over
 * disjoint lane-column ranges of the stage's groups; c2r: disjoint column ranges for axis 0's forward chain, then
 * plane ranges (in place the pieces of the walk where axis 0 left the planes permuted); the c2r band arm: the prefix by column ranges, then disjoint BANDS (the suffix and
 * the band's planes on the worker's clone). Worker t > 0 runs the child's clone cw[t-1] and its
 * own strip scratch. ══════════════════════════════════════════════════════════════════════════ */
typedef struct { const vfft_ilndr_t *d; const double *in; double *out; double *y; int mode, tid, nt, arm, nf, st; size_t lo, hi; } _ilndr_mt_arg;
static void _ilndr_mt_tramp(void *v)
{
    _ilndr_mt_arg *a = (_ilndr_mt_arg *)v;
    const vfft_ilndr_t *d = a->d;
    const vfft_ilcol_t *c = &d->ax0;
    struct vfft_plan_s *cf = a->tid > 0 ? d->cw[a->tid - 1] : (d->c2r ? d->cb : d->cf);
    double *sscr = a->tid > 0 ? (d->sscrw ? d->sscrw[a->tid - 1] : NULL) : d->sscr;   /* no strips (a Bluestein / turned axis 0): none */
    const size_t hp3 = (size_t)d->hp3;
    switch (a->mode)
    {
    case 0: /* r2c planes [lo, hi) on this worker's clone */
        if (a->arm == 2)
            _ilndr_planes_payonce_range(d, cf, a->in, a->out, (int)a->lo, (int)a->hi);
        else
            _ilndr_planes_child_range(d, cf, a->in, a->out, (int)a->lo, (int)a->hi);
        break;
    case 1: /* r2c axis 0 over the row blocks [lo, hi): in = the planes' volume (z or V), out = z */
        if (a->arm == 2)
        {
            if (a->nf == 2)
                _ilndr_axis0_strips_blocks_range(d, sscr, a->in, a->out, (int)a->lo, (int)a->hi);
            else
                _ilndr_axis0_leafoop_range(d, (double *)a->in, a->out, (int)a->lo, (int)a->hi);
        }
        else if (a->nf == 2)
            _ilndr_axis0_strips_range(d, sscr, a->in, a->out, d->nat0, a->lo * hp3, a->hi * hp3);
        else   /* the one-stage kernel in place by column range (the natural pass never threads) */
            _il2d_col_pass_range(a->out, a->out, d->N[0], d->plane, a->lo * hp3, a->hi * hp3,
                                 c->nst, c->R, c->L, c->f, c->tf, 0);
        break;
    case 8: /* r2c axis 0 by STAGE (nf = 3): stage st over the lane-columns [lo, hi) of its groups; in = V, out = z */
        _ilndr_axis0_stage_range(d, (double *)a->in, a->out, a->st, a->lo, a->hi);
        break;
    case 2: /* c2r axis 0: the forward chain over the columns [lo, hi), z -> V (or in place); in place the strips
             * land each row on its own plane and a one-stage chain runs its backward kernel */
        if (a->nf == 2)
            _ilndr_axis0_strips_range(d, sscr, a->in, a->out, d->ip ? d->neg0 : NULL, a->lo, a->hi);
        else if (d->ip && c->nst == 1)
            _il2d_col_pass_range(a->in, a->out, d->N[0], d->plane, a->lo, a->hi,
                                 1, c->R, c->L, c->b, c->tb, 1);
        else
            _il2d_col_pass_range(a->in, a->out, d->N[0], d->plane, a->lo, a->hi,
                                 c->nst, c->R, c->L, c->f, c->tf, 0);
        break;
    case 3: /* c2r planes [lo, hi) from V on this worker's clone (in place the pay-once through its axis-1 plane) */
    {
        double *pb = a->tid > 0 ? (d->pbw ? d->pbw[a->tid - 1] : NULL) : d->pbuf;
        _ilndr_c2r_planes_on(d, cf, pb, a->arm, (double *)a->in, a->out, (int)a->lo, (int)a->hi);
        break;
    }
    case 6: /* c2r in place: this worker's pieces of the walk sequence on its clone and buffers */
        _ilndr_c2r_pieces_w(d, cf, a->tid, a->arm, a->out);
        break;
    case 7: /* c2r in place, before the pieces: this worker's pieces' first planes copied out */
        _ilndr_c2r_copies_w(d, a->tid, a->out);
        break;
    case 4: /* the c2r band's prefix over the columns [lo, hi), z -> V */
        _il2d_col_stages2(a->in + 2 * a->lo, a->out + 2 * a->lo, d->N[0], d->plane, a->hi - a->lo,
                          0, d->mtcut, c->R, c->L, c->f, c->tf, 0);
        break;
    case 5: /* the c2r bands [lo, hi): the suffix in place on V, then the band's planes on the clone */
    {
        const int wl = d->mtwl, cut = d->mtcut;
        size_t b;
        for (b = a->lo; b < a->hi; b++)
        {
            const int q0 = (int)b * wl;
            double *band = a->out + 2 * (size_t)q0 * d->plane;   /* out = V here; in = z */
            const double *from = cut > 0 ? band : a->in + 2 * (size_t)q0 * d->plane;
            if (cut < c->nst)
                _il2d_col_stages(from, band, wl, d->plane, cut, c->nst, c->R, c->L, c->f, c->tf, 0);
            _ilndr_c2r_planes_on(d, cf, NULL, 1, a->out, a->y, q0, q0 + wl);   /* out = V, y = the real cube (out of place) */
        }
        break;
    }
    default:
        break;
    }
}
/* one phase across T workers (the caller is tid 0): units split evenly; y = the real output the
 * band mode writes (NULL elsewhere) */
static void _ilndr_mt_phase(const vfft_ilndr_t *d, const double *in, double *out, double *y, int mode, int arm, int nf,
                            size_t units, int T)
{
    _ilndr_mt_arg a[THREAD_POOL_MAX_DISPATCH];
    int t;
    for (t = 0; t < T; t++)
    {
        a[t].d = d; a[t].in = in; a[t].out = out; a[t].y = y; a[t].mode = mode; a[t].tid = t; a[t].nt = T;
        a[t].arm = arm; a[t].nf = nf; a[t].st = 0;
        a[t].lo = units * (size_t)t / (size_t)T;
        a[t].hi = units * (size_t)(t + 1) / (size_t)T;
    }
    thread_pool_run(T, _ilndr_mt_tramp, a, sizeof a[0]);
}
/* one stage of the stage-wise pass (nf = 3) across T workers (the caller is tid 0): the stage's N1/R groups
 * x P lane-columns as one flat range cut evenly, the team no wider than the range */
static void _ilndr_mt_stage(const vfft_ilndr_t *d, double *V, double *z, int s, int T)
{
    _ilndr_mt_arg a[THREAD_POOL_MAX_DISPATCH];
    const size_t units = (size_t)(d->N[0] / d->ax0.R[s]) * d->plane;
    int t;
    if ((size_t)T > units)
        T = (int)units;
    for (t = 0; t < T; t++)
    {
        a[t].d = d; a[t].in = V; a[t].out = z; a[t].y = NULL; a[t].mode = 8; a[t].tid = t; a[t].nt = T;
        a[t].arm = 2; a[t].nf = 3; a[t].st = s;
        a[t].lo = units * (size_t)t / (size_t)T;
        a[t].hi = units * (size_t)(t + 1) / (size_t)T;
    }
    thread_pool_run(T, _ilndr_mt_tramp, a, sizeof a[0]);
}
/* the plane team at the dispatch's T: the raced width, never above min(N1, T); the half team the
 * race adds where some full-team worker would hold a single plane (the c2c tier's rule) */
static int _ilndr_plane_team(const vfft_ilndr_t *d, int T)
{
    const int Tp = d->N[0] < T ? d->N[0] : T;
    return (d->ptw > 0 && d->ptw < Tp) ? d->ptw : Tp;
}
static int _ilndr_half_team(const vfft_ilndr_t *d, int T)
{
    const int Tp = d->N[0] < T ? d->N[0] : T;
    return (Tp >= 4 && d->N[0] < 2 * Tp) ? Tp / 2 : 0;
}
/* the whole transform at the pool's T under the threaded verdict (mts, mtf, mtwl); 0 = cannot engage */
static int _ilndr_execute_mt(const vfft_ilndr_t *d, const double *in, double *out)
{
    const int T = thread_pool_workers_for(d->mt_t);
    const int arm = d->mts, nf = d->mtf;
    const size_t N2 = (size_t)d->N[1], P = d->plane;
    double t0 = 0.0, t1;   /* the profile's clock (d->prof): each phase's wall time around its fork-join */
    if (T < 2 || d->mt != 2 || d->ncw < T - 1)
        return 0;
    if (nf == 2 && d->nsscrw < T - 1)
        return 0;
    if (!d->c2r)
    {
        const int Tp = _ilndr_plane_team(d, T), Tb = N2 < (size_t)T ? (int)N2 : T;
        double *mid = arm == 2 ? d->V : out;
        if (arm == 1 && nf == 1 && d->ax0n_on)
            return 0;   /* the natural pass through the cube scratch does not thread */
        if (arm == 2 && !d->V)
            return 0;
        if (nf == 3 && (arm != 2 || d->ax0.nst < 2 || d->ax0.rd0))
            return 0;   /* the stage-wise pass is the pay-once twin's, over a kernel chain of two stages or more */
        if (d->prof) t0 = vfft_now_ns();
        _ilndr_mt_phase(d, in, mid, NULL, 0, arm, nf, (size_t)d->N[0], Tp);
        if (d->prof) { t1 = vfft_now_ns(); _ilndr_prof.planes = t1 - t0; t0 = t1; }
        if (d->ax0.blu || d->ax0.tpc)
        {   /* a Bluestein or turned axis 0 (arm 1 in place): the descriptor's own threaded pass by lanes from the
             * caller, each worker its lanes (the turned pass through its clone), else serial */
            if (!_il2d_cols_mt_desc(&d->ax0, d->N[0], out, out, 0, T, NULL, -1))
                _il2d_col_exec(&d->ax0, out, out, 0);
        }
        else if (nf == 3)
        {   /* one fork-join per stage, every stage over the whole team */
            double ts = t0;
            int s;
            for (s = 0; s < d->ax0.nst; s++)
            {
                _ilndr_mt_stage(d, mid, out, s, T);
                if (d->prof) { t1 = vfft_now_ns(); _ilndr_prof.st[s] = t1 - ts; ts = t1; }
            }
        }
        else
            _ilndr_mt_phase(d, mid, out, NULL, 1, arm, nf, N2, Tb);
        if (d->prof) { _ilndr_prof.axis0 = vfft_now_ns() - t0; _ilndr_prof_print_mt(d, T, Tp, nf == 3 ? T : Tb); }
    }
    else
    {
        double *V = d->destroy ? (double *)in : d->V;
        const int Ts = P < (size_t)T ? (int)P : T, Tp = _ilndr_plane_team(d, T);
        const int walks = _ilndr_c2r_walks(d, nf);
        if (d->ip && (arm == 3 || (arm != 2 && !d->cbip) || (arm == 2 && !walks && d->npbw < Tp - 1) ||
                      (walks && d->ncyc < 1)))
            return 0;   /* in place: the band is not an arm; the child arm runs the in-place child (an out-of-place one
                         * serves the pay-once arm alone); a pay-once worker landing planes on themselves needs its
                         * axis-1 plane */
        if (arm == 3)
        {
            const int nb = d->mtwl > 0 ? d->N[0] / d->mtwl : 0;
            const int Tb = nb < T ? nb : T;
            if (nb < 2)
                return 0;
            if (d->prof) { t0 = vfft_now_ns(); _ilndr_prof.axis0 = 0.0; }
            if (d->mtcut > 0)
                _ilndr_mt_phase(d, in, V, NULL, 4, arm, nf, P, Ts);
            if (d->prof) { t1 = vfft_now_ns(); _ilndr_prof.axis0 = t1 - t0; t0 = t1; }
            _ilndr_mt_phase(d, in, V, out, 5, arm, nf, (size_t)nb, Tb);
            if (d->prof) { _ilndr_prof.planes = vfft_now_ns() - t0; _ilndr_prof_print_mt(d, T, Tb, Ts); }
        }
        else
        {
            if (walks && !_ilndr_pieces_deal(d, Tp))
                return 0;   /* more pieces than buffers: serial -- decided before any phase touches the volume */
            if (d->prof) t0 = vfft_now_ns();
            if (d->ax0bwd)
            {   /* the Bluestein / turned axis's backward pass: the descriptor's own threaded pass by lanes from the
                 * caller, else serial */
                if (!_il2d_cols_mt_desc(&d->ax0, d->N[0], in, V, 1, T, NULL, -1))
                    _il2d_col_exec(&d->ax0, in, V, 1);
            }
            else
                _ilndr_mt_phase(d, in, V, NULL, 2, arm, nf, P, Ts);
            if (d->prof) { t1 = vfft_now_ns(); _ilndr_prof.axis0 = t1 - t0; t0 = t1; }
            if (walks)
            {   /* the planes by PIECES of the walk sequence: the copies, the barrier, the walk */
                _ilndr_mt_phase(d, V, V, NULL, 7, arm, nf, (size_t)d->npc, Tp);
                _ilndr_mt_phase(d, V, V, NULL, 6, arm, nf, (size_t)d->npc, Tp);
            }
            else   /* in place every plane at its own position: even plane ranges, as out of place */
                _ilndr_mt_phase(d, V, out, NULL, 3, arm, nf, (size_t)d->N[0], Tp);
            if (d->prof) { _ilndr_prof.planes = vfft_now_ns() - t0; _ilndr_prof_print_mt(d, T, Tp, d->ax0bwd ? 1 : Ts); }
        }
    }
    _vfft_ilnd_mt_count++;   /* engagement: the c2c tier's counter, vfft_ilnd_mt_passes() */
    return 1;
}
/* ═══ THE COOPERATIVE EXECUTE (the volume queue's GROUPS arm, il/rank2/plane_queue.h, 2026-10-19): the
 * threaded walk above run by G members that are ALREADY pool threads -- one group of the K the queue
 * dispatches in one pool run -- so no member may ask the pool for anything. The same phase sequence as
 * _ilndr_execute_mt at T = G, the same partition (_ilndr_mt_tramp's bodies over the same [lo, hi), so the
 * output is bitwise the threaded walk's and the serial walk's), with each fork-join replaced by every
 * member's wait on the group's barrier; a member beyond a phase's team holds nothing and waits. Whether
 * the plan can run this way is decided ONCE at create (_ilndr_group_ok): inside the run no member can
 * fall back alone. The profile hook and the c2c tier's counter are the fork-join's (one static each):
 * the groups arm counts in the queue's own counter, vfft_pq_grp_passes(). ═══════════════════════════ */
static void _ilndr_group_sync(_vfft_grp_barrier_t *bar, int *sense)
{
    _thread_pool_barrier_wait(&bar->b, *sense);
    *sense = 1 - *sense;
#if defined(_MSC_VER)
    _ReadWriteBarrier();
#else
    __asm__ __volatile__("" ::: "memory");   /* the phase's loads stay behind the wait (x86 orders the rest) */
#endif
}
/* this member's share of one phase: the units split as _ilndr_mt_phase splits them over the phase's team Tt */
static void _ilndr_group_phase(const vfft_ilndr_t *d, const double *in, double *out, double *y, int mode, int arm, int nf,
                               size_t units, int Tt, int member)
{
    _ilndr_mt_arg a;
    if (member >= Tt)
        return;
    a.d = d; a.in = in; a.out = out; a.y = y; a.mode = mode; a.tid = member; a.nt = Tt; a.arm = arm; a.nf = nf; a.st = 0;
    a.lo = units * (size_t)member / (size_t)Tt;
    a.hi = units * (size_t)(member + 1) / (size_t)Tt;
    _ilndr_mt_tramp(&a);
}
/* this member's share of one stage of the stage-wise pass: the flat range cut as _ilndr_mt_stage cuts it */
static void _ilndr_group_stage(const vfft_ilndr_t *d, double *V, double *z, int s, int G, int member)
{
    _ilndr_mt_arg a;
    const size_t units = (size_t)(d->N[0] / d->ax0.R[s]) * d->plane;
    const int Tt = (size_t)G > units ? (int)units : G;
    if (member >= Tt)
        return;
    a.d = d; a.in = V; a.out = z; a.y = NULL; a.mode = 8; a.tid = member; a.nt = Tt; a.arm = 2; a.nf = 3; a.st = s;
    a.lo = units * (size_t)member / (size_t)Tt;
    a.hi = units * (size_t)(member + 1) / (size_t)Tt;
    _ilndr_mt_tramp(&a);
}
/* this member's share of a Bluestein or turned axis 0 (the members are pool threads: no dispatch): the turned pass
 * cut at four-lane boundaries through the member's clone (_il2d_tpc_cols_range_w), the Bluestein windows by lane
 * range as the descriptor's threaded pass cuts them over G (_il2d_cols_mt_desc) */
static void _ilndr_group_axis0(const vfft_ilndr_t *d, const double *in, double *out, int rev, int G, int member)
{
    const vfft_ilcol_t *c = &d->ax0;
    const size_t rn = c->rn;
    size_t lo, hi;
    if (c->tpc)
    {
        const int Tt = (size_t)G > rn / 4 ? (int)(rn / 4) : G;
        if (member >= Tt)
            return;
        lo = (rn * (size_t)member / (size_t)Tt) & ~(size_t)3;
        hi = (member == Tt - 1) ? rn : (rn * (size_t)(member + 1) / (size_t)Tt) & ~(size_t)3;
        if (lo < hi)
            _il2d_tpc_cols_range_w(c, member, in, out, rn, lo, hi, rev);
        return;
    }
    {
        const int Tt = rn < (size_t)G ? (int)rn : G;
        if (member >= Tt)
            return;
        lo = rn * (size_t)member / (size_t)Tt;
        hi = rn * (size_t)(member + 1) / (size_t)Tt;
        _il2d_blu_cols_range(in, out, d->N[0], rn, lo, hi, c->blu, c->nst, c->R, c->L, c->f, c->b, c->tf, c->tb,
                             rev ? c->bluchb : c->bluchf, rev ? c->blukb : c->blukf, c->bluscr);
    }
}
/* whether the plan (created at G threads) can run as one group of G members: _ilndr_execute_mt's engage
 * tests at T = G, and two the cooperative form cannot serve -- the in-place c2r walk (its pieces are dealt
 * per execute by mutating the descriptor), and a column plan carrying a Rader stage (il_rader_stage.h
 * indexes its scratch by the POOL slot and folds a slot past its count to 0: two members of one group
 * would share it). A serial verdict at G (mt != 2) is the queue's case, not a group. */
static int _ilndr_group_ok(const vfft_ilndr_t *d, int G)
{
    if (!d || G < 2 || d->mt != 2 || d->mt_t != G || d->ncw < G - 1)
        return 0;
    if (d->mtf == 2 && d->nsscrw < G - 1)
        return 0;
    if (d->ax0.rd0 || (d->mts == 2 && d->ax1_on && d->ax1.rd0))
        return 0;
    if (d->ax0.tpc && (d->ax0.tpcw_n < G - 1 || !d->ax0.tpcplan))
        return 0;   /* the turned axis's members each need a plan of their own (_ilndr_group_axis0) */
    if (!d->c2r)
    {
        if (d->mts == 1 && d->mtf == 1 && d->ax0n_on)
            return 0;
        if (d->mtf == 3 && (d->mts != 2 || d->ax0.nst < 2))
            return 0;   /* the stage-wise pass (its cooperative form below): the pay-once twin's, two stages or more */
        return d->mts != 2 || d->V != NULL;
    }
    if (d->ip)
        return 0;
    if (d->mts == 3)
        return d->mtwl > 0 && d->N[0] / d->mtwl >= 2;
    return 1;
}
static void _ilndr_execute_group(const vfft_ilndr_t *d, const double *in, double *out, int member, int G,
                                 _vfft_grp_barrier_t *bar)
{
    const int arm = d->mts, nf = d->mtf;
    const size_t N2 = (size_t)d->N[1], P = d->plane;
    int sense = 0;
    if (!d->c2r)
    {
        const int Tp = _ilndr_plane_team(d, G), Tb = N2 < (size_t)G ? (int)N2 : G;
        double *mid = arm == 2 ? d->V : out;
        _ilndr_group_phase(d, in, mid, NULL, 0, arm, nf, (size_t)d->N[0], Tp, member);
        _ilndr_group_sync(bar, &sense);
        if (d->ax0.blu || d->ax0.tpc)
            _ilndr_group_axis0(d, out, out, 0, G, member);   /* a Bluestein or turned axis 0 by lanes */
        else if (nf == 3)
        {   /* the stage-wise pass: a wait on the group's barrier between the stages, as the fork-joins above */
            int s;
            for (s = 0; s < d->ax0.nst; s++)
            {
                if (s)
                    _ilndr_group_sync(bar, &sense);
                _ilndr_group_stage(d, mid, out, s, G, member);
            }
        }
        else
            _ilndr_group_phase(d, mid, out, NULL, 1, arm, nf, N2, Tb, member);
    }
    else
    {
        double *V = d->destroy ? (double *)in : d->V;
        const int Ts = P < (size_t)G ? (int)P : G, Tp = _ilndr_plane_team(d, G);
        if (arm == 3)
        {
            const int nb = d->N[0] / d->mtwl, Tb = nb < G ? nb : G;
            if (d->mtcut > 0)
            {
                _ilndr_group_phase(d, in, V, NULL, 4, arm, nf, P, Ts, member);
                _ilndr_group_sync(bar, &sense);
            }
            _ilndr_group_phase(d, in, V, out, 5, arm, nf, (size_t)nb, Tb, member);
        }
        else
        {
            if (d->ax0bwd)
                _ilndr_group_axis0(d, in, V, 1, G, member);   /* the Bluestein / turned axis's backward pass by lanes */
            else
                _ilndr_group_phase(d, in, V, NULL, 2, arm, nf, P, Ts, member);
            _ilndr_group_sync(bar, &sense);
            _ilndr_group_phase(d, V, out, NULL, 3, arm, nf, (size_t)d->N[0], Tp, member);
        }
    }
}
static void vfft_ilndr_execute(const vfft_ilndr_t *d, vfft_dir_t dir, const double *sre, double *dre)
{
    (void)dir;   /* the plan's direction is its transform's */
    if (d->mt == 2 && d->mt_t > 1 && _ilndr_execute_mt(d, sre, dre))
        return;
    if (d->c2r)
        _ilndr_execute_c2r(d, sre, dre);
    else
        _ilndr_execute_r2c(d, sre, dre);
}

/* ═══ destroy ══════════════════════════════════════════════════════════ */
static void vfft_ilndr_destroy(vfft_ilndr_t *d)
{
    if (!d)
        return;
    if (d->cf)
        vfft_destroy((vfft_plan)d->cf);
    if (d->cb)
        vfft_destroy((vfft_plan)d->cb);
    vfft_child_store_free(d->childS);
    _il2d_col_free(&d->ax0);
    if (d->ax0n_on)
        _il2d_col_free(&d->ax0n);
    if (d->ax1_on)
        _il2d_col_free(&d->ax1);
    free(d->nat0);
    free(d->nat1);
    free(d->neg0);
    free(d->neg1);
    free(d->pos0);
    vfft_aligned_free(d->V);
    vfft_aligned_free(d->sscr);
    vfft_aligned_free(d->pbuf);
    free(d->vis);
    free(d->cycs);
    free(d->cycl);
    free(d->seq);
    free(d->cyc0);
    free(d->pc_a);
    free(d->pc_n);
    free(d->pc_next);
    free(d->pc_w);
    if (d->pbw)
    {
        int t;
        for (t = 0; t < d->npbw; t++)
            vfft_aligned_free(d->pbw[t]);
        free(d->pbw);
    }
    if (d->pcb)
    {
        int p;
        for (p = 0; p < d->npc_max; p++)
            vfft_aligned_free(d->pcb[p]);
        free(d->pcb);
    }
    if (d->cw)
    {
        int t;
        for (t = 0; t < d->ncw; t++)
            if (d->cw[t]) vfft_destroy((vfft_plan)d->cw[t]);
        free(d->cw);
    }
    if (d->sscrw)
    {
        int t;
        for (t = 0; t < d->nsscrw; t++)
            vfft_aligned_free(d->sscrw[t]);
        free(d->sscrw);
    }
    free(d);
}

/* ═══ clones (phase 3): a 2D real child clone is equivalent to its primary iff every verdict that
 * decides output bits matches -- the row engine (by its name: kernel or engine recipe), the column
 * plan (chain, kernel pointers, natural form, leaf), the whole-plan forms (fused walk, real axis,
 * skewed plane, destroying c2r), the column-inverse plane's pitch, the odd door, and the door
 * batch's row plan (_tc_clone_equiv). Stack states are not bits. ═══════════════════════════════ */
static int _ilndr_child_equiv(const struct vfft_plan_s *a, const struct vfft_plan_s *b)
{
    const vfft_ilcol_t *x = &a->il2d_col, *y = &b->il2d_col;
    const char *why = NULL;
    char na[64], nb[64];
    int s;
    if (a->N != b->N || a->N2 != b->N2 || a->transform != b->transform) why = "shape";
    else if (a->il2d_rx_on != b->il2d_rx_on || a->il2d_rx_lm != b->il2d_rx_lm || (a->il2d_rx_eng != NULL) != (b->il2d_rx_eng != NULL)) why = "row engine";
    else if (a->il2d_oddn2 != b->il2d_oddn2) why = "odd door";
    else if (a->il2d_cx_leaf != b->il2d_cx_leaf) why = "column leaf";
    else if (x->nst != y->nst || x->nat != y->nat || x->blu != y->blu || x->tpc != y->tpc || x->colmt != y->colmt) why = "column plan";
    else if (a->il2d_cx_st != b->il2d_cx_st) why = "staged leaf";
    else if (a->il2d_tf_on != b->il2d_tf_on || a->il2d_rax_on != b->il2d_rax_on || a->il2d_rcsk_on != b->il2d_rcsk_on || a->il2d_cxd_on != b->il2d_cxd_on) why = "whole-plan form";
    else if (a->il2d_rscr_P != b->il2d_rscr_P) why = "plane pitch";
    else if (a->il2d_ip != b->il2d_ip || a->il2d_ipP != b->il2d_ipP) why = "placement";
    else
    {
        for (s = 0; s < x->nst && !why; s++)
            if (x->R[s] != y->R[s] || x->L[s] != y->L[s] || x->f[s] != y->f[s] || x->b[s] != y->b[s]) why = "chain";
        if (!why && a->il2d_rx_on)
        {
            na[0] = nb[0] = 0;
            _il2d_rowx_name(a->il2d_rx_lm, a->il2d_rx_eng, na, sizeof na);
            _il2d_rowx_name(b->il2d_rx_lm, b->il2d_rx_eng, nb, sizeof nb);
            if (strcmp(na, nb) != 0) why = "row engine recipe";
        }
        if (!why && a->il2d_row && b->il2d_row && !_tc_clone_equiv(a->il2d_row, b->il2d_row)) why = "row plan";
        if (!why && x->tpc && (!x->tpcplan || !y->tpcplan || !_tc_clone_equiv(x->tpcplan, y->tpcplan)))
            why = "turned prime pass";   /* the column's 1D plan at N1: the same recipe, or other bits */
        if (!why && (a->il2d_row != NULL) != (b->il2d_row != NULL)) why = "row plan";
    }
    if (why && getenv("VFFT_IL2D_LOG"))
        fprintf(stderr, "[ilndr] child clone %dx%d not equivalent: %s\n", a->N, a->N2, why);
    return why == NULL;
}
static void _ilndr_free_clones(vfft_ilndr_t *d)
{
    int t;
    if (d->cw)
    {
        for (t = 0; t < d->ncw; t++)
            if (d->cw[t]) vfft_destroy((vfft_plan)d->cw[t]);
        free(d->cw);
    }
    d->cw = NULL;
    d->ncw = 0;
}
/* T - 1 clones of the plane child on its own store (they replay its recipe, never bank), and the
 * workers' strip scratches; 0 = the structure cannot thread (every clone freed) */
static int _ilndr_build_clones(vfft_ilndr_t *d, const vfft_cfg_t *cfg, int T)
{
    const int n = (T > THREAD_POOL_MAX_DISPATCH ? THREAD_POOL_MAX_DISPATCH : T) - 1;
    struct vfft_plan_s *prim = d->c2r ? d->cb : d->cf;
    vfft_cfg_t cc;
    int t;
    if (n <= 0 || !prim || !d->childS)
        return 0;
    if (d->ncw >= n)
        return d->ncw;
    memset(&cc, 0, sizeof cc);
    cc.transform = cfg->transform;
    cc.placement = d->cbip ? VFFT_INPLACE : VFFT_OUTOFPLACE;   /* as the primary (its placement follows its calls) */
    cc.owned_buffers = d->cbip && d->ip == 2;                 /* door 2: the pitch, no plane (a nested create) */
    cc.rigor = cfg->rigor;
    cc.dims = 2;
    cc.n[0] = d->N[1];
    cc.n[1] = d->N[2];
    cc.howmany = 1;
    cc.order = VFI_ORDER_NATURAL;
    cc.layout = VFI_LAYOUT_IL;
    cc.nthreads = 1;
    cc.wisdom = (vfft_wisdom *)d->childS;
    cc.wisdom_write = 0;
    d->cw = (struct vfft_plan_s **)calloc((size_t)n, sizeof *d->cw);
    if (!d->cw)
        return 0;
    for (t = 0; t < n; t++)
    {
        struct vfft_plan_s *c = (struct vfft_plan_s *)_vfft_create_cfg(&cc);
        d->cw[t] = c;
        if (!c || c->nthreads > 1 || !_ilndr_child_equiv(prim, c))
        {
            _vfft_warn("ilndr MT: 2D real child clone %d %s at %dx%d -- the structure cannot thread for this plan",
                       t, c ? "route-mismatched" : "failed to create", d->N[1], d->N[2]);
            d->ncw = t + 1;
            _ilndr_free_clones(d);
            return 0;
        }
    }
    d->ncw = n;
    if (d->c2r && d->ip && d->ax1_on && d->npbw < n)
    {   /* the workers' axis-1 planes (the pay-once arm landing planes on themselves) */
        d->pbw = (double **)calloc((size_t)n, sizeof *d->pbw);
        if (d->pbw)
            for (t = 0; t < n; t++)
            {
                d->pbw[t] = (double *)vfft_aligned_alloc((2 * d->plane + 8) * sizeof(double));
                if (!d->pbw[t]) break;
                d->npbw = t + 1;
            }
    }
    if (d->c2r && d->ip && !d->pcb && !d->ax0bwd && d->ax0.nst >= 2)
    {   /* the pieces' first-plane copies: at most T + cycles pieces (every cycle cut into pieces of
         * ceil(N1/T) planes), and the piece tables -- for a forward chain of two stages or more only,
         * the one axis 0 that can leave the planes permuted (_ilndr_c2r_walks) */
        const int m = d->ncyc + n + 1;
        int p;
        d->pcb = (double **)calloc((size_t)m, sizeof *d->pcb);
        d->pc_a = (int *)malloc((size_t)m * sizeof(int));
        d->pc_n = (int *)malloc((size_t)m * sizeof(int));
        d->pc_next = (int *)malloc((size_t)m * sizeof(int));
        d->pc_w = (int *)malloc((size_t)m * sizeof(int));
        if (d->pcb && d->pc_a && d->pc_n && d->pc_next && d->pc_w)
            for (p = 0; p < m; p++)
            {
                d->pcb[p] = (double *)vfft_aligned_alloc((2 * d->plane + 8) * sizeof(double));
                if (!d->pcb[p]) break;
                d->npc_max = p + 1;
            }
    }
    if (d->sscr && d->nsscrw < n)
    {
        d->sscrw = (double **)calloc((size_t)n, sizeof *d->sscrw);
        if (d->sscrw)
            for (t = 0; t < n; t++)
            {
                d->sscrw[t] = (double *)vfft_aligned_alloc((2 * (size_t)d->N[0] * (size_t)d->nsw + 8) * sizeof(double));
                if (!d->sscrw[t]) break;
                d->nsscrw = t + 1;
            }
    }
    return n;
}

/* ═══ wisdom: the 2D-shard borrow (owner 2026-10-07) ═══════════════════
 * The child store is seeded from the parent row's plane_ tokens; when the row
 * carries none, from the 2D shard's real row of (N2, N3) at the plan's T — the
 * row's payload tokens copied whole (its own children ride on it), banked into
 * the private store as a seed (not raced). The 2D shard is never written. */
static void _ilndr_borrow_2d(struct vfft_wisdom_s *W, struct vfft_wisdom_s *S, int N2, int N3, int T, int ip)
{
    vw2_ilcol_key_t ck;
    vw2_key_t k;
    const vw2_rec_t *row;
    vw2_rec_t r;
    int i, ok = 1;
    if (!W || !S)
        return;
    memset(&ck, 0, sizeof ck);
    ck.rank = 2; ck.n0 = N2; ck.n1 = N3; ck.n2 = 0; ck.ord = VW2_ORD_NAT; ck.axis = 0; ck.real = 1; ck.nthreads = T;
    ck.ip = ip;   /* the borrow holds within a placement: an in-place plane child reads the 2D shard's pl=ip row */
    vw2__ilcol_key(&ck, &k);
    row = vw2_lookup(&W->vw2, &k);
    if (!row)
    {
        if (getenv("VFFT_IL2D_LOG"))
        {
            char kb[256];
            vw2__key_format(&k, kb, sizeof kb);
            fprintf(stderr, "[ilndr] no 2D row to borrow for the plane cell %dx%d (looked for %s)\n", N2, N3, kb);
        }
        return;
    }
    memset(&r, 0, sizeof r);
    r.key = row->key;
    for (i = 0; i < row->ntok && ok; i++)
        if (row->tok[i].sect == 1 && vw2_rec_set(&r, 1, row->tok[i].name, row->tok[i].val) != VW2_OK)
            ok = 0;
    if (!ok || vw2_bank(&S->vw2, &r) != VW2_OK)
    {
        vw2_rec_free(&r);
        return;
    }
    vw2_disown(&S->vw2);   /* seeded, not raced */
    if (getenv("VFFT_IL2D_LOG"))
        fprintf(stderr, "[ilndr] the plane cell %dx%d seeded from the 2D shard\n", N2, N3);
}

/* ═══ the race ═════════════════════════════════════════════════════════ */
typedef struct { vfft_ilndr_t *d; const double *in; double *out; int arm, nf, cut, wl; char name[24]; } _ilndr_arm_ctx_t;
static void _ilndr_arm_run(void *v)
{
    _ilndr_arm_ctx_t *c = (_ilndr_arm_ctx_t *)v;
    c->d->arm = c->arm;
    c->d->nf = c->nf;
    c->d->cut = c->cut;
    c->d->wl = c->wl;
    if (c->d->c2r)
        _ilndr_execute_c2r(c->d, c->in, c->out);
    else
        _ilndr_execute_r2c(c->d, c->in, c->out);
}

/* ═══ the threaded race (phase 3): serial on a small cube, else plane x {structures} x {forms that
 * thread} x {full team, half team}, every arm the whole transform at the plan's T ═══════════════ */
typedef struct { vfft_ilndr_t *d; const double *in; double *out; int mt, arm, nf, cut, wl, ptw, ok; char name[32]; } _ilndr_mt_ctx_t;
static void _ilndr_mt_arm_run(void *v)
{
    _ilndr_mt_ctx_t *c = (_ilndr_mt_ctx_t *)v;
    vfft_ilndr_t *d = c->d;
    if (c->mt == 0)
    {
        d->arm = c->arm; d->nf = c->nf; d->cut = c->cut; d->wl = c->wl;
        if (d->c2r) _ilndr_execute_c2r(d, c->in, c->out); else _ilndr_execute_r2c(d, c->in, c->out);
        return;
    }
    d->mt = 2; d->mts = c->arm; d->mtf = c->nf; d->mtcut = c->cut; d->mtwl = c->wl; d->ptw = c->ptw;
    if (c->ok && !_ilndr_execute_mt(d, c->in, c->out))
        c->ok = 0;   /* the arm cannot engage on this cell */
}

/* ═══ create ═══════════════════════════════════════════════════════════ */
/* every NULL of the tier names its reason (vfft.h: create "returns NULL after
 * printing the reason"); the out-of-memory exits say what failed to allocate */
static vfft_plan _ilndr_oom(vfft_ilndr_t *d, const vfft_cfg_t *cfg, const char *what)
{
    _vfft_warn("vfft_create: 3D INTERLEAVED %s %dx%dx%d: out of memory (%s)",
               _vfft_tname(cfg->transform), cfg->n[0], cfg->n[1], cfg->n[2], what);
    if (d) vfft_ilndr_destroy(d);
    return NULL;
}
static vfft_plan _vfft_create_fftnd_real_il(const vfft_cfg_t *cfg, struct vfft_wisdom_s *W, size_t K)
{
    const int N1 = cfg->n[0], N2 = cfg->n[1], N3 = cfg->n[2];
    const int c2r = (cfg->transform == VFFT_C2R);
    const int nthr = _vfft_plan_threads(cfg);
    const int ip = (cfg->placement == VFFT_INPLACE);   /* in place (real_inplace_design.md): its own row, its own race */
    const int usable_w = (W && !W->vw2_off_2d);
    const char *log = getenv("VFFT_IL2D_LOG");
    const char *apin = getenv("VFFT_ILNDR_ARM"), *fpin = getenv("VFFT_ILNDR_NF"), *wpin = getenv("VFFT_ILNDR_SW"), *bpin = getenv("VFFT_ILNDR_WL");
    char tkb_s[16], tkb_nf[16], tkb_nsw[16], tkb_wl[16];   /* the structure tokens; door 2 keeps its own _p set */
    const char *tk_s = tkb_s, *tk_nf = tkb_nf, *tk_nsw = tkb_nsw, *tk_wl = tkb_wl;
    vfft_ilndr_t *d;
    struct vfft_plan_s *h;
    vw2_ilcol_key_t key0, key1;
    vw2_key_t pk;
    char forms0[64], forms1[64];
    int bwl, btf, bro, bcmt, bcmtt, bblu;
    int payonce_ok, strips_ok, arm = 0, nf = 0, nsw = 0, wl = 0, cut = 0, raced = 0, pinned, ip2 = 0, nf3 = 0;
    if (!vfft_policy_ilndr_ok(cfg, K) && !vfft_policy_ilndr_ip_ok(cfg, K, nthr))
    {
        _vfft_warn("vfft_create: 3D INTERLEAVED real serves R2C and C2R one volume per plan (a batch of "
                   "howmany >= 2 as contiguous volumes, VFFT_BATCH_DEFAULT or VFFT_BATCH_CONTIGUOUS, runs "
                   "through the volume queue over this plan), out of place, or in place (every row padded "
                   "to 2*(N3/2+1) doubles), DEFAULT/NATURAL order, every dim >= 2 (got %s, howmany=%zu, "
                   "%dx%dx%d, %s)",
                   _vfft_tname(cfg->transform), K, N1, N2, N3, ip ? "in place" : "out of place");
        return NULL;
    }
    d = (vfft_ilndr_t *)calloc(1, sizeof *d);
    if (!d)
        return _ilndr_oom(NULL, cfg, "the tier descriptor");
    d->N[0] = N1; d->N[1] = N2; d->N[2] = N3;
    d->hpn = N3 / 2 + 1;
    /* door 2 (owned_buffers = 1, real_inplace_design.md §1): the rows at the pitch the policy names;
     * the plan's hp3 IS that pitch, the plane and the virtual row follow (the pad columns are zeros) */
    d->hp3 = (ip && cfg->owned_buffers) ? (int)vfft_policy_il2d_ip_pitch((size_t)d->hpn) : d->hpn;
    ip2 = ip && d->hp3 != d->hpn;
    d->plane = (size_t)N2 * (size_t)d->hp3;
    d->c2r = c2r;
    d->ip = ip ? (ip2 ? 2 : 1) : 0;
    d->destroy = c2r && (cfg->destroy_input || ip);   /* in place: the input is the output */
    snprintf(tkb_s, sizeof tkb_s, "%s%s", c2r ? "s_c2r" : "s", ip2 ? "_p" : "");
    snprintf(tkb_nf, sizeof tkb_nf, "%s%s", c2r ? "nf_c2r" : "nf", ip2 ? "_p" : "");
    snprintf(tkb_nsw, sizeof tkb_nsw, "%s%s", c2r ? "nsw_c2r" : "nsw", ip2 ? "_p" : "");
    snprintf(tkb_wl, sizeof tkb_wl, "wl_c2r%s", ip2 ? "_p" : "");
    d->mt_t = nthr;
    _il2d_blu_ctx.W = W;
    _il2d_blu_ctx.cfg = cfg;
    _il2d_blu_chain_hook = _il2d_blu_m_chain;
    memset(&key0, 0, sizeof key0);
    key0.rank = 3; key0.n0 = N1; key0.n1 = N2; key0.n2 = N3;
    key0.ord = VW2_ORD_NAT; key0.axis = 0; key0.real = 1; key0.nthreads = nthr;
    key0.ip = ip2 ? 2 : ip;   /* the in-place cell's own row of the 3D shard; door 2 its own _p verdicts there */
    key1 = key0; key1.axis = 1;
    vw2__ilcol_key(&key0, &pk);
    /* ── axis 0: the plain chain (raced over the pool on a miss; creates the row; direction-shared) ── */
    forms0[0] = 0;
    if (!_il2d_col_build(W, cfg, &key0, N1, d->plane, 0, &d->ax0, forms0, sizeof forms0,
                         &bwl, &btf, &bro, &bcmt, &bcmtt, &bblu, NULL))
    {
        vfft_ilndr_destroy(d);
        return NULL;
    }
    /* the natural permutation exists for a plain chain only: a Bluestein or
     * turned axis 0 has no stage radices to derive it from (strips_ok below
     * excludes those axes; the twin at ax0n serves r2c, c2r refuses) */
    d->nat0 = (d->ax0.blu || d->ax0.tpc) ? NULL : _ilndr_nat_perm(d->ax0.R, d->ax0.nst, N1);
    strips_ok = !d->ax0.blu && !d->ax0.tpc && d->nat0 != NULL;
    if (c2r && (d->ax0.blu || d->ax0.tpc))
    {   /* PHASE 4a (2026-10-12): a Bluestein or turned axis 0 has no stages to compose
         * forward, so c2r runs the column plan's own BACKWARD pass (natural by construction)
         * and the planes sit at their real positions: both permutations the identity */
        int j;
        d->ax0bwd = 1;
        d->nat0 = (int *)malloc((size_t)N1 * sizeof(int));
        d->neg0 = (int *)malloc((size_t)N1 * sizeof(int));
        if (!d->nat0 || !d->neg0)
            return _ilndr_oom(d, cfg, "the axis-0 permutations");
        for (j = 0; j < N1; j++) { d->nat0[j] = j; d->neg0[j] = j; }
    }
    else if (c2r && !strips_ok)
    {   /* a plain chain whose permutation did not derive (the create refuses loudly, never serves a guess) */
        _vfft_warn("vfft_create: 3D INTERLEAVED c2r %dx%dx%d: axis 0's natural permutation could not be derived; unsupported", N1, N2, N3);
        vfft_ilndr_destroy(d);
        return NULL;
    }
    if (c2r && !d->ax0bwd)
        d->neg0 = _ilndr_neg_of(d->nat0, N1);
    if (c2r && ip && d->neg0 && !(d->pos0 = _ilndr_inv_of(d->neg0, N1)))
        return _ilndr_oom(d, cfg, "the axis-0 position permutation");
    if (c2r && ip && (!(d->vis = (char *)malloc((size_t)N1)) || !_ilndr_cycles(d)))
        /* the cycles of the planes' positions, for the serial walk and the workers' deal */
        return _ilndr_oom(d, cfg, "the in-place cycle tables");
    /* r2c: the in-place natural twin: the natural pass at two stages or more (a cube-sized pre-leaf
     * scratch); a one-stage chain is natural-native in place as it is, and so is a Bluestein or turned
     * axis (natural by construction, il2d_tier.h _il2d_col_build): ax0 serves it, in place, serial or
     * threaded by lanes (_ilndr_execute_mt; 2026-11-27, the twin had been a second Bluestein, scratch and
     * all, and kept the transform serial) */
    if (!c2r && !d->ax0.blu && !d->ax0.tpc && d->ax0.nst >= 2)
    {
        char fb[64];
        fb[0] = 0;
        if (_il2d_col_build(W, cfg, &key0, N1, d->plane, 1, &d->ax0n, fb, sizeof fb,
                            &bwl, &btf, &bro, &bcmt, &bcmtt, &bblu, NULL))
            d->ax0n_on = 1;
        else if (!strips_ok)
        {
            _vfft_warn("vfft_create: 3D INTERLEAVED r2c %dx%dx%d: axis 0 has neither a plain chain "
                       "for the strips nor a natural twin (a Bluestein or turned axis whose natural "
                       "column plan could not be built); unsupported", N1, N2, N3);
            vfft_ilndr_destroy(d);
            return NULL;
        }
    }
    /* ── the pay-once pieces: axis 1's plain chain per plane (chain1=, direction-shared) ── */
    payonce_ok = strips_ok && d->ax0.f[d->ax0.nst - 1] != NULL;   /* the pay-once leaf is a kernel call: a one-stage Rader chain has none */
    if (payonce_ok)
    {
        forms1[0] = 0;
        if (_il2d_col_build(W, cfg, &key1, N2, (size_t)d->hp3, 0, &d->ax1, forms1, sizeof forms1,
                            &bwl, &btf, &bro, &bcmt, &bcmtt, &bblu, NULL) && !d->ax1.blu && !d->ax1.tpc)
        {
            d->ax1_on = 1;
            d->nat1 = _ilndr_nat_perm(d->ax1.R, d->ax1.nst, N2);
            if (c2r && d->nat1)
                d->neg1 = _ilndr_neg_of(d->nat1, N2);
            if (!d->nat1 || (c2r && !d->neg1))
                payonce_ok = 0;
        }
        else
        {
            if (d->ax1.nst || d->ax1.blu)
                _il2d_col_free(&d->ax1);
            memset(&d->ax1, 0, sizeof d->ax1);
            payonce_ok = 0;
        }
    }
    /* ── the private volume: the pay-once r2c, every c2r arm unless the input may be destroyed ── */
    if ((!c2r && payonce_ok) || (c2r && !d->destroy))
    {
        d->V = (double *)vfft_aligned_alloc((2 * (size_t)N1 * d->plane + 8) * sizeof(double));
        if (!d->V)
        {
            if (c2r) return _ilndr_oom(d, cfg, "the private volume");
            payonce_ok = 0;
        }
        else
            memset(d->V, 0, (2 * (size_t)N1 * d->plane + 8) * sizeof(double));   /* faulted in at create: the first execute's pages
                                                                                    * cost 2 ms at a 17 MB volume (profiled 2026-10-07) */
    }
    /* ── the strip scratch ── */
    nsw = wpin ? atoi(wpin) : 0;
    if (nsw <= 0 && usable_w)
        nsw = vw2_ilnd_int_lookup(&W->vw2, &key0, tk_nsw);
    if (nsw <= 0)
        nsw = vfft_policy_ilndr_strip_w(N1, d->plane);
    if (strips_ok)
    {
        d->nsw = nsw;
        d->sscr = (double *)vfft_aligned_alloc((2 * (size_t)N1 * (size_t)nsw + 8) * sizeof(double));
        if (!d->sscr)
            strips_ok = 0;
    }
    /* ── c2r in place: the plane buffer -- the cycle's first plane or the pay-once arm's axis-1 plane ── */
    if (c2r && ip && !(d->pbuf = (double *)vfft_aligned_alloc((2 * d->plane + 8) * sizeof(double))))
        return _ilndr_oom(d, cfg, "the plane buffer");
    /* ── the verdict: pin > banked > the race of (structure x form) ── */
    pinned = (apin && apin[0]) || (fpin && fpin[0]) || (bpin && bpin[0]);
    if (apin && apin[0]) arm = atoi(apin);
    if (fpin && fpin[0]) nf = atoi(fpin);
    if (bpin && bpin[0]) wl = atoi(bpin);
    if (nf == 3)
    {   /* VFFT_ILNDR_NF=3 names the THREADED stage-wise form (below); the serial walk has none: in place serves */
        nf3 = 1;
        nf = 1;
    }
    if (!pinned && usable_w && !cfg->recalibrate)
    {
        arm = (c2r || ip2) ? vw2_ilnd_int_lookup(&W->vw2, &key0, tk_s) : vw2_ilnd_arm_lookup(&W->vw2, &key0);
        nf = vw2_ilnd_int_lookup(&W->vw2, &key0, tk_nf);
        if (c2r && arm == 3) wl = vw2_ilnd_int_lookup(&W->vw2, &key0, tk_wl);
    }
    if (arm == 2 && !payonce_ok) arm = 0;
    if (arm == 3 && (!c2r || ip || d->ax0bwd)) arm = 0;   /* the band lands its planes out of place: not an in-place arm yet; a backward axis 0 has no stages to band */
    if (nf == 2 && !strips_ok) nf = 0;
    if (arm == 3)
    {   /* the band's cut from its width: the stage whose sub-length is wl; a band pin without a
         * width (or a banked band without one) leaves the cut to the race over the legal cuts */
        int s;
        cut = 0;
        if (wl > 0)
        {
            for (s = 1; s < d->ax0.nst; s++)
                if (d->ax0.L[s] == wl) { cut = s; break; }
            if (!cut) arm = 0;
        }
        if (arm == 3) nf = 1;
    }
    /* ── the plane child: its store from the row's plane_ recipe, else from the 2D shard. IN PLACE ITS PLACEMENT FOLLOWS
     * ITS CALLS (2026-12-03): the child arm runs the whole 2D plan on each plane where it lies -- the in-place plan at
     * the volume's pitch; the pay-once arm calls only the child's row engine, from its axis-1 plane into the volume's
     * rows -- an out-of-place call, served by the out-of-place plan's engine (the in-place plan's row inner is its
     * in-place recipe, zr2c route 1 where the out-of-place one is route 0: called out of place it cost the one-thread
     * pay-once planes 1.03 gmean, up to 1.20 at rows of 150 - 630, 2026-12-03). The child is built after the serial
     * verdict for that reason: a C2R volume in place whose verdict serves the pay-once arm on every path (the serial
     * structure and, at T > 1, the threaded one, banked or pinned) gets the out-of-place child; a race (no verdict)
     * times the child arm too and keeps the in-place child. ── */
    {
        int payonce_only = 0;
        if (c2r && ip && arm == 2 && nf)
        {
            payonce_only = 1;
            if (nthr > 1)
            {   /* the threaded verdict on this T's row (read again below): the pay-once structure, or serial */
                const char *mpin = getenv("VFFT_ILNDR_MT");
                char tb[24];
                int bm = -1, bs = -1, has = 0;
                if (mpin && mpin[0])
                    has = 1, bm = atoi(mpin) == 2 ? 2 : 0, bs = arm;
                else if (usable_w && !cfg->recalibrate)
                {
                    snprintf(tb, sizeof tb, "cmtt_c2r%s", ip2 ? "_p" : "");
                    has = vw2_ilnd_int_lookup(&W->vw2, &key0, tb) > 0;
                    snprintf(tb, sizeof tb, "cmt_c2r%s", ip2 ? "_p" : "");
                    bm = vw2_ilnd_int_lookup(&W->vw2, &key0, tb);
                    snprintf(tb, sizeof tb, "cmts_c2r%s", ip2 ? "_p" : "");
                    bs = vw2_ilnd_int_lookup(&W->vw2, &key0, tb);
                }
                payonce_only = has && (bm == 0 || (bm == 2 && bs == 2));
            }
        }
        d->cbip = ip && !payonce_only;
    }
    d->childS = vfft_child_store_for(usable_w ? &W->vw2 : NULL, &pk, "plane_");
    if (!d->childS)
        return _ilndr_oom(d, cfg, "the plane child's store");
    if (usable_w && d->childS->vw2.nrec == 0)
        _ilndr_borrow_2d(W, d->childS, N2, N3, nthr, d->cbip ? (ip2 ? 2 : 1) : 0);
    {
        vfft_cfg_t cc;
        struct vfft_plan_s *c;
        memset(&cc, 0, sizeof cc);
        cc.transform = cfg->transform;
        cc.placement = d->cbip ? VFFT_INPLACE : VFFT_OUTOFPLACE;   /* in place: the 2D in-place plan per plane (above) */
        cc.owned_buffers = d->cbip && ip2;   /* door 2: the plane child at the plan's pitch (a nested create takes the pitch, no plane) */
        cc.rigor = cfg->rigor;
        cc.dims = 2;
        cc.n[0] = N2;
        cc.n[1] = N3;
        cc.howmany = 1;
        cc.order = VFI_ORDER_NATURAL;
        cc.layout = VFI_LAYOUT_IL;
        cc.nthreads = 1;
        cc.wisdom = (vfft_wisdom *)d->childS;
        cc.wisdom_write = 0;
        cc.recalibrate = cfg->recalibrate;
        {   /* the plane plan plans on its own store: its row races are shared through the shortlists of the store this
             * create serves (il/rank2/il2d_tier.h, _il2d_shortlist_store) */
            struct vfft_wisdom_s *const prev = _il2d_sl_root;
            const vfft_cfg_t *const prevc = _il2d_sl_root_cfg;
            if (!prev && usable_w && _il2d_shortlist_on(W))
            {
                _il2d_sl_root = W;
                _il2d_sl_root_cfg = cfg;
            }
            c = (struct vfft_plan_s *)_vfft_create_cfg(&cc);
            _il2d_sl_root = prev;
            _il2d_sl_root_cfg = prevc;
        }
        _il2d_blu_ctx.W = W;     /* a nested create sets the context to its own store (il2d_real_axis.h):
                                  * restored for this cell's row (the threaded verdict's builds below) */
        _il2d_blu_ctx.cfg = cfg;
        if (!c)
        {
            _vfft_warn("vfft_create: 3D INTERLEAVED %s %dx%dx%d: no 2D real plane plan at %dx%d",
                       c2r ? "c2r" : "r2c", N1, N2, N3, N2, N3);
            vfft_ilndr_destroy(d);
            return NULL;
        }
        if (c2r) d->cb = c; else d->cf = c;
    }
    if (!arm || !nf || (arm == 3 && !cut))
    {
        const size_t RN = (size_t)N1 * (size_t)N2 * (size_t)N3, CN = 2 * (size_t)N1 * d->plane;
        const size_t nin = ip ? CN : (c2r ? CN : RN), nout = ip ? CN : (c2r ? RN : CN);   /* IN / ON are Windows macros; in place: the one volume */
        double *in = (double *)vfft_aligned_alloc((nin + 8) * sizeof(double));
        double *out = ip ? in : (double *)vfft_aligned_alloc((nout + 8) * sizeof(double));
        double *seed = ip ? (double *)vfft_aligned_alloc((nin + 8) * sizeof(double)) : NULL;   /* in place: the volume re-laid before every sample */
        _il2d_ip_reset_t rs;
        _ilndr_arm_ctx_t ac[12];
        vfft_race_arm_t arms[12];
        double ns[12];
        int na = 0, a, best = 0, reps;
        if (!in || !out || (ip && !seed))
        {
            vfft_aligned_free(in); if (!ip) vfft_aligned_free(out); vfft_aligned_free(seed);
            return _ilndr_oom(d, cfg, "the race's scratch volumes");
        }
        {
            unsigned sd = 0x9e3779b9u ^ (unsigned)N1 ^ ((unsigned)N2 << 10) ^ ((unsigned)N3 << 20);
            size_t j;
            for (j = 0; j < nin; j++)
            {
                sd = sd * 1664525u + 1013904223u;
                in[j] = (double)(sd >> 8) / (double)(1u << 24) - 0.5;
            }
        }
        if (ip)
        {
            memcpy(seed, in, (nin + 8) * sizeof(double));
            rs.p = in; rs.seed = seed; rs.n = nin + 8;
        }
        else
            memset(out, 0, (nout + 8) * sizeof(double));
#define _ILNDR_ARM(A_, F_, C_, W_, NAME_)                                           \
        do {                                                                        \
            if (na < 12 && (!arm || arm == (A_)) && (!nf || nf == (F_)) && (!wl || (A_) != 3 || wl == (W_))) \
            {                                                                       \
                ac[na].d = d; ac[na].in = in; ac[na].out = out;                     \
                ac[na].arm = (A_); ac[na].nf = (F_); ac[na].cut = (C_); ac[na].wl = (W_); \
                snprintf(ac[na].name, sizeof ac[na].name, "%s", NAME_);             \
                arms[na].name = ac[na].name; arms[na].run = _ilndr_arm_run; arms[na].ctx = &ac[na]; \
                na++;                                                               \
            }                                                                       \
        } while (0)
        _ILNDR_ARM(1, 1, 0, 0, "child/inplace");
        if (strips_ok) _ILNDR_ARM(1, 2, 0, 0, "child/strips");
        if (payonce_ok) _ILNDR_ARM(2, 1, 0, 0, c2r ? "payonce/inplace" : "payonce/leafoop");
        if (payonce_ok && strips_ok) _ILNDR_ARM(2, 2, 0, 0, "payonce/strips");
        if (c2r && !ip && !d->ax0bwd)
        {   /* the band at every legal cut: stages s >= cut act within L[cut] planes */
            int s;
            for (s = 1; s < d->ax0.nst; s++)
                if (d->ax0.L[s] >= 2 && d->ax0.L[s] < N1)
                {
                    char nm[24];
                    snprintf(nm, sizeof nm, "band/wl%d", d->ax0.L[s]);
                    _ILNDR_ARM(3, 1, s, d->ax0.L[s], nm);
                }
        }
#undef _ILNDR_ARM
        if (na == 0)
        {
            vfft_aligned_free(in); if (!ip) vfft_aligned_free(out); vfft_aligned_free(seed);
            _vfft_warn("vfft_create: 3D INTERLEAVED %s %dx%dx%d: no structure arm could be built "
                       "(child, pay-once, band); unsupported", _vfft_tname(cfg->transform), N1, N2, N3);
            vfft_ilndr_destroy(d);
            return NULL;
        }
        /* the budget (the c2c tier's longer race, 2026-09-26): reps from ~1 ms of work with a
         * floor of 4, rounds for at least 48 timed executes per arm (3..15) -- a 3 x 1 race at a
         * 2 ms cell picked a 7% slower arm (16x256x256, 2026-10-07) */
        reps = (int)(1e6 / (double)(N1 * d->plane + 1));
        if (reps < 4) reps = 4;
        if (reps > 64) reps = 64;
        if (ip && reps > 32) reps = 32;   /* in place the volume grows a factor N1 N2 N3 per pass: a sample stays finite */
        if (na > 1)
        {
            int rounds = (48 + reps - 1) / reps;
            vfft_race_proto_t proto = { 3, reps, VFFT_RACE_MIN, 1, 0, NULL, NULL, 1 }; /* single-thread arms: paced */
            if (ip)
            {   /* the one volume, re-laid before every sample */
                proto.reset = _il2d_ip_reset;
                proto.reset_ctx = &rs;
            }
            if (rounds < 3) rounds = 3;
            if (rounds > 15) rounds = 15;
            proto.rounds = rounds;
            _vfft_create_race_count++;
            vfft_race_run(&proto, arms, na, ns);
            for (a = 1; a < na; a++)
                if (ns[a] < ns[best])
                    best = a;
            raced = 1;
            if (log)
            {
                fprintf(stderr, "[ilndr] %dx%dx%d %s race:", N1, N2, N3, c2r ? "c2r" : "r2c");
                for (a = 0; a < na; a++)
                    fprintf(stderr, " %s=%.0f", ac[a].name, ns[a]);
                fprintf(stderr, " -> %s\n", ac[best].name);
            }
        }
        arm = ac[best].arm;
        nf = ac[best].nf;
        cut = ac[best].cut;
        wl = ac[best].wl;
        vfft_aligned_free(in);
        if (!ip) vfft_aligned_free(out);
        vfft_aligned_free(seed);
    }
    d->arm = arm;
    d->nf = nf;
    d->cut = cut;
    d->wl = wl;
    /* the loser's resources go (at T > 1 the threaded race still needs every piece: it frees after) */
    if (nthr <= 1)
    {
        if (arm != 2)
        {
            if (!c2r) { vfft_aligned_free(d->V); d->V = NULL; }
            if (d->ax1_on) { _il2d_col_free(&d->ax1); d->ax1_on = 0; }
            free(d->nat1); d->nat1 = NULL;
            free(d->neg1); d->neg1 = NULL;
        }
        if (nf == 1)
        {
            vfft_aligned_free(d->sscr); d->sscr = NULL;
        }
        if ((nf == 2 || arm == 2) && d->ax0n_on)
        {
            _il2d_col_free(&d->ax0n); d->ax0n_on = 0;
        }
    }
    /* bank what was RACED (pins never bank) */
    if (usable_w && raced && !pinned)
    {
        int banked = 0;
        if (vw2_ilcol_row_ensure(&W->vw2, &key0, d->ax0.R, d->ax0.nst)) banked = 1;
        if ((c2r || ip2) ? vw2_ilnd_int_bank(&W->vw2, &key0, tk_s, arm) : vw2_ilnd_arm_bank(&W->vw2, &key0, arm)) banked = 1;
        if (vw2_ilnd_int_bank(&W->vw2, &key0, tk_nf, nf)) banked = 1;
        if (nf == 2 && !wpin && vw2_ilnd_int_bank(&W->vw2, &key0, tk_nsw, d->nsw)) banked = 1;
        if (arm == 3 && vw2_ilnd_int_bank(&W->vw2, &key0, tk_wl, wl)) banked = 1;
        if (vw2_ilcol_forms_rebank(&W->vw2, &key0, forms0)) banked = 1;
        if (banked)
            _vw2_persist(W, cfg);
    }
    /* ═══ THE THREADED VERDICT at the plan's T (phase 3): pin > the banked (cmt, cmts, cmtf, cmtw,
     * cmtp) on THIS T's row > the race of serial (small cubes) + plane x structures x forms x teams.
     * The strips need every structure's clones and the workers' scratches; a structure whose clones
     * fail is out; no engaging arm = serial, banked like a yes. ═══════════════════════════════ */
    d->mt = 0; d->mts = arm; d->mtf = nf; d->mtcut = cut; d->mtwl = wl; d->ptw = 0;
    if (nthr > 1)
    {
        const char *mpin = getenv("VFFT_ILNDR_MT"), *ppin = getenv("VFFT_ILNDR_PT");
        char tkb_cmt[20], tkb_cmts[20], tkb_cmtf[20], tkb_cmtw[20], tkb_cmtp[20], tkb_cmtt[20];   /* door 2: the _p set */
        const char *tk_cmt = tkb_cmt, *tk_cmts = tkb_cmts, *tk_cmtf = tkb_cmtf, *tk_cmtw = tkb_cmtw, *tk_cmtp = tkb_cmtp;
        const char *tk_cmtt = tkb_cmtt;   /* the direction's own marker: the row is direction-shared */
        snprintf(tkb_cmt, sizeof tkb_cmt, "%s%s", c2r ? "cmt_c2r" : "cmt", ip2 ? "_p" : "");
        snprintf(tkb_cmts, sizeof tkb_cmts, "%s%s", c2r ? "cmts_c2r" : "cmts", ip2 ? "_p" : "");
        snprintf(tkb_cmtf, sizeof tkb_cmtf, "%s%s", c2r ? "cmtf_c2r" : "cmtf", ip2 ? "_p" : "");
        snprintf(tkb_cmtw, sizeof tkb_cmtw, "cmtw_c2r%s", ip2 ? "_p" : "");
        snprintf(tkb_cmtp, sizeof tkb_cmtp, "%s%s", c2r ? "cmtp_c2r" : "cmtp", ip2 ? "_p" : "");
        snprintf(tkb_cmtt, sizeof tkb_cmtt, "%s%s", c2r ? "cmtt_c2r" : "cmtt", ip2 ? "_p" : "");
        const int mpinned = (mpin && mpin[0]) || (ppin && ppin[0]);
        int mt_v = -1, mts_v = arm, mtf_v = nf3 ? 3 : nf, mtcut_v = cut, mtwl_v = wl, ptw_v = 0, mraced = 0;
        /* the strips can thread wherever the serial strips could; the in-place forms thread except the
         * natural pass; the pay-once needs its pieces; the band needs a legal cut; the stage-wise pass
         * (nf = 3, r2c) is the pay-once twin's over a plain kernel chain of two stages or more (at one
         * stage it IS the leaf-oop deal) and no Rader stage (policy_il.h, the stage-wise note) */
        const int strips_mt = strips_ok && d->sscr != NULL;
        const int stages_mt = !c2r && payonce_ok && d->ax0.nst >= 2 && !d->ax0.rd0;
        if (mpin && mpin[0])
        {
            mt_v = atoi(mpin) == 2 ? 2 : 0;
            if (ppin && ppin[0]) ptw_v = atoi(ppin);
        }
        else if (usable_w && !cfg->recalibrate)
        {
            const int bm = vw2_ilnd_int_lookup(&W->vw2, &key0, tk_cmt);
            if (bm == 0 || bm == 2)
            {
                const int bs = vw2_ilnd_int_lookup(&W->vw2, &key0, tk_cmts), bf = vw2_ilnd_int_lookup(&W->vw2, &key0, tk_cmtf);
                const int row_has = vw2_ilnd_int_lookup(&W->vw2, &key0, tk_cmtt) > 0;
                if (row_has)
                {
                    mt_v = bm;
                    if (bs == 1 || bs == 2 || (c2r && bs == 3 && !d->ax0bwd)) mts_v = bs;   /* no band on a backward axis 0 */
                    if (bf == 1 || bf == 2 || (bf == 3 && !c2r)) mtf_v = bf;   /* 3: the r2c stage-wise pass */
                    if (mts_v == 3)
                    {
                        int s2;
                        mtwl_v = vw2_ilnd_int_lookup(&W->vw2, &key0, tk_cmtw);
                        mtcut_v = 0;
                        for (s2 = 1; s2 < d->ax0.nst; s2++)
                            if (d->ax0.L[s2] == mtwl_v) { mtcut_v = s2; break; }
                        if (!mtcut_v) mt_v = 0;
                    }
                    ptw_v = vw2_ilnd_int_lookup(&W->vw2, &key0, tk_cmtp);
                }
            }
        }
        if (mt_v == 2)
        {   /* the banked / pinned threaded verdict: its clones, else serial */
            const int can = (mts_v == 2 && !payonce_ok) || (mtf_v == 2 && !strips_mt) ||
                            (mtf_v == 3 && !(stages_mt && mts_v == 2)) ||
                            (mts_v == 1 && mtf_v == 1 && !c2r && d->ax0n_on) ? 0 : 1;
            if (!can || !_ilndr_build_clones(d, cfg, nthr))
            {
                if (!mpinned)
                    _vfft_warn("ilndr: the banked threaded structure cannot be served at %dx%dx%d -- serial", N1, N2, N3);
                mt_v = 0;
            }
        }
        else if (mt_v < 0)
        {   /* the race */
            const size_t RN = (size_t)N1 * (size_t)N2 * (size_t)N3, CN = 2 * (size_t)N1 * d->plane;
            const size_t nin = ip ? CN : (c2r ? CN : RN), nout = ip ? CN : (c2r ? RN : CN);   /* in place: the one volume */
            double *in = (double *)vfft_aligned_alloc((nin + 8) * sizeof(double));
            double *out = ip ? in : (double *)vfft_aligned_alloc((nout + 8) * sizeof(double));
            double *mseed = ip ? (double *)vfft_aligned_alloc((nin + 8) * sizeof(double)) : NULL;   /* the volume re-laid before every sample */
            _il2d_ip_reset_t mrs;
            _ilndr_mt_ctx_t cx[24];
            vfft_race_arm_t arms[24];
            double ns[24];
            int na = 0, a, best = -1, reps, rounds;
            const int hw = _ilndr_half_team(d, nthr);
            const size_t cb = (c2r ? CN : RN) * sizeof(double);
            const int serial_ok = vfft_policy_ilnd_mt_serial_arm(cb > (size_t)0x7fffffff ? 0x7fffffffL : (long)cb);
            const int have_clones = _ilndr_build_clones(d, cfg, nthr) > 0;
            if (in && out && have_clones && (!ip || mseed))
            {
                size_t j;
                double t0;
                unsigned sd = 0x9e3779b9u ^ (unsigned)N1 ^ ((unsigned)N2 << 10) ^ ((unsigned)N3 << 20);
                for (j = 0; j < nin; j++) { sd = sd * 1664525u + 1013904223u; in[j] = (double)(sd >> 8) / (double)(1u << 24) - 0.5; }
                if (ip)
                {
                    memcpy(mseed, in, (nin + 8) * sizeof(double));
                    mrs.p = in; mrs.seed = mseed; mrs.n = nin + 8;
                }
                else
                    memset(out, 0, (nout + 8) * sizeof(double));
                /* reps from one serial timing (~20 ms of serial-equivalent work per sample): a worker's
                 * cache partition settles over the first executes, and single-execute samples time the
                 * transient; at least 48 timed executes per arm over 3..15 rounds (the c2c law) */
                d->arm = arm; d->nf = nf; d->cut = cut; d->wl = wl;
                if (c2r) _ilndr_execute_c2r(d, in, out); else _ilndr_execute_r2c(d, in, out);
                t0 = vfft_now_ns();
                if (c2r) _ilndr_execute_c2r(d, in, out); else _ilndr_execute_r2c(d, in, out);
                t0 = vfft_now_ns() - t0;
                if (ip)
                    memcpy(in, mseed, (nin + 8) * sizeof(double));   /* the timing runs transformed the volume */
                reps = (int)(20e6 / (t0 > 1.0 ? t0 : 1.0));
                if (reps < 4) reps = 4;
                if (reps > 256) reps = 256;
                if (ip && reps > 32) reps = 32;   /* in place the volume grows a factor N1 N2 N3 per pass: a sample stays finite */
                rounds = (48 + reps - 1) / reps;
                if (rounds < 3) rounds = 3;
                if (rounds > 15) rounds = 15;
#define _ILNDR_MTARM(MT_, A_, F_, C_, W_, P_, NAME_)                                    \
                do { if (na < 24) {                                                     \
                    cx[na].d = d; cx[na].in = in; cx[na].out = out; cx[na].mt = (MT_); cx[na].arm = (A_); \
                    cx[na].nf = (F_); cx[na].cut = (C_); cx[na].wl = (W_); cx[na].ptw = (P_); cx[na].ok = 1; \
                    snprintf(cx[na].name, sizeof cx[na].name, "%s%s", NAME_, (P_) ? "/half" : "");     \
                    arms[na].name = cx[na].name; arms[na].run = _ilndr_mt_arm_run; arms[na].ctx = &cx[na]; na++; \
                } } while (0)
                if (serial_ok)
                    _ILNDR_MTARM(0, arm, nf, cut, wl, 0, "serial");
                {
                    int st, tm;
                    for (tm = 0; tm < 2; tm++)
                    {
                        const int pt = tm ? hw : 0;
                        if (tm && !hw) break;
                        for (st = 1; st <= 2; st++)
                        {
                            if (st == 2 && !payonce_ok) continue;
                            if (strips_mt) _ILNDR_MTARM(2, st, 2, 0, 0, pt, st == 1 ? "plane/child/strips" : "plane/payonce/strips");
                            if (!(st == 1 && !c2r && d->ax0n_on))
                                _ILNDR_MTARM(2, st, 1, 0, 0, pt, st == 1 ? "plane/child" : "plane/payonce");
                            if (st == 2 && stages_mt) _ILNDR_MTARM(2, 2, 3, 0, 0, pt, "plane/payonce/stages");
                        }
                        if (c2r && !ip && !d->ax0bwd)   /* a Bluestein / turned axis 0 has no stages to band (phase 4a) */
                        {
                            int s2;
                            for (s2 = 1; s2 < d->ax0.nst; s2++)
                                if (d->ax0.L[s2] >= 2 && d->ax0.L[s2] < N1 && N1 / d->ax0.L[s2] >= 2)
                                {
                                    char nm[32];
                                    snprintf(nm, sizeof nm, "plane/band%d", d->ax0.L[s2]);
                                    _ILNDR_MTARM(2, 3, 1, s2, d->ax0.L[s2], pt, nm);
                                }
                        }
                    }
                }
#undef _ILNDR_MTARM
                if (na > 0)
                {
                    vfft_race_proto_t proto = { rounds, reps, VFFT_RACE_MIN, 1, 2, NULL, NULL, 0 }; /* THREADED arms: never paused */
                    if (ip)
                    {   /* the one volume, re-laid before every sample */
                        proto.reset = _il2d_ip_reset;
                        proto.reset_ctx = &mrs;
                    }
                    _vfft_create_race_count++;
                    vfft_race_run(&proto, arms, na, ns);
                    for (a = 0; a < na; a++)
                        if (cx[a].ok && (best < 0 || ns[a] < ns[best]))
                            best = a;
                    mraced = 1;
                    if (log)
                    {
                        fprintf(stderr, "[ilndr] %dx%dx%d %s MT race T=%d reps=%d rounds=%d:", N1, N2, N3, c2r ? "c2r" : "r2c", nthr, reps, rounds);
                        for (a = 0; a < na; a++)
                            fprintf(stderr, " %s=%.0f%s", cx[a].name, ns[a], cx[a].ok ? "" : "(no engage)");
                        fprintf(stderr, " -> %s\n", best >= 0 ? cx[best].name : "serial");
                    }
                }
                if (best >= 0)
                {
                    mt_v = cx[best].mt; mts_v = cx[best].arm; mtf_v = cx[best].nf; mtcut_v = cx[best].cut; mtwl_v = cx[best].wl;
                    ptw_v = cx[best].mt == 2 ? cx[best].ptw : 0;
                }
                else
                    mt_v = 0;
            }
            else
                mt_v = 0;
            vfft_aligned_free(in);
            if (!ip) vfft_aligned_free(out);
            vfft_aligned_free(mseed);
            d->arm = arm; d->nf = nf; d->cut = cut; d->wl = wl;   /* the serial verdict restored */
            if (usable_w && mraced)
            {
                int banked = 0;
                if (vw2_ilcol_row_ensure(&W->vw2, &key0, d->ax0.R, d->ax0.nst)) banked = 1;
                if (vw2_ilnd_int_bank(&W->vw2, &key0, tk_cmt, mt_v)) banked = 1;
                if (vw2_ilnd_int_bank(&W->vw2, &key0, tk_cmtt, nthr)) banked = 1;
                if (vw2_ilnd_int_bank(&W->vw2, &key0, tk_cmts, mts_v)) banked = 1;
                if (vw2_ilnd_int_bank(&W->vw2, &key0, tk_cmtf, mtf_v)) banked = 1;
                if (mts_v == 3 && vw2_ilnd_int_bank(&W->vw2, &key0, tk_cmtw, mtwl_v)) banked = 1;
                if (hw > 0 && vw2_ilnd_int_bank(&W->vw2, &key0, tk_cmtp, ptw_v > 0 ? ptw_v : (N1 < nthr ? N1 : nthr))) banked = 1;
                if (banked)
                    _vw2_persist(W, cfg);
            }
        }
        d->mt = mt_v == 2 ? 2 : 0;
        d->mts = mts_v; d->mtf = mtf_v; d->mtcut = mtcut_v; d->mtwl = mtwl_v;
        d->ptw = (d->mt == 2 && ptw_v >= 2 && ptw_v < (N1 < nthr ? N1 : nthr)) ? ptw_v : 0;
        if (d->mt != 2)
            _ilndr_free_clones(d);
        else if (d->mts != 2 && arm != 2)
        {   /* the threaded verdict and the serial one both leave the pay-once pieces unused */
            if (!c2r) { vfft_aligned_free(d->V); d->V = NULL; }
            if (d->ax1_on) { _il2d_col_free(&d->ax1); d->ax1_on = 0; }
            free(d->nat1); d->nat1 = NULL;
            free(d->neg1); d->neg1 = NULL;
        }
        if (log)
            fprintf(stderr, "[ilndr] %dx%dx%d %s T=%d: %s%s%s\n", N1, N2, N3, c2r ? "c2r" : "r2c", nthr,
                    d->mt == 2 ? "plane arm" : "serial",
                    d->mt == 2 ? (d->mts == 3 ? "/band" : d->mts == 2 ? "/payonce" : "/child") : "",
                    d->mt == 2 ? (d->mtf == 3 ? "/stages" : d->mtf == 2 ? "/strips" : "") : "");
    }
    /* THE PROFILE HOOK, bound AFTER both races (2026-10-19): the hook prints a line per execute from
     * inside the walks, so a race run on a profiled plan timed the print inside every sample -- the
     * threaded arms ~90 us high at 64x64x64 (46.9 us -> 112 us at T=8), the serial arms as much --
     * and banked a verdict ranked by the print's noise. Bound once here: never read on the execute path. */
    d->prof = getenv("VFFT_ILNDR_PROF") != NULL;
    /* ── the handle ── */
    h = (struct vfft_plan_s *)calloc(1, sizeof *h);
    if (!h)
        return _ilndr_oom(d, cfg, "the plan handle");
    h->transform = cfg->transform;
    h->placement = cfg->placement;
    h->layout = (int)cfg->layout;
    h->N = N1;
    h->N2 = N2;
    h->N3 = N3;
    h->K = 1;
    h->nthreads = nthr;
    h->ilndr = d;
    if (usable_w)
    {   /* the child's recipe onto the cell's row (raced here, or the row did not carry it yet), and axis 0's turned
         * prime pass's 1D plan (the clones replay it: without it each would plan its own) */
        int ch = vfft_child_row_update(&W->vw2, &pk, "plane_", d->childS);
        ch |= vfft_child_row_update(&W->vw2, &pk, "tpc_", d->ax0.tpcS);
        if (ch)
            _vw2_persist(W, cfg);
    }
    if (log)
        fprintf(stderr, "[ilndr] %dx%dx%d %s: %s %s%s (axis 0 chain %d.. %s, plane rows %s)\n", N1, N2, N3, c2r ? "c2r" : "r2c",
                arm == 3 ? "band" : arm == 2 ? "pay-once" : "child", nf == 2 ? "strips" : "in place",
                d->destroy ? ", the input destroyed" : "",
                d->ax0.nst ? d->ax0.R[0] : 0, d->ax0.blu ? "Bluestein" : "",
                (c2r ? d->cb : d->cf)->il2d_rx_on ? "engine" : "route");
    return (vfft_plan)h;
}

#endif /* VFFT_IL_RANK3_FFTND_REAL_IL_H */
