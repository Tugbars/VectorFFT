/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/*!
 * @file il2d_real_plan.h
 * @brief The row pass and the column plan of a 2D real plan, for each direction, and the
 *        races that choose them.
 *
 * Why the row pass is chosen here. Which engine transforms a row is decided by the race of
 * this plan, in the place of the rows: on the N1 rows of the plane, read where they lie. The
 * choice is recorded on the row of the 2D real plan. It is never taken from a 1D row, which
 * was measured on one row that stays in the L1.
 *
 * The candidates of the row pass:
 * @verbatim
 *   lm     the rows kernel: the real transform of N2 points of every row, a lane to a row,
 *          the whole pass in one call; and its backward form for C2R. An N2 of 4 to 16,
 *          a composite N2 from 18 to 32, and 36 and 40
 *   zrm    the one-kernel real transform, for each row      (il/real/zrm.h)
 *   zrp    the real pair, for each row                      (il/real/zrp.h)
 *   zr2c   the real transform on a complex child of half
 *          the length, for each row                         (il/real/zr2c_build.h)
 *   zttr   the real ZTURN-T, for each row                   (il/real/zttr.h)
 *   zrf    the real flat chain, for each row of an odd N2   (il/real/zrf.h)
 *   zrb    the real Bluestein, for each row of an odd N2    (il/real/zrb.h)
 *   door   the plain row pass: the row plan for each row; at an odd N2, the row promoted
 *          and the complex row plan
 * @endverbatim
 * The 1D real plans are built from the token of the row by the builders of the real engines,
 * and they belong to this plan. At an odd N2, the race runs the sweeps of the engines of odd
 * lengths in the place of the rows (il/real/odd_build.h), and each candidate is checked
 * against the plain row pass of the first row of the plane.
 *
 * The stack alignment. Win64 gives a function a stack aligned to 16 bytes, and the compiler
 * never realigns a frame, so a kernel that spills registers under the loop over rows runs at
 * one of several speeds, by the stack pointer of its caller. The row pass is entered through
 * the aligned call, at a residue that the plan holds, and the race times every candidate at
 * every alignment, so that none is judged at an alignment at which it would not run.
 *
 * The tokens of R2C on the row of the real plan:
 * @verbatim
 *   rx=   door | lm | zrm | zrp_R1.R2_a|b | zr2c_r0|r1 | zttr_<chain>_t<tile>_s<stk>
 *         | zrf_<chain>[_t]_w<tile> | zrb_<M>_<kind>:<shape>[_t<tw>]
 *         the engines of odd lengths are written as their environment variables write
 *         them, with _ for /
 *   rxs=  the stack alignment of the row pass, 0 to 3, or any: the four alignments lie
 *         within 3 % (the kernels do not spill), and the pass is called directly
 *   rxw=  1: on a threaded plan the row pass runs on one thread; 0 or absent: threaded by
 *         ranges of rows
 * @endverbatim
 * VFFT_IL2D_RX=<rx>[/s<n>][/w1] sets the row pass by hand, and nothing is then recorded;
 * VFFT_IL2D_RX=off leaves the plain row pass, with no aligned call. C2R has the same choice
 * over the backward row pass, from the half-spectrum rows of the work plane to the real
 * rows: the 1D real plans run backward, the rows kernel is its backward form, and the plain
 * pass is that of C2R. It is raced in the place of the rows on a half-spectrum plane,
 * recorded as rx_c2r= and rxs_c2r= on the same row, with a store of its own (rx_c2r_), and
 * set by hand with VFFT_IL2D_RX_C2R. The choice of one direction is never read by the other.
 *
 * On several threads the pass is split into ranges of rows, a 1D real plan running through
 * its clones; the plain row pass threads as its own batch does.
 *
 * The column plan, with its forms and its stack alignments by kernel, is described where it
 * begins, further down; so is the C2R form that works in the caller's spectrum.
 *
 * vfft.c includes it after il/real/zrp_build.h, which holds the builders, and after
 * il/rank2/il2d_tier.h, which holds the plain row pass and calls the functions of this file.
 */
#ifndef VFFT_IL2D_REAL_PLAN_H
#define VFFT_IL2D_REAL_PLAN_H

/*! Returns the rows kernel of N2, from the generated lists of kernels; 0 where the length has
 *  none. Up to 16 points the kernel is in one piece (r2zr). Above, a transform in one piece
 *  holds more values at once than the registers take, and the kernel runs in two passes
 *  (r2zrb): it exists at lengths with two factors, the composite ones up to 32, and 36 and
 *  40. */
static inline vfft_il2p_fn vfft_il2d_rows_fn(int R)
{
    switch (R) {
#ifdef VFFT_IL_R2ZR_FWD_RADICES
#define C(R) case R: return VFFT_IL_SYM(radix##R##_z_r2zr_fwd);
    VFFT_IL_R2ZR_FWD_RADICES(C)
#undef C
#endif
#ifdef VFFT_IL_R2ZRB_FWD_RADICES
#define C(R) case R: return VFFT_IL_SYM(radix##R##_z_r2zrb_fwd);
    VFFT_IL_R2ZRB_FWD_RADICES(C)
#undef C
#endif
    default: return 0;
    }
}
//! Returns its backward form: the kernel of the C2R row pass.
static inline vfft_il2p_fn vfft_il2d_rows_bwd_fn(int R)
{
    switch (R) {
#ifdef VFFT_IL_R2ZR_BWD_RADICES
#define C(R) case R: return VFFT_IL_SYM(radix##R##_z_r2zr_bwd);
    VFFT_IL_R2ZR_BWD_RADICES(C)
#undef C
#endif
#ifdef VFFT_IL_R2ZRB_BWD_RADICES
#define C(R) case R: return VFFT_IL_SYM(radix##R##_z_r2zrb_bwd);
    VFFT_IL_R2ZRB_BWD_RADICES(C)
#undef C
#endif
    default: return 0;
    }
}

/*! Returns the relative error between the real rows of two planes, each at its own pitch. The
 *  pad after the N2 reals of a row is not compared: it is no part of the transform, and a
 *  plane that was transformed in place keeps its bins there. */
static double _il2d_relerr_rows(const vfft_real *a, const vfft_real *b, size_t rows, size_t n, size_t pa, size_t pb)
{
    double num = 0.0, den = 0.0;
    size_t r, j;
    for (r = 0; r < rows; r++)
        for (j = 0; j < n; j++)
        {
            const double d = a[r * pa + j] - b[r * pb + j];
            num += d * d;
            den += b[r * pb + j] * b[r * pb + j];
        }
    return den > 0.0 ? sqrt(num / den) : sqrt(num);
}
/*! Returns the name of a token on the row of a real plan. A plan at its own pitch
 *  (il2d_ip == 2) keeps the choices that depend on the pitch under names of their own,
 *  which are the plain names with _p added. */
static const char *_il2d_tkp(const struct vfft_plan_s *h, const char *base, char *buf, size_t sz)
{
    if (h->il2d_ip != 2) return base;
    snprintf(buf, sz, "%s_p", base);
    return buf;
}

/*! The R2C row pass: the rows kernel in one call, a 1D real plan for each row, or the plain
 *  row pass of the row plan. */
static void _il2d_rowx_body(const void *v, const vfft_real *sre, vfft_real *dre)
{
    const struct vfft_plan_s *h = (const struct vfft_plan_s *)v;
    const size_t rn2 = (size_t)h->N2, hp1 = rn2 / 2 + 1, n1 = (size_t)h->N, rp = _il2d_rp(h), cpd = _il2d_cpd(h);
    size_t r;
    (void)hp1;
    if (h->il2d_rx_lm)
    {
        h->il2d_rx_lm(sre, NULL, dre, NULL, NULL, NULL, rp, 0, cpd / 2, 0, n1);
        return;
    }
    if (!h->il2d_rx_eng)
    {
        _il2d_real_rows_fwd_route((struct vfft_plan_s *)h, sre, dre);
        return;
    }
    //! Each real row in, and its half-spectrum row out, each at the pitch of its plane.
    for (r = 0; r < n1; r++)
        _real_il_exec_any(h->il2d_rx_eng, sre + r * rp, dre + r * cpd);
}
static void _il2d_rows_bwd_set(struct vfft_plan_s *h, const vfft_real *src, size_t P, size_t d, size_t D0, size_t R0, vfft_real *y, size_t rpy);
/*! The C2R row pass: the backward rows kernel in one call, the backward of a 1D real plan for
 *  each row (such a plan runs the direction that it was built for), or the plain row pass
 *  of C2R, on the row plan. */
static void _il2d_rowx_body_bwd(const void *v, const vfft_real *zsrc, vfft_real *dre)
{
    const struct vfft_plan_s *h = (const struct vfft_plan_s *)v;
    const size_t rn2 = (size_t)h->N2, hp1 = rn2 / 2 + 1, n1 = (size_t)h->N, rp = _il2d_rp(h);
    /* The work plane of the plan may lie at its raced pitch (il/rank2/il2d_real_pitch.h); every
     * other source, such as the plane of a race, is at the pitch of the half-spectrum plane. */
    const size_t P = (zsrc == h->il2d_rscr && h->il2d_rscr_P) ? h->il2d_rscr_P : h->il2d_col.rn;
    size_t r;
    (void)hp1;
    if (h->il2d_rx_lm)
    {
        h->il2d_rx_lm(zsrc, NULL, dre, NULL, NULL, NULL, P, 0, rp, 0, n1);
        return;
    }
    if (!h->il2d_rx_eng)
    {
        //! Off the standard pitch, the plain pass goes row by row, at the pitch.
        if (P != hp1)
            _il2d_rows_bwd_set((struct vfft_plan_s *)h, zsrc, P, 0, 1, n1, dre, 0);
        else
            _il2d_real_rows_bwd_route((struct vfft_plan_s *)h, zsrc, dre);
        return;
    }
    for (r = 0; r < n1; r++)
        _real_il_exec_any(h->il2d_rx_eng, zsrc + r * 2 * P, dre + r * rp);
}

//! Defined in il/il_execute.h.
static inline void _tc_one(struct vfft_plan_s *in, vfft_dir_t dir, vfft_real *s, vfft_real *d);
/*!
 * @brief Runs the R2C row pass over a set of rows: the rows d + j D0, j < R0, of the real
 *        plane, to R0 consecutive half-spectrum rows at the pitch P.
 *
 * The row pass of the plan runs on that set: the rows kernel at the stride of the set, a 1D
 * real plan for each row, the complex row plan for each row of an odd N2, or the plan of
 * one transform of the row plan for each row. d = 0, D0 = 1 and R0 = N1 is the whole pass,
 * at the pitch P. The fused form (il/rank2/il2d_real_fuse.h) and the forms that change a
 * pitch (il/rank2/il2d_real_pitch.h) use it.
 *
 * @param h    the plan
 * @param x    the real plane
 * @param d    the first row of the set
 * @param D0   the step from one row of the set to the next
 * @param R0   the rows of the set
 * @param out  the destination rows
 * @param P    the pitch of the destination, in complex values
 */
static void _il2d_rows_fwd_set(struct vfft_plan_s *h, const vfft_real *x, size_t d, size_t D0, size_t R0,
                               vfft_real *out, size_t P)
{
    const size_t N2 = (size_t)h->N2, hp1 = N2 / 2 + 1, rp = _il2d_rp(h);
    size_t j;
    if (h->il2d_rx_on && h->il2d_rx_lm)
    {
        h->il2d_rx_lm(x + d * rp, NULL, out, NULL, NULL, NULL, D0 * rp, 0, P, 0, R0);
        return;
    }
    if (h->il2d_rx_on && h->il2d_rx_eng)
    {
        for (j = 0; j < R0; j++)
            _real_il_exec_any(h->il2d_rx_eng, x + (d + j * D0) * rp, out + j * 2 * P);
        return;
    }
    if (h->il2d_oddn2)
    {
        vfft_real *b1 = h->il2d_orbuf, *b2 = h->il2d_orbuf + 2 * N2;
        for (j = 0; j < R0; j++)
        {
            _il2d_row_promote(x + (d + j * D0) * rp, b1, N2);
            _vfft_exec6((vfft_plan)h->il2d_row, VFFT_FORWARD, b1, NULL, b2, NULL);
            memcpy(out + j * 2 * P, b2, 2 * hp1 * sizeof(vfft_real));
        }
        return;
    }
    {
        struct vfft_plan_s *in = h->il2d_row->tcb0 ? h->il2d_row->tcb0 : h->il2d_row->tcb;
        for (j = 0; j < R0; j++)
            _tc_one(in, VFFT_FORWARD, (vfft_real *)(x + (d + j * D0) * rp), out + j * 2 * P);
    }
}
/*! The same for C2R: from R0 consecutive half-spectrum rows at the pitch P to the rows
 *  d + j D0 of the real plane. rpy is the row pitch of the real plane; 0 means the plan's
 *  own. A plan of rank 3 passes the pitch of its volume, where the rows land. */
static void _il2d_rows_bwd_set(struct vfft_plan_s *h, const vfft_real *src, size_t P, size_t d, size_t D0, size_t R0,
                               vfft_real *y, size_t rpy)
{
    const size_t N2 = (size_t)h->N2, hp1 = N2 / 2 + 1, rp = rpy ? rpy : _il2d_rp(h);
    size_t j;
    if (h->il2d_rx_on && h->il2d_rx_lm)
    {
        h->il2d_rx_lm(src, NULL, y + d * rp, NULL, NULL, NULL, P, 0, D0 * rp, 0, R0);
        return;
    }
    if (h->il2d_rx_on && h->il2d_rx_eng)
    {
        for (j = 0; j < R0; j++)
            _real_il_exec_any(h->il2d_rx_eng, src + j * 2 * P, y + (d + j * D0) * rp);
        return;
    }
    if (h->il2d_oddn2)
    {
        vfft_real *b1 = h->il2d_orbuf, *b2 = h->il2d_orbuf + 2 * N2;
        for (j = 0; j < R0; j++)
        {
            _il2d_row_extend(src + j * 2 * P, b1, N2, hp1);
            _vfft_exec6((vfft_plan)h->il2d_row, VFFT_BACKWARD, b1, NULL, b2, NULL);
            _il2d_row_re(b2, y + (d + j * D0) * rp, N2);
        }
        return;
    }
    {
        struct vfft_plan_s *in = h->il2d_row->tcb0 ? h->il2d_row->tcb0 : h->il2d_row->tcb;
        for (j = 0; j < R0; j++)
            _tc_one(in, VFFT_BACKWARD, (vfft_real *)(src + j * 2 * P), y + (d + j * D0) * rp);
    }
}

/* The aligned call (the form of il/real/zttr.h). The stack pointer is set to a chosen residue
 * modulo 64 before the call, so that every frame under the pass lies at one alignment,
 * whatever the stack of the caller: the function is called at (rsp & -64) - (32 + 16 stk).
 * Why: Win64 gives a function a stack aligned to 16 bytes, and the compiler never realigns
 * a frame, so a kernel that spills registers runs at one of several speeds, by the stack
 * pointer of its caller. The first argument is the context of the function itself: the
 * plan, for a pass, or one stage of it, for the calls of the column plan by kernel. It
 * exists for the Win64 ABI with GCC-style assembly only; elsewhere the pass is called
 * directly, and the stack alignment of the plan has no effect.
 *
 * The stub is a function of its own, called as an ordinary function, so that the compiler
 * applies the Win64 rules at the call itself: a callee keeps the low halves of xmm6-15, and
 * the upper halves of ymm6-15 and the volatile registers count as lost. An inline form
 * would have to declare all sixteen vector registers clobbered, because the upper halves
 * cannot be named apart, and every function that holds it would then save and restore
 * xmm6-15 at each call, which costs more than a small transform. The Win64 arguments: h, s
 * and d in rcx, rdx and r8, passed on unchanged; fn in r9; and the offset 32 + 16 stk as
 * the fifth, at [rsp + 40] on entry and at [r12 + 48] after the push of r12, which is
 * callee-saved. The offset is a long long: a long has 32 bits on Win64, and the upper half
 * of its stack slot would not be written. noipa (GCC): the parameters look unused to the
 * compiler, and no pass between functions may change how they are passed. */

//! A pass, or a stage, that the aligned call can enter.
typedef void (*_il2d_rowx_fn)(const void *, const vfft_real *, vfft_real *);
#if defined(_WIN64) && defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#if defined(__clang__)
__attribute__((naked, noinline))
#else
__attribute__((naked, noinline, noipa))
#endif
static void _il2d_rowx_stub(const void *h, const vfft_real *s, vfft_real *d, _il2d_rowx_fn fn, long long ad)
{
    __asm__ volatile(
        "pushq %r12\n\t"
        "movq %rsp, %r12\n\t"
        "movq 48(%r12), %rax\n\t"
        "andq $-64, %rsp\n\t"
        "subq %rax, %rsp\n\t"
        "callq *%r9\n\t"
        "movq %r12, %rsp\n\t"
        "popq %r12\n\t"
        "retq\n\t");
}
//! Calls fn(h, s, d) at the stack alignment stk, 0 to 3.
static inline void _il2d_rowx_call(_il2d_rowx_fn fn, const void *h, const vfft_real *s, vfft_real *d, int stk)
{
    _il2d_rowx_stub(h, s, d, fn, 32 + 16 * (long long)(stk & 3));
}
#else
//! Calls fn(h, s, d) directly: this build has no aligned call.
static inline void _il2d_rowx_call(_il2d_rowx_fn fn, const void *h, const vfft_real *s, vfft_real *d, int stk)
{
    (void)stk;
    fn(h, s, d);
}
#endif

/*! Returns the stack alignment to set for the winner of a race: its best one; or -1, "any",
 *  when its four alignments lie within 3 %, or within 1 ns, which is the cost of the aligned
 *  call itself: no alignment can then pay for the call. Nothing under such a pass spills,
 *  and the pass is called directly. */
static int _il2d_plan_stk(const vfft_real *ns4, int best)
{
    double mn = ns4[0], mx = ns4[0];
    int s;
    for (s = 1; s < 4; s++)
    {
        if (ns4[s] < mn) mn = ns4[s];
        if (ns4[s] > mx) mx = ns4[s];
    }
    return ((mx - mn) < 0.03 * mn || (mx - mn) < 1.0) ? -1 : best;
}
//! Reads a stack alignment from a token: "any" is -1; else 0 to 3, with or without a leading s.
static int _il2d_plan_stk_parse(const char *v)
{
    if (!v || !v[0])
        return 0;
    if (!strcmp(v, "any"))
        return -1;
    return atoi(v[0] == 's' ? v + 1 : v) & 3;
}
//! Writes a stack alignment as a token: "any", or 0 to 3.
static void _il2d_plan_stk_str(int stk, char *buf, size_t cap)
{
    if (stk < 0)
        snprintf(buf, cap, "any");
    else
        snprintf(buf, cap, "%d", stk & 3);
}

/* The threaded row pass: the rows [lo, hi) for each worker. The rows kernel runs over its
 * rows: a lane is one row, and no vector holds values of two rows, so the split gives the
 * same bits. A 1D real plan runs through the clone of worker t, il2d_rxw[t-1]: one plan for
 * each worker, created from the same token, out of the store of the row pass. The plain row
 * pass is not split here: the batch of the row plan threads by itself. Every worker enters
 * its work at the stack alignment of the plan, as the serial pass does. */

//! The argument of one worker of the threaded row pass.
typedef struct
{
    const struct vfft_plan_s *h;
    const vfft_real *s;
    vfft_real *d;
    size_t lo, hi;
    int tid, bwd;
} _il2d_rowx_mt_t;
//! Runs the rows [lo, hi) of one worker.
static void _il2d_rowx_range(const void *v, const vfft_real *s, vfft_real *d)
{
    const _il2d_rowx_mt_t *a = (const _il2d_rowx_mt_t *)v;
    const struct vfft_plan_s *h = a->h;
    const size_t rp = _il2d_rp(h), cpd = _il2d_cpd(h); //! the row pitches of the two planes
    size_t r;
    if (h->il2d_rx_lm)
    {
        if (a->bwd)
            h->il2d_rx_lm(s + a->lo * cpd, NULL, d + a->lo * rp, NULL, NULL, NULL, cpd / 2, 0, rp, 0, a->hi - a->lo);
        else
            h->il2d_rx_lm(s + a->lo * rp, NULL, d + a->lo * cpd, NULL, NULL, NULL, rp, 0, cpd / 2, 0, a->hi - a->lo);
        return;
    }
    {
        struct vfft_plan_s *e = a->tid > 0 ? h->il2d_rxw[a->tid - 1] : h->il2d_rx_eng;
        //! In place, a row is fetched for writing first (_il2d_row_own in il/rank2/il2d_tier.h).
        const int own = s == d && cpd == rp && _il2d_row_owns(h, 1);
        if (a->bwd)
            for (r = a->lo; r < a->hi; r++)
            {
                if (own)
                    _il2d_row_own(d + r * rp, cpd);
                _real_il_exec_any(e, s + r * cpd, d + r * rp);
            }
        else
            for (r = a->lo; r < a->hi; r++)
            {
                if (own)
                    _il2d_row_own(d + r * cpd, cpd);
                _real_il_exec_any(e, s + r * rp, d + r * cpd);
            }
    }
}
//! Enters the work of a worker, at the stack alignment of the plan where it has one.
static void _il2d_rowx_mt_tramp(void *v)
{
    _il2d_rowx_mt_t *a = (_il2d_rowx_mt_t *)v;
    if (a->h->il2d_rx_stk < 0)
        _il2d_rowx_range(a, a->s, a->d);
    else
        _il2d_rowx_call(_il2d_rowx_range, a, a->s, a->d, a->h->il2d_rx_stk);
}
/*! Returns the workers that the row pass can use: the thread count of the plan, as the pool
 *  bounds it; at least two rows for each worker of the rows kernel; and, for a 1D real plan,
 *  no more than its clones allow. 1 means that the pass runs serial: always for the plain
 *  row pass, whose batch threads by itself, and where the race chose one thread (rxw=1). */
static int _il2d_rowx_T(const struct vfft_plan_s *h)
{
    int T;
    if (h->nthreads <= 1 || h->il2d_rx_w1 || (!h->il2d_rx_lm && !h->il2d_rx_eng))
        return 1;
    T = thread_pool_workers_for(h->nthreads);
    if (h->il2d_rx_lm)
    {
        if ((size_t)T > (size_t)h->N / 2)
            T = (int)((size_t)h->N / 2);
    }
    else
    {
        if (T > h->il2d_rxw_n + 1)
            T = h->il2d_rxw_n + 1;
        if (T > h->N)
            T = h->N;
    }
    return T < 1 ? 1 : T;
}
//! Runs the row pass on several threads. Returns 1 when it ran threaded.
static int _il2d_rowx_mt(struct vfft_plan_s *h, const vfft_real *s, vfft_real *d, int bwd)
{
    _il2d_rowx_mt_t a[THREAD_POOL_MAX_DISPATCH];
    const int T = _il2d_rowx_T(h);
    const size_t n1 = (size_t)h->N;
    int t;
    if (T < 2)
        return 0;
    for (t = 0; t < T; t++)
    {
        a[t].h = h; a[t].s = s; a[t].d = d; a[t].tid = t; a[t].bwd = bwd;
        a[t].lo = n1 * (size_t)t / (size_t)T;
        a[t].hi = n1 * (size_t)(t + 1) / (size_t)T;
    }
    thread_pool_run(T, _il2d_rowx_mt_tramp, a, sizeof a[0]); //! the caller runs a[0]
    _vfft_il2d_row_mt_count++;                               //! counted as a threaded row pass
    return 1;
}
//! Runs the R2C row pass of the plan: threaded where it can, else at its stack alignment.
static void _il2d_rowx_fwd(struct vfft_plan_s *h, const vfft_real *sre, vfft_real *dre)
{
    if (_il2d_rowx_mt(h, sre, dre, 0))
        return;
    if (h->il2d_rx_stk < 0)
        _il2d_rowx_body(h, sre, dre);
    else
        _il2d_rowx_call(_il2d_rowx_body, h, sre, dre, h->il2d_rx_stk);
}
//! Runs the C2R row pass of the plan, in the same way.
static void _il2d_rowx_bwd(struct vfft_plan_s *h, const vfft_real *zsrc, vfft_real *dre)
{
    if (_il2d_rowx_mt(h, zsrc, dre, 1))
        return;
    if (h->il2d_rx_stk < 0)
        _il2d_rowx_body_bwd(h, zsrc, dre);
    else
        _il2d_rowx_call(_il2d_rowx_body_bwd, h, zsrc, dre, h->il2d_rx_stk);
}

/*! Fills the request of a single transform of N2, in the direction of the plan: the request
 *  for which the 1D real plans of the row pass are built. */
static void _il2d_rowx_cfg(const vfft_cfg_t *cfg, int N2, vfft_cfg_t *c, struct vfft_wisdom_s *S, int c2r)
{
    memset(c, 0, sizeof *c);
    c->transform = c2r ? VFFT_C2R : VFFT_R2C;
    c->placement = cfg->placement; //! the placement of the plan
    c->rigor = cfg->rigor;
    c->dims = 1;
    c->n[0] = N2;
    c->howmany = 1;
    c->layout = VFI_LAYOUT_IL;
    c->nthreads = 1;
    c->wisdom = (vfft_wisdom *)S; //! the private store of the row pass
    c->wisdom_write = 0;
    c->recalibrate = cfg->recalibrate;
}

/*! Writes the token of a candidate of the row pass: lm for the rows kernel, door for the plain
 *  row pass, or the name of the engine of a 1D real plan with what defines it. */
static void _il2d_rowx_name(vfft_il2p_fn lm, const struct vfft_plan_s *e, char *b, size_t n)
{
    if (lm)
        snprintf(b, n, "lm");
    else if (!e)
        snprintf(b, n, "door");
    else if (e->zrm)
        snprintf(b, n, "zrm");
    else if (e->zrp)
        snprintf(b, n, "zrp_%d.%d_%c", e->zrp->R1, e->zrp->R2, e->zrp->form ? 'b' : 'a');
    else if (e->zttr)
    {
        char cs[32];
        vfft_ztt_chain_str(e->zttr->zt, cs, sizeof cs);
        snprintf(b, n, "zttr_%s_t%zu_s%d", cs, e->zttr->zt->tile, e->zttr->stk);
    }
    else if (e->zrf)
    {
        //! The real flat chain, for an odd N2: written as in VFFT_ZRF, with _ for its /.
        char cs[48];
        vfft_zrf_chain_str(e->zrf->R, e->zrf->K, cs, sizeof cs);
        snprintf(b, n, "zrf_%s%s_w%d", cs, e->zrf->nomsz ? "_t" : "", e->zrf->tile > 0 ? e->zrf->tile : 0);
    }
    else if (e->zrb)
    {
        //! The real Bluestein, for an odd N2: written as in VFFT_ZRB, with _ for its /.
        if (e->zrb->itw > 0)
            snprintf(b, n, "zrb_%d_%s:%s_t%d", e->zrb->M, e->zrb->ikind, e->zrb->ishape, e->zrb->itw);
        else
            snprintf(b, n, "zrb_%d_%s:%s", e->zrb->M, e->zrb->ikind, e->zrb->ishape);
    }
    else
        snprintf(b, n, "zr2c_r%d", e->zr2c_route);
}

/*! Builds the real transform on a complex child (zr2c), with the given placement of its child,
 *  from what the store S holds for it. Returns NULL where S holds nothing for that
 *  placement. S is looked up under the key that _zr2c_bank writes: the placement of the
 *  request of the row (that of the plane, _il2d_rowx_cfg), at one thread. The child of a
 *  plane in place is recorded as in place, and has to be looked up so: looked up as out of
 *  place, it would never be found, and every create would race it again. */
static struct vfft_plan_s *_il2d_rowx_zr2c_from(const vfft_cfg_t *c, struct vfft_wisdom_s *S, int N2, int route)
{
    int r = 0, fmt = 0;
    vw2_zr2c_child_t ch;
    struct vfft_plan_s *e;
    if (S &&
        vw2_real_il_lookup_zr2c(&S->vw2, N2, c->transform == VFFT_C2R, c->placement == VFFT_INPLACE,
                                _vfft_plan_threads(c), &r, &fmt, &ch) &&
        r == route)
    {
        vfft_il_cand_t kc;
        _zr2c_prime_t pr;
        struct vfft_wisdom_s *fsS = NULL;
        _zr2c_cand_of_child(&kc, &ch);
        if (_zr2c_prime_of_child(&pr, &ch) &&
            (ch.route != VFFT_K1_IL_FS || (fsS = _zr2c_fs_store(ch.fs, ch.R1, ch.R2, route)) != NULL) &&
            (e = _zr2c_build_route(c, N2, route, &kc, &pr, fsS)) != NULL)
            return e;
    }
    return NULL;
}
/* The children of zr2c are shared (the shortlist, il/wisdom/wisdom2_child.h). The complex child
 * of a zr2c row engine is raced as a part of a real transform, and that race is the same in
 * every plane with this row length. The store that keeps the shortlists (set where the row
 * pass is planned, below; NULL when there is none) holds what was raced for each placement
 * of the child, on the real row at (N2, placement), under the prefix x<route>_. A plane
 * whose own row holds nothing builds the engine from there, and what is raced here goes
 * there. In every plane the engines are still timed against each other, by the race of
 * the row pass of that plane. */
static struct vfft_wisdom_s *_il2d_rx_sl = NULL;
static const vfft_cfg_t *_il2d_rx_sl_cfg = NULL;
/*! Builds the zr2c engine of a row, with the given placement of its child: from the store of
 *  the row pass (the rx_ tokens on the row of the plan), else from the store of the
 *  shortlists, else by a race of the child as a part of a real transform, which is then
 *  recorded in both. A 1D row is never read. */
static struct vfft_plan_s *_il2d_rowx_zr2c(const vfft_cfg_t *c, struct vfft_wisdom_s *S, int N2, int route)
{
    const int t = c->transform == VFFT_C2R ? VW2_T_C2R : VW2_T_R2C, ip = (c->placement == VFFT_INPLACE);
    struct vfft_plan_s *e = (S && !c->recalibrate) ? _il2d_rowx_zr2c_from(c, S, N2, route) : NULL;
    struct vfft_wisdom_s *X;
    vw2_key_t sk;
    char pre[8];
    if (e)
        return e;
    vfft_shortlist_key(t, N2, ip, 1, &sk); //! the 1D real plans of a row run on one thread
    snprintf(pre, sizeof pre, "x%d_", route);
    if (_il2d_rx_sl && !c->recalibrate)
    {
        X = vfft_child_store_from_row(vfft_child_parent_row(&_il2d_rx_sl->vw2, &sk), pre);
        if (X)
        {
            if (X->vw2.nrec)
                e = _il2d_rowx_zr2c_from(c, X, N2, route);
            vfft_child_store_free(X);
        }
        if (e)
        {
            //! As after a race: the store of the row pass holds the last engine that was built.
            if (S)
                (void)_zr2c_bank(S, c, N2, e, 0.0);
            return e;
        }
    }
    e = _zr2c_build_route(c, N2, route, NULL, NULL, NULL);
    //! What the race chose for the child goes into the store of the row pass.
    if (e && S)
        (void)_zr2c_bank(S, c, N2, e, 0.0);
    //! Raced here: it goes to the shortlists too, for every plane with this row length.
    if (e && _il2d_rx_sl && (X = vfft_child_store_new()) != NULL)
    {
        (void)_zr2c_bank(X, c, N2, e, 0.0);
        if (X->vw2.nrec && vfft_shortlist_ensure(&_il2d_rx_sl->vw2, t, N2, ip, 1) &&
            vfft_child_row_update(&_il2d_rx_sl->vw2, &sk, pre, X) && _il2d_rx_sl_cfg)
            _vw2_persist(_il2d_rx_sl, _il2d_rx_sl_cfg);
        vfft_child_store_free(X);
    }
    return e;
}

/*! Builds the candidate that a token names: the rows kernel into *lm, or a 1D real plan into
 *  *eng. Returns 1 when it is built ("door" has nothing to build), and 0 when the token
 *  names something that does not build here. */
static int _il2d_rowx_build(const vfft_cfg_t *cfg, struct vfft_wisdom_s *S, int N1, int N2, const char *tok,
                            vfft_il2p_fn *lm, struct vfft_plan_s **eng, int c2r)
{
    vfft_cfg_t c;
    *lm = NULL;
    *eng = NULL;
    if (!tok || !tok[0] || !strcmp(tok, "door"))
        return 1;
    /* The rows kernel serves either placement: it can be called with its output over its
     * input, each row onto its own row. Its planes are not declared restrict; every step
     * loads its rows before it stores them; and a single last row runs in both lanes on its
     * own row, and never runs the row before it again. So R2C runs in place on the one
     * plane, and C2R takes its rows from the caller's plane where the columns landed there. */
    if (!strcmp(tok, "lm"))
    {
        *lm = N1 >= 2 ? (c2r ? vfft_il2d_rows_bwd_fn(N2) : vfft_il2d_rows_fn(N2)) : NULL;
        return *lm != NULL;
    }
    _il2d_rowx_cfg(cfg, N2, &c, S, c2r);
    if (!strcmp(tok, "zrm"))
        *eng = N2 <= VFFT_ZRM_MAX_N ? _zrm_build_plan(&c, N2) : NULL;
    else if (!strncmp(tok, "zrp_", 4))
    {
        int R1 = 0, R2 = 0;
        char f = 0;
        if (sscanf(tok + 4, "%d.%d_%c", &R1, &R2, &f) == 3 && (f == 'a' || f == 'b') &&
            R1 > 0 && R2 > 0 && R1 * R2 == N2 && vfft_zrp_pair_ok(N2, R1, R2, f == 'b'))
            *eng = _zrp_build_pair(&c, N2, R1, R2, f == 'b');
    }
    else if (!strncmp(tok, "zr2c_r", 6) && (tok[6] == '0' || tok[6] == '1') && !tok[7])
        *eng = _il2d_rowx_zr2c(&c, S, N2, tok[6] == '1');
    else if (!strncmp(tok, "zttr_", 5))
    {
        int chain[8], nf = 0, stk = 3;
        unsigned long tile = 0;
        const char *q = tok + 5;
        while (*q && nf < 8)
        {
            char *end;
            long v = strtol(q, &end, 10);
            if (end == q)
                break;
            chain[nf++] = (int)v;
            q = end;
            if (*q == '.')
                q++;
            else
                break;
        }
        if (nf >= 2 && q[0] == '_' && q[1] == 't')
        {
            char *end;
            tile = strtoul(q + 2, &end, 10);
            if (end[0] == '_' && end[1] == 's')
                stk = atoi(end + 2);
            *eng = _zttr_build_plan(&c, N2, chain, nf, (size_t)tile, stk);
        }
    }
    else if (!strncmp(tok, "zrf_", 4))
    {
        //! zrf_<chain>[_t]_w<tile>: the real flat chain, for an odd N2 (il/real/zrf.h).
        int R[VFFT_ILFD_MAX_K], K = 0, nomsz = 0, tile = 0;
        long prod = 1;
        const char *q = tok + 4;
        while (*q && K < VFFT_ILFD_MAX_K)
        {
            char *end;
            long v = strtol(q, &end, 10);
            if (end == q || v < 3 || !(v & 1))
                break;
            R[K++] = (int)v;
            prod *= v;
            q = end;
            if (*q == '.')
                q++;
            else
                break;
        }
        if (q[0] == '_' && q[1] == 't' && q[2] == '_')
        {
            nomsz = 1;
            q += 2;
        }
        if (K >= 2 && prod == N2 && q[0] == '_' && q[1] == 'w')
        {
            char *end;
            tile = (int)strtol(q + 2, &end, 10);
            if (!*end && tile >= 0)
                *eng = _zrf_build_plan(&c, N2, R, K, nomsz, tile);
        }
    }
    else if (!strncmp(tok, "zrb_", 4))
    {
        /* zrb_<M>_<kind>:<shape>[_t<tw>]: the real Bluestein, for an odd N2 (il/real/zrb.h). Its
         * inner transform is written as the prime engine writes it (il/rank1/k1_commit.h). The
         * child of a four-step inner plan is read from the 1D real row of N2 in S, at the
         * request of one row (_zrb_build_on_row in il/real/odd_build.h); where S has none, the
         * build measures it, and _il2d_rowx_zrb_bank puts it there. */
        char kind[8], shape[64], *end;
        const char *q = tok + 4, *s;
        size_t n;
        int M = (int)strtol(q, &end, 10), tw = 0;
        if (end != q && *end == '_' && M >= vfft_zrb_min_m(N2))
        {
            s = end + 1;
            n = strcspn(s, ":");
            if (s[n] && n > 0 && n < sizeof kind)
            {
                memcpy(kind, s, n);
                kind[n] = 0;
                s += n + 1;
                n = strcspn(s, "_");
                if (n > 0 && n < sizeof shape)
                {
                    _ilprime_inner_desc_t d;
                    memcpy(shape, s, n);
                    shape[n] = 0;
                    s += n;
                    if (s[0] == '_' && s[1] == 't')
                    {
                        tw = (int)strtol(s + 2, &end, 10);
                        s = end;
                    }
                    if (!*s && tw >= 0 && _ilprime_desc_parse(&d, kind, shape, tw))
                        *eng = _zrb_build_on_row(&c, S ? &S->vw2 : NULL, N2, M, kind, shape, &d);
                }
            }
        }
    }
    return *eng != NULL;
}
/*! Records the real Bluestein e of the row pass on its 1D real row in the store of the row pass
 *  S, with the child of its four-step inner plan: the row from which _il2d_rowx_build reads
 *  that child (the request of one row, _il2d_rowx_cfg). An engine without such a child is
 *  not recorded: its token builds it whole. */
static void _il2d_rowx_zrb_bank(const vfft_cfg_t *cfg, struct vfft_wisdom_s *S, int N2, const struct vfft_plan_s *e, int c2r)
{
    vfft_cfg_t c;
    if (!S || !e || !e->zrb || !e->zrb->inner.fs || !e->zrb->inner.fs->own)
        return;
    _il2d_rowx_cfg(cfg, N2, &c, S, c2r);
    (void)_zrb_bank(&S->vw2, N2, c2r, c.placement == VFFT_INPLACE, _vfft_plan_threads(&c), e, 0.0);
}

//! Frees the clones of a 1D real plan.
static void _il2d_rowx_clones_drop(struct vfft_plan_s **w, int n)
{
    int t;
    if (!w)
        return;
    for (t = 0; t < n; t++)
        if (w[t])
            vfft_destroy((vfft_plan)w[t]);
    free(w);
}
/*! Builds the clones of a 1D real plan of the row pass for T workers: T - 1 of them, one plan
 *  for each worker, each built from the token of the plan out of the store of the row pass,
 *  and never by a race. The token of each clone is checked against that of the plan. On any
 *  failure none is kept, and the plan runs its rows on one thread. Returns 1 when done,
 *  also where there is nothing to clone, and 0 on a failure. */
static int _il2d_rowx_clones(const vfft_cfg_t *cfg, struct vfft_wisdom_s *S, int N1, int N2, const char *tok,
                             int T, int c2r, struct vfft_plan_s ***out, int *out_n)
{
    const int n = (T > THREAD_POOL_MAX_DISPATCH ? THREAD_POOL_MAX_DISPATCH : T) - 1;
    vfft_cfg_t c = *cfg;
    struct vfft_plan_s **arr;
    int t;
    *out = NULL;
    *out_n = 0;
    if (n <= 0 || !tok || !tok[0] || !strcmp(tok, "lm") || !strcmp(tok, "door"))
        return 1;
    c.recalibrate = 0;
    arr = (struct vfft_plan_s **)vfft_plain_calloc((size_t)n, sizeof *arr);
    if (!arr)
        return 0;
    for (t = 0; t < n; t++)
    {
        vfft_il2p_fn lm = NULL;
        char nm[48];
        if (!_il2d_rowx_build(&c, S, N1, N2, tok, &lm, &arr[t], c2r) || lm || !arr[t])
        {
            _vfft_warn("il2d real rows: clone %d of %s failed to build at %dx%d -- the engine runs its rows serial", t, tok, N1, N2);
            _il2d_rowx_clones_drop(arr, t + 1);
            return 0;
        }
        _il2d_rowx_name(NULL, arr[t], nm, sizeof nm);
        if (strcmp(nm, tok))
        {
            _vfft_warn("il2d real rows: clone %d of %s is %s at %dx%d -- the engine runs its rows serial", t, tok, nm, N1, N2);
            _il2d_rowx_clones_drop(arr, t + 1);
            return 0;
        }
    }
    *out = arr;
    *out_n = n;
    return 1;
}

/*! One candidate of the race of the row pass: a candidate at one stack alignment, set on the
 *  plan, and the row pass run in the direction of the plan (backward: from the half-spectrum
 *  plane z to the real plane a). On several threads the clones of the candidate go with it,
 *  and the pass threads. With `whole`, on several threads, the candidate runs the whole
 *  transform as the plan runs it, with the column pass under the choice of the plan. The
 *  measurement then holds the lines that move between the cores from one pass to the next,
 *  which a row pass timed alone never pays for. */
typedef struct
{
    struct vfft_plan_s *h;
    vfft_real *a;           //!< the real plane: the input of R2C, the output of C2R
    vfft_real *z;           //!< the half-spectrum plane
    vfft_il2p_fn lm;
    struct vfft_plan_s *eng;
    struct vfft_plan_s **w; //!< the clones of the plan for the workers, or NULL
    int wn;
    int w1;                 //!< 1: the row pass on one thread, on a threaded plan
    int stk, bwd;
    int whole;              //!< 1: the candidate runs the whole transform
} _il2d_rowx_arm_t;
//! The candidate: sets itself on the plan, and runs the row pass, or the whole transform.
static void _il2d_rowx_arm_run(void *v)
{
    _il2d_rowx_arm_t *c = (_il2d_rowx_arm_t *)v;
    c->h->il2d_rx_lm = c->lm;
    c->h->il2d_rx_eng = c->eng;
    c->h->il2d_rxw = c->w;
    c->h->il2d_rxw_n = c->wn;
    c->h->il2d_rx_w1 = c->w1;
    c->h->il2d_rx_stk = c->stk;
    c->h->il2d_rx_on = 1;
    if (c->bwd)
    {
        if (c->whole)
            _il2d_c2r_whole(c->h, c->z, c->a);
        else
            _il2d_real_rows_bwd(c->h, c->z, c->a);
    }
    else
    {
        _il2d_real_rows_fwd(c->h, c->a, c->z);
        if (c->whole)
            _il2d_real_cols(c->h, c->z, c->z, 0);
    }
}

/*! Records a choice and its stack alignment on the row of the real plan, and saves the store.
 *  Where the plan has no row yet, the row is made first, with the chain of the plan and no
 *  other token, as the create does for the forms (il/rank2/fft2d_create_il.h). */
static void _il2d_real_plan_bank(struct vfft_plan_s *h, struct vfft_wisdom_s *W, const vfft_cfg_t *cfg,
                                 int N1, int N2, int ord, int T, const char *tok, const char *name,
                                 const char *stok, const char *sb, int c2r)
{
    int ok;
    if (!W || W->vw2_off_2d)
        return;
    ok = vw2_2d_rl_tok_sets(&W->vw2, N1, N2, ord, T, tok, name, h->il2d_ip) == 0;
    if (!ok)
    {
        vw2_2d_rl_bank(&W->vw2, N1, N2, c2r, h->il2d_col.R, h->il2d_col.nst, -1, -1, 0,
                       (N1 & (N1 - 1)) ? h->il2d_col.blu : -1, 0.0, ord, T, h->il2d_ip);
        ok = vw2_2d_rl_tok_sets(&W->vw2, N1, N2, ord, T, tok, name, h->il2d_ip) == 0;
    }
    if (ok)
        ok = vw2_2d_rl_tok_sets(&W->vw2, N1, N2, ord, T, stok, sb, h->il2d_ip) == 0;
    if (ok)
        _vw2_persist(W, cfg);
    else
        fprintf(stderr, "vfft: the 2D real %s plan NOT banked at %dx%d -- the cell will re-race\n", tok, N1, N2);
}

/*!
 * @brief Chooses the row pass of a 2D real plan, for one direction: from the environment, from
 *        the row of the plan, or by a race.
 *
 * It runs after the stages of the plan are set: it executes the row pass of the plan. One
 * body serves the two directions. With c2r = 1 it plans the backward row pass, which has
 * tokens, an environment variable and a store of its own.
 *
 * @param h    the plan
 * @param W    the wisdom bundle
 * @param cfg  the request
 * @param N1   the rows
 * @param N2   the columns
 * @param ord  the order in the key of the row
 * @param T    the thread count in the key of the row
 * @param c2r  1 for the backward row pass
 */
static void _il2d_real_rowplan_dir(struct vfft_plan_s *h, struct vfft_wisdom_s *W, const vfft_cfg_t *cfg,
                                   int N1, int N2, int ord, int T, int c2r)
{
    enum { NARMS = VFFT_RACE_MAX_ARMS / 4 };
    const int ip = h->il2d_ip;
    /* cp is the pitch of the half-spectrum plane; RN the size of the real plane, which in place
     * is the one padded plane. */
    const size_t hp1 = (size_t)N2 / 2 + 1, cp = h->il2d_col.rn, CN = 2 * (size_t)N1 * cp;
    const size_t RN = ip ? CN : (size_t)N1 * (size_t)N2;
    const char *log = getenv("VFFT_IL2D_LOG");
    const char *tk_rx = c2r ? "rx_c2r" : "rx", *tk_rxs = c2r ? "rxs_c2r" : "rxs";
    const char *ev = c2r ? "VFFT_IL2D_RX_C2R" : "VFFT_IL2D_RX", *dn = c2r ? "c2r " : "";
    vfft_il2p_fn lm = NULL;
    struct vfft_plan_s *eng = NULL;
    h->il2d_rx_lm = NULL;
    h->il2d_rx_eng = NULL;
    h->il2d_rxw = NULL;
    h->il2d_rxw_n = 0;
    h->il2d_rx_w1 = 0;
    h->il2d_rx_stk = 0;
    h->il2d_rx_on = 0;
    //! The private store of the row pass, filled from the row of the plan (rx_, or rx_c2r_).
    if (!h->il2d_rxS)
    {
        vw2_key_t pk;
        vw2__2d_rl_key(&pk, N1, N2, ord, T, ip);
        h->il2d_rxS = vfft_child_store_for(W ? &W->vw2 : NULL, &pk, c2r ? "rx_c2r_" : "rx_");
    }
    //! 1. The environment: it goes before the store, and nothing is recorded.
    {
        const char *e = vfft_dev_switch(ev);
        if (e && e[0])
        {
            char tok[96], sb[8];
            const char *sl = strchr(e, '/');
            const int w1 = strstr(e, "/w1") != NULL; //! /w1: the row pass on one thread
            size_t n = sl ? (size_t)(sl - e) : strlen(e), k;
            if (!strcmp(e, "off"))
                return;
            if (n >= sizeof tok)
                n = sizeof tok - 1;
            memcpy(tok, e, n);
            tok[n] = 0;
            sb[0] = 0;
            //! The stack alignment, up to a /w1 that may follow.
            if (sl && strncmp(sl + 1, "w1", 2))
            {
                k = strcspn(sl + 1, "/");
                if (k >= sizeof sb)
                    k = sizeof sb - 1;
                memcpy(sb, sl + 1, k);
                sb[k] = 0;
            }
            if (_il2d_rowx_build(cfg, h->il2d_rxS, N1, N2, tok, &lm, &eng, c2r))
            {
                h->il2d_rx_lm = lm;
                h->il2d_rx_eng = eng;
                h->il2d_rx_stk = _il2d_plan_stk_parse(sb);
                h->il2d_rx_w1 = w1;
                h->il2d_rx_on = 1;
                if (eng && h->nthreads > 1 && !w1)
                    (void)_il2d_rowx_clones(cfg, h->il2d_rxS, N1, N2, tok, h->nthreads, c2r, &h->il2d_rxw, &h->il2d_rxw_n);
            }
            else
                _vfft_warn("vfft_create: %s=%s does not build at %dx%d (the row route stands)", ev, e, N1, N2);
            return;
        }
    }
    if (!W || W->vw2_off_2d)
        return;
    //! 2. The choice on the row.
    if (!cfg->recalibrate)
    {
        const char *tok = vw2_2d_rl_tok_gets(&W->vw2, N1, N2, ord, T, tk_rx, ip);
        if (tok)
        {
            const char *sv = vw2_2d_rl_tok_gets(&W->vw2, N1, N2, ord, T, tk_rxs, ip);
            /* rxw=1: the pass runs its rows on one thread on a threaded plan, with no clones: a
             * plane whose rows cost less than handing them to the workers. Where the token is
             * absent, the pass is threaded by ranges of rows. */
            const char *wv = vw2_2d_rl_tok_gets(&W->vw2, N1, N2, ord, T, c2r ? "rxw_c2r" : "rxw", ip);
            const int serial = wv && atoi(wv) == 1;
            if (_il2d_rowx_build(cfg, h->il2d_rxS, N1, N2, tok, &lm, &eng, c2r))
            {
                /* A real Bluestein whose four-step child was not in the store of the row pass
                 * measured it: it goes there now, before the clones below are built from that
                 * store, and with the store onto the row, for the next create. */
                if (_zrb_child_raced(eng))
                    _il2d_rowx_zrb_bank(cfg, h->il2d_rxS, N2, eng, c2r);
                h->il2d_rx_lm = lm;
                h->il2d_rx_eng = eng;
                h->il2d_rx_stk = _il2d_plan_stk_parse(sv);
                h->il2d_rx_w1 = serial && h->nthreads > 1;
                h->il2d_rx_on = 1;
                if (eng && h->nthreads > 1 && !serial)
                    (void)_il2d_rowx_clones(cfg, h->il2d_rxS, N1, N2, tok, h->nthreads, c2r, &h->il2d_rxw, &h->il2d_rxw_n);
                if (log && (eng || lm) && h->nthreads > 1)
                    fprintf(stderr, "[il2d-real] %srows %dx%d T=%d: %s %s\n", dn, N1, N2, h->nthreads, tok,
                            serial ? "serial (rxw=1)" : "threaded by row ranges");
                return;
            }
            //! What the row names no longer builds: the race decides.
        }
    }
    //! 3. The race, in the place of the rows: every candidate at every stack alignment.
    {
        _il2d_rowx_arm_t ctx[4 * NARMS];
        vfft_race_arm_t arms[4 * NARMS];
        char names[NARMS][48], xn[4 * NARMS][56];
        double ns[4 * NARMS];
        _il2d_rowx_arm_t cand[NARMS];
        vfft_cfg_t c;
        int twin_of[NARMS];              //! the threaded original of a serial candidate; else -1
        int na = 0, best = 0, bd = 0, i, s;
        const size_t ON = c2r ? RN : CN; //! the size of the output plane of the pass
        //! Several threads: the candidates run the whole transform (C2R needs its work plane).
        const int whole = h->nthreads > 1 && (!c2r || h->il2d_rscr != NULL);
        vfft_real *a = (vfft_real *)vfft_aligned_alloc((RN + 8) * sizeof(vfft_real));
        /* R2C in place has the one plane. C2R in place: the rows read a half-spectrum plane and
         * write the real plane, and the call in place is checked further down. A C2R whose
         * whole transform may put its columns on the half-spectrum plane (il2d_cip, on several
         * threads: _il2d_c2r_whole) overwrites that plane: it is laid again from zseed before
         * every run, and in place the candidates run on the one plane (a is z), which is how
         * the plan itself runs. */
        const int ipw = ip && !c2r;
        const int dz = c2r && whole && h->il2d_cip, one = dz && ip;
        vfft_real *z = (ipw || one) ? a : (vfft_real *)vfft_aligned_alloc((CN + 8) * sizeof(vfft_real));
        vfft_real *ref = (vfft_real *)vfft_aligned_alloc((ON + 8) * sizeof(vfft_real));
        //! seed and zseed: the saved copies that the planes are laid from before every sample.
        vfft_real *seed = ipw ? (vfft_real *)vfft_aligned_alloc((RN + 8) * sizeof(vfft_real)) : NULL;
        vfft_real *zseed = dz ? (vfft_real *)vfft_aligned_alloc((CN + 8) * sizeof(vfft_real)) : NULL;
        vfft_real *const out = c2r ? a : z;
        _il2d_ip_reset_t rs, rsz;
        if (!a || !z || !ref || (ipw && !seed) || (dz && !zseed))
        {
            vfft_aligned_free(a); if (!ipw && !one) vfft_aligned_free(z); vfft_aligned_free(ref); vfft_aligned_free(seed);
            vfft_aligned_free(zseed);
            return;
        }
        rs.p = a; rs.seed = seed; rs.n = RN + 8;
        {
            unsigned sd = 0x9e3779b9u ^ (unsigned)N1 ^ ((unsigned)N2 << 12);
            size_t j;
            if (!c2r)
                for (j = 0; j < RN + 8; j++)
                {
                    sd = sd * 1664525u + 1013904223u;
                    a[j] = (double)(sd >> 8) / (double)(1u << 24) - 0.5;
                }
            else
            {
                //! A half-spectrum plane, with real DC and Nyquist bins, as a transform expects.
                for (j = 0; j < CN + 8; j++)
                {
                    sd = sd * 1664525u + 1013904223u;
                    z[j] = (double)(sd >> 8) / (double)(1u << 24) - 0.5;
                }
                for (j = 0; j < (size_t)N1; j++)
                    z[j * 2 * cp + 1] = z[j * 2 * cp + 2 * (hp1 - 1) + 1] = 0.0;
            }
            if (ipw)
                memcpy(seed, a, (RN + 8) * sizeof(vfft_real));
            if (dz)
            {
                memcpy(zseed, z, (CN + 8) * sizeof(vfft_real));
                rsz.p = z; rsz.seed = zseed; rsz.n = CN + 8;
            }
        }
        _il2d_rowx_cfg(cfg, N2, &c, h->il2d_rxS, c2r);
#define ROWX_ARM(LM, ENG) do { if (na < NARMS) { \
            cand[na].h = h; cand[na].a = a; cand[na].z = z; cand[na].lm = (LM); cand[na].eng = (ENG); cand[na].stk = 0; \
            cand[na].w = NULL; cand[na].wn = 0; cand[na].w1 = 0; cand[na].whole = whole; \
            cand[na].bwd = c2r; _il2d_rowx_name(cand[na].lm, cand[na].eng, names[na], sizeof names[na]); na++; } \
            else if ((ENG) != NULL) vfft_destroy((vfft_plan)(ENG)); } while (0)
        ROWX_ARM(NULL, NULL); //! candidate 0: the plain row pass
        /* The reference of the check: the plain row pass over the plane. Every candidate is
         * compared with it below. On several threads it is the whole transform. */
        memset(ref, 0, (ON + 8) * sizeof(vfft_real));
        //! In place, the reference runs on a copy of the input plane.
        if (ipw)
        {
            memcpy(ref, seed, (RN + 8) * sizeof(vfft_real));
            cand[0].a = cand[0].z = ref;
        }
        else if (one)
        {
            //! The one plane: the reference runs on a copy of the half-spectrum plane.
            memcpy(ref, zseed, (CN + 8) * sizeof(vfft_real));
            cand[0].a = cand[0].z = ref;
        }
        else if (c2r)
            cand[0].a = ref;
        else
            cand[0].z = ref;
        _il2d_rowx_arm_run(&cand[0]);
        cand[0].a = a;
        cand[0].z = z;
        //! The run of the reference overwrote its half-spectrum plane: it is laid again.
        if (dz && !one)
            memcpy(z, zseed, (CN + 8) * sizeof(vfft_real));
        /* Which engines are candidates follows the parity of N2, by the rules
         * vfft_policy_il2d_rows_even_door and vfft_policy_il2d_rows_odd_door
         * (il/planning/policy_il.h); the range of the one-kernel real transform is its own.
         *
         * The rows kernel is a candidate of every race at a length that has one, odd or even,
         * in either placement: in place, R2C runs it on the one plane, each row onto its own
         * row; C2R runs it from the half-spectrum plane into the real plane. */
        if (N1 >= 2 && (c2r ? vfft_il2d_rows_bwd_fn(N2) : vfft_il2d_rows_fn(N2)))
            ROWX_ARM(c2r ? vfft_il2d_rows_bwd_fn(N2) : vfft_il2d_rows_fn(N2), NULL);
        /* An odd N2: the real engines of odd lengths, in the place of the rows. They are the
         * one-kernel real transform (below, for N2 up to 64), and the real flat chain and the
         * real Bluestein, through the sweeps of il/real/odd_build.h, which choose the chain
         * of the one, and the length and the inner transform of the other. Every candidate
         * of a sweep is checked against the plain row pass of the first row of the plane
         * (the pass alone: on several threads the reference above is the whole transform),
         * and timed in a burst; the two fastest of each sweep join the race. The plain row
         * pass, candidate 0, stays where nothing beats it. */
        if (vfft_policy_il2d_rows_odd_door(N2))
        {
            const size_t xs = (size_t)N2 + 3; //! the row buffers of those sweeps
            const size_t nin = c2r ? 2 * hp1 : (size_t)N2, nchk = c2r ? (size_t)N2 : (size_t)N2 + 1;
            vfft_real *rb = (vfft_real *)vfft_aligned_alloc(xs * sizeof(vfft_real));
            vfft_real *rr = (vfft_real *)vfft_aligned_alloc(xs * sizeof(vfft_real));
            vfft_real *rt = (vfft_real *)vfft_aligned_alloc(xs * sizeof(vfft_real));
            if (rb && rr && rt)
            {
                struct vfft_plan_s *ho[2] = { NULL, NULL };
                memset(rb, 0, xs * sizeof(vfft_real));
                memset(rr, 0, xs * sizeof(vfft_real));
                /* The first row of the plane, and its transform by the plain row pass; the output
                 * plane of the pass is scratch at this point. */
                memcpy(rb, c2r ? z : a, nin * sizeof(vfft_real));
                if (c2r)
                    _il2d_real_rows_bwd_route(h, z, a);
                else
                    _il2d_real_rows_fwd_route(h, a, z);
                memcpy(rr, c2r ? a : z, nchk * sizeof(vfft_real));
                if (_zrf_has_chain(N2) && _zrf_chain_sweep(&c, N2, rb, rr, rt, rb, xs, nchk, ho) > 0)
                {
                    ROWX_ARM(NULL, ho[0]);
                    if (ho[1])
                        ROWX_ARM(NULL, ho[1]);
                }
                ho[0] = ho[1] = NULL;
                if (_zrb_ok(N2) && _zrb_sweep(&c, N2, W, rb, rr, rt, rb, xs, nchk, ho) > 0)
                {
                    ROWX_ARM(NULL, ho[0]);
                    if (ho[1])
                        ROWX_ARM(NULL, ho[1]);
                }
            }
            vfft_aligned_free(rb);
            vfft_aligned_free(rr);
            vfft_aligned_free(rt);
            //! The plain row pass ran on the planes: they are laid again.
            if (ipw)
                memcpy(a, seed, (RN + 8) * sizeof(vfft_real));
            if (dz)
                memcpy(z, zseed, (CN + 8) * sizeof(vfft_real));
        }
        {
            /* The engines of even lengths (zr2c, the real pairs, the real ZTURN-T) are candidates
             * at an even N2 only, by the rule. At an odd N2 their builders would still build,
             * and a zr2c would race its child and record it in the store of the row pass
             * before the check dropped it: so they are not asked. */
            const int even_door = vfft_policy_il2d_rows_even_door(N2);
            struct vfft_plan_s *hz = even_door ? _il2d_rowx_zr2c(&c, h->il2d_rxS, N2, 0) : NULL, *e;
            if (hz)
                ROWX_ARM(NULL, hz);
            if (even_door && (e = _il2d_rowx_zr2c(&c, h->il2d_rxS, N2, 1)) != NULL)
                ROWX_ARM(NULL, e);
            if (N2 <= VFFT_ZRM_MAX_N && (e = _zrm_build_plan(&c, N2)) != NULL)
                ROWX_ARM(NULL, e);
            {
                int pa[VFFT_ZRP_MAX_ARMS][3];
                const int np = even_door ? _zrp_arms(N2, pa, VFFT_ZRP_MAX_ARMS) : 0;
                for (i = 0; i < np; i++)
                    if ((e = _zrp_build_pair(&c, N2, pa[i][0], pa[i][1], pa[i][2])) != NULL)
                        ROWX_ARM(NULL, e);
            }
            /* The candidates of the real ZTURN-T, by its sweep, which checks them against the row
             * of zr2c: the first row of the plane in (real samples, or a half-spectrum row),
             * and its transform out. */
            if (hz && N2 >= 64)
            {
                const size_t xs = (size_t)N2 + 2;
                vfft_real *rb = (vfft_real *)vfft_aligned_alloc(xs * sizeof(vfft_real));
                vfft_real *rr = (vfft_real *)vfft_aligned_alloc(xs * sizeof(vfft_real));
                if (rb && rr)
                {
                    struct vfft_plan_s *ht[VFFT_ZTTR_MAX_ARMS];
                    const vfft_real *s0 = c2r ? z : a;
                    int nt;
                    _exec_zr2c(hz, s0, rr);
                    nt = _zttr_sweep(&c, N2, s0, rr, rb, s0, xs, c2r ? (size_t)N2 : xs, ht);
                    for (i = 0; i < nt; i++)
                        ROWX_ARM(NULL, ht[i]);
                }
                vfft_aligned_free(rb); vfft_aligned_free(rr);
            }
        }
#undef ROWX_ARM
        //! The check: the plane of every candidate against that of the plain row pass (ref).
        {
            int keep = 1;
            for (i = 1; i < na; i++)
            {
                double e;
                if (ipw)
                    memcpy(a, seed, (RN + 8) * sizeof(vfft_real));
                else if (one)
                    memcpy(z, zseed, (CN + 8) * sizeof(vfft_real));
                else
                {
                    memset(out, 0, ON * sizeof(vfft_real));
                    if (dz)
                        memcpy(z, zseed, (CN + 8) * sizeof(vfft_real));
                }
                _il2d_rowx_arm_run(&cand[i]);
                //! In place, the pad is no part of the transform: only the rows are compared.
                e = (ip && c2r) ? _il2d_relerr_rows(out, ref, (size_t)N1, (size_t)N2, _il2d_rp(h), _il2d_rp(h)) : _zrpr_relerr(out, ref, ON);
                if (e < 1e-10)
                {
                    if (keep != i)
                    {
                        cand[keep] = cand[i];
                        memcpy(names[keep], names[i], sizeof names[keep]);
                    }
                    keep++;
                }
                else
                {
                    fprintf(stderr, "[il2d-real] %srows %dx%d: %s FAILS the gate (rel %.2e) -- dropped\n", dn, N1, N2, names[i], e);
                    if (cand[i].eng)
                        vfft_destroy((vfft_plan)cand[i].eng);
                }
            }
            na = keep;
        }
        /* The call in place too: in the form in the caller's spectrum, the rows read the plane
         * that they write, row by row. Every candidate, the rows kernel included, runs from a
         * copy of the half-spectrum plane onto itself, and is compared with the reference. */
        if (ip && c2r)
        {
            vfft_real *w = (vfft_real *)vfft_aligned_alloc((CN + 8) * sizeof(vfft_real));
            const size_t rp = _il2d_rp(h);
            int keep = 1;
            for (i = 1; w && i < na; i++)
            {
                vfft_real *sa = cand[i].a, *sz = cand[i].z, e;
                memcpy(w, dz ? zseed : z, (CN + 8) * sizeof(vfft_real));
                cand[i].a = w; cand[i].z = w;
                _il2d_rowx_arm_run(&cand[i]);
                cand[i].a = sa; cand[i].z = sz;
                e = _il2d_relerr_rows(w, ref, (size_t)N1, (size_t)N2, rp, rp);
                if (e < 1e-10)
                {
                    if (keep != i)
                    {
                        cand[keep] = cand[i];
                        memcpy(names[keep], names[i], sizeof names[keep]);
                    }
                    keep++;
                }
                else
                {
                    fprintf(stderr, "[il2d-real] c2r rows %dx%d: %s in place (row by row) FAILS the gate (rel %.2e) -- dropped\n", N1, N2, names[i], e);
                    if (cand[i].eng)
                        vfft_destroy((vfft_plan)cand[i].eng);
                }
            }
            if (w)
                na = keep;
            vfft_aligned_free(w);
        }
        /* Several threads: every 1D real plan among the candidates gets its clones, and its
         * threaded pass is checked against the reference too. The clones give the output of
         * the plan by construction; the check confirms it. */
        if (h->nthreads > 1)
        {
            for (i = 1; i < na; i++)
                if (cand[i].eng)
                {
                    double e;
                    if (!_il2d_rowx_clones(cfg, h->il2d_rxS, N1, N2, names[i], h->nthreads, c2r, &cand[i].w, &cand[i].wn))
                        continue; //! no clones: its rows run on one thread
                    if (ipw)
                        memcpy(a, seed, (RN + 8) * sizeof(vfft_real));
                    else if (one)
                        memcpy(z, zseed, (CN + 8) * sizeof(vfft_real));
                    else
                    {
                        memset(out, 0, ON * sizeof(vfft_real));
                        if (dz)
                            memcpy(z, zseed, (CN + 8) * sizeof(vfft_real));
                    }
                    _il2d_rowx_arm_run(&cand[i]);
                    e = (ip && c2r) ? _il2d_relerr_rows(out, ref, (size_t)N1, (size_t)N2, _il2d_rp(h), _il2d_rp(h)) : _zrpr_relerr(out, ref, ON);
                    if (!(e < 1e-10))
                    {
                        fprintf(stderr, "[il2d-real] %srows %dx%d T=%d: %s threaded FAILS the gate (rel %.2e) -- its clones dropped\n",
                                dn, N1, N2, h->nthreads, names[i], e);
                        _il2d_rowx_clones_drop(cand[i].w, cand[i].wn);
                        cand[i].w = NULL;
                        cand[i].wn = 0;
                    }
                }
        }
        for (i = 0; i < NARMS; i++)
            twin_of[i] = -1;
        /* The same candidate on one thread. At an odd N2, every threaded 1D real plan is raced on
         * one thread too: the same plan without clones, with its rows serial on the threaded
         * plan, and the whole transform timed as the plan runs it. On a plane of short rows,
         * handing the rows to the workers moves the plane between cores for little work, and
         * the serial pass can be several times faster. When it wins, rxw=1 is recorded. */
        if (h->nthreads > 1 && vfft_policy_il2d_rows_odd_door(N2))
        {
            const int n0 = na;
            for (i = 1; i < n0 && na < NARMS; i++)
                if (cand[i].eng && cand[i].wn > 0)
                {
                    cand[na] = cand[i];
                    cand[na].w = NULL;
                    cand[na].wn = 0;
                    cand[na].w1 = 1;
                    memcpy(names[na], names[i], sizeof names[na]);
                    twin_of[na] = i;
                    na++;
                }
        }
        /* The rows kernel on one thread. On several threads the kernel splits its rows by ranges
         * wherever a worker gets two rows (_il2d_rowx_T). It is raced on one thread too, as
         * the plans of an odd N2 are, on the whole transform as the plan runs it: on a small
         * plane, handing the rows to the workers costs more than the rows. When the serial
         * pass wins, rxw=1 is recorded. */
        if (h->nthreads > 1 && N1 >= 4)
        {
            const int n0 = na;
            for (i = 1; i < n0 && na < NARMS; i++)
                if (cand[i].lm)
                {
                    cand[na] = cand[i];
                    cand[na].w1 = 1;
                    memcpy(names[na], names[i], sizeof names[na]);
                    twin_of[na] = i;
                    na++;
                }
        }
        for (i = 0; i < na; i++)
            for (s = 0; s < 4; s++)
            {
                const int x = 4 * i + s;
                ctx[x] = cand[i];
                ctx[x].stk = s;
                snprintf(xn[x], sizeof xn[x], "%s/s%d%s", names[i], s, twin_of[i] >= 0 ? "/w1" : "");
                arms[x].name = xn[x]; arms[x].run = _il2d_rowx_arm_run; arms[x].ctx = &ctx[x];
            }
        {
            double t0, est;
            int reps;
            _vfft_create_race_count++;
            _il2d_rowx_arm_run(&ctx[0]);
            t0 = vfft_now_ns();
            _il2d_rowx_arm_run(&ctx[0]);
            est = vfft_now_ns() - t0;
            reps = (int)(3.0e5 / (est > 1.0 ? est : 1.0));
            if (reps < 1) reps = 1;
            if (reps > 4096) reps = 4096;
            //! A plane transformed onto itself grows with every pass: few runs keep it finite.
            if ((ipw || dz) && reps > 32) reps = 32;
            /* The median of 9 alternated rounds. Threaded candidates have the protocol of the
             * threaded races: the minimum of 3, two untimed passes of each first, and no pause,
             * because the pool parks its workers during a pause. */
            {
                vfft_race_proto_t proto = { 9, reps, VFFT_RACE_MEDIAN, 1, 1, NULL, NULL, 1 };
                //! A plane that the candidates overwrite is laid again before every sample.
                if (ipw)
                {
                    proto.reset = _il2d_ip_reset;
                    proto.reset_ctx = &rs;
                }
                else if (dz)
                {
                    proto.reset = _il2d_ip_reset;
                    proto.reset_ctx = &rsz;
                }
                if (h->nthreads > 1)
                {
                    proto.rounds = 3; proto.agg = VFFT_RACE_MIN; proto.alternate = 0; proto.warm = 2; proto.pace = 0;
                }
                vfft_race_run(&proto, arms, 4 * na, ns);
            }
            for (i = 1; i < 4 * na; i++)
                if (ns[i] < ns[best]) best = i;
            for (s = 1; s < 4; s++)
                if (ns[s] < ns[bd]) bd = s;
            //! To win, a candidate beats the plain row pass at its best alignment by the margin.
            if (best / 4 != 0 && !vfft_race_beats(ns[best], ns[bd], VFFT_RACE_HYST))
                best = bd;
            if (log)
            {
                fprintf(stderr, "[il2d-real] %srows %dx%d row plan race: reps=%d |", dn, N1, N2, reps);
                for (i = 0; i < na; i++)
                {
                    int bs = 0;
                    for (s = 1; s < 4; s++)
                        if (ns[4 * i + s] < ns[4 * i + bs]) bs = s;
                    fprintf(stderr, " %s%s=%.0f(s%d;%.0f/%.0f/%.0f/%.0f)", names[i], twin_of[i] >= 0 ? "/w1" : "",
                            ns[4 * i + bs], bs, ns[4 * i], ns[4 * i + 1], ns[4 * i + 2], ns[4 * i + 3]);
                }
                fprintf(stderr, " -> %s\n", xn[best]);
            }
        }
        /* The losers are freed. A candidate on one thread owns nothing: its plan is that of its
         * threaded original. When it wins, the plan of the original stays on the plan, and
         * the clones of that plan are freed. */
        {
            const int wi = best / 4, wo = twin_of[wi] >= 0 ? twin_of[wi] : wi;
            for (i = 1; i < na; i++)
            {
                if (twin_of[i] >= 0 || !cand[i].eng)
                    continue;
                if (i == wo)
                {
                    if (wi != wo)
                        _il2d_rowx_clones_drop(cand[i].w, cand[i].wn);
                    continue;
                }
                _il2d_rowx_clones_drop(cand[i].w, cand[i].wn);
                vfft_destroy((vfft_plan)cand[i].eng);
            }
        }
        h->il2d_rx_lm = ctx[best].lm;
        h->il2d_rx_eng = ctx[best].eng;
        h->il2d_rxw = ctx[best].w;
        h->il2d_rxw_n = ctx[best].wn;
        h->il2d_rx_w1 = ctx[best].w1;
        h->il2d_rx_stk = _il2d_plan_stk(&ns[4 * (best / 4)], ctx[best].stk);
        h->il2d_rx_on = 1;
        /* The child of the winner is recorded in the store of the row pass: it goes on the row.
         * That is the complex child of zr2c, and the child of the four-step inner plan of a
         * real Bluestein. */
        if (h->il2d_rx_eng && h->il2d_rx_eng->zr2c_kid && h->il2d_rxS)
            (void)_zr2c_bank(h->il2d_rxS, &c, N2, h->il2d_rx_eng, 0.0);
        else
            _il2d_rowx_zrb_bank(cfg, h->il2d_rxS, N2, h->il2d_rx_eng, c2r);
        if (log && h->il2d_rx_stk < 0)
            fprintf(stderr, "[il2d-real] %srows %dx%d: %s is stack-insensitive -> any\n", dn, N1, N2, names[best / 4]);
        /* On several threads the row pass is chosen by its threaded time. After a failed allocation
         * a candidate may have run with too few clones, and the choice is not stored. */
        const int store = h->nthreads <= 1 || !vfft_alloc_failed();
        if (store)
        {
            char sb[8];
            _il2d_plan_stk_str(h->il2d_rx_stk, sb, sizeof sb);
            _il2d_real_plan_bank(h, W, cfg, N1, N2, ord, T, tk_rx, names[best / 4], tk_rxs, sb, c2r);
        }
        if (store && h->nthreads > 1 && (h->il2d_rx_eng || h->il2d_rx_lm) && W && !W->vw2_off_2d &&
            vw2_2d_rl_tok_sets(&W->vw2, N1, N2, ord, T, c2r ? "rxw_c2r" : "rxw", twin_of[best / 4] >= 0 ? "1" : "0",
                               h->il2d_ip) == 0)
            _vw2_persist(W, cfg); //! rxw=, beside rx=: the rows on one thread, or threaded
        vfft_aligned_free(a); if (!ipw && !one) vfft_aligned_free(z); vfft_aligned_free(ref); vfft_aligned_free(seed);
        vfft_aligned_free(zseed);
    }
}
//! Chooses the row pass of R2C.
static void _il2d_real_rowplan(struct vfft_plan_s *h, struct vfft_wisdom_s *W, const vfft_cfg_t *cfg,
                               int N1, int N2, int ord, int T)
{
    //! The store of the shortlists, for the children of zr2c (_il2d_rowx_zr2c).
    _il2d_rx_sl = _il2d_shortlist_store(W, cfg, &_il2d_rx_sl_cfg);
    _il2d_real_rowplan_dir(h, W, cfg, N1, N2, ord, T, 0);
    _il2d_rx_sl = NULL;
    _il2d_rx_sl_cfg = NULL;
}
/*! Chooses the row pass of C2R: the backward row pass, from the half-spectrum rows to the real
 *  rows, raced in the place of the rows and recorded as rx_c2r= and rxs_c2r=. */
static void _il2d_real_rowplan_c2r(struct vfft_plan_s *h, struct vfft_wisdom_s *W, const vfft_cfg_t *cfg,
                                   int N1, int N2, int ord, int T)
{
    _il2d_rx_sl = _il2d_shortlist_store(W, cfg, &_il2d_rx_sl_cfg);
    _il2d_real_rowplan_dir(h, W, cfg, N1, N2, ord, T, 1);
    _il2d_rx_sl = NULL;
    _il2d_rx_sl_cfg = NULL;
}

/* The column plan of a 2D real plan, for R2C and for C2R. The serial column pass has the same
 * weakness as the row pass: its kernels spill registers from radix 16 on, so the pass runs
 * at one of several speeds, by the stack pointer of its caller. And the pass has forms.
 *
 * The forms:
 *   plain, strided, staged   the chain of the plan: without a redirected last stage; or with
 *          the last stage of a natural chain at its natural stride, or through the staging.
 *          The staged form is ahead on planes larger than the L1, and the stage at its
 *          natural stride inside the L1.
 *   b816, b448   the whole pass as one kernel call: the blocked column kernel of N1 points
 *          (N1 = 128: two passes of 8 x 16, or three of 4 x 4 x 8). It works in place and
 *          gives natural order by construction, with no second plane; the second plane is
 *          what makes the natural chain slower once the plane and the scratch leave the L1.
 *          The forward kernels serve R2C, and their backward forms C2R. The chain stays the
 *          chain of the plan, and the threaded walks run it. The kernel is checked against
 *          the plane of the chain before it races.
 *
 * The stack alignment is a matter of each kernel. Which residue is the fast one follows the
 * frame of a kernel, and the stages of a chain disagree: one alignment for the whole pass is
 * a compromise between them. So the plan can hold one alignment for each stage of the chain,
 * with each stage entered through an aligned call of its own. The race times every form at
 * the four alignments, with one alignment for the whole pass. Then, where the winner is a
 * chain of two stages or more (always the natural one) whose pass depends on the alignment,
 * it times the four alignments of each stage with the others held, and keeps the alignments
 * by stage when they beat the best single alignment by 3 %. A stage, or a pass, whose four
 * alignments tie is called directly ("any"). The pass as one kernel call has one alignment.
 *
 * The tokens on the row of the real plan, for R2C:
 *   cx=   plain | strided | staged | b816 | b448
 *   cxs=  one alignment for the pass, 0 to 3 or any; or one for each stage of the chain,
 *         joined by dots: 2.any.0
 * VFFT_IL2D_CX=<cx>[/<cxs>] sets the form by hand (s<n> is read as well), and
 * VFFT_IL2D_CX=off leaves the pass without a column plan. A prime column (the Bluestein, the
 * turned prime pass) keeps its own pass.
 *
 * On several threads the plan races and runs as the plan threads its columns: the one kernel
 * by ranges of columns, and the chain through the threaded column pass of
 * il/rank2/il2d_tier.h, with the last stage in the form of the plan and the one alignment
 * of the pass for the work of every worker; there are no alignments by stage. The choice is
 * recorded on the row of that thread count, as every token of a real plan is.
 *
 * C2R has the same plan over the backward pass: the chain in reverse, out of place from the
 * caller's plane onto the work plane. Its forms are plain and strided (the last stage
 * gathers the natural rows at its stride into the scratch, and the middle stages run in
 * reverse) and the backward one-kernel forms (b816, b448); the alignments by stage are
 * indexed by the stage of the chain, as for R2C. There is no staged form for the backward
 * pass: the gather costs little at the pitch of the half-spectrum plane, where rows do not
 * meet in the same cache sets, and a staging would only add moves. It is raced on the
 * backward pass of the plan, and recorded as cx_c2r= and cxs_c2r=; VFFT_IL2D_CX_C2R sets it
 * by hand, as VFFT_IL2D_CX does for R2C. */

/*! The R2C column pass in the form of the plan: the whole pass as one kernel call, or the
 *  chain, with its last stage staged or at its natural stride. */
static void _il2d_colx_body(const void *v, const vfft_real *src, vfft_real *dst)
{
    const struct vfft_plan_s *h = (const struct vfft_plan_s *)v;
    const vfft_ilcol_t *c = &h->il2d_col;
    //! The whole pass as one kernel call: the N1 legs are a row pitch apart, over all the columns.
    if (h->il2d_cx_leaf)
    {
        h->il2d_cx_leaf(src, NULL, dst, NULL, NULL, NULL, c->rn, 0, c->rn, 0, c->rn);
        return;
    }
    _il2d_col_exec_st(c, src, dst, 0, (c->nat && h->il2d_cx_st) ? c->natstage : NULL);
}
//! The C2R column pass: the backward one-kernel form, or the chain in reverse, in its form.
static void _il2d_colx_body_bwd(const void *v, const vfft_real *src, vfft_real *dst)
{
    const struct vfft_plan_s *h = (const struct vfft_plan_s *)v;
    const vfft_ilcol_t *c = &h->il2d_col;
    //! The work plane of the plan may lie at its raced pitch (il/rank2/il2d_real_pitch.h).
    const size_t Po = (dst == h->il2d_rscr && h->il2d_rscr_P) ? h->il2d_rscr_P : c->rn;
    if (h->il2d_cx_leaf)
    {
        h->il2d_cx_leaf(src, NULL, dst, NULL, NULL, NULL, c->rn, 0, Po, 0, c->rn);
        return;
    }
    /* The kernel of a chain of one stage, out of place at the pitch of the work plane: a raced
     * pitch is for a pass of one kernel only. */
    if (Po != c->rn)
    {
        c->b[0](src, NULL, dst, NULL, NULL, NULL, c->rn, 0, Po, 0, c->rn);
        return;
    }
    _il2d_col_exec_st(c, src, dst, 1, NULL); //! the last stage gathers at its stride: no staging
}

/* One stage of the chain under a call of its own: the natural forward pass
 * (_il2d_col_pass_nat), a stage at a time. The kernels, the calls and their order are the
 * same, so the values are the same bit for bit. A chain of two stages or more of a 2D real
 * plan is always the natural one. */

//! One stage of the column plan: the plan, and the number of the stage.
typedef struct
{
    const struct vfft_plan_s *h;
    int s;
} _il2d_cxk_t;
//! Runs stage s of the chain over the whole plane.
static void _il2d_cxk_stage(const void *v, const vfft_real *src, vfft_real *dst)
{
    const _il2d_cxk_t *k = (const _il2d_cxk_t *)v;
    const vfft_ilcol_t *c = &k->h->il2d_col;
    _il2d_col_stages(src, dst, c->N, c->rn, k->s, k->s + 1, c->R, c->L, c->f, c->tf, 0);
}
//! Runs the last stage, redirected to natural order, over all its blocks.
static void _il2d_cxk_natleaf(const void *v, const vfft_real *scr, vfft_real *dst)
{
    const _il2d_cxk_t *k = (const _il2d_cxk_t *)v;
    const struct vfft_plan_s *h = k->h;
    const vfft_ilcol_t *c = &h->il2d_col;
    const int Rl = c->R[c->nst - 1];
    _il2d_nat_leaf_range(scr, dst, c->N, c->rn, c->rn, Rl, c->f[c->nst - 1], c->natperm, 0, (size_t)(c->N / Rl), 0,
                         h->il2d_cx_st ? c->natstage : NULL);
}
//! Calls a stage at its stack alignment; directly where the alignment is "any".
static inline void _il2d_cxk_run(_il2d_rowx_fn fn, const _il2d_cxk_t *k, const vfft_real *s, vfft_real *d, int stk)
{
    if (stk < 0)
        fn(k, s, d);
    else
        _il2d_rowx_call(fn, k, s, d, stk);
}
/*! The forward pass, a stage at a time, each at its own stack alignment: the stages before
 *  the last one into natscr, and the last stage from natscr to dst. */
static void _il2d_colx_perk(const struct vfft_plan_s *h, const vfft_real *src, vfft_real *dst)
{
    const vfft_ilcol_t *c = &h->il2d_col;
    const signed char *ks = h->il2d_cx_ks;
    const int nst = c->nst;
    _il2d_cxk_t k;
    int s;
    k.h = h;
    for (s = 0; s < nst - 1; s++)
    {
        k.s = s;
        _il2d_cxk_run(_il2d_cxk_stage, &k, s == 0 ? src : c->natscr, c->natscr, ks[s]);
    }
    k.s = nst - 1;
    _il2d_cxk_run(_il2d_cxk_natleaf, &k, c->natscr, dst, ks[nst - 1]);
}
/* The threaded column pass of the column plan. Where the plan threads its columns, the form of
 * the plan runs threaded: the one kernel by ranges of columns (a column is one lane, so the
 * split gives the same bits), and the chain through the threaded column pass of
 * il/rank2/il2d_tier.h, with the last stage in the form of the plan (at its natural stride,
 * or through the staging slot of each worker) and the one stack alignment of the pass for
 * the work of every worker. The alignments by stage belong to a serial plan: a pass that
 * runs threaded has one alignment. */

//! The argument of one worker of the one-kernel pass by ranges of columns.
typedef struct
{
    const struct vfft_plan_s *h;
    const vfft_real *src;
    vfft_real *dst;
    size_t lo, hi;
} _il2d_colx_mt_t;
//! Runs the one kernel over the columns [lo, hi) of one worker.
static void _il2d_colx_leaf_range(const void *v, const vfft_real *src, vfft_real *dst)
{
    const _il2d_colx_mt_t *a = (const _il2d_colx_mt_t *)v;
    const vfft_ilcol_t *c = &a->h->il2d_col;
    a->h->il2d_cx_leaf(src + 2 * a->lo, NULL, dst + 2 * a->lo, NULL, NULL, NULL, c->rn, 0, c->rn, 0, a->hi - a->lo);
}
//! Enters that work, at the stack alignment of the pass where it has one.
static void _il2d_colx_leaf_tramp(void *v)
{
    _il2d_colx_mt_t *a = (_il2d_colx_mt_t *)v;
    if (a->h->il2d_cx_stk < 0)
        _il2d_colx_leaf_range(a, a->src, a->dst);
    else
        _il2d_rowx_call(_il2d_colx_leaf_range, a, a->src, a->dst, a->h->il2d_cx_stk);
}
/*! Runs the column pass of the column plan on several threads, where the plan threads its
 *  columns. Returns 0 when it did not run threaded: the caller then runs the serial form. */
static int _il2d_colx_mt(struct vfft_plan_s *h, const vfft_real *src, vfft_real *dst, int reverse)
{
    int T;
    if (h->nthreads <= 1 || !h->il2d_col.colmt)
        return 0;
    T = thread_pool_workers_for(h->nthreads);
    if (h->il2d_cx_leaf)
    {
        _il2d_colx_mt_t a[THREAD_POOL_MAX_DISPATCH];
        const size_t cols = h->il2d_col.rn;
        int t;
        //! The columns by _il2d_lanes_cut: at whole cache lines, or vectors on rows that are not whole lines apart.
        T = _il2d_lanes_team(cols, T);
        if (T < 2)
            return 0;
        for (t = 0; t < T; t++)
        {
            a[t].h = h; a[t].src = src; a[t].dst = dst;
            a[t].lo = _il2d_lanes_cut(cols, T, t);
            a[t].hi = _il2d_lanes_cut(cols, T, t + 1);
        }
        thread_pool_run(T, _il2d_colx_leaf_tramp, a, sizeof a[0]); //! the caller runs a[0]
        _vfft_il2d_col_mt_count++;
        return 1;
    }
    //! A plan with alignments by stage is a serial plan.
    if (h->il2d_cx_perk)
        return 0;
    return _il2d_real_cols_mt(h, src, dst, reverse, h->nthreads);
}
//! Runs the R2C column pass of the column plan: threaded where it can, else in its serial form.
static void _il2d_colx_fwd(struct vfft_plan_s *h, const vfft_real *src, vfft_real *dst)
{
    if (_il2d_colx_mt(h, src, dst, 0))
        return;
    if (h->il2d_cx_perk)
        _il2d_colx_perk(h, src, dst);
    else if (h->il2d_cx_stk < 0)
        _il2d_colx_body(h, src, dst);
    else
        _il2d_rowx_call(_il2d_colx_body, h, src, dst, h->il2d_cx_stk);
}

/* The backward pass, a stage at a time: the natural backward pass (_il2d_col_pass_nat). The
 * last stage gathers the natural source into the scratch at its stride, the middle stages
 * run in reverse order in place, and stage 0 goes from the scratch to the destination. The
 * kernels, the calls and their order are the same: the same bits. */

//! Runs stage s of the chain, backward, over the whole plane.
static void _il2d_cxk_stage_bwd(const void *v, const vfft_real *src, vfft_real *dst)
{
    const _il2d_cxk_t *k = (const _il2d_cxk_t *)v;
    const vfft_ilcol_t *c = &k->h->il2d_col;
    _il2d_col_stages(src, dst, c->N, c->rn, k->s, k->s + 1, c->R, c->L, c->b, c->tb, 1);
}
//! Runs the backward last stage: the gather from natural order, over all its blocks.
static void _il2d_cxk_natleaf_bwd(const void *v, const vfft_real *src, vfft_real *scr)
{
    const _il2d_cxk_t *k = (const _il2d_cxk_t *)v;
    const struct vfft_plan_s *h = k->h;
    const vfft_ilcol_t *c = &h->il2d_col;
    const int Rl = c->R[c->nst - 1];
    _il2d_nat_leaf_range(src, scr, c->N, c->rn, c->rn, Rl, c->b[c->nst - 1], c->natperm, 0, (size_t)(c->N / Rl), 1, NULL);
}
//! The backward pass, a stage at a time, each at its own stack alignment.
static void _il2d_colx_perk_bwd(const struct vfft_plan_s *h, const vfft_real *src, vfft_real *dst)
{
    const vfft_ilcol_t *c = &h->il2d_col;
    const signed char *ks = h->il2d_cx_ks;
    const int nst = c->nst;
    _il2d_cxk_t k;
    int s;
    k.h = h;
    k.s = nst - 1;
    _il2d_cxk_run(_il2d_cxk_natleaf_bwd, &k, src, c->natscr, ks[nst - 1]);
    for (s = nst - 2; s >= 0; s--)
    {
        k.s = s;
        _il2d_cxk_run(_il2d_cxk_stage_bwd, &k, c->natscr, s == 0 ? dst : c->natscr, ks[s]);
    }
}
//! Runs the C2R column pass of the column plan: threaded where it can, else in its serial form.
static void _il2d_colx_bwd(struct vfft_plan_s *h, const vfft_real *src, vfft_real *dst)
{
    if (_il2d_colx_mt(h, src, dst, 1))
        return;
    if (h->il2d_cx_perk)
        _il2d_colx_perk_bwd(h, src, dst);
    else if (h->il2d_cx_stk < 0)
        _il2d_colx_body_bwd(h, src, dst);
    else
        _il2d_rowx_call(_il2d_colx_body_bwd, h, src, dst, h->il2d_cx_stk);
}

//! Clears the column plan from the plan.
static void _il2d_colx_reset(struct vfft_plan_s *h)
{
    h->il2d_cx_on = h->il2d_cx_st = h->il2d_cx_stk = h->il2d_cx_perk = 0;
    h->il2d_cx_leaf = NULL;
    memset(h->il2d_cx_ks, 0, sizeof h->il2d_cx_ks);
}
//! Writes cxs as text: the one alignment of the pass, or one for each stage, joined by dots.
static void _il2d_colx_stk_str(const struct vfft_plan_s *h, char *buf, size_t cap)
{
    int s;
    size_t l = 0;
    if (!h->il2d_cx_perk)
    {
        _il2d_plan_stk_str(h->il2d_cx_stk, buf, cap);
        return;
    }
    buf[0] = 0;
    for (s = 0; s < h->il2d_col.nst && l + 6 < cap; s++)
    {
        if (s)
            buf[l++] = '.';
        _il2d_plan_stk_str(h->il2d_cx_ks[s], buf + l, cap - l);
        l += strlen(buf + l);
    }
}
/*! Sets a cxs value on the plan, whose form is set already. Returns 0 when the value is no
 *  list of alignments for the pass of this plan: the caller then races. */
static int _il2d_colx_stk_set(struct vfft_plan_s *h, const char *v)
{
    const int nst = h->il2d_col.nst;
    int s = 0;
    h->il2d_cx_perk = 0;
    if (!v || !strchr(v, '.'))
    {
        h->il2d_cx_stk = _il2d_plan_stk_parse(v);
        return 1;
    }
    if (h->il2d_cx_leaf || !h->il2d_col.nat || nst < 2)
        return 0; //! one kernel: one alignment only
    while (*v && s < nst)
    {
        char e[8];
        int l = 0;
        while (*v && *v != '.' && l < 7)
            e[l++] = *v++;
        e[l] = 0;
        if (!l || (*v && *v != '.'))
            return 0;
        if (*v == '.')
            v++;
        if (strcmp(e, "any"))
        {
            const char *d = (e[0] == 's') ? e + 1 : e;
            if (d[0] < '0' || d[0] > '3' || d[1])
                return 0;
        }
        h->il2d_cx_ks[s++] = (signed char)_il2d_plan_stk_parse(e);
    }
    if (*v || s != nst)
        return 0;
    h->il2d_cx_perk = 1;
    h->il2d_cx_stk = 0;
    return 1;
}
/*! Sets a form on the plan from its name, of n characters: a form of the chain, or a
 *  one-kernel form that N1 has (the backward one for C2R). Returns 0 when it is neither. */
static int _il2d_colx_form_set(struct vfft_plan_s *h, const char *name, size_t n,
                               const char *const *fname, int nf, const char *const *lname, int nl, int c2r)
{
    int f;
    h->il2d_cx_leaf = NULL;
    h->il2d_cx_st = 0;
    for (f = 0; f < nf; f++)
        if (strlen(fname[f]) == n && !strncmp(name, fname[f], n))
        {
            h->il2d_cx_st = f;
            return 1;
        }
    for (f = 0; f < nl; f++)
        if (strlen(lname[f]) == n && !strncmp(name, lname[f], n))
        {
            h->il2d_cx_leaf = c2r ? vfft_il2p_col_leaf_bwd_fn(h->il2d_col.N, lname[f])
                                  : vfft_il2p_col_leaf_fn(h->il2d_col.N, lname[f]);
            return h->il2d_cx_leaf != NULL;
        }
    return 0;
}

//! One candidate of the race of the column plan: a form, with its stack alignments.
typedef struct
{
    struct vfft_plan_s *h;
    vfft_real *z;
    vfft_real *a; //!< several threads: the real plane, for the whole transform
    int st, stk, perk, bwd;
    signed char ks[8];
    vfft_il2p_fn leaf;
} _il2d_colx_arm_t;
//! The candidate: sets itself on the plan, and runs the column pass, or the whole transform.
static void _il2d_colx_arm_run(void *v)
{
    _il2d_colx_arm_t *c = (_il2d_colx_arm_t *)v;
    struct vfft_plan_s *h = c->h;
    h->il2d_cx_st = c->st;
    h->il2d_cx_stk = c->stk;
    h->il2d_cx_perk = c->perk;
    memcpy(h->il2d_cx_ks, c->ks, sizeof h->il2d_cx_ks);
    h->il2d_cx_leaf = c->leaf;
    h->il2d_cx_on = 1;
    if (c->bwd)
    {
        //! Several threads: the whole transform, as the plan runs it.
        if (c->a)
            _il2d_c2r_whole(h, c->z, c->a);
        else
            //! The backward pass alone, out of place onto the work plane.
            _il2d_real_cols(h, c->z, h->il2d_rscr, 1);
    }
    else
    {
        if (c->a)
            _il2d_real_rows_fwd(h, c->a, c->z); //! several threads: the row pass before it
        _il2d_real_cols(h, c->z, c->z, 0);
    }
}

//! The most forms of a race: two of the chain, and the one-kernel forms.
#define VFFT_IL2D_CX_MAXFORMS (2 + VFFT_IL2P_COL_MAXLEAF)
/*!
 * @brief Chooses the column plan of a 2D real plan, for one direction: from the environment,
 *        from the row of the plan, or by a race.
 *
 * One body serves the two directions. With c2r = 1 it races the backward pass, with its
 * forms and the backward one-kernel forms, out of place onto the work plane of the plan, as
 * the plan runs the pass.
 *
 * @param h    the plan
 * @param W    the wisdom bundle
 * @param cfg  the request
 * @param N1   the rows
 * @param N2   the columns
 * @param ord  the order in the key of the row
 * @param T    the thread count in the key of the row
 * @param c2r  1 for the backward pass
 */
static void _il2d_real_colplan_pick(struct vfft_plan_s *h, struct vfft_wisdom_s *W, const vfft_cfg_t *cfg,
                                    int N1, int N2, int ord, int T, int c2r)
{
    /* cp is the pitch of the half-spectrum plane; nf the forms of the chain, of which the
     * backward pass has one: it has no staged form. */
    const size_t hp1 = (size_t)N2 / 2 + 1, cp = h->il2d_col.rn, CN = 2 * (size_t)N1 * cp;
    const vfft_ilcol_t *col = &h->il2d_col;
    const int nat = col->nat != 0, nf = (nat && col->natstage && !c2r) ? 2 : 1;
    const char *fname[2];
    const char *lname[VFFT_IL2P_COL_MAXLEAF];
    const char *log = getenv("VFFT_IL2D_LOG");
    char tkb_cx[16], tkb_cxs[16];
    const char *tk_cx = _il2d_tkp(h, c2r ? "cx_c2r" : "cx", tkb_cx, sizeof tkb_cx);
    const char *tk_cxs = _il2d_tkp(h, c2r ? "cxs_c2r" : "cxs", tkb_cxs, sizeof tkb_cxs);
    const char *ev = c2r ? "VFFT_IL2D_CX_C2R" : "VFFT_IL2D_CX", *dn = c2r ? "c2r " : "";
    int nl = 0, s;
    fname[0] = nat ? "strided" : "plain";
    fname[1] = "staged";
    _il2d_colx_reset(h);
    if (col->blu || col->tpc)
        return;
    if (c2r && !h->il2d_rscr)
        return; //! the backward pass needs the work plane
    //! A one-kernel form gives natural order: a candidate where the pass of the chain does too.
    if (nat || col->nst == 1)
        nl = c2r ? vfft_il2p_col_leaf_bwd_forms(N1, lname) : vfft_il2p_col_leaf_forms(N1, lname);
    //! 1. The environment: it goes before the store, and nothing is recorded.
    {
        const char *e = vfft_dev_switch(ev);
        if (e && e[0])
        {
            const char *sl = strchr(e, '/');
            const size_t n = sl ? (size_t)(sl - e) : strlen(e);
            if (!strcmp(e, "off"))
                return;
            if (_il2d_colx_form_set(h, e, n, fname, nf, lname, nl, c2r) && _il2d_colx_stk_set(h, sl ? sl + 1 : NULL))
            {
                h->il2d_cx_on = 1;
                return;
            }
            _il2d_colx_reset(h);
            _vfft_warn("vfft_create: %s=%s is not a column form (and stack states) of %dx%d (the pass stays unbound)", ev, e, N1, N2);
            return;
        }
    }
    if (!W || W->vw2_off_2d)
        return;
    //! 2. The choice on the row.
    if (!cfg->recalibrate)
    {
        const char *tok = vw2_2d_rl_tok_gets(&W->vw2, N1, N2, ord, T, tk_cx, h->il2d_ip);
        if (tok && _il2d_colx_form_set(h, tok, strlen(tok), fname, nf, lname, nl, c2r) &&
            _il2d_colx_stk_set(h, vw2_2d_rl_tok_gets(&W->vw2, N1, N2, ord, T, tk_cxs, h->il2d_ip)))
        {
            h->il2d_cx_on = 1;
            return;
        }
        _il2d_colx_reset(h);
    }
    /* 3. The race: every form at every stack alignment. The forward pass runs in place on a
     * scratch plane: its values grow from run to run, which does no harm, as in the chain
     * race. The backward pass runs out of place: from the scratch plane onto the work plane
     * that the plan itself writes. */
    {
        _il2d_colx_arm_t cand[VFFT_IL2D_CX_MAXFORMS], ctx[4 * VFFT_IL2D_CX_MAXFORMS];
        vfft_race_arm_t arms[4 * VFFT_IL2D_CX_MAXFORMS];
        char names[VFFT_IL2D_CX_MAXFORMS][8], xn[4 * VFFT_IL2D_CX_MAXFORMS][24], sb[40];
        double ns[4 * VFFT_IL2D_CX_MAXFORMS], t0, est;
        const vfft_race_proto_t proto0 = { 9, 1, VFFT_RACE_MEDIAN, 1, 1, NULL, NULL, 1 };
        vfft_race_proto_t proto = proto0; //! the median of 9 alternated rounds; threaded: see below
        int na = 0, best = 0, bc = 0, reps, i, f, u;
        //! RN: the size of the real plane, which in place is the one padded plane.
        const size_t RN = h->il2d_ip ? CN : (size_t)N1 * (size_t)N2;
        vfft_real *z = (vfft_real *)vfft_aligned_alloc((CN + 8) * sizeof(vfft_real));
        vfft_real *const out = c2r ? h->il2d_rscr : z; //! the output plane of the pass
        /* Several threads: every candidate runs the whole transform. The row pass, which was
         * chosen before this plan, runs with the candidate as the plan runs them, so that the
         * lines that move between the cores from one pass to the next are measured. */
        vfft_real *a = (h->nthreads > 1 && h->il2d_rx_on) ? (vfft_real *)vfft_aligned_alloc((RN + 8) * sizeof(vfft_real)) : NULL;
        if (!z)
        {
            vfft_aligned_free(a);
            return;
        }
        {
            unsigned sd = 0x9e3779b9u ^ (unsigned)N1 ^ ((unsigned)N2 << 12);
            size_t j;
            for (j = 0; j < CN + 8; j++)
            {
                sd = sd * 1664525u + 1013904223u;
                z[j] = (double)(sd >> 8) / (double)(1u << 24) - 0.5;
            }
            if (a)
                for (j = 0; j < RN + 8; j++)
                {
                    sd = sd * 1664525u + 1013904223u;
                    a[j] = (double)(sd >> 8) / (double)(1u << 24) - 0.5;
                }
            if (a && c2r)
                for (j = 0; j < (size_t)N1; j++) //! real DC and Nyquist bins
                    z[j * 2 * cp + 1] = z[j * 2 * cp + 2 * (hp1 - 1) + 1] = 0.0;
        }
        for (f = 0; f < nf; f++)
        {
            memset(&cand[na], 0, sizeof cand[na]);
            cand[na].h = h; cand[na].z = z; cand[na].a = a; cand[na].st = f; cand[na].stk = -1; cand[na].bwd = c2r;
            snprintf(names[na], sizeof names[na], "%s", fname[f]);
            na++;
        }
        //! The check: the plane of each one-kernel form against that of the chain, from one input.
        if (nl)
        {
            vfft_real *z0 = (vfft_real *)vfft_aligned_alloc((CN + 8) * sizeof(vfft_real));
            vfft_real *ref = (vfft_real *)vfft_aligned_alloc((CN + 8) * sizeof(vfft_real));
            if (z0 && ref)
            {
                memcpy(z0, z, (CN + 8) * sizeof(vfft_real));
                memcpy(ref, z0, (CN + 8) * sizeof(vfft_real));
                cand[0].z = ref;
                if (c2r)
                    cand[0].a = NULL; //! C2R: the backward pass alone, onto the work plane
                _il2d_colx_arm_run(&cand[0]);
                cand[0].z = z;
                cand[0].a = a;
                if (c2r)
                    memcpy(ref, out, CN * sizeof(vfft_real)); //! its plane is on the work plane
                for (f = 0; f < nl; f++)
                {
                    double e;
                    memset(&cand[na], 0, sizeof cand[na]);
                    cand[na].h = h; cand[na].z = z; cand[na].a = c2r ? NULL : a; cand[na].stk = -1; cand[na].bwd = c2r;
                    cand[na].leaf = c2r ? vfft_il2p_col_leaf_bwd_fn(N1, lname[f]) : vfft_il2p_col_leaf_fn(N1, lname[f]);
                    if (!cand[na].leaf)
                        continue;
                    memcpy(z, z0, (CN + 8) * sizeof(vfft_real));
                    _il2d_colx_arm_run(&cand[na]);
                    cand[na].a = a;
                    e = _zrpr_relerr(out, ref, CN);
                    if (e < 1e-10)
                    {
                        snprintf(names[na], sizeof names[na], "%s", lname[f]);
                        na++;
                    }
                    else
                        fprintf(stderr, "[il2d-real] %scols %dx%d: leaf %s FAILS the gate (rel %.2e) -- dropped\n", dn, N1, N2, lname[f], e);
                }
                memcpy(z, z0, (CN + 8) * sizeof(vfft_real));
            }
            vfft_aligned_free(z0); vfft_aligned_free(ref);
        }
        for (i = 0; i < na; i++)
            for (s = 0; s < 4; s++)
            {
                const int x = 4 * i + s;
                ctx[x] = cand[i];
                ctx[x].stk = s;
                snprintf(xn[x], sizeof xn[x], "%s/s%d", names[i], s);
                arms[x].name = xn[x]; arms[x].run = _il2d_colx_arm_run; arms[x].ctx = &ctx[x];
            }
        _vfft_create_race_count++;
        _il2d_colx_arm_run(&ctx[0]);
        t0 = vfft_now_ns();
        _il2d_colx_arm_run(&ctx[0]);
        est = vfft_now_ns() - t0;
        reps = (int)(3.0e5 / (est > 1.0 ? est : 1.0));
        if (reps < 1) reps = 1;
        if (reps > 4096) reps = 4096;
        proto.reps = reps;
        /* Where the plan threads its columns: the minimum of 3, two untimed passes of each first,
         * and no pause, because the pool parks its workers during a pause. */
        if (h->nthreads > 1)
        {
            proto.rounds = 3; proto.agg = VFFT_RACE_MIN; proto.alternate = 0; proto.warm = 2; proto.pace = 0;
        }
        vfft_race_run(&proto, arms, 4 * na, ns);
        for (i = 1; i < 4 * na; i++)
            if (ns[i] < ns[best]) best = i;
        for (i = 1; i < 4 * nf; i++)
            if (ns[i] < ns[bc]) bc = i;
        //! A one-kernel form has to beat the best form of the chain by the margin.
        if (ctx[best].leaf && !vfft_race_beats(ns[best], ns[bc], VFFT_RACE_HYST))
            best = bc;
        if (log)
        {
            fprintf(stderr, "[il2d-real] %scols %dx%d column plan race: reps=%d |", dn, N1, N2, reps);
            for (i = 0; i < na; i++)
            {
                int bs = 0;
                for (s = 1; s < 4; s++)
                    if (ns[4 * i + s] < ns[4 * i + bs]) bs = s;
                fprintf(stderr, " %s=%.0f(s%d;%.0f/%.0f/%.0f/%.0f)", names[i], ns[4 * i + bs], bs,
                        ns[4 * i], ns[4 * i + 1], ns[4 * i + 2], ns[4 * i + 3]);
            }
            fprintf(stderr, " -> %s\n", xn[best]);
        }
        u = _il2d_plan_stk(&ns[4 * (best / 4)], ctx[best].stk);
        ctx[best].stk = u;
        /* The alignments by stage: the four alignments of each stage, with the others held, in
         * the order of the chain. For a serial pass only: a threaded pass has one alignment. */
        if (!ctx[best].leaf && nat && col->nst >= 2 && u >= 0 && h->nthreads <= 1)
        {
            _il2d_colx_arm_t kc[4], fin[2];
            vfft_race_arm_t ka[4];
            char kn[4][24];
            double kns[4];
            signed char ks[8];
            int t, differs = 0;
            memset(ks, 0, sizeof ks);
            for (s = 0; s < col->nst; s++)
                ks[s] = (signed char)u;
            for (s = 0; s < col->nst; s++)
            {
                int kb = 0;
                for (t = 0; t < 4; t++)
                {
                    kc[t] = ctx[best];
                    kc[t].perk = 1;
                    memcpy(kc[t].ks, ks, sizeof ks);
                    kc[t].ks[s] = (signed char)t;
                    snprintf(kn[t], sizeof kn[t], "stage%d/s%d", s, t);
                    ka[t].name = kn[t]; ka[t].run = _il2d_colx_arm_run; ka[t].ctx = &kc[t];
                }
                vfft_race_run(&proto, ka, 4, kns);
                for (t = 1; t < 4; t++)
                    if (kns[t] < kns[kb]) kb = t;
                if (kb != ks[s] && vfft_race_beats(kns[kb], kns[ks[s]], VFFT_RACE_HYST))
                    ks[s] = (signed char)kb; //! by the margin over the pass's alignment
                if (_il2d_plan_stk(kns, ks[s]) < 0)
                    ks[s] = -1;
                if (ks[s] != u)
                    differs = 1;
                if (log)
                    fprintf(stderr, "[il2d-real] %scols %dx%d stage %d (radix %d) states: %.0f/%.0f/%.0f/%.0f -> %d\n",
                            dn, N1, N2, s, col->R[s], kns[0], kns[1], kns[2], kns[3], (int)ks[s]);
            }
            //! The alignments by stage against the best single alignment.
            if (differs)
            {
                fin[0] = ctx[best];
                fin[1] = ctx[best];
                fin[1].perk = 1;
                memcpy(fin[1].ks, ks, sizeof ks);
                ka[0].name = "pass"; ka[0].run = _il2d_colx_arm_run; ka[0].ctx = &fin[0];
                ka[1].name = "per-stage"; ka[1].run = _il2d_colx_arm_run; ka[1].ctx = &fin[1];
                vfft_race_run(&proto, ka, 2, kns);
                if (log)
                    fprintf(stderr, "[il2d-real] %scols %dx%d one state %.0f vs per stage %.0f -> %s\n", dn, N1, N2, kns[0], kns[1],
                            vfft_race_beats(kns[1], kns[0], VFFT_RACE_HYST) ? "per stage" : "one state");
                if (vfft_race_beats(kns[1], kns[0], VFFT_RACE_HYST))
                    ctx[best] = fin[1];
            }
        }
        h->il2d_cx_st = ctx[best].st;
        h->il2d_cx_stk = ctx[best].perk ? 0 : ctx[best].stk;
        h->il2d_cx_perk = ctx[best].perk;
        memcpy(h->il2d_cx_ks, ctx[best].ks, sizeof h->il2d_cx_ks);
        h->il2d_cx_leaf = ctx[best].leaf;
        h->il2d_cx_on = 1;
        _il2d_colx_stk_str(h, sb, sizeof sb);
        if (log)
            fprintf(stderr, "[il2d-real] %scols %dx%d: %s=%s %s=%s\n", dn, N1, N2, tk_cx, names[best / 4], tk_cxs, sb);
        _il2d_real_plan_bank(h, W, cfg, N1, N2, ord, T, tk_cx, names[best / 4], tk_cxs, sb, c2r);
        vfft_aligned_free(z);
        vfft_aligned_free(a);
    }
}

/*! Chooses the column plan for one direction. A chain of one stage is then set as the
 *  one-kernel form of the plan. */
static void _il2d_real_colplan_dir(struct vfft_plan_s *h, struct vfft_wisdom_s *W, const vfft_cfg_t *cfg,
                                   int N1, int N2, int ord, int T, int c2r)
{
    const vfft_ilcol_t *c = &h->il2d_col;
    _il2d_real_colplan_pick(h, W, cfg, N1, N2, ord, T, c2r);
    /* A chain of one stage is one kernel: its pass is that one call, which is what
     * _il2d_col_pass makes of it, and it is set as the one-kernel form. With bands or without:
     * the only band that a chain of one stage allows is the whole plane (wl = N1), which is
     * the same call, and the race of the band width records either. */
    if (h->il2d_cx_on && !h->il2d_cx_leaf && !h->il2d_cx_perk && c->nst == 1 && !c->nat && !c->blu && !c->tpc &&
        (c->wl == 0 || c->wl == c->N) && c->L[0] == c->N && (c2r ? c->b[0] : c->f[0]))
        h->il2d_cx_leaf = c2r ? c->b[0] : c->f[0];
}
//! Chooses the column plan of R2C.
static void _il2d_real_colplan(struct vfft_plan_s *h, struct vfft_wisdom_s *W, const vfft_cfg_t *cfg,
                               int N1, int N2, int ord, int T)
{
    _il2d_real_colplan_dir(h, W, cfg, N1, N2, ord, T, 0);
}
/*! Chooses the column plan of C2R: the form and the stack alignments of the backward column
 *  pass, recorded as cx_c2r= and cxs_c2r=. */
static void _il2d_real_colplan_c2r(struct vfft_plan_s *h, struct vfft_wisdom_s *W, const vfft_cfg_t *cfg,
                                   int N1, int N2, int ord, int T)
{
    _il2d_real_colplan_dir(h, W, cfg, N1, N2, ord, T, 1);
}

/* C2R in the caller's spectrum. A C2R request may let the plan overwrite its input
 * (destroy_input in the request). Where the backward column pass is one kernel call (the
 * rule: vfft_policy_il2d_c2r_destroy_ok in il/planning/policy_il.h), that call can run in
 * place on the caller's half-spectrum plane, and the row pass reads it there: the work plane
 * (il2d_rscr) is never touched. On a plane larger than the L1, that is one plane that the
 * transform no longer writes and reads back. On planes of the size of the L1 it can go
 * either way, which is why the form is raced and never assumed.
 *
 * The race runs on the whole transform, because the gain is as much that of the row pass as
 * that of the column pass: the rows read the plane that the kernel has just written. The
 * form with the work plane, as the plan stands with its column plan and its row pass, is
 * raced against every one-kernel candidate in place: plain (the backward kernel of a chain
 * of one stage) or the backward one-kernel forms that N1 has (b816, b448), each checked
 * against the output of the form with the work plane, at the four stack alignments. The
 * caller's plane is written again before every timed sample (the reset of the race:
 * repeated inverses in place grow by N1 with every call), and a sample is short enough to
 * stay finite. A candidate in place has to win by the margin of the races: the input is
 * overwritten only where that clearly pays.
 *
 * The tokens on the row of the real plan:
 *   cxd_c2r=   off | plain | b816 | b448     off: the form with the work plane won
 *   cxds_c2r=  the stack alignment of the kernel in place, 0 to 3 or any
 * VFFT_IL2D_CXD_C2R=<cxd>[/s<n>] sets the form by hand, and nothing is then recorded;
 * VFFT_IL2D_CXD_C2R=off keeps the form with the work plane. The tokens are read, and the
 * race runs, only for a request that gives the leave: a plan without it never looks at
 * them, and keeps its input. */

//! The one kernel, in place on the caller's plane: the work that the aligned call enters.
static void _il2d_cxd_body(const void *v, const vfft_real *z, vfft_real *zz)
{
    const struct vfft_plan_s *h = (const struct vfft_plan_s *)v;
    const size_t rn = h->il2d_col.rn;
    (void)z;
    h->il2d_cxd_leaf(zz, NULL, zz, NULL, NULL, NULL, rn, 0, rn, 0, rn);
}
//! The backward column pass in the caller's spectrum: the one kernel, in place there.
static void _il2d_cxd_cols(struct vfft_plan_s *h, vfft_real *z)
{
    if (h->il2d_cxd_stk < 0)
        _il2d_cxd_body(h, z, z);
    else
        _il2d_rowx_call(_il2d_cxd_body, h, z, z, h->il2d_cxd_stk);
}
/*! Sets the kernel in place on the plan from its name, of n characters: plain, for a chain of
 *  one stage, or a backward one-kernel form that N1 has. Returns 0 when it is neither. */
static int _il2d_cxd_form_set(struct vfft_plan_s *h, const char *name, size_t n, int one_stage,
                              const char *const *lname, int nl)
{
    int f;
    h->il2d_cxd_leaf = NULL;
    if (n == 5 && !strncmp(name, "plain", 5))
        h->il2d_cxd_leaf = one_stage ? h->il2d_col.b[0] : NULL;
    else
        for (f = 0; f < nl; f++)
            if (strlen(lname[f]) == n && !strncmp(name, lname[f], n))
                h->il2d_cxd_leaf = vfft_il2p_col_leaf_bwd_fn(h->il2d_col.N, lname[f]);
    return h->il2d_cxd_leaf != NULL;
}

/*! One candidate of the race: the whole C2R, with the work plane (leaf is NULL) or with one
 *  kernel in place on the caller's plane. */
typedef struct
{
    struct vfft_plan_s *h;
    vfft_real *z, *y; //!< the caller's half-spectrum plane, and the real plane
    vfft_il2p_fn leaf;
    int stk;
} _il2d_cxd_arm_t;
//! The candidate: runs the whole C2R in its form.
static void _il2d_cxd_arm_run(void *v)
{
    _il2d_cxd_arm_t *c = (_il2d_cxd_arm_t *)v;
    struct vfft_plan_s *h = c->h;
    if (!c->leaf)
    {
        h->il2d_cxd_on = 0;
        _il2d_real_cols(h, c->z, h->il2d_rscr, 1);
        _il2d_real_rows_bwd(h, h->il2d_rscr, c->y);
        return;
    }
    h->il2d_cxd_leaf = c->leaf;
    h->il2d_cxd_stk = c->stk;
    h->il2d_cxd_on = 1;
    _il2d_cxd_cols(h, c->z);
    _il2d_real_rows_bwd(h, c->z, c->y);
}
//! The reset of the race: the caller's plane is written again, with the same values every time.
typedef struct
{
    vfft_real *z;
    size_t n;
    unsigned sd;
} _il2d_cxd_seed_t;
//! Writes the plane again from its seed.
static void _il2d_cxd_seed(void *v)
{
    const _il2d_cxd_seed_t *s = (const _il2d_cxd_seed_t *)v;
    unsigned sd = s->sd;
    size_t j;
    for (j = 0; j < s->n; j++)
    {
        sd = sd * 1664525u + 1013904223u;
        s->z[j] = (double)(sd >> 8) / (double)(1u << 24) - 0.5;
    }
}

/*!
 * @brief Chooses, for a C2R request that lets its input be overwritten, between the form with
 *        the work plane and one kernel in place on the caller's plane: see the description
 *        above.
 *
 * @param h    the plan, with its row pass and its column plan of C2R chosen
 * @param W    the wisdom bundle
 * @param cfg  the request
 * @param N1   the rows
 * @param N2   the columns
 * @param ord  the order in the key of the row
 * @param T    the thread count in the key of the row
 */
static void _il2d_real_destroyplan_c2r(struct vfft_plan_s *h, struct vfft_wisdom_s *W, const vfft_cfg_t *cfg,
                                       int N1, int N2, int ord, int T)
{
    enum { MAXC = 1 + VFFT_IL2P_COL_MAXLEAF }; //! plain, and the one-kernel forms
    const size_t hp1 = (size_t)N2 / 2 + 1, RN = (size_t)N1 * (size_t)N2, CN = 2 * (size_t)N1 * h->il2d_col.rn;
    const vfft_ilcol_t *col = &h->il2d_col;
    const int one_stage = col->nst == 1 && col->b[0] && !col->nat && !col->blu && !col->tpc && (col->wl == 0 || col->wl == col->N) &&
                          col->L[0] == col->N && col->b[0] != NULL;
    const char *lname[VFFT_IL2P_COL_MAXLEAF];
    const char *log = getenv("VFFT_IL2D_LOG");
    const int ip = h->il2d_ip;
    const size_t RNp = ip ? CN : RN; //! the real plane; in place, the one padded plane
    char tkb_d[16], tkb_ds[16];
    const char *tk_cxd = _il2d_tkp(h, "cxd_c2r", tkb_d, sizeof tkb_d), *tk_cxds = _il2d_tkp(h, "cxds_c2r", tkb_ds, sizeof tkb_ds);
    int nl = 0;
    h->il2d_cxd_on = 0;
    h->il2d_cxd_stk = 0;
    h->il2d_cxd_leaf = NULL;
    //! A one-kernel form gives natural order: a candidate where the column plan has it as one.
    if (!col->blu && !col->tpc && (col->nat || col->nst == 1))
        nl = vfft_il2p_col_leaf_bwd_forms(N1, lname);
    if (!h->il2d_rscr || !vfft_policy_il2d_c2r_destroy_ok(cfg, h->nthreads, one_stage, nl, col->blu || col->tpc))
        return;
    //! 1. The environment: it goes before the store, and nothing is recorded.
    {
        const char *e = vfft_dev_switch("VFFT_IL2D_CXD_C2R");
        if (e && e[0])
        {
            const char *sl = strchr(e, '/');
            const size_t n = sl ? (size_t)(sl - e) : strlen(e);
            if (!strcmp(e, "off"))
                return;
            if (_il2d_cxd_form_set(h, e, n, one_stage, lname, nl))
            {
                h->il2d_cxd_stk = sl ? _il2d_plan_stk_parse(sl + 1) : 0;
                h->il2d_cxd_on = 1;
            }
            else
                _vfft_warn("vfft_create: VFFT_IL2D_CXD_C2R=%s is not a one-kernel column form of %dx%d (the scratch form serves)", e, N1, N2);
            return;
        }
    }
    if (!W || W->vw2_off_2d)
        return;
    //! 2. The choice on the row.
    if (!cfg->recalibrate)
    {
        const char *tok = vw2_2d_rl_tok_gets(&W->vw2, N1, N2, ord, T, tk_cxd, h->il2d_ip);
        if (tok)
        {
            if (!strcmp(tok, "off"))
                return; //! the form with the work plane won the race
            if (_il2d_cxd_form_set(h, tok, strlen(tok), one_stage, lname, nl))
            {
                h->il2d_cxd_stk = _il2d_plan_stk_parse(vw2_2d_rl_tok_gets(&W->vw2, N1, N2, ord, T, tk_cxds, h->il2d_ip));
                h->il2d_cxd_on = 1;
                return;
            }
            //! What the row names no longer builds here: the race decides.
        }
    }
    /* 3. The race, on the whole transform: the form with the work plane against every one-kernel
     * candidate in place, at every stack alignment. */
    {
        _il2d_cxd_arm_t cand[MAXC], ctx[1 + 4 * MAXC];
        vfft_race_arm_t arms[1 + 4 * MAXC];
        char names[MAXC][8], xn[1 + 4 * MAXC][24], sb[8];
        double ns[1 + 4 * MAXC];
        _il2d_cxd_seed_t seed;
        int nc = 0, na, best = 1, ci = 0, win = 0, i, s, f, reps, lg = 1;
        vfft_real *z = (vfft_real *)vfft_aligned_alloc((CN + 8) * sizeof(vfft_real));
        vfft_real *y = ip ? z : (vfft_real *)vfft_aligned_alloc((RN + 8) * sizeof(vfft_real));
        vfft_real *ref = (vfft_real *)vfft_aligned_alloc((RNp + 8) * sizeof(vfft_real));
        if (!z || !y || !ref)
        {
            vfft_aligned_free(z); if (!ip) vfft_aligned_free(y); vfft_aligned_free(ref);
            return;
        }
        seed.z = z;
        seed.n = CN + 8;
        seed.sd = 0x9e3779b9u ^ (unsigned)N1 ^ ((unsigned)N2 << 12);
        //! The reference: the plane of the form with the work plane.
        ctx[0].h = h; ctx[0].z = z; ctx[0].y = ref; ctx[0].leaf = NULL; ctx[0].stk = 0;
        _il2d_cxd_seed(&seed);
        memset(ref, 0, (RNp + 8) * sizeof(vfft_real));
        _il2d_cxd_arm_run(&ctx[0]);
        ctx[0].y = y;
        //! The candidates, each checked against it.
        for (f = -1; f < nl; f++)
        {
            const char *nm = f < 0 ? "plain" : lname[f];
            vfft_il2p_fn k = f < 0 ? (one_stage ? col->b[0] : NULL) : vfft_il2p_col_leaf_bwd_fn(N1, lname[f]);
            double e;
            if (!k)
                continue;
            cand[nc].h = h; cand[nc].z = z; cand[nc].y = y; cand[nc].leaf = k; cand[nc].stk = -1;
            _il2d_cxd_seed(&seed);
            if (!ip)
                memset(y, 0, RN * sizeof(vfft_real));
            _il2d_cxd_arm_run(&cand[nc]);
            e = ip ? _il2d_relerr_rows(y, ref, (size_t)N1, (size_t)N2, _il2d_rp(h), _il2d_rp(h)) : _zrpr_relerr(y, ref, RN);
            if (e < 1e-10)
            {
                snprintf(names[nc], sizeof names[nc], "%s", nm);
                nc++;
            }
            else
                fprintf(stderr, "[il2d-real] c2r destroy %dx%d: %s in place FAILS the gate (rel %.2e) -- dropped\n", N1, N2, nm, e);
        }
        //! No candidate passes the check: the work plane stays, and nothing is recorded.
        if (!nc)
        {
            h->il2d_cxd_on = 0; h->il2d_cxd_leaf = NULL; h->il2d_cxd_stk = 0;
            vfft_aligned_free(z); if (!ip) vfft_aligned_free(y); vfft_aligned_free(ref);
            return;
        }
        arms[0].name = "scratch"; arms[0].run = _il2d_cxd_arm_run; arms[0].ctx = &ctx[0];
        for (i = 0; i < nc; i++)
            for (s = 0; s < 4; s++)
            {
                const int x = 1 + 4 * i + s;
                ctx[x] = cand[i];
                ctx[x].stk = s;
                snprintf(xn[x], sizeof xn[x], "%s/s%d", names[i], s);
                arms[x].name = xn[x]; arms[x].run = _il2d_cxd_arm_run; arms[x].ctx = &ctx[x];
            }
        na = 1 + 4 * nc;
        {
            double t0, est;
            _vfft_create_race_count++;
            _il2d_cxd_seed(&seed);
            _il2d_cxd_arm_run(&ctx[0]);
            t0 = vfft_now_ns();
            _il2d_cxd_arm_run(&ctx[0]);
            est = vfft_now_ns() - t0;
            reps = (int)(3.0e5 / (est > 1.0 ? est : 1.0));
            if (reps > 4096) reps = 4096;
            //! A call in place grows the plane by at most N1: few enough runs keep a sample finite.
            while ((1 << lg) < N1) lg++;
            if (reps > 900 / lg) reps = 900 / lg;
            if (reps < 1) reps = 1;
            //! The median of 9 alternated rounds; the plane is written again before every sample.
            {
                const vfft_race_proto_t proto = { 9, reps, VFFT_RACE_MEDIAN, 1, 1, _il2d_cxd_seed, &seed, 1 };
                vfft_race_run(&proto, arms, na, ns);
            }
        }
        for (i = 2; i < na; i++)
            if (ns[i] < ns[best]) best = i;
        ci = (best - 1) / 4;
        //! It has to win by the margin: the input is overwritten only where that clearly pays.
        win = vfft_race_beats(ns[best], ns[0], VFFT_RACE_HYST);
        if (log)
        {
            fprintf(stderr, "[il2d-real] c2r destroy %dx%d race: reps=%d | scratch=%.0f |", N1, N2, reps, ns[0]);
            for (i = 0; i < nc; i++)
            {
                int bs = 0;
                for (s = 1; s < 4; s++)
                    if (ns[1 + 4 * i + s] < ns[1 + 4 * i + bs]) bs = s;
                fprintf(stderr, " %s=%.0f(s%d;%.0f/%.0f/%.0f/%.0f)", names[i], ns[1 + 4 * i + bs], bs,
                        ns[1 + 4 * i], ns[2 + 4 * i], ns[3 + 4 * i], ns[4 + 4 * i]);
            }
            fprintf(stderr, " -> %s\n", win ? xn[best] : "scratch (off)");
        }
        if (win)
        {
            h->il2d_cxd_leaf = cand[ci].leaf;
            h->il2d_cxd_stk = _il2d_plan_stk(&ns[1 + 4 * ci], ctx[best].stk);
            h->il2d_cxd_on = 1;
            _il2d_plan_stk_str(h->il2d_cxd_stk, sb, sizeof sb);
        }
        else
        {
            h->il2d_cxd_on = 0;
            h->il2d_cxd_leaf = NULL;
            h->il2d_cxd_stk = 0;
            snprintf(sb, sizeof sb, "any");
        }
        _il2d_real_plan_bank(h, W, cfg, N1, N2, ord, T, tk_cxd, win ? names[ci] : "off", tk_cxds, sb, 1);
        vfft_aligned_free(z); if (!ip) vfft_aligned_free(y); vfft_aligned_free(ref);
    }
}

#endif // VFFT_IL2D_REAL_PLAN_H
