/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/*!
 * @file c2c_estimate_f32.h
 * @brief The estimate of the float library (VFFT_FLAG_ESTIMATE): one 1D complex transform on one thread, planned
 *        from the caches of the processor and the instructions of the kernels, with nothing measured.
 *
 * The rules predict the cycles of the plans that a length can have, and take the plan with the fewest. A
 * transform is a row of passes over the data, and each pass has two costs:
 * @verbatim
 *   work    the instructions of its kernels, counted in the compiled code
 *   fetch   its cache lines of 64 bytes, each with the cycles that it costs more once a cache has lost it. What
 *           a cache has lost follows from its size and from the bytes that were used since
 * @endverbatim
 * A core computes while it waits for a line: a pass takes the longer of the two and half of the shorter one.
 *
 * What is compared:
 * @verbatim
 *   a power of two     nothing: up to 256 points it has one kernel, and above that ZCP has a rule for its shape,
 *                      the one of the double library (vfft_zcp_shape_of). The build for AVX-512 has no ZCP. There
 *                      one kernel takes up to 1024 points, and the rest are compared like any other length: the
 *                      planner runs ZTURN-T and the four-step there, and for these there are no rules
 *   a short length     nothing, where one kernel takes the whole transform (vfft_fcp_whole)
 *   any other length   the chains of FCP: every order of the five sets of radices with the least work, each in
 *                      one part, with pieces that fill at most half of a cache, and in two parts
 *                      (il/rank1/il_flatcp.h, il_flatcp_mt.h)
 *   and, where the     Rader's method, Bluestein's method and the split, wherever the library has them: the cycles
 *   prime engine has   of their inner transforms, by these same rules, and of the loops around them
 *   a part in it       (il/rank1/il_prime_f32.h)
 * @endverbatim
 * The numbers of the rules are counts of instructions and round costs of a line. None of them was fitted to a
 * time, so no processor needs numbers of its own: one with other caches gets other plans through the sizes that
 * it reports.
 *
 * The plan is built as in the double library (il/estimate/c2c_estimate_il.h): it is written as rows into a store
 * in memory, and the ordinary create builds from them in a replay, which refuses where it would have to measure.
 */
#ifndef VFFT_IL_C2C_ESTIMATE_F32_H
#define VFFT_IL_C2C_ESTIMATE_F32_H
#ifdef VFFT_FLOAT

//! The cycles that a line costs more once the L1 cache has lost it,
#define EST_F32_PAST_L1 2.0
//! once the L2 cache has lost it too,
#define EST_F32_PAST_L2 2.0
//! and once it comes from the memory.
#define EST_F32_PAST_L3 12.0
//! The sets of radices whose orders are compared.
#define EST_F32_SETS 5

/*! The work of one turn of a kernel, which takes four columns, in sixths of a cycle: two for an arithmetic
 *  instruction or a shuffle, of which a core does three in a cycle, and one for a load or a store, which goes
 *  through a port of its own beside them. */
static const short _est_f32_first[] = { 18,  36,  44,  72,  79,  123, 109, 166, 172, 287, 212,
                                        394, 300, 311, 302, 637, 771, 424, 561, 518, 703, 736 }; //!< by VFFT_FCP_FIRST
static const short _est_f32_later[] = { 28, 40, 64, 116, 103, 146, 263, 325, 489, 581 };         //!< by VFFT_FCP_LATER
_Static_assert(sizeof _est_f32_first / sizeof _est_f32_first[0] == VFFT_FCP_COUNT(VFFT_FCP_FIRST) &&
                   sizeof _est_f32_later / sizeof _est_f32_later[0] == VFFT_FCP_COUNT(VFFT_FCP_LATER),
               "a count for every kernel");

//! The work of a turn of the first stage; 0 where r is no radix of it.
static int est_f32_first(int r)
{
    int i;
    for (i = 0; i < VFFT_FCP_COUNT(VFFT_FCP_FIRST); i++)
        if (VFFT_FCP_FIRST[i] == r) return _est_f32_first[i];
    return 0;
}
/*! The work of a turn of a later stage. A prime r above 19 has one kernel for all (il/rank1/il_flatcp_prime.h): with
 *  h = (r - 1) / 2, its turn has 2 h^2 + 10 h arithmetic instructions and shuffles and 2 h^2 + 12 h loads and
 *  stores. */
static int est_f32_later(int r)
{
    const int h = r / 2;
    int i;
    for (i = 0; i < VFFT_FCP_COUNT(VFFT_FCP_LATER); i++)
        if (VFFT_FCP_LATER[i] == r) return _est_f32_later[i];
    return 2 * h * (3 * h + 16);
}
//! The turns of a later stage of radix r over N points, behind stages of `before` points.
static long long est_f32_turns(int N, int r, int before, int R0)
{
    return N / before / r * (vfft_fcp_padded(before, R0) / 4);
}

/*! The share of its lines that a cache has lost when data of x times its size are used in turn. Nothing of what
 *  fits. Beyond that, m x times the size of the cache comes in between two uses of a line, where m is this share,
 *  and every newcomer takes the place of any line: e^(-m x) of the lines stay, so 1 - m = e^(-m x). */
static double est_f32_lost(double x)
{
    double m = 1;
    int i;
    if (x <= 1) return 0;
    for (i = 0; i < 8; i++) //! Newton's method
    {
        const double e = exp(-m * x);
        m -= (1 - m - e) / (x * e - 1);
    }
    return m;
}
//! The cycles that a line costs more when `bytes` of data are used in turn. Without an L3 cache the L2 is the last one.
static double est_f32_line(const est_machine_t *m, double bytes)
{
    return EST_F32_PAST_L1 * est_f32_lost(bytes / m->l1d) + EST_F32_PAST_L2 * est_f32_lost(bytes / m->l2) +
           EST_F32_PAST_L3 * est_f32_lost(bytes / (m->l3 > 0 ? m->l3 : m->l2));
}
//! The cycles of a pass.
static double est_f32_pass(double work, double fetch)
{
    return work > fetch ? work + fetch / 2 : fetch + work / 2;
}
/*! Tells whether the r legs of a kernel, `step` bytes apart, and a line of its table need more places in one set of
 *  the L1 cache than it has. */
static int est_f32_crowded(const est_machine_t *m, int r, long long step)
{
    const long long way = est__l1_way(m), low = step & -step;
    return r * (low < way ? low : way) > (est__l1_ways(m) - 1) * way;
}

//! A plan.
typedef struct
{
    int route;              //!< the engine: VFFT_K1_IL_FCP or _PRIME; of a power of two _ZCP or _MONO, if it has one
    vfft_fcp_shape_t fcp;   //!< its shape
    vfft_zcp_shape_t zcp;
    int method, M;          //!< the prime engine: its method, and its convolution or the side of its split
    double cycles;          //!< of one transform, as predicted; of a power of two, those of its best chain
} est_f32_t;

//! Takes a candidate that is faster than the plan so far, by more than the sums are rounded.
static void est_f32_take(est_f32_t *p, double cycles, int route, const vfft_fcp_shape_t *fcp, int method, int M)
{
    if (!(cycles < p->cycles * (1 - 1e-9))) return;
    p->cycles = cycles;
    p->route = route;
    p->method = method;
    p->M = M;
    if (fcp) p->fcp = *fcp;
}

/*!
 * @name A chain
 * @{
 */

/*! Cuts a chain in one part into pieces where its plane passes a cache: the largest tile that fills at most half of
 *  the L1 cache, where two later stages or more run inside it, and the largest group, for the L2 cache. */
static void est_f32_pieces(const est_machine_t *m, int N, vfft_fcp_shape_t *z)
{
    const long long plane = _il_dp_fcp_bytes(N, z->chain[0]);
    if (plane > m->l1d) z->tile = _il_dp_fcp_piece(z->chain, z->nf, m->l1d / 2);
    if (_fcp_stages_of(z, z->tile) < 3) z->tile = 0;
    if (plane > m->l2) z->group = _il_dp_fcp_piece(z->chain, z->nf, m->l2 / 2);
    if (z->group <= z->tile) z->group = 0;
}
/*! The cycles of a chain in one part. The stages inside a tile fetch the plane once, together. Those between tile and
 *  group find their lines and their table where the group leaves them, and every later stage goes over the plane.
 *  Where the legs of a kernel crowd the L1 cache, it fetches and writes each line twice. */
static double est_f32_one_part(const est_machine_t *m, int N, const vfft_fcp_shape_t *z)
{
    const int R0 = z->chain[0];
    const double data = 8.0 * N, plane = (double)_il_dp_fcp_bytes(N, R0);
    double all = data + plane, inside = 0, cycles;
    int s, before;
    for (s = 1, before = R0; s < z->nf; before *= z->chain[s++])
        all += (double)_fcp_records_bytes(z->chain[s], before, R0);
    cycles = est_f32_pass((N / R0 + 3) / 4 * est_f32_first(R0) / 6.0, (data + plane) / 64 * est_f32_line(m, all));
    for (s = 1, before = R0; s < z->nf; before *= z->chain[s++])
    {
        const int r = z->chain[s], end = before * r;
        const double work = est_f32_turns(N, r, before, R0) * est_f32_later(r) / 6.0;
        const double table = (double)_fcp_records_bytes(r, before, R0);
        double fetch;
        if (end <= z->tile)
        {
            inside += work;
            if (end == z->tile) cycles += est_f32_pass(inside, plane / 64 * est_f32_line(m, plane));
            continue;
        }
        if (end <= z->group)
            fetch = (plane + N / z->group * table) / 64 * est_f32_line(m, _il_dp_fcp_bytes(z->group, R0) + table);
        else
            fetch = plane / 64 * est_f32_line(m, plane + table) + table / 64 * est_f32_line(m, all);
        if (est_f32_crowded(m, r, _il_dp_fcp_bytes(before, R0)))
            fetch += 2 * EST_F32_PAST_L1 * (plane + (end == N ? data : 0)) / 64;
        cycles += est_f32_pass(work, fetch);
    }
    return cycles;
}

/*! The row of a chain in two parts: the first product of its radices, two at least, that is no shorter than the
 *  columns are high. Two radices are left behind it. */
static int est_f32_row(int N, const vfft_fcp_shape_t *z)
{
    int s, row = z->chain[0] * z->chain[1];
    for (s = 2; s + 2 < z->nf && row < N / row; s++) row *= z->chain[s];
    return row;
}
/*! The cycles of a chain in two parts, with turned rows. First the columns, sixteen at a time, through the stages of
 *  the row; the last of them turns the rows and writes the plane, with six arithmetic instructions and shuffles, a load
 *  and a store for a vector of four points. Then the rows in strips of sixteen: a copy, a load and a store for a
 *  vector, and the stages behind the row, each over all the strips. Where the strips pass two thirds of the L1 cache,
 *  the engine cuts them for these stages. */
static double est_f32_two_parts(const est_machine_t *m, int N, const vfft_fcp_shape_t *z)
{
    const int R0 = z->chain[0], row = z->row, high = N / row, strips = (row + 15) / 16, last = z->chain[z->nf - 1];
    const int inner = _fcp_stages_of(z, row); //!< the stages of the row
    const double column = (double)_il_dp_fcp_bytes(row, R0), strip = 128.0 * high;
    double tables = 0, all, cycles, work, fetch;
    int s, before;
    for (s = inner, before = row; s < z->nf; before *= z->chain[s++])
        tables += (double)_fcp_records_bytes(z->chain[s], before / row * 16, 16);
    all = 16.0 * N + tables;
    cycles = est_f32_pass((double)(row / R0) * ((high + 3) / 4) * est_f32_first(R0) / 6,
                          N / 4.0 * est_f32_line(m, all) + high * column / 64 * est_f32_line(m, 16 * column));
    for (s = 1, before = R0; s < inner; before *= z->chain[s++])
    {
        const int r = z->chain[s];
        const double table = (double)_fcp_records_bytes(r, before, R0), line = est_f32_line(m, column + table);
        work = (double)high * est_f32_turns(row, r, before, R0) * est_f32_later(r) / 6;
        fetch = high * (column / 64 * (s == 1 ? est_f32_line(m, 16 * column) : line) + table / 64 * line);
        if (s == inner - 1)
        {
            work += N * 7.0 / 12;
            fetch += N / 8.0 * est_f32_line(m, all);
        }
        cycles += est_f32_pass(work, fetch);
    }
    work = N / 12.0;
    fetch = N / 4.0 * est_f32_line(m, 8.0 * N) + strips * tables / 64 * est_f32_line(m, tables + strip);
    for (s = inner; s < z->nf - 1; s++)
    {
        const int r = z->chain[s];
        work += strips * 4.0 * (high / r) * est_f32_later(r) / 6;
        fetch += strips * strip / 64 * est_f32_line(m, 3 * strip > 2 * m->l1d ? strip / last : strip);
    }
    cycles += est_f32_pass(work, fetch);
    return cycles + est_f32_pass(strips * 4.0 * (high / last) * est_f32_later(last) / 6,
                                 N / 4.0 * est_f32_line(m, all) + strips * strip / 64 * est_f32_line(m, strip));
}

//! The work of a chain.
static long long est_f32_work(int N, const vfft_chain_t *c)
{
    const int R0 = c->R[0];
    long long work = (long long)((N / R0 + 3) / 4) * est_f32_first(R0);
    int s, before;
    for (s = 1, before = R0; s < c->n; before *= c->R[s++])
        work += est_f32_turns(N, c->R[s], before, R0) * est_f32_later(c->R[s]);
    return work;
}
/*! Gives a length the chain with the fewest cycles; nothing where it has no chain. Two parts pay only where the data
 *  pass the L2 cache. Without memory for the sets there is no chain either, and the replay refuses the plan. */
static void est_f32_chain(const est_machine_t *m, int N, est_f32_t *p)
{
    int radix[VFFT_FCP_COUNT(VFFT_FCP_LATER) + VFFT_FCP_MAX_PRIMES], cur[VFFT_CHAIN_MAX_K];
    int best[EST_F32_SETS], n = 0, over = 0, kept = 0, i, k;
    long long work[EST_F32_SETS];
    vfft_chain_engine_t e;
    vfft_chain_t *set = (vfft_chain_t *)vfft_plain_malloc(sizeof *set * VFFT_CHAIN_SETS_MAX);
    if (!set) return;
    memset(&e, 0, sizeof e);
    memcpy(radix, VFFT_FCP_LATER, sizeof VFFT_FCP_LATER);
    e.npool = VFFT_FCP_COUNT(VFFT_FCP_LATER) + vfft_fcp_primes(N, radix + VFFT_FCP_COUNT(VFFT_FCP_LATER));
    for (i = 0; i < VFFT_FCP_COUNT(VFFT_FCP_FIRST); i++)
        if (N % VFFT_FCP_FIRST[i] == 0 && N / VFFT_FCP_FIRST[i] >= 4)
        {
            cur[0] = VFFT_FCP_FIRST[i];
            _vfft_chain_sets_rec(&e, N / cur[0], 0, 1, cur, 1, radix, set, &n, &over);
        }
    for (i = 0; i < n; i++) //! the sets with the least work, in rising order
    {
        const long long w = est_f32_work(N, &set[i]);
        int at = kept;
        while (at > 0 && w < work[at - 1]) at--;
        if (at == EST_F32_SETS) continue;
        if (kept < EST_F32_SETS) kept++;
        for (k = kept - 1; k > at; k--)
        {
            work[k] = work[k - 1];
            best[k] = best[k - 1];
        }
        work[at] = w;
        best[at] = i;
    }
    for (k = 0; k < kept; k++)
    {
        vfft_chain_t c = set[best[k]];
        do
        {
            vfft_fcp_shape_t z;
            memset(&z, 0, sizeof z);
            z.nf = c.n;
            memcpy(z.chain, c.R, sizeof(int) * (size_t)c.n);
            est_f32_pieces(m, N, &z);
            est_f32_take(p, est_f32_one_part(m, N, &z), VFFT_K1_IL_FCP, &z, 0, 0);
            if (8LL * N <= m->l2 || z.nf < 4) continue;
            z.tile = z.group = 0;
            z.row = est_f32_row(N, &z);
            z.turned = 1;
            est_f32_take(p, est_f32_two_parts(m, N, &z), VFFT_K1_IL_FCP, &z, 0, 0);
        } while (vfft_chain_next(&c));
    }
    free(set);
}
//! @}

/*!
 * @brief Plans a length.
 *
 * A power of two gets the cycles of its best chain, whichever engine runs it: the prime engine compares it with chains.
 *
 * The loops of a convolution take the longer of their work and their fetches: they go over the data from front to
 * back. A line that they only read counts half. Their work is counted as in the kernels: 0.542 cycles for the product
 * of two complex values, and 4/3 for one that is fetched or put through the index list of Rader's method. The second
 * pass of a split is a pass like those of a chain. It copies its columns, and multiplies them by twiddles, in 2 cycles
 * a point.
 *
 * @param m  the machine
 * @param N  the length
 * @param ip 1 for a transform in place
 * @param p  out: the plan
 */
static void est_f32_plan(const est_machine_t *m, int N, int ip, est_f32_t *p)
{
    const double n = N;
    int M[VFFT_POLICY_F32_BLUE_M], P;
    est_f32_t a, b;
    memset(p, 0, sizeof *p);
    p->route = VFFT_K1_IL_FCP;
    p->cycles = HUGE_VAL;
    if (est_f32_first(N)) //! one kernel: a quarter of its turn for four columns
        p->cycles = est_f32_first(N) / 24.0;
    else if (vfft_fcp_short_prime(N))
        p->cycles = est_f32_later(N) / 24.0;
    else
        est_f32_chain(m, N, p);
    if ((N & (N - 1)) == 0)
    {
        if (vfft_zcp_band(N))
        {
            p->route = VFFT_K1_IL_ZCP;
            vfft_zcp_shape_of(N, 1, ip, m->short_runs, m->l1d, m->l2, &p->zcp);
        }
        else if (vfft_k1_mono_il_nforms(N))
            p->route = VFFT_K1_IL_MONO;
        return;
    }
    if (vfft_fcp_whole(N))
    {
        memset(&p->fcp, 0, sizeof p->fcp);
        p->fcp.nf = 1;
        p->fcp.chain[0] = N;
        return;
    }
    if (!vfft_policy_prime_cell(N)) return;
    if (vfft_policy_f32_rader(N))
    {
        est_f32_plan(m, N - 1, 0, &a);
        est_f32_take(p, 2 * a.cycles + fmax((2 * 4.0 / 3 + 0.542) * (n - 1), (12 * n + 28 * (n - 1)) / 64 *
                                            est_f32_line(m, 16 * n + 28 * (n - 1))),
                     VFFT_K1_IL_PRIME, NULL, VFFT_PRIME_F32_RADER, N - 1);
    }
    if ((P = vfft_policy_f32_split(N)) != 0)
    {
        est_f32_plan(m, P, 1, &a);
        est_f32_plan(m, N / P, 1, &b);
        est_f32_take(p, N / P * a.cycles + est_f32_pass(P * b.cycles + 2 * n, n / 2 * est_f32_line(m, 24 * n)),
                     VFFT_K1_IL_PRIME, NULL, VFFT_PRIME_F32_SPLIT, P);
    }
    if (vfft_policy_f32_blue_m(N, M) > 0)
    {
        est_f32_plan(m, M[0], 0, &a);
        est_f32_take(p, 2 * a.cycles + fmax(0.542 * (2 * n + M[0]), (24 * n + 20.0 * M[0]) / 64 *
                                            est_f32_line(m, 24 * n + 24.0 * M[0])),
                     VFFT_K1_IL_PRIME, NULL, VFFT_PRIME_F32_BLUESTEIN, M[0]);
    }
}

static int est_f32_put(const est_machine_t *m, vw2_store_t *st, int N, int ip, est_f32_t *p, char *why, size_t whylen);
/*! Writes the row of the second pass of a split: P transforms of Q points side by side. The stage of a column chain
 *  that has no twiddles is its last one, so the radices of the best chain stand in it from the last to the first.
 *  Where Q has no such chain, the pass turns its columns and runs the plan of Q in place, which goes on the row
 *  under tpc_. */
static int est_f32_put_columns(const est_machine_t *m, vw2_store_t *st, int Q, int P, char *why, size_t whylen)
{
    const int turned = vfft_policy_il2d_turned(Q);
    struct vfft_wisdom_s *C = NULL;
    vw2_ilcol_key_t ck;
    vw2_key_t key;
    est_f32_t p;
    int R[VFFT_FCP_MAX_NF] = { Q }, n = 1, s, ok;
    est__colkey(&ck, 1, Q, P, 0);
    ck.lm = 1;
    if (!turned && !est_f32_first(Q))
    {
        memset(&p, 0, sizeof p);
        p.cycles = HUGE_VAL;
        est_f32_chain(m, Q, &p);
        n = p.fcp.nf;
        for (s = 0; s < n; s++) R[s] = p.fcp.chain[n - 1 - s];
    }
    ok = n && vw2_ilcol_chain_bank(st, &ck, R, n, -1, -1, -1, -1, -1, -1, 0.0) == VW2_OK &&
         vw2_ilcol_tok_seti(st, &ck, turned ? "tpc" : "sw", turned) == VW2_OK;
    if (ok && turned)
    {
        vw2__ilcol_key(&ck, &key);
        ok = (C = vfft_child_store_new()) != NULL && !est_f32_put(m, &C->vw2, Q, 1, &p, why, whylen) &&
             vfft_child_row_update(st, &key, "tpc_", C);
        vfft_child_store_free(C);
    }
    return ok ? 0 : est_refuse(why, whylen, "the row of %d transforms of %d points was not written", P, Q);
}
/*! Plans a length and writes its rows: its own and, under a method of the prime engine, those of its parts. Returns 0,
 *  or -1 with the reason. */
static int est_f32_put(const est_machine_t *m, vw2_store_t *st, int N, int ip, est_f32_t *p, char *why, size_t whylen)
{
    vfft_oop_il_entry_t e;
    est_f32_t part;
    est_f32_plan(m, N, ip, p);
    memset(&e, 0, sizeof e);
    e.N = N;
    e.K = 1;
    e.kind = VFFT_OOP_KIND_BAILEY2V;
    e.place_ip = ip;
    e.k1_il_route = p->route;
    e.il_kv = p->route == VFFT_K1_IL_MONO; //! the plain form of a kernel for everything
    e.il_kv_raced = 1;
    if (p->route == VFFT_K1_IL_ZCP)
        _zcp_to_row(&e, &p->zcp);
    if (p->route == VFFT_K1_IL_FCP)
    {
        memcpy(e.il_fl, p->fcp.chain, sizeof(int) * (size_t)p->fcp.nf);
        e.il_fl_n = p->fcp.nf;
        e.il_tw = p->fcp.tile;
        e.il_group = p->fcp.group;
        e.il_line = p->fcp.row;
        e.il_turn = p->fcp.turned;
    }
    if (vw2_oop_bank_k1_il(st, &e) != VW2_OK ||
        (p->route == VFFT_K1_IL_PRIME && !_prime_f32_put(st, N, 1, p->method, p->M, -1)))
        return est_refuse(why, whylen, "the row of %d points was not written", N);
    if (p->route != VFFT_K1_IL_PRIME) return 0;
    if (est_f32_put(m, st, p->M, p->method == VFFT_PRIME_F32_SPLIT, &part, why, whylen)) return -1;
    return p->method == VFFT_PRIME_F32_SPLIT ? est_f32_put_columns(m, st, N / p->M, p->M, why, whylen) : 0;
}
//! Tells whether the create has built the plan that was written.
static int est_f32_built(const struct vfft_plan_s *h, const est_f32_t *p)
{
    switch (p->route)
    {
    case VFFT_K1_IL_MONO: return h->k1_mono_ilf != 0;
    case VFFT_K1_IL_ZCP: return h->k1zcp && vfft_zcp_shape_same(&h->k1zcp->shape, &p->zcp);
    case VFFT_K1_IL_FCP: return h->k1fcp && vfft_fcp_shape_same(&h->k1fcp->shape, &p->fcp);
    default: return h->k1ilpr && h->k1ilpr->method == p->method && h->k1ilpr->M == p->M;
    }
}

/*! The estimate create of the float library (_vfft_create_estimate). Returns NULL with the reason in the error record:
 *  for several threads, for a batch and for a rank above 1 there are no rules. */
static vfft_plan _vfft_create_estimate_f32(const est_machine_t *m, const vfft_cfg_t *cfg)
{
    struct vfft_wisdom_s *S;
    struct vfft_plan_s *h = NULL;
    est_build_report_t rep;
    est__meter_t m0;
    est_f32_t p;
    char why[640] = "";
    if (cfg->dims > 1 || cfg->howmany > 1 || cfg->nthreads > 1)
    {
        _vfft_warn(EST_WARN_PREFIX "at FP32 it plans one 1D transform on one thread (without VFFT_FLAG_ESTIMATE "
                   "every request is planned by measuring)");
        return NULL;
    }
    memset(&rep, 0, sizeof rep);
    vfft_env_init();      //! the floating-point mode of a create
    _vfft_create_lock();
    _vfft_create_depth++; //! inside a create, a read of the clock enters a scope
    vfft_replay_begin();  //! to the unlock: no developer switch, and nothing measured
    est__meter_read(&m0);
    S = vfft_child_store_new();
    if (!S)
        est_refuse(why, sizeof why, "out of memory");
    else if (!est_f32_put(m, &S->vw2, cfg->n[0], cfg->placement == VFFT_INPLACE, &p, why, sizeof why))
        h = est__replay(S, cfg, &m0, &rep, why, sizeof why);
    if (h && !est_f32_built(h, &p))
    {
        est_refuse(why, sizeof why, "the create built another plan than the rules gave");
        vfft_destroy((vfft_plan)h);
        h = NULL;
    }
    vfft_child_store_free(S);
    vfft_replay_end(NULL, 0);
    if (--_vfft_create_depth == 0)
        _vfft_scope_create_done(); //! leaves a scope that a read of the clock entered
    _vfft_create_unlock();
    if (!h)
        _vfft_warn(EST_WARN_PREFIX "%s", why);
    return (vfft_plan)h;
}

#endif // VFFT_FLOAT
#endif // VFFT_IL_C2C_ESTIMATE_F32_H
