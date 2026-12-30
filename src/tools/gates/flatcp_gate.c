/* flatcp_gate.c -- FCP, the engine of the float library for lengths that are no powers of two
 * (src/core/il/rank1/il_flatcp_plan.h), without the planner: every kernel of its registry, the functions of
 * its larger primes (il_flatcp_prime.h) and every form of a plan, against the definition.
 *
 * The planner checks a plan forward only, and measures few of the shapes that a stored row may name. This
 * gate runs both directions of all of them:
 *   1. WHOLE    every length that has a kernel for the whole transform, as a plan of one stage, and the
 *               primes that have one (VFFT_FCP_WHOLE_PRIMES);
 *   2. CHAINS   every chain of every length up to 640 points without a prime factor above 19, and chains
 *               drawn at random for lengths up to 60,000. Together they run every radix of the first stage
 *               and every radix of the later ones that has kernels, as a middle stage and as the last;
 *   3. BLOCKS   chains drawn at random, with a tile, a group, or both;
 *   4. ROWS     the form in two parts, chains and rows drawn at random, with plain twiddles and with turned
 *               rows, on one thread and on several. A run on several threads must give the bits of the run
 *               on one;
 *   5. PRIMES   chains with a stage of a prime radix, every prime from 23 to VFFT_FCP_MAX_PRIME as a middle
 *               stage and as the last, some of them with a second such prime, with a tile, a group or rows;
 *   6. BATCHES  plans of every form on several transforms in one call, as they are and with their results
 *               written past the caches. They must give the bits of the single transforms;
 *   7. STORED   shapes of every form through the writer and the reader of their wisdom row. If one of the two
 *               lost a field, a later create would run another plan than the one that was measured, and its
 *               results would be right all the same;
 *   8. REFUSED  shapes that no plan can run: vfft_fcp_plan_create returns NULL;
 *   9. COLUMNS  the kernels over the columns of a plane, each called alone with 1 to 17 columns, with one
 *               plane and with two, and the first stage with its first leg elsewhere. No column beside them
 *               may change.
 * The last line of the kernels' list says whether 1 to 5 ran each of them in both directions.
 *
 * Every plan runs forward and backward, with two buffers and with one. The buffers start at every offset
 * within a vector for the short lengths, and at two of them for the others. Checked are the largest error of
 * a value, relative to the largest value of the result (the limit is LIMIT), the values before and after the
 * output, and that the input of a run with two buffers stays as it was. The reference is a transform in
 * double precision with twiddles that are exact to its last bit.
 *
 * No planner, and the store of 7 stays in memory. The threads are the library's own pool
 * (common/support/threads.h).
 *
 * Built only with the float library's kernels (gauntlet/build.py --float, or VFFT_FLOAT=1): without them the
 * gate prints SKIP and passes.
 * Run:   flatcp_gate.exe
 * Build: VFFT_FLOAT=1 python gauntlet/build.py --compile --src src/tools/gates/flatcp_gate.c
 *        (run_gates.py builds it; VFFT_FLOAT=1 in its environment reaches build.py) */
#include <stdio.h>

#ifndef VFFT_HAS_FLOAT
int main(void)
{
    printf("SKIP: no FP32 build (VFFT_HAS_FLOAT is not defined: gauntlet/build.py --float or VFFT_FLOAT=1)\n");
    return 0;
}
#else
#define VFFT_FLOAT 1
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include "il/rank1/il_flatcp_plan.h"
#include "il/rank1/il2p.h"
#include "common/wisdom/wisdom2.h"
#include "il/wisdom/wisdom2_oop_il.h"

#define LIMIT 1e-6   /* relative to the largest value of the result */
#define GUARD 64     /* values before and after each buffer */
#define THREADS 6

static int g_fail, g_plans, g_runs;
static double g_worst;

static unsigned g_seed = 1;
static unsigned rnd(void)
{
    g_seed ^= g_seed << 13; g_seed ^= g_seed >> 17; g_seed ^= g_seed << 5;
    return g_seed;
}
static void *xalloc(size_t bytes)
{
    void *p = malloc(bytes);
    if (!p) { printf("out of memory (%zu bytes)\n", bytes); exit(2); }
    return p;
}

/* ── the reference ─────────────────────────────────────────────────────── */

/* one length: its input, the spectra of both directions in double, and the largest value of them */
typedef struct
{
    int N;
    float *x;
    double *y[2], *cs, big;
} ref_t;
/* a transform in double, recursive, by the smallest factor; step = N / n */
static void dft(const double *cs, const double *in, size_t s, double *out, int n, int step, int bwd)
{
    int p = 2, m, q, k, r;
    if (n == 1) { out[0] = in[0]; out[1] = in[1]; return; }
    while (n % p) p++;
    m = n / p;
    for (q = 0; q < p; q++) dft(cs, in + 2 * s * q, s * p, out + 2 * (size_t)m * q, m, step * p, bwd);
    for (k = 0; k < m; k++)
    {
        double t[2 * VFFT_FCP_MAX_PRIME];
        for (q = 0; q < p; q++) { t[2 * q] = out[2 * ((size_t)m * q + k)]; t[2 * q + 1] = out[2 * ((size_t)m * q + k) + 1]; }
        for (r = 0; r < p; r++)
        {
            double a = 0, b = 0;
            for (q = 0; q < p; q++)
            {
                const size_t e = (size_t)((long long)q * (k + r * m) % n) * step;
                const double c = cs[2 * e], d = bwd ? cs[2 * e + 1] : -cs[2 * e + 1];
                a += t[2 * q] * c - t[2 * q + 1] * d;
                b += t[2 * q] * d + t[2 * q + 1] * c;
            }
            out[2 * ((size_t)m * r + k)] = a;
            out[2 * ((size_t)m * r + k) + 1] = b;
        }
    }
}
static void ref_make(ref_t *r, int N)
{
    double *d = (double *)xalloc(2 * sizeof(double) * (size_t)N);
    int i, dir;
    r->N = N;
    r->big = 0;
    r->x = (float *)xalloc(2 * sizeof(float) * (size_t)N);
    r->cs = (double *)xalloc(2 * sizeof(double) * (size_t)N);
    for (i = 0; i < N; i++) vfft_cs2pi_exact(i, N, &r->cs[2 * i], &r->cs[2 * i + 1]);
    for (i = 0; i < 2 * N; i++) d[i] = r->x[i] = (float)((int)(rnd() >> 8) - (1 << 23)) / (float)(1 << 23);
    for (dir = 0; dir < 2; dir++)
    {
        r->y[dir] = (double *)xalloc(2 * sizeof(double) * (size_t)N);
        dft(r->cs, d, 1, r->y[dir], N, 1, dir);
        for (i = 0; i < 2 * N; i++) if (fabs(r->y[dir][i]) > r->big) r->big = fabs(r->y[dir][i]);
    }
    free(d);
}
static void ref_free(ref_t *r) { free(r->x); free(r->cs); free(r->y[0]); free(r->y[1]); }

/* ── which kernels ran ─────────────────────────────────────────────────── */

static int g_first[VFFT_FCP_COUNT(_fcp_first_kernels)], g_mid[VFFT_FCP_COUNT(_fcp_later_kernels)],
    g_last[VFFT_FCP_COUNT(_fcp_later_kernels)], g_whole[VFFT_FCP_COUNT(_fcp_whole_kernels)];
/* the same for the larger primes, by the prime */
static char g_pmid[VFFT_FCP_MAX_PRIME + 1], g_plast[VFFT_FCP_MAX_PRIME + 1];
/* the stages that a plan of this shape runs with middle kernels and with last ones: in two parts the first
 * part ends with a last stage too */
static void ran(int N, const vfft_fcp_shape_t *z)
{
    int s, i, end = 0;
    if (z->nf == 1)
    {
        for (i = 0; i < VFFT_FCP_COUNT(_fcp_whole_kernels); i++) g_whole[i] |= _fcp_whole_kernels[i].N == N;
        return;
    }
    for (i = 0; i < VFFT_FCP_COUNT(_fcp_first_kernels); i++) g_first[i] |= _fcp_first_kernels[i].radix == z->chain[0];
    if (z->row) end = _fcp_stages_of(z, z->row) - 1;
    for (s = 1; s < z->nf; s++)
    {
        const int last = s == z->nf - 1 || s == end;
        for (i = 0; i < VFFT_FCP_COUNT(_fcp_later_kernels); i++)
            if (_fcp_later_kernels[i].radix == z->chain[s]) *(last ? &g_last[i] : &g_mid[i]) = 1;
        *(last ? &g_plast[z->chain[s]] : &g_pmid[z->chain[s]]) = 1;
    }
}

/* ── one plan ──────────────────────────────────────────────────────────── */

/* the run of a plan; the result goes to keep, if there is one */
static int run(const ref_t *r, const vfft_fcp_plan_t *p, const char *name, int dir, int ip, int off, float *keep)
{
    static float *buf[2];
    static int cap;
    const int N = r->N, n = 2 * (N + 2 * GUARD + 8);
    float *in, *out;
    double e = 0;
    int i, k, bad = 0;
    if (cap < N)
    {
        for (k = 0; k < 2; k++) { free(buf[k]); buf[k] = (float *)xalloc(sizeof(float) * (size_t)n); }
        cap = N;
    }
    in = buf[0] + 2 * (GUARD + off);
    out = ip ? in : buf[1] + 2 * (GUARD + ((3 * off + 1) & 3));
    for (i = 0; i < n; i++) { buf[0][i] = 1e30f; buf[1][i] = -1e30f; }
    memcpy(in, r->x, 2 * sizeof(float) * (size_t)N);
    vfft_fcp_plan_execute(p, dir, in, out);
    g_runs++;
    for (i = 0; i < 2 * N; i++)
    {
        const double d = fabs(out[i] - r->y[dir][i]);
        if (d > e || d != d) e = d;
        if (d != d) break;      /* a NaN is the error */
    }
    e /= r->big;
    if (e > g_worst || e != e) g_worst = e;
    if (!(e < LIMIT)) { printf("  FAIL %d = %s, %s, %s, offset %d: error %.1e\n", N, name, dir ? "backward" : "forward", ip ? "one buffer" : "two buffers", off, e); bad = 1; }
    if (!ip && memcmp(in, r->x, 2 * sizeof(float) * (size_t)N)) { printf("  FAIL %d = %s: the input changed\n", N, name); bad = 1; }
    for (k = 0; k < 2; k++)
        for (i = 0; i < n; i++)
        {
            const float *q = buf[k] + i, *user = k ? (ip ? NULL : out) : in;
            if (user && q >= user && q < user + 2 * N) { i += 2 * N - 1; continue; }
            if (*q != (k ? -1e30f : 1e30f)) { printf("  FAIL %d = %s, %s: a value outside of buffer %d changed\n", N, name, dir ? "backward" : "forward", k); bad = 1; break; }
        }
    if (keep) memcpy(keep, out, 2 * sizeof(float) * (size_t)N);
    return bad;
}
/* all runs of a shape; T > 1: once more on that many threads, for the same bits */
static void shape(const ref_t *r, const vfft_fcp_shape_t *z, int T)
{
    char name[80];
    vfft_fcp_plan_t *p = vfft_fcp_plan_create(r->N, z, 1), *all;
    const size_t nb = 2 * sizeof(float) * (size_t)r->N;
    float *a, *b;
    int dir, ip, off, bad = 0;
    vfft_fcp_shape_text(z, name, sizeof name);
    g_plans++;
    if (!p) { printf("  FAIL %d = %s: no plan\n", r->N, name); g_fail++; return; }
    ran(r->N, z);
    for (dir = 0; dir < 2; dir++)
        for (ip = 0; ip < 2; ip++)
            for (off = 0; off < 4; off += r->N < 300 ? 1 : 3) bad |= run(r, p, name, dir, ip, off, NULL);
    if (T > 1 && vfft_fcp_plan_legal(r->N, z, T))
    {
        all = vfft_fcp_plan_create(r->N, z, T);
        a = (float *)xalloc(nb); b = (float *)xalloc(nb);
        if (!all) { printf("  FAIL %d = %s: no plan for %d threads\n", r->N, name, T); bad = 1; }
        for (dir = 0; all && dir < 2; dir++)
            for (ip = 0; ip < 2; ip++)
            {
                bad |= run(r, p, name, dir, ip, 0, a);
                bad |= run(r, all, name, dir, ip, 0, b);
                if (memcmp(a, b, nb)) { printf("  FAIL %d = %s, %s: %d threads give other bits than one\n", r->N, name, dir ? "backward" : "forward", T); bad = 1; }
            }
        vfft_fcp_plan_destroy(all);
        free(a); free(b);
    }
    vfft_fcp_plan_destroy(p);
    g_fail += bad;
}

/* K transforms in one call against K calls on the same plan; then the same with results past the caches */
static void batch(const ref_t *r, const vfft_fcp_shape_t *z, int K, int T)
{
    const size_t n = 2 * (size_t)r->N, all = n * (size_t)K, room = all + 4 * GUARD + 16;
    float *want[2], *in = (float *)xalloc(room * sizeof(float)), *out = (float *)xalloc(room * sizeof(float));
    vfft_fcp_plan_t *p = vfft_fcp_plan_create(r->N, z, T);
    char name[80];
    size_t i;
    int past, dir, ip, k, bad = 0;
    vfft_fcp_shape_text(z, name, sizeof name);
    g_plans++;
    if (!p) { printf("  FAIL %d = %s: no plan for %d threads\n", r->N, name, T); g_fail++; free(in); free(out); return; }
    for (dir = 0; dir < 2; dir++)
    {
        want[dir] = (float *)xalloc(all * sizeof(float));
        for (i = 0; i < all; i++) in[i] = r->x[(i + 2 * (i / n)) % n]; /* each transform has other values */
        for (k = 0; k < K; k++) vfft_fcp_plan_execute(p, dir, in + (size_t)k * n, want[dir] + (size_t)k * n);
    }
    for (past = 0; past < 2; past++)
    {
        if (past && !vfft_fcp_plan_set_past(p)) { printf("out of memory\n"); exit(2); }
        for (dir = 0; dir < 2; dir++)
            for (ip = 0; ip < 3; ip++) /* two buffers, the output at the start of a line and elsewhere; one buffer */
            {
                float *x = in + 2 * GUARD, *y = ip == 2 ? x : out + 2 * GUARD, *base = ip == 2 ? in : out;
                while ((uintptr_t)y % 64) y += 2;
                if (ip == 1) y += 2 * (1 + rnd() % 7);
                if (ip == 2) x = y;
                for (i = 0; i < room; i++) in[i] = out[i] = 1e30f;
                for (i = 0; i < all; i++) x[i] = r->x[(i + 2 * (i / n)) % n];
                vfft_fcp_plan_execute_batch(p, dir, x, y, (size_t)K);
                g_runs++;
                if (memcmp(y, want[dir], all * sizeof(float))) { printf("  FAIL %d = %s, %d transforms on %d threads%s, %s, %s: other bits than one by one\n", r->N, name, K, T, past ? " past the caches" : "", dir ? "backward" : "forward", ip == 2 ? "one buffer" : "two buffers"); bad = 1; }
                for (i = 0; i < room; i++)
                    if ((base + i < y || base + i >= y + all) && base[i] != 1e30f) { printf("  FAIL %d = %s, %d transforms: a value outside of the output changed\n", r->N, name, K); bad = 1; break; }
            }
    }
    vfft_fcp_plan_destroy(p);
    free(in); free(out); free(want[0]); free(want[1]);
    g_fail += bad;
}

/* ── the shapes ────────────────────────────────────────────────────────── */

/* a chain of N drawn at random; 0 when the draw ended in a dead end */
static int draw(int N, vfft_fcp_shape_t *z)
{
    int R = _fcp_first_kernels[rnd() % VFFT_FCP_COUNT(_fcp_first_kernels)].radix, L;
    memset(z, 0, sizeof *z);
    if (N % R) return 0;
    z->chain[z->nf++] = R;
    for (L = N / R; L > 1; L /= R)
    {
        int tries = 0;
        do R = VFFT_FCP_LATER[rnd() % VFFT_FCP_COUNT(VFFT_FCP_LATER)]; while (L % R && ++tries < 100);
        if (L % R || z->nf >= VFFT_FCP_MAX_NF) return 0;
        z->chain[z->nf++] = R;
    }
    return vfft_fcp_plan_legal(N, z, 1);
}
/* the next prime after P */
static int next_prime(int P)
{
    int d;
    do for (P++, d = 2; d * d <= P && P % d; d++) {} while (d * d <= P);
    return P;
}
/* a chain with a stage of the prime radix P, the last one or a middle one, and with a second prime Q unless
 * that is 0. Returns its length, or 0 when it has more than 60,000 points or no plan can run it */
static int with_prime(int P, int Q, int last, vfft_fcp_shape_t *z)
{
    long long N = 1;
    int s, at, more = (int)(rnd() % 3);
    memset(z, 0, sizeof *z);
    z->chain[z->nf++] = _fcp_first_kernels[rnd() % VFFT_FCP_COUNT(_fcp_first_kernels)].radix;
    while (more--) z->chain[z->nf++] = VFFT_FCP_LATER[rnd() % VFFT_FCP_COUNT(VFFT_FCP_LATER)];
    if (Q) z->chain[z->nf++] = Q;
    if (!last) z->chain[z->nf++] = VFFT_FCP_LATER[rnd() % VFFT_FCP_COUNT(VFFT_FCP_LATER)];
    z->chain[z->nf++] = P;
    if (!last) /* before the last stage, or further to the front */
    {
        at = 1 + (int)(rnd() % (unsigned)(z->nf - 2));
        z->chain[z->nf - 1] = z->chain[at];
        z->chain[at] = P;
    }
    for (s = 0; s < z->nf; s++) N *= z->chain[s];
    return N <= 60000 && vfft_fcp_plan_legal((int)N, z, 1) ? (int)N : 0;
}
/* every chain of the remaining length L */
static void every(const ref_t *r, vfft_fcp_shape_t *z, int L)
{
    int i;
    if (L == 1) { if (z->nf > 1) shape(r, z, 1); return; }
    if (z->nf >= VFFT_FCP_MAX_NF) return;
    for (i = 0; i < VFFT_FCP_COUNT(VFFT_FCP_LATER); i++)
        if (L % VFFT_FCP_LATER[i] == 0)
        {
            z->chain[z->nf++] = VFFT_FCP_LATER[i];
            every(r, z, L / VFFT_FCP_LATER[i]);
            z->nf--;
        }
}
/* a length of the band between lo and hi */
static int length(int lo, int hi)
{
    int N;
    do N = lo + (int)(rnd() % (unsigned)(hi - lo + 1)); while (!vfft_fcp_band(N));
    return N;
}
/* the product of the first s radices */
static int first(const vfft_fcp_shape_t *z, int s)
{
    int P = 1, i;
    for (i = 0; i < s; i++) P *= z->chain[i];
    return P;
}
/* the shape z for T threads, recorded as the planner records a winner and read back. Returns 1 when every
 * field came back */
static int stored(vw2_store_t *s, int N, const vfft_fcp_shape_t *z, int T, int ip)
{
    vfft_oop_il_entry_t w, e;
    vfft_fcp_shape_t b;
    const int threads = T > 1 && z->row;
    memset(&w, 0, sizeof w); memset(&e, 0, sizeof e); memset(&b, 0, sizeof b);
    w.N = N; w.K = 1; w.k1_il_route = VFFT_K1_IL_FCP; w.place_ip = ip; w.nthreads = T; w.il_kv_raced = 1; w.ns = 100;
    memcpy(w.il_fl, z->chain, sizeof(int) * (size_t)z->nf);
    w.il_fl_n = z->nf; w.il_tw = z->tile; w.il_group = z->group; w.il_line = z->row; w.il_turn = z->turned;
    if (vw2_oop_bank_k1_il(s, &w) != VW2_OK) return 0;
    if (threads) /* the race of the threads adds its verdict to the row */
    {
        const vw2_rec_t *r = vw2__oop_k1_scan_pl(s, N, VW2_LAY_IL, 0, ip ? VW2_PL_IP : VW2_PL_OOP, T);
        vw2_key_t key;
        if (!r) return 0;
        key = r->key;
        if (vw2_update_field(s, &key, "il_mt", "1") != VW2_OK) return 0;
    }
    if (!vw2_oop_lookup_k1_il_cell(s, N, 0, ip, T, &e) || e.k1_il_route != VFFT_K1_IL_FCP || e.il_mt != threads ||
        e.il_fl_n < 1 || e.il_fl_n > VFFT_FCP_MAX_NF) return 0;
    b.nf = e.il_fl_n; memcpy(b.chain, e.il_fl, sizeof(int) * (size_t)b.nf);
    b.tile = e.il_tw; b.group = e.il_group; b.row = e.il_line; b.turned = e.il_turn;
    return vfft_fcp_shape_same(z, &b);
}

/* ── the kernels over columns ──────────────────────────────────────────── */

/* one kernel on `count` columns of the D digits of a stage, against the definition. The first stage has one
 * digit and no twiddles. form 0: one plane; 1: the result goes to a plane of its own; 2: and the first leg
 * stands apart from the others, as only the first stage allows */
static void column(int R, int later, int bwd, int D, size_t count, int form)
{
    const vfft_il2p_fn f = later ? vfft_il2p_signed_col_fn(R, bwd) : vfft_il2p_first_col_fn(R, bwd);
    const size_t P = count + 3, rows = (size_t)R * (size_t)D, n = 2 * P * rows, room = n + 4 * GUARD;
    float *was = (float *)xalloc(room * sizeof(float)), *in = (float *)xalloc(room * sizeof(float)),
          *out = (float *)xalloc(room * sizeof(float)), *apart = (float *)xalloc(2 * P * sizeof(float));
    float *x = in + 2 * GUARD, *y = form ? out + 2 * GUARD : x, *table = NULL;
    double *cs = (double *)xalloc(2 * sizeof(double) * rows), e = 0, big = 0;
    size_t i, k, values;
    int d, q, j, bad = 0;
    for (i = 0; i < rows; i++) vfft_cs2pi_exact((int)i, (int)rows, &cs[2 * i], &cs[2 * i + 1]);
    for (i = 0; i < room; i++)
    {
        was[i] = in[i] = (float)((int)(rnd() >> 8) - (1 << 23)) / (float)(1 << 23);
        out[i] = 7;
    }
    if (form == 2)
    {
        memcpy(apart, x, 2 * P * sizeof(float));
        for (k = 0; k < 2 * P; k++) x[k] = NAN; /* a kernel that reads the first leg here gives no number */
    }
    if (later && !(table = vfft_fcp_column_table((int)rows, R, &values))) { printf("out of memory\n"); exit(2); }
    f(x, form == 2 ? apart : NULL, y, NULL, table, NULL, (size_t)D * P, later ? P : 0, (size_t)D * P, later ? (size_t)D : 0, count);
    g_runs++;
    for (d = 0; d < D; d++)
        for (q = 0; q < R; q++)
            for (k = 0; k < P; k++)
            {
                const float *got = y + 2 * (((size_t)q * D + d) * P + k);
                double re = 0, im = 0, w;
                if (k >= count) /* a column beside them */
                {
                    const float *old = was + (got - in);
                    if (form ? got[0] != 7 || got[1] != 7 : memcmp(got, old, 8) != 0) bad = 1;
                    continue;
                }
                for (j = 0; j < R; j++)
                {
                    const long long turn = (long long)(2 * j > R ? j - R : j) * d + (long long)j * q % R * D;
                    const size_t at = (size_t)((turn % (long long)rows + (long long)rows) % (long long)rows);
                    const float *v = was + 2 * GUARD + 2 * (((size_t)j * D + d) * P + k);
                    const double c = cs[2 * at], s = bwd ? cs[2 * at + 1] : -cs[2 * at + 1];
                    re += v[0] * c - v[1] * s;
                    im += v[0] * s + v[1] * c;
                }
                w = fmax(fabs(got[0] - re), fabs(got[1] - im));
                if (w > e || w != w) e = w;
                big = fmax(big, fmax(fabs(re), fabs(im)));
            }
    for (i = 0; i < 2 * GUARD; i++)
        if (form ? out[i] != 7 || y[n + i] != 7 : in[i] != was[i] || y[n + i] != was[2 * GUARD + n + i]) bad = 1;
    e /= big;
    if (e > g_worst || e != e) g_worst = e;
    if (bad || !(e < LIMIT))
    {
        printf("  FAIL the %s stage of radix %d over %d columns, %s, form %d: error %.1e%s\n", later ? "later" : "first", R,
               (int)count, bwd ? "backward" : "forward", form, e, bad ? ", and a value beside them changed" : "");
        g_fail++;
    }
    vfft_aligned_free(table);
    free(was); free(in); free(out); free(apart); free(cs);
}
static void said(const char *what, int plans, int runs) { printf("%-8s %6d plans, %7d runs\n", what, g_plans - plans, g_runs - runs); }

int main(void)
{
    ref_t r;
    vfft_fcp_shape_t z;
    int i, j, N, plans, runs, missing = 0;
    setvbuf(stdout, NULL, _IONBF, 0);
    thread_pool_resize(THREADS);

    /* the planner has a list of its own for the first stage: a radix that is missing there is never planned */
    for (i = j = 0; i < VFFT_FCP_COUNT(VFFT_FCP_FIRST); i++) j += _fcp_first_of(VFFT_FCP_FIRST[i]) != NULL;
    if (j != i || j != VFFT_FCP_COUNT(_fcp_first_kernels)) { printf("  FAIL the planner and the engine list other first radices\n"); missing++; }

    plans = g_plans; runs = g_runs;
    for (i = 0; i < VFFT_FCP_COUNT(_fcp_whole_kernels); i++)
    {
        memset(&z, 0, sizeof z);
        z.nf = 1;
        z.chain[0] = _fcp_whole_kernels[i].N;
        ref_make(&r, z.chain[0]);
        shape(&r, &z, 1);
        ref_free(&r);
    }
    for (N = 23; N <= VFFT_FCP_MAX_WHOLE; N = next_prime(N))
    {
        memset(&z, 0, sizeof z);
        z.nf = 1;
        z.chain[0] = N;
        ref_make(&r, N);
        shape(&r, &z, 1);
        ref_free(&r);
    }
    said("WHOLE", plans, runs);

    plans = g_plans; runs = g_runs;
    for (N = 2; N <= 640; N++)
    {
        if (!vfft_fcp_band(N)) continue;
        ref_make(&r, N);
        for (i = 0; i < VFFT_FCP_COUNT(_fcp_first_kernels); i++)
        {
            const int R = _fcp_first_kernels[i].radix;
            memset(&z, 0, sizeof z);
            z.chain[z.nf++] = R;
            if (N % R == 0 && N / R >= 4) every(&r, &z, N / R);
        }
        ref_free(&r);
    }
    for (i = 0; i < 150; i++)
    {
        ref_make(&r, length(641, i < 120 ? 6000 : 60000));
        for (j = 0; j < 8; j++) if (draw(r.N, &z)) shape(&r, &z, 1);
        ref_free(&r);
    }
    said("CHAINS", plans, runs);

    plans = g_plans; runs = g_runs;
    for (i = 0; i < 150; i++)
    {
        ref_make(&r, length(200, i < 120 ? 6000 : 60000));
        for (j = 0; j < 12; j++)
        {
            if (!draw(r.N, &z) || z.nf < 3) continue;
            z.tile = rnd() % 3 ? first(&z, 2 + (int)(rnd() % (z.nf - 2))) : 0;
            z.group = rnd() % 2 ? first(&z, 2 + (int)(rnd() % (z.nf - 2))) : 0;
            if (vfft_fcp_plan_legal(r.N, &z, 1)) shape(&r, &z, 1);
        }
        ref_free(&r);
    }
    said("BLOCKS", plans, runs);

    plans = g_plans; runs = g_runs;
    for (i = 0; i < 150; i++)
    {
        ref_make(&r, length(200, i < 100 ? 6000 : i < 145 ? 60000 : 400000));
        for (j = 0; j < 12; j++)
        {
            if (!draw(r.N, &z) || z.nf < 4) continue;
            z.row = first(&z, 2 + (int)(rnd() % (z.nf - 3)));
            for (z.turned = 0; z.turned < 2; z.turned++)
                if (vfft_fcp_plan_legal(r.N, &z, 1)) shape(&r, &z, 2 + (int)(rnd() % (THREADS - 1)));
        }
        ref_free(&r);
    }
    said("ROWS", plans, runs);

    plans = g_plans; runs = g_runs;
    for (i = 23; i <= VFFT_FCP_MAX_PRIME; i = next_prime(i))
        for (j = 0; j < (i < 130 ? 6 : 4); j++)
        {
            const int Q = j > 3 ? next_prime(22 + (int)(rnd() % 36)) : 0; /* a second prime, below 60 */
            while (!(N = with_prime(i, Q, j & 1, &z))) {}
            if (j > 1 && z.nf >= 4 && rnd() % 2)
            {
                z.row = first(&z, 2 + (int)(rnd() % (z.nf - 3)));
                z.turned = (int)(rnd() % 2);
            }
            else if (j > 1 && z.nf >= 3)
            {
                z.tile = rnd() % 2 ? first(&z, 2 + (int)(rnd() % (z.nf - 2))) : 0;
                z.group = rnd() % 2 ? first(&z, 2 + (int)(rnd() % (z.nf - 2))) : 0;
            }
            if (!vfft_fcp_plan_legal(N, &z, 1)) z.tile = z.group = z.row = z.turned = 0;
            ref_make(&r, N);
            shape(&r, &z, z.row ? 2 + (int)(rnd() % (THREADS - 1)) : 1);
            ref_free(&r);
        }
    said("PRIMES", plans, runs);

    plans = g_plans; runs = g_runs;
    for (i = 0; i < VFFT_FCP_COUNT(_fcp_whole_kernels); i++)
    {
        memset(&z, 0, sizeof z);
        z.nf = 1;
        z.chain[0] = _fcp_whole_kernels[i].N;
        ref_make(&r, z.chain[0]);
        batch(&r, &z, 1 + (int)(rnd() % 3) + 1200 / z.chain[0], 1);
        ref_free(&r);
    }
    for (i = 0; i < 150; i++)
    {
        ref_make(&r, length(200, i < 120 ? 6000 : 60000));
        for (j = 0; j < 4; j++)
        {
            int T = 1;
            if (!draw(r.N, &z)) continue;
            if (j > 1 && z.nf >= 4) /* in two parts */
            {
                z.row = first(&z, 2 + (int)(rnd() % (z.nf - 3)));
                z.turned = j == 3;
                T = 1 + (int)(rnd() % THREADS);
                if (!vfft_fcp_plan_legal(r.N, &z, T)) T = 1;
            }
            if (vfft_fcp_plan_legal(r.N, &z, T)) batch(&r, &z, 1 + (int)(rnd() % 4), T);
        }
        ref_free(&r);
    }
    said("BATCHES", plans, runs);

    {
        vw2_store_t s;
        int n = 0, blocks = 0, rows = 0, turned = 0, lost = 0;
        vw2_open(&s, "flatcp_gate_no_store", 1); /* a directory that does not exist: nothing is read, and nothing is saved */
        for (i = 0; i < 400; i++)
        {
            const int T = 1 + (int)(rnd() % 3) * 3, ip = (int)(rnd() % 2);
            N = length(3, 400000);
            memset(&z, 0, sizeof z);
            if (i < VFFT_FCP_COUNT(_fcp_whole_kernels)) { z.nf = 1; z.chain[0] = N = _fcp_whole_kernels[i].N; }
            else if (N < 8 || !draw(N, &z)) continue;
            if (z.nf >= 4 && i % 2) { z.row = first(&z, 2 + (int)(rnd() % (z.nf - 3))); z.turned = i / 2 % 2; }
            else if (z.nf >= 3)
            {
                z.tile = rnd() % 3 ? first(&z, 2 + (int)(rnd() % (z.nf - 2))) : 0;
                z.group = rnd() % 2 ? first(&z, 2 + (int)(rnd() % (z.nf - 2))) : 0;
            }
            n++; blocks += z.tile || z.group; rows += z.row > 0; turned += z.turned;
            if (!stored(&s, N, &z, T, ip))
            {
                char t[96];
                printf("  FAIL N=%d T=%d %s: the row holds another plan than %s\n", N, T, ip ? "in place" : "out of place",
                       vfft_fcp_shape_text(&z, t, sizeof t));
                lost++;
            }
        }
        vw2_close(&s);
        printf("STORED   %6d rows: %d with a tile or a group, %d with a row, %d of them turned; %d lost a field\n", n, blocks, rows, turned, lost);
        g_fail += lost || !blocks || !rows || !turned;
    }

    {   /* length, chain, tile, group, row, turned (left out: 0), threads: each has one fault */
        static const struct { int N; vfft_fcp_shape_t z; int T; const char *why; } no[] = {
            { 131,  { 1, { 131 }, 0, 0, 0 }, 1, "a prime length without a kernel" },
            { 1042, { 2, { 2, 521 }, 0, 0, 0 }, 1, "a later stage of a prime above the largest radix" },
            { 184,  { 2, { 23, 8 }, 0, 0, 0 }, 1, "a first stage of a prime without kernels" },
            { 1000, { 1, { 1000 }, 0, 0, 0 }, 1, "a whole transform without a kernel" },
            { 60,   { 1, { 60 }, 0, 0, 0 }, 2, "a whole transform on two threads" },
            { 1000, { 4, { 8, 5, 5, 4 }, 0, 0, 0 }, 1, "a chain of another length" },
            { 1000, { 3, { 40, 5, 5 }, 0, 0, 0 }, 1, "a first stage of a radix without kernels" },
            { 1000, { 3, { 8, 25, 5 }, 0, 0, 0 }, 1, "a later stage of a radix without kernels" },
            { 21,   { 2, { 7, 3 }, 0, 0, 0 }, 1, "a first stage with three columns" },
            { 1000, { 0, { 0 }, 0, 0, 0 }, 1, "no stage" },
            { 1000, { 4, { 8, 5, 5, 5 }, 50, 0, 0 }, 1, "a tile that is no product of the first radices" },
            { 1000, { 4, { 8, 5, 5, 5 }, 1000, 0, 0 }, 1, "a tile of the whole length" },
            { 1000, { 4, { 8, 5, 5, 5 }, 200, 40, 0 }, 1, "a group smaller than the tile" },
            { 1000, { 4, { 8, 5, 5, 5 }, 0, 0, 0 }, 4, "several threads without a row" },
            { 1000, { 4, { 8, 5, 5, 5 }, 0, 0, 8 }, 1, "a row of one stage" },
            { 1000, { 4, { 8, 5, 5, 5 }, 0, 0, 200 }, 1, "a row with one stage behind it" },
            { 1000, { 4, { 8, 5, 5, 5 }, 40, 0, 40 }, 1, "a row and a tile" },
            { 1000, { 4, { 8, 5, 5, 5 }, 0, 0, 0, 1 }, 1, "turned rows in a chain without a row" },
            { 60,   { 1, { 60 }, 0, 0, 0, 1 }, 1, "turned rows in a whole transform" } };
        printf("REFUSED\n");
        for (i = 0; i < VFFT_FCP_COUNT(no); i++)
        {
            vfft_fcp_plan_t *p = vfft_fcp_plan_create(no[i].N, &no[i].z, no[i].T);
            if (p) { printf("  FAIL %s: a plan was made\n", no[i].why); g_fail++; vfft_fcp_plan_destroy(p); }
        }
    }

    {
        int R, first_ones = 0, later_ones = 0, bwd, form;
        size_t count;
        runs = g_runs;
        for (R = 2; R <= 64; R++)
        {
            const int one = vfft_il2p_first_col_fn(R, 0) != 0, later = vfft_il2p_signed_col_fn(R, 0) != 0;
            first_ones += one; later_ones += later;
            for (bwd = 0; bwd < 2; bwd++)
                for (count = 1; count <= 17; count++)
                {
                    for (form = 0; one && form < 3; form++) column(R, 0, bwd, 1, count, form);
                    for (form = 0; later && form < 2; form++) column(R, 1, bwd, 1 + (int)(rnd() % 9), count, form);
                }
        }
        printf("COLUMNS  %d first stages and %d later ones, %d runs\n", first_ones, later_ones, g_runs - runs);
        g_fail += !first_ones || !later_ones;
    }

    for (i = 0; i < VFFT_FCP_COUNT(_fcp_whole_kernels); i++) if (!g_whole[i]) { printf("  FAIL no run of the kernel of %d points\n", _fcp_whole_kernels[i].N); missing++; }
    for (i = 0; i < VFFT_FCP_COUNT(_fcp_first_kernels); i++) if (!g_first[i]) { printf("  FAIL no run of the first stage of radix %d\n", _fcp_first_kernels[i].radix); missing++; }
    for (i = 0; i < VFFT_FCP_COUNT(_fcp_later_kernels); i++)
    {
        if (!g_mid[i]) { printf("  FAIL no run of the middle stage of radix %d\n", _fcp_later_kernels[i].radix); missing++; }
        if (!g_last[i]) { printf("  FAIL no run of the last stage of radix %d\n", _fcp_later_kernels[i].radix); missing++; }
    }
    for (i = 23; i <= VFFT_FCP_MAX_PRIME; i = next_prime(i))
        if (!g_pmid[i] || !g_plast[i]) { printf("  FAIL no run of the prime radix %d as a %s stage\n", i, g_pmid[i] ? "last" : "middle"); missing++; }
    printf("kernels: %d whole, %d first, %d middle, %d last, each in both directions: %s\n", VFFT_FCP_COUNT(_fcp_whole_kernels),
           VFFT_FCP_COUNT(_fcp_first_kernels), VFFT_FCP_COUNT(_fcp_later_kernels), VFFT_FCP_COUNT(_fcp_later_kernels),
           missing ? "NOT ALL RAN" : "all ran");
    g_fail += missing;
    printf("%d plans, %d runs, largest error %.2e: %s\n", g_plans, g_runs, g_worst, g_fail ? "FAIL" : "ALL PASS");
    return g_fail != 0;
}
#endif
