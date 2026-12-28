/* estimate_race.c -- the estimate method's plans against the banked plans, TIMED (tracked, not wired into the library).
 *
 * For each length N (1D c2c, r2c or c2r, natural order, out of place or with `ip` in place, one thread) three
 * plans in one process:
 *   B   the banked plan: vfft_create from the store named (a store hit replays its row)
 *   E   the estimate plan: vfft_create with VFFT_FLAG_ESTIMATE (the library's formulas and build: a private
 *       in-memory store, no measuring, no store read; c2c il/estimate/c2c_estimate_il.h, r2c / c2r
 *       il/estimate/real_estimate_il.h); its recipe printed from this folder's est_plan_any
 *   B2  the banked plan created a second time: the control (B against itself = the noise floor)
 * In place (`ip`): every plan in place, one buffer per arm, laid out again from the seed (untimed) before every
 * block, the block's executes on that buffer. With `race`: only the banked create, per N, its time and whether it
 * raced (a miss races and banks into the store named), nothing timed.
 * Neither create may read the library's clock (VFFT_CLOCK_PROBE counts every read): a create that read it
 * measured, and its N is reported and skipped. The three outputs must agree. r2c runs VFFT_FORWARD on N
 * reals; c2r runs VFFT_BACKWARD on N/2 + 1 Hermitian bins (the imaginary parts of bin 0 and, at even N,
 * bin N/2 zero, so every engine reads the same input).
 * Protocol (the repo's single-thread law): vfft_measure_confine(0), the caller pinned to logical CPU 2,
 * HIGH priority; R rounds, the arms in a rotated order, 200 ms apart; each block = warm executes, then
 * REPS timed executes with REPS sized to ~80 ms. Reported per N: each arm's median over the rounds, and
 * the per-round ratios E/B and B2/B with their range.
 *
 *   estimate_race <store dir> [rounds=15] [c2c|r2c|c2r] [ip] [race] N...   (no N: every power of two 64..2^23)
 * Build: python gauntlet/build.py --compile --src src/estimate/estimate_race.c   (no --vfft) */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

static long est_clock_reads;
static void est_clock_probe(void);
#define VFFT_CLOCK_PROBE est_clock_probe()
#include "vfft.c"                    /* FIRST: the whole library in its own order (form_slot_gate.c:23); it
                                      * carries the library's estimate (il/estimate/estimate_il.h) */
#include "estimate_1d.h"             /* the real formulas: est_plan_any, est_recipe_print */
#include "estimate_build.h"          /* the real build: est_build_any_ex */
static void est_clock_probe(void) { est_clock_reads++; }

#define NARM 3
static const char *ARM[NARM] = { "B  banked", "E  estimate", "B2 control" };
static int g_ip;   /* `ip`: every plan in place */
#define PLACE_TOK (g_ip ? "ip" : "oop")

static double qpc_ns(void)
{
    LARGE_INTEGER f, c;
    QueryPerformanceFrequency(&f);
    QueryPerformanceCounter(&c);
    return 1e9 * (double)c.QuadPart / (double)f.QuadPart;
}
static int cmpd(const void *a, const void *b) { const double x = *(const double *)a, y = *(const double *)b; return x < y ? -1 : x > y; }

/* one shard of the store, loaded once */
static char *load_shard(const char *store, const char *name)
{
    char p[1024];
    FILE *f;
    long n;
    char *s;
    snprintf(p, sizeof p, "%s/%s", store, name);
    if (!(f = fopen(p, "rb"))) return NULL;
    fseek(f, 0, SEEK_END); n = ftell(f); fseek(f, 0, SEEK_SET);
    s = (char *)malloc((size_t)n + 1);
    n = (long)fread(s, 1, (size_t)n, f);
    s[n] = 0;
    fclose(f);
    return s;
}
/* a real row's payload: the text between the key's '|' and the next one (or the line's end) */
static void row_payload(const char *l, char *out, size_t cap)
{
    const char *p = strchr(l, '|'), *e = strchr(l, '\n'), *q;
    out[0] = 0;
    if (!p || (e && p > e)) return;
    for (p++; *p == ' '; p++) {}
    q = strchr(p, '|');
    if (!q || (e && q > e)) q = e ? e : p + strlen(p);
    while (q > p && (q[-1] == ' ' || q[-1] == '\r')) q--;
    snprintf(out, cap, "%.*s", (int)(q - p), p);
}
/* the stored real row for one N (wisdom2_real.txt, ord=nat place=oop, one thread) */
static char *g_real;
static void banked_real(const char *store, int t, int N, char *out, size_t cap)
{
    char key[160];
    const char *l;
    if (!g_real && !(g_real = load_shard(store, "wisdom2_real.txt"))) { snprintf(out, cap, "(no real shard)"); return; }
    snprintf(key, sizeof key, "@cell t=%s n=%d q=1 ord=nat place=%s isa=%s |", t == VFFT_R2C ? "r2c" : "c2r", N, PLACE_TOK,
             vfft_isa());   /* this build's row (isa=, wisdom2 v1.4) */
    if (!(l = strstr(g_real, key))) { snprintf(out, cap, "(no row)"); return; }
    row_payload(l, out, cap);
}
/* the estimate's real row for one N, from its recipe in the store's text */
static void est_real_tokens(const est_any_recipe_t *rc, const est_request_t *rq, char *out, size_t cap)
{
    static char buf[8192];
    char key[96];
    const char *l;
    out[0] = 0;
    est_recipe_print(rc, rq, buf, sizeof buf);
    snprintf(key, sizeof key, "t=%s n=%d q=1 ord=nat place=%s |", rq->transform == VFFT_R2C ? "r2c" : "c2r", rq->N, PLACE_TOK);
    if (!(l = strstr(buf, key))) { snprintf(out, cap, "%s (row not printed)", rc->eng); return; }
    row_payload(l, out, cap);
}

/* the stored row's recipe for one N, as its tokens (route, pair, ztt, flat, chain3, tile, four-step) */
static char *g_oop;   /* wisdom2_oop.txt, loaded once */
static void banked_tokens(const char *store, int N, char *out, size_t cap)
{
    char key[160];
    out[0] = 0;
    if (!g_oop && !(g_oop = load_shard(store, "wisdom2_oop.txt"))) { snprintf(out, cap, "(no oop shard)"); return; }
    snprintf(key, sizeof key, "@cell t=c2c n=%d q=1 ord=nat place=%s role=comp lay=il isa=%s |", N, PLACE_TOK, vfft_isa());
    const char *l = strstr(g_oop, key);
    if (!l) { snprintf(out, cap, "(no row)"); return; }
    const char *e = strchr(l, '\n');
    const char *p = strchr(l, '|') + 1;
    const char *want[] = { "il_route=", "il_pair=", "il_ztt=", "il_zcp=", "il_line=", "il_tw=", "il_group=", "il_chain=", "il_flat=", "fs_chain=", "fs_wl=", "fs_row_il_route=", "fs_row_il_ztt=", "fs_row_il_zcp=", "fs_row_il_pair=" };
    for (size_t w = 0; w < sizeof want / sizeof want[0]; w++)
    {
        const char *t = strstr(p, want[w]);
        if (!t || (e && t > e)) continue;
        const char *te = t;
        while (*te && *te != ' ' && *te != '\n' && *te != '\r') te++;
        size_t len = strlen(out);
        snprintf(out + len, cap - len, "%s%.*s", len ? " " : "", (int)(te - t), t);
    }
}
static void est_tokens(const est_recipe_t *rc, char *out, size_t cap)
{
    char s[96] = "";
    switch (rc->k1_il_route)
    {
    case VFFT_K1_IL_MONO: snprintf(out, cap, "mono"); return;
    case VFFT_K1_IL_2P_PURE: snprintf(out, cap, "2p %d.%d kv=0x%x", rc->il_R1, rc->il_R2, rc->il_kv); return;
    case VFFT_K1_IL_CHAIN3: snprintf(out, cap, "chain3 %d.%d.%d", rc->il_c3[0], rc->il_c3[1], rc->il_c3[2]); return;
    case VFFT_K1_IL_ZTT:
        for (int i = 0; i < rc->il_zt_n; i++) snprintf(s + strlen(s), sizeof s - strlen(s), "%s%d", i ? "." : "", rc->il_zt[i]);
        snprintf(out, cap, "ztt %s tw=%d", s, rc->il_tw);
        return;
    case VFFT_K1_IL_ZCP: snprintf(out, cap, "zcp %s", vfft_zcp_shape_text(&rc->il_zc, s, sizeof s)); return;
    case VFFT_K1_IL_FS: snprintf(out, cap, "fs %dx%d %.60s", rc->il_R1, rc->il_R2, rc->fs); return;
    case VFFT_K1_IL_FLAT:
        for (int i = 0; i < rc->il_fl_n; i++) snprintf(s + strlen(s), sizeof s - strlen(s), "%s%d", i ? "." : "", rc->il_fl[i]);
        snprintf(out, cap, "flat %s tw=%d", s, rc->il_tw);
        return;
    default: snprintf(out, cap, "route %d", rc->k1_il_route); return;
    }
}

int main(int argc, char **argv)
{
    if (argc > 1 && !strcmp(argv[1], "--where"))
    {   /* this CPU's folder of the library's own store, as recal_1d_probe --where prints it */
        printf("folder=%s\nidentity=%s\nbuild=%s\n", vfft_wisdom_folder(), vfft_wisdom_identity(), vfft_wisdom_build());
        return 0;
    }
    if (argc < 2) { printf("usage: estimate_race <store dir> [rounds] [c2c|r2c|c2r] [ip] [race] N...   (or --where)\n"); return 2; }
    const char *store = argv[1];
    const int R = argc > 2 ? atoi(argv[2]) : 15;
    if (R < 1 || R > 128) { printf("rounds: 1..128\n"); return 2; }
    int tf = VFFT_C2C, race = 0;
    int Ns[64], nN = 0;
    for (int i = 3; i < argc; i++)
    {
        if (!strcmp(argv[i], "c2c") || !strcmp(argv[i], "r2c") || !strcmp(argv[i], "c2r"))
            tf = !strcmp(argv[i], "r2c") ? VFFT_R2C : !strcmp(argv[i], "c2r") ? VFFT_C2R : VFFT_C2C;
        else if (!strcmp(argv[i], "ip")) g_ip = 1;
        else if (!strcmp(argv[i], "oop")) g_ip = 0;
        else if (!strcmp(argv[i], "race")) race = 1;
        else if (nN < 64) Ns[nN++] = atoi(argv[i]);
        else { printf("at most 64 lengths\n"); return 2; }
    }
    const char *tname = tf == VFFT_R2C ? "r2c" : tf == VFFT_C2R ? "c2r" : "c2c";
    if (!nN) for (int n = 64; n <= (1 << 23); n *= 2) Ns[nN++] = n;

    est_machine_t m;
    memset(&m, 0, sizeof m);
    m.lanes = VFFT_IL_VW;
    m.l1d = vfft_cpu_l1d_bytes();
    m.l2 = vfft_cpu_l2_bytes();
    m.l3 = vfft_cpu_l3_bytes();
    m.cores = vfft_topology()->ncores;
    m.l1d_ways = (int)vfft_cpu_l1d_ways();
    m.l2_ways = (int)vfft_cpu_l2_ways();
    m.short_runs = vfft_cpu_short_runs();
    printf("# machine: lanes %d, L1d %ld (%d-way), L2 %ld, L3 %ld, cores %d; store %s; rounds %d; %s; %s%s\n", m.lanes,
           m.l1d, m.l1d_ways, m.l2, m.l3, m.cores,
           store, R, tname, g_ip ? "in place" : "out of place", race ? "; RACE mode (banked creates only)" : "");
    if (race)
    {   /* the banked create only: a miss races and banks into the store named */
        for (int k = 0; k < nN; k++)
        {
            vfft_config_t c;
            memset(&c, 0, sizeof c);
            c.transform = tf; c.n[0] = Ns[k]; c.nthreads = 1; c.wisdom_dir = store;
            c.placement = g_ip ? VFFT_PLACEMENT_IN : VFFT_PLACEMENT_OUT;
            const long r0 = est_clock_reads;
            const double t0 = qpc_ns();
            vfft_plan p = vfft_create(&c);
            const double dt = (qpc_ns() - t0) * 1e-9;
            if (!p) printf("RACE N=%-8d %s %s REFUSED after %.2f s: %s\n", Ns[k], tname, PLACE_TOK, dt, vfft_error());
            else printf("RACE N=%-8d %s %s %s %.2f s (clock reads %ld) route %s\n", Ns[k], tname, PLACE_TOK,
                        est_clock_reads != r0 ? "raced+banked" : "replayed", dt, est_clock_reads - r0, vfft_plan_route(p));
            fflush(stdout);
            vfft_destroy(p);
        }
        return 0;
    }
    printf("# confine -> 0x%llx\n", (unsigned long long)vfft_measure_confine(0));
    SetThreadAffinityMask(GetCurrentThread(), (DWORD_PTR)1 << 2);
    printf("# HIGH priority: %s; caller on CPU %lu\n", SetPriorityClass(GetCurrentProcess(), HIGH_PRIORITY_CLASS) ? "ok" : "REFUSED",
           GetCurrentProcessorNumber());

    double sumB = 0, sumE = 0;
    int nTimed = 0;
    static char line[64][320];
    for (int k = 0; k < nN; k++)
    {
        const int N = Ns[k];
        char bt[512], et[512], why[768];
        if (tf == VFFT_C2C) banked_tokens(store, N, bt, sizeof bt);
        else banked_real(store, tf, N, bt, sizeof bt);
        vfft_plan p[NARM] = { 0 };
        /* B and B2: the public create from the scratch store */
        for (int a = 0; a < NARM; a += 2)
        {
            vfft_config_t c;
            memset(&c, 0, sizeof c);
            c.transform = tf; c.n[0] = N; c.nthreads = 1; c.wisdom_dir = store;
            c.placement = g_ip ? VFFT_PLACEMENT_IN : VFFT_PLACEMENT_OUT;
            const long r0 = est_clock_reads;
            p[a] = vfft_create(&c);
            if (est_clock_reads != r0) { printf("N=%-8d banked create MEASURED (clock read %ld times): skipped\n", N, est_clock_reads - r0); goto next; }
            if (!p[a]) { printf("N=%-8d banked create refused: %s\n", N, vfft_error()); goto next; }
        }
        /* E: the estimate, through the public flag; the recipe is printed from the library's formulas */
        {
            est_request_t rq = { N, tf, VFFT_ORDER_NATURAL, g_ip ? VFFT_PLACEMENT_IN : VFFT_PLACEMENT_OUT, 1 };
            vfft_config_t c;
            if (tf != VFFT_C2C)
            {
                est_any_recipe_t rc;
                if (est_plan_any(&m, &rq, &rc, why, sizeof why)) { printf("N=%-8d estimate refused (formula): %s\n", N, why); goto next; }
                est_real_tokens(&rc, &rq, et, sizeof et);
            }
            else
            {
                est_recipe_t rc;
                if (est_plan_1d(&m, &rq, &rc, why, sizeof why)) { printf("N=%-8d estimate refused (formula): %s\n", N, why); goto next; }
                est_tokens(&rc, et, sizeof et);
            }
            memset(&c, 0, sizeof c);
            c.transform = tf; c.n[0] = N; c.nthreads = 1; c.flags = VFFT_FLAG_ESTIMATE;
            c.placement = g_ip ? VFFT_PLACEMENT_IN : VFFT_PLACEMENT_OUT;
            const long r0 = est_clock_reads;
            p[1] = vfft_create(&c);
            if (est_clock_reads != r0) { printf("N=%-8d estimate create MEASURED: skipped\n", N); goto next; }
            if (!p[1]) { printf("N=%-8d estimate create refused: %s\n", N, vfft_error()); goto next; }
        }
        {
            /* c2c: N complex in and out. r2c: N reals in, N/2 + 1 bins out. c2r: N/2 + 1 Hermitian bins in,
             * N reals out. Every buffer holds the larger side. */
            const long H = N / 2 + 1;
            const long nin = tf == VFFT_C2C ? 2L * N : tf == VFFT_R2C ? (long)N : 2L * H;
            const long nout = tf == VFFT_C2C ? 2L * N : tf == VFFT_R2C ? 2L * H : (long)N;
            const int dir = tf == VFFT_C2R ? VFFT_BACKWARD : VFFT_FORWARD;
            const size_t bytes = (size_t)(tf == VFFT_C2C ? 2L * N : 2L * H) * sizeof(double);
            double *in = vfft_malloc(bytes), *out[NARM];
            unsigned s = 12345u;
            for (long i = 0; i < nin; i++) { s = s * 1664525u + 1013904223u; in[i] = (double)(s >> 8) / 16777216.0 - 0.5; }
            if (tf == VFFT_C2R) { in[1] = 0; if (!(N & 1)) in[2 * (N / 2) + 1] = 0; }
            /* in place: the arm's own buffer, laid out from the seed before each block (RELAY), executed on itself */
#define SRC(a) (g_ip ? out[(a)] : in)
#define RELAY(a) do { if (g_ip) memcpy(out[(a)], in, bytes); } while (0)
            for (int a = 0; a < NARM; a++) { out[a] = vfft_malloc(bytes); RELAY(a); vfft_execute(p[a], dir, SRC(a), out[a]); }
            double emax = 0, mag = 0;
            for (int a = 1; a < NARM; a++)
                for (long i = 0; i < nout; i++) { const double e = fabs(out[a][i] - out[0][i]); if (e > emax) emax = e; if (fabs(out[0][i]) > mag) mag = fabs(out[0][i]); }
            /* size the block to ~80 ms from a short probe of B */
            RELAY(0);
            double t0 = qpc_ns();
            for (int i = 0; i < 3; i++) vfft_execute(p[0], dir, SRC(0), out[0]);
            const double one = (qpc_ns() - t0) / 3;
            int reps = (int)(80e6 / one); if (reps < 3) reps = 3; if (reps > 200000) reps = 200000;
            int warm = reps / 10; if (warm < 2) warm = 2;
            static double t[NARM][128];
            for (int r = 0; r < R && r < 128; r++)
                for (int j = 0; j < NARM; j++)
                {
                    const int a = (j + r) % NARM;
                    RELAY(a);
                    for (int w = 0; w < warm; w++) vfft_execute(p[a], dir, SRC(a), out[a]);
                    t0 = qpc_ns();
                    for (int i = 0; i < reps; i++) vfft_execute(p[a], dir, SRC(a), out[a]);
                    t[a][r] = (qpc_ns() - t0) / reps;
                    Sleep(200);
                }
            double med[NARM], re[128], rc2[128];
            for (int a = 0; a < NARM; a++) { double v[128]; memcpy(v, t[a], sizeof(double) * R); qsort(v, R, sizeof(double), cmpd); med[a] = v[R / 2]; }
            for (int r = 0; r < R; r++) { re[r] = t[1][r] / t[0][r]; rc2[r] = t[2][r] / t[0][r]; }
            qsort(re, R, sizeof(double), cmpd); qsort(rc2, R, sizeof(double), cmpd);
            const int same = strstr(bt, "il_route=ztt") && !strncmp(et, "ztt", 3) ? 0 : 0;
            (void)same;
            snprintf(line[k], sizeof line[k], "%8d  B %10.1f  E %10.1f  B2 %10.1f   E/B %.3f [%.3f..%.3f]   B2/B %.3f [%.3f..%.3f]   agree %.0e",
                     N, med[0], med[1], med[2], re[R / 2], re[0], re[R - 1], rc2[R / 2], rc2[0], rc2[R - 1], emax / mag);
            printf("%s\n          banked: %s\n          estimate: %s\n", line[k], bt, et);
            fflush(stdout);
            sumB += log(med[0]); sumE += log(med[1]); nTimed++;
            for (int a = 0; a < NARM; a++) vfft_free(out[a]);
            vfft_free(in);
        }
    next:
        for (int a = 0; a < NARM; a++) if (p[a]) vfft_destroy(p[a]);
    }
    printf("\n# summary (ns per %s execute; E/B < 1 = estimate faster):\n", tname);
    for (int k = 0; k < nN; k++) if (line[k][0]) printf("%s\n", line[k]);
    if (nTimed) printf("# geometric mean E/B over %d lengths: %.3f\n", nTimed, exp((sumE - sumB) / nTimed));
    return 0;
}
