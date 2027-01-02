/* vfftf_gate.c -- THE FP32 LIBRARY'S GATE (2026-11-10): what include/vfftf.h
 * serves, through its public door, against a double-precision reference, and
 * its refusals.
 *
 * SERVED (vfftf.h): C2C of rank 1 to 7; interleaved, natural order, in place or
 * out of place, one transform or a batch, any nthreads. At rank 1, per
 * N = 2, 4, ..., --max (default 2^20, at most 2^24), K = 1, a contiguous
 * batch of K = 3 (transform t at complex offset t N) and, up to 2^20 points, a
 * lane-major batch of K = 8 (element i of transform t at complex offset
 * 8 i + t), nthreads 1 and 4:
 *   1. an out-of-place plan and an in-place plan are created on the scratch
 *      store (COLD on purpose, run_gates: ("flag", False): every create races
 *      and banks into wisdom2f_oop.txt there);
 *   2. FORWARD and BACKWARD out of place, each against the double-precision
 *      reference of the SAME float input converted to double: an O(N log N)
 *      FFT in double written here (radix 2 at a power of two, by the smallest
 *      factor at other lengths, and by a convolution where that factor is above
 *      19), its twiddles cos/sin per index, so the
 *      reference carries double's rounding only. The error is the
 *      elementwise max |y - Y| over the reference's max magnitude across the
 *      whole batch; the FP32 limit is 1e-5 and a NaN fails. The output buffers
 *      are filled with NaN before each execute, so an element the plan never
 *      writes fails too;
 *   3. the in-place plan's forward and backward, each on a fresh copy of the
 *      input, against the same references and limit (an element the plan never
 *      writes keeps the input's value and fails). Whether they are bitwise the
 *      out-of-place results is printed, never asserted: each placement is raced
 *      and banked as its own row, so the two may run different chains; where
 *      the two rows hold the same plan the results were bitwise at every N.
 *   4. the OUT-OF-PLACE plan called with ONE buffer (out == in), forward and
 *      backward on a fresh copy of the input: served, against the same
 *      references and limit (the solo kernels' plan runs its alias-tolerant
 *      twins, every other route its own in-place form);
 *   5. the IN-PLACE plan called with TWO buffers: refused at the public door
 *      (vfftf.h: in place, out == in) -- vfft_error() names the plan IN-PLACE
 *      and the output buffer keeps its NaN fill;
 *   6. at K = 1 both plans are created again, now from their stored rows: the
 *      same route, the same threads and the same bits, forward and backward;
 *   7. at K = 1 the plans of VFFT_FLAG_ESTIMATE for both placements, forward
 *      and backward, against the same references and limit, with no measurement
 *      at the create. They come before the measured plans for the same threads,
 *      while the store has no row for these threads. And one plan is created only:
 *      12,648,448 points on 4 threads, whose reference would take minutes.
 * The lengths of ODD[] up to --max go through the same checks. FCP, the engine of
 * their chains, has a gate of its own for its kernels and forms (flatcp_gate.c). The
 * convolutions (il/rank1/il_prime_f32.h) and the splits (il/rank1/il_prime_split_f32.h)
 * are checked here alone, with the method and the size that the create chose.
 * At rank 2 to 7, the shapes of SHAPES[] with the same three batches, the same
 * thread counts and the checks 1 to 5; the reference transforms one axis
 * after another. All of these fit the L3 cache, so the walks of a larger plane,
 * which store past the caches (il/rank2/il2d_srow.h), do not run here.
 * REFUSED (vfftf.h: every other configuration): a length above 2^24, alone and as
 * an extent of a plane, a real transform (R2C), the split layout, and the estimate
 * for a batch, for a plane and beside VFFT_FLAG_PATIENT -- vfftf_create returns
 * NULL and vfft_error() names the reason.
 * Each plan's route (vfftf_info) is printed, never asserted.
 *
 * Built only with VFFT_HAS_FLOAT (gauntlet/build.py --float, or VFFT_FLOAT=1,
 * with the library's FP32 core): without it the gate prints SKIP and passes.
 * Run:   vfftf_gate.exe --wisdir <scratch dir> [--max N]
 * Build: VFFT_FLOAT=1 python gauntlet/build.py --compile --vfft --src src/tools/gates/vfftf_gate.c
 *        (run_gates.py builds it; VFFT_FLOAT=1 in its environment reaches build.py) */
#include <stdio.h>

#ifndef VFFT_HAS_FLOAT
int main(void)
{
    printf("SKIP: no FP32 build (VFFT_HAS_FLOAT is not defined: gauntlet/build.py --float or VFFT_FLOAT=1)\n");
    return 0;
}
#else
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include "vfft.h"
#include "vfftf.h"
#include "vfft_diagnostics.h" /* vfft_measure_scopes: the measurements entered */

#define LIMIT 1e-5        /* the FP32 pass limit: relative, elementwise max */
#define KB 3              /* the contiguous batch */
#define KL 8              /* the lane-major batch */
#define KL_MAX (1 << 20)  /* its longest transforms */

static const double PI = 3.14159265358979323846264338327950288;

/* the twiddle table of the largest N: cos and -sin of 2 pi j / NT, j < NT / 2 */
static double *g_twr, *g_twi;
static int g_nt;

static void tw_init(int nt)
{
    g_nt = nt;
    g_twr = (double *)malloc((size_t)(nt / 2 + 1) * sizeof(double));
    g_twi = (double *)malloc((size_t)(nt / 2 + 1) * sizeof(double));
    if (!g_twr || !g_twi) { printf("out of memory (twiddles)\n"); exit(2); }
    for (int j = 0; j < nt / 2; j++)
    {
        const double a = 2.0 * PI * (double)j / (double)nt;
        g_twr[j] = cos(a);
        g_twi[j] = -sin(a);
    }
}

static void ref_fft(double *z, int N, int backward);
/* the points of the convolution below: a power of two, 2 n - 1 or more */
static int conv_points(int n)
{
    int M = 1;
    while (M < 2 * n - 1) M *= 2;
    return M;
}
/* the reference at a length n whose prime factors are all above 19: Bluestein's convolution, on the radix-2 FFT
 * below. The chirp and its transform are kept for the next call with this length */
static void ref_conv(const double *in, size_t s, double *out, int n, int backward)
{
    static double *chirp, *with, *z;
    static int have;
    const int M = conv_points(n);
    const double sign = backward ? -1 : 1; /* backward = the forward transform of the conjugate, conjugated */
    if (have != n)
    {
        free(chirp); free(with); free(z);
        chirp = (double *)malloc(2 * (size_t)n * sizeof(double));
        with = (double *)calloc(2 * (size_t)M, sizeof(double));
        z = (double *)malloc(2 * (size_t)M * sizeof(double));
        if (!chirp || !with || !z) { printf("out of memory (the reference at %d points)\n", n); exit(2); }
        for (int j = 0; j < n; j++)
        {
            const double a = PI * (double)((long long)j * j % (2LL * n)) / n;
            chirp[2 * j] = cos(a);
            chirp[2 * j + 1] = -sin(a);
            with[2 * j] = with[2 * (j ? M - j : 0)] = cos(a);
            with[2 * j + 1] = with[2 * (j ? M - j : 0) + 1] = sin(a);
        }
        ref_fft(with, M, 0);
        have = n;
    }
    memset(z, 0, 2 * (size_t)M * sizeof(double));
    for (int j = 0; j < n; j++)
    {
        const double a = in[2 * s * j], b = sign * in[2 * s * j + 1], c = chirp[2 * j], d = chirp[2 * j + 1];
        z[2 * j] = a * c - b * d;
        z[2 * j + 1] = a * d + b * c;
    }
    ref_fft(z, M, 0);
    for (int j = 0; j < M; j++)
    {
        const double a = z[2 * j], b = z[2 * j + 1], c = with[2 * j], d = with[2 * j + 1];
        z[2 * j] = (a * c - b * d) / M;
        z[2 * j + 1] = (a * d + b * c) / M;
    }
    ref_fft(z, M, 1);
    for (int j = 0; j < n; j++)
    {
        const double a = z[2 * j], b = z[2 * j + 1], c = chirp[2 * j], d = chirp[2 * j + 1];
        out[2 * j] = a * c - b * d;
        out[2 * j + 1] = sign * (a * d + b * c);
    }
}

/* the reference at a length that is no power of two: recursive, by the smallest factor (19 at
 * most; ref_conv has the rest), with a table of all N values, cos and -sin of 2 pi j / N; step = N / n */
static double *g_mwr, *g_mwi;
static void ref_mix(const double *in, size_t s, double *out, int n, int step, int backward)
{
    int p = 2, m;
    if (n == 1) { out[0] = in[0]; out[1] = in[1]; return; }
    while (n % p && p <= 19) p++;
    if (p > 19) { ref_conv(in, s, out, n, backward); return; }
    m = n / p;
    for (int q = 0; q < p; q++) ref_mix(in + 2 * s * q, s * p, out + 2 * (size_t)m * q, m, step * p, backward);
    for (int k = 0; k < m; k++)
    {
        double t[2 * 19];
        for (int q = 0; q < p; q++) { t[2 * q] = out[2 * ((size_t)m * q + k)]; t[2 * q + 1] = out[2 * ((size_t)m * q + k) + 1]; }
        for (int r = 0; r < p; r++)
        {
            double a = 0, b = 0;
            for (int q = 0; q < p; q++)
            {
                const int e = (int)((long long)q * (k + r * m) % n) * step;
                const double wr = g_mwr[e], wi = backward ? -g_mwi[e] : g_mwi[e];
                a += t[2 * q] * wr - t[2 * q + 1] * wi;
                b += t[2 * q] * wi + t[2 * q + 1] * wr;
            }
            out[2 * ((size_t)m * r + k)] = a;
            out[2 * ((size_t)m * r + k) + 1] = b;
        }
    }
}
static void ref_other(double *z, int N, int backward)
{
    double *in = (double *)malloc(2 * (size_t)N * sizeof(double));
    g_mwr = (double *)malloc((size_t)N * sizeof(double));
    g_mwi = (double *)malloc((size_t)N * sizeof(double));
    if (!in || !g_mwr || !g_mwi) { printf("out of memory (the reference at N = %d)\n", N); exit(2); }
    for (int j = 0; j < N; j++) { g_mwr[j] = cos(2.0 * PI * j / N); g_mwi[j] = -sin(2.0 * PI * j / N); }
    memcpy(in, z, 2 * (size_t)N * sizeof(double));
    ref_mix(in, 1, z, N, 1, backward);
    free(in); free(g_mwr); free(g_mwi);
}

/* the reference: an in-place iterative radix-2 DIT FFT in double over N complex
 * values (N <= g_nt), forward (e^-) or backward (e^+), unnormalized; ref_other where N is no
 * power of two */
static void ref_fft(double *z, int N, int backward)
{
    if (N & (N - 1)) { ref_other(z, N, backward); return; }
    for (int i = 1, j = 0; i < N; i++)
    {   /* the bit-reversal permutation */
        int bit = N >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j)
        {
            double t = z[2 * i]; z[2 * i] = z[2 * j]; z[2 * j] = t;
            t = z[2 * i + 1]; z[2 * i + 1] = z[2 * j + 1]; z[2 * j + 1] = t;
        }
    }
    for (int len = 2; len <= N; len <<= 1)
    {
        const int half = len >> 1, step = g_nt / len;   /* W_len^k = W_nt^(k nt / len) */
        for (int i = 0; i < N; i += len)
            for (int k = 0; k < half; k++)
            {
                const double wr = g_twr[k * step], wi = backward ? -g_twi[k * step] : g_twi[k * step];
                double *a = z + 2 * (i + k), *b = z + 2 * (i + k + half);
                const double br = b[0] * wr - b[1] * wi, bi = b[0] * wi + b[1] * wr;
                b[0] = a[0] - br; b[1] = a[1] - bi;
                a[0] += br; a[1] += bi;
            }
    }
}

/* max_j |a_j - b_j| / max_j |b_j| over n values; NaN when a holds a NaN */
static double relerr(const float *a, const double *b, size_t n)
{
    double e = 0.0, m = 0.0;
    for (size_t j = 0; j < n; j++)
    {
        const double d = fabs((double)a[j] - b[j]);
        if (d != d) return NAN;
        if (d > e) e = d;
        if (fabs(b[j]) > m) m = fabs(b[j]);
    }
    return m > 0 ? e / m : e;
}

/* the input: a fixed 64-bit LCG, uniform in [-0.5, 0.5), rounded to float */
static unsigned long long g_rng = 0x9E3779B97F4A7C15ull;
static float rnd(void)
{
    g_rng = g_rng * 6364136223846793005ull + 1442695040888963407ull;
    return (float)((double)(g_rng >> 11) * (1.0 / 9007199254740992.0) - 0.5);
}

static void *xalloc(size_t bytes)
{
    void *p = vfft_malloc(bytes);
    if (!p) { printf("out of memory (%zu bytes)\n", bytes); exit(2); }
    return p;
}

static vfft_config_t cfg_of(const char *W, int N, int ip, int K, int T)
{   /* a batch of KL is lane-major, any other contiguous */
    vfft_config_t c;
    memset(&c, 0, sizeof c);
    c.transform = VFFT_C2C;
    c.rank = 1;
    c.n[0] = N;
    c.howmany = (size_t)K;
    c.layout = VFFT_LAYOUT_INTERLEAVED;
    c.placement = ip ? VFFT_PLACEMENT_IN : VFFT_PLACEMENT_OUT;
    c.order = VFFT_ORDER_NATURAL;
    c.batch = K == KL ? VFFT_BATCH_LANE_MAJOR : K > 1 ? VFFT_BATCH_CONTIGUOUS : VFFT_BATCH_DEFAULT;
    c.nthreads = T;
    c.wisdom_dir = W;
    return c;
}

static const char *route_of(vfftf_plan p)
{
    vfft_info_t info;
    memset(&info, 0, sizeof info);
    if (vfftf_info(p, &info) != 0 || !info.route || !info.route[0]) return "-";
    return info.route;
}

/* the shapes of rank 2 to 7: short and long extents on either side, the column pass of one stage and of several,
 * the powers of two and then those with odd factors */
static const int SHAPES[][7] = {
    {2, 2}, {4, 4}, {8, 8}, {16, 16}, {32, 32}, {64, 64}, {128, 128}, {256, 256}, {2, 512}, {512, 2}, {8, 1024},
    {1024, 8}, {64, 512}, {512, 64}, {2, 2, 2}, {4, 4, 4}, {8, 8, 8}, {16, 16, 16}, {32, 32, 32}, {64, 64, 64},
    {4, 64, 16}, {128, 2, 32}, {4, 4, 4, 4}, {16, 8, 4, 32}, {64, 2, 2, 64}, {4, 4, 4, 4, 4}, {2, 16, 2, 8, 32},
    {4, 4, 4, 4, 4, 4}, {2, 4, 8, 2, 4, 8}, {4, 4, 4, 4, 4, 4, 4}, {2, 2, 2, 2, 2, 2, 2}, {8, 2, 4, 2, 2, 4, 16},
    {3, 3}, {5, 7}, {12, 15}, {19, 17}, {26, 77}, {48, 48}, {64, 100}, {100, 64}, {6, 1000}, {1000, 6}, {243, 20},
    {625, 9}, {120, 720}, {1001, 32}, {3, 5, 7}, {12, 10, 6}, {17, 8, 19}, {20, 30, 28}, {48, 64, 50}, {6, 5, 4, 3},
    {10, 12, 9, 14}, {3, 4, 5, 3, 2}, {5, 3, 2, 3, 4, 3}, {3, 2, 3, 2, 5, 2, 3},
    {23, 29}, {46, 46}, {8, 101}, {101, 8}, {211, 60}, {100, 1009}, {1009, 100}, {529, 7}, {23, 23, 23}, {16, 31, 12},
    {37, 6, 47}, {62, 5, 64}, {4, 29, 3, 46}, {23, 2, 3, 31}, {2, 3, 5, 2, 37}, {2, 23, 2, 3, 2, 5}, {2, 3, 2, 2, 23, 2, 3},
    {8336, 5}, {5, 8336}, {386, 12}, {12, 327}, {4, 218, 6}};

/* the lengths of rank 1 that are no powers of two: kernels for the whole transform, chains of two stages and
 * more, with and without tiles, and with their threads; then those with a prime factor above 19: primes with a
 * kernel, chains with a stage of a large prime radix, the convolutions of Rader and Bluestein, and splits, with
 * fewer columns than threads and with more, and with a large prime on either side; the last ones have a prime
 * factor from 109 to 191, where a chain and a split are measured */
static const int ODD[] = {3, 5, 6, 7, 9, 10, 12, 14, 15, 20, 21, 25, 35, 48, 60, 100, 125, 189, 243, 315, 343, 500, 720,
    1000, 1536, 2187, 2401, 5040, 10000, 15625, 44100, 100000, 177147, 300000, 823543, 1000000,
    11, 13, 17, 19, 22, 26, 34, 57, 121, 143, 169, 289, 361, 1001, 2310, 4199, 30030, 46189, 510510,
    23, 29, 47, 61, 101, 127, 131, 251, 509, 521, 1009, 2027, 4001, 46, 92, 230, 667, 529, 1018, 1058, 1681, 2300, 3127,
    3721, 10007, 10100, 10403, 23552, 65537, 101000, 131071, 188416, 524287, 1000003,
    1042, 1563, 2084, 8336, 9081, 10090, 64576, 100070, 272483, 1009000, 386, 1899, 21100, 43300, 327, 1308, 6040, 19100, 151000};
/* 1 when the gate runs the length: they go up to --max */
static int runs_at(int N, int nmax) { return N <= nmax; }

/* the reference of one transform of rank d, row-major: the FFT of every axis in turn */
static void ref_nd(double *z, int d, const int *n, int backward)
{
    size_t tot = 1, in = 1;
    double *line;
    for (int a = 0; a < d; a++) tot *= (size_t)n[a];
    line = (double *)malloc(2 * tot * sizeof(double));
    if (!line) { printf("out of memory (the reference)\n"); exit(2); }
    for (int a = d - 1; a >= 0; in *= (size_t)n[a--])
        for (size_t o = 0; o < tot; o += in * (size_t)n[a])
            for (size_t l = 0; l < in; l++)
            {
                double *b = z + 2 * (o + l);
                for (int i = 0; i < n[a]; i++) { line[2 * i] = b[2 * i * in]; line[2 * i + 1] = b[2 * i * in + 1]; }
                ref_fft(line, n[a], backward);
                for (int i = 0; i < n[a]; i++) { b[2 * i * in] = line[2 * i]; b[2 * i * in + 1] = line[2 * i + 1]; }
            }
    free(line);
}

/* one shape of rank 2 to 7: the cells of K = 1, KB and KL at 1 and 4 threads; returns the failed ones */
static int shape_cells(const char *W, const int *n, int *cells, double *worst)
{
    int d = 0, fails = 0;
    size_t N = 1;
    char name[64] = "";
    for (; d < 7 && n[d]; d++)
    {
        N *= (size_t)n[d];
        snprintf(name + strlen(name), sizeof name - strlen(name), "%s%d", d ? "x" : "", n[d]);
    }
    for (int ki = 0; ki < 3; ki++)
    {
        const int K = ki == 2 ? KL : ki ? KB : 1;
        const size_t len = 2 * N * (size_t)K;
        float *x = (float *)xalloc(len * sizeof(float)), *y = (float *)xalloc(len * sizeof(float));
        double *r[2], *one = (double *)malloc(2 * N * sizeof(double));
        for (size_t j = 0; j < len; j++) x[j] = rnd();
        for (int b = 0; b < 2; b++)
        {   /* the reference: every transform of the batch is gathered, transformed and spread again */
            r[b] = (double *)malloc(len * sizeof(double));
            if (!r[b] || !one) { printf("out of memory (%s)\n", name); exit(2); }
            for (int t = 0; t < K; t++)
            {
                const size_t s = ki == 2 ? KL : 1, at = ki == 2 ? (size_t)t : (size_t)t * N;
                for (size_t i = 0; i < N; i++) { one[2 * i] = x[2 * (at + i * s)]; one[2 * i + 1] = x[2 * (at + i * s) + 1]; }
                ref_nd(one, d, n, b);
                for (size_t i = 0; i < N; i++) { r[b][2 * (at + i * s)] = one[2 * i]; r[b][2 * (at + i * s) + 1] = one[2 * i + 1]; }
            }
        }
        for (int ti = 0; ti < 2; ti++)
        {
            double e = 0;
            int ok = 1;
            (*cells)++;
            for (int ip = 0; ip < 2; ip++)
            {
                vfft_config_t c = cfg_of(W, n[0], ip, K, ti ? 4 : 1);
                vfftf_plan p;
                c.rank = d;
                for (int a = 0; a < d; a++) c.n[a] = n[a];
                p = vfftf_create(&c);
                if (!p) { printf(" %-22s %-2d %-2d | *** FAIL *** refused: %s\n", name, K, ti ? 4 : 1, vfft_error()); ok = 0; continue; }
                for (int b = 0; b < 2; b++)
                {
                    double q;
                    if (!ip)
                    {   /* two buffers: the output starts as NaN, so an element that is never written fails */
                        memset(y, 0xff, len * sizeof(float));
                        vfftf_execute(p, b ? VFFT_BACKWARD : VFFT_FORWARD, x, y);
                        q = relerr(y, r[b], len);
                        if (!(q < LIMIT)) ok = 0;
                        if (!(q <= e)) e = q;
                    }
                    memcpy(y, x, len * sizeof(float));   /* one buffer, in either placement */
                    vfftf_execute(p, b ? VFFT_BACKWARD : VFFT_FORWARD, y, y);
                    q = relerr(y, r[b], len);
                    if (!(q < LIMIT)) ok = 0;
                    if (!(q <= e)) e = q;
                }
                if (ip)
                {   /* the in-place plan with two buffers: refused, and nothing is written */
                    const char *why;
                    memset(y, 0xff, len * sizeof(float));
                    vfftf_execute(p, VFFT_FORWARD, x, y);
                    why = vfft_error();
                    if (!why || !strstr(why, "IN-PLACE")) ok = 0;
                    for (size_t j = 0; j < len * sizeof(float); j++)
                        if (((const unsigned char *)y)[j] != 0xff) { ok = 0; break; }
                }
                vfftf_destroy(p);
            }
            if (!(e <= *worst)) *worst = e;
            printf(" %-22s %-2d %-2d | largest error %.2e%s\n", name, K, ti ? 4 : 1, e, ok ? "" : "   *** FAIL ***");
            if (!ok) fails++;
        }
        vfft_free(x); vfft_free(y);
        free(r[0]); free(r[1]); free(one);
    }
    return fails;
}

/* one refused configuration: NULL, and a message with the reason in it */
static int refused(const char *name, const vfft_config_t *c, const char *reason)
{
    vfftf_plan p = vfftf_create(c);
    const char *why = vfft_error();
    if (p)
    {
        printf("  *** FAIL *** %-24s served (route %s): vfftf.h refuses it\n", name, route_of(p));
        vfftf_destroy(p);
        return 0;
    }
    if (!why || !strstr(why, reason))
    {
        printf("  *** FAIL *** %-24s refused, but vfft_error() does not say \"%s\": %s\n", name, reason, why ? why : "(null)");
        return 0;
    }
    printf("  ok  %-24s refused: %.100s\n", name, why);
    return 1;
}

/* a plan made once more, now from its stored row, against the first one: the same route and threads, and the
 * same bits. x is the input, n its floats; y and z are room for the two results */
static int again(const vfft_config_t *c, vfftf_plan first, float *x, float *y, float *z, size_t n)
{
    const int ip = c->placement == VFFT_PLACEMENT_IN;
    vfftf_plan p = vfftf_create(c);
    vfft_info_t i1, i2;
    int same;
    if (!p) return 0;
    memset(&i1, 0, sizeof i1); memset(&i2, 0, sizeof i2);
    vfftf_info(first, &i1); vfftf_info(p, &i2);
    same = i1.route && i2.route && !strcmp(i1.route, i2.route) && i1.nthreads == i2.nthreads;
    for (int b = 0; b < 2; b++)
    {
        memcpy(y, x, n * sizeof(float));
        memcpy(z, x, n * sizeof(float));
        vfftf_execute(first, b ? VFFT_BACKWARD : VFFT_FORWARD, ip ? y : x, y);
        vfftf_execute(p, b ? VFFT_BACKWARD : VFFT_FORWARD, ip ? z : x, z);
        same &= memcmp(y, z, n * sizeof(float)) == 0;
    }
    vfftf_destroy(p);
    return same;
}

/* the largest error of the plans that VFFT_FLAG_ESTIMATE gives for c, in both placements, forward and backward;
 * NaN where a create refuses or measures. x is the input, n its floats, rf and rb the references; z is room for
 * the result */
static double estimated(vfft_config_t c, float *x, float *z, const double *rf, const double *rb, size_t n)
{
    double e = 0;
    c.flags |= VFFT_FLAG_ESTIMATE;
    for (int ip = 0; ip < 2; ip++)
    {
        const long scopes = vfft_measure_scopes();
        vfftf_plan p;
        c.placement = ip ? VFFT_PLACEMENT_IN : VFFT_PLACEMENT_OUT;
        p = vfftf_create(&c);
        if (!p || vfft_measure_scopes() != scopes)
        {
            printf("        estimate %s: %s\n", ip ? "ip" : "oop", p ? "measured" : vfft_error());
            if (p) vfftf_destroy(p);
            return NAN;
        }
        for (int b = 0; b < 2; b++)
        {
            double d;
            if (ip) memcpy(z, x, n * sizeof(float));
            else memset(z, 0xff, n * sizeof(float));
            vfftf_execute(p, b ? VFFT_BACKWARD : VFFT_FORWARD, ip ? z : x, z);
            d = relerr(z, b ? rb : rf, n);
            if (e == e && !(d <= e)) e = d;   /* a NaN is the largest, and stays */
        }
        vfftf_destroy(p);
    }
    return e;
}

int main(int argc, char **argv)
{
    const char *W = NULL;
    int nmax = 1 << 20, fails = 0, cells = 0, others = 0, refusals = 0, nt;
    double maxf = 0, maxb = 0, maxnd = 0, maxe = 0;
    int maxf_n = 0, maxb_n = 0;
    for (int a = 1; a + 1 < argc; a++)
    {
        if (!strcmp(argv[a], "--wisdir")) W = argv[a + 1];
        else if (!strcmp(argv[a], "--max")) nmax = atoi(argv[a + 1]);
    }
    if (!W || nmax < 2 || nmax > (1 << 24) || (nmax & (nmax - 1)))
    {
        printf("usage: %s --wisdir <scratch dir> [--max N]   (N a power of two, 2 .. 2^24; default 2^20)\n", argv[0]);
        return 2;
    }
    setvbuf(stdout, NULL, _IONBF, 0);
    nt = nmax > 2048 ? nmax : 2048; /* the longest radix-2 FFT of the references: 2048 for the extents of SHAPES[] */
    for (size_t i = 0; i < sizeof ODD / sizeof ODD[0]; i++)
        if (runs_at(ODD[i], nmax))
        {
            int n = ODD[i];
            others++;
            for (int p = 2; p <= 19; p++) while (n % p == 0) n /= p;
            if (n > 1 && conv_points(n) > nt) nt = conv_points(n);
        }
    printf("=== FP32 gate (vfftf.h): C2C pow2 N = 2..%d, %d of %d other lengths and %d shapes of rank 2 to 7, K = 1, %d (contiguous) and %d "
           "(lane-major), T = 1 and 4, oop + ip, fwd + bwd vs a double FFT, limit %.0e, oop and ip each; the oop plan on one buffer; "
           "the ip plan with two buffers refused; store %s ===\n", nmax, others, (int)(sizeof ODD / sizeof ODD[0]),
           (int)(sizeof SHAPES / sizeof SHAPES[0]), KB, KL, LIMIT, W);

    /* ── the refusals ── */
    {
        vfft_config_t c;
#define REFUSED(name, reason) (refusals++, fails += !refused(name, &c, reason))
        printf("refusals:\n");
        c = cfg_of(W, (1 << 24) + 1, 0, 1, 1);
        REFUSED("N = 2^24 + 1", "extents up to 16777216");
        c = cfg_of(W, 16, 0, 1, 1);
        c.rank = 2; c.n[1] = (1 << 24) + 1;
        REFUSED("16 x (2^24 + 1)", "extents up to 16777216");
        c = cfg_of(W, 64, 0, 1, 1);
        c.transform = VFFT_R2C;
        REFUSED("real (R2C), N = 64", "VFFT_C2C only");
        c = cfg_of(W, 64, 0, 1, 1);
        c.layout = VFFT_LAYOUT_SPLIT;
        REFUSED("split layout, N = 64", "VFFT_LAYOUT_INTERLEAVED only");
        c = cfg_of(W, 1000, 0, KB, 1);
        c.flags = VFFT_FLAG_ESTIMATE;
        REFUSED("estimate, a batch", "one 1D transform");
        c = cfg_of(W, 16, 0, 1, 1);
        c.rank = 2; c.n[1] = 16;
        c.flags = VFFT_FLAG_ESTIMATE;
        REFUSED("estimate, 16 x 16", "one 1D transform");
        c = cfg_of(W, 1000, 0, 1, 1);
        c.flags = VFFT_FLAG_ESTIMATE | VFFT_FLAG_PATIENT;
        REFUSED("estimate and patient", "two ways of planning");
#undef REFUSED
    }

    /* A split into 193 x 65536 points: an L2 cache below 8 MB does not hold a strip of its second pass, which then
     * needs another form on several threads (est_f32_put_columns in il/estimate/c2c_estimate_f32.h). */
    {
        vfft_config_t c = cfg_of(W, 193 * 65536, 0, 1, 4);
        const long scopes = vfft_measure_scopes();
        vfftf_plan p;
        int ok;
        c.flags = VFFT_FLAG_ESTIMATE;
        p = vfftf_create(&c);
        ok = p && vfft_measure_scopes() == scopes;
        printf("created only:\n  %s  estimate, 193 x 65536 points, 4 threads: %.200s\n", ok ? "ok" : "*** FAIL ***",
               ok ? route_of(p) : p ? "measured" : vfft_error());
        fails += !ok;
        cells++;
        if (p) vfftf_destroy(p);
    }

    /* ── the served scope ── */
    tw_init(nt);
    printf("served:\n %-8s %-2s %-2s | %-14s %-14s | %-9s %-9s | %-9s %-9s | %-9s %-9s | %-7s | %s\n",
           "N", "K", "T", "route oop", "route ip", "fwd err", "bwd err", "ip fwd", "ip bwd", "1buf fwd", "1buf bwd",
           "ip 2buf", "ip vs oop");
    int at = 0;
    for (int N = 2; N; N = N < nmax && !at ? 2 * N : at < (int)(sizeof ODD / sizeof ODD[0]) ? ODD[at++] : 0)
    {
        if (!runs_at(N, nmax)) continue;
        const int lm = N <= KL_MAX;   /* 1: this length has its lane-major batch */
        const size_t tot = 2 * (size_t)N * (lm ? KL : KB);   /* floats of the largest batch */
        float *x = (float *)xalloc(tot * sizeof(float));
        float *yf = (float *)xalloc(tot * sizeof(float)), *yb = (float *)xalloc(tot * sizeof(float));
        float *z = (float *)xalloc(tot * sizeof(float));
        double *rfc = (double *)malloc(tot * sizeof(double)), *rbc = (double *)malloc(tot * sizeof(double));
        double *rfl = (double *)malloc(tot * sizeof(double)), *rbl = (double *)malloc(tot * sizeof(double));
        if (!rfc || !rbc || !rfl || !rbl) { printf("out of memory (the reference at N = %d)\n", N); return 2; }
        for (size_t j = 0; j < tot; j++) x[j] = rnd();
        /* the references of the three transforms (K = 1 is transform 0) */
        for (size_t j = 0; j < 2 * (size_t)N * KB && j < tot; j++) rfc[j] = rbc[j] = (double)x[j];
        for (int t = 0; t < KB; t++)
        {
            ref_fft(rfc + 2 * (size_t)N * t, N, 0);
            ref_fft(rbc + 2 * (size_t)N * t, N, 1);
        }
        /* the references of the lanes: each is gathered, transformed and spread again */
        for (int bwd = 0; lm && bwd < 2; bwd++)
        {
            double *one = (double *)malloc(2 * (size_t)N * sizeof(double)), *to = bwd ? rbl : rfl;
            if (!one) { printf("out of memory (a lane at N = %d)\n", N); return 2; }
            for (int t = 0; t < KL; t++)
            {
                for (size_t i = 0; i < (size_t)N; i++)
                {
                    one[2 * i] = (double)x[2 * (i * KL + t)];
                    one[2 * i + 1] = (double)x[2 * (i * KL + t) + 1];
                }
                ref_fft(one, N, bwd);
                for (size_t i = 0; i < (size_t)N; i++)
                {
                    to[2 * (i * KL + t)] = one[2 * i];
                    to[2 * (i * KL + t) + 1] = one[2 * i + 1];
                }
            }
            free(one);
        }
        for (int ti = 0; ti < 2; ti++)
            for (int ki = 0; ki < (lm ? 3 : 2); ki++)
            {
                const int T = ti ? 4 : 1, K = ki == 2 ? KL : ki ? KB : 1;
                const double *rf = ki == 2 ? rfl : rfc, *rb = ki == 2 ? rbl : rbc;
                const size_t n = 2 * (size_t)N * K;      /* floats of this cell's data */
                vfft_config_t co = cfg_of(W, N, 0, K, T), ci = cfg_of(W, N, 1, K, T);
                const double ee = K == 1 ? estimated(co, x, z, rf, rb, n) : 0; /* 7 */
                vfftf_plan po = vfftf_create(&co);
                char why_o[160] = "";
                vfftf_plan pi;
                if (!po) snprintf(why_o, sizeof why_o, "%s", vfft_error());
                pi = vfftf_create(&ci);
                cells++;
                if (!po || !pi)
                {
                    printf(" %-8d %-2d %-2d | *** FAIL *** refused, a served cell\n", N, K, T);
                    if (!po) printf("        oop: %s\n", why_o);
                    if (!pi) printf("        ip:  %s\n", vfft_error());
                    fails++;
                    if (po) vfftf_destroy(po);
                    if (pi) vfftf_destroy(pi);
                    continue;
                }
                memset(yf, 0xff, n * sizeof(float));   /* NaN: an unwritten element fails */
                vfftf_execute(po, VFFT_FORWARD, x, yf);
                memset(yb, 0xff, n * sizeof(float));
                vfftf_execute(po, VFFT_BACKWARD, x, yb);
                const double ef = relerr(yf, rf, n), eb = relerr(yb, rb, n);
                memcpy(z, x, n * sizeof(float));
                vfftf_execute(pi, VFFT_FORWARD, z, z);
                const double eif = relerr(z, rf, n);
                const int bit_f = memcmp(z, yf, n * sizeof(float)) == 0;
                memcpy(z, x, n * sizeof(float));
                vfftf_execute(pi, VFFT_BACKWARD, z, z);
                const double eib = relerr(z, rb, n);
                const int bit_b = memcmp(z, yb, n * sizeof(float)) == 0;
                /* 4: the out-of-place plan on one buffer */
                memcpy(z, x, n * sizeof(float));
                vfftf_execute(po, VFFT_FORWARD, z, z);
                const double eaf = relerr(z, rf, n);
                memcpy(z, x, n * sizeof(float));
                vfftf_execute(po, VFFT_BACKWARD, z, z);
                const double eab = relerr(z, rb, n);
                /* 5: the in-place plan with two buffers (this cell's only refusal: both creates left
                 * vfft_error() empty); yf holds the forward result of law 2 until here */
                int refused2 = 1;
                {
                    const char *why;
                    memset(yf, 0xff, n * sizeof(float));
                    vfftf_execute(pi, VFFT_FORWARD, x, yf);
                    why = vfft_error();
                    if (!why || !strstr(why, "IN-PLACE")) refused2 = 0;
                    for (size_t j = 0; j < n * sizeof(float); j++)
                        if (((const unsigned char *)yf)[j] != 0xff) { refused2 = 0; break; }
                }
                const int stored = K > 1 || (again(&co, po, x, yf, z, n) && again(&ci, pi, x, yf, z, n)); /* 6 */
                const int ok = ef < LIMIT && eb < LIMIT && eif < LIMIT && eib < LIMIT && eaf < LIMIT && eab < LIMIT &&
                               ee < LIMIT && refused2 && stored;
                char est[40] = "";
                if (K == 1) snprintf(est, sizeof est, "   estimate %.2e", ee);
                if (maxe == maxe && !(ee <= maxe)) maxe = ee;
                if (maxf == maxf && !(ef <= maxf)) { maxf = ef; maxf_n = N; }   /* a NaN is the largest, and stays */
                if (maxb == maxb && !(eb <= maxb)) { maxb = eb; maxb_n = N; }
                if (maxf == maxf && !(eif <= maxf)) { maxf = eif; maxf_n = N; }
                if (maxb == maxb && !(eib <= maxb)) { maxb = eib; maxb_n = N; }
                if (maxf == maxf && !(eaf <= maxf)) { maxf = eaf; maxf_n = N; }
                if (maxb == maxb && !(eab <= maxb)) { maxb = eab; maxb_n = N; }
                printf(" %-8d %-2d %-2d | %-14s %-14s | %.2e  %.2e | %.2e  %.2e | %.2e  %.2e | %-7s | %s%s%s%s\n",
                       N, K, T, route_of(po), route_of(pi), ef, eb, eif, eib, eaf, eab, refused2 ? "refused" : "SERVED",
                       bit_f && bit_b ? "bitwise" : "own plan", est,
                       stored ? "" : "   the plan from the stored row is another one",
                       ok ? "" : "   *** FAIL ***");
                if (!ok) fails++;
                vfftf_destroy(po);
                vfftf_destroy(pi);
            }
        vfft_free(x); vfft_free(yf); vfft_free(yb); vfft_free(z);
        free(rfc); free(rbc); free(rfl); free(rbl);
    }
    printf("rank 2 to 7:\n %-22s %-2s %-2s\n", "shape", "K", "T");
    for (size_t s = 0; s < sizeof SHAPES / sizeof SHAPES[0]; s++)
        fails += shape_cells(W, SHAPES[s], &cells, &maxnd);
    printf("largest error at rank 2 to 7: %.2e; limit %.0e\n", maxnd, LIMIT);
    free(g_twr); free(g_twi);
    printf("largest error: forward %.2e (N = %d), backward %.2e (N = %d), of the estimate's plans %.2e; "
           "limit %.0e\n", maxf, maxf_n, maxb, maxb_n, maxe, LIMIT);
    if (fails)
        printf("=== *** FAIL *** (%d failed of %d served cells and %d refusals) ===\n", fails, cells, refusals);
    else
        printf("=== ALL PASS === (%d served cells, %d refusals)\n", cells, refusals);
    return fails ? 1 : 0;
}
#endif /* VFFT_HAS_FLOAT */
