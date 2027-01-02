/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/*!
 * @file il_prime_f32.h
 * @brief The prime engine of the float library: one 1D complex transform of a length with a prime factor
 *        above 19, by a convolution or as a split into two passes.
 *
 * The first two methods are those of the double library, and il/rank1/il_prime.h derives them:
 * @verbatim
 *   Rader       a convolution of N - 1 points, for a prime N: where N - 1 has no prime factor above 47, and
 *               where N is too long for Bluestein's method (vfft_policy_f32_rader)
 *   Bluestein   a convolution of M points, for any N up to 8388608: M is even and at least 2N - 1
 *   the split   for an N that is no prime, unless N has a chain and no prime factor above 107
 *               (vfft_policy_f32_split): two passes, one for its largest prime factor and one for the rest, with
 *               a convolution only where one of them needs it (il/rank1/il_prime_split_f32.h)
 * @endverbatim
 * A convolution is two transforms of M points with a multiplication of two spectra between them, and a pass
 * over the data before and after. Three things differ from the double library.
 *
 * The inner transforms are one plan of the library itself, for one transform of M points out of place. It is
 * the plan that a caller gets for M, from the same row of the store. Its engines run a transform inside a
 * convolution as they run it alone, so there is one candidate for each M, and the planner chooses the method
 * and M (_prime_f32_create).
 *
 * One set of tables serves both directions. The backward transform is the forward one with every sign turned:
 * the two inner transforms change places, and the data are multiplied by the conjugate of each table.
 *
 * Rader's method reads x[0] and writes X[0] beside the passes. Element 0 of the first inner transform is the
 * sum of what goes into it, so X[0] is that element plus x[0]. And what is added to element 0 before the
 * second inner transform reaches every element after it, so x[0] is added once.
 *
 * The tables come from a transform in long double and are rounded once (common/math/dft_ld.h).
 *
 * On several threads the inner plan is one for that many threads, and it decides whether it uses them. Where
 * it does, the passes around it are cut into as many parts. Every element goes through the same operations
 * wherever a pass is cut, so the threads change no bit of the result.
 *
 * vfft_ilprime_plan_t is the type of the engine in both libraries; in this one it only points here.
 */
#ifndef VFFT_IL_PRIME_F32_H
#define VFFT_IL_PRIME_F32_H
#ifdef VFFT_FLOAT
#include "common/math/dft_ld.h"
#include "common/math/numtheory.h"
#include "common/support/race.h"
#include "il_prime.h"

static int _k1_exec_never_forks(const struct vfft_plan_s *h); //!< defined in il/il_execute.h

//! The methods; vfft_ilprime_name has their names.
enum { VFFT_PRIME_F32_BLUESTEIN = 0, VFFT_PRIME_F32_RADER = 1, VFFT_PRIME_F32_SPLIT = 2 };
//! A plan of the engine.
typedef struct vfft_prime_f32_s
{
    int N, M;                   //!< the transform and its convolution; the side N1 of a split
    int method;                 //!< a VFFT_PRIME_F32_ value
    struct vfft_split_f32_s *split; //!< the split, which then has the whole plan; else NULL
    int T;                      //!< the threads of the inner plan, and the parts of each pass; of a split, its threads
    struct vfft_plan_s *inner;  //!< one transform of M points, out of place, in natural order
    vfft_real *kernel;          //!< the spectrum of the kernel of the forward transform, divided by M
    vfft_real *chirp;           //!< Bluestein: e^(-i pi n^2 / N) for n below N
    int *power;                 //!< Rader: g^q modulo N for q from 0 to M, a generator g; both ends are 1
    vfft_real *za, *zb;         //!< the two work planes, M values each
    void *planes;               //!< the allocation that holds them
} vfft_prime_f32_t;

//! Defined in il/rank1/il_prime_split_f32.h.
static void _split_f32_destroy(struct vfft_split_f32_s *s);
static void _split_f32_execute(const struct vfft_split_f32_s *s, int bwd, const vfft_real *zin, vfft_real *zout);
static struct vfft_split_f32_s *_split_f32_build(int N, int N1, int T, struct vfft_wisdom_s *W, const vfft_cfg_t *cfg);

static void vfft_prime_f32_destroy(vfft_prime_f32_t *p)
{
    if (!p) return;
    _split_f32_destroy(p->split);
    vfft_destroy(p->inner);
    vfft_aligned_free(p->kernel);
    vfft_aligned_free(p->chirp);
    free(p->power);
    vfft_apart_free(p->planes);
    free(p);
}

/*!
 * @name The passes
 * Each over the elements from lo to hi.
 * @{
 */

/*! d[i] = a[i] k[i], or a[i] conj(k[i]) where conj is set; d may be a. The single values at the end go through
 *  the operations of a vector: how a pass is cut changes no bit. */
static inline __attribute__((always_inline)) void _prime_f32_multiply(vfft_real *d, const vfft_real *a,
                                                                      const vfft_real *k, int conj, size_t lo, size_t hi)
{
    size_t i = lo;
#if defined(__AVX512F__)
    for (; i + 8 <= hi; i += 8)
    {
        const __m512 x = _mm512_loadu_ps(a + 2 * i), w = _mm512_loadu_ps(k + 2 * i);
        const __m512 t = _mm512_mul_ps(_mm512_permute_ps(x, 0xB1), _mm512_movehdup_ps(w)), c = _mm512_moveldup_ps(w);
        _mm512_storeu_ps(d + 2 * i, conj ? _mm512_fmsubadd_ps(x, c, t) : _mm512_fmaddsub_ps(x, c, t));
    }
#endif
    for (; i + 4 <= hi; i += 4)
    {
        const __m256 x = _mm256_loadu_ps(a + 2 * i), c = _mm256_moveldup_ps(_mm256_loadu_ps(k + 2 * i));
        const __m256 t = _mm256_mul_ps(_mm256_permute_ps(x, 0xB1), _mm256_movehdup_ps(_mm256_loadu_ps(k + 2 * i)));
        _mm256_storeu_ps(d + 2 * i, conj ? _mm256_fmsubadd_ps(x, c, t) : _mm256_fmaddsub_ps(x, c, t));
    }
    for (; i < hi; i++)
    {
        const __m128 x = _mm_loadl_pi(_mm_setzero_ps(), (const __m64 *)(a + 2 * i));
        const __m128 w = _mm_loadl_pi(_mm_setzero_ps(), (const __m64 *)(k + 2 * i));
        const __m128 t = _mm_mul_ps(_mm_permute_ps(x, 0xB1), _mm_movehdup_ps(w)), c = _mm_moveldup_ps(w);
        _mm_storel_pi((__m64 *)(d + 2 * i), conj ? _mm_fmsubadd_ps(x, c, t) : _mm_fmaddsub_ps(x, c, t));
    }
}

//! Copies one complex value.
static inline void _prime_f32_value(vfft_real *d, const vfft_real *s)
{
    _mm_storel_epi64((__m128i *)d, _mm_loadl_epi64((const __m128i *)s));
}

//! From the input to the first plane, M elements. Bluestein: x[n] c[n], and 0 from N on. Rader: x[g^q].
static inline void _prime_f32_in(const vfft_prime_f32_t *p, int bwd, const vfft_real *zin, size_t lo, size_t hi)
{
    if (p->method == VFFT_PRIME_F32_RADER)
        for (; lo < hi; lo++) _prime_f32_value(p->za + 2 * lo, zin + 2 * (size_t)p->power[lo]);
    else
    {
        const size_t N = (size_t)p->N, end = hi < N ? hi : N, zero = lo > N ? lo : N;
        if (lo < end)
        {
            if (bwd) _prime_f32_multiply(p->za, zin, p->chirp, 1, lo, end);
            else     _prime_f32_multiply(p->za, zin, p->chirp, 0, lo, end);
        }
        if (zero < hi) memset(p->za + 2 * zero, 0, 2 * (hi - zero) * sizeof(vfft_real));
    }
}
//! The two spectra, M elements.
static inline void _prime_f32_kernel(const vfft_prime_f32_t *p, int bwd, size_t lo, size_t hi)
{
    if (bwd) _prime_f32_multiply(p->zb, p->zb, p->kernel, 1, lo, hi);
    else     _prime_f32_multiply(p->zb, p->zb, p->kernel, 0, lo, hi);
}
//! From the first plane to the output. Bluestein, N elements: X[k] = z[k] c[k]. Rader, M elements: X[g^-q] = z[q].
static inline void _prime_f32_out(const vfft_prime_f32_t *p, int bwd, vfft_real *zout, size_t lo, size_t hi)
{
    if (p->method == VFFT_PRIME_F32_RADER)
    {
        const int *power = p->power + p->M;
        for (; lo < hi; lo++) _prime_f32_value(zout + 2 * (size_t)power[-(ptrdiff_t)lo], p->za + 2 * lo);
    }
    else if (bwd) _prime_f32_multiply(zout, p->za, p->chirp, 1, lo, hi);
    else          _prime_f32_multiply(zout, p->za, p->chirp, 0, lo, hi);
}

//! One part of a pass, for a thread.
typedef struct
{
    const vfft_prime_f32_t *p;
    int pass, bwd; //!< the pass: 0 in, 1 the spectra, 2 out
    const vfft_real *zin;
    vfft_real *zout;
    size_t lo, hi;
} _prime_f32_part_t;
static void _prime_f32_part(void *v)
{
    const _prime_f32_part_t *a = (const _prime_f32_part_t *)v;
    if (a->pass == 0) _prime_f32_in(a->p, a->bwd, a->zin, a->lo, a->hi);
    else if (a->pass == 1) _prime_f32_kernel(a->p, a->bwd, a->lo, a->hi);
    else _prime_f32_out(a->p, a->bwd, a->zout, a->lo, a->hi);
}
//! Runs one pass over n elements, on the threads of the plan where it has several.
static inline void _prime_f32_pass(const vfft_prime_f32_t *p, int T, int pass, int bwd, const vfft_real *zin,
                                   vfft_real *zout, size_t n)
{
    _prime_f32_part_t a[THREAD_POOL_MAX_DISPATCH];
    int w;
    if (T <= 1)
    {
        const _prime_f32_part_t all = { p, pass, bwd, zin, zout, 0, n };
        _prime_f32_part((void *)&all);
        return;
    }
    for (w = 0; w < T; w++)
    {
        //! Whole cache lines for each part, so that two threads never write one line of a work plane.
        const _prime_f32_part_t part = { p, pass, bwd, zin, zout, n * (size_t)w / (size_t)T & ~(size_t)7,
                                         w == T - 1 ? n : n * (size_t)(w + 1) / (size_t)T & ~(size_t)7 };
        a[w] = part;
    }
    thread_pool_run(T, _prime_f32_part, a, sizeof a[0]);
}
//! @}

/*!
 * @brief Runs the transform. The two buffers may be one: the input is read before the output is written.
 *
 * @param p     the plan
 * @param bwd   0 forward, 1 backward; not normalized
 * @param zin   the input
 * @param zout  the output
 */
static void vfft_prime_f32_execute(const vfft_prime_f32_t *p, int bwd, const vfft_real *zin, vfft_real *zout)
{
    struct vfft_plan_s *h = p->inner;
    const int rader = p->method == VFFT_PRIME_F32_RADER;
    const vfft_real xr = zin[0], xi = zin[1];
    vfft_real sr, si;
    int T = 1;
    if (p->split)
    {
        _split_f32_execute(p->split, bwd, zin, zout);
        return;
    }
    if (p->T > 1)
    {
        _vfft_pool_arm(p->T);
        T = thread_pool_workers_for(p->T);
    }
    _prime_f32_pass(p, T, 0, bwd, zin, zout, (size_t)p->M);
    (void)h->k1_exec(h, bwd ? VFFT_BACKWARD : VFFT_FORWARD, p->za, p->zb);
    sr = xr + p->zb[0];
    si = xi + p->zb[1];
    _prime_f32_pass(p, T, 1, bwd, zin, zout, (size_t)p->M);
    if (rader)
    {
        p->zb[0] += xr;
        p->zb[1] += xi;
    }
    (void)h->k1_exec(h, bwd ? VFFT_FORWARD : VFFT_BACKWARD, p->zb, p->za);
    _prime_f32_pass(p, T, 2, bwd, zin, zout, (size_t)(rader ? p->M : p->N));
    if (rader)
    {
        zout[0] = sr;
        zout[1] = si;
    }
}

/*!
 * @name The create
 * @{
 */

/*! The spectrum of the kernel for the forward transform, divided by M: of e^(+i pi n^2 / N), which is even in n
 *  and stands at both ends of the M points (Bluestein), or of e^(-2 pi i g^-m / N) (Rader). Computed in long
 *  double. Returns 0 when memory runs out. */
static int _prime_f32_fill_kernel(vfft_prime_f32_t *p)
{
    const int N = p->N, M = p->M;
    vfft_cld_t *x = (vfft_cld_t *)vfft_plain_calloc(2 * (size_t)M, sizeof(vfft_cld_t)), *X = x ? x + M : NULL;
    int n, ok;
    if (!x) return 0;
    if (p->method == VFFT_PRIME_F32_RADER)
        for (n = 0; n < M; n++)
        {
            vfft_cs2pi_ld(p->power[M - n], N, &x[n].re, &x[n].im);
            x[n].im = -x[n].im;
        }
    else
        for (n = 0; n < N; n++)
        {
            vfft_cs2pi_ld((long long)n * n % (2LL * N), 2LL * N, &x[n].re, &x[n].im);
            if (n) x[M - n] = x[n];
        }
    ok = vfft_dft_ld(M, x, X, -1);
    if (!ok) vfft_replay_oom((size_t)M * sizeof *x, __FILE__, __LINE__); //! it does not note its own failures
    for (n = 0; ok && n < M; n++)
    {
        p->kernel[2 * n] = (vfft_real)(X[n].re / M);
        p->kernel[2 * n + 1] = (vfft_real)(X[n].im / M);
    }
    free(x);
    return ok;
}

/*!
 * @brief Builds the plan of one method and one length of the convolution.
 *
 * @param N       the length
 * @param method  VFFT_PRIME_F32_RADER, for a prime N and M = N - 1; VFFT_PRIME_F32_BLUESTEIN; or VFFT_PRIME_F32_SPLIT
 * @param M       the length of the convolution; the side N1 of a split
 * @param T       the threads of the plan
 * @param W       the store: the inner plan reads its row there, or is measured and recorded
 * @param cfg     the request
 * @return the plan, or NULL
 */
static vfft_prime_f32_t *_prime_f32_build(int N, int method, int M, int T, struct vfft_wisdom_s *W, const vfft_cfg_t *cfg)
{
    const size_t bytes = (size_t)M * sizeof(vfft_real[2]), apart = ((bytes + 4095) & ~(size_t)4095) + 2048;
    const int rader = method == VFFT_PRIME_F32_RADER;
    vfft_prime_f32_t *p;
    vfft_cfg_t c;
    int n;
    //! Only a prime N has the generator that Rader's method is built on.
    if (rader && (M != N - 1 || !vfft_is_prime(N))) return NULL;
    if (method == VFFT_PRIME_F32_BLUESTEIN && (M < 2LL * N - 1 || !vfft_policy_prime_inner(M))) return NULL;
    p = (vfft_prime_f32_t *)vfft_plain_calloc(1, sizeof *p);
    if (!p) return NULL;
    p->N = N;
    p->M = M;
    p->method = method;
    if (method == VFFT_PRIME_F32_SPLIT)
    {
        p->T = T;
        p->split = _split_f32_build(N, M, T, W, cfg);
        if (p->split) return p;
        vfft_prime_f32_destroy(p);
        return NULL;
    }
    memset(&c, 0, sizeof c);
    c.transform = VFFT_C2C; c.placement = VFFT_OUTOFPLACE; c.rigor = VFFT_PATIENT;
    c.dims = 1; c.n[0] = M; c.howmany = 1; c.order = VFI_ORDER_NATURAL; c.layout = VFI_LAYOUT_IL;
    c.nthreads = T;
    c.wisdom = (vfft_wisdom *)W; c.wisdom_write = cfg->wisdom_write;
    p->inner = _vfft_create_cfg(&c);
    p->kernel = (vfft_real *)vfft_aligned_alloc(bytes);
    //! The planes half a page apart, modulo a page: else the loads from one wait for the stores to the other.
    p->planes = vfft_apart_alloc(apart + bytes);
    p->za = (vfft_real *)p->planes;
    p->zb = (vfft_real *)((char *)p->planes + apart);
    if (rader) p->power = (int *)vfft_plain_malloc(((size_t)M + 1) * sizeof(int));
    else       p->chirp = (vfft_real *)vfft_aligned_alloc((size_t)N * sizeof(vfft_real[2]));
    if (!p->inner || !p->inner->k1_exec || !p->kernel || !p->planes || (rader ? !p->power : !p->chirp))
    {
        vfft_prime_f32_destroy(p);
        return NULL;
    }
    p->T = _k1_exec_never_forks(p->inner) ? 1 : T;
    if (rader)
    {
        const int g = vfft_primitive_root(N);
        long long power = 1;
        for (n = 0; n <= M; n++, power = power * g % N) p->power[n] = (int)power;
    }
    else
        for (n = 0; n < N; n++)
        {
            long double re, im;
            vfft_cs2pi_ld((long long)n * n % (2LL * N), 2LL * N, &re, &im);
            p->chirp[2 * n] = (vfft_real)re;
            p->chirp[2 * n + 1] = (vfft_real)-im;
        }
    if (!_prime_f32_fill_kernel(p))
    {
        vfft_prime_f32_destroy(p);
        return NULL;
    }
    return p;
}

/*! The key of the row that holds the method and M for a length and a thread count:
 *  eng=bluestein|rader|split in=1d in_sh=M. The row of a split on several threads also has mt=1, or mt=0 where the
 *  split on one thread was faster. The estimate writes mt for every method (il/estimate/c2c_estimate_f32.h). */
static void _prime_f32_key(int N, int T, vw2_key_t *k)
{
    vw2__prime_method_key(N, k);
    if (T > 1) k->nthreads = (uint8_t)T;
}
//! Reads that row: the method, and the threads to build it for. Returns M, or 0 when there is none that says it.
static int _prime_f32_row(const struct vfft_wisdom_s *W, int N, int T, int *method, int *threads)
{
    vw2_key_t k;
    const vw2_rec_t *r;
    const char *eng, *in, *m, *mt;
    _prime_f32_key(N, T, &k);
    r = vw2_lookup(&W->vw2, &k);
    if (!r) return 0;
    eng = vw2_rec_get(r, "eng");
    in = vw2_rec_get(r, "in");
    m = vw2_rec_get(r, "in_sh");
    mt = vw2_rec_get(r, "mt");
    if (!eng || !in || !m || strcmp(in, "1d")) return 0;
    *threads = mt && !strcmp(mt, "0") ? 1 : T;
    for (*method = VFFT_PRIME_F32_SPLIT; *method >= 0; --*method)
        if (!strcmp(eng, vfft_ilprime_name[*method])) return atoi(m);
    return 0;
}
/*! Writes it, with mt where that is not negative. The inner plan has a row of its own, that of a transform of M
 *  points; so have the plans of the two passes of a split. Returns 0 where the store does not take it. */
static int _prime_f32_put(vw2_store_t *st, int N, int T, int method, int M, int mt)
{
    vw2_rec_t r;
    char m[16];
    memset(&r, 0, sizeof r);
    _prime_f32_key(N, T, &r.key);
    snprintf(m, sizeof m, "%d", M);
    if (vw2_rec_set(&r, 1, "eng", vfft_ilprime_name[method]) == VW2_OK && vw2_rec_set(&r, 1, "in", "1d") == VW2_OK &&
        vw2_rec_set(&r, 1, "in_sh", m) == VW2_OK &&
        (mt < 0 || vw2_rec_set(&r, 1, "mt", mt ? "1" : "0") == VW2_OK) &&
        vw2_rec_set(&r, 2, "ran", "1") == VW2_OK &&
        vw2_rec_set(&r, 2, "src", "race") == VW2_OK)
    {
        vw2__oop_stamp_date(&r);
        if (vw2_bank(st, &r) == VW2_OK) return 1;
    }
    vw2_rec_free(&r);
    return 0;
}
//! Writes the row of a plan, and saves the store.
static void _prime_f32_record(struct vfft_wisdom_s *W, const vfft_cfg_t *cfg, const vfft_prime_f32_t *p, int T)
{
    if (_prime_f32_put(&W->vw2, p->N, T, p->method, p->M, p->split && T > 1 ? p->T > 1 : -1)) _vw2_persist(W, cfg);
}

/*! One candidate of the race. With turn set, a run reads what the run before it wrote. The workers then fetch their
 *  input from other cores, as they do after a program has written it, and that decides whether a short transform
 *  gains from threads. An input that nobody rewrites stays in the cache of every worker. */
typedef struct { const vfft_prime_f32_t *p; vfft_real *zi, *zo; int turn; } _prime_f32_arm_t;
static void _prime_f32_arm(void *v)
{
    _prime_f32_arm_t *a = (_prime_f32_arm_t *)v;
    vfft_real *in = a->zi;
    vfft_prime_f32_execute(a->p, 0, in, a->zo);
    if (!a->turn) return;
    a->zi = a->zo;
    a->zo = in;
}

/*!
 * @brief Chooses the method and the length of the convolution, by measuring the whole transform.
 *
 * The candidates are Rader's method, where vfft_policy_f32_rader allows it, the split of vfft_policy_f32_split,
 * and Bluestein's method with each length of vfft_policy_f32_blue_m, unless vfft_policy_f32_split_alone rules it out.
 * A convolution leaves it to its inner plan whether to use the threads. Pass 1 of a split always uses them, so on
 * several threads the split on one is a candidate too.
 *
 * @return the plan of the fastest, or NULL when none can be built
 */
static vfft_prime_f32_t *_prime_f32_race(struct vfft_wisdom_s *W, const vfft_cfg_t *cfg, int N, int T)
{
    enum { MOST = 3 + VFFT_POLICY_F32_BLUE_M };
    vfft_prime_f32_t *plan[MOST], *best;
    _prime_f32_arm_t arm[MOST];
    vfft_race_arm_t arms[MOST];
    double ns[MOST], once;
    const int side = vfft_policy_f32_split(N);
    int M[VFFT_POLICY_F32_BLUE_M], count = vfft_policy_f32_split_alone(N, T) ? 0 : vfft_policy_f32_blue_m(N, M), n = 0, i, w = 0;
    vfft_real *zi, *zo;
    if (vfft_policy_f32_rader(N) && (plan[n] = _prime_f32_build(N, VFFT_PRIME_F32_RADER, N - 1, T, W, cfg)) != NULL) n++;
    if (side && (plan[n] = _prime_f32_build(N, VFFT_PRIME_F32_SPLIT, side, T, W, cfg)) != NULL) n++;
    if (side && T > 1 && (plan[n] = _prime_f32_build(N, VFFT_PRIME_F32_SPLIT, side, 1, W, cfg)) != NULL) n++;
    for (i = 0; i < count; i++)
        if ((plan[n] = _prime_f32_build(N, VFFT_PRIME_F32_BLUESTEIN, M[i], T, W, cfg)) != NULL) n++;
    if (n == 0) return NULL;
    zi = (vfft_real *)vfft_aligned_alloc((size_t)N * sizeof(vfft_real[2]));
    zo = (vfft_real *)vfft_aligned_alloc((size_t)N * sizeof(vfft_real[2]));
    if (n > 1 && zi && zo)
    {
        //! Threads wait for each other in every run, so there the middle sample stands for a candidate, not the least.
        vfft_race_proto_t proto = { 7, 1, T > 1 ? VFFT_RACE_MEDIAN : VFFT_RACE_MIN, 1, 1, NULL, NULL, T <= 1, 1 };
        for (i = 0; i < 2 * N; i++) zi[i] = 1.0f + 1e-3f * (float)(i & 255);
        if (T > 1) _vfft_pool_arm(T);
        for (i = 0; i < n; i++)
        {
            const _prime_f32_arm_t a = { plan[i], zi, zo, T > 1 };
            arm[i] = a;
            arms[i].name = vfft_ilprime_name[plan[i]->method];
            arms[i].run = _prime_f32_arm;
            arms[i].ctx = &arm[i];
        }
        //! A sample lasts about 0.3 ms: the clock of Windows counts 100 ns.
        _prime_f32_arm(&arm[0]);
        once = vfft_now_ns();
        _prime_f32_arm(&arm[0]);
        once = vfft_now_ns() - once;
        proto.reps = once > 3.0e5 ? 1 : once < 60.0 ? 5000 : (int)(3.0e5 / once);
        vfft_race_run(&proto, arms, n, ns);
        for (i = 1; i < n; i++)
            if (ns[i] < ns[w]) w = i;
        if (getenv("VFFT_ILPR_LOG"))
        {
            fprintf(stderr, "[ilprime] N=%d T=%d:", N, T);
            for (i = 0; i < n; i++) fprintf(stderr, " %s M=%d T=%d %.0f ns%s", arms[i].name, plan[i]->M, plan[i]->T, ns[i], i == w ? " *" : "");
            fprintf(stderr, "\n");
        }
    }
    vfft_aligned_free(zi);
    vfft_aligned_free(zo);
    best = plan[w];
    for (i = 0; i < n; i++)
        if (i != w) vfft_prime_f32_destroy(plan[i]);
    return best;
}

/*!
 * @brief Creates the engine for a length: replayed from its row, or measured and recorded.
 *
 * @param W    the store; NULL, or one that is switched off: it is measured, and nothing is recorded
 * @param cfg  the request
 * @param N    the length
 * @param T    the thread count of the plan
 * @return the plan in the type that the library holds, or NULL
 */
static vfft_ilprime_plan_t *_prime_f32_create(struct vfft_wisdom_s *W, const vfft_cfg_t *cfg, int N, int T)
{
    const int store = W && !W->vw2_off_oop;
    vfft_ilprime_plan_t *h;
    vfft_prime_f32_t *p = NULL;
    int method = 0, M = 0, threads = 1;
    if (T < 1) T = 1;
    if (store && !cfg->recalibrate && (M = _prime_f32_row(W, N, T, &method, &threads)) != 0)
        p = _prime_f32_build(N, method, M, threads, W, cfg);
    if (!p)
    {
        if (vfft_replay_refuse("the prime engine at N = %d (T = %d): no row of its method builds (_prime_f32_create)", N, T))
            return NULL;
        p = _prime_f32_race(W, cfg, N, T);
        if (p && store && !vfft_alloc_failed()) _prime_f32_record(W, cfg, p, T);
    }
    h = p ? (vfft_ilprime_plan_t *)vfft_plain_calloc(1, sizeof *h) : NULL;
    if (!h)
    {
        vfft_prime_f32_destroy(p);
        return NULL;
    }
    h->N = N;
    h->M = p->M;
    h->method = p->method;
    h->mt = p->T > 1;
    h->mt_t = h->mt ? T : 0;
    h->own = p;
    return h;
}
//! @}

#include "il_prime_split_f32.h"

#endif // VFFT_FLOAT
#endif // VFFT_IL_PRIME_F32_H
