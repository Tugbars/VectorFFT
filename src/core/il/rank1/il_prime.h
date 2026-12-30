/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/*!
 * @file il_prime.h
 * @brief The prime engine: the 1D interleaved complex transform of a prime length, by a
 *        convolution.
 *
 * Why a convolution. A prime length has no factors, so no chain of stages serves it. Both
 * methods here turn the transform into a cyclic convolution of another length, one that has
 * factors, and compute it with two transforms of that length (the inner plan) and one
 * multiply of the two spectra, element by element.
 * @verbatim
 *   Rader       the convolution has length N - 1. For a prime N only.
 *   Bluestein   the convolution has any even length M >= 2N - 1: the next power of two, or
 *               one of the smallest lengths with small factors. For any N.
 * @endverbatim
 * Which method, and which inner plan, is measured at create and recorded
 * (_ilprime_create_banked in il/rank1/k1_commit.h). The lengths that the engine serves are
 * those for which an inner plan builds.
 *
 * The data is interleaved from end to end: the inner plans are interleaved plans, and the
 * multiplies by the chirp and by the kernel are complex multiplies on interleaved data. Both
 * directions use the same inner plan, with conjugated tables.
 *
 * The math, with * for the convolution.
 * @verbatim
 *   Bluestein   W^(nk) = c[n] c[k] b[k - n], with c[n] = e^(-i pi n^2 / N) and
 *               b[j] = conj(c[j]). So X[k] = c[k] (x c * b)[k].
 *               The kernel is FFT_M(b) / M, with b wrapped around M. The factor 1 / M
 *               belongs to the backward inner transform, which is not normalized.
 *               The angle of the chirp is taken from n^2 mod 2N, reduced in integers, so
 *               that a large n loses no accuracy.
 *   Rader       with a generator g of the numbers 1 to N - 1 modulo N:
 *               X[0] is the sum of x[n], and X[g^(-q)] = x[0] + (a * b)[q], a[p] = x[g^p].
 *               The kernel is FFT_(N-1)(e^(-2 pi i g^(-m) / N)) / (N - 1).
 *               Backward: the gather by g^(-p), the kernel with the sign +1 on g^m, the
 *               scatter by g^p.
 * @endverbatim
 * The backward transform is the same sequence with the conjugated tables. It is not
 * normalized: forward and then backward gives N times the input.
 *
 * The products here are written for double vectors alone. The float library runs the same two
 * methods, and a third that splits the length, in il/rank1/il_prime_f32.h. The plan of this file
 * then only points to that one.
 */
#ifndef VFFT_IL_PRIME_H
#define VFFT_IL_PRIME_H
#include "common/math/numtheory.h" // vfft_is_prime, vfft_powmod, vfft_primitive_root

#include "tw_exact.h" // cos and sin of 2 pi p / n, rounded once, for the tables of a create
#include "dft_ld.h"   // the Rader kernel in extended precision
#include "il2p.h"
#include "common/support/race_timing.h" // vfft_now_ns: the monotonic clock

#if defined(__AVX2__) || defined(__AVX512F__)
#include <immintrin.h>
#endif


/* The inner plan: a pair, a three-stage chain, ZTURN-T, the four-step or the flat chain. Any
 * forward and backward that undo each other serve a convolution, whatever the order of the
 * forward's output: the kernel is transformed once at create through the same forward, so
 * the multiply of the spectra happens in that order, and the backward takes it back.
 * ZTURN-T is present only where il/rank1/ztt.h was included before this file. */
/* The four-step (il/rank1/k1_fourstep.h, which vfft.c includes after this file) is the inner
 * plan above the lengths of ZTURN-T. In scrambled order and out of place, its forward and
 * backward undo each other, which is all that a convolution needs. */
struct vfft_k1fs_s;
static void vfft_k1fs_destroy(struct vfft_k1fs_s *p);
static inline void vfft_k1fs_execute_fwd(const struct vfft_k1fs_s *p, const vfft_real *zin, vfft_real *zout);
static inline void vfft_k1fs_execute_bwd(const struct vfft_k1fs_s *p, const vfft_real *zin, vfft_real *zout);
/*!
 * @brief The inner plan of a convolution: exactly one of the pointers is set.
 * @verbatim
 *   p2     a pair
 *   p3     a three-stage chain
 *   pt     ZTURN-T, where the row of length M names it. It runs in natural order, so the
 *          multiply of the spectra is in natural order.
 *   fs     the four-step, in scrambled order and out of place: the lengths above ZTURN-T
 *   fs_t   the thread count that fs was built for (0 or 1: one thread). Built for more, its
 *          2D child runs on the threads by itself (il/rank1/il_prime_mt.h).
 *   fd     the flat chain, in natural order: a Rader convolution whose length N - 1 has a
 *          prime factor above the chain radices, which is a Rader stage of that chain
 *          (il/rank1/il_rader_stage.h)
 * @endverbatim
 */
typedef struct {
    vfft_il2p_plan_t *p2;
    vfft_il3p_plan_t *p3;
#ifdef VFFT_ZTT_H
    vfft_ztt_plan_t *pt;
#endif
    struct vfft_k1fs_s *fs;
    int fs_t;
    vfft_ilfd_plan_t *fd;
} _ilprime_inner_t;

/*! The source of the inner plan, for the length of one create. The create of a recorded plan
 *  (il/rank1/k1_commit.h) installs a function that builds the inner plan from the stored row
 *  of length M, and measures and records it where the row is missing. NULL means the rule of
 *  _ilprime_inner_make. Planning runs on one thread, as every race of a create does, so a
 *  static variable is enough. */
typedef int (*_ilprime_inner_provider_fn)(int M, _ilprime_inner_t *in, void *ctx);
static _ilprime_inner_provider_fn _ilprime_inner_provider = 0;
static void *_ilprime_inner_provider_ctx = 0;

/*! Builds the inner plan of length M. The installed source is asked first. Without one, or
 *  when it builds nothing, a rule serves the lengths up to 4096: the most balanced pair that
 *  has kernels, or else the default three-stage chain. Returns 1 when a plan was built. */
static inline int _ilprime_inner_make(int M, _ilprime_inner_t *in)
{
    in->p2 = 0; in->p3 = 0; in->fs = 0; in->fs_t = 0;
#ifdef VFFT_ZTURN_H
    in->pz = 0;
#endif
#ifdef VFFT_ZTT_H
    in->pt = 0;
#endif
    if (_ilprime_inner_provider)
    {
        _ilprime_inner_t w;
        memset(&w, 0, sizeof w);
        if (_ilprime_inner_provider(M, &w, _ilprime_inner_provider_ctx))
        {
            *in = w; //! the source set exactly one pointer
            return 1;
        }
    }
    if (M > 4096)
        return 0; //! the longest pair or three-stage chain
    /* The most balanced pair that has kernels, of any parity, first; then the three-stage
     * chain. A Rader length N - 1 that is twice an odd number (30 = 5 x 6, 28 = 7 x 4) has
     * a pair here, so those primes can take Rader's method. */
    {
        int bR1 = 0, bR2 = 0;
        for (int R2 = (M < 64 ? M : 64); R2 >= 3; R2--) {
            if (M % R2) continue;
            int R1 = M / R2;
            if (R1 < 3 || R1 > 64) continue;
            if (!vfft_il2p_leaf_fn(R2, 0) || !vfft_il2p_mid_fn(R1, 0)) continue;
            if (!bR1 || abs(R1 - R2) < abs(bR1 - bR2)) { bR1 = R1; bR2 = R2; }
        }
        if (bR1) in->p2 = vfft_il2p_create(M, bR1, bR2);
        if (in->p2) return 1;
    }
    {
        int cR2, cA, cB;
        if (vfft_il3p_default_chain(M, &cR2, &cA, &cB))
            in->p3 = vfft_il3p_create(M, cR2, cA, cB);
        return in->p3 != 0;
    }
}
//! Destroys whichever inner plan is set.
static inline void _ilprime_inner_free(_ilprime_inner_t *in)
{
    vfft_il2p_destroy(in->p2);
    vfft_il3p_destroy(in->p3);
    in->p2 = 0; in->p3 = 0;
    if (in->fs) vfft_k1fs_destroy(in->fs);
    in->fs = 0;
    in->fs_t = 0;
    if (in->fd) vfft_ilfd_destroy(in->fd);
    in->fd = 0;
#ifdef VFFT_ZTT_H
    if (in->pt) vfft_ztt_destroy(in->pt);
    in->pt = 0;
#endif
}
/*! Tells whether the inner plan runs on the threads by itself: a four-step built for more
 *  than one thread, whose 2D child uses the thread pool whatever the threaded form of this
 *  plan. Such a plan is never copied for the workers of a batch (_tc_inner_mt_safe in
 *  vfft.c): a copy that runs inside a worker would hand out work on the pool from there. */
static inline int _ilprime_inner_threads(const _ilprime_inner_t *in)
{
    return in && in->fs && in->fs_t > 1;
}
//! Runs the inner plan forward, from zi to zo; the two are different buffers.
static inline void _ilprime_inner_fwd(const _ilprime_inner_t *in,
                                      const vfft_real *zi, vfft_real *zo)
{
    if (in->fs) { vfft_k1fs_execute_fwd(in->fs, zi, zo); return; }
    if (in->fd) { vfft_ilfd_execute_fwd(in->fd, zi, zo); return; }
#ifdef VFFT_ZTT_H
    if (in->pt) { vfft_ztt_execute_fwd(in->pt, zi, zo); return; }
#endif
    if (in->p2) vfft_il2p_execute_fwd(in->p2, zi, zo);
    else        vfft_il3p_execute_fwd(in->p3, zi, zo);
}
//! Runs the inner plan backward.
static inline void _ilprime_inner_bwd(const _ilprime_inner_t *in,
                                      const vfft_real *zi, vfft_real *zo)
{
    if (in->fs) { vfft_k1fs_execute_bwd(in->fs, zi, zo); return; }
    if (in->fd) { vfft_ilfd_execute_bwd(in->fd, zi, zo); return; }
#ifdef VFFT_ZTT_H
    if (in->pt) { vfft_ztt_execute_bwd(in->pt, zi, zo); return; }
#endif
    if (in->p2) (void)vfft_il2p_execute_bwd(in->p2, zi, zo);
    else        vfft_il3p_execute_bwd(in->p3, zi, zo);
}

/*! Multiplies a[i] by b[i] in place, as complex numbers, for i below cnt. cnt is even: the
 *  length M of Bluestein's method is even by construction, and so is N - 1. */
static inline void _ilprime_cmul_vec(vfft_real *a, const vfft_real *b, size_t cnt)
{
#if defined(__AVX2__)
    /* a b: the real part is ar br - ai bi, and the imaginary part is ai br + ar bi. The mask
     * negates the even lanes of [ai, ar], so that t = [-ai bi, +ar bi]. With the odd lanes
     * negated the result would be a conj(b). Both methods then give a wrong forward
     * transform, yet forward followed by backward still returns the input exactly, because
     * a consistent conjugation cancels. So a check of this function must compare the
     * forward transform with a reference, not the round trip. */
    static const __m256d RMSK = { -0.0, 0.0, -0.0, 0.0 };
    size_t i = 0;
#if defined(__AVX512F__)
        /* Four elements for each step, with the operations of the 256-bit step: the same
         * values, bit for bit. */
    {
        static const __m512d RMSK8 = { -0.0, 0.0, -0.0, 0.0, -0.0, 0.0, -0.0, 0.0 };
        for (; i + 4 <= cnt; i += 4) {
            const __m512d x = _mm512_loadu_pd(a + 2 * i);
            const __m512d w = _mm512_loadu_pd(b + 2 * i);
            const __m512d wr = _mm512_movedup_pd(w);
            const __m512d wi = _mm512_permute_pd(w, 0xFF);
            const __m512d xs = _mm512_permute_pd(x, 0x55);
            const __m512d t = _mm512_mul_pd(_mm512_xor_pd(xs, RMSK8), wi);
            _mm512_storeu_pd(a + 2 * i, _mm512_fmadd_pd(x, wr, t));
        }
    }
#endif
    for (; i + 2 <= cnt; i += 2) {
        __m256d x = _mm256_loadu_pd(a + 2 * i);
        __m256d w = _mm256_loadu_pd(b + 2 * i);
        __m256d wr = _mm256_movedup_pd(w);      //! [br, br]
        __m256d wi = _mm256_permute_pd(w, 0xF); //! [bi, bi]
        __m256d xs = _mm256_permute_pd(x, 0x5); //! [ai, ar]
        __m256d t  = _mm256_mul_pd(_mm256_xor_pd(xs, RMSK), wi);
        _mm256_storeu_pd(a + 2 * i, _mm256_fmadd_pd(x, wr, t));
    }
#else
    for (size_t i = 0; i < cnt; i++) {
        double ar = a[2 * i], ai = a[2 * i + 1];
        double br = b[2 * i], bi = b[2 * i + 1];
        a[2 * i]     = ar * br - ai * bi;
        a[2 * i + 1] = ar * bi + ai * br;
    }
#endif
}

/*! The methods of the prime engine, as the logs name them and as the rows of the float library do (eng=). The
 *  third is one of the float library alone. */
static const char *const vfft_ilprime_name[] = { "bluestein", "rader", "split" };
//! The plan of the prime engine.
typedef struct {
    int N;
    int method;           //!< 0 Bluestein, 1 Rader; in the float library also 2, a split (il/rank1/il_prime_f32.h)
    int M;                //!< the length of the convolution, for Rader N - 1; of a split, its side N1
    _ilprime_inner_t inner;
    /*! Bluestein: the chirp of each direction, N complex values, which multiplies both the
     *  input and the output; and the kernel of each direction, M complex values, with the
     *  factor 1 / M in it. */
    vfft_real *chf, *chb; //!< e^(-i pi n^2 / N), and its conjugate
    vfft_real *kf, *kb;   //!< FFT_M(b) / M, forward and backward
    int *gpow, *ginvpow;  //!< Rader: the powers of g and of its inverse, N - 1 each
    vfft_real *omf, *omb; //!< Rader: the kernels, N - 1 complex values, with 1 / (N - 1) in them
    //! Two work planes, each of the length of the inner plan.
    vfft_real *za, *zb;
    /*! The threaded form (il/rank1/il_prime_mt.h): 0 serial, 1 blocks, 2 tiles, as the inner
     *  ZTURN-T runs them; set for mt_t threads. It is given to the plan, and it is measured
     *  for each thread count. */
    int mt, mt_t;
#ifdef VFFT_FLOAT
    //! The plan of the float library. Of the fields above it sets N, method, M, mt and mt_t.
    struct vfft_prime_f32_s *own;
#endif
} vfft_ilprime_plan_t;
#ifdef VFFT_FLOAT
//! Defined in il/rank1/il_prime_f32.h.
static void vfft_prime_f32_destroy(struct vfft_prime_f32_s *p);
static void vfft_prime_f32_execute(const struct vfft_prime_f32_s *p, int bwd, const vfft_real *zin, vfft_real *zout);
#endif

//! Destroys a plan of the prime engine.
static inline void vfft_ilprime_destroy(vfft_ilprime_plan_t *p)
{
    if (!p) return;
#ifdef VFFT_FLOAT
    vfft_prime_f32_destroy(p->own);
#endif
    _ilprime_inner_free(&p->inner);
    vfft_aligned_free(p->chf); vfft_aligned_free(p->chb);
    vfft_aligned_free(p->kf);  vfft_aligned_free(p->kb);
    vfft_aligned_free(p->omf); vfft_aligned_free(p->omb);
    free(p->gpow); free(p->ginvpow);
    vfft_apart_free(p->za);  vfft_apart_free(p->zb);
    free(p);
}

//! Allocates a table of the plan.
static inline vfft_real *_ilprime_alloc(size_t doubles)
{
    return (vfft_real *)vfft_aligned_alloc(doubles * sizeof(vfft_real));
}
/*! Allocates a work plane of the plan. Every transform sweeps the two work planes several
 *  times, and a 2D plan on several threads runs one copy of this plan on each worker. The
 *  planes of one copy must then lie apart from those of the next: workers that sweep
 *  neighbouring buffers slow each other down (vfft_apart_alloc in
 *  common/support/zalloc.h). Released with vfft_apart_free. */
static inline vfft_real *_ilprime_work_alloc(size_t doubles)
{
    return (vfft_real *)vfft_apart_alloc(doubles * sizeof(vfft_real));
}

/*!
 * @brief Creates a Bluestein plan with the convolution length M.
 *
 * M is any even length of at least 2N - 1: even, because the multiply of the spectra takes
 * the elements in pairs. Nothing here needs N to be prime: the angle of the chirp is taken
 * from n^2 mod 2N, in integers. Above that bound M is free, and the race of a prime length
 * measures the power of two and the smallest lengths with small factors
 * (vfft_policy_ilprime_blue_m). The lengths served are those whose inner plan builds.
 *
 * @param N  the length of the transform
 * @param M  the length of the convolution
 * @return the plan, or NULL
 */
static inline vfft_ilprime_plan_t *_ilprime_create_bluestein_m(int N, int M)
{
    if (M < 2 * N - 1 || (M & 1))
        return 0;

    vfft_ilprime_plan_t *p = (vfft_ilprime_plan_t *)vfft_plain_calloc(1, sizeof(*p));
    if (!p) return 0;
    p->N = N; p->method = 0; p->M = M;
    if (!_ilprime_inner_make(M, &p->inner)) { vfft_ilprime_destroy(p); return 0; }
    p->chf = _ilprime_alloc((size_t)2 * N);
    p->chb = _ilprime_alloc((size_t)2 * N);
    p->kf  = _ilprime_alloc((size_t)2 * M);
    p->kb  = _ilprime_alloc((size_t)2 * M);
    p->za  = _ilprime_work_alloc((size_t)2 * M);
    p->zb  = _ilprime_work_alloc((size_t)2 * M);
    if (!p->chf || !p->chb || !p->kf || !p->kb || !p->za || !p->zb) {
        vfft_ilprime_destroy(p);
        return 0;
    }
    for (int n = 0; n < N; n++) {
        long long m2 = ((long long)n * n) % (2LL * N); //! reduced first, in integers, for accuracy
        double c, s;                                   //! angle -2 pi m2 / (2N): its sine is -s
        vfft_cs2pi_exact(m2, 2LL * N, &c, &s);
        p->chf[2 * n] = c;  p->chf[2 * n + 1] = -s;
        p->chb[2 * n] = c;  p->chb[2 * n + 1] = s;
    }
    //! The kernels: b = conj(c), wrapped around M on both sides, and then FFT_M(b) / M.
    for (int d = 0; d < 2; d++) {
        const vfft_real *c = d ? p->chb : p->chf;
        vfft_real *kern = d ? p->kb : p->kf;
        memset(p->za, 0, (size_t)2 * M * sizeof(vfft_real));
        p->za[0] = c[0]; p->za[1] = -c[1];
        for (int n = 1; n < N; n++) {
            double br = c[2 * n], bi = -c[2 * n + 1];
            p->za[2 * n] = br;            p->za[2 * n + 1] = bi;
            p->za[2 * (M - n)] = br;      p->za[2 * (M - n) + 1] = bi;
        }
        _ilprime_inner_fwd(&p->inner, p->za, p->zb);
        double inv = 1.0 / (double)M;
        for (int i = 0; i < 2 * M; i++) kern[i] = p->zb[i] * inv;
    }
    return p;
}
/*! Creates a Bluestein plan with the first power of two that is at least 2N - 1 and at least
 *  16: the shortest pair is 4 x 4. */
static inline vfft_ilprime_plan_t *_ilprime_create_bluestein(int N)
{
    int M = 16;
    while (M < 2 * N - 1) M <<= 1;
    return _ilprime_create_bluestein_m(N, M);
}

/*! Creates a Rader plan, whose inner plan has the length N - 1. Returns NULL when N is not
 *  prime or the inner plan does not build; the caller then takes Bluestein's method. */
static inline vfft_ilprime_plan_t *_ilprime_create_rader(int N)
{
    const int nm1 = N - 1;
    /* Rader's method is for primes only, and this check enforces it. The reduction to a
     * cyclic convolution needs a primitive root modulo N. vfft_primitive_root tests a
     * candidate g with g^((N-1)/f) != 1 modulo N for each prime factor f of N - 1, and that
     * test identifies a primitive root only when N is prime. Given a composite N it can
     * return a number that passes every test and generates nothing; the plan would build,
     * and compute a wrong transform with no error. The check stands here, in the create,
     * so that it covers every caller. */
    if (!vfft_is_prime(N)) return 0;
    //! No limit on N here: either the inner plan builds, or this candidate leaves the race.

    vfft_ilprime_plan_t *p = (vfft_ilprime_plan_t *)vfft_plain_calloc(1, sizeof(*p));
    if (!p) return 0;
    p->N = N; p->method = 1; p->M = nm1;
    if (!_ilprime_inner_make(nm1, &p->inner)) { vfft_ilprime_destroy(p); return 0; }
    p->gpow    = (int *)vfft_plain_malloc((size_t)nm1 * sizeof(int));
    p->ginvpow = (int *)vfft_plain_malloc((size_t)nm1 * sizeof(int));
    p->omf = _ilprime_alloc((size_t)2 * nm1);
    p->omb = _ilprime_alloc((size_t)2 * nm1);
    p->za  = _ilprime_work_alloc((size_t)2 * nm1);
    p->zb  = _ilprime_work_alloc((size_t)2 * nm1);
    if (!p->gpow || !p->ginvpow || !p->omf || !p->omb || !p->za || !p->zb) {
        vfft_ilprime_destroy(p);
        return 0;
    }
    {
        int g = vfft_primitive_root(N);
        int ginv = (int)vfft_powmod(g, nm1 - 1, N);
        long long gp = 1, gip = 1;
        for (int i = 0; i < nm1; i++) {
            p->gpow[i] = (int)gp;
            p->ginvpow[i] = (int)gip;
            gp = gp * g % N;
            gip = gip * ginv % N;
        }
    }
    /* The kernels. Forward: the sequence ginvpow, with the sign -1. Backward: gpow, with the
     * sign +1. Each is FFT_(N-1) of its sequence, with the factor 1 / (N - 1) in it. Up to
     * N - 1 = 2^22, a limit set by the memory of the extended-precision tables, both come
     * from one DFT in extended precision (dft_ld.h): each entry is rounded once and put in
     * the order of the inner plan's output. That order is read back from the inner
     * transform of a sequence whose spectrum is a ramp, so that each output value names
     * its frequency. Above that length, the kernels come from the inner transform of the
     * sequences, in working precision. */
    int exact = 0;
    if (nm1 <= (1 << 22))
    {
        int *pos = (int *)vfft_plain_malloc((size_t)nm1 * sizeof(int));
        vfft_rader_label(nm1, p->za);
        _ilprime_inner_fwd(&p->inner, p->za, p->zb);
        if (pos && vfft_rader_positions(nm1, p->zb, pos))
            exact = vfft_rader_kernels_ld(nm1, p->gpow, N, pos, p->omf, p->omb);
        else
            fprintf(stderr, "[rd-exact] prime %d: the inner's order did not read back; the double kernel instead\n", N);
        free(pos);
    }
    for (int d = 0; !exact && d < 2; d++) {
        const int *perm = d ? p->gpow : p->ginvpow;
        double sign = d ? 1.0 : -1.0;
        vfft_real *om = d ? p->omb : p->omf;
        for (int m = 0; m < nm1; m++) {
            double c, s; //! the angle is sign x 2 pi perm / N: its sine is sign x s
            vfft_cs2pi_exact((long long)perm[m], (long long)N, &c, &s);
            p->za[2 * m] = c;
            p->za[2 * m + 1] = sign * s;
        }
        _ilprime_inner_fwd(&p->inner, p->za, p->zb);
        double inv = 1.0 / (double)nm1;
        for (int i = 0; i < 2 * nm1; i++) om[i] = p->zb[i] * inv;
    }
    return p;
}

/* The passes of the convolution, each over a range of the plane. The serial run takes the
 * whole range, and the threaded form (il/rank1/il_prime_mt.h) cuts it into parts: the code
 * for an element is the same either way. */
//! Bluestein, the chirp on the way in: za[n] = zin[n] c[n] below N, 0 above; n from lo to hi.
static inline void _ilprime_bs_in(const vfft_real *zin, const vfft_real *c, vfft_real *za, size_t N,
                                  size_t lo, size_t hi)
{
    const size_t e = hi < N ? hi : N;
    for (size_t n = lo; n < e; n++) {
        double xr = zin[2 * n], xi = zin[2 * n + 1];
        double cr = c[2 * n], ci = c[2 * n + 1];
        za[2 * n]     = xr * cr - xi * ci;
        za[2 * n + 1] = xr * ci + xi * cr;
    }
    if (hi > N)
    {
        const size_t z0 = lo > N ? lo : N;
        memset(za + 2 * z0, 0, 2 * (hi - z0) * sizeof(vfft_real));
    }
}
//! Bluestein, the chirp on the way out: zout[k] = za[k] c[k]; k from lo to hi.
static inline void _ilprime_bs_out(const vfft_real *za, const vfft_real *c, vfft_real *zout, size_t lo, size_t hi)
{
    for (size_t k = lo; k < hi; k++) {
        double vr = za[2 * k], vi = za[2 * k + 1];
        double cr = c[2 * k], ci = c[2 * k + 1];
        zout[2 * k]     = vr * cr - vi * ci;
        zout[2 * k + 1] = vr * ci + vi * cr;
    }
}
//! Rader, the gather: za[q] = zin[gat[q]]; q from lo to hi.
static inline void _ilprime_rd_in(const vfft_real *zin, const int *gat, vfft_real *za, size_t lo, size_t hi)
{
    for (size_t q = lo; q < hi; q++) {
        int s = gat[q];
        za[2 * q] = zin[2 * s];
        za[2 * q + 1] = zin[2 * s + 1];
    }
}
//! Rader, the scatter: zout[sct[q]] = x0 + za[q]; q from lo to hi.
static inline void _ilprime_rd_out(const vfft_real *za, const int *sct, vfft_real *zout, double x0r, double x0i,
                                   size_t lo, size_t hi)
{
    for (size_t q = lo; q < hi; q++) {
        int s = sct[q];
        zout[2 * s]     = x0r + za[2 * q];
        zout[2 * s + 1] = x0i + za[2 * q + 1];
    }
}

/*! Runs Bluestein's method: the chirp, the inner plan forward, the kernel, the inner plan
 *  backward, the chirp. */
static inline void _ilprime_exec_bluestein(const vfft_ilprime_plan_t *p,
                                           const vfft_real *zin, vfft_real *zout,
                                           int bwd)
{
    const int N = p->N, M = p->M;
    const vfft_real *c = bwd ? p->chb : p->chf;
    const vfft_real *kern = bwd ? p->kb : p->kf;
    _ilprime_bs_in(zin, c, p->za, (size_t)N, 0, (size_t)M);
    _ilprime_inner_fwd(&p->inner, p->za, p->zb);
    _ilprime_cmul_vec(p->zb, kern, (size_t)M);
    _ilprime_inner_bwd(&p->inner, p->zb, p->za);
    _ilprime_bs_out(p->za, c, zout, 0, (size_t)N);
}

/*! Runs Rader's method: the sum for X[0], the gather, the inner plan forward, the kernel, the
 *  inner plan backward, the scatter. */
static inline void _ilprime_exec_rader(const vfft_ilprime_plan_t *p,
                                       const vfft_real *zin, vfft_real *zout,
                                       int bwd)
{
    const int N = p->N, nm1 = p->M;
    const int *gat = bwd ? p->ginvpow : p->gpow; //! the sequence of the gather
    const int *sct = bwd ? p->gpow : p->ginvpow; //! the sequence of the scatter
    const vfft_real *om = bwd ? p->omb : p->omf;
    double dcr = 0.0, dci = 0.0;
    const double x0r = zin[0], x0i = zin[1];
    for (int n = 0; n < N; n++) {
        dcr += zin[2 * n];
        dci += zin[2 * n + 1];
    }
    _ilprime_rd_in(zin, gat, p->za, 0, (size_t)nm1);
    _ilprime_inner_fwd(&p->inner, p->za, p->zb);
    _ilprime_cmul_vec(p->zb, om, (size_t)nm1);
    _ilprime_inner_bwd(&p->inner, p->zb, p->za);
    _ilprime_rd_out(p->za, sct, zout, x0r, x0i, 0, (size_t)nm1);
    zout[0] = dcr;
    zout[1] = dci;
}

/*! Runs the forward transform. zin equal to zout is safe in both methods: every read of zin
 *  (the chirp of Bluestein; the first element, the sum and the gather of Rader) is done
 *  before the first write of zout. */
static inline void vfft_ilprime_execute_fwd(const vfft_ilprime_plan_t *p,
                                            const vfft_real *zin, vfft_real *zout)
{
#ifdef VFFT_FLOAT
    vfft_prime_f32_execute(p->own, 0, zin, zout);
#else
    if (p->method) _ilprime_exec_rader(p, zin, zout, 0);
    else           _ilprime_exec_bluestein(p, zin, zout, 0);
#endif
}
//! Runs the backward transform; not normalized: forward and then backward gives N times the input.
static inline void vfft_ilprime_execute_bwd(const vfft_ilprime_plan_t *p,
                                            const vfft_real *zin, vfft_real *zout)
{
#ifdef VFFT_FLOAT
    vfft_prime_f32_execute(p->own, 1, zin, zout);
#else
    if (p->method) _ilprime_exec_rader(p, zin, zout, 1);
    else           _ilprime_exec_bluestein(p, zin, zout, 1);
#endif
}

#endif // VFFT_IL_PRIME_H
