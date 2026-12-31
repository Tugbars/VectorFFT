/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/*!
 * @file il_flatcp_prime.h
 * @brief FCP with a prime above 19: the later stages of such a radix, up to VFFT_FCP_MAX_PRIME, and the whole
 *        transform of such a length, up to VFFT_FCP_MAX_WHOLE.
 *
 * The generator writes a kernel for each radix up to 19. This file has one set of functions for every larger
 * prime, with the parameters and the work of those kernels (il/rank1/il_flatcp.h describes them).
 *
 * The butterfly. The legs are taken in pairs, as in the kernels of the primes from 11 on. With the twiddles
 * W^d and W^-d of the legs d and P - d
 * @verbatim
 *   s(d) =     x(d) W^d + x(P-d) W^-d
 *   t(d) = -i (x(d) W^d - x(P-d) W^-d)            forward; +i backward
 *   X(k)     = x(0) + sum of cos(2 pi d k / P) s(d) + sum of sin(2 pi d k / P) t(d)      over the pairs d
 *   X(P - k) = the same with the second sum subtracted
 * @endverbatim
 * The factors in the two sums are real, so each is one fused multiply-add for a vector. For the (P - 1) / 2
 * pairs that is about P^2 / 2 of them for each vector of columns. The work grows with the square of the
 * prime, and still there is no faster way for a prime up to about a hundred: a convolution of its length needs
 * two transforms of about 2P points. For a larger prime a split of the transform, with such a convolution in
 * one of its two passes, is measured beside the chain (il_prime_split_f32.h).
 *
 * The factors. With a generator g of the numbers modulo P and the pairs d = g^a, the results k = g^b, the
 * angle is that of g^(a + b): one row of factors after another is the same list, begun one place further on.
 * So a butterfly has 2 (P - 1) factors in the L1 cache and not P^2 / 2.
 *
 * A block of the sums takes as many results at a time as the registers hold: 12 sums, a vector or two of a
 * leg and a factor.
 */
#ifndef VFFT_IL_FLATCP_PRIME_H
#define VFFT_IL_FLATCP_PRIME_H
#include "common/math/dft_ld.h"
#include "common/math/numtheory.h"
#include "common/support/zalloc.h"
#include "il/rank1/il_flatcp_band.h" // the largest radix
#include <immintrin.h>
#include <stdint.h>
#include <string.h>

#define _FCP_PRIME_PAIRS ((VFFT_FCP_MAX_PRIME - 1) / 2)
#define _FCP_LANES 8 //!< the numbers in a vector: 4 complex values

//! The numbers of the butterfly of one prime.
typedef struct _fcp_prime_s
{
    int P;
    int digit[_FCP_PRIME_PAIRS];     //!< g^a modulo P: the leg of pair a, and the place of result a
    float c[2 * _FCP_PRIME_PAIRS];   //!< cos(2 pi g^n / P), n below P - 1
    float s[2 * _FCP_PRIME_PAIRS];   //!< sin(2 pi g^n / P)
    struct _fcp_prime_s *next;
} _fcp_prime_t;

/*! The numbers of a prime. They are made once and stay until the process ends: every record of a stage
 *  points to them. The caller holds the create lock. NULL when memory runs out. */
static const _fcp_prime_t *_fcp_prime_of(int P)
{
    static _fcp_prime_t *made;
    _fcp_prime_t *p;
    long long power = 1;
    int n, g;
    for (p = made; p; p = p->next)
        if (p->P == P) return p;
    p = (_fcp_prime_t *)vfft_plain_calloc(1, sizeof *p);
    if (!p) return NULL;
    p->P = P;
    g = vfft_primitive_root(P);
    for (n = 0; n < P - 1; n++, power = power * g % P)
    {
        long double c, s;
        vfft_cs2pi_ld(power, P, &c, &s);
        p->c[n] = (float)c;
        p->s[n] = (float)s;
        if (n < (P - 1) / 2) p->digit[n] = (int)power;
    }
    p->next = made;
    made = p;
    return p;
}

/*!
 * @brief The two sums for r neighbouring results of the list, and the 2r results.
 *
 * @param p    the numbers of the prime
 * @param at   the first of the results, as a place in the list of the digits
 * @param x    a buffer: x(0), then all s, then all t, V vectors each; behind them room for 12 vectors
 * @param out  the results: result k at k S bytes
 * @param V    the vectors of columns: 1 or 2
 * @param r    how many: 4 to 6 for two vectors, 7 to 12 for one, so that no sum waits for its last addition
 */
static inline __attribute__((always_inline)) void _fcp_prime_rows(const _fcp_prime_t *p, int at, float *x,
                                                                  char *out, size_t S, const int V, const int r)
{
    const int h = (p->P - 1) / 2;
    float *sum = x + V * _FCP_LANES * p->P; //! in the buffer, because the stack is aligned to 16 bytes only
    __m256 q0, q1, q2, q3, q4, q5, q6, q7, q8, q9, q10, q11;
    int part, a;
    for (part = 0; part < 2; part++)
    {
        const float *f = (part ? p->s : p->c) + at, *leg = x + V * _FCP_LANES * (part ? 1 + h : 1);
        //! The first sum begins with x(0), the second one with 0. Two vectors: the sums q0 q1 are one result.
        const __m256 b0 = part ? _mm256_setzero_ps() : _mm256_load_ps(x);
        const __m256 b1 = part ? b0 : V == 2 ? _mm256_load_ps(x + _FCP_LANES) : b0;
        q0 = q2 = q4 = q6 = q8 = q10 = b0;
        q1 = q3 = q5 = q7 = q9 = q11 = b1;
#pragma GCC unroll 1
        for (a = 0; a < h; a++, f++, leg += V * _FCP_LANES)
        {
            const __m256 u = _mm256_load_ps(leg);
            if (V == 2)
            {
                const __m256 v = _mm256_load_ps(leg + _FCP_LANES);
#define _FCP_TWO(j, A, B)                                       \
    if (r > j)                                                  \
    {                                                           \
        const __m256 k = _mm256_broadcast_ss(f + j);            \
        A = _mm256_fmadd_ps(k, u, A);                           \
        B = _mm256_fmadd_ps(k, v, B);                           \
    }
                _FCP_TWO(0, q0, q1) _FCP_TWO(1, q2, q3) _FCP_TWO(2, q4, q5)
                _FCP_TWO(3, q6, q7) _FCP_TWO(4, q8, q9) _FCP_TWO(5, q10, q11)
#undef _FCP_TWO
            }
            else
            {
#define _FCP_ONE(j, A) if (r > j) A = _mm256_fmadd_ps(_mm256_broadcast_ss(f + j), u, A);
                _FCP_ONE(0, q0) _FCP_ONE(1, q1) _FCP_ONE(2, q2) _FCP_ONE(3, q3) _FCP_ONE(4, q4) _FCP_ONE(5, q5)
                _FCP_ONE(6, q6) _FCP_ONE(7, q7) _FCP_ONE(8, q8) _FCP_ONE(9, q9) _FCP_ONE(10, q10) _FCP_ONE(11, q11)
#undef _FCP_ONE
            }
        }
        if (part == 0)
        {
#define _FCP_KEEP(k, q) if (V * r > k) _mm256_store_ps(sum + _FCP_LANES * k, q);
            _FCP_KEEP(0, q0) _FCP_KEEP(1, q1) _FCP_KEEP(2, q2) _FCP_KEEP(3, q3) _FCP_KEEP(4, q4) _FCP_KEEP(5, q5)
            _FCP_KEEP(6, q6) _FCP_KEEP(7, q7) _FCP_KEEP(8, q8) _FCP_KEEP(9, q9) _FCP_KEEP(10, q10) _FCP_KEEP(11, q11)
#undef _FCP_KEEP
        }
    }
#define _FCP_OUT(j, k, v, B)                                                                                    \
    if (r > j)                                                                                                  \
    {                                                                                                           \
        const size_t d = (size_t)p->digit[at + j];                                                              \
        const __m256 e = _mm256_load_ps(sum + _FCP_LANES * k);                                                  \
        _mm256_storeu_ps((float *)(out + d * S) + _FCP_LANES * v, _mm256_add_ps(e, B));                          \
        _mm256_storeu_ps((float *)(out + ((size_t)p->P - d) * S) + _FCP_LANES * v, _mm256_sub_ps(e, B));         \
    }
    if (V == 2)
    {
        _FCP_OUT(0, 0, 0, q0) _FCP_OUT(0, 1, 1, q1) _FCP_OUT(1, 2, 0, q2) _FCP_OUT(1, 3, 1, q3)
        _FCP_OUT(2, 4, 0, q4) _FCP_OUT(2, 5, 1, q5) _FCP_OUT(3, 6, 0, q6) _FCP_OUT(3, 7, 1, q7)
        _FCP_OUT(4, 8, 0, q8) _FCP_OUT(4, 9, 1, q9) _FCP_OUT(5, 10, 0, q10) _FCP_OUT(5, 11, 1, q11)
    }
    else
    {
        _FCP_OUT(0, 0, 0, q0) _FCP_OUT(1, 1, 0, q1) _FCP_OUT(2, 2, 0, q2) _FCP_OUT(3, 3, 0, q3)
        _FCP_OUT(4, 4, 0, q4) _FCP_OUT(5, 5, 0, q5) _FCP_OUT(6, 6, 0, q6) _FCP_OUT(7, 7, 0, q7)
        _FCP_OUT(8, 8, 0, q8) _FCP_OUT(9, 9, 0, q9) _FCP_OUT(10, 10, 0, q10) _FCP_OUT(11, 11, 0, q11)
    }
#undef _FCP_OUT
}

//! All results but X(0), in blocks of nearly the same size.
static void _fcp_prime_sums(const _fcp_prime_t *p, float *x, char *out, size_t S, int V)
{
    const int h = (p->P - 1) / 2, most = V == 2 ? 6 : 12, blocks = (h + most - 1) / most;
    int b, at = 0;
    for (b = 0; b < blocks; b++)
    {
        const int r = (h - at) / (blocks - b);
        switch (V == 2 ? r : 16 + r)
        {
        case 4: _fcp_prime_rows(p, at, x, out, S, 2, 4); break;
        case 5: _fcp_prime_rows(p, at, x, out, S, 2, 5); break;
        case 6: _fcp_prime_rows(p, at, x, out, S, 2, 6); break;
        case 16 + 7: _fcp_prime_rows(p, at, x, out, S, 1, 7); break;
        case 16 + 8: _fcp_prime_rows(p, at, x, out, S, 1, 8); break;
        case 16 + 9: _fcp_prime_rows(p, at, x, out, S, 1, 9); break;
        case 16 + 10: _fcp_prime_rows(p, at, x, out, S, 1, 10); break;
        case 16 + 11: _fcp_prime_rows(p, at, x, out, S, 1, 11); break;
        case 16 + 12: _fcp_prime_rows(p, at, x, out, S, 1, 12); break;
        }
        at += r;
    }
}

//! The numbers of a work buffer: x(0), s and t in vectors, 12 sums, and room to begin it at a cache line.
#define _FCP_PRIME_ROOM(V) (((V) * VFFT_FCP_MAX_PRIME + 12) * _FCP_LANES + 16)

/*!
 * @brief One butterfly over V neighbouring vectors of columns; the input may be the output.
 *
 * @param p    the numbers of the prime
 * @param bwd  0 forward, 1 backward
 * @param z    the legs, L bytes apart
 * @param out  the results, S bytes apart
 * @param tw   for each vector the cosines and the sines of W^d in vectors, pair after pair, behind the vector
 *             that holds p
 */
static inline __attribute__((always_inline)) void _fcp_prime_butterfly(const _fcp_prime_t *p, const int bwd, const char *z,
                                                                       size_t L, char *out, size_t S, const char *tw, const int V)
{
    const int h = (p->P - 1) / 2;
    float room[_FCP_PRIME_ROOM(2)];
    float *x = (float *)(((uintptr_t)room + 63) & ~(uintptr_t)63), *s = x + V * _FCP_LANES, *t = s + V * _FCP_LANES * h;
    __m256 all0, all1 = _mm256_setzero_ps(); //! X(0)
    int a, v;
    all0 = _mm256_loadu_ps((const float *)z);
    _mm256_store_ps(x, all0);
    if (V == 2)
    {
        all1 = _mm256_loadu_ps((const float *)z + _FCP_LANES);
        _mm256_store_ps(x + _FCP_LANES, all1);
    }
#pragma GCC unroll 1
    for (a = 0; a < h; a++, s += V * _FCP_LANES, t += V * _FCP_LANES)
    {
        const char *const u = z + (size_t)p->digit[a] * L, *const w = z + (size_t)(p->P - p->digit[a]) * L;
#pragma GCC unroll 2
        for (v = 0; v < V; v++)
        {
            const __m256 e = _mm256_loadu_ps((const float *)u + _FCP_LANES * v);
            const __m256 f = _mm256_loadu_ps((const float *)w + _FCP_LANES * v);
            const __m256 plus = _mm256_add_ps(e, f), d = _mm256_sub_ps(e, f);
            const __m256 minus = _mm256_castsi256_ps(_mm256_shuffle_epi32(_mm256_castps_si256(d), 0xB1));
            const char *const k = tw + (size_t)v * (size_t)p->P * 32 + 32 + (size_t)a * 64;
            const __m256 c = _mm256_loadu_ps((const float *)k), n = _mm256_loadu_ps((const float *)(k + 32));
            const __m256 cm = _mm256_mul_ps(c, minus), nm = _mm256_mul_ps(n, minus);
            const __m256 sv = bwd ? _mm256_fmsubadd_ps(c, plus, nm) : _mm256_fmaddsub_ps(c, plus, nm);
            const __m256 tv = bwd ? _mm256_fmaddsub_ps(n, plus, cm) : _mm256_fmsubadd_ps(n, plus, cm);
            if (v) all1 = _mm256_add_ps(all1, sv);
            else   all0 = _mm256_add_ps(all0, sv);
            _mm256_store_ps(s + _FCP_LANES * v, sv);
            _mm256_store_ps(t + _FCP_LANES * v, tv);
        }
    }
    _mm256_storeu_ps((float *)out, all0);
    if (V == 2) _mm256_storeu_ps((float *)out + _FCP_LANES, all1);
    _fcp_prime_sums(p, x, out, S, V);
}

//! The vectors of a run, two at a time.
static inline __attribute__((always_inline)) void _fcp_prime_run(const int bwd, const char *z, size_t L, char *out, size_t S,
                                                                 const char *tw, size_t vectors)
{
    const _fcp_prime_t *const p = *(const _fcp_prime_t *const *)tw;
    const size_t record = (size_t)p->P * 32;
    for (; vectors > 1; vectors -= 2, z += 64, out += 64, tw += 2 * record) _fcp_prime_butterfly(p, bwd, z, L, out, S, tw, 2);
    if (vectors) _fcp_prime_butterfly(p, bwd, z, L, out, S, tw, 1);
}

static inline __attribute__((always_inline)) void _fcp_prime_middle(const int bwd, char *z, const char *tw, size_t L, size_t G)
{
    const _fcp_prime_t *const p = *(const _fcp_prime_t *const *)tw;
    for (; G; G--, z += (size_t)p->P * L) _fcp_prime_run(bwd, z, L, z, L, tw, L / 32);
}
static void _fcp_prime_middle_fwd(char *z, const char *tw, size_t L, size_t G) { _fcp_prime_middle(0, z, tw, L, G); }
static void _fcp_prime_middle_bwd(char *z, const char *tw, size_t L, size_t G) { _fcp_prime_middle(1, z, tw, L, G); }

static inline __attribute__((always_inline)) void _fcp_prime_last(const int bwd, const char *z, char *out, const char *tw, size_t L,
                                                                  size_t S, size_t pieces, size_t vectors, ptrdiff_t skip, int tail)
{
    const _fcp_prime_t *const p = *(const _fcp_prime_t *const *)tw;
    const size_t record = (size_t)p->P * 32;
    for (;; pieces--)
    {
        const size_t whole = pieces == 1 && tail ? vectors - 1 : vectors;
        _fcp_prime_run(bwd, z, L, out, S, tw, whole);
        z += whole * 32;
        out += whole * 32;
        tw += whole * record;
        if (pieces == 1) break;
        out += skip;
    }
    if (tail)
    {
        //! The last vector writes no more than `tail` values: it goes through a buffer.
        char last[VFFT_FCP_MAX_PRIME * 32];
        int k;
        _fcp_prime_butterfly(p, bwd, z, L, last, 32, tw, 1);
        for (k = 0; k < p->P; k++) memcpy(out + (size_t)k * S, last + 32 * k, (size_t)tail * 8);
    }
}
static void _fcp_prime_last_fwd(const char *z, char *out, const char *tw, size_t L, size_t S, size_t pieces, size_t vectors,
                                ptrdiff_t skip, int tail)
{
    _fcp_prime_last(0, z, out, tw, L, S, pieces, vectors, skip, tail);
}
static void _fcp_prime_last_bwd(const char *z, char *out, const char *tw, size_t L, size_t S, size_t pieces, size_t vectors,
                                ptrdiff_t skip, int tail)
{
    _fcp_prime_last(1, z, out, tw, L, S, pieces, vectors, skip, tail);
}

/*!
 * @name The whole transform of a prime length
 *
 * The same sums for one transform, with a vector for four neighbouring results X(k) .. X(k + 3): the sum and the
 * difference of a pair of elements fill a vector, and the factors of the four results stand in the table. So the
 * table has a row of cosines and one of sines for each pair, (P - 1)^2 / 2 factors for the prime P, each twice.
 * That is the fastest way up to about a hundred points; from there on a convolution is faster (il_prime_f32.h).
 * @{
 */

//! The primes that have such a kernel.
#define VFFT_FCP_WHOLE_PRIMES(X) \
    X(23) X(29) X(31) X(37) X(41) X(43) X(47) X(53) X(59) X(61) X(67) X(71) X(73) X(79) X(83) X(89) X(97) X(101) X(103) X(107)
#define _FCP_WHOLE_VECTORS(P) (((P) - 1) / 2 + 3 >> 2) //!< the vectors of the results X(1) .. X((P - 1) / 2)

/*! The results of nb vectors from the vector `from` on, and with each X(k) also X(P - k). In the last vector k may
 *  pass (P - 1) / 2: those two results are then computed twice, to the same bits. */
static inline __attribute__((always_inline)) void _fcp_whole_block(const float *f, const float *s, const float *t, const int P,
                                                                   const int bwd, const int from, const int nb, float *out)
{
    const int h = (P - 1) / 2, nv = _FCP_WHOLE_VECTORS(P);
    const __m256 x0 = _mm256_castpd_ps(_mm256_broadcast_sd((const double *)(s - 2))), one = _mm256_set1_ps(1.0f);
    __m256 c0 = x0, c1 = x0, c2 = x0, c3 = x0, c4 = x0, c5 = x0, c6 = x0;
    __m256 q0 = _mm256_setzero_ps(), q1 = q0, q2 = q0, q3 = q0, q4 = q0, q5 = q0, q6 = q0;
    int d;
    f += _FCP_LANES * from;
#pragma GCC unroll 1
    for (d = 0; d < h; d++, f += 2 * _FCP_LANES * nv)
    {
        const __m256 u = _mm256_castpd_ps(_mm256_broadcast_sd((const double *)(s + 2 * d)));
        const __m256 w = _mm256_castpd_ps(_mm256_broadcast_sd((const double *)(t + 2 * d)));
#define _FCP_ROW(j)                                                                    \
    if (nb > j)                                                                        \
    {                                                                                  \
        c##j = _mm256_fmadd_ps(u, _mm256_load_ps(f + _FCP_LANES * j), c##j);           \
        q##j = _mm256_fmadd_ps(w, _mm256_load_ps(f + _FCP_LANES * (nv + j)), q##j);    \
    }
        _FCP_ROW(0) _FCP_ROW(1) _FCP_ROW(2) _FCP_ROW(3) _FCP_ROW(4) _FCP_ROW(5) _FCP_ROW(6)
#undef _FCP_ROW
    }
#define _FCP_PUT(j)                                                                                                 \
    if (nb > j)                                                                                                     \
    {                                                                                                               \
        const __m256 v = _mm256_permute_ps(q##j, 0xB1), a = _mm256_fmsubadd_ps(c##j, one, v), b = _mm256_addsub_ps(c##j, v); \
        const __m256d z = _mm256_permute4x64_pd(_mm256_castps_pd(bwd ? a : b), 0x1B);                               \
        _mm256_storeu_ps(out + 2 + _FCP_LANES * (from + j), bwd ? b : a);                                           \
        _mm256_storeu_ps(out + 2 * P - _FCP_LANES * (from + j + 1), _mm256_castpd_ps(z));                           \
    }
    _FCP_PUT(0) _FCP_PUT(1) _FCP_PUT(2) _FCP_PUT(3) _FCP_PUT(4) _FCP_PUT(5) _FCP_PUT(6)
#undef _FCP_PUT
}

//! One transform; the two buffers may be one. f: the table of P.
static inline __attribute__((always_inline)) void _fcp_whole_prime(const float *f, const int P, const int bwd, const float *in, float *out)
{
    const int h = (P - 1) / 2, nv = _FCP_WHOLE_VECTORS(P);
    float room[2 * _FCP_LANES * _FCP_WHOLE_VECTORS(P) + _FCP_LANES + 16];
    float *s = (float *)(((uintptr_t)room + 63) & ~(uintptr_t)63) + _FCP_LANES, *t = s + _FCP_LANES * nv; //! x(0) stands before s
    __m256 sum = _mm256_setzero_ps();
    __m128 all;
    int v, at;
    _mm_storel_pi((__m64 *)(s - 2), _mm_loadl_pi(_mm_setzero_ps(), (const __m64 *)in));
#pragma GCC unroll 32
    for (v = 0; v < nv; v++)
    {
        const __m256 a = _mm256_loadu_ps(in + 2 + _FCP_LANES * v);
        const __m256 b = _mm256_castpd_ps(_mm256_permute4x64_pd(_mm256_loadu_pd((const double *)(in + 2 * P - _FCP_LANES * (v + 1))), 0x1B));
        const __m256 e = _mm256_add_ps(a, b);
        _mm256_store_ps(s + _FCP_LANES * v, e);
        _mm256_store_ps(t + _FCP_LANES * v, _mm256_sub_ps(a, b));
        if (v < nv - 1 || h % 4 == 0) sum = _mm256_add_ps(sum, e);
        else sum = _mm256_add_ps(sum, _mm256_castpd_ps(_mm256_blend_pd(_mm256_setzero_pd(), _mm256_castps_pd(e), (1 << h % 4) - 1)));
    }
    all = _mm_add_ps(_mm256_castps256_ps128(sum), _mm256_extractf128_ps(sum, 1));
    all = _mm_add_ps(all, _mm_movehl_ps(all, all));
    all = _mm_add_ps(all, _mm_loadl_pi(_mm_setzero_ps(), (const __m64 *)(s - 2)));
    if (nv <= 7) _fcp_whole_block(f, s, t, P, bwd, 0, nv, out);
    else if (nv <= 12)
    {
        at = (nv + 1) / 2;
        _fcp_whole_block(f, s, t, P, bwd, 0, at, out);
        _fcp_whole_block(f, s, t, P, bwd, at, nv - at, out);
    }
    else
    {
        at = (nv + 2) / 3;
        _fcp_whole_block(f, s, t, P, bwd, 0, at, out);
        _fcp_whole_block(f, s, t, P, bwd, at, (nv - at + 1) / 2, out);
        _fcp_whole_block(f, s, t, P, bwd, at + (nv - at + 1) / 2, (nv - at) / 2, out);
    }
    _mm_storel_pi((__m64 *)out, all);
}

/*! The table of a prime; NULL when memory runs out. For the pair (d, P - d), row d - 1: the cosines of
 *  2 pi d k / P for k from 1 on, each in both lanes of a value, and then the sines. */
static float *_fcp_whole_prime_table(int P)
{
    const int h = (P - 1) / 2, n = 4 * _FCP_WHOLE_VECTORS(P);
    float *f = (float *)vfft_aligned_alloc((size_t)h * 4 * (size_t)n * sizeof(float));
    int d, k;
    for (d = 1; f && d <= h; d++)
        for (k = 1; k <= n; k++)
        {
            float *to = f + (d - 1) * 4 * n + 2 * (k - 1);
            long double c, s;
            vfft_cs2pi_ld((long long)d * k % P, P, &c, &s);
            to[0] = to[1] = (float)c;
            to[2 * n] = to[2 * n + 1] = (float)s;
        }
    return f;
}
#define _FCP_WHOLE_PRIME(P)                                                                                     \
    static float *_fcp_whole_##P##_table;                                                                       \
    static int _fcp_whole_##P##_fwd(const void *plan, int dir, const vfft_real *in, vfft_real *out)             \
    {                                                                                                           \
        (void)plan; (void)dir;                                                                                  \
        _fcp_whole_prime(_fcp_whole_##P##_table, P, 0, in, out);                                                \
        return 0;                                                                                               \
    }                                                                                                           \
    static int _fcp_whole_##P##_bwd(const void *plan, int dir, const vfft_real *in, vfft_real *out)             \
    {                                                                                                           \
        (void)plan; (void)dir;                                                                                  \
        _fcp_whole_prime(_fcp_whole_##P##_table, P, 1, in, out);                                                \
        return 0;                                                                                               \
    }
VFFT_FCP_WHOLE_PRIMES(_FCP_WHOLE_PRIME)
#undef _FCP_WHOLE_PRIME

/*! Makes the table of a length once: the kernel reads it from then on, until the process ends. The caller holds
 *  the create lock. Returns 0 when memory runs out. */
static int _fcp_whole_prime_ready(int P)
{
#define _FCP_TABLE(p) \
    if (P == p) return _fcp_whole_##p##_table || (_fcp_whole_##p##_table = _fcp_whole_prime_table(p)) != NULL;
    VFFT_FCP_WHOLE_PRIMES(_FCP_TABLE)
#undef _FCP_TABLE
    return 0;
}
//! @}

#endif // VFFT_IL_FLATCP_PRIME_H
