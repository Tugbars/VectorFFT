/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* zcp_long_second_32_avx2 - step A of pass 2 over a long transform, 32 points.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   A transform of N = n1 n2 points goes over the memory in two passes. Pass 2 takes the values
 *   that pass 1 has left in the middle plane, multiplies the one of k1 < n1 at j < n2 by
 *   W_N^(k1*j), and takes the transforms of n2 = 2048 points along j. This step takes 4 of the 64
 *   groups into which these points fall, for 4 neighbouring values of k1: the DFT over a < 32 of
 *   the points j = 4 quad + r + 64 a, for r = 0 .. 3. Step B, zcp_long_points64_out, joins the
 *   groups.
 *   in is a line of the middle plane: the first k1 at the points 4 quad .. 4 quad + 3. The lines
 *   of the 4 values of k1 stand lane bytes apart, those of neighbouring a leg bytes.
 *   out takes the results in natural order: 32 rows, row bytes apart. A row has a line for each
 *   r, group bytes apart, with the 4 values of k1.
 *   A line of 64 bytes holds the real parts of 4 values, then their imaginary parts, in the order
 *   0, 2, 1, 3. All strides and distances are in bytes.
 *   tw holds lines of twiddles for the 4 values of k1, W_n = exp(-2 pi i / n):
 *     16 lines       W_N^(4 k1 q)                q = 0 .. 15; the kernel reads line quad
 *      4 x 8 lines   W_N^(k1 (r + 256 m))        r = 0 .. 3, for each the m = 0 .. 7
 *      8 x 3 lines   W_(32 n1)^(h (k1 + n1 d))   d = 0 .. 7, for each the h = 1, 2, 3
 *   work has 8192 bytes, for the values between the stages; temp has 4096 bytes, for the values
 *   and the twiddles of a butterfly.
 *   The backward transform is the forward one with the real and the imaginary parts exchanged at
 *   both ends, so the steps between the ends serve both directions. This is one of them.
 *   The three functions of the file differ in their prefetches. zcp_long_second_32_avx2 has none
 *   and does not read ahead and lead. zcp_long_second_32_l2_avx2 fetches into the L2, for each
 *   line that it reads, the one that stands ahead bytes further on. zcp_long_second_32_nta_avx2
 *   fetches into the L1, past the L2, the lines that the butterfly lead places further on will
 *   read: it belongs to the same group or, behind the last butterfly, to the group that starts
 *   ahead bytes from this one. lead is 1 .. 4, the number of butterflies in a group.
 *   Nothing has to be aligned; a line that starts at a multiple of 64 bytes is one access.
 *   The code consists of inline functions. The figures count each statement of them once.
 *
 * Figures, the functions of the file, each statement once
 *   register width         256 bits (ymm): 4 doubles in a register, 16 registers
 *   arithmetic             38: 20 add/sub, 2 mul, 16 fused multiply-add, 0 sign flips
 *   shuffles               9
 *   loads / stores         4 / 2
 *   stack, GCC 16.2 -O3    3 stores, 4 reads (whole function, widest registers)
 *
 * Made by
 *   emit_zcp.exe --isa avx2 --kernel zcp_long_second_32_avx2
 */
#include <immintrin.h>
#include <stddef.h>
/* shuffles within the 16-byte lanes, in the forms that run on two ports */
#define UNLO(a, b)                                                                         \
    __extension__({                                                                        \
        __m256d r_;                                                                        \
        __asm__("vpunpcklqdq %2, %1, %0" : "=x"(r_) : "x"(a), "x"(b));                     \
        r_;                                                                                \
    })
#define UNHI(a, b)                                                                         \
    __extension__({                                                                        \
        __m256d r_;                                                                        \
        __asm__("vpunpckhqdq %2, %1, %0" : "=x"(r_) : "x"(a), "x"(b));                     \
        r_;                                                                                \
    })
#define INLINE static inline __attribute__((always_inline))
static const __m256d K_sqrt_half = { 0.7071067811865476, 0.7071067811865476, 0.7071067811865476, 0.7071067811865476 };
static const __m256d K_two = { 2.0, 2.0, 2.0, 2.0 };

/* 4 complex numbers */
typedef struct
{
    __m256d re, im;
} split_t;

/* a line: 4 real parts, then the 4 imaginary parts */
INLINE split_t load_line(const void *p)
{
    const split_t a = { _mm256_loadu_pd((const double *)p), _mm256_loadu_pd((const double *)p + 4) };
    return a;
}

INLINE void store_line(void *p, split_t a)
{
    _mm256_storeu_pd((double *)p, a.re);
    _mm256_storeu_pd((double *)p + 4, a.im);
}

INLINE split_t add(split_t a, split_t b)
{
    const split_t c = { _mm256_add_pd(a.re, b.re), _mm256_add_pd(a.im, b.im) };
    return c;
}

INLINE split_t subtract(split_t a, split_t b)
{
    const split_t c = { _mm256_sub_pd(a.re, b.re), _mm256_sub_pd(a.im, b.im) };
    return c;
}

/* w x */
INLINE split_t multiply(split_t x, split_t w)
{
    const split_t c = { _mm256_fnmadd_pd(x.im, w.im, _mm256_mul_pd(x.re, w.re)),
                        _mm256_fmadd_pd(x.re, w.im, _mm256_mul_pd(x.im, w.re)) };
    return c;
}

/* u + w x */
INLINE split_t multiply_add(split_t u, split_t x, split_t w)
{
    const split_t c = { _mm256_fnmadd_pd(x.im, w.im, _mm256_fmadd_pd(x.re, w.re, u.re)),
                        _mm256_fmadd_pd(x.re, w.im, _mm256_fmadd_pd(x.im, w.re, u.im)) };
    return c;
}

/* 2 u - sum: this is u - w x where sum is u + w x */
INLINE split_t other_sign(split_t u, split_t sum)
{
    const split_t c = { _mm256_fmsub_pd(K_two, u.re, sum.re),
                        _mm256_fmsub_pd(K_two, u.im, sum.im) };
    return c;
}

/* a - i b */
INLINE split_t subtract_i(split_t a, split_t b)
{
    const split_t c = { _mm256_add_pd(a.re, b.im), _mm256_sub_pd(a.im, b.re) };
    return c;
}

/* a + i b */
INLINE split_t add_i(split_t a, split_t b)
{
    const split_t c = { _mm256_sub_pd(a.re, b.im), _mm256_add_pd(a.im, b.re) };
    return c;
}

/* A butterfly of radix 4 with its legs 1, 2, 3 multiplied by w1, w2, w3. In front of the last
 * additions a, b, p and q take 8 registers, the twiddles and K_two 7. One is left, so they go part
 * by part: a sum, and then the difference, whose result can take the place of an operand. GCC
 * copies fewer registers when the imaginary parts of a and p come first. */
INLINE void radix4_twiddled(split_t y[4], split_t x0, split_t x1, split_t x2, split_t x3,
                            split_t w1, split_t w2, split_t w3)
{
    const split_t a = multiply_add(x0, x2, w2), b = other_sign(x0, a);
    const split_t u = multiply(x1, w1), p = multiply_add(u, x3, w3), q = other_sign(u, p);
    /* a + p and a - p */
    y[0].im = _mm256_add_pd(a.im, p.im);
    y[2].im = _mm256_sub_pd(a.im, p.im);
    y[0].re = _mm256_add_pd(a.re, p.re);
    y[2].re = _mm256_sub_pd(a.re, p.re);
    /* b - i q and b + i q */
    y[1].re = _mm256_add_pd(b.re, q.im);
    y[3].re = _mm256_sub_pd(b.re, q.im);
    y[1].im = _mm256_sub_pd(b.im, q.re);
    y[3].im = _mm256_add_pd(b.im, q.re);
}

/* a butterfly of radix 8 from the transforms of its even and of its odd legs */
INLINE void radix8_from_halves(split_t y[8], const split_t even[4], const split_t odd[4])
{
    y[0] = add(even[0], odd[0]);
    y[4] = subtract(even[0], odd[0]);
    y[2] = subtract_i(even[2], odd[2]);
    y[6] = add_i(even[2], odd[2]);
    {
        const __m256d sum = _mm256_add_pd(odd[1].re, odd[1].im);
        const __m256d difference = _mm256_sub_pd(odd[1].im, odd[1].re);
        y[1].re = _mm256_fmadd_pd(K_sqrt_half, sum, even[1].re);
        y[1].im = _mm256_fmadd_pd(K_sqrt_half, difference, even[1].im);
        y[5].re = _mm256_fnmadd_pd(K_sqrt_half, sum, even[1].re);
        y[5].im = _mm256_fnmadd_pd(K_sqrt_half, difference, even[1].im);
    }
    {
        const __m256d sum = _mm256_add_pd(odd[3].re, odd[3].im);
        const __m256d difference = _mm256_sub_pd(odd[3].im, odd[3].re);
        y[3].re = _mm256_fmadd_pd(K_sqrt_half, difference, even[3].re);
        y[3].im = _mm256_fnmadd_pd(K_sqrt_half, sum, even[3].im);
        y[7].re = _mm256_fnmadd_pd(K_sqrt_half, difference, even[3].re);
        y[7].im = _mm256_fmadd_pd(K_sqrt_half, sum, even[3].im);
    }
}

/* where the prefetches of a function take the lines */
enum { NOWHERE, TO_L2, TO_L1 };

/* The prefetches of a butterfly come after its loads: the lines that are done with are then the
 * older ones of their set and leave the cache first. By name and volatile, because a compiler
 * moves the prefetches of the intrinsic to the top of an unrolled loop. */
INLINE void prefetch(const int target, const char *p)
{
    if (target == TO_L2) __asm__ __volatile__("prefetcht1 %0" : : "m"(*p));
    if (target == TO_L1) __asm__ __volatile__("prefetchnta %0" : : "m"(*p));
}

/* From a line that is read in butterfly b to the one that its prefetch asks for. */
INLINE ptrdiff_t distance(const int target, const int b, const int butterflies,
                          const ptrdiff_t leg, const ptrdiff_t ahead, const int lead)
{
    if (target != TO_L1) return ahead;
    return b + lead < butterflies ? lead * leg : (lead - butterflies) * leg + ahead;
}

INLINE __m256d load_halves(const char *low, const char *high)
{
    return _mm256_insertf128_pd(_mm256_castpd128_pd256(_mm_loadu_pd((const double *)low)),
                                _mm_loadu_pd((const double *)high), 1);
}

/* A line of the middle plane holds 4 neighbouring points of one k1. Out of the lines of 4
 * neighbouring k1, `lane` bytes apart, come the 4 points: z[r] with the lanes k1 = 0, 2, 1, 3. */
INLINE void load_transposed(split_t z[4], const char *p, const ptrdiff_t lane)
{
    const char *p1 = p + lane, *p2 = p + 2 * lane, *p3 = p2 + lane;
    __m256d a = load_halves(p, p1), b = load_halves(p2, p3);
    __m256d c = load_halves(p + 16, p1 + 16), d = load_halves(p2 + 16, p3 + 16);
    z[0].re = UNLO(a, b);
    z[2].re = UNHI(a, b);
    z[1].re = UNLO(c, d);
    z[3].re = UNHI(c, d);
    a = load_halves(p + 32, p1 + 32);
    b = load_halves(p2 + 32, p3 + 32);
    c = load_halves(p + 48, p1 + 48);
    d = load_halves(p2 + 48, p3 + 48);
    z[0].im = UNLO(a, b);
    z[2].im = UNHI(a, b);
    z[1].im = UNLO(c, d);
    z[3].im = UNHI(c, d);
}

/* a butterfly of radix 8: its legs in the lines at x, their twiddles in the lines at w */
INLINE void butterfly(const char *x, const char *w, char *y, const size_t row)
{
    split_t even[4], odd[4], z[8];
    radix4_twiddled(even, multiply(load_line(x), load_line(w)), load_line(x + 128),
                    load_line(x + 256), load_line(x + 384), load_line(w + 128), load_line(w + 256),
                    load_line(w + 384));
    radix4_twiddled(odd, multiply(load_line(x + 64), load_line(w + 64)), load_line(x + 192),
                    load_line(x + 320), load_line(x + 448), load_line(w + 192), load_line(w + 320),
                    load_line(w + 448));
    radix8_from_halves(z, even, odd);
    for (int k = 0; k < 8; k++) store_line(y + (size_t)k * row, z[k]);
}

/* The first stage. temp takes the legs of a butterfly, and behind them the twiddles:
 * those of the legs, multiplied by the one that depends on the group. */
INLINE void first_stage(const int points, const int radix, const int target, const char *in,
                        const ptrdiff_t leg, const ptrdiff_t lane, const double *of_group,
                        const double *of_leg, char *out, const size_t row, const size_t group,
                        char *temp, const ptrdiff_t ahead, const int lead)
{
    const int butterflies = points / radix;
    char *w = temp + 2048;
    {
        const split_t g = load_line(of_group);
        for (int i = 0; i < 4 * radix; i++)
            store_line(w + 64 * i, multiply(load_line(of_leg + 8 * i), g));
    }
    for (int b = 0; b < butterflies; b++) {
        const char *x = in + (ptrdiff_t)b * leg;
        char *y = out + (size_t)(radix * b) * row;
        const ptrdiff_t next = distance(target, b, butterflies, leg, ahead, lead);
        for (int h = 0; h < radix; h++, x += (ptrdiff_t)butterflies * leg) {
            split_t z[4];
            load_transposed(z, x, lane);
            for (int r = 0; r < 4; r++) store_line(temp + 64 * (radix * r + h), z[r]);
            prefetch(target, x + next);
            prefetch(target, x + next + lane);
            prefetch(target, x + next + 2 * lane);
            prefetch(target, x + next + 3 * lane);
        }
        for (int r = 0; r < 4; r++, y += group)
            butterfly(temp + 64 * radix * r, w + 64 * radix * r, y, row);
    }
}

/* three twiddles, each a line, and the doubles that they take */
enum { RECORD = 24 };
INLINE void load_record(split_t w[3], const double *tw)
{
    w[0] = load_line(tw);
    w[1] = load_line(tw + 8);
    w[2] = load_line(tw + 16);
}

/* The last stage: out of work into the buffer, where the lines of a row stand `line` bytes
 * apart. Leg h of butterfly k stands in the row k + h points / 4 or, after a middle stage, in
 * the row 16 k1 + k0 + 4 h with k = k0 + 4 k1. */
INLINE void last_stage(const int points, const int lines, const char *work, char *out,
                       const size_t row, const size_t line, const double *tw)
{
    const int butterflies = points / 4;
    const size_t from = (size_t)lines * 64, leg = (size_t)(points == 64 ? 4 : butterflies) * from;
    for (int k = 0; k < butterflies; k++, tw += RECORD) {
        const char *x = work + (size_t)(points == 64 ? (k >> 2) * 16 + (k & 3) : k) * from;
        char *y0 = out + (size_t)k * row, *y1 = y0 + (size_t)butterflies * row;
        char *y2 = y1 + (size_t)butterflies * row, *y3 = y2 + (size_t)butterflies * row;
        split_t w[3], z[4];
        load_record(w, tw);
        for (int l = 0; l < lines; l++, x += 64) {
            radix4_twiddled(z, load_line(x), load_line(x + leg), load_line(x + 2 * leg),
                            load_line(x + 3 * leg), w[0], w[1], w[2]);
            store_line(y0, z[0]);
            store_line(y1, z[1]);
            store_line(y2, z[2]);
            store_line(y3, z[3]);
            y0 += line;
            y1 += line;
            y2 += line;
            y3 += line;
        }
    }
}

INLINE void step(const int points, const int radix, const int target, const char *in,
                 ptrdiff_t leg, ptrdiff_t lane, const double *tw, int quad, char *work,
                 char *out, size_t row, size_t group, char *temp, ptrdiff_t ahead, int lead)
{
    const double *of_group = tw + 8 * quad, *of_leg = tw + 128;
    const double *later = of_leg + 32 * radix;
    first_stage(points, radix, target, in, leg, lane, of_group, of_leg, work, 256, 64, temp, ahead,
                lead);
    last_stage(points, 4, work, out, row, group, later);
}

void zcp_long_second_32_avx2(const char *in, ptrdiff_t leg, ptrdiff_t lane, const double *tw,
                             int quad, char *work, char *out, size_t row, size_t group,
                             char *temp, ptrdiff_t ahead, int lead)
{
    step(32, 8, NOWHERE, in, leg, lane, tw, quad, work, out, row, group, temp, ahead, lead);
}

void zcp_long_second_32_l2_avx2(const char *in, ptrdiff_t leg, ptrdiff_t lane, const double *tw,
                                int quad, char *work, char *out, size_t row, size_t group,
                                char *temp, ptrdiff_t ahead, int lead)
{
    step(32, 8, TO_L2, in, leg, lane, tw, quad, work, out, row, group, temp, ahead, lead);
}

void zcp_long_second_32_nta_avx2(const char *in, ptrdiff_t leg, ptrdiff_t lane,
                                 const double *tw, int quad, char *work, char *out, size_t row,
                                 size_t group, char *temp, ptrdiff_t ahead, int lead)
{
    step(32, 8, TO_L1, in, leg, lane, tw, quad, work, out, row, group, temp, ahead, lead);
}
