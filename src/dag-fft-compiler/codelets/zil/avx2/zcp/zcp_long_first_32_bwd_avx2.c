/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* zcp_long_first_32_bwd_avx2 - step A of pass 1 over a long transform, 32 points.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   A transform of N = n1 n2 points goes over the memory in two passes. Pass 1 takes the
 *   transforms of n1 = 2048 points along the columns of the input. This step takes one of the 64
 *   groups into which these points fall, for 16 neighbouring columns: a DFT of 32 points for
 *   each. Step B, zcp_long_points64_plane, joins the groups.
 *   in holds 32 rows of 16 interleaved values, leg bytes apart. out takes the results in natural
 *   order: 32 rows, row bytes apart, of 4 lines.
 *   A line of 64 bytes holds the real parts of 4 values, then their imaginary parts, in the order
 *   0, 2, 1, 3. All strides and distances are in bytes.
 *   The backward transform is the forward one with the real and the imaginary parts exchanged at
 *   both ends. This kernel does it when it reads, step B of pass 2 when it writes the results.
 *   tw holds the twiddles of the later stages, W_n = exp(-2 pi i / n):
 *      8 x 3 numbers   W_32^(h k)   k = 0 .. 7, for each the h = 1, 2, 3
 *   work has 8192 bytes, for the values between the stages.
 *   The three functions of the file differ in their prefetches. zcp_long_first_32_bwd_avx2 has
 *   none and does not read ahead and lead. zcp_long_first_32_l2_bwd_avx2 fetches into the L2, for
 *   each line that it reads, the one that stands ahead bytes further on.
 *   zcp_long_first_32_nta_bwd_avx2 fetches into the L1, past the L2, the lines that the butterfly
 *   lead places further on will read: it belongs to the same group or, behind the last butterfly,
 *   to the group that starts ahead bytes from this one. lead is 1 .. 4, the number of butterflies
 *   in a group.
 *   Nothing has to be aligned; a line that starts at a multiple of 64 bytes is one access.
 *   The code consists of inline functions. The figures count each statement of them once.
 *
 * Figures, the functions of the file, each statement once
 *   register width         256 bits (ymm): 4 doubles in a register, 16 registers
 *   arithmetic             42: 20 add/sub, 2 mul, 20 fused multiply-add, 0 sign flips
 *   shuffles               2
 *   loads / stores         4 / 2, and 2 broadcasts of a scalar
 *   stack, GCC 16.2 -O3    4 stores, 5 reads (whole function, widest registers)
 *
 * Made by
 *   emit_zcp.exe --isa avx2 --kernel zcp_long_first_32_bwd_avx2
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
/* one, by reference: a multiply-add by it stays one */
extern const double zcp_one_avx2[4];
#define K_one (*(const __m256d *)zcp_one_avx2)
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

/* one complex number, in all lanes */
INLINE split_t load_number(const double *p)
{
    const split_t a = { _mm256_broadcast_sd(p), _mm256_broadcast_sd(p + 1) };
    return a;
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

/* a + b as a multiply-add by one */
INLINE split_t add_fused(split_t a, split_t b)
{
    const __m256d one = K_one;
    const split_t c = { _mm256_fmadd_pd(b.re, one, a.re), _mm256_fmadd_pd(b.im, one, a.im) };
    return c;
}

/* a - b as a multiply-add by one */
INLINE split_t subtract_fused(split_t a, split_t b)
{
    const __m256d one = K_one;
    const split_t c = { _mm256_fnmadd_pd(b.re, one, a.re), _mm256_fnmadd_pd(b.im, one, a.im) };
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

/* A butterfly of radix 4 without twiddles. It consists of additions only: one half of
 * them runs as multiply-adds, on the ports that would have nothing to do. */
INLINE void radix4(split_t y[4], split_t x0, split_t x1, split_t x2, split_t x3)
{
    const split_t a = add_fused(x0, x2), b = subtract_fused(x0, x2);
    const split_t p = add_fused(x1, x3), q = subtract_fused(x1, x3);
    y[0] = add(a, p);
    y[2] = subtract(a, p);
    y[1] = subtract_i(b, q);
    y[3] = add_i(b, q);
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

/* 4 interleaved numbers of the input, their real and imaginary parts exchanged */
INLINE split_t load_input(const char *p)
{
    const __m256d a = _mm256_loadu_pd((const double *)p);
    const __m256d b = _mm256_loadu_pd((const double *)(p + 32));
    const split_t c = { UNHI(a, b), UNLO(a, b) };
    return c;
}

/* the first stage: the rows of the input, through butterflies of radix 8 without twiddles */
INLINE void first_stage(const int points, const int radix, const int lines, const int target,
                        const char *in, const size_t leg, char *out, const size_t row,
                        const ptrdiff_t ahead, const int lead)
{
    const int butterflies = points / radix;
    const size_t span = (size_t)butterflies * leg; /* from a leg of a butterfly to the next one */
    for (int b = 0; b < butterflies; b++) {
        const char *x0 = in + (size_t)b * leg;
        char *y = out + (size_t)(radix * b) * row;
        const ptrdiff_t next = distance(target, b, butterflies, (ptrdiff_t)leg, ahead, lead);
        const char *x4 = x0 + 4 * span;
        for (int l = 0; l < lines; l++) {
            const char *low = x0 + 64 * l, *high = x4 + 64 * l;
            split_t even[4], odd[4], z[8];
            radix4(even, load_input(low), load_input(low + 2 * span), load_input(high),
                   load_input(high + 2 * span));
            radix4(odd, load_input(low + span), load_input(low + 3 * span), load_input(high + span),
                   load_input(high + 3 * span));
            radix8_from_halves(z, even, odd);
            for (int k = 0; k < 8; k++) store_line(y + (size_t)k * row + 64 * l, z[k]);
            prefetch(target, low + next);
            prefetch(target, low + span + next);
            prefetch(target, low + 2 * span + next);
            prefetch(target, low + 3 * span + next);
            prefetch(target, high + next);
            prefetch(target, high + span + next);
            prefetch(target, high + 2 * span + next);
            prefetch(target, high + 3 * span + next);
        }
    }
}

/* three twiddles, each one number for all lanes, and the doubles that they take */
enum { RECORD = 6 };
INLINE void load_record(split_t w[3], const double *tw)
{
    w[0] = load_number(tw);
    w[1] = load_number(tw + 2);
    w[2] = load_number(tw + 4);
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
                 size_t leg, char *work, char *out, size_t row, const double *tw,
                 ptrdiff_t ahead, int lead)
{
    first_stage(points, radix, 4, target, in, leg, work, 256, ahead, lead);
    last_stage(points, 4, work, out, row, 64, tw);
}

void zcp_long_first_32_bwd_avx2(const char *in, size_t leg, char *work, char *out, size_t row,
                                const double *tw, ptrdiff_t ahead, int lead)
{
    step(32, 8, NOWHERE, in, leg, work, out, row, tw, ahead, lead);
}

void zcp_long_first_32_l2_bwd_avx2(const char *in, size_t leg, char *work, char *out,
                                   size_t row, const double *tw, ptrdiff_t ahead, int lead)
{
    step(32, 8, TO_L2, in, leg, work, out, row, tw, ahead, lead);
}

void zcp_long_first_32_nta_bwd_avx2(const char *in, size_t leg, char *work, char *out,
                                    size_t row, const double *tw, ptrdiff_t ahead, int lead)
{
    step(32, 8, TO_L1, in, leg, work, out, row, tw, ahead, lead);
}
