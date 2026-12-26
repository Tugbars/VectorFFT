/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* zcp_long_points64_out_stream_bwd_avx2 - step B of pass 2 over a long transform, 64 points, to
 * the output.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   A transform of N = n1 n2 points goes over the memory in two passes, each a transform of 64 A
 *   points along the columns. Step A of pass 2 has taken the DFTs of A points in each of the 64
 *   groups into which the points of a column fall. This step joins the groups for one of the A
 *   results, ka, and for 16 columns: a DFT of 64 points for each, with the twiddles
 *   W_(64*A)^(g*ka) of the groups g.
 *   in holds the 64 groups, group bytes apart, of 4 lines each. Result i goes to out + place[i]:
 *   16 interleaved values one after the other. In the whole pass it is number ka + A i.
 *   A line of 64 bytes holds the real parts of 4 values, then their imaginary parts, in the order
 *   0, 2, 1, 3. All strides and distances are in bytes.
 *   tw holds the twiddles of ka, W_n = exp(-2 pi i / n). A number serves all columns:
 *      1 x 3 numbers   W_(4 A)^(h ka)            the h = 1, 2, 3
 *      4 x 3 numbers   W_(16 A)^(h (ka + A k))   k = 0 .. 3, for each the h = 1, 2, 3
 *     16 x 3 numbers   W_(64 A)^(h (ka + A k))   k = 0 .. 15, for each the h = 1, 2, 3
 *   work has 16384 bytes, for the values between the stages.
 *   The results are written past the caches, with non-temporal stores. Every line that is written
 *   must start at a multiple of 32 bytes; at a multiple of 64 the stores fill it whole, and only
 *   then do they save the read of the line. The caller has to put an sfence before another thread
 *   reads the results.
 *   The backward transform is the forward one with the real and the imaginary parts exchanged at
 *   both ends. Step A of pass 1 does it when it reads, this kernel when it writes the results.
 *   The code consists of inline functions. The figures count each statement of them once.
 *
 * Figures, the functions of the file, each statement once
 *   register width         256 bits (ymm): 4 doubles in a register, 16 registers
 *   arithmetic             18: 8 add/sub, 2 mul, 8 fused multiply-add, 0 sign flips
 *   shuffles               2
 *   loads / stores         2 / 6, and 2 broadcasts of a scalar
 *   stack, GCC 16.2 -O3    0 stores, 0 reads (whole function, widest registers)
 *
 * Made by
 *   emit_zcp.exe --isa avx2 --kernel zcp_long_points64_out_stream_bwd_avx2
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

/* three twiddles, each one number for all lanes, and the doubles that they take */
enum { RECORD = 6 };
INLINE void load_record(split_t w[3], const double *tw)
{
    w[0] = load_number(tw);
    w[1] = load_number(tw + 2);
    w[2] = load_number(tw + 4);
}

/* 4 results as interleaved numbers, into the caches or past them. Their real and imaginary parts
 * are exchanged */
INLINE void write_line(const int stored, char *p, split_t y)
{
    const __m256d a = UNLO(y.im, y.re), b = UNHI(y.im, y.re);
    if (stored) {
        _mm256_storeu_pd((double *)p, a);
        _mm256_storeu_pd((double *)(p + 32), b);
    } else {
        _mm256_stream_pd((double *)p, a);
        _mm256_stream_pd((double *)(p + 32), b);
    }
}

/* the first stage: out of the buffer, 16 butterflies of radix 4 */
INLINE void first_stage(const int lines, const char *in, const size_t group, char *work,
                        const double *tw)
{
    const size_t row = (size_t)lines * 64;
    const char *x0 = in, *x1 = in + 16 * group, *x2 = x1 + 16 * group, *x3 = x2 + 16 * group;
    char *y = work;
    split_t w[3], z[4];
    load_record(w, tw);
    for (int j = 0; j < 16; j++, x0 += group, x1 += group, x2 += group, x3 += group, y += 4 * row)
        for (int l = 0; l < lines; l++) {
            radix4_twiddled(z, load_line(x0 + 64 * l), load_line(x1 + 64 * l),
                            load_line(x2 + 64 * l), load_line(x3 + 64 * l), w[0], w[1], w[2]);
            store_line(y + 64 * l, z[0]);
            store_line(y + row + 64 * l, z[1]);
            store_line(y + 2 * row + 64 * l, z[2]);
            store_line(y + 3 * row + 64 * l, z[3]);
        }
}

/* A butterfly of the last stage. The first `stored` of its 4 results are written with ordinary
 * stores, the others past the caches. */
INLINE void last_butterfly(const int lines, const int stored, const char *x, const split_t w[3],
                           char *y0, char *y1, char *y2, char *y3, const ptrdiff_t line)
{
    const size_t row = (size_t)lines * 64;
    split_t z[4];
    for (int l = 0; l < lines; l++, x += 64) {
        radix4_twiddled(z, load_line(x), load_line(x + 4 * row), load_line(x + 8 * row),
                        load_line(x + 12 * row), w[0], w[1], w[2]);
        write_line(stored > 0, y0, z[0]);
        write_line(stored > 1, y1, z[1]);
        write_line(stored > 2, y2, z[2]);
        write_line(stored > 3, y3, z[3]);
        y0 += line;
        y1 += line;
        y2 += line;
        y3 += line;
    }
}

/* The middle one of three stages of radix 4, in place: the rows 4 j + 16 h + k, h = 0 .. 3,
 * under the twiddles of k. */
INLINE void middle_stage(const int lines, char *work, const double *tw)
{
    const size_t row = (size_t)lines * 64;
    for (int k = 0; k < 4; k++, tw += RECORD) {
        split_t w[3], z[4];
        load_record(w, tw);
        for (int j = 0; j < 4; j++) {
            char *x = work + (size_t)(4 * j + k) * row;
            for (int l = 0; l < lines; l++, x += 64) {
                radix4_twiddled(z, load_line(x), load_line(x + 16 * row), load_line(x + 32 * row),
                                load_line(x + 48 * row), w[0], w[1], w[2]);
                store_line(x, z[0]);
                store_line(x + 16 * row, z[1]);
                store_line(x + 32 * row, z[2]);
                store_line(x + 48 * row, z[3]);
            }
        }
    }
}

/* the last stage: 16 butterflies of radix 4; result i goes to out + place[i] */
INLINE void last_stage(const int lines, const char *work, const double *tw, char *out,
                       const ptrdiff_t *place)
{
    const size_t row = (size_t)lines * 64;
    for (int k = 0; k < 16; k++, tw += RECORD) {
        const char *x = work + (size_t)((k >> 2) * 16 + (k & 3)) * row;
        char *y0 = out + place[k], *y1 = out + place[k + 16];
        char *y2 = out + place[k + 32], *y3 = out + place[k + 48];
        split_t w[3];
        load_record(w, tw);
        last_butterfly(lines, 0, x, w, y0, y1, y2, y3, 64);
    }
}

void zcp_long_points64_out_stream_bwd_avx2(const char *in, size_t group, const double *tw,
                                           char *work, char *out, const ptrdiff_t *place)
{
    first_stage(4, in, group, work, tw);
    middle_stage(4, work, tw + 6);
    last_stage(4, work, tw + 30, out, place);
}
