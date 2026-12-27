/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* zcv_long_second_32_v2_avx2_f32 - step A of pass 2 over long transforms side by side, 32 points,
 * 16 transforms at one time.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   K transforms of N = n1 n2 points, side by side, go over the memory in two passes. Pass 2
 *   takes the values that pass 1 has left in the middle plane, multiplies those of k1 < n1 at j <
 *   n2 by W_N^(k1*j), and takes the transforms of n2 = 2048 points along j. This step takes 4 of
 *   the 64 groups into which these points fall, for one k1 and 16 of the K transforms: the DFT
 *   over a < 32 of the points j = 4 quad + r + 64 a, for r = 0 .. 3. Step B,
 *   zcp_long_points64_out, joins the groups.
 *   The point of r and a is 2 lines of the middle plane, at in + point[r] + a leg. out takes the
 *   results in natural order: 32 rows, row bytes apart. A row has 2 lines for each r, group bytes
 *   apart.
 *   A line of 64 bytes holds the real parts of 8 transforms, then their imaginary parts, in the
 *   order 0, 1, 4, 5, 2, 3, 6, 7. All strides and distances are in bytes.
 *   tw holds the twiddles of k1, W_n = exp(-2 pi i / n). A number serves all transforms:
 *     16 numbers       W_N^(4 k1 q)                q = 0 .. 15; the kernel reads number quad
 *      8 lines         W_N^(k1 (r + 256 m))        m = 0 .. 7, each with r = 0, 1, 2, 3
 *      8 x 3 numbers   W_(32 n1)^(h (k1 + n1 d))   d = 0 .. 7, for each the h = 1, 2, 3
 *   work has 16384 bytes, for the values between the stages; temp has 512 bytes, for the twiddles
 *   of the first stage.
 *   The backward transform is the forward one with the real and the imaginary parts exchanged at
 *   both ends, so the steps between the ends serve both directions. This is one of them.
 *   The three functions of the file differ in their prefetches. zcv_long_second_32_v2_avx2_f32
 *   has none and does not read ahead and lead. zcv_long_second_32_v2_l2_avx2_f32 fetches into the
 *   L2, for each line that it reads, the one that stands ahead bytes further on.
 *   zcv_long_second_32_v2_nta_avx2_f32 fetches into the L1, past the L2, the lines that the
 *   butterfly lead places further on will read: it belongs to the same group or, behind the last
 *   butterfly, to the group that starts ahead bytes from this one. lead is 1 .. 4, the number of
 *   butterflies in a group.
 *   Nothing has to be aligned; a line that starts at a multiple of 64 bytes is one access.
 *   The code consists of inline functions. The figures count each statement of them once.
 *
 * Figures, the functions of the file, each statement once
 *   register width         256 bits (ymm): 8 floats in a register, 16 registers
 *   arithmetic             38: 20 add/sub, 2 mul, 16 fused multiply-add, 0 sign flips
 *   shuffles               0
 *   loads / stores         2 / 2, and 4 broadcasts of a scalar
 *   stack, compiler        not measured for this code
 *
 * Made by
 *   emit_zcp.exe --isa avx2_f32 --kernel zcv_long_second_32_v2_avx2_f32
 */
#include <immintrin.h>
#include <stddef.h>
#define INLINE static inline __attribute__((always_inline))
static const __m256 K_sqrt_half = { 0.70710678f, 0.70710678f, 0.70710678f, 0.70710678f, 0.70710678f, 0.70710678f, 0.70710678f, 0.70710678f };
static const __m256 K_two = { 2.0f, 2.0f, 2.0f, 2.0f, 2.0f, 2.0f, 2.0f, 2.0f };

/* 8 complex numbers */
typedef struct
{
    __m256 re, im;
} split_t;

/* a line: 8 real parts, then the 8 imaginary parts */
INLINE split_t load_line(const void *p)
{
    const split_t a = { _mm256_loadu_ps((const float *)p), _mm256_loadu_ps((const float *)p + 8) };
    return a;
}

INLINE void store_line(void *p, split_t a)
{
    _mm256_storeu_ps((float *)p, a.re);
    _mm256_storeu_ps((float *)p + 8, a.im);
}

/* one complex number, in all lanes */
INLINE split_t load_number(const float *p)
{
    const split_t a = { _mm256_broadcast_ss(p), _mm256_broadcast_ss(p + 1) };
    return a;
}

INLINE split_t add(split_t a, split_t b)
{
    const split_t c = { _mm256_add_ps(a.re, b.re), _mm256_add_ps(a.im, b.im) };
    return c;
}

INLINE split_t subtract(split_t a, split_t b)
{
    const split_t c = { _mm256_sub_ps(a.re, b.re), _mm256_sub_ps(a.im, b.im) };
    return c;
}

/* w x */
INLINE split_t multiply(split_t x, split_t w)
{
    const split_t c = { _mm256_fnmadd_ps(x.im, w.im, _mm256_mul_ps(x.re, w.re)),
                        _mm256_fmadd_ps(x.re, w.im, _mm256_mul_ps(x.im, w.re)) };
    return c;
}

/* u + w x */
INLINE split_t multiply_add(split_t u, split_t x, split_t w)
{
    const split_t c = { _mm256_fnmadd_ps(x.im, w.im, _mm256_fmadd_ps(x.re, w.re, u.re)),
                        _mm256_fmadd_ps(x.re, w.im, _mm256_fmadd_ps(x.im, w.re, u.im)) };
    return c;
}

/* 2 u - sum: this is u - w x where sum is u + w x */
INLINE split_t other_sign(split_t u, split_t sum)
{
    const split_t c = { _mm256_fmsub_ps(K_two, u.re, sum.re),
                        _mm256_fmsub_ps(K_two, u.im, sum.im) };
    return c;
}

/* a - i b */
INLINE split_t subtract_i(split_t a, split_t b)
{
    const split_t c = { _mm256_add_ps(a.re, b.im), _mm256_sub_ps(a.im, b.re) };
    return c;
}

/* a + i b */
INLINE split_t add_i(split_t a, split_t b)
{
    const split_t c = { _mm256_sub_ps(a.re, b.im), _mm256_add_ps(a.im, b.re) };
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
    y[0].im = _mm256_add_ps(a.im, p.im);
    y[2].im = _mm256_sub_ps(a.im, p.im);
    y[0].re = _mm256_add_ps(a.re, p.re);
    y[2].re = _mm256_sub_ps(a.re, p.re);
    /* b - i q and b + i q */
    y[1].re = _mm256_add_ps(b.re, q.im);
    y[3].re = _mm256_sub_ps(b.re, q.im);
    y[1].im = _mm256_sub_ps(b.im, q.re);
    y[3].im = _mm256_add_ps(b.im, q.re);
}

/* a butterfly of radix 8 from the transforms of its even and of its odd legs */
INLINE void radix8_from_halves(split_t y[8], const split_t even[4], const split_t odd[4])
{
    y[0] = add(even[0], odd[0]);
    y[4] = subtract(even[0], odd[0]);
    y[2] = subtract_i(even[2], odd[2]);
    y[6] = add_i(even[2], odd[2]);
    {
        const __m256 sum = _mm256_add_ps(odd[1].re, odd[1].im);
        const __m256 difference = _mm256_sub_ps(odd[1].im, odd[1].re);
        y[1].re = _mm256_fmadd_ps(K_sqrt_half, sum, even[1].re);
        y[1].im = _mm256_fmadd_ps(K_sqrt_half, difference, even[1].im);
        y[5].re = _mm256_fnmadd_ps(K_sqrt_half, sum, even[1].re);
        y[5].im = _mm256_fnmadd_ps(K_sqrt_half, difference, even[1].im);
    }
    {
        const __m256 sum = _mm256_add_ps(odd[3].re, odd[3].im);
        const __m256 difference = _mm256_sub_ps(odd[3].im, odd[3].re);
        y[3].re = _mm256_fmadd_ps(K_sqrt_half, difference, even[3].re);
        y[3].im = _mm256_fnmadd_ps(K_sqrt_half, sum, even[3].im);
        y[7].re = _mm256_fnmadd_ps(K_sqrt_half, difference, even[3].re);
        y[7].im = _mm256_fmadd_ps(K_sqrt_half, sum, even[3].im);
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

/* lane r of a line, in all lanes */
INLINE split_t load_lane(const char *p, const int r)
{
    const split_t a = { _mm256_broadcast_ss((const float *)p + r),
                        _mm256_broadcast_ss((const float *)(p + 32) + r) };
    return a;
}

/* The first stage, butterflies of radix 8. temp takes its twiddles: those of the legs,
 * multiplied by the one that depends on the group. */
INLINE void first_stage(const int points, const int radix, const int side, const int target,
                        const char *in, const ptrdiff_t leg, const ptrdiff_t *point,
                        const float *of_group, const float *of_leg, char *out, const size_t row,
                        const size_t group, char *temp, const ptrdiff_t ahead, const int lead)
{
    const int butterflies = points / radix;
    const ptrdiff_t span = (ptrdiff_t)butterflies * leg; /* from a leg of a butterfly to the next */
    {
        const split_t g = load_number(of_group);
        for (int h = 0; h < radix; h++)
            store_line(temp + 64 * h, multiply(load_line(of_leg + 16 * h), g));
    }
    for (int b = 0; b < butterflies; b++) {
        const ptrdiff_t next = distance(target, b, butterflies, leg, ahead, lead);
        for (int r = 0; r < 4; r++) {
            const char *x = in + (ptrdiff_t)b * leg + point[r];
            char *y = out + (size_t)(radix * b) * row + (size_t)r * group;
            for (int l = 0; l < side; l++) {
                const char *x0 = x + 64 * l, *x4 = x + 4 * span + 64 * l;
                split_t even[4], odd[4], z[8];
                radix4_twiddled(even, multiply(load_line(x0), load_lane(temp, r)),
                                load_line(x0 + 2 * span), load_line(x4), load_line(x4 + 2 * span),
                                load_lane(temp + 128, r), load_lane(temp + 256, r),
                                load_lane(temp + 384, r));
                radix4_twiddled(odd, multiply(load_line(x0 + span), load_lane(temp + 64, r)),
                                load_line(x0 + 3 * span), load_line(x4 + span),
                                load_line(x4 + 3 * span), load_lane(temp + 192, r),
                                load_lane(temp + 320, r), load_lane(temp + 448, r));
                radix8_from_halves(z, even, odd);
                for (int k = 0; k < 8; k++) store_line(y + (size_t)k * row + 64 * l, z[k]);
                prefetch(target, x0 + next);
                prefetch(target, x0 + span + next);
                prefetch(target, x0 + 2 * span + next);
                prefetch(target, x0 + 3 * span + next);
                prefetch(target, x4 + next);
                prefetch(target, x4 + span + next);
                prefetch(target, x4 + 2 * span + next);
                prefetch(target, x4 + 3 * span + next);
            }
        }
    }
}

/* three twiddles, each one number for all lanes, and the floats that they take */
enum { RECORD = 6 };
INLINE void load_record(split_t w[3], const float *tw)
{
    w[0] = load_number(tw);
    w[1] = load_number(tw + 2);
    w[2] = load_number(tw + 4);
}

/* The last stage: out of work into the buffer. A row holds 4 points with `side` lines each;
 * in the buffer the points stand `group` bytes apart. Leg h of butterfly k stands in the row
 * k + h points / 4 or, after a middle stage, in the row 16 k1 + k0 + 4 h with k = k0 + 4 k1. */
INLINE void last_stage(const int points, const int side, const char *work, char *out,
                       const size_t row, const size_t group, const float *tw)
{
    const int butterflies = points / 4;
    const size_t from = (size_t)side * 256, leg = (size_t)(points == 64 ? 4 : butterflies) * from;
    for (int k = 0; k < butterflies; k++, tw += RECORD) {
        const char *x = work + (size_t)(points == 64 ? (k >> 2) * 16 + (k & 3) : k) * from;
        char *y0 = out + (size_t)k * row, *y1 = y0 + (size_t)butterflies * row;
        char *y2 = y1 + (size_t)butterflies * row, *y3 = y2 + (size_t)butterflies * row;
        split_t w[3], z[4];
        load_record(w, tw);
        for (int r = 0; r < 4; r++, y0 += group, y1 += group, y2 += group, y3 += group)
            for (int l = 0; l < side; l++, x += 64) {
                radix4_twiddled(z, load_line(x), load_line(x + leg), load_line(x + 2 * leg),
                                load_line(x + 3 * leg), w[0], w[1], w[2]);
                store_line(y0 + 64 * l, z[0]);
                store_line(y1 + 64 * l, z[1]);
                store_line(y2 + 64 * l, z[2]);
                store_line(y3 + 64 * l, z[3]);
            }
    }
}

INLINE void step(const int points, const int radix, const int side, const int target,
                 const char *in, ptrdiff_t leg, const ptrdiff_t *point, const float *tw,
                 int quad, char *work, char *out, size_t row, size_t group, char *temp,
                 ptrdiff_t ahead, int lead)
{
    const float *of_group = tw + 2 * quad, *of_leg = tw + 32;
    const float *later = of_leg + 16 * radix;
    first_stage(points, radix, side, target, in, leg, point, of_group, of_leg, work,
                (size_t)side * 256, (size_t)side * 64, temp, ahead, lead);
    last_stage(points, side, work, out, row, group, later);
}

void zcv_long_second_32_v2_avx2_f32(const char *in, ptrdiff_t leg, const ptrdiff_t *point,
                                    const float *tw, int quad, char *work, char *out,
                                    size_t row, size_t group, char *temp, ptrdiff_t ahead,
                                    int lead)
{
    step(32, 8, 2, NOWHERE, in, leg, point, tw, quad, work, out, row, group, temp, ahead, lead);
}

void zcv_long_second_32_v2_l2_avx2_f32(const char *in, ptrdiff_t leg, const ptrdiff_t *point,
                                       const float *tw, int quad, char *work, char *out,
                                       size_t row, size_t group, char *temp, ptrdiff_t ahead,
                                       int lead)
{
    step(32, 8, 2, TO_L2, in, leg, point, tw, quad, work, out, row, group, temp, ahead, lead);
}

void zcv_long_second_32_v2_nta_avx2_f32(const char *in, ptrdiff_t leg, const ptrdiff_t *point,
                                        const float *tw, int quad, char *work, char *out,
                                        size_t row, size_t group, char *temp, ptrdiff_t ahead,
                                        int lead)
{
    step(32, 8, 2, TO_L1, in, leg, point, tw, quad, work, out, row, group, temp, ahead, lead);
}
