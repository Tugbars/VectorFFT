/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* zcp_long_first_8_bwd_avx2_f32 - step A of pass 1 over a long transform, 8 points.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   A transform of N = n1 n2 points goes over the memory in two passes. Pass 1 takes the
 *   transforms of n1 = 512 points along the columns of the input. This step takes one of the 64
 *   groups into which these points fall, for 32 neighbouring columns: a DFT of 8 points for each.
 *   Step B, zcp_long_points64_plane, joins the groups.
 *   in holds 8 rows of 32 interleaved values, leg bytes apart. out takes the results in natural
 *   order: 8 rows, row bytes apart, of 4 lines.
 *   A line of 64 bytes holds the real parts of 8 values, then their imaginary parts, in the order
 *   0, 1, 4, 5, 2, 3, 6, 7. All strides and distances are in bytes.
 *   The backward transform is the forward one with the real and the imaginary parts exchanged at
 *   both ends. This kernel does it when it reads, step B of pass 2 when it writes the results.
 *   tw and work are not used.
 *   The three functions of the file differ in their prefetches. zcp_long_first_8_bwd_avx2_f32 has
 *   none and does not read ahead and lead. zcp_long_first_8_l2_bwd_avx2_f32 fetches into the L2,
 *   for each line that it reads, the one that stands ahead bytes further on.
 *   zcp_long_first_8_nta_bwd_avx2_f32 fetches into the L1, past the L2, the lines that the
 *   butterfly lead places further on will read: it belongs to the same group or, behind the last
 *   butterfly, to the group that starts ahead bytes from this one. lead is 1, because a group is
 *   one butterfly.
 *   Nothing has to be aligned; a line that starts at a multiple of 64 bytes is one access.
 *   The code consists of inline functions. The figures count each statement of them once.
 *
 * Figures, the functions of the file, each statement once
 *   register width         256 bits (ymm): 8 floats in a register, 16 registers
 *   arithmetic             24: 12 add/sub, 0 mul, 12 fused multiply-add, 0 sign flips
 *   shuffles               2
 *   loads / stores         2 / 2
 *   stack, compiler        not measured for this code
 *
 * Made by
 *   emit_zcp.exe --isa avx2_f32 --kernel zcp_long_first_8_bwd_avx2_f32
 */
#include <immintrin.h>
#include <stddef.h>
/* shuffles, those within the 16-byte lanes in the forms that run on two ports */
#define EVEN(a, b) _mm256_shuffle_ps(a, b, 0x88)
#define ODD(a, b) _mm256_shuffle_ps(a, b, 0xDD)
#define INLINE static inline __attribute__((always_inline))
/* one, by reference: a multiply-add by it stays one */
extern const float zcp_one_avx2_f32[8];
#define K_one (*(const __m256 *)zcp_one_avx2_f32)
static const __m256 K_sqrt_half = { 0.70710678f, 0.70710678f, 0.70710678f, 0.70710678f, 0.70710678f, 0.70710678f, 0.70710678f, 0.70710678f };

/* 8 complex numbers */
typedef struct
{
    __m256 re, im;
} split_t;

INLINE void store_line(void *p, split_t a)
{
    _mm256_storeu_ps((float *)p, a.re);
    _mm256_storeu_ps((float *)p + 8, a.im);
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

/* a + b as a multiply-add by one */
INLINE split_t add_fused(split_t a, split_t b)
{
    const __m256 one = K_one;
    const split_t c = { _mm256_fmadd_ps(b.re, one, a.re), _mm256_fmadd_ps(b.im, one, a.im) };
    return c;
}

/* a - b as a multiply-add by one */
INLINE split_t subtract_fused(split_t a, split_t b)
{
    const __m256 one = K_one;
    const split_t c = { _mm256_fnmadd_ps(b.re, one, a.re), _mm256_fnmadd_ps(b.im, one, a.im) };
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

/* 8 interleaved numbers of the input, their real and imaginary parts exchanged */
INLINE split_t load_input(const char *p)
{
    const __m256 a = _mm256_loadu_ps((const float *)p);
    const __m256 b = _mm256_loadu_ps((const float *)(p + 32));
    const split_t c = { ODD(a, b), EVEN(a, b) };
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

INLINE void step(const int points, const int radix, const int target, const char *in,
                 size_t leg, char *work, char *out, size_t row, const float *tw,
                 ptrdiff_t ahead, int lead)
{
    (void)work;
    (void)tw;
    first_stage(points, radix, 4, target, in, leg, out, row, ahead, lead);
}

void zcp_long_first_8_bwd_avx2_f32(const char *in, size_t leg, char *work, char *out,
                                   size_t row, const float *tw, ptrdiff_t ahead, int lead)
{
    step(8, 8, NOWHERE, in, leg, work, out, row, tw, ahead, lead);
}

void zcp_long_first_8_l2_bwd_avx2_f32(const char *in, size_t leg, char *work, char *out,
                                      size_t row, const float *tw, ptrdiff_t ahead, int lead)
{
    step(8, 8, TO_L2, in, leg, work, out, row, tw, ahead, lead);
}

void zcp_long_first_8_nta_bwd_avx2_f32(const char *in, size_t leg, char *work, char *out,
                                       size_t row, const float *tw, ptrdiff_t ahead, int lead)
{
    step(8, 8, TO_L1, in, leg, work, out, row, tw, ahead, lead);
}
