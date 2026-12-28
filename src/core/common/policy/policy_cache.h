/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/*!
 * @file policy_cache.h
 * @brief Two tests of a working set against the cache sizes that the CPU reports. For both
 *        layouts.
 *
 * Why there are two functions, and not one and its negation. One test admits what fits in
 * the L2 cache; the other admits what does not fit in the last-level cache. They also differ
 * in what they answer when the size of the cache is not known, and each answer is the safe
 * one for its use. One shared function, negated for the second use, would get the unknown
 * case backwards.
 *
 * Both take the byte count already computed, as a long, which has 32 bits on Windows: a product
 * like (long)N1 * w * 16 wraps there from 2 GiB on. A caller that has the factors calls
 * vfft_policy_fits_l2_lanes (il/planning/policy_il.h), which forms the bytes in size_t. The
 * count must be positive: never a difference, and never a product that wrapped. It needs
 * cpu_cache.h in scope.
 */
#ifndef VFFT_POLICY_CACHE_H
#define VFFT_POLICY_CACHE_H


/*!
 * @brief Tells whether a working set fits in the L2 cache.
 *
 * It is used to make lists of candidate widths: a width whose working set fits is offered,
 * and the race still decides among those offered. When the size of L2 is not known, the
 * answer is no: a list that cannot measure the cache offers nothing, and its caller keeps
 * its fixed list. (vfft_cpu_l2_bytes falls back to a default size and does not return 0; the
 * rule is stated because it is the opposite of the rule below.)
 *
 * @param bytes  the working set, positive
 * @return 1 when it fits
 */
static inline int vfft_policy_fits_l2(long bytes)
{
    const long l2 = vfft_cpu_l2_bytes();
    return l2 > 0 && bytes <= l2;
}

/*!
 * @brief Tells whether a working set is larger than the last-level cache.
 *
 * It admits the super-band form of the four-step, which pays only where the plane does not
 * fit in the cache. When the CPU has no L3, the answer is yes: vfft_cpu_l3_bytes then
 * returns 0, "larger than L3" holds for every size, and the form is offered everywhere.
 * Written as the negation of vfft_policy_fits_l2, both parts would turn around, and a CPU
 * without L3 would lose the form.
 *
 * @param bytes  the working set, positive
 * @return 1 when it is larger, or when there is no L3
 */
static inline int vfft_policy_exceeds_l3(long bytes)
{
    const long l3 = vfft_cpu_l3_bytes();
    return l3 <= 0 || bytes > l3;
}

#endif // VFFT_POLICY_CACHE_H
