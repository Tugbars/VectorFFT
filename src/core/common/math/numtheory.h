/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/*!
 * @file numtheory.h
 * @brief The small integer helpers of the prime engines.
 * @verbatim
 *   vfft_is_prime(n)          trial division; n < 2 is not prime
 *   vfft_is_radix_smooth(n)   n has no prime factor other than the prime radices of the
 *                             library, 2, 3, 5, 7, 11, 13, 17 and 19 (the composite radices
 *                             are products of these); n < 1 is not
 *   vfft_powmod(b, e, m)      b^e mod m by squaring, in long long: m is below 2^31, so every
 *                             product fits
 *   vfft_primitive_root(N)    the smallest primitive root of a prime N: the least g with
 *                             g^((N-1)/p) != 1 (mod N) for every prime p that divides N - 1,
 *                             over the whole factorization of N - 1
 * @endverbatim
 * The test of vfft_primitive_root identifies a primitive root only when N is prime. For a
 * composite N the result means nothing: it may be 0, or a number that passes the test and
 * generates nothing. A caller checks vfft_is_prime first.
 */
#ifndef VFFT_COMMON_NUMTHEORY_H
#define VFFT_COMMON_NUMTHEORY_H

//! Tells whether n is prime.
static inline int vfft_is_prime(int n)
{
    if (n < 2) return 0;
    if ((n & 1) == 0) return n == 2;
    for (int p = 3; (long long)p * p <= n; p += 2)
        if (n % p == 0) return 0;
    return 1;
}

//! Tells whether n factors over the prime radices of the library.
static inline int vfft_is_radix_smooth(int n)
{
    static const int primes[] = {2, 3, 5, 7, 11, 13, 17, 19, 0};
    if (n < 1) return 0;
    for (const int *p = primes; *p; p++)
        while (n % *p == 0) n /= *p;
    return n == 1;
}

//! Returns b^e mod m.
static inline long long vfft_powmod(long long b, long long e, long long m)
{
    long long r = 1;
    b %= m;
    while (e > 0) {
        if (e & 1) r = r * b % m;
        b = b * b % m;
        e >>= 1;
    }
    return r;
}

//! Returns the smallest primitive root of the prime N.
static inline int vfft_primitive_root(int N)
{
    int f[16], nf = 0, r = N - 1;
    for (int p = 2; (long long)p * p <= r; p += (p == 2 ? 1 : 2))
        if (r % p == 0) {
            f[nf++] = p;
            while (r % p == 0) r /= p;
        }
    if (r > 1) f[nf++] = r;
    for (int g = 2; g < N; g++) {
        int ok = 1;
        for (int i = 0; i < nf && ok; i++)
            if (vfft_powmod(g, (N - 1) / f[i], N) == 1) ok = 0;
        if (ok) return g;
    }
    return 0; //! not reached for a prime N
}

#endif // VFFT_COMMON_NUMTHEORY_H
