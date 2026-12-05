/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/*!
 * @file race_timing.h
 * @brief The clock of every race and of the planner.
 *
 * vfft_now_ns() returns nanoseconds as a double, for measuring intervals only. On Windows it
 * reads QueryPerformanceCounter directly: some toolchains there have no clock_gettime, and
 * where MinGW has CLOCK_MONOTONIC it is this same counter. Elsewhere it is
 * clock_gettime(CLOCK_MONOTONIC). The median of a set of samples is in
 * common/support/race.h (vfft_race_median).
 */
#ifndef VFFT_SUPPORT_RACE_TIMING_H
#define VFFT_SUPPORT_RACE_TIMING_H

#ifdef _WIN32
#  ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#  endif
#  include <windows.h>
//! The monotonic clock, in nanoseconds.
static inline double vfft_now_ns(void)
{
    static LARGE_INTEGER freq = {0};
    if (!freq.QuadPart) QueryPerformanceFrequency(&freq);
    LARGE_INTEGER t; QueryPerformanceCounter(&t);
    return (double)t.QuadPart / (double)freq.QuadPart * 1e9;
}
#else
#  include <time.h>
//! The monotonic clock, in nanoseconds.
static inline double vfft_now_ns(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec * 1e9 + (double)t.tv_nsec;
}
#endif

#endif // VFFT_SUPPORT_RACE_TIMING_H
