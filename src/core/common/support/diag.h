/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/*!
 * @file diag.h
 * @brief How the library says why it refuses: the reason of a refusal, kept for the caller.
 *
 * Why a refusal always carries a reason. A request or a call that the library does not serve
 * is never answered by a bare NULL, and never by quietly doing something else. Whoever
 * refuses calls _vfft_warn with one line that says what is wrong and what to do about it.
 * The line goes into a buffer of the calling thread, which vfft_error() returns. It is
 * printed to stderr only when the caller asked for that: VFFT_FLAG_VERBOSE for one create,
 * the environment variable VFFT_VERBOSE for the process. A library that printed on its own
 * would write into the output of programs that never asked for it.
 *
 * It needs only libc and the public header, so any file may refuse without including vfft.c.
 *
 * In every variadic function of the library, `const char *fmt` stays the first parameter: on
 * MinGW, a struct passed by value before the `...` miscompiles va_start at -O3 with AVX2.
 */
#ifndef VFFT_SUPPORT_DIAG_H
#define VFFT_SUPPORT_DIAG_H

#include <stdarg.h>
#include <stdio.h>

#include "vfft.h" // the transform values that _vfft_tname names

#include <stdlib.h>
#include <string.h>
#if defined(_MSC_VER)
#define VFFT_TLS __declspec(thread)
#else
#define VFFT_TLS __thread
#endif
//! The size of the buffer that holds the reason of a refusal.
#define VFFT_ERR_CAP 512
#include "common/support/cpu_check.h" // the CPU check that the public functions make first
#ifdef VFFT_FLOAT
/*! The float library writes its refusals into the buffer of the double library, so that one
 *  vfft_error() serves both precisions (vfft_api.h defines the accessor). */
char *_vfft_err_shared(void);
#define _vfft_err_buf (_vfft_err_shared())
#else
//! The reason of the last refusal on this thread; vfft_error() returns it.
static VFFT_TLS char _vfft_err_buf[VFFT_ERR_CAP];
#endif
//! 1 while a create with VFFT_FLAG_VERBOSE runs on this thread: its reasons are printed.
static VFFT_TLS int _vfft_verbose_tls = 0;
/*! The count of the reasons given so far, by any thread. An execute must know whether its
 *  call was refused, and the refusal may happen deep below it. So every reason takes the next
 *  number of this counter, and its thread remembers the number (_vfft_warn_mine). An execute
 *  reads the counter before and after its call (_vfft_warned_since). A call that ran reads
 *  one global twice and no thread-local variable: MinGW's GCC reaches a thread-local through
 *  a function call, which would cost a short transform several nanoseconds on every execute. */
static unsigned long long _vfft_warn_seq = 0;
//! The number of the last reason that this thread gave.
static VFFT_TLS unsigned long long _vfft_warn_mine = 0;
//! The counter's value now.
static inline unsigned long long _vfft_warn_now(void) { return __atomic_load_n(&_vfft_warn_seq, __ATOMIC_RELAXED); }
/*!
 * @brief Tells whether this thread gave a reason since a reading of the counter.
 *
 * The counter alone does not answer that: a refusal on another thread moves it too. This
 * thread's own number settles it. One thread's reads and writes of one atomic keep their
 * order, so a reason that this thread gave after the reading has a number above it.
 *
 * @param t  a value of _vfft_warn_now(), read on this thread before the call
 * @return 1 when this thread recorded a reason after t
 */
static inline int _vfft_warned_since(unsigned long long t)
{
    return _vfft_warn_now() != t && _vfft_warn_mine > t;
}
//! 1 when the environment variable VFFT_VERBOSE asks for every reason to be printed.
static int _vfft_verbose_env(void)
{
    static int v = -1; //! read once; two threads that read it first write the same value
    if (v < 0)
    {
        const char *e = getenv("VFFT_VERBOSE");
        v = (e && *e && strcmp(e, "0") != 0) ? 1 : 0;
    }
    return v;
}
/*!
 * @brief Records the reason of a refusal.
 *
 * It writes the text into the thread's buffer, in place of the reason before it, and counts
 * it, so that an execute can tell that its call was refused. It prints the text only when
 * the caller asked for that. It never ends the program and returns no status: the function
 * that refuses returns NULL or its error value itself.
 *
 * @param fmt  a printf format, followed by its arguments
 */
static void _vfft_warn(const char *fmt, ...)
{
    va_list ap;
    _vfft_warn_mine = __atomic_add_fetch(&_vfft_warn_seq, 1, __ATOMIC_RELAXED);
    va_start(ap, fmt);
    vsnprintf(_vfft_err_buf, VFFT_ERR_CAP, fmt, ap);
    va_end(ap);
    if (_vfft_verbose_tls || _vfft_verbose_env())
    {
        fprintf(stderr, "vfft: %s\n", _vfft_err_buf);
        fflush(stderr);
    }
}

//! The name of a transform, for a message.
static const char *_vfft_tname(int t)
{
    switch (t)
    {
    case VFFT_C2C:
        return "C2C";
    case VFFT_R2C:
        return "R2C";
    case VFFT_C2R:
        return "C2R";
    case VFFT_DCT1:
        return "DCT1";
    case VFFT_DCT2:
        return "DCT2";
    case VFFT_DCT3:
        return "DCT3";
    case VFFT_DCT4:
        return "DCT4";
    case VFFT_DST1:
        return "DST1";
    case VFFT_DST2:
        return "DST2";
    case VFFT_DST3:
        return "DST3";
    case VFFT_DST4:
        return "DST4";
    case VFFT_DHT:
        return "DHT";
    default:
        return "?";
    }
}

#endif // VFFT_SUPPORT_DIAG_H
