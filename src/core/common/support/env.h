/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/*!
 * @file env.h
 * @brief The run-time environment: denormal numbers, the version, a line of information
 *        about the build and the CPU, and pinning a thread to a CPU.
 */
#ifndef VFFT_COMMON_ENV_H
#define VFFT_COMMON_ENV_H

/* How a thread uses it:
 *
 *   vfft_env_init();                          once for each thread: FTZ and DAZ
 *   double *re = vfft_aligned_alloc(bytes);
 *   ...
 *   vfft_aligned_free(re);
 */

/* CPUID, for the CPU name that vfft_print_info prints, is spelled differently by the
 * toolchains, and the spellings collide:
 *
 *   MSVC, ICX   <intrin.h> declares __cpuid and __cpuidex as functions that take an array
 *               of four ints
 *   MinGW GCC   <cpuid.h> defines __cpuid and __cpuid_count as macros of five arguments
 *               that write four separate variables
 *
 * From GCC 15.2 on, <immintrin.h> includes <cpuid.h>, so an <intrin.h> after it fails
 * ("macro '__cpuid' requires 5 arguments"), depending on nothing but the order of the
 * includes; an #undef of __cpuid does not help. So each toolchain takes its own header and
 * never both: the GCC family <cpuid.h>, MSVC and ICX <intrin.h>. _VFFT_CPUIDEX hides the
 * difference between the two. */
#if defined(_WIN32)
  #if defined(__GNUC__) && !defined(__INTEL_LLVM_COMPILER) && !defined(_MSC_VER)
    #include <cpuid.h>
    /* __cpuid_count is the __cpuidex of <cpuid.h>: the same leaf and subleaf, with the four
     * output registers as separate variables in the place of an array. */
    #define _VFFT_CPUIDEX(regs, leaf, sub) \
        __cpuid_count((leaf), (sub), (regs)[0], (regs)[1], (regs)[2], (regs)[3])
  #else
    #include <intrin.h>
    #define _VFFT_CPUIDEX(regs, leaf, sub) \
        __cpuidex((int *)(regs), (leaf), (sub))
  #endif
#endif

/* For MSVC. The kernels and the library write __restrict__ and target attributes, as GCC,
 * Clang and ICX take them; MSVC takes neither. With these definitions the same source
 * builds with cl.exe too. */
#if defined(_MSC_VER) && !defined(__clang__) && !defined(__INTEL_LLVM_COMPILER)
  #ifndef __restrict__
    #define __restrict__ __restrict
  #endif
  #ifndef __attribute__
    #define __attribute__(x) //!< nothing: MSVC takes /arch:AVX2 for the whole build
  #endif
#endif

#if defined(__linux__) && !defined(_GNU_SOURCE)
  #define _GNU_SOURCE 1 //!< guarded: the including program may define it already
#endif

#include <stdlib.h>
#include <stdio.h>
#include <string.h>
#include <immintrin.h>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#elif defined(__linux__)
#include <pthread.h>
#include <sched.h>
#include <unistd.h>
#include <sys/mman.h>
#include <stdint.h>
#endif

#ifndef _WIN32
#include <stdint.h> // uintptr_t
#endif

/*!
 * @brief Turns on flush-to-zero and denormals-are-zero for the calling thread.
 *
 * Arithmetic on denormal numbers is 50 to 100 times slower on x86, where each such
 * operation takes a microcode assist. In an FFT they come from inputs near zero, from
 * products with twiddles that underflow, and from the scaling of an inverse. FTZ makes a
 * denormal result zero, and DAZ reads a denormal input as zero. Both are safe for an FFT:
 * such values are below the noise of any real signal. The control register belongs to a
 * thread, so each thread calls this.
 *
 * @return the former value of the register, for vfft_env_restore
 */
static inline unsigned int vfft_env_init(void)
{
    unsigned int old_mxcsr = _mm_getcsr();
    //! FTZ is bit 15 (0x8000), DAZ is bit 6 (0x0040).
    _mm_setcsr(old_mxcsr | 0x8040);
    return old_mxcsr;
}

//! Restores the control register to the value that vfft_env_init returned.
static inline void vfft_env_restore(unsigned int saved_mxcsr)
{
    _mm_setcsr(saved_mxcsr);
}

/* Aligned memory: vfft_aligned_alloc and vfft_aligned_free (common/support/zalloc.h).
 * Memory on 2 MB pages for large planes: common/support/hugepage.h; nothing in the library
 * uses it yet. */
#include "common/support/zalloc.h" // vfft_aligned_alloc, vfft_aligned_free


/* The release: one number for the library, for its CMake package (project() in
 * CMakeLists.txt) and for the guides. */
#define VFFT_VERSION_MAJOR 0
#define VFFT_VERSION_MINOR 95
#define VFFT_VERSION_PATCH 0
#define VFFT_VERSION_STRING "0.95.0"

#include "build_isa.h" // VFFT_ISA_NAME: the instruction set of the build

//! 0 for silent; vfft_set_verbose sets it.
static int _vfft_verbose = 0;

static inline void vfft_set_verbose(int level)
{
    _vfft_verbose = level;
}

static inline int vfft_get_verbose(void)
{
    return _vfft_verbose;
}

/*! Prints the version, the instruction set, the name of the CPU and the state of FTZ and DAZ
 *  to stderr, when verbose. */
static inline void vfft_print_info(void)
{
    if (!_vfft_verbose)
        return;
    fprintf(stderr, "[VectorFFT] version %s  ISA: %s  sizeof(double)=%zu\n",
            VFFT_VERSION_STRING, VFFT_ISA_NAME, sizeof(double));
#if defined(_WIN32)
    {
        int cpuinfo[4] = {0};
        char brand[49] = {0};
        (void)cpuinfo;
        _VFFT_CPUIDEX((int *)&brand[0], 0x80000002, 0);
        _VFFT_CPUIDEX((int *)&brand[16], 0x80000003, 0);
        _VFFT_CPUIDEX((int *)&brand[32], 0x80000004, 0);
        fprintf(stderr, "[VectorFFT] CPU: %s\n", brand);
    }
#elif defined(__linux__)
    {
        FILE *f = fopen("/proc/cpuinfo", "r");
        if (f)
        {
            char line[256];
            while (fgets(line, sizeof(line), f))
            {
                if (strncmp(line, "model name", 10) == 0)
                {
                    char *p = strchr(line, ':');
                    if (p)
                        fprintf(stderr, "[VectorFFT] CPU:%s", p + 1);
                    break;
                }
            }
            fclose(f);
        }
    }
#endif
    fprintf(stderr, "[VectorFFT] FTZ+DAZ: %s\n",
            (_mm_getcsr() & 0x8040) == 0x8040 ? "enabled" : "disabled");
}


/* Pinning a thread to a CPU. The operating system does not move a pinned thread. A move
 * loses the contents of the L1 and L2 caches, and on a hybrid CPU it can land on an
 * efficiency core. For a measurement, pin to a performance core: on a hybrid CPU the moves
 * are the largest source of difference from run to run. */

//! Pins the calling thread to the logical CPU core_id (from 0). Returns 0, or -1 on failure.
static inline int vfft_pin_thread(int core_id)
{
    if (core_id < 0)
        return -1;
#if defined(_WIN32)
    DWORD_PTR mask = (DWORD_PTR)1 << core_id;
    return SetThreadAffinityMask(GetCurrentThread(), mask) ? 0 : -1;
#elif defined(__linux__)
    cpu_set_t cpuset;
    CPU_ZERO(&cpuset);
    CPU_SET(core_id, &cpuset);
    return pthread_setaffinity_np(pthread_self(), sizeof(cpuset), &cpuset) == 0 ? 0 : -1;
#else
    (void)core_id;
    return -1;
#endif
}

//! Lets the calling thread run on every CPU again. Returns 0, or -1 on failure.
static inline int vfft_unpin_thread(void)
{
#if defined(_WIN32)
    DWORD_PTR all = ~(DWORD_PTR)0;
    return SetThreadAffinityMask(GetCurrentThread(), all) ? 0 : -1;
#elif defined(__linux__)
    cpu_set_t cpuset;
    CPU_ZERO(&cpuset);
    long nprocs = sysconf(_SC_NPROCESSORS_ONLN);
    for (long i = 0; i < nprocs && i < CPU_SETSIZE; i++)
        CPU_SET((int)i, &cpuset);
    return pthread_setaffinity_np(pthread_self(), sizeof(cpuset), &cpuset) == 0 ? 0 : -1;
#else
    return -1;
#endif
}

//! Returns the number of logical CPUs, hyperthreads and efficiency cores included.
static inline int vfft_num_cores(void)
{
#if defined(_WIN32)
    SYSTEM_INFO si;
    GetSystemInfo(&si);
    return (int)si.dwNumberOfProcessors;
#elif defined(__linux__)
    long n = sysconf(_SC_NPROCESSORS_ONLN);
    return n > 0 ? (int)n : 1;
#else
    return 1;
#endif
}

#endif // VFFT_COMMON_ENV_H
