/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/*!
 * @file vfft_memory.h
 * @brief The public memory calls: vfft_malloc and vfft_free.
 *
 * One allocator. vfft_malloc is vfft_aligned_alloc (common/support/zalloc.h), the function
 * through which the races and the plans allocate. So a buffer of the caller starts on the
 * alignment that every race measured with. It takes no alignment argument, rounds the size
 * up to the alignment, gives a block of its own for 0 bytes, returns memory that is not
 * initialized, keeps no state, and returns NULL without a message when memory runs out. A
 * size that the rounding would overflow is an error of the caller, and prints one line. On
 * Windows the block comes from the process heap, so a block that one module allocated can
 * be released by any other module that links the library.
 *
 * Why 64 bytes and not 32, in the AVX2 build too. A 32-byte vector at a 32-byte address
 * never crosses a cache line, so 32 looks enough for AVX2. It is not, because the engines
 * build 64-byte structures inside the output of the caller:
 * @verbatim
 *   ZTURN-T, out of place, runs every stage in the output itself, in blocks of 64 bytes
 *   (il/rank1/ztt.h). At a 32-byte address every block lies on two lines. The first stage
 *   writes the run of each column to a scattered position, and the run that shares the
 *   other half of a line is written much later, when that line has left the L1 cache: the
 *   store traffic of the first stage grows by half or more.
 *
 *   The four-step writes its output rows with stores that bypass the cache, after a test
 *   for 32 bytes (il/rank1/k1_fourstep.h). A 32-byte address passes the test; every burst
 *   of a row then starts and ends on a line that is half written, which the
 *   write-combining buffers flush as partial writes. The sweep of the real four-step
 *   (il/real/zfsr.h) and the row stream of the 2D engine do the same.
 *
 *   With threads, neighbouring blocks belong to different workers, so a 32-byte address
 *   puts two workers on one line.
 * @endverbatim
 * An output at a 32-byte address costs about a quarter of the time from a few thousand
 * points on with one thread, and more with several. An output at a 16-byte address, which
 * is what malloc guarantees, costs more still. Alignment to a page, and 2 MB pages, gain
 * nothing over 64. In the AVX-512 build the vector is the line: every 64-byte access at
 * any other address crosses one.
 *
 * vfft.c includes this file after the plan type and _vfft_warn.
 */
#ifndef VFFT_MEMORY_H
#define VFFT_MEMORY_H
#ifndef VFFT_FLOAT // defined by the double library alone, and used by both


static void *_vfft_malloc_checked(size_t bytes);
/*! Allocates memory for data, aligned as the buffers of the library are. The check of the
 *  CPU comes first, as in vfft_create (vfft_api.h). Returns NULL on failure. */
VFFT_BASELINE_FN void *vfft_malloc(size_t bytes)
{
    const char *why;
    if (vfft__cpu_lacks(&why))
    {
        vfft__errmsg(_vfft_err_buf, VFFT_ERR_CAP, "vfft_malloc: ", why);
        return NULL;
    }
    return _vfft_malloc_checked(bytes);
}
/*! The allocation itself. It is not inlined: vfft_malloc is compiled for any x86-64 CPU so
 *  that the CPU check can run, and this body for the instruction set of the build. */
__attribute__((noinline)) static void *_vfft_malloc_checked(size_t bytes)
{
    if (bytes > SIZE_MAX - 2 * (size_t)VFFT_ALIGNMENT)
    {
        _vfft_warn("vfft_malloc: %llu bytes cannot be rounded up to the alignment "
                   "without overflowing size_t -- NULL (compute buffer sizes in "
                   "size_t, or take them from vfft_info)",
                   (unsigned long long)bytes);
        return NULL;
    }
    return vfft_aligned_alloc(bytes);
}

//! Releases memory of vfft_malloc; NULL does nothing.
void vfft_free(void *p)
{
    vfft_aligned_free(p);
}


#endif // VFFT_FLOAT
#endif // VFFT_MEMORY_H
