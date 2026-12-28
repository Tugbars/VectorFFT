/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/*!
 * @file zalloc.h
 * @brief The allocator of the library: memory aligned to 64 bytes for every buffer, table
 *        and work area, and plain blocks for the rest.
 * @verbatim
 *   vfft_aligned_alloc(bytes)   aligned to 64 bytes (VFFT_ALIGNMENT, the only alignment that
 *                               the library asks for). bytes is rounded up to a multiple of
 *                               64, as the aligned_alloc of C11 requires; 0 bytes gives one
 *                               block of 64 bytes, never NULL. NULL means failure. Each
 *                               allocation call is a macro that passes the place of the call:
 *                               in a replay (replay.h) a failure is the refusal of the replay,
 *                               which names the size and that place.
 *   vfft_aligned_calloc(n, s)   the same block for n x s bytes, zeroed; NULL when n x s
 *                               overflows or memory runs out
 *   vfft_aligned_free(p)        releases it; NULL does nothing
 *   vfft_plain_malloc(bytes)    malloc, calloc and realloc for what needs no alignment: the
 *   vfft_plain_calloc(n, s)     structs and lists of a plan, of a race and of a store. Released
 *   vfft_plain_realloc(p, b)    with free. They stand in for the functions of C because a create
 *                               has to know of every allocation that failed: a failure here
 *                               counts as one of vfft_aligned_alloc, a refusal in a replay and
 *                               a note for the create outside one (vfft_alloc_failed, replay.h).
 * @endverbatim
 * Why the process heap on Windows. The block comes from GetProcessHeap(), with
 * VFFT_ALIGNMENT bytes more than asked, and the pointer of the heap is kept in the 8 bytes
 * just below the aligned pointer. The library is static, so every module that links it holds
 * its own copy of these functions, bound to its own C runtime. The C runtimes of Windows
 * keep separate malloc heaps, and _aligned_malloc allocates from those. The process heap is
 * one heap for every module, so the copy in one module can release a block that the copy in
 * another allocated. Elsewhere: aligned_alloc, then free.
 *
 * Release this memory with vfft_aligned_free only, on every platform: a plain free()
 * corrupts the heap. The public names of these functions are vfft_malloc and vfft_free
 * (include/vfft.h; vfft_memory.h).
 */
#ifndef VFFT_SUPPORT_ZALLOC_H
#define VFFT_SUPPORT_ZALLOC_H

#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

#include "common/support/replay.h" // an allocation that fails in a replay is its refusal

#define VFFT_ALIGNMENT 64 //!< 64 in the AVX2 build too: vfft_memory.h says why

//! Allocates memory aligned to 64 bytes from the heap; NULL on failure.
static inline void *_vfft_aligned_alloc_heap(size_t bytes)
{
#if defined(_WIN32)
    void *raw;
    uintptr_t a;
#endif
    if (bytes > SIZE_MAX - 2 * (size_t)VFFT_ALIGNMENT) //! room for the rounding and for the kept pointer
        return NULL;
    bytes = bytes ? (bytes + VFFT_ALIGNMENT - 1) & ~(size_t)(VFFT_ALIGNMENT - 1)
                  : (size_t)VFFT_ALIGNMENT;
#if defined(_WIN32)
    /* The block of the heap is aligned to at least 8 bytes, so the aligned pointer lies 8 to
     * 64 bytes into it: VFFT_ALIGNMENT more bytes hold the kept pointer and the shift, and
     * the end of the block stays inside the allocation. */
    raw = HeapAlloc(GetProcessHeap(), 0, bytes + VFFT_ALIGNMENT);
    if (!raw)
        return NULL;
    a = ((uintptr_t)raw + sizeof(void *) + VFFT_ALIGNMENT - 1) & ~(uintptr_t)(VFFT_ALIGNMENT - 1);
    ((void **)a)[-1] = raw;
    return (void *)a;
#else
    return aligned_alloc(VFFT_ALIGNMENT, bytes);
#endif
}

/*! Allocates memory aligned to 64 bytes; NULL on failure. file and line are the place of the
 *  call, which the macro vfft_aligned_alloc passes: in a replay (replay.h) a failure is the
 *  refusal of the replay, and the refusal names the size and the place. */
static inline void *vfft_aligned_alloc_at(size_t bytes, const char *file, int line)
{
    void *p = _vfft_aligned_alloc_heap(bytes);
    if (!p)
        vfft_replay_oom(bytes, file, line);
    return p;
}
//! Allocates memory aligned to 64 bytes (vfft_aligned_alloc_at), with the place of the call.
#define vfft_aligned_alloc(bytes) vfft_aligned_alloc_at((bytes), __FILE__, __LINE__)

//! Allocates n x size zeroed bytes, aligned to 64 bytes; NULL on overflow or failure.
static inline void *vfft_aligned_calloc_at(size_t n, size_t size, const char *file, int line)
{
    void *p;
    if (size && n > SIZE_MAX / size)
    {
        vfft_replay_oom(SIZE_MAX, file, line); //! n x size does not fit in a size_t
        return NULL;
    }
    p = vfft_aligned_alloc_at(n * size, file, line);
    if (p)
        memset(p, 0, n * size);
    return p;
}
//! Allocates n x size zeroed bytes (vfft_aligned_calloc_at), with the place of the call.
#define vfft_aligned_calloc(n, size) vfft_aligned_calloc_at((n), (size), __FILE__, __LINE__)

//! malloc; a failure counts as one of vfft_aligned_alloc. file and line: the place of the call.
static inline void *vfft_plain_malloc_at(size_t bytes, const char *file, int line)
{
    void *p = malloc(bytes);
    if (!p)
        vfft_replay_oom(bytes, file, line);
    return p;
}
//! Allocates a plain block (vfft_plain_malloc_at); released with free.
#define vfft_plain_malloc(bytes) vfft_plain_malloc_at((bytes), __FILE__, __LINE__)

//! calloc; a failure counts as one of vfft_aligned_alloc. file and line: the place of the call.
static inline void *vfft_plain_calloc_at(size_t n, size_t size, const char *file, int line)
{
    void *p = calloc(n, size);
    if (!p)
        vfft_replay_oom(size && n > SIZE_MAX / size ? SIZE_MAX : n * size, file, line);
    return p;
}
//! Allocates a zeroed plain block (vfft_plain_calloc_at); released with free.
#define vfft_plain_calloc(n, size) vfft_plain_calloc_at((n), (size), __FILE__, __LINE__)

/*! realloc; a failure counts as one of vfft_aligned_alloc, and it leaves the old block as it is.
 *  file and line: the place of the call. */
static inline void *vfft_plain_realloc_at(void *old, size_t bytes, const char *file, int line)
{
    void *p = realloc(old, bytes);
    if (!p)
        vfft_replay_oom(bytes, file, line);
    return p;
}
//! Resizes a plain block (vfft_plain_realloc_at); released with free.
#define vfft_plain_realloc(old, bytes) vfft_plain_realloc_at((old), (bytes), __FILE__, __LINE__)

//! Releases memory of vfft_aligned_alloc; NULL does nothing.
static inline void vfft_aligned_free(void *p)
{
#if defined(_WIN32)
    if (p)
        HeapFree(GetProcessHeap(), 0, ((void **)p)[-1]);
#else
    free(p);
#endif
}

/* Buffers that one thread writes while other threads write theirs: a small work buffer that
 * one worker sweeps again and again while its neighbours sweep theirs. The work planes of a
 * row plan and of its copies are such buffers, and so are the work areas of the workers of
 * a threaded stage.
 *
 *   vfft_apart_alloc(bytes)            aligned to 64 bytes, as vfft_aligned_alloc, with
 *                                      VFFT_APART_BYTES of memory that nothing uses before
 *                                      it and after it. NULL means failure.
 *   vfft_apart_free(p)                 releases it; only this function does. NULL does
 *                                      nothing.
 *   vfft_apart_slots_alloc(n, bytes)   n buffers of `bytes` in one such block, one for each
 *                                      worker: each starts on a cache line,
 *                                      2 x VFFT_APART_BYTES after the end of the one before.
 *                                      Released with vfft_apart_free.
 *   vfft_apart_slot(base, t, bytes)    buffer t of them, counted from 0
 *
 * Why the distance. The heap hands out blocks of one size back to back once blocks of that
 * size have been freed, so the buffers of a plan and of its copies may lie one after the
 * other, and whether they do depends on what the process allocated before; buffers cut one
 * after the other from one block always do. Workers that each sweep their own buffer then
 * run slower the closer the buffers lie: by more than a tenth of the whole transform where
 * the buffers touch. Cache lines of its own for each buffer are not enough: the cost fades
 * over kilobytes, and is gone from 4 KB on. Two buffers allocated here are 8 KB apart. The
 * likely cause is the hardware prefetcher of a neighbour, which runs on past the end of its
 * buffer. With one thread the distance makes no difference. */
#define VFFT_APART_BYTES 4096 //!< a multiple of VFFT_ALIGNMENT

//! Allocates a buffer with VFFT_APART_BYTES of unused memory on each side; NULL on failure.
static inline void *vfft_apart_alloc_at(size_t bytes, const char *file, int line)
{
    char *raw;
    if (bytes > SIZE_MAX - 2 * (size_t)VFFT_APART_BYTES)
    {
        vfft_replay_oom(SIZE_MAX, file, line); //! the size and the unused memory do not fit
        return NULL;
    }
    raw = (char *)vfft_aligned_alloc_at(bytes + 2 * (size_t)VFFT_APART_BYTES, file, line);
    return raw ? raw + VFFT_APART_BYTES : NULL;
}
//! Allocates a buffer apart (vfft_apart_alloc_at), with the place of the call.
#define vfft_apart_alloc(bytes) vfft_apart_alloc_at((bytes), __FILE__, __LINE__)

//! Releases a buffer of vfft_apart_alloc or of vfft_apart_slots_alloc; NULL does nothing.
static inline void vfft_apart_free(void *p)
{
    if (p)
        vfft_aligned_free((char *)p - VFFT_APART_BYTES);
}

/*! Returns the distance from the first byte of one slot to that of the next: the slot rounded
 *  up to whole cache lines, and then the unused memory between two slots. */
static inline size_t vfft_apart_stride(size_t bytes)
{
    return ((bytes + VFFT_ALIGNMENT - 1) & ~(size_t)(VFFT_ALIGNMENT - 1)) + 2 * (size_t)VFFT_APART_BYTES;
}

//! Allocates n slots of `bytes` in one block; NULL on overflow or failure.
static inline void *vfft_apart_slots_alloc_at(size_t n, size_t bytes, const char *file, int line)
{
    size_t stride;
    if (bytes > SIZE_MAX - VFFT_ALIGNMENT - 2 * (size_t)VFFT_APART_BYTES || //! the rounding and the gap
        (n && vfft_apart_stride(bytes) > SIZE_MAX / n))
    {
        vfft_replay_oom(SIZE_MAX, file, line); //! n slots do not fit in a size_t
        return NULL;
    }
    stride = vfft_apart_stride(bytes);
    return vfft_apart_alloc_at(n * stride, file, line);
}
//! Allocates n slots apart (vfft_apart_slots_alloc_at), with the place of the call.
#define vfft_apart_slots_alloc(n, bytes) vfft_apart_slots_alloc_at((n), (bytes), __FILE__, __LINE__)

//! Returns slot t of a block of vfft_apart_slots_alloc.
static inline void *vfft_apart_slot(void *base, size_t t, size_t bytes)
{
    return (char *)base + t * vfft_apart_stride(bytes);
}

#endif // VFFT_SUPPORT_ZALLOC_H
