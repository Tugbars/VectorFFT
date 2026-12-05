/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/*!
 * @file hugepage.h
 * @brief Memory on 2 MB pages for large data planes: vfft_alloc_huge and vfft_free_huge.
 *
 * Why. A pass that strides over a data plane of more than a few hundred KB misses the data
 * TLB again and again on 4 KB pages. 2 MB pages remove most of those misses.
 *
 * Not in use. No allocation of the library calls these functions, and nothing includes this
 * file, so its operating-system headers stay out of every translation unit. Which buffers
 * should take such pages is a question of performance, to be measured. The Windows branch
 * has not been compiled in its present form: build it on Windows before it is used.
 * @verbatim
 *   vfft_alloc_huge(bytes)     aligned to 64 bytes, and to 2 MB where 2 MB pages back it;
 *                              NULL on failure
 *   vfft_free_huge(p, bytes)   releases it; pass the same bytes. NULL does nothing.
 * @endverbatim
 * Where the memory comes from depends on the platform and on bytes only, so the release
 * never has to guess:
 * @verbatim
 *   bytes <  VFFT_HUGEPAGE_THRESHOLD   the heap: vfft_aligned_alloc and vfft_aligned_free
 *   bytes >= VFFT_HUGEPAGE_THRESHOLD   Linux: mmap with MAP_HUGETLB (reserved huge pages),
 *                                      or else ordinary pages with the advice MADV_HUGEPAGE;
 *                                      munmap releases. Windows: VirtualAlloc with
 *                                      MEM_LARGE_PAGES (it needs the privilege "Lock pages
 *                                      in memory"), or else ordinary pages; VirtualFree
 *                                      releases. Elsewhere: the heap.
 * @endverbatim
 * Above the threshold nothing falls back to the heap. A release cannot tell a heap block
 * from mapped memory by its alignment: mapped ordinary pages are aligned to 4 KB only, and a
 * heap block may happen to be aligned to 2 MB. When the page calls fail, the memory is not
 * there.
 *
 * Setup: on Windows the privilege "Lock pages in memory"; on Linux reserved huge pages
 * (/proc/sys/vm/nr_hugepages) or transparent huge pages.
 */
#ifndef VFFT_SUPPORT_HUGEPAGE_H
#define VFFT_SUPPORT_HUGEPAGE_H

#include <stddef.h>
#include <stdint.h>
#include "common/support/zalloc.h" // vfft_aligned_alloc, vfft_aligned_free

#if defined(_WIN32)
#  ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#  endif
#  include <windows.h>
#elif defined(__linux__)
#  include <sys/mman.h>
#  ifndef MAP_HUGETLB
#    define MAP_HUGETLB 0x40000
#  endif
#endif

#define VFFT_HUGEPAGE_THRESHOLD (64 * 1024) //!< memory of 64 KB and more comes from pages
#define VFFT_HUGEPAGE_SIZE      ((size_t)2 * 1024 * 1024)

#if defined(__linux__)
//! Rounds a size up to whole 2 MB pages.
static inline size_t _vfft_huge_len(size_t bytes)
{
    return (bytes + VFFT_HUGEPAGE_SIZE - 1) & ~(VFFT_HUGEPAGE_SIZE - 1);
}
#endif

//! Allocates memory for a large plane: the file header says where it comes from.
static inline void *vfft_alloc_huge(size_t bytes)
{
    if (bytes < VFFT_HUGEPAGE_THRESHOLD)
        return vfft_aligned_alloc(bytes);
#if defined(_WIN32)
    {
        SIZE_T lp = GetLargePageMinimum();
        if (lp)
        {
            SIZE_T len = (bytes + lp - 1) & ~(lp - 1);
            void *p = VirtualAlloc(NULL, len, MEM_COMMIT | MEM_RESERVE | MEM_LARGE_PAGES,
                                   PAGE_READWRITE);
            if (p)
                return p;
        }
        return VirtualAlloc(NULL, bytes, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
    }
#elif defined(__linux__)
    {
        if (bytes > SIZE_MAX - VFFT_HUGEPAGE_SIZE)
            return NULL;
        size_t len = _vfft_huge_len(bytes);
        void *p = mmap(NULL, len, PROT_READ | PROT_WRITE,
                       MAP_PRIVATE | MAP_ANONYMOUS | MAP_HUGETLB, -1, 0);
        if (p != MAP_FAILED)
            return p;
        p = mmap(NULL, len, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (p == MAP_FAILED)
            return NULL;
        madvise(p, len, MADV_HUGEPAGE);
        return p;
    }
#else
    return vfft_aligned_alloc(bytes);
#endif
}

//! Releases memory of vfft_alloc_huge; bytes must be what was asked for.
static inline void vfft_free_huge(void *p, size_t bytes)
{
    if (!p)
        return;
    if (bytes < VFFT_HUGEPAGE_THRESHOLD)
    {
        vfft_aligned_free(p);
        return;
    }
#if defined(_WIN32)
    VirtualFree(p, 0, MEM_RELEASE);
#elif defined(__linux__)
    munmap(p, _vfft_huge_len(bytes));
#else
    vfft_aligned_free(p);
#endif
}

#endif // VFFT_SUPPORT_HUGEPAGE_H
