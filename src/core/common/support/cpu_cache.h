/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/*!
 * @file cpu_cache.h
 * @brief The sizes of the caches and the logical CPUs of a core, read once, in a create.
 *
 * Why. A chain of radices is a property of the transform. The width of a tile, or the size
 * at which an engine is admitted, is a property of the caches of this machine, and on
 * another machine it fails as a slowdown with no error. So every rule that sizes something
 * reads the sizes from here, and the identity of the wisdom store carries them
 * (common/support/cpu_identity.h): a row measured with one L1 and one L2 is not served on a
 * machine with others.
 *
 * Performance cores only. CPUID reports the cache of the core that the query runs on, so
 * the answer depends on the kind of the core. On a hybrid part such as the i9-14900KF:
 * @verbatim
 *   performance core (Raptor Cove)   CPUs 0-15    L1 data 48 KB, 12 ways   L2 2 MB, private
 *   efficiency core (Gracemont)      CPUs 16-31   L1 data 32 KB,  8 ways   L2 4 MB, shared
 * @endverbatim
 * A width sized for a performance core is 150 percent of the L1 of an efficiency core, and
 * a tile that passes the L1 loses its whole advantage at once, where one that is too small
 * loses a little. So a read on an efficiency core never sizes anything: the read moves the
 * calling thread to a performance core that it is allowed, for its duration, and gives the
 * thread back as it was (common/support/cpu_topology.h names the cores).
 *
 * Where the values come from, in this order:
 * @verbatim
 *   CPUID           leaf 4 on Intel; the extended leaves 0x8000001D and 0x8000001E on AMD
 *   the system      only for what CPUID left at zero: ARM64, a guest whose hypervisor hides
 *                   the leaf, a sandbox that traps the instruction
 *   the constants   VFFT_L1D_FALLBACK_BYTES and VFFT_L2_FALLBACK_BYTES, when the read could
 *                   not be taken on a performance core, or its geometry contradicts the
 *                   kind of the core
 * @endverbatim
 * For a create only: nothing here may be called on the path of an execute.
 */
#ifndef VFFT_CPU_CACHE_H
#define VFFT_CPU_CACHE_H

#include <stddef.h>
#include <stdio.h>        // snprintf, for the host tag
#include <stdlib.h>       // malloc, free and atoi, in the read from the system
#include <string.h>       // the vendor string is compared in _vfft_cpu_cache_read
#include "cpu_topology.h" // the performance cores: the read runs on one
#if defined(__linux__)
#include <unistd.h>
#include <sys/syscall.h> // the affinity calls by number: no cpu_set_t, which wants _GNU_SOURCE first
#endif

/* -DVFFT_CPU_DISABLE_CPUID skips the instruction, and the read falls through to the system:
 * for a sandbox that traps CPUID, and to test the read from the system where CPUID works. */
#if !defined(VFFT_CPU_DISABLE_CPUID) && \
    defined(__GNUC__) && (defined(__i386__) || defined(__x86_64__))
#include <cpuid.h>
#define VFFT_CPU_HAVE_CPUID 1
//! Reads CPUID leaf `leaf`, subleaf `sub`, into r as EAX, EBX, ECX, EDX; zeros without CPUID.
static inline void _vfft_cpuid(unsigned leaf, unsigned sub, unsigned r[4])
{
    __cpuid_count(leaf, sub, r[0], r[1], r[2], r[3]);
}
#elif !defined(VFFT_CPU_DISABLE_CPUID) && \
    defined(_MSC_VER) && (defined(_M_IX86) || defined(_M_X64))
#include <intrin.h>
#define VFFT_CPU_HAVE_CPUID 1
static inline void _vfft_cpuid(unsigned leaf, unsigned sub, unsigned r[4])
{
    int t[4]; __cpuidex(t, (int)leaf, (int)sub);
    r[0] = (unsigned)t[0]; r[1] = (unsigned)t[1];
    r[2] = (unsigned)t[2]; r[3] = (unsigned)t[3];
}
#else
#define VFFT_CPU_HAVE_CPUID 0
static inline void _vfft_cpuid(unsigned leaf, unsigned sub, unsigned r[4])
{ (void)leaf; (void)sub; r[0] = r[1] = r[2] = r[3] = 0; }
#endif

/* The kind of the core: CPUID leaf 0x1A, EAX bits 31..24. geometry_ok checks that label
 * against the geometry of the cache, 48 KB in 12 ways for Raptor Cove and 32 KB in 8 ways
 * for Gracemont, because a label alone cannot be shown to be wrong. */
#define VFFT_CPU_TYPE_ATOM 0x20u //!< an efficiency core
#define VFFT_CPU_TYPE_CORE 0x40u //!< a performance core

/*! The vendor, which decides the leaves. Leaf 4 is an Intel leaf. AMD answers it with zeros,
 *  for the L1, the L2 and the L3 alike on a Zen 4 part, and gives the same values through
 *  the extended leaves. A read of leaf 4 alone finds nothing on AMD, and nothing looks
 *  wrong. The two AMD leaves have the format of their Intel counterparts:
 * @verbatim
 *   0x8000001D   the cache parameters, in the encoding of leaf 4 bit for bit (EAX type and
 *                level; EBX ways, partitions and line; ECX sets), walked over its subleaves
 *                in the same way
 *   0x8000001E   the topology: EBX bits 15..8 hold the threads of a core minus one, which
 *                leaf 0xB gives on Intel
 * @endverbatim
 *  Both are read only with TOPOEXT (leaf 0x80000001, ECX bit 22) and within the highest
 *  extended leaf, so an older part that lacks them reports 0 and takes the constants. */
#define VFFT_CPU_VENDOR_UNKNOWN 0
#define VFFT_CPU_VENDOR_INTEL   1
#define VFFT_CPU_VENDOR_AMD     2

/*! The L1 size when the read fails: a virtual machine, a sandbox, another architecture, an
 *  unknown vendor. It is the smaller of the two kinds of core on purpose: a tile that is too
 *  small loses a little, and one that is too large loses its whole advantage. */
#define VFFT_L1D_FALLBACK_BYTES (32 * 1024)

/* Measured by default. Every rule that sizes something uses the L1 and the L2 that a
 * performance core of this CPU reports, read on such a core (_vfft_cpu_cache_fill), and the
 * identity of the store carries them. A read that could not be taken on a performance core,
 * or whose geometry contradicts its label, takes the fallback constants instead.
 * -DVFFT_L1D_DISCOVER=0 fixes both sizes to the two PCORE constants here, whatever the CPU
 * says. What the CPU reported is kept in either case, so the two can be compared. */
#ifndef VFFT_L1D_PCORE_BYTES
#define VFFT_L1D_PCORE_BYTES (48 * 1024)
#endif
#ifndef VFFT_L1D_DISCOVER
#define VFFT_L1D_DISCOVER 1
#endif

/* The L2, under the same rules and the same switch. An efficiency core matters more here:
 * the 4 MB L2 of a Gracemont module is shared by 4 cores, so a rule for a private L2 that
 * read it would be up to 4 times too large. The read refuses it as it refuses the L1. */
#ifndef VFFT_L2_PCORE_BYTES
#define VFFT_L2_PCORE_BYTES (2 * 1024 * 1024)
#endif
#define VFFT_L2_FALLBACK_BYTES (1024 * 1024) //!< the L2 size when the read fails: small on purpose

/*! What the read found, and what the rules use. A `seen` field is what the CPU or the
 *  system reported. A `used` field is what every rule that sizes something must read: the
 *  reported value when it was read on a performance core whose geometry agrees with its
 *  label, else a fallback constant. The L3 is shared by every core: it answers only whether
 *  the working sets of T threads fit together, and never sizes the work of one core. */
typedef struct {
    long     l1d_used;    //!< the L1 size to use; it is the l1d= of the store's identity
    long     l1d_seen;    //!< what was reported; 0 = nothing
    long     l1d_ways;    //!< the ways of the L1 data cache
    long     line_bytes;  //!< the line of the L1 data cache, in bytes; 64 when it was not read
    long     l2_used;     //!< the L2 size to use, under the rule of l1d_used
    long     l2_seen;     //!< the level-2 data or unified cache as reported; 0 = none
    long     l2_ways;     //!< the ways of that cache; 0 = not reported
    long     l3_seen;     //!< the level-3 unified cache as reported; 0 = none
    int      smt;         //!< the logical CPUs of a physical core; 1 = one, 0 = unknown
    int      vendor;      //!< VFFT_CPU_VENDOR_*: the form of CPUID that gave the sizes
    unsigned core_type;   //!< VFFT_CPU_TYPE_*; 0 = a part with one kind of core, or unknown
    int      is_pcore;    //!< 1 = a performance core, or a core of no reported kind
    int      discovered;  //!< 1 = l1d_used is the reported size and not a constant
    int      geometry_ok; //!< 1 = the kind of the core agrees with the geometry of its cache
} vfft_cpu_cache_t;

/*! Walks the subleaves of the cache-parameter leaf and fills the L1, L2 and L3 fields. Intel
 *  numbers the leaf 4 and AMD 0x8000001D, with the same encoding of the registers: so the
 *  decoding is here once, and the vendor decides only the number of the leaf. */
static inline void _vfft_cpu_walk_cache_leaf(vfft_cpu_cache_t *o, unsigned leaf)
{
    unsigned r[4];
    for (unsigned sub = 0; sub < 16u; sub++) {
        _vfft_cpuid(leaf, sub, r);
        const int ctype = (int)(r[0] & 0x1F); //! 1 = data, 3 = unified
        const int level = (int)((r[0] >> 5) & 0x7);
        if (ctype == 0) break;
        const long ways  = (long)(((r[1] >> 22) & 0x3FF) + 1);
        const long parts = (long)(((r[1] >> 12) & 0x3FF) + 1);
        const long line  = (long)((r[1] & 0xFFF) + 1);
        const long sets  = (long)(r[2] + 1);
        const long size  = ways * parts * line * sets;
        if (level == 1 && ctype == 1) { o->l1d_seen = size; o->l1d_ways = ways; o->line_bytes = line; }
        if (level == 2 && (ctype == 1 || ctype == 3)) { o->l2_seen = size; o->l2_ways = ways; }
        if (level == 3 && ctype == 3)                 o->l3_seen = size;
    }
}

/* The read from the system. It fills only what CPUID left at zero, so on an x86 host with a
 * working CPUID it does nothing. It is for the hosts that CPUID cannot describe: ARM64
 * (Apple silicon, Windows on Snapdragon, Graviton), a guest whose hypervisor hides leaf 4,
 * a sandbox that traps the instruction. It gives the same four values, the L1, the L2, the
 * L3 and the logical CPUs of a core, in the same structure.
 *
 * Its limit: the system reports the cache of one core and does not say of which kind. On
 * x86 a hybrid part has CPUID, so this read does not size one. On Apple silicon the keys of
 * the performance cores are read. Elsewhere the values are those of the first cache that
 * the system lists (Windows) or of CPU 0 (Linux), whatever the kind of that core. */
#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN 1
#endif
#ifndef NOMINMAX
#define NOMINMAX 1
#endif
#include <windows.h>
//! Fills what CPUID left at zero, from GetLogicalProcessorInformationEx.
static inline void _vfft_cpu_os_fill(vfft_cpu_cache_t *o)
{
    DWORD len = 0;
    char *buf, *p, *end;
    GetLogicalProcessorInformationEx(RelationAll, NULL, &len);
    if (GetLastError() != ERROR_INSUFFICIENT_BUFFER || len == 0) return;
    buf = (char *)malloc(len);
    if (!buf) return;
    if (GetLogicalProcessorInformationEx(RelationAll,
            (SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX *)buf, &len)) {
        for (p = buf, end = buf + len; p < end;) {
            SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX *e =
                (SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX *)p;
            if (e->Relationship == RelationCache) {
                const CACHE_RELATIONSHIP *c = &e->Cache;
                const int data = (c->Type == CacheData || c->Type == CacheUnified);
                if (c->Level == 1 && data && o->l1d_seen == 0) {
                    o->l1d_seen = (long)c->CacheSize;
                    o->l1d_ways = (long)c->Associativity;
                } else if (c->Level == 2 && data && o->l2_seen == 0) {
                    o->l2_seen = (long)c->CacheSize;
                    o->l2_ways = (long)c->Associativity;
                } else if (c->Level == 3 && data && o->l3_seen == 0) {
                    o->l3_seen = (long)c->CacheSize;
                }
            } else if (e->Relationship == RelationProcessorCore && o->smt == 0) {
                //! The logical CPUs of a physical core: the bits set in its first group mask.
                KAFFINITY m = e->Processor.GroupMask[0].Mask;
                int bits = 0;
                while (m) { bits += (int)(m & 1u); m >>= 1; }
                if (bits > 0) o->smt = bits;
            }
            p += e->Size;
        }
    }
    free(buf);
}
#elif defined(__linux__)
#include <unistd.h>
//! Returns a size as sysfs prints it ("32K", "1024K", "16M" or plain bytes), in bytes; else 0.
static inline long _vfft_cpu_sysfs_long(const char *path)
{
    char buf[64];
    long v = 0;
    FILE *f = fopen(path, "r");
    if (!f) return 0;
    if (fgets(buf, sizeof buf, f)) {
        char *endp = NULL;
        v = strtol(buf, &endp, 10);
        if (endp && (*endp == 'K' || *endp == 'k')) v *= 1024L;
        else if (endp && (*endp == 'M' || *endp == 'm')) v *= 1024L * 1024L;
    }
    fclose(f);
    return v > 0 ? v : 0;
}
//! Fills what CPUID left at zero, from sysconf and from sysfs.
static inline void _vfft_cpu_os_fill(vfft_cpu_cache_t *o)
{
    long v;
    int i;
#ifdef _SC_LEVEL1_DCACHE_SIZE
    if (o->l1d_seen == 0 && (v = sysconf(_SC_LEVEL1_DCACHE_SIZE)) > 0)  o->l1d_seen = v;
    if (o->l1d_ways == 0 && (v = sysconf(_SC_LEVEL1_DCACHE_ASSOC)) > 0) o->l1d_ways = v;
    if (o->l2_seen == 0  && (v = sysconf(_SC_LEVEL2_CACHE_SIZE)) > 0) {
        o->l2_seen = v;
        if ((v = sysconf(_SC_LEVEL2_CACHE_ASSOC)) > 0) o->l2_ways = v;
    }
    if (o->l3_seen == 0  && (v = sysconf(_SC_LEVEL3_CACHE_SIZE)) > 0)   o->l3_seen = v;
#endif
    //! sysfs is the source that works on ARM, where the sysconf of glibc answers 0.
    for (i = 0; i < 8 && (o->l1d_seen == 0 || o->l2_seen == 0 || o->l3_seen == 0); i++) {
        char base[128], path[192], type[32] = "";
        long level, size;
        FILE *f;
        snprintf(base, sizeof base, "/sys/devices/system/cpu/cpu0/cache/index%d", i);
        snprintf(path, sizeof path, "%s/level", base);
        level = _vfft_cpu_sysfs_long(path);
        if (level <= 0) break;
        snprintf(path, sizeof path, "%s/type", base);
        if ((f = fopen(path, "r")) != NULL) { if (!fgets(type, sizeof type, f)) type[0] = 0; fclose(f); }
        if (strncmp(type, "Instruction", 11) == 0) continue;
        snprintf(path, sizeof path, "%s/size", base);
        size = _vfft_cpu_sysfs_long(path);
        if (size <= 0) continue;
        if (level == 1 && o->l1d_seen == 0) {
            o->l1d_seen = size;
            snprintf(path, sizeof path, "%s/ways_of_associativity", base);
            o->l1d_ways = _vfft_cpu_sysfs_long(path);
        } else if (level == 2 && o->l2_seen == 0) {
            o->l2_seen = size;
            snprintf(path, sizeof path, "%s/ways_of_associativity", base);
            o->l2_ways = _vfft_cpu_sysfs_long(path);
        } else if (level == 3 && o->l3_seen == 0) o->l3_seen = size;
    }
    if (o->smt == 0) {
        /* The CPUs that share core 0: the entries of thread_siblings_list, "0,6" or "0-1".
         * Without sysfs the count stays unknown, and the thread pool then assumes two. */
        FILE *f = fopen("/sys/devices/system/cpu/cpu0/topology/thread_siblings_list", "r");
        if (f) {
            char line[256];
            if (fgets(line, sizeof line, f)) {
                int n = 0;
                char *tok = strtok(line, ",\n");
                while (tok) {
                    char *dash = strchr(tok, '-');
                    n += dash ? (atoi(dash + 1) - atoi(tok) + 1) : 1;
                    tok = strtok(NULL, ",\n");
                }
                if (n > 0) o->smt = n;
            }
            fclose(f);
        }
    }
}
#elif defined(__APPLE__)
#include <sys/types.h>
#include <sys/sysctl.h>
//! Returns the value of a sysctl key; 0 when the key is absent.
static inline long _vfft_cpu_sysctl_long(const char *name)
{
    long long v = 0; //! 8 bytes of zeros: a 4-byte key fills the low half (little-endian)
    size_t sz = sizeof v;
    if (sysctlbyname(name, &v, &sz, NULL, 0) != 0 || v <= 0) return 0;
    return (long)v;
}
//! Fills what CPUID left at zero, from sysctl.
static inline void _vfft_cpu_os_fill(vfft_cpu_cache_t *o)
{
    long v;
    /* perflevel0 is the group of performance cores on Apple silicon. The plain keys are the
     * names from before the hybrid parts, and serve where perflevel0 is absent. */
    if (o->l1d_seen == 0) {
        v = _vfft_cpu_sysctl_long("hw.perflevel0.l1dcachesize");
        if (!v) v = _vfft_cpu_sysctl_long("hw.l1dcachesize");
        o->l1d_seen = v;
    }
    if (o->l2_seen == 0) {
        v = _vfft_cpu_sysctl_long("hw.perflevel0.l2cachesize");
        if (!v) v = _vfft_cpu_sysctl_long("hw.l2cachesize");
        o->l2_seen = v;
    }
    if (o->l3_seen == 0) o->l3_seen = _vfft_cpu_sysctl_long("hw.l3cachesize");
    if (o->smt == 0) {
        long lg = _vfft_cpu_sysctl_long("hw.logicalcpu");
        long ph = _vfft_cpu_sysctl_long("hw.physicalcpu");
        if (lg > 0 && ph > 0) o->smt = (int)(lg / ph);
    }
}
#else
//! No read from the system on this platform.
static inline void _vfft_cpu_os_fill(vfft_cpu_cache_t *o) { (void)o; }
#endif

/*! What the move to a performance core must restore. CPUID answers for the core that it
 *  executes on, and the library pins no thread of its own at one thread: on a hybrid part a
 *  query from a thread that is not pinned would read the 48 KB of a performance core or the
 *  32 KB of an efficiency core by chance. So the calling thread is moved, for the read, to
 *  the first logical CPU of a performance core that it is allowed, by the system's own
 *  table (common/support/cpu_topology.h), and is given back as it was. When no such CPU is
 *  allowed the read is taken where the thread is, and the rule at the end of the read sizes
 *  nothing from an efficiency core. */
typedef struct {
    int moved;             //!< 1 = the thread was moved
#if defined(_WIN32)
    DWORD_PTR old;         //!< the affinity mask of the thread before the move
#elif defined(__linux__)
    unsigned long old[16]; //!< the mask before the move, for 1024 CPUs
    long nbytes;           //!< the bytes of that mask that the system filled
#endif
} _vfft_cpu_pin_t;

//! Moves the calling thread to a performance core that it is allowed; p keeps what to restore.
static inline void _vfft_cpu_pcore_enter(_vfft_cpu_pin_t *p)
{
    const vfft_topology_t *t = vfft_topology();
    int c;
    p->moved = 0;
#if defined(_WIN32)
    {
        DWORD_PTR pm = 0, sm = 0;
        if (!GetProcessAffinityMask(GetCurrentProcess(), &pm, &sm)) return;
        for (c = 0; c < t->ncpu && c < 64; c++)
            if (t->pcore[c] && ((pm >> c) & 1)) {
                p->old = SetThreadAffinityMask(GetCurrentThread(), (DWORD_PTR)1 << c);
                if (p->old) { p->moved = 1; return; }
            }
    }
#elif defined(__linux__)
    {
        const int bits = (int)(8 * sizeof(unsigned long));
        p->nbytes = syscall(SYS_sched_getaffinity, 0, sizeof p->old, p->old);
        if (p->nbytes <= 0) return;
        for (c = 0; c < t->ncpu && c < (int)(8 * p->nbytes); c++)
            if (t->pcore[c] && ((p->old[c / bits] >> (c % bits)) & 1ul)) {
                unsigned long one[16];
                memset(one, 0, sizeof one);
                one[c / bits] = 1ul << (c % bits);
                if (syscall(SYS_sched_setaffinity, 0, sizeof one, one) == 0) { p->moved = 1; return; }
            }
    }
#else
    (void)t; (void)c;
#endif
}
//! Gives the thread the affinity that it had before _vfft_cpu_pcore_enter.
static inline void _vfft_cpu_pcore_leave(_vfft_cpu_pin_t *p)
{
    if (!p->moved) return;
#if defined(_WIN32)
    SetThreadAffinityMask(GetCurrentThread(), p->old);
#elif defined(__linux__)
    (void)syscall(SYS_sched_setaffinity, 0, (size_t)p->nbytes, p->old);
#endif
    p->moved = 0;
}

static inline void _vfft_cpu_cache_read(vfft_cpu_cache_t *o);

//! Reads the caches of this CPU, on a performance core where one is allowed.
static inline void _vfft_cpu_cache_fill(vfft_cpu_cache_t *o)
{
    _vfft_cpu_pin_t pin;
    _vfft_cpu_pcore_enter(&pin);
    _vfft_cpu_cache_read(o);
    _vfft_cpu_pcore_leave(&pin);
}

/*! The read itself, on the CPU that the thread runs on: CPUID, then the system for what
 *  is still zero, then the rule for what the `used` fields take. */
static inline void _vfft_cpu_cache_read(vfft_cpu_cache_t *o)
{
    unsigned r[4];
    o->l1d_seen = 0; o->l1d_ways = 0; o->line_bytes = 0; o->core_type = 0;
    /* is_pcore starts at 1: a host without CPUID knows no kinds of core, and a core of no
     * known kind is usable, as core_type == 0 is below. On x86 the CPUID part sets it again. */
    o->is_pcore = 1; o->discovered = 0; o->geometry_ok = 1;
    o->l2_seen = 0; o->l2_ways = 0; o->vendor = VFFT_CPU_VENDOR_UNKNOWN;

#if VFFT_CPU_HAVE_CPUID
    _vfft_cpuid(0, 0, r);
    const unsigned maxleaf = r[0];
    //! The vendor string is EBX, EDX, ECX of leaf 0, in that order.
    {
        char v[13];
        memcpy(v + 0, &r[1], 4); memcpy(v + 4, &r[3], 4); memcpy(v + 8, &r[2], 4);
        v[12] = '\0';
        if (!strcmp(v, "GenuineIntel"))      o->vendor = VFFT_CPU_VENDOR_INTEL;
        else if (!strcmp(v, "AuthenticAMD")) o->vendor = VFFT_CPU_VENDOR_AMD;
    }

    if (maxleaf >= 0x1A) {
        _vfft_cpuid(0x1A, 0, r);
        o->core_type = (r[0] >> 24) & 0xFFu;
    }
    //! A CPU with one kind of core reports no kind: it is usable.
    o->is_pcore = (o->core_type == VFFT_CPU_TYPE_CORE) || (o->core_type == 0);

    if (maxleaf >= 4) _vfft_cpu_walk_cache_leaf(o, 4);

    /* AMD answered leaf 4 with zeros (see the note on the vendor): read again through the
     * extended leaves, only with TOPOEXT and within the highest extended leaf, so that an
     * older part takes the constants and nothing false is decoded. The test of l1d_seen
     * keeps the answer of an AMD part that does fill leaf 4. */
    if (o->vendor == VFFT_CPU_VENDOR_AMD && o->l1d_seen == 0) {
        _vfft_cpuid(0x80000000u, 0, r);
        const unsigned maxext = r[0];
        int topoext = 0;
        if (maxext >= 0x80000001u) {
            _vfft_cpuid(0x80000001u, 0, r);
            topoext = (int)((r[2] >> 22) & 1u); //! ECX bit 22 is TOPOEXT
        }
        if (topoext && maxext >= 0x8000001Du)
            _vfft_cpu_walk_cache_leaf(o, 0x8000001Du);
        /* The logical CPUs of a core: leaf 0x8000001E, EBX bits 15..8, hold the threads of a
         * core minus one. It is the AMD form of the read of leaf 0xB below. */
        if (topoext && maxext >= 0x8000001Eu) {
            _vfft_cpuid(0x8000001Eu, 0, r);
            o->smt = (int)(((r[1] >> 8) & 0xFFu) + 1u);
        }
    }
    /* The logical CPUs of a core: leaf 0xB, the level of type 1, EBX bits 15..0. The thread
     * pool takes the stride between its cores from it (common/support/threads.h). Skipped
     * when AMD answered through 0x8000001E, which is the read to trust on that vendor. */
    if (maxleaf >= 0xB && o->smt == 0) {
        for (unsigned sub = 0; sub < 4u; sub++) {
            _vfft_cpuid(0xB, sub, r);
            if ((((r[2] >> 8) & 0xFF) == 1) && (r[1] & 0xFFFF)) {
                o->smt = (int)(r[1] & 0xFFFF);
                break;
            }
            if (((r[2] >> 8) & 0xFF) == 0) break; //! no more levels
        }
    }

    //! The kind of the core against the geometry of its cache: see VFFT_CPU_TYPE_ATOM.
    if (o->core_type == VFFT_CPU_TYPE_CORE)
        o->geometry_ok = (o->l1d_seen >= 48 * 1024 && o->l1d_ways >= 12);
    else if (o->core_type == VFFT_CPU_TYPE_ATOM)
        o->geometry_ok = (o->l1d_seen <= 32 * 1024 && o->l1d_ways <= 8);
#else
    (void)r;
#endif

    /* The read from the system, only for what CPUID left at zero. On a working x86 it does
     * nothing; on a part with no L3 it confirms that there is none. */
    if (o->l1d_seen == 0 || o->l2_seen == 0 || o->l3_seen == 0 || o->smt == 0)
        _vfft_cpu_os_fill(o);

#if VFFT_L1D_DISCOVER
    if (o->l1d_seen > 0 && o->is_pcore && o->geometry_ok) {
        o->l1d_used = o->l1d_seen;
        o->discovered = 1;
    } else {
        o->l1d_used = VFFT_L1D_FALLBACK_BYTES; //! an efficiency core or a bad read sizes nothing
    }
    if (o->l2_seen > 0 && o->is_pcore && o->geometry_ok)
        o->l2_used = o->l2_seen;
    else
        o->l2_used = VFFT_L2_FALLBACK_BYTES; //! the same rule; an efficiency core's L2 is shared
#else
    o->l1d_used = VFFT_L1D_PCORE_BYTES;      //! -DVFFT_L1D_DISCOVER=0: the constants of the build
    o->l2_used = VFFT_L2_PCORE_BYTES;
#endif
}

/*! Returns the caches of this CPU, read once. The first call runs CPUID on a performance
 *  core: it moves the calling thread there and back. That first call must be in a create.
 *  The opening of the store makes it, for the identity stamp, before any plan exists. */
static inline const vfft_cpu_cache_t *vfft_cpu_cache(void)
{
    static vfft_cpu_cache_t c;
    static int done = 0;
    if (!done) { _vfft_cpu_cache_fill(&c); if (c.line_bytes <= 0) c.line_bytes = 64; done = 1; }
    return &c;
}

/*!
 * @brief Returns the tag of the host: a stable name with no white space for the CPU that
 *        measured a store.
 *
 * It is the host= field of the store's identity. A value of the store may hold no white
 * space, so the brand string of CPUID cannot serve. It is not cleaned into a value either:
 * a marketing name is not a stable identifier, and two parts with the same brand can differ
 * in the geometry that changes a winner.
 *
 * The vendor with the display family and the display model names the microarchitecture:
 * Raptor Lake is intel-f6m183, Zen 4 Phoenix is amd-f25m117. The stepping is left out on
 * purpose: it does not change the geometry of the caches, and with it every store would
 * look foreign to the next revision of the same silicon.
 *
 * The tag is an identity and not a capability: nothing may branch on it. It lets a store
 * say where it came from, and lets a mismatch be reported.
 */
static inline const char *vfft_cpu_host_tag(void)
{
    static char tag[32];
    static int done = 0;
    if (done) return tag;
    done = 1;
    /* Without CPUID the architecture is the best true identity there is. It is coarse, since
     * two ARM64 machines get the same tag, but never wrong: it only labels a store's origin. */
#if defined(__aarch64__) || defined(_M_ARM64)
    snprintf(tag, sizeof tag, "arm64");
#elif defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
    snprintf(tag, sizeof tag, "x86-nocpuid");
#else
    snprintf(tag, sizeof tag, "unknown-arch");
#endif
#if VFFT_CPU_HAVE_CPUID
    {
        const vfft_cpu_cache_t *c = vfft_cpu_cache();
        unsigned r[4];
        _vfft_cpuid(1, 0, r);
        const unsigned fam  = (r[0] >> 8) & 0xFu;
        const unsigned mod  = (r[0] >> 4) & 0xFu;
        const unsigned efam = (r[0] >> 20) & 0xFFu;
        const unsigned emod = (r[0] >> 16) & 0xFu;
        const unsigned dfam = fam + ((fam == 0xFu) ? efam : 0u);
        const unsigned dmod = mod + (((fam == 0x6u) || (fam == 0xFu)) ? (emod << 4) : 0u);
        const char *v = (c->vendor == VFFT_CPU_VENDOR_INTEL) ? "intel"
                      : (c->vendor == VFFT_CPU_VENDOR_AMD)   ? "amd"
                                                             : "x86";
        snprintf(tag, sizeof tag, "%s-f%um%u", v, dfam, dmod);
    }
#endif
    return tag;
}

//! Returns the L1 data size that every sizing rule must use, in bytes: the l1d= of the identity.
static inline long vfft_cpu_l1d_bytes(void) { return vfft_cpu_cache()->l1d_used; }

/*! Returns the ways of the L1 data cache under the same rule: what was read on a performance
 *  core whose geometry agrees with its label. 0 = unknown: the read was on an efficiency
 *  core, or was bad, or the build has -DVFFT_L1D_DISCOVER=0. */
static inline long vfft_cpu_l1d_ways(void)
{
    const vfft_cpu_cache_t *c = vfft_cpu_cache();
    return c->discovered ? c->l1d_ways : 0;
}

//! Returns the L2 size that every sizing rule must use, in bytes: the l2= of the identity.
static inline long vfft_cpu_l2_bytes(void) { return vfft_cpu_cache()->l2_used; }

/*! Returns the ways of the L2 cache under the same rule: what was read on a performance core
 *  whose geometry agrees with its label. 0 = unknown: the read was on an efficiency core, or
 *  was bad, or gave no ways, or the build has -DVFFT_L1D_DISCOVER=0. */
static inline long vfft_cpu_l2_ways(void)
{
    const vfft_cpu_cache_t *c = vfft_cpu_cache();
#if VFFT_L1D_DISCOVER
    return (c->l2_seen > 0 && c->is_pcore && c->geometry_ok) ? c->l2_ways : 0;
#else
    (void)c;
    return 0;
#endif
}

/*! Returns the size of the shared L3, in bytes; 0 = not reported, and a caller must then
 *  decide without it. It never sizes the work of one core: it answers only whether the
 *  working sets of T threads fit together. */
static inline long vfft_cpu_l3_bytes(void) { return vfft_cpu_cache()->l3_seen; }

/*! Returns the logical CPUs of a physical core; 0 = unknown. The thread pool takes the
 *  stride between its cores from it and never from a constant. */
static inline int vfft_cpu_smt(void) { return vfft_cpu_cache()->smt; }

/*! 1 on a CPU whose threads lose nothing when each owns many short pieces of one array: AMD's. On Intel's
 *  the prefetcher of the L2 cache fetches past the end of a piece, and the neighbour has to fetch its lines
 *  back. No size of a cache tells the two apart, so the vendor does; an unknown one counts as Intel. */
static inline int vfft_cpu_short_runs(void) { return vfft_cpu_cache()->vendor == VFFT_CPU_VENDOR_AMD; }

//! Returns 1 when an L2 size kept with a result is that of this machine, or when none was kept.
static inline int vfft_cpu_l2_matches(long stamped)
{
    return stamped <= 0 || stamped == vfft_cpu_l2_bytes();
}

//! Returns 1 when an L1 size kept with a width is that of this machine, or when none was kept.
static inline int vfft_cpu_l1d_matches(long stamped)
{
    return stamped <= 0 || stamped == vfft_cpu_l1d_bytes();
}

#endif // VFFT_CPU_CACHE_H
