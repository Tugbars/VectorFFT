/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/*!
 * @file cpu_topology.h
 * @brief Which logical CPU is which: the physical cores, their sibling CPUs, and which
 *        cores are performance cores.
 *
 * The measurement scope (common/support/race_scope.h) pins a measurement to a performance
 * core and holds the sibling CPU of that core. The CPU identity of the store counts the
 * performance cores and the efficiency cores. The read of the caches runs on a performance
 * core. All of them read this one table, taken from the operating system once in a
 * process:
 * @verbatim
 *   Windows   GetLogicalProcessorInformationEx(RelationProcessorCore): one entry for each
 *             physical core, with its logical CPUs and its EfficiencyClass. The cores of
 *             the highest class are the performance cores; a machine with one class has
 *             performance cores only. That holds for Intel hybrids and for AMD parts alike,
 *             because the classes are those of the system and not of one vendor's CPUID.
 *             Processor group 0 only: 64 logical CPUs.
 *   Linux     /sys/devices/system/cpu/cpuN/topology/thread_siblings_list for the cores;
 *             /sys/devices/cpu_core/cpus and /sys/devices/cpu_atom/cpus, which exist on
 *             Intel hybrids, for the kind. Without those two, every core is a performance
 *             core. That is right for every part with one kind of core. It is not verified
 *             on an AMD part that mixes full and compact cores.
 * @endverbatim
 * When the system gives nothing, the table says so (ok = 0): one core for each logical CPU,
 * every one a performance core, and no sibling CPUs.
 *
 * The table describes the machine and not the set that the process may run on: an identity
 * read from it does not change with an affinity mask.
 *
 * The file needs the headers of the operating system only.
 */
#ifndef VFFT_SUPPORT_CPU_TOPOLOGY_H
#define VFFT_SUPPORT_CPU_TOPOLOGY_H

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#if defined(_WIN32)
#  ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#  endif
#  include <windows.h>
#elif defined(__linux__)
#  include <unistd.h>
#endif

//! The logical CPUs that the table can describe.
#define VFFT_TOPO_MAX_CPU 256

//! The table of the machine.
typedef struct
{
    int ok;                                 //!< 1 = read from the operating system
    int ncpu;                               //!< the logical CPUs described: 0..ncpu-1
    int ncores;                             //!< the physical cores
    int n_p, n_e;                           //!< the performance cores, the efficiency cores
    int core[VFFT_TOPO_MAX_CPU];            //!< the physical core of each logical CPU; -1 = none
    unsigned char pcore[VFFT_TOPO_MAX_CPU]; //!< 1 = that logical CPU is on a performance core
} vfft_topology_t;

#if defined(__linux__)
//! Returns the first number of a sysfs CPU list ("2,18" or "2-3"); -1 when it cannot be read.
static inline int _vfft_topo_first_of(const char *path)
{
    FILE *f = fopen(path, "r");
    int v = -1;
    if (!f) return -1;
    if (fscanf(f, "%d", &v) != 1) v = -1;
    fclose(f);
    return v;
}
//! Marks every CPU of a sysfs CPU list ("0-15,20") in set. Returns 1 when the file was read.
static inline int _vfft_topo_mark_list(const char *path, unsigned char *set, int n)
{
    FILE *f = fopen(path, "r");
    char buf[512];
    const char *s;
    if (!f) return 0;
    if (!fgets(buf, sizeof buf, f)) { fclose(f); return 0; }
    fclose(f);
    for (s = buf; *s && *s != '\n';)
    {
        char *e;
        long a = strtol(s, &e, 10), b = a, c;
        if (e == s) break;
        if (*e == '-') { const char *t = e + 1; b = strtol(t, &e, 10); }
        for (c = a; c <= b; c++)
            if (c >= 0 && c < n) set[c] = 1;
        s = (*e == ',') ? e + 1 : e;
    }
    return 1;
}
#endif

//! Fills the table from the operating system: the sources are in the file header.
static inline void _vfft_topology_fill(vfft_topology_t *t)
{
    int i;
    memset(t, 0, sizeof *t);
    for (i = 0; i < VFFT_TOPO_MAX_CPU; i++) t->core[i] = -1;
#if defined(_WIN32)
    {
        DWORD len = 0;
        char *buf;
        int maxclass = 0;
        unsigned char cls[VFFT_TOPO_MAX_CPU];
        SYSTEM_INFO si;
        GetSystemInfo(&si);
        t->ncpu = (int)si.dwNumberOfProcessors;
        //! Processor group 0 only.
        if (t->ncpu > 64) t->ncpu = 64;
        memset(cls, 0, sizeof cls);
        GetLogicalProcessorInformationEx(RelationProcessorCore, NULL, &len);
        buf = len ? (char *)malloc(len) : NULL;
        if (buf && GetLogicalProcessorInformationEx(RelationProcessorCore,
                                                    (SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX *)buf, &len))
        {
            DWORD off;
            for (off = 0; off < len;)
            {
                SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX *x = (SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX *)(buf + off);
                if (x->Relationship == RelationProcessorCore && x->Processor.GroupCount >= 1 &&
                    x->Processor.GroupMask[0].Group == 0)
                {
                    const KAFFINITY m = x->Processor.GroupMask[0].Mask;
                    int c;
                    for (c = 0; c < 64 && c < t->ncpu; c++)
                        if (m & ((KAFFINITY)1 << c))
                        {
                            t->core[c] = t->ncores;
                            cls[c] = (unsigned char)x->Processor.EfficiencyClass;
                            if (cls[c] > maxclass) maxclass = cls[c];
                        }
                    t->ncores++;
                }
                off += x->Size;
            }
            for (i = 0; i < t->ncpu; i++)
                t->pcore[i] = (unsigned char)(t->core[i] >= 0 && cls[i] == maxclass);
            t->ok = (t->ncores > 0);
        }
        free(buf);
    }
#elif defined(__linux__)
    {
        long n = sysconf(_SC_NPROCESSORS_CONF);
        int rep[VFFT_TOPO_MAX_CPU]; //! the first CPU of each CPU's core
        unsigned char isp[VFFT_TOPO_MAX_CPU], ise[VFFT_TOPO_MAX_CPU];
        int have_kinds, any = 0;
        if (n < 1) n = 1;
        if (n > VFFT_TOPO_MAX_CPU) n = VFFT_TOPO_MAX_CPU;
        t->ncpu = (int)n;
        memset(isp, 0, sizeof isp);
        memset(ise, 0, sizeof ise);
        for (i = 0; i < t->ncpu; i++)
        {
            char p[128];
            snprintf(p, sizeof p, "/sys/devices/system/cpu/cpu%d/topology/thread_siblings_list", i);
            rep[i] = _vfft_topo_first_of(p);
            if (rep[i] >= 0) any = 1;
        }
        have_kinds = _vfft_topo_mark_list("/sys/devices/cpu_core/cpus", isp, t->ncpu) |
                     _vfft_topo_mark_list("/sys/devices/cpu_atom/cpus", ise, t->ncpu);
        if (any)
        {
            int map[VFFT_TOPO_MAX_CPU]; //! from that first CPU to the index of the core
            for (i = 0; i < VFFT_TOPO_MAX_CPU; i++) map[i] = -1;
            for (i = 0; i < t->ncpu; i++)
            {
                const int r = rep[i];
                if (r < 0 || r >= VFFT_TOPO_MAX_CPU) continue;
                if (map[r] < 0) map[r] = t->ncores++;
                t->core[i] = map[r];
                t->pcore[i] = (unsigned char)(have_kinds ? (isp[i] && !ise[i]) : 1);
            }
            t->ok = 1;
        }
    }
#endif
    //! Nothing from the system: one core for each logical CPU, every one a performance core.
    if (!t->ok)
    {
        if (t->ncpu < 1) t->ncpu = 1;
        t->ncores = t->ncpu;
        for (i = 0; i < t->ncpu; i++) { t->core[i] = i; t->pcore[i] = 1; }
    }
    //! Counts the cores of each kind. The kind of a core is that of its first CPU.
    {
        int c;
        for (c = 0; c < t->ncores; c++)
            for (i = 0; i < t->ncpu; i++)
                if (t->core[i] == c)
                {
                    if (t->pcore[i]) t->n_p++; else t->n_e++;
                    break;
                }
    }
}

//! Returns the table of the machine, read once in a process.
static inline const vfft_topology_t *vfft_topology(void)
{
    static vfft_topology_t t;
    static int done = 0;
    if (!done) { _vfft_topology_fill(&t); done = 1; }
    return &t;
}

//! Returns another logical CPU of cpu's physical core, its sibling CPU; -1 when there is none.
static inline int vfft_topo_sibling(int cpu)
{
    const vfft_topology_t *t = vfft_topology();
    int i;
    if (cpu < 0 || cpu >= t->ncpu || t->core[cpu] < 0) return -1;
    for (i = 0; i < t->ncpu; i++)
        if (i != cpu && t->core[i] == t->core[cpu]) return i;
    return -1;
}

//! Returns the first logical CPU of the k-th performance core, k from 0; -1 past the last.
static inline int vfft_topo_pcore_cpu(int k)
{
    const vfft_topology_t *t = vfft_topology();
    int i, seen = 0, last = -1;
    for (i = 0; i < t->ncpu; i++)
    {
        if (t->core[i] < 0 || !t->pcore[i] || t->core[i] == last) continue;
        //! A CPU counts only when it is the first of its core.
        {
            int j, first = 1;
            for (j = 0; j < i; j++)
                if (t->core[j] == t->core[i]) { first = 0; break; }
            if (!first) continue;
        }
        if (seen == k) return i;
        seen++;
        last = t->core[i];
    }
    return -1;
}

#endif // VFFT_SUPPORT_CPU_TOPOLOGY_H
