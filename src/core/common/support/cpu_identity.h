/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/*!
 * @file cpu_identity.h
 * @brief The CPU identity: which machine measured a row of the wisdom store.
 *
 * Why. The winner of a race is a property of the machine that ran the race. So the store
 * keeps one folder for each CPU, and a row is served only on the identity that measured it:
 * it is never taken from the folder of another CPU. The identity is every fact of the
 * hardware that a winner depends on:
 * @verbatim
 *   host=      the vendor with the display family and model (vfft_cpu_host_tag,
 *              common/support/cpu_cache.h): intel-f6m183 is Raptor Lake, amd-f25m117 is
 *              Zen 4 Phoenix
 *   l1d= l2=   the private caches of a performance core, in bytes, read on such a core
 *   l3=        the shared cache, in bytes, which the rules of common/policy/policy_cache.h
 *              read
 *   pcores= ecores=
 *              the physical cores of each kind, which a threaded winner depends on. They
 *              come from the table of the machine and never from the set that the process
 *              may run on: an affinity mask does not change the identity.
 * @endverbatim
 * Two machines share rows only when every field is equal. An i9-14900K, an i9-14900KF and
 * an i9-13900K are one identity; an i7-14700K, with 12 efficiency cores and 33 MB of L3,
 * and an i5-14600K, with 6 performance cores and 24 MB, are others. Every field comes from
 * the vendor's own form of CPUID or from the operating system, so the same code names an
 * Intel part and an AMD part.
 *
 * The identity names the machine and not the build. An AVX2 build and an AVX-512 build on
 * one CPU use one folder, and every row there names the instruction set of the build that
 * measured it (isa=, common/wisdom/wisdom2.h). A stamp written before format 1.4 of the
 * store carried isa= in the identity; the choice of the folder reads such a stamp as that
 * of this machine when it differs in that field only.
 *
 * A virtual machine passes the model and the caches of the CPU through, and shows a layout
 * of cores of its own: WSL shows the 8 + 16 cores of an i9-14900KF as 16 cores of one kind.
 * So its two core counts name no hardware. Its identity ends in vm=1, and the choice of the
 * folder then takes a folder with the same host and caches, whatever its core counts
 * (vw2_meta_same_machine, common/wisdom/wisdom2.h): the folder of the CPU that the virtual
 * machine runs on, which keeps its own stamp.
 *
 * The string is the stamp on the meta line of the store's files: key=value fields with a
 * space between them and no white space inside a value. It is an identity and not a
 * capability: nothing branches on its fields. It selects a folder, and it is compared
 * whole.
 *
 * For a create only. The file needs cpu_cache.h and cpu_topology.h.
 */
#ifndef VFFT_SUPPORT_CPU_IDENTITY_H
#define VFFT_SUPPORT_CPU_IDENTITY_H

#include <stdio.h>
#include "cpu_cache.h"
#include "cpu_topology.h"

/*! Returns 1 inside a virtual machine: Linux on a CPU that reports a hypervisor (CPUID leaf
 *  1, ECX bit 31). Linux only: Windows reports the same bit on real hardware whenever
 *  Hyper-V is on, which WSL turns on, and there the core counts are those of the machine. */
static inline int vfft_cpu_virtual(void)
{
#if defined(__linux__) && VFFT_CPU_HAVE_CPUID
    unsigned r[4];
    _vfft_cpuid(1, 0, r);
    return (int)((r[2] >> 31) & 1u);
#else
    return 0;
#endif
}

/*! Returns the identity of this CPU, computed once. A test that needs another one defines
 *  VFFT_IDENTITY_PROBE as an expression that gives a string, or NULL for the real identity. */
static inline const char *vfft_cpu_identity(void)
{
    static char id[192];
    static int done = 0;
#ifdef VFFT_IDENTITY_PROBE
    {
        const char *forged = (VFFT_IDENTITY_PROBE);
        if (forged) return forged;
    }
#endif
    if (!done) {
        const vfft_cpu_cache_t *c = vfft_cpu_cache();
        const vfft_topology_t *t = vfft_topology();
        snprintf(id, sizeof id, "host=%s l1d=%ld l2=%ld l3=%ld pcores=%d ecores=%d%s",
                 vfft_cpu_host_tag(), c->l1d_used, c->l2_used, c->l3_seen, t->n_p, t->n_e,
                 vfft_cpu_virtual() ? " vm=1" : "");
        done = 1;
    }
    return id;
}

/*! Makes a folder name from an identity string: its values joined by '-', as in
 *  intel-f6m183-49152-2097152-37748736-8-16. A character that is not a letter, a digit, '-'
 *  or '_' becomes '_'. Used only when the library has to create a folder itself: the name
 *  of a folder carries no meaning. */
static inline void vfft_cpu_identity_folder_name(const char *identity, char *out, size_t n)
{
    size_t k = 0;
    const char *p = identity;
    if (!n) return;
    while (*p && k + 1 < n) {
        const char *eq = p;
        while (*eq && *eq != '=' && *eq != ' ') eq++;
        if (*eq == '=') p = eq + 1; //! skips "key="
        if (k && k + 1 < n) out[k++] = '-';
        while (*p && *p != ' ' && k + 1 < n) {
            const char ch = *p++;
            out[k++] = ((ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z') || (ch >= '0' && ch <= '9') || ch == '-' || ch == '_')
                           ? ch : '_';
        }
        while (*p == ' ') p++;
    }
    out[k] = '\0';
}

#endif // VFFT_SUPPORT_CPU_IDENTITY_H
