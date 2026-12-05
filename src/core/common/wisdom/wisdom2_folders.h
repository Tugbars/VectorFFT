/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/*!
 * @file wisdom2_folders.h
 * @brief One CPU, one folder: which folder of a store root belongs to this CPU.
 *
 * The store that ships with the library is a root of folders, one for each CPU that measured
 * rows:
 * @verbatim
 *     src/wisdom/
 *       new/        the shard files with their headers only: for the next unknown CPU
 *       14900KF/    the rows of one CPU
 *       Zen4/       the rows of another
 * @endverbatim
 * A folder belongs to the CPU whose identity its files are stamped with: the meta line,
 * whose text common/support/cpu_identity.h builds. The name of a folder carries no meaning,
 * and a user may rename one. For an identity, the folder is chosen in this order:
 * @verbatim
 *   1. The folder whose stamp equals the identity; the first by name, if two ever carry one
 *      stamp. A stamp from before format 1.4 named the instruction set of the build as well
 *      (isa=): it names this machine when it differs from the identity in that field only.
 *      Both builds of one machine use one folder, because every row names its own build
 *      (isa=, common/wisdom/wisdom2.h). The identity of a virtual machine (vm=) takes the
 *      folder with the same host and caches, whatever its core counts: the CPU that it runs
 *      on.
 *   2. Else new/, while it has no stamp: the first save stamps it, and from then on it is
 *      the folder of this CPU.
 *   3. Else a folder named after the identity, created here: new/ belongs to another CPU by
 *      now, or the root has none.
 * @endverbatim
 * Nothing is ever read from the folder of another CPU: a row is a measurement of the machine
 * that measured it. This file knows no CPU: the identity is a string that its caller passes.
 * A directory that the caller names (VFFT_WISDOM_DIR, vfft_wisdom_load(dir)) is a store by
 * itself, and is never searched for folders.
 */
#ifndef VFFT_WISDOM2_FOLDERS_H
#define VFFT_WISDOM2_FOLDERS_H

#include "common/wisdom/wisdom2.h"
#if !defined(_WIN32)
#  include <sys/stat.h>
#endif

#define VW2_FOLDER_NEW "new" //!< the folder for a CPU that the root does not know yet

//! How vw2_folder_select chose a folder.
#define VW2_FOLDER_MATCHED 1   //!< its stamp equals the identity
#define VW2_FOLDER_NEW_TAKEN 2 //!< new/, which had no stamp
#define VW2_FOLDER_CREATED 3   //!< a folder named after the identity

/*! Reads the stamp that the files of a folder carry: the text of the meta line of the first
 *  shard file that has one; "" when there is none. Only the lines of the headers are read.
 *  Returns the number of shard files that the folder holds. */
static inline int vw2_folder_stamp(const char *dir, char *out, size_t n)
{
    int shard, nfiles = 0;
    if (n) out[0] = '\0';
    for (shard = 0; shard < VW2_NSHARDS; shard++) {
        char path[768], line[4096];
        FILE *f;
        int fresh = 1; //! 1 = at the start of a line
        snprintf(path, sizeof path, "%s/%s", dir, VW2_STAMP_NAMES[shard]);
        f = fopen(path, "rb");
        if (!f) continue;
        nfiles++;
        while ((!n || !out[0]) && fgets(line, sizeof line, f)) {
            const size_t len = strlen(line);
            const int whole = (len && line[len - 1] == '\n');
            if (fresh) {
                if (!strncmp(line, "@cell ", 6)) break; //! the header is over
                if (!strncmp(line, "@meta ", 6) && n) {
                    size_t k = strlen(line + 6);
                    while (k && (line[6 + k - 1] == '\n' || line[6 + k - 1] == '\r' || line[6 + k - 1] == ' ')) k--;
                    if (k >= n) k = n - 1;
                    memcpy(out, line + 6, k);
                    out[k] = '\0';
                }
            }
            fresh = whole;
        }
        fclose(f);
        if (n && out[0]) { //! count the other files without reading them
            for (shard++; shard < VW2_NSHARDS; shard++) {
                snprintf(path, sizeof path, "%s/%s", dir, VW2_STAMP_NAMES[shard]);
                f = fopen(path, "rb");
                if (f) { nfiles++; fclose(f); }
            }
            break;
        }
    }
    return nfiles;
}

//! Returns 1 when path is a directory.
static inline int vw2__is_dir(const char *path)
{
#if defined(_WIN32)
    const DWORD a = GetFileAttributesA(path);
    return a != INVALID_FILE_ATTRIBUTES && (a & FILE_ATTRIBUTE_DIRECTORY);
#else
    struct stat st;
    return stat(path, &st) == 0 && S_ISDIR(st.st_mode);
#endif
}

/*! Finds the folder under root whose stamp names this machine: equal to the identity, or a
 *  stamp from before 1.4 that differs in its isa= field only (vw2_meta_same_machine). The
 *  first by name is taken. Returns 1 when one is found, with its name in `name`. */
static inline int vw2__folder_find(const char *root, const char *identity, char *name, size_t n)
{
    int found = 0;
    char stamp[256], path[768];
#if defined(_WIN32)
    WIN32_FIND_DATAA fd;
    HANDLE h;
    snprintf(path, sizeof path, "%s/*", root);
    h = FindFirstFileA(path, &fd);
    if (h == INVALID_HANDLE_VALUE) return 0;
    do {
        const char *e = fd.cFileName;
        if (!(fd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) || e[0] == '.') continue;
#else
    DIR *d = opendir(root);
    struct dirent *de;
    if (!d) return 0;
    while ((de = readdir(d)) != NULL) {
        const char *e = de->d_name;
        if (e[0] == '.') continue;
        snprintf(path, sizeof path, "%s/%s", root, e);
        if (!vw2__is_dir(path)) continue;
#endif
        snprintf(path, sizeof path, "%s/%s", root, e);
        if (!vw2_folder_stamp(path, stamp, sizeof stamp) || !vw2_meta_same_machine(stamp, identity)) continue;
        if (!found || strcmp(e, name) < 0) snprintf(name, n, "%s", e);
        found = 1;
#if defined(_WIN32)
    } while (FindNextFileA(h, &fd));
    FindClose(h);
#else
    }
    closedir(d);
#endif
    return found;
}

/*! Chooses the folder of this identity under root, and writes its path to out. id_name is
 *  the name that a created folder gets. Returns VW2_FOLDER_*. When no stamp matched, one
 *  line on standard error says which folder was taken. */
static inline int vw2_folder_select(const char *root, const char *identity, const char *id_name,
                                    char *out, size_t n)
{
    char name[256], stamp[256], path[768];
    if (vw2__folder_find(root, identity, name, sizeof name)) {
        snprintf(out, n, "%s/%s", root, name);
        return VW2_FOLDER_MATCHED;
    }
    snprintf(path, sizeof path, "%s/" VW2_FOLDER_NEW, root);
    if (vw2__is_dir(path)) {
        (void)vw2_folder_stamp(path, stamp, sizeof stamp);
        if (!stamp[0]) {
            snprintf(out, n, "%s", path);
            fprintf(stderr, "[wisdom2] no folder under %s carries this CPU's identity (%s): its rows go to "
                            "%s, which the first save stamps as this CPU's\n", root, identity, path);
            return VW2_FOLDER_NEW_TAKEN;
        }
    }
    snprintf(out, n, "%s/%s", root, id_name);
#if defined(_WIN32)
    (void)CreateDirectoryA(out, NULL);
#else
    (void)mkdir(out, 0777);
#endif
    fprintf(stderr, "[wisdom2] no folder under %s carries this CPU's identity (%s): its rows go to the "
                    "new folder %s\n", root, identity, out);
    return VW2_FOLDER_CREATED;
}

#endif // VFFT_WISDOM2_FOLDERS_H
