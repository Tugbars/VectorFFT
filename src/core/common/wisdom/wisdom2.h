/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/*!
 * @file wisdom2.h
 * @brief The wisdom store: the only parser and the only writer of its file format, for the
 *        library and for every tool.
 *
 * Read wisdom2/README.md before a change here. The README states the format and its rules,
 * and it changes together with this file, in the same change.
 *
 * What the store is. A row holds the winner of a race for one problem, so that a later
 * create is served without a race. A store is a directory with a few text files, one for
 * each family of rows; the code calls such a file a shard. This module is storage only. It
 * owns the keys, the rows and the files: parsing, writing, lookup, recording, merging, and
 * the save that replaces a file in one step. It never measures, it builds no plan, and it
 * reads no environment setting that forces an engine: those belong to the planners and to
 * the create. The table of environment settings below is data that the create consults. The
 * one decision that the module takes from the environment is the directory of the store, at
 * the open.
 *
 * The rules that the code here keeps; the README has them in full:
 * @verbatim
 *   the header        The first line of a file names the format and its version. A wrong
 *                     name, a major version above the supported one, or no header at all (a
 *                     file of zero bytes, or one cut short) refuses the file with one line
 *                     on standard error and marks it poisoned: no row is recorded to it and
 *                     no save writes it, so a save can never destroy a file that could not
 *                     be read. A file is never taken as empty without a word.
 *   unknown text      Unknown tokens, unknown kinds of row and unknown directives go
 *                     through load, record and save as they are. A line that this parser
 *                     cannot own whole (an unknown transform, an unknown key token, a
 *                     payload token with no value or given twice) is carried whole, as
 *                     text: no path parses a part of a line and drops the rest. A line has
 *                     no limit of length.
 *   wildcards         q=*, ord=* and place=* are legal only on a migrated row, which
 *                     carries from=. A new row with a wildcard is refused. A request never
 *                     carries one: a lookup refuses it with a message.
 *   one row a key     Rows are compared by the whole key. When two meet, the source decides
 *                     first: a race or a migration, above env, above seed, above an unknown
 *                     source; the higher replaces the lower without condition. Between
 *                     equal sources the newer date wins, and a dated row beats one without
 *                     a date. A row measured with another metric or unit, or with none
 *                     where the present row has one, is refused.
 *   where a row is    A save writes a row into the shard file that it lives in. Only
 *                     vw2_bank chooses a shard. When that moves a row, both shards are
 *                     marked dirty, and the save removes the old copy from the disk.
 *   the save          Only the dirty shards are written. Each is merged with the file as it
 *                     is on the disk at that moment, written to a temporary file named with
 *                     the process id, and put in place by one rename, with every write
 *                     checked: a write that fails removes the temporary file and leaves the
 *                     old file whole. Temporary files that a dead writer left are removed
 *                     at the open only.
 *   memory first      A row is always accepted in memory. `writable` guards the disk only:
 *                     the save and the quarantine file. A store that cannot be written
 *                     still keeps every winner, and serves it for its process.
 *   the store lock    Every save holds the lock of the store (wisdom2.lock in its
 *                     directory: a lock of the operating system, released when its holder
 *                     dies) across its read, merge and replace, so two processes that save
 *                     at once lose no row. vw2_save writes every row of a dirty shard: for
 *                     the tools, the migrations and the explicit save. vw2_save_banked,
 *                     the save of a create, writes only the rows that this process
 *                     recorded (vw2_rec_t.own), so a copy loaded earlier never overwrites a
 *                     row that another process measured since.
 *   one build's rows  Every row names the instruction set of the build that measured it
 *                     (isa=, format 1.4). The table of an open store holds the rows of its
 *                     own build only, so no lookup and no scan can serve the row of another
 *                     build. The rows of the other builds are set aside at the load, as
 *                     text, and written back at every save of their shard, from the copy on
 *                     the disk as it is then.
 * @endverbatim
 */
#ifndef VFFT_WISDOM2_H
#define VFFT_WISDOM2_H

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <errno.h>
#include <limits.h>
#include "common/support/build_isa.h" // VFFT_ISA_NAME: the build whose rows a store serves
#include "common/support/zalloc.h"    // vfft_plain_malloc

#if defined(_WIN32)
#  include <windows.h>
#  include <io.h>
#  include <direct.h>
#  include <process.h>
#  define VW2__GETPID() _getpid()
#else
#  include <unistd.h>
#  include <dirent.h>
#  include <fcntl.h>
#  include <time.h>
#  include <sys/file.h>
#  define VW2__GETPID() getpid()
#endif

/*!
 * @name The format and its version
 * @{
 */

#ifdef VFFT_FLOAT
/* The store of the float library (vfftf.c): files of its own beside those of the double
 * library, whose first line names the precision. The loader of the double library refuses
 * them, because "@vw2 " does not match, and this one refuses the files of the double
 * library: neither precision reads the winners of the other. */
#define VW2_MAGIC        "@vw2f"
#else
#define VW2_MAGIC        "@vw2"
#endif
#define VW2_MAJOR        1 //!< a reader refuses a file with another major version
#define VW2_MINOR        4 //!< 1.1 added role= to the key, 1.2 lay=, 1.3 nthreads=, 1.4 isa=

//! @}

/*!
 * @name The values of a key
 * @{
 */

//! The transforms that a key can name. A key names a problem, never an engine (README 3.1).
typedef enum {
    VW2_T_NONE = 0,
    VW2_T_C2C, VW2_T_R2C, VW2_T_C2R,
    VW2_T_DCT1, VW2_T_DCT2, VW2_T_DCT3, VW2_T_DCT4,
    VW2_T_DST1, VW2_T_DST2, VW2_T_DST3, VW2_T_DST4,
    VW2_T_DHT,
    VW2_T_COUNT
} vw2_transform_t;

//! The order of the output: natural or scrambled. ANY is the wildcard of a migrated row.
typedef enum { VW2_ORD_ANY = -1, VW2_ORD_NAT = 0, VW2_ORD_SCR = 1 } vw2_ord_t;
//! The placement: in place or out of place. ANY is the wildcard of a migrated row.
typedef enum { VW2_PL_ANY  = -1, VW2_PL_IP   = 0, VW2_PL_OOP  = 1 } vw2_pl_t;
//! The direction. NONE means that the key states none.
typedef enum { VW2_DIR_NONE = 0, VW2_DIR_FWD = 1, VW2_DIR_BWD = 2 } vw2_dir_t;
/*!
 * @brief role= (format 1.1): what kind of row stands at a key.
 *
 * A row for the choices inside a plan and the row of the request itself can have the same
 * key otherwise; the role keeps them apart. It matches by equality everywhere, as dir does.
 * A ref= points to the row of a request unless it carries role=.
 * @verbatim
 *   (absent)    the winner of the request: the default, and every row from before 1.1
 *   comp        the choices inside the plan of one transform: the engine, its factors and
 *               its kernel forms (il/wisdom/wisdom2_oop_il.h). Without the role it would
 *               meet, at the same (t, n, q, ord, place), the row that says which family
 *               serves natural order out of place.
 *   method      the method of the interleaved prime engine, Rader or Bluestein, with its
 *               measured inner plan; in the float library also a split, with its side N1
 *               (vw2__prime_method_key). It is kept apart from the comp row at the same
 *               key: that of the request in place, in scrambled order.
 *   shortlist   the candidates of the 1D plan that a 2D plan runs as one of its passes:
 *               the first plans of the race at one thread for that length and placement,
 *               each written out whole (il/wisdom/wisdom2_child.h). It has the key of the
 *               1D request that it was measured as (t=c2c n=N q=1 ord=nat place=ip|oop
 *               lay=il), and it is never served to a 1D request: the role differs, and it
 *               lives in the 2D shard (vw2_shard_route).
 * @endverbatim
 * A new value of a key field that exists needs no new version: the check of the header
 * reads the major version only, and an older reader carries a row with a role that it does
 * not know as text.
 */
typedef enum { VW2_ROLE_NONE = 0, VW2_ROLE_COMP = 1, VW2_ROLE_METHOD = 2, VW2_ROLE_SHORTLIST = 3 } vw2_role_t;
/*!
 * @brief lay= (format 1.2): the layout of the caller's complex data.
 *
 * It is in the key as the placement is. The layout is a property of the caller's buffers and
 * never a result of planning: without it in the key, the rows of the split library and those
 * of the interleaved library meet at one key and replace one another. 0 means absent: every
 * row from before 1.2, and every request built by code that does not set it, which is what
 * a key cleared with memset states. It matches by equality in vw2_key_serves. The fallback
 * for the rows from before 1.2 is a second phase of vw2_lookup and not a wildcard in the
 * match: see vw2_lookup.
 * @verbatim
 *   VW2_LAY_SPLIT   two planes, re and im
 *   VW2_LAY_IL      interleaved
 *   VW2_LAY_LM      the interleaved lane-major batch: q = K transforms, with element e of
 *                   transform t at z[2 (e K + t)]. A key of its own, beside the row of the
 *                   contiguous batch of q = K.
 *   VW2_LAY_SLM     the split lane-major batch: q = K lanes, with element e of lane t at
 *                   re[e K + t], and im alike. A key of its own, as with VW2_LAY_LM.
 * @endverbatim
 */
typedef enum { VW2_LAY_ANY = 0, VW2_LAY_SPLIT = 1, VW2_LAY_IL = 2,
               VW2_LAY_SLM = 4,
               VW2_LAY_LM = 3
} vw2_lay_t;

/*! isa= (format 1.4): the instruction set of the build that measured the row
 *  (common/support/build_isa.h). The table of a build's store holds its own rows only
 *  (vw2_open). 0 means that no build is named: the private store of a part plan, whose rows
 *  travel inside the row of their parent and always have the build of the parent; and every
 *  request key. vw2_key_eq and vw2_key_serves do not compare it, because the table never
 *  holds two builds. A value that this reader does not know is carried as text. */
typedef enum { VW2_ISA_NONE = 0, VW2_ISA_AVX2 = 1, VW2_ISA_AVX512 = 2, VW2_ISA_SCALAR = 3 } vw2_isa_t;
//! The names of the isa= values, by vw2_isa_t.
static const char *const vw2_isa_name[] = { "", "avx2", "avx512", "scalar" };
//! Returns the vw2_isa_t of an isa= value; 0 when it is unknown.
static inline int vw2__isa_parse(const char *v)
{
    int i;
    for (i = 1; i < (int)(sizeof vw2_isa_name / sizeof vw2_isa_name[0]); i++)
        if (!strcmp(v, vw2_isa_name[i])) return i;
    return 0;
}
//! Returns the vw2_isa_t of this build.
static inline int vw2__build_isa(void) { return vw2__isa_parse(VFFT_ISA_NAME); }

/*! The rank of a source, src=, in the merge (README, sections 3.4 and 4.2). No src= means a
 *  race: a row just recorded. A value that this reader does not know ranks lowest: a kind of
 *  source from a later version must not replace measured rows. */
typedef enum { VW2_SRC_UNKNOWN = 0, VW2_SRC_SEED = 1, VW2_SRC_ENV = 2,
               VW2_SRC_RACE = 3 } vw2_src_t;

/*! How far a field of a row travels (README, section 4.3). STRUCTURAL: it holds on another
 *  machine, as an engine or a chain does. LOCAL: it is tied to the machine, as a choice of
 *  kernel variant or the width of a tile is; on another host that field is measured again
 *  while the rest of the row still serves. INFO: no decision reads it. */
typedef enum { VW2_FC_STRUCTURAL = 0, VW2_FC_LOCAL = 1, VW2_FC_INFO = 2 } vw2_fclass_t;

/*!
 * @brief The error codes. 0 is success.
 * @verbatim
 *   VW2_EOPEN       a file cannot be opened for reading; a missing file is not an error
 *   VW2_EVERSION    a wrong or missing header, or another major version: the file is
 *                   poisoned
 *   VW2_EREADONLY   a save was refused: the store or its directory cannot be written
 *   VW2_EPOISON     recording or saving was refused: the file failed to load
 *   VW2_EWILDCARD   a new row carried a wildcard without from=
 *   VW2_EMETRIC     a replacement across metrics or units was refused
 *   VW2_ERANK       a row of a lower source, or of an older date, was refused
 *   VW2_EKEY        a malformed key, or no row at the key
 *   VW2_EIO         a write or a replace failed; the old file is whole
 *   VW2_ENOMEM      memory ran out
 *   VW2_EVALUE      a name or a value of a token breaks the lexical rules
 *   VW2_EOWNED      recording was refused: the key belongs to another engine
 * @endverbatim
 */
enum {
    VW2_OK = 0,
    VW2_EOPEN      = -1,
    VW2_EVERSION   = -2,
    VW2_EREADONLY  = -3,
    VW2_EPOISON    = -4,
    VW2_EWILDCARD  = -5,
    VW2_EMETRIC    = -6,
    VW2_ERANK      = -7,
    VW2_EKEY       = -8,
    VW2_EIO        = -9,
    VW2_ENOMEM     = -10,
    VW2_EVALUE     = -11,
    VW2_EOWNED     = -12
};

//! @}

/*!
 * @name The key
 * @{
 */

#define VW2_MAX_DIMS 7 //!< ranks 1 to 7

/*!
 * @brief The key of a row: the problem that it answers.
 * @verbatim
 *   n          The extents in order: 64x128 and 128x64 are two keys.
 *   dir        Matches by equality everywhere: a row with no dir serves only a request with
 *              no dir (README, section 3.1).
 *   role       0 = absent = the winner of the request. Matches by equality, as dir does.
 *   lay        0 = absent: a row from before 1.2, or a caller that does not set it. Matches
 *              by equality in vw2_key_serves; vw2_lookup adds the second phase for the
 *              rows without it.
 *   nthreads   (format 1.3) The thread count that the row was measured at and serves. 0 =
 *              absent = one thread: every row from before 1.3, and every request at one
 *              thread. A row for several threads is a row of its own and complete alone: a
 *              lookup never crosses thread counts. Both matchers compare it (VW2__NT). A
 *              1.2 reader sees such a row as an unknown key token and carries it.
 *   isa        (format 1.4) The build that measured the row; 0 = none named: the row of a
 *              part plan, or a request. The matchers never compare it: the table of a
 *              store holds the rows of one build (vw2_open). A 1.3 reader carries the row
 *              as text.
 * @endverbatim
 */
typedef struct {
    uint8_t t;               //!< vw2_transform_t
    uint8_t rank;            //!< 1..7: the dimensions in n
    int32_t n[VW2_MAX_DIMS]; //!< the extents, in order
    int64_t q;               //!< the requested count; -1 = '*', on a migrated row
    int8_t  ord;             //!< vw2_ord_t; -1 = '*'
    int8_t  pl;              //!< vw2_pl_t; -1 = '*'
    uint8_t dir;             //!< vw2_dir_t; 0 = absent
    uint8_t role;            //!< vw2_role_t; 0 = absent
    uint8_t lay;             //!< vw2_lay_t; 0 = absent
    uint8_t nthreads;        //!< the thread count; 0 = absent = one
    uint8_t isa;             //!< vw2_isa_t; 0 = none named
} vw2_key_t;

//! The thread count that a key states: absent means one.
#define VW2__NT(k) ((k)->nthreads > 1 ? (int)(k)->nthreads : 1)

//! @}

/*!
 * @name A row
 * @{
 */

//! One token of a row, name=value, in section 1 (the payload) or 2 (the measure and the origin).
typedef struct { char *name; char *val; uint8_t sect; } vw2_tok_t;

/*! A row in memory: its key, its tokens, and the shard file that it lives in. `own` marks a
 *  row that this process recorded or changed; a load never sets it. It is what
 *  vw2_save_banked writes, and it is cleared when the shard of the row is saved. */
typedef struct {
    vw2_key_t  key;
    vw2_tok_t *tok;  int ntok, captok;
    int        shard; //!< the shard file that the row lives in
    uint8_t    own;   //!< 1 = recorded or changed by this process
} vw2_rec_t;

//! @}

/*!
 * @name The store
 * @{
 */

//! The shard files of a store, as indexes into vw2_shard_name.
#define VW2_SHARD_OOP    0
#define VW2_SHARD_STRIDE 1
#define VW2_SHARD_REAL   2
#define VW2_SHARD_PRIME  3
#define VW2_SHARD_2D     4
#define VW2_SHARD_3D     5
#define VW2_NSHARDS      6
/* wisdom2_quarantine.txt is only appended to, and never loaded into the table. The reader
 * consults exactly this table of shards: to keep a whole store in one file is a change of
 * this table alone, and not of the format (README, section 2.1). */

#ifdef VFFT_FLOAT
#define VW2_FILE_STEM "wisdom2f_" //!< every shard name of this library starts so
/* The float library: the rows of rank 1 go to the first shard, whatever their order and
 * placement, and those of rank 2 and above to the last two (vw2_shard_route). The other
 * entries keep the shape of the table, and their files are never created. */
static const char *vw2_shard_name[VW2_NSHARDS] = {
    "wisdom2f_oop.txt", "wisdom2f_scr.txt", "wisdom2f_real.txt",
    "wisdom2f_prime.txt", "wisdom2f_2d.txt", "wisdom2f_3d.txt"
};
#else
#define VW2_FILE_STEM "wisdom2_" //!< every shard name of this library starts so
static const char *vw2_shard_name[VW2_NSHARDS] = {
    "wisdom2_oop.txt", "wisdom2_scr.txt", "wisdom2_real.txt",
    "wisdom2_prime.txt", "wisdom2_2d.txt", "wisdom2_3d.txt"
};
#endif
/*! The shard names of the double library, in both libraries. The CPU folder that a store
 *  root picks is known by the stamps of these files (common/wisdom/wisdom2_folders.h), so
 *  the float library comes to the folder of the double library. */
static const char *vw2_shard_name_f64[VW2_NSHARDS] = {
    "wisdom2_oop.txt", "wisdom2_scr.txt", "wisdom2_real.txt",
    "wisdom2_prime.txt", "wisdom2_2d.txt", "wisdom2_3d.txt"
};
#ifdef VFFT_FLOAT
#define VW2_STAMP_NAMES vw2_shard_name_f64
#else
#define VW2_STAMP_NAMES vw2_shard_name
#endif

/* An old name. wisdom2_scr.txt was once wisdom2_stride.txt. The shard holds the 1D scrambled
 * chains and the inner plans of the trigonometric transforms (vw2_shard_route). A file with
 * the old name still loads, with a notice. A save always writes the new name, so a store
 * moves to it at its first write, and the old file is stale from then on. */
#ifdef VFFT_FLOAT
static const char *vw2_shard_name_legacy[VW2_NSHARDS] = {
    NULL, NULL, NULL, NULL, NULL, NULL
};
#else
static const char *vw2_shard_name_legacy[VW2_NSHARDS] = {
    NULL, "wisdom2_stride.txt", NULL, NULL, NULL, NULL
};
#endif

/*!
 * @brief An open store: the rows of one build in a table, and what goes through as text.
 * @verbatim
 *   writable    Guards the disk: the saves and the quarantine file. A row is always accepted
 *               in memory.
 *   cant_write  1 = vw2_open found that the directory cannot take the files of a save (it is
 *               missing, or the user may not write there), or a save of this process
 *               failed. The next save is still tried, and reports it. A create reads it
 *               before it measures something only to save it.
 *   build       The id of this build. It is written as bld= on every row recorded here; ""
 *               writes none.
 *   isa         The build whose rows are the table (vw2_isa_t), set by vw2_open. It is
 *               written as isa= on every row recorded here. 0 = a store that names no
 *               build: that of a part plan, which calloc clears.
 *   stamp_isa   The isa= of the stamp of the store, where the stamp is from before 1.4 (the
 *               first shard file that has one): the build of the rows without isa= in a
 *               shard file that carries no stamp itself.
 *   aside       The rows of other builds, as text with their isa= written in. They are
 *               never in the table, and they are written back at every save of their shard.
 *   meta        The text of the meta line: the CPU identity. It is taken from the files at
 *               the load, and vw2_set_meta sets it.
 * @endverbatim
 */
typedef struct {
    char       dir[512];              //!< the directory of the store
    vw2_rec_t *rec;  int nrec, caprec;
    char     **opaque[VW2_NSHARDS]; int nopq[VW2_NSHARDS], capopq[VW2_NSHARDS];
    uint8_t    poisoned[VW2_NSHARDS]; //!< 1 = the load of that file failed: it is never saved
    uint8_t    dirty[VW2_NSHARDS];    //!< 1 = the shard has changes to save
    uint8_t    present[VW2_NSHARDS];  //!< 1 = the file existed at the load
    uint8_t    writable;              //!< 1 = the disk may be written
    uint8_t    cant_write;            //!< 1 = a save is not expected to work
    char       build[64];             //!< the id of this build, for bld=
    uint8_t    isa;                   //!< the build whose rows are the table
    uint8_t    stamp_isa;             //!< the isa= of a stamp from before 1.4
    char     **aside[VW2_NSHARDS]; int nasd[VW2_NSHARDS], capasd[VW2_NSHARDS];
    char       meta[256];             //!< the meta line: the CPU identity
} vw2_store_t;

//! @}

/*!
 * @name The tables of names and rules
 * @{
 */

//! The names of the transforms, by vw2_transform_t.
static const char *vw2_t_name[VW2_T_COUNT] = {
    "?", "c2c", "r2c", "c2r", "dct1", "dct2", "dct3", "dct4",
    "dst1", "dst2", "dst3", "dst4", "dht"
};

/*! The legend of a file: one line for each rule, in the order of the rules, as fixed text
 *  (README, section 3.5). A save writes it at the head of every shard file, so a file that
 *  is written again has the same bytes there. */
static const char *vw2_legend[] = {
    "signpost: a verdict references its component recipe (ref=), never copies it",
    "q-vs-ran: q= is the REQUESTED quantity; ran= is the EXECUTED batch of the timing run",
    "metric: ns= is comparable only within identical metric= and units=; absent ns = informational",
    "lay: lay=split|il keys the CALLER's data layout (v1.2) - layout is a caller declaration like place=, never a strategy output; absent = a pre-1.2 record OR a shared-interior recipe (one engine serves both layouts - stamping a layout from the other door's timing would manufacture fake cells), served to concrete-lay requests as the fallback tier",
    "eng-on-nat: on ord=nat rows eng= names the WINNING family (zturn|k1|stride) since 2026-09-02; earlier rows carry eng=stride regardless (vintage, still served)",
    "wildcards: q=*/ord=*/place=* are migration-vintage only (from= required); fresh banks stamp concrete axes",
    "role: role=comp marks an engine-internal COMPONENT recipe; absent = the problem verdict at that key (equality-matched)",
    "isa: isa=avx2|avx512 keys the instruction set of the build that raced the row (v1.4); a build serves its own rows only and writes the others back as they are; absent = the isa= of the file's @meta (a file from before v1.4)",
    "evolution: new fields/axes land here as additive minor versions, never in frozen legacy files; reserved: sp_kv",
    "see src/core/wisdom2/README.md",
};
#define VW2_NLEGEND ((int)(sizeof vw2_legend / sizeof vw2_legend[0]))

/*! The registry of the fields (README, section 4.3): the name of a field and how far it
 *  travels. A field that is not listed is VW2_FC_INFO, which is safe: no decision reads it
 *  until it is listed. The name of a retired field is never used again. */
typedef struct { const char *name; uint8_t fclass; } vw2_field_t;
static const vw2_field_t vw2_fields[] = {
    { "eng",     VW2_FC_STRUCTURAL }, { "route",   VW2_FC_STRUCTURAL },
    { "chain",   VW2_FC_STRUCTURAL }, { "vars",    VW2_FC_STRUCTURAL },
    { "rowplan", VW2_FC_STRUCTURAL }, { "colplan", VW2_FC_STRUCTURAL },
    { "mode",    VW2_FC_STRUCTURAL }, { "ref",     VW2_FC_STRUCTURAL },
    { "path",    VW2_FC_STRUCTURAL }, { "b",       VW2_FC_STRUCTURAL },
    { "k_pad",   VW2_FC_STRUCTURAL }, { "m",       VW2_FC_STRUCTURAL },
    { "pad_me",  VW2_FC_STRUCTURAL },
    { "sp_route",VW2_FC_STRUCTURAL }, { "sp_pair", VW2_FC_STRUCTURAL },
    { "il_route",VW2_FC_STRUCTURAL }, { "il_pair", VW2_FC_STRUCTURAL },
    /* The flat chain: the chain is structural. The kernel forms of its stages are tied to the
     * machine, as every choice of kernel is: another host measures them again. */
    { "il_flat", VW2_FC_STRUCTURAL }, { "il_forms", VW2_FC_LOCAL }, { "il_tw", VW2_FC_LOCAL },
    //! ZTURN-T: the chain is the whole result.
    { "il_ztt",  VW2_FC_STRUCTURAL },
    //! ZCP: the chain. Its line blocks and its groups follow the caches, as its tile (il_tw) does.
    { "il_zcp",  VW2_FC_STRUCTURAL }, { "il_line", VW2_FC_LOCAL }, { "il_group", VW2_FC_LOCAL },
    //! FCP: whether its rows are turned, which depends on the caches too.
    { "il_turn", VW2_FC_LOCAL },
    //! ZCP on a lane-major batch: the chain, then how the batch is cut into pieces and threads.
    { "zcp",     VW2_FC_STRUCTURAL },
    { "ztile",   VW2_FC_LOCAL }, { "zlanes", VW2_FC_LOCAL }, { "zthr", VW2_FC_LOCAL }, { "zph", VW2_FC_LOCAL },
    /* ZTURN-T of the split library (eng=zts, at the natural request of the split layout): chain=
     * above is the result, and the tile follows the caches. */
    //! ZTURN-T of the split library: the blocked column form of the lane-major batch.
    { "tile",    VW2_FC_LOCAL },
    { "blk",     VW2_FC_LOCAL },
    { "t1p",     VW2_FC_STRUCTURAL },
    /* The stride family: the direction of the chain, and the three fields of a blocked
     * execute, which are written only when it is blocked. */
    { "dif",     VW2_FC_STRUCTURAL }, { "blocked", VW2_FC_STRUCTURAL },
    { "bsplit",  VW2_FC_STRUCTURAL }, { "bgroups", VW2_FC_STRUCTURAL },
    /* The chains of rank 2 and above: the kernel choice and the direction of each axis, beside
     * rowplan and colplan. 3D adds the axes ax0 and ax1; row* is then the innermost pass. */
    { "rowvars", VW2_FC_STRUCTURAL }, { "rowdif",  VW2_FC_STRUCTURAL },
    { "colvars", VW2_FC_STRUCTURAL }, { "coldif",  VW2_FC_STRUCTURAL },
    { "ax0plan", VW2_FC_STRUCTURAL }, { "ax0vars", VW2_FC_STRUCTURAL },
    { "ax0dif",  VW2_FC_STRUCTURAL }, { "ax1plan", VW2_FC_STRUCTURAL },
    { "ax1vars", VW2_FC_STRUCTURAL }, { "ax1dif",  VW2_FC_STRUCTURAL },
    /* The kv fields, zr_kv among them, choose kernel variants. Such a choice is tied to the
     * machine: on another host it is measured again and never carried over (README 4.3). */
    { "zr_kv",   VW2_FC_LOCAL },
    { "t2q",     VW2_FC_LOCAL }, { "kv",     VW2_FC_LOCAL },
    { "il_kv",   VW2_FC_LOCAL }, { "sp_kv",  VW2_FC_LOCAL }, //!< sp_kv is reserved
    //! 3D: the block of lanes of the first pass. It follows the caches; absent = the default.
    { "ablock",  VW2_FC_LOCAL },
    //! The winner between padding and a tail, in words: it follows from pad_me and q.
    { "pad_arm", VW2_FC_INFO }, { "il_arm", VW2_FC_INFO },
    { "ran",     VW2_FC_INFO }, { "ns",   VW2_FC_INFO }, { "metric", VW2_FC_INFO },
    { "units",   VW2_FC_INFO }, { "arms", VW2_FC_INFO }, { "src",    VW2_FC_INFO },
    { "bin",     VW2_FC_INFO }, { "date", VW2_FC_INFO }, { "host",   VW2_FC_INFO },
    { "l1d",     VW2_FC_INFO }, { "from", VW2_FC_INFO },
    /* The build that measured the row: <library version>-<commit>. vw2_bank writes it from the
     * id of the store's build (vw2_set_build). */
    { "bld",     VW2_FC_INFO },
};
#define VW2_NFIELDS ((int)(sizeof vw2_fields / sizeof vw2_fields[0]))

//! Returns the class of a field; VW2_FC_INFO for a name that is not listed.
static inline vw2_fclass_t vw2_field_class(const char *name)
{
    int i;
    for (i = 0; i < VW2_NFIELDS; i++)
        if (!strcmp(vw2_fields[i].name, name)) return (vw2_fclass_t)vw2_fields[i].fclass;
    return VW2_FC_INFO;
}

/*! The table of environment settings (README, section 5). It is data for the create: the
 *  module never applies it. shape: 1 = the setting forces a field, and the result is never
 *  recorded; 2 = it forces, and the row is recorded with a mark; 3 = it suppresses a field;
 *  4 = the store beats the setting, the one case where the order is the other way round. */
typedef struct { const char *env; int shape; const char *field; } vw2_envlaw_t;
static const vw2_envlaw_t vw2_env_law[] = {
    { "VFFT_ZR2C_ROUTE",  1, "route" },
    { "VFFT_R2C_ROUTE",   1, "route" },  //!< forces the engine of an R2C request
    { "VFFT_C2R_ROUTE",   1, "route" },  //!< forces the engine of a C2R request
    { "VFFT_IL_BKV",      1, "il_bkv" }, //!< forces the kernel form of the backward direction
    { "VFFT_SP_ROUTE",    1, "route" },
    { "VFFT_NO_ILBLK",    4, "il_kv" },
};
#define VW2_NENVLAW ((int)(sizeof vw2_env_law / sizeof vw2_env_law[0]))
/* Names of environment settings that are retired and never used again: VFFT_PROTO_WIS,
 * VFFT_PROTO_PAD_WIS, VFFT_WISDOM, VFFT_WARM, VFFT_NO_K1, VFFT_PROTO_WISDOM_OVERWRITE. */

//! @}

/*!
 * @name Small helpers
 * @{
 */

//! Returns a copy of s on the heap; NULL when memory runs out.
static inline char *vw2__strdup(const char *s)
{
    size_t n = strlen(s) + 1;
    char *p = (char *)vfft_plain_malloc(n);
    if (p) memcpy(p, s, n);
    return p;
}

//! Reports on standard error that memory ran out.
static inline void vw2__oom(void)
{
    fprintf(stderr, "[wisdom2] OUT OF MEMORY — store operation aborted\n");
}

/*! Returns the next token of *sp, split at spaces and tabs, and moves *sp past it; NULL at
 *  the end. It stands in for strtok_r, which is not declared on every platform. */
static inline char *vw2__tok(char **sp)
{
    char *s = *sp, *t;
    while (*s == ' ' || *s == '\t') s++;
    if (!*s) { *sp = s; return NULL; }
    t = s;
    while (*s && *s != ' ' && *s != '\t') s++;
    if (*s) *s++ = 0;
    *sp = s;
    return t;
}

//! Returns the vw2_transform_t of a name; VW2_T_NONE when it is unknown.
static inline int vw2__t_parse(const char *s)
{
    int i;
    for (i = 1; i < VW2_T_COUNT; i++)
        if (!strcmp(s, vw2_t_name[i])) return i;
    return VW2_T_NONE;
}

/*! Parses n=: "1024", "64x64" and so on. It refuses an 'x' with nothing after it, a tail that
 *  is not a digit, an extent of zero or below, a value above INT32_MAX, and a rank above
 *  VW2_MAX_DIMS. Returns 1 when the extents are in k. */
static inline int vw2__n_parse(const char *s, vw2_key_t *k)
{
    int rank = 0;
    const char *p = s;
    for (;;) {
        char *end;
        long long v;
        if (*p < '0' || *p > '9') return 0; //! a digit must stand here
        errno = 0;
        v = strtoll(p, &end, 10);
        if (errno == ERANGE || v <= 0 || v > INT32_MAX) return 0;
        if (rank >= VW2_MAX_DIMS) return 0;
        k->n[rank++] = (int32_t)v;
        if (*end == '\0') break;
        if (*end != 'x') return 0;
        p = end + 1; //! the loop asks for a digit again
    }
    k->rank = (uint8_t)rank;
    return 1;
}

//! Writes the extents of k as n= states them: 64x64.
static inline void vw2__n_format(const vw2_key_t *k, char *out, size_t cap)
{
    size_t off = 0; int i, r;
    out[0] = 0;
    for (i = 0; i < k->rank; i++) {
        r = snprintf(out + off, cap - off, "%s%d", i ? "x" : "", k->n[i]);
        if (r < 0 || (size_t)r >= cap - off) return; //! the text does not fit: stop
        off += (size_t)r;
    }
}

//! Returns 1 when two keys are equal, with a wildcard taken as a value.
static inline int vw2_key_eq(const vw2_key_t *a, const vw2_key_t *b)
{
    int i;
    if (a->t != b->t || a->rank != b->rank) return 0;
    for (i = 0; i < a->rank; i++) if (a->n[i] != b->n[i]) return 0;
    return a->q == b->q && a->ord == b->ord && a->pl == b->pl &&
           a->dir == b->dir && a->role == b->role && a->lay == b->lay &&
           VW2__NT(a) == VW2__NT(b); //! isa= is not compared: the table holds one build's rows
}

/*! Returns 1 when the row with key r serves the request req, with the wildcards of r. dir
 *  matches by strict equality (README, section 3.1). A request never carries a wildcard:
 *  vw2_lookup sees to that. */
static inline int vw2_key_serves(const vw2_key_t *r, const vw2_key_t *req)
{
    int i;
    if (r->t != req->t || r->rank != req->rank) return 0;
    for (i = 0; i < r->rank; i++) if (r->n[i] != req->n[i]) return 0;
    if (r->q   != -1 && r->q   != req->q)   return 0;
    if (r->ord != -1 && r->ord != req->ord) return 0;
    if (r->pl  != -1 && r->pl  != req->pl)  return 0;
    if (r->dir != req->dir) return 0;
    if (r->role != req->role) return 0;
    /* lay matches by strict equality, as dir and role do. A row with a layout never serves a
     * request without one: a reader that does not set the layout must see exactly the rows
     * that it saw before 1.2. A row without a layout serves a request with one only through
     * the second phase of vw2_lookup, and never here, so the order of the first phase stays
     * what it was before 1.2. */
    if (r->lay != req->lay) return 0;
    if (VW2__NT(r) != VW2__NT(req)) return 0; //! the thread count is a part of the key (1.3)
    return 1;
}

//! Returns 1 when a key carries a wildcard.
static inline int vw2_key_has_wildcard(const vw2_key_t *k)
{
    return k->q == -1 || k->ord == -1 || k->pl == -1;
}

/*! Returns 1 for a key whose only wildcard is q=*. Among the rows with wildcards, those come
 *  before the ones with ord=* or place=* (README, section 4.1). */
static inline int vw2__wild_q_only(const vw2_key_t *k)
{
    return k->q == -1 && k->ord != VW2_ORD_ANY && k->pl != VW2_PL_ANY;
}

//! @}

/*!
 * @name The tokens of a row
 * @{
 */

//! Returns the value of the token `name` of a row; NULL when the row has none.
static inline const char *vw2_rec_get(const vw2_rec_t *r, const char *name)
{
    int i;
    for (i = 0; i < r->ntok; i++)
        if (!strcmp(r->tok[i].name, name)) return r->tok[i].val;
    return NULL;
}

/*! The lexical rules (README, section 3): a name and a value are bare tokens, not empty, with
 *  no white space and no '|', and a name has no '='. Returns 1 when both pass. */
static inline int vw2__lex_ok(const char *name, const char *val)
{
    const char *p;
    if (!name || !name[0] || !val || !val[0]) return 0;
    for (p = name; *p; p++)
        if (*p == ' ' || *p == '\t' || *p == '|' || *p == '=') return 0;
    for (p = val; *p; p++)
        if (*p == ' ' || *p == '\t' || *p == '|') return 0;
    return 1;
}

/*! Sets the token `name` of a row. A token that exists takes the new value and keeps its
 *  section; a new one goes to section sect. Returns VW2_OK, VW2_EVALUE or VW2_ENOMEM. */
static inline int vw2_rec_set(vw2_rec_t *r, int sect, const char *name, const char *val)
{
    int i;
    char *nn, *nv;
    if (!vw2__lex_ok(name, val)) {
        fprintf(stderr, "[wisdom2] token refused: '%s=%s' violates the lexical rules "
                        "(bare tokens only)\n", name ? name : "?", val ? val : "?");
        return VW2_EVALUE;
    }
    for (i = 0; i < r->ntok; i++)
        if (!strcmp(r->tok[i].name, name)) {
            nv = vw2__strdup(val);
            if (!nv) { vw2__oom(); return VW2_ENOMEM; }
            free(r->tok[i].val);
            r->tok[i].val = nv;
            return VW2_OK;
        }
    if (r->ntok == r->captok) {
        int nc = r->captok ? r->captok * 2 : 8;
        vw2_tok_t *nt = (vw2_tok_t *)vfft_plain_realloc(r->tok, (size_t)nc * sizeof *nt);
        if (!nt) { vw2__oom(); return VW2_ENOMEM; }
        r->tok = nt; r->captok = nc;
    }
    nn = vw2__strdup(name);
    nv = vw2__strdup(val);
    if (!nn || !nv) { free(nn); free(nv); vw2__oom(); return VW2_ENOMEM; }
    r->tok[r->ntok].name = nn;
    r->tok[r->ntok].val  = nv;
    r->tok[r->ntok].sect = (uint8_t)sect;
    r->ntok++;
    return VW2_OK;
}

//! Removes one token from a row; nothing happens when the row has none of that name.
static inline void vw2__rec_del(vw2_rec_t *r, const char *name)
{
    int i;
    for (i = 0; i < r->ntok; i++)
        if (!strcmp(r->tok[i].name, name)) {
            free(r->tok[i].name); free(r->tok[i].val);
            memmove(&r->tok[i], &r->tok[i + 1], (size_t)(r->ntok - i - 1) * sizeof r->tok[0]);
            r->ntok--;
            return;
        }
}

//! Frees the tokens of a row.
static inline void vw2_rec_free(vw2_rec_t *r)
{
    int i;
    for (i = 0; i < r->ntok; i++) { free(r->tok[i].name); free(r->tok[i].val); }
    free(r->tok);
    r->tok = NULL; r->ntok = r->captok = 0;
}

//! Returns the rank of the source of a row, for the merge.
static inline int vw2__src_rank(const vw2_rec_t *r)
{
    const char *s = vw2_rec_get(r, "src");
    if (!s) return VW2_SRC_RACE; //! absent = just recorded = a race
    if (!strcmp(s, "race") || !strcmp(s, "migrated")) return VW2_SRC_RACE;
    if (!strcmp(s, "env") || !strncmp(s, "env:", 4))  return VW2_SRC_ENV;
    if (!strcmp(s, "seed"))                            return VW2_SRC_SEED;
    return VW2_SRC_UNKNOWN;      //! a later kind of source never replaces measured rows
}

//! Returns 1 for a row with src=seed.
static inline int vw2__is_seed(const vw2_rec_t *r)
{
    const char *s = vw2_rec_get(r, "src");
    return s && !strcmp(s, "seed");
}

/*! The merge rule (README, section 4.2): the rank of the source first. Returns VW2_OK when nw
 *  may replace inc, else the code of the rule that refuses it. */
static inline int vw2__merge_allows(const vw2_rec_t *inc, const vw2_rec_t *nw)
{
    int ri = vw2__src_rank(inc), rn = vw2__src_rank(nw);
    if (rn < ri) return VW2_ERANK;
    if (rn > ri) return VW2_OK; //! a higher rank replaces without condition
    {
        //! Equal rank, the date: the newer wins, and a dated row beats one without a date.
        const char *id = vw2_rec_get(inc, "date"), *nd = vw2_rec_get(nw, "date");
        if (id && !nd) return VW2_ERANK;
        if (id && nd && strcmp(nd, id) < 0) return VW2_ERANK;
    }
    {
        /* Equal rank, the metric: another metric or unit, or none where the present row is
         * measured, is refused (README, section 3.4). */
        const char *im = vw2_rec_get(inc, "metric"), *nm = vw2_rec_get(nw, "metric");
        const char *iu = vw2_rec_get(inc, "units"),  *nu = vw2_rec_get(nw, "units");
        if (im && (!nm || strcmp(im, nm))) return VW2_EMETRIC;
        if (iu && (!nu || strcmp(iu, nu))) return VW2_EMETRIC;
    }
    return VW2_OK;
}

//! @}

/*!
 * @name Parsing and writing a key
 * @{
 */

/*! Parses the key section of a row. Returns 1 when the key is owned; 0 to carry the whole
 *  line as text, for an unknown transform or an unknown key token, where the parser refuses
 *  and does not guess (README, section 3.1); -1 when the key is malformed, which the caller
 *  carries as text as well. */
static inline int vw2__key_parse(char *sect, vw2_key_t *k)
{
    char *tok, *p = sect;
    int have_t = 0, have_n = 0, have_q = 0, have_ord = 0, have_pl = 0;
    memset(k, 0, sizeof *k);
    k->dir = VW2_DIR_NONE;
    while ((tok = vw2__tok(&p)) != NULL) {
        char *eq = strchr(tok, '=');
        if (!eq) return -1;
        *eq = 0;
        {
            const char *v = eq + 1;
            if (!strcmp(tok, "t")) {
                int t = vw2__t_parse(v);
                if (t == VW2_T_NONE) return 0; //! an unknown transform
                k->t = (uint8_t)t; have_t = 1;
            } else if (!strcmp(tok, "n")) {
                if (!vw2__n_parse(v, k)) return -1;
                have_n = 1;
            } else if (!strcmp(tok, "q")) {
                if (!strcmp(v, "*")) k->q = -1;
                else {
                    char *end;
                    errno = 0;
                    k->q = strtoll(v, &end, 10);
                    if (errno == ERANGE || end == v || *end != '\0' || k->q <= 0) return -1;
                }
                have_q = 1;
            } else if (!strcmp(tok, "ord")) {
                if (!strcmp(v, "*")) k->ord = VW2_ORD_ANY;
                else if (!strcmp(v, "nat")) k->ord = VW2_ORD_NAT;
                else if (!strcmp(v, "scr")) k->ord = VW2_ORD_SCR;
                else return -1;
                have_ord = 1;
            } else if (!strcmp(tok, "place")) {
                if (!strcmp(v, "*")) k->pl = VW2_PL_ANY;
                else if (!strcmp(v, "ip"))  k->pl = VW2_PL_IP;
                else if (!strcmp(v, "oop")) k->pl = VW2_PL_OOP;
                else return -1;
                have_pl = 1;
            } else if (!strcmp(tok, "dir")) {
                if (!strcmp(v, "fwd")) k->dir = VW2_DIR_FWD;
                else if (!strcmp(v, "bwd")) k->dir = VW2_DIR_BWD;
                else return -1;
            } else if (!strcmp(tok, "role")) {
                if (!strcmp(v, "comp")) k->role = VW2_ROLE_COMP;
                else if (!strcmp(v, "method")) k->role = VW2_ROLE_METHOD;
                else if (!strcmp(v, "shortlist")) k->role = VW2_ROLE_SHORTLIST;
                else return 0; //! a role of a later version: carried as text
            } else if (!strcmp(tok, "lay")) {
                if      (!strcmp(v, "split")) k->lay = VW2_LAY_SPLIT;
                else if (!strcmp(v, "il"))    k->lay = VW2_LAY_IL;
                else if (!strcmp(v, "lm"))    k->lay = VW2_LAY_LM;
                else if (!strcmp(v, "slm"))   k->lay = VW2_LAY_SLM;
                else return 0; //! a layout of a later version: carried as text
            } else if (!strcmp(tok, "nthreads")) {
                char *end;
                long t = strtol(v, &end, 10);
                if (end == v || *end != '\0' || t < 1 || t > 255) return -1;
                k->nthreads = (uint8_t)(t > 1 ? t : 0);
            } else if (!strcmp(tok, "isa")) {
                const int a = vw2__isa_parse(v);
                if (!a) return 0; //! an unknown instruction set: carried as text
                k->isa = (uint8_t)a;
            } else {
                return 0;         //! an unknown key token: carried as text, never seen
            }
        }
    }
    return (have_t && have_n && have_q && have_ord && have_pl) ? 1 : -1;
}

//! Writes a key as its text: the key section of a row.
static inline void vw2__key_format(const vw2_key_t *k, char *out, size_t cap)
{
    char nb[64];
    size_t off = 0; int r;
    vw2__n_format(k, nb, sizeof nb);
#define VW2__CAT(...) do { r = snprintf(out + off, cap - off, __VA_ARGS__); \
    if (r < 0 || (size_t)r >= cap - off) { return; } off += (size_t)r; } while (0)
    VW2__CAT("t=%s n=%s ", vw2_t_name[k->t], nb);
    if (k->q == -1) VW2__CAT("q=* ");
    else            VW2__CAT("q=%lld ", (long long)k->q);
    VW2__CAT("ord=%s ", k->ord == VW2_ORD_ANY ? "*" : (k->ord == VW2_ORD_NAT ? "nat" : "scr"));
    VW2__CAT("place=%s", k->pl == VW2_PL_ANY ? "*" : (k->pl == VW2_PL_IP ? "ip" : "oop"));
    if (k->dir != VW2_DIR_NONE)
        VW2__CAT(" dir=%s", k->dir == VW2_DIR_FWD ? "fwd" : "bwd");
    if (k->role != VW2_ROLE_NONE)
        VW2__CAT(" role=%s", k->role == VW2_ROLE_METHOD ? "method" : k->role == VW2_ROLE_SHORTLIST ? "shortlist" : "comp");
    if (k->lay != VW2_LAY_ANY)
        VW2__CAT(" lay=%s", k->lay == VW2_LAY_SPLIT ? "split" : k->lay == VW2_LAY_LM ? "lm"
                                                                   : k->lay == VW2_LAY_SLM ? "slm" : "il");
    if (k->nthreads > 1)
        VW2__CAT(" nthreads=%d", (int)k->nthreads);
    if (k->isa)
        VW2__CAT(" isa=%s", vw2_isa_name[k->isa]);
#undef VW2__CAT
}

/*! Parses a ref= value (README, section 3.3): "cell(t=c2c,n=4096,q=1,ord=scr,place=oop)". It
 *  is always a whole key. Returns 1 when it parses. */
static inline int vw2_ref_parse(const char *val, vw2_key_t *k)
{
    char buf[192];
    size_t n = strlen(val);
    if (n < 7 || n >= sizeof buf) return 0;
    if (strncmp(val, "cell(", 5) || val[n - 1] != ')') return 0;
    memcpy(buf, val + 5, n - 6);
    buf[n - 6] = 0;
    { char *c; for (c = buf; *c; c++) if (*c == ',') *c = ' '; }
    return vw2__key_parse(buf, k) == 1;
}

//! @}

/*!
 * @name The shard of a row
 * @{
 */

/*! Returns the shard file of a key, for a new row. The choice of a shard matters to the
 *  writing only and never to the meaning; it may look at eng= for the prime shard (README,
 *  section 2.1). A save writes a row where it lives and never chooses again. */
static inline int vw2_shard_route(const vw2_key_t *k, const char *eng)
{
    if (k->rank == 2) return VW2_SHARD_2D;
    if (k->rank >= 3) return VW2_SHARD_3D;
    //! The candidates of a pass of a 2D plan: with the 2D rows, never a 1D row.
    if (k->role == VW2_ROLE_SHORTLIST) return VW2_SHARD_2D;
#ifdef VFFT_FLOAT
    (void)eng;
    return VW2_SHARD_OOP; //! the float library: one file for rank 1, whatever the order and the placement
#endif
    if (eng && (!strcmp(eng, "bluestein") || !strcmp(eng, "rader"))) return VW2_SHARD_PRIME;
    if (k->t == VW2_T_R2C || k->t == VW2_T_C2R) return VW2_SHARD_REAL;
    if (k->t == VW2_T_C2C) {
        /* A row for natural order lives with the rows of the engines that serve the order:
         * every 1D complex row with ord=nat, in place or out of place, is in the oop shard.
         * The scr shard holds what its name says: the scrambled chains, and the inner plans
         * of the trigonometric transforms. */
        if (k->ord == VW2_ORD_NAT) return VW2_SHARD_OOP;
        return (k->pl == VW2_PL_IP) ? VW2_SHARD_STRIDE : VW2_SHARD_OOP;
    }
    if (k->t >= VW2_T_DCT1 && k->t <= VW2_T_DST4)
        return VW2_SHARD_REAL; //! DCT and DST, types I to IV: a real FFT does the work
    return VW2_SHARD_STRIDE;   //! the other trigonometric transforms
}

//! @}

/*!
 * @name The rows of other builds
 * @{
 */

//! Adds a row of another build, as text, to the aside list of its shard.
static inline int vw2__aside_push(vw2_store_t *s, int shard, const char *line)
{
    if (s->nasd[shard] == s->capasd[shard]) {
        int nc = s->capasd[shard] ? s->capasd[shard] * 2 : 64;
        char **np = (char **)vfft_plain_realloc(s->aside[shard], (size_t)nc * sizeof *np);
        if (!np) { vw2__oom(); return VW2_ENOMEM; }
        s->aside[shard] = np; s->capasd[shard] = nc;
    }
    s->aside[shard][s->nasd[shard]] = vw2__strdup(line);
    if (!s->aside[shard][s->nasd[shard]]) { vw2__oom(); return VW2_ENOMEM; }
    s->nasd[shard]++;
    return VW2_OK;
}
//! Returns the length of the key text of a row, "@cell <key>", up to its first " | " mark.
static inline size_t vw2__line_keylen(const char *line)
{
    const char *p = strstr(line, " | ");
    return p ? (size_t)(p - line) : strlen(line);
}
//! Returns 1 when the aside list of the shard holds a row with the key text of this line.
static inline int vw2__aside_has_key(const vw2_store_t *s, int shard, const char *line)
{
    const size_t n = vw2__line_keylen(line);
    int i;
    for (i = 0; i < s->nasd[shard]; i++)
        if (vw2__line_keylen(s->aside[shard][i]) == n && !strncmp(s->aside[shard][i], line, n)) return 1;
    return 0;
}

//! @}

/*!
 * @name Lines carried as text
 * @{
 */

//! Adds a line that the parser does not own to the list that its shard carries as text.
static inline int vw2__opaque_push(vw2_store_t *s, int shard, const char *line)
{
    if (s->nopq[shard] == s->capopq[shard]) {
        int nc = s->capopq[shard] ? s->capopq[shard] * 2 : 8;
        char **np = (char **)vfft_plain_realloc(s->opaque[shard], (size_t)nc * sizeof *np);
        if (!np) { vw2__oom(); return VW2_ENOMEM; }
        s->opaque[shard] = np; s->capopq[shard] = nc;
    }
    s->opaque[shard][s->nopq[shard]] = vw2__strdup(line);
    if (!s->opaque[shard][s->nopq[shard]]) { vw2__oom(); return VW2_ENOMEM; }
    s->nopq[shard]++;
    return VW2_OK;
}

//! @}

/*!
 * @name Parsing and writing a row
 * @{
 */

/*! Parses one row. Returns 1 when it is owned, 0 to carry the line as text, VW2_ENOMEM when
 *  memory runs out. The token "-" marks an empty section: this module writes it, and skips
 *  it here. Any other token without a value, or a name given twice, makes the whole line
 *  text: it is carried as it is and never cut. */
static inline int vw2__cell_parse(const char *line, vw2_rec_t *rec)
{
    char *body = vw2__strdup(line + 6); //! skips "@cell "
    char *p1, *p2, *sect, *tok;
    int owned, sectid;
    if (!body) { vw2__oom(); return VW2_ENOMEM; }
    p1 = strstr(body, " | ");
    if (!p1) { free(body); return 0; }
    *p1 = 0;
    p2 = strstr(p1 + 3, " | ");
    if (p2) *p2 = 0;

    owned = vw2__key_parse(body, &rec->key);
    if (owned != 1) { free(body); vw2_rec_free(rec); return 0; }

    for (sectid = 1; sectid <= 2; sectid++) {
        sect = (sectid == 1) ? p1 + 3 : (p2 ? p2 + 3 : NULL);
        if (!sect) break;
        while ((tok = vw2__tok(&sect)) != NULL) {
            char *eq = strchr(tok, '=');
            int rc;
            if (!eq) {
                if (!strcmp(tok, "-")) continue;         //! the mark of an empty section
                free(body); vw2_rec_free(rec); return 0; //! a token without a value
            }
            *eq = 0;
            if (vw2_rec_get(rec, tok)) {                 //! a name given twice
                free(body); vw2_rec_free(rec); return 0;
            }
            rc = vw2_rec_set(rec, sectid, tok, eq + 1);
            if (rc == VW2_EVALUE) { free(body); vw2_rec_free(rec); return 0; }
            if (rc != VW2_OK)     { free(body); vw2_rec_free(rec); return VW2_ENOMEM; }
        }
    }
    free(body);
    return 1;
}

/*! Writes one row. An empty section is written as "-", so that the sections of a row read
 *  back as they were (README, section 3). Returns 0, or VW2_EIO on any error of writing. */
static inline int vw2__cell_emit(FILE *f, const vw2_rec_t *r)
{
    char kb[192];
    int i, first;
    vw2__key_format(&r->key, kb, sizeof kb);
    if (fprintf(f, "@cell %s", kb) < 0) return VW2_EIO;
    for (i = 0, first = 1; i < r->ntok; i++)
        if (r->tok[i].sect == 1) {
            if (fprintf(f, first ? " | %s=%s" : " %s=%s", r->tok[i].name, r->tok[i].val) < 0)
                return VW2_EIO;
            first = 0;
        }
    if (first && fprintf(f, " | -") < 0) return VW2_EIO;
    for (i = 0, first = 1; i < r->ntok; i++)
        if (r->tok[i].sect == 2) {
            if (fprintf(f, first ? " | %s=%s" : " %s=%s", r->tok[i].name, r->tok[i].val) < 0)
                return VW2_EIO;
            first = 0;
        }
    if (first && fprintf(f, " | -") < 0) return VW2_EIO;
    if (fputc('\n', f) == EOF) return VW2_EIO;
    return 0;
}

//! @}

/*!
 * @name Loading
 * @{
 */

//! Writes the path of a shard file of the store.
static inline void vw2__path(const vw2_store_t *s, int shard, char *out, size_t cap)
{
    snprintf(out, cap, "%s/%s", s->dir, vw2_shard_name[shard]);
}

/*! Reads one line of any length. Returns the line without its end of line, which the caller
 *  frees; NULL at the end of the file, or when memory runs out, and then *oom is set. */
static inline char *vw2__readline(FILE *f, int *oom)
{
    size_t cap = 4096, len = 0;
    char *buf = (char *)vfft_plain_malloc(cap);
    if (!buf) { *oom = 1; return NULL; }
    for (;;) {
        if (!fgets(buf + len, (int)(cap - len), f)) {
            if (len == 0) { free(buf); return NULL; }
            break;
        }
        len += strlen(buf + len);
        if (len && buf[len - 1] == '\n') break;
        if (cap - len < 2) {
            char *nb = (char *)vfft_plain_realloc(buf, cap *= 2);
            if (!nb) { free(buf); *oom = 1; return NULL; }
            buf = nb;
        }
    }
    while (len && (buf[len - 1] == '\n' || buf[len - 1] == '\r')) buf[--len] = 0;
    return buf;
}

/*! Returns the isa= of a stamp from before 1.4: that of the first shard file of dir whose
 *  header has a meta line with isa=; 0 = none. Only the lines of the headers are read. */
static inline int vw2__dir_stamp_isa(const char *dir)
{
    int shard;
    for (shard = 0; shard < VW2_NSHARDS; shard++) {
        char path[640], line[1024];
        FILE *f;
        snprintf(path, sizeof path, "%s/%s", dir, vw2_shard_name[shard]);
        f = fopen(path, "rb");
        if (!f) continue;
        while (fgets(line, sizeof line, f)) {
            const char *a;
            if (!strncmp(line, "@cell ", 6)) break;
            if (strncmp(line, "@meta ", 6) || !(a = strstr(line, " isa="))) continue;
            {
                char v[16];
                size_t k = 0;
                a += 5;
                while (*a && *a != ' ' && *a != '\r' && *a != '\n' && k + 1 < sizeof v) v[k++] = *a++;
                v[k] = '\0';
                fclose(f);
                return vw2__isa_parse(v);
            }
        }
        fclose(f);
    }
    return 0;
}

/*! Loads one shard file into the store. Returns VW2_OK, VW2_EVERSION (the file is poisoned)
 *  or VW2_ENOMEM. A missing file is VW2_OK, with present = 0. It never touches a temporary
 *  file: those are removed at the open only. */
static inline int vw2__load_shard(vw2_store_t *s, int shard)
{
    char path[640];
    char *line;
    FILE *f;
    int first = 1, oom = 0, rc = VW2_OK;
    //! The build that the meta line of this file names: a stamp from before 1.4.
    int file_isa = 0;

    vw2__path(s, shard, path, sizeof path);
    f = fopen(path, "rb");
    if (!f && vw2_shard_name_legacy[shard]) { //! the old name: see vw2_shard_name_legacy
        snprintf(path, sizeof path, "%s/%s", s->dir,
                 vw2_shard_name_legacy[shard]);
        f = fopen(path, "rb");
        if (f)
            fprintf(stderr, "[wisdom2] %s: loaded legacy %s; saves write %s\n",
                    s->dir, vw2_shard_name_legacy[shard],
                    vw2_shard_name[shard]);
    }
    if (!f) return VW2_OK; //! a missing file is an empty one
    s->present[shard] = 1;

    while ((line = vw2__readline(f, &oom)) != NULL) {
        if (first) {
            int maj = -1, min = -1;
            first = 0;
            if (strncmp(line, VW2_MAGIC " ", sizeof VW2_MAGIC) != 0 ||
                sscanf(line + sizeof VW2_MAGIC, "%d.%d", &maj, &min) != 2 ||
                maj != VW2_MAJOR) {
                fprintf(stderr, "[wisdom2] REFUSED %s: bad or unsupported header '%s' "
                                "(want " VW2_MAGIC " %d.x) — file poisoned, no banking/saving to it\n",
                        path, line, VW2_MAJOR);
                s->poisoned[shard] = 1;
                free(line);
                fclose(f);
                return VW2_EVERSION;
            }
            free(line);
            continue;
        }
        if (!line[0] || line[0] == '#') { free(line); continue; }
        if (!strncmp(line, "@legend", 7) && (line[7] == ' ' || line[7] == '\0')) { free(line); continue; }
        if (!strncmp(line, "@meta", 5) && (line[5] == ' ' || line[5] == '\0')) {
            if (!s->meta[0] && line[5] == ' ')
                snprintf(s->meta, sizeof s->meta, "%s", line + 6);
            //! isa= in an old stamp: the build of the rows of this file that name none.
            {
                const char *a = strstr(line, " isa=");
                if (a) {
                    char v[16];
                    size_t k = 0;
                    a += 5;
                    while (*a && *a != ' ' && k + 1 < sizeof v) v[k++] = *a++;
                    v[k] = '\0';
                    file_isa = vw2__isa_parse(v);
                }
            }
            free(line);
            continue;
        }
        if (!strncmp(line, "@cell ", 6)) {
            vw2_rec_t rec;
            int r;
            memset(&rec, 0, sizeof rec);
            r = vw2__cell_parse(line, &rec);
            /* A row from before 1.4 takes the build of the stamp of its file; else that of the
             * stamp of its store, for a shard written with no stamp; else that of this store. */
            if (r == 1 && !rec.key.isa)
                rec.key.isa = (uint8_t)(file_isa ? file_isa : s->stamp_isa ? s->stamp_isa : s->isa);
            if (r == 1 && s->isa && rec.key.isa != s->isa) {
                //! Another build's row: set aside as text, with isa= written into its key.
                char *t = NULL;
                const int had = strstr(line, " isa=") != NULL && strstr(line, " isa=") < strstr(line, " | ");
                if (!had) {
                    const size_t kl = vw2__line_keylen(line), ll = strlen(line);
                    const char *nm = vw2_isa_name[rec.key.isa];
                    t = (char *)vfft_plain_malloc(ll + strlen(nm) + 6);
                    if (!t) { vw2__oom(); vw2_rec_free(&rec); free(line); fclose(f); return VW2_ENOMEM; }
                    memcpy(t, line, kl);
                    sprintf(t + kl, " isa=%s%s", nm, line + kl);
                }
                vw2_rec_free(&rec);
                if (vw2__aside_push(s, shard, t ? t : line) != VW2_OK) { free(t); free(line); fclose(f); return VW2_ENOMEM; }
                free(t);
            } else if (r == 1) {
                if (s->nrec == s->caprec) {
                    int nc = s->caprec ? s->caprec * 2 : 64;
                    vw2_rec_t *nr = (vw2_rec_t *)vfft_plain_realloc(s->rec, (size_t)nc * sizeof *nr);
                    if (!nr) { vw2__oom(); vw2_rec_free(&rec); free(line); fclose(f); return VW2_ENOMEM; }
                    s->rec = nr; s->caprec = nc;
                }
                rec.shard = shard;
                s->rec[s->nrec++] = rec;
            } else if (r == 0) {
                if (vw2__opaque_push(s, shard, line) != VW2_OK) { free(line); fclose(f); return VW2_ENOMEM; }
            } else { free(line); fclose(f); return VW2_ENOMEM; }
        } else {
            //! An unknown directive, or a kind of row from a later version: carried as text.
            if (vw2__opaque_push(s, shard, line) != VW2_OK) { free(line); fclose(f); return VW2_ENOMEM; }
        }
        free(line);
    }
    fclose(f);
    if (oom) return VW2_ENOMEM;
    if (first) {
        /* The file existed and had no header line: zero bytes, or cut short by a crash. It is
         * never taken as empty without a word (README, section 3). */
        fprintf(stderr, "[wisdom2] REFUSED %s: empty or headerless file — poisoned, "
                        "no banking/saving to it\n", path);
        s->poisoned[shard] = 1;
        return VW2_EVERSION;
    }
    return rc;
}

//! @}

/*!
 * @name The thread count of old rows
 * @{
 */

/*! Returns the thread count that an old row was measured at; 0 for none. Before 1.3 a row
 *  said that with a token of its payload, one for each family of engines. *tag2 gets the
 *  second such token of a real row, the one for C2R, where the row has both. */
static inline int vw2__nt_tag_of(const vw2_rec_t *r, const char **tag2)
{
    const char *v;
    *tag2 = NULL;
    if ((v = vw2_rec_get(r, "cmtt")) != NULL)      { *tag2 = vw2_rec_get(r, "cmtt_c2r"); return atoi(v); }
    if ((v = vw2_rec_get(r, "cmtt_c2r")) != NULL)  return atoi(v);
    if ((v = vw2_rec_get(r, "axt")) != NULL)       return atoi(v);
    if ((v = vw2_rec_get(r, "il_mt_t")) != NULL)   return atoi(v);
    if ((v = vw2_rec_get(r, "il_mt_ip_t")) != NULL) return atoi(v);
    if ((v = vw2_rec_get(r, "pqt")) != NULL)       return atoi(v);
    return 0;
}

/*! Splits each old row that carries a result for T threads into the row for one thread and
 *  a row with nthreads=T. On the new row the tokens with a T suffix take their plain names,
 *  and the tokens that named T are dropped. The row for one thread loses every token of the
 *  threaded result. Returns the number of rows that were split. */
static inline int vw2__migrate_nthreads(vw2_store_t *s)
{
    //! The threaded tokens: dropped from the row for one thread, kept by the row for T.
    static const char *const MT[] = {
        "cmt", "cmts", "cmtf", "mtarm", "msw", "nls", "mtns",
        "cmt_c2r", "il_mt", "il_mt_tw", "il_mtsb", "il_mt_ip", "il_mtsb_ip",
        "pq", "pqn", "pq_c2r", "pqn_c2r", NULL };
    //! The tokens that name T: dropped everywhere.
    static const char *const TAG[] = { "cmtt", "cmtt_c2r", "axt", "axns", "il_mt_t", "il_mt_ip_t", "pqt", NULL };
    /* The 2D tokens with a T suffix: renamed to the plain name on the row for T, and dropped
     * from the row for one thread. */
    static const char *const TWIN[][2] = {
        { "rot", "ro" }, { "wlt", "wl" }, { "swt", "sw" }, { "rbkt", "rbk" },
        { "turnt", "turn" }, { "cskt", "csk" }, { NULL, NULL } };
    int i, j, split = 0;
    const int n0 = s->nrec;
    for (i = 0; i < n0; i++) {
        vw2_rec_t *r = &s->rec[i];
        vw2_rec_t nr;
        const char *tag2;
        int T = vw2__nt_tag_of(r, &tag2);
        if (T < 2 || r->key.nthreads) continue;
        if (s->poisoned[r->shard]) continue;
        memset(&nr, 0, sizeof nr);
        nr.key = r->key;
        nr.key.nthreads = (uint8_t)T;
        /* The row for T exists already: the store was split once, and saved with the tokens of
         * the row for one thread intact. Those tokens go, and nothing is added. */
        {
            int k, have = 0;
            for (k = 0; k < s->nrec; k++)
                if (vw2_key_eq(&s->rec[k].key, &nr.key)) { have = 1; break; }
            if (have) {
                for (j = 0; TAG[j]; j++) vw2__rec_del(r, TAG[j]);
                for (j = 0; MT[j]; j++) vw2__rec_del(r, MT[j]);
                for (j = 0; TWIN[j][0]; j++) vw2__rec_del(r, TWIN[j][0]);
                s->dirty[r->shard] = 1;
                r->own = 1;
                continue;
            }
        }
        for (j = 0; j < r->ntok; j++) {
            const char *nm = r->tok[j].name;
            int k, skip = 0;
            for (k = 0; TAG[k]; k++) if (!strcmp(nm, TAG[k])) skip = 1;
            for (k = 0; TWIN[k][0]; k++) if (!strcmp(nm, TWIN[k][0])) { nm = TWIN[k][1]; break; }
            if (skip) continue;
            if (vw2_rec_set(&nr, r->tok[j].sect, nm, r->tok[j].val) != VW2_OK) { vw2_rec_free(&nr); return split; }
        }
        /* A token with a T suffix replaces the plain token of the same name. It is set again
         * here, last, so that it wins whatever the order of the tokens in the row. */
        {
            int k;
            for (k = 0; TWIN[k][0]; k++) {
                const char *v = vw2_rec_get(r, TWIN[k][0]);
                if (!v) continue;
                vw2__rec_del(&nr, TWIN[k][1]);
                if (vw2_rec_set(&nr, 1, TWIN[k][1], v) != VW2_OK) { vw2_rec_free(&nr); return split; }
                if (!strcmp(TWIN[k][0], "wlt")) { vw2__rec_del(&nr, "tf"); vw2_rec_set(&nr, 1, "tf", atoi(v) > 0 ? "1" : "0"); }
            }
            //! The time of the result for T, where the race kept one.
            {
                const char *v = vw2_rec_get(r, "axns");
                if (!v) v = vw2_rec_get(r, "mtns");
                if (v) { vw2__rec_del(&nr, "ns"); vw2_rec_set(&nr, 2, "ns", v); }
            }
            /* A real row whose two directions were measured at different thread counts: this
             * row keeps the direction measured at T, and has no result for the other one. */
            if (tag2 && atoi(tag2) != T) vw2__rec_del(&nr, "cmt_c2r");
        }
        //! The row for one thread loses the threaded result.
        for (j = 0; TAG[j]; j++) vw2__rec_del(r, TAG[j]);
        for (j = 0; MT[j]; j++) vw2__rec_del(r, MT[j]);
        for (j = 0; TWIN[j][0]; j++) vw2__rec_del(r, TWIN[j][0]);
        if (s->nrec == s->caprec) {
            int nc = s->caprec ? s->caprec * 2 : 64;
            vw2_rec_t *grown = (vw2_rec_t *)vfft_plain_realloc(s->rec, (size_t)nc * sizeof *grown);
            if (!grown) { vw2__oom(); vw2_rec_free(&nr); return split; }
            s->rec = grown; s->caprec = nc;
            r = &s->rec[i];
        }
        nr.shard = r->shard;
        nr.own = 1;
        r->own = 1;
        s->rec[s->nrec++] = nr;
        s->dirty[r->shard] = 1;
        split++;
    }
    return split;
}

//! @}

/*!
 * @name The lock of the store
 * @{
 */

/* One lock for each directory of a store. A save holds it across its read, merge and
 * replace, and the open holds it while it removes old temporary files. It is a lock of the
 * operating system on <dir>/wisdom2.lock (LockFileEx, flock): a holder that dies releases
 * it, and nothing is ever broken by a process id. The file stays in the directory.
 * vw2__lock_ex waits up to wait_ms, and 0 means one try. VW2_LOCK_NONE means that the lock
 * was not taken: another process held it past the wait, or, with *cant_open set, the
 * directory cannot hold the file because it is missing or cannot be written. */
#if defined(_WIN32)
typedef HANDLE vw2_lock_t;
#  define VW2_LOCK_NONE INVALID_HANDLE_VALUE
#else
typedef int vw2_lock_t;
#  define VW2_LOCK_NONE (-1)
#endif
#define VW2_LOCK_NAME "wisdom2.lock"
#define VW2_SAVE_LOCK_WAIT_MS 10000 //!< a save takes tens of milliseconds

//! Takes the lock of the store in dir: see the note above.
static inline vw2_lock_t vw2__lock_ex(const char *dir, int wait_ms, int *cant_open)
{
    char p[640];
    if (cant_open) *cant_open = 0;
    snprintf(p, sizeof p, "%s/" VW2_LOCK_NAME, dir);
#if defined(_WIN32)
    {
        HANDLE h = CreateFileA(p, GENERIC_READ | GENERIC_WRITE,
                               FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                               NULL, OPEN_ALWAYS, FILE_ATTRIBUTE_NORMAL, NULL);
        const ULONGLONG t0 = GetTickCount64();
        if (h == INVALID_HANDLE_VALUE) { if (cant_open) *cant_open = 1; return VW2_LOCK_NONE; }
        for (;;) {
            OVERLAPPED ov;
            memset(&ov, 0, sizeof ov);
            if (LockFileEx(h, LOCKFILE_EXCLUSIVE_LOCK | LOCKFILE_FAIL_IMMEDIATELY, 0, 1, 0, &ov))
                return h;
            if (GetTickCount64() - t0 >= (ULONGLONG)(wait_ms > 0 ? wait_ms : 0)) { CloseHandle(h); return VW2_LOCK_NONE; }
            Sleep(10);
        }
    }
#else
    {
        int fd = open(p, O_RDWR | O_CREAT, 0644);
        struct timespec a, n;
        if (fd < 0) { if (cant_open) *cant_open = 1; return VW2_LOCK_NONE; }
        clock_gettime(CLOCK_MONOTONIC, &a);
        for (;;) {
            struct timespec ts = { 0, 10 * 1000000L };
            if (flock(fd, LOCK_EX | LOCK_NB) == 0) return fd;
            clock_gettime(CLOCK_MONOTONIC, &n);
            if ((n.tv_sec - a.tv_sec) * 1000L + (n.tv_nsec - a.tv_nsec) / 1000000L >= (long)wait_ms) { close(fd); return VW2_LOCK_NONE; }
            nanosleep(&ts, NULL);
        }
    }
#endif
}

//! Takes the lock of the store, with no report of why it was not taken.
static inline vw2_lock_t vw2__lock(const char *dir, int wait_ms)
{
    return vw2__lock_ex(dir, wait_ms, NULL);
}

//! Releases the lock; VW2_LOCK_NONE is ignored.
static inline void vw2__unlock(vw2_lock_t l)
{
    if (l == VW2_LOCK_NONE) return;
#if defined(_WIN32)
    {
        OVERLAPPED ov;
        memset(&ov, 0, sizeof ov);
        UnlockFileEx(l, 0, 1, 0, &ov);
        CloseHandle(l);
    }
#else
    flock(l, LOCK_UN);
    close(l);
#endif
}

//! @}

/*!
 * @name Opening a store, and its stamps
 * @{
 */

/*! Removes every temporary file "<shard>.tmp*" that a dead writer left: at the open only,
 *  never during the reading of a save. It takes the lock of the store without a wait, and
 *  removes nothing when the lock is held: a save in progress owns a live temporary file. */
static inline void vw2__sweep_tmps(const char *dir)
{
#if defined(_WIN32)
    char pat[640], full[900];
    WIN32_FIND_DATAA fd;
    HANDLE h;
    snprintf(pat, sizeof pat, "%s/" VW2_FILE_STEM "*.txt.tmp*", dir);
    h = FindFirstFileA(pat, &fd);
    if (h == INVALID_HANDLE_VALUE) return; //! nothing to remove: no lock file is made
    {
        vw2_lock_t lk = vw2__lock(dir, 0);
        if (lk != VW2_LOCK_NONE) {
            do {
                snprintf(full, sizeof full, "%s/%s", dir, fd.cFileName);
                remove(full);
            } while (FindNextFileA(h, &fd));
            vw2__unlock(lk);
        }
    }
    FindClose(h);
#else
    DIR *d = opendir(dir);
    struct dirent *e;
    char full[900];
    vw2_lock_t lk = VW2_LOCK_NONE;
    int tried = 0;
    if (!d) return;
    while ((e = readdir(d)) != NULL) {
        const char *n = e->d_name;
        if (!strncmp(n, VW2_FILE_STEM, sizeof VW2_FILE_STEM - 1) && strstr(n, ".txt.tmp")) {
            if (!tried) { lk = vw2__lock(dir, 0); tried = 1; }
            if (lk == VW2_LOCK_NONE) break;
            snprintf(full, sizeof full, "%s/%s", dir, n);
            remove(full);
        }
    }
    vw2__unlock(lk);
    closedir(d);
#endif
}

/*! Removes rows with the same key in two shards, which an older choice of shards left. The
 *  merge rule decides. The loser leaves the memory, and its shard is marked dirty, so that
 *  the next save removes the old line from the disk. */
static inline void vw2__dedup_loaded(vw2_store_t *s)
{
    int i, j;
    for (i = 0; i < s->nrec; i++)
        for (j = i + 1; j < s->nrec; j++) {
            int loser;
            if (!vw2_key_eq(&s->rec[i].key, &s->rec[j].key)) continue;
            loser = (vw2__merge_allows(&s->rec[i], &s->rec[j]) == VW2_OK) ? i : j;
            fprintf(stderr, "[wisdom2] duplicate key across shards (%s vs %s) — "
                            "keeping the merge-law winner, shard marked for scrub\n",
                    vw2_shard_name[s->rec[i].shard], vw2_shard_name[s->rec[j].shard]);
            s->dirty[s->rec[loser].shard] = 1;
            vw2_rec_free(&s->rec[loser]);
            s->rec[loser] = s->rec[s->nrec - 1];
            s->nrec--;
            i--; //! look at the row that moved into this slot
            break;
        }
}

/*!
 * @brief Opens the store.
 *
 * With dir NULL the directory is $VFFT_WISDOM_DIR, else the default that the build compiled
 * in (VFFT_WISDOM_DIR_DEFAULT: the src/wisdom folder of the tree), else ".". The compiled
 * default opens as it is asked: the winner of a create is saved there. Only the "." of a
 * build that knows no store is never written, because a process must not leave wisdom files
 * in whatever directory it runs in; its winners stay in memory.
 *
 * @param s         the store to fill
 * @param dir       the directory, or NULL
 * @param writable  1 to allow saves. It guards the disk, and never the recording of a row.
 * @return VW2_OK, or the first error of a shard file: VW2_EVERSION or VW2_ENOMEM
 */
static inline int vw2_open(vw2_store_t *s, const char *dir, int writable)
{
    int i, worst = VW2_OK;
    memset(s, 0, sizeof *s);
    s->isa = (uint8_t)vw2__build_isa(); //! the table holds this build's rows only
    if (!dir || !dir[0]) {
        const char *e = getenv("VFFT_WISDOM_DIR");
        if (e && e[0]) dir = e;
        else {
#ifdef VFFT_WISDOM_DIR_DEFAULT
            dir = VFFT_WISDOM_DIR_DEFAULT;
#else
            dir = ".";
            if (writable) {
                fprintf(stderr, "[wisdom2] no wisdom directory (VFFT_WISDOM_DIR unset, none "
                                "compiled in) — winners are kept for this process only\n");
                writable = 0;
            }
#endif
        }
    }
    if (strlen(dir) >= sizeof s->dir) {
        fprintf(stderr, "[wisdom2] wisdom dir path too long — store opened READ-ONLY on '.'\n");
        dir = ".";
        writable = 0;
    }
    snprintf(s->dir, sizeof s->dir, "%s", dir);
    s->writable = (uint8_t)(writable ? 1 : 0);
    s->stamp_isa = (uint8_t)vw2__dir_stamp_isa(s->dir); //! for the rows of a file with no stamp
    vw2__sweep_tmps(s->dir);
    for (i = 0; i < VW2_NSHARDS; i++) {
        int r = vw2__load_shard(s, i);
        if (r != VW2_OK && worst == VW2_OK) worst = r;
    }
    vw2__dedup_loaded(s);
    /* A row that lives in a shard other than the one that vw2_shard_route now gives its key
     * moves: in memory now, on the disk at the next save. Both shards are dirty, so the old
     * one loses the row and the new one gets it. A row stays where either shard is poisoned. */
    {
        int moved = 0;
        for (i = 0; i < s->nrec; i++) {
            int want = vw2_shard_route(&s->rec[i].key,
                                       vw2_rec_get(&s->rec[i], "eng"));
            if (want == s->rec[i].shard) continue;
            if (s->poisoned[want] || s->poisoned[s->rec[i].shard]) continue;
            s->dirty[s->rec[i].shard] = 1;
            s->dirty[want] = 1;
            s->rec[i].shard = want;
            s->rec[i].own = 1;
            moved++;
        }
        if (moved)
            fprintf(stderr, "[wisdom2] %s: %d record(s) rehomed to their "
                            "routed shard (saved on next writable save)\n",
                    s->dir, moved);
    }
    /* The thread count at the load (1.3). A row from before 1.3 carried its result for T
     * threads in its payload, with a token that named T (cmtt=, il_mt_t=, pqt=, and the 2D
     * tokens with a T suffix). It is split into the row for one thread and a row with
     * nthreads=T that carries that result in the plain tokens. As with a moved row: in
     * memory now, on the disk at the next save. */
    {
        int split = vw2__migrate_nthreads(s);
        if (split)
            fprintf(stderr, "[wisdom2] %s: %d threaded verdict(s) split into their "
                            "own nthreads= rows (saved on next writable save)\n",
                    s->dir, split);
    }
    {
        int aside = 0, cant_open = 0;
        for (i = 0; i < VW2_NSHARDS; i++) aside += s->nasd[i];
        /* The message says "writable" only of a folder that can take the files of the store.
         * The lock file is the test, as a save makes it: a folder that is missing, or is a
         * file, or is read-only, cannot open it. Such a folder gets no word here; the first
         * save reports it once, when a winner is lost. */
        if (s->writable)
        {
            vw2_lock_t lk = vw2__lock_ex(s->dir, 0, &cant_open);
            vw2__unlock(lk);
            s->cant_write = (uint8_t)cant_open;
        }
        fprintf(stderr, "[wisdom2] %s: %d record(s) loaded%s%s%s\n", s->dir, s->nrec,
                !s->writable ? ", read-only" : cant_open ? "" : ", writable",
                worst == VW2_EVERSION ? ", SOME FILES POISONED" : "",
                aside ? " (and rows of other builds, kept)" : "");
    }
    return worst;
}

//! Frees everything that the store holds, and clears it.
static inline void vw2_close(vw2_store_t *s)
{
    int i, j;
    for (i = 0; i < s->nrec; i++) vw2_rec_free(&s->rec[i]);
    free(s->rec);
    for (j = 0; j < VW2_NSHARDS; j++) {
        for (i = 0; i < s->nopq[j]; i++) free(s->opaque[j][i]);
        free(s->opaque[j]);
        for (i = 0; i < s->nasd[j]; i++) free(s->aside[j][i]);
        free(s->aside[j]);
    }
    memset(s, 0, sizeof *s);
}

/*! Sets the stamp that the header of each file carries: the CPU identity, which
 *  common/support/cpu_identity.h builds. A load takes it from the files as well. */
static inline void vw2_set_meta(vw2_store_t *s, const char *meta)
{
    snprintf(s->meta, sizeof s->meta, "%s", meta ? meta : "");
}

/*! Sets the id of this build: the version of the library and the commit of its sources
 *  (vfft.c). A store that has one writes bld=<id> on every row that it records, and on every
 *  row of which it changes a field: the build that measured it. A row is served whatever
 *  its bld=. The mark is there so that the rows of an older build can be listed and
 *  measured again (vfft_wisdom_report). A row with no bld= was recorded before the mark
 *  existed, and counts as older than any build. */
static inline void vw2_set_build(vw2_store_t *s, const char *id)
{
    snprintf(s->build, sizeof s->build, "%s", id ? id : "");
}

//! Writes the value of key= in a stamp into out. Returns 1 when the stamp has the field.
static inline int vw2__meta_field(const char *meta, const char *key, char *out, size_t n)
{
    const size_t kl = strlen(key);
    const char *p = meta;
    while (*p) {
        while (*p == ' ') p++;
        if (!strncmp(p, key, kl) && p[kl] == '=') {
            size_t k = 0;
            p += kl + 1;
            while (*p && *p != ' ' && k + 1 < n) out[k++] = *p++;
            out[k] = '\0';
            return 1;
        }
        while (*p && *p != ' ') p++;
    }
    if (n) out[0] = '\0';
    return 0;
}

/*! Writes a stamp without its isa= field into out: the stamps from before 1.4 named the
 *  build as well as the machine. */
static inline void vw2__meta_without_isa(const char *meta, char *out, size_t n)
{
    size_t k = 0;
    const char *p = meta;
    if (!n) return;
    while (*p) {
        const char *w;
        while (*p == ' ') p++;
        if (!*p) break;
        w = p;
        while (*p && *p != ' ') p++;
        if (!strncmp(w, "isa=", 4)) continue;
        if (k && k + 1 < n) out[k++] = ' ';
        while (w < p && k + 1 < n) out[k++] = *w++;
    }
    out[k] = '\0';
}

/*! Returns 1 when `stamp` and `identity` name the same machine. Equal strings do; so do two
 *  that differ only in the isa= field that the stamps from before 1.4 carried, because the
 *  identity names the machine only. The identity of a virtual machine, which carries vm=,
 *  shows core counts of its own: a stamp with the same host and caches then names the CPU
 *  that the virtual machine runs on. */
static inline int vw2_meta_same_machine(const char *stamp, const char *identity)
{
    static const char *const hw[] = { "host", "l1d", "l2", "l3" };
    char a[256], b[256];
    int i;
    if (!strcmp(stamp, identity)) return 1;
    vw2__meta_without_isa(stamp, a, sizeof a);
    vw2__meta_without_isa(identity, b, sizeof b);
    if (!strcmp(a, b)) return 1;
    if (!vw2__meta_field(identity, "vm", a, sizeof a)) return 0;
    for (i = 0; i < 4; i++)
        if (!vw2__meta_field(stamp, hw[i], a, sizeof a) || !vw2__meta_field(identity, hw[i], b, sizeof b) || strcmp(a, b))
            return 0;
    return 1;
}

/*! Returns 1 when `stamp` is a stamp of the CPU that `identity` names. The same machine is
 *  (vw2_meta_same_machine). So is a stamp from before the identity carried the caches and
 *  the core counts, which has no pcores= field, when its host= agrees: it names the same
 *  CPU with less detail, and the save replaces it with the full identity. */
static inline int vw2_meta_same_cpu(const char *stamp, const char *identity)
{
    char a[64], b[64];
    if (vw2_meta_same_machine(stamp, identity)) return 1;
    if (vw2__meta_field(stamp, "pcores", a, sizeof a)) return 0;
    if (!vw2__meta_field(stamp, "host", a, sizeof a) || !vw2__meta_field(identity, "host", b, sizeof b) || strcmp(a, b)) return 0;
    return 1;
}

/*! Turns the guard of the disk on or off. The create applies the setting of the
 *  configuration here; a tool passes writable at the open. The function sets the flag and
 *  checks nothing: a caller must not turn it on for a store that the open made read-only
 *  because it knew no directory. */
static inline void vw2_set_writable(vw2_store_t *s, int on)
{
    s->writable = (uint8_t)(on ? 1 : 0);
}

/*! Points the store at another directory, for an explicit save to a directory
 *  (vfft_wisdom_save(w, dir)). Every shard is marked dirty, so the whole table goes to the
 *  new place. The rows in memory are kept, and the old directory is not touched again. */
static inline void vw2_repoint(vw2_store_t *s, const char *dir)
{
    int i;
    if (!dir || !dir[0] || strlen(dir) >= sizeof s->dir) return;
    snprintf(s->dir, sizeof s->dir, "%s", dir);
    s->writable = 1;
    s->cant_write = 0; //! not known of the new directory
    for (i = 0; i < VW2_NSHARDS; i++) {
        s->poisoned[i] = 0; //! a new directory: the poisoned marks belong to the old files
        s->dirty[i] = 1;
    }
    for (i = 0; i < s->nrec; i++) s->rec[i].own = 1;
}

//! @}

/*!
 * @name Lookup
 * @{
 */

/*! The rule of a ref= with no target (README, section 3.3): a row whose ref= names a key
 *  that the table does not hold, or that does not parse, is not served. It is reported on
 *  standard error, and the lookup goes on as if the row were absent. Returns 1 for a row
 *  that may be served. */
static inline int vw2__ref_ok(const vw2_store_t *s, const vw2_rec_t *r)
{
    const char *v = vw2_rec_get(r, "ref");
    vw2_key_t tk;
    int i;
    if (!v) return 1;
    if (!vw2_ref_parse(v, &tk)) {
        fprintf(stderr, "[wisdom2] dangling ref (unparseable '%s') — verdict treated as MISS\n", v);
        return 0;
    }
    for (i = 0; i < s->nrec; i++)
        if (vw2_key_eq(&s->rec[i].key, &tk)) return 1;
    fprintf(stderr, "[wisdom2] dangling ref (target absent) — verdict treated as MISS\n");
    return 0;
}

/*! One phase of the lookup (README, section 4.1, steps 1 and 2): the exact key first, then
 *  the rows with wildcards, those with q=* alone before those with ord=* or place=*. A seed
 *  row is never served. An environment setting that forces an engine comes before all of
 *  this, in the caller: this module stores, and does not choose engines. */
static inline const vw2_rec_t *vw2__lookup_phase(const vw2_store_t *s,
                                                 const vw2_key_t *req)
{
    int i, pass;
    for (i = 0; i < s->nrec; i++) //! 1: the exact key
        if (!vw2_key_has_wildcard(&s->rec[i].key) && vw2_key_eq(&s->rec[i].key, req)) {
            if (vw2__is_seed(&s->rec[i])) continue;
            if (!vw2__ref_ok(s, &s->rec[i])) continue;
            return &s->rec[i];
        }
    for (pass = 0; pass < 2; pass++) //! 2: the wildcards
        for (i = 0; i < s->nrec; i++) {
            const vw2_rec_t *r = &s->rec[i];
            if (!vw2_key_has_wildcard(&r->key)) continue;
            if (pass == 0 && !vw2__wild_q_only(&r->key)) continue;
            if (pass == 1 &&  vw2__wild_q_only(&r->key)) continue;
            if (!vw2_key_serves(&r->key, req)) continue;
            if (vw2__is_seed(r)) continue;
            if (!vw2__ref_ok(s, r)) continue;
            return r;
        }
    return NULL; //! no row serves the request
}

//! Returns the row that serves the request, or NULL; a request with a wildcard is refused.
static inline const vw2_rec_t *vw2_lookup(const vw2_store_t *s, const vw2_key_t *req)
{
    const vw2_rec_t *hit;
    if (vw2_key_has_wildcard(req)) {
        fprintf(stderr, "[wisdom2] lookup refused: request key carries a wildcard\n");
        return NULL;
    }
    hit = vw2__lookup_phase(s, req);
    /* The second phase, for the layout (1.2). A request with a layout that found nothing asks
     * again without one, which by the strict equality of vw2_key_serves matches only the rows
     * from before 1.2. It is two phases and never a wildcard in the match, for two reasons.
     * A row with the layout always comes before the old row for both layouts that it
     * replaces. And the old rows keep their own order, exact before wildcard: a store can
     * hold an exact old row and an old row with q=* whose il_kv differ, and a wildcard in the
     * match would turn their order round. A request without a layout never comes here: for
     * it the first phase is the lookup of before 1.2. The lane-major layouts, lm and slm,
     * never ask again: they came after 1.2, so no row without a layout is theirs. The row
     * without a layout at their n and q is that of the contiguous batch, and its chain=
     * reads like that of a lane-major row. */
    if (!hit && req->lay != VW2_LAY_ANY && req->lay != VW2_LAY_LM && req->lay != VW2_LAY_SLM) {
        vw2_key_t fb = *req;
        fb.lay = VW2_LAY_ANY;
        hit = vw2__lookup_phase(s, &fb);
    }
    return hit;
}

/*! Steps through the rows of the table: *cursor starts at 0. For a caller that takes the rows
 *  near a request as proposals for a race, and never as results. The caller filters them. */
static inline const vw2_rec_t *vw2_scan(const vw2_store_t *s, int *cursor)
{
    if (*cursor < 0 || *cursor >= s->nrec) return NULL;
    return &s->rec[(*cursor)++];
}

//! @}

/*!
 * @name Recording a row
 * @{
 */

/*! Puts a row into the table at a given shard: the row replaces the one with its key, by the
 *  merge rule, or it is added. The save uses this for its merge. It checks no guard and no
 *  wildcard: those belong to vw2_bank. On success the tokens of the row move into the
 *  store, and *rec is cleared. */
static inline int vw2__bank_pinned(vw2_store_t *s, vw2_rec_t *rec, int shard)
{
    int i;
    for (i = 0; i < s->nrec; i++) {
        int rc;
        if (!vw2_key_eq(&s->rec[i].key, &rec->key)) continue;
        rc = vw2__merge_allows(&s->rec[i], rec);
        if (rc != VW2_OK) return rc;
        {
            /* A replacement of equal rank that changes the engine is reported: a migration
             * that folds two rows into one shows here (README, section 4.2). */
            const char *ie = vw2_rec_get(&s->rec[i], "eng"), *ne = vw2_rec_get(rec, "eng");
            if (ie && ne && strcmp(ie, ne))
                fprintf(stderr, "[wisdom2] note: replacement changes eng=%s -> eng=%s "
                                "on an existing cell\n", ie, ne);
        }
        if (s->rec[i].shard != shard) s->dirty[s->rec[i].shard] = 1; //! its old shard loses it
        vw2_rec_free(&s->rec[i]);
        s->rec[i] = *rec;
        s->rec[i].shard = shard;
        s->dirty[shard] = 1;
        memset(rec, 0, sizeof *rec);
        return VW2_OK;
    }
    if (s->nrec == s->caprec) {
        int nc = s->caprec ? s->caprec * 2 : 64;
        vw2_rec_t *nr = (vw2_rec_t *)vfft_plain_realloc(s->rec, (size_t)nc * sizeof *nr);
        if (!nr) { vw2__oom(); return VW2_ENOMEM; }
        s->rec = nr; s->caprec = nc;
    }
    rec->shard = shard;
    s->rec[s->nrec++] = *rec;
    s->dirty[shard] = 1;
    memset(rec, 0, sizeof *rec);
    return VW2_OK;
}

/*! Records a row: the rule of the wildcards, the choice of the shard, then the table. The
 *  row is always accepted in memory: a store that cannot be written keeps the winner and
 *  serves it for its process, and the guard of the disk is the save's. The row is marked as
 *  this process's own. On success the store owns the tokens of the row, which the caller
 *  must not free then. */
static inline int vw2_bank(vw2_store_t *s, vw2_rec_t *rec)
{
    int shard;
    if (vw2_key_has_wildcard(&rec->key) && !vw2_rec_get(rec, "from")) {
        fprintf(stderr, "[wisdom2] bank refused: wildcard key without from= "
                        "(wildcards are migration-vintage only)\n");
        return VW2_EWILDCARD;
    }
    shard = vw2_shard_route(&rec->key, vw2_rec_get(rec, "eng"));
    if (s->poisoned[shard]) {
        fprintf(stderr, "[wisdom2] bank refused: %s is poisoned (unreadable header)\n",
                vw2_shard_name[shard]);
        return VW2_EPOISON;
    }
    rec->own = 1;
    rec->key.isa = s->isa; //! the build that recorded it; 0 in the store of a part plan
    if (s->build[0]) (void)vw2_rec_set(rec, 2, "bld", s->build);
    return vw2__bank_pinned(s, rec, shard);
}

/*! Clears the marks of the rows that this process recorded so far, so that the save of a
 *  create never writes them: they stay in memory and serve. For winners that were measured
 *  under conditions that the library knows were bad (common/support/race_scope.h). The
 *  explicit save of everything, vw2_save, is not affected. */
static inline void vw2_disown(vw2_store_t *s)
{
    int i;
    for (i = 0; i < s->nrec; i++) s->rec[i].own = 0;
}

/*! Sets one field of the payload on the row at `key` (README, section 4.2). The row stays in
 *  the shard that it lives in. Returns VW2_EKEY when the table has no such row. */
static inline int vw2_update_field(vw2_store_t *s, const vw2_key_t *key,
                                   const char *name, const char *val)
{
    int i;
    for (i = 0; i < s->nrec; i++)
        if (vw2_key_eq(&s->rec[i].key, key)) {
            int r;
            if (s->poisoned[s->rec[i].shard]) return VW2_EPOISON;
            r = vw2_rec_set(&s->rec[i], 1, name, val);
            if (r == VW2_OK) {
                s->dirty[s->rec[i].shard] = 1;
                s->rec[i].own = 1;
                if (s->build[0]) (void)vw2_rec_set(&s->rec[i], 2, "bld", s->build);
            }
            return r;
        }
    return VW2_EKEY;
}

//! @}

/*!
 * @name Saving
 * @{
 */

//! Writes the header of a shard file: the format line, the legend, and the meta line.
static inline int vw2__emit_header(FILE *f, const vw2_store_t *s)
{
    int i;
    if (fprintf(f, VW2_MAGIC " %d.%d\n", VW2_MAJOR, VW2_MINOR) < 0) return VW2_EIO;
    for (i = 0; i < VW2_NLEGEND; i++)
        if (fprintf(f, "@legend %s\n", vw2_legend[i]) < 0) return VW2_EIO;
    if (s->meta[0] && fprintf(f, "@meta %s\n", s->meta) < 0) return VW2_EIO;
    return 0;
}

//! Puts the temporary file in the place of the shard file, in one step.
static inline int vw2__replace_file(const char *tmp, const char *path)
{
#if defined(_WIN32)
    /* A reader that holds the shard file open, in this process or another, blocks the replace
     * with a sharing violation for as long as it reads. Such a hold lasts from milliseconds
     * to a few seconds, so the replace is tried again for about 3 seconds before the caller
     * gives the save up. */
    int tries = 0;
    while (!MoveFileExA(tmp, path, MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)) {
        const DWORD e = GetLastError();
        if ((e != ERROR_SHARING_VIOLATION && e != ERROR_ACCESS_DENIED && e != ERROR_LOCK_VIOLATION) || ++tries > 60)
            return VW2_EIO;
        Sleep(50);
    }
#else
    if (rename(tmp, path) != 0) return VW2_EIO;
#endif
    return VW2_OK;
}

/*!
 * @brief The save (README, section 4.2): only the dirty shards, each merged with the file on
 *        the disk and replaced in one step.
 *
 * Every write is checked: any failure removes the temporary file and leaves the old file
 * whole. A row that this store holds in another shard is removed from the copy of this
 * shard on the disk. The whole save runs under the lock of the store. After the save of a
 * shard its rows are no longer `own`: they are the rows of the disk.
 *
 * @param s             the store
 * @param own_only      1 to write only the rows that this process recorded
 *                      (vw2_save_banked); 0 for every row of a dirty shard (vw2_save)
 * @param lock_wait_ms  how long to wait for the lock
 * @return VW2_OK, or the last error of a shard
 */
static inline int vw2__save(vw2_store_t *s, int own_only, int lock_wait_ms)
{
    int shard, i, j, rc = VW2_OK;
    vw2_lock_t lk;
    if (!s->writable) { fprintf(stderr, "[wisdom2] save refused: read-only\n"); return VW2_EREADONLY; }
    for (shard = 0; shard < VW2_NSHARDS; shard++)
        if (s->dirty[shard]) break;
    if (shard == VW2_NSHARDS) return VW2_OK; //! nothing to write
    {
        int cant_open = 0;
        lk = vw2__lock_ex(s->dir, lock_wait_ms, &cant_open);
        if (lk == VW2_LOCK_NONE && cant_open)
            return VW2_EREADONLY; //! no directory to write: the caller reports it once
        if (lk == VW2_LOCK_NONE) {
            fprintf(stderr, "[wisdom2] save FAILED: the store lock %s/" VW2_LOCK_NAME " is held by "
                            "another process\n", s->dir);
            return VW2_EIO;
        }
    }
    for (shard = 0; shard < VW2_NSHARDS; shard++) {
        char path[640], tmp[720];
        FILE *f;
        vw2_store_t disk;
        int err = 0, lrc;

        if (!s->dirty[shard]) continue;
        if (s->poisoned[shard]) { rc = VW2_EPOISON; continue; }

        //! The merge starts from the file as it is on the disk now; it may have changed.
        memset(&disk, 0, sizeof disk);
        snprintf(disk.dir, sizeof disk.dir, "%s", s->dir);
        disk.writable = 1;
        disk.isa = s->isa; //! the disk's rows of other builds go to disk.aside, as they are now
        disk.stamp_isa = s->stamp_isa;
        lrc = vw2__load_shard(&disk, shard);
        if (lrc != VW2_OK) { vw2_close(&disk); rc = (lrc == VW2_EVERSION) ? VW2_EPOISON : lrc; continue; }

        //! Rows whose key this store holds in another shard leave the copy of the disk.
        for (j = 0; j < disk.nrec; j++)
            for (i = 0; i < s->nrec; i++)
                if (s->rec[i].shard != shard &&
                    vw2_key_eq(&s->rec[i].key, &disk.rec[j].key)) {
                    vw2_rec_free(&disk.rec[j]);
                    disk.rec[j] = disk.rec[disk.nrec - 1];
                    disk.nrec--;
                    j--;
                    break;
                }

        //! The rows of this store go over that copy, at this shard: no shard is chosen again.
        for (i = 0; i < s->nrec && !err; i++) {
            vw2_rec_t cp; int t, copy_ok = 1;
            if (s->rec[i].shard != shard) continue;
            if (own_only && !s->rec[i].own) continue;
            memset(&cp, 0, sizeof cp);
            cp.key = s->rec[i].key;
            for (t = 0; t < s->rec[i].ntok; t++)
                if (vw2_rec_set(&cp, s->rec[i].tok[t].sect, s->rec[i].tok[t].name,
                                s->rec[i].tok[t].val) != VW2_OK) { copy_ok = 0; break; }
            if (!copy_ok) { vw2_rec_free(&cp); err = 1; break; }
            if (vw2__bank_pinned(&disk, &cp, shard) != VW2_OK) vw2_rec_free(&cp);
        }
        //! The text lines of this store go along; those of the disk were loaded.
        for (i = 0; i < s->nopq[shard] && !err; i++) {
            int dup = 0;
            for (j = 0; j < disk.nopq[shard]; j++)
                if (!strcmp(disk.opaque[shard][j], s->opaque[shard][i])) { dup = 1; break; }
            if (!dup && vw2__opaque_push(&disk, shard, s->opaque[shard][i]) != VW2_OK) err = 1;
        }
        /* The rows of the other builds: the copy of the disk as it is now, because that build
         * may have measured a row again since this store loaded it. A row of this store's
         * list goes in only where the disk has none with its key: a save to another directory
         * is such a case. */
        for (i = 0; i < s->nasd[shard] && !err; i++)
            if (!vw2__aside_has_key(&disk, shard, s->aside[shard][i]) &&
                vw2__aside_push(&disk, shard, s->aside[shard][i]) != VW2_OK) err = 1;
        if (err) { vw2_close(&disk); rc = VW2_ENOMEM; continue; }

        /* The stamp. A file with no stamp takes that of this store; an older stamp of the same
         * CPU gives way to the full identity. A file that was stamped for another CPU since
         * this store was opened, because two new CPUs reached one folder with no stamp, is
         * not written: one CPU, one folder. */
        if (s->meta[0] && disk.meta[0] && !vw2_meta_same_cpu(disk.meta, s->meta)) {
            fprintf(stderr, "[wisdom2] save REFUSED for %s/%s: it was stamped for another CPU (%s) after this "
                            "store was opened; this CPU's rows (%s) stay in memory\n",
                    s->dir, vw2_shard_name[shard], disk.meta, s->meta);
            vw2_close(&disk);
            rc = VW2_EIO;
            continue;
        }
        if (s->meta[0]) snprintf(disk.meta, sizeof disk.meta, "%s", s->meta);

        vw2__path(s, shard, path, sizeof path);
        snprintf(tmp, sizeof tmp, "%s.tmp.%d", path, (int)VW2__GETPID());
        f = fopen(tmp, "wb");
        if (!f) { vw2_close(&disk); rc = VW2_EIO; continue; }
        if (vw2__emit_header(f, &disk) != 0) err = 1;
        for (i = 0; i < disk.nrec && !err; i++)
            if (disk.rec[i].shard == shard && vw2__cell_emit(f, &disk.rec[i]) != 0) err = 1;
        for (i = 0; i < disk.nasd[shard] && !err; i++)
            if (fprintf(f, "%s\n", disk.aside[shard][i]) < 0) err = 1;
        for (i = 0; i < disk.nopq[shard] && !err; i++)
            if (fprintf(f, "%s\n", disk.opaque[shard][i]) < 0) err = 1;
        if (!err && (ferror(f) || fflush(f) != 0)) err = 1;
#if defined(_WIN32)
        if (!err && _commit(_fileno(f)) != 0) err = 1;
#else
        if (!err && fsync(fileno(f)) != 0) err = 1;
#endif
        if (fclose(f) != 0) err = 1;
        if (err || vw2__replace_file(tmp, path) != VW2_OK) {
            fprintf(stderr, "[wisdom2] save FAILED for %s (old file left intact)\n", path);
            remove(tmp);
            rc = VW2_EIO;
        } else {
            s->dirty[shard] = 0;
            for (i = 0; i < s->nrec; i++)
                if (s->rec[i].shard == shard) s->rec[i].own = 0;
        }
        vw2_close(&disk);
    }
    vw2__unlock(lk);
    return rc;
}

//! Saves every row of each dirty shard: for the tools, the migrations and the explicit save.
static inline int vw2_save(vw2_store_t *s)
{
    return vw2__save(s, 0, VW2_SAVE_LOCK_WAIT_MS);
}

//! The save of a create: only the rows that this process recorded.
static inline int vw2_save_banked(vw2_store_t *s)
{
    return vw2__save(s, 1, VW2_SAVE_LOCK_WAIT_MS);
}

//! @}

/*!
 * @name The quarantine file
 * @{
 */

/*! Appends a line to the quarantine file. The file is only ever appended to: a row put there
 *  stays, with its reason (README, section 2.1). The call obeys the guard of the disk.
 *  reason and from obey the lexical rules; raw= is the last token and runs to the end of the
 *  line, with any end of line inside it replaced by a space. */
static inline int vw2_quarantine_append(vw2_store_t *s, const char *reason,
                                        const char *from, const char *raw)
{
    char path[640];
    char rawbuf[8192];
    FILE *f;
    long sz;
    size_t n;
    if (!s->writable) {
        fprintf(stderr, "[wisdom2] quarantine refused: store is read-only\n");
        return VW2_EREADONLY;
    }
    if (!vw2__lex_ok("reason", reason) || !vw2__lex_ok("from", from)) {
        fprintf(stderr, "[wisdom2] quarantine refused: reason/from must be bare tokens\n");
        return VW2_EVALUE;
    }
    n = strlen(raw);
    if (n >= sizeof rawbuf) n = sizeof rawbuf - 1;
    memcpy(rawbuf, raw, n);
    rawbuf[n] = 0;
    { char *c; for (c = rawbuf; *c; c++) if (*c == '\n' || *c == '\r') *c = ' '; }
#ifdef VFFT_FLOAT
    snprintf(path, sizeof path, "%s/wisdom2f_quarantine.txt", s->dir);
#else
    snprintf(path, sizeof path, "%s/wisdom2_quarantine.txt", s->dir);
#endif
    f = fopen(path, "ab");
    if (!f) return VW2_EIO;
    if (fseek(f, 0, SEEK_END) != 0 || (sz = ftell(f)) < 0) { fclose(f); return VW2_EIO; }
    if (sz == 0 && fprintf(f, VW2_MAGIC " %d.%d\n", VW2_MAJOR, VW2_MINOR) < 0) { fclose(f); return VW2_EIO; }
    if (fprintf(f, "@quarantined reason=%s from=%s raw=%s\n", reason, from, rawbuf) < 0) { fclose(f); return VW2_EIO; }
    if (fclose(f) != 0) return VW2_EIO;
    return VW2_OK;
}

//! @}

#endif // VFFT_WISDOM2_H
