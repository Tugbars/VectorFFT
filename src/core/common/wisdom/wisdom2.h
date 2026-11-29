/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* wisdom2.h — THE VectorFFT wisdom store: the only parser and the only
 * writer of the @vw2 grammar, everywhere (library, calibrators, benches,
 * gates). Read src/core/wisdom2/README.md before changing anything here;
 * the README is the declaration of record and co-evolves with this file in
 * the same change.
 *
 * Layering: this module is STORAGE ONLY. It owns key/record/file mechanics
 * (parse, emit, lookup, bank, merge, atomic save). It never measures, never
 * builds plans, never reads env route-forces — those live in the planners
 * and the create path. The env-law TABLE below is data the create path
 * consults; the module itself takes no env-dependent decisions except the
 * wisdom-directory resolution at open.
 *
 * Grammar invariants enforced here (per README §3):
 *   - version header checked: bad magic / major > supported / MISSING
 *     header (zero-byte or truncated file) => file refused, one loud stderr
 *     line, per-file POISON (banking/saving disabled so a save can never
 *     clobber a file we could not read). Never silently empty.
 *   - unknown tokens, unknown records, and unknown directives are carried
 *     VERBATIM through load -> bank -> save. A line this parser cannot
 *     fully OWN (unknown transform, unknown key token, bare or duplicate
 *     payload token) is carried opaque as a whole — no code path
 *     parses-and-truncates. Lines have no length limit (growing reader).
 *   - wildcards (q=* / ord=* / place=*) are legal only on migrated records
 *     (from= required); the writer refuses a fresh wildcard bank. Requests
 *     never carry wildcards (lookup refuses them loudly).
 *   - one dedup (full key tuple), merge law rank-first:
 *     race/migrated > env > seed > unknown-src; higher rank replaces
 *     unconditionally; at equal rank newer date wins, dated beats dateless,
 *     and cross-metric (or asymmetric metric/units presence when the
 *     incumbent is measured) replacement is refused.
 *   - records are EMITTED BY RESIDENCY: save writes a record into the shard
 *     file it lives in. Only vw2_bank re-routes (and then marks both the
 *     old and new shard dirty and scrubs the stale disk copy on save).
 *   - saves are dirty-only, merge-on-save, atomic (pid-suffixed tmp +
 *     MoveFileEx / rename), with every write checked — a failed emit
 *     removes the tmp and leaves the old file intact. Stale tmps are swept
 *     at OPEN only (never during a save's merge re-read).
 *   - A BANK IS ALWAYS ACCEPTED IN MEMORY (owner, 2026-10-04): `writable`
 *     guards the DISK only (vw2_save, the quarantine). A store that cannot
 *     be written still keeps and serves every winner for its process.
 *   - EVERY SAVE HOLDS THE STORE LOCK (<dir>/wisdom2.lock, an OS file lock,
 *     released when its holder dies) across its read-merge-replace, so two
 *     processes saving at once lose no row. vw2_save writes every resident
 *     of a dirty shard (tools, migrations, the explicit save); the create
 *     path's vw2_save_banked writes only the rows THIS process banked
 *     (vw2_rec_t.own), so a copy loaded earlier never overwrites a row
 *     another process raced since.
 *   - ONE BUILD'S ROWS ARE THE TABLE (isa=, v1.4; owner, 2026-11-14). Every
 *     row names the instruction set of the build that raced it. A store
 *     opened by a build holds only that build's rows in its table, so no
 *     lookup and no scan of the table can serve another build's verdict;
 *     the other builds' rows are set aside at load as text and written back
 *     at every save of their shard, from the disk's copy as it is then.
 */
#ifndef VFFT_WISDOM2_H
#define VFFT_WISDOM2_H

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <errno.h>
#include <limits.h>
#include "common/support/build_isa.h"   /* VFFT_ISA_NAME: the build whose rows a store serves */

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

/* ---------------------------------------------------------------- version */

#ifdef VFFT_FLOAT
/* THE FP32 STORE (vfftf.c, owner 2026-11-10): its own file beside the FP64 shards, whose first line
 * names its precision; the FP64 loader refuses it ("@vw2 " does not match) and this one refuses the
 * FP64 files, so neither precision reads the other's verdicts. */
#define VW2_MAGIC        "@vw2f"
#else
#define VW2_MAGIC        "@vw2"
#endif
#define VW2_MAJOR        1
#define VW2_MINOR        4   /* 1.1: role= key axis;
                                1.2: lay= key axis;
                                1.3: nthreads= key axis;
                                1.4: isa= key axis */

/* ------------------------------------------------------------ enumerations */

typedef enum { /* transforms: the KEY vocabulary. Never a route (README §3.1). */
    VW2_T_NONE = 0,
    VW2_T_C2C, VW2_T_R2C, VW2_T_C2R,
    VW2_T_DCT1, VW2_T_DCT2, VW2_T_DCT3, VW2_T_DCT4,
    VW2_T_DST1, VW2_T_DST2, VW2_T_DST3, VW2_T_DST4,
    VW2_T_DHT,
    VW2_T_COUNT
} vw2_transform_t;

typedef enum { VW2_ORD_ANY = -1, VW2_ORD_NAT = 0, VW2_ORD_SCR = 1 } vw2_ord_t;
typedef enum { VW2_PL_ANY  = -1, VW2_PL_IP   = 0, VW2_PL_OOP  = 1 } vw2_pl_t;
typedef enum { VW2_DIR_NONE = 0, VW2_DIR_FWD = 1, VW2_DIR_BWD = 2 } vw2_dir_t;
/* role= (v1.1): component recipes vs problem verdicts share problem-shaped
 * keys otherwise — the axis that keeps an ENGINE-INTERNAL recipe (the K=1
 * engine's kind-3 rows) from colliding with the PROBLEM verdict at the
 * same (t,n,q,ord,place) (the @natoop pick). Absent = problem verdict
 * (the default, every pre-1.1 row); matches by EQUALITY everywhere, like
 * dir. Signpost ref= targets are problem-space unless they carry role=.
 * role=method: the IL prime engine's METHOD verdict (Rader or Bluestein and
 * its raced inner, vw2__prime_method_key), keyed apart from the K=1 route
 * row at the same (t,n,q,ord,place,lay) -- the in-place scrambled cell's.
 * A new value of an existing axis, as lay=lm was: no version bump (the
 * header check reads the major only, and a 1.3 reader carries a row with
 * an unknown role value opaque).
 * role=shortlist (2026-11-24): THE CANDIDATES of the 1D plan a 2D plan runs
 * as one of its passes -- the first plans of the one-thread race at that
 * length and placement, each a whole recipe (il/wisdom/wisdom2_child.h,
 * vfft_shortlist_*). Keyed like the 1D cell it was raced as (t=c2c n=N q=1
 * ord=nat place=ip|oop lay=il) and never served to a 1D request: the role
 * differs, and it lives in the 2D shard (vw2_shard_route). */
typedef enum { VW2_ROLE_NONE = 0, VW2_ROLE_COMP = 1, VW2_ROLE_METHOD = 2, VW2_ROLE_SHORTLIST = 3 } vw2_role_t;
/* lay= (v1.2): the CALLER'S complex-data layout — config.layout, the
 * interleaved-vs-split axis — keyed like its sibling placement. Layout
 * is a caller integration property (AoS/SoA), NEVER a strategy output:
 * without it in the key, split and IL verdicts collide (mutual banking
 * vetoes, cell ownership fights, @nat ping-pong). 0 = absent = every
 * pre-1.2 record AND every un-migrated
 * request builder (memset-safe by construction). Matches by EQUALITY in
 * vw2_key_serves; the pre-1.2 fallback lives in vw2_lookup as a second
 * resolution phase, NOT as a serves wildcard — see vw2_lookup. */
typedef enum { VW2_LAY_ANY = 0, VW2_LAY_SPLIT = 1, VW2_LAY_IL = 2,
               VW2_LAY_SLM = 4, /* the SPLIT lane-major batch (q = K lanes, element e of lane t at
                                * re[e K + t], im likewise): its own cell beside the split
                                * transform-contiguous q = K rows, the law of lay=lm (2026-11-06) */
               VW2_LAY_LM = 3 /* the interleaved LANE-MAJOR batch (q = K transforms, element e of
                               * transform t at z[2 (e K + t)]): its own cell beside the
                               * transform-contiguous q = K row (docs/roadmap/lane_major_batch_design.md) */
} vw2_lay_t;

/* isa= (v1.4): the instruction set of the build that raced the row (common/support/build_isa.h).
 * A build's store holds only its own rows in its table (vw2_open); 0 = a store or a key that names
 * no build: the private store of a part plan, whose rows ride inside their parent's row and are
 * always the parent's build, and every request key. Not matched by vw2_key_eq / vw2_key_serves:
 * the table never holds two builds. An unknown value is carried opaque. */
typedef enum { VW2_ISA_NONE = 0, VW2_ISA_AVX2 = 1, VW2_ISA_AVX512 = 2, VW2_ISA_SCALAR = 3 } vw2_isa_t;
static const char *const vw2_isa_name[] = { "", "avx2", "avx512", "scalar" };
/* the value of an isa= token, 0 = unknown */
static inline int vw2__isa_parse(const char *v)
{
    int i;
    for (i = 1; i < (int)(sizeof vw2_isa_name / sizeof vw2_isa_name[0]); i++)
        if (!strcmp(v, vw2_isa_name[i])) return i;
    return 0;
}
/* this build's */
static inline int vw2__build_isa(void) { return vw2__isa_parse(VFFT_ISA_NAME); }

/* src= merge rank (README §3.4/§4.2). Absent src = race (a fresh bank).
 * An UNKNOWN src value ranks LOWEST (refuse-don't-guess: a future source
 * kind read by this binary must not displace raced verdicts). */
typedef enum { VW2_SRC_UNKNOWN = 0, VW2_SRC_SEED = 1, VW2_SRC_ENV = 2,
               VW2_SRC_RACE = 3 } vw2_src_t;

/* Field portability classes (README §4.3). */
typedef enum { VW2_FC_STRUCTURAL = 0, VW2_FC_LOCAL = 1, VW2_FC_INFO = 2 } vw2_fclass_t;

/* Error codes. 0 = ok. */
enum {
    VW2_OK = 0,
    VW2_EOPEN      = -1,  /* cannot open for read (missing file is NOT an error) */
    VW2_EVERSION   = -2,  /* bad/missing magic or major -> file poisoned         */
    VW2_EREADONLY  = -3,  /* save refused: the store or its directory is not writable */
    VW2_EPOISON    = -4,  /* bank/save refused: file failed to load              */
    VW2_EWILDCARD  = -5,  /* fresh bank carried a wildcard without from=         */
    VW2_EMETRIC    = -6,  /* cross-metric/units replacement refused              */
    VW2_ERANK      = -7,  /* lower-rank/older record refused                     */
    VW2_EKEY       = -8,  /* malformed key / no such record                      */
    VW2_EIO        = -9,  /* write/replace failure (old file left intact)        */
    VW2_ENOMEM     = -10,
    VW2_EVALUE     = -11, /* token name/value violates the lexical rules         */
    VW2_EOWNED     = -12  /* bank refused: the cell belongs to another engine     */
};

/* ------------------------------------------------------------------ key */

#define VW2_MAX_DIMS 7   /* ranks 1 to 7 (4 before 2026-11-22: the rank-N interleaved c2c tier, il/rank3/fftnd_il.h) */

typedef struct {
    uint8_t t;                    /* vw2_transform_t                          */
    uint8_t rank;                 /* 1..7 = dims of n                         */
    int32_t n[VW2_MAX_DIMS];      /* ordered extents (anisotropic law)        */
    int64_t q;                    /* requested quantity; -1 = '*' (migrated)  */
    int8_t  ord;                  /* vw2_ord_t; -1 = '*'                      */
    int8_t  pl;                   /* vw2_pl_t;  -1 = '*'                      */
    uint8_t dir;                  /* vw2_dir_t; 0 = absent (reserved axis).
                                     dir matches by EQUALITY everywhere: an
                                     absent-dir record serves absent-dir
                                     requests only (README §3.1).            */
    uint8_t role;                 /* vw2_role_t; 0 = absent = problem
                                     verdict. Equality-matched like dir.    */
    uint8_t lay;                  /* vw2_lay_t; 0 = absent (pre-1.2 vintage
                                     or un-migrated caller). Equality-matched
                                     in serves; vw2_lookup adds the lay=ANY
                                     fallback phase for legacy records.     */
    uint8_t nthreads;             /* nthreads= (v1.3): the thread count the
                                     verdict was raced at and serves. 0 =
                                     absent = one thread (every pre-1.3 row
                                     and every one-thread request). A
                                     threaded verdict is a row of its own,
                                     complete on its own; lookups never
                                     cross thread counts. Equality-matched
                                     (VW2__NT) in both matchers; a 1.2
                                     reader sees a threaded row as an
                                     unknown key token and carries it.   */
    uint8_t isa;                  /* isa= (v1.4): vw2_isa_t, the build that
                                     raced the row; 0 = none named (a part
                                     plan's row, a request). Never compared
                                     by the matchers: a store's table holds
                                     one build's rows (vw2_open), and a
                                     1.3 reader carries the row opaque.  */
} vw2_key_t;

/* the thread count a key states: absent = one */
#define VW2__NT(k) ((k)->nthreads > 1 ? (int)(k)->nthreads : 1)

/* --------------------------------------------------------------- record */

typedef struct { char *name; char *val; uint8_t sect; /* 1=payload 2=meas */ } vw2_tok_t;

typedef struct {
    vw2_key_t  key;
    vw2_tok_t *tok;  int ntok, captok;
    int        shard;            /* RESIDENCY: which file it lives in        */
    uint8_t    own;              /* banked or changed by THIS process (never
                                    set by a load): what vw2_save_banked
                                    writes; cleared when its shard is saved  */
} vw2_rec_t;

/* ------------------------------------------------------------------ store */

#define VW2_SHARD_OOP    0
#define VW2_SHARD_STRIDE 1
#define VW2_SHARD_REAL   2
#define VW2_SHARD_PRIME  3
#define VW2_SHARD_2D     4
#define VW2_SHARD_3D     5
#define VW2_NSHARDS      6
/* wisdom2_quarantine.txt is append-only and never loaded into the table.
 * The reader consults exactly this shard table; the one-file collapse is a
 * one-table edit (the FORMAT needs no change) — README §2.1. */

#ifdef VFFT_FLOAT
/* FP32: every row routes to the first shard (vw2_shard_route), so wisdom2f_oop.txt is the one
 * file the FP32 unit writes; the other entries keep the table's shape and are never created. */
static const char *vw2_shard_name[VW2_NSHARDS] = {
    "wisdom2f_oop.txt", "wisdom2f_scr.txt", "wisdom2f_real.txt",
    "wisdom2f_prime.txt", "wisdom2f_2d.txt", "wisdom2f_3d.txt"
};
#else
static const char *vw2_shard_name[VW2_NSHARDS] = {
    "wisdom2_oop.txt", "wisdom2_scr.txt", "wisdom2_real.txt",
    "wisdom2_prime.txt", "wisdom2_2d.txt", "wisdom2_3d.txt"
};
#endif
/* the FP64 shard names in both units: the CPU folder a store root picks is identified by these
 * files' stamps (wisdom2_folders.h), so the FP32 unit lands in the FP64 unit's folder */
static const char *vw2_shard_name_f64[VW2_NSHARDS] = {
    "wisdom2_oop.txt", "wisdom2_scr.txt", "wisdom2_real.txt",
    "wisdom2_prime.txt", "wisdom2_2d.txt", "wisdom2_3d.txt"
};
#ifdef VFFT_FLOAT
#define VW2_STAMP_NAMES vw2_shard_name_f64
#else
#define VW2_STAMP_NAMES vw2_shard_name
#endif

/* rename compat: wisdom2_scr.txt's legacy name is "wisdom2_stride.txt" (a
 * name collision with the stride ENGINE). The shard holds the 1D scrambled
 * chains and the trig inners (vw2_shard_route). An old-named file still
 * LOADS (notice below); saves always write the new name, so a store
 * upgrades on its first write and the legacy file simply goes stale. */
#ifdef VFFT_FLOAT
static const char *vw2_shard_name_legacy[VW2_NSHARDS] = {
    NULL, NULL, NULL, NULL, NULL, NULL
};
#else
static const char *vw2_shard_name_legacy[VW2_NSHARDS] = {
    NULL, "wisdom2_stride.txt", NULL, NULL, NULL, NULL
};
#endif

typedef struct {
    char       dir[512];
    vw2_rec_t *rec;  int nrec, caprec;
    char     **opaque[VW2_NSHARDS]; int nopq[VW2_NSHARDS], capopq[VW2_NSHARDS];
    uint8_t    poisoned[VW2_NSHARDS];  /* per-file: load failed => no save   */
    uint8_t    dirty[VW2_NSHARDS];
    uint8_t    present[VW2_NSHARDS];   /* file existed at load               */
    uint8_t    writable;               /* the DISK guard: saves and the
                                          quarantine (banks are always
                                          accepted in memory)                */
    char       build[64];              /* this build's id: stamped as bld= on every
                                          row banked here ("" = no stamp)   */
    uint8_t    isa;                    /* the build whose rows are the table (vw2_isa_t,
                                          set by vw2_open; 0 = a store that names no
                                          build: a part plan's, calloc'ed): stamped as
                                          isa= on every row banked here            */
    uint8_t    stamp_isa;              /* the isa= of the store's stamp, a stamp from
                                          before v1.4 (the first shard file that has
                                          one): the build of the rows without isa= in
                                          a shard file that carries no stamp itself */
    char     **aside[VW2_NSHARDS]; int nasd[VW2_NSHARDS], capasd[VW2_NSHARDS];
                                       /* the rows of OTHER builds, as text with
                                          their isa= written in: never in the table,
                                          written back at every save of their shard */
    char       meta[256];              /* @meta payload; captured at load,
                                          settable via vw2_set_meta          */
} vw2_store_t;

/* ------------------------------------------------------- string tables */

static const char *vw2_t_name[VW2_T_COUNT] = {
    "?", "c2c", "r2c", "c2r", "dct1", "dct2", "dct3", "dct4",
    "dst1", "dst2", "dst3", "dst4", "dht"
};

/* @legend: ONE line per rule, module rule-table order, fixed string
 * constants (README §3.5). The G0 gate byte-compares regeneration. */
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

/* Field registry (README §4.3): name -> portability class. Unregistered
 * fields default to INFO (safe: never decision-load-bearing until
 * registered). Retired names are never reused. */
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
    /* the flat DIT: the chain is structural, the per-stage kernel forms
       are placement-luck like every kv (re-raced per host) */
    { "il_flat", VW2_FC_STRUCTURAL }, { "il_forms", VW2_FC_LOCAL }, { "il_tw", VW2_FC_LOCAL },
    /* ZTURN-T: the chain IS the verdict */
    { "il_ztt",  VW2_FC_STRUCTURAL },
    /* zturn-ts (the split library's ZTURN-T, eng=zts on the split natural
     * cell): chain= above is the verdict; the tile is cache geometry */
    { "tile",    VW2_FC_LOCAL },
    { "blk",     VW2_FC_LOCAL },   /* zturn-ts: the lane-major cell's blocked column form (2026-11-05) */
    { "t1p",     VW2_FC_STRUCTURAL },
    /* stride family: chain orientation + the blocked-execution triple
     * (emitted only when blocked). */
    { "dif",     VW2_FC_STRUCTURAL }, { "blocked", VW2_FC_STRUCTURAL },
    { "bsplit",  VW2_FC_STRUCTURAL }, { "bgroups", VW2_FC_STRUCTURAL },
    /* rank≥2 composite chains: per-axis variant/orientation
     * fields ride beside rowplan/colplan; 3D adds the ax0/ax1 axes and
     * reuses row* for the innermost pass. */
    { "rowvars", VW2_FC_STRUCTURAL }, { "rowdif",  VW2_FC_STRUCTURAL },
    { "colvars", VW2_FC_STRUCTURAL }, { "coldif",  VW2_FC_STRUCTURAL },
    { "ax0plan", VW2_FC_STRUCTURAL }, { "ax0vars", VW2_FC_STRUCTURAL },
    { "ax0dif",  VW2_FC_STRUCTURAL }, { "ax1plan", VW2_FC_STRUCTURAL },
    { "ax1vars", VW2_FC_STRUCTURAL }, { "ax1dif",  VW2_FC_STRUCTURAL },
    /* the kv family is placement-luck, machine-tied: re-race on host
     * mismatch, never port (README §4.3; zr_kv included — it is a kernel
     * variant selector like its siblings). */
    { "zr_kv",   VW2_FC_LOCAL },
    { "t2q",     VW2_FC_LOCAL }, { "kv",     VW2_FC_LOCAL },
    { "il_kv",   VW2_FC_LOCAL }, { "sp_kv",  VW2_FC_LOCAL }, /* sp_kv: reserved */
    /* 3D pass-A lane block: cache-geometry pick, absent = heuristic. */
    { "ablock",  VW2_FC_LOCAL },
    /* pad-vs-tail winners in words (derived from pad_me vs q) */
    { "pad_arm", VW2_FC_INFO }, { "il_arm", VW2_FC_INFO },
    { "ran",     VW2_FC_INFO }, { "ns",   VW2_FC_INFO }, { "metric", VW2_FC_INFO },
    { "units",   VW2_FC_INFO }, { "arms", VW2_FC_INFO }, { "src",    VW2_FC_INFO },
    { "bin",     VW2_FC_INFO }, { "date", VW2_FC_INFO }, { "host",   VW2_FC_INFO },
    { "l1d",     VW2_FC_INFO }, { "from", VW2_FC_INFO },
    /* the build that raced the row: <library version>-<commit>, set by the
     * bank from the store's build id (vw2_set_build) */
    { "bld",     VW2_FC_INFO },
};
#define VW2_NFIELDS ((int)(sizeof vw2_fields / sizeof vw2_fields[0]))

static inline vw2_fclass_t vw2_field_class(const char *name)
{
    int i;
    for (i = 0; i < VW2_NFIELDS; i++)
        if (!strcmp(vw2_fields[i].name, name)) return (vw2_fclass_t)vw2_fields[i].fclass;
    return VW2_FC_INFO;
}

/* Env-law table (README §5): DATA for the create path; the module never
 * applies these itself. shape: 1=force-never-bank, 2=force+bank-stamped,
 * 3=suppress-field, 4=wisdom-beats-env (the one inversion). */
typedef struct { const char *env; int shape; const char *field; } vw2_envlaw_t;
static const vw2_envlaw_t vw2_env_law[] = {
    { "VFFT_ZR2C_ROUTE",  1, "route" },
    { "VFFT_R2C_ROUTE",   1, "route" },  /* r2c route racing hook           */
    { "VFFT_C2R_ROUTE",   1, "route" },  /* c2r route racing hook           */
    { "VFFT_IL_BKV",      1, "il_bkv" }, /* dir=bwd kernel-form racing hook */
    { "VFFT_SP_ROUTE",    1, "route" },
    { "VFFT_NO_ILBLK",    4, "il_kv" },
};
#define VW2_NENVLAW ((int)(sizeof vw2_env_law / sizeof vw2_env_law[0]))
/* Dead env names — never reuse: VFFT_PROTO_WIS, VFFT_PROTO_PAD_WIS,
 * VFFT_WISDOM, VFFT_WARM, VFFT_NO_K1, VFFT_PROTO_WISDOM_OVERWRITE. */

/* --------------------------------------------------------- tiny helpers */

static inline char *vw2__strdup(const char *s)
{
    size_t n = strlen(s) + 1;
    char *p = (char *)malloc(n);
    if (p) memcpy(p, s, n);
    return p;
}

static inline void vw2__oom(void)
{
    fprintf(stderr, "[wisdom2] OUT OF MEMORY — store operation aborted\n");
}

/* whitespace-splitting tokenizer (strtok_r is not portably declared) */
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

static inline int vw2__t_parse(const char *s)
{
    int i;
    for (i = 1; i < VW2_T_COUNT; i++)
        if (!strcmp(s, vw2_t_name[i])) return i;
    return VW2_T_NONE;
}

/* n= parse: "1024" / "64x64" / ... Rejects a dangling 'x', non-digit tails,
 * zero/negative extents, overflow past INT32_MAX, and rank > VW2_MAX_DIMS. */
static inline int vw2__n_parse(const char *s, vw2_key_t *k)
{
    int rank = 0;
    const char *p = s;
    for (;;) {
        char *end;
        long long v;
        if (*p < '0' || *p > '9') return 0;        /* digit required here    */
        errno = 0;
        v = strtoll(p, &end, 10);
        if (errno == ERANGE || v <= 0 || v > INT32_MAX) return 0;
        if (rank >= VW2_MAX_DIMS) return 0;
        k->n[rank++] = (int32_t)v;
        if (*end == '\0') break;
        if (*end != 'x') return 0;
        p = end + 1;                               /* loop re-requires digit */
    }
    k->rank = (uint8_t)rank;
    return 1;
}

static inline void vw2__n_format(const vw2_key_t *k, char *out, size_t cap)
{
    size_t off = 0; int i, r;
    out[0] = 0;
    for (i = 0; i < k->rank; i++) {
        r = snprintf(out + off, cap - off, "%s%d", i ? "x" : "", k->n[i]);
        if (r < 0 || (size_t)r >= cap - off) return;   /* truncation-safe    */
        off += (size_t)r;
    }
}

static inline int vw2_key_eq(const vw2_key_t *a, const vw2_key_t *b)
{
    int i;
    if (a->t != b->t || a->rank != b->rank) return 0;
    for (i = 0; i < a->rank; i++) if (a->n[i] != b->n[i]) return 0;
    return a->q == b->q && a->ord == b->ord && a->pl == b->pl &&
           a->dir == b->dir && a->role == b->role && a->lay == b->lay &&
           VW2__NT(a) == VW2__NT(b);   /* isa= is not compared: the table holds one build's rows */
}

/* Does record key R serve request key REQ, allowing R's wildcards?
 * dir matches by strict equality (README §3.1). Requests never carry
 * wildcards — vw2_lookup enforces that. */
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
    /* lay: STRICT equality, like dir/role. A lay-concrete record never
     * serves a lay=ANY request (an un-migrated reader must keep seeing
     * exactly the records it saw before v1.2), and a legacy lay=ANY record
     * serves a concrete request only through vw2_lookup's fallback phase —
     * never here, so phase-1 precedence stays byte-for-byte pre-1.2. */
    if (r->lay != req->lay) return 0;
    if (VW2__NT(r) != VW2__NT(req)) return 0;   /* a thread count is a cell axis (v1.3) */
    return 1;
}

static inline int vw2_key_has_wildcard(const vw2_key_t *k)
{
    return k->q == -1 || k->ord == -1 || k->pl == -1;
}

/* wildcard-tier precedence (README §4.1): q=*-only records outrank records
 * wildcarding ord/place. */
static inline int vw2__wild_q_only(const vw2_key_t *k)
{
    return k->q == -1 && k->ord != VW2_ORD_ANY && k->pl != VW2_PL_ANY;
}

/* ------------------------------------------------------ record helpers */

static inline const char *vw2_rec_get(const vw2_rec_t *r, const char *name)
{
    int i;
    for (i = 0; i < r->ntok; i++)
        if (!strcmp(r->tok[i].name, name)) return r->tok[i].val;
    return NULL;
}

/* Lexical law (README §3): names/values are bare tokens — no whitespace,
 * no pipes, no '=' in names, non-empty. */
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
        vw2_tok_t *nt = (vw2_tok_t *)realloc(r->tok, (size_t)nc * sizeof *nt);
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

/* drop one token from a record (no-op when absent) */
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

static inline void vw2_rec_free(vw2_rec_t *r)
{
    int i;
    for (i = 0; i < r->ntok; i++) { free(r->tok[i].name); free(r->tok[i].val); }
    free(r->tok);
    r->tok = NULL; r->ntok = r->captok = 0;
}

static inline int vw2__src_rank(const vw2_rec_t *r)
{
    const char *s = vw2_rec_get(r, "src");
    if (!s) return VW2_SRC_RACE;              /* absent = fresh bank = race  */
    if (!strcmp(s, "race") || !strcmp(s, "migrated")) return VW2_SRC_RACE;
    if (!strcmp(s, "env") || !strncmp(s, "env:", 4))  return VW2_SRC_ENV;
    if (!strcmp(s, "seed"))                            return VW2_SRC_SEED;
    return VW2_SRC_UNKNOWN;   /* future src kinds never displace raced data */
}

static inline int vw2__is_seed(const vw2_rec_t *r)
{
    const char *s = vw2_rec_get(r, "src");
    return s && !strcmp(s, "seed");
}

/* Merge law (README §4.2), rank-first. Returns VW2_OK when `nw` may replace
 * `inc`, else the governing refusal code. */
static inline int vw2__merge_allows(const vw2_rec_t *inc, const vw2_rec_t *nw)
{
    int ri = vw2__src_rank(inc), rn = vw2__src_rank(nw);
    if (rn < ri) return VW2_ERANK;
    if (rn > ri) return VW2_OK;      /* higher rank replaces unconditionally */
    {
        /* equal rank: date rule — newer wins, dated beats dateless          */
        const char *id = vw2_rec_get(inc, "date"), *nd = vw2_rec_get(nw, "date");
        if (id && !nd) return VW2_ERANK;
        if (id && nd && strcmp(nd, id) < 0) return VW2_ERANK;
    }
    {
        /* equal rank: metric identity — mismatch or asymmetric presence
         * against a MEASURED incumbent is refused (README §3.4)             */
        const char *im = vw2_rec_get(inc, "metric"), *nm = vw2_rec_get(nw, "metric");
        const char *iu = vw2_rec_get(inc, "units"),  *nu = vw2_rec_get(nw, "units");
        if (im && (!nm || strcmp(im, nm))) return VW2_EMETRIC;
        if (iu && (!nu || strcmp(iu, nu))) return VW2_EMETRIC;
    }
    return VW2_OK;
}

/* ------------------------------------------------------- key parse/emit */

/* 1 = owned; 0 = carry the whole line opaque (unknown transform, unknown
 * key token — refuse-don't-guess, README §3.1); -1 = malformed (also
 * carried opaque by the caller). */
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
                if (t == VW2_T_NONE) return 0;         /* unknown transform */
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
                else return 0;  /* future role values: opaque carry          */
            } else if (!strcmp(tok, "lay")) {
                if      (!strcmp(v, "split")) k->lay = VW2_LAY_SPLIT;
                else if (!strcmp(v, "il"))    k->lay = VW2_LAY_IL;
                else if (!strcmp(v, "lm"))    k->lay = VW2_LAY_LM;
                else if (!strcmp(v, "slm"))   k->lay = VW2_LAY_SLM;
                else return 0;  /* future lay values: opaque carry           */
            } else if (!strcmp(tok, "nthreads")) {
                char *end;
                long t = strtol(v, &end, 10);
                if (end == v || *end != '\0' || t < 1 || t > 255) return -1;
                k->nthreads = (uint8_t)(t > 1 ? t : 0);
            } else if (!strcmp(tok, "isa")) {
                const int a = vw2__isa_parse(v);
                if (!a) return 0;   /* an instruction set this reader does not know: opaque carry */
                k->isa = (uint8_t)a;
            } else {
                return 0;   /* unknown KEY token => invisible + opaque carry */
            }
        }
    }
    return (have_t && have_n && have_q && have_ord && have_pl) ? 1 : -1;
}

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

/* ref= helper (README §3.3): "cell(t=c2c,n=4096,q=1,ord=scr,place=oop)".
 * Always the complete key. Returns 1 on parse success. */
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

/* --------------------------------------------------------- shard routing */

/* key -> file, for NEW banks. Sharding is a WRITE-side choice only; it may
 * peek at eng= for the prime shard — sharding is never semantics
 * (README §2.1). Save emits by RESIDENCY, never by re-routing. */
static inline int vw2_shard_route(const vw2_key_t *k, const char *eng)
{
#ifdef VFFT_FLOAT
    (void)k; (void)eng;
    return VW2_SHARD_OOP;   /* FP32: one file, wisdom2f_oop.txt (both order classes, both placements) */
#endif
    if (k->rank == 2) return VW2_SHARD_2D;
    if (k->rank >= 3) return VW2_SHARD_3D;
    if (k->role == VW2_ROLE_SHORTLIST) return VW2_SHARD_2D;   /* a 2D plan's pass candidates: the 2D tier's, never a 1D row */
    if (eng && (!strcmp(eng, "bluestein") || !strcmp(eng, "rader"))) return VW2_SHARD_PRIME;
    if (k->t == VW2_T_R2C || k->t == VW2_T_C2R) return VW2_SHARD_REAL;
    if (k->t == VW2_T_C2C) {
        /* ORDER verdicts live with the engine wisdom that serves order:
         * every 1D c2c ord=nat row — @nat AND @natoop — homes in the oop
         * shard. The scr shard holds what its name says: the scrambled
         * chains (plus the trig inners). */
        if (k->ord == VW2_ORD_NAT) return VW2_SHARD_OOP;
        return (k->pl == VW2_PL_IP) ? VW2_SHARD_STRIDE : VW2_SHARD_OOP;
    }
    if (k->t >= VW2_T_DCT1 && k->t <= VW2_T_DST4)
        return VW2_SHARD_REAL;   /* the real-to-real cells, DCT and DST of types I to IV: a real FFT in role (il/real/dst.h,
                                  * dct.h, dct1_dst1.h, dct4_dst4.h; owner, 2026-11-14) */
    return VW2_SHARD_STRIDE;   /* the other trig transforms */
}

/* ------------------------------------------------------------- aside */

/* a row of another build, as text, into the shard's aside list */
static inline int vw2__aside_push(vw2_store_t *s, int shard, const char *line)
{
    if (s->nasd[shard] == s->capasd[shard]) {
        int nc = s->capasd[shard] ? s->capasd[shard] * 2 : 64;
        char **np = (char **)realloc(s->aside[shard], (size_t)nc * sizeof *np);
        if (!np) { vw2__oom(); return VW2_ENOMEM; }
        s->aside[shard] = np; s->capasd[shard] = nc;
    }
    s->aside[shard][s->nasd[shard]] = vw2__strdup(line);
    if (!s->aside[shard][s->nasd[shard]]) { vw2__oom(); return VW2_ENOMEM; }
    s->nasd[shard]++;
    return VW2_OK;
}
/* the length of a row's key text ("@cell <key>"), up to its first " | " */
static inline size_t vw2__line_keylen(const char *line)
{
    const char *p = strstr(line, " | ");
    return p ? (size_t)(p - line) : strlen(line);
}
/* is a row with this line's key text in the shard's aside list */
static inline int vw2__aside_has_key(const vw2_store_t *s, int shard, const char *line)
{
    const size_t n = vw2__line_keylen(line);
    int i;
    for (i = 0; i < s->nasd[shard]; i++)
        if (vw2__line_keylen(s->aside[shard][i]) == n && !strncmp(s->aside[shard][i], line, n)) return 1;
    return 0;
}

/* ------------------------------------------------------------- opaque */

static inline int vw2__opaque_push(vw2_store_t *s, int shard, const char *line)
{
    if (s->nopq[shard] == s->capopq[shard]) {
        int nc = s->capopq[shard] ? s->capopq[shard] * 2 : 8;
        char **np = (char **)realloc(s->opaque[shard], (size_t)nc * sizeof *np);
        if (!np) { vw2__oom(); return VW2_ENOMEM; }
        s->opaque[shard] = np; s->capopq[shard] = nc;
    }
    s->opaque[shard][s->nopq[shard]] = vw2__strdup(line);
    if (!s->opaque[shard][s->nopq[shard]]) { vw2__oom(); return VW2_ENOMEM; }
    s->nopq[shard]++;
    return VW2_OK;
}

/* ------------------------------------------------------------ line parse */

/* 1 = owned; 0 = carry opaque; VW2_ENOMEM on allocation failure.
 * The literal token "-" is the empty-section marker (emitted by this
 * module, skipped here). Any other bare token, or a duplicated token name,
 * refuses ownership of the whole line — verbatim carry, never truncate. */
static inline int vw2__cell_parse(const char *line, vw2_rec_t *rec)
{
    char *body = vw2__strdup(line + 6);            /* skip "@cell "          */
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
                if (!strcmp(tok, "-")) continue;   /* empty-section marker   */
                free(body); vw2_rec_free(rec); return 0;   /* bare token     */
            }
            *eq = 0;
            if (vw2_rec_get(rec, tok)) {           /* duplicate name         */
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

/* Emit one record. Empty sections carry the "-" marker so the section
 * structure round-trips byte-stably (README §3 lexical rules). Returns 0
 * on success, VW2_EIO on any write error. */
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

/* ---------------------------------------------------------------- load */

static inline void vw2__path(const vw2_store_t *s, int shard, char *out, size_t cap)
{
    snprintf(out, cap, "%s/%s", s->dir, vw2_shard_name[shard]);
}

/* growing line reader: no length limit (README: no parse-and-truncate).
 * Returns the line (caller frees) without the trailing newline, or NULL at
 * EOF / OOM (*oom set). */
static inline char *vw2__readline(FILE *f, int *oom)
{
    size_t cap = 4096, len = 0;
    char *buf = (char *)malloc(cap);
    if (!buf) { *oom = 1; return NULL; }
    for (;;) {
        if (!fgets(buf + len, (int)(cap - len), f)) {
            if (len == 0) { free(buf); return NULL; }
            break;
        }
        len += strlen(buf + len);
        if (len && buf[len - 1] == '\n') break;
        if (cap - len < 2) {
            char *nb = (char *)realloc(buf, cap *= 2);
            if (!nb) { free(buf); *oom = 1; return NULL; }
            buf = nb;
        }
    }
    while (len && (buf[len - 1] == '\n' || buf[len - 1] == '\r')) buf[--len] = 0;
    return buf;
}

/* the isa= of a stamp from before v1.4: the first shard file of dir whose header carries an @meta with isa=;
 * 0 = none. Only header lines are read. */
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

/* Loads one shard file into the store. VW2_OK, VW2_EVERSION (poisoned),
 * VW2_ENOMEM; a missing file is VW2_OK with present=0. Never touches tmps
 * (sweeping happens at open only). */
static inline int vw2__load_shard(vw2_store_t *s, int shard)
{
    char path[640];
    char *line;
    FILE *f;
    int first = 1, oom = 0, rc = VW2_OK;
    int file_isa = 0;   /* the instruction set this file's @meta names (a stamp from before v1.4) */

    vw2__path(s, shard, path, sizeof path);
    f = fopen(path, "rb");
    if (!f && vw2_shard_name_legacy[shard]) {       /* rename compat (above) */
        snprintf(path, sizeof path, "%s/%s", s->dir,
                 vw2_shard_name_legacy[shard]);
        f = fopen(path, "rb");
        if (f)
            fprintf(stderr, "[wisdom2] %s: loaded legacy %s; saves write %s\n",
                    s->dir, vw2_shard_name_legacy[shard],
                    vw2_shard_name[shard]);
    }
    if (!f) return VW2_OK;                          /* missing = empty, fine  */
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
            {   /* isa= in a stamp from before v1.4: the build of this file's rows that name none */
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
            if (r == 1 && !rec.key.isa)   /* a row from before v1.4: its file's stamp's build, else its store's
                                           * stamp's (a shard written unstamped), else this store's */
                rec.key.isa = (uint8_t)(file_isa ? file_isa : s->stamp_isa ? s->stamp_isa : s->isa);
            if (r == 1 && s->isa && rec.key.isa != s->isa) {
                /* ANOTHER BUILD'S ROW: set aside as text, its isa= written into the key */
                char *t = NULL;
                const int had = strstr(line, " isa=") != NULL && strstr(line, " isa=") < strstr(line, " | ");
                if (!had) {
                    const size_t kl = vw2__line_keylen(line), ll = strlen(line);
                    const char *nm = vw2_isa_name[rec.key.isa];
                    t = (char *)malloc(ll + strlen(nm) + 6);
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
                    vw2_rec_t *nr = (vw2_rec_t *)realloc(s->rec, (size_t)nc * sizeof *nr);
                    if (!nr) { vw2__oom(); vw2_rec_free(&rec); free(line); fclose(f); return VW2_ENOMEM; }
                    s->rec = nr; s->caprec = nc;
                }
                rec.shard = shard;
                s->rec[s->nrec++] = rec;
            } else if (r == 0) {
                if (vw2__opaque_push(s, shard, line) != VW2_OK) { free(line); fclose(f); return VW2_ENOMEM; }
            } else { free(line); fclose(f); return VW2_ENOMEM; }
        } else {
            /* unknown @-directive / future record kind: opaque carry */
            if (vw2__opaque_push(s, shard, line) != VW2_OK) { free(line); fclose(f); return VW2_ENOMEM; }
        }
        free(line);
    }
    fclose(f);
    if (oom) return VW2_ENOMEM;
    if (first) {
        /* file existed but had NO header line (zero-byte / crash-truncated):
         * never silently empty (README §3) */
        fprintf(stderr, "[wisdom2] REFUSED %s: empty or headerless file — poisoned, "
                        "no banking/saving to it\n", path);
        s->poisoned[shard] = 1;
        return VW2_EVERSION;
    }
    return rc;
}

/* ------------------------------------------- nthreads= on load (v1.3) */

/* the payload tokens that meant "raced at T" before v1.3, per family, and
 * what moves with them: on the T row the twins take their plain names,
 * the tags are dropped; the one-thread row loses every threaded token. */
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

static inline int vw2__migrate_nthreads(vw2_store_t *s)
{
    /* threaded tokens: dropped from the one-thread row, carried by the T row */
    static const char *const MT[] = {
        "cmt", "cmts", "cmtf", "mtarm", "msw", "nls", "mtns",
        "cmt_c2r", "il_mt", "il_mt_tw", "il_mtsb", "il_mt_ip", "il_mtsb_ip",
        "pq", "pqn", "pq_c2r", "pqn_c2r", NULL };
    /* the T tags: dropped everywhere */
    static const char *const TAG[] = { "cmtt", "cmtt_c2r", "axt", "axns", "il_mt_t", "il_mt_ip_t", "pqt", NULL };
    /* the 2D twins: renamed on the T row, dropped from the one-thread row */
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
        {   /* the T row already exists (a store split once but saved with the
             * one-thread row's tags intact): strip the tags, add nothing */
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
        {   /* the twins replace the plain tokens they shadowed: set the
             * renamed ones last so they win (vw2_rec_set keeps the FIRST) */
            int k;
            for (k = 0; TWIN[k][0]; k++) {
                const char *v = vw2_rec_get(r, TWIN[k][0]);
                if (!v) continue;
                vw2__rec_del(&nr, TWIN[k][1]);
                if (vw2_rec_set(&nr, 1, TWIN[k][1], v) != VW2_OK) { vw2_rec_free(&nr); return split; }
                if (!strcmp(TWIN[k][0], "wlt")) { vw2__rec_del(&nr, "tf"); vw2_rec_set(&nr, 1, "tf", atoi(v) > 0 ? "1" : "0"); }
            }
            {   /* the T verdict's own measure, where the race kept one */
                const char *v = vw2_rec_get(r, "axns");
                if (!v) v = vw2_rec_get(r, "mtns");
                if (v) { vw2__rec_del(&nr, "ns"); vw2_rec_set(&nr, 2, "ns", v); }
            }
            /* a real row whose two directions were raced at different T:
             * this row keeps the direction raced at T, the other direction's
             * verdict stays unraced on it */
            if (tag2 && atoi(tag2) != T) vw2__rec_del(&nr, "cmt_c2r");
        }
        /* the one-thread row loses the threaded verdict */
        for (j = 0; TAG[j]; j++) vw2__rec_del(r, TAG[j]);
        for (j = 0; MT[j]; j++) vw2__rec_del(r, MT[j]);
        for (j = 0; TWIN[j][0]; j++) vw2__rec_del(r, TWIN[j][0]);
        if (s->nrec == s->caprec) {
            int nc = s->caprec ? s->caprec * 2 : 64;
            vw2_rec_t *grown = (vw2_rec_t *)realloc(s->rec, (size_t)nc * sizeof *grown);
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

/* ------------------------------------------------------------ store lock */

/* ONE LOCK PER STORE DIRECTORY (owner, 2026-10-04), held across a save's
 * read-merge-replace and across the stale-tmp sweep. It is an OS lock on
 * <dir>/wisdom2.lock (LockFileEx / flock): a holder that dies releases it,
 * and nothing is ever broken by pid. The file stays in the directory.
 * vw2__lock waits up to wait_ms (0 = one try); VW2_LOCK_NONE = not taken:
 * held by another process past the wait, or (*cant_open) the directory
 * cannot hold the file -- missing, or not writable. */
#if defined(_WIN32)
typedef HANDLE vw2_lock_t;
#  define VW2_LOCK_NONE INVALID_HANDLE_VALUE
#else
typedef int vw2_lock_t;
#  define VW2_LOCK_NONE (-1)
#endif
#define VW2_LOCK_NAME "wisdom2.lock"
#define VW2_SAVE_LOCK_WAIT_MS 10000   /* a save is tens of milliseconds */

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

static inline vw2_lock_t vw2__lock(const char *dir, int wait_ms)
{
    return vw2__lock_ex(dir, wait_ms, NULL);
}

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

/* stale-tmp sweep at OPEN only (never during a save's merge re-read):
 * removes every "<shard>.tmp*" left by crashed writers. Runs under the store
 * lock, taken without waiting: a save in progress owns a live tmp, so an open
 * that finds the lock held sweeps nothing. */
static inline void vw2__sweep_tmps(const char *dir)
{
#if defined(_WIN32)
    char pat[640], full[900];
    WIN32_FIND_DATAA fd;
    HANDLE h;
    snprintf(pat, sizeof pat, "%s/wisdom2_*.txt.tmp*", dir);
    h = FindFirstFileA(pat, &fd);
    if (h == INVALID_HANDLE_VALUE) return;      /* nothing to sweep: no lock file made */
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
        if (!strncmp(n, "wisdom2_", 8) && strstr(n, ".txt.tmp")) {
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

/* load-time cross-shard dedup: duplicate full keys (the legacy of an old
 * re-route) resolve by the merge law; the loser is dropped from memory and
 * its shard marked dirty so the next writable save scrubs the stale line. */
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
            i--;                                    /* re-scan the moved slot */
            break;
        }
}

/* Open the store. dir==NULL resolves $VFFT_WISDOM_DIR, else the compiled
 * default VFFT_WISDOM_DIR_DEFAULT (the tree's src/wisdom/, set by the
 * build), else ".". The compiled default opens as asked: a create's winner
 * is saved there (owner, 2026-10-04: "the planner found the winner, why
 * don't write it to wisdom?"). Only the "." fallback of a build that knows
 * no store is never written -- a process must not scatter wisdom files into
 * whatever directory it runs in -- and its winners stay in memory.
 * `writable` guards the disk, never a bank. */
static inline int vw2_open(vw2_store_t *s, const char *dir, int writable)
{
    int i, worst = VW2_OK;
    memset(s, 0, sizeof *s);
    s->isa = (uint8_t)vw2__build_isa();   /* this build's rows are the table; the others set aside */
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
    s->stamp_isa = (uint8_t)vw2__dir_stamp_isa(s->dir);   /* for the rows of an unstamped shard file */
    vw2__sweep_tmps(s->dir);
    for (i = 0; i < VW2_NSHARDS; i++) {
        int r = vw2__load_shard(s, i);
        if (r != VW2_OK && worst == VW2_OK) worst = r;
    }
    vw2__dedup_loaded(s);
    {   /* rehome-on-load (the re-route law): a record residing in a shard
         * the router no longer maps its key to MOVES — in memory now, on
         * disk at the next writable save (both shards dirty: the old home
         * is scrubbed, the new one written). Poisoned shards are left
         * alone on both ends. */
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
    {   /* nthreads on load (v1.3): a pre-1.3 row carried its threaded verdict
         * in the payload, tagged with the T it was raced at (cmtt= il_mt_t=
         * pqt=, the 2D T-suffixed twins). It splits into the one-thread row
         * and a row keyed nthreads=T that carries the threaded verdict in the
         * plain tokens — in memory now, on disk at the next writable save. */
        int split = vw2__migrate_nthreads(s);
        if (split)
            fprintf(stderr, "[wisdom2] %s: %d threaded verdict(s) split into their "
                            "own nthreads= rows (saved on next writable save)\n",
                    s->dir, split);
    }
    {
        int aside = 0, cant_open = 0;
        for (i = 0; i < VW2_NSHARDS; i++) aside += s->nasd[i];
        if (s->writable)
        {   /* "writable" is said only of a folder that can take the store's files: the store's lock file is the
             * probe a save makes (missing, a file, or read-only: it cannot be opened). A folder that fails it gets
             * no word here -- the first save says it once ("missing or cannot be written"), when a winner is lost */
            vw2_lock_t lk = vw2__lock_ex(s->dir, 0, &cant_open);
            vw2__unlock(lk);
        }
        fprintf(stderr, "[wisdom2] %s: %d record(s) loaded%s%s%s\n", s->dir, s->nrec,
                !s->writable ? ", read-only" : cant_open ? "" : ", writable",
                worst == VW2_EVERSION ? ", SOME FILES POISONED" : "",
                aside ? " (and rows of other builds, kept)" : "");
    }
    return worst;
}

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

/* The CPU identity stamp for the header (common/support/cpu_identity.h builds
 * it); also captured from files at load. */
static inline void vw2_set_meta(vw2_store_t *s, const char *meta)
{
    snprintf(s->meta, sizeof s->meta, "%s", meta ? meta : "");
}

/* THE BUILD STAMP. A store that was told its build's id (vfft.c: the library
 * version and the commit of its sources) stamps every row it banks, and every
 * row it changes a field of, with bld=<id>: the build that raced it. Rows are
 * served whatever their stamp; it exists so the rows of an older build can be
 * listed and re-raced (vfft_wisdom_report). A row with no bld= was banked
 * before the stamp existed and counts as older than any build. */
static inline void vw2_set_build(vw2_store_t *s, const char *id)
{
    snprintf(s->build, sizeof s->build, "%s", id ? id : "");
}

/* the value of key= in a stamp, into out; 1 = present */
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

/* a stamp without its isa= field (the stamps from before v1.4 named the build too), into out */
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

/* Do `stamp` and `identity` name the same machine? Equal strings do, and so do two that differ only by
 * the isa= field the stamps from before v1.4 carried (the identity names the machine only). The identity
 * of a virtual machine (it carries vm=) shows core counts of the virtual machine's own: a stamp of the
 * same host and caches names the CPU it runs on. */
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

/* Is `stamp` a stamp of the CPU `identity` names? The same machine is (vw2_meta_same_machine); so is a
 * stamp from before the identity carried its caches and core counts (it has no pcores= field) when its
 * host= agrees: that one names the same CPU less completely, and the save replaces it with the full
 * identity. */
static inline int vw2_meta_same_cpu(const char *stamp, const char *identity)
{
    char a[64], b[64];
    if (vw2_meta_same_machine(stamp, identity)) return 1;
    if (vw2__meta_field(stamp, "pcores", a, sizeof a)) return 0;
    if (!vw2__meta_field(stamp, "host", a, sizeof a) || !vw2__meta_field(identity, "host", b, sizeof b) || strcmp(a, b)) return 0;
    return 1;
}

/* The measurement-mode guard, togglable by the owner of the store (the
 * create path applies the config guard here; tools pass writable at open).
 * Never overrides the unset-env forcing at open — callers that were forced
 * read-only for the wrong-cwd reason stay read-only. */
static inline void vw2_set_writable(vw2_store_t *s, int on)
{
    s->writable = (uint8_t)(on ? 1 : 0);
}

/* Repoint the store at a different directory for an explicit save-to-dir
 * (the vfft_wisdom_save(w, dir) API): every shard is marked dirty so the
 * whole in-memory table lands at the new location. Read state (records)
 * is kept; the old directory is not touched again. */
static inline void vw2_repoint(vw2_store_t *s, const char *dir)
{
    int i;
    if (!dir || !dir[0] || strlen(dir) >= sizeof s->dir) return;
    snprintf(s->dir, sizeof s->dir, "%s", dir);
    s->writable = 1;
    for (i = 0; i < VW2_NSHARDS; i++) {
        s->poisoned[i] = 0;      /* new dir: poison state belongs to old files */
        s->dirty[i] = 1;
    }
    for (i = 0; i < s->nrec; i++) s->rec[i].own = 1;
}

/* ---------------------------------------------------------------- lookup */

/* dangling-ref rule (README §3.3): a hit whose ref= target is absent from
 * the union (or unparseable) is a MISS — loud, then the normal miss path. */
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

/* Resolution (README §4.1 steps 1-2). Force-shaped env preemption is the
 * CALLER's step 0 — this module stores, it does not decide routes.
 * Seeds are never served from either tier; requests never carry wildcards;
 * wildcard tier prefers q=*-only records over ord/place wildcards. */
static inline const vw2_rec_t *vw2__lookup_phase(const vw2_store_t *s,
                                                 const vw2_key_t *req)
{
    int i, pass;
    for (i = 0; i < s->nrec; i++)                          /* 1: exact       */
        if (!vw2_key_has_wildcard(&s->rec[i].key) && vw2_key_eq(&s->rec[i].key, req)) {
            if (vw2__is_seed(&s->rec[i])) continue;
            if (!vw2__ref_ok(s, &s->rec[i])) continue;
            return &s->rec[i];
        }
    for (pass = 0; pass < 2; pass++)                       /* 2: wildcards   */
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
    return NULL;                                           /* MISS           */
}

static inline const vw2_rec_t *vw2_lookup(const vw2_store_t *s, const vw2_key_t *req)
{
    const vw2_rec_t *hit;
    if (vw2_key_has_wildcard(req)) {
        fprintf(stderr, "[wisdom2] lookup refused: request key carries a wildcard\n");
        return NULL;
    }
    hit = vw2__lookup_phase(s, req);
    /* lay fallback (v1.2): a lay-concrete request that missed retries as
     * lay=ANY, which under strict-equality serves matches ONLY pre-1.2
     * records. Two phases — never a serves wildcard — so (a) a per-layout
     * cell strictly outranks the legacy dual row it supersedes, and (b) the
     * legacy rows keep their own exact-beats-wildcard precedence intact
     * (the shipped n=512 cell has a concrete row AND a q=* vintage row with
     * conflicting il_kv; a serves-level wildcard would invert their order).
     * lay=ANY requests never reach here: phase 1 already IS the pre-1.2
     * resolution for them, byte-for-byte. The LANE-MAJOR layouts (lm, slm)
     * never retry: they came after 1.2, so no lay-less row is theirs, and the
     * lay-less row at their n and q is the transform-contiguous batch's
     * verdict (the eng=classic row carries chain= like a column row). */
    if (!hit && req->lay != VW2_LAY_ANY && req->lay != VW2_LAY_LM && req->lay != VW2_LAY_SLM) {
        vw2_key_t fb = *req;
        fb.lay = VW2_LAY_ANY;
        hit = vw2__lookup_phase(s, &fb);
    }
    return hit;
}

/* Seed iterator: neighbor/seed records as race PROPOSALS only (never
 * verdicts). Caller filters with its own predicate. */
static inline const vw2_rec_t *vw2_scan(const vw2_store_t *s, int *cursor)
{
    if (*cursor < 0 || *cursor >= s->nrec) return NULL;
    return &s->rec[(*cursor)++];
}

/* ------------------------------------------------------------------ bank */

/* internal upsert with a PINNED shard (used by save's merge; no guard or
 * wildcard checks — those belong to the public entry). Merge law applies.
 * On success the record's tokens are MOVED into the store. */
static inline int vw2__bank_pinned(vw2_store_t *s, vw2_rec_t *rec, int shard)
{
    int i;
    for (i = 0; i < s->nrec; i++) {
        int rc;
        if (!vw2_key_eq(&s->rec[i].key, &rec->key)) continue;
        rc = vw2__merge_allows(&s->rec[i], rec);
        if (rc != VW2_OK) return rc;
        {
            /* loud when a same-rank replacement changes the engine — the
             * migrator's dual-fold signal (README §4.2) */
            const char *ie = vw2_rec_get(&s->rec[i], "eng"), *ne = vw2_rec_get(rec, "eng");
            if (ie && ne && strcmp(ie, ne))
                fprintf(stderr, "[wisdom2] note: replacement changes eng=%s -> eng=%s "
                                "on an existing cell\n", ie, ne);
        }
        if (s->rec[i].shard != shard) s->dirty[s->rec[i].shard] = 1;  /* scrub old */
        vw2_rec_free(&s->rec[i]);
        s->rec[i] = *rec;
        s->rec[i].shard = shard;
        s->dirty[shard] = 1;
        memset(rec, 0, sizeof *rec);
        return VW2_OK;
    }
    if (s->nrec == s->caprec) {
        int nc = s->caprec ? s->caprec * 2 : 64;
        vw2_rec_t *nr = (vw2_rec_t *)realloc(s->rec, (size_t)nc * sizeof *nr);
        if (!nr) { vw2__oom(); return VW2_ENOMEM; }
        s->rec = nr; s->caprec = nc;
    }
    rec->shard = shard;
    s->rec[s->nrec++] = *rec;
    s->dirty[shard] = 1;
    memset(rec, 0, sizeof *rec);
    return VW2_OK;
}

/* Public bank: wildcard law + routing, then the pinned upsert. ALWAYS
 * accepted in memory: a store that cannot be written keeps and serves the
 * winner for its process (the disk guard is the save's). The record is
 * marked as this process's own. On success its tokens are MOVED (caller
 * must not free them). */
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
    rec->key.isa = s->isa;   /* the build that banked it (0 in a part plan's store: the parent's build) */
    if (s->build[0]) (void)vw2_rec_set(rec, 2, "bld", s->build);
    return vw2__bank_pinned(s, rec, shard);
}

/* Nothing this process banked so far is ever saved by the create path: the
 * rows stay in memory and serve. For winners raced under conditions the
 * library knows were bad (common/support/race_scope.h). The explicit full
 * save (vw2_save) is not affected. */
static inline void vw2_disown(vw2_store_t *s)
{
    int i;
    for (i = 0; i < s->nrec; i++) s->rec[i].own = 0;
}

/* Field-scoped promotion (README §4.2): set one payload field on the record
 * at `key`. Residency is sticky — promotion never re-routes a record. */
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

/* ------------------------------------------------------------------ save */

static inline int vw2__emit_header(FILE *f, const vw2_store_t *s)
{
    int i;
    if (fprintf(f, VW2_MAGIC " %d.%d\n", VW2_MAJOR, VW2_MINOR) < 0) return VW2_EIO;
    for (i = 0; i < VW2_NLEGEND; i++)
        if (fprintf(f, "@legend %s\n", vw2_legend[i]) < 0) return VW2_EIO;
    if (s->meta[0] && fprintf(f, "@meta %s\n", s->meta) < 0) return VW2_EIO;
    return 0;
}

static inline int vw2__replace_file(const char *tmp, const char *path)
{
#if defined(_WIN32)
    /* a reader (this process's or another's) holding the shard open blocks
     * the replace with a sharing violation for as long as it reads; such
     * holds last milliseconds to a few seconds, so retry for up to ~3 s
     * before the caller gives the save up */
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

/* Dirty-only, merge-on-save, atomic, RESIDENCY-emitted (README §4.2).
 * Every write is checked: any failure removes the tmp and leaves the old
 * file intact. Records this store holds in a DIFFERENT shard are scrubbed
 * from this shard's disk copy (the re-route cleanup). The whole save runs
 * under the store lock. own_only = upsert only the rows this process banked
 * (vw2_save_banked); else every resident of a dirty shard (vw2_save). A
 * saved shard's rows are no longer `own`: they are the disk's. */
static inline int vw2__save(vw2_store_t *s, int own_only, int lock_wait_ms)
{
    int shard, i, j, rc = VW2_OK;
    vw2_lock_t lk;
    if (!s->writable) { fprintf(stderr, "[wisdom2] save refused: read-only\n"); return VW2_EREADONLY; }
    for (shard = 0; shard < VW2_NSHARDS; shard++)
        if (s->dirty[shard]) break;
    if (shard == VW2_NSHARDS) return VW2_OK;          /* nothing to write */
    {
        int cant_open = 0;
        lk = vw2__lock_ex(s->dir, lock_wait_ms, &cant_open);
        if (lk == VW2_LOCK_NONE && cant_open)
            return VW2_EREADONLY;     /* a missing or unwritable directory: the caller says it once */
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

        /* merge base = current on-disk content (may have moved under us) */
        memset(&disk, 0, sizeof disk);
        snprintf(disk.dir, sizeof disk.dir, "%s", s->dir);
        disk.writable = 1;
        disk.isa = s->isa;   /* the disk's rows of other builds land in disk.aside, as they are now */
        disk.stamp_isa = s->stamp_isa;
        lrc = vw2__load_shard(&disk, shard);
        if (lrc != VW2_OK) { vw2_close(&disk); rc = (lrc == VW2_EVERSION) ? VW2_EPOISON : lrc; continue; }

        /* scrub: disk records whose key THIS store holds in another shard */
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

        /* upsert my residents over the merge base (pinned: no re-route) */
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
        /* my opaque lines ride along (disk's own were loaded) */
        for (i = 0; i < s->nopq[shard] && !err; i++) {
            int dup = 0;
            for (j = 0; j < disk.nopq[shard]; j++)
                if (!strcmp(disk.opaque[shard][j], s->opaque[shard][i])) { dup = 1; break; }
            if (!dup && vw2__opaque_push(&disk, shard, s->opaque[shard][i]) != VW2_OK) err = 1;
        }
        /* the other builds' rows: the disk's copy as it is now (that build may have re-raced a row
         * since this store loaded it); mine only for a row the disk does not hold, as when saving
         * into another directory */
        for (i = 0; i < s->nasd[shard] && !err; i++)
            if (!vw2__aside_has_key(&disk, shard, s->aside[shard][i]) &&
                vw2__aside_push(&disk, shard, s->aside[shard][i]) != VW2_OK) err = 1;
        if (err) { vw2_close(&disk); rc = VW2_ENOMEM; continue; }

        /* the stamp: an unstamped file takes this store's; an older stamp of
         * the same CPU is replaced by the full identity. A file stamped for
         * ANOTHER CPU since this store was opened (two new CPUs reached one
         * unstamped folder) is not written: one CPU, one folder. */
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

/* every resident of each dirty shard: tools, migrations, the explicit save */
static inline int vw2_save(vw2_store_t *s)
{
    return vw2__save(s, 0, VW2_SAVE_LOCK_WAIT_MS);
}

/* the create path: only the rows this process banked */
static inline int vw2_save_banked(vw2_store_t *s)
{
    return vw2__save(s, 1, VW2_SAVE_LOCK_WAIT_MS);
}

/* ------------------------------------------------------------ quarantine */

/* Append-only by design (quarantined rows are kept forever with reasons —
 * README §2.1). Honors the write guard; reason/from obey the lexical rules;
 * raw= is the LAST token and runs to end-of-line (CR/LF stripped). */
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

#endif /* VFFT_WISDOM2_H */
