# VectorFFT Wisdom System

*(Status: design of record; implementation in progress — see
`docs/roadmap/wisdom2_campaign.md` for the transition plan. That plan is the
only place transition details live; this file describes how the system works.
Until a family's cutover closes, that family's legacy reader/writer path
remains the live system; the one rule in force everywhere from day zero is:
no new field or axis is ever added to a legacy wisdom file.)*

**Read this file before touching anything wisdom-related.** It is the one
complete declaration of the system. Every change is derived from the rules
below; if the rules genuinely have no answer, the gap is an owner decision —
never a convention you invent.

---

## 1 · What wisdom is

Wisdom is the library's store of **measured verdicts**: for a given problem,
which plan won a real race on this machine. It is never a heuristic — a
banked record reads back as a VERDICT and is replayed as truth.

The lifecycle law, with no exceptions:

> **Planning races and banks. Create resolves wisdom into function pointers
> and arguments on the handle. Execute reads nothing.**

## 2 · The store

### 2.1 Files

```text
src/wisdom/                                   (since 2026-09-24; per-host subtrees beside, e.g. Zen4/)
  wisdom2_oop.txt         1D c2c out-of-place verdicts + ALL 1D c2c order
                          (ord=nat) verdicts, both placements (2026-09-02)
  wisdom2_scr.txt         1D c2c in-place SCRAMBLED chains + the other trig (dct2..dct4, dst4, dht) verdicts
  wisdom2_real.txt        1D r2c / c2r verdicts (routes + factorizations) + the real-to-real cells
                          (t=dst1, t=dst2, t=dst3: eng=dst and the real FFT inside as a child in role,
                          dst_; t=dct1: eng=dct, dct_)
  wisdom2_prime.txt       Bluestein / Rader engine verdicts
  wisdom2_2d.txt          2D composite verdicts
  wisdom2_3d.txt          3D (and higher-rank) composite verdicts
  wisdom2_quarantine.txt  records rejected with a stated reason; kept, never deleted
  wisdom2f_oop.txt        the single-precision library: 1D c2c verdicts, both placements, and 1D batches
  wisdom2f_2d.txt         the single-precision library: 2D verdicts, and the shortlists of the row plans
  wisdom2f_3d.txt         the single-precision library: verdicts of rank 3 to 7
  wisdom2f_quarantine.txt the single-precision library: its rejected records
```

All files share one grammar and one module.

**Read model:** lookup consults the union of the module's shard table (the
files above) — the per-family split is a write-side sharding choice only.
**Write model:** the module owns one key→file routing table (by transform,
rank of `n=`, and placement; the prime shard additionally routes on the
engine field — sharding may peek at payload, semantics never do). New banks
route by the table; **save emits every record into the shard it resides
in** — a record only moves when a re-bank re-routes it, and then the module
marks both shards dirty and scrubs the stale copy from the old file.
**Family identity lives in the record's key, never in the filename**; the
one-file collapse is a one-line edit of the shard table — the format needs
no change.

Any other `*wisdom*.txt` in that folder is a frozen legacy store: read-only
history. Never edit one, never add fields to one; new axes land here.

**Out of scope by decision:** `strided_adopt.wis` (the adoption sidecar under
`$VFFT_ADOPT_WISDOM_DIR`, with its own grammar and module,
`adopt_wisdom.h`) stays live and untouched — not migrated, not frozen.
`k1_bank_tmp.txt` and `_*.log` files found near wisdom dirs are tool
droppings, not wisdom — never migration inputs.

### 2.2 Directory and the write guard

- One directory holds the store: a create's `config.wisdom_dir`, else
  `$VFFT_WISDOM_DIR`, else the build's compiled default (`src/wisdom/`,
  `VFFT_WISDOM_DIR_DEFAULT`), else none: a build that knows no store keeps its
  winners in memory and never writes the current directory. The frozen bundle (`spike_wisdom.txt` and its companions) is not
  in the store: it stays in `generator/generated/` and the library reads it
  from there (`VFFT_FROZEN_WISDOM_DIR`).
- **A winner is always kept and always saved** (owner, 2026-10-04). A bank
  is accepted in memory whatever the store's disk guard says; a create that
  races saves the rows it banked before it returns (`vw2_save_banked`, under
  the store lock `wisdom2.lock`). A create the library makes inside another one (a child, a
  worker clone, a private store's plan) keeps the flag its parent passed, and
  a clone or a private store never saves. `VFFT_WISDOM_WRITE=0` turns saving
  off for a process. A store directory that cannot be written is said once
  and its winners stay in memory.
- Tools that own their store directly (the migrator, offline planners) pass
  an explicit writable flag at open instead. ⏳ Optional extension (open):
  an env twin for the config field — not implemented; add only on owner
  request.

### 2.3 Text contract

Files are LF-only (pinned by `.gitattributes`; writers open `"wb"` and emit
`\n`; readers tolerate `\r\n`). New wisdom filenames must end `.txt` under
`src/wisdom/` — the `.gitignore` negation covers that tree, subfolders included.

## 3 · Record grammar

Line-oriented text. `#` = comment. The first line is the version header and
it is **checked**: bad magic or an unsupported major version means the file
is refused — one loud stderr line, and banking to that path is disabled so a
save can never clobber a file the reader could not understand. A wisdom file
is never silently empty.

**Lexical rules:** tokens are whitespace-separated `key=value` pairs; values
are bare (no whitespace, no quotes, no escapes) — the writer refuses
violations at the API. Sections are separated by `" | "` (pipe with one
space each side); pipes never appear in values; an empty section is written
as the single marker token `-`. A line the parser cannot fully own — a bare
token, a duplicated token name — is carried opaque as a whole, never
truncated. Lines have no length limit. The single lexical exception: `raw=`
in `@quarantined` records is always the LAST token and its value runs to
end-of-line (escape-free, so any legacy line survives verbatim).

```text
@vw2 1.4
@legend <one line per rule — writer-emitted, §3.5>
@meta host=intel-f6m183 l1d=49152 l2=2097152 l3=37748736 pcores=8 ecores=16

@cell t=c2c n=8192 q=* ord=* place=* | eng=split_oop sp_route=ccol chain=8.32.32 vars=t1s.flat.log3 | ran=4 ns=19289.3 metric=fwd1 units=ns src=migrated from=oop_wisdom.txt:119
@cell t=c2c n=4096 q=1 ord=nat place=ip | mode=zcasc ref=cell(t=c2c,n=4096,q=1,ord=scr,place=oop) | ran=1 ns=8891.0 metric=fwd1 units=ns arms=2 src=race bin=vfft_create@ce40f78d date=2026-08-19
@cell t=c2c n=64x64 q=1 ord=nat place=* | rowplan=4.16 rowvars=log3.flat rowdif=1 colplan=2.16.2 colvars=flat.t1s.t1s coldif=0 b=8 | ran=1 ns=7485.2 metric=fwd1 units=ns src=migrated from=fft2d_c2c_wisdom.txt:19
@quarantined reason=garbage-variant-token from=oop_wisdom.txt:45 raw=4096 1 2 3 32 16 8 690 -1435841587 32761 81219.0
```

(The first example is a migrated record — wildcards and `from=` belong
together. The second is a fresh bank — concrete axes, race provenance. A
fresh bank carrying a wildcard is illegal and the writer refuses it.)

### 3.1 KEY — the problem (before the first `|`)

The key states what the caller asked for, never how it was served
(MKL-descriptor-shaped).

| token | meaning |
|---|---|
| `t=` | the mathematical transform: `c2c r2c c2r dct1..dct4 dst1..dst4 dht`. Never a route, never an algorithm (Bluestein/Rader are engines in the payload; a prime-N request is still `t=c2c`), never fused with rank (no `fft2d_*` tags). |
| `n=` | the domain shape. **Rank lives here**: `n=1024` (1D), `n=64x64` (2D), `n=32x32x32` (3D), `n=AxBxCxD` (4D/ND). Extents are ORDERED (`64x32 ≠ 32x64`). Real transforms key the REAL length. |
| `q=` | the REQUESTED quantity (howmany) — the caller's number, never the executed width. |
| `ord=` | `nat` \| `scr` — explicit in EVERY record. Order is a key, never a ranking axis; lookups never cross order classes. |
| `place=` | `ip` \| `oop`. |
| `dir=` | `fwd` \| `bwd`. Absent = the verdict serves both directions from one plan, which is still the case for almost every cell. Present = this record is a per-direction verdict and is addressed separately. IN USE by the K=1 engine (`eng=k1`): the blocked kernel-variant verdict is directional, because the forward and backward slots are different kernels and measurably disagree, so the backward pick is a `dir=bwd` sibling of the forward cell rather than more `il_kv` bits. A reader that does not ask for a direction must skip records that carry one — a directional sibling shares every other key component, so an unguarded scan matches it by accident. |
| `role=` | absent = the problem verdict at the key (v1.1). `comp` = an engine-internal COMPONENT recipe (every K=1 `eng=k1` row; the kind-4 component). `method` = the IL prime engine's METHOD verdict (`eng=rader\|bluestein` + its inner, 2026-10-22), keyed apart from the in-place scrambled cell's `role=comp` route row. `shortlist` = the CANDIDATES of the 1D plan a 2D c2c plan runs as one of its passes (2026-11-24, `il/wisdom/wisdom2_child.h`): the first plans of the one-thread 1D race at that length and placement, keyed like the 1D cell they were raced as (`t=c2c n=N q=1 ord=nat place=ip\|oop role=shortlist lay=il`) and kept in the 2D shard; no 1D request reads it, and a 2D create still reads no 1D row. Equality-matched; a binary that does not know a value carries the row opaque. |
| `isa=` | the instruction set of the build that raced the row (v1.4): `avx2` \| `avx512`, written last in the key on every row. A store opened by a build holds only that build's rows in its table, so no lookup and no scan of the table can serve another build's verdict; the other builds' rows are set aside at load as text and written back at every save of their shard, taken from the disk's copy at that moment (that build may have re-raced a row since). A row without `isa=` (a file from before v1.4) is the build named by its file's `@meta`, else by the first stamped file of its store, else this build's. A part plan's rows (`rp_` ... `dct_`) carry none: they are their parent's build. An unknown value is carried opaque. Not compared by the matchers: the table never holds two builds. |
| `nthreads=` | the thread count the verdict was raced at and serves (v1.3). Absent = one thread. A threaded plan's row is its own, complete on its own: the plain tokens are its verdict at that T. Equality-matched; a lookup never crosses thread counts. The K=1 family's route is thread-independent (serial kernels; threading is a flag on the route), so the route race banks the one-thread row and a plan at T > 1 gets its row as a copy of that route with its own threaded verdict (`il_mt` ...) raced at T; the 2D and 3D families race their whole verdict at T. |

**Wildcards:** `q=*`, `ord=*`, `place=*` mark an axis-agnostic record. They
are legal ONLY on migrated records (`from=` required) — an explicit statement
that the legacy verdict genuinely served every value of that axis. New banks
stamp concrete values; the writer refuses a wildcard without `from=`. An
exact-key hit always beats a wildcard record, so wildcards retire naturally
as cells re-race.

**Layout (split vs interleaved) is never a key token.** It is a strategy
property — an *output* of planning — and appears only in the payload.
An unknown token in the KEY section makes the record invisible to lookup and
is carried opaquely on resave: future key axes (`nthreads=` landed as v1.3, `isa=` as v1.4) land as
additive minor versions that older binaries can neither serve, strip, nor
collapse.

### 3.2 PAYLOAD — the verdict (between the pipes)

Open vocabulary, registered in the module's field table (§4.3). Typical
fields: `eng=` (winning engine/strategy: mono, il2p, il3p, zcasc, zsplit,
bailey, split_oop, classic, stride, zr2c, bluestein, rader …), `route=`,
`chain=` (dot-joined factors), `vars=` (dot-joined variants), per-engine
knobs (`t2q= kv= sp_kv= zt_tw= zt_l1= zr_kv= b= k_pad= path= mode= m=`), and
the pad verdict as a named field (`pad_me=`; `il_me=` retired 2026-09-03).

### 3.3 The signpost rule (`ref=`)

A verdict that says "strategy X won" does **not** copy X's recipe — it
carries a `ref=` pointing at the component record that owns the recipe. One
recipe, one place: when the component re-races to a better recipe, every
referencing verdict is automatically current. Copies are forbidden — a copy
is stale the moment its source improves.

Syntax: `ref=cell(<complete key tuple, comma-joined>)` — always the full key,
never partial. Resolution scope: the union of all loaded files. A dangling
ref (target deleted, quarantined, or not yet present) makes the referencing
verdict a MISS — one loud stderr line, then the normal miss path (re-race,
re-bank, save). Never a hard error, never a silent
default.

Emission scope: a writer emits a signpost only where a component record
exists to point at. In the stride codec that is the CASCADE mode row
(`mode=zcasc`, `place=ip` at either order, and the dummy-chain `@natoop`
placeholder), whose recipe — chain, terminator pick (`zs_t2q`/`zt_t2q`),
tile width and fence (`zt_tw`/`zt_l1`) — is the `ord=scr place=oop` kind-4
cell. Two kind-4 rows can exist at one N: the problem VERDICT (role absent;
banked by the OOP create's own race, and a hit attaches the cascade for
OOP) and the COMPONENT recipe (`role=comp`; banked by an in-place or odd
race — and by the offline planner for every odd-mid cell — which must never
attach an OOP route by fiat). A comp row may also carry the cascade's per-T
MT verdict (`zt_mt_t=`/`zt_mt=`), as may the verdict row. A K>1 interleaved
batch has its own row at `q=K` and the plan's thread count (`eng=tcb
tcmt=0|1`, keyed `nthreads=T` since 2026-11-01): the transform-contiguous
wrapper's serial-vs-slabs verdict, which moves with T because a slab is
ceil(K/T) transforms; `eng=tcb` fails every family gate, so no reader can
serve it as a plan. An in-place caller
replays comp first, then the verdict; its mode row's `ref=` names whichever
served. A mode row never carries the caller's classic chain as its own —
that chain is a SPLIT caller's plan (the served recipe only for the tape
modes; `mode=conv` is no longer written: an interleaved cell has no convert
arm since 2026-09-03). A dummy-chain row of any other mode
(prime/Rader `ord=scr`, `mode=ilp`) is SELF-CONTAINED — its engine rebuilds
from N alone — and carries neither `chain=` nor `ref=`; the reader accepts
it bare. A signpost at a self-contained cell points at a record that never
exists and makes the cell a permanent MISS (re-raced on every create).
The prime cell's method verdict (`eng=rader|bluestein` + the raced inner
`in= in_sh= in_tw=`) is its own row, keyed `ord=scr place=ip role=method
lay=il` (2026-10-22): the in-place scrambled cell's K=1 route row
(`role=comp`, `eng=k1 il_route=...`) shares every other key component, and
the two rows are banked and read side by side. In the float library the inner
is always `in=1d`, a 1D plan of the library with `in_sh=` points, and there is
a third method: `eng=split`, whose `in_sh=` is the side N1. On several threads
the row of a split also has `mt=1`, or `mt=0` where the split built for one
thread was faster (`il/rank1/il_prime_f32.h`).

### 3.4 MEASURE + PROVENANCE (after the second pipe)

| token | meaning |
|---|---|
| `ran=` | the EXECUTED batch geometry of the run that produced the number — e.g. `q=1` served by the split engine runs a 4-lane batch ⇒ `ran=4`; an interleaved single transform ⇒ `ran=1`. Never conflated with `q`. |
| `ns=` `metric=` `units=` | the number with EXPLICIT identity: `metric=fwd1` (forward-only per call) \| `bwd1` (backward-only per call) \| `joint2` (joint fwd+bwd); `units=ns` \| `cyc`. Numbers with different metric/units are never compared or converted — the module's compare helper refuses. Informational records carry no `ns=` token (absent ≠ 0.0). |
| `arms=` | how many arms the race had. `arms=1` + `src=env:<VAR>` marks an env-shaped one-armed verdict; a later real race outranks it at merge. |
| `src=` | `race` \| `env:<VAR>` \| `migrated` \| `seed` (a seed proposes candidates for a future race and is never served as a verdict). `migrated` serves like `race` (the number WAS raced); a fresh same-metric race outranks it. |
| `rp_* turn_* csk_* tpc_* plane_* dst_* dct_*` | a 2D/3D row's CHILDREN in role (`il/wisdom/wisdom2_child.h`): row i of the child's private store as `<pre>k<i>=<key, spaces as commas>` plus `<pre><i>_<token>=<value>` per payload token; a 2D row nests whole under a 3D row's `plane_`. `dst_` (2026-11-14): the real FFT inside a DST-II or DST-III cell (`il/real/dst.h`), an R2C on the `t=dst2` row and a C2R on the `t=dst3` row, raced with every candidate timed as the whole DST (`il/real/real_role.h`); the row is stamped `place=oop` and serves both placements. The same for the real FFT inside a DST-I cell (`dst_` on the `t=dst1` row, an R2C at 2 (N + 1)) and inside a DCT-I cell (`dct_` on the `t=dct1` row, an R2C at 2 (N - 1)); `il/real/dct1_dst1.h` |
| `rfw=` | a one-thread 2D c2c row's ROWS-FIRST walk (2026-11-24, `il/rank2/il2d_tier.h`): the strip width in columns at which the natural column chain runs in place on the destination, after the rows moved the plane there; `0` or absent = the walk the row's other tokens name. Raced on a cold cell against that walk, on composite and odd columns (`il/planning/policy_il.h`). Out of place on the per-row route the rows run through the out-of-place K=1 plan at N2, kept on the row under `csk_*`. |
| `srow=` | a 2D c2c row of the float library: the walk that runs the rows first, each straight to its scrambled place, and then the column stages in reverse, in place (`il/rank2/il2d_srow.h`). `0` = the walk that the row's other tokens name was faster. Otherwise its chain, joined by dots, and its form after a slash: `/c` in place along the cycles of the map, `/s` in place through a scratch plane, `/d<k>` threads that share the stages before stage k by digits, `/l<k>` by columns, and a `p` where the finished rows are stored past the cache (`/p`, `/d1p`, `/l2p`). |
| `nsp=` | a c2c row of rank 3 to 7 of the float library, beside `nsw=`: `1` = the strips of the first axis store past the cache (`il/rank3/fftnd_il.h`). |
| `one_*` | a contiguous batch's row of the float library, where the caches do not hold the batch: the plan of one of its transforms, as a child's rows (the grammar of `rp_*` above), one for each thread count that the batch builds it at. It is raced on cold data, so it is not the plan of a single transform (`il/planning/policy_il.h`, `vfft_policy_pq_own_rows`). |
| `nc= c<i>_*` | a `role=shortlist` row's payload: `nc=` the number of candidates (at most 8) and, for candidate i = 1..nc in the 1D race's order, its whole recipe as a child's rows under the prefix `c<i>_` (the grammar of `rp_*` above: `c1_k1=<key>`, `c1_1_il_route=...`). Candidate 1 is the race's winner with everything its create banked; the others carry their route row and, for a pair or a three-stage chain, their own raced backward forms. The race runs once per length and placement; every 2D c2c plane with that row length (turn length, skewed-pass row length, prime column length) creates its 1D plan from candidate 1 and then times the candidates on its own whole transform at its thread count, banking the winner under `rp_` / `turn_` / `csk_` as before (`il/rank2/il2d_tier.h`, `_il2d_child_create` and `_il2d_child_final`). One `rp_` recipe is not from this list: where ZCP serves the row length and the two passes of a pair win the plane's own race (`ro=3`), that pair. Only a store that names its build keeps one; a 2D plane planned inside a 3D plan uses the 3D create's store for them, and a four-step's 2D child has none. A recalibrating create races again and replaces it. The 2D REAL tier keeps its own records, `t=r2c` / `t=c2r` at the row length, with `nthreads=<T>` where the plane is threaded (its row plan is a batch created at the plane's thread count): `nc=1 c1_*` is the 1D real cell the row batch runs (the batch's own row stays on each plane), and `x0_* x1_*` on the one-thread record are the zr2c row engine's raced child at route 0 and route 1, which the row engine race of every plane builds its engines from (`il/rank2/il2d_real_plan.h`, `_il2d_rowx_zr2c`). An odd row length's real plane shares the c2c record of its out-of-place row child. |
| `bin= date= bld= host= l1d= from=` | writer binary + vintage, date (migrated records keep the original race date when known), host stamps, and lineage (`from=<file>:<line>` for records carried in from legacy stores). |

### 3.5 The header: legend + evolution rules

The writer emits the header block on every save, generated from the module's
own rule tables, so it cannot drift from the code. It contains:

- `@legend` lines — ONE line per rule, in the module's rule-table order,
  each a fixed string constant (signpost, q-vs-ran, metric identity,
  layout-never-in-key, wildcards). The gate compares the writer's
  regeneration byte-for-byte against the committed file.
- The evolution rules: the reserved-field list (`sp_kv` first), the rule
  "new axes are added here as additive minor versions, never to frozen
  files", and the pointer `see src/core/wisdom2/README.md`.

### 3.6 Evolution rules

- Unknown tokens and unknown records are carried VERBATIM through
  load→bank→save. No code path parses-and-truncates; a stale binary cannot
  strip a newer field.
- Absent token = legacy behavior. No sentinels. Retired names are never
  reused (blacklist in the module).
- Minor version = additive tokens only. Major version = reader refusal.
- New fields and new axes are added HERE, never to a frozen legacy file.
- v1.3 (2026-09-25): `nthreads=` is a key axis. A pre-1.3 row carried its
  threaded verdict in the payload, tagged with the T it was raced at
  (`cmtt=`, `il_mt_t=`, `pqt=`, the 2D T-suffixed twins `rot= wlt= ...`);
  such a row splits at load into the one-thread row and a row keyed
  `nthreads=T` that carries the verdict in the plain tokens, and the files
  carry the split form after the next writable save.

## 4 · The module — one definition point

`src/core/wisdom2/wisdom2.h` is the ONLY parser and the ONLY writer of this
grammar, everywhere: library, calibrators, benches, gates. A lint gate keeps
it that way (no `@cell` emitter outside this folder).

### 4.1 Resolution order

Two layers, encoded once:

0. **Force-shaped env overrides preempt everything** (per the §5 table):
   a force env decides its route/field for this process before wisdom is
   consulted — env beats wisdom, the standing law. Suppress-shaped envs mask
   their single field inside the steps below. The one documented inversion:
   banked `il_kv` beats `VFFT_NO_ILBLK`.
1. exact key →
2. migration wildcard (`q=*`, then `ord=*`/`place=*`) →
3. MISS: the caller races, banks and saves.

**Neighbor cells are never served as verdicts** — a separate seed iterator
exposes them as race PROPOSALS only.

### 4.2 Banking and saving

- ONE dedup: upsert on the full key tuple. The merge law, rank-first:
  `race`/`migrated` > `env:*` > `seed` > unknown src values (a future source
  kind read by an old binary can never displace raced data). A HIGHER rank
  replaces unconditionally — a real race always displaces an env or seed
  verdict, whatever its metric. At EQUAL rank: newer date wins, a dated
  incumbent refuses a dateless challenger, and metric/units mismatch — or a
  measure-less challenger against a measured incumbent — is refused
  (never compare across metrics). A same-rank replacement that changes the
  engine logs one loud line (the migrator's dual-fold signal). Absent `src=`
  means a fresh bank (`race`).
- Saves are dirty-only and merge-on-save (the on-disk file is re-read and
  this process's delta upserted, so concurrent sessions banking different
  cells both survive), then atomic: write a pid-suffixed `.tmp`, flush and
  sync with every write CHECKED — any failure removes the tmp and leaves the
  old file intact — then `MoveFileEx(MOVEFILE_REPLACE_EXISTING)` on Windows
  / `rename()` on POSIX. (Do NOT copy adopt_wisdom.h's bare `rename()` — it
  fails over an existing target on Windows CRTs.) Stale tmps are swept at
  OPEN only, never during a save's merge re-read. Tables are dynamic;
  exhaustion is loud. Duplicate keys discovered across shards at load (the
  legacy of an old re-route) resolve by the merge law; the loser's shard is
  scrubbed on the next writable save. The quarantine file is append-only,
  honors the write guard, and carries the version header.
- A verdict bank after the chain step is a FIELD UPDATE on the axis-0 row,
  and only the chain race writes that row: a chain race that lands on the
  row's own chain (a recalibrate's) updates it in place -- every other verdict
  survives (the other direction's on the direction-shared real row, the
  children, the forms) and the measurement is refreshed; a chain race that
  lands elsewhere replaces the row. A tier that banks structure,
  width, form or forms verdicts calls `vw2_ilcol_row_ensure` first (the row
  with its chain and no verdict tokens, when none exists). A forms verdict
  the column builder raced before the row existed is re-banked by the create
  through `vw2_ilcol_forms_rebank`, which writes nothing when the row already
  carries it (a warm create writes nothing) or when there is no row (pins
  never bank).
- One constructor per verdict shape builds records from plans; hand-formatted
  lines do not exist. Field-scoped promotion is a supported API call —
  never line surgery on a wisdom file.

### 4.3 Field registry and portability

Every payload field is registered with a class:

- **STRUCTURAL** — ports across machines (routes, chains).
- **LOCAL** — placement-luck, machine-tied (`t2q`, `kv`, `il_kv`, `zr_kv`,
  `sp_kv`, tile widths — the whole kv family): on a host/L1 mismatch that
  FIELD degrades to re-race while the structural rest of the record still
  serves.
- **INFO** — never decision-load-bearing.

Adding a field = one registry line + the producer stamp + the consumer read.

### 4.4 Family surfaces — the folder's file map and the serving flow

Every wisdom-touching file lives in this folder. Per family, three layers:

| file | role | lifetime |
|---|---|---|
| `wisdom2.h` | THE grammar parser/writer + the store (shards, merge law, guard) | permanent |
| `wisdom2_oop.h` | oop family: entry struct, the chain/vars/zr2c-kv codecs, `entry_from_plan`, recipe→plan builders; plus the frozen-file loader/lookups | structs/codecs/builders permanent; loader = kill-switch tier |
| `wisdom2_oop_reader.h` | oop codec: records ↔ entry structs (`vw2_oop_lookup_*` twins, bank constructors, canonical keys, name tables) | permanent |
| `wisdom2_fftnd.h` | rank≥2 (2D/3D) family: entry structs, recipe→plan builders (`*_plan_from_entry`), the 3D extraction scratch; plus the frozen-file loaders/lookups/creators | same split: builders permanent; loaders = kill-switch tier |
| `wisdom2_2d_reader.h` | rank≥2 codec: `vw2_2d_*`/`vw2_3d_*` twins + bank constructors | permanent |
| `wisdom2_selftest.h`, `wisdom2_2d_gate.h` | module-owned gates (benches are thin drivers) | permanent |
| `wisdom2_migrate.h` | legacy-file migration + its gates; `vw2_migrate_drop_retired_nat` deletes the retired interleaved `@nat` rows (modes 6-8, D2) from a store directory (driver: `src/tools/wisdom2_drop_retired_nat.c`) | transitional (vendored, dies at v1.0) |

**Serving flow** (every family, one shape): the create path asks the
family's codec twin → the twin resolves a record (exact → wildcard tier)
and fills the family's entry struct → the family's `plan_from_entry`
builder turns the recipe into a plan. **Banking**: the race fills the same
entry struct → the family's bank constructor emits the record into the
store's memory → the guarded save persists it.

**Rank≥2 specifics** (the fftnd family):

- Keys are `n=N1xN2` / `n=N1xN2xN3` with ORDERED extents. Fresh banks
  stamp the canonical concrete key: `place=oop` always (the 2D/3D plan is
  placement-blind — one row serves both placements; the float library keeps
  a row for each placement of a complex plan, `place=ip` beside `place=oop`),
  and `ord=nat` for the
  order-blind real families; migrated wildcard rows serve the canonical
  request through the wildcard tier and sunset as cells re-race.
- Payload: `rowplan= rowvars= rowdif= colplan= colvars= coldif= b=`; the
  real families add `k_pad=` (stored VERBATIM, never re-derived — pad
  conventions differ by vintage; serve-side validation stays the plan
  builder's); rank-3 adds `ax0plan/ax0vars/ax0dif ax1plan/ax1vars/ax1dif`
  and reuses `row*` for the innermost pass, plus `ablock=` (LOCAL; absent
  = builder heuristic). Variant vocabulary: `flat/log3/t1s/buf`.
- A contiguous batch (`howmany > 1`) through the plane or volume queue
  (`il/rank2/plane_queue.h`) banks its loop-vs-queue verdict on the batch's
  own row (2026-11-01; `vw2_pq_bank`, `il/wisdom/wisdom2_2d_il_reader.h`):
  key `t=` the request's transform (`c2c`, `r2c` or `c2r`), the shape,
  `q=K`, the request's order class and placement, `lay=il`, `nthreads=T`;
  payload `pq=0|1|2` (the loop, the queue, the groups), `ran=K`. One row
  per shape, K, thread count, placement, order and direction: racing
  another K never displaces a verdict. The K=1 rows carry no queue verdict.
- `ns= metric=fwd1 units=ns` means one call of the KEYED transform (a
  `t=c2r` row's ns is a c2r call). 3D extraction banks are MEASURE-LESS
  (no ns token): the store serves the recipe; a measured verdict can
  always replace it, never the reverse.
- 3D is store-first: hit → build from the record; miss → the greedy
  per-axis search runs, its chains are extracted into the in-process
  scratch table and banked `src=race` (prime-axis cells bank nothing —
  override chains are not expressible as factor lists).

## 5 · Env law

One table in the module defines every override. The four shapes:

| shape | contract | members |
|---|---|---|
| force, never bank | env wins for this process (preempts wisdom); nothing persists while set | `VFFT_ZR2C_ROUTE`, `VFFT_IL_PAD`, `VFFT_SP_ROUTE`, `VFFT_FORCE_ZROUTE`, `VFFT_NO_ZTURN` (debug switches) |
| force + bank, stamped | the banked plan really ran the forced value; record carries `arms=1 src=env:<VAR>`; real races outrank it | `VFFT_TCUT` |
| suppress banked field | env set (any value) masks that field at lookup | `VFFT_TCUT` (masks `zt_tw` replay) |
| wisdom beats env | the one inversion, documented at the field | banked `il_kv` over `VFFT_NO_ILBLK` |

Kill switches (`VFFT_NO_IL2P`, `VFFT_NO_T2B`, `VFFT_NO_NAT_*`, `VFFT_NO_TCMT`)
are availability gates outside this table; none bank while set. Env is read
at CREATE time only. Dead names are never reused: `VFFT_PROTO_WIS`,
`VFFT_PROTO_PAD_WIS`, `VFFT_WISDOM`, `VFFT_WARM`, `VFFT_NO_K1`,
`VFFT_PROTO_WISDOM_OVERWRITE`.

## 6 · Extending the system

1. Read this file and the module's rule tables; derive the change from them.
2. A new payload field: one registry line (+class), producer, consumer;
   absent = legacy behavior.
3. A new key axis: an additive minor-version token (old records default to
   the legacy value; old binaries carry the token opaquely).
4. A new engine/route: a payload `eng=`/`route=` value entering the existing
   enumeration — never a new transform tag, never a new file, never a second
   parser.
5. If these rules give no answer, the decision is the owner's — present
   options, don't default.
