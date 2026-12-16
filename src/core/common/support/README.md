# `core/support/` — platform foundation

The bottom layer everything else depends on: the runtime environment (denormals, memory,
pinning, search knobs), the thread pool, and the 2D strided-codelet registry type. No FFT
math here — this is the floor the engine stands on.

| file | role |
|------|------|
| `env.h` | CPU/runtime setup (FTZ-DAZ, aligned + huge-page alloc, ISA/CPU query, core pinning) **+** env-overridable search-tuning knobs |
| `threads.h` | the **from-scratch** spin-based thread pool (K-split parallelism; no OpenMP/TBB) |
| `strided_codelets.h` | ABI-typed registry struct for the 2D Design-C "strided" row-FFT codelets |
| `ref.h` | **declarations-only** vtable type for the benchmark **reference backends** (MKL / FFTW) + the reference-independent helpers: role/regime enums, `ref_shape_t`, `ref_caps_t`, the N-arm order-neutralising scheduler, `ref_race_check`, `ref_ratio`, `csv_for`. Implementations (`ref_mkl.h`, `ref_fftw.h`) live outside the library (`gauntlet/ref_fftw.h`; the MKL one, `ref_mkl.h`, no longer exists) — they pull in `mkl_dfti.h` / bind `fftw3.dll`, which core must not |
| `diag.h` | loud-refusal helpers `_vfft_warn` / `_vfft_tname` — a config-space mistake is refused with an actionable line on stderr, never a bare NULL |
| `race_timing.h` | the racers' shared clock and median (`vfft_now_ns`, `_il_ab_med9`) — every A/B in the tree times through these, so the protocol is one place |
| `race_scope.h` | **the race scope**: the conditions every measurement runs under — the machine-wide measurement lock, the pin to a P-core, the hyperthread-sibling guard (TPAUSE / MWAITX), the priority, and their restore. `vfft_create` enters it at its first clock read (this header redefines `vfft_now_ns` to touch it) and leaves it when it returns; the public `vfft_measure_*` calls (`vfft.h`, bodies in `core/vfft_measure.h`) put the same scope around a caller's own timing. Included by `vfft.c` only, before every header that reads the clock |
| `cpu_topology.h` | which logical CPU is which: physical cores, hyperthread siblings, P-cores and E-cores, read from the OS once (`vfft_topology`, `vfft_topo_sibling`, `vfft_topo_pcore_cpu`) |
| `sibling_guard.h` | **the hyperthread-sibling guards**: one waiting thread per logical CPU (TPAUSE / MWAITX), shared by the race scope (the racing core's sibling; every pool core's sibling once the scope uses the pool) and the pool (each used core's sibling while that core's worker is awake); none inside a virtual machine. Also the set the process may run on (`_vfs_allowed`) and the number of cores in it (`_vfs_cores`, which `vfft_info` reports). Included by `threads.h` |
| `cpu_cache.h` | the P-core's L1d and L2, the L3 and the SMT width, read once at plan time **on a P-core** (the read moves the calling thread there and back); measured by default, `-DVFFT_L1D_DISCOVER=0` pins the old constants |
| `cpu_identity.h` | **the CPU identity** (`host= l1d= l2= l3= pcores= ecores=`; the build's instruction set is on every row, `isa=`, since wisdom2 v1.4): the stamp of a wisdom folder, and what selects this CPU's folder under the store's root (`common/wisdom/wisdom2_folders.h`) |

---

## `env.h` — runtime environment + search knobs

Two parts: PART 1 sets up the CPU/runtime for fast, low-variance FFT; PART 2 holds the
env-overridable knobs the exhaustive/joint search reads.

### PART 1 — CPU / runtime

**Denormal handling (FTZ/DAZ) — `vfft_env_init()`.** Sets two MXCSR bits: **FTZ**
(*flush-to-zero*, bit 15 / `0x8000` — denormal *results* become zero) and **DAZ**
(*denormals-are-zero*, bit 6 / `0x0040` — denormal *inputs* treated as zero). **Why it
matters:** denormal arithmetic traps into microcode and runs **50–100× slower** on x86, and
FFTs generate denormals readily — near-zero inputs, twiddle-product underflow, inverse-scale
rounding. Both flags are safe (denormals sit below any real signal's noise floor; MKL/IPP/HPC
libraries enable them). **MXCSR is per-thread**, so `vfft_env_init()` must be called from
*every* thread that does FFT work (it returns the old MXCSR; `vfft_env_restore` puts it
back). Call it once at program start on the main thread, and inside each worker.

**Aligned + huge-page allocation.**
- `vfft_aligned_alloc` / `vfft_aligned_free` (`zalloc.h`) — THE allocator: 64-byte aligned
  (`VFFT_ALIGNMENT`), one cache line, the SIMD load/store requirement; size rounded up to a
  multiple of 64. `_aligned_malloc`/`_aligned_free` (Windows) / `aligned_alloc`/`free` (POSIX).
- `vfft_alloc_huge` / `vfft_free_huge` (`hugepage.h`) — **2 MB pages** for the big `re[]`/`im[]`
  data planes (at and above `VFFT_HUGEPAGE_THRESHOLD = 64 KB`). **Why:** strided FFT access
  blows the DTLB with 4 KB pages — VTune measured **23% DTLB-Store overhead** at N=1000 K=256;
  2 MB pages cut the page count 512× and largely erase it. Windows: `VirtualAlloc` +
  `MEM_LARGE_PAGES` (needs the *"Lock pages in memory"* privilege), else ordinary pages. Linux:
  `mmap` + `MAP_HUGETLB` (needs `nr_hugepages > 0`), else `mmap` + `madvise(MADV_HUGEPAGE)` (THP).
  The backing depends only on the size, so `vfft_free_huge(p, bytes)` never guesses (the old
  `stride_free_huge` told huge from heap by 2 MB alignment, which an ordinary `mmap` does not
  guarantee). **Not wired in yet**: no allocation uses it; which buffers should is a measured
  decision. `split/real/rfft.h` has its own opt-in Windows large-page path (`VFFT_RFFT_HUGE`).

**Version / ISA / CPU query.** `VFFT_ISA_NAME` resolves to `avx512`/`avx2`/`scalar` from
compile macros (per-binary ISA, no runtime fat-dispatch). `vfft_set_verbose` +
`vfft_print_info` dump version, ISA, the **CPU brand string** (`__cpuidex` on Windows,
`/proc/cpuinfo` on Linux), and whether FTZ+DAZ are actually live — a one-call sanity check.

**CPU affinity / core pinning.** `vfft_pin_thread(core)` / `vfft_unpin_thread` /
`vfft_num_cores`. **Why:** unpinned threads migrate (L1/L2 invalidation, cross-CCX on
Zen, P↔E-core bounce on Intel hybrid, NUMA hops) — the single biggest source of run-to-run
variance on hybrid CPUs. For benchmarking, **pin to a P-core**. The thread pool pins its own
threads and leaves one core to its caller (see `threads.h` below).

### PART 2 — exhaustive / joint search knobs (env-overridable)

The thoroughness dials the exhaustive/joint planners read. Every one is `#ifndef`-guarded
*and* env-overridable, so tuning needs no recompile:

| knob | default | env var | meaning |
|------|:-------:|---------|---------|
| `EXH_MAX_DEPTH_POW2` | 5 | `VFFT_PROTO_EXH_MAX_DEPTH` | max stages for pow2 N (pow2 optima are shallow) |
| `EXH_MAX_DEPTH_NONPOW2` | 9 | `VFFT_PROTO_EXH_MAX_DEPTH` | max stages for non-pow2 (needs deeper plans) |
| `EXH_PRUNE_FACTOR` | 2.0 | `VFFT_PROTO_EXH_PRUNE` | skip a factorization's variant cartesian if its default bench > F× the running best (1e9 = disable) |
| `WISDOM_OVERWRITE` | 0 | `VFFT_PROTO_WISDOM_OVERWRITE` | 0 = fill-missing-only (safe incremental); 1 = re-calibrate + overwrite |

Accessors `vfft_proto_env_{max_depth,prune_factor,wisdom_overwrite}` read the default unless
the env var overrides; `max_depth` also clamps to a `hard_cap` (pass `STRIDE_MAX_STAGES`).

> **⚠ Validation scope — the defaults were tuned on N=1024 K=4 (pow2) ONLY** (2026-06-14,
> i9-14900KF). The absolutely-exhaustive run there (262,428 candidates: all 35 decompositions
> × all orderings × all variants, **no pruning**) showed latency is **monotonic in
> stage-count** (2-stage `64×16` = 3.2 µs optimal; 10-stage = 13.6 µs, 4.2×), and that
> `depth-5 + 2× prune` reach the **identical winner** at 32× fewer candidates / 56× faster.
> That is a **1024 result**, not validated elsewhere — larger pow2 may want 4–5 stages
> (depth-5 could clip), and the 2× prune may be too aggressive for many-small-prime
> non-pow2. Re-run the env-gated sweep (`VFFT_PROTO_EXH_MAX_DEPTH=16 VFFT_PROTO_EXH_PRUNE=1e9`)
> before trusting these for a new size class. (A third cap, `VFFT_PROTO_DP_MAX_PERMS=720`,
> lives in `planning/dp_planner.h` and can clip orderings for non-pow2 — also 1024-only.)

---

## `threads.h` — the from-scratch thread pool

**Built from scratch on raw OS primitives — Win32 `CreateThread`/`SetThreadAffinityMask` and
POSIX `pthreads`. No OpenMP, no TBB, no external dependency, no wrapper.** This is deliberate,
not a shortcut: the FFT MT pattern is **K-split** (each worker takes a contiguous slice of the
K batch, runs the full N-point FFT on it, stages independent across K — *no inter-thread sync
inside a transform*), dispatched **thousands of times per second**. A general framework's
~5 µs dispatch latency would dominate; this pool gets it to ~10 ns.

**Design:**
- **Persistent, pinned workers.** `thread_pool_ensure(n)` keeps `n−1` workers alive (the
  caller is thread 0). Each thread has a place, a logical CPU that the process may use: first
  one CPU of every physical core, then the other CPUs of those cores. The first place is the
  caller's: the CPU that the calling thread is pinned to, or else the first one of the list.
  The first hand-out of an execute pins the caller there, and the end of the execute puts its
  affinity back.
- **Spin-based dispatch, not sleep.** Workers spin on a `volatile done` flag with `_mm_pause`
  / `__builtin_ia32_pause`. Posting work = setting `func/arg` then clearing `done` (the wake
  signal); waiting = spinning on `done`. **~10 ns wake latency vs ~5 µs for OS events.**
  Idle workers burn a core — acceptable because dispatch frequency is high and the pool is
  torn down (`thread_pool_resize(1)`) when not in use. *(The file's top comment mentions
  "sleep on OS primitives" — aspirational; the implementation spins.)*
- **Thread 0 = caller, zero dispatch overhead.** The caller runs its own `1/T` slice inline,
  only the other `T−1` go through the pool.
- **Sense-reversing spin barrier** (`_stride_barrier_*`) for the group-parallel executor path:
  an atomic counter (`InterlockedIncrement` / `__sync_add_and_fetch`), last arrival flips the
  sense bit. **~100 ns vs ~1 µs for `pthread_barrier`.**

> **A calling thread that pins itself must do so before the first threaded plan.** The places
> are read once, when the pool first starts. A thread that pins itself later, to the CPU of a
> worker, takes turns with that worker, and every hand-out waits for both.

---

## The hyperthread-sibling guards: measure them on every platform they run on

> **⚠ Warning.** A sibling guard is a thread that holds the hyperthread sibling of a core the library
> times or runs on, waiting in `TPAUSE` (Intel) or `MWAITX` (AMD), so that no other thread shares that
> core (`sibling_guard.h`). The race scope holds the racing thread's core's sibling, and the siblings of
> every core the pool uses once the scope uses the pool; the pool holds each used core's sibling while
> that core's worker is awake. The design and its measurements:
> [`docs/design/pool_sibling_guard.md`](../../../../docs/design/pool_sibling_guard.md). Where they stand:
>
> | Platform | Guards | Measured |
> |---|---|---|
> | Windows on a real machine (i9-14900KF) | on | yes: every threaded plane faster, never slow |
> | Linux on a real machine | **on** | **no** |
> | AMD (`MWAITX`) | **on** | **no** |
> | Any virtual machine (WSL2, cloud guests) | **off** | yes: in WSL2 the guards made the pool up to 2x slower |
>
> Before relying on the guards on bare-metal Linux or on AMD, measure them there the way the design
> document's section 2 does: fresh processes, the plan's pool with and without the guards, the machine as it
> is and under a background load. A measurement scope with the guard turned off
> (`vfft_measure_configure`, `VFFT_MEASURE_GUARD_OFF`) times the pool without them. If they do not help
> on a platform, turn them off there.

---

## `strided_codelets.h` — 2D Design-C row-FFT codelets

The ABI-typed registry struct (`strided_codelets_t`) that the **auto-emitted**
`strided_registry_{isa}.h` populates (the OCaml pipeline emits it from coverage; this header
just declares the slot type). **One uniform 6-arg in-place ABI** —
`fn(rio_re, rio_im, tw_re, tw_im, row_stride, me)` — **no scratch buffer**: Design C does
matrix → register-transpose → butterfly DAG → inverse-transpose → matrix **all in registers**
(doc 56). **Single-stage `n1` only by design** (it's excluded from the auto-blocking recipe
and the AVX2 regalloc/pinning gate — both exclusions are load-bearing). Radix-indexed, two
directions (`n1_fwd`/`n1_bwd`); the radix set differs per ISA (avx2 `{4,8,12,16,20,32,64}`,
avx512 `{8,16,32,64}` — the avx2 16-register file spills past R=256, so coverage gates it and
the registry just mirrors NULL for ungenerated radices). Consumed by the 2D row-FFT path
(`transforms/fft2d/`).

---

## Gotchas

- **`vfft_env_init()` is per-thread** (MXCSR is thread-local) — call it in every worker, not
  just main, or that worker eats the denormal penalty.
- **Pin the calling thread before the first threaded plan**, or not at all (see above).
- **Huge pages need a privilege/sysctl** ("Lock pages in memory" / `nr_hugepages`); the alloc
  silently falls back to standard pages if unavailable, so a missing setup costs perf, not
  correctness.
- **Search knobs are 1024-tuned** — re-validate before trusting on a new size class.

See also: `core/engine/README.md` (the executor the pool parallelizes), `core/planning/README.md`
(what reads the PART-2 search knobs), `core/transforms/fft2d/` (the strided-codelet consumer).
