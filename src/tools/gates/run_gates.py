#!/usr/bin/env python3
"""run_gates.py - build and run every gate, and record PASS/FAIL with no timings.

WHY A RUNNER AND NOT A SHELL LOOP
---------------------------------
Three things about this gate suite defeat a naive loop, and each one has already
produced a wrong answer at least once:

1. THE PREBUILT .exe FILES ARE STALE. Measured at the baseline: zr2c_fd_gate.exe
   dated 2026-08-23 against a vfft.c dated 2026-08-28. Running them tests old code
   and reports green. Gates are ALWAYS rebuilt here.

2. THE BUILD MODE CANNOT BE GUESSED. Grepping for vfft.h / vfft_create
   misclassifies gates that reach the library only through a module header -
   wisdom2_2d_gate calls vfft_wisdom2_2d_gate_run and matches neither pattern, so a
   grep-based classifier reported two false build failures. The mode is DISCOVERED:
   try standalone, fall back to --vfft. form_slot_gate is the one hard
   exception - it #includes vfft.c textually, so compiling vfft.c beside it is a
   duplicate-symbol error.

3. THE WISDOM-DIR CONVENTION VARIES, AND GETTING IT WRONG INVERTS THE RESULT.
   Three spellings are in use: `--wisdir <dir>`, a BARE positional dir, and no
   argument. Passing `--wisdir` to a bare-positional gate makes the flag string
   itself become the wisdom directory and every save fails.

   Worse, the dir CONTENT matters. wisdom2_real_gate is ALL PASS against a scratch
   dir and fails 7 against the populated store - not a defect, a fixture collision:
   it stages an eng=route cell at (t=r2c, n=4096, q=1, ord=nat, place=oop) where the
   real store already holds an eng=zr2c cell, so the engine-ownership guard
   correctly declines. The gate fails BECAUSE the feature works.

   And vfft_natural_front_gate needs a COLD dir: seed it and every measure cell
   reports NO RACE, because it correctly replays instead of racing.

THE SCRATCH-WISDIR LAW
----------------------
No gate is ever pointed at src/dag-fft-compiler/generator/generated/. Every gate
gets a FRESH scratch directory. The few that need real data to do their job get a
scratch COPY of the store. A gate must never be able to write the shipped tree.

USAGE
  python src/tools/gates/run_gates.py [--out FILE] [--only SUBSTR] [--keep]
Exit 0 when every gate passes.
"""
import glob
import os
import shutil
import subprocess
import sys
import tempfile


def _kill_children_when_i_die():
    """Put this process in a Windows Job Object that kills its children on close.

    WHY: the per-gate timeout below lives in the PARENT. If the parent is killed
    - an outer timeout, a Ctrl-C, the harness reaping it - the child gate is
    ORPHANED and then has no timeout at all. That is not hypothetical: a single
    orphaned mt_c2c_gate ran unsupervised for 1,674 seconds of CPU, and killing
    it by name only started the next one, because the parent was still alive
    spawning them.

    A Job Object with KILL_ON_JOB_CLOSE is the actual guarantee: the handle dies
    with the process by any means, including SIGKILL, and every child in the job
    dies with it. atexit and signal handlers do NOT cover the killed case.
    """
    if os.name != "nt":
        return
    try:
        import ctypes
        from ctypes import wintypes

        class _LIMIT(ctypes.Structure):
            _fields_ = [("PerProcessUserTimeLimit", ctypes.c_int64),
                        ("PerJobUserTimeLimit", ctypes.c_int64),
                        ("LimitFlags", wintypes.DWORD),
                        ("MinimumWorkingSetSize", ctypes.c_size_t),
                        ("MaximumWorkingSetSize", ctypes.c_size_t),
                        ("ActiveProcessLimit", wintypes.DWORD),
                        ("Affinity", ctypes.POINTER(ctypes.c_ulong)),
                        ("PriorityClass", wintypes.DWORD),
                        ("SchedulingClass", wintypes.DWORD)]

        class _IO(ctypes.Structure):
            _fields_ = [("ReadOperationCount", ctypes.c_uint64),
                        ("WriteOperationCount", ctypes.c_uint64),
                        ("OtherOperationCount", ctypes.c_uint64),
                        ("ReadTransferCount", ctypes.c_uint64),
                        ("WriteTransferCount", ctypes.c_uint64),
                        ("OtherTransferCount", ctypes.c_uint64)]

        class _EXT(ctypes.Structure):
            _fields_ = [("BasicLimitInformation", _LIMIT),
                        ("IoInfo", _IO),
                        ("ProcessMemoryLimit", ctypes.c_size_t),
                        ("JobMemoryLimit", ctypes.c_size_t),
                        ("PeakProcessMemoryUsed", ctypes.c_size_t),
                        ("PeakJobMemoryUsed", ctypes.c_size_t)]

        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        job = k32.CreateJobObjectW(None, None)
        if not job:
            return
        info = _EXT()
        info.BasicLimitInformation.LimitFlags = 0x2000  # KILL_ON_JOB_CLOSE
        if not k32.SetInformationJobObject(job, 9, ctypes.byref(info),
                                           ctypes.sizeof(info)):
            return
        k32.AssignProcessToJobObject(job, k32.GetCurrentProcess())
        # keep the handle alive for the life of the process, deliberately leaked
        globals()["_VFFT_JOB"] = job
    except Exception:
        pass                      # best effort; the per-gate timeout still applies

HERE = os.path.dirname(os.path.abspath(__file__))
BENCH = HERE   # src/tools/gates: the gates' sources and their exes (moved from build_tuned/benches 2026-10-07)
# Gates run from the REPO ROOT, not from here. fftw_bind_gate writes its
# wisdom to the repo-root-relative path "src/tools/gates/_fftw_bind_gate.wis";
# from src/tools/gates/ that resolves to src/tools/gates/src/tools/gates/... which does not
# exist, so export and import both return 0 and the gate reports a FALSE RED
# (verified: VERDICT FAIL from the gate folder, VERDICT PASS from the root). A harness
# that manufactures reds is worse than none - it teaches you to ignore it.
ROOT = os.path.normpath(os.path.join(HERE, "..", "..", ".."))
# The SEEDED gates copy THIS CPU's folder of the shipped store (src/wisdom/<CPU folder>, the one
# gauntlet/wisdom_folder.py names: recal_1d_probe --where). Since the per-CPU folders (2026-10-05)
# the src/wisdom root holds only README.md, and copying the root seeded every gate with nothing.
# Resolved once, on the first seeded gate; a probe that cannot answer stops the run loudly.
_STORE = None
def store():
    global _STORE
    if _STORE is None:
        sys.path.insert(0, os.path.join(ROOT, "gauntlet"))
        from wisdom_folder import shipped_folder
        _STORE = shipped_folder()[0]
    return _STORE

# How each gate wants its wisdom directory.
#   "none"        - takes no argument
#   "flag"        - --wisdir <dir>
#   "bare"        - <dir> as a positional
# and whether that dir must be SEEDED with a copy of the store.
#   seeded=False  - a cold, empty scratch dir (the default, and the safe one)
#   seeded=True   - a scratch COPY of the store, for gates that decode real wisdom
ARGSTYLE = {
    # COLD: a 2D IL cell with ONE legal column chain must RACE (one arm) and bank,
    # never fall to a derived chain (the greedy builder was deleted 2026-09-17)
    "il2d_onechain_gate":      ("flag", False),
    "il2d_colpool_gate":       ("flag", False),   # the column pool reaches the 2026-09-21 radices (2026-09-22): cold races, naive-DFT check
    # COLD: the 3D IL tier had no gate until 2026-09-17 (gate_harness_debt.md 5)
    "ilnd_gate":               ("flag", False),
    # COLD: the prime cell races its OWN inner (2026-09-18) and banks in= on its row
    "ilprime_inner_gate":      ("flag", False),
    # COLD: the 2D column Bluestein's inner chain banks on the CELL's row,
    # never on the (M, N2) row a user cell owns (survey D, 2026-09-18)
    "il2d_blu_row_gate":       ("flag", False),
    "ztt_odd_gate":            ("flag", True),   # the 2^a*odd staged class (2026-09-15): its front-door pass decodes and banks on a store copy
    # COLD on purpose, same class as vfft_natural_front_gate: it asserts a RACE
    # OCCURRED. Seeded, it correctly replays the banked verdict and reports
    # "NO RACE" with accuracy fine (7.8e-16) - a green engine, a red gate.
    # These two are the whole class: grep "NO RACE" over src/tools/gates/*gate*.c.
    "vfft_ilp_front_gate":     ("flag", False),
    "vfft_k1scr_gate":         ("flag", True),
    # COLD: the MONO tier (solo kernels) races once per cell and must land route=mono
    "il_solo_gate":            ("flag", False),
    # COLD: the FLAT DIT (odd N) races once per cell, banks, replays bit-identically; route=flat above 27^3
    "flatdit_gate":            ("flag", False),
    "k1_pow2_gate":            ("flag", False),   # the K=1 IL tier at pow2 N through the front door (sub-2048 campaign)
    # COLD: ZTURN-T (route 9) — every registry cell on the engine, then the front door races the
    # tier and any cell banked as ztt must replay bitwise the direct engine (2026-09-09)
    "ztt_gate":                ("flag", False),
    # COLD on purpose: seeding makes every measure cell report NO RACE, because it
    # correctly replays the banked verdict instead of racing.
    "vfft_natural_front_gate": ("flag", False),
    "nat_bankloss_gate": ("flag", False),      # cold: the banked-loss law races on pass 1 by design
    "vfft_tcbatch_gate":       ("flag", True),
    # SEEDED: its creates replay and bank on a scratch copy; with no dir they banked into the
    # library's own store (5 shipped rows rewritten, 2026-10-14 and 2026-10-15)
    "api_matrix_gate":         ("flag", True),
    # wants a dir containing oop_wisdom.txt -> needs real data, but a COPY

    # the four-step (2026-09-15): a bare scratch dir, SEEDED so the upper-band
    # cells replay their banked verdicts instead of racing 2^19..2^21 cold
    "k1_fourstep_gate":        ("bare", True),
    # THE RADER REGRESSION (owner 2026-10-14): every chain pinned (the tool door by its radices, the
    # front door by VFFT_IL2D_CHAIN), a COLD scratch dir, ~1-2 min; run after every Rader change
    # instead of the old gates
    "rader_gate":              ("flag", False),
    "lmbatch_gate":            ("flag", False),   # the lane-major 1D batch's own regression (2026-10-14): cold, --wisdir
    "dfti_shim_gate":          ("flag", False),   # the DFTI interface (src/shims/dfti, 2026-10-16): cold, --wisdir (it points VFFT_WISDOM_DIR there)
    "patient_gate":            ("flag", False),   # every create plans PATIENT (include/vfft.h's flags, 2026-10-17): cold, --wisdir: a refused create must leave the dir as it was
    "estimate_gate":           ("flag", False),   # VFFT_FLAG_ESTIMATE (include/vfft.h): c2c planned by formulas at rank 1, 2 and 3, contiguous and lane-major batches, and one R2C or C2R transform at rank 1, 2 and 3, on 1 and 8 threads, correct against a long-double DFT, nothing measured, its refusals and the environment guard named; cold, --wisdir: the dir and the library's own store get no file
    "caller_pin_gate":         ("flag", False),   # a threaded execute pins its caller to the pool's reserved core and puts the mask back (vfft_execute.h, 2026-10-19): cold, --wisdir; Windows
    "il2d_real_gate":          ("bare", True),
    "il2d_real_ip_gate":       ("bare", False),   # COLD: the in-place 2D r2c cells race their own pl=ip rows, vs FFTW in place (2026-10-08)
    "il3d_real_ip_gate":       ("bare", False),   # COLD: the in-place 3D r2c/c2r cells, vs FFTW in place / N x (2026-10-08)
    "il3d_real_batch_gate":    ("flag", False),   # COLD: the contiguous batches through the plane and volume queues (3D real r2c/c2r, the 2D real in place, the 3D c2c), vs K runs of the K=1 plan and the naive DFT (2026-10-18)
    "odd_partner_cells_gate":  ("bare", True),
    # decode real wisdom -> seeded copy
    "zr2c_fd_gate":            ("bare", True),
    "pool_preserve_gate":      ("bare", True),   # SEEDED: the OOP natural race replays banked K=1 cells
    # the five checks that lived in gauntlet/ until 2026-10-19 (the real engines' own gates)
    "rn1_gate":                ("none", False),  # the real mono kernels against a naive real DFT (no store: the kernels linked directly)
    "r1c_gate":                ("none", False),  # the real flat leaf kernels against a naive digit transform (no store)
    "zttr_mt_gate":            ("bare", False),  # COLD: ZTT-r's threaded arms bitwise against its serial run through the door, T=8
    "zrf_mt_gate":             ("bare", False),  # COLD: the real flat DIT's threaded arms bitwise against its serial run, T=8
    "real_door_gate":          ("bare", False),  # COLD: the real door's pick (raced, replayed) against the pinned incumbent at every real cell
    "dst_gate":                ("flag", False),  # COLD: DST-II and DST-III (il/real/dst.h, 2026-11-14) against their definitions summed directly: every N to 300 and lengths to 2^20, both plan kinds, both placements, 1 and 8 threads, estimate and measured plans
    "wisdom2_selftest_gate":   ("flag", False),  # COLD: the wisdom store's own self-test (common/wisdom/wisdom2_selftest.h): the grammar, the merge law, the save's merge and lock, the stamp, and isa= on every row (v1.4)
    "dct1_dst1_gate":          ("flag", False),  # COLD: DCT-I and DST-I (il/real/dct1_dst1.h, 2026-11-14) against their definitions summed directly: every N to 300 and lengths to 2^20 + 1, both placements, 1 and 8 threads, estimate and measured plans
    "dct_gate":                ("flag", False),  # COLD: DCT-II, DCT-III, DCT-IV and DST-IV (il/real/dct.h, dct4_dst4.h, 2026-11-23) against their definitions summed directly: every N to 300 and lengths to 2^20, both placements, 1 and 8 threads, estimate and measured plans
    "zts_gate":                ("none", False),  # zturn-ts, the split library's engine (split/rank1/zts.h, 2026-11-23): every fused driver of the registry and the staged chains against the definition, at the build's ISA (no store)
    "split_door_gate":         ("flag", False),  # COLD: the SPLIT layout through the public door (2026-11-23): rank 1, 2 and 3, one transform, contiguous and lane-major batches, both placements, 1 and 4 threads, every threaded form forced; the same cases at every ISA
    # every zil kernel and ZTURN-T fused driver both ISAs list, avx512 against avx2 (twin_gate.c): no store
    "twin_gate":               ("none", False),
    # COLD: the FP32 library (include/vfftf.h, 2026-11-10): powers of two to 2^20, other lengths with small and
    # large prime factors, and shapes of rank 2 to 7 race and bank into the scratch dir; built with VFFT_HAS_FLOAT
    # only (VFFT_FLOAT=1 in this script's environment reaches build.py), else it prints SKIP and passes
    "vfftf_gate":              ("flag", False),
    # FCP, the FP32 engine of those lengths' chains, without the planner: every kernel, both directions, every
    # form of a plan, 1 to 6 threads; built like vfftf_gate, no store
    "flatcp_gate":             ("none", False),
}

TEXTUAL = {"form_slot_gate"}            # #includes vfft.c; must NOT add --vfft

# Gates with their own build script beside them: twin_gate links BOTH ISAs' codelet
# libraries, which no single gauntlet/build.py run does (it builds one VFFT_ISA).
OWN_BUILD = {"twin_gate": "twin_gate_build.py"}

# Gates that execute AVX-512 code. On a host without AVX-512 they run under Intel SDE
# (exact AVX-512 semantics, 10-100x slower: correctness only, never a timing); with
# neither, the gate FAILs, saying so. find_sde() says where SDE is looked for.
NEEDS_AVX512 = {"twin_gate"}


def host_avx512():
    """avx512f on this CPU (twin_gate itself checks avx512dq and avx512vl too)."""
    if os.name == "nt":
        try:
            import ctypes
            return bool(ctypes.WinDLL("kernel32").IsProcessorFeaturePresent(41))   # PF_AVX512F_INSTRUCTIONS_AVAILABLE
        except Exception:
            return False
    try:
        with open("/proc/cpuinfo") as f:
            return "avx512f" in f.read()
    except OSError:
        return False


def find_sde():
    """Intel SDE's launcher: VFFT_SDE when it is set (that file, or none);
    else sde64 or sde on PATH; else, on Windows, a kit unpacked under C:\\sde
    by the name Intel's archive carries (sde-external-<version>-win, the
    folder once or nested in itself), the highest-named first. No path of
    one machine is written here."""
    named = os.environ.get("VFFT_SDE")
    if named:
        return named if os.path.isfile(named) else None
    cands = [shutil.which("sde64"), shutil.which("sde")]
    if os.name == "nt":
        cands += sorted(glob.glob(r"C:\sde\sde-external-*\sde.exe")
                        + glob.glob(r"C:\sde\sde-external-*\sde-external-*\sde.exe"), reverse=True)
    for cand in cands:
        if cand and os.path.isfile(cand):
            return cand
    return None

# Wall-clock budget overrides, seconds (see run()). Only gates whose honest
# runtime does not fit the flat seeded/cold split belong here.
BUDGET_OVERRIDE = {
    "k1_fourstep_gate":        900,    # 3 upper-band cells x 2 classes x 2 placements, T=8, even replayed
    "k1_pow2_gate":            900,    # cold races at 6 pow2 cells x 2 order classes x (T=1 + T=8)
    "vfft_natural_front_gate": 1800,   # cold races at 5 N x 4 passes + reload: 12-18 min on the i9
    "odd_partner_cells_gate":  900,    # 20 cells x (correctness + A/B build pair) and wisdom_write=0: it cannot seed itself, so it recalibrates every run (464 s measured uncapped, 2026-09-02)
    "flatdit_gate":            1800,   # cold flat-chain races at 8 odd N x 2 classes x 2 placements + T=8: 636-1000 s measured 2026-09-23; 900 killed it mid-cell
    "rader_gate":              1800,   # cold: the column cells under the pin (every create races the engine), the planner's picks, and section M's six cold T=8 creates at 2^17..2^18 points; 900 killed it in section M (2026-10-14)
    "twin_gate":               1800,   # under SDE on the i9: the whole gate (720 kernels, 618 drivers to N = 262144, the finite-fill second runs) 382 s with its build (2026-10-21)
    "vfftf_gate":              5400,   # cold: 1,064 creates, rank 1 to 2^20 and rank 2 to 7, about 770 of them races, and 300 creates from stored rows. To 4,096 points it takes 17 min on the i9; the whole gate is not timed yet
}


def build(src, name):
    """Discover the build mode. -> mode string, or None if unbuildable."""
    if name in OWN_BUILD:
        r = subprocess.run([sys.executable, os.path.join(HERE, OWN_BUILD[name])],
                           cwd=ROOT, capture_output=True, text=True)
        if r.returncode != 0:
            # the build script's own last words (a compile error, twin_gate.c's check of its
            # kernel table against the registry) ahead of the BUILD_FAIL line
            tail = ((r.stdout or "") + (r.stderr or "")).strip().splitlines()[-30:]
            print("\n".join("  | " + l for l in tail), flush=True)
            return None
        return "own"
    modes = [("textual", ["--compile"])] if name in TEXTUAL else [
        ("standalone", ["--compile"]), ("vfft", ["--vfft", "--compile"])]
    for label, flags in modes:
        r = subprocess.run([sys.executable, os.path.join(ROOT, "gauntlet", "build.py"), "--src", src] + flags,
                           cwd=ROOT, capture_output=True, text=True)   # the one build script (gauntlet/build.py retired 2026-10-07)
        if r.returncode == 0:
            return label
    return None


def run(name, workdir):
    """Run one gate in its own scratch dir. -> (ok, tail_of_output)."""
    style, seeded = ARGSTYLE.get(name, ("none", False))
    scratch = os.path.join(workdir, name)
    os.makedirs(scratch, exist_ok=True)
    if seeded:
        for f in os.listdir(store()):
            if f.endswith(".txt"):
                shutil.copy2(os.path.join(store(), f), scratch)

    exe = os.path.join(BENCH, name + ".exe")
    argv = [exe]
    if style == "flag":
        argv += ["--wisdir", scratch]
    elif style == "bare":
        argv += [scratch]
    if name in NEEDS_AVX512 and not host_avx512():
        sde = find_sde()
        if not sde:
            return False, "no AVX-512 on this host and no Intel SDE (set VFFT_SDE to its launcher, or put sde on PATH)"
        argv = [sde, "-spr", "--"] + argv

    # 300s, not 900: with a SEEDED dir a gate replays banked wisdom and finishes
    # in seconds. A gate that needs minutes is recalibrating, which means either
    # its dir is wrong or it genuinely races - either way, worth failing loudly
    # rather than burning half an hour.
    # A SEEDED gate replays and finishes in seconds; 300s means something is
    # wrong. A COLD gate races by design - that is its whole purpose - so it is
    # allowed to take real time. Budget by which one it is, not one flat number.
    budget = 300 if seeded else 900
    # per-gate override: a COLD gate whose honest runtime straddles the flat
    # budget on this host (vfft_natural_front: 12-18 min of cold races). The
    # organic replacement (progress watchdog / host-scaled cap) is deferred
    # to the next version; until then the constant is per gate, not global.
    budget = BUDGET_OVERRIDE.get(name, budget)
    try:
        # VFFT_VERBOSE: the library prints each refusal (vfft_error()) as it did before API v2,
        # so a gate's output carries the reasons
        r = subprocess.run(argv, cwd=ROOT, capture_output=True, text=True,
                           timeout=budget, env=dict(os.environ, VFFT_VERBOSE="1"))
    except subprocess.TimeoutExpired:
        # subprocess.run kills only the direct child; a gate that spawned its own
        # children would leave them behind. Kill the whole tree.
        if os.name == "nt":
            subprocess.run(["taskkill", "/F", "/T", "/IM", name + ".exe"],
                           capture_output=True)
        return False, "TIMEOUT after %ds (tree killed)" % budget
    out = (r.stdout or "") + (r.stderr or "")
    if "--keep" in sys.argv:
        # the gate's whole output beside its kept scratch dir: a FAIL line names the check,
        # the verdict line below does not (2026-10-14)
        with open(scratch + ".out", "w", encoding="utf-8", errors="replace") as f:
            f.write(out)
    lines = [l.strip() for l in out.splitlines() if l.strip()]
    # prefer the gate's own verdict line over whatever happened to print last
    # (the wisdom store banner is written to stderr AFTER the verdict)
    verdict = [l for l in lines
               if any(k in l for k in ("ALL PASS", "ALL CORRECT", "FAIL",
                                       "PASS", "CORRECT", "fail"))]
    tail = verdict[-1] if verdict else (lines[-1] if lines else "<no output>")
    return r.returncode == 0, tail[:110]


def main():
    out_path = None
    only = None
    keep = "--keep" in sys.argv
    if "--out" in sys.argv:
        out_path = sys.argv[sys.argv.index("--out") + 1]
    if "--only" in sys.argv:
        only = sys.argv[sys.argv.index("--only") + 1]

    gates = sorted(f[:-2] for f in os.listdir(BENCH)
                   if f.endswith(".c") and "gate" in f)
    if only:
        gates = [g for g in gates if only in g]

    _kill_children_when_i_die()
    workdir = tempfile.mkdtemp(prefix="vfft_gates_")
    lines, npass, nfail, nbuild = [], 0, 0, 0

    # Emit each result AS IT COMPLETES, flushed. A run over 32 gates takes ~20
    # minutes; buffering it all to the end makes a long run indistinguishable
    # from a hung one, and leaves nothing at all behind if the run is killed -
    # which is exactly how the first attempt at this baseline was lost.
    def emit(line):
        lines.append(line)
        print(line, flush=True)

    for g in gates:
        src = os.path.join(BENCH, g + ".c")
        mode = build(src, g)
        if mode is None:
            emit("BUILD_FAIL %-28s" % g)
            nbuild += 1
            continue
        ok, tail = run(g, workdir)
        style = ARGSTYLE.get(g, ("none", False))
        emit("%-4s %-10s %-6s %-28s %s"
             % ("PASS" if ok else "FAIL", mode,
                style[0] + ("+seed" if style[1] else ""), g, tail))
        npass += ok
        nfail += (not ok)

    hdr = ["# gate results - PASS/FAIL only, no timings, every gate REBUILT first.",
           "# Every gate runs in its OWN scratch dir; the shipped wisdom store is",
           "# never passed to a gate and never written. See run_gates.py header.",
           "#"]
    body = hdr + lines + ["#",
                          "# pass=%d fail=%d unbuildable=%d total=%d"
                          % (npass, nfail, nbuild, len(gates))]
    text = "\n".join(body) + "\n"
    if out_path:
        open(out_path, "w", encoding="utf-8", newline="\n").write(text)
    # The per-gate lines were already printed live by emit(); re-printing the
    # whole body here would double every row on stdout. Only the summary.
    print("\n".join(body[-2:]))

    if not keep:
        shutil.rmtree(workdir, ignore_errors=True)
    else:
        print("# scratch kept at %s" % workdir)
    return 1 if (nfail or nbuild) else 0


if __name__ == "__main__":
    sys.exit(main())
