#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""gauntlet.py -- the VectorFFT gauntlet driver (2026-09-22).

    python gauntlet/gauntlet.py run       --group pow2 [--max 8388608] [--threads T] [--inplace] [--name X] [--calibrate] [--merge]
    python gauntlet/gauntlet.py run       --cells 4096 | 2..4096 | 1000,1024,4096 | @file
    python gauntlet/gauntlet.py run       --group primes --max 16384
    python gauntlet/gauntlet.py run       --group mixed --max 4000000 --primes 2,3,5
    python gauntlet/gauntlet.py cells     --group mixed --max 4000000          (list + duration estimate, nothing runs)
    python gauntlet/gauntlet.py run       --group 2d-small [--max 64]           (2D: every shape N1xN2 up to 64 per axis)
    python gauntlet/gauntlet.py run       --group 2d-odd | 2d-pow2 | 2d-mixed  (2D: odd/prime columns, the pow2 grid, smooth planes)
    python gauntlet/gauntlet.py run       --group 2d-composites | 2d-odds | 2d-primes | 2d-smooth-primes   (2D: the pow2 grid's octaves, one class on both axes)
    python gauntlet/gauntlet.py run       --group 3d-pow2                      (3D: the pow2 grid, every 2^a x 2^b x 2^c up to 2^22 points)
    python gauntlet/gauntlet.py run       --cells 47x64,23x256 | @shapes.txt    (2D shapes; never mixed with 1D lengths)
    python gauntlet/gauntlet.py run       --group pow2 --est                   (the estimate's plans: no calibrate, every cell benched, files _est)
    python gauntlet/gauntlet.py run       --cells 4096,64x64 --est --batch contiguous | lane-major --k 16   (a c2c batch of K transforms; files _k16 / _k16_lm)
    python gauntlet/gauntlet.py calibrate / bench / report / merge / verify / gflops ... (the run's stages, one at a time)

The 2D contract (2026-09-23): 2D c2c, interleaved, natural order, out of place,
K=1, one thread, against MKL DFTI 2D out of place; its files carry `_2d`
(gauntlet_2d.csv, report_2d.md, calibrate_2d.log, verify_2d.csv); the control
cell is 64x64; GFLOPS = 5 N1 N2 log2(N1 N2).

A run = calibrate (one front-door create per cell on a scratch copy of the
shipped wisdom; a miss races and banks, --calibrate re-races every cell) ->
bench (one process per cell, both engine orders, a control cell every 100
cells) -> report (report.md). Contracts: the default is 1D c2c, K=1, natural
order, out of place, one thread; --threads T and --inplace are the others,
each with its own csv/log/report suffix. A stopped run resumes on the same
--name. Windows: the machine is kept awake for the run's duration.
"""
import argparse, csv, ctypes, datetime, io, math, os, re, shutil, statistics, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from wisdom_folder import shipped_folder_isa   # this CPU's folder of src/wisdom/ and the tools' build, asked of the library (recal_1d_probe --where)
RESULTS = os.path.join(HERE, "results")
WISDOM_FILES = ("wisdom2_oop.txt", "wisdom2_prime.txt", "wisdom2_scr.txt", "wisdom2_2d.txt",
                "wisdom2_3d.txt", "wisdom2_real.txt")
EXE = ".exe" if os.name == "nt" else ""
CONTROL_N = 4096
CONTROL_3D = (64, 64, 64)   # the 3D contract's control cell (2026-09-24)
CONTROL_ND = {4: (16, 16, 16, 16), 5: (8, 8, 8, 8, 8), 6: (8, 8, 8, 8, 8, 8), 7: (4, 4, 4, 4, 4, 4, 4)}   # ranks 4 to 7 (2026-11-22)
CONTROL_2D = (64, 64)
R2R = ("dst2", "dst3", "dct1", "dst1", "dct2", "dct3", "dct4", "dst4")   # --real: the 1D real-to-real cells (2026-11-14; the last four 2026-11-23), reals in and out


def is2d(c):
    """a SHAPE: a 2D (N1, N2), a 3D (N1, N2, N3) or a rank-4 to 7 cell (the name predates the 3D contract of
    2026-09-24; ranks 4 to 7 since 2026-11-22)"""
    return isinstance(c, tuple)


def ndim(c):
    return len(c) if is2d(c) else 1


def ckey(c):
    """the cell's name everywhere it is written: N, N1xN2, N1xN2xN3, ... up to seven extents"""
    return "x".join(str(v) for v in c) if is2d(c) else str(c)


def cpts(c):
    if not is2d(c):
        return c
    t = 1
    for v in c:
        t *= v
    return t
CONTROL_EVERY = 100
PACE_MS = 300
BATCH_MAX_POINTS = 1 << 24   # --batch: a cell whose K transforms hold more points than this is not benched (2026-11-20)


def pin_cpu():
    """the logical CPU the bench pins its thread to: 2, the second P-core of a hyperthreaded part, when this
    process may run there; else the last CPU it may run on (a small virtual machine has no CPU 2)"""
    try:
        allowed = os.sched_getaffinity(0)
    except AttributeError:   # Windows: every CPU of the machine
        allowed = set(range(os.cpu_count() or 1))
    return "2" if 2 in allowed or not allowed else str(max(allowed))


# ── cells ──────────────────────────────────────────────────────────────────

def fac(n):
    f, d = [], 2
    while d * d <= n:
        while n % d == 0:
            f.append(d); n //= d
        d += 1
    if n > 1:
        f.append(n)
    return f


def isprime(n):
    return n > 1 and len(fac(n)) == 1


def smooth(limit, primes):
    out = {1}
    for p in primes:
        new = set()
        for x in out:
            y = x
            while y * p <= limit:
                y *= p; new.add(y)
        out |= new
    return sorted(x for x in out if x >= 2)


# ── the 2D class grids (2026-11-23): the pow2 grid's octaves with one class of side on both axes ──
GRID_CLASSES = ("2d-composites", "2d-odds", "2d-primes", "2d-smooth-primes")
CHAIN_MAX_PRIME = 47   # VFFT_POLICY_CHAIN_MAX_PRIME (policy_il.h): the largest prime a chain radix carries; "smooth" = no prime factor above it


def smooth_to(n, b):
    return all(p <= b for p in fac(n))


def odd_part(n):
    while n % 2 == 0:
        n //= 2
    return n


def in_class(cls, n):
    """the side classes of the 2D class grids"""
    if cls == "composites":       # even, not a power of two, smooth
        return n % 2 == 0 and n & (n - 1) != 0 and smooth_to(n, CHAIN_MAX_PRIME)
    if cls == "odds":             # odd, composite, smooth
        return n % 2 == 1 and n > 1 and not isprime(n) and smooth_to(n, CHAIN_MAX_PRIME)
    if cls == "primes":           # an odd prime p whose p - 1 has a prime factor above 47
        return n > 2 and isprime(n) and not smooth_to(n - 1, CHAIN_MAX_PRIME)
    if cls == "smooth-primes":    # an odd prime p whose p - 1 is smooth
        return n > 2 and isprime(n) and smooth_to(n - 1, CHAIN_MAX_PRIME)
    raise ValueError(cls)


def class_sides(cls, maxn=None):
    """{k: side}: one side of the class in each octave [2^k, 2^(k+1)), k = 1..13 (no member: no side). A composite
    or odd side is the first member at or above 2^k whose prime factors are at most 7 and whose odd part no lower
    octave took (doubling a side never repeats it), else the first member whose odd part is new; a prime side is
    the first member at or above 2^k. --max: no side above it."""
    out, used = {}, set()
    for k in range(1, 14):
        lo, hi = 1 << k, (1 << (k + 1)) - 1
        if maxn:
            hi = min(hi, maxn)
        tests = ([lambda n: smooth_to(n, 7) and odd_part(n) not in used, lambda n: odd_part(n) not in used]
                 if cls in ("composites", "odds") else [lambda n: True])
        for test in tests:
            n = next((n for n in range(lo, hi + 1) if in_class(cls, n) and test(n)), None)
            if n:
                out[k] = n
                used.add(odd_part(n))
                break
    return out


def parse_cells(spec):
    cells = set()

    def add(tok):
        tok = tok.strip()
        if not tok:
            return
        if "x" in tok:                      # a shape: N1xN2, N1xN2xN3, ... up to seven extents
            cells.add(tuple(int(v) for v in tok.split("x")))
        elif ".." in tok:
            a, b = tok.split("..")
            cells.update(range(int(a), int(b) + 1))
        else:
            cells.add(int(tok))

    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if part.startswith("@"):
            for line in io.open(part[1:], encoding="utf-8"):
                line = line.split("#")[0].strip()
                if line:
                    add(line.split()[0])
        else:
            add(part)
    if len(set(ndim(c) for c in cells)) > 1:
        raise SystemExit("a run is one contract: 1D lengths and shapes of different ranks cannot mix")
    return sorted(cells)


def group_cells(group, maxn, primes):
    if group == "pow2":
        maxn = maxn or 1 << 23
        return [1 << e for e in range(1, 24) if (1 << e) <= maxn]
    if group == "primes":
        maxn = maxn or 16384
        sieve = bytearray([1]) * (maxn + 1); sieve[0] = sieve[1] = 0
        for i in range(2, int(maxn ** 0.5) + 1):
            if sieve[i]:
                sieve[i * i::i] = bytearray(len(sieve[i * i::i]))
        return [i for i in range(2, maxn + 1) if sieve[i]]
    if group == "mixed":
        maxn = maxn or 4_000_000
        return smooth(maxn, primes or (2, 3, 5))
    if group == "all":
        maxn = maxn or 4096
        return list(range(2, maxn + 1))
    # ── 2D groups (2026-09-23): shapes (N1, N2), N1 = the column length ──
    if group == "2d-small":                 # every shape up to --max per axis (default 64)
        m = maxn or 64
        return [(a, b) for a in range(2, m + 1) for b in range(2, m + 1)]
    if group == "2d-odd":                   # the odd / prime column pool and its closers over pow2 rows
        n1s = list(range(3, 48, 2)) + [2, 6, 10, 12, 14, 22, 26, 44, 46, 58, 62, 94]
        return sorted((a, b) for a in n1s for b in (64, 128, 256, 512))
    if group == "2d-pow2":                  # the pow2 GRID: every 2^a x 2^b, 2..--max per axis (default 8192), planes up to 2^22 points
        m = maxn or 8192
        return [(1 << a, 1 << b) for a in range(1, 14) for b in range(1, 14)
                if (1 << a) <= m and (1 << b) <= m and a + b <= 22]
    if group == "2d-mixed":                 # 2^a 3^b 5^c lengths that are not powers of two, as squares and against 64
        m = maxn or 512
        sm = [n for n in smooth(m, primes or (2, 3, 5)) if n >= 4 and n & (n - 1)]
        return sorted(set([(a, a) for a in sm] + [(a, 64) for a in sm] + [(64, a) for a in sm]))
    if group in GRID_CLASSES:               # the class grids (2026-11-23): one side of the class per octave on both axes, the
        sides = class_sides(group[3:], maxn)  # octaves a + b <= 22 as the pow2 grid (planes to about 4M points)
        return sorted((sides[a], sides[b]) for a in sides for b in sides if a + b <= 22)
    # ── 3D groups (2026-09-24): shapes (N1, N2, N3), N1 = the first axis (the 2D column pass over N2*N3 lanes) ──
    if group == "3d-pow2":                  # the pow2 GRID in three dims: every 2^a x 2^b x 2^c, 2..--max per axis (default 8192), volumes up to 2^22 points
        m = maxn or 8192
        return [(1 << a, 1 << b, 1 << c) for a in range(1, 14) for b in range(1, 14) for c in range(1, 14)
                if (1 << a) <= m and (1 << b) <= m and (1 << c) <= m and a + b + c <= 22]
    if group == "3d-real":                  # the REAL cube grid (2026-10-07): every 2^a x 2^b x 2^c, 4..--max per axis (default 256), up to 2^20 points, plus odd-N3 cubes
        m = maxn or 256
        cells = [(1 << a, 1 << b, 1 << c) for a in range(2, 14) for b in range(2, 14) for c in range(2, 14)
                 if (1 << a) <= m and (1 << b) <= m and (1 << c) <= m and a + b + c <= 20]
        return cells + [(27, 9, 15), (36, 20, 28), (32, 32, 27), (64, 64, 15), (16, 64, 63)]
    raise SystemExit("unknown group %r (pow2 | primes | mixed | all | 2d-small | 2d-odd | 2d-pow2 | 2d-mixed | %s | 3d-pow2 | 3d-real)" % (group, " | ".join(GRID_CLASSES)))


def estimate_seconds(cells, threads, calibrate):
    """a rough pace model from the runs of 2026-09-20..22 on the i9-14900KF"""
    if cells and is2d(cells[0]):
        cal = sum(2.0 + cpts(c) / 50000.0 for c in cells)      # a 2D race: chains x forms x widths
        bench = sum(1.5 + cpts(c) / 300000.0 for c in cells)
        if not calibrate:
            cal *= 0.15
        return cal, bench
    cal = 0.0
    for n in cells:
        if n & (n - 1) == 0:
            cal += 3 if n <= 2048 else 20 if n <= 262144 else 60
        elif isprime(n):
            cal += 1 if n <= 2048 else 2 + n / 40000.0
        else:
            cal += 4 if n <= 2048 else 8 if n <= 4096 else 20 if n <= 65536 else 60
    bench = sum(1.5 if n <= 4096 else 5 if n <= 262144 else 30 for n in cells)
    if not calibrate:
        cal *= 0.15   # replay: the create still runs, without the race
    return cal, bench


# ── the run directory and its store ────────────────────────────────────────

class Run:
    def __init__(self, args, dims=1):
        self.args = args
        self.dims = dims                      # 1, or 2 for the 2D contract (shapes)
        self.threads = int(args.threads)
        self.ip = 2 if getattr(args, "owned", False) else (1 if args.inplace else 0)   # 2 = door 2 (2026-10-08): the plan's own plane at its pitch
        self.cmp = getattr(args, "cmp", "mkl") or "mkl"   # the comparator: mkl (the default), kfr (2026-09-25) or fftw (2026-09-29), each its own csv
        self.real = getattr(args, "real", None)           # the real contract (2026-09-29): "r2c" / "c2r", else the c2c cell;
                                                          # "dst2" / "dst3" / "dct1" / "dst1" (2026-11-14), "dct2" / "dct3" / "dct4" / "dst4"
                                                          # (2026-11-23): the 1D real-to-real cell, reals in and out
        self.dst = self.real in R2R
        self.k = int(getattr(args, "k", 1) or 1)          # the 1D real cell's batch count (transform-contiguous rows)
        self.est = bool(getattr(args, "est", False))      # --est (2026-11-20): the estimate's plans (VFFT_FLAG_ESTIMATE), not the planner's
        self.batch = getattr(args, "batch", None)         # --batch (2026-11-20): "contiguous" / "lane-major", a c2c batch of K transforms
        self.sfx = ("_%dd" % dims if dims >= 2 else "") + ("_" + self.real if self.real else "") + ("_k%d" % self.k if self.k > 1 else "") + ("_lm" if self.batch == "lane-major" else "") + ("_ipo" if self.ip == 2 else "_ip" if self.ip else "") + ("_mt%d" % self.threads if self.threads > 1 else "") + ("_" + self.cmp if self.cmp != "mkl" else "") + ("_est" if self.est else "")
        name = args.name or self.default_name()
        self.dir = os.path.join(RESULTS, name)
        self.store = args.store or os.path.join(self.dir, "store")
        self.cells_file = os.path.join(self.dir, "cells.txt")
        self.cal_log = os.path.join(self.dir, "calibrate%s.log" % self.sfx)
        self.csv = os.path.join(self.dir, "gauntlet%s.csv" % self.sfx)
        self.ctl = os.path.join(self.dir, "control%s.csv" % self.sfx)
        self.log = os.path.join(self.dir, "run.log")
        self.bin = args.bin_dir or self.find_bin_dir()

    def default_name(self):
        return Run.name_of(self.args)

    @staticmethod
    def name_of(a):
        base = a.group or ("cells_" + re.sub(r"[^0-9a-zA-Z]+", "_", a.cells or "x").strip("_"))
        return "%s_%s" % (base, datetime.date.today().strftime("%Y-%m-%d"))

    @staticmethod
    def find_bin_dir():
        cands = [HERE] + sorted(os.path.join(ROOT, d, "gauntlet") for d in os.listdir(ROOT) if d.startswith("build") and os.path.isdir(os.path.join(ROOT, d, "gauntlet")))
        for c in cands:
            if os.path.isfile(os.path.join(c, "bench_1d_vs_mkl" + EXE)):
                return c
        return HERE

    def exe(self, name):
        p = os.path.join(self.bin, name + EXE)
        if not os.path.isfile(p):
            raise SystemExit("missing %s -- build the gauntlet first (see gauntlet/README.md), or pass --bin-dir" % p)
        return p

    def prepare(self, cells):
        os.makedirs(self.dir, exist_ok=True)
        if not os.path.isdir(self.store) or not os.listdir(self.store):
            os.makedirs(self.store, exist_ok=True)
            shipped = self.shipped()
            for f in WISDOM_FILES:
                src = os.path.join(shipped, f)
                if os.path.isfile(src):
                    shutil.copyfile(src, os.path.join(self.store, f))
            self.note("store: fresh copy of this CPU's shipped wisdom (%s)" % shipped)
        if cells:
            io.open(self.cells_file, "w", encoding="utf-8", newline="\n").write("\n".join(ckey(c) for c in cells) + "\n")

    def shipped(self):
        """this CPU's folder of the shipped store (src/wisdom/<folder>): the one the
        library itself serves from, so a run is seeded from and merged into the rows
        this machine raced, never another CPU's"""
        if not getattr(self, "_shipped", None):
            self._shipped, self._identity, self._isa = shipped_folder_isa(self.bin)
        return self._shipped

    def isa(self):
        """the instruction set of the tools' build: the isa= of the rows this run reads and banks (a folder
        holds the rows of both builds of its machine since v1.4)"""
        self.shipped()
        return self._isa

    def note(self, msg):
        line = "%s %s" % (datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"), msg)
        print(line, flush=True)
        with io.open(self.log, "a", encoding="utf-8") as f:
            f.write(line + "\n")

    def env(self):
        e = os.environ.copy()
        e["VFFT_WISDOM_DIR"] = self.store
        if self.cmp == "fftw":
            # the comparator's twin of the store: FFTW's wisdom for this run,
            # measured once per problem and replayed by every later cell
            e["VFFT_FFTW_WIS"] = os.path.join(self.dir, "fftw.wis")
        if self.threads > 1:
            e["VFFT_MT"] = str(self.threads)
        if os.name == "nt":
            # the comparator's runtime and the toolchain's runtime, when present.
            # 🔴 THE TOOLCHAIN HALF WAS MISSING until 2026-10-02 (the comment
            # promised it, the list held only MKL). A MinGW-built bench needs
            # libgcc_s_seh-1.dll / libwinpthread-1.dll at LOAD time and Windows
            # resolves them through PATH, so launched from a shell without the
            # toolchain's bin on PATH EVERY bench process dies 0xC0000139
            # (STATUS_ENTRYPOINT_NOT_FOUND) before main() with NO output -- and
            # the driver cheerfully reports "benched N cells" having written not
            # one csv row. Measured on the Zen 4 host: 500 cells "benched", empty
            # csv, 0-byte stderr. Same failure class, and the same fix, as
            # build.py's build_env(): the harness must be self-sufficient
            # regardless of the caller's PATH.
            extra = [os.path.join(os.environ.get("MKLROOT", ""), "bin"),
                     r"C:\Program Files (x86)\Intel\oneAPI\mkl\latest\bin",
                     r"C:\Program Files\Intel\oneAPI\mkl\latest\bin",
                     r"C:\mingw152\mingw64\bin",                        # the original dev toolchain
                     r"C:\msys64\ucrt64\bin",                           # MSYS2 UCRT64, system install
                     os.path.expanduser(r"~\msys64\ucrt64\bin"),        # MSYS2 UCRT64, per-user
                     r"C:\msys64\mingw64\bin"]
            e["PATH"] = os.pathsep.join([d for d in extra if d and os.path.isdir(d)] + [e.get("PATH", "")])
        return e


# ── keep the machine awake (Windows) ───────────────────────────────────────

def keep_awake(on):
    if os.name != "nt":
        return
    ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001
    try:
        ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED if on else ES_CONTINUOUS)
    except Exception:
        pass


# ── the store's rows for one cell (raced / replayed / refused) ─────────────

def cell_rows(store, n, ip, threads=1, real=None, k=1, isa=""):
    """the wisdom rows that decide this cell: the K=1 rows at its placement (both
    order classes) and the prime row; for a 2D shape the wisdom2_2d rows at its
    placement; at threads > 1 the rows keyed nthreads=T (a threaded plan's row is
    its own), at one thread the rows without the token. A REAL cell (real =
    "r2c" / "c2r"): its own row in wisdom2_real.txt (the zr2c route or the
    odd-N bridge verdict) and the zr2c child's c2c(N/2) row; a 2D real shape
    the direction-shared t=r2c row in wisdom2_2d.txt. A 1D real batch (k > 1)
    adds the batch's own threading verdict, eng=tcb tcmt= on its q=K row, keyed
    by the thread count like the others (2026-11-01). Returns key -> payload."""
    out = {}
    pl = "ip" if ip else "oop"
    want_t = int(threads) if int(threads) > 1 else 0

    def other_build(key):   # a row of another build (isa=, v1.4); a row without the field is from before it
        ma = re.search(r" isa=(\w+)", key)
        return bool(isa and ma and ma.group(1) != isa)
    if real and not is2d(n) and int(k) > 1:
        p = os.path.join(store, "wisdom2_real.txt")
        if os.path.isfile(p):
            t = io.open(p, encoding="utf-8", errors="ignore").read()
            for m in re.finditer(r"@cell t=%s n=%d q=%d [^|\n]*place=%s[^|\n]*\| (eng=tcb[^\n]*)" % (real, n, int(k), pl), t):
                key = m.group(0).split(" | ")[0]
                mt = re.search(r" nthreads=(\d+)", key)
                if (int(mt.group(1)) if mt else 0) == want_t and not other_build(key):
                    out[key] = re.sub(r" date=\S+", "", m.group(1))
    if real and is2d(n):
        # the direction-shared t=r2c row: wisdom2_2d.txt for a plane, wisdom2_3d.txt for a cube (the rank-3 real tier, 2026-10-07)
        pats = (("wisdom2_%dd.txt" % len(n), r"@cell t=r2c n=%s q=1 ord=\w+ place=%s [^|\n]*\| ([^\n]*)" % (ckey(n), pl)),)
    elif real in R2R:
        # the real-to-real cell (2026-11-14): its own row in the real shard, the real FFT inside under dst_
        # (dct_ on a cosine transform's row); one row, stamped place=oop, serves both placements
        pats = (("wisdom2_real.txt", r"@cell t=%s n=%d q=1 [^|\n]*place=oop[^|\n]*\| ([^\n]*)" % (real, n)),)
    elif real:
        pats = (("wisdom2_real.txt", r"@cell t=%s n=%d q=1 [^|\n]*place=%s[^|\n]*\| ([^\n]*)" % (real, n, pl)),
                ("wisdom2_oop.txt", r"@cell t=c2c n=%d q=1 ord=\w+ place=%s [^|\n]*\| ([^\n]*)" % (n // 2, pl)),
                ("wisdom2_oop.txt", r"@cell t=c2c n=%d q=1 ord=\w+ place=%s [^|\n]*\| ([^\n]*)" % (n, pl)))
    elif is2d(n):
        pats = (("wisdom2_%dd.txt" % len(n), r"@cell t=c2c n=%s q=1 ord=\w+ place=%s [^|\n]*\| ([^\n]*)" % (ckey(n), pl)),)
    else:
        pats = (("wisdom2_oop.txt", r"@cell t=c2c n=%d q=1 ord=\w+ place=%s [^|\n]*\| ([^\n]*)" % (n, pl)),
                ("wisdom2_prime.txt", r"@cell t=c2c n=%d q=1 [^|\n]*\| ([^\n]*)" % n))
    for f, pat in pats:
        p = os.path.join(store, f)
        if not os.path.isfile(p):
            continue
        t = io.open(p, encoding="utf-8", errors="ignore").read()
        for m in re.finditer(pat, t):
            key = m.group(0).split(" | ")[0]
            mt = re.search(r" nthreads=(\d+)", key)
            if (int(mt.group(1)) if mt else 0) != want_t or other_build(key):
                continue
            out[key] = re.sub(r" date=\S+", "", m.group(1))
    return out


def route_of(rows):
    for k, v in rows.items():                 # the real-to-real cells: the engine of the real FFT inside (its row under dst_ / dct_)
        if any("t=" + r in k for r in R2R):
            pre = "dct" if "t=dct" in k else "dst"
            m = re.search(pre + r"_1_eng=(\w+)", v)
            return pre + ":" + (m.group(1) if m else "?")
    for k, v in rows.items():                 # the real cells: the engine (zrp pair / zr2c route) or the odd-N bridge verdict
        if ("t=r2c" in k or "t=c2r" in k) and "eng=zrp" in v:
            m = re.search(r"pair=([\d.]+)", v)
            lf = re.search(r"leaf=(\w+)", v)
            return "zrp:" + (m.group(1) if m else "?") + ":" + (lf.group(1) if lf else "n1t")
        if ("t=r2c" in k or "t=c2r" in k) and "route=" in v:
            r = re.search(r"route=(\w+)", v).group(1)
            return ("zr2c:" + r) if "eng=zr2c" in v else r
    for k, v in rows.items():
        if "ord=nat" in k and "il_route=" in v:
            return re.search(r"il_route=(\w+)", v).group(1)
    for k, v in rows.items():                 # a lane-major batch on ZCP: its row may keep the chain of the column pass beside it
        if "ord=nat" in k and re.search(r"(^| )zcp=", v):
            return "zcp"
    for k, v in rows.items():                 # the 2D tier's rows: the column engine
        if "ord=nat" in k and "chain=" in v:
            if re.search(r"\bblu=[1-9]", v):
                return "tpc" if re.search(r"\btpc=1\b", v) else "blu"   # tpc = the turned prime column pass (2026-09-24)
            return "chain"
    for k, v in rows.items():
        if "eng=rader" in v or "eng=bluestein" in v:
            return "prime"
    return "-"


# ── the stages ─────────────────────────────────────────────────────────────

def stage_calibrate(run, cells, recal):
    done = set()
    if os.path.isfile(run.cal_log):
        for line in io.open(run.cal_log, encoding="utf-8", errors="ignore"):
            f = line.split()
            if len(f) >= 2 and re.match(r"^\d+(x\d+){0,2}$", f[0]) and f[1] in ("banked", "REFUSED") and not recal:
                done.add(f[0])
    todo = [n for n in cells if ckey(n) not in done]
    run.note("calibrate: %d cells (%d already done)%s" % (len(todo), len(done), ", RECALIBRATE (every cell re-raced)" if recal else ""))
    probe = run.exe("recal_1d_probe")
    # the log lines live in memory for the whole stage: re-reading the file per cell lost 331 lines
    # of a 2047-cell run on one transient read miss (2026-09-30), and those cells were never benched
    lines = list(io.open(run.cal_log, encoding="utf-8", errors="ignore")) if os.path.isfile(run.cal_log) else []
    t0 = time.time()
    for i, n in enumerate(todo, 1):
        before = cell_rows(run.store, n, run.ip, run.threads, run.real, run.k, run.isa())
        s0 = time.time()
        shape = (["--%dd" % len(n)] + [str(v) for v in n]) if is2d(n) else [str(n)]
        # a 1D real batch (--k K > 1): the probe creates the bench's batch, so the batch's own
        # verdicts (its inner's row, its threading verdict tcmt=) bank in the run's store too
        kk = [str(run.k)] if (run.real and not is2d(n) and run.k > 1) else []
        r = subprocess.run([probe, run.store] + (["--" + run.real] if run.real else []) + shape + ["0", str(run.ip), str(run.threads), "1" if recal else "0"] + kk,
                           capture_output=True, text=True, errors="replace", env=run.env())
        ms = int((time.time() - s0) * 1000)
        text = r.stdout + r.stderr
        status = "REFUSED" if "REFUSED" in text else ("banked" if "banked" in text else "ERROR")
        after = cell_rows(run.store, n, run.ip, run.threads, run.real, run.k, run.isa())
        if status != "banked":
            served = "refused"
        elif after != before:
            served = "raced"
        else:
            served = "replayed"
        route = route_of(after)
        # replace an older line for this cell (rerun) so the log has one line per cell
        lines = [l for l in lines if not (l.split() and l.split()[0] == ckey(n))]
        lines.append("%-10s %-8s %7dms %-9s %s\n" % (ckey(n), status, ms, served, route))
        io.open(run.cal_log, "w", encoding="utf-8", newline="\n").write("".join(lines))
        if i % 25 == 0 or i == len(todo):
            run.note("  calibrated %d/%d (%s), %.0f s elapsed" % (i, len(todo), ckey(n), time.time() - t0))
    return todo


def csv_cell_rows(path):
    """the rows a contract csv holds, by cell name (ckey); a lane-major batch cell's row is read through
    gauntlet_report.bench_row (the shape in N)"""
    from gauntlet_report import bench_row
    have = {}
    if os.path.isfile(path):
        with open(path, encoding="utf-8", errors="ignore") as f:
            for r in csv.DictReader(f):
                try:
                    r = bench_row(r)
                    k = "x".join(str(int(r[c])) for c in ("N1", "N2", "N3", "N4", "N5", "N6", "N7") if c in r) if "N1" in r else str(int(r["N"]))
                    have[k] = have.get(k, 0) + 1
                except (KeyError, ValueError):
                    pass
    return have


def bench_cell(run, n, csv_path):
    bench = run.exe("bench_1d_vs_mkl")
    if run.batch and run.real:
        # the REAL batch of rank 4 to 7 (2026-11-22). Contiguous: the bench's --tcndr2c / --tcndc2r, every shape, the
        # contiguous c2c batch cell's columns. Lane-major: --lmndr2c / --lmndc2r, every last extent of at least 2, four
        # arms on the same data: ours
        # lane-major and MKL on that layout (vfft_ns, mkl_mirror_ns, ratio_mirror: the run's verdict), ours contiguous
        # and MKL contiguous (contig_ns, mkl_home_ns, ratio_contig)
        flag = [("--lmnd" if run.batch == "lane-major" else "--tcnd") + run.real] + (["--mt"] if run.threads > 1 else [])
        nstr, kstr = ckey(n), str(run.k)
    elif run.batch:
        # the c2c batch (2026-11-20): K transforms, the length or the shape in the N slot, K in the K slot; the
        # bench's contiguous cell (--tcc2c / --tc2d / --tc3d) or its lane-major cell (--lmc2c / --lm2d / --lm3d)
        lm, nd = run.batch == "lane-major", ndim(n)
        flag = [("--lmc2c" if lm else "--tcc2c") if nd == 1 else ("--lmnd" if lm else "--tcnd") if nd >= 4 else
                ("--lm%dd" if lm else "--tc%dd") % nd] + (["--mt"] if run.threads > 1 else [])   # rank 4 to 7: --tcnd / --lmnd (2026-11-22)
        nstr, kstr = ckey(n), str(run.k)
    elif is2d(n) and len(n) >= 4 and run.real:
        # the rank-4 to 7 REAL cell (2026-11-22): the shape in the N slot (bench --ndreal), out of place, the 3D real cell's protocol
        flag = ["--ndreal", "--realfwd" if run.real == "r2c" else "--realbwd"] + (["--mt"] if run.threads > 1 else [])
        nstr, kstr = ckey(n), "1"
    elif is2d(n) and len(n) >= 4:
        # the rank-4 to 7 c2c cell (2026-11-22): the shape N1x...xNr in the N slot (bench --ndnat), the 3D cell's protocol
        flag = ["--ndnat"] + (["--mt"] if run.threads > 1 else []) + (["--ilip"] if run.ip else [])
        nstr, kstr = ckey(n), "1"
    elif is2d(n) and len(n) == 3 and run.real:
        # the 3D REAL cell (2026-10-07): the shape N1xN2xN3 in the N slot (bench --3dreal; the rank-3 real tier, one thread)
        flag = ["--3dreal", "--realfwd" if run.real == "r2c" else "--realbwd"] + (["--mt"] if run.threads > 1 else []) + (["--realown"] if run.ip == 2 else ["--realip"] if run.ip else [])   # --mt: the threaded cell at $VFFT_MT, MKL at the same T; --realip / --realown: in place, door 1 / door 2 (2026-10-08)
        nstr, kstr = ckey(n), "1"
    elif is2d(n) and len(n) == 3:
        # the 3D interleaved cell: the shape N1xN2xN3 in the N slot (bench --3dilnat, 2026-09-24)
        flag = ["--3dilnat"] + (["--mt"] if run.threads > 1 else []) + (["--ilip"] if run.ip else [])   # --mt: the threaded cell at $VFFT_MT (2026-09-24); --ilip: in place (2026-11-12)
        nstr, kstr = ckey(n), "1"
    elif is2d(n) and run.real:
        # the 2D REAL cell (2026-09-29): N1 in the N slot, N2 in the K slot (bench --2drealnat)
        flag = ["--2drealnat", "--realfwd" if run.real == "r2c" else "--realbwd"] + (["--mt"] if run.threads > 1 else []) + (["--realown"] if run.ip == 2 else ["--realip"] if run.ip else [])   # --mt: the threaded cell at $VFFT_MT (2026-10-08); --realip: in place; --realown: door 2
        nstr, kstr = str(n[0]), str(n[1])
    elif is2d(n):
        # the 2D interleaved cell: N1 in the N slot, N2 in the K slot (bench --2dilnat)
        flag = ["--2dilnat"] + (["--mt"] if run.threads > 1 else []) + (["--ilip"] if run.ip else [])   # --ilip: in place (2026-11-12)
        nstr, kstr = str(n[0]), str(n[1])
    elif run.dst:
        # the 1D real-to-real cell (2026-11-14): bench --dst2 / --dst3 / --dct1 / --dst1 / --dct2 / --dct3 / --dct4 / --dst4; --realip in place; --mt the threaded cell at $VFFT_MT
        flag = ["--" + run.real] + (["--mt"] if run.threads > 1 else []) + (["--realip"] if run.ip else [])
        nstr, kstr = str(n), "1"
    elif run.real:
        # the 1D REAL cell (2026-09-29): K transform-contiguous rows in the K slot
        flag = ["--realfwd" if run.real == "r2c" else "--realbwd"] + (["--mt"] if run.threads > 1 else [])   # --mt: the threaded real cell at $VFFT_MT (2026-09-30)
        nstr, kstr = str(n), str(run.k)
    else:
        flag = ["--k1nat" if run.ip else "--k1noop"] + (["--mt"] if run.threads > 1 else [])
        nstr, kstr = str(n), "1"
    if run.cmp != "mkl":
        flag = ["--cmp", run.cmp] + flag   # the comparator arm (a --kfr build of the bench)
    if run.est:
        flag = ["--est"] + flag   # every create of the cell by the estimate: formulas, nothing measured, no wisdom read or saved
    ok = True
    last = []
    for flip in ("0", "1"):
        # the bench's wisdom slot: a file inside the store (the bench opens it and serves
        # the front door from its directory; spike_wisdom.txt went with the stride engine)
        r = subprocess.run([bench] + flag + [os.path.join(run.store, "wisdom2_oop.txt"), csv_path,
                           str(PACE_MS), nstr, kstr, str(PACE_MS), flip, pin_cpu()],
                           capture_output=True, text=True, errors="replace", env=run.env())
        if r.returncode != 0:
            ok = False
            run.note("  bench %s flip %s: exit %d: %s" % (ckey(n), flip, r.returncode, (r.stderr or r.stdout).strip().splitlines()[-1:] ))
        last.append("flip %s: %s" % (flip, ([l.strip() for l in (r.stdout + r.stderr).splitlines() if l.strip()] or ["no output"])[-1]))
    # a bench that exits 0 can still time nothing (2026-11-30: --k1nat --mt benched 0 cells for every cell of the
    # 1D in-place threaded runs, exit 0); a benched cell is its two rows, one a flip (re-runs replace them)
    got = csv_cell_rows(csv_path).get(ckey(n), 0)
    if got < 2:
        ok = False
        run.note("  bench %s%s: %d of 2 rows written (%s)" % ("" if csv_path == run.csv else "control ", ckey(n), got, "; ".join(last)))
    return ok


def control_cell(run):
    tmp = os.path.join(run.dir, ".ctl.tmp.csv")
    if os.path.isfile(tmp):
        os.remove(tmp)
    bench_cell(run, CONTROL_ND[run.dims] if run.dims >= 4 else CONTROL_3D if run.dims == 3 else CONTROL_2D if run.dims == 2 else CONTROL_N, tmp)
    if os.path.isfile(tmp):
        lines = io.open(tmp, encoding="utf-8", errors="ignore").read().splitlines(True)
        if lines:
            if not os.path.isfile(run.ctl):
                io.open(run.ctl, "w", encoding="utf-8", newline="").write(lines[0])
            io.open(run.ctl, "a", encoding="utf-8", newline="").write("".join(lines[1:]))
        os.remove(tmp)


def stage_bench(run, cells):
    banked = set()
    if os.path.isfile(run.cal_log):
        for line in io.open(run.cal_log, encoding="utf-8", errors="ignore"):
            f = line.split()
            if len(f) >= 2 and re.match(r"^\d+(x\d+){0,6}$", f[0]) and f[1] == "banked":
                banked.add(f[0])
    have = csv_cell_rows(run.csv)
    # --batch: a cell whose K transforms hold more than BATCH_MAX_POINTS points is not benched
    over = set(ckey(n) for n in cells if run.batch and cpts(n) * run.k > BATCH_MAX_POINTS)
    # --est: the estimate plans every cell from formulas, so no cell waits on a banked verdict
    todo = [n for n in cells if ckey(n) not in over and (run.est or ckey(n) in banked) and have.get(ckey(n), 0) < 2]
    skipped = [] if run.est else [n for n in cells if ckey(n) not in banked]
    run.note("bench: %d cells (%d already benched, %d not banked -> not benched%s)%s" % (
        len(todo), sum(1 for n in cells if have.get(ckey(n), 0) >= 2), len(skipped),
        ", %d over 2^%d points as a batch of %d -> not benched" % (len(over), BATCH_MAX_POINTS.bit_length() - 1, run.k) if over else "",
        ", the estimate's plans" if run.est else ""))
    if not todo:
        return
    control_cell(run)
    t0 = time.time()
    failed = []
    for i, n in enumerate(todo, 1):
        if not bench_cell(run, n, run.csv):
            failed.append(ckey(n))
        if i % CONTROL_EVERY == 0:
            control_cell(run)
        if i % 25 == 0 or i == len(todo):
            run.note("  benched %d/%d (%s), %.0f s elapsed" % (i, len(todo), ckey(n), time.time() - t0))
    control_cell(run)
    if failed:
        run.note("bench: %d of %d cells FAILED (a bench exit != 0, or fewer than its 2 rows written; each noted above): %s%s" % (
            len(failed), len(todo), " ".join(failed[:20]), " ..." if len(failed) > 20 else ""))


def stage_report(run):
    sys.path.insert(0, HERE)
    import gauntlet_report
    text = gauntlet_report.build(run.dir, run.sfx, run.isa())
    path = os.path.join(run.dir, "report%s.md" % run.sfx)
    io.open(path, "w", encoding="utf-8").write(text)
    print(text)
    run.note("report: %s" % path)


def stage_verify(run, cells):
    """the forward transform of every cell against a long-double reference, and
    the precision record verify<sfx>.csv in the run directory (library,N,
    l2_error,max_error,rt_error; MKL's rows too when the probe was built with
    it, FFTW's under --cmp fftw) -- the input of src/tools/plots/gen_precision.py.
    Rewritten each run."""
    probe = run.exe("k1_fwd_ref_probe")
    vcsv = os.path.join(run.dir, "verify%s.csv" % run.sfx)
    if os.path.isfile(vcsv):
        os.remove(vcsv)
    twod = ["--%dd" % len(cells[0])] if cells and is2d(cells[0]) else []
    fftw = ["--fftw"] if run.cmp == "fftw" else []   # FFTW's rows on the same input (2026-10-19)
    args = [probe] + (["--ip"] if run.ip else []) + fftw + ["--csv", vcsv] + twod + [run.store] + [ckey(n) for n in cells]
    r = subprocess.run(args, capture_output=True, text=True, errors="replace", env=run.env())
    out = [l for l in (r.stdout + r.stderr).splitlines() if not l.startswith("[")]
    print("\n".join(out[-min(len(out), len(cells) + 3):]))
    run.note("verify: %s -> %s" % (out[-1] if out else "no output", os.path.basename(vcsv)))


def stage_merge(run):
    """the run's store rows into the shipped wisdom: a row keyed the same REPLACES
    the shipped one, a new row is ADDED, shipped rows the run lacks are KEPT;
    backups beside the shipped files."""
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M")
    shipped = run.shipped()
    for f in WISDOM_FILES:
        src, dst = os.path.join(run.store, f), os.path.join(shipped, f)
        if not os.path.isfile(src) or not os.path.isfile(dst):
            continue
        def parse(p):
            # a row from before v1.4 names no build: it takes the isa= of its file's stamp (owner, 2026-11-14:
            # "add isa to those banked cells"), so it merges as the cell it is, not as a second copy of it
            head, rows, order = [], {}, []
            text = io.open(p, encoding="utf-8", errors="ignore").read()
            ms = re.search(r"^@meta [^\n]*\bisa=(\w+)", text, re.M)
            stamp_isa = ms.group(1) if ms else ""
            for line in text.split("\n"):
                if line.startswith("@cell ") and " | " in line:
                    key = line.split(" | ")[0]
                    if " isa=" not in key:
                        if not stamp_isa:
                            raise SystemExit("merge: %s holds a row without isa= and its stamp names no build: %s" % (p, key))
                        line = key + " isa=" + stamp_isa + line[len(key):]
                        key = key + " isa=" + stamp_isa
                    if key not in rows:
                        order.append(key)
                    rows[key] = line
                else:
                    head.append(line)
            return head, rows, order
        h_d, r_d, o_d = parse(dst)
        h_s, r_s, o_s = parse(src)
        replaced = sum(1 for k in o_s if k in r_d and r_d[k] != r_s[k])
        added = sum(1 for k in o_s if k not in r_d)
        if not replaced and not added:
            print("%-18s unchanged" % f)
            continue
        shutil.copyfile(dst, dst + ".bak_%s" % stamp)
        for k in o_s:
            if k not in r_d:
                o_d.append(k)
            r_d[k] = r_s[k]
        body = [l for l in h_d if l.strip()] + [r_d[k] for k in o_d]
        io.open(dst, "w", encoding="utf-8", newline="\n").write("\n".join(body) + "\n")
        print("%-18s %d replaced, %d added -> %s (backup .bak_%s)" % (f, replaced, added, dst, stamp))
    run.note("merged into %s" % shipped)


def stage_gflops(run):
    """the run as a GFLOPS list, ours vs the comparator, one line per cell: the
    bench's convention (5 N log2 N K per transform; the best of the two engine
    orders for each engine), written to gflops<sfx>.csv beside the run's csv."""
    if not os.path.isfile(run.csv):
        raise SystemExit("no %s yet -- bench first" % run.csv)
    from gauntlet_report import bench_row   # a lane-major batch cell's row in the gauntlet's columns
    rows = {}
    for r in csv.DictReader(open(run.csv, encoding="utf-8", errors="ignore")):
        try:
            r = bench_row(r)
            key = tuple(int(r[c]) for c in ("N1", "N2", "N3") if c in r) if "N1" in r else int(r["N"])
            rows.setdefault(key, []).append(r)
        except (KeyError, ValueError):
            pass
    out = os.path.join(run.dir, "gflops%s.csv" % run.sfx)
    has_cmp = any(float(r.get("mkl_ns", 0) or 0) > 0 for rs in rows.values() for r in rs)
    lines = ["N,K,route,vfft_ns,vfft_gflops,mkl_ns,mkl_gflops,mkl_over_vfft"]
    table = []
    for n in sorted(rows):
        rs = rows[n]
        k = int(rs[0].get("K", 1) or 1)
        pts = cpts(n)
        flops = 5.0 * pts * math.log2(pts) * k
        v_ns = min(int(r["vfft_ns"]) for r in rs)
        v_gf = flops / v_ns if v_ns > 0 else 0.0
        m_ns = min(int(r["mkl_ns"]) for r in rs) if has_cmp else 0
        m_gf = flops / m_ns if m_ns > 0 else 0.0
        lines.append("%s,%d,%s,%d,%.3f,%d,%.3f,%.3f" % (ckey(n), k, rs[0]["route"], v_ns, v_gf, m_ns, m_gf, (m_ns / v_ns) if (m_ns and v_ns) else 0.0))
        table.append((ckey(n), rs[0]["route"], v_gf, m_gf))
    io.open(out, "w", encoding="utf-8", newline="\n").write("\n".join(lines) + "\n")
    print("GFLOPS, %s (5 N log2 N per transform, best of the two engine orders)" % ("VectorFFT vs MKL" if has_cmp else "VectorFFT"))
    print(" %9s  %-7s %10s %10s %7s" % ("N", "route", "VectorFFT", "MKL" if has_cmp else "", "x" if has_cmp else ""))
    for n, rt, v, m in table:
        print(" %9s  %-7s %10.2f %10s %7s" % (n, rt, v, ("%.2f" % m) if has_cmp else "", ("%.2f" % (m and v / m)) if has_cmp and m else ""))
    if table:
        vs = [t[2] for t in table]
        print(" VectorFFT: median %.2f, peak %.2f GFLOPS at N=%s" % (statistics.median(vs), max(vs), max(table, key=lambda t: t[2])[0]))
        if has_cmp:
            ms = [t[3] for t in table]
            print(" MKL:       median %.2f, peak %.2f GFLOPS at N=%s" % (statistics.median(ms), max(ms), max(table, key=lambda t: t[3])[0]))
    run.note("gflops: %s" % out)


# ── main ───────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("verb", choices=["run", "calibrate", "bench", "report", "merge", "cells", "verify", "gflops"])
    ap.add_argument("--cells", help="4096 | 2..4096 | 1000,1024,4096 | @file")
    ap.add_argument("--group", choices=["pow2", "primes", "mixed", "all", "2d-small", "2d-odd", "2d-pow2", "2d-mixed"] + list(GRID_CLASSES) + ["3d-pow2", "3d-real"])
    ap.add_argument("--max", type=int, help="ceiling for a group (pow2 2^23, primes 16384, mixed 4000000, 2d-small 64 per axis, 2d-pow2 8192 per axis, 2d-mixed 512, the class grids 2d-composites .. 2d-smooth-primes: no side above it, default none)")
    ap.add_argument("--primes", help="the prime set of the mixed group, e.g. 2,3,5,7 (default 2,3,5)")
    ap.add_argument("--threads", default="1")
    ap.add_argument("--inplace", action="store_true")
    ap.add_argument("--owned", action="store_true", help="door 2 (2026-10-08): the plan's own plane at the pitch it chooses (owned_buffers = 1), in place; the 2D r2c contract; its own csv suffix _ipo")
    ap.add_argument("--cmp", choices=["mkl", "kfr", "fftw"], default="mkl", help="the comparator: mkl (default), kfr (a bench built with build.py --kfr; 1D, 2D and 3D c2c, and 1D r2c / c2r at an even N, one thread) or fftw (bound at runtime from $VFFT_FFTW_DLL, else the repository's gauntlet/fftw/libfftw3-3.dll on Windows -- FFTW 3.3.10 with AVX-512 and threads -- else vcpkg's fftw3.dll; FFTW_MEASURE, its wisdom in the run's fftw.wis; the 1D/2D/3D c2c cells out of place and the real cells, at one thread or --threads T with an FFTW built with its threads API: --enable-threads --with-combined-threads, CMake ENABLE_THREADS + WITH_COMBINED_THREADS; verify writes FFTW's rows too); its own csv suffix")
    ap.add_argument("--real", choices=["r2c", "c2r"] + list(R2R), help="the REAL contract (2026-09-29): r2c or c2r, interleaved CCE, natural, out of place, one thread; 1D cells, 2D shapes or 3D cubes (2026-10-07); its own csv suffix _r2c / _c2r. dst2 / dst3 (2026-11-14): the 1D DST-II / DST-III cell, N reals in and out, out of place or --inplace, one thread or --threads T, against MKL (its staggered sine transform, in place) or --cmp fftw (RODFT10 / RODFT01); suffix _dst2 / _dst3. dct1 / dst1 (2026-11-14): the 1D DCT-I / DST-I cell, the same contract, against MKL (its cosine / sine transform, in place) or --cmp fftw (REDFT00 / RODFT00); suffix _dct1 / _dst1")
    ap.add_argument("--k", type=int, default=1, help="the batch count: the 1D real cell's K transform-contiguous rows (real rows at pitch N, CCE rows at pitch N+2), or the c2c batch's K with --batch; suffix _k<K>")
    ap.add_argument("--batch", choices=["contiguous", "lane-major"], help="a c2c batch of --k K >= 2 transforms (2026-11-20), 1D, 2D or 3D, out of place against MKL's batch on the same layout, one thread unless --threads: contiguous = VFFT_BATCH_CONTIGUOUS (the bench's --tcc2c / --tc2d / --tc3d), lane-major = VFFT_BATCH_LANE_MAJOR (--lmc2c / --lm2d / --lm3d); a cell whose K transforms pass 2^24 points is not benched; suffix _k<K>, lane-major _k<K>_lm; the estimate's plans only for now (--est): the calibrate probe creates no c2c batch")
    ap.add_argument("--name", help="run directory name under gauntlet/results/ (default: group_date)")
    ap.add_argument("--store", help="use this wisdom store instead of a fresh copy of the shipped one")
    ap.add_argument("--bin-dir", help="where the gauntlet binaries are (default: beside the sources, else <build>/gauntlet)")
    ap.add_argument("--calibrate", action="store_true", help="re-race every cell (recalibrate) instead of replaying the shipped verdicts")
    ap.add_argument("--est", action="store_true", help="the estimate's plans (VFFT_FLAG_ESTIMATE: formulas, nothing measured, no wisdom read or saved) in place of the planner's, in any contract: run skips the calibrate stage and benches every cell; its own csv / report suffix _est, so it shares a run directory with the planner's run of the same cells; not with calibrate, verify, merge, --calibrate or --merge")
    ap.add_argument("--merge", action="store_true", help="after the run, merge the store's verdicts into the shipped wisdom")
    ap.add_argument("--yes", action="store_true", help="do not stop for the duration estimate")
    args = ap.parse_args()

    cells = []
    if args.cells:
        cells = parse_cells(args.cells)
    elif args.group:
        cells = group_cells(args.group, args.max, tuple(int(x) for x in args.primes.split(",")) if args.primes else None)
    if args.verb in ("run", "calibrate", "bench", "cells", "verify") and not cells:
        cf = os.path.join(RESULTS, args.name or Run.name_of(args), "cells.txt")
        if os.path.isfile(cf):
            cells = parse_cells("@" + cf)
        else:
            raise SystemExit("give --cells or --group")
    dims = ndim(cells[0]) if cells else 1
    if dims == 1 and not cells and args.name:      # report / merge / gflops on an existing run: its contract from its files
        d = os.path.join(RESULTS, args.name)
        if os.path.isfile(os.path.join(d, "cells.txt")):
            first = io.open(os.path.join(d, "cells.txt"), encoding="utf-8").readline().strip()
            if "x" in first:
                dims = first.count("x") + 1
    run = Run(args, dims)
    if run.cmp == "kfr" and ((dims >= 2 and run.real) or run.threads > 1 or run.k > 1 or run.ip):
        raise SystemExit("--cmp kfr: the KFR arm serves the 1D, 2D and 3D c2c cells and the 1D r2c / c2r cells (an even N: KFR's real DFT is even-only), K=1, out of place, one thread")
    if run.ip == 2 and not run.real:
        raise SystemExit("--owned: the plan's own plane at its pitch is the 2D and 3D real contract (--real); the c2c cells in place are --inplace")
    if run.dst and (dims != 1 or run.k > 1 or run.ip == 2 or run.cmp == "kfr"):
        raise SystemExit("--real dst1 .. dst4 / dct1 .. dct4: the real-to-real cell is 1D, one transform, out of place or --inplace, against MKL or --cmp fftw")
    if run.real and not run.dst and run.ip and dims not in (2, 3):
        raise SystemExit("--real --inplace / --owned: the in-place real contracts are the 2D and 3D cells (2026-10-08)")
    if run.k > 1 and not run.batch and (not run.real or dims != 1):
        raise SystemExit("--k: the batch count of the 1D real cell, or of a c2c batch with --batch")
    if run.batch and ((run.real and (dims < 4 or run.real not in ("r2c", "c2r"))) or run.ip or run.cmp != "mkl" or run.k < 2):
        raise SystemExit("--batch: a c2c batch of --k K >= 2 transforms, out of place, against MKL; with --real r2c | c2r the real "
                         "batch of rank 4 to 7")
    if dims >= 4 and (run.real not in (None, "", "r2c", "c2r") or (run.real and run.ip) or run.cmp == "kfr"):
        raise SystemExit("rank 4 to 7: the c2c cell, one transform (against MKL or --cmp fftw) or a batch (--batch, against MKL); "
                         "--real r2c | c2r, one transform out of place or a batch (--batch, against MKL)")
    if dims >= 4 and not run.est and args.verb in ("run", "calibrate", "bench", "verify"):
        raise SystemExit("rank 4 to 7: the estimate's plans only (--est); the calibrate and verify probes have no cell above rank 3")
    if run.batch and not run.est and args.verb != "cells":
        raise SystemExit("--batch: the estimate's plans only for now (--est); the calibrate probe creates no c2c batch, so a batch's planner verdict cannot be banked")
    if run.est and (args.verb in ("calibrate", "verify", "merge") or args.calibrate or args.merge):
        raise SystemExit("--est: the estimate's plans read and bank no wisdom, so there is nothing to calibrate or merge; verify checks the planner's plans (run it without --est)")
    cal_s, bench_s = estimate_seconds(cells, run.threads, args.calibrate)
    if run.est:
        cal_s = 0.0   # no calibrate stage
    if args.verb == "cells":
        print("%d cells: %s%s" % (len(cells), " ".join(ckey(c) for c in cells[:12]), " ..." if len(cells) > 12 else ""))
        if run.batch:   # the pace model has no batch cell
            print("as a %s batch of %d: %d cells within 2^%d points (the rest are not benched); a batch cell's time is not modelled" % (
                run.batch, run.k, sum(1 for c in cells if cpts(c) * run.k <= BATCH_MAX_POINTS), BATCH_MAX_POINTS.bit_length() - 1))
        else:
            print("estimate on this class of machine: %s, bench ~%.0f min" % ("no calibrate (--est)" if run.est else "calibrate ~%.0f min%s" % (cal_s / 60, "" if args.calibrate else " (replay)"), bench_s / 60))
        return 0

    run.prepare(cells if args.verb in ("run", "calibrate") else None)
    run.note("%s: %d cells, contract %s%s%s%s%s, bin %s" % (args.verb, len(cells), "2D " if run.dims == 2 else "%dD " % run.dims if run.dims >= 4 else "", "in place" if run.ip else "out of place",
                                                         ", T=%d" % run.threads if run.threads > 1 else "",
                                                         ", a %s batch of %d" % (run.batch, run.k) if run.batch else "",
                                                         ", the estimate's plans" if run.est else "", run.bin))
    if args.verb in ("run", "calibrate") and not args.yes and (cal_s + bench_s) > 1800:
        print("estimated %.0f min (calibrate %.0f + bench %.0f). Pass --yes to skip this prompt." % ((cal_s + bench_s) / 60, cal_s / 60, bench_s / 60))
        if input("continue? [y/N] ").strip().lower() != "y":
            return 1
    keep_awake(True)
    try:
        if args.verb in ("run", "calibrate") and not run.est:   # --est: the estimate needs no verdict
            stage_calibrate(run, cells, args.calibrate)
        if args.verb in ("run", "bench"):
            stage_bench(run, cells)
        if args.verb == "verify":
            if run.real:   # the real cells gate elementwise against the comparator inside the bench (2026-09-29)
                run.note("verify: no reference probe for the real contract; the bench's rt_err column is the elementwise check against the comparator")
            else:
                stage_verify(run, cells)
        if args.verb in ("run", "bench", "report"):
            stage_report(run)
        if args.verb == "gflops":
            stage_gflops(run)
        if args.verb == "merge" or (args.verb == "run" and args.merge):
            stage_merge(run)
    finally:
        keep_awake(False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
