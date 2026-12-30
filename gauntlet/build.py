"""build.py -- the gauntlet's gcc build harness (gauntlet/README.md).

Compiles one driver source against the library: src/core/vfft.c (--vfft) and the cached
codelet library (src/dag-fft-compiler/.obj/<isa>/libdagcodelets.a, rebuilt only where a
codelet changed), with the comparators as options (--mkl, --fftw, --kfr). The binary lands
beside its source, which is gauntlet.py's default --bin-dir. Separate from CMake on
purpose: the CMake target vfft-gauntlet builds the same binaries from the same sources.

Usage:
    python gauntlet/build.py --compile --mkl --vfft                            # the bench
    python gauntlet/build.py --compile --vfft --src gauntlet/recal_1d_probe.c   # a tool
    python gauntlet/build.py --compile --vfft --src src/tools/gates/<gate>.c    # a gate (run_gates.py calls this)
    python gauntlet/build.py --compile --mkl --vfft --float                    # the bench with its FP32 arm (--f32)
Without --compile the binary runs after the build.

Environment:
    CC                the compiler (default gcc; the known mingw locations are searched)
    VFFT_BUILD_JOBS   compile parallelism (default: CPU count; 1 = serial)
    VFFT_ISA          avx2 | avx512      VFFT_ASAN   build with AddressSanitizer
    VFFT_FLOAT        1 = --float (so a caller that runs this script, run_gates.py, passes it on)
"""
from __future__ import annotations
import argparse
import concurrent.futures
import hashlib
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).parent.resolve()
ROOT = HERE.parent  # repo root: highSpeedFFT/

# ── The trees ─────────────────────────────────────────────────────────
# The codelets are separately compiled .c files (codelets/split/<family>/{isa}/*.c
# for the split library, codelets/zil/{isa}/<folder>/*.c for the IL library)
# linked in; the generated registry_{isa}.h holds their externs and the init
# that wires them.
DAG          = ROOT / 'src' / 'dag-fft-compiler'   # the compiler (generator + generated)
DAG_CORE     = ROOT / 'src' / 'core'               # the runtime library (moved out of the compiler)
DAG_GEN      = DAG / 'generator' / 'generated'   # the generated registries and the fused drivers
WISDOM       = ROOT / 'src' / 'wisdom'           # the wisdom2 store's ROOT: one folder per CPU, the library picks its own
ALIGN_TOOL   = ROOT / 'src' / 'tools' / 'build' / 'align_kernel_stacks.py'   # the codelets' 64-byte frames (Windows, gcc)
DAG_ISA      = os.environ.get('VFFT_ISA', 'avx2')  # avx2 | avx512
DAG_CODELETS = DAG / 'codelets' / 'split' / 'ztt' / DAG_ISA   # the split corpus: zturn-ts alone (2026-11-06)
# The ISA flags of the codelet library and the drivers, placed after -march=native
# as CMakeLists.txt places _isa_clamp: avx512 adds CMake's avx512 set (_arch:
# -mavx512f -mavx512dq; -mfma is in both flag lists already), so an avx512 build
# is AVX-512 code on any host and runs on an AVX-512 CPU only; avx2 masks AVX-512
# out (the ISA CLAMP, build_cmd). Native tuning is kept at both.
DAG_ISA_FLAGS = ['-mavx512f', '-mavx512dq'] if DAG_ISA == 'avx512' else ['-mno-avx512f']
# GCC's address optimizer (ivopts) considers at most 250 address uses per loop by default
# (--param iv-max-considered-uses). A kernel loop with more -- the batched row kernels at
# 32 and 64, the blocked radix-128 columns: 256 and 512 vector accesses -- is then addressed
# with a shift and an lea per access: 14-30 % more instructions (measured 2026-11-08).
# GCC only (CMakeLists.txt adds the same): clang and icx have no such parameter.
GCC_IV_PARAM = '--param=iv-max-considered-uses=1000'
# THE FP32 LIBRARY (2026-11-10): VFFT_FLOAT=1 (or --float) adds the FP32 unit (src/core/vfftf.c, the core
# compiled again for float; include/vfftf.h) to --vfft, its kernels (codelets/zil/<isa>_f32/...) and its
# ZTURN-T fused drivers (generated/fused_codelets/<isa>_f32/) to the codelet archive, and -DVFFT_HAS_FLOAT
# to the DRIVER TUs only (the library TU's flags, lib_cflags, and the codelet library's never carry it, so
# the FP64 objects keep their flags key). Off by default, as CMake's VFFT_ENABLE_FLOAT.
DAG_FLOAT    = os.environ.get('VFFT_FLOAT', '') not in ('', '0')
DAG_ISA_F32  = DAG_ISA + '_f32'
VFFT_FLOAT   = DAG_FLOAT   # the drivers' switch (build_cmd's flt)


def dag_codelet_srcs() -> list[str]:
    """All dag SIMD codelet .c files to compile+link (the registries reference
    them by symbol): the split corpus (zturn-ts's stage kernels), the
    interleaved tree and the fused drivers. Compiled in one invocation."""
    dirs = [
        DAG_CODELETS,                          # zturn-ts (2026-11-04): the split library's ZTURN-T stage kernels
        # THE INTERLEAVED TREE (2026-09-24, docs/roadmap/il_codelet_reorg.md): one folder per
        # engine, listed explicitly (globs are non-recursive; a dropped folder must be loud)
        DAG / 'codelets' / 'zil'  / DAG_ISA / 'shared',
        DAG / 'codelets' / 'zil'  / DAG_ISA / 'shared' / 'col',
        DAG / 'codelets' / 'zil'  / DAG_ISA / 'shared' / 'col' / 'blocked',
        DAG / 'codelets' / 'zil'  / DAG_ISA / 'shared' / 'col' / 'half',   # the n1c leaf's half-store twins (the "h" form)
        DAG / 'codelets' / 'zil'  / DAG_ISA / 'mono',
        DAG / 'codelets' / 'zil'  / DAG_ISA / 'pair2p',
        DAG / 'codelets' / 'zil'  / DAG_ISA / 'pair2p' / 'blocked',
        DAG / 'codelets' / 'zil'  / DAG_ISA / 'pair2p' / 'tangent',
        DAG / 'codelets' / 'zil'  / DAG_ISA / 'rows',
        DAG / 'codelets' / 'zil'  / DAG_ISA / 'rows' / 'n1ccs',    # the 2D tier's batched ROW kernels, one folder per construction (2026-11-08):
        DAG / 'codelets' / 'zil'  / DAG_ISA / 'rows' / 'rowswap',  # n1ccs = lane loads, rowswap = whole-vector loads and swaps,
        DAG / 'codelets' / 'zil'  / DAG_ISA / 'rows' / 'row',      # row = one row per iteration (and its stage-1 split forms rowb*)
        DAG / 'codelets' / 'zil'  / DAG_ISA / 'chain3',
        DAG / 'codelets' / 'zil'  / DAG_ISA / 'flat',
        DAG / 'codelets' / 'zil'  / DAG_ISA / 'flat' / 'odd_mid',
        DAG / 'codelets' / 'zil'  / DAG_ISA / 'ztt',
        DAG / 'codelets' / 'zil'  / DAG_ISA / 'zcp',   # ZCP (il/rank1/zcp.h)
        DAG / 'codelets' / 'zil'  / DAG_ISA / 'real' / 'pair',   # the real pair (il/real/zrp.h): r2z, t2h, t2m
        DAG / 'codelets' / 'zil'  / DAG_ISA / 'real' / 'mono',   # the real mono (il/real/zrm.h): rn1, the whole small real transform
        DAG / 'codelets' / 'zil'  / DAG_ISA / 'real' / 'flat',   # the real flat DIT (il/real/zrf.h): r1c, the real leaf
        DAG / 'codelets' / 'zil'  / DAG_ISA / 'real' / 'flat' / 'herm',   # its Hermitian last stage: t2csgh, t2csght
        DAG / 'codelets' / 'zil'  / DAG_ISA / 'real' / 'rows',   # the real rows (the 2D real tier's row pass): r2zr
        # the avx512 drivers sit in their own subfolder so an avx2 build never compiles them
        (DAG / 'generator' / 'generated' / 'fused_codelets' / 'avx512' if DAG_ISA == 'avx512'
         else DAG / 'generator' / 'generated' / 'fused_codelets'),  # ZTURN-T FUSED CODELETS: one whole-transform function per pow2 cell with the boundary_split stage kernels inlined — the pow2 solution's executable form ONLY (owner's ruling 2026-09-14, README.md there); one file per (family, N), DERIVED from the corpus cells by a promote rule (ztt_drivers.ml)
    ]
    if DAG_FLOAT:   # the FP32 tree: C2C only (include/vfftf.h)
        dirs += [DAG / 'codelets' / 'zil' / DAG_ISA_F32 / f for f in
                 ('shared', 'shared/col', 'shared/col/blocked', 'pair2p', 'pair2p/blocked', 'chain3', 'ztt',
                  'fcp', 'flat', 'mono', 'rows/row')]   # fcp: the flat chain of the lengths with odd factors (il/rank1/il_flatcp.h), and its stages over the columns of planes, volumes and lane-major batches of every size; flat: t2cp (the forward stage of a natural column pass with the twiddle before the butterfly); mono: the FP32 fused K=1 kernels (radixN_z_mono<A>x<M>); rows/row: the same bodies in a loop over the rows of a plane
        if DAG_ISA == 'avx2':
            dirs.append(DAG / 'codelets' / 'zil' / DAG_ISA_F32 / 'zcp')   # ZCP (il/rank1/zcp.h): in float for AVX2 alone
        dirs.append(DAG / 'generator' / 'generated' / 'fused_codelets' / DAG_ISA_F32)
    srcs: list[str] = []
    for d in dirs:
        if d.is_dir():
            # *_emit.c are generator bit-gate twins of the hand codelets — same symbol
            # names, so linking both would collide; the gates compile them standalone.
            srcs += [str(p) for p in d.glob('*.c') if not p.name.endswith('_emit.c')]
        else:
            print(f'  [warn] codelet dir missing: {d}', file=sys.stderr)
    return sorted(srcs)


# ── Parallel + incremental compile machinery ────────────────────────────────
# Until 2026-08-23 every .c went through a SINGLE gcc process: 899 codelets in
# one `gcc -c @srcs.rsp`, then the driver TUs in one more. gcc does not
# parallelise inside a process, so 31 of this box's 32 hardware threads sat
# idle -- measured 317s for the codelet corpus and 137s for the two driver TUs.
# Compilation is now per-object, depfile-tracked, and spread over a pool.

def _jobs() -> int:
    """Compile parallelism. VFFT_BUILD_JOBS overrides; set it to 1 to get the
    old one-at-a-time behaviour back when bisecting a compiler problem."""
    j = os.environ.get('VFFT_BUILD_JOBS')
    if j:
        return max(1, int(j))
    return max(1, os.cpu_count() or 4)


def _flags_key(parts) -> str:
    """Short hash of everything that changes an object's contents (compiler,
    flags, -I list). Objects keyed by this can never be silently reused across
    a flag change -- e.g. a --mkl object vs the same TU built without it."""
    return hashlib.sha1(repr(list(parts)).encode('utf-8')).hexdigest()[:12]


def _deps_of(dep_file: Path) -> list[Path]:
    """Parse a gcc -MMD depfile into the files the object depends on.

    Hand-tokenised rather than split(), because both Windows hazards are live
    here: paths carry drive-letter colons (handled by giving -MT a colon-free
    target, so partition(':') finds the real separator), and the MKL include
    dir lives under "Program Files (x86)", which gcc emits with the space
    backslash-escaped. A naive whitespace split shreds that into non-existent
    fragments, every object then looks stale, and the cache never hits."""
    BS = chr(92)
    try:
        txt = dep_file.read_text(encoding='utf-8', errors='replace')
    except OSError:
        return []
    txt = txt.replace(BS + chr(13) + chr(10), ' ').replace(BS + chr(10), ' ')
    _, sep, rhs = txt.partition(':')
    if not sep:
        return []
    out, cur, i = [], '', 0
    while i < len(rhs):
        c = rhs[i]
        if c == BS and i + 1 < len(rhs) and rhs[i + 1] in ' ' + BS + '#':
            cur += rhs[i + 1]
            i += 2
            continue
        if c.isspace():
            if cur:
                out.append(cur)
                cur = ''
            i += 1
            continue
        cur += c
        i += 1
    if cur:
        out.append(cur)
    return [Path(t) for t in out]


def _is_stale(src: Path, obj: Path) -> bool:
    """Rebuild obj? Every uncertainty answers YES -- a needless rebuild costs
    seconds, a wrong cache hit links a stale object. The depfile is what makes
    reuse safe at all: editing a core header invalidates the objects that
    include it, which an mtime check on the .c alone would miss entirely."""
    if not obj.exists():
        return True
    dep = obj.with_suffix('.d')
    if not dep.exists():
        return True                        # no dependency record -> cannot trust it
    deps = _deps_of(dep)
    if not deps:
        return True                        # unparseable -> rebuild
    try:
        o_mt = obj.stat().st_mtime
    except OSError:
        return True
    for d in [src] + deps:
        try:
            if d.stat().st_mtime > o_mt:
                return True
        except OSError:
            return True                    # a dependency vanished -> rebuild
    return False


def _compile_many(cmds: list, env, label: str) -> bool:
    """Run compile commands across a pool (the work happens in the gcc
    subprocesses, so threads are the right handle). True on success."""
    if not cmds:
        return True
    fails, warns = [], []
    with concurrent.futures.ThreadPoolExecutor(max_workers=_jobs()) as ex:
        futs = [ex.submit(subprocess.run, c, capture_output=True, text=True,
                          encoding='utf-8', errors='replace', env=env)
                for c in cmds]
        for f in concurrent.futures.as_completed(futs):
            r = f.result()
            if r.returncode != 0:
                fails.append(r.stderr)
            elif r.stderr.strip():
                warns.append(r.stderr)
    if fails:
        print(f'  [{label}] compile FAILED ({len(fails)} of {len(cmds)}):',
              file=sys.stderr)
        print(fails[0][:4000], file=sys.stderr)
        return False
    if warns:
        print(f'  [{label}] warnings in {len(warns)} TU(s); first:')
        print('\n'.join(warns[0].splitlines()[:10]))
    return True


def _compile_cmd(tc, src: Path, obj: Path, flags: list) -> list:
    """One TU -> one object, plus the depfile that drives _is_stale. -MT gets
    the bare object NAME so the depfile target carries no drive-letter colon
    (see _deps_of)."""
    return ([tc['cc']] + flags +
            ['-MMD', '-MF', str(obj.with_suffix('.d')), '-MT', obj.name,
             '-c', str(src), '-o', str(obj)])


def _llvm_tool(tc, name: str) -> str:
    """An LLVM binutil of icx's install (llvm-ar, llvm-nm, llvm-objcopy): beside icx or in its compiler/ folder."""
    icx = Path(shutil.which(tc['cc']) or tc['cc'])
    for cand in (icx.parent / 'compiler' / f'{name}.exe', icx.parent / f'{name}.exe'):
        if cand.is_file():
            return str(cand)
    return name


def dag_codelet_lib(tc) -> str | None:
    """Compile the dag codelets into a CACHED static lib. They're OCaml-
    generated and unchanged between calibration runs, so a driver rebuild is a
    fast relink rather than a recompile of the corpus. Delete
    src/dag-fft-compiler/.obj to force a clean rebuild.

    Per-object and parallel since 2026-08-23. The previous version took the max
    mtime over all sources and, if ANY single file was newer, deleted every .o
    and rebuilt the whole corpus in one serial gcc -- regenerating one codelet
    cost a measured 317s (the "one-time ~100s" in the old docstring dated from
    when this tree held ~300 codelets, not 899). Now only stale objects
    recompile, across _jobs() processes: a clean build is ~45s and a
    one-codelet regen is ~1s.

    """
    srcs = [Path(s) for s in dag_codelet_srcs()]
    if not srcs:
        return None
    objdir = DAG / '.obj' / DAG_ISA
    objdir.mkdir(parents=True, exist_ok=True)
    lib = objdir / 'libdagcodelets.a'

    # the ISA flags (DAG_ISA_FLAGS, see build_cmd) apply to the codelet LIBRARY
    # too, as CMake's VFFT_CODE_FLAGS carry them. Without the CLAMP an avx2 lib
    # built on an AVX-512 host (-march=native) is compiled with
    # EVEX encodings and ymm16-31 -- it SIGILLs on an AVX2-only CPU and hides
    # the 16-register pressure the avx2 kernels were scheduled for (measured
    # 2026-09-26: radix16_z_t2cs_avx2, 0 spills vs 35 at x86-64-v3).
    cflags = ['-O3', '-mavx2', '-mfma', '-march=native',
              *DAG_ISA_FLAGS,
              '-fpermissive', '-w']
    if not (tc['is_icx'] or tc['is_clang']):
        cflags += [GCC_IV_PARAM]
    if os.environ.get('VFFT_ASAN'):
        cflags += ['-fsanitize=address', '-g', '-fno-omit-frame-pointer']
    # NO -I: a codelet includes only <immintrin.h> and <stddef.h>. Passing the
    # core -I set (build_includes) made the flag key below change whenever a
    # src/core folder was added or removed, recompiling the whole corpus for
    # nothing (2026-09-27, layout separation).
    flags = cflags

    # This objdir has a FIXED path (one codelet cache for every driver build), so
    # the flag key can't live in the path the way it does for the driver objects. Stamp it
    # in a file instead and wipe on mismatch -- otherwise an ASAN or ISA change
    # would quietly relink objects built under the old flags.
    key = _flags_key([tc['cc']] + flags)
    stamp = objdir / '_flags.key'
    if stamp.exists() and stamp.read_text(encoding='ascii').strip() != key:
        print('  [codelets] flags changed -> full rebuild')
        for old in list(objdir.glob('*.o')) + list(objdir.glob('*.d')):
            old.unlink()
        if lib.exists():
            lib.unlink()

    # Objects are named by source stem; dag_codelet_srcs() has no duplicate
    # basenames across families, which the old single-gcc build already relied
    # on (it wrote every .o into one cwd).
    pairs = [(s, objdir / (s.stem + '.o')) for s in srcs]

    # Drop objects whose source is gone -- a regen that renames or retires a
    # codelet would otherwise leave it in the archive forever.
    keep = {o.name for (_, o) in pairs}
    dropped = 0
    for old in list(objdir.glob('*.o')):
        if old.name not in keep:
            old.unlink()
            old.with_suffix('.d').unlink(missing_ok=True)
            dropped += 1
    if dropped:
        # a dropped object must leave the archive too: the cached-lib shortcut below
        # would otherwise serve the old archive, dead members included (2026-11-04:
        # 367 retired codelets stayed linkable until the archive was deleted by hand)
        print(f'  [codelets] {dropped} retired object(s) dropped; re-archiving')

    # THE KERNELS' STACK ALIGNMENT (Windows, gcc; src/tools/build/align_kernel_stacks.py): every codelet that
    # spills a vector register runs on a 64-byte aligned frame. The archive is processed before it replaces the
    # old one; its stamp is the tool's own content, so a changed tool re-archives without recompiling.
    align = tc['is_windows'] and not (tc['is_clang'] or tc['is_msvc_style'])
    align_args = []
    if align and tc['is_icx']:
        # icx: its own LLVM binutils beside it; the disassembly the tool reads is GNU objdump's (mingw's)
        gnu_objdump = Path(_default_windows_cc()).with_name('objdump.exe')
        if gnu_objdump.is_file():
            align_args = ['--objdump', str(gnu_objdump), '--objcopy', _llvm_tool(tc, 'llvm-objcopy'),
                          '--nm', _llvm_tool(tc, 'llvm-nm'), '--ar', _llvm_tool(tc, 'llvm-ar')]
        else:
            print(f'  [codelets] stack alignment OFF: icx needs GNU objdump (mingw) to read the kernels\' frames, '
                  f'none at {gnu_objdump}')
            align = False
    align_key = (hashlib.sha256(ALIGN_TOOL.read_bytes()).hexdigest() if align else 'off')
    align_stamp = objdir / '_align.key'
    align_ok = align_stamp.exists() and align_stamp.read_text(encoding='ascii').strip() == align_key

    stale = [(s, o) for (s, o) in pairs if _is_stale(s, o)]
    if not stale and not dropped and lib.exists() and align_ok:
        print(f'  [codelets] cached lib ({len(srcs)} codelets)')
        stamp.write_text(key, encoding='ascii')
        return str(lib)

    if stale:
        print(f'  [codelets] compiling {len(stale)} of {len(srcs)} codelets '
              f'on {_jobs()} jobs ...', flush=True)
        t0 = time.time()
        if not _compile_many([_compile_cmd(tc, s, o, flags) for (s, o) in stale],
                             build_env(tc), 'codelets'):
            return None
        print(f'  [codelets] compiled {len(stale)} in {time.time() - t0:.1f}s')

    objs = sorted(o for (_, o) in pairs)
    ar = (_llvm_tool(tc, 'llvm-ar') if tc['is_icx'] else      # icx has no `ar` of its own name: its llvm-ar
          str(Path(tc['cc']).with_name(Path(tc['cc']).name.replace('gcc', 'ar'))))
    # Per-process temp names, then an atomic replace. Builds DO run concurrently
    # here (a second session was observed mid-build on 2026-08-23), and the old
    # unlink-then-ar sequence left a window in which the archive did not exist:
    # a concurrent link in that window fails outright. os.replace is atomic
    # within a volume, so a reader sees either the old lib or the new one.
    objs_rsp = objdir / f'_objs.{os.getpid()}.rsp'
    tmp_lib = objdir / f'libdagcodelets.{os.getpid()}.a'
    objs_rsp.write_text('\n'.join(o.as_posix() for o in objs), encoding='ascii')
    if tmp_lib.exists():
        tmp_lib.unlink()
    ra = subprocess.run([ar] + (['--format=coff'] if tc['is_icx'] else []) + ['rcs', str(tmp_lib), f'@{objs_rsp}'],
                        capture_output=True, text=True, encoding='utf-8', errors='replace')
    objs_rsp.unlink(missing_ok=True)
    if ra.returncode != 0:
        tmp_lib.unlink(missing_ok=True)
        print(f'  [codelets] ar FAILED:\n{ra.stderr[:800]}', file=sys.stderr)
        return None
    if align:
        rk = subprocess.run([sys.executable, str(ALIGN_TOOL), str(tmp_lib), '--cc', tc['cc'],
                             '--cache', str(objdir / '_align_cache')] + align_args,
                            capture_output=True, text=True, encoding='utf-8', errors='replace')
        if rk.returncode != 0:
            tmp_lib.unlink(missing_ok=True)
            print(f'  [codelets] stack alignment FAILED:\n{(rk.stdout + rk.stderr)[-1500:]}', file=sys.stderr)
            return None
        print('  [codelets] ' + rk.stdout.strip().replace('align_kernel_stacks: ', 'stack alignment: '))
    os.replace(tmp_lib, lib)
    stamp.write_text(key, encoding='ascii')
    align_stamp.write_text(align_key, encoding='ascii')
    print(f'  [codelets] lib built ({len(objs)} objects)')
    return str(lib)


# Known-good Windows gcc locations, most-preferred first. The historical
# hardcoded default (mingw 15.2 at C:\mingw152) stays FIRST so a machine that
# has it keeps byte-identical behaviour; a machine that does not falls through
# to the next existing candidate instead of failing with a confusing
# "file not found" on the compiler itself. $CC still overrides everything.
#
# 🔴 A gcc that does not know the HOST uarch silently degrades -march=native
# (gcc 8 on Zen 4 resolves it to a generic x86-64, not znver4), so an old
# compiler found on PATH is a performance trap, not a fallback. Hence an
# explicit list, newest toolchains first, rather than bare 'gcc'.
_WIN_CC_CANDIDATES = [
    r'C:\mingw152\mingw64\bin\gcc.exe',            # the original dev toolchain
    r'C:\msys64\ucrt64\bin\gcc.exe',               # MSYS2 UCRT64, system install
    os.path.expanduser(r'~\msys64\ucrt64\bin\gcc.exe'),  # MSYS2 UCRT64, per-user
    r'C:\msys64\mingw64\bin\gcc.exe',
]


def _default_windows_cc() -> str:
    for cand in _WIN_CC_CANDIDATES:
        if Path(cand).is_file():
            return cand
    return _WIN_CC_CANDIDATES[0]   # keep the historical path in the error message


def detect_toolchain():
    # dag dev compiler is gcc (mingw 15.2); production used icx. Override via CC.
    _default_cc = (_default_windows_cc() if os.name == 'nt' else 'gcc')
    cc = os.environ.get('CC', _default_cc)
    cc_basename = Path(cc).name.lower()
    is_windows = os.name == 'nt'
    is_icx = 'icx' in cc_basename
    is_msvc_style = cc_basename in ('cl', 'cl.exe', 'icx-cl', 'icx-cl.exe', 'icl', 'icl.exe')
    # Clang (2026-09-25): CC=clang goes through the gcc-style path unchanged;
    # the C++ twin (CXX, else derived beside CC) links the KFR arm's TU.
    is_clang = 'clang' in cc_basename and not is_icx
    cxx = os.environ.get('CXX')
    if not cxx:
        stem = Path(cc).name
        twin = (stem.replace('clang', 'clang++', 1) if is_clang else
                stem.replace('icx', 'icpx', 1) if is_icx else
                stem.replace('gcc', 'g++', 1))
        cxx = str(Path(cc).with_name(twin)) if Path(cc).parent != Path('') else twin
    return {
        'cc': cc, 'cxx': cxx, 'is_windows': is_windows,
        'is_icx': is_icx, 'is_clang': is_clang, 'is_msvc_style': is_msvc_style,
    }


_BUILD_ID_DIR = None


def build_id_dir() -> Path:
    """The directory of the generated vfft_build_id.h, written here (once per
    process, and only when its content changes).

    The library stamps every wisdom row it banks with the build that raced it,
    bld=<version>-<commit> (docs/design/wisdom_system.md, section 7). The commit
    is the last one that touched the LIBRARY's sources (src/core, include),
    marked -dirty when those trees carry uncommitted changes, so the id moves
    only when the library itself does: exactly when vfft.c has to be recompiled
    anyway. It is a generated HEADER, not a -D flag: a flag would change the
    object-cache key (a new .obj directory per commit, and a full corpus rebuild
    if it ever reached the codelet flags). Without git the header defines
    nothing and rows carry the version alone."""
    global _BUILD_ID_DIR
    if _BUILD_ID_DIR is not None:
        return _BUILD_ID_DIR
    d = HERE / '.obj' / 'build_id'
    d.mkdir(parents=True, exist_ok=True)
    body = '/* generated by gauntlet/build.py: no git, the build carries its version only */\n'
    try:
        lib = ['--', 'src/core', 'include']
        commit = subprocess.run(['git', 'log', '-1', '--format=%h', '--abbrev=8'] + lib, cwd=str(ROOT),
                                capture_output=True, text=True).stdout.strip()
        dirty = subprocess.run(['git', 'status', '--porcelain'] + lib, cwd=str(ROOT),
                               capture_output=True, text=True).stdout.strip()
        if commit:
            body = ('/* generated by gauntlet/build.py: the last commit that touched src/core or include,\n'
                    ' * -dirty when those trees carry uncommitted changes */\n'
                    '#define VFFT_BUILD_COMMIT "%s%s"\n' % (commit, '-dirty' if dirty else ''))
    except OSError:
        pass
    h = d / 'vfft_build_id.h'
    if not h.exists() or h.read_bytes() != body.encode('ascii'):
        h.write_bytes(body.encode('ascii'))
    _BUILD_ID_DIR = d
    return d


def build_includes() -> list[str]:
    """-I list for the dag-fft-compiler build. dag headers cross-reference each
    other (and the generated registry) BARE (#include "executor.h"), so every
    core subfolder must be on the -I path. core/ is organized into subfolders
    (engine/, support/, planning/, transforms/{real,trig,fft2d}/, primes/, oop/);
    we walk core/ recursively so a future reorg needs no build edit. SIMD codelets
    are LINKED .c files (see dag_codelet_srcs), not header-included."""
    core_dirs = [DAG_CORE] + sorted(d for d in DAG_CORE.rglob('*') if d.is_dir())
    inc = [str(ROOT / 'include'), str(DAG), str(DAG_GEN), str(DAG / 'jit')] + [str(d) for d in core_dirs]
    inc.append(str(build_id_dir()))          # vfft_build_id.h: the build stamp of banked wisdom rows
    return [f'-I{p}' for p in inc]


def find_mkl():
    """Locate MKL include + lib dirs. Returns (inc_dir, lib_dir) or
    (None, None) if not found. Mirrors the discovery hints in
    src/stride-fft/CMakeLists.txt."""
    mklroot = os.environ.get('MKLROOT')
    inc_candidates = []
    lib_candidates = []
    if mklroot:
        inc_candidates += [Path(mklroot) / 'include']
        lib_candidates += [Path(mklroot) / 'lib',
                           Path(mklroot) / 'lib' / 'intel64']
    inc_candidates += [
        Path(r'C:\Program Files (x86)\Intel\oneAPI\mkl\latest\include'),
        Path(r'C:\Program Files\Intel\oneAPI\mkl\latest\include'),
    ]
    lib_candidates += [
        Path(r'C:\Program Files (x86)\Intel\oneAPI\mkl\latest\lib'),
        Path(r'C:\Program Files (x86)\Intel\oneAPI\mkl\latest\lib\intel64'),
        Path(r'C:\Program Files\Intel\oneAPI\mkl\latest\lib'),
        Path(r'C:\Program Files\Intel\oneAPI\mkl\latest\lib\intel64'),
    ]
    inc = next((p for p in inc_candidates if (p / 'mkl_dfti.h').is_file()), None)
    lib = next((p for p in lib_candidates if (p / 'mkl_intel_ilp64.lib').is_file()
                                          or (p / 'libmkl_intel_ilp64.a').is_file()
                                          or (p / 'libmkl_intel_ilp64.so').is_file()), None)
    return inc, lib


def find_fftw():
    """Locate FFTW3 (vcpkg install). Returns (inc, lib_dir, dll_dir)."""
    candidates = [
        Path(r'C:\vcpkg\installed\x64-windows'),
        Path(r'C:\Users\Tugbars\Desktop\highSpeedFFT\vcpkg\installed\x64-windows'),
    ]
    for root in candidates:
        if (root / 'include' / 'fftw' / 'fftw3.h').is_file():
            return root / 'include' / 'fftw', root / 'lib', root / 'bin'
    return None, None, None


def find_kfr():
    """Locate a KFR release package (for the --kfr arm): KFR_ROOT first, then
    the usual places. A package holds include/kfr/capi.h and the C API's
    shared library (bin/kfr_capi.dll on Windows, lib/libkfr_capi.so or .dylib
    elsewhere). Returns (inc_dir, shared_lib) or (None, None). KFR is GPLv2 or
    commercial: it is never shipped with this tree, the user supplies it."""
    roots = []
    if os.environ.get('KFR_ROOT'):
        roots.append(Path(os.environ['KFR_ROOT']))
    roots += [Path(r'C:\kfr'), Path.home() / 'kfr', Path('/usr/local'), Path('/usr')]
    for root in roots:
        inc = root / 'include'
        if not (inc / 'kfr' / 'capi.h').is_file():
            continue
        for lib in (root / 'bin' / 'kfr_capi.dll', root / 'lib' / 'libkfr_capi.so',
                    root / 'lib' / 'libkfr_capi.dylib'):
            if lib.is_file():
                return inc, lib
    return None, None


def build_cmd(tc, src_c, out_bin, mkl=False, fftw=False, extra_srcs=None,
              split=False, kfr=False, lib_cflags=None, flt=False):
    """The compile flags, sources and link input of one driver build. A list passed as
    lib_cflags is filled with the LIBRARY TU's flags (gcc-style path): cflags without
    the comparator switches (--mkl/--fftw/--kfr's defines and include dirs) and without
    flt's VFFT_HAS_FLOAT, which only the drivers read, so every tool built from one tree
    shares one library object."""
    mkl_inc, mkl_lib = (None, None)
    fftw_inc, fftw_lib, fftw_dll = (None, None, None)
    kfr_inc, kfr_lib = (None, None)
    if kfr:
        # the KFR arm: gauntlet/kfr_arm.c over KFR's C API (kfr/capi.h and the
        # kfr_capi shared library of KFR's release package, built by KFR's own
        # Clang build). The bench stays one build with our compiler.
        if not mkl:
            print('  [error] --kfr rides the MKL bench cell: build with --mkl too',
                  file=sys.stderr)
            sys.exit(2)
        kfr_inc, kfr_lib = find_kfr()
        if not kfr_inc or not kfr_lib:
            print('  [error] --kfr requested but KFR not found: set KFR_ROOT to a KFR '
                  'release package (include/kfr/capi.h and bin/kfr_capi.dll)', file=sys.stderr)
            sys.exit(2)
        print(f'  [kfr] include: {kfr_inc}')
        print(f'  [kfr] library: {kfr_lib}')
        if tc['is_windows']:
            # the DLL beside the bench, where the loader finds it
            shutil.copy2(kfr_lib, Path(out_bin).parent / kfr_lib.name)
    if mkl:
        mkl_inc, mkl_lib = find_mkl()
        if not mkl_inc or not mkl_lib:
            print('  [error] --mkl requested but MKL not found',
                  file=sys.stderr)
            print(f'  set MKLROOT or install Intel oneAPI MKL', file=sys.stderr)
            sys.exit(2)
        print(f'  [mkl] include: {mkl_inc}')
        print(f'  [mkl] libs:    {mkl_lib}')
    if fftw:
        fftw_inc, fftw_lib, fftw_dll = find_fftw()
        if not fftw_inc or not fftw_lib:
            print('  [error] --fftw requested but FFTW3 not found in vcpkg',
                  file=sys.stderr)
            sys.exit(2)
        print(f'  [fftw] include: {fftw_inc}')
        print(f'  [fftw] libs:    {fftw_lib}')

    if tc['is_msvc_style']:
        if kfr:
            print('  [error] --kfr is wired for the gcc-style path only', file=sys.stderr)
            sys.exit(2)
        # MSVC-style: /I instead of -I, /Fe for output
        flags = ['/O2', '/arch:AVX2', '/fp:fast', '/wd4244', '/wd4267']
        inc = [a.replace('-I', '/I') for a in build_includes()]
        if mkl:
            flags += ['/DVFFT_HAS_MKL', '/DMKL_ILP64']
            inc += [f'/I{mkl_inc}']
        if flt:
            flags += ['/DVFFT_HAS_FLOAT']
        all_srcs = [str(src_c)] + [str(s) for s in (extra_srcs or [])] + dag_codelet_srcs()
        cmd = [tc['cc']] + flags + inc + all_srcs + [f'/Fe:{out_bin}']
        if mkl:
            cmd += [f'/link', f'/LIBPATH:{mkl_lib}',
                    'mkl_intel_ilp64.lib', 'mkl_sequential.lib', 'mkl_core.lib']
        return cmd

    # GCC-style (icx, gcc, clang).
    # _CRT_SECURE_NO_WARNINGS suppresses MSVC's fopen/sscanf deprecation
    # warnings — they spam thousands of lines and bury real errors.
    flags = ['-O3', '-mavx2', '-mfma', '-march=native', '-fpermissive',
             '-D_CRT_SECURE_NO_WARNINGS',
             # glibc's extensions (CPU_SETSIZE, PTHREAD_RECURSIVE_MUTEX_INITIALIZER_NP, RTLD_DEEPBIND) need
             # _GNU_SOURCE before the first system header, which a driver's own includes come before
             *(['-D_GNU_SOURCE'] if sys.platform.startswith('linux') else []),
             # the store's root and the frozen bundle's home: with no directory
             # named (NULL wisdom dir, VFFT_WISDOM_DIR unset) the library serves
             # from and saves into THIS CPU's folder under src/wisdom/;
             '-DVFFT_WISDOM_DIR_DEFAULT="%s"' % WISDOM.as_posix(),
             # the repository's own FFTW, the comparator's default (ref_fftw.h; Windows x64)
             *(['-DVFFT_FFTW_BUNDLED_DLL="%s"' % (HERE / 'fftw' / 'libfftw3-3.dll').as_posix(),
                '-DVFFT_FFTWF_BUNDLED_DLL="%s"' % (HERE / 'fftw' / 'libfftw3f-3.dll').as_posix()]   # single precision (the FP32 cell)
               if tc['is_windows'] else []),
             # ── ISA FLAGS (DAG_ISA_FLAGS). registry.h and a dozen dispatch sites
             # (executor.h, oop_leaf_registry.h, il_prime.h, …) key on __AVX512F__,
             # while the codelet LIBRARY is built per VFFT_ISA. The lib is the
             # source of truth: the compiler's ISA surface follows VFFT_ISA, not
             # the host (native tuning is kept).
             #   avx2, the ISA CLAMP: on a CPU whose -march=native implies AVX-512
             #   (Zen 4+), an avx2 codelet lib + avx512 dispatch = undefined
             #   radix*_avx512 references at link (-mno-avx512f is a no-op on
             #   CPUs without AVX-512).
             #   avx512, CMake's avx512 set: on a host without AVX-512,
             #   -march=native alone compiles the driver as AVX2, and avx2
             #   dispatch + an avx512 codelet lib = undefined *_avx2 references
             #   at link.
             *DAG_ISA_FLAGS,
             '-Wno-overflow', '-Wno-implicit-function-declaration',
             '-Wno-unused-function', '-Wno-unknown-argument',
             '-Wno-incompatible-pointer-types',  # gcc-15: dag codelets' aligned-store casts
             '-Wno-deprecated-declarations']
    if not (tc['is_icx'] or tc['is_clang']):
        flags.append(GCC_IV_PARAM)
    # VFFT_WARN=1 -> the REFACTOR-SAFETY build key. The default set above turns
    # OFF the two diagnostics that catch a botched code move, so the harness
    # ladder rung 'zero new warnings' cannot fail without this:
    #   -Wno-implicit-function-declaration: a moved function whose declaration
    #     no longer reaches its caller is implicitly declared int(...). MEASURED
    #     with the default flags: the call compiles SILENTLY and returns 1.0
    #     where the answer is 2.0. Modern gcc makes this an ERROR by default;
    #     the suppression downgrades it to nothing.
    #   -Wno-unused-function: a static left orphaned by a move.
    # Deliberately NARROW -- not -Wall/-Wextra, which would bury the signal
    # under pre-existing style warnings. The DIFFERENT flags key is the point:
    # .obj/ separates it from the identity key that obj_equiv, nm and the golden
    # bits are diffed at. NEVER cross-diff the two keys.
    # docs/design/refactor_migration_plan.md step 2.
    # VFFT_FINGERPRINT=1 -> the instrumentation build key. Compiles the
    # create-time plan fingerprint (src/core/vfft_fingerprint.h) and the
    # snapshot accessor. A SEPARATE flags key is the point: obj_equiv, nm and
    # the golden bits are all diffed at the IDENTITY key, and the fingerprint
    # adds two exported symbols, so the two keys must never be cross-diffed.
    if os.environ.get('VFFT_FINGERPRINT'):
        flags += ['-DVFFT_FINGERPRINT']
    if os.environ.get('VFFT_JIT'):   # the JIT switch (src/dag-fft-compiler/jit): a deployed cell without a fused driver is compiled at create
        flags += ['-DVFFT_USE_JIT']

    if os.environ.get('VFFT_WARN'):
        flags = [f for f in flags
                 if f not in ('-Wno-implicit-function-declaration',
                              '-Wno-unused-function')]
    if os.environ.get('VFFT_ASAN'):
        flags += ['-fsanitize=address', '-g', '-fno-omit-frame-pointer']
    if os.environ.get('VFFT_DEBUG_SYMS'):   # line numbers for a debugger, the optimization untouched
        flags += ['-g']
    if lib_cflags is not None:
        # the library TU's flags stop here: the comparator switches below are read by the
        # drivers only (src/core never tests VFFT_HAS_MKL/FFTW/KFR), so src/core/vfft.c
        # compiles to the same object with or without them
        lib_cflags[:] = flags + build_includes()
    if mkl:
        # LP64 (mkl_rt), NOT ILP64: ILP64's 8-byte MKL_LONG corrupts the DFTI
        # strides array -> "Inconsistent configuration parameters" at DftiCommit.
        flags += ['-DVFFT_HAS_MKL', f'-I{mkl_inc}']
    if flt:
        flags += ['-DVFFT_HAS_FLOAT']   # the drivers' FP32 parts (after lib_cflags: never the library TU's)
    if fftw:
        flags += ['-DVFFT_HAS_FFTW', f'-I{fftw_inc}']
    if kfr:
        flags += ['-DVFFT_HAS_KFR', f'-I{kfr_inc}']
    base_srcs = [str(src_c)] + [str(s) for s in (extra_srcs or [])]
    if kfr:
        base_srcs.append(str(HERE / 'kfr_arm.c'))     # the shim over KFR's C API
    cflags = flags + build_includes()

    # Everything from here down is LINK input. It is kept separate from cflags
    # so build_gcc() can compile the driver TUs to cached objects in parallel
    # and then link them; dag codelets still come from the CACHED static lib.
    link_args = []
    lib = dag_codelet_lib(tc)
    if lib:
        link_args.append(lib)
    if tc['is_windows'] and tc['is_icx']:
        link_args.append('-fuse-ld=lld')
    if mkl:
        # LP64 single dynamic lib (mkl_rt). Runtime needs <mkl>/latest/bin on PATH
        # (mkl_rt.2.dll) + the mingw bin (libwinpthread-1.dll).
        if tc['is_windows']:
            link_args += [str(Path(mkl_lib) / 'mkl_rt.lib')]
        else:
            # rpath: the bench finds libmkl_rt without LD_LIBRARY_PATH (2026-09-26)
            link_args += [f'-L{mkl_lib}', f'-Wl,-rpath,{mkl_lib}', '-lmkl_rt', '-lpthread', '-lm', '-ldl']
    if fftw:
        if tc['is_windows']:
            link_args += [str(Path(fftw_lib) / 'fftw3.lib')]
        else:
            link_args += [f'-L{fftw_lib}', '-lfftw3', '-lm']
    if kfr:
        # the C API's shared library: GNU ld links a DLL directly
        link_args += ([str(kfr_lib)] if tc['is_windows'] else
                      [f'-L{kfr_lib.parent}', '-lkfr_capi'])
    # -lm for gcc (mingw on Windows has libm.a; Linux needs it). NOT for MSVC
    # or icx-on-Windows (MSVC CRT supplies libm).
    if not tc['is_msvc_style'] and not (tc['is_windows'] and tc['is_icx']):
        link_args.append('-lm')

    if split:
        return cflags, base_srcs, link_args
    # Single-command form, unchanged in argument ORDER (sources before the
    # codelet lib, lib before MKL/FFTW, -lm last): kept for callers that want
    # one compile+link invocation.
    return [tc['cc']] + cflags + base_srcs + ['-o', str(out_bin)] + link_args


def build_gcc(tc, out_bin, cflags, base_srcs, link_args, lib_srcs=(), lib_cflags=None) -> bool:
    """Compile each driver TU to a CACHED object, in parallel, then link.

    The old path handed gcc every source in one command, so the driver TUs --
    for the vs-MKL bench that is src/core/vfft.c plus the bench itself -- were
    compiled back to back inside one process: 137s measured, on EVERY build,
    even when only one of them had actually changed. Split and cached, an
    unchanged rebuild is a ~0.3s relink and a one-file edit costs just that
    file.

    Objects live under a dir named by a hash of compiler+flags+includes, so a
    --mkl build and a --fftw build (or an ASAN one) can never reuse each
    other's objects. The library TUs (lib_srcs, with lib_cflags from build_cmd:
    the flags without the comparator switches) are the exception: they compile
    under the library's own key, so the --mkl bench, the calibrator built
    without MKL and every gate share one src/core/vfft.c object instead of
    compiling it once per flag set."""
    lib_set = {str(Path(s)) for s in lib_srcs} if lib_cflags is not None else set()
    objdirs = {}

    def objdir_of(flags):
        key = _flags_key([tc['cc']] + flags)
        if key not in objdirs:
            objdirs[key] = HERE / '.obj' / key
            objdirs[key].mkdir(parents=True, exist_ok=True)
        return objdirs[key]

    pairs = []
    for s in base_srcs:
        sp = Path(s)
        fl = lib_cflags if str(sp) in lib_set else cflags
        # Sources CAN share a stem across trees, so disambiguate the object
        # name with a short hash of the full path.
        pairs.append((sp, objdir_of(fl) / f'{sp.stem}-{_flags_key([str(sp)])[:6]}.o', fl))

    stale = [(s, o, fl) for (s, o, fl) in pairs if _is_stale(s, o)]
    if stale:
        print(f'  [driver] compiling {len(stale)} of {len(pairs)} TUs on '
              f'{_jobs()} jobs: {", ".join(s.name for (s, _, _) in stale)}', flush=True)
        t0 = time.time()
        if not _compile_many([_compile_cmd(tc, s, o, fl) for (s, o, fl) in stale],
                             build_env(tc), 'driver'):
            return False
        print(f'  [driver] compiled {len(stale)} in {time.time() - t0:.1f}s')
    else:
        print(f'  [driver] {len(pairs)} TU(s) cached')

    # cflags go on the link line too: that is what the old single-command form
    # did, and it is what carries -fsanitize=address (VFFT_ASAN) through to the
    # link. The compile-only flags among them are inert here.
    link = ([tc.get('link_cc', tc['cc'])] + cflags + [str(o) for (_, o, _) in pairs]
            + ['-o', str(out_bin)] + link_args)
    r = subprocess.run(link, capture_output=True, text=True,
                       encoding='utf-8', errors='replace', env=build_env(tc))
    if r.returncode != 0:
        print(f'  [driver] link FAILED:', file=sys.stderr)
        print(r.stderr[:4000], file=sys.stderr)
        return False
    if r.stderr.strip():
        print('  [driver] link warnings:')
        print('\n'.join(r.stderr.splitlines()[:10]))
    return True


def build_env(tc):
    """Build subprocess env. On Windows + ICX, ensure LIB contains the
    Intel oneAPI runtime library directory so lld-link can find
    libircmt.lib, svml_dispmt.lib, libmmt.lib. setvars.bat normally does
    this; we replicate the minimum needed when called from a plain cmd."""
    env = os.environ.copy()
    # MinGW gcc's subprocesses (cc1, as, collect2) resolve their DLLs through
    # PATH, not through gcc.exe's own directory — invoked from a plain shell
    # without <toolchain>\bin on PATH, EVERY compile dies exit-1 with no
    # message at all (measured 2026-09-03: 988/988 "FAILED" with empty error
    # text). Prepending the compiler's bin dir makes the toolchain
    # self-sufficient regardless of the caller's PATH.
    if tc['is_windows'] and not tc['is_msvc_style']:
        cc_dir = str(Path(tc['cc']).parent)
        if cc_dir and cc_dir != '.':
            env['PATH'] = cc_dir + os.pathsep + env.get('PATH', '')
    if not tc['is_windows'] or not tc['is_icx']:
        return env
    # Build LIB path covering: oneAPI runtime, MSVC, Windows SDK (um + ucrt).
    # setvars.bat / vcvarsall.bat normally set this; we replicate it.
    lib_paths = []

    # oneAPI compiler runtime
    for p in (r'C:\Program Files (x86)\Intel\oneAPI\compiler\2025.3\lib',
              r'C:\Program Files (x86)\Intel\oneAPI\compiler\latest\lib',
              r'C:\Program Files\Intel\oneAPI\compiler\2025.3\lib',
              r'C:\Program Files\Intel\oneAPI\compiler\latest\lib'):
        if Path(p).is_dir():
            lib_paths.append(p)
            break

    # MSVC C runtime — pick the highest-versioned MSVC under VS Community
    msvc_root = Path(r'C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Tools\MSVC')
    if msvc_root.is_dir():
        versions = sorted([d for d in msvc_root.iterdir() if d.is_dir()],
                          reverse=True)
        if versions:
            msvc_lib = versions[0] / 'lib' / 'x64'
            if msvc_lib.is_dir():
                lib_paths.append(str(msvc_lib))

    # Windows SDK (kernel32.lib, uuid.lib, etc.) — pick highest version
    sdk_root = Path(r'C:\Program Files (x86)\Windows Kits\10\Lib')
    if sdk_root.is_dir():
        versions = sorted([d for d in sdk_root.iterdir() if d.is_dir()],
                          reverse=True)
        if versions:
            for sub in ('um', 'ucrt'):
                p = versions[0] / sub / 'x64'
                if p.is_dir():
                    lib_paths.append(str(p))

    if not lib_paths:
        print('  [warn] no system lib dirs found — link may fail')
        return env

    existing = env.get('LIB', '')
    new_lib = ';'.join(lib_paths)
    env['LIB'] = new_lib + (';' + existing if existing else '')
    return env


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--compile', action='store_true',
                    help='Compile only, do not run')
    ap.add_argument('--src', default=str(HERE / 'bench_1d_vs_mkl.c'),
                    help='Source file to build (default: the gauntlet bench). The '
                         'gauntlet sources live beside this script in gauntlet/.')
    ap.add_argument('--mkl', action='store_true',
                    help='Link Intel MKL (LP64 through mkl_rt). Adds -DVFFT_HAS_MKL. '
                         'Requires MKLROOT or the oneAPI default install path.')
    ap.add_argument('--fftw', action='store_true',
                    help='Link FFTW3 (vcpkg double-precision). Adds '
                         '-DVFFT_HAS_FFTW and fftw3.lib.')
    ap.add_argument('--kfr', action='store_true',
                    help='Add the KFR comparator arm (gauntlet/kfr_arm.c, over KFR\'s '
                         'C API). Needs KFR_ROOT pointing at a KFR release package '
                         '(or one in the usual places) and --mkl.')
    ap.add_argument('--vfft', action='store_true',
                    help='Compile src/core/vfft.c alongside the source. Use this '
                         'when the source file uses the public vfft.h API '
                         '(opaque-handle entry points).')
    ap.add_argument('--float', action='store_true',
                    help='Define VFFT_HAS_FLOAT for the driver: the FP32 parts of the tools '
                         'and gates (vfftf.h). Also on with VFFT_FLOAT=1 in the environment.')
    args = ap.parse_args()
    use_float = args.float or VFFT_FLOAT
    if use_float:   # --float switches the library side on too: the FP32 unit and the FP32 codelet folders
        global DAG_FLOAT
        DAG_FLOAT = True

    tc = detect_toolchain()
    print('-' * 60)
    print(' The gauntlet build harness')
    print('-' * 60)
    print(f' Compiler:  {tc["cc"]} ({"MSVC-style" if tc["is_msvc_style"] else "GCC-style"})')
    print(f' Source:    {args.src}')
    print(f' Includes:  {len(build_includes())} dirs')
    if use_float:
        print(' FP32:      VFFT_HAS_FLOAT (the driver)')
    print('-' * 60)

    src = Path(args.src).resolve()
    if not src.exists():
        print(f'[error] source not found: {src}', file=sys.stderr)
        return 1

    stem = src.stem
    out_bin = src.parent / (stem + '.exe' if tc['is_windows'] else stem)
    extra_srcs = []
    if args.vfft:
        extra_srcs.append(DAG_CORE / 'vfft.c')   # canonical src/core/vfft.c (old src/vfft.c retired)
        if DAG_FLOAT:
            extra_srcs.append(DAG_CORE / 'vfftf.c')   # the FP32 unit (vfftf_*)
    print(f'[compile] {tc["cc"]} ... -> {out_bin.name}', flush=True)
    t0 = time.time()

    if tc['is_msvc_style']:
        # MSVC compiles the whole corpus in one cl invocation (no cached lib on
        # that path), so it stays a single command.
        cmd = build_cmd(tc, src, out_bin, mkl=args.mkl, fftw=args.fftw, kfr=args.kfr,
                        extra_srcs=extra_srcs, flt=use_float)
        result = subprocess.run(cmd, capture_output=True,
                                text=True, encoding='utf-8', errors='replace',
                                env=build_env(tc))
        if result.returncode != 0:
            print(f'[compile] FAILED ({time.time()-t0:.1f}s)')
            # Print stderr in full — Intel ICE/include errors get cut off otherwise
            print(result.stderr[:8000])
            return 1
        if result.stderr.strip():
            # Warnings only — show the first few lines so user sees them
            head = '\n'.join(result.stderr.splitlines()[:15])
            if head:
                print(f'[compile] warnings:\n{head}')
    else:
        lib_cflags = []
        cflags, base_srcs, link_args = build_cmd(
            tc, src, out_bin, mkl=args.mkl, fftw=args.fftw, kfr=args.kfr,
            extra_srcs=extra_srcs, split=True, lib_cflags=lib_cflags, flt=use_float)
        # src/core/vfft.c (--vfft) compiles under the library's own key: one object for every tool
        if not build_gcc(tc, out_bin, cflags, base_srcs, link_args,
                         lib_srcs=extra_srcs, lib_cflags=lib_cflags):
            print(f'[compile] FAILED ({time.time()-t0:.1f}s)')
            return 1

    print(f'[compile] OK ({time.time()-t0:.1f}s)')

    if args.compile:
        return 0

    print(f'[run] {out_bin}', flush=True)
    run_env = os.environ.copy()
    if args.fftw:
        _, _, fftw_dll = find_fftw()
        if fftw_dll and fftw_dll.is_dir():
            run_env['PATH'] = str(fftw_dll) + os.pathsep + run_env.get('PATH', '')
    rc = subprocess.run([str(out_bin)], env=run_env).returncode
    print(f'[run] exit code {rc}')
    return rc


if __name__ == '__main__':
    sys.exit(main())
