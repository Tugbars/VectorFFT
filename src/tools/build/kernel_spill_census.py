#!/usr/bin/env python3
"""kernel_spill_census.py -- the stack traffic of the compiler for every generated kernel.

A kernel that needs more vector values at once than the CPU has registers makes the compiler keep some of them in
the stack frame. The header of a kernel file states how many, and the generator cannot know it: it is a property
of the compiled code. This tool measures it. It compiles every kernel file to assembly with the reference compiler
and counts, in each exported function, the instructions that move one of the function's widest vector registers to
the stack frame (stores) and the instructions that read one back (reads, the moves and the operations that take a
stack slot as an operand). It writes the result as the OCaml table that the generator is built with:

    src/dag-fft-compiler/generator/lib/kernel/spill_census_rows.ml

A row is (function, key, stores, reads). The key is the MD5 of the file from its first #include on, with LF line
ends and with the name of the function replaced by "@": the generator computes the same key of the code it emits
(Kernel_header.census_key), so a row never describes code that has changed since, and a kernel that is renamed
after it is emitted keeps its row. A kernel that parks values in an array S[] of its own has the traffic of that array counted too:
in the assembly the two cannot be told apart, and the header says so.

The order of work after a change of the generator that changes kernel code:

    1. regenerate the kernels            (gen_set --root codelets all, f32)
    2. python kernel_spill_census.py --cc <gcc>
    3. build the generator again
    4. regenerate the kernels            (this time only the headers change)

    kernel_spill_census.py --cc GCC [--codelets DIR] [--out FILE] [--cache FILE] [--jobs N] [FILE ...]

  --cc        the compiler; its version is what the headers name ("GCC 16.2 -O3")
  --codelets  the kernel tree (default: src/dag-fft-compiler/codelets of this repository)
  --out       the OCaml file to write (default: the generator's spill_census_rows.ml)
  --cache     a JSON file of earlier results by compiler, options and code: a second run compiles only the kernels
              whose code changed
  --jobs      compiler processes at once (default: all the CPUs)
  FILE        measure these kernel files only and print the rows; nothing is written

The options are those of the library's build for the kernels without the ones that depend on the build machine:
-O3, the vector options of the folder (avx2 or avx512), -fno-fast-math."""
import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.normpath(os.path.join(HERE, "..", "..", ".."))
DEF_CODELETS = os.path.join(REPO, "src", "dag-fft-compiler", "codelets")
DEF_OUT = os.path.join(REPO, "src", "dag-fft-compiler", "generator", "lib", "kernel", "spill_census_rows.ml")

AVX2 = ["-mavx2", "-mfma", "-mno-avx512f"]
AVX512 = ["-mavx512f", "-mavx512dq", "-mfma"]
COMMON = ["-O3", "-fno-fast-math", "-w", "-masm=intel", "-S"]

WIDTH = {"XMMWORD": 128, "YMMWORD": 256, "ZMMWORD": 512}
mem_re = re.compile(r"(XMMWORD|YMMWORD|ZMMWORD) PTR (?:-?\d+)?\[(rsp|rbp)[^\]]*\]")
reg_re = re.compile(r"\b([xyz])mm\d+\b")
# in Intel syntax GCC writes the names in quotes: .globl "name" and "name":
label_re = re.compile(r'^"?([A-Za-z_.$][\w.$]*)"?:')
globl_re = re.compile(r'^\s*\.globl\s+"?([\w.$]+)"?')
frame_re = re.compile(r"^\s*(?:mov\s+rbp,\s*rsp|lea\s+rbp,\s*(?:-?\d+)?\[rsp)")


def code_of(text):
    """The code of a kernel file: from its first #include on, with LF line ends."""
    text = text.replace("\r\n", "\n")
    if text.startswith("#include"):
        return text
    k = text.find("\n#include")
    return text if k < 0 else text[k + 1:]


def flags_for(path):
    p = path.replace("\\", "/")
    return AVX512 if "/avx512" in p else AVX2


def measure_asm(asm):
    """{global function: (stores, reads)} for the widest vector registers of each function."""
    globls = set()
    funcs = {}          # name -> lines
    cur = None
    for line in asm.split("\n"):
        g = globl_re.match(line)
        if g:
            globls.add(g.group(1))
            continue
        m = label_re.match(line)
        if m and not m.group(1).startswith(".L"):
            cur = m.group(1)
            funcs[cur] = []
            continue
        if cur is not None and line.startswith("\t") and not line.lstrip().startswith("."):
            funcs[cur].append(line.strip())
    out = {}
    for name, lines in funcs.items():
        if name not in globls:
            continue
        widest = 0
        for l in lines:
            for r in reg_re.findall(l):
                widest = max(widest, {"x": 128, "y": 256, "z": 512}[r])
        if not widest:
            continue
        framed = any(frame_re.match(l) for l in lines)
        stores = reads = 0
        for l in lines:
            m = mem_re.search(l)
            if not m or WIDTH[m.group(1)] != widest:
                continue
            if m.group(2) == "rbp" and not framed:
                continue          # rbp is a data pointer in this function, not the frame
            op, _, rest = l.partition("\t")
            first = rest.split(",")[0]
            if op.startswith("vmov") and mem_re.search(first):
                stores += 1       # a move whose destination is the stack slot
            else:
                reads += 1        # a move from the slot, or an operation that takes it as an operand
        out[name] = (stores, reads)
    return out


def cc_env(cc):
    """The environment of the compiler: its own folder first on the PATH (a MinGW gcc finds its DLLs there)."""
    env = dict(os.environ)
    d = os.path.dirname(os.path.abspath(cc))
    env["PATH"] = d + os.pathsep + env.get("PATH", "")
    return env


def key_of_function(code, fn):
    """The key of a row: the MD5 of the code with the name of the function masked."""
    return hashlib.md5(code.replace(fn, "@").encode("utf-8")).hexdigest()


def measure_file(cc, path):
    with open(path, encoding="utf-8", errors="replace") as f:
        text = f.read()
    code = code_of(text)
    md5 = hashlib.md5(code.encode("utf-8")).hexdigest()
    fd, tmp = tempfile.mkstemp(suffix=".s")
    os.close(fd)
    try:
        r = subprocess.run([cc] + COMMON + flags_for(path) + ["-o", tmp, path], capture_output=True, text=True,
                           env=cc_env(cc))
        if r.returncode != 0:
            err = (r.stderr.strip().split("\n")[0] if r.stderr.strip() else "exit code %d" % r.returncode)
            return path, md5, None, err[:200]
        with open(tmp, encoding="utf-8", errors="replace") as f:
            asm = f.read()
    finally:
        try:
            os.remove(tmp)
        except OSError:
            pass
    res = {fn: (key_of_function(code, fn), st, rd) for fn, (st, rd) in measure_asm(asm).items()}
    return path, md5, res, ""


def compiler_name(cc):
    v = subprocess.run([cc, "-dumpfullversion"], capture_output=True, text=True, env=cc_env(cc)).stdout.strip()
    major_minor = ".".join(v.split(".")[:2]) if v else "?"
    return "GCC %s -O3" % major_minor, v


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--cc", required=True)
    ap.add_argument("--codelets", default=DEF_CODELETS)
    ap.add_argument("--out", default=DEF_OUT)
    ap.add_argument("--cache", default="")
    ap.add_argument("--jobs", type=int, default=os.cpu_count() or 1)
    ap.add_argument("files", nargs="*")
    a = ap.parse_args()

    name, version = compiler_name(a.cc)
    if a.files:
        files = a.files
    else:
        files = sorted(os.path.join(d, f) for d, _, fs in os.walk(a.codelets) for f in fs if f.endswith(".c"))
    cache = {}
    if a.cache and os.path.exists(a.cache):
        with open(a.cache, encoding="utf-8") as f:
            cache = json.load(f)

    def key_of(path):
        with open(path, encoding="utf-8", errors="replace") as f:
            md5 = hashlib.md5(code_of(f.read()).encode("utf-8")).hexdigest()
        return "%s|%s|%s" % (version, " ".join(flags_for(path)), md5), md5

    rows, todo, failed = [], [], []
    for p in files:
        k, md5 = key_of(p)
        if k in cache:
            rows += [(fn, key, s, r) for fn, (key, s, r) in cache[k].items()]
        else:
            todo.append((p, k))
    with ThreadPoolExecutor(max_workers=max(1, a.jobs)) as ex:
        for (path, md5, res, err), (_, k) in zip(ex.map(lambda t: measure_file(a.cc, t[0]), todo), todo):
            if res is None:
                failed.append((path, err))
                continue
            cache[k] = {fn: list(v) for fn, v in res.items()}
            rows += [(fn, key, s, r) for fn, (key, s, r) in res.items()]
    rows = sorted(set(rows))
    print("%s (%s): %d files, %d compiled now, %d functions, %d failed"
          % (name, version, len(files), len(todo), len(rows), len(failed)))
    for path, err in failed[:10]:
        print("  FAILED %s: %s" % (path, err))
    if a.files:
        for fn, md5, s, r in rows:
            print("  %-44s %s  stores %d  reads %d" % (fn, md5, s, r))
        return 1 if failed else 0
    if a.cache:
        with open(a.cache, "w", encoding="utf-8") as f:
            json.dump(cache, f)
    with open(a.out, "w", encoding="utf-8", newline="\n") as f:
        f.write("(* SPDX-License-Identifier: MIT\n * Copyright (c) 2026 Tuğbars Heptaşkın *)\n")
        f.write("(* Written by src/tools/build/kernel_spill_census.py. Do not edit: run the tool. *)\n")
        f.write("let compiler = %s\n" % json.dumps(name))
        f.write("let rows : (string * string * int * int) list =\n  [")
        f.write("\n  ; ".join('"%s", "%s", %d, %d' % row for row in rows))
        f.write("\n  ]\n")
    print("written: %s" % a.out)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
