# Benchmark scripts

Scripts that run the benchmarks of the repository's front page (`README.md`, "Benchmark
Results") on your own machine, against FFTW or against Intel MKL, and draw the same five
pictures from your numbers:

| Picture | What is measured | File in the run directory |
|---|---|---|
| 1D throughput | the 1D complex transform at every length N from 2 to 4,096 (4,095 lengths), GFLOPS of both libraries | `vectorfft-<cmp>-gflops.svg` |
| 2D speedup matrix | the 2D complex transform on every power-of-two plane up to 4M points (159 planes) | `vectorfft-<cmp>-2d-pow2.svg`, `.png` |
| 2D threaded | the same 159 planes at T threads, the comparator at T threads too, beside the one-thread result; T = the physical cores of your machine's fastest core class | `vectorfft-<cmp>-2d-mt-forest.svg`, `.png` |
| 3D speedup matrices | the 3D complex transform on every power-of-two volume up to 4M points (1,288 volumes) | `vectorfft-<cmp>-3d-pow2.svg`, `.png` |
| Accuracy | the forward 1D transform at every N from 2 to 4,096 against a long-double reference, both libraries | `vectorfft-<cmp>-precision.svg` |

`<cmp>` is `fftw` or `mkl`. The contract is the front page's: complex-to-complex, double
precision, interleaved, natural order, out of place, one transform per call, one thread
(T threads for the third picture). The scripts drive the repository's own test tool, the
gauntlet (`gauntlet/`, described in `gauntlet/README.md`), with the commands the front page
names and `--cmp` added; they change none of its defaults. Everything they produce lands
under `gauntlet/results/`. Nothing is written into the library's shipped wisdom
(`src/wisdom/`) unless you run the gauntlet's `merge` verb yourself.

**For a quick answer**, one command runs the 1D complex transform at every power of two from
2 to 2^23 (23 lengths) against FFTW, in about five minutes, and draws its throughput as
`vectorfft-fftw-pow2-gflops.svg`:

```sh
python benchmark_scripts/scripts/build_tools.py --isa avx512           # once; --isa avx2 on a CPU without AVX-512
python benchmark_scripts/scripts/run_suite.py --cmp fftw --sets pow2   # FFTW; --cmp mkl for MKL
```

It is not one of the five pictures and the full runs never include it.

## Build targets: no Python, no shell

The CMake build has programs that run a comparison with FFTW or Intel MKL by themselves: pick
the target in your editor (in VS Code, the CMake Tools build and launch targets in the status
bar), build it and run it, or from a terminal:

```sh
cmake --build build --target vectorfft_vs_fftw_selected
build/benchmark_scripts/vectorfft_vs_fftw_selected
```

| Target | What it runs | Time |
|---|---|---|
| `vectorfft_vs_fftw_selected`, `vectorfft_vs_mkl_selected` | 18 commonly used transforms: 1D lengths from 1,920 to 4M points, 2D planes from 512 x 512 to 2048 x 2048 and the 1920 x 1080 and 1280 x 720 frames, 3D volumes from 128³ to 256³; the library's estimate plans (`VFFT_FLAG_ESTIMATE`), so nothing is planned by measuring first | about 2 minutes |
| `vectorfft_vs_fftw_selected_planned`, `vectorfft_vs_mkl_selected_planned` | the same 18 transforms with the plans of the library's measuring planner (`VFFT_FLAG_PATIENT`): each transform is planned first into this machine's wisdom folder (`src/wisdom/<CPU>/`), where a transform planned on this machine before is read back at once | 2 minutes, plus the planning of the transforms new to this machine (up to about 20 minutes when all are new) |
| `vectorfft_vs_fftw_pow2`, `vectorfft_vs_mkl_pow2` | the 1D transform at every power of two from 64 to 4,194,304 (17 lengths), the lengths MKL and FFTW are tuned for most; the estimate's plans | about a minute |
| `vectorfft_vs_fftw_pow2_fp32`, `vectorfft_vs_mkl_pow2_fp32` | the same 17 lengths in single precision (FP32), with the planner's plans (the FP32 library has no estimate); built with `-DVFFT_ENABLE_FLOAT=ON` | a minute, plus the planning of lengths new to this machine (about 7 minutes when all are new) |

Every program takes the same options:

| Option | What it does |
|---|---|
| `--cells LIST` | your own transforms instead of the program's, separated by commas: `N` (1D), `N1xN2` (2D, N1 rows of N2 points), `N1xN2xN3` (3D); the FP32 program takes 1D powers of two up to 16,777,216 |
| `--avx2`, `--avx512` | the instruction set; by default AVX-512 when the CPU runs it, else AVX2 |
| `--out DIR` | where the run directory is made (default: `vectorfft_results/` in the current directory) |
| `--inplace` | every transform in place, on both libraries: one buffer, the input overwritten by the output (VectorFFT `VFFT_PLACEMENT_IN`, MKL `DFTI_INPLACE`, FFTW with the input and output the same array); the run directory's name ends in `_inplace` |
| `--check-only` | plans and checks the transforms and shows the bench's commands, times nothing |

A program checks the CPU before anything else: VectorFFT needs an x86-64 CPU with AVX2 and
FMA (Intel from Haswell, 2013; AMD from Zen, 2017), and the program says so on an older one.
The library is compiled for one instruction set per build, so the AVX-512 and AVX2 versions
are two builds: on a CPU that runs AVX-512, CMake makes the second one too, in a folder named
for it inside the build folder, `build/avx2/` beside an AVX-512 build
(`-DVFFT_BENCH_BOTH_ISAS=AUTO`, the default; `ON` makes it on any CPU, `OFF` never, to save the
build time).

Each program times through the gauntlet's own bench (`gauntlet/bench_1d_vs_mkl`), as
`gauntlet/gauntlet.py` does: one process per transform and engine order, the timed thread
pinned to one core at high priority, paced, a control transform before and after. Building
the target builds the bench. FFTW is loaded when the program runs: the repository's own
FFTW 3.3.10 on Windows (`gauntlet/fftw/`: `libfftw3-3.dll`, and `libfftw3f-3.dll` for single
precision, with their license), the system's `libfftw3` / `libfftw3f` elsewhere. FFTW measures
its own plans the first time (`FFTW_MEASURE`) and keeps them in `vectorfft_results/fftw.wis`
(`fftwf.wis` for single precision), so the first run against FFTW takes longer than the next ones.
The MKL programs need Intel MKL where CMake finds it (`MKLROOT`); without MKL they are not
configured. A program prints a table, the comparator's time over VectorFFT's for each
transform (the worse of the two engine orders), and writes it with the bench's own rows to a
run directory under `vectorfft_results/`. Only the planned programs write into
`src/wisdom/`: the plans they measure, as the library itself does.

## The download: no compiler at all

The GitHub release **benchmarks** holds the programs ready to run, rebuilt from `main` on every
push by GitHub Actions (`.github/workflows/benchmark-programs.yml`); its link never changes.
A pushed version tag (`v*`) gets its own release the same way. Each release has
`vectorfft-benchmarks-windows-x64.zip` and `vectorfft-benchmarks-linux-x64.tar.gz`, with
their SHA-256 on the release page and in a `.sha256` file beside each.

Unpack it and start a test with one click: one file per program, `run_selected`, `run_pow2`,
`run_selected_planned` and `run_pow2_fp32`, a `.bat` to double-click on Windows and a `.sh` to
run on Linux (`./run_selected.sh`, with FFTW installed: `libfftw3-3` and `libfftw3-single3` on
Debian and Ubuntu); options given to the file go to the program. Inside are the FFTW programs above,
built for any x86-64 CPU with AVX2 (an AVX2 and an AVX-512 version; the program picks one by
the CPU), FFTW's DLLs on Windows with their license, the repository's wisdom (`src/wisdom/`,
so a known CPU plans at once), a `README.txt` for the user and a `BUILD.txt` with the source
commit and every file's SHA-256. The MKL programs are not in it: every program runs one bench,
and a bench linked to MKL does not start on a machine without MKL, so the download is built
without MKL; the comparison with MKL is built from source as above.

To make the package yourself, from a build of this repository for other machines with both
instruction sets and without MKL:

```sh
cmake -B build -DVFFT_NATIVE=OFF -DVFFT_ISA=avx2 -DVFFT_BENCH_BOTH_ISAS=ON -DVFFT_ENABLE_FLOAT=ON
cmake --build build --target vectorfft_vs_fftw_selected vectorfft_vs_fftw_selected_planned vectorfft_vs_fftw_pow2 vectorfft_vs_fftw_pow2_fp32
python benchmark_scripts/scripts/package_release.py --build build
```

## What you need

| You need | Notes |
|---|---|
| an x86-64 CPU with AVX-512 | the default build is the AVX-512 tree; on a CPU with AVX2 and FMA only, build with `--isa avx2` (below) |
| GCC or Clang | on Windows the MinGW-w64 build of GCC: the WinLibs UCRT build, or MSYS2's UCRT64 environment (`pacman -S mingw-w64-ucrt-x86_64-gcc`); Microsoft's compilers (`cl`, `clang-cl`) are not supported. The build looks in the usual MinGW-w64 and MSYS2 folders; `--cc` names another compiler |
| Python 3 | with `matplotlib` for the pictures (`pip install matplotlib`) |
| FFTW 3 as a shared library | for `--cmp fftw`. On Windows it comes with the repository (`gauntlet/fftw/libfftw3-3.dll`); on Linux the distribution's `libfftw3`; see "Which FFTW" |
| Intel oneMKL | optional, for `--cmp mkl`: an Intel oneAPI installation, found through `MKLROOT` or the default install path (`C:\Program Files (x86)\Intel\oneAPI\mkl\latest` on Windows) |
| Git | to get the sources: `git clone https://github.com/Tugbars/VectorFFT.git` |

CMake is not needed for this path: the tools are built by `gauntlet/build.py` with the
compiler alone. (The CMake target `vfft-gauntlet` builds the same binaries, see
`gauntlet/README.md`; the scripts here expect the ones `build_tools.py` builds.) The commands
below run from the repository's root in any shell (PowerShell, cmd, bash); where Python 3 is
named `python3`, as on most Linux systems, type that instead of `python`.

## Which FFTW

The bench loads the FFTW shared library at run time and calls it through that file: the
FFTW you measure is the file that was loaded. When it binds, the bench reads FFTW's own
version string, which names the SIMD code paths the library was built with, for example
`fftw-3.3.10-sse2-avx-avx2-avx2_128-avx512`; `build_tools.py` and `SUMMARY.md` show the same string,
so you know what you compared against. FFTW's plans are made with `FFTW_MEASURE`, and each
run keeps its own FFTW wisdom file (`fftw.wis` in the run directory), so a problem is
planned once per run.

- **Windows:** FFTW comes with the repository, at `gauntlet/fftw/libfftw3-3.dll` (FFTW
  3.3.10 with its SSE2, AVX, AVX2 and AVX-512 code paths, chosen at run time by FFTW's own
  CPU check, and with the threads API in the same library; its licence and a README are
  beside it). Nothing extra is needed for any of the five pictures, the threaded set and an
  AVX-512 comparison on a Zen 4 included. The scripts use it unless you name another.
- **Linux:** the distribution's `libfftw3` serves the one-thread pictures (`apt install
  libfftw3-3`, or your distribution's equivalent). Distributions ship the threads API in a
  separate `libfftw3_threads.so`, which the bench does not load: it needs the threads API in
  the one library it loads. So the threaded set on Linux needs an FFTW built from the
  source at fftw.org with the threads API combined in:

  ```sh
  ./configure --enable-shared --enable-sse2 --enable-avx --enable-avx2 --enable-avx512 --enable-threads --with-combined-threads
  make -j
  ```

  or with CMake:

  ```sh
  cmake -S fftw-3.3.10 -B fftw-build -DBUILD_SHARED_LIBS=ON -DENABLE_SSE2=ON -DENABLE_AVX=ON -DENABLE_AVX2=ON -DENABLE_AVX512=ON -DENABLE_THREADS=ON -DWITH_COMBINED_THREADS=ON
  cmake --build fftw-build --config Release
  ```

  Leave out `--enable-avx512` / `-DENABLE_AVX512=ON` on a CPU without AVX-512.
- **An FFTW of your own**, on either system: give its path (a `.dll` or `.so`) to
  `build_tools.py --fftw-dll`, which records it for every run, or to `run_suite.py
  --fftw-dll` for one run.

### If FFTW is not installed

With `fftw` as the comparator, `run_suite.py` looks for the library before anything runs,
in this order: `--fftw-dll`, the path `build_tools.py` recorded, the environment variable
`VFFT_FFTW_DLL`, then on Windows the FFTW shipped with the repository and after it vcpkg's
`fftw3.dll`, on Linux the distribution's `libfftw3.so.3`; it loads the first one found and
reads its version. When none is found, or the file does not load, it stops with exit code 2
and says how to point at one and how to get one: on Linux the distribution's package, on
Windows a checkout with `gauntlet/fftw/` or `vcpkg install fftw3:x64-windows` (a serial
AVX2 build), and the source build above. When the library has no threads API and the
threaded set was asked for, it refuses that set up front, the same way. `build_tools.py`
makes the same check of a library named with `--fftw-dll`, and without one prints which
library a run will use. With `mkl` none of this runs.

## The two commands

### 1. Build the tools

```sh
python benchmark_scripts/scripts/build_tools.py --isa avx512                    # the AVX-512 tree, on a CPU with AVX-512; Windows: the FFTW in gauntlet/fftw/ is used
python benchmark_scripts/scripts/build_tools.py --isa avx2                      # the AVX2 tree, on a CPU without AVX-512
python benchmark_scripts/scripts/build_tools.py --isa avx512 --fftw-dll <path>  # Linux, or an FFTW of your own
```

Its options:

| Option | Meaning |
|---|---|
| `--isa avx2` or `--isa avx512` | which of the library's two codelet trees to compile (default `avx512`; see "AVX-512" below) |
| `--mkl` / `--no-mkl` | build the MKL arm in, or leave it out; by default it is in when MKL is found |
| `--fftw-dll PATH` | the FFTW shared library for `--cmp fftw` runs, recorded for `run_suite.py` |
| `--cc NAME` | the compiler (default `gcc`) |

It builds the gauntlet's three tools (the bench `bench_1d_vs_mkl`, the calibrator
`recal_1d_probe` and the verify probe `k1_fwd_ref_probe`) through `gauntlet/build.py`, one
after the other, and prints each build's result line. The first build compiles the
library's codelets (about 1,600 files) once; that takes a few minutes, and later builds
reuse them until a codelet or the ISA changes. The binaries land in `gauntlet/`. What was
chosen (the ISA, whether MKL is in, the FFTW path and its version string, the compiler) is
recorded in `benchmark_scripts/scripts/.config.json`, which `run_suite.py` reads; the file is per
machine and not tracked by git. Run it again with the other `--isa` to switch trees: the
record changes with it.

### 2. Run the benchmarks

One command per picture, and one for all five:

```sh
python benchmark_scripts/scripts/run_suite.py --cmp fftw --sets pow2          # the quick check: 1D, every power of two to 2^23, minutes
python benchmark_scripts/scripts/run_suite.py --cmp fftw --yes                # all five pictures, one after the other
python benchmark_scripts/scripts/run_suite.py --cmp fftw --sets 1d --yes      # the 1D picture
python benchmark_scripts/scripts/run_suite.py --cmp fftw --sets accuracy      # the accuracy picture (after the 1d set, or on its own)
python benchmark_scripts/scripts/run_suite.py --cmp fftw --sets 2d --yes      # the 2D picture
python benchmark_scripts/scripts/run_suite.py --cmp fftw --sets 2d-mt --yes   # the 2D picture threaded (needs the 2d set's run)
python benchmark_scripts/scripts/run_suite.py --cmp fftw --sets 3d --yes      # the 3D picture
python benchmark_scripts/scripts/run_suite.py --cmp mkl --sets 2d --yes       # the same against MKL
```

On Windows each of these is also one double-click, in `benchmark_scripts/scripts/`:
`build_and_run_pow2.bat`, `build_and_run_1d.bat`, `build_and_run_accuracy.bat`,
`build_and_run_2d.bat`, `build_and_run_2d_mt.bat`, `build_and_run_3d.bat` and
`build_and_run_all.bat`. Each finds Python and GCC, builds the tools for this computer's CPU
(the AVX-512 version when the CPU runs it, else the AVX2 one), then runs its set against FFTW
and draws the picture; options given to it go to `run_suite.py` (`build_and_run_2d.bat --cmp mkl`
compares with MKL). `build_and_run_pow2_fp32.bat` builds the single-precision program with CMake
and runs it.

The threaded picture runs at as many threads as your machine has physical cores in its
fastest core class, read from the operating system and printed when the script starts: the
front page's own picture used 8 threads on an Intel Core i9-14900KF with 8 P-cores; on a
six-core Zen 4 the script uses 6. `--threads N` sets another count.

`run_suite.py`'s options:

| Option | Meaning |
|---|---|
| `--cmp fftw` or `--cmp mkl` | the comparator (required) |
| `--sets 1d,accuracy,2d,2d-mt,3d` | which sets to run (default all five); they run in this order whatever order you list them. `pow2`, the quick check, runs only when named |
| `--threads N` | the thread count of the `2d-mt` set (default: the physical cores of the fastest core class) |
| `--name-prefix NAME` | the run directories' prefix (default `<cmp>_<isa>_<date>`, e.g. `fftw_avx512_2026-10-19`) |
| `--fftw-dll PATH` | the FFTW library, when it is not the one `build_tools.py` recorded |
| `--yes` | answer the gauntlet's duration prompt in advance (a set estimated at more than 30 minutes asks) |
| `--plots-only` | draw the pictures and write the summaries from runs already finished; nothing runs |
| `--inplace` | every set in place, on both libraries (the gauntlet's `--inplace`: one buffer, the input overwritten); the run directories and their files end in `_ip`, so they sit beside the out-of-place runs of the same prefix |

Each set is one gauntlet command, then the plot script of that picture, drawn into the run
directory, then the summary. The gauntlet's output streams through as it runs; the first
failure stops the suite with the failing command printed, and the finished sets stay. A
stopped gauntlet run resumes where it left off when the same command runs again
(`gauntlet/README.md`), so running the same command again with the same `--name-prefix`
continues it; the prefix defaults to the day's date, so a run continued on another day
needs the prefix named. The `2d-mt` set draws the threaded run beside the one-thread `2d`
run, so it needs the `2d` run of the same prefix: the `2d` set first, or all five in one run.

## What lands where

One run directory per set under `gauntlet/results/`, the `1d` and `accuracy` sets sharing
one (the accuracy check reuses the 1D run's wisdom):

```
gauntlet/results/fftw_avx512_2026-10-19_1d/
    cells.txt                   the cells of the run
    store/                      the run's own copy of the wisdom: what the planner replayed, raced and banked for these cells
    calibrate_fftw.log          per cell: raced, replayed or refused, and the route
    gauntlet_fftw.csv           the measurement, one row per cell and engine order (the columns keep the names mkl_ns and ratio_vs_mkl whatever the comparator)
    control_fftw.csv            the control cell, re-timed every 100 cells, so drift shows
    report_fftw.md              the gauntlet's report: every cell, then the tables by route, size and family
    fftw.wis                    FFTW's wisdom for the run
    verify_fftw.csv             the accuracy record, one row per cell and library
    vectorfft-fftw-gflops.svg   the pictures
    vectorfft-fftw-precision.svg
    SUMMARY.md                  the machine, the comparator and its version string, the commands, the pictures, the report
gauntlet/results/fftw_avx512_2026-10-19_2d/        gauntlet_2d_fftw.csv, report_2d_fftw.md, vectorfft-fftw-2d-pow2.svg and .png, SUMMARY.md
gauntlet/results/fftw_avx512_2026-10-19_2d_mt6/    gauntlet_2d_mt6_fftw.csv, report_2d_mt6_fftw.md, vectorfft-fftw-2d-mt-forest.svg and .png, SUMMARY.md   (mt<T>: the thread count)
gauntlet/results/fftw_avx512_2026-10-19_3d/        gauntlet_3d_fftw.csv, report_3d_fftw.md, vectorfft-fftw-3d-pow2.svg and .png, SUMMARY.md
gauntlet/results/fftw_avx512_2026-10-19_pow2/      gauntlet_fftw.csv, report_fftw.md, vectorfft-fftw-pow2-gflops.svg, SUMMARY.md   (the quick check)
```

With `--cmp mkl` the files carry no `_fftw`: `gauntlet.csv`, `report.md`, `gauntlet_2d.csv`
and so on. The front page's own figures in `src/tools/plots/` are never touched. The run
directories are yours to keep, send or delete; the repository tracks the csv and reports of
the runs its documents cite, and yours only if you add them (their wisdom and logs are
ignored by git either way).

## How long it takes

Before each set `run_suite.py` prints the gauntlet's own estimate for the set's cells. The
estimate is the gauntlet's model from an Intel Core i9-14900KF and assumes every cell's plan
is replayed from the shipped wisdom. By that model:

| Set | Cells | Estimate |
|---|---|---|
| `1d` | 4,095 lengths | about 2.5 hours (calibrate 55 min, bench 100 min) |
| `accuracy` | 4,095 lengths | a few minutes (no estimate is printed) |
| `2d` | 159 planes | about 10 minutes |
| `2d-mt` | 159 planes | about 10 minutes |
| `3d` | 1,288 volumes | about 2.5 hours (calibrate 60 min, bench 90 min) |
| `pow2` (the quick check) | 23 lengths, 2 to 2^23 | about 5 minutes (calibrate 1 min, bench 3 min) |

The 1D sweep and the 3D grid take hours each; the whole suite is most of a day. On a CPU
the shipped wisdom has not seen, a cell is raced at create instead of replayed and
calibration takes longer than the estimate; the run's calibrate log says per cell which
happened. Leave the machine alone while a set runs: the bench pins itself to one core and
re-times a control cell every 100 cells so that drift shows in `control*.csv`, but it cannot
undo a busy machine.

## AVX-512

The library has two codelet trees, one per instruction set, and a build compiles one of
them (`--isa`). The interleaved library's AVX-512 tree holds 884 kernels against 982 for
AVX2, and every complex and real transform tested on it is served and correct (checked under
Intel's Software Development Emulator, which runs AVX-512 code on any CPU). What AVX-512
lacks are engines that AVX2 races beside others: the real pair and real rows engines
(`real/pair`, `real/rows` under `src/dag-fft-compiler/codelets/zil/avx2/`), the half-store
column kernels (`shared/col/half`), and 4 of the 39 ZTT kernels (the radix-4 `t0tp` and `tld`
forms: on AVX-512 the ZTT route starts at N = 64, and N = 16 and 32 are served by the other
routes); the threaded real ZTT engine is not used at AVX-512's eight lanes either. The
library never falls back from AVX-512 to AVX2 for a kernel it lacks: the planner races the
routes that exist. The AVX-512 tree has not been timed on AVX-512 hardware yet; these
scripts are how that is done. The release will ship both ISAs.

`build_tools.py --isa avx512` builds the AVX-512 tree; measure it on a CPU that has AVX-512,
against an FFTW with its AVX-512 code paths: on Windows the one in `gauntlet/fftw/`, on Linux
a build from source (above); `build_tools.py` prints what the
FFTW file was built with, and `SUMMARY.md` records both.

On an AMD part such as Zen 4, the library reads the topology from the operating system
(physical cores, SMT siblings, core classes) as it does on Intel: every core counts as a
P-core, the thread pool pins one worker per physical core, and the measurement pins the
caller to one core and holds its SMT sibling the same way as on Intel.

## Files

- `scripts/build_and_run_<set>.bat` -- Windows, one double-click per set (`pow2`, `1d`, `accuracy`, `2d`, `2d_mt`, `3d`, `all`): the tools built for this CPU, then the set run; `scripts/build_and_run_pow2_fp32.bat` -- the FP32 program built with CMake and run
- `scripts/estimate_pow2.py` -- the library against itself, not a comparator: the estimate plan (`VFFT_FLAG_ESTIMATE`, nothing measured) against the planner's plan, 1D c2c at every power of two from 64 to 2^23, 29 power-of-two planes and 21 power-of-two volumes, one thread; `--real` instead times the real transforms, R2C and C2R on 26 planes and 19 volumes, and checks each estimate plan against a long-double DFT; builds `src/estimate/estimate_race.c`, `estimate_race_nd.c` and `estimate_race_real.c` as needed (AVX-512 by default, `--isa avx2`), copies this CPU's wisdom folder into the run directory, banks any missing planner row there first, then times; `SUMMARY.md` gives each cell's E/B (below 1: the estimate is faster) and lists any estimate the library refused; `--inplace` times both plans in place. Windows only; `--help` for the options
- `scripts/build_tools.py` -- builds the three tools through `gauntlet/build.py` and records `scripts/.config.json`
- `scripts/run_suite.py` -- runs the sets through `gauntlet/gauntlet.py`, draws the pictures with `src/tools/plots/gen_gflops.py`, `gen_2d_pow2.py`, `gen_forest_2d_mt.py`, `gen_3d_pow2.py` and `gen_precision.py`, and writes `SUMMARY.md`
- `scripts/.config.json` -- the record of the last build (per machine, not tracked)
- `release/` -- what the download holds beside the programs: one file per program to start it, `run_<test>.bat` (Windows) and `run_<test>.sh` (Linux), and `README.txt`; `scripts/package_release.py` -- makes the download (above)
- `CMakeLists.txt` and `vectorfft_vs_*.c` -- the build targets above, one file per program; `vectorfft_launcher.h` -- what a program does first (the CPU check, the instruction set, the options) and the programs' transforms; `vectorfft_bench.h`, `vectorfft_bench_worker.c` -- the work, one build per instruction set (the plans, their checks, the bench runs, the table)
