# ============================================================================
# VectorFFT — the library, the examples and the gauntlet
#
#   - VectorFFT::vfft  : the library, ONE static archive (libvfft.a): the dag SIMD
#     codelets (codelets/split/<family>/<isa>/*.c and codelets/zil/<isa>/<folder>/*.c,
#     an OBJECT library compiled once) plus
#     the header-only core (src/core/, bare cross-includes -> recursive -I walk)
#     compiled through its one .c, src/core/vfft.c. Consumers get include/ only.
#   - how-to-use/examples/ (VFFT_BUILD_EXAMPLES) and the gauntlet's tools, gauntlet/
#     (VFFT_BUILD_GAUNTLET), with Intel MKL as the gauntlet's OPTIONAL comparator.
#   Built as a subproject (add_subdirectory, FetchContent) it is the library alone:
#   no gauntlet, no examples, no MKL search, no install rules, no build type set.
#   The DFTI interface (src/shims/dfti/) ships as source files: a program
#   compiles vfft_dfti.c (DFTI) and vfft_tt.c (the Trigonometric Transforms)
#   with its own files and puts src/shims/dfti/ ahead of MKL's include folder
#   (src/shims/dfti/mkl_dfti.h, src/shims/dfti/mkl_trig_transforms.h).
#
# Configure, build, install (how-to-use/):
#   cmake -S . -B build -G Ninja -DCMAKE_C_COMPILER=gcc -DCMAKE_INSTALL_PREFIX=<prefix>
#   cmake --build build
#   cmake --install build
#   (-DVFFT_NATIVE=OFF for programs that run on other machines: -march=native is the default)
#   (-DVFFT_BUILD_FRONT=ON for the ready-built set: libvfft in front of libvfft_avx2 and libvfft_avx512)
# The gauntlet: cmake --build build --target vfft-gauntlet (gauntlet/README.md).
# Run (Windows): for mingw, put libwinpthread-1.dll on PATH (or link with -static);
#   for the gauntlet's MKL arm, MKL's bin (mkl_rt*.dll) as well.
#
# Toolchains: GCC and Clang (GNU-style front ends; icx in its gcc driver mode too).
#   The MSVC-style branch below is kept for the gauntlet; MSVC is not supported.
# ISA: -DVFFT_ISA=auto|avx2|avx512 (default auto: this machine's, printed at configure;
#   avx2 with -DVFFT_NATIVE=OFF). -DVFFT_NATIVE=ON|OFF.
# ============================================================================
cmake_minimum_required(VERSION 3.18)
# A parent's ORDINARY variable (set(VFFT_WISDOM ...) before add_subdirectory) is
# honoured on the first configure too: without CMP0126 NEW, set(CACHE) below would
# drop it until the second. CMake 3.21+ knows the policy; older ones keep the old way.
if(POLICY CMP0126)
    cmake_policy(SET CMP0126 NEW)
endif()
project(VectorFFT_dag VERSION 0.98.0 LANGUAGES C)   # the library's VFFT_VERSION_STRING (src/core/common/support/env.h)
# The number in the shared library's file name: the releases that a compiled program runs on without being
# compiled again. From 1.0 on that is every release of one major version (libvfft.so.1, libvfft-1.dll). Before
# 1.0 no two releases are promised to fit, so each minor version has a number of its own on Linux
# (libvfft.so.0.98), and the Windows file carries none.
if(PROJECT_VERSION_MAJOR GREATER 0)
    set(VFFT_ABI_VERSION "${PROJECT_VERSION_MAJOR}")
else()
    set(VFFT_ABI_VERSION "${PROJECT_VERSION_MAJOR}.${PROJECT_VERSION_MINOR}")
endif()

# ── Top level or a subproject (PROJECT_IS_TOP_LEVEL needs CMake 3.21) ────────
if(CMAKE_SOURCE_DIR STREQUAL PROJECT_SOURCE_DIR)
    set(VFFT_IS_TOP_LEVEL ON)
else()
    set(VFFT_IS_TOP_LEVEL OFF)
endif()
option(VFFT_BUILD_GAUNTLET "Build the gauntlet's tools (gauntlet/), MKL discovery included" ${VFFT_IS_TOP_LEVEL})
option(VFFT_BUILD_EXAMPLES "Build the examples (how-to-use/examples/)" ${VFFT_IS_TOP_LEVEL})
option(VFFT_INSTALL        "Install rules, the CMake package and the pkg-config file" ${VFFT_IS_TOP_LEVEL})
option(VFFT_NATIVE         "Compile for this machine's CPU (-march=native): the binaries may not run on another" ON)
# THE FP32 LIBRARY (2026-11-10, owner: FP64 by default, full features at FP64): the core compiled a second
# time for float (src/core/vfftf.c, include/vfftf.h: C2C interleaved of rank 1 to 7) with its own
# kernels (codelets/zil/<isa>_f32/...) and ZTURN-T drivers. Off by default: it adds a second core
# translation unit and the FP32 corpus to the build.
option(VFFT_ENABLE_FLOAT   "Also build the FP32 library (vfftf_*, include/vfftf.h): C2C of rank 1 to 7" OFF)
# THE SHARED LIBRARY (owner 2026-11-14): libvfft.so on Linux, libvfft.dll with its import library libvfft.dll.a
# on Windows, in place of the static archive: one kind per build. It exports the functions of the public headers
# alone (VFFT_API, include/vfft.h). Off by default.
option(VFFT_BUILD_SHARED   "Build VectorFFT::vfft as a shared library (libvfft.so, libvfft.dll) in place of libvfft.a" OFF)
# THE READY-BUILT SET (owner 2026-11-15): three shared libraries that run on any CPU with AVX2 and FMA. A program
# links libvfft (src/front/vfft_front.c: no transform code, plain x86-64); on its first call it loads
# libvfft_avx512 or libvfft_avx2 from its own folder, by what the CPU runs (the environment variable VFFT_ISA
# names one instead). This build makes the library of VFFT_ISA; a second build, in <build>/front_<isa>, makes
# the other. The front passes on every function of vfft.h and vfft_diagnostics.h, and with VFFT_ENABLE_FLOAT
# those of vfftf.h. It implies VFFT_BUILD_SHARED=ON and VFFT_NATIVE=OFF. Off by default.
option(VFFT_BUILD_FRONT    "Build the ready-built set: libvfft (the front) with libvfft_avx2 and libvfft_avx512 behind it" OFF)
option(VFFT_FRONT_SUBBUILD "internal: this build is the second instruction set's library of a VFFT_BUILD_FRONT build" OFF)
mark_as_advanced(VFFT_FRONT_SUBBUILD)
if(VFFT_BUILD_FRONT)
    set(VFFT_BUILD_SHARED ON)
    set(VFFT_NATIVE OFF)
endif()

# A subproject never sets its parent's (cache-wide) build type.
if(VFFT_IS_TOP_LEVEL AND NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

include(GNUInstallDirs)

# glibc's extensions that the core and the tools use (CPU_SETSIZE, PTHREAD_RECURSIVE_MUTEX_INITIALIZER_NP,
# RTLD_DEEPBIND) are declared only under _GNU_SOURCE, defined before the first system header; a source file
# cannot promise that order, so every target in this tree gets it (the gauntlet and the benchmark programs too).
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    add_compile_definitions(_GNU_SOURCE)
endif()

set(VFFT_ISA "auto" CACHE STRING "Codelet ISA (auto/avx2/avx512): auto = this machine's")

# ── Front-end classification ────────────────────────────────────────────────
# MSVC is true for cl, clang-cl and icx-cl (MSVC-ABI drivers). Everything else
# (gcc, clang, icx gcc-driver) is GNU-style. ICX = IntelLLVM either way.
set(VFFT_MSVC_STYLE ${MSVC})
set(VFFT_IS_ICX FALSE)
if(CMAKE_C_COMPILER_ID STREQUAL "IntelLLVM" OR CMAKE_C_COMPILER_ID STREQUAL "Intel")
    set(VFFT_IS_ICX TRUE)
endif()
# Microsoft's own compiler (cl) cannot build the library: stop here, before a long build fails on it. A plain
# `cmake -S . -B build` on Windows picks it when Visual Studio is installed.
if(CMAKE_C_COMPILER_ID STREQUAL "MSVC")
    message(FATAL_ERROR "VectorFFT is built with GCC or Clang; Microsoft's C compiler (cl, ${CMAKE_C_COMPILER}) is not "
                        "supported. On Windows, use MinGW-w64 GCC with Ninja: delete this build folder, then run "
                        "cmake -S . -B build -G Ninja -DCMAKE_C_COMPILER=gcc")
endif()

# ── Tree layout (mirrors build.py's DAG/DAG_CORE/DAG_GEN) ───────────────────
# PROJECT_SOURCE_DIR, never CMAKE_SOURCE_DIR: under add_subdirectory/FetchContent
# CMAKE_SOURCE_DIR is the consumer's tree.
set(DAG          "${PROJECT_SOURCE_DIR}/src/dag-fft-compiler")
set(DAG_CORE     "${PROJECT_SOURCE_DIR}/src/core")
set(DAG_GEN      "${DAG}/generator/generated")
set(VFFT_WISDOM  "${PROJECT_SOURCE_DIR}/src/wisdom" CACHE PATH
    "The build tree's wisdom store root, one folder per CPU: the gauntlet's tools serve from and save into this CPU's folder under it, and so does VectorFFT::vfft when VFFT_INSTALL is OFF (an installed library uses its installed store)")
if(VFFT_WISDOM STREQUAL "")
    message(FATAL_ERROR "VFFT_WISDOM is empty: name a directory. An empty root would compile the current drive's root as the store.")
endif()
# Forward slashes: the path becomes a C string, where a backslash starts an escape
# (a :STRING value or a parent's variable keeps its backslashes; a PATH value does not).
file(TO_CMAKE_PATH "${VFFT_WISDOM}" VFFT_WISDOM)

# A path compiled into a library as a C string (VFFT_WISDOM_DIR_DEFAULT,
# VFFT_FROZEN_WISDOM_DIR) is opened as it stands: it must be absolute, or each
# program would resolve it against its own working directory. On Windows the store
# is opened with the ANSI file calls, which do not find a path outside ASCII.
function(vfft_check_compiled_path _path)
    if(NOT IS_ABSOLUTE "${_path}")
        message(FATAL_ERROR "'${_path}' would be compiled into the library as a store or bundle directory, and it is "
                            "not absolute: every program would resolve it against its own working directory. Name an "
                            "absolute directory (VFFT_WISDOM, CMAKE_INSTALL_PREFIX).")
    endif()
    if(WIN32 AND _path MATCHES "[^ -~]")
        message(WARNING "'${_path}' (compiled into the library as a store or bundle directory) holds a character "
                        "outside ASCII: the library opens it with the Windows ANSI file calls, which do not find it, "
                        "so its programs neither read nor save wisdom there. Use an ASCII path.")
    endif()
endfunction()

# The gauntlet's store: the clone's, as build.py compiles it (the frozen bundle of the
# stride engine went with it, 2026-11-06).
set(VFFT_WISDOM_DEFS
    "VFFT_WISDOM_DIR_DEFAULT=\"${VFFT_WISDOM}\"")
# The build stamp of banked wisdom rows, bld=<version>-<commit> (src/core/vfft.c):
# the last commit that touched the library's sources, -dirty when they carry
# uncommitted changes. Read at CONFIGURE time; without git the library stamps
# its version alone.
set(VFFT_STAMP_DEFS)
find_package(Git QUIET)
if(GIT_FOUND)
    execute_process(COMMAND "${GIT_EXECUTABLE}" log -1 --format=%h --abbrev=8 -- src/core include
                    WORKING_DIRECTORY "${PROJECT_SOURCE_DIR}" OUTPUT_VARIABLE VFFT_BUILD_COMMIT
                    OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
    execute_process(COMMAND "${GIT_EXECUTABLE}" status --porcelain -- src/core include
                    WORKING_DIRECTORY "${PROJECT_SOURCE_DIR}" OUTPUT_VARIABLE VFFT_BUILD_DIRTY
                    OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
    if(VFFT_BUILD_COMMIT)
        if(VFFT_BUILD_DIRTY)
            string(APPEND VFFT_BUILD_COMMIT "-dirty")
        endif()
        list(APPEND VFFT_STAMP_DEFS "VFFT_BUILD_COMMIT=\"${VFFT_BUILD_COMMIT}\"")
    endif()
endif()
list(APPEND VFFT_WISDOM_DEFS ${VFFT_STAMP_DEFS})
set(DAG_JIT      "${DAG}/jit")
set(DAG_CODELETS "${DAG}/codelets")

# Resolve VFFT_ISA to a CONCRETE codelet ISA. Codelets are pre-generated per ISA
# (codelets/split/*/avx2, codelets/split/*/avx512, codelets/zil/<isa>) — there is no "auto" tree.
#   - explicit avx2 / avx512  -> trust the user.
#   - auto (the default) -> DETECT the host: pick avx512 only if the avx512 codelets
#     exist AND this CPU actually runs AVX-512. Else avx2.
#     With VFFT_NATIVE=OFF (binaries for other machines) auto is avx2: such a build
#     needs a CPU with AVX2 and FMA only, whatever CPU built it.
# What this CPU runs is tested whenever the build is not a cross-compile:
# check_c_source_runs compiles an _mm512 op and executes it (it SIGILLs / returns
# non-zero on a CPU without AVX-512). auto picks from it, the summary at the end
# reports it, and an explicit avx512 build on a CPU without AVX-512 is warned.
set(VFFT_HOST_AVX512 "not tested (cross-compiling)")
if(NOT CMAKE_CROSSCOMPILING)
    if(VFFT_MSVC_STYLE)
        set(_av512_flag "/arch:AVX512")
    else()
        set(_av512_flag "-mavx512f -mavx512dq -mfma")
    endif()
    include(CheckCSourceRuns)
    set(CMAKE_REQUIRED_FLAGS "${_av512_flag}")
    set(CMAKE_REQUIRED_QUIET ON)
    check_c_source_runs([==[
#include <immintrin.h>
int main(void)
{
    volatile double in = 1.0;
    double out[8];
    _mm512_storeu_pd(out, _mm512_add_pd(_mm512_set1_pd(in), _mm512_set1_pd(in)));
    return out[7] == 2.0 ? 0 : 1;
}
]==] VFFT_HOST_RUNS_AVX512)
    unset(CMAKE_REQUIRED_FLAGS)
    unset(CMAKE_REQUIRED_QUIET)
    if(VFFT_HOST_RUNS_AVX512)
        set(VFFT_HOST_AVX512 "yes")
    else()
        set(VFFT_HOST_AVX512 "no")
    endif()
endif()
file(GLOB _a512_probe "${DAG_CODELETS}/zil/avx512/shared/*.c")   # the interleaved corpus at avx512
if(VFFT_ISA STREQUAL "avx2" OR VFFT_ISA STREQUAL "avx512")
    set(_isa_why "set by VFFT_ISA")
elseif(VFFT_ISA STREQUAL "auto")
    set(VFFT_ISA "avx2")   # safe fallback (also covers cross-compiling)
    if(CMAKE_CROSSCOMPILING)
        set(_isa_why "VFFT_ISA=auto: cross-compiling, the target CPU is not tested")
    elseif(NOT VFFT_NATIVE)
        set(_isa_why "VFFT_ISA=auto with VFFT_NATIVE=OFF: built for other machines with AVX2 and FMA")
    elseif(VFFT_HOST_RUNS_AVX512 AND _a512_probe)
        set(VFFT_ISA "avx512")
        set(_isa_why "VFFT_ISA=auto: this CPU runs AVX-512")
    elseif(VFFT_HOST_RUNS_AVX512)
        set(_isa_why "VFFT_ISA=auto: this CPU runs AVX-512, but the sources hold no avx512 codelets")
    else()
        set(_isa_why "VFFT_ISA=auto: this CPU does not run AVX-512")
    endif()
else()
    message(WARNING "unknown VFFT_ISA='${VFFT_ISA}', using avx2")
    set(VFFT_ISA "avx2")
    set(_isa_why "unknown VFFT_ISA value")
endif()
if(VFFT_ISA STREQUAL "avx512" AND VFFT_HOST_AVX512 STREQUAL "no" AND NOT VFFT_BUILD_FRONT AND NOT VFFT_FRONT_SUBBUILD)
    message(WARNING "VFFT_ISA=avx512 on a CPU that does not run AVX-512: the library and every program "
                    "built here need AVX-512: on this machine the library refuses to run, and names the missing instructions.")
endif()
message(STATUS "VectorFFT codelet ISA: ${VFFT_ISA} (${_isa_why})")

# ── Recursive core include walk ─────────────────────────────────────────────
# Core headers cross-include BARE (#include "executor.h"), so every dir that
# holds a header must be on the -I path. Collect them from the header tree so a
# future core reorg needs no edit (same intent as build.py build_includes()).
# PRIVATE to the library: no consumer ever sees these directories.
file(GLOB_RECURSE _core_headers "${DAG_CORE}/*.h")
set(_core_inc_dirs "${DAG_CORE}")
foreach(_h ${_core_headers})
    get_filename_component(_d "${_h}" DIRECTORY)
    list(APPEND _core_inc_dirs "${_d}")
endforeach()
list(REMOVE_DUPLICATES _core_inc_dirs)

set(VFFT_INCLUDE_DIRS
    "${PROJECT_SOURCE_DIR}/include"
    "${DAG}" "${DAG_GEN}" "${DAG_JIT}"
    ${_core_inc_dirs})

# ── ICX runtime lib dir (libircmt / svml / libmmt) — mirror the old root CMake ─
if(VFFT_IS_ICX)
    get_filename_component(_icx_bin "${CMAKE_C_COMPILER}" DIRECTORY)
    get_filename_component(_icx_root "${_icx_bin}" DIRECTORY)
    foreach(_cand "${_icx_root}/lib" "${_icx_root}/compiler/lib")
        if(EXISTS "${_cand}")
            link_directories("${_cand}")
        endif()
    endforeach()
endif()

# ── MKL discovery: the gauntlet's comparator only (the library has no MKL code) ─
if(VFFT_BUILD_GAUNTLET)
    set(_mkl_inc_hints
        "$ENV{MKLROOT}/include"
        "C:/Program Files (x86)/Intel/oneAPI/mkl/latest/include"
        "C:/Program Files/Intel/oneAPI/mkl/latest/include"
        "/opt/intel/oneapi/mkl/latest/include")
    set(_mkl_lib_hints
        "$ENV{MKLROOT}/lib" "$ENV{MKLROOT}/lib/intel64"
        "C:/Program Files (x86)/Intel/oneAPI/mkl/latest/lib"
        "C:/Program Files (x86)/Intel/oneAPI/mkl/latest/lib/intel64"
        "C:/Program Files/Intel/oneAPI/mkl/latest/lib"
        "C:/Program Files/Intel/oneAPI/mkl/latest/lib/intel64"
        "/opt/intel/oneapi/mkl/latest/lib" "/opt/intel/oneapi/mkl/latest/lib/intel64")

    find_path(MKL_INCLUDE_DIR mkl_dfti.h HINTS ${_mkl_inc_hints})
    # MKL is OPTIONAL since 2026-09-22 (the gauntlet is usable without a comparator:
    # absolute numbers + correctness). VFFT_MKL_FOUND gates every MKL use below.
    set(VFFT_MKL_FOUND FALSE)
    set(VFFT_MKL_LIBS)
    set(VFFT_MKL_DEFS)
    if(NOT MKL_INCLUDE_DIR)
        message(WARNING "MKL not found (mkl_dfti.h): building the gauntlet WITHOUT the MKL comparator. Set MKLROOT or install Intel oneAPI MKL for the vs-MKL columns.")
    elseif(VFFT_MSVC_STYLE)
        find_library(MKL_ILP64 NAMES mkl_intel_ilp64 HINTS ${_mkl_lib_hints})
        find_library(MKL_SEQ   NAMES mkl_sequential  HINTS ${_mkl_lib_hints})
        find_library(MKL_CORE  NAMES mkl_core        HINTS ${_mkl_lib_hints})
        if(NOT MKL_ILP64 OR NOT MKL_SEQ OR NOT MKL_CORE)
            message(WARNING "MKL ILP64 libs not found (mkl_intel_ilp64/mkl_sequential/mkl_core): building WITHOUT the MKL comparator.")
        else()
            set(VFFT_MKL_FOUND TRUE)
            set(VFFT_MKL_LIBS ${MKL_ILP64} ${MKL_SEQ} ${MKL_CORE})
            set(VFFT_MKL_DEFS VFFT_HAS_MKL MKL_ILP64)
        endif()
    else()
        find_library(MKL_RT NAMES mkl_rt mkl_rt.2 libmkl_rt HINTS ${_mkl_lib_hints})
        if(NOT MKL_RT)
            message(WARNING "MKL LP64 lib not found (mkl_rt): building WITHOUT the MKL comparator.")
        else()
            set(VFFT_MKL_FOUND TRUE)
            set(VFFT_MKL_LIBS ${MKL_RT})
            set(VFFT_MKL_DEFS VFFT_HAS_MKL)
        endif()
    endif()
    if(VFFT_MKL_FOUND)
        message(STATUS "MKL include: ${MKL_INCLUDE_DIR}")
        message(STATUS "MKL libs:    ${VFFT_MKL_LIBS}")
    endif()
endif()

# ── Per-front-end compile flags (PRIVATE to the library and the gauntlet) ───
if(VFFT_MSVC_STYLE)
    if(VFFT_ISA STREQUAL "avx512")
        set(_arch /arch:AVX512)
    else()
        set(_arch /arch:AVX2)
    endif()
    set(VFFT_C_FLAGS    /O2 ${_arch} /fp:fast /wd4244 /wd4267)
    set(VFFT_CODE_FLAGS ${VFFT_C_FLAGS} /w)
else()
    # -mprfchw: without it, and without -march=native, the compiler turns the fetches of lines
    # that a kernel is about to write (_m_prefetchw, __builtin_prefetch(p, 1)) into fetches for
    # reading, and a line that another core holds is then asked for twice. Every CPU with AVX2
    # takes the instruction; one that has no use for it skips it.
    if(VFFT_ISA STREQUAL "avx512")
        set(_arch -mavx512f -mavx512dq -mfma -mprfchw)
    else()
        set(_arch -mavx2 -mfma -mprfchw)
    endif()
    # ISA CLAMP (build.py's, mirrored 2026-09-26): on a CPU whose -march=native
    # implies AVX-512 (Zen 4+, Sapphire Rapids+) an avx2 build would otherwise
    # define __AVX512F__ -- the core then dispatches to avx512 registries the
    # avx2 codelet library does not carry (undefined radix*_avx512 at link) --
    # and the avx2 codelets themselves would be compiled with EVEX encodings
    # and ymm16-31: not an AVX2 binary, and not the 16-register code the avx2
    # kernels were scheduled for. The selected ISA is the source of truth; it
    # must follow -march=native to override it. Native tuning is kept. The clamp
    # stays without VFFT_NATIVE: a parent project's -march=native (CMAKE_C_FLAGS,
    # add_compile_options) comes before these options on the command line.
    set(_isa_clamp)
    if(NOT VFFT_ISA STREQUAL "avx512")
        set(_isa_clamp -mno-avx512f)
    endif()
    set(_native)
    if(VFFT_NATIVE)
        set(_native -march=native)
    endif()
    set(VFFT_C_FLAGS -O3 ${_arch} ${_native} ${_isa_clamp} -fpermissive
        -Wno-overflow -Wno-implicit-function-declaration -Wno-unused-function
        -Wno-incompatible-pointer-types -Wno-deprecated-declarations)
    set(VFFT_CODE_FLAGS -O3 ${_arch} ${_native} ${_isa_clamp} -fpermissive -w)
    if(NOT CMAKE_C_COMPILER_ID STREQUAL "GNU")
        # clang's and icx's switch; GCC does not know it and names it in a note after any warning
        list(APPEND VFFT_C_FLAGS -Wno-unknown-argument)
    endif()
    if(CMAKE_C_COMPILER_ID STREQUAL "GNU")
        # GCC's address optimizer (ivopts) considers at most 250 address uses per loop
        # by default. A kernel loop with more (the batched row kernels at 32 and 64, the
        # blocked radix-128 columns: 256 and 512 vector accesses) is then addressed with
        # a shift and an lea per access: 14-30 % more instructions (measured 2026-11-08).
        # GCC only: clang and icx have no such parameter.
        list(APPEND VFFT_C_FLAGS    --param=iv-max-considered-uses=1000)
        list(APPEND VFFT_CODE_FLAGS --param=iv-max-considered-uses=1000)
    endif()
endif()
# the CPU the build is for and its instruction-set flags, in words: the summary at the
# end of the configure and the line each library prints when it is built
if(VFFT_NATIVE)
    set(VFFT_TARGET_TXT "this machine's CPU (-march=native): programs may not run on another CPU")
elseif(VFFT_ISA STREQUAL "avx512")
    set(VFFT_TARGET_TXT "any x86-64 CPU with AVX-512")
else()
    set(VFFT_TARGET_TXT "any x86-64 CPU with AVX2 and FMA")
endif()
string(REPLACE ";" " " VFFT_ISA_FLAGS_TXT "${_arch} ${_native} ${_isa_clamp}")
string(REGEX REPLACE " +" " " VFFT_ISA_FLAGS_TXT "${VFFT_ISA_FLAGS_TXT}")
string(STRIP "${VFFT_ISA_FLAGS_TXT}" VFFT_ISA_FLAGS_TXT)

# ── Codelet families (inplace=c2c, rfft/c2r=real-FFT, oop=LEAF/BAILEY2,
#     strided=6a35-45 row engines, zil=interleaved-complex (pure IL + the
#     N>=2048 boundary-split cascade), trig=DCT/DST) ──
# NOTE `il` below is RETIRED (its derived population was deleted 2026-07-24;
# the dir is kept only as the once-home) and globs to nothing. It stays in the
# list purely for parity with build.py's dag_codelet_srcs(). The LIVE
# interleaved family is `zil`, handled by the second loop.
# *_emit.c are generator bit-gate twins of the hand codelets (same symbol names);
# linking both would collide — the gates compile them standalone. Mirrors
# gauntlet/build.py dag_codelet_srcs().
# Families are discovered ONE AT A TIME and each REPORTS ITS OWN COUNT.
# Rationale, learned the hard way on 2026-08-15: this file globbed 7 families
# and printed a single plausible-looking "codelets: 598", while the three zil
# dirs (265 files) were absent for weeks -- one aggregate number cannot show
# you a family that is missing. So: per-family counts, and a family that globs
# to ZERO is a FATAL ERROR unless it is declared retired below.
set(VFFT_RETIRED_FAMILIES il)  # dir kept as the once-home; population deleted 2026-07-24

# Families that legitimately have NO tree for a given ISA, DECLARED per ISA.
# This is deliberately a declaration and not a discovery: an absence nobody
# wrote down is a hard error below. The zil avx512 tree holds its corpus cells
# (il_registry_avx512.h counts them), the two mono64 kernels, the 14
# pair2p/tangent kernels and the 6 forward pair2p/blocked kernels t2b*/n1tb*
# of radix 16 and 32 (built outside the corpus from their recorded recipes, as
# at avx2). The generator declares the other corpus cells absent at avx512
# (Corpus.zil_isa_gap, with each reason; the registry's header lists them):
# the whole of shared/col/half and rows/rowswap, which therefore have no
# avx512 folder, and the radix-4 t0tp/tld kernels of ztt. The kernels of ZCP
# (zcp, il/rank1/zcp.h) exist at avx512 in double precision only. The real pair
# (real/pair: r2z, t2h, t2m) and the real rows (real/rows: r2zr) are emitted
# at avx512 since 2026-11-13.
set(VFFT_ABSENT_avx2)                      # avx2 carries the full corpus
set(VFFT_ABSENT_avx512 zil/shared/col/half zil/rows/rowswap zil_f32/zcp)   # rows/rowswap: raced at avx2 only (2026-11-08)

set(VFFT_CODELET_SRCS)

# label, dir. Appends to VFFT_CODELET_SRCS in the caller's scope (macro, not
# function -- a function would need PARENT_SCOPE gymnastics for every append).
macro(vfft_add_codelet_dir _label _dir)
    file(GLOB _g "${_dir}/*.c")
    # *_emit.c are generator bit-gate twins of the hand codelets (same symbol
    # names); linking both would collide, so the gates compile them standalone.
    list(FILTER _g EXCLUDE REGEX "_emit[.]c$")
    list(LENGTH _g _n)

    list(FIND VFFT_RETIRED_FAMILIES "${_label}" _retired_idx)
    set(_note "")
    if(_retired_idx GREATER -1)
        set(_note "   (RETIRED -- kept for build.py parity)")
    elseif(_n EQUAL 0)
        if(EXISTS "${_dir}")
            # The directory is THERE and empty: the tree layout moved, or a
            # population was dropped without updating this glob. That is a
            # regression, not a configuration -- fail loudly.
            message(FATAL_ERROR
                "codelet family '${_label}' exists but matched 0 .c files:\n"
                "    ${_dir}\n"
                "  The directory is present and EMPTY -- the tree moved or a population\n"
                "  was dropped. Re-sync this glob with gauntlet/build.py\n"
                "  dag_codelet_srcs(), or add '${_label}' to VFFT_RETIRED_FAMILIES if it\n"
                "  is deliberately gone. (A family silently contributing zero is what hid\n"
                "  the CMake-598 vs build.py-863 gap: 265 zil files absent behind a\n"
                "  plausible-looking total.)")
        else()
            # No such directory for this ISA. Legitimate ONLY if declared.
            list(FIND VFFT_ABSENT_${VFFT_ISA} "${_label}" _absent_idx)
            if(_absent_idx EQUAL -1)
                message(FATAL_ERROR
                    "codelet family '${_label}' has no ${VFFT_ISA} tree:\n"
                    "    ${_dir}\n"
                    "  and it is NOT declared in VFFT_ABSENT_${VFFT_ISA}. Either the family\n"
                    "  really is unavailable for this ISA -- in which case DECLARE it there,\n"
                    "  so the omission is written down instead of merely happening -- or the\n"
                    "  glob is wrong. An undeclared absence is how avx2 shipped 598 of 863\n"
                    "  codelets for weeks behind a plausible-looking total.")
            endif()
            set(_note "   (declared absent for ${VFFT_ISA})")
        endif()
    endif()

    # pad the label so the counts line up in the configure log
    string(LENGTH "${_label}" _ll)
    math(EXPR _padn "24 - ${_ll}")
    if(_padn LESS 1)
        set(_padn 1)
    endif()
    string(SUBSTRING "                          " 0 ${_padn} _pad)
    message(STATUS "    ${_label}${_pad}${_n}${_note}")

    list(APPEND VFFT_CODELET_SRCS ${_g})
endmacro()

message(STATUS "codelet families (${VFFT_ISA}):")
foreach(_fam ztt il)   # the split corpus is zturn-ts alone since 2026-11-06; il is the retired once-home
    vfft_add_codelet_dir("${_fam}" "${DAG_CODELETS}/split/${_fam}/${VFFT_ISA}")
endforeach()
# The zil family sits one level DEEPER (zil/<isa>/<folder>, one folder per engine
# since 2026-09-24: docs/roadmap/il_codelet_reorg.md), so it never matched the <fam>/<isa> pattern above and was
# simply ABSENT -- THE 598-vs-863 gap, exactly 265 files. Globs are
# non-recursive, so pure_il and pure_il/tangent are listed separately
# (build.py does the same).
foreach(_zdir shared shared/col shared/col/blocked shared/col/half mono pair2p pair2p/blocked pair2p/tangent rows rows/n1ccs rows/rowswap rows/row chain3 flat flat/odd_mid ztt zcp real/pair real/mono real/flat real/flat/herm real/rows)
    vfft_add_codelet_dir("zil/${_zdir}" "${DAG_CODELETS}/zil/${VFFT_ISA}/${_zdir}")
endforeach()
# ZTURN-T's FUSED CODELETS (2026-09-09): one whole-transform driver per pow2 cell,
# emitted under generated/ (build.py's dag_codelet_srcs carries the same dir);
# missing from this list until 2026-09-22, when every link of vfft.c failed on
# ztt_*/zttp_* symbols. The avx512 drivers sit in their own subfolder (design
# decision D5), which the non-recursive glob keeps out of the avx2 build.
if(VFFT_ISA STREQUAL "avx2")
    vfft_add_codelet_dir("fused_codelets" "${DAG_GEN}/fused_codelets")
elseif(VFFT_ISA STREQUAL "avx512")
    vfft_add_codelet_dir("fused_codelets/avx512" "${DAG_GEN}/fused_codelets/avx512")
endif()
# THE FP32 TREE (VFFT_ENABLE_FLOAT): the same folders under zil/<isa>_f32, C2C kinds only,
# and the FP32 ZTURN-T drivers (gauntlet/build.py carries the same list under VFFT_FLOAT=1)
if(VFFT_ENABLE_FLOAT)
    # flat: t2cp, the forward stage of a natural column pass with the twiddle before the butterfly
    # rows/row: the fused one-call bodies in a loop over the rows of a plane (radixN_z_row<A>x<M>)
    # fcp: the flat chain of the lengths with odd factors (il/rank1/il_flatcp.h), and its stages over the columns of
    #      planes, volumes and lane-major batches of every size
    foreach(_zdir shared shared/col shared/col/blocked pair2p pair2p/blocked chain3 ztt zcp fcp flat rows/row)
        vfft_add_codelet_dir("zil_f32/${_zdir}" "${DAG_CODELETS}/zil/${VFFT_ISA}_f32/${_zdir}")
    endforeach()
    vfft_add_codelet_dir("zil_f32/mono" "${DAG_CODELETS}/zil/${VFFT_ISA}_f32/mono")   # the FP32 fused K=1 kernels (radixN_z_mono<A>x<M>)
    vfft_add_codelet_dir("fused_codelets/${VFFT_ISA}_f32" "${DAG_GEN}/fused_codelets/${VFFT_ISA}_f32")
endif()

list(LENGTH VFFT_CODELET_SRCS _ncodelets)
if(_ncodelets EQUAL 0)
    message(FATAL_ERROR "no codelet .c found under ${DAG_CODELETS}/split/*/${VFFT_ISA}/")
endif()
message(STATUS "    ----------------------------")
message(STATUS "    TOTAL                   ${_ncodelets}")
message(STATUS "  (must equal gauntlet/build.py's '[codelets] cached lib (N codelets)';")
message(STATUS "   the two build systems share one corpus -- a mismatch is a real defect)")
message(STATUS "  runtime source:  ${DAG_CORE}/vfft.c  (the ONE non-header .c in the core)")

# ── The codelet corpus: an OBJECT library, compiled ONCE and archived into
#    VectorFFT::vfft (below) and the gauntlet's vfft_core alike ──
add_library(dagcodelets OBJECT ${VFFT_CODELET_SRCS})
target_include_directories(dagcodelets PRIVATE ${VFFT_INCLUDE_DIRS})
target_compile_options(dagcodelets PRIVATE ${VFFT_CODE_FLAGS})
if(VFFT_BUILD_SHARED)   # they go into the shared library: position-independent, and none of them exported
    set_target_properties(dagcodelets PROPERTIES POSITION_INDEPENDENT_CODE ON C_VISIBILITY_PRESET hidden)
endif()

# ── THE KERNELS' STACK ALIGNMENT (Windows, GCC and icx; 2026-10-29) ──
# Win64 guarantees a 16-byte aligned stack and GCC cannot realign one under SEH, so a codelet that spills a vector
# register does it with unaligned moves wherever the process put rsp: the same kernel splits cache lines in one
# process and not in the next (up to 2x per call, measured). src/tools/build/align_kernel_stacks.py gives every such
# kernel a wrapper that runs it on a 64-byte aligned frame (the kernel's code untouched, ~1 ns a call); it runs on
# each archive that holds the codelets, after the archive is built. gauntlet/build.py runs the same tool.
set(VFFT_ALIGN_KERNEL_STACKS OFF)
set(VFFT_ALIGN_TOOLS "")
if(WIN32 AND (CMAKE_C_COMPILER_ID STREQUAL "GNU" OR VFFT_IS_ICX))
    find_package(Python3 COMPONENTS Interpreter)
    if(NOT Python3_Interpreter_FOUND)
        message(WARNING "VectorFFT: no Python 3 found: the codelets are built WITHOUT their 64-byte aligned frames "
                        "(src/tools/build/align_kernel_stacks.py); each process then runs the spilling kernels at "
                        "whatever stack position it draws. Install Python 3, or name the one you have: re-configure "
                        "with -DPython3_EXECUTABLE=<path to python.exe>.")
    elseif(CMAKE_C_COMPILER_ID STREQUAL "GNU")
        set(VFFT_ALIGN_KERNEL_STACKS ON)
        set(VFFT_ALIGN_TOOLS --cc "${CMAKE_C_COMPILER}" --objdump "${CMAKE_OBJDUMP}" --objcopy "${CMAKE_OBJCOPY}"
                             --nm "${CMAKE_NM}" --ar "${CMAKE_AR}")
    else()
        # icx: its own LLVM binutils and its GNU-style driver (which assembles the wrappers) beside it; the
        # disassembly the tool reads is GNU objdump's (MinGW's): icx ships no objdump
        get_filename_component(_vfft_icx_dir "${CMAKE_C_COMPILER}" DIRECTORY)
        find_program(VFFT_ICX_DRIVER icx HINTS "${_vfft_icx_dir}" NO_DEFAULT_PATH)
        find_program(VFFT_LLVM_AR llvm-ar HINTS "${_vfft_icx_dir}/compiler" "${_vfft_icx_dir}")
        find_program(VFFT_LLVM_OBJCOPY llvm-objcopy HINTS "${_vfft_icx_dir}/compiler" "${_vfft_icx_dir}")
        find_program(VFFT_LLVM_NM llvm-nm HINTS "${_vfft_icx_dir}/compiler" "${_vfft_icx_dir}")
        find_program(VFFT_GNU_OBJDUMP objdump)
        if(VFFT_ICX_DRIVER AND VFFT_LLVM_AR AND VFFT_LLVM_OBJCOPY AND VFFT_LLVM_NM AND VFFT_GNU_OBJDUMP)
            set(VFFT_ALIGN_KERNEL_STACKS ON)
            set(VFFT_ALIGN_TOOLS --cc "${VFFT_ICX_DRIVER}" --objdump "${VFFT_GNU_OBJDUMP}" --objcopy "${VFFT_LLVM_OBJCOPY}"
                                 --nm "${VFFT_LLVM_NM}" --ar "${VFFT_LLVM_AR}")
        else()
            message(WARNING "VectorFFT: icx's kernel stack alignment needs icx, llvm-ar, llvm-objcopy and llvm-nm "
                            "beside the compiler and a GNU objdump (MinGW) on the PATH; one is missing, so the "
                            "codelets are built WITHOUT their 64-byte aligned frames.")
        endif()
    endif()
endif()
message(STATUS "kernel stack alignment: ${VFFT_ALIGN_KERNEL_STACKS}")
function(vfft_align_kernel_stacks _target)
    if(VFFT_ALIGN_KERNEL_STACKS)
        add_custom_command(TARGET ${_target} POST_BUILD
            COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/src/tools/build/align_kernel_stacks.py"
                    "$<TARGET_FILE:${_target}>" ${VFFT_ALIGN_TOOLS}
                    --keep vfft.c.obj --keep vfft.c.o --keep vfftf.c.obj --keep vfftf.c.o
                    --cache "${PROJECT_BINARY_DIR}/kernel_stack_align"
            VERBATIM)
    endif()
endfunction()

find_package(Threads REQUIRED)

# ── THE LIBRARY: VectorFFT::vfft = libvfft.a (src/core/vfft.c + every codelet) ─
# Its store root and frozen bundle are compiled in (src/core/vfft.c reads them):
#   installed (VFFT_INSTALL=ON): <prefix>/<datadir>/vectorfft/{wisdom,frozen},
#     the absolute path of the prefix configured now (the install refuses another);
#   build tree (VFFT_INSTALL=OFF): VFFT_WISDOM and the clone's generator/generated.
# Everything but include/ is PRIVATE: no ISA flag, no internal directory, no path
# reaches a consumer.
if(VFFT_INSTALL)
    file(TO_CMAKE_PATH "${CMAKE_INSTALL_FULL_DATADIR}/vectorfft" VFFT_LIB_DATA_DIR)
    set(VFFT_LIB_STORE    "${VFFT_LIB_DATA_DIR}/wisdom")
    set(VFFT_LIB_FROZEN   "${VFFT_LIB_DATA_DIR}/frozen")
else()
    set(VFFT_LIB_DATA_DIR "")
    set(VFFT_LIB_STORE    "${VFFT_WISDOM}")
    set(VFFT_LIB_FROZEN   "${DAG_GEN}")
endif()
set(_vfft_compiled "${VFFT_LIB_STORE}" "${VFFT_LIB_FROZEN}")
if(VFFT_BUILD_GAUNTLET)
    list(APPEND _vfft_compiled "${VFFT_WISDOM}" "${DAG_GEN}")   # vfft_core's (VFFT_WISDOM_DEFS)
endif()
list(REMOVE_DUPLICATES _vfft_compiled)
foreach(_p IN LISTS _vfft_compiled)
    vfft_check_compiled_path("${_p}")
endforeach()

# An installed store inside this source tree would be written by every program
# that uses the installed library. Configure and build go on (the gauntlet is
# untouched); the install refuses such a prefix (its first rule, below).
set(VFFT_PREFIX_IN_SOURCE FALSE)
if(VFFT_INSTALL)
    file(RELATIVE_PATH _vfft_rel "${PROJECT_SOURCE_DIR}" "${VFFT_LIB_DATA_DIR}")
    if(NOT IS_ABSOLUTE "${_vfft_rel}" AND NOT _vfft_rel MATCHES "^[.][.]")
        set(VFFT_PREFIX_IN_SOURCE TRUE)
        message(WARNING "CMAKE_INSTALL_PREFIX (${CMAKE_INSTALL_PREFIX}) lies inside the VectorFFT source tree "
                        "(${PROJECT_SOURCE_DIR}): every program using the installed library would save wisdom under "
                        "${VFFT_LIB_STORE}, so cmake --install refuses this prefix. The build goes on. To install, "
                        "configure with a prefix outside the source tree.")
    endif()
endif()

set(VFFT_CORE_SRCS "${DAG_CORE}/vfft.c")
if(VFFT_ENABLE_FLOAT)
    list(APPEND VFFT_CORE_SRCS "${DAG_CORE}/vfftf.c")   # the FP32 unit (vfftf_*)
endif()
# The static build: the archive libvfft.a is the library. The shared build: the same objects go into an archive
# of their own first (vectorfft_vfft_objs: the kernel stack alignment rewrites an archive, never a DLL), and the
# shared library is linked from the whole of it, exporting the public functions alone (VFFT_API).
if(VFFT_BUILD_SHARED)
    if(VFFT_MSVC_STYLE)
        message(FATAL_ERROR "VFFT_BUILD_SHARED needs GCC or Clang with a GNU-style command line")
    endif()
    set(_vfft_lib vectorfft_vfft_objs)
    add_library(vectorfft_vfft_objs STATIC ${VFFT_CORE_SRCS} $<TARGET_OBJECTS:dagcodelets>)
    set_target_properties(vectorfft_vfft_objs PROPERTIES POSITION_INDEPENDENT_CODE ON C_VISIBILITY_PRESET hidden)
    file(GENERATE OUTPUT "${PROJECT_BINARY_DIR}/vfft_shared_unit.c"
         CONTENT "/* the shared library's own unit: its code is the archive vectorfft_vfft_objs */\n")
    add_library(vectorfft_vfft SHARED "${PROJECT_BINARY_DIR}/vfft_shared_unit.c")
    target_link_libraries(vectorfft_vfft PRIVATE -Wl,--whole-archive vectorfft_vfft_objs -Wl,--no-whole-archive)
    target_compile_definitions(vectorfft_vfft INTERFACE VFFT_SHARED)   # a program that links it: dllimport (VFFT_API)
    if(NOT VFFT_BUILD_FRONT AND NOT VFFT_FRONT_SUBBUILD)   # behind the front: no version in the file's name
        set_target_properties(vectorfft_vfft PROPERTIES VERSION ${PROJECT_VERSION}
                              SOVERSION ${VFFT_ABI_VERSION})
    endif()
    if(WIN32)
        target_link_options(vectorfft_vfft PRIVATE -static)   # libgcc and winpthread inside: the DLL needs Windows' own DLLs alone
    endif()
else()
    set(_vfft_lib vectorfft_vfft)
    add_library(vectorfft_vfft STATIC ${VFFT_CORE_SRCS} $<TARGET_OBJECTS:dagcodelets>)
endif()
# The target a program links, VectorFFT::vfft: the library itself, or the front of the ready-built set.
set(_vfft_api vectorfft_vfft)
if(VFFT_BUILD_FRONT)
    # THE FRONT (src/front/vfft_front.c): libvfft, built for plain x86-64 so that it starts on any CPU. The two
    # libraries it loads lie beside it: this build's (libvfft_<VFFT_ISA>) and the other instruction set's, made
    # by a second build of this tree and copied here.
    set(_vfft_api vectorfft_front)
    add_library(vectorfft_front SHARED "${PROJECT_SOURCE_DIR}/src/front/vfft_front.c")
    target_compile_options(vectorfft_front PRIVATE -march=x86-64 -mtune=generic)
    target_compile_definitions(vectorfft_front INTERFACE VFFT_SHARED)
    if(VFFT_ENABLE_FLOAT)
        target_compile_definitions(vectorfft_front PRIVATE VFFT_ENABLE_FLOAT)   # it passes on vfftf.h as well
    endif()
    set_target_properties(vectorfft_front PROPERTIES VERSION ${PROJECT_VERSION}
                          SOVERSION ${VFFT_ABI_VERSION}
                          BUILD_RPATH "\$ORIGIN" INSTALL_RPATH "\$ORIGIN")   # Linux: it finds the two in its own folder
    if(WIN32)
        target_link_options(vectorfft_front PRIVATE -static)   # it needs Windows' own DLLs alone
    else()
        target_link_libraries(vectorfft_front PRIVATE ${CMAKE_DL_LIBS})
    endif()
    if(VFFT_ISA STREQUAL "avx512")
        set(_vfft_other avx2)
    else()
        set(_vfft_other avx512)
    endif()
    set(_vfft_other_dir "${PROJECT_BINARY_DIR}/front_${_vfft_other}")
    set(_vfft_other_lib "${CMAKE_SHARED_LIBRARY_PREFIX}vfft_${_vfft_other}${CMAKE_SHARED_LIBRARY_SUFFIX}")
    # the same store and prefix as this build, so both libraries carry the same compiled paths
    set(_vfft_other_args -DVFFT_ISA=${_vfft_other} -DVFFT_FRONT_SUBBUILD=ON -DVFFT_BUILD_SHARED=ON -DVFFT_NATIVE=OFF
                         -DVFFT_BUILD_GAUNTLET=OFF -DVFFT_BUILD_EXAMPLES=OFF -DVFFT_INSTALL=${VFFT_INSTALL}
                         -DVFFT_ENABLE_FLOAT=${VFFT_ENABLE_FLOAT}
                         -DVFFT_WISDOM=${VFFT_WISDOM} -DCMAKE_INSTALL_PREFIX=${CMAKE_INSTALL_PREFIX}
                         -DCMAKE_INSTALL_DATADIR=${CMAKE_INSTALL_DATADIR} -DCMAKE_C_COMPILER=${CMAKE_C_COMPILER})
    foreach(_v CMAKE_BUILD_TYPE CMAKE_MAKE_PROGRAM Python3_EXECUTABLE)
        if(${_v})
            list(APPEND _vfft_other_args "-D${_v}=${${_v}}")
        endif()
    endforeach()
    include(ExternalProject)
    ExternalProject_Add(vfft_front_${_vfft_other}
        PREFIX "${PROJECT_BINARY_DIR}/front_ep"
        SOURCE_DIR "${PROJECT_SOURCE_DIR}"
        BINARY_DIR "${_vfft_other_dir}"
        CMAKE_ARGS ${_vfft_other_args}
        BUILD_COMMAND ${CMAKE_COMMAND} --build "${_vfft_other_dir}" --target vectorfft_vfft
        INSTALL_COMMAND ${CMAKE_COMMAND} -E copy_if_different "${_vfft_other_dir}/${_vfft_other_lib}"
                        "${PROJECT_BINARY_DIR}"
        BUILD_ALWAYS TRUE          # the second build follows every change of the sources (its own make decides what to redo)
        USES_TERMINAL_BUILD TRUE)
    add_dependencies(vectorfft_front vectorfft_vfft vfft_front_${_vfft_other})
    # the three in one folder, whatever output folders a parent project sets
    set_target_properties(vectorfft_front vectorfft_vfft PROPERTIES
                          RUNTIME_OUTPUT_DIRECTORY "${PROJECT_BINARY_DIR}" LIBRARY_OUTPUT_DIRECTORY "${PROJECT_BINARY_DIR}")
endif()
add_library(VectorFFT::vfft ALIAS ${_vfft_api})
# a target name of its own (a consumer may own a target called vfft); the file is
# libvfft.a (libvfft.so, libvfft.dll) and the exported name VectorFFT::vfft
set_target_properties(${_vfft_api} PROPERTIES OUTPUT_NAME vfft EXPORT_NAME vfft)
# Windows puts no version into a library's file name by itself. From 1.0 on the DLL that a program loads
# carries the number that Linux puts behind .so, so a program never loads a library of another major version
# in silence. The import library that a compiler reads keeps its name, libvfft.dll.a.
get_target_property(_vfft_api_type ${_vfft_api} TYPE)
if(WIN32 AND _vfft_api_type STREQUAL "SHARED_LIBRARY" AND NOT VFFT_FRONT_SUBBUILD AND PROJECT_VERSION_MAJOR GREATER 0)
    set_target_properties(${_vfft_api} PROPERTIES RUNTIME_OUTPUT_NAME vfft-${VFFT_ABI_VERSION})
endif()
if(VFFT_BUILD_FRONT OR VFFT_FRONT_SUBBUILD)   # behind the front the library's file names its instruction set
    set_target_properties(vectorfft_vfft PROPERTIES OUTPUT_NAME vfft_${VFFT_ISA})
endif()
target_include_directories(${_vfft_api}
    PUBLIC  "$<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include>"
            "$<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>")
target_include_directories(${_vfft_lib} PRIVATE ${VFFT_INCLUDE_DIRS})
target_compile_options(${_vfft_lib} PRIVATE ${VFFT_C_FLAGS})
target_compile_definitions(${_vfft_lib} PRIVATE ${VFFT_STAMP_DEFS} _CRT_SECURE_NO_WARNINGS
    "VFFT_WISDOM_DIR_DEFAULT=\"${VFFT_LIB_STORE}\""
    "VFFT_FROZEN_WISDOM_DIR=\"${VFFT_LIB_FROZEN}\"")
if(VFFT_BUILD_SHARED)
    target_compile_definitions(${_vfft_lib} PRIVATE VFFT_SHARED_BUILD)   # VFFT_API exports
endif()
target_link_libraries(vectorfft_vfft PRIVATE Threads::Threads)   # a static archive exports these as $<LINK_ONLY:>
if(NOT VFFT_MSVC_STYLE)
    target_link_libraries(vectorfft_vfft PRIVATE m)
endif()
vfft_align_kernel_stacks(${_vfft_lib})   # before the last word below: POST_BUILD steps run in this order
# the build's last word on the library: what was compiled, for which CPU
add_custom_command(TARGET vectorfft_vfft POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E echo "VectorFFT: built $<TARGET_FILE_NAME:vectorfft_vfft> -- codelet ISA ${VFFT_ISA} (${_ncodelets} codelets, ${VFFT_ISA_FLAGS_TXT}), for ${VFFT_TARGET_TXT}"
    VERBATIM)
# A parent project's flags reach these targets as well (CMAKE_C_FLAGS,
# add_compile_options, CMAKE_COMPILE_WARNING_AS_ERROR): its -Werror would stop
# vfft.c on three default warnings, its -ffast-math would change the library's
# rounding. Both are undone after them. Nothing here applies at the top level.
if(NOT VFFT_IS_TOP_LEVEL AND NOT VFFT_MSVC_STYLE)
    target_compile_options(${_vfft_lib} PRIVATE -Wno-error -fno-fast-math)
    target_compile_options(dagcodelets PRIVATE -fno-fast-math)
    set_target_properties(${_vfft_lib} PROPERTIES COMPILE_WARNING_AS_ERROR OFF)
endif()

# ── Install: the archive, the headers, the package, pkg-config, the store ────
# Before every add_subdirectory below: under CMP0082 a subdirectory's install
# rules run where it is added, and the guards must run first.
if(VFFT_INSTALL)
    # FIRST RULES: libvfft.a carries this prefix's data path (VFFT_LIB_STORE). A
    # prefix inside the source tree is refused, and so is an install to another
    # prefix (cmake --install --prefix), which would leave that path empty. DESTDIR
    # staging keeps the prefix and passes.
    if(VFFT_PREFIX_IN_SOURCE)
        install(CODE "message(FATAL_ERROR \"VectorFFT was configured for the prefix ${CMAKE_INSTALL_PREFIX}, inside its source tree ${PROJECT_SOURCE_DIR}: every program using the installed library would save wisdom under ${VFFT_LIB_STORE}. Reconfigure with a prefix outside the source tree, then install.\")")
    endif()
    install(CODE "
      get_filename_component(_vfft_to   \"\${CMAKE_INSTALL_PREFIX}\" ABSOLUTE)
      get_filename_component(_vfft_conf \"${CMAKE_INSTALL_PREFIX}\" ABSOLUTE)
      if(WIN32)
        string(TOLOWER \"\${_vfft_to}\" _vfft_to)
        string(TOLOWER \"\${_vfft_conf}\" _vfft_conf)
      endif()
      if(NOT _vfft_to STREQUAL _vfft_conf)
        message(FATAL_ERROR \"VectorFFT was configured for the prefix ${CMAKE_INSTALL_PREFIX}: its library opens its wisdom store under ${VFFT_LIB_STORE}. Installing it to \${CMAKE_INSTALL_PREFIX} would leave that path empty. Reconfigure with -DCMAKE_INSTALL_PREFIX=\${CMAKE_INSTALL_PREFIX}, then install.\")
      endif()")

    set(VFFT_CMAKE_DIR "${CMAKE_INSTALL_LIBDIR}/cmake/VectorFFT")
    set(VFFT_DATA_DIR  "${CMAKE_INSTALL_DATADIR}/vectorfft")   # relative: VectorFFT_DATA_DIR follows the files

    install(TARGETS ${_vfft_api} EXPORT VectorFFTTargets ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
            LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR} RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
    if(VFFT_BUILD_FRONT)   # the two libraries behind the front, beside it
        if(WIN32)
            set(_vfft_beside ${CMAKE_INSTALL_BINDIR})
        else()
            set(_vfft_beside ${CMAKE_INSTALL_LIBDIR})
        endif()
        install(PROGRAMS "$<TARGET_FILE:vectorfft_vfft>" "${_vfft_other_dir}/${_vfft_other_lib}"
                DESTINATION ${_vfft_beside})
    endif()
    install(FILES "${PROJECT_SOURCE_DIR}/include/vfft.h" "${PROJECT_SOURCE_DIR}/include/vfft_diagnostics.h"
            DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
    if(VFFT_ENABLE_FLOAT)
        install(FILES "${PROJECT_SOURCE_DIR}/include/vfftf.h" DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
    endif()

    # pkg-config: the prefix relative to the .pc file's own folder; the system
    # libraries go in Libs for the static archive, in Libs.private for the shared library
    file(RELATIVE_PATH VFFT_PC_RELPREFIX "${CMAKE_INSTALL_FULL_LIBDIR}/pkgconfig" "${CMAKE_INSTALL_PREFIX}")
    string(REGEX REPLACE "/$" "" VFFT_PC_RELPREFIX "${VFFT_PC_RELPREFIX}")
    string(STRIP "${CMAKE_THREAD_LIBS_INIT} -lm" VFFT_PC_SYSLIBS)
    if(VFFT_BUILD_SHARED)
        set(VFFT_PC_CFLAGS " -DVFFT_SHARED")
        set(VFFT_PC_LIBS "")
        set(VFFT_PC_LIBS_PRIVATE "${VFFT_PC_SYSLIBS}")
    else()
        set(VFFT_PC_CFLAGS "")
        set(VFFT_PC_LIBS " ${VFFT_PC_SYSLIBS}")
        set(VFFT_PC_LIBS_PRIVATE "")
    endif()
    file(CONFIGURE OUTPUT "${PROJECT_BINARY_DIR}/vectorfft.pc" @ONLY CONTENT [==[
prefix=${pcfiledir}/@VFFT_PC_RELPREFIX@
exec_prefix=${prefix}
libdir=${prefix}/@CMAKE_INSTALL_LIBDIR@
includedir=${prefix}/@CMAKE_INSTALL_INCLUDEDIR@
datadir=${prefix}/@CMAKE_INSTALL_DATADIR@/vectorfft

Name: VectorFFT
Description: VectorFFT, an FFT library; built for the build machine's CPU unless configured with VFFT_NATIVE=OFF (then any CPU with AVX2 and FMA)
Version: @PROJECT_VERSION@
Cflags: -I${includedir}@VFFT_PC_CFLAGS@
Libs: -L${libdir} -lvfft@VFFT_PC_LIBS@
Libs.private: @VFFT_PC_LIBS_PRIVATE@
]==])
    install(FILES "${PROJECT_BINARY_DIR}/vectorfft.pc" DESTINATION ${CMAKE_INSTALL_LIBDIR}/pkgconfig)

    install(EXPORT VectorFFTTargets NAMESPACE VectorFFT:: DESTINATION ${VFFT_CMAKE_DIR})
    include(CMakePackageConfigHelpers)
    # the package's template, written into the build tree for configure_package_config_file
    file(WRITE "${PROJECT_BINARY_DIR}/VectorFFTConfig.cmake.in" [==[
@PACKAGE_INIT@

# VectorFFTConfig.cmake — the CMake package of VectorFFT
#
#   find_package(VectorFFT CONFIG REQUIRED)            VectorFFT::vfft  (#include <vfft.h>)
#   target_link_libraries(app PRIVATE VectorFFT::vfft)
#
# VectorFFT::vfft is a static archive (a shared library when configured with
# VFFT_BUILD_SHARED=ON) built for the CPU of the machine that built it
# (-march=native) unless it was configured with VFFT_NATIVE=OFF, which builds it for
# any CPU with AVX2 and FMA (AVX-512 for an avx512 build). VectorFFT_DATA_DIR is the
# installed data: wisdom/ (the shipped store, one folder per CPU).

include(CMakeFindDependencyMacro)
find_dependency(Threads)   # the static archive links Threads::Threads ($<LINK_ONLY:...>)

include("${CMAKE_CURRENT_LIST_DIR}/VectorFFTTargets.cmake")

set_and_check(VectorFFT_DATA_DIR "@PACKAGE_VFFT_DATA_DIR@")

# The archive opens the store of the prefix it was configured for. Found under
# another prefix (a moved install), it still opens that one.
get_filename_component(_vfft_built_for "@VFFT_LIB_DATA_DIR@" ABSOLUTE)
get_filename_component(_vfft_found_at "${VectorFFT_DATA_DIR}" ABSOLUTE)
if(WIN32)
    string(TOLOWER "${_vfft_built_for}" _vfft_built_for)
    string(TOLOWER "${_vfft_found_at}" _vfft_found_at)
endif()
if(NOT _vfft_found_at STREQUAL _vfft_built_for)
    message(WARNING "VectorFFT was installed for the prefix @CMAKE_INSTALL_PREFIX@ and found under "
                    "${PACKAGE_PREFIX_DIR}: its library opens the wisdom store @VFFT_LIB_STORE@. Reinstall "
                    "with -DCMAKE_INSTALL_PREFIX=${PACKAGE_PREFIX_DIR}, or name a store in the program "
                    "(vfft_config_t.wisdom_dir) or with VFFT_WISDOM_DIR.")
endif()

set(VectorFFT_vfft_FOUND TRUE)
check_required_components(VectorFFT)
]==])
    configure_package_config_file("${PROJECT_BINARY_DIR}/VectorFFTConfig.cmake.in"
        "${PROJECT_BINARY_DIR}/VectorFFTConfig.cmake"
        INSTALL_DESTINATION ${VFFT_CMAKE_DIR}
        PATH_VARS VFFT_DATA_DIR)
    # PROJECT_VERSION, as the pkg-config file above reports it today; the release's
    # number for the package files is the owner's call
    write_basic_package_version_file("${PROJECT_BINARY_DIR}/VectorFFTConfigVersion.cmake"
        VERSION ${PROJECT_VERSION} COMPATIBILITY SameMinorVersion)
    install(FILES "${PROJECT_BINARY_DIR}/VectorFFTConfig.cmake" "${PROJECT_BINARY_DIR}/VectorFFTConfigVersion.cmake"
            DESTINATION ${VFFT_CMAKE_DIR})

    # runtime data: the shipped store (the live shards of every CPU folder, new/
    # included; no backup, no lock, no README). A file already installed is KEPT:
    # the programs that use the installed library save the winners they measure
    # into it, and a reinstall must not throw them away. To take the shipped files
    # again, delete the installed wisdom folder and install.
    install(CODE "set(_vfft_wsrc \"${PROJECT_SOURCE_DIR}/src/wisdom\")\nset(_vfft_wdata \"${VFFT_DATA_DIR}\")")
    install(CODE [==[
      if(IS_ABSOLUTE "${_vfft_wdata}")
        set(_vfft_wdst "${_vfft_wdata}/wisdom")
      else()
        set(_vfft_wdst "${CMAKE_INSTALL_PREFIX}/${_vfft_wdata}/wisdom")
      endif()
      set(_vfft_wchk "${_vfft_wdst}")
      if(DEFINED ENV{DESTDIR} AND NOT "$ENV{DESTDIR}" STREQUAL "")
        string(REGEX REPLACE "^[A-Za-z]:" "" _vfft_wrel "${_vfft_wdst}")   # file(INSTALL) drops the drive under DESTDIR
        set(_vfft_wchk "$ENV{DESTDIR}${_vfft_wrel}")
      endif()
      file(GLOB _vfft_wfiles RELATIVE "${_vfft_wsrc}" "${_vfft_wsrc}/*/wisdom2_*.txt" "${_vfft_wsrc}/*/wisdom2f_*.txt")
      foreach(_vfft_wf IN LISTS _vfft_wfiles)
        if(EXISTS "${_vfft_wchk}/${_vfft_wf}")
          message(STATUS "Kept: ${_vfft_wdst}/${_vfft_wf} (installed before; it may hold wisdom measured on this machine)")
        else()
          get_filename_component(_vfft_wdir "${_vfft_wdst}/${_vfft_wf}" DIRECTORY)
          file(INSTALL DESTINATION "${_vfft_wdir}" TYPE FILE FILES "${_vfft_wsrc}/${_vfft_wf}")
        endif()
      endforeach()
    ]==])
endif()

# ── The gauntlet's tools (the test tool; top-level builds) ───────────────────
# They live in gauntlet/ (2026-09-22): the user-facing measurement path
# (calibrate / bench / report / merge), see gauntlet/README.md. Their library,
# vfft_core, is the gauntlet's own: the clone's store, the internal include walk
# PUBLIC for the two tools that compile engine internals; never installed.
# build_tuned/ was retired 2026-10-07; the gates live in src/tools/gates/.
if(VFFT_BUILD_GAUNTLET)
    add_subdirectory(gauntlet)
    add_subdirectory(benchmark_scripts)   # the vectorfft_vs_mkl_* programs: they drive the gauntlet's bench
endif()

# ── The examples of the guide ────────────────────────────────────────────────
if(VFFT_BUILD_EXAMPLES)
    add_subdirectory(how-to-use/examples)
endif()

# ── The configuration summary: what this configure compiles, for which CPU, where ─
# the CPU's own name: Windows' registry (CMake 3.24+), Linux's /proc/cpuinfo; CMake's
# PROCESSOR_DESCRIPTION only where neither is there (it misnames recent CPUs: an
# i9-14900KF reads "Pentium III (0.25 micron)")
set(_vfft_cpu "")
if(WIN32 AND CMAKE_VERSION VERSION_GREATER_EQUAL 3.24)
    cmake_host_system_information(RESULT _vfft_cpu QUERY WINDOWS_REGISTRY
        "HKLM/HARDWARE/DESCRIPTION/System/CentralProcessor/0" VALUE "ProcessorNameString")
elseif(EXISTS "/proc/cpuinfo")
    file(STRINGS "/proc/cpuinfo" _vfft_cpu REGEX "^model name" LIMIT_COUNT 1)
    string(REGEX REPLACE "^model name[ \t]*:[ \t]*" "" _vfft_cpu "${_vfft_cpu}")
endif()
if(NOT _vfft_cpu)
    cmake_host_system_information(RESULT _vfft_cpu QUERY PROCESSOR_DESCRIPTION)
endif()
cmake_host_system_information(RESULT _vfft_pcores QUERY NUMBER_OF_PHYSICAL_CORES)
cmake_host_system_information(RESULT _vfft_lcores QUERY NUMBER_OF_LOGICAL_CORES)
string(STRIP "${_vfft_cpu}" _vfft_cpu)
if(CMAKE_BUILD_TYPE)
    set(_vfft_bt "${CMAKE_BUILD_TYPE}")
else()
    set(_vfft_bt "chosen at build time (multi-config generator)")
endif()
if(VFFT_MSVC_STYLE)
    set(_vfft_opt "/O2")
else()
    set(_vfft_opt "-O3")
endif()
set(_vfft_bar "================================================================================")
message(STATUS "")
message(STATUS "${_vfft_bar}")
message(STATUS " VectorFFT ${PROJECT_VERSION}: configuration summary")
message(STATUS "${_vfft_bar}")
message(STATUS " Codelet ISA     ${VFFT_ISA}  (${_isa_why})")
message(STATUS " Built for       ${VFFT_TARGET_TXT}")
message(STATUS " This machine    ${_vfft_cpu}, ${_vfft_pcores} cores / ${_vfft_lcores} threads; runs AVX-512: ${VFFT_HOST_AVX512}")
message(STATUS " Compiler        ${CMAKE_C_COMPILER_ID} ${CMAKE_C_COMPILER_VERSION}  (${CMAKE_C_COMPILER})")
message(STATUS " Build type      ${_vfft_bt}; ${_vfft_opt} ${VFFT_ISA_FLAGS_TXT}")
message(STATUS " Codelets        ${_ncodelets} files from the ${VFFT_ISA} tree, compiled once for every target")
if(VFFT_BUILD_FRONT)
    message(STATUS " Library         VectorFFT::vfft = ${CMAKE_SHARED_LIBRARY_PREFIX}vfft${CMAKE_SHARED_LIBRARY_SUFFIX} (the front), which loads ${CMAKE_SHARED_LIBRARY_PREFIX}vfft_avx512${CMAKE_SHARED_LIBRARY_SUFFIX} or ${CMAKE_SHARED_LIBRARY_PREFIX}vfft_avx2${CMAKE_SHARED_LIBRARY_SUFFIX} by the CPU; all three in ${PROJECT_BINARY_DIR}")
elseif(VFFT_BUILD_SHARED)
    message(STATUS " Library         VectorFFT::vfft = ${CMAKE_SHARED_LIBRARY_PREFIX}vfft${CMAKE_SHARED_LIBRARY_SUFFIX} (shared), in ${PROJECT_BINARY_DIR}")
else()
    message(STATUS " Library         VectorFFT::vfft = ${CMAKE_STATIC_LIBRARY_PREFIX}vfft${CMAKE_STATIC_LIBRARY_SUFFIX}, in ${PROJECT_BINARY_DIR}")
endif()
message(STATUS " Wisdom store    ${VFFT_LIB_STORE}  (compiled into the library)")
if(NOT VFFT_IS_TOP_LEVEL)
    message(STATUS " Parts           the library alone (built inside ${CMAKE_PROJECT_NAME})")
endif()
if(VFFT_BUILD_EXAMPLES)
    message(STATUS " Examples        ON: the guide's programs, in ${PROJECT_BINARY_DIR}/how-to-use/examples")
elseif(VFFT_IS_TOP_LEVEL)
    message(STATUS " Examples        OFF")
endif()
if(VFFT_BUILD_GAUNTLET)
    message(STATUS " Gauntlet        ON: cmake --build \"${PROJECT_BINARY_DIR}\" --target vfft-gauntlet -> ${PROJECT_BINARY_DIR}/gauntlet")
    if(VFFT_MKL_FOUND)
        set(_vfft_mkl_ver "")
        if(EXISTS "${MKL_INCLUDE_DIR}/mkl_version.h")
            file(STRINGS "${MKL_INCLUDE_DIR}/mkl_version.h" _vfft_mkl_l
                 REGEX "^#define[ \t]+__INTEL_MKL(_MINOR|_UPDATE)?__[ \t]+[0-9]+")
            set(_vfft_mkl_parts)
            foreach(_x IN LISTS _vfft_mkl_l)
                string(REGEX REPLACE "^#define[ \t]+__INTEL_MKL(_MINOR|_UPDATE)?__[ \t]+([0-9]+).*" "\\2" _x "${_x}")
                list(APPEND _vfft_mkl_parts "${_x}")
            endforeach()
            string(REPLACE ";" "." _vfft_mkl_ver "${_vfft_mkl_parts}")
            set(_vfft_mkl_ver "oneMKL ${_vfft_mkl_ver}, ")
        endif()
        message(STATUS "   MKL           found: ${_vfft_mkl_ver}${MKL_INCLUDE_DIR}; the MKL arm is built into the bench")
    else()
        message(STATUS "   MKL           not found: the tools are built without the MKL comparator")
    endif()
    if(WIN32)
        message(STATUS "   FFTW          loaded when a tool runs: VFFT_FFTW_DLL, else gauntlet/fftw/libfftw3-3.dll")
    else()
        message(STATUS "   FFTW          loaded when a tool runs: VFFT_FFTW_DLL, else the system's libfftw3")
    endif()
    message(STATUS "   Run           python gauntlet/gauntlet.py run --group pow2 --bin-dir ${PROJECT_BINARY_DIR}/gauntlet")
elseif(VFFT_IS_TOP_LEVEL)
    message(STATUS " Gauntlet        OFF")
endif()
if(VFFT_INSTALL)
    message(STATUS " Install         ON: cmake --install \"${PROJECT_BINARY_DIR}\" -> ${CMAKE_INSTALL_PREFIX} (data in ${VFFT_LIB_DATA_DIR})")
elseif(VFFT_IS_TOP_LEVEL)
    message(STATUS " Install         OFF")
endif()
if(VFFT_IS_TOP_LEVEL)
    message(STATUS " Build           cmake --build \"${PROJECT_BINARY_DIR}\"")
endif()
message(STATUS " Change the ISA  -DVFFT_ISA=auto|avx2|avx512   build for other machines: -DVFFT_NATIVE=OFF")
message(STATUS "${_vfft_bar}")
message(STATUS "")
