# Codelet tree

One folder per library, one folder per family, one per ISA:

    split/ztt/{avx2,avx512}                                   the SPLIT library's codelets
    zil/{avx2,avx512}/<engine folder>                          the IL library's (zil/README.md)

Every file opens with a header that says what the kernel computes, gives its
figures (operation counts, values alive at once, the compiler's stack traffic)
and names the command line that made it (`generator/lib/kernel/kernel_header.ml`);
the family a file belongs to is decided by that command line, not by its name. The folder a file lands in follows its quadrant (`Corpus.dir_of_quadrant`)
or, for zil, its kind (`Corpus.zil_folder`). The builds (`gauntlet/build.py`,
`CMakeLists.txt`) list the folders explicitly and fail loudly on an empty one.

Regenerate to a temporary root, never in place:

    generator/_build/default/bin/gen_set.exe --root <tmp> all
    generator/_build/default/bin/emit_zcp.exe --isa avx2 --dir <tmp>/zil/avx2/zcp
    generator/_build/default/bin/emit_fcp.exe --isa avx2_f32 --dir <tmp>/zil/avx2_f32/fcp

(the second writes the kernels of ZCP, which `gen_set` does not, into a folder that exists; it takes
`--isa avx2_f32` and `--isa avx512` for the other two sets. The third does the same for the kernels of
FCP, whose other set is `--isa avx512_f32`)

and compare with `generator/gates/full_corpus_gate.sh` (LF-canonical bytes).
