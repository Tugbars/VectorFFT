# zcp/: the kernels of ZCP

174 files: every kernel of ZCP for AVX2 in double precision. ZCP is the engine of 1D complex
transforms of a power of two, 8 to 16,777,216 points, in natural order, and of their batches. Its
kernels for floats are in `zil/avx2_f32/zcp/`, and those for AVX-512 in `zil/avx512/zcp/`: the last
section says how they differ.
A wisdom row names it: `il_route=zcp` for one transform and for a contiguous batch of it, `zcp=`
for a lane-major batch. The engine is in `src/core/il/rank1/`, and `zcp.h` there says how it works.

`generator/bin/emit_zcp.ml` writes every file. The head of a file says what the kernel computes,
how its arrays lie in the memory, what one turn of its loop costs, and the command that wrote it.
`generator/generated/zcp_registry_avx2.h` declares the kernels. `zcp_one_avx2.c`, which holds one
constant, has neither figures nor a command.

| kernels | files | what they do | run by |
| --- | ---: | --- | --- |
| `zcp_n<N>_one`, `zcp_n<N>_batch`, `zcp_n512_same` | 18 | a whole transform of 8 to 128 or of 512 points; `batch` runs K of them, one after another in the memory | `zcp_plan.h` |
| `zcp_whole_<N>` | 6 | all stages of 256, 1,024 or 2,048 points in one function, the loop counts constant | `zcp.h` |
| `zcp_block_<radices>` | 12 | from 4,096 points on, and at 2,048 with one buffer: the first two or three stages, on four neighbouring columns of the input at a time | `zcp.h`, `zcp_mt.h` |
| `radix<R>_zcp_first<Q>` | 8 | the first stage where there are no line blocks; Q is the radix of the last stage | `zcp.h` |
| `radix<R>_zcp_mid`, `radix4_zcp_mid1` | 3 | a middle stage, in place on the work plane; `mid1` where a run has 4 points | `zcp.h` |
| `radix<R>_zcp_last`, `lasto`, `lastp`, `lastn` | 16 | the last stage: in place, to another array, the same with prefetches of its output, the same with stores past the caches | `zcp.h` |
| `radix<R>_zcp_pull`, `radix<R>_zcp_push` | 6 | on several threads: the first and the last of the later stages, on strips of 8 points | `zcp_mt.h` |
| `zcp_long_first_<A>`, `zcp_long_second_<A>`, `zcp_long_points64_*` | 22 | two passes over the memory, each a transform of A x 64 points along the columns: the step of A points of pass 1 and of pass 2, and the step of 64 points | `zcp_long.h` |
| `zcv_n<N>_k<K>` | 50 | K whole transforms of N = 8 to 128 points side by side | `zcv.h` |
| `radix<R>_zcv_first<V>`, `mid8`, `last8`, `lasto<V>` | 22 | the stages for V = 4 or 8 transforms side by side. The middle and the in-place last stage for 4 are kernels of one transform | `zcv.h` |
| `zcv_long_second_<A>_v<P>` | 10 | the step of A points of pass 2 for 4 (`v1`) or 8 (`v2`) transforms side by side | `zcp_long.h` |
| `zcp_one` | 1 | the number 1, four times: the factor of a fused operation that only adds. It is an object of its own, so that the compiler cannot see the value and make an addition of it | the other kernels |

R is 4 or 8. A file whose name ends in `_bwd` is the backward transform: the forward one with the
real and the imaginary parts exchanged as they are loaded and stored. The kernels between the first
and the last stage serve both directions and have no such twin.

## The layout

The caller's arrays are interleaved. The first stage writes a work plane of lines of 64 bytes: the
real parts of four values, then their imaginary parts, in the sequence 0, 2, 1, 3. With this sequence
the conversion on both ends needs only shuffles inside the 16-byte lanes. The last stage writes
interleaved values again. In a lane-major batch the four values of a line belong to four transforms.
The functions `zcp_n<N>_*` for whole transforms of 8 to 128 and of 512 points, and the short
batches `zcv_n<N>_k<K>`, stay interleaved throughout.

## The sequence of the instructions

Most stage kernels hold their operations in a sequence that a search found by timing them on the
P-core of an i9-14900KF. The sequences are tables of the generator, `generator/lib/gen/zcp_orders.ml`
and, for the functions of 8, 16 and 512 points, `zcp_short.ml`. These files turn off GCC's second
scheduling pass, which would undo the sequence. After a change of a kernel its entry must be taken
out of the table by hand; the kernel is then written in the sequence in which the generator built
its operations, until there is a new search.

## The generator

| module of `generator/lib/gen/` | what it holds |
| --- | --- |
| `zcp_ir.ml` | the operations of a kernel and their C text |
| `zcp_stage.ml` | the stages, the line blocks and the whole transforms of `zcp.h`, the stages of `zcv.h` |
| `zcp_orders.ml` | the sequences found by the search, for the stages and the line blocks |
| `zcp_short.ml`, `zcp_exact.ml` | the functions `zcp_n<N>_*` with their sequences, and the short batches; their constants |
| `zcp_long.ml` | the two passes |
| `zcp_file.ml` | the frame of a file and the header of the prototypes |

`emit_zcp.exe --isa avx2 --dir <folder>` writes all files into a folder that exists, `--kernel
<symbol>` one kernel, and `--header` the declarations. Write to a temporary folder and compare;
`generator/gates/full_corpus_gate.sh` does that for the whole corpus.

## The kernels for AVX-512

`zil/avx512/zcp/`, 71 files in double precision: the stages, the line blocks, the whole transforms of
256, 512, 1,024 and 2,048 points, and the stages for transforms side by side. There are no functions
for whole transforms of 8 to 128 points and no two passes. An AVX-512 build runs those lengths, and
the ones above 524,288 points, on its other engines.

| | AVX2 | AVX-512 |
| --- | --- | --- |
| a line of the work plane | 64 bytes: 4 real parts, then 4 imaginary parts | 128 bytes: 8 and 8 |
| the sequence of its values | 0, 2, 1, 3 | 0, 4, 1, 5, 2, 6, 3, 7 |
| the radix of the first stage | 4 or 8 | 8, whose run fills a line |
| V, the transforms side by side | 4 or 8 | 8 or 16 |
| a strip of 128 bytes | two lines | one line |
| the sequence of the instructions | found by a search | the one in which the generator built them |
