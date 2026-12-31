# fcp/: the kernels of FCP

273 files: every kernel of FCP, the engine of the float library for 1D complex transforms in natural
order, and for their contiguous batches, at the lengths without a prime factor above 19. Powers of two
have engines of their own. A larger prime factor, up to 191, is a stage too: one function in C serves all of
these radices, `src/core/il/rank1/il_flatcp_prime.h`.
A wisdom row names it: `il_route=fcp`. The engine is in `src/core/il/rank1/`, and `il_flatcp.h` there
says how it works.

64 of the files have the same butterflies over the columns of a plane. The float transforms of rank 2
to 7 run them, powers of two too: the walk is in `src/core/il/rank2/il2d_srow.h`, and a wisdom row names
its chain, `srow=`. The lane-major batches run them as well (`src/core/il/rank1/lm_batch_il.h`); there the
row names the chain as `chain=`.

`generator/bin/emit_fcp.ml` writes every file. The head of a file says what the kernel computes,
how its arrays lie in the memory, what one turn of its loop costs, and the command that wrote it.
`generator/generated/fcp_registry_avx2_f32.h` declares the kernels. `fcp_one_avx2_f32.c`, which holds
one constant, has neither figures nor a command.

| kernels | files | what they do | run by |
| --- | ---: | --- | --- |
| `fcp_whole_<N>` | 124 | a whole transform of N points, 62 lengths from 3 to 224, in one function without a loop | `il_flatcp_plan.h` |
| `radix<R>_fcp_first` | 44 | the first stage, without twiddles, on four neighbouring columns of the input at a time; it writes the results of a column side by side. R is 2 to 17, 19, 20, 21, 24, 25 or 28; 6, 9, 10 and those above 10 in two steps, the primes in one | `il_flatcp.h`, `il_flatcp_mt.h` |
| `radix<R>_fcp_middle` | 20 | a middle stage, in place on the work plane. R is 3, 4, 5, 7, 8, 9, 11, 13, 17 or 19 | the same |
| `radix<R>_fcp_last` | 20 | the last stage, from the work plane to the output, for the same radices | the same |
| `radix<R>_fcp_column_first` | 44 | a stage over the columns of a plane, without twiddles, for the radices of `first`: R rows of the plane, a vector of neighbouring columns at a time | `il2p.h`: `vfft_il2p_n1c_fn` |
| `radix<R>_fcp_column_later` | 20 | such a stage with twiddles, for the radices of `middle`; one call takes the groups of rows of several digits | `il2p.h`: `vfft_il2p_signed_col_fn` |
| `fcp_one` | 1 | the number 1, eight times: the factor of a fused operation that only adds. It is an object of its own, so that the compiler cannot see the value and make an addition of it | the other kernels |

A file whose name ends in `_bwd` is the backward transform. It reads the table of the forward one.

## The layout and the arithmetic

The values are interleaved everywhere, four in a vector. The first stage does the reordering of the
whole transform as it stores, so the later stages need one shuffle for each pair of legs, one for the
leg of radix 4 and 8 that has no partner, and no other. Radix 9 is 3 x 3 and has six pairs.

The digits of a stage are signed, so the legs k and R - k have twiddles that are conjugates. The two
legs are added and subtracted first, two fused operations apply the quotient of the sine and the
cosine, and the cosine goes into the constants of the butterfly that follows. The head of
`generator/lib/gen/fcp_stage.ml` has the formulas.

The radices 11, 13, 17 and 19 have too many constants for that, so there the sum and the difference of
two legs are multiplied by the cosine and the sine. Each result is then a sum over all pairs. The later
stages of radix 13, 17 and 19 split these sums into smaller ones over sums and differences of the pairs.
That puts additions in the place of products, and they run on the one arithmetic port that takes no
products. The first stages have their shuffles there and keep the plain sums, and so does radix 11.

Over columns no value moves to another place of a vector; only the real and the imaginary part of a value
change places. All columns of a row have the same twiddles. So the record of a digit has each constant
once, in 8 bytes, and the load spreads it over the vector.

## The sequence of the instructions

The kernels `first` of radix 3 to 10 and 12 and the later stages of radix 9, 13, 17 and 19 hold their
operations in a sequence that a search found by timing them on the P-core of an i9-14900KF:
`generator/lib/gen/fcp_orders.ml`. The kernels `column_first` have none, and neither has a kernel with
registers of 512 bits. These files turn off GCC's second scheduling pass, which would undo
the sequence, and those of radix 13, 17 and 19 one more setting that moves a value to the place of its
only use. The same module names the additions that a kernel writes as fused operations, because
those run on other ports. After a change of such a kernel its entries must be taken out of the tables by
hand; the kernel is then written in the sequence in which the generator built its operations, until
there is a new search.

## The generator

| module of `generator/lib/gen/` | what it holds |
| --- | --- |
| `zcp_ir.ml`, `zcp_file.ml` | the operations of a kernel and their C text; the frame of a file. They serve ZCP too |
| `fcp_stage.ml` | the stages |
| `fcp_orders.ml` | the sequences found by the search |
| `fcp_short.ml` | the whole transforms, and the list of their lengths |
| `fcp_columns.ml` | the stages over columns, and the lists of their radices |

`emit_fcp.exe --isa avx2_f32 --dir <folder>` writes all files into a folder that exists, `--kernel
<symbol>` one kernel, and `--header` the declarations. Write to a temporary folder and compare;
`generator/gates/full_corpus_gate.sh` does that for the whole corpus.

## AVX-512

`zil/avx512_f32/fcp/` has the same kernels under the names of the other instruction set
(`--isa avx512_f32`). A float library for AVX-512 runs those of a 1D transform in registers of 256 bits.
Those over columns are written for registers of 512 bits.
