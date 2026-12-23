# real/rows/ — the real rows kinds `r2zr` and `r2zrb`: the row pass of a real plane

52 files. `radixN_z_r2zr_avx2.c` and `radixN_z_r2zr_bwd_avx2.c` at the
radices 4 to 16, odd and even: the kernel in one piece.
`radixN_z_r2zrb_avx2.c` and `radixN_z_r2zrb_bwd_avx2.c` at the composite
radices from 18 to 32, and at 36 and 40: the same kernel in two passes
(below). The forward: one call is the real
N-point DFT of every ROW of a row-major plane: row k's samples at
`zin[k*Ls + j]` (`Ls` = the row pitch in doubles), its CCE bins 0..N/2 at
`zout[2*(k*OLs + p)]` (`OLs` = the row pitch in complex, at least N/2 + 1).
The backward (2026-10-05): the CCE bins of every row (`zin[2*(k*Ls + p)]`,
`Ls` in complex) -> its N real samples at `zout[k*OLs + j]` (`OLs` in
doubles), unnormalized (N times x); the imaginary part of the DC slot, and
at an even N that of the Nyquist slot, is never read. `count` rows, at
least one; in place or out of place.

An odd N has the bins 0..(N-1)/2 and no Nyquist bin: its last slot is
complex. Its body is the direct form of an odd length (`cx_real.ml`).

A lane is a row. The arithmetic is the real leaf's (`cx_real.ml`: the
radix-2 recursion on real samples, real throughout, no fold and no
untangle), four rows per vector. The edges are the row-major ones:

- the load edge takes four rows' samples 4b..4b+3 as four vectors and
  transposes the block (two unpacks per row pair, one turn per sample), so a
  sample across the four rows is one vector; an N that is not a multiple of
  four takes its last one to three samples from an overlapping block at
  N - 4, so no load reads past the row;
- the store edge interleaves (re, im) per row over the slots 0..N/2, the DC
  slot, and at an even N the Nyquist slot, as (x, 0): slots pair up into
  one 256-bit store per row, a lone last slot leaves as per-row halves.

The backward's edges are the forward's, swapped: four rows' slot pairs (p,
p+1) load as four vectors and turn into the per-slot (re, im) lane vectors
(one 128-bit lane turn per row pair, one unpack per component; a lone last
slot loads as the half rows (0, 2) and (1, 3)); the sample vectors transpose
back into row blocks through the forward's load network (its own inverse),
the last two samples of N = 4m + 2 leaving as per-row halves. An odd N
stores its last samples again with the ones before them, as a block of
four that ends at the row's last sample (a pair in the two-row tail): the
samples stored twice get the same values.

Four rows per wide iteration, then two at VEX-128 through the row cursors
`x0`, `x1` (in) and `y0`, `y1` (out); a lone last row runs in both lanes on
its own row (the same values written twice).

IN PLACE (2026-12-03): a row's bins may land over its own samples (`zin ==
zout`, `Ls = 2 OLs`; the backward `OLs = 2 Ls`), the padded in-place plane of
the 2D and 3D real tiers. Three facts make that call exact: every iteration
loads its rows whole before it stores any of them (each bin needs every
sample, so the emitted order is all loads, the arithmetic, all stores); no
iteration reads a row another wrote (the lone last row no longer re-runs the
row before it, which in place holds that row's bins already); and the planes
are not `__restrict__` (the generator's `alias_tolerant`), so the compiler
keeps the loads ahead of the stores. Out of place the output is bitwise the
earlier kernels'.

## Two passes above 16 points: `r2zrb`

A transform of more than 16 points in one piece holds more values at once
than the 16 registers take, and the compiler moves the excess to and from
the stack. `r2zrb` cuts N = m p in two passes inside the kernel
(`gen_radix N --cil-r2zr --cil-split m.p`). Forward, pass 1 runs the m real
transforms of p points on the samples of each residue modulo m and parks
their half spectra in the array `S[]` of the function; pass 2 loads them
back and, for each bin of the short transforms, runs a complex transform of
m points across the m twiddled values, which gives the bins of the row
(`cx_real.ml`: `rcombine`). Backward, pass 1 is the inverse of that combine
(`rsplit_inv`) and pass 2 the m backward transforms of p points. The edges
are those of `r2zr`. A prime has no two factors, so 17, 19, 23, 29 and 31
have no kernel.

The split of each length is the fastest of its two-factor forms on a plane
of 16 and of 64 rows, forward and backward, out of place and in place
(i9-14900KF, the kernels built as the library builds them):

| N | 18 | 20 | 21 | 22 | 24 | 25 | 26 | 27 | 28 | 30 | 32 | 36 | 40 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| m x p | 6 x 3 | 5 x 4 | 7 x 3 | 2 x 11 | 8 x 3 | 5 x 5 | 2 x 13 | 3 x 9 | 4 x 7 | 6 x 5 | 4 x 8 | 12 x 3 | 5 x 8 |

Against the same kernel in one piece the plane is 3 to 12 % faster at 18,
20, 22, 24, 26, 28 and 32, and 26 to 60 % faster at 21, 25, 27 and 30, where
a factor is odd and the piece would pay the direct form of an odd length.
Three passes were slower than two at every length tried (27, 32, 36, 48).

36 and 40 have no kernel in one piece. Against the rows transformed one at
a time by a 1D real engine, which is what a plane ran before, the plane is
faster with the kernel in every case timed (16, 64 and 256 rows, forward and
backward, out of place and in place): by a third at 36 and by a fifth at 40
on average, most in place and least for the forward out of place on 64 rows
or more, where 40 is level. At 48 the best form (8 x 6) is slower than the
1D engine there, by 3 to 9 %, and faster elsewhere; 48 has no kernel.

## The kernels of 36 and 40 points ask for the rows they store: `--cil-own`

A rows kernel computes a whole iteration, four rows, and then stores them in
one run, behind the stores of its own to the stack. A core asks for the line
of a store only as the store nears the head of its store buffer, so where
another core holds the lines of the output, the run waits for them one line
after the other. On several threads that is the usual case: in R2C out of
place the pass along the first axis leaves every plane with all the workers,
and in C2R a caller that reads its result leaves it with the calling core.
The kernels of 36 and 40 points put the most stores of their own ahead of
the run and waited longest: a threaded volume ran slower with them than with
its rows one at a time.

With `--cil-own` the kernel asks, at the top of an iteration, for the lines
of the four rows that the iteration stores, for writing, and they travel
while it computes (`real_il.ml`: `own_rows`). The request is PREFETCHW, and
the function carries the `prfchw` target, so a build for other machines
holds the same instruction. A read prefetch does not serve: it does not
fetch a line that the core still holds shared, and C2R ran slower with one
than with no request.

Timed in one program against the same kernels without the request
(i9-14900KF; real transforms of rank 2 to 5 on 1, 2, 4 and 8 threads, with
and without a caller that reads the output between two executes): out of
place the transform is faster in every class, on one thread by a tenth or
more, and by three tenths on average where a caller reads the output of a
small C2R volume; in place it is level. The kernels of 4 to 32 points were
timed with the request too and do not take it: they are level where nobody
reads the output, and C2R out of place is 5 to 17 % slower on volumes of
many planes (64 x 64 x 24).

## Why it exists

In the row pass of a real plane the rows are a batch, and across a batch the
real symmetry is plain arithmetic: half the work of the complex transform,
on every lane. Measured on the i9-14900KF (2026-10-01), ns per row over 128
and 4096 rows: N = 16: 3.7 against 9.1 for the real mono called per row;
N = 32: 12.0-12.5 against 16.1-16.4 for the real pair. The transposes cost
1.6-2.1 ns a row inside L1 and nothing once the plane comes from L2. The
kernels stop at 40: at 48 points the gain over a row transformed alone by a
1D real engine is mixed (above), and at 64 the real pair is the faster row
engine (26 against 44-52).

Run by the 2D real tier's row passes (`src/core/il/rank2/il2d_real_plan.h`):
the forward a row engine of the r2c plan's own row race (`rx=lm`), the
backward the c2r plan's (`rx_c2r=lm`), each banked on the 2D real row.
Emitted by `generator/lib/gen/real_il.ml` (`gen_radix N --cil-r2zr`,
`--cil-bwd` for the backward) with the row address forms of
`lib/cx/cx_ir.ml` / `cx_render.ml`; rows in `corpus.ml`.

Regeneration: through `gen_set` to a temporary root (`--root`), never in
place; the folder a file lands in follows its kind (`Corpus.dir_of_file`),
and the law is byte identity against the shipped file. The map of the whole
tree, the two layouts and the rules are in [`../../README.md`](../../README.md).
