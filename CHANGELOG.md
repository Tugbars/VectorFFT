# Changelog

What changed from one release to the next, newest first. VectorFFT is in beta: a new
version can change how a function behaves, so compile your program again with each one.

## 0.99.0 beta (unreleased)

### New

- Single precision (the `vfftf_` functions, in a library built with `VFFT_ENABLE_FLOAT`): complex
  transforms (C2C) of rank 2 to 7 with every extent up to 16,777,216, such as 1024 x 1024,
  1920 x 1080, 100 x 100 x 100 or 16 x 16 x 16 x 16. Until now single precision
  served one dimension only. One transform, a contiguous batch or a lane-major batch (`howmany`
  above 1), out of place and in place, forward and backward, on one thread or several; for
  interleaved data in natural order, as at rank 1. An extent of 1 beside others is allowed.
  `vfftf_create` plans them by measuring and keeps the results in the wisdom folder in two new
  files, `wisdom2f_2d.txt` for rank 2 and `wisdom2f_3d.txt` for rank 3 to 7.
- Single precision: 1D complex transforms (C2C) of every length up to 16,777,216, primes too, such
  as 1000, 1009 or 44,100. Until now single precision served powers of two only. One transform, a
  contiguous batch or a lane-major batch, out of place and in place, forward and backward, on one
  thread or several.
- Single precision: with `VFFT_FLAG_ESTIMATE`, `vfftf_create` plans one 1D complex transform by
  formulas, from its length, the thread count and the sizes of the CPU's caches, at every length up
  to 16,777,216, out of place and in place, on one thread or several. `nthreads` is then the most
  that the plan uses: where threads would not save time, it runs on one. Nothing is measured, and no
  wisdom is read or written. Until now it refused the flag. It still does for a batch and for rank 2
  to 7, and without the flag it plans by measuring as before.
- The wisdom folder holds the single-precision plans of
  `docs/performance/benchmarks_v10_FP32_14900KF.md`, measured on the Intel Core i9-14900KF: 1D
  transforms, rank 2 to 7 and batches, at the thread counts timed there. It also holds those of
  every 1D length from 2 to 6,200 out of place on one thread, and of further sizes of rank 1 to 7,
  batches and thread counts. On that CPU `vfftf_create` serves these without measuring, except
  64 x 60 x 64 out of place on 8 threads.

### Faster

- Complex transforms (C2C) of a power of two in natural order in double precision, in a library
  built for AVX-512: the new kernels of 0.98.0 run them there too. One transform and contiguous
  batches from 512 to 524,288 points, and lane-major batches of 8, 16, 32 or 64 transforms from 256
  to 524,288 points, out of place and in place, on one thread or several. The results can differ
  from the earlier ones in the last bits.
  - With the estimate, the default planner, they are used at once. It keeps the earlier kernels for
    64 transforms side by side out of place on one thread, up to 8 MB of data.
  - The measuring planner measures a transform again once where its stored result names an earlier
    method, as with AVX2.
- With the estimate, on several threads: one complex transform of a power of two in double
  precision. How the work is divided among the threads now depends on the CPU: on Intel's each
  thread keeps longer pieces of the data, on AMD's the rows are shorter and threads are used from
  4,096 points on. The measuring planner tries both ways. One transform of 8,192 points in place
  on four or more threads goes back to the kernels from before 0.98.0 on Intel's CPUs.
- Single precision: lane-major batches (`howmany` above 1) of 1D complex transforms of 2 to 64
  points, above all batches of 2, 4, 8 or 16 points that fit the CPU's L1 data cache.
  `vfftf_create` now also times the form that works on the data itself, without copying it to a
  buffer and back, and keeps a result of its own for each placement. So a batch in place is
  measured once more; `VFFT_FLAG_RECALIBRATE` measures one out of place again. The magnitudes of
  one transform's input may add up to 1e29 there; 0.98.0 had no such limit for these batches.

### Fixed

With the measuring planner, a transform whose result an earlier version stored keeps that result;
`VFFT_FLAG_RECALIBRATE` measures it again.

- Transforms of rank 4 to 7, complex and real, on several threads with the measuring planner: while
  the planner timed the ways to use the threads, these could fall asleep between two runs. The
  threaded ways then read slower than they are, and a slower plan could be stored.
- 2D complex transforms (C2C) with a short first extent on several threads with the measuring
  planner: the planner timed such a plan, and the first create returned it, with stores that go
  past the cache, which is slower for a small plane. A slower plan could be stored.
- Lane-major batches, and real transforms of rank 4 to 7, on several threads with the measuring
  planner, where one thread turned out faster: a plan created from the stored result took another way
  through the data than the one that the planner had timed.
- On Windows, transforms of rank 2 to 7 and lane-major batches of 1D transforms with 2 GB of data
  and more: some sizes were computed in 32 bits, so a create could ask for far more memory than it
  needs, and refuse the transform.
- A `vfft_create` that runs out of memory: it could crash, return a 2D complex plan that computes
  wrong results, keep the memory that it had taken, or return NULL without the reason in
  `vfft_error()`. It now returns a plan that works, or NULL with the reason, and gives the memory
  back. On several threads the measuring planner could also store that a transform is faster on one
  thread, without having timed it. Now it stores no choice of the threads after such a shortage, and
  the next create measures it. At a length that is no power of two the measuring planner could also
  compute for hours after such a shortage; it now returns at once.
- `vfft_measure_configure()` had no effect on `vfftf_create()`, and `vfft_measure_describe()` and
  `vfft_measure_scopes()` did not report its measurements. They now serve both precisions, as
  `vfft_diagnostics.h` says.
- The single-precision library now removes the temporary files that an interrupted save of its
  results left in the wisdom folder, `wisdom2f_*.txt.tmp.*`. It removed those of the
  double-precision library instead.

## 0.98.0 beta (2026-12-28)

In short: complex transforms of a power of two run on new kernels, in double and in single
precision; the shapes that were still refused are served, among them real transforms of rank 4 to 7
in place; and the default planner chooses better when a small transform should use its threads.
Compile your program again: two structs of the header are larger.

### New

- Real transforms (R2C, C2R) of rank 4 to 7 in place: one transform, a contiguous batch and a
  lane-major batch (`howmany` above 1), on one thread or several, with the estimate and with
  the measuring planner. Until now these ranks were served out of place only, and an in-place
  request was refused. The buffer is laid out as at rank 2 and 3: every row of the last extent
  holds 2 x (last extent / 2 + 1) values, the real values first and the spectrum over them.
  In a contiguous batch each transform is such a block, one after another; in a lane-major
  batch a row holds 2 x (last extent / 2 + 1) x `howmany` values. `vfft_info()` gives the size
  of the buffer, and for one transform or a contiguous batch its `stride` is the distance from
  one row to the next. A backward transform (C2R) in place takes no work buffer of the size of
  the spectrum, which the out-of-place one does.
- Lane-major batches of real transforms (R2C, C2R, `howmany` above 1) whose last extent is odd
  or 2, such as 45 x 16, 2 x 4,096 or 64 x 225 x 8, at every rank from 1 to 7. Until now only
  an even last extent of at least 4 was served; these requests were refused. Out of place and
  in place, on one thread or several, with the estimate and with the measuring
  planner. An in-place plane holds 2 x (last extent / 2 + 1) values in every row of each
  transform, as for an even last extent. A last extent of 2, or an odd one up to 11, runs as one
  kernel over all the transforms of the batch; a longer one runs two transforms of the batch
  as one complex transform.
- Extents of 1 at rank 2 to 7, such as 64 x 1 x 64, 1 x 8 x 8, 8 x 8 x 1 or 4 x 1 x 4 x 8: complex
  transforms (C2C), and real ones (R2C, C2R) whose last extent is above 1. Until now such a
  request was refused, except C2C of 1 x N. An axis of one point transforms nothing, and the
  data lies as the data of the shape without it, so the plan is that of the shape without it:
  one transform or a batch of either geometry, out of place and in place, on one thread or
  several, with the estimate and with the measuring planner. For interleaved data in natural
  order. `vfft_info()` gives the sizes and the stride of the shape that was named. Two requests
  are still refused, each with its reason: a real transform whose last extent is 1, and a
  shape of one point in all.
- Transforms of rank 2 to 7 whose last extent is above 262,144 points, is not a power of two
  and cannot be split in two by the large-transform method, such as 4 x 262,147, 16 x 524,287
  or 2 x 3 x 262,202: complex (C2C) and, at an odd last extent, real (R2C, C2R). Until now such
  a request was refused, although a 1D transform of that length is served. With the estimate,
  the default planner: one transform or a batch of either geometry, out of place and in place,
  on one thread or several, up to a last extent of 16,777,216 points. The measuring planner
  (`VFFT_FLAG_PATIENT`) still refuses it, at once.
- Real transforms (R2C, C2R) of an odd length from 11,184,813 to 16,777,215 points that has a
  large prime factor, such as 12,000,017 or 16,777,213. Until now such a request was refused:
  the method that serves a long odd length of this kind stopped where its inner transform
  passed 16,777,216 points. With the estimate, the default planner, it now takes an inner
  transform of up to 33,554,432 points, as the complex transform does: one transform or a
  contiguous batch, out of place and in place, on one thread or several. A DCT-II or DCT-III of
  such a length is served with it. The measuring planner (`VFFT_FLAG_PATIENT`) still refuses
  these lengths, at once, and its message now names the default planner.

### Faster

- Complex transforms (C2C) of a power of two in natural order, 8 to 16,777,216 points, in double
  precision, in the library's AVX2 version: new kernels run them. One transform, contiguous
  batches, and lane-major batches of 4, 8, 16, 32 or 64 transforms, out of place and in place, on
  one thread or several. The same kernels run the rows of 2D and 3D complex transforms whose last
  extent is a power of two from 32 on, the last extent of lane-major batches of such transforms,
  and the powers of two inside long lengths that the library splits in two. The results can
  differ from the earlier ones in the last bits.
  - With the estimate, the default planner, they are used at once.
  - The measuring planner tries nothing else for one transform or a contiguous batch, so it has
    fewer plans to measure. A stored result that names an earlier method is measured again once,
    by the first create that needs it. Where the new result cannot be saved, and where the wisdom
    was measured on another CPU, the stored one is still used.
  - For the rows of a 2D or 3D transform, from 32 to 256 points, the measuring planner times the
    new kernels against the earlier ones that take several rows in one call. Each transform keeps
    what is faster in it.
  - Every other stored result stays valid and is still served: those of lane-major batches, those
    of 2D and 3D transforms, and how a contiguous batch uses its threads. `VFFT_FLAG_RECALIBRATE`
    measures them again.
- Complex transforms (C2C) of a power of two in natural order in single precision (the `vfftf_`
  functions), in the library's AVX2 version: the same new kernels run them, eight columns at a
  time. One transform and contiguous batches from 512 to 16,777,216 points, and lane-major batches
  of 8, 16, 32 or 64 transforms from 256 points on, out of place and in place, on one thread or
  several. A plan that `vfftf_create` stored for such a transform names the older kernels, so the
  first create measures it once more.
- The measuring planner takes less time for a 1D complex transform: it measures only the order that
  the request names. Until now it measured natural and scrambled order together. The other
  order is measured when a request names it for the first time.
- A 1D plan (one transform, or a lane-major batch) created for several threads whose work is so
  small that one thread does all of it: it is now called as fast as a plan created for one
  thread. Results are the same bit for bit.
- Transforms and batches that run on several threads: handing the work to the threads costs
  less, which shows most in batches of short transforms and in small planes. Results are the
  same bit for bit.
- 2D real transforms (R2C, C2R) in place on several threads, in a library built for other
  machines (`VFFT_NATIVE=OFF`), the ready-built benchmark programs among them. The rows are now
  fetched for writing before they are transformed, as in a library built for its own machine.
  Before, such a library fetched them for reading, and the memory that another core had written
  was then asked for twice. The new kernels for complex transforms of a power of two fetch their
  memory for writing in the same way. Results are the same bit for bit.
- With the estimate, the default planner: complex transforms (C2C) of a prime length N between
  262,144 and 8,388,608 points where N - 1 has no prime factor above 47, such as 268,913,
  786,433 or 2,099,521, and real transforms (R2C, C2R) of twice such a length. They now run as
  a convolution of N - 1 points (Rader's method), where they ran two transforms of more than
  twice that length. On one thread or several. The same for 13 prime lengths up to 1,024 points,
  such as 311, 523 or 593.
- With the estimate: transforms whose first extent is a prime that runs as a Rader step, complex
  and real, and lane-major batches of such transforms, with 1D transforms of a prime length
  among them. The first axis has two forms: the step over all the columns side by side, or the
  1D plan of its length on every column. The columns are the last extents multiplied together,
  times the transforms of a batch. One rule now chooses for 2D and 3D transforms, ranks 4 to 7
  and lane-major batches:
  - Where the prime less 1 has a prime factor so large that 8 columns of it exceed the CPU's L1
    data cache (above 384 with 48 KB of it, above 256 with 32 KB), such as 4,099 or 9,371: the
    1D plan on every column, with any number of columns, on one thread or several.
  - Where it has a smaller prime factor above 47, such as 293 or 1,031: the 1D plan where each
    thread has up to 3 columns.
  - At the other primes, such as 257, 1,009 or 2,053: the 1D plan where each thread has one
    column, such as 1,009 x 4 on 4 threads, and on several threads where each thread has 2 or 3
    columns and the columns are not a multiple of 4, such as 1,009 x 6 on 2 threads. Elsewhere
    the step runs over all the columns side by side.

  Before, a 2D or 3D transform with fewer columns than threads ran its first axis on one
  thread; a lane-major batch of complex transforms took the 1D plan with 2 transforms, or with
  few of them for its length; and a lane-major batch of real transforms never took it. A
  lane-major batch of real 1D transforms of twice a prime, such as 1,018 or 2,062 points, takes
  the 1D plan only where half its length less 1 has a prime factor above 47: on one thread as
  in the first two cases, and on several threads with fewer than 16 transforms.
- With the estimate, on several threads: transforms whose first extent has a long prime factor
  that runs as a Rader step, such as 4,801 x 64 or 9,439 x 128, complex and real, and lane-major
  batches of such a length. The step takes fewer columns at once where its work buffer would fill
  more than half of the CPU's L2 cache: with 2 MB of it, from a prime of about 2,000. Real planes
  with a shorter prime take more columns at once than before.
- Transforms that run a prime as a Rader step over 2 columns, or over an odd number of them:
  lane-major batches of 2, 3, 5 or 7 transforms of a prime length, such as 3 transforms of
  1,009 points; lane-major batches of real transforms of an odd length, which run two
  transforms as one complex transform, such as 6 transforms of 1,009 points; real 2D transforms
  with an odd number of columns in the spectrum, such as 1,009 x 8; and 1D transforms of such a
  prime times an odd number from 5, such as 1,285 points. The step now takes an odd number of
  columns as one group, where it ran the last column apart at nearly the cost of a group, and
  it copies each row in the same pieces that it reads back. With the estimate and with the
  measuring planner.
- With the estimate, on several threads: small lane-major batches whose first extent has a
  prime factor above 47 and whose first axis can run on one thread only, as with no more than
  4 columns (one cache line in double precision) on 2 or 3 threads: such as 4 transforms of
  1,009 points on 2 threads. The plan was still set up for several threads there. Such a batch
  now runs on one thread.
- With the estimate, on several threads: real 2D and 3D transforms whose first extent is 359, 587,
  643, 718, 719, 857 or 1,019, with fewer than 8 columns in the spectrum, such as 587 x 10. The
  first axis now runs on several threads, where it ran on one.
- On several threads: transforms that divide the columns of a plane among the threads, which
  are 2D and 3D transforms, complex and real, and lane-major batches. Where a row is a whole
  number of cache lines (a multiple of 4 columns in double precision), each thread now takes
  whole cache lines of it; before, two threads could work in the same cache line of every row.
  That happened mostly at 3, 5, 6 or 7 threads, and with few columns for each thread, such as
  16 transforms of 128 points on 7 threads. With fewer cache lines in a row than threads, fewer
  threads take part. With the estimate and with the measuring planner.
- With the estimate, on several threads: small lane-major batches of transforms with two or more
  dimensions (2D, 3D and ranks 4 to 7, complex and real), and lane-major batches of 1D real
  transforms with an odd length above 11. Such a batch is handed to the threads twice in every
  execute. It now runs on one thread while it fits the CPU's L1 data cache (for real transforms,
  their spectrum); before, it ran on several threads from half of that cache, where handing it
  over twice cost more than the threads saved. With 48 KB of L1 data cache: such as 3 transforms
  of 32 x 32, 6 transforms of 8 x 8 x 8, 16 real transforms of 64 x 2 or 128 real transforms of
  45 points. A batch whose first extent has a prime factor above 47, such as 4 transforms of
  127 x 4, runs on several threads from half of the L1 data cache, as before.
- With the estimate, on several threads: lane-major batches of 1D real transforms (R2C, C2R) of
  an even length with 16 transforms or more, but fewer than 8 for each thread, such as 16, 24 or
  32 transforms of 1,024 points on 7 threads. They now run on as many threads as get 8
  transforms each: 2 threads for 16 transforms, 3 for 24. Most of them ran on one thread before;
  those larger than the CPU's L2 cache ran on all the threads in a slower form.
- With the estimate: 3D real transforms (R2C, C2R), and the real transforms of rank 4 to 7 and
  the batches that run through them.
  - On several threads, where the first extent runs as one step, such as 4 or 8 (8 x 128 x 128):
    the first axis now runs in place. Before, each thread copied its columns into a work buffer
    and back, which only a first extent of two steps or more needs.
  - C2R on one thread can write the rows of the middle extent straight to their place, where
    the other form puts them in order with a pass of its own. Out of place this is now taken
    where the middle extent runs in two steps or more, such as 24, 48 or 128, and the last
    extent is above 2. In place it was taken on every volume; it is now taken where it saves
    that pass or a copy of each plane. Where the rows of the last extent run several at a time
    (a last extent of 4 to 16, or a composite one from 18 to 32), it is taken only where a
    plane of the spectrum, the middle extent times half the last, is larger than a quarter of
    the CPU's L1 data cache; on a smaller plane the other form is the faster one. With 48 KB of
    it: with 128 x 16 as the last two extents, and not with 128 x 8 or 48 x 16.
  - A request for several threads on a volume small enough to run on one thread now gets the
    plan of one thread. Before, such a volume missed the choices made for one thread.
- With the estimate, on several threads: small complex transforms (C2C) of rank 3 to 7, and
  small 3D real transforms (R2C, C2R) whose last extent is 4 to 16 or a composite number from
  18 to 32, with the real transforms of rank 4 to 7 that run through them. They now stay on one
  thread until the share of the transform that the other threads take is larger than the
  CPU's L1 data cache. With 48 KB of it, a complex transform threads above 6,144 points on 2
  threads, above 4,096 on 4 and above about 3,500 on 8; before, it threaded above 2,048
  points, where the threads cost more time than they saved.
- Real transforms (R2C, C2R) of rank 2 to 7 whose last extent is 5, 7, 9, 11, 13, 14 or 15,
  a composite number from 18 to 30 (18, 20, 21, 22, 24, 25, 26, 27, 28 or 30), 36 or 40, such as
  64 x 9, 15 x 15 x 15, 64 x 24 or 20 x 20 x 20, out of place and in place. Their rows now run
  several at a time, one row in each lane of a vector, as rows of 4, 6, 8, 10, 12, 16 and 32
  points did already; before, each such row was transformed alone. Rows of 32 points now
  run a faster form of that pass. With the estimate: on one
  thread, and on several threads where a plane of the transform fits half of the CPU's L1
  data cache (with 48 KB of it: such as 64 x 15, or the planes of 15 x 15 x 15). The
  measuring planner times this form too; a transform whose choice is already in the wisdom
  keeps that choice.
- Real forward transforms (R2C) of rank 3 to 7 out of place on several threads. A thread
  writes each plane of the spectrum into memory that the other threads hold from the pass
  before, and it now asks for that memory before it transforms the rows of the plane, where
  it waited for it piece by piece while it wrote. Transforms whose last extent is 36 or 40
  gain most, such as 16 x 16 x 36, 4 x 128 x 40 or 4 x 16 x 16 x 36: on several threads they
  ran slower with the rows several at a time than with each row alone, and are now faster
  than that. Other last extents with rows several at a time gain too.
- Real transforms whose last extent is 36 or 40 (R2C and C2R of rank 2 to 7, out of place). The
  kernel that transforms the rows several at a time now asks for the memory of the rows it is
  about to write before it computes them, where it waited for that memory piece by piece while
  it wrote. The transform is faster on one thread too. On several threads a backward transform
  (C2R) whose result the program reads before it runs the next one gains most: it ran slower
  with the rows several at a time than with each row alone, and is now faster than that.
- With the estimate: lane-major batches (`howmany` above 1) of 1D complex transforms (C2C) in
  natural order whose length is a power of two from 32,768 points up, or has a large power of
  two in it, such as 3,328, 24,576 or 393,216 points; and lane-major batches of rank 2 and 3
  with such a length as their last extent, or as their first extent over few values, such as
  4 x 65,536 or 65,536 x 4. The steps of such a transform read rows that lie a power of two
  apart, and a CPU cache keeps only a few rows at such distances. The transform is now divided
  so that a step reads no more rows at once than the cache keeps; before, a step lost rows it
  still needed and read them again. The division follows the size and the ways of the CPU's
  L1 and L2 caches. On one thread or several, out of place and in place. Real transforms
  (R2C, C2R) whose first extent is a power of two from 32,768 points up, over few values,
  gain in the same way: lane-major batches of rank 2 and 3, such as 65,536 x 8 or 131,072 x 4,
  and one transform of rank 4 to 7, such as 65,536 x 2 x 2 x 4.
- 2D transforms (C2C, R2C, C2R) on several threads. Each pass over the plane reads and writes
  memory that the other threads hold from the pass before. A thread now asks for the memory of
  its next step while it computes the current one; before, it waited for that memory piece by
  piece. Small planes gain most, and planes whose last extent holds a large power of two, such
  as 256 or 768, gain least. With the estimate and with the measuring planner.
- With the estimate, on several threads: small 2D complex transforms (C2C). Whether a transform
  uses the threads now depends on how much of its data the other threads take over, against the
  size of the CPU's L1 data cache. With 48 KB of it:
  - Extents with no prime factor above 7, such as 48 x 48: above 38 KB of data on 2 threads,
    26 KB on 4 and 22 KB on 8. With a larger prime factor, such as 44 x 44, the limits are lower.
    Before, the limit was 24 or 48 KB, after the extents and the number of threads.
  - Some transforms, such as 16 x 256 or 256 x 16, run through a work buffer that all the
    threads share. They use the threads above 64 KB on 2 threads, 43 KB on 4 and 37 KB on 8.
  - A transform that stays on one thread now gets the plan of a request for one thread. Before,
    it missed the choices made for one thread.
- With the estimate, on several threads: small 2D real transforms (R2C, C2R). A transform now
  stays on one thread until the threads save more than it costs to hand them the data, and
  where that is depends on its rows and on the number of threads. With 48 KB of L1 data cache,
  counted in the bytes of the spectrum, 16 x N1 x (N2 / 2 + 1):
  - Rows that run several at a time (a last extent of 4 to 16, a composite number from 18 to
    32, 36 or 40), such as 256 x 16 or 192 x 30: one thread up to 384 KB on 2 threads, 153 KB
    on 4 and 118 KB on 8, and up to half of that where the first extent has a prime factor
    above 7. Before, such a transform threaded above 24 KB, and lost the fast row pass with it.
  - Every other transform with an even last extent, such as 64 x 64 or 16 x 256: one thread
    up to 48 KB on 2 threads, 32 KB on 4 and 27 KB on 8, where it threaded above 24 KB.
  - Any other odd last extent from 17 points: the rows of a composite one, such as 3 x 125 or
    8 x 63, run on one thread while the transform does; before, they were handed to the
    threads on any transform, however small. Such a transform now threads above 19 KB on 2
    threads, 13 KB on 4 and 11 KB on 8, where it threaded its columns above 24 KB.
  - An even last extent with a prime factor above 47, such as 25 x 122: threads above the same
    limits, where it waited for 24 KB.

### Changed: adjust your program

- `vfft_config_t` and `vfft_info_t` have room for later versions: words named `reserved` at
  their end, six and eight of them, so both structs are larger (128 bytes each on a 64-bit
  system). Compile your program again. Zero a `vfft_config_t` before you set its fields
  (`vfft_config_t c = {0};`), as the header has always asked: `vfft_create()` now refuses a
  configuration whose reserved words are not zero, and says so through `vfft_error()`.

### Fixed

- On Windows with GCC the build stopped at the step that aligns the kernels' stack frames when
  the path of the build folder contained a space, such as C:/Users/First Last/VectorFFT/build.
  It now builds there.

### Performance results

- `tests/performance_results/README.md` holds a new run of the regression test on the Intel
  Core i9-14900KF, with the estimate against Intel MKL, taken on 2026-12-23 and 24. Its
  records are the folders `regression_1d_avx2_2026-12-24`, `regression_2d_avx2_2026-12-24`
  and `regression_3d_avx2_2026-12-24`; the run of 2026-11-20 and 21 on that CPU, and its
  folders, are removed. New in it: the tables of single transforms have 2 threads beside 1, 4
  and 8, and the real transforms (R2C, C2R) of rank 1 to 3 have a table of their own at 1, 2,
  4 and 8 threads. The results on the AMD Ryzen 7 9800X3D and those of rank 4 to 7 are as
  they were. Cells whose plan a later change under Faster alters were timed again with it,
  until 2026-12-27. Still to be timed again are the 2D transforms on several threads, with the
  changes to how they fetch their memory and to when they use the threads.

## 0.95.0 beta (2026-12-16)

### Faster

- 2D real backward transforms (C2R) on several threads whose last extent is odd, such as
  512 x 2,039, 128 x 509 or 2,187 x 507: their rows now run on every thread, where only the
  column pass did. With the measuring planner and with `VFFT_FLAG_ESTIMATE`.
- With `VFFT_FLAG_ESTIMATE`, on several threads: 1D real transforms (R2C, C2R) from about
  524,288 points up whose half is not a power of two and has no prime factor above 47, such
  as 525,000, 1,058,400 or 8,403,500. The measuring planner already ran them this way.
- With `VFFT_FLAG_ESTIMATE`, on several threads: 2D real transforms (R2C, C2R) on planes
  larger than the CPU's L3 cache whose column length has a prime factor above 47, such as
  2,049 x 4,096 or 514 x 16,383, and tall planes larger than the L3 cache, such as
  8,192 x 1,024 or 8,193 x 1,018.
- Real transforms (R2C, C2R) whose first extent is computed with Bluestein's method (some
  lengths with a large prime factor, such as 2,063, 2,809 or 8,219): 2D and 3D transforms,
  ranks 4 to 7 and lane-major batches, on one thread or several, with the measuring planner
  and with `VFFT_FLAG_ESTIMATE`. That axis now runs as it does in complex transforms, through
  the 1D plan of its length on every column. 3D transforms with such a first extent now run on
  several threads, where they ran on one. With the measuring planner, the first create of such
  a transform times the new pass once and keeps the result in the wisdom.
- 2D real transforms (R2C, C2R) on several threads whose last extent is odd and short, such
  as 7 x 7, 9 x 9 or 15 x 15: their rows run on one thread where handing such short rows to
  the other threads cost more than it saved. With `VFFT_FLAG_ESTIMATE` (a last extent of at
  most 15 on a plane within half the CPU's L1 data cache) and with the measuring planner, which
  now times that form too.
- With `VFFT_FLAG_ESTIMATE`, on several threads: complex transforms (C2C) whose first axis is
  computed through the 1D plan of its length (lengths with a large prime factor, such as 359,
  2,063 or 8,219), 2D transforms of at least 8 columns and lane-major batches of at least 8
  columns across: that axis now runs on every thread, and with it the rest of the transform,
  where the whole transform ran on one. The measuring planner already ran them this way.
- On several threads: transforms whose first axis is computed through the 1D plan of its
  length (lengths with a large prime factor, such as 2,063, 4,099 or 8,219) and has fewer than
  four columns per thread, such as a 2,063 x 8 plane or a lane-major batch of 16 transforms of
  4,099 points on 8 threads: that axis now runs on every thread, where it ran on one thread
  for every four columns. Complex and real transforms (C2C, R2C, C2R) of every rank and
  lane-major batches, in place and out of place, with the measuring planner and with
  `VFFT_FLAG_ESTIMATE`, wherever the plan runs that axis on several threads.
- With `VFFT_FLAG_ESTIMATE`, on several threads: transforms whose first axis is computed
  through the 1D plan of its length (lengths with a large prime factor, such as 1,019, 2,063
  or 4,079) now run that axis on several threads from 2 columns: 2D complex transforms (C2C)
  of 2 to 7 columns, complex lane-major batches of 2 to 7 transforms across, and real
  lane-major batches (R2C, C2R) of fewer than 8 transforms per thread, which ran that axis on
  one thread. The measuring planner times both.
- With `VFFT_FLAG_ESTIMATE`, on several threads: complex lane-major batches over a prime length
  whose first pass is a Rader step, such as 1,153, 2,311 or 7,681, now run through the 1D plan
  of that length up to 2 transforms per thread, where the Rader step took them from 3
  transforms (more for some lengths). The measuring planner times both.
- Lane-major batches in natural order: complex batches (C2C) of every rank and the first
  axis of real 2D and 3D batches (R2C, C2R), at any length that has a chain of factors, such
  as 4,096, 3,000, 1,215 or 4,124 points. Their first axis now gathers the input into the
  output in one pass and runs every other step in place, where it moved the data through
  scratch memory twice. Both directions, both placements, on one thread or several, in FP64
  and in FP32.
- With the measuring planner, the same batches: every factorization of the first axis is now
  timed in every form that axis can run in, at the thread count of the request, including
  the threaded forms. The factorization that serves best on one thread is no longer assumed
  for several threads. This machine's stored plans for these batches were made for the old
  pass: those of the batches its benchmarks run are timed again with the new pass, the others
  are removed, so a first create plans them again.
- With the measuring planner, the same batches whose first axis starts with a step of Rader's
  method on one of its prime factors, such as 4,124 or 65,984 points: the planner now also
  times that axis through the 1D plan of its length, which serves some of them better, as it
  does where the length is the prime itself. Rader's method is now timed in the form the batch
  runs it in, on one thread or several.
- 2D real backward transforms (C2R) in place whose last extent is 4, 6, 8, 10, 12, 16 or 32,
  such as 15 x 16, 31 x 4 or 9 x 6, and batches of such planes in place: their rows can now
  run through the kernel that transforms many rows in one call, as out of place, where the
  in-place plan transformed them one by one. With `VFFT_FLAG_ESTIMATE` on one thread, and
  with the measuring planner, which now times that kernel in place too.
- 2D real backward transforms (C2R) with `VFFT_FLAG_ESTIMATE` on one thread whose rows run
  through that kernel, and the planes of such 3D transforms: on a plane that fits the
  processor's level-2 cache the column pass and the row pass now run one after the other;
  they are interleaved only on larger planes, where that saves a trip to memory.
- Small 2D real transforms planned by measuring on several threads: the planner now also
  times their rows on one thread, which serves where handing the plane to the other threads
  costs more than its rows.
- 2D and 3D real transforms planned by measuring whose first extent is a prime that Rader's
  method serves: the planner now also times the prime column pass that complex transforms
  already weigh against Rader's method, which wins at the larger primes and on several
  threads.
- 2D real transforms (R2C, C2R) created for several threads whose plan runs on one thread
  anyway, such as 6 x 6 or 16 x 16: a call now costs what a one-thread plan's call costs.
- 2D real backward transforms (C2R) on several threads, in place and out of place: the column
  pass now works in the spectrum's own buffer instead of a second plane of the same size, and
  the rows read it there. Planes from a few megabytes up gain most, such as 2,058 x 2,058,
  4,374 x 1,050 or 8,750 x 588. Out of place, 3D real backward transforms (C2R) now work in
  their input too, on one thread or several.
- 3D real backward transforms (C2R) in place on several threads, such as 128 x 256 x 256 or
  331 x 128 x 128: the first axis now leaves the planes in their order, where a separate pass put
  them back in order. With the measuring planner and with `VFFT_FLAG_ESTIMATE`.
- 3D real backward transforms (C2R) in place: each plane is now transformed where it lies in
  the volume, where it was transformed in a separate plane and copied back. On several threads,
  such as 64 x 512 x 512 or 10 x 420 x 525, and on one thread for volumes larger than the L3
  cache and volumes whose first extent is computed with Rader's or Bluestein's method, such as
  225 x 225 x 225 or 131 x 64 x 64. With the measuring planner and with `VFFT_FLAG_ESTIMATE`.
- 2D real backward transforms (C2R) in place on one thread, such as 6 x 1,050 or 10 x 270,
  and on several threads, in place and out of place, where the column length is a large prime,
  such as 1,019 x 2,048: the column pass now works in the spectrum's own buffer there too, so
  each row is transformed where it lies instead of first being copied back from a second plane.
- 2D and 3D real forward transforms (R2C) in place whose last extent is 4, 6, 8, 10, 12, 16 or
  32, such as 1,024 x 16, 10 x 10 x 10 or 210 x 75 x 10: their rows now run through the kernel
  that transforms many rows in one call, as out of place, where the in-place plan transformed
  them one by one: 2D on one thread, 3D on one thread or several. With `VFFT_FLAG_ESTIMATE` and
  with the measuring planner, which now times that kernel in place too.
- With `VFFT_FLAG_ESTIMATE`, on several threads: 2D real transforms (R2C, C2R), in place and
  out of place, on planes that fit in half the CPU's L1 data cache and whose last extent is 4,
  6, 8, 10, 12, 16 or 32, such as 16 x 16, 32 x 32 or 128 x 8: their rows now run on one thread
  through the kernel that transforms many rows in one call, where each row went through its own
  1D plan.
- 2D complex transforms (C2C) in place on several threads, on planes such as 150 x 588,
  270 x 588, 525 x 135 or 588 x 588 at 8 threads: each thread's column pass now takes its
  columns in the order that keeps the columns its neighbour has finished out of its way, so the
  row pass that follows no longer waits on them. With the measuring planner and with
  `VFFT_FLAG_ESTIMATE`.
- 1D backward transforms, complex (C2C) and real (C2R), on several threads, at many long
  lengths with a prime factor above 47: complex lengths such as 103,875, 131,070 or 262,143,
  and real lengths of twice those. Every thread now moves its own part of the data while it
  computes, where one thread copied all of it first. In place and out of place, with the
  measuring planner and with `VFFT_FLAG_ESTIMATE`.
- With `VFFT_FLAG_ESTIMATE`, on several threads: 1D complex transforms (C2C) of prime lengths
  from about 131,072 points up, such as 178,021, 685,621 or 2,335,637, and 1D real transforms
  (R2C, C2R) of prime lengths from about 175,000 points up and of twice a prime from about
  262,144 points up. The steps around their inner transform now run on every thread, where one
  thread did them.
- On several threads: 1D complex transforms (C2C) of some composite lengths from 4,096 points
  up with a prime factor above 47, such as 4,122, 13,362 or 84,281, and 1D real transforms
  (R2C, C2R) of twice such a length. With `VFFT_FLAG_ESTIMATE` the length is now divided so
  that the prime factor stands alone where that serves it better, and so that the threads
  finish together. The measuring planner now always times that division too.
- With `VFFT_FLAG_ESTIMATE`, on several threads: 1D complex transforms (C2C) of many lengths
  from a few thousand points up without a prime factor above 47, such as 6,699, 7,752 or
  162,811, and 1D real transforms (R2C, C2R) of twice such a length, such as 13,090, 31,122 or
  56,848: each thread now writes a part of the output of its own, where several threads wrote
  into the same cache lines.
- With `VFFT_FLAG_ESTIMATE`, on several threads: 1D real transforms (R2C, C2R) of many even
  lengths, such as 24,682, 36,120 or 41,850: the complex transform of half the length inside
  them now runs on every thread, where it ran on one.
- With `VFFT_FLAG_ESTIMATE`, on several threads: 2D real transforms (R2C, C2R) whose column
  length is a prime that Rader's method serves, with few columns per thread, such as
  1,987 x 10, 2,503 x 4 or 7,027 x 8, or at some larger primes, such as 28,687, with any number
  of columns: the columns now run through the 1D plan of their length, one after the other.
- With `VFFT_FLAG_ESTIMATE`, on one thread or several: 1D complex transforms (C2C) of some
  prime lengths between 8,388,608 and 16,777,216 points, such as 13,191,323 or 16,222,483, and
  1D real transforms (R2C, C2R) of twice such a length. They now run through Bluestein's method,
  which could not reach them before.

### Changed: adjust your program

- `vfft_create()` without a planning flag now plans with the estimate, as `VFFT_FLAG_ESTIMATE`
  does: it times nothing and neither reads nor writes the wisdom, so `wisdom_dir` serves only
  the measuring planner. `VFFT_FLAG_PATIENT` and `VFFT_FLAG_RECALIBRATE` select the measuring
  planner. This holds for the DCT and the DST too; the split layout and `vfftf_create()` still
  plan by measuring. A request that the estimate refuses is refused; it is not planned by
  measuring in its place.
  The estimate's messages now start with `vfft_create: estimate:`, and the checks on
  `wisdom_dir` (an empty string, a name that is too long, too many folders open) apply to every
  create.
- An out-of-place C2R plan may now overwrite its input, the spectrum, as an in-place plan
  does. Create the plan with the new flag `VFFT_FLAG_PRESERVE_INPUT` to keep it; `vfft_create()`
  refuses that flag together with `VFFT_FLAG_DESTROY_INPUT`. Every other out-of-place plan
  still keeps its input unless created with `VFFT_FLAG_DESTROY_INPUT`. The DFTI interface keeps
  the input under its default `DFTI_AVOID`, as before.
- `vfft_execute()` and `vfftf_execute()` take their input as `void *in` (it was
  `const void *in`): a C2R plan may write into it. A `const` input buffer now needs a
  writable copy.
- With `VFFT_FLAG_ESTIMATE`, a create whose plan cannot be built as the formulas wrote it now
  refuses at once and times nothing, where it timed candidates first, for up to tens of
  seconds. The `VFFT_*` environment variables that steer the measuring planner no longer make
  such a create refuse: it ignores them. When memory runs out during such a create, it refuses
  and `vfft_error()` names the allocation that failed.
- With `VFFT_FLAG_ESTIMATE`, complex transforms (C2C) of rank 2 and 3 in `VFFT_ORDER_SCRAMBLED`
  are now planned as in natural order, which scrambled order allows, where they were refused.
  With the measuring planner they keep their scrambled plan.
- With `VFFT_FLAG_ESTIMATE`, `VFFT_FLAG_OWN_PITCH` on an in-place 2D or 3D real transform is
  now served, at the tight row pitch of 2 x (last extent / 2 + 1) values, where it was refused.
  The measuring planner may still choose a wider pitch: an in-place 2 x 508 gets 510 values
  from the estimate and 526 from the measuring planner.
- On Windows, the library's DLL, or a DLL that contains the library, stays in memory until the
  program ends once a plan for several threads has been created in it: `FreeLibrary()` still
  succeeds, but the file of the DLL cannot be replaced while the program runs. On Linux,
  `dlclose()` ends the library's threads and unloads it.

### Fixed

- With `VFFT_FLAG_ESTIMATE`, `vfft_create()` refused 2D real forward transforms (R2C) whose
  column length is computed with Bluestein's method, such as 2,063 x 263 or 8,219 x 557: on
  one thread or several, out of place or in place. C2R and complex transforms were not
  affected.
- With `VFFT_FLAG_ESTIMATE`, `vfft_create()` refused some 2D real forward transforms (R2C) on
  one thread, out of place, whose last extent is an odd prime up to 2,048 and whose first
  extent is twice a length computed with Bluestein's method, such as 4,126 x 127,
  718 x 127 or 1,174 x 61.
- `vfft_destroy()` left part of a plan's memory allocated (a few megabytes a plan) for 2D
  complex transforms on several threads, one transform or a contiguous batch, whose first
  extent is computed with Bluestein's method, such as 2,063 x 64.
- Lane-major batches, interleaved or split, planned by measuring without a stored plan of
  their own, such as 8 transforms of 4,096 points: the create took the factorization stored
  for the contiguous batch of the same length and count without timing it, and stored
  nothing, so every create timed the batch's other choices again. Such a batch is now planned
  for its own layout once and kept in the wisdom.
- 2D real transforms (R2C, C2R) planned by measuring on several threads where the planner
  runs the rows on one thread, such as 6 x 6 or 64 x 32: the plan returned by the create
  that measured them ran the rows on every thread. The plan saved in the wisdom was right,
  so later creates were not affected.
- With `VFFT_FLAG_ESTIMATE`, `vfft_create()` timed candidates, for up to tens of seconds, and
  then refused some transforms whose plan runs a long chain of factors over a column: 1D
  complex transforms such as 220,555, 400,000 or 769,600 points, 2D complex transforms such as
  625 x 64, 3D transforms such as 10 x 525 x 420 on several threads, and, on processors with a
  32 KB L1 data cache, 2D and 3D transforms with sides such as 162, 270, 378 or 729. They are
  now planned without timing anything.
- With `VFFT_FLAG_ESTIMATE`, `vfft_create()` could refuse a transform it serves when another
  thread called `vfft_measure_begin()`, or loaded the wisdom for the first time, during the
  create.
- With `VFFT_FLAG_ESTIMATE`, on several threads, `vfft_create()` timed candidates and then
  refused some lane-major batches, such as 2 transforms of 1,000 x 1,000 on 6 threads, and some
  contiguous real batches of rank 4 to 7. They are now planned without timing anything. The
  measuring planner now also times the wider forms these batches can run in on several threads.
- With `VFFT_FLAG_ESTIMATE`, on several threads, `vfft_create()` refused 2D real transforms
  (R2C, C2R) whose last extent is twice a prime above 262,144, such as 3 x 524,294, after
  timing candidates, and 1D real transforms whose half is a prime above 8,388,608, such as
  17,468,834 points. They are now planned.
- With `VFFT_FLAG_ESTIMATE`, `vfft_create()` timed candidates and then refused some 3D real
  transforms (R2C, C2R) whose second extent is computed with Bluestein's method, such as
  25 x 19,963 x 2 on 8 threads. They are now planned without timing anything.
- With `VFFT_FLAG_ESTIMATE`, `vfft_create()` refused 1D complex transforms of prime lengths
  above 8,388,608 points that Bluestein's method could not reach, such as 10,429,337 or
  16,777,421, and some real transforms of more than 16,777,216 points, such as 16,777,804,
  which the measuring planner served. They are now planned. Plans that run a step of Rader's
  method on several threads now keep its work memory only for the threads that run it.
- With `VFFT_FLAG_ESTIMATE`, `vfft_create()` refused transforms with an extent of 1, such as
  1 x 9, 1 x 2,187 or 1 x 65,537, and transforms whose columns have a prime length above
  8,388,608, such as 12,360,917 x 2. They are now planned.
- With `VFFT_FLAG_ESTIMATE`, `vfft_create()` refused 1D complex transforms in
  `VFFT_ORDER_SCRAMBLED` of lengths from 8,388,609 to 16,777,216 points with a prime factor
  above 47, such as 8,388,610 or 8,501,600, with a message that called the length prime. They
  are now planned.
- With `VFFT_FLAG_ESTIMATE`, `vfft_create()` timed candidates and then refused real transforms
  (R2C, C2R) of rank 2 to 7 whose last extent is odd, from 174,765 to 11,184,811, and whose
  rows are computed with Bluestein's method, such as 2 x 2 x 219,201. They are now planned
  without timing anything.
- Plans on several threads in a process that may use only some of the machine's CPUs, such as a
  job limited to CPUs 8 to 15: the library placed its threads from the machine's first core on,
  also on CPUs that the process may not use. That could make executes many times slower, and a
  create by the measuring planner could run for minutes without finishing. The threads now run
  on the CPUs that the process may use, one on each core first.
- Plans with more threads than the processor has physical cores, such as 16 threads on 8 cores:
  the threads past the number of cores had no CPU of their own, and executes took many times
  longer. Each thread now has its own logical CPU, as long as the process has one for it. On
  Linux, on processors that number the two logical CPUs of a core far apart, such as 0 and 8,
  a plan with more than half as many threads as cores put two threads on some cores and left
  others idle; each core now gets one thread before any gets a second.
- When the system refused to start a thread, because of a limit on the threads or the memory of
  the process, a program with a plan for several threads hung. `vfft_create()` now refuses such
  a plan, and `vfft_error()` says how many threads the system started.
- On Linux, in a child process made with `fork()` after its parent had created a plan for
  several threads, the first execute on several threads never returned. The child now starts
  threads of its own.
- A program crashed when it unloaded the library, or the DLL or shared object that contains it,
  while a plan for several threads was alive.
- `vfft_info()` and `vfftf_info()` gave in `cores` the performance cores of the whole machine,
  also to a process that may use only some of them, such as one in a container or a cluster job
  limited to certain CPUs, or one with a CPU affinity set. A program that took its thread count
  from `cores`, or used the DFTI interface with its default count, could then run more threads
  than it had CPUs, which made it many times slower. `cores` now counts the performance cores
  that the process may use. A limit on CPU time, such as that of `docker run --cpus`, does not
  change it.
- `vfft_create()` refused many 1D complex transforms (C2C) of lengths between 8,388,608 and
  16,777,216 points with a prime factor above 47, such as the prime 9,522,133 or the composite
  10,601,330, and 1D real transforms (R2C, C2R) of twice such a length. They are now planned.
  The measuring planner can take tens of minutes for one of them.

## 0.9.0 beta (2026-11-25)

### New

- Complex transforms (C2C) of rank 4 to 7: `rank` in `vfft_config_t` goes up to 7 and `n`
  holds seven extents. Interleaved layout, natural order, out of place or in place, on one
  thread or several, with the measuring planner or with `VFFT_FLAG_ESTIMATE`.
- Batches of complex transforms of rank 4 to 7 (`howmany` above 1): contiguous transforms by
  default, or lane-major with `VFFT_BATCH_LANE_MAJOR`.
- Real transforms (R2C, C2R) of rank 4 to 7, out of place, on one thread or several, with
  the measuring planner or with `VFFT_FLAG_ESTIMATE`.
- Batches of real transforms of rank 4 to 7 (`howmany` above 1), out of place: contiguous
  transforms by default, or lane-major with `VFFT_BATCH_LANE_MAJOR` at an even last extent
  of at least 4.
- DCT-II, DCT-III and DCT-IV (`VFFT_DCT2`, `VFFT_DCT3`, `VFFT_DCT4`) and the new DST-IV
  (`VFFT_DST4`): 1D, any length from 1 up, one transform a plan, out of place or in place, on
  one thread or several, with the measuring planner or with `VFFT_FLAG_ESTIMATE`. With them
  every DCT and DST of types I to IV is served.
- The split layout (`VFFT_LAYOUT_SPLIT`) in AVX-512 builds: complex transforms of rank 1, 2
  and 3 at the lengths the AVX2 build serves, one transform, contiguous batches and
  lane-major batches, out of place or in place, on one thread or several. Until now an
  AVX-512 build refused every split request.
- 1D complex transforms of lengths above 8,388,608 points with a prime factor above 47, such
  as 16,777,215 or the primes 8,388,617 and 16,777,213. 0.8.1 refused them.

### Faster

- 1D complex transforms of composite lengths with a prime factor above 47, such as
  2,097,151 or 4,194,305: above 262,144 points on one thread or several, and from 4,096
  points on several threads.
- 1D real transforms (R2C, C2R) on several threads whose length is twice such a length,
  from about 524,288 points up, and the DCT and DST types computed through them.
- 2D complex transforms on several threads: planes with composite or odd side lengths, such
  as 1,029 x 1,029 or 1,050 x 1,050, and tall narrow planes such as 875 x 15 or 2,625 x 6.
  Their speed no longer depends on where the threads' work buffers happen to sit in memory.
- 2D complex transforms on one thread with a short composite or odd column length and
  longer rows, such as 18 x 1,050, 42 x 1,050 or 35 x 1,029: out of place and in place,
  forward and backward, with the measuring planner and with `VFFT_FLAG_ESTIMATE`. 3D
  transforms made of such planes gain too.
- 2D complex backward transforms, most of all in place, on planes that fit in the CPU's
  caches.
- Side lengths with factors of 15, 21, 25 or 27, such as 75, 135, 525 or 675, in 2D and 3D
  transforms, and rows of 15, 21, 25 or 27 points.
- 2D complex transforms in natural order whose rows are a multiple of 512 bytes (64, 256 or
  1,024 points in double precision), such as 225 x 256 or 525 x 256, on one thread and on
  several.
- Planning 2D and 3D transforms with the measuring planner: the plan of a row length is
  measured once and kept in the wisdom, and every later plane or volume with rows of that
  length plans in a fraction of the time. Real transforms (R2C, C2R) share it where the
  last extent is even. Candidate plans that never win are no longer timed.

### Changed: adjust your program

- `VFFT_DST4` sits in `vfft_transform_t` after `VFFT_DST3`, so the number of `VFFT_DHT`
  (not served) went from 10 to 11.

### Fixed

- 1D complex transforms in scrambled order (`VFFT_ORDER_SCRAMBLED`) on two or more threads
  returned a wrong result at lengths of the form 2^k times an odd number, such as 10,000,
  50,000 or 100,000. AVX2 builds of 0.8.1 were affected; natural order, one thread, powers
  of two and AVX-512 builds were not.
- With `VFFT_FLAG_ESTIMATE`, `vfft_create()` refused a contiguous batch of 1D transforms on
  two or more threads at long lengths with a large prime factor: real transforms (R2C, C2R)
  from about 200,000 points up (200,003 and 262,146 are two such lengths), and complex
  transforms above 131,072 points on a processor whose L2 cache is larger than 2 MiB. One
  transform, one thread and the measuring planner were not affected.

### The DFTI interface

- The Trigonometric Transform routines (`mkl_trig_transforms.h`) serve MKL's staggered
  cosine, staggered2 cosine and staggered2 sine transforms, so all six of MKL's types are
  served in double precision.

## 0.8.1 beta (2026-11-19)

### Faster

- 1D transforms on several threads with the measuring planner: the method and its
  factorization are chosen by timing the candidates on those threads, not on one thread.
- 2D complex transforms on several threads with the measuring planner: the factorization of
  the columns, the method of the rows and the way the threads share the plane are chosen
  together, each timed on the whole transform on those threads. Large 1D transforms
  computed in four steps gain from it too.
- 1D lengths of the form 2^k times an odd number (such as 10,000, 20,480 or 120,000) on
  several threads.
- Lengths computed with Rader's or Bluestein's method (lengths with a large prime factor) on
  several threads: the inner transform is chosen for the threads, and a large inner
  transform now runs on the threads too. The same holds for real transforms (R2C, C2R)
  whose half length is such a length.
- 1D real transforms (R2C, C2R) whose length is not a power of two, on several threads: the
  complex transform inside them runs on the threads too.
- 2D transforms and lane-major batches whose column length is a prime (such as 1031, 4099
  or 4483), on several threads.
- Column lengths with several factors of 5 or 7 (such as 6,860, 12,005 or 16,807) in 2D
  transforms and lane-major batches, on one thread and on several.
- Lane-major batches on several threads, most of all batches of few transforms.
- Lane-major batches of 2D and 3D real transforms (R2C, C2R) of more than 16 transforms
  with short rows, such as 8 or 16 points.
- Planning a 2D transform for one thread with the measuring planner takes less time where
  the column length has only small prime factors.

### Changed: adjust your program

- Creating a plan for several threads with the measuring planner takes longer: the
  candidate plans are now timed on those threads.

### The DFTI interface

- MKL's Trigonometric Transform routines (`mkl_trig_transforms.h`, with `vfft_tt.c`
  compiled beside the library): the sine, cosine and staggered sine transforms, computed
  by VectorFFT's DST-I, DCT-I and DST-II/III with MKL's scales, and MKL's FFTW
  compatibility mode (`ipar[10] = 1`). The staggered cosine and staggered2 transforms and
  the single-precision routines are refused with MKL's status and a printed reason.

## 0.8.0 beta (2026-11-17)

### Faster

- 2D transforms on several threads with `VFFT_FLAG_ESTIMATE`: a plane that fits the CPU's
  L1 data cache runs on one thread where threads do not pay off, and is split across the
  threads where they do.
- Lengths computed with Bluestein's method (lengths with a large prime factor) with
  `VFFT_FLAG_ESTIMATE`: a faster inner transform, in 1D, in the rows of 2D transforms and
  in real transforms.
- 1D lengths above 262,144 with a large prime factor with `VFFT_FLAG_ESTIMATE`: planned the
  way the measuring planner plans them.
- On AVX-512 CPUs, in natural order: most 1D lengths from 2,160 to 252,000 whose
  power-of-two part is 16 or 32.
- Lane-major batches of 2D and 3D real transforms (R2C, C2R) with few transforms in the
  batch or short rows, and 1D real batches of two transforms.
- Lane-major batches with `VFFT_FLAG_ESTIMATE`: better plans, on AVX2 and AVX-512.
- Lane-major batches with the measuring planner: each candidate plan is timed the way the
  batch runs it, so the planner keeps the faster one.
- Lane-major complex batches of 64 transforms or more, and 2D and 3D column passes as wide,
  whose rows are a multiple of 512 bytes: faster, and no longer faster or slower depending
  on where the buffers happen to sit in memory.

### Changed: adjust your program

- `vfft_execute`, `vfft_execute_split` and `vfftf_execute` return an `int`: 0 when the
  transform ran, -1 when the call was refused (nothing was computed or written;
  `vfft_error()` says why). They returned nothing before.
- An out-of-place execute whose input and output buffers partly overlap is refused: it
  returns -1 and writes nothing. Before, 2D, real and batch plans gave wrong results. One
  buffer for both (`out == in`) is still served.
- `wisdom_dir = ""` is refused at create. Before, it was taken for `NULL` and the plans
  went into the library's own wisdom.

### Fixed

- A batch count whose size overflows (for example `howmany = SIZE_MAX`) is refused at
  create.
- Lane-major batches of more than 2^31 transforms plan and run; a contiguous batch of more
  than 2^31 planes ran only 2^31 of them.
- Running out of memory while planning is refused with that reason, instead of a crash or
  another reason.
- A SPLIT request in an AVX-512 build is refused with the real reason: the split layout is
  AVX2-only in this version.
- An `nthreads` outside the thread pool's range gets the same message with
  `VFFT_FLAG_ESTIMATE` as when measuring.
- The wisdom folder's first message says "writable" only when it is; a missing or
  read-only folder is reported once, at the first save.
- A memory leak while measuring some plans.
- A lane-major batch whose rows use Bluestein's method: the plan read back from wisdom is
  the one the first run measured.

### Benchmark programs

- The download: one file per test (`run_selected`, `run_pow2`, `run_selected_planned`,
  `run_pow2_fp32`), a `.bat` to double-click on Windows and a `.sh` on Linux. They replace
  the menu.
- From the sources on Windows: one double-click `.bat` per benchmark set in
  `benchmark_scripts/scripts/` (`build_and_run_1d.bat`, `_accuracy`, `_2d`, `_2d_mt`,
  `_3d`, `_all`). The shell scripts there are removed; `benchmark_scripts/README.md` gives
  the Python commands they ran.

### License

- Every source file of the library and of its kernel generator carries an SPDX header
  naming its license (MIT).

## 0.7.0 beta (2026-11-15)

First public release.
