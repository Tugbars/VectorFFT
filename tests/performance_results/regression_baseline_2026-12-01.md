# Regression baseline: real transforms in place, 14900KF (2026-11-29 to 12-05)

Every result in hand from the in-place real-transform work of 2026-11-29 to 2026-12-01, kept as the baseline that
later runs are compared against. Each table names the library it measured. Most of the tables are A/B runs: the
library before a change (`base`) against the library with it, on the same cells, in the same session.

In sections 1 and 2, the 2D rows at 8 threads and the 3D C2R and R2C class rows at 8 threads hold the current
library (`main 12-04`), timed on 2026-12-04 and 12-05.

- **Machine:** Intel Core i9-14900KF. L1d 48 KiB and L2 2 MiB per P-core, L3 36 MiB. AVX2 build, FP64.
- **Competitor:** Intel oneMKL 2025.3, at the same thread count.
- **Speedup vs MKL:** MKL's time divided by VectorFFT's. Above 1.00x, VectorFFT is faster.
- **`new / base` time:** the new library's time divided by base's. Below 1, the new library is faster.
- **Raw data:** the runs, the cell files, the probes and each library's patch are kept locally. Ask if you need
  them.

Contents:

1. [The libraries](#the-libraries)
2. [Method](#method)
3. [The in-place regression, 11-29](#1-the-in-place-regression-2026-11-29)
4. [In-place class grids, 11-29](#2-in-place-class-grids-2026-11-29)
5. [3D C2R in place, 11-30](#3-3d-c2r-in-place-2026-11-30)
6. [2D C2R in place, 11-30](#4-2d-c2r-in-place-2026-11-30)
7. [The large 2D grid, 12-01](#5-the-large-2d-grid-2026-12-01)
8. [The rows kernel against the per-row route, 12-01](#6-the-rows-kernel-against-the-per-row-route-2026-12-01)
9. [Saved rows raced again, 11-30](#7-saved-rows-raced-again-2026-11-30)
10. [Checks of `main 19:05`, 12-01](#8-checks-of-main-1905-2026-12-01)
11. [Not yet measured](#9-not-yet-measured)

## The libraries

| Name | What it is |
|---|---|
| `base` | Commit 2919dc79. Its library is that of 8137767f; 2919dc79 changed only a bench. |
| `s1b` | `base` plus the 3D in-place C2R natural landing (step 1b). A worktree build; the step is in main since `main 12-04`. |
| `s2a` | `s1b` plus the 2D rows kernel in in-place C2R, plus the in-place 2D plane child of the 3D tier (step 2a). A worktree build; the step is in main since `main 12-04`. |
| `s2d`, `main 00:08` | `base` plus the 2D rows kernel in in-place C2R and the estimate's rule for it at one thread. In main, uncommitted, from 2026-12-01 00:08. |
| `main 19:05` | `main 00:08` plus three changes. The library of commit a4f52b28. |
| `main 12-04` | Commit eb8bdc2f: `main 19:05` plus the changes of 2026-12-02 to 12-04. **The current library.** |

The three changes in `main 19:05`:

- **The C2R walk past the L2:** the estimate's C2R plan runs the fused walk beside the rows kernel only on planes
  larger than the L2.
- **The rows on one thread at T:** the 8-thread races also time the rows kernel's rows on one thread, and serial
  columns with the rows on one thread.
- **The turned pass on real Rader columns:** where a real column's race crowns a Rader chain, the turned pass is
  timed against it.

The changes in `main 12-04` that reach the tables of sections 1 and 2:

- **2D C2R on several threads:** the column pass works in the spectrum's own buffer, in place and out of place,
  where it used a second plane. An out-of-place C2R overwrites its input by default.
- **2D C2R in place on one thread, and on large prime columns:** the column pass works in the spectrum's own
  buffer there too.
- **3D C2R in place:** the first axis leaves the planes in their order (step 1b), and each plane is transformed
  where it lies in the volume (step 2a).
- **R2C in place with rows of 4 to 32:** the rows kernel serves the rows, in 2D on one thread and in 3D on one
  thread or several.
- **Small 2D real planes on several threads:** a plan that never forks runs through the one-thread executor. On
  planes within half the L1d the estimate runs the rows kernel on one thread.
- **2D C2C in place on several threads:** where a thread's columns are a strip and a remainder, its column pass
  takes the strips last to first.

All builds used CMake: Release, `VFFT_ISA=avx2`, `VFFT_NATIVE=ON`, GCC 16.2, the gauntlet target.

## Method

- **Tool:** the gauntlet (`gauntlet/gauntlet.py run`), in place, against MKL in place.
- **Planning:** `--est` times the estimate's plans. Without it, the measuring planner plans each cell on a store
  that starts as a copy of `src/wisdom/14900KF/`. Each library has its own store copy, and the copy lives on
  across rounds.
- **Flips and rounds:** each cell is timed in two engine orders, and the worse is taken. Where a run has rounds,
  the summary takes each round's minimum, then the best of the rounds.
- **Threads:** one-thread runs pin a P-core and hold its sibling. Threaded runs use the P-cores.
- **Cache region:** taken from the bytes of the complex plane, 16 B × N1 × (N2/2 + 1) in 2D and the same over the
  volume in 3D, against 48 KiB, 2 MiB and 36 MiB.
- **N1 class:** pow2, composite (comp), odd, or prime (Rader or Bluestein).
- **Rows:** the 2D tables group by the row length N2. The rows kernel exists for N2 = 4, 6, 8, 10, 12, 16 and 32.

## 1. The in-place regression (2026-11-29)

> **Library:** named in each row. **Plans:** the estimate's. **Threads:** 4 and 8.
> **Cells:** the regression test's files (`tests/regression/`): 180 lengths, 145 planes, 85 volumes. In 1D,
> 8,388,609 was not created.
> **`base` rows:** the run named, 2026-11-29.
> **`main 12-04` rows:** the cells of the run named, timed again on 2026-12-04 and 12-05 in one round. A second
> round the same night gave geomeans within 0.02x of these.

| Run | Transform | Threads | Library | Cells | Geomean | Median | Below MKL | Worst cells |
|---|---|---|---|---|---|---|---|---|
| `regression_1d_inplace_avx2_2026-11-29` | C2C | 4 | `base` | 179 | 1.80x | 1.64x | 11 | 2058 0.74x, 1014 0.74x, 15 0.79x, 2187 0.87x |
| `regression_1d_inplace_avx2_2026-11-29` | C2C | 8 | `base` | 179 | 1.75x | 1.55x | 22 | 18000 0.46x, 1029 0.67x, 2058 0.73x, 15 0.79x |
| `regression_2d_inplace_avx2_2026-11-29` | C2R | 4 | `base` | 145 | 1.61x | 1.57x | 22 | 16x16 0.48x, 70x64 0.57x, 65x64 0.60x, 64x64 0.68x |
| `regression_2d_inplace_avx2_2026-11-29` | C2R | 8 | `main 12-04` | 145 | 1.87x | 1.83x | 9 | 270x256 0.86x, 525x125 0.91x, 8192x1024 0.91x, 70x64 0.93x |
| `regression_2d_inplace_avx2_2026-11-29` | C2C | 4 | `base` | 145 | 1.67x | 1.63x | 18 | 70x64 0.69x, 16x256 0.75x, 130x30 0.78x, 130x8190 0.81x |
| `regression_2d_inplace_avx2_2026-11-29` | C2C | 8 | `main 12-04` | 145 | 1.61x | 1.51x | 16 | 2187x507 0.73x, 8400x1014 0.76x, 35x125 0.79x, 32x125 0.83x |
| `regression_2d_inplace_avx2_2026-11-29` | R2C | 4 | `base` | 145 | 1.79x | 1.74x | 11 | 130x30 0.55x, 16x16 0.59x, 70x64 0.70x, 65x64 0.84x |
| `regression_2d_inplace_avx2_2026-11-29` | R2C | 8 | `main 12-04` | 145 | 1.76x | 1.66x | 10 | 514x122 0.73x, 2049x511 0.87x, 35x126 0.88x, 8192x1024 0.89x |
| `regression_3d_inplace_avx2_2026-11-29` | C2R | 4 | `base` | 85 | 1.54x | 1.37x | 21 | 70x18x30 0.60x, 70x130x250 0.66x, 70x64x64 0.74x, 128x128x128 0.80x |
| `regression_3d_inplace_avx2_2026-11-29` | C2R | 8 | `base` | 85 | 1.50x | 1.33x | 29 | 70x130x250 0.66x, 70x64x64 0.66x, 128x128x128 0.71x, 10x18x30 0.71x |
| `regression_3d_inplace_avx2_2026-11-29` | C2C | 4 | `base` | 85 | 1.78x | 1.59x | 8 | 70x18x30 0.81x, 128x16x16 0.81x, 32x32x32 0.84x, 35x32x32 0.87x |
| `regression_3d_inplace_avx2_2026-11-29` | C2C | 8 | `base` | 85 | 1.83x | 1.58x | 10 | 130x128x128 0.69x, 32x256x256 0.70x, 18x16x16 0.85x, 70x18x30 0.86x |
| `regression_3d_inplace_avx2_2026-11-29` | R2C | 4 | `base` | 85 | 1.65x | 1.54x | 15 | 8x8x8 0.60x, 18x16x16 0.61x, 35x9x15 0.68x, 70x18x30 0.76x |
| `regression_3d_inplace_avx2_2026-11-29` | R2C | 8 | `base` | 85 | 1.66x | 1.39x | 18 | 8x8x8 0.59x, 18x16x16 0.62x, 35x9x15 0.68x, 70x18x30 0.68x |

## 2. In-place class grids (2026-11-29)

> **Library:** named in each row. **Plans:** the estimate's. **Threads:** 4 and 8.
> **Cells:** the class files of 2026-11-29: 1D mid octaves, 2D composites, odds, primes and smooth primes, and the
> 3D regions by class.
> **`base` rows:** the run named, 2026-11-29.
> **`main 12-04` rows:** the cells of the run named, timed again on 2026-12-04 and 12-05 in one round. A second
> round the same night gave geomeans within 0.05x of these.

| Run | Transform | Threads | Library | Cells | Geomean | Median | Below MKL | Worst cells |
|---|---|---|---|---|---|---|---|---|
| `1d_mid_octaves_inplace_est_avx2_2026-11-29` | C2C | 4 | `base` | 225 | 1.89x | 1.74x | 4 | 12 0.86x, 13 0.89x, 655360 0.90x, 28671 0.96x |
| `1d_mid_octaves_inplace_est_avx2_2026-11-29` | C2C | 8 | `base` | 225 | 1.86x | 1.68x | 19 | 57319 0.56x, 28675 0.72x, 40959 0.72x, 14319 0.76x |
| `2d_composites_inplace_est_avx2_2026-11-29` | C2R | 4 | `base` | 134 | 1.07x | 0.96x | 75 | 10x10 0.42x, 150x70 0.50x, 70x70 0.54x, 270x70 0.57x |
| `2d_composites_inplace_est_avx2_2026-11-29` | C2R | 8 | `main 12-04` | 134 | 1.41x | 1.19x | 29 | 270x70 0.49x, 150x42 0.58x, 70x70 0.61x, 150x70 0.63x |
| `2d_composites_inplace_est_avx2_2026-11-29` | C2C | 4 | `base` | 134 | 1.33x | 1.17x | 41 | 150x42 0.62x, 42x18 0.64x, 150x70 0.64x, 70x70 0.67x |
| `2d_composites_inplace_est_avx2_2026-11-29` | C2C | 8 | `main 12-04` | 134 | 1.36x | 1.11x | 46 | 4374x1050 0.52x, 70x42 0.58x, 150x70 0.58x, 70x70 0.60x |
| `2d_composites_inplace_est_avx2_2026-11-29` | R2C | 4 | `base` | 134 | 1.22x | 1.14x | 30 | 6x6 0.42x, 150x42 0.51x, 10x10 0.51x, 70x70 0.55x |
| `2d_composites_inplace_est_avx2_2026-11-29` | R2C | 8 | `main 12-04` | 134 | 1.32x | 1.16x | 35 | 70x70 0.49x, 270x70 0.53x, 150x70 0.59x, 4374x70 0.60x |
| `2d_odds_inplace_est_avx2_2026-11-29` | C2R | 4 | `base` | 111 | 1.32x | 1.35x | 25 | 9x9 0.48x, 9x21 0.58x, 9x315 0.63x, 35x315 0.68x |
| `2d_odds_inplace_est_avx2_2026-11-29` | C2R | 8 | `main 12-04` | 111 | 1.62x | 1.62x | 6 | 9x9 0.53x, 9x21 0.55x, 9x35 0.74x, 1029x135 0.90x |
| `2d_odds_inplace_est_avx2_2026-11-29` | C2C | 4 | `base` | 111 | 1.35x | 1.24x | 18 | 21x315 0.47x, 135x35 0.62x, 21x1029 0.68x, 35x75 0.69x |
| `2d_odds_inplace_est_avx2_2026-11-29` | C2C | 8 | `main 12-04` | 111 | 1.35x | 1.20x | 27 | 21x315 0.36x, 21x135 0.40x, 21x1029 0.54x, 21x4375 0.60x |
| `2d_odds_inplace_est_avx2_2026-11-29` | R2C | 4 | `base` | 111 | 1.39x | 1.43x | 16 | 9x9 0.56x, 135x135 0.75x, 9x21 0.83x, 75x75 0.86x |
| `2d_odds_inplace_est_avx2_2026-11-29` | R2C | 8 | `main 12-04` | 111 | 1.38x | 1.44x | 18 | 9x9 0.59x, 9x21 0.70x, 35x135 0.74x, 21x135 0.75x |
| `2d_primes_inplace_est_avx2_2026-11-29` | C2R | 4 | `base` | 54 | 1.77x | 1.79x | 0 | - |
| `2d_primes_inplace_est_avx2_2026-11-29` | C2R | 8 | `main 12-04` | 54 | 1.86x | 1.83x | 0 | - |
| `2d_primes_inplace_est_avx2_2026-11-29` | C2C | 4 | `base` | 54 | 1.36x | 1.44x | 1 | 167x263 0.97x |
| `2d_primes_inplace_est_avx2_2026-11-29` | C2C | 8 | `main 12-04` | 54 | 1.40x | 1.43x | 1 | 2063x2063 0.95x |
| `2d_primes_inplace_est_avx2_2026-11-29` | R2C | 4 | `base` | 54 | 1.79x | 1.81x | 0 | - |
| `2d_primes_inplace_est_avx2_2026-11-29` | R2C | 8 | `main 12-04` | 54 | 1.84x | 1.84x | 0 | - |
| `2d_smooth_primes_inplace_est_avx2_2026-11-29` | C2R | 4 | `base` | 159 | 1.92x | 2.15x | 12 | 5x5 0.25x, 3x3 0.39x, 11x11 0.43x, 3x17 0.49x |
| `2d_smooth_primes_inplace_est_avx2_2026-11-29` | C2R | 8 | `main 12-04` | 159 | 2.07x | 2.33x | 11 | 5x5 0.25x, 11x11 0.44x, 3x3 0.44x, 5x17 0.59x |
| `2d_smooth_primes_inplace_est_avx2_2026-11-29` | C2C | 4 | `base` | 159 | 2.41x | 2.32x | 3 | 3x3 0.63x, 37x37 0.77x, 5x5 0.80x |
| `2d_smooth_primes_inplace_est_avx2_2026-11-29` | C2C | 8 | `main 12-04` | 159 | 2.53x | 2.40x | 2 | 5x5 0.81x, 3x3 0.90x |
| `2d_smooth_primes_inplace_est_avx2_2026-11-29` | R2C | 4 | `base` | 159 | 2.04x | 2.26x | 5 | 5x5 0.31x, 3x3 0.39x, 11x11 0.68x, 3x17 0.71x |
| `2d_smooth_primes_inplace_est_avx2_2026-11-29` | R2C | 8 | `main 12-04` | 159 | 2.08x | 2.26x | 6 | 5x5 0.34x, 3x3 0.42x, 11x11 0.64x, 3x17 0.74x |
| `3d_regions_classes_inplace_est_avx2_2026-11-29` | C2R | 4 | `base` | 160 | 1.06x | 1.03x | 65 | 9x9x9 0.46x, 15x420x630 0.68x, 15x630x420 0.72x, 54x54x54 0.74x |
| `3d_regions_classes_inplace_est_avx2_2026-11-29` | C2R | 8 | `main 12-04` | 160 | 1.22x | 1.16x | 32 | 9x9x9 0.56x, 15x225x54 0.81x, 15x420x630 0.81x, 15x630x420 0.84x |
| `3d_regions_classes_inplace_est_avx2_2026-11-29` | C2C | 4 | `base` | 158 | 1.29x | 1.25x | 18 | 210x75x10 0.82x, 150x35x10 0.84x, 135x15x18 0.87x, 42x150x630 0.88x |
| `3d_regions_classes_inplace_est_avx2_2026-11-29` | C2C | 8 | `base` | 158 | 1.28x | 1.23x | 28 | 42x150x630 0.64x, 15x315x525 0.65x, 45x135x630 0.69x, 10x420x525 0.71x |
| `3d_regions_classes_inplace_est_avx2_2026-11-29` | R2C | 4 | `base` | 160 | 1.15x | 1.11x | 31 | 10x10x10 0.55x, 9x9x9 0.62x, 18x18x18 0.64x, 18x18x21 0.68x |
| `3d_regions_classes_inplace_est_avx2_2026-11-29` | R2C | 8 | `main 12-04` | 160 | 1.14x | 1.06x | 49 | 9x9x9 0.63x, 18x18x18 0.70x, 18x21x18 0.71x, 18x18x21 0.74x |

## 3. 3D C2R in place (2026-11-30)

The 3D tier's in-place C2R before and after the natural landing (`s1b`), and `s1b` against `s2a`. The 3D
in-place C2R of `main 19:05` is `base`'s, except where its C2R walk rule reaches the plane child (section 9).
`main 12-04` has both steps.

### 3.1 The estimate's plans, 187 volumes: `base` against `s1b`

> **Cells:** 160 volumes over the regions and classes, plus 27 pow2, Rader and Bluestein volumes. **Rounds:** 2.

**8 threads, 187 cells.**

| Group | Cells | base vs MKL | s1b vs MKL | Below MKL (base) | Below MKL (s1b) | s1b / base time | min | max |
|---|---|---|---|---|---|---|---|---|
| **all** | 187 | 1.05x | 1.23x | 103 | 46 | 0.857 | 0.591 | 1.076 |
| L1 | 22 | 1.74x | 1.79x | 4 | 3 | 0.969 | 0.853 | 1.025 |
| L2 | 87 | 0.99x | 1.19x | 49 | 17 | 0.836 | 0.593 | 1.076 |
| L3 | 78 | 0.97x | 1.14x | 50 | 26 | 0.851 | 0.591 | 1.045 |
| axis 0: pow2 | 10 | 1.42x | 1.74x | 6 | 2 | 0.825 | 0.591 | 1.025 |
| axis 0: comp | 84 | 1.03x | 1.21x | 44 | 19 | 0.858 | 0.641 | 1.052 |
| axis 0: odd | 80 | 0.96x | 1.11x | 50 | 23 | 0.862 | 0.660 | 1.076 |
| axis 0: prime | 13 | 1.61x | 1.91x | 3 | 2 | 0.840 | 0.593 | 0.981 |
| N3 in the kernel's set | 15 | 1.73x | 2.03x | 3 | 1 | 0.856 | 0.593 | 1.025 |
| N3 other | 172 | 1.01x | 1.18x | 100 | 45 | 0.857 | 0.591 | 1.076 |

- slowest s1b/base: 225x6x135 1.076, 150x6x54 1.052, 315x24x70 1.045, 315x75x24 1.044, 315x9x225 1.027, 300x9x420 1.027

- fastest s1b/base: 64x256x256 0.591, 359x6x8 0.593, 96x96x211 0.641, 15x525x315 0.660, 359x4x4 0.668, 21x525x210 0.673

**4 threads, 187 cells.**

| Group | Cells | base vs MKL | s1b vs MKL | Below MKL (base) | Below MKL (s1b) | s1b / base time | min | max |
|---|---|---|---|---|---|---|---|---|
| **all** | 187 | 1.14x | 1.26x | 67 | 30 | 0.903 | 0.689 | 0.994 |
| L1 | 22 | 1.60x | 1.67x | 3 | 2 | 0.958 | 0.912 | 0.984 |
| L2 | 87 | 1.07x | 1.21x | 32 | 12 | 0.888 | 0.733 | 0.990 |
| L3 | 78 | 1.10x | 1.22x | 32 | 16 | 0.905 | 0.689 | 0.994 |
| axis 0: pow2 | 10 | 1.39x | 1.66x | 5 | 1 | 0.841 | 0.689 | 0.954 |
| axis 0: comp | 84 | 1.13x | 1.23x | 24 | 14 | 0.927 | 0.804 | 0.992 |
| axis 0: odd | 80 | 1.04x | 1.17x | 35 | 13 | 0.893 | 0.746 | 0.992 |
| axis 0: prime | 13 | 1.66x | 1.94x | 3 | 2 | 0.868 | 0.738 | 0.994 |
| N3 in the kernel's set | 15 | 1.72x | 1.94x | 1 | 1 | 0.891 | 0.733 | 0.984 |
| N3 other | 172 | 1.09x | 1.21x | 66 | 29 | 0.904 | 0.689 | 0.994 |

- slowest s1b/base: 467x40x60 0.994, 42x105x525 0.992, 315x9x225 0.992, 150x9x35 0.990, 525x42x105 0.989, 10x9x10 0.984

- fastest s1b/base: 64x256x256 0.689, 32x32x32 0.733, 359x6x8 0.738, 359x4x4 0.745, 21x525x210 0.746, 21x210x525 0.759

**1 thread, 187 cells.**

| Group | Cells | base vs MKL | s1b vs MKL | Below MKL (base) | Below MKL (s1b) | s1b / base time | min | max |
|---|---|---|---|---|---|---|---|---|
| **all** | 187 | 1.74x | 1.76x | 4 | 4 | 0.987 | 0.890 | 1.069 |
| L1 | 22 | 2.87x | 2.96x | 2 | 2 | 0.971 | 0.950 | 0.989 |
| L2 | 87 | 1.70x | 1.72x | 0 | 0 | 0.987 | 0.934 | 1.069 |
| L3 | 78 | 1.56x | 1.57x | 2 | 2 | 0.992 | 0.890 | 1.040 |
| axis 0: pow2 | 10 | 2.12x | 2.16x | 0 | 0 | 0.980 | 0.946 | 1.003 |
| axis 0: comp | 84 | 1.72x | 1.73x | 1 | 1 | 0.988 | 0.890 | 1.069 |
| axis 0: odd | 80 | 1.67x | 1.69x | 1 | 1 | 0.990 | 0.912 | 1.035 |
| axis 0: prime | 13 | 2.13x | 2.21x | 2 | 2 | 0.966 | 0.940 | 0.991 |
| N3 in the kernel's set | 15 | 3.14x | 3.24x | 1 | 1 | 0.969 | 0.946 | 1.001 |
| N3 other | 172 | 1.65x | 1.67x | 3 | 3 | 0.989 | 0.890 | 1.069 |

- slowest s1b/base: 24x40x53 1.069, 630x45x135 1.040, 9x75x210 1.035, 18x42x225 1.033, 10x75x210 1.031, 525x15x315 1.029

- fastest s1b/base: 10x525x420 0.890, 15x630x420 0.912, 10x420x525 0.923, 15x420x630 0.928, 6x54x150 0.934, 53x24x40 0.940


### 3.2 Past the L3, 7 volumes: `base` against `s1b`

> **Plans:** the estimate's. **Rounds:** 2.

**8 threads.**

| Volume | base vs MKL | s1b vs MKL | s1b / base time |
|---|---|---|---|
| 45x630x420 | 0.80x | 0.96x | 0.849 |
| 96x420x420 | 0.92x | 1.09x | 0.840 |
| 128x256x256 | 0.98x | 1.00x | 0.875 |
| 135x315x315 | 1.15x | 1.25x | 0.885 |
| 210x225x225 | 1.06x | 1.31x | 0.832 |
| 331x128x128 | 1.48x | 2.22x | 0.635 |
| 359x128x128 | 0.49x | 0.63x | 0.824 |

Geomean vs MKL: base 0.939 (lose 4)  s1b 1.131 (lose 2) ; s1b / base time: s1b 0.816

**4 threads.**

| Volume | base vs MKL | s1b vs MKL | s1b / base time |
|---|---|---|---|
| 45x630x420 | 1.12x | 1.26x | 0.903 |
| 96x420x420 | 1.00x | 1.22x | 0.836 |
| 128x256x256 | 0.95x | 1.17x | 0.816 |
| 135x315x315 | 1.09x | 1.32x | 0.829 |
| 210x225x225 | 1.20x | 1.23x | 0.974 |
| 331x128x128 | 1.77x | 2.18x | 0.807 |
| 359x128x128 | 0.60x | 0.69x | 0.886 |

Geomean vs MKL: base 1.058 (lose 2)  s1b 1.235 (lose 1) ; s1b / base time: s1b 0.863

**1 thread.**

| Volume | base vs MKL | s1b vs MKL | s1b / base time |
|---|---|---|---|
| 45x630x420 | 1.22x | 1.28x | 0.972 |
| 96x420x420 | 1.18x | 1.20x | 0.986 |
| 128x256x256 | 1.18x | 1.24x | 0.946 |
| 135x315x315 | 1.30x | 1.33x | 0.982 |
| 210x225x225 | 1.31x | 1.33x | 0.985 |
| 331x128x128 | 2.22x | 2.31x | 0.965 |
| 359x128x128 | 0.43x | 0.44x | 0.984 |

Geomean vs MKL: base 1.157 (lose 1)  s1b 1.191 (lose 1) ; s1b / base time: s1b 0.974


### 3.3 The measuring planner, 30 volumes: `base` against `s1b`

> **Rounds:** 1, at 8 and 4 threads. The one-thread round was stopped (the machine was needed), so it is not in the
> table.

**8 threads, 30 cells.**

| Group | Cells | base vs MKL | s1b vs MKL | Below MKL (base) | Below MKL (s1b) | s1b / base time | min | max |
|---|---|---|---|---|---|---|---|---|
| **all** | 30 | 1.32x | 1.38x | 10 | 7 | 0.862 | 0.572 | 1.029 |
| L1 | 5 | 1.62x | 1.61x | 2 | 2 | 0.955 | 0.910 | 0.977 |
| L2 | 12 | 1.25x | 1.41x | 4 | 0 | 0.838 | 0.572 | 1.029 |
| L3 | 13 | 1.28x | 1.28x | 4 | 5 | 0.851 | 0.691 | 0.999 |
| axis 0: pow2 | 5 | 1.14x | 1.05x | 3 | 2 | 0.884 | 0.794 | 0.979 |
| axis 0: comp | 6 | 1.40x | 1.44x | 2 | 1 | 0.886 | 0.705 | 1.027 |
| axis 0: odd | 14 | 1.25x | 1.32x | 4 | 4 | 0.873 | 0.691 | 1.029 |
| axis 0: prime | 5 | 1.62x | 1.99x | 1 | 0 | 0.786 | 0.572 | 0.906 |
| N3 in the kernel's set | 6 | 1.41x | 1.50x | 2 | 1 | 0.832 | 0.572 | 0.952 |
| N3 other | 24 | 1.30x | 1.36x | 8 | 6 | 0.870 | 0.691 | 1.029 |

- slowest s1b/base: 225x6x135 1.029, 150x6x54 1.027, 75x24x315 0.999, 64x64x64 0.979, 128x128x128 0.978, 9x9x9 0.977

- fastest s1b/base: 359x6x8 0.572, 21x525x210 0.691, 96x96x211 0.705, 15x420x630 0.747, 359x16x24 0.751, 21x35x225 0.794

**4 threads, 30 cells.**

| Group | Cells | base vs MKL | s1b vs MKL | Below MKL (base) | Below MKL (s1b) | s1b / base time | min | max |
|---|---|---|---|---|---|---|---|---|
| **all** | 30 | 1.28x | 1.49x | 5 | 2 | 0.873 | 0.674 | 1.110 |
| L1 | 5 | 1.33x | 1.35x | 2 | 2 | 1.004 | 0.951 | 1.110 |
| L2 | 12 | 1.28x | 1.54x | 1 | 0 | 0.846 | 0.694 | 0.973 |
| L3 | 13 | 1.26x | 1.49x | 2 | 0 | 0.850 | 0.674 | 1.019 |
| axis 0: pow2 | 5 | 1.09x | 1.21x | 0 | 0 | 0.906 | 0.757 | 1.019 |
| axis 0: comp | 6 | 1.31x | 1.46x | 1 | 1 | 0.892 | 0.674 | 0.980 |
| axis 0: odd | 14 | 1.23x | 1.44x | 3 | 1 | 0.877 | 0.691 | 1.110 |
| axis 0: prime | 5 | 1.63x | 2.03x | 1 | 0 | 0.808 | 0.694 | 0.881 |
| N3 in the kernel's set | 6 | 1.36x | 1.59x | 1 | 1 | 0.878 | 0.694 | 1.110 |
| N3 other | 24 | 1.26x | 1.46x | 4 | 1 | 0.871 | 0.674 | 1.019 |

- slowest s1b/base: 9x10x10 1.110, 64x256x256 1.019, 9x6x21 1.007, 6x9x21 0.980, 9x9x9 0.978, 225x6x135 0.973

- fastest s1b/base: 96x96x211 0.674, 315x24x70 0.691, 359x6x8 0.694, 32x32x32 0.757, 21x35x225 0.775, 45x45x45 0.785


### 3.4 `s1b` against `s2a`: the estimate's plans and the measuring planner

> **Cells:** the 187 volumes of 3.1 with the estimate (8 and 1 threads, 2 rounds); the 30 volumes of 3.3 with the
> measuring planner (1 thread, 1 round).

**8 threads, 187 cells.**

| Group | Cells | s1b vs MKL | s2a vs MKL | Below MKL (s1b) | Below MKL (s2a) | s2a / s1b time | min | max |
|---|---|---|---|---|---|---|---|---|
| **all** | 187 | 1.23x | 1.32x | 47 | 27 | 0.928 | 0.546 | 1.066 |
| L1 | 22 | 1.78x | 2.15x | 4 | 2 | 0.831 | 0.712 | 1.020 |
| L2 | 87 | 1.19x | 1.24x | 19 | 13 | 0.958 | 0.857 | 1.037 |
| L3 | 78 | 1.15x | 1.24x | 24 | 12 | 0.925 | 0.546 | 1.066 |
| axis 0: pow2 | 10 | 1.73x | 1.87x | 2 | 1 | 0.927 | 0.804 | 1.022 |
| axis 0: comp | 84 | 1.21x | 1.28x | 19 | 11 | 0.939 | 0.732 | 1.020 |
| axis 0: odd | 80 | 1.12x | 1.21x | 24 | 15 | 0.919 | 0.546 | 1.066 |
| axis 0: prime | 13 | 1.88x | 2.04x | 2 | 0 | 0.918 | 0.773 | 1.014 |
| N3 in the kernel's set | 15 | 2.02x | 2.37x | 1 | 0 | 0.851 | 0.728 | 1.022 |
| N3 other | 172 | 1.18x | 1.25x | 46 | 27 | 0.935 | 0.546 | 1.066 |

- slowest s2a/s1b: 315x24x70 1.066, 9x10x70 1.037, 32x32x32 1.022, 6x6x42 1.020, 6x15x70 1.019, 9x9x70 1.014

- fastest s2a/s1b: 15x630x420 0.546, 15x420x630 0.552, 9x6x21 0.712, 9x10x10 0.728, 6x6x35 0.732, 10x420x525 0.735

**1 thread, 187 cells.**

| Group | Cells | s1b vs MKL | s2a vs MKL | Below MKL (s1b) | Below MKL (s2a) | s2a / s1b time | min | max |
|---|---|---|---|---|---|---|---|---|
| **all** | 187 | 1.76x | 1.74x | 4 | 4 | 1.011 | 0.908 | 1.127 |
| L1 | 22 | 2.96x | 2.97x | 2 | 2 | 0.997 | 0.984 | 1.018 |
| L2 | 87 | 1.72x | 1.71x | 0 | 0 | 1.007 | 0.908 | 1.057 |
| L3 | 78 | 1.56x | 1.53x | 2 | 2 | 1.019 | 0.930 | 1.127 |
| axis 0: pow2 | 10 | 2.16x | 2.14x | 0 | 0 | 1.012 | 0.983 | 1.127 |
| axis 0: comp | 84 | 1.73x | 1.71x | 1 | 1 | 1.015 | 0.973 | 1.111 |
| axis 0: odd | 80 | 1.68x | 1.66x | 1 | 1 | 1.013 | 0.954 | 1.117 |
| axis 0: prime | 13 | 2.21x | 2.29x | 2 | 2 | 0.968 | 0.908 | 1.017 |
| N3 in the kernel's set | 15 | 3.24x | 3.27x | 1 | 1 | 0.990 | 0.908 | 1.006 |
| N3 other | 172 | 1.67x | 1.65x | 3 | 3 | 1.012 | 0.930 | 1.127 |

- slowest s2a/s1b: 64x256x256 1.127, 15x420x630 1.117, 15x630x420 1.115, 42x150x630 1.111, 10x525x420 1.111, 9x300x420 1.110

- fastest s2a/s1b: 359x6x8 0.908, 109x60x80 0.930, 131x64x64 0.932, 257x64x128 0.937, 331x60x80 0.949, 75x315x24 0.954


**1 thread, 30 cells.**

| Group | Cells | s1b vs MKL | s2a vs MKL | Below MKL (s1b) | Below MKL (s2a) | s2a / s1b time | min | max |
|---|---|---|---|---|---|---|---|---|
| **all** | 30 | 1.80x | 1.83x | 2 | 1 | 0.994 | 0.865 | 1.102 |
| L1 | 5 | 1.80x | 1.89x | 2 | 1 | 0.951 | 0.885 | 1.001 |
| L2 | 12 | 1.93x | 1.97x | 0 | 0 | 0.979 | 0.865 | 1.005 |
| L3 | 13 | 1.69x | 1.69x | 0 | 0 | 1.025 | 0.941 | 1.102 |
| axis 0: pow2 | 5 | 1.42x | 1.40x | 0 | 0 | 1.025 | 0.990 | 1.089 |
| axis 0: comp | 6 | 1.80x | 1.84x | 1 | 0 | 0.984 | 0.894 | 1.027 |
| axis 0: odd | 14 | 1.83x | 1.85x | 1 | 1 | 1.010 | 0.885 | 1.102 |
| axis 0: prime | 5 | 2.15x | 2.30x | 0 | 0 | 0.933 | 0.865 | 0.985 |
| N3 in the kernel's set | 6 | 2.10x | 2.23x | 1 | 0 | 0.940 | 0.865 | 1.005 |
| N3 other | 24 | 1.73x | 1.74x | 1 | 1 | 1.008 | 0.932 | 1.102 |

- slowest s2a/s1b: 15x525x315 1.102, 64x256x256 1.089, 15x420x630 1.079, 15x630x420 1.072, 128x128x128 1.051, 75x24x315 1.049

- fastest s2a/s1b: 359x6x8 0.865, 9x10x10 0.885, 10x10x10 0.894, 53x24x40 0.932, 109x60x80 0.941, 331x60x80 0.949


## 4. 2D C2R in place (2026-11-30)

The 2D rows kernel in in-place C2R. `s2a`'s 2D plans are `main 00:08`'s; `s2d` is `main 00:08`.

### 4.1 The estimate's plans, 107 planes: `base` against `s2a`

> **Cells:** rows of 4 to 32, every N1 class, from the L1 to the L3.
> **Rounds:** 2 at one thread, 1 at 8. At 8 threads the estimate does not use the rows kernel, so the 8-thread
> table is a control.

**8 threads, 107 cells.**

| Group | Cells | base vs MKL | s2a vs MKL | Below MKL (base) | Below MKL (s2a) | s2a / base time | min | max |
|---|---|---|---|---|---|---|---|---|
| **all** | 107 | 1.87x | 1.86x | 13 | 13 | 0.999 | 0.955 | 1.035 |
| rows of 4 | 15 | 2.05x | 2.08x | 1 | 1 | 0.996 | 0.977 | 1.013 |
| rows of 6 | 18 | 2.15x | 2.15x | 1 | 1 | 0.995 | 0.967 | 1.010 |
| rows of 8 | 13 | 2.06x | 2.04x | 1 | 1 | 1.006 | 0.984 | 1.022 |
| rows of 10 | 17 | 2.09x | 2.09x | 2 | 2 | 0.997 | 0.966 | 1.019 |
| rows of 12 | 13 | 2.12x | 2.07x | 1 | 1 | 1.006 | 0.977 | 1.022 |
| rows of 16 | 18 | 1.29x | 1.32x | 6 | 6 | 0.994 | 0.955 | 1.035 |
| rows of 32 | 13 | 1.62x | 1.56x | 1 | 1 | 1.003 | 0.982 | 1.034 |
| N1 pow2 | 28 | 1.97x | 1.96x | 4 | 4 | 1.004 | 0.964 | 1.035 |
| N1 comp | 30 | 1.72x | 1.69x | 4 | 4 | 0.996 | 0.967 | 1.019 |
| N1 odd | 24 | 2.32x | 2.34x | 1 | 1 | 0.999 | 0.966 | 1.024 |
| N1 prime | 25 | 1.60x | 1.60x | 4 | 4 | 0.998 | 0.955 | 1.022 |
| L1 | 67 | 1.88x | 1.88x | 10 | 10 | 0.998 | 0.955 | 1.035 |
| L2 | 31 | 1.79x | 1.78x | 3 | 3 | 1.000 | 0.981 | 1.028 |
| L3 | 9 | 2.07x | 2.05x | 0 | 0 | 1.004 | 0.982 | 1.034 |

- slowest s2a/base: 256x16 1.035, 65536x32 1.034, 256x32 1.028, 105x16 1.024, 225x32 1.023, 65537x16 1.022, 256x8 1.022, 16x12 1.022

- fastest s2a/base: 31x16 0.955, 128x16 0.964, 361x10 0.966, 18x6 0.967, 5x12 0.977, 16x4 0.977, 270x10 0.978, 15x6 0.981

- s2a slower than MKL: 10x10 0.41, 16x16 0.49, 6x6 0.65, 4099x12 0.65, 509x8 0.68, 32x32 0.73, 150x16 0.76, 128x16 0.78, 1031x4 0.81, 105x16 0.81, 64x16 0.90, 18x16 0.96, 1031x10 0.98

**1 thread, 107 cells.**

| Group | Cells | base vs MKL | s2a vs MKL | Below MKL (base) | Below MKL (s2a) | s2a / base time | min | max |
|---|---|---|---|---|---|---|---|---|
| **all** | 107 | 1.60x | 2.42x | 11 | 3 | 0.663 | 0.269 | 1.086 |
| rows of 4 | 15 | 2.36x | 3.34x | 1 | 1 | 0.706 | 0.500 | 0.902 |
| rows of 6 | 18 | 1.68x | 3.17x | 1 | 0 | 0.530 | 0.269 | 0.887 |
| rows of 8 | 13 | 2.00x | 2.80x | 1 | 1 | 0.715 | 0.546 | 0.926 |
| rows of 10 | 17 | 1.41x | 2.37x | 1 | 0 | 0.591 | 0.349 | 0.837 |
| rows of 12 | 13 | 1.52x | 2.35x | 0 | 0 | 0.648 | 0.420 | 0.905 |
| rows of 16 | 18 | 1.25x | 1.90x | 6 | 1 | 0.659 | 0.464 | 0.905 |
| rows of 32 | 13 | 1.37x | 1.47x | 1 | 0 | 0.933 | 0.715 | 1.086 |
| N1 pow2 | 28 | 1.46x | 2.38x | 4 | 0 | 0.611 | 0.269 | 1.003 |
| N1 comp | 30 | 1.48x | 2.16x | 3 | 0 | 0.684 | 0.349 | 1.086 |
| N1 odd | 24 | 1.70x | 2.65x | 1 | 0 | 0.640 | 0.329 | 1.031 |
| N1 prime | 25 | 1.87x | 2.59x | 3 | 3 | 0.722 | 0.406 | 0.942 |
| L1 | 67 | 1.77x | 3.01x | 9 | 1 | 0.588 | 0.269 | 1.086 |
| L2 | 31 | 1.31x | 1.66x | 2 | 2 | 0.785 | 0.607 | 1.031 |
| L3 | 9 | 1.55x | 1.72x | 0 | 0 | 0.896 | 0.768 | 1.068 |

- slowest s2a/base: 18x32 1.086, 8750x32 1.068, 225x32 1.031, 588x32 1.030, 16384x32 1.003, 65536x32 0.971, 3375x32 0.963, 1031x32 0.942

- fastest s2a/base: 16x6 0.269, 64x6 0.320, 15x6 0.329, 9x6 0.345, 10x10 0.349, 64x10 0.368, 15x10 0.376, 6x6 0.397

- s2a slower than MKL: 509x8 0.88, 509x16 0.94, 1031x4 0.96


### 4.2 The measuring planner, 49 planes: `base` against `s2a`

> **Rounds:** 2 at one thread, 1 at 8.

**8 threads, 49 cells.**

| Group | Cells | base vs MKL | s2a vs MKL | Below MKL (base) | Below MKL (s2a) | s2a / base time | min | max |
|---|---|---|---|---|---|---|---|---|
| **all** | 49 | 1.97x | 2.00x | 4 | 5 | 0.985 | 0.588 | 2.259 |
| rows of 4 | 7 | 2.35x | 2.59x | 0 | 0 | 0.910 | 0.588 | 1.014 |
| rows of 6 | 9 | 2.07x | 2.13x | 1 | 1 | 0.958 | 0.836 | 1.005 |
| rows of 8 | 6 | 2.11x | 2.20x | 0 | 0 | 0.953 | 0.878 | 1.014 |
| rows of 10 | 8 | 2.27x | 2.30x | 0 | 0 | 0.985 | 0.866 | 1.134 |
| rows of 12 | 6 | 2.47x | 2.59x | 0 | 0 | 0.978 | 0.931 | 1.012 |
| rows of 16 | 8 | 1.33x | 1.24x | 2 | 3 | 1.086 | 0.817 | 2.259 |
| rows of 32 | 5 | 1.49x | 1.41x | 1 | 1 | 1.037 | 0.967 | 1.230 |
| N1 pow2 | 8 | 2.33x | 2.67x | 0 | 0 | 0.899 | 0.588 | 1.230 |
| N1 comp | 12 | 1.52x | 1.60x | 3 | 3 | 0.943 | 0.817 | 1.020 |
| N1 odd | 13 | 2.29x | 2.25x | 1 | 1 | 1.004 | 0.934 | 1.134 |
| N1 prime | 16 | 1.95x | 1.86x | 0 | 1 | 1.048 | 0.943 | 2.259 |
| L1 | 36 | 1.95x | 1.96x | 4 | 5 | 0.994 | 0.588 | 2.259 |
| L2 | 13 | 2.04x | 2.12x | 0 | 0 | 0.960 | 0.836 | 1.230 |

- slowest s2a/base: 31x16 2.259, 256x32 1.230, 105x10 1.134, 15x16 1.097, 17x16 1.037, 7x10 1.030, 18x32 1.020, 7x4 1.014

- fastest s2a/base: 2x4 0.588, 6x16 0.817, 4096x6 0.836, 256x10 0.866, 42x8 0.878, 4374x10 0.882, 1024x4 0.885, 2058x8 0.886

- s2a slower than MKL: 31x16 0.59, 6x6 0.65, 105x16 0.72, 150x16 0.88, 18x32 0.98

**1 thread, 49 cells.**

| Group | Cells | base vs MKL | s2a vs MKL | Below MKL (base) | Below MKL (s2a) | s2a / base time | min | max |
|---|---|---|---|---|---|---|---|---|
| **all** | 49 | 1.93x | 2.94x | 2 | 0 | 0.655 | 0.454 | 1.007 |
| rows of 4 | 7 | 3.20x | 4.64x | 0 | 0 | 0.689 | 0.500 | 0.875 |
| rows of 6 | 9 | 1.88x | 3.50x | 1 | 0 | 0.536 | 0.454 | 0.663 |
| rows of 8 | 6 | 2.23x | 3.37x | 0 | 0 | 0.662 | 0.545 | 0.870 |
| rows of 10 | 8 | 1.89x | 2.91x | 0 | 0 | 0.650 | 0.490 | 1.007 |
| rows of 12 | 6 | 1.69x | 2.70x | 0 | 0 | 0.625 | 0.522 | 0.911 |
| rows of 16 | 8 | 1.50x | 2.24x | 1 | 0 | 0.671 | 0.573 | 0.929 |
| rows of 32 | 5 | 1.52x | 1.69x | 0 | 0 | 0.895 | 0.749 | 1.001 |
| N1 pow2 | 8 | 1.98x | 3.13x | 0 | 0 | 0.632 | 0.500 | 0.901 |
| N1 comp | 12 | 1.69x | 2.73x | 2 | 0 | 0.619 | 0.478 | 0.749 |
| N1 odd | 13 | 1.89x | 3.16x | 0 | 0 | 0.600 | 0.454 | 1.007 |
| N1 prime | 16 | 2.13x | 2.85x | 0 | 0 | 0.749 | 0.529 | 1.001 |
| L1 | 36 | 2.14x | 3.40x | 2 | 0 | 0.628 | 0.454 | 1.007 |
| L2 | 13 | 1.45x | 1.97x | 0 | 0 | 0.737 | 0.523 | 0.987 |

- slowest s2a/base: 361x10 1.007, 61x32 1.001, 1031x32 0.987, 509x16 0.929, 4099x12 0.911, 256x32 0.901, 2x4 0.875, 509x8 0.870

- fastest s2a/base: 15x6 0.454, 70x6 0.478, 15x10 0.490, 16x4 0.500, 105x10 0.513, 45x12 0.522, 225x6 0.523, 900x6 0.523

- s2a slower than MKL:


### 4.3 The estimate's plans at 8 threads, 107 planes: `base` against `s2d`

> **Cells:** the 107 planes of 4.1. **Rounds:** 1. The two libraries' plans are identical at 8 threads, so this
> table measures the run's noise.

**8 threads, 107 cells.**

| Group | Cells | base vs MKL | s2d vs MKL | Below MKL (base) | Below MKL (s2d) | s2d / base time | min | max |
|---|---|---|---|---|---|---|---|---|
| **all** | 107 | 1.82x | 1.82x | 14 | 14 | 1.019 | 0.898 | 1.236 |
| rows of 4 | 15 | 2.05x | 2.03x | 1 | 1 | 1.021 | 0.916 | 1.098 |
| rows of 6 | 18 | 2.10x | 2.12x | 2 | 2 | 1.020 | 0.960 | 1.227 |
| rows of 8 | 13 | 2.03x | 2.02x | 1 | 1 | 1.014 | 0.955 | 1.058 |
| rows of 10 | 17 | 2.04x | 2.02x | 2 | 2 | 1.015 | 0.959 | 1.062 |
| rows of 12 | 13 | 2.04x | 2.04x | 1 | 1 | 1.017 | 0.959 | 1.170 |
| rows of 16 | 18 | 1.23x | 1.25x | 6 | 6 | 1.013 | 0.898 | 1.113 |
| rows of 32 | 13 | 1.52x | 1.53x | 1 | 1 | 1.035 | 0.958 | 1.236 |
| N1 pow2 | 28 | 1.88x | 1.91x | 4 | 4 | 1.018 | 0.955 | 1.236 |
| N1 comp | 30 | 1.67x | 1.66x | 4 | 4 | 1.021 | 0.960 | 1.227 |
| N1 odd | 24 | 2.27x | 2.25x | 1 | 1 | 1.020 | 0.898 | 1.197 |
| N1 prime | 25 | 1.57x | 1.56x | 5 | 5 | 1.016 | 0.963 | 1.113 |
| L1 | 67 | 1.86x | 1.89x | 10 | 10 | 1.010 | 0.955 | 1.098 |
| L2 | 31 | 1.66x | 1.65x | 4 | 4 | 1.026 | 0.898 | 1.227 |
| L3 | 9 | 2.04x | 1.92x | 0 | 0 | 1.062 | 0.982 | 1.236 |

- slowest s2d/base: 65536x32 1.236, 30000x6 1.227, 225x32 1.197, 30000x12 1.170, 1024x12 1.142, 65537x16 1.113, 9x4 1.098, 6x16 1.095

- fastest s2d/base: 945x16 0.898, 3375x4 0.916, 256x8 0.955, 3375x32 0.958, 16x12 0.959, 361x10 0.959, 900x6 0.960, 4099x12 0.963

- s2d slower than MKL: 10x10 0.40, 16x16 0.48, 509x8 0.62, 4099x12 0.64, 6x6 0.65, 1031x4 0.70, 32x32 0.73, 128x16 0.76, 150x16 0.77, 105x16 0.85, 1031x10 0.87, 64x16 0.88, 18x16 0.96, 4099x6 0.97


## 5. The large 2D grid (2026-12-01)

The keep-or-revert grid for the 2D rows kernel in in-place C2R: `base` against `main 00:08`.

### 5.1 Part A: the estimate's plans, 213 planes, one thread

> **Cells:** rows of 4 to 32; pow2, composite, odd and prime N1 from the L1 to past the L3. **Rounds:** 2.

**1 thread, 213 cells.**

| Group | Cells | base vs MKL | main 00:08 vs MKL | Below MKL (base) | Below MKL (main 00:08) | main 00:08 / base time | min | max |
|---|---|---|---|---|---|---|---|---|
| **all** | 213 | 1.51x | 2.02x | 23 | 7 | 0.747 | 0.269 | 1.088 |
| rows of 4 | 31 | 1.75x | 2.23x | 4 | 3 | 0.782 | 0.500 | 0.974 |
| rows of 6 | 34 | 1.61x | 2.58x | 3 | 0 | 0.627 | 0.269 | 0.972 |
| rows of 8 | 27 | 1.70x | 2.12x | 2 | 1 | 0.799 | 0.546 | 0.988 |
| rows of 10 | 32 | 1.45x | 2.15x | 1 | 0 | 0.676 | 0.349 | 0.982 |
| rows of 12 | 28 | 1.42x | 1.94x | 1 | 0 | 0.731 | 0.418 | 0.987 |
| rows of 16 | 33 | 1.22x | 1.65x | 11 | 3 | 0.743 | 0.464 | 0.994 |
| rows of 32 | 28 | 1.50x | 1.59x | 1 | 0 | 0.946 | 0.711 | 1.088 |
| N1 pow2 | 51 | 1.32x | 1.91x | 9 | 1 | 0.692 | 0.269 | 1.075 |
| N1 comp | 58 | 1.46x | 1.97x | 4 | 0 | 0.742 | 0.349 | 1.088 |
| N1 odd | 51 | 1.64x | 2.23x | 2 | 0 | 0.738 | 0.329 | 1.085 |
| N1 prime | 53 | 1.64x | 2.00x | 8 | 6 | 0.817 | 0.400 | 1.003 |
| L1 | 91 | 1.68x | 2.69x | 12 | 2 | 0.625 | 0.269 | 1.088 |
| L2 | 58 | 1.32x | 1.66x | 4 | 2 | 0.795 | 0.611 | 1.085 |
| L3 | 36 | 1.41x | 1.60x | 4 | 1 | 0.886 | 0.722 | 1.078 |
| >L3 | 28 | 1.53x | 1.62x | 3 | 2 | 0.939 | 0.876 | 1.075 |

- slowest main 00:08/base: 18x32 1.088, 3969x32 1.085, 8750x32 1.078, 262144x32 1.075, 60025x32 1.048, 588x32 1.030, 225x32 1.021, 276480x32 1.016

- fastest main 00:08/base: 16x6 0.269, 64x6 0.320, 15x6 0.329, 9x6 0.345, 10x10 0.349, 64x10 0.366, 6x6 0.375, 15x10 0.376

- main slower than MKL: 509x4 0.63, 116507x16 0.81, 509x8 0.87, 1048576x4 0.91, 1031x4 0.95, 509x16 0.95, 524287x16 0.98


### 5.2 Part B: the measuring planner, 185 planes, 1 and 8 threads

> **Cells:** part A's cells within the L3. **Rounds:** 2 at each thread count. **Stores:** one copy each, planned
> in round 1, replayed in round 2.

**8 threads, 185 cells.**

| Group | Cells | base vs MKL | main 00:08 vs MKL | Below MKL (base) | Below MKL (main 00:08) | main 00:08 / base time | min | max |
|---|---|---|---|---|---|---|---|---|
| **all** | 185 | 1.98x | 2.09x | 17 | 15 | 0.946 | 0.355 | 1.298 |
| rows of 4 | 27 | 2.15x | 2.23x | 2 | 2 | 0.966 | 0.588 | 1.153 |
| rows of 6 | 30 | 2.17x | 2.38x | 2 | 2 | 0.918 | 0.520 | 1.033 |
| rows of 8 | 23 | 2.32x | 2.48x | 0 | 0 | 0.940 | 0.355 | 1.084 |
| rows of 10 | 28 | 2.10x | 2.28x | 1 | 1 | 0.913 | 0.765 | 1.008 |
| rows of 12 | 24 | 2.26x | 2.38x | 0 | 0 | 0.935 | 0.762 | 1.107 |
| rows of 16 | 29 | 1.45x | 1.55x | 7 | 6 | 0.942 | 0.753 | 1.026 |
| rows of 32 | 24 | 1.64x | 1.60x | 5 | 4 | 1.024 | 0.903 | 1.298 |
| N1 pow2 | 44 | 2.07x | 2.23x | 4 | 4 | 0.927 | 0.588 | 1.215 |
| N1 comp | 51 | 1.80x | 1.92x | 7 | 6 | 0.937 | 0.520 | 1.298 |
| N1 odd | 44 | 2.28x | 2.40x | 2 | 2 | 0.954 | 0.762 | 1.197 |
| N1 prime | 46 | 1.84x | 1.89x | 4 | 3 | 0.967 | 0.355 | 1.110 |
| L1 | 91 | 1.80x | 1.87x | 13 | 12 | 0.960 | 0.520 | 1.298 |
| L2 | 58 | 2.02x | 2.23x | 0 | 0 | 0.907 | 0.355 | 1.215 |
| L3 | 36 | 2.42x | 2.48x | 4 | 3 | 0.975 | 0.783 | 1.153 |

- slowest main 00:08/base: 90x32 1.298, 256x32 1.215, 225x32 1.197, 349920x4 1.153, 81x32 1.134, 89x32 1.110, 131072x12 1.107, 2058x8 1.084

- fastest main 00:08/base: 13109x8 0.355, 70x6 0.520, 2x4 0.588, 256x16 0.753, 9375x12 0.762, 1024x10 0.765, 1050x6 0.776, 15625x12 0.777

- main slower than MKL: 10x10 0.41, 16x16 0.48, 162x16 0.57, 6x6 0.65, 262147x6 0.68, 105x16 0.68, 128x16 0.68, 90x32 0.72, 32x32 0.73, 81x32 0.84, 61681x32 0.85, 349529x4 0.85, 150x16 0.88, 500x4 0.96, 64x16 0.98

**1 thread, 185 cells.**

| Group | Cells | base vs MKL | main 00:08 vs MKL | Below MKL (base) | Below MKL (main 00:08) | main 00:08 / base time | min | max |
|---|---|---|---|---|---|---|---|---|
| **all** | 185 | 1.61x | 2.23x | 12 | 6 | 0.720 | 0.375 | 1.516 |
| rows of 4 | 27 | 2.03x | 2.64x | 2 | 2 | 0.768 | 0.486 | 1.516 |
| rows of 6 | 30 | 1.77x | 2.99x | 2 | 1 | 0.592 | 0.375 | 0.986 |
| rows of 8 | 23 | 1.82x | 2.50x | 0 | 0 | 0.728 | 0.551 | 0.974 |
| rows of 10 | 28 | 1.54x | 2.38x | 1 | 0 | 0.645 | 0.446 | 0.992 |
| rows of 12 | 24 | 1.44x | 2.09x | 0 | 0 | 0.689 | 0.420 | 0.978 |
| rows of 16 | 29 | 1.30x | 1.72x | 6 | 2 | 0.759 | 0.537 | 1.010 |
| rows of 32 | 24 | 1.47x | 1.56x | 1 | 1 | 0.938 | 0.710 | 1.072 |
| N1 pow2 | 44 | 1.43x | 2.06x | 3 | 3 | 0.697 | 0.375 | 1.010 |
| N1 comp | 51 | 1.51x | 2.27x | 5 | 0 | 0.666 | 0.460 | 0.994 |
| N1 odd | 44 | 1.70x | 2.46x | 1 | 0 | 0.693 | 0.444 | 1.072 |
| N1 prime | 46 | 1.80x | 2.15x | 3 | 3 | 0.837 | 0.529 | 1.516 |
| L1 | 91 | 1.86x | 2.91x | 8 | 3 | 0.637 | 0.375 | 1.516 |
| L2 | 58 | 1.37x | 1.77x | 2 | 1 | 0.772 | 0.522 | 1.072 |
| L3 | 36 | 1.44x | 1.65x | 2 | 2 | 0.874 | 0.726 | 1.056 |

- slowest main 00:08/base: 61x4 1.516, 3375x32 1.072, 3969x32 1.056, 61681x32 1.056, 16x16 1.010, 3853x32 1.008, 61x32 1.003, 32x32 1.001

- fastest main 00:08/base: 16x6 0.375, 64x6 0.414, 16x12 0.420, 15x6 0.444, 64x10 0.446, 10x10 0.460, 70x6 0.478, 256x6 0.485

- main slower than MKL: 16x16 0.66, 262147x6 0.87, 349529x4 0.87, 32x32 0.95, 1031x4 0.95, 128x16 0.99


Two causes behind these tables were traced:

- **61x4 at one thread (1.52x):** the column race split differently in the two stores. Base's crowned Bluestein,
  whose turned pass won (698 ns). Main's crowned Rader, and on a real column a Rader chain was never timed against
  the turned pass (1058 ns). 68 of 533 in-place rows differ in their column tokens between the two stores. 13109x8
  at 8 threads (0.355x) is the same split the other way. `main 19:05` times the turned pass on real Rader columns.
- **Small planes with rows of 32 at 8 threads (90x32 1.30, 256x32 1.22, 225x32 1.20, 81x32 1.13):** the 8-thread
  race crowned the rows kernel, which threaded its rows on these planes. Both rounds show it. `main 19:05` times
  the rows on one thread too.

## 6. The rows kernel against the per-row route (2026-12-01)

> **Library:** `main 00:08`. Per cell, one unpinned create plans and banks the cell. Then the arms run pinned
> (`VFFT_IL2D_RX[_C2R]=lm|door`, at one thread also `VFFT_IL2D_TF[_C2R]=0|1`), with the destroying form off; every
> other choice is the store's. Each arm is checked against N times the input, then timed with TSC, 9 rounds of
> medians.
> **Cells:** rows of 4 to 32 over the four N1 classes in each cache region, plus extra cells in place.

How to read the tables:

- Each cell gives the geometric mean over the N1 classes, then [min-max] across them, then how many cells exceed
  1.03.
- **lm best / door best:** each route at its better walk form; below 1, the rows kernel is faster.
- **At the estimate's walk:** both routes with the walk the estimate of `main 00:08` picks: on for C2R, and for
  R2C on past the L2 or for rows of 32 from 256 rows on.
- **Walk on / off:** below 1, the walk pays.

### 6.1 One thread

#### C2R in place, 1 thread (120 cells)

*lm best / door best (gmean over the classes; [min-max]; cells > 1.03)*

| Rows | L1 | L2 | L3 | past L3 | all |
|---|---|---|---|---|---|
| 4 | 0.65 [0.62-0.76] | 0.80 [0.75-0.87] | 0.93 [0.90-0.98] | 0.91 [0.87-0.99] | 0.81 |
| 6 | 0.54 [0.47-0.78] | 0.67 [0.62-0.79] | 0.84 [0.79-0.98] | 0.89 [0.82-0.97] | 0.72 |
| 8 | 0.68 [0.61-0.82] | 0.84 [0.78-0.94] | 0.88 [0.83-0.99] | 0.92 [0.88-0.99] | 0.82 |
| 10 | 0.59 [0.55-0.65] | 0.71 [0.61-0.87] | 0.86 [0.80-0.94] | 0.90 [0.85-0.99] | 0.75 |
| 12 | 0.64 [0.58-0.82] | 0.77 [0.71-0.92] | 0.86 [0.80-0.97] | 0.90 [0.86-0.98] | 0.79 |
| 16 | 0.66 [0.52-0.85] | 0.78 [0.73-0.89] | 0.87 [0.82-0.99] | 0.92 [0.88-0.98] | 0.80 |
| 32 | 0.82 [0.58-0.95] | 1.00 [0.92-1.06] (1 > 1.03) | 0.98 [0.95-1.00] | 0.98 [0.91-1.09] (1 > 1.03) | 0.94 |

- all   0.804 over 112 cells, 2 > 1.03, 93 < 0.97

*lm / door at the estimate's walk (gmean over the classes; [min-max]; cells > 1.03)*

| Rows | L1 | L2 | L3 | past L3 | all |
|---|---|---|---|---|---|
| 4 | 0.76 [0.70-0.80] | 0.86 [0.82-0.89] | 0.92 [0.90-0.98] | 0.91 [0.87-0.99] | 0.86 |
| 6 | 0.63 [0.50-0.77] | 0.70 [0.64-0.79] | 0.84 [0.79-0.98] | 0.89 [0.82-0.97] | 0.76 |
| 8 | 0.76 [0.70-0.82] | 0.86 [0.80-0.94] | 0.88 [0.83-0.97] | 0.92 [0.88-0.99] | 0.85 |
| 10 | 0.65 [0.56-0.72] | 0.72 [0.66-0.87] | 0.86 [0.80-0.94] | 0.90 [0.85-0.99] | 0.78 |
| 12 | 0.67 [0.59-0.82] | 0.78 [0.71-0.91] | 0.85 [0.80-0.96] | 0.90 [0.86-0.98] | 0.80 |
| 16 | 0.69 [0.53-0.85] | 0.80 [0.73-0.90] | 0.87 [0.82-0.99] | 0.92 [0.88-0.98] | 0.82 |
| 32 | 0.83 [0.59-0.95] | 1.00 [0.94-1.06] (1 > 1.03) | 0.99 [0.95-1.02] | 0.98 [0.91-1.09] (1 > 1.03) | 0.95 |

- all   0.828 over 112 cells, 2 > 1.03, 96 < 0.97

*lm: walk on / off (gmean over the classes; [min-max]; cells > 1.03)*

| Rows | L1 | L2 | L3 | past L3 | all |
|---|---|---|---|---|---|
| 4 | 1.16 [1.01-1.29] (3 > 1.03) | 1.07 [0.99-1.12] (3 > 1.03) | 0.90 [0.84-1.00] | 0.88 [0.80-1.00] | 0.99 |
| 6 | 1.16 [1.00-1.45] (3 > 1.03) | 1.06 [1.00-1.15] (2 > 1.03) | 0.83 [0.77-1.00] | 0.88 [0.78-1.00] | 0.97 |
| 8 | 1.12 [0.99-1.22] (3 > 1.03) | 1.01 [0.97-1.05] (2 > 1.03) | 0.83 [0.72-1.00] | 0.86 [0.80-1.00] | 0.95 |
| 10 | 1.09 [0.97-1.32] (2 > 1.03) | 1.02 [0.97-1.08] (1 > 1.03) | 0.85 [0.75-1.00] | 0.85 [0.74-1.00] | 0.95 |
| 12 | 1.05 [1.00-1.08] (3 > 1.03) | 0.99 [0.94-1.04] (1 > 1.03) | 0.82 [0.72-0.99] | 0.83 [0.77-1.00] | 0.92 |
| 16 | 1.05 [0.99-1.11] (2 > 1.03) | 1.00 [0.94-1.04] (1 > 1.03) | 0.83 [0.75-0.99] | 0.84 [0.77-1.00] | 0.93 |
| 32 | 1.00 [0.98-1.02] | 0.98 [0.90-1.02] | 0.82 [0.74-1.03] | 0.85 [0.78-1.01] | 0.91 |

- all   0.944 over 112 cells, 26 > 1.03, 47 < 0.97

*door: walk on / off (gmean over the classes; [min-max]; cells > 1.03)*

| Rows | L1 | L2 | L3 | past L3 | all |
|---|---|---|---|---|---|
| 4 | 0.86 [0.77-1.00] | 0.91 [0.81-1.00] | 0.88 [0.79-1.00] | 0.92 [0.87-0.99] | 0.89 |
| 6 | 0.93 [0.87-1.01] | 1.00 [0.99-1.02] | 0.90 [0.85-1.00] | 0.93 [0.88-1.01] | 0.94 |
| 8 | 0.92 [0.87-0.98] | 0.95 [0.92-0.99] | 0.90 [0.84-1.02] | 0.91 [0.86-1.00] | 0.92 |
| 10 | 0.92 [0.88-0.99] | 0.95 [0.91-1.00] | 0.88 [0.82-0.99] | 0.90 [0.82-1.00] | 0.91 |
| 12 | 0.91 [0.86-0.99] | 0.92 [0.87-1.02] | 0.87 [0.80-1.01] | 0.88 [0.82-1.00] | 0.89 |
| 16 | 0.97 [0.95-1.00] | 0.95 [0.93-1.00] | 0.90 [0.84-0.99] | 0.88 [0.78-1.00] | 0.93 |
| 32 | 0.90 [0.80-1.00] | 0.86 [0.77-1.00] | 0.82 [0.76-0.98] | 0.85 [0.72-1.00] | 0.86 |

- all   0.905 over 112 cells, 0 > 1.03, 78 < 0.97
- lm slower (best/best > 1.03): 262144x32 pow2 >L3 1.09, 3969x32 odd L2 1.06
- extras: 18x32 lm0 328 lm1 483 door0 549 door1 444; 225x32 lm0 7649 lm1 7706 door0 9289 door1 7728; 588x32 lm0 20641 lm1 21568 door0 25087 door1 20664; 8750x32 lm0 558086 lm1 512758 door0 597104 door1 514594; 32x32 lm0 504 lm1 495 door0 907 door1 925; 15x32 lm0 269 lm1 267 door0 442 door1 445; 61x32 lm0 2768 lm1 2789 door0 3348 door1 3365; 7x32 lm0 132 lm1 132 door0 188 door1 188

#### C2R out of place, 1 thread (112 cells)

*lm best / door best (gmean over the classes; [min-max]; cells > 1.03)*

| Rows | L1 | L2 | L3 | past L3 | all |
|---|---|---|---|---|---|
| 4 | 0.73 [0.66-0.86] | 0.82 [0.76-0.93] | 0.92 [0.88-0.99] | 0.93 [0.89-1.00] | 0.85 |
| 6 | 0.56 [0.46-0.82] | 0.71 [0.65-0.82] | 0.85 [0.77-0.98] | 0.89 [0.85-0.97] | 0.74 |
| 8 | 0.68 [0.60-0.86] | 0.80 [0.72-0.93] | 0.89 [0.83-0.98] | 0.92 [0.88-0.99] | 0.82 |
| 10 | 0.58 [0.52-0.68] | 0.71 [0.65-0.88] | 0.83 [0.76-0.94] | 0.91 [0.85-0.99] | 0.75 |
| 12 | 0.65 [0.57-0.85] | 0.75 [0.68-0.92] | 0.84 [0.75-0.99] | 0.88 [0.83-0.98] | 0.78 |
| 16 | 0.72 [0.61-0.88] | 0.81 [0.77-0.91] | 0.90 [0.86-0.97] | 0.94 [0.90-1.00] | 0.84 |
| 32 | 0.82 [0.73-0.89] | 0.95 [0.94-0.97] | 0.95 [0.91-1.00] | 0.94 [0.82-1.03] | 0.91 |

- all   0.810 over 112 cells, 0 > 1.03, 99 < 0.97

*lm / door at the estimate's walk (gmean over the classes; [min-max]; cells > 1.03)*

| Rows | L1 | L2 | L3 | past L3 | all |
|---|---|---|---|---|---|
| 4 | 0.77 [0.66-0.86] | 0.84 [0.76-0.93] | 0.92 [0.88-0.99] | 0.93 [0.89-1.00] | 0.86 |
| 6 | 0.63 [0.52-0.82] | 0.73 [0.66-0.82] | 0.85 [0.77-0.98] | 0.89 [0.85-0.97] | 0.77 |
| 8 | 0.78 [0.69-0.88] | 0.80 [0.71-0.93] | 0.89 [0.83-0.98] | 0.92 [0.88-0.99] | 0.85 |
| 10 | 0.67 [0.55-0.75] | 0.75 [0.70-0.86] | 0.83 [0.76-0.94] | 0.91 [0.85-0.97] | 0.78 |
| 12 | 0.67 [0.57-0.83] | 0.76 [0.68-0.92] | 0.84 [0.75-0.99] | 0.88 [0.83-0.98] | 0.78 |
| 16 | 0.74 [0.59-0.85] | 0.83 [0.77-0.91] | 0.91 [0.86-0.99] | 0.94 [0.90-1.01] | 0.85 |
| 32 | 0.86 [0.73-0.95] | 0.97 [0.94-0.99] | 0.95 [0.91-1.01] | 0.95 [0.82-1.03] | 0.93 |

- all   0.830 over 112 cells, 0 > 1.03, 95 < 0.97

*lm: walk on / off (gmean over the classes; [min-max]; cells > 1.03)*

| Rows | L1 | L2 | L3 | past L3 | all |
|---|---|---|---|---|---|
| 4 | 1.15 [1.01-1.32] (3 > 1.03) | 1.04 [1.00-1.10] (2 > 1.03) | 0.85 [0.76-1.00] | 0.90 [0.85-1.00] | 0.98 |
| 6 | 1.17 [0.99-1.27] (3 > 1.03) | 1.07 [0.99-1.16] (2 > 1.03) | 0.85 [0.75-1.00] | 0.87 [0.76-1.00] | 0.98 |
| 8 | 1.16 [1.03-1.30] (4 > 1.03) | 0.98 [0.94-1.00] | 0.81 [0.72-1.00] | 0.85 [0.80-0.94] | 0.94 |
| 10 | 1.16 [1.01-1.40] (3 > 1.03) | 1.05 [0.99-1.10] (3 > 1.03) | 0.82 [0.75-0.99] | 0.84 [0.79-0.85] | 0.96 |
| 12 | 1.03 [0.96-1.13] (2 > 1.03) | 0.99 [0.95-1.06] (1 > 1.03) | 0.81 [0.72-1.00] | 0.83 [0.75-0.99] | 0.91 |
| 16 | 1.02 [0.90-1.09] (2 > 1.03) | 1.03 [1.00-1.08] (2 > 1.03) | 0.82 [0.73-1.02] | 0.85 [0.78-1.01] | 0.92 |
| 32 | 1.06 [0.99-1.14] (2 > 1.03) | 1.02 [0.98-1.04] (2 > 1.03) | 0.81 [0.71-1.01] | 0.81 [0.75-1.01] | 0.92 |

- all   0.943 over 112 cells, 31 > 1.03, 49 < 0.97

*door: walk on / off (gmean over the classes; [min-max]; cells > 1.03)*

| Rows | L1 | L2 | L3 | past L3 | all |
|---|---|---|---|---|---|
| 4 | 1.09 [1.01-1.15] (3 > 1.03) | 1.02 [1.00-1.04] (2 > 1.03) | 0.87 [0.82-1.00] | 0.93 [0.90-1.00] | 0.98 |
| 6 | 1.06 [1.00-1.09] (3 > 1.03) | 1.05 [1.00-1.08] (3 > 1.03) | 0.93 [0.89-1.00] | 0.93 [0.84-1.00] | 0.99 |
| 8 | 1.01 [0.98-1.04] (1 > 1.03) | 0.98 [0.96-1.02] | 0.87 [0.80-0.99] | 0.91 [0.86-1.00] | 0.94 |
| 10 | 1.00 [0.98-1.03] (1 > 1.03) | 0.98 [0.95-1.03] | 0.92 [0.84-1.01] | 0.92 [0.88-1.02] | 0.96 |
| 12 | 1.01 [0.99-1.02] | 0.97 [0.92-1.01] | 0.87 [0.81-0.99] | 0.91 [0.86-1.00] | 0.94 |
| 16 | 1.01 [0.97-1.04] (1 > 1.03) | 1.00 [0.98-1.01] | 0.88 [0.82-1.00] | 0.90 [0.85-1.00] | 0.95 |
| 32 | 0.99 [0.97-1.02] | 0.95 [0.92-0.99] | 0.87 [0.78-0.99] | 0.87 [0.75-0.99] | 0.92 |

- all   0.951 over 112 cells, 14 > 1.03, 51 < 0.97

#### R2C out of place, 1 thread (112 cells)

*lm best / door best (gmean over the classes; [min-max]; cells > 1.03)*

| Rows | L1 | L2 | L3 | past L3 | all |
|---|---|---|---|---|---|
| 4 | 0.74 [0.68-0.88] | 0.85 [0.82-0.93] | 0.91 [0.85-1.00] | 0.94 [0.90-1.02] | 0.86 |
| 6 | 0.58 [0.49-0.83] | 0.71 [0.65-0.81] | 0.86 [0.81-0.99] | 0.88 [0.84-0.97] | 0.75 |
| 8 | 0.73 [0.67-0.89] | 0.84 [0.81-0.93] | 0.90 [0.86-0.98] | 0.94 [0.89-1.00] | 0.85 |
| 10 | 0.60 [0.55-0.70] | 0.72 [0.67-0.87] | 0.86 [0.79-0.94] | 0.89 [0.80-1.15] (1 > 1.03) | 0.76 |
| 12 | 0.68 [0.61-0.85] | 0.78 [0.72-0.93] | 0.86 [0.82-0.97] | 0.89 [0.85-0.98] | 0.80 |
| 16 | 0.73 [0.61-0.88] | 0.82 [0.78-0.94] | 0.91 [0.85-1.01] | 0.93 [0.89-1.00] | 0.84 |
| 32 | 0.87 [0.77-0.94] | 0.90 [0.86-0.99] | 0.94 [0.86-1.02] | 0.89 [0.81-0.99] | 0.90 |

- all   0.821 over 112 cells, 1 > 1.03, 97 < 0.97

*lm / door at the estimate's walk (gmean over the classes; [min-max]; cells > 1.03)*

| Rows | L1 | L2 | L3 | past L3 | all |
|---|---|---|---|---|---|
| 4 | 0.74 [0.68-0.88] | 0.85 [0.82-0.93] | 0.90 [0.85-1.00] | 0.94 [0.90-1.03] | 0.86 |
| 6 | 0.58 [0.49-0.83] | 0.71 [0.65-0.81] | 0.86 [0.81-0.98] | 0.88 [0.84-0.98] | 0.75 |
| 8 | 0.73 [0.67-0.89] | 0.84 [0.81-0.93] | 0.90 [0.86-0.98] | 0.95 [0.89-1.04] (1 > 1.03) | 0.85 |
| 10 | 0.60 [0.55-0.70] | 0.71 [0.67-0.86] | 0.85 [0.74-0.95] | 0.86 [0.80-1.00] | 0.75 |
| 12 | 0.68 [0.61-0.85] | 0.78 [0.72-0.92] | 0.85 [0.78-0.97] | 0.89 [0.85-0.98] | 0.79 |
| 16 | 0.73 [0.61-0.89] | 0.82 [0.78-0.94] | 0.91 [0.85-1.02] | 0.93 [0.89-1.00] | 0.84 |
| 32 | 0.87 [0.77-0.92] | 0.88 [0.80-0.99] | 0.90 [0.83-1.02] | 0.80 [0.52-1.00] | 0.86 |

- all   0.813 over 112 cells, 1 > 1.03, 98 < 0.97

*lm: walk on / off (gmean over the classes; [min-max]; cells > 1.03)*

| Rows | L1 | L2 | L3 | past L3 | all |
|---|---|---|---|---|---|
| 4 | 1.24 [1.00-1.42] (3 > 1.03) | 1.04 [1.00-1.08] (3 > 1.03) | 0.95 [0.89-1.03] | 0.89 [0.82-1.00] | 1.02 |
| 6 | 1.13 [1.00-1.24] (3 > 1.03) | 1.08 [1.00-1.22] (3 > 1.03) | 0.92 [0.86-1.00] | 0.85 [0.72-1.00] | 0.99 |
| 8 | 1.23 [1.00-1.37] (3 > 1.03) | 1.03 [1.01-1.05] (3 > 1.03) | 0.91 [0.84-1.00] | 0.85 [0.75-1.04] (1 > 1.03) | 0.99 |
| 10 | 1.23 [1.00-1.44] (3 > 1.03) | 1.10 [1.08-1.15] (4 > 1.03) | 0.92 [0.87-1.02] | 0.83 [0.72-1.00] | 1.01 |
| 12 | 1.11 [1.01-1.22] (3 > 1.03) | 1.06 [1.00-1.09] (3 > 1.03) | 0.88 [0.81-1.00] | 0.80 [0.72-1.00] | 0.96 |
| 16 | 1.10 [0.99-1.23] (2 > 1.03) | 1.05 [1.01-1.11] (2 > 1.03) | 0.88 [0.84-1.01] | 0.80 [0.71-1.00] | 0.95 |
| 32 | 1.01 [1.00-1.03] (1 > 1.03) | 0.92 [0.88-1.00] | 0.91 [0.83-0.99] | 0.82 [0.71-1.02] | 0.91 |

- all   0.976 over 112 cells, 37 > 1.03, 43 < 0.97

*door: walk on / off (gmean over the classes; [min-max]; cells > 1.03)*

| Rows | L1 | L2 | L3 | past L3 | all |
|---|---|---|---|---|---|
| 4 | 1.10 [1.02-1.19] (3 > 1.03) | 1.02 [1.01-1.05] (1 > 1.03) | 0.99 [0.93-1.06] (1 > 1.03) | 0.91 [0.86-0.99] | 1.01 |
| 6 | 1.03 [1.00-1.08] (2 > 1.03) | 1.03 [1.00-1.07] (1 > 1.03) | 0.96 [0.89-1.01] | 0.92 [0.78-1.00] | 0.98 |
| 8 | 1.08 [1.02-1.12] (3 > 1.03) | 1.01 [0.99-1.03] (1 > 1.03) | 0.93 [0.90-0.98] | 0.87 [0.80-0.95] | 0.97 |
| 10 | 1.08 [1.01-1.21] (3 > 1.03) | 1.02 [0.99-1.06] (1 > 1.03) | 0.96 [0.88-1.06] (1 > 1.03) | 0.94 [0.78-1.15] (1 > 1.03) | 1.00 |
| 12 | 1.06 [1.00-1.09] (3 > 1.03) | 1.04 [0.99-1.07] (3 > 1.03) | 0.96 [0.89-1.05] (1 > 1.03) | 0.87 [0.79-1.00] | 0.98 |
| 16 | 1.05 [1.00-1.09] (2 > 1.03) | 1.05 [1.01-1.14] (2 > 1.03) | 0.94 [0.89-0.99] | 0.85 [0.76-1.00] | 0.97 |
| 32 | 1.05 [0.98-1.11] (2 > 1.03) | 1.03 [1.00-1.07] (1 > 1.03) | 1.04 [0.97-1.21] (1 > 1.03) | 1.05 [0.81-1.54] (1 > 1.03) | 1.04 |

- all   0.992 over 112 cells, 34 > 1.03, 34 < 0.97
- lm slower (best/best > 1.03): 786431x10 prime >L3 1.15


### 6.2 Eight threads

#### C2R in place, 8 threads (120 cells)

*lm / door (gmean over the classes; [min-max]; cells > 1.03)*

| Rows | L1 | L2 | L3 | past L3 | all |
|---|---|---|---|---|---|
| 4 | 0.60 [0.53-0.68] | 0.94 [0.90-0.99] | 0.96 [0.94-0.99] | 1.01 [1.00-1.03] (1 > 1.03) | 0.86 |
| 6 | 0.92 [0.90-0.95] | 0.91 [0.88-0.99] | 0.99 [0.95-1.01] | 1.00 [0.99-1.00] | 0.95 |
| 8 | 0.67 [0.50-1.18] (1 > 1.03) | 0.93 [0.89-0.98] | 0.99 [0.96-1.00] | 1.00 [0.99-1.01] | 0.89 |
| 10 | 0.92 [0.87-0.99] | 0.87 [0.81-0.97] | 0.92 [0.85-0.99] | 1.01 [1.00-1.02] | 0.93 |
| 12 | 0.92 [0.86-0.98] | 0.85 [0.80-0.94] | 0.95 [0.91-1.02] | 1.00 [0.99-1.01] | 0.93 |
| 16 | 0.79 [0.63-1.00] | 0.90 [0.87-0.98] | 0.96 [0.92-1.00] | 1.00 [1.00-1.01] | 0.91 |
| 32 | 0.88 [0.61-2.35] (1 > 1.03) | 0.92 [0.87-0.98] | 0.97 [0.95-1.01] | 0.98 [0.97-0.99] | 0.94 |

- all   0.915 over 112 cells, 3 > 1.03, 63 < 0.97
- lm slower (best/best > 1.03): 7x32 extra L1 4.71, 15x32 extra L1 3.35, 18x32 extra L1 2.87, 32x32 extra L1 2.60, 64x32 pow2 L1 2.35, 307x8 prime L1 1.18, 225x32 extra L2 1.08, 1572869x4 prime >L3 1.03
- extras: 18x32 lm 1700 door 593; 225x32 lm 6876 door 6369; 588x32 lm 19400 door 19647; 8750x32 lm 157755 door 175029; 32x32 lm 2370 door 910; 15x32 lm 1491 door 445; 61x32 lm 4139 door 5629; 7x32 lm 918 door 195

#### C2R out of place, 8 threads (112 cells)

*lm / door (gmean over the classes; [min-max]; cells > 1.03)*

| Rows | L1 | L2 | L3 | past L3 | all |
|---|---|---|---|---|---|
| 4 | 0.96 [0.94-0.99] | 0.98 [0.96-1.00] | 0.97 [0.94-0.98] | 0.98 [0.96-1.00] | 0.97 |
| 6 | 0.91 [0.88-0.94] | 0.94 [0.91-0.99] | 0.96 [0.85-1.01] | 1.01 [1.00-1.01] | 0.95 |
| 8 | 0.96 [0.92-1.01] | 0.96 [0.93-1.00] | 1.01 [0.99-1.05] (1 > 1.03) | 1.01 [1.00-1.02] | 0.98 |
| 10 | 0.95 [0.90-0.99] | 0.93 [0.90-0.99] | 0.98 [0.91-1.01] | 0.99 [0.99-1.00] | 0.96 |
| 12 | 0.94 [0.91-1.00] | 0.94 [0.91-1.00] | 0.96 [0.87-1.01] | 1.01 [1.00-1.01] | 0.96 |
| 16 | 0.94 [0.91-0.97] | 0.96 [0.94-1.00] | 0.99 [0.94-1.04] (1 > 1.03) | 1.00 [0.99-1.01] | 0.97 |
| 32 | 0.97 [0.95-0.99] | 0.97 [0.94-0.98] | 1.00 [0.91-1.06] (1 > 1.03) | 1.01 [0.96-1.02] | 0.98 |

- all   0.969 over 112 cells, 3 > 1.03, 52 < 0.97
- lm slower (best/best > 1.03): 60025x32 odd L3 1.06, 209952x8 comp L3 1.05, 116640x16 comp L3 1.04

#### R2C out of place, 8 threads (112 cells)

*lm / door (gmean over the classes; [min-max]; cells > 1.03)*

| Rows | L1 | L2 | L3 | past L3 | all |
|---|---|---|---|---|---|
| 4 | 1.01 [0.96-1.07] (1 > 1.03) | 0.99 [0.98-1.00] | 0.96 [0.88-0.99] | 1.01 [1.00-1.03] | 0.99 |
| 6 | 0.95 [0.90-0.99] | 0.99 [0.94-1.01] | 1.00 [0.95-1.07] (1 > 1.03) | 1.00 [0.99-1.01] | 0.98 |
| 8 | 0.99 [0.96-1.03] (1 > 1.03) | 0.99 [0.98-1.00] | 1.01 [0.99-1.04] (1 > 1.03) | 1.00 [1.00-1.01] | 1.00 |
| 10 | 1.01 [1.00-1.02] | 0.99 [0.99-1.01] | 1.01 [1.00-1.03] | 1.00 [0.97-1.01] | 1.00 |
| 12 | 1.02 [0.98-1.05] (2 > 1.03) | 0.99 [0.98-1.00] | 1.02 [0.99-1.04] (1 > 1.03) | 1.00 [1.00-1.01] | 1.01 |
| 16 | 0.98 [0.93-1.01] | 1.00 [0.99-1.00] | 1.04 [1.00-1.07] (2 > 1.03) | 1.01 [1.00-1.02] | 1.01 |
| 32 | 1.11 [1.09-1.14] (4 > 1.03) | 1.01 [1.01-1.03] | 1.00 [0.99-1.02] | 0.99 [0.97-1.02] | 1.03 |

- all   1.003 over 112 cells, 13 > 1.03, 11 < 0.97
- lm slower (best/best > 1.03): 81x32 odd L1 1.14, 89x32 prime L1 1.11, 90x32 comp L1 1.09, 64x32 pow2 L1 1.09, 262144x6 pow2 L3 1.07, 116640x16 comp L3 1.07, 512x4 pow2 L1 1.07, 117649x16 odd L3 1.06, 223x12 prime L1 1.05, 131072x12 pow2 L3 1.04, 209952x8 comp L3 1.04, 300x8 comp L1 1.03, 256x12 pow2 L1 1.03


## 7. Saved rows raced again (2026-11-30)

> **Library:** `s2a`. Each saved one-thread or 8-thread in-place C2R row of `src/wisdom/14900KF/` was timed as
> saved. Then the same cell was raced on a store copy without its row, and the new plan timed.
> The times come from a 100 ns clock, so the smallest cells are coarse.

| Cell | Threads | Saved row (ns) | Raced again (ns) | Raced / saved |
|---|---|---|---|---|
| 4096x16 | 1 | 94300 | 80500 | 0.854 |
| 361x10 | 1 | 6100 | 3700 | 0.607 |
| 16x16 | 1 | 200 | 100 | 0.500 |
| 32x32 | 1 | 700 | 500 | 0.714 |
| 128x16 | 1 | 2300 | 1400 | 0.609 |
| 61x32 | 1 | 3000 | 2800 | 0.933 |
| 16x16x16 | 1 | 2500 | 2200 | 0.880 |
| 32x32x32 | 1 | 24100 | 22800 | 0.946 |
| 256x16x16 | 1 | 54800 | 50600 | 0.923 |
| 128x64x32 | 1 | 282400 | 281600 | 0.997 |
| 8x8x8 | 1 | 400 | 300 | 0.750 |
| 12x12x12 | 1 | 1200 | 1000 | 0.833 |
| 13x8x8 | 1 | 700 | 600 | 0.857 |
| 64x64x16 | 1 | 52000 | 49800 | 0.958 |
| 53x32x32 | 1 | 85700 | 74000 | 0.863 |
| 32x53x32 | 1 | 93400 | 93700 | 1.003 |
| 256x256x16 | 1 | 1562900 | 1488200 | 0.952 |
| 361x10 | 8 | 4400 | 4200 | 0.955 |
| 16x16 | 8 | 700 | 600 | 0.857 |
| 32x32 | 8 | 2100 | 2100 | 1.000 |
| 128x16 | 8 | 3900 | 4000 | 1.026 |
| 61x32 | 8 | 3700 | 4200 | 1.135 |
| 16x16x16 | 8 | 3700 | 2900 | 0.784 |
| 8x8x8 | 8 | 900 | 900 | 1.000 |
| 12x12x12 | 8 | 3500 | 3400 | 0.971 |
| 13x8x8 | 8 | 1800 | 1700 | 0.944 |
| 32x32x32 | 8 | 11900 | 11100 | 0.933 |
| 64x64x16 | 8 | 27300 | 27100 | 0.993 |
| 53x32x32 | 8 | 27200 | 27100 | 0.996 |
| 32x53x32 | 8 | 31100 | 33700 | 1.084 |
| 256x256x16 | 8 | 310300 | 357400 | 1.152 |

## 8. Checks of `main 19:05` (2026-12-01)

> **Library:** `main 19:05`. The machine was loaded at the time (42% average load), so these are checks, not
> timing verdicts.

- **Touch test:** 23 planes, doors 1 and 2, at 1 and 8 threads.
  - Forms: the measured plan, the estimate's, the rows kernel pinned (`lm`, `lm/w1`, `lm/s2/w1`), the rows kernel
    beside the destroying form, the destroying form alone, and the plane queue with K = 3.
  - Result: 398 checks, worst error 1.6e-15, nothing refused.
  - The controls (out-of-place R2C and C2R, in-place R2C, the estimate's plans) are bitwise `base`'s.
- **Prime columns:** 61x4, 61x10, 307x8, 89x32, 173x16, 257x10, 13109x8 and 4099x6.
  - Forms: R2C and C2R, out of place and in place, at 1 and 8 threads, on a fresh store, against the estimate's
    output. All correct.
  - The turned pass against the Rader chain: at 8 threads the turned pass won at 173, 257, 307 and 4099 (4099x4:
    38.8 µs against 181.7). At one thread it won at 4099 only (120 against 181). 61 and 89 keep the chain.
- **The C2R walk past the L2, the estimate at one thread:** `main 00:08` against `main 19:05`, 2 rounds. The
  `main 19:05` column was taken with the build before the turned-pass change, which does not touch the estimate's
  plans.

  | Plane | `main 00:08` (ns) | `main 19:05` (ns) |
  |---|---|---|
  | 18x32 | 482 - 503 | 318 |
  | 90x10 | 649 - 699 | 539 |
  | 225x32 | 8343 - 8488 | 7710 - 7732 |
  | 588x32 | 21672 - 22560 | 20675 - 20747 |
  | 3969x32 | 190893 - 198022 | 184290 - 184591 |
  | 8750x32 (past the L2: walk on in both) | 596721 - 596847 | 587984 - 590758 |

- **The rows on one thread at 8 threads:** logged races.
  - 15x32: serial columns with the rows on one thread, 491 ns, against serial columns with threaded rows, 1128 ns.
  - 18x32, 32x32 and 64x32 planned the rows kernel on one thread.
  - Before the change, part C timed 7x32 at 918 ns with the rows kernel threaded, against 195 with the per-row
    route serial.

## 9. Not yet measured

Owed on a quiet machine before the changes of `main 19:05` count as measured:

- **The 8-thread timing** of the rows on one thread, and of the turned pass on real Rader columns, with the
  measuring planner on fresh store copies.
- **The 3D estimate at one thread.** The walk rule reaches the 3D plane child, because the 3D tier runs the child
  through its full execute. That covers 3D C2R volumes whose row length is in the kernel's set.
- **The paused runs:**
  - the 2D planes past the L3, with the measuring planner;
  - the Rader and Bluestein primes as N1, with the estimate and the measuring planner;
  - the in-place plane batches, K = 3 and 32;
  - the 6 saved one-thread 2D rows, raced again into the shipped store.
