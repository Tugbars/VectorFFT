# Performance results

The regression test's runs ([`tests/regression/`](../regression/README.md)), one folder per cell file, instruction set
and date. The folders without a machine in their name come from an Intel Core i9-14900KF (L1d 48 KiB and L2 2 MiB per
P-core, L3 36 MiB), which has no AVX-512 and so runs the AVX2 build alone; the `_9800x3d` folders come from an AMD
Ryzen 7 9800X3D running the AVX-512 build (the last section). Every plan is the estimate's (`VFFT_FLAG_ESTIMATE`); the
planner's runs are not in the folder.

Every speedup on this page is VectorFFT's speedup over its section's competitor (MKL on the 14900KF, FFTW on the
9800X3D), the competitor's time divided by VectorFFT's: 2.00x means VectorFFT runs in half of the competitor's time,
and a figure below 1.00x means the competitor is faster. Only the thread columns of Table 9 compare VectorFFT with
itself. A cell takes the worse of its two engine orders. Each folder holds the gauntlet's csv and report of each run in it (`gauntlet_mt4_est.csv` and
`report_mt4_est.md` at 4 threads, `gauntlet_2d_k8_lm_est.csv` for a lane-major batch of 8 planes, and so on).

## Single transforms at 1, 2, 4 and 8 threads

> **Competitor:** Intel oneMKL 2025.3, at the same thread count  
> **Records:** [`regression_1d_avx2_2026-12-24`](regression_1d_avx2_2026-12-24/),
> [`regression_2d_avx2_2026-12-24`](regression_2d_avx2_2026-12-24/),
> [`regression_3d_avx2_2026-12-24`](regression_3d_avx2_2026-12-24/) (2026-12-23 and 24, the library of commit 0d572edd;
> the cells whose plan commit 85eb8e07 changes, timed again with it on 2026-12-25: 8 planes at 2 threads; the 1D
> lengths whose plan commit c40c3216 changes, timed again with it on 2026-12-27: 29 at one thread, 28 at 2, at 4
> and at 8 threads; of these 1,048,576 points at one thread and at 2 with commit 36098682; the planes and volumes
> whose plan uses the power-of-two kernels of commit 5e5661ce, 34 and 36 at each thread count, timed again with
> commit b4462cbd on 2026-12-27)  
> **Contract:** complex-to-complex FP64, interleaved, natural order, out of place, K = 1  
> **Cells:** the test's three files: 180 lengths from 8 to 2^24, 145 planes and 85 volumes  
> **Method:** both engines timed in two arms with the engine order flipped; a control cell (4,096, 64 x 64 and
> 64 x 64 x 64) re-timed through each run, its readings in the folder's `control*.csv`

The two libraries' outputs differ by at most 7.0e-15, relative to the largest value of MKL's output, except the 1D
lengths 8,388,617 and 16,777,213 at 2.0e-14 and 1.9e-14.

**Table 1.** By rank and thread count.

| Rank | Threads | Cells | Geomean speedup | Median speedup | At or above parity |
|---|---|---|---|---|---|
| 1D | 1 | 180 | 1.88x | 1.73x | 96% |
|  | 2 | 180 | 1.86x | 1.84x | 94% |
|  | 4 | 180 | 2.01x | 1.85x | 97% |
|  | 8 | 180 | 2.02x | 1.73x | 93% |
| 2D | 1 | 145 | 1.79x | 1.73x | 94% |
|  | 2 | 145 | 1.59x | 1.60x | 85% |
|  | 4 | 145 | 1.65x | 1.58x | 87% |
|  | 8 | 145 | 1.70x | 1.59x | 92% |
| 3D | 1 | 85 | 2.14x | 2.00x | 98% |
|  | 2 | 85 | 1.83x | 1.65x | 89% |
|  | 4 | 85 | 1.76x | 1.47x | 88% |
|  | 8 | 85 | 1.87x | 1.60x | 93% |

```mermaid
%%{init: {"theme": "base", "xyChart": {"width": 560, "height": 620}, "themeVariables": {"xyChart": {"backgroundColor": "#ffffff", "titleColor": "#101010", "xAxisLabelColor": "#101010", "xAxisTitleColor": "#101010", "xAxisTickColor": "#6a6a6a", "xAxisLineColor": "#6a6a6a", "yAxisLabelColor": "#101010", "yAxisTitleColor": "#101010", "yAxisTickColor": "#6a6a6a", "yAxisLineColor": "#6a6a6a", "plotColorPalette": "#2457c5, #6a6a6a"}}}}%%
xychart-beta horizontal
    title "VectorFFT's speedup over MKL: 1D, one thread"
    x-axis "Octave of the length" ["2^3", "2^4", "2^5", "2^6", "2^7", "2^8", "2^9", "2^10", "2^11", "2^12", "2^13", "2^14", "2^15", "2^16", "2^17", "2^18", "2^19", "2^20", "2^21", "2^22", "2^23", "2^24"]
    y-axis "Speedup (1 = as fast as MKL; longer = VectorFFT faster)" 0 --> 4
    bar [1.38, 1.61, 1.84, 1.65, 1.93, 2.01, 1.44, 2.02, 1.44, 1.62, 1.75, 2.04, 1.91, 1.86, 1.73, 2.05, 1.78, 2.32, 2.51, 2.55, 2.21, 1.89]
    line [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]
```

**Figure 1.** VectorFFT's speedup over MKL in 1D at one thread, by the octave of the length: each bar is the geometric
mean over the lengths from 2^k up to 2^(k+1) (16,777,216 alone at 2^24). The grey line at 1 is the same speed; a bar
that ends right of it means VectorFFT is faster.

```mermaid
%%{init: {"theme": "base", "xyChart": {"width": 560, "height": 620}, "themeVariables": {"xyChart": {"backgroundColor": "#ffffff", "titleColor": "#101010", "xAxisLabelColor": "#101010", "xAxisTitleColor": "#101010", "xAxisTickColor": "#6a6a6a", "xAxisLineColor": "#6a6a6a", "yAxisLabelColor": "#101010", "yAxisTitleColor": "#101010", "yAxisTickColor": "#6a6a6a", "yAxisLineColor": "#6a6a6a", "plotColorPalette": "#2457c5, #6a6a6a"}}}}%%
xychart-beta horizontal
    title "VectorFFT's speedup over MKL: 1D, 8 threads"
    x-axis "Octave of the length" ["2^3", "2^4", "2^5", "2^6", "2^7", "2^8", "2^9", "2^10", "2^11", "2^12", "2^13", "2^14", "2^15", "2^16", "2^17", "2^18", "2^19", "2^20", "2^21", "2^22", "2^23", "2^24"]
    y-axis "Speedup (1 = as fast as MKL; longer = VectorFFT faster)" 0 --> 4
    bar [1.35, 1.59, 1.83, 1.65, 1.93, 1.97, 1.38, 1.80, 1.28, 1.62, 2.08, 2.25, 2.77, 2.82, 3.51, 3.25, 2.95, 2.10, 1.97, 1.76, 1.70, 1.48]
    line [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]
```

**Figure 2.** VectorFFT's speedup over MKL in 1D at 8 threads, read as Figure 1.

<details>
<summary>The values of Figures 1 and 2</summary>

| Octave | Lengths | One thread | 8 threads |
|---|---|---|---|
| 2^3 | 5 | 1.38x | 1.35x |
| 2^4 | 5 | 1.61x | 1.59x |
| 2^5 | 7 | 1.84x | 1.83x |
| 2^6 | 9 | 1.65x | 1.65x |
| 2^7 | 9 | 1.93x | 1.93x |
| 2^8 | 9 | 2.01x | 1.97x |
| 2^9 | 9 | 1.44x | 1.38x |
| 2^10 | 9 | 2.02x | 1.80x |
| 2^11 | 9 | 1.44x | 1.28x |
| 2^12 | 9 | 1.62x | 1.62x |
| 2^13 | 9 | 1.75x | 2.08x |
| 2^14 | 9 | 2.04x | 2.25x |
| 2^15 | 9 | 1.91x | 2.77x |
| 2^16 | 9 | 1.86x | 2.82x |
| 2^17 | 9 | 1.73x | 3.51x |
| 2^18 | 9 | 2.05x | 3.25x |
| 2^19 | 9 | 1.78x | 2.95x |
| 2^20 | 9 | 2.32x | 2.10x |
| 2^21 | 9 | 2.51x | 1.97x |
| 2^22 | 9 | 2.55x | 1.76x |
| 2^23 | 9 | 2.21x | 1.70x |
| 2^24 | 1 | 1.89x | 1.48x |

</details>

**Table 2.** By class, geomean speedup (cells). The classes are the test's: a power of two; 2^a × odd and odd, every prime
factor at most 47; a prime above 47; a composite with a prime factor above 47. 1D takes the length's class, 2D and 3D
the class of N1.

| Rank | Class | One thread | 2 threads | 4 threads | 8 threads |
|---|---|---|---|---|---|
| 1D | Power of two | 1.49x (22) | 1.79x (22) | 1.75x (22) | 1.68x (22) |
|  | 2^a × odd | 1.72x (42) | 1.62x (42) | 1.58x (42) | 1.44x (42) |
|  | Odd | 1.81x (42) | 1.57x (42) | 1.66x (42) | 1.52x (42) |
|  | Prime above 47 | 1.75x (38) | 2.40x (38) | 3.23x (38) | 3.92x (38) |
|  | Prime factor above 47 | 2.70x (36) | 2.07x (36) | 2.22x (36) | 2.31x (36) |
| 2D | Power of two | 1.59x (33) | 1.52x (33) | 1.48x (33) | 1.51x (33) |
|  | 2^a × odd | 1.52x (32) | 1.27x (32) | 1.35x (32) | 1.38x (32) |
|  | Odd | 1.66x (33) | 1.42x (33) | 1.51x (33) | 1.57x (33) |
|  | Prime above 47 | 2.17x (26) | 1.92x (26) | 1.99x (26) | 2.15x (26) |
|  | Prime factor above 47 | 2.43x (21) | 2.27x (21) | 2.39x (21) | 2.39x (21) |
| 3D | Power of two | 1.83x (18) | 1.61x (18) | 1.50x (18) | 1.60x (18) |
|  | 2^a × odd | 1.79x (23) | 1.53x (23) | 1.45x (23) | 1.71x (23) |
|  | Odd | 2.21x (24) | 1.71x (24) | 1.65x (24) | 1.78x (24) |
|  | Prime above 47 | 2.78x (12) | 2.60x (12) | 2.60x (12) | 2.50x (12) |
|  | Prime factor above 47 | 3.12x (8) | 2.94x (8) | 2.94x (8) | 2.53x (8) |

**Table 3.** By one transform's bytes (16 times its points) against the caches (L1d 48 KiB, L2 2 MiB, L3 36 MiB),
geomean speedup (cells).

| Rank | One transform | One thread | 2 threads | 4 threads | 8 threads |
|---|---|---|---|---|---|
| 1D | up to 48 KiB | 1.71x (67) | 1.65x (67) | 1.68x (67) | 1.65x (67) |
|  | 48 KiB to 2 MiB | 1.79x (50) | 1.91x (50) | 2.17x (50) | 2.19x (50) |
|  | 2 to 36 MiB | 2.04x (40) | 2.10x (40) | 2.50x (40) | 2.78x (40) |
|  | past 36 MiB | 2.38x (23) | 2.01x (23) | 1.97x (23) | 1.75x (23) |
| 2D | up to 48 KiB | 1.81x (14) | 1.78x (14) | 1.83x (14) | 1.95x (14) |
|  | 48 KiB to 2 MiB | 1.76x (61) | 1.39x (61) | 1.49x (61) | 1.59x (61) |
|  | 2 to 36 MiB | 1.98x (35) | 1.93x (35) | 2.01x (35) | 2.13x (35) |
|  | past 36 MiB | 1.65x (35) | 1.58x (35) | 1.54x (35) | 1.44x (35) |
| 3D | up to 48 KiB | 4.33x (10) | 4.28x (10) | 3.94x (10) | 5.54x (10) |
|  | 48 KiB to 2 MiB | 1.99x (23) | 1.40x (23) | 1.27x (23) | 1.58x (23) |
|  | 2 to 36 MiB | 1.79x (28) | 1.64x (28) | 1.66x (28) | 1.62x (28) |
|  | past 36 MiB | 2.09x (24) | 1.88x (24) | 1.82x (24) | 1.65x (24) |

## Batches of 4 and 8 transforms at one thread

> **Competitor:** Intel oneMKL 2025.3, one thread, on the same layout  
> **Records:** the `_k4` and `_k8` files of the three folders above (`gauntlet_2d_k8_lm_est.csv` for a lane-major batch
> of 8 planes); the 1D lane-major batches whose plan commit 85eb8e07 changes, 8 lengths at K = 4 and 10 at K = 8,
> timed again with it on 2026-12-25; the 1D batches whose plan commit c40c3216 changes, 25 contiguous and 22
> lane-major at K = 4, 24 and 21 at K = 8, timed again with it on 2026-12-27 (contiguous 1,048,576 points with
> commit ad1ce08b, 524,288 points and at K = 8 also 262,144 points with commit 36098682); the planes and volumes
> whose plan uses the power-of-two kernels of commit 5e5661ce, 27 and 29 contiguous and 25 and 29 lane-major at
> K = 4, 27 and 25 contiguous and 25 and 25 lane-major at K = 8, timed again with commit b4462cbd on 2026-12-27  
> **Contract:** complex-to-complex FP64, interleaved, natural order, out of place, a batch of K = 4 or 8 transforms,
> one thread; contiguous (one transform after the other) or lane-major (element i of transform t at position i K + t)  
> **Cells:** the test's three files, every cell whose K transforms fit in 2^24 points  
> **Method:** as above; the lane-major batches against MKL on the same lane-major layout (`ratio_mirror`)

Against MKL's batch on the contiguous layout instead (`ratio_home`), the lane-major batches read 1.82x to 2.16x at the
geometric mean. The two libraries' outputs differ by at most 2.6e-14 in the contiguous batches and 2.8e-14 in the
lane-major ones.

**Table 4.** By layout, rank and K.

| Layout | Rank | K | Batches | Geomean speedup | Median speedup | At or above parity |
|---|---|---|---|---|---|---|
| Contiguous | 1D | 4 | 162 | 1.81x | 1.70x | 94% |
|  |  | 8 | 153 | 1.78x | 1.66x | 93% |
|  | 2D | 4 | 110 | 1.85x | 1.77x | 93% |
|  |  | 8 | 110 | 1.85x | 1.76x | 94% |
|  | 3D | 4 | 66 | 2.05x | 1.78x | 98% |
|  |  | 8 | 51 | 2.09x | 1.79x | 100% |
| Lane-major | 1D | 4 | 162 | 2.03x | 2.04x | 86% |
|  |  | 8 | 153 | 2.16x | 2.10x | 92% |
|  | 2D | 4 | 110 | 2.52x | 2.34x | 97% |
|  |  | 8 | 110 | 2.31x | 2.18x | 100% |
|  | 3D | 4 | 66 | 4.44x | 4.04x | 100% |
|  |  | 8 | 51 | 6.10x | 6.22x | 100% |

**Table 5.** By class (as in Table 2), geomean speedup (batches).

| Rank | Class | Contiguous, K = 4 | Contiguous, K = 8 | Lane-major, K = 4 | Lane-major, K = 8 |
|---|---|---|---|---|---|
| 1D | Power of two | 1.49x (20) | 1.52x (19) | 2.16x (20) | 2.24x (19) |
|  | 2^a × odd | 1.62x (38) | 1.58x (36) | 1.57x (38) | 1.67x (36) |
|  | Odd | 1.67x (38) | 1.65x (36) | 1.81x (38) | 1.91x (36) |
|  | Prime above 47 | 1.77x (34) | 1.76x (32) | 1.90x (34) | 2.04x (32) |
|  | Prime factor above 47 | 2.64x (32) | 2.56x (30) | 3.21x (32) | 3.52x (30) |
| 2D | Power of two | 1.68x (26) | 1.69x (26) | 2.55x (26) | 2.12x (26) |
|  | 2^a × odd | 1.55x (25) | 1.57x (25) | 2.43x (25) | 2.20x (25) |
|  | Odd | 1.69x (26) | 1.70x (26) | 2.44x (26) | 2.22x (26) |
|  | Prime above 47 | 2.18x (19) | 2.14x (19) | 2.33x (19) | 2.35x (19) |
|  | Prime factor above 47 | 2.85x (14) | 2.84x (14) | 3.13x (14) | 3.15x (14) |
| 3D | Power of two | 1.80x (15) | 1.79x (15) | 5.30x (15) | 6.88x (15) |
|  | 2^a × odd | 1.81x (19) | 1.98x (15) | 4.07x (19) | 5.69x (15) |
|  | Odd | 2.14x (20) | 2.33x (16) | 4.59x (20) | 6.32x (16) |
|  | Prime above 47 | 2.83x (8) | 3.07x (4) | 3.57x (8) | 4.53x (4) |
|  | Prime factor above 47 | 2.58x (4) | 1.91x (1) | 4.51x (4) | 5.08x (1) |

## Real transforms at 1, 2, 4 and 8 threads

> **Competitor:** Intel oneMKL 2025.3, at the same thread count  
> **Records:** the `_r2c` and `_c2r` files of the three folders above (`gauntlet_2d_r2c_mt8_est.csv` for the planes'
> R2C at 8 threads); the planes whose plan commit 8209c3a3 changes, 12 at 2 threads and 2 at 4 and at 8 threads in
> each direction, timed again with it on 2026-12-25; the 1D lengths whose plan commit c40c3216 changes, 23 at each
> thread count in each direction, timed again with it on 2026-12-27  
> **Contract:** real-to-complex (R2C) and complex-to-real (C2R) FP64, the spectrum interleaved, natural order, out of
> place, K = 1  
> **Cells:** the test's three files, each cell the shape of the real array  
> **Method:** as above

The two libraries' outputs differ by at most 3.6e-15 in R2C and 6.3e-15 in C2R.

**Table 6.** By transform, rank and thread count.

| Transform | Rank | Threads | Cells | Geomean speedup | Median speedup | At or above parity |
|---|---|---|---|---|---|---|
| R2C | 1D | 1 | 180 | 2.03x | 1.82x | 97% |
|  |  | 2 | 180 | 2.39x | 2.26x | 97% |
|  |  | 4 | 180 | 2.76x | 2.33x | 98% |
|  |  | 8 | 180 | 2.94x | 2.30x | 95% |
|  | 2D | 1 | 145 | 2.11x | 1.94x | 98% |
|  |  | 2 | 145 | 1.89x | 1.80x | 94% |
|  |  | 4 | 145 | 1.85x | 1.80x | 92% |
|  |  | 8 | 145 | 1.79x | 1.62x | 91% |
|  | 3D | 1 | 85 | 2.13x | 1.86x | 91% |
|  |  | 2 | 85 | 2.00x | 1.72x | 92% |
|  |  | 4 | 85 | 1.83x | 1.64x | 85% |
|  |  | 8 | 85 | 1.90x | 1.52x | 94% |
| C2R | 1D | 1 | 180 | 1.94x | 1.83x | 94% |
|  |  | 2 | 180 | 2.34x | 2.24x | 97% |
|  |  | 4 | 180 | 2.71x | 2.30x | 97% |
|  |  | 8 | 180 | 2.91x | 2.27x | 94% |
|  | 2D | 1 | 145 | 2.16x | 1.91x | 99% |
|  |  | 2 | 145 | 2.01x | 1.93x | 99% |
|  |  | 4 | 145 | 1.90x | 1.83x | 96% |
|  |  | 8 | 145 | 1.83x | 1.73x | 95% |
|  | 3D | 1 | 85 | 2.51x | 2.35x | 100% |
|  |  | 2 | 85 | 2.16x | 2.08x | 99% |
|  |  | 4 | 85 | 1.99x | 1.79x | 98% |
|  |  | 8 | 85 | 2.03x | 1.67x | 96% |

## Single transforms on an AMD Ryzen 7 9800X3D (AVX-512)

> **Competitor:** FFTW 3.3.10 (`FFTW_MEASURE`) at one thread; at 4 and 8 threads VectorFFT ran alone  
> **Records:** [`regression_1d_avx512_9800x3d_2026-11-21`](regression_1d_avx512_9800x3d_2026-11-21/),
> [`regression_2d_avx512_9800x3d_2026-11-21`](regression_2d_avx512_9800x3d_2026-11-21/),
> [`regression_3d_avx512_9800x3d_2026-11-21`](regression_3d_avx512_9800x3d_2026-11-21/) (2026-11-21, the library of
> commit 7229967d built for any AVX-512 CPU, `-mavx512f -mavx512dq -mfma`); each folder also holds the machine's
> `machine.txt` and the run's `parts.log`. A fourth folder,
> [`prime_sides_1d_avx512_9800x3d_2026-11-21`](prime_sides_1d_avx512_9800x3d_2026-11-21/), holds the same run's 83
> 1D lengths with a prime factor above 47, read in
> [`docs/performance/regression_FP64_9800X3D.md`](../../docs/performance/regression_FP64_9800X3D.md)  
> **Machine:** AMD Ryzen 7 9800X3D, 8 cores, L1d 48 KiB and L2 1 MiB per core, L3 96 MiB  
> **Contract:** complex-to-complex FP64, interleaved, natural order, out of place, K = 1  
> **Cells:** the test's three files: 179 of the 180 lengths, 145 planes and 85 volumes  
> **Method:** as above, with FFTW in MKL's place; at 4 and 8 threads a cell's two readings are VectorFFT's alone

At one thread VectorFFT's output and FFTW's differ by at most 6.1e-15, relative to the largest value of FFTW's output,
except the 1D lengths 8,388,617 and 16,777,213 at 2.0e-14 and 1.9e-14. At 4 and 8 threads, with no competitor, the
column is VectorFFT's round trip, at most 2.9e-14. The length 8,388,609 was not created in this build. FFTW is faster
at the 1D lengths up to 16 (0.65x to 0.91x), at 8,190 (0.38x) and at a few small volumes (32 x 4 x 4 at 0.77x). The
1D control cell read 1.33x to 1.71x through its run, so a single 1D cell is less certain than one of 2D (2.05x to
2.22x) or 3D (2.22x to 2.29x).

**Table 7.** By rank, one thread, against FFTW.

| Rank | Cells | Geomean speedup | Median speedup | At or above parity |
|---|---|---|---|---|
| 1D | 179 | 1.89x | 1.89x | 93% |
| 2D | 145 | 2.29x | 2.28x | 98% |
| 3D | 85 | 2.15x | 2.25x | 94% |

**Table 8.** By class (as in Table 2), one thread, geomean speedup over FFTW (cells).

| Rank | Power of two | 2^a × odd | Odd | Prime above 47 | Prime factor above 47 |
|---|---|---|---|---|---|
| 1D | 1.44x (22) | 1.67x (42) | 1.95x (42) | 2.09x (38) | 2.26x (35) |
| 2D | 1.74x (33) | 2.29x (32) | 2.42x (33) | 2.72x (26) | 2.60x (21) |
| 3D | 1.51x (18) | 1.99x (23) | 2.42x (24) | 2.81x (12) | 2.87x (8) |

**Table 9.** By one transform's bytes (16 times its points) against the caches (L1d 48 KiB, L2 1 MiB, L3 96 MiB):
the geomean speedup over FFTW at one thread (cells), then VectorFFT's own speedup at 4 and 8 threads over its
one-thread time, each run taking the faster of its two readings.

| Rank | One transform | Over FFTW, one thread | VectorFFT, 4 threads over 1 | VectorFFT, 8 threads over 1 |
|---|---|---|---|---|
| 1D | up to 48 KiB | 1.54x (67) | 1.13x | 1.11x |
|  | 48 KiB to 1 MiB | 1.91x (41) | 1.86x | 2.20x |
|  | 1 to 96 MiB | 2.32x (58) | 2.80x | 3.91x |
|  | past 96 MiB | 2.12x (13) | 2.16x | 2.35x |
| 2D | up to 48 KiB | 1.86x (14) | 1.10x | 1.11x |
|  | 48 KiB to 1 MiB | 2.36x (36) | 2.70x | 3.72x |
|  | 1 to 96 MiB | 2.61x (60) | 4.10x | 7.28x |
|  | past 96 MiB | 1.93x (35) | 3.02x | 4.13x |
| 3D | up to 48 KiB | 1.15x (10) | 1.16x | 1.16x |
|  | 48 KiB to 1 MiB | 2.11x (23) | 2.70x | 3.44x |
|  | 1 to 96 MiB | 2.61x (33) | 3.78x | 6.79x |
|  | past 96 MiB | 2.20x (19) | 2.89x | 3.72x |

## Every cell at one thread on the 9800X3D

Each figure is the 9800X3D against FFTW at one thread. In 1D a row per octave of the length and a column per class
of the test's cell file, each square the geometric mean of the class's speedups in that octave. In 2D and 3D a row
per class (N1's) and a column per octave of the plane or volume, each square one band per cell, coloured by that
cell's own speedup and printed with it. A grey band is a cell the build did not create. The figures
are drawn by [`src/tools/plots/gen_regression_grid.py`](../../src/tools/plots/gen_regression_grid.py) from the
one-thread csv files of the `_9800x3d` folders.

![VectorFFT's speedup over FFTW at one thread on the 9800X3D, 1D, the geometric mean of each class and octave](../../src/tools/plots/vectorfft-avx512-9800x3d-1d.svg)

**Figure 3.** 1D: the test's 180 lengths.

![VectorFFT's speedup over FFTW at one thread on the 9800X3D, every 2D plane of the test](../../src/tools/plots/vectorfft-avx512-9800x3d-2d.svg)

**Figure 4.** 2D: the test's 145 planes.

![VectorFFT's speedup over FFTW at one thread on the 9800X3D, every 3D volume of the test](../../src/tools/plots/vectorfft-avx512-9800x3d-3d.svg)

**Figure 5.** 3D: the test's 85 volumes.

## Rank 4 to 7 on the 14900KF

> **Records:** [`rank4_avx2_2026-11-22`](rank4_avx2_2026-11-22/), [`rank5_avx2_2026-11-22`](rank5_avx2_2026-11-22/),
> [`rank6_avx2_2026-11-22`](rank6_avx2_2026-11-22/), [`rank7_avx2_2026-11-22`](rank7_avx2_2026-11-22/),
> [`rank3_cubes_fftw_avx2_2026-11-22`](rank3_cubes_fftw_avx2_2026-11-22/)  
> **Cells:** the timing cells of [`tests/rank_n/`](../rank_n/README.md), 88 shapes of rank 4 to 7; seven 3D cubes
> against FFTW in the last folder  
> **Files:** `_r2c` and `_c2r` the real transforms, `_k4` and `_k8` batches of 4 and 8, `_lm` lane-major (else
> contiguous), `_mt4` and `_mt8` the threads, `_fftw` against FFTW  
> **Page:** [`docs/performance/rank4_7_FP64_14900KF.md`](../../docs/performance/rank4_7_FP64_14900KF.md)

Complex and real transforms of rank 4 to 7 with estimate plans: one transform against MKL at 1, 4 and 8 threads,
batches of 4 and 8 transforms (contiguous and lane-major) against MKL at 1 and 8 threads, and one transform against
FFTW at one thread. These runs are not part of the regression test; their tables are on the page above.
