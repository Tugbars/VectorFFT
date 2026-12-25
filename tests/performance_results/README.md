# Performance results

The regression test's runs ([`tests/regression/`](../regression/README.md)), one folder per cell file, instruction set
and date. The folders without a machine in their name come from an Intel Core i9-14900KF (L1d 48 KiB and L2 2 MiB per
P-core, L3 36 MiB), which has no AVX-512 and so runs the AVX2 build alone; the `_9800x3d` folders come from an AMD
Ryzen 7 9800X3D running the AVX-512 build (the last section). Every plan is the estimate's (`VFFT_FLAG_ESTIMATE`); the
planner's runs are not in the folder.

Every speedup on this page is VectorFFT's speedup over its section's competitor (MKL on the 14900KF, FFTW on the
9800X3D), the competitor's time divided by VectorFFT's: 2.00x means VectorFFT runs in half of the competitor's time,
and a figure below 1.00x means the competitor is faster. Only the thread columns of Table 9 and the last section compare VectorFFT with
itself. A cell takes the worse of its two engine orders. Each folder holds the gauntlet's csv and report of each run in it (`gauntlet_mt4_est.csv` and
`report_mt4_est.md` at 4 threads, `gauntlet_2d_k8_lm_est.csv` for a lane-major batch of 8 planes, and so on).

## Single transforms at 1, 2, 4 and 8 threads

> **Competitor:** Intel oneMKL 2025.3, at the same thread count  
> **Records:** [`regression_1d_avx2_2026-12-24`](regression_1d_avx2_2026-12-24/),
> [`regression_2d_avx2_2026-12-24`](regression_2d_avx2_2026-12-24/),
> [`regression_3d_avx2_2026-12-24`](regression_3d_avx2_2026-12-24/) (2026-12-23 and 24, the library of commit 0d572edd)  
> **Contract:** complex-to-complex FP64, interleaved, natural order, out of place, K = 1  
> **Cells:** the test's three files: 180 lengths from 8 to 2^24, 145 planes and 85 volumes  
> **Method:** both engines timed in two arms with the engine order flipped; a control cell (4,096, 64 x 64 and
> 64 x 64 x 64) re-timed through each run, its readings in the folder's `control*.csv`

The two libraries' outputs differ by at most 7.0e-15, relative to the largest value of MKL's output, except the 1D
lengths 8,388,617 and 16,777,213 at 2.0e-14 and 1.9e-14.

**Table 1.** By rank and thread count.

| Rank | Threads | Cells | Geomean speedup | Median speedup | At or above parity |
|---|---|---|---|---|---|
| 1D | 1 | 180 | 1.82x | 1.64x | 94% |
|  | 2 | 180 | 1.79x | 1.71x | 93% |
|  | 4 | 180 | 1.94x | 1.73x | 96% |
|  | 8 | 180 | 1.94x | 1.65x | 92% |
| 2D | 1 | 145 | 1.77x | 1.71x | 94% |
|  | 2 | 145 | 1.52x | 1.52x | 83% |
|  | 4 | 145 | 1.64x | 1.57x | 87% |
|  | 8 | 145 | 1.67x | 1.59x | 91% |
| 3D | 1 | 85 | 2.12x | 2.00x | 99% |
|  | 2 | 85 | 1.80x | 1.65x | 91% |
|  | 4 | 85 | 1.72x | 1.43x | 87% |
|  | 8 | 85 | 1.88x | 1.60x | 89% |

```mermaid
%%{init: {"theme": "base", "xyChart": {"width": 560, "height": 620}, "themeVariables": {"xyChart": {"backgroundColor": "#ffffff", "titleColor": "#101010", "xAxisLabelColor": "#101010", "xAxisTitleColor": "#101010", "xAxisTickColor": "#6a6a6a", "xAxisLineColor": "#6a6a6a", "yAxisLabelColor": "#101010", "yAxisTitleColor": "#101010", "yAxisTickColor": "#6a6a6a", "yAxisLineColor": "#6a6a6a", "plotColorPalette": "#2457c5, #6a6a6a"}}}}%%
xychart-beta horizontal
    title "VectorFFT's speedup over MKL: 1D, one thread"
    x-axis "Octave of the length" ["2^3", "2^4", "2^5", "2^6", "2^7", "2^8", "2^9", "2^10", "2^11", "2^12", "2^13", "2^14", "2^15", "2^16", "2^17", "2^18", "2^19", "2^20", "2^21", "2^22", "2^23", "2^24"]
    y-axis "Speedup (1 = as fast as MKL; longer = VectorFFT faster)" 0 --> 3.5
    bar [1.36, 1.42, 1.74, 1.58, 1.85, 1.98, 1.42, 1.95, 1.40, 1.59, 1.71, 1.99, 1.87, 1.81, 1.71, 2.01, 1.69, 2.27, 2.44, 2.46, 2.14, 1.37]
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
    y-axis "Speedup (1 = as fast as MKL; longer = VectorFFT faster)" 0 --> 3.5
    bar [1.27, 1.40, 1.71, 1.58, 1.85, 1.93, 1.35, 1.73, 1.24, 1.50, 2.09, 2.21, 2.69, 2.73, 3.40, 3.16, 2.78, 2.06, 1.91, 1.67, 1.65, 1.02]
    line [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]
```

**Figure 2.** VectorFFT's speedup over MKL in 1D at 8 threads, read as Figure 1.

<details>
<summary>The values of Figures 1 and 2</summary>

| Octave | Lengths | One thread | 8 threads |
|---|---|---|---|
| 2^3 | 5 | 1.36x | 1.27x |
| 2^4 | 5 | 1.42x | 1.40x |
| 2^5 | 7 | 1.74x | 1.71x |
| 2^6 | 9 | 1.58x | 1.58x |
| 2^7 | 9 | 1.85x | 1.85x |
| 2^8 | 9 | 1.98x | 1.93x |
| 2^9 | 9 | 1.42x | 1.35x |
| 2^10 | 9 | 1.95x | 1.73x |
| 2^11 | 9 | 1.40x | 1.24x |
| 2^12 | 9 | 1.59x | 1.50x |
| 2^13 | 9 | 1.71x | 2.09x |
| 2^14 | 9 | 1.99x | 2.21x |
| 2^15 | 9 | 1.87x | 2.69x |
| 2^16 | 9 | 1.81x | 2.73x |
| 2^17 | 9 | 1.71x | 3.40x |
| 2^18 | 9 | 2.01x | 3.16x |
| 2^19 | 9 | 1.69x | 2.78x |
| 2^20 | 9 | 2.27x | 2.06x |
| 2^21 | 9 | 2.44x | 1.91x |
| 2^22 | 9 | 2.46x | 1.67x |
| 2^23 | 9 | 2.14x | 1.65x |
| 2^24 | 1 | 1.37x | 1.02x |

</details>

**Table 2.** By class, geomean speedup (cells). The classes are the test's: a power of two; 2^a × odd and odd, every prime
factor at most 47; a prime above 47; a composite with a prime factor above 47. 1D takes the length's class, 2D and 3D
the class of N1.

| Rank | Class | One thread | 2 threads | 4 threads | 8 threads |
|---|---|---|---|---|---|
| 1D | Power of two | 1.16x (22) | 1.31x (22) | 1.31x (22) | 1.23x (22) |
|  | 2^a × odd | 1.72x (42) | 1.62x (42) | 1.58x (42) | 1.44x (42) |
|  | Odd | 1.81x (42) | 1.57x (42) | 1.66x (42) | 1.52x (42) |
|  | Prime above 47 | 1.75x (38) | 2.39x (38) | 3.22x (38) | 3.89x (38) |
|  | Prime factor above 47 | 2.70x (36) | 2.06x (36) | 2.22x (36) | 2.30x (36) |
| 2D | Power of two | 1.55x (33) | 1.39x (33) | 1.46x (33) | 1.46x (33) |
|  | 2^a × odd | 1.52x (32) | 1.23x (32) | 1.34x (32) | 1.37x (32) |
|  | Odd | 1.65x (33) | 1.36x (33) | 1.51x (33) | 1.56x (33) |
|  | Prime above 47 | 2.16x (26) | 1.90x (26) | 1.98x (26) | 2.11x (26) |
|  | Prime factor above 47 | 2.42x (21) | 2.20x (21) | 2.39x (21) | 2.31x (21) |
| 3D | Power of two | 1.78x (18) | 1.54x (18) | 1.47x (18) | 1.62x (18) |
|  | 2^a × odd | 1.78x (23) | 1.50x (23) | 1.42x (23) | 1.70x (23) |
|  | Odd | 2.19x (24) | 1.70x (24) | 1.62x (24) | 1.82x (24) |
|  | Prime above 47 | 2.81x (12) | 2.57x (12) | 2.56x (12) | 2.55x (12) |
|  | Prime factor above 47 | 3.09x (8) | 2.93x (8) | 2.89x (8) | 2.41x (8) |

**Table 3.** By one transform's bytes (16 times its points) against the caches (L1d 48 KiB, L2 2 MiB, L3 36 MiB),
geomean speedup (cells).

| Rank | One transform | One thread | 2 threads | 4 threads | 8 threads |
|---|---|---|---|---|---|
| 1D | up to 48 KiB | 1.65x (67) | 1.57x (67) | 1.61x (67) | 1.57x (67) |
|  | 48 KiB to 2 MiB | 1.75x (50) | 1.84x (50) | 2.09x (50) | 2.12x (50) |
|  | 2 to 36 MiB | 1.98x (40) | 2.06x (40) | 2.46x (40) | 2.69x (40) |
|  | past 36 MiB | 2.28x (23) | 1.89x (23) | 1.89x (23) | 1.67x (23) |
| 2D | up to 48 KiB | 1.78x (14) | 1.74x (14) | 1.82x (14) | 1.93x (14) |
|  | 48 KiB to 2 MiB | 1.74x (61) | 1.28x (61) | 1.48x (61) | 1.54x (61) |
|  | 2 to 36 MiB | 1.94x (35) | 1.90x (35) | 1.97x (35) | 2.10x (35) |
|  | past 36 MiB | 1.66x (35) | 1.57x (35) | 1.56x (35) | 1.45x (35) |
| 3D | up to 48 KiB | 4.38x (10) | 4.26x (10) | 3.93x (10) | 5.66x (10) |
|  | 48 KiB to 2 MiB | 1.98x (23) | 1.38x (23) | 1.25x (23) | 1.53x (23) |
|  | 2 to 36 MiB | 1.77x (28) | 1.60x (28) | 1.60x (28) | 1.69x (28) |
|  | past 36 MiB | 2.07x (24) | 1.86x (24) | 1.82x (24) | 1.63x (24) |

## Batches of 4 and 8 transforms at one thread

> **Competitor:** Intel oneMKL 2025.3, one thread, on the same layout  
> **Records:** the `_k4` and `_k8` files of the three folders above (`gauntlet_2d_k8_lm_est.csv` for a lane-major batch
> of 8 planes)  
> **Contract:** complex-to-complex FP64, interleaved, natural order, out of place, a batch of K = 4 or 8 transforms,
> one thread; contiguous (one transform after the other) or lane-major (element i of transform t at position i K + t)  
> **Cells:** the test's three files, every cell whose K transforms fit in 2^24 points  
> **Method:** as above; the lane-major batches against MKL on the same lane-major layout (`ratio_mirror`)

Against MKL's batch on the contiguous layout instead (`ratio_home`), the lane-major batches read 1.71x to 2.12x at the
geometric mean. The two libraries' outputs differ by at most 2.6e-14 in the contiguous batches and 2.8e-14 in the
lane-major ones.

**Table 4.** By layout, rank and K.

| Layout | Rank | K | Batches | Geomean speedup | Median speedup | At or above parity |
|---|---|---|---|---|---|---|
| Contiguous | 1D | 4 | 162 | 1.74x | 1.55x | 90% |
|  |  | 8 | 153 | 1.70x | 1.54x | 89% |
|  | 2D | 4 | 110 | 1.84x | 1.74x | 93% |
|  |  | 8 | 110 | 1.83x | 1.73x | 94% |
|  | 3D | 4 | 66 | 2.03x | 1.83x | 98% |
|  |  | 8 | 51 | 2.07x | 1.78x | 100% |
| Lane-major | 1D | 4 | 162 | 1.87x | 1.81x | 82% |
|  |  | 8 | 153 | 2.01x | 1.96x | 88% |
|  | 2D | 4 | 110 | 2.46x | 2.29x | 97% |
|  |  | 8 | 110 | 2.28x | 2.18x | 100% |
|  | 3D | 4 | 66 | 4.30x | 3.92x | 100% |
|  |  | 8 | 51 | 5.95x | 5.84x | 100% |

**Table 5.** By class (as in Table 2), geomean speedup (batches).

| Rank | Class | Contiguous, K = 4 | Contiguous, K = 8 | Lane-major, K = 4 | Lane-major, K = 8 |
|---|---|---|---|---|---|
| 1D | Power of two | 1.07x (20) | 1.05x (19) | 1.14x (20) | 1.26x (19) |
|  | 2^a × odd | 1.62x (38) | 1.58x (36) | 1.57x (38) | 1.66x (36) |
|  | Odd | 1.67x (38) | 1.65x (36) | 1.81x (38) | 1.91x (36) |
|  | Prime above 47 | 1.77x (34) | 1.75x (32) | 1.90x (34) | 2.04x (32) |
|  | Prime factor above 47 | 2.63x (32) | 2.55x (30) | 3.21x (32) | 3.52x (30) |
| 2D | Power of two | 1.66x (26) | 1.65x (26) | 2.40x (26) | 2.05x (26) |
|  | 2^a × odd | 1.54x (25) | 1.55x (25) | 2.38x (25) | 2.18x (25) |
|  | Odd | 1.68x (26) | 1.69x (26) | 2.41x (26) | 2.19x (26) |
|  | Prime above 47 | 2.18x (19) | 2.13x (19) | 2.32x (19) | 2.34x (19) |
|  | Prime factor above 47 | 2.87x (14) | 2.85x (14) | 3.08x (14) | 3.13x (14) |
| 3D | Power of two | 1.75x (15) | 1.75x (15) | 4.86x (15) | 6.49x (15) |
|  | 2^a × odd | 1.80x (19) | 1.98x (15) | 4.02x (19) | 5.59x (15) |
|  | Odd | 2.14x (20) | 2.30x (16) | 4.52x (20) | 6.22x (16) |
|  | Prime above 47 | 2.83x (8) | 3.05x (4) | 3.52x (8) | 4.60x (4) |
|  | Prime factor above 47 | 2.60x (4) | 1.87x (1) | 4.38x (4) | 5.69x (1) |

## Real transforms at 1, 2, 4 and 8 threads

> **Competitor:** Intel oneMKL 2025.3, at the same thread count  
> **Records:** the `_r2c` and `_c2r` files of the three folders above (`gauntlet_2d_r2c_mt8_est.csv` for the planes'
> R2C at 8 threads)  
> **Contract:** real-to-complex (R2C) and complex-to-real (C2R) FP64, the spectrum interleaved, natural order, out of
> place, K = 1  
> **Cells:** the test's three files, each cell the shape of the real array  
> **Method:** as above

The two libraries' outputs differ by at most 3.6e-15 in R2C and 6.3e-15 in C2R.

**Table 6.** By transform, rank and thread count.

| Transform | Rank | Threads | Cells | Geomean speedup | Median speedup | At or above parity |
|---|---|---|---|---|---|---|
| R2C | 1D | 1 | 180 | 2.02x | 1.82x | 97% |
|  |  | 2 | 180 | 2.38x | 2.25x | 97% |
|  |  | 4 | 180 | 2.75x | 2.33x | 98% |
|  |  | 8 | 180 | 2.95x | 2.34x | 95% |
|  | 2D | 1 | 145 | 2.11x | 1.94x | 98% |
|  |  | 2 | 145 | 1.80x | 1.74x | 90% |
|  |  | 4 | 145 | 1.84x | 1.75x | 92% |
|  |  | 8 | 145 | 1.77x | 1.61x | 91% |
|  | 3D | 1 | 85 | 2.13x | 1.86x | 91% |
|  |  | 2 | 85 | 2.00x | 1.72x | 92% |
|  |  | 4 | 85 | 1.83x | 1.64x | 85% |
|  |  | 8 | 85 | 1.90x | 1.52x | 94% |
| C2R | 1D | 1 | 180 | 1.94x | 1.83x | 94% |
|  |  | 2 | 180 | 2.34x | 2.24x | 97% |
|  |  | 4 | 180 | 2.71x | 2.30x | 97% |
|  |  | 8 | 180 | 2.91x | 2.27x | 94% |
|  | 2D | 1 | 145 | 2.16x | 1.91x | 99% |
|  |  | 2 | 145 | 1.93x | 1.90x | 97% |
|  |  | 4 | 145 | 1.87x | 1.82x | 95% |
|  |  | 8 | 145 | 1.81x | 1.73x | 95% |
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

## Lane-major batches before and after commit 85eb8e07

> **Compared:** VectorFFT with itself on the 14900KF: the estimate's plan before the commit against its plan after it  
> **Records:** [`lane_major_chains_avx2_2026-12-25`](lane_major_chains_avx2_2026-12-25/) (2026-12-25)  
> **Contract:** complex-to-complex FP64, interleaved, natural order, out of place, a lane-major batch of K 1D
> transforms  
> **Cells:** 266 lengths from 8 to 8,680,203 (the test's lengths, every power of two, and lengths with a large power
> of two in them, such as 13 x 2^8 and 3 x 2^17) at K = 2, 3, 4, 5, 6, 8, 12, 16, 24, 32, 64, 128 and 256, up to
> 300 MiB of data: 2,903 cells, listed with both chains in `chains_of_every_cell.csv`  
> **Method:** the two plans in one program, timed in turns on the same buffers, nine rounds or more, the median; the
> plan before is the same recipe with the chain that the estimate chose before

The commit changes how the estimate divides the column pass of a lane-major batch into stages (its chain). It counts
the rows that a stage reads a power of two apart against the ways of the L1 and L2 caches, and takes the chains that
keep them within the ways. 652 of the 2,903 cells get another chain: the powers of two from 32,768 points up, and the
lengths with a large power of two in them. The other 2,251 plans are the same as before. A speedup in this section is
the time before divided by the time after: above 1.00x the plan after is the faster one.

**Table 10.** One thread: the 652 cells whose chain changed (`chains_1_thread.csv`), by the class of the length and by
the batch's bytes against the caches.

| Length | Data | Cells | Geomean speedup | Faster by 3% or more | Slower by 3% or more |
| --- | --- | ---: | ---: | ---: | ---: |
| Power of two | up to 2 MiB | 1 | 1.39x | 1 | 0 |
|  | 2 to 36 MiB | 36 | 1.27x | 33 | 0 |
|  | past 36 MiB | 36 | 1.23x | 32 | 1 |
| 2^a × odd, a at least 8 | up to 2 MiB | 83 | 1.41x | 83 | 0 |
|  | 2 to 36 MiB | 272 | 1.26x | 258 | 3 |
|  | past 36 MiB | 194 | 1.15x | 168 | 3 |
| Other lengths | up to 2 MiB | 2 | 1.01x | 0 | 0 |
|  | 2 to 36 MiB | 18 | 1.23x | 15 | 1 |
|  | past 36 MiB | 10 | 1.07x | 8 | 2 |
| **All** |  | **652** | **1.24x** | **598** | **10** |

The cells range from 0.88x to 1.83x. At 8 threads, on the 129 changed cells of K = 8 and K = 32
(`chains_8_threads.csv`), the plan after is 1.09x faster by the best readings and 1.03x by the medians; 63 cells are
faster by 5% or more on both, and 9 slower.

**Table 11.** Seven of the cells against MKL at one thread, with the regression test's bench and its method (the worse
of the two engine orders; `against_mkl.csv`).

| Batch | Speedup over MKL before | Speedup over MKL after |
| --- | ---: | ---: |
| 65,536 × 8 | 1.43x | 1.78x |
| 131,072 × 8 | 0.76x | 1.13x |
| 262,144 × 8 | 0.68x | 0.92x |
| 393,216 × 8 | 1.49x | 1.71x |
| 524,288 × 4 | 0.61x | 0.79x |
| 524,288 × 8 | 0.60x | 0.76x |
| 1,048,576 × 8 | 0.75x | 0.95x |

The same commit keeps a 2D complex transform on one thread, at two threads, while its data is at most twice the L1d
and its sides have no prime factor above 7. Of 28 planes of 61 to 128 KiB timed at two threads before and after
(`planes_2_threads.csv`), 14 change from threaded to serial: they are 1.12x faster at the geometric mean, from 0.92x
to 1.81x. At four threads no plan changes.

Tables 1 to 6 were measured before this commit: their lane-major 1D batches and their 2D transforms at 2 threads are
those of the plans before.
